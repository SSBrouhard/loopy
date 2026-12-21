// Muse Glimmer CUDA engine: the dense target model and its DFlash-2 drafter.
//
// The INT4 checkpoints are trained with 4-bit weights (one scale and offset per row and 256
// columns) and integer activation codes in front of every linear layer. Every matmul here is
// therefore an integer product: weights stay 4-bit, activations are int8 (or int16 as two int8
// planes), and the s32 tensor-core MMA sums them exactly. One float multiply-add per weight
// group and one multiply by the activation scale turn the sums into the layer output. Because
// the integer part is exact and the float part runs in a fixed order per token, a token gets the
// same bits whether it is decoded alone, checked inside a draft window or run in a prefill pass.
//
// Kernels:
//   glm_embed_kernel   embedding rows, optional weightless RMS norm
//   glm_vec_kernel     per-token vector work between matmuls: residual add, post norm, block
//                      convolution, SwiGLU, pre norm, activation quantization
//   glm_gemm_kernel    G256 integer matmul for 1 to GLM_MAX_TOK tokens
//   glm_kv_kernel      QK norm and RoPE of the keys, f16 K/V cache rows
//   glm_gemm_tiled_kernel  the same matmul for passes of more than 16 tokens (int8 codes)
//   glm_attn_mma_kernel, glm_attn_merge_kernel  QK norm and RoPE of the query, attention over
//                      the cache on tensor cores, output gate
//   glm_argmax_kernel  greedy token per pass token
//   glm_tree_commit_kernel, glm_tree_rows_kernel  after a draft-tree pass: the accepted path's
//                      K/V rows into the cache and its tap rows to the front
//   glm_gemv_bf16_kernel, glm_topk_kernel, glm_selector_kernel  drafter only
//
// PDL: every kernel starts with LOOPY_PDL_ENTRY() and reads activations with loopy_ld_act()
// after it. Only weights are read with __ldg, and only weights are touched before the entry.
#include "common.cuh"
#include <cuda_bf16.h>
#include "glimmer_api.h"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <map>
#include <new>
#include <string>
#include <vector>
#include <type_traits>

namespace {

constexpr uint32_t kTile = GLM_TILE_BYTES;
constexpr uint32_t kVecThreads = 256;
constexpr uint32_t kVecWarps = 8;
// The per-token vector kernel runs 1024 threads, so a thread owns one run of 8 elements of a
// 6656-wide vector and issues few loads in a row (a single token's latency is all load latency).
constexpr uint32_t kVThreads = 1024;
constexpr uint32_t kVWarps = 32;
// Longest vector the vector kernel keeps in shared memory (80 KB; consumer GPUs allow 99 KB).
constexpr uint32_t kVecSmemMax = 20480;
constexpr uint32_t kNone = 0xFFFFFFFFu;

// Device-side pass state. Kernels read positions and tokens from here, so a captured graph of a
// pass stays valid for every position.
struct GlmStep {
    uint32_t pos0;                 // position of pass token 0
    uint32_t n_tok;
    uint32_t tok[GLM_MAX_TOK];
    uint32_t out_tok[GLM_MAX_TOK];
    float out_val[GLM_MAX_TOK];
    uint32_t slot0;                // KV slot index for single-slot passes (0 when max_batch == 1)
};

// Multi-user decode batch metadata: pass token t belongs to KV slot `slot[t]` at position `pos[t]`.
struct GlmBatch {
    uint32_t slot[GLM_MAX_BATCH];
    uint32_t pos[GLM_MAX_BATCH];
};

// A draft tree checked in one pass: pass token 0 is the anchor (the root), every other token
// names an earlier token as its parent and stands at position pos0 + depth. A token attends to
// the committed keys and to its own ancestors, so each node gets the bits plain decoding along
// its path would give it. Nothing of the pass is committed until loopy_glm_tree_commit names
// the accepted path.
constexpr uint32_t kTreeDepth = GLM_TREE_DEPTH;  // nodes on a root path, the anchor included
struct GlmTree {
    uint32_t n_keep;                          // commit: tokens of the accepted path
    uint32_t keep[kTreeDepth];                // commit: their pass indices, root first
    uint8_t depth[GLM_MAX_TREE];
    uint8_t anc[GLM_MAX_TREE][kTreeDepth];    // anc[t][j]: the depth-j token on t's path
};

// ---------------------------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    }
    return v;
}

__device__ __forceinline__ int32_t warp_sum_i(int32_t v) {
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    }
    return v;
}

// Block reductions for CTAs of `nw` warps (nw <= 32). `red` is `nw` floats of shared memory.
// Every thread must call them, and every thread gets the same value.
__device__ __forceinline__ float block_sum(float v, float* red, uint32_t nw = kVecWarps) {
    v = warp_sum(v);
    if ((threadIdx.x & 31u) == 0u) {
        red[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float s = red[0];
        for (uint32_t w = 1u; w < nw; ++w) {
            s += red[w];
        }
        red[0] = s;
    }
    __syncthreads();
    return red[0];
}

__device__ __forceinline__ float block_max(float v, float* red, uint32_t nw = kVecWarps) {
    v = warp_max(v);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    if (lane == 0u) {
        red[warp] = v;
    }
    __syncthreads();
    if (warp == 0u) {
        float s = lane < nw ? red[lane] : -INFINITY;
        s = warp_max(s);
        if (lane == 0u) {
            red[0] = s;
        }
    }
    __syncthreads();
    return red[0];
}

// A matmul output is stored as `n_seg` partial sums (one per column split). Readers add them in
// split order.
__device__ __forceinline__ float ld_parts(const float* base, uint64_t seg_stride, uint32_t n_seg, uint64_t idx) {
    float v = loopy_ld_act(base + idx);
    for (uint32_t s = 1; s < n_seg; ++s) {
        v += loopy_ld_act(base + s * seg_stride + idx);
    }
    return v;
}

// Eight consecutive floats at a 16-byte aligned address, as two vector loads.
__device__ __forceinline__ void ld8_act(const float* p, float o[8]) {
    const float4 a = loopy_ld_act(reinterpret_cast<const float4*>(p));
    const float4 b = loopy_ld_act(reinterpret_cast<const float4*>(p) + 1);
    o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w;
    o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}

__device__ __forceinline__ void ld8_w(const float* p, float o[8]) {
    const float4 a = __ldg(reinterpret_cast<const float4*>(p));
    const float4 b = __ldg(reinterpret_cast<const float4*>(p) + 1);
    o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w;
    o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}

__device__ __forceinline__ void st8(float* p, const float v[8]) {
    reinterpret_cast<float4*>(p)[0] = make_float4(v[0], v[1], v[2], v[3]);
    reinterpret_cast<float4*>(p)[1] = make_float4(v[4], v[5], v[6], v[7]);
}

// ld_parts for eight consecutive elements: the same sums in the same order.
__device__ __forceinline__ void ld8_parts(const float* base, uint64_t seg_stride, uint32_t n_seg, uint64_t idx, float o[8]) {
    ld8_act(base + idx, o);
    for (uint32_t s = 1; s < n_seg; ++s) {
        float p[8];
        ld8_act(base + s * seg_stride + idx, p);
        for (uint32_t j = 0; j < 8u; ++j) {
            o[j] += p[j];
        }
    }
}

__device__ __forceinline__ float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t v) {
    return __uint_as_float(static_cast<uint32_t>(v) << 16);
}

// `n` f16 values (2 or 4) from a cache row.
__device__ __forceinline__ void ld_halves(const __half* p, uint32_t n, float o[4]) {
    if (n == 4) {
        const unsigned long long w = loopy_ld_act(reinterpret_cast<const unsigned long long*>(p));
        o[0] = __half2float(__ushort_as_half(static_cast<unsigned short>(w)));
        o[1] = __half2float(__ushort_as_half(static_cast<unsigned short>(w >> 16)));
        o[2] = __half2float(__ushort_as_half(static_cast<unsigned short>(w >> 32)));
        o[3] = __half2float(__ushort_as_half(static_cast<unsigned short>(w >> 48)));
    } else {
        const unsigned int w = loopy_ld_act(reinterpret_cast<const unsigned int*>(p));
        o[0] = __half2float(__ushort_as_half(static_cast<unsigned short>(w)));
        o[1] = __half2float(__ushort_as_half(static_cast<unsigned short>(w >> 16)));
        o[2] = 0.0f;
        o[3] = 0.0f;
    }
}

// ---------------------------------------------------------------------------------------------
// Embedding
// ---------------------------------------------------------------------------------------------

struct EmbedArgs {
    const GlmStep* st;
    const uint8_t* embd;  // embedding layout, see glimmer_api.h
    float* out;           // [n_tok][d]
    uint64_t row_bytes;
    uint32_t d;
    uint32_t norm;        // 1 = weightless RMS norm
    float eps;
};

__global__ void __launch_bounds__(kVecThreads) glm_embed_kernel(EmbedArgs a) {
    extern __shared__ __align__(16) float sm[];
    float* red = sm;
    float* vals = sm + kVecWarps;
    LOOPY_PDL_ENTRY();
    const uint32_t t = blockIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_groups = a.d / 256u;
    const uint32_t tok = loopy_ld_act(&a.st->tok[t]);
    const uint8_t* row = a.embd + static_cast<uint64_t>(tok) * a.row_bytes;
    const float* table = reinterpret_cast<const float*>(row);
    const uint8_t* nib = row + n_groups * 8u;

    float ss = 0.0f;
    for (uint32_t g = warp; g < n_groups; g += kVecWarps) {
        const float sc = __ldg(table + 2u * g);
        const float off = __ldg(table + 2u * g + 1u);
        const uint32_t e0 = g * 256u + lane * 8u;
        const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(nib + e0 / 2u));
        for (uint32_t j = 0; j < 8u; ++j) {
            const float q = static_cast<float>((w >> (4u * j)) & 15u);
            const float v = sc * q - off;
            vals[e0 + j] = v;
            ss += v * v;
        }
    }
    float inv = 1.0f;
    if (a.norm != 0u) {
        ss = block_sum(ss, red);
        inv = 1.0f / sqrtf(ss / static_cast<float>(a.d) + a.eps);
    }
    for (uint32_t g = warp; g < n_groups; g += kVecWarps) {
        const uint32_t e0 = g * 256u + lane * 8u;
        for (uint32_t j = 0; j < 8u; ++j) {
            a.out[static_cast<uint64_t>(t) * a.d + e0 + j] = vals[e0 + j] * inv;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Per-token vector kernel
// ---------------------------------------------------------------------------------------------

// For token t and element e, with all stages optional:
//   r = raw[t][e] (sum of its parts), or the block convolution of raw around slot t
//   mode 0: v = res[t][e] + (post_gamma ? rms_norm(r, post_eps) * post_gamma : r)
//   mode 1: v = silu(raw[t][e]) * raw[t][k + e]                       (SwiGLU)
//   x_out, tap_out <- v
//   h = gamma ? rms_norm(v, eps) * gamma : v
//   h_out <- h
//   codes, scale, gsum <- activation quantization of h (int8, or int16 as two planes)
struct VecArgs {
    const float* res;         // [n_tok][k] or null
    const float* raw;         // [raw_seg][..][raw_stride] or null
    const float* post_gamma;  // [k] or null
    const float* gamma;       // [k] or null
    const float* conv_dyn;    // [conv_dyn_seg][n_tok][2 * conv_kernel * conv_groups] or null
    const float* conv_base;   // [2][conv_kernel][k]
    uint64_t conv_dyn_seg_stride;
    uint32_t conv_dyn_seg;
    float* x_out;             // [n_tok][k] or null
    float* tap_out;           // [n_tok][tap_stride], already offset to the tap slot, or null
    float* h_out;             // [n_tok][k] or null
    int8_t* codes;            // [n_tok][code_stride] or null (no quantization)
    int8_t* codes_hi;         // high plane, int16 mode
    float* scale;             // [n_tok]
    int32_t* gsum;            // [n_tok][gsum_stride] code sums per 256 columns
    uint32_t* amax_reset;     // [n_tok] cleared to 0 by thread 0 before fused SwiGLU/attn, or null
    uint64_t* head_best_reset;// [n_tok] cleared to 0 by thread 0 before fused LM head argmax, or null
    float* wide;              // [n_tok][k] working values when k floats do not fit in shared memory, else null
    uint64_t raw_seg_stride;
    uint32_t raw_seg;
    uint32_t raw_stride;
    uint32_t k;
    uint32_t mode;
    uint32_t act16;
    uint32_t tap_stride;
    uint32_t code_stride;
    uint32_t gsum_stride;
    uint32_t conv_kernel;
    uint32_t conv_groups;
    uint32_t conv_gs;         // channels per convolution group
    uint32_t conv_side;
    float eps;
    float post_eps;
};

__device__ __forceinline__ float vec_raw(const VecArgs& a, uint32_t t, uint32_t e) {
    if (a.conv_dyn == nullptr) {
        return ld_parts(a.raw, a.raw_seg_stride, a.raw_seg, static_cast<uint64_t>(t) * a.raw_stride + e);
    }
    // sum_tap (dyn[t][side][tap][e / gs] + base[side][tap][e]) * raw[t - tap][e], slots before
    // the block read zero.
    const uint32_t proj = 2u * a.conv_kernel * a.conv_groups;
    float s = 0.0f;
    for (uint32_t tap = 0; tap < a.conv_kernel && tap <= t; ++tap) {
        const uint32_t slot = a.conv_side * a.conv_kernel + tap;
        const uint32_t dseg = a.conv_dyn_seg > 0u ? a.conv_dyn_seg : 1u;
        const float w = ld_parts(a.conv_dyn, a.conv_dyn_seg_stride, dseg, static_cast<uint64_t>(t) * proj + slot * a.conv_groups + e / a.conv_gs)
            + __ldg(a.conv_base + static_cast<uint64_t>(slot) * a.k + e);
        const float x = ld_parts(a.raw, a.raw_seg_stride, a.raw_seg, static_cast<uint64_t>(t - tap) * a.raw_stride + e);
        s += w * x;
    }
    return s;
}

__device__ __forceinline__ void quantize_row(const VecArgs& a, const float* vals, float amax, float* red, uint32_t t) {
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5, n_groups = a.k / 256u;
    // Activation codes: q = rtne(h / scale), clamped. int8 uses an f16 scale.
    amax = block_max(amax, red, (blockDim.x / 32u));
    const float lim = a.act16 != 0u ? 32639.0f : 127.0f;
    float scale = fmaxf(amax / lim, 5.9604645e-8f);
    if (a.act16 == 0u) {
        scale = __half2float(__float2half_rn(scale));
        if (isinf(scale)) {
            scale = 65504.0f;
        }
    }
    if (threadIdx.x == 0) {
        a.scale[t] = scale;
    }
    const int32_t ilim = static_cast<int32_t>(lim);
    for (uint32_t g = warp; g < n_groups; g += (blockDim.x / 32u)) {
        const uint32_t e0 = g * 256u + lane * 8u;
        unsigned long long lo = 0ull;
        unsigned long long hi = 0ull;
        int32_t gs = 0;
        for (uint32_t j = 0; j < 8u; ++j) {
            int32_t c = __float2int_rn(vals[e0 + j] / scale);
            c = max(-ilim, min(ilim, c));
            gs += c;
            const int32_t l = static_cast<int32_t>(static_cast<int8_t>(c & 0xFF));
            lo |= static_cast<unsigned long long>(static_cast<uint8_t>(l)) << (8u * j);
            hi |= static_cast<unsigned long long>(static_cast<uint8_t>((c - l) >> 8)) << (8u * j);
        }
        // Fragment order inside the group of 256 columns, see glm_gemm_kernel: column
        // 32 s + r goes to byte (r % 16 / 4) * 64 + s * 8 + (r / 16) * 4 + r % 4.
        const uint32_t q = lane & 3u;
        const uint64_t at = static_cast<uint64_t>(t) * a.code_stride + g * 256u
            + (q & 1u) * 128u + (lane >> 2) * 8u + (q >> 1) * 4u;
        *reinterpret_cast<uint32_t*>(a.codes + at) = static_cast<uint32_t>(lo);
        *reinterpret_cast<uint32_t*>(a.codes + at + 64u) = static_cast<uint32_t>(lo >> 32);
        if (a.act16 != 0u) {
            *reinterpret_cast<uint32_t*>(a.codes_hi + at) = static_cast<uint32_t>(hi);
            *reinterpret_cast<uint32_t*>(a.codes_hi + at + 64u) = static_cast<uint32_t>(hi >> 32);
        }
        gs = warp_sum_i(gs);
        if (lane == 0) {
            a.gsum[static_cast<uint64_t>(t) * a.gsum_stride + g] = gs;
        }
    }
}

__global__ void __launch_bounds__(kVThreads) glm_vec_kernel(VecArgs a) {
    extern __shared__ __align__(16) float sm[];
    float* red = sm;
    LOOPY_PDL_ENTRY();
    const uint32_t t = blockIdx.x;
    if (threadIdx.x == 0u && a.amax_reset != nullptr) {
        a.amax_reset[t] = 0u;
    }
    if (threadIdx.x == 0u && a.head_best_reset != nullptr) {
        a.head_best_reset[t] = 0ull;
    }
    // Each thread only reads back the elements it wrote, so the working values can live in
    // global memory when the vector is too long for shared memory.
    float* vals = a.wide != nullptr ? a.wide + static_cast<uint64_t>(t) * a.k : sm + kVWarps;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_groups = a.k / 256u;
    const float kf = static_cast<float>(a.k);
    const bool conv = a.conv_dyn != nullptr;

    // Post norm of the raw input.
    const bool post = a.mode == 0u && a.raw != nullptr && a.post_gamma != nullptr;
    float inv_raw = 1.0f;
    if (post) {
        float ss = 0.0f;
        for (uint32_t g = warp; g < n_groups; g += kVWarps) {
            const uint32_t e0 = g * 256u + lane * 8u;
            float r[8];
            if (conv) {
                for (uint32_t j = 0; j < 8u; ++j) {
                    r[j] = vec_raw(a, t, e0 + j);
                }
            } else {
                ld8_parts(a.raw, a.raw_seg_stride, a.raw_seg, static_cast<uint64_t>(t) * a.raw_stride + e0, r);
            }
            for (uint32_t j = 0; j < 8u; ++j) {
                vals[e0 + j] = r[j];
                ss += r[j] * r[j];
            }
        }
        ss = block_sum(ss, red, kVWarps);
        inv_raw = 1.0f / sqrtf(ss / kf + a.post_eps);
    }

    // The value v.
    float ss = 0.0f;
    for (uint32_t g = warp; g < n_groups; g += kVWarps) {
        const uint32_t e0 = g * 256u + lane * 8u;
        float v[8];
        if (a.mode == 1u) {
            const uint64_t base = static_cast<uint64_t>(t) * a.raw_stride + e0;
            float gate[8];
            float up[8];
            ld8_parts(a.raw, a.raw_seg_stride, a.raw_seg, base, gate);
            ld8_parts(a.raw, a.raw_seg_stride, a.raw_seg, base + a.k, up);
            for (uint32_t j = 0; j < 8u; ++j) {
                v[j] = gate[j] * sigmoidf(gate[j]) * up[j];
            }
        } else {
            if (a.res != nullptr) {
                ld8_act(a.res + static_cast<uint64_t>(t) * a.k + e0, v);
            } else {
                for (uint32_t j = 0; j < 8u; ++j) {
                    v[j] = 0.0f;
                }
            }
            if (post) {
                float pg[8];
                ld8_w(a.post_gamma + e0, pg);
                for (uint32_t j = 0; j < 8u; ++j) {
                    v[j] = v[j] + vals[e0 + j] * inv_raw * pg[j];
                }
            } else if (a.raw != nullptr) {
                float r[8];
                if (conv) {
                    for (uint32_t j = 0; j < 8u; ++j) {
                        r[j] = vec_raw(a, t, e0 + j);
                    }
                } else {
                    ld8_parts(a.raw, a.raw_seg_stride, a.raw_seg, static_cast<uint64_t>(t) * a.raw_stride + e0, r);
                }
                for (uint32_t j = 0; j < 8u; ++j) {
                    v[j] = v[j] + r[j];
                }
            }
        }
        for (uint32_t j = 0; j < 8u; ++j) {
            vals[e0 + j] = v[j];
            ss += v[j] * v[j];
        }
        if (a.x_out != nullptr) {
            st8(a.x_out + static_cast<uint64_t>(t) * a.k + e0, v);
        }
        if (a.tap_out != nullptr) {
            st8(a.tap_out + static_cast<uint64_t>(t) * a.tap_stride + e0, v);
        }
    }

    // Pre norm.
    float inv_v = 1.0f;
    if (a.gamma != nullptr) {
        ss = block_sum(ss, red, kVWarps);
        inv_v = 1.0f / sqrtf(ss / kf + a.eps);
    }
    float amax = 0.0f;
    for (uint32_t g = warp; g < n_groups; g += kVWarps) {
        const uint32_t e0 = g * 256u + lane * 8u;
        float h[8];
        for (uint32_t j = 0; j < 8u; ++j) {
            h[j] = vals[e0 + j];
        }
        if (a.gamma != nullptr) {
            float gm[8];
            ld8_w(a.gamma + e0, gm);
            for (uint32_t j = 0; j < 8u; ++j) {
                h[j] = h[j] * inv_v * gm[j];
                vals[e0 + j] = h[j];
            }
        }
        if (a.h_out != nullptr) {
            st8(a.h_out + static_cast<uint64_t>(t) * a.k + e0, h);
        }
        for (uint32_t j = 0; j < 8u; ++j) {
            amax = fmaxf(amax, fabsf(h[j]));
        }
    }
    if (a.codes == nullptr) {
        return;
    }

    quantize_row(a, vals, amax, red, t);
}

// Register-resident variant for k <= 8192 (mode 0, no conv): 1 warp per 256-column group,
// only 128 B of shared memory (red[32]). Each thread keeps its 8 elements in registers from
// post-norm through INT8/INT16 quantization with zero shared-memory vector round-trips.
template <bool PDL = false>
__global__ void __launch_bounds__(1024) glm_vec_reg_kernel(VecArgs a) {
    __shared__ float red[32];
    LOOPY_PDL_ENTRY_IF(PDL);
    const uint32_t t = blockIdx.x;
    if (threadIdx.x == 0u && a.amax_reset != nullptr) {
        a.amax_reset[t] = 0u;
    }
    if (threadIdx.x == 0u && a.head_best_reset != nullptr) {
        a.head_best_reset[t] = 0ull;
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t nw = blockDim.x >> 5;
    const uint32_t e0 = warp * 256u + lane * 8u;
    const float kf = static_cast<float>(a.k);
    const bool post = a.raw != nullptr && a.post_gamma != nullptr;
    float r[8];
    float inv_raw = 1.0f;
    if (post) {
        ld8_parts(a.raw, a.raw_seg_stride, a.raw_seg, static_cast<uint64_t>(t) * a.raw_stride + e0, r);
        float ss = 0.0f;
        for (uint32_t j = 0; j < 8u; ++j) {
            ss += r[j] * r[j];
        }
        ss = block_sum(ss, red, nw);
        inv_raw = 1.0f / sqrtf(ss / kf + a.post_eps);
    }
    float v[8];
    if (a.res != nullptr) {
        ld8_act(a.res + static_cast<uint64_t>(t) * a.k + e0, v);
    } else {
        for (uint32_t j = 0; j < 8u; ++j) v[j] = 0.0f;
    }
    if (post) {
        float pg[8];
        ld8_w(a.post_gamma + e0, pg);
        for (uint32_t j = 0; j < 8u; ++j) {
            v[j] = v[j] + r[j] * inv_raw * pg[j];
        }
    } else if (a.raw != nullptr) {
        ld8_parts(a.raw, a.raw_seg_stride, a.raw_seg, static_cast<uint64_t>(t) * a.raw_stride + e0, r);
        for (uint32_t j = 0; j < 8u; ++j) {
            v[j] = v[j] + r[j];
        }
    }
    if (a.x_out != nullptr) {
        st8(a.x_out + static_cast<uint64_t>(t) * a.k + e0, v);
    }
    if (a.tap_out != nullptr) {
        st8(a.tap_out + static_cast<uint64_t>(t) * a.tap_stride + e0, v);
    }
    float ss = 0.0f;
    for (uint32_t j = 0; j < 8u; ++j) {
        ss += v[j] * v[j];
    }
    float inv_v = 1.0f;
    if (a.gamma != nullptr) {
        ss = block_sum(ss, red, nw);
        inv_v = 1.0f / sqrtf(ss / kf + a.eps);
    }
    float amax = 0.0f;
    if (a.gamma != nullptr) {
        float gm[8];
        ld8_w(a.gamma + e0, gm);
        for (uint32_t j = 0; j < 8u; ++j) {
            v[j] = v[j] * inv_v * gm[j];
        }
    }
    if (a.h_out != nullptr) {
        st8(a.h_out + static_cast<uint64_t>(t) * a.k + e0, v);
    }
    if (a.codes == nullptr) {
        return;
    }
    for (uint32_t j = 0; j < 8u; ++j) {
        amax = fmaxf(amax, fabsf(v[j]));
    }
    amax = block_max(amax, red, nw);
    const float lim = a.act16 != 0u ? 32639.0f : 127.0f;
    float scale = fmaxf(amax / lim, 5.9604645e-8f);
    if (a.act16 == 0u) {
        scale = __half2float(__float2half_rn(scale));
        if (isinf(scale)) {
            scale = 65504.0f;
        }
    }
    if (threadIdx.x == 0u) {
        a.scale[t] = scale;
    }
    const int32_t ilim = static_cast<int32_t>(lim);
    unsigned long long lo = 0ull;
    unsigned long long hi = 0ull;
    int32_t gs = 0;
    for (uint32_t j = 0; j < 8u; ++j) {
        int32_t c = __float2int_rn(v[j] / scale);
        c = max(-ilim, min(ilim, c));
        gs += c;
        const int32_t l = static_cast<int32_t>(static_cast<int8_t>(c & 0xFF));
        lo |= static_cast<unsigned long long>(static_cast<uint8_t>(l)) << (8u * j);
        hi |= static_cast<unsigned long long>(static_cast<uint8_t>((c - l) >> 8)) << (8u * j);
    }
    const uint32_t q = lane & 3u;
    const uint64_t at = static_cast<uint64_t>(t) * a.code_stride + warp * 256u
        + (q & 1u) * 128u + (lane >> 2) * 8u + (q >> 1) * 4u;
    *reinterpret_cast<uint32_t*>(a.codes + at) = static_cast<uint32_t>(lo);
    *reinterpret_cast<uint32_t*>(a.codes + at + 64u) = static_cast<uint32_t>(lo >> 32);
    if (a.act16 != 0u) {
        *reinterpret_cast<uint32_t*>(a.codes_hi + at) = static_cast<uint32_t>(hi);
        *reinterpret_cast<uint32_t*>(a.codes_hi + at + 64u) = static_cast<uint32_t>(hi >> 32);
    }
    gs = warp_sum_i(gs);
    if (lane == 0u) {
        a.gsum[static_cast<uint64_t>(t) * a.gsum_stride + warp] = gs;
    }
}

struct QuantDirectArgs {
    const float* x;           // [n_tok][k]
    const uint32_t* amax_u32; // [n_tok] bit-exact non-negative IEEE float max from fused GU GEMM
    int8_t* codes;            // [n_tok][code_stride]
    float* scale;             // [n_tok]
    int32_t* gsum;            // [n_tok][gsum_stride]
    uint32_t k;
    uint32_t code_stride;
    uint32_t gsum_stride;
    uint32_t ygu_bf16 = 0u;
};

// Multi-CTA INT8 quantization reading pre-reduced amax_u32 directly (no barriers, no smem).
// Replaces both vec_swiglu and vec_pack after a fused SwiGLU GU GEMM or single-slice FAST attn.
template <bool PDL>
__device__ __forceinline__ void glm_quant_direct_body(QuantDirectArgs a) {
    LOOPY_PDL_ENTRY_IF(PDL);
    const uint32_t t = blockIdx.y;
    const uint32_t g = blockIdx.x * 8u + (threadIdx.x >> 5);
    const uint32_t n_groups = a.k / 256u;
    if (g >= n_groups) {
        return;
    }
    const uint32_t lane = threadIdx.x & 31u;
    const float amax = __uint_as_float(loopy_ld_act(a.amax_u32 + t));
    float scale = fmaxf(amax / 127.0f, 5.9604645e-8f);
    scale = __half2float(__float2half_rn(scale));
    if (isinf(scale)) {
        scale = 65504.0f;
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        a.scale[t] = scale;
    }
    float v[8];
    if (a.ygu_bf16 != 0u) {
        const uint4 raw = loopy_ld_act(reinterpret_cast<const uint4*>(
            reinterpret_cast<const __nv_bfloat16*>(a.x) + static_cast<uint64_t>(t) * a.k + g * 256u + lane * 8u));
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
        v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
    } else {
        ld8_act(a.x + static_cast<uint64_t>(t) * a.k + g * 256u + lane * 8u, v);
    }
    unsigned long long lo = 0ull;
    int32_t gs = 0;
    for (uint32_t j = 0; j < 8u; ++j) {
        int32_t c = __float2int_rn(v[j] / scale);
        c = max(-127, min(127, c));
        gs += c;
        const int32_t l = static_cast<int32_t>(static_cast<int8_t>(c & 0xFF));
        lo |= static_cast<unsigned long long>(static_cast<uint8_t>(l)) << (8u * j);
    }
    const uint32_t q = lane & 3u;
    const uint64_t at = static_cast<uint64_t>(t) * a.code_stride + g * 256u
        + (q & 1u) * 128u + (lane >> 2) * 8u + (q >> 1) * 4u;
    *reinterpret_cast<uint32_t*>(a.codes + at) = static_cast<uint32_t>(lo);
    *reinterpret_cast<uint32_t*>(a.codes + at + 64u) = static_cast<uint32_t>(lo >> 32);
    gs = warp_sum_i(gs);
    if (lane == 0u) {
        a.gsum[static_cast<uint64_t>(t) * a.gsum_stride + g] = gs;
    }
}

__global__ void __launch_bounds__(256) glm_quant_direct_kernel(QuantDirectArgs a) {
    glm_quant_direct_body<false>(a);
}

__global__ void __launch_bounds__(256) glm_quant_direct_pdl_kernel(QuantDirectArgs a) {
    glm_quant_direct_body<true>(a);
}

// ---------------------------------------------------------------------------------------------
struct PackArgs {
    VecArgs vec;
    float* tmp;
    float* maxima;
    uint32_t chunks;
};
__global__ void __launch_bounds__(256) glm_transform_kernel(PackArgs p) {
    const VecArgs& a = p.vec;
    float *tmp = p.tmp, *maxima = p.maxima;
    LOOPY_PDL_ENTRY();
    __shared__ float red[8];
    const uint32_t t = blockIdx.y, e = (blockIdx.x * 256 + threadIdx.x) * 8;
    float peak = 0;
    if (e < a.k) {
        float v[8];
        if (a.mode == 1) {
            const uint64_t at = uint64_t(t) * a.raw_stride + e;
            float up[8];
            ld8_parts(a.raw, a.raw_seg_stride, a.raw_seg, at, v);
            ld8_parts(a.raw, a.raw_seg_stride, a.raw_seg, at + a.k, up);
            for (int j = 0; j < 8; ++j) v[j] = v[j] * sigmoidf(v[j]) * up[j];
        } else {
            for (int j = 0; j < 8; ++j) v[j] = vec_raw(a, t, e + j);
        }
        for (int j = 0; j < 8; ++j) peak = fmaxf(peak, fabsf(v[j]));
        st8(tmp + uint64_t(t) * a.k + e, v);
    }
    peak = block_max(peak, red, 8);
    if (!threadIdx.x) maxima[t * gridDim.x + blockIdx.x] = peak;
}

__global__ void __launch_bounds__(512) glm_pack_kernel(PackArgs p) {
    LOOPY_PDL_ENTRY();
    __shared__ float red[16];
    const uint32_t t = blockIdx.x;
    const float peak = threadIdx.x < p.chunks ? loopy_ld_act(p.maxima + t * p.chunks + threadIdx.x) : 0;
    quantize_row(p.vec, p.tmp + uint64_t(t) * p.vec.k, peak, red, t);
}

// G256 integer matmul
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ void mma_s8(int32_t c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// IEEE-754 float <-> total-order uint32 bijection (-0.0 normalized to +0.0) for bit-exact
// sortable-u64 atomicMax argmax breaking ties to lower row id.
__host__ __device__ __forceinline__ uint32_t f32_to_ordered_u32(float v) {
    uint32_t u;
#ifdef __CUDA_ARCH__
    u = __float_as_uint(v);
#else
    memcpy(&u, &v, sizeof(u));
#endif
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__host__ __device__ __forceinline__ float ordered_u32_to_f32(uint32_t o) {
    const uint32_t u = (o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o;
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    float v;
    memcpy(&v, &u, sizeof(v));
    return v;
#endif
}

__device__ __forceinline__ uint64_t u64_max(uint64_t a, uint64_t b) {
    return a > b ? a : b;
}

__device__ __forceinline__ uint64_t pack_argmax_key(float v, uint32_t row) {
    if (isnan(v)) return 0ull;
    return (static_cast<uint64_t>(f32_to_ordered_u32(v)) << 32) | static_cast<uint64_t>(~row);
}

__device__ __forceinline__ void atomic_max_u64_filtered(uint64_t* dst, uint64_t val) {
    static_assert(sizeof(unsigned long long) == sizeof(uint64_t), "u64 size");
    auto* p = reinterpret_cast<unsigned long long*>(dst);
    const unsigned long long v = static_cast<unsigned long long>(val);
    if (v > *reinterpret_cast<const volatile unsigned long long*>(p)) {
        atomicMax(p, v);
    }
}

struct GemmArgs {
    const uint8_t* tiles;
    const int8_t* codes;     // [n_tok][code_stride]
    const int8_t* codes_hi;  // high plane (PL == 2)
    const float* scale;      // [n_tok]
    const int32_t* gsum;     // [n_tok][gsum_stride]
    float* out;              // [k_split][..][out_stride] (or [n_tok][out_stride/2] if fused GU)
    uint32_t* amax;          // [n_tok] atomicMax target when fused GU, else null
    uint64_t* head_best;     // [n_tok] fused argmax sortable-u64 target when non-null (skips out write)
    uint64_t out_seg_stride;
    uint32_t n_rt;           // row tiles
    uint32_t n_groups;       // column groups of 256
    uint32_t k_split;
    uint32_t n_tok;
    uint32_t code_stride;
    uint32_t gsum_stride;
    uint32_t out_stride;
    uint32_t upc;            // (row tile, split) units per CTA
    uint32_t tcc;            // token chunks per CTA
    uint32_t intra_k;        // intra-CTA K partitions (1 = disabled; >1 matches glm_gemm_intra_split_kernel)
    uint32_t ygu_bf16 = 0u;  // opt-in BF16 y_gu storage (LOOPY_GLIMMER_YGU_BF16=1)
};

// One warp owns a (row tile, column split, token chunk): 16 rows, a run of column groups and
// 8 * NTG tokens. The row tile's weights are the A operand (16 rows by 32 columns per MMA), the
// activation codes of 8 tokens are the B operand. Per group of 256 columns the integer sums of
// 8 MMAs become one fmaf per (row, token). Warps of a CTA that differ only in the token chunk
// read the same tile, so a tile is fetched from DRAM once per CTA.
template <int NTG, int PL, int WARPS = 8, bool AHEAD2 = (NTG == 2 && PL == 1), bool GU = false, bool F16S = false, bool PDL = false>
__global__ void __launch_bounds__(WARPS * 32) glm_gemm_kernel(GemmArgs a) {
    constexpr uint32_t kT = F16S ? 2112u : kTile;
    const auto load_gt = [&](const uint8_t* p, uint32_t grp) -> float4 {
        if constexpr (F16S) {
            const uint2 gh = __ldg(reinterpret_cast<const uint2*>(p + 2048u + grp * 8u));
            const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&gh.x));
            const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&gh.y));
            return make_float4(fa.x, fa.y, fb.x, fb.y);
        } else {
            return __ldg(reinterpret_cast<const float4*>(p + 2048u + grp * 16u));
        }
    };
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t tig = lane & 3u;
    const uint32_t grp = lane >> 2;
    const uint32_t rt_base = GU ? (blockIdx.x * (WARPS / 2u) + (warp >> 1)) : 0u;
    const uint32_t unit = GU ? 0u : (blockIdx.x * a.upc + warp / a.tcc);
    const uint32_t chunk = GU ? 0u : (warp % a.tcc);
    const uint32_t rt = GU ? (rt_base + (warp & 1u) * (a.n_rt >> 1)) : (unit / a.k_split);
    const uint32_t seg = GU ? 0u : (unit - rt * a.k_split);
    const uint32_t tok0 = chunk * (8u * NTG);
    const uint32_t g0 = GU ? 0u : static_cast<uint32_t>(static_cast<uint64_t>(seg) * a.n_groups / a.k_split);
    const uint32_t g1 = GU ? a.n_groups : static_cast<uint32_t>(static_cast<uint64_t>(seg + 1u) * a.n_groups / a.k_split);
    const bool live = GU
        ? (rt_base < (a.n_rt >> 1) && tok0 < a.n_tok && g0 < g1)
        : (warp < a.upc * a.tcc && rt < a.n_rt && tok0 < a.n_tok && g0 < g1);
    const uint8_t* tp = a.tiles + (static_cast<uint64_t>(rt) * a.n_groups + g0) * kT;

    // The first tiles are read before the PDL entry: weights never change.
    constexpr bool kAhead2 = AHEAD2;
    uint4 w[4];
    uint4 w1[4];
    float4 gt = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 gt1 = gt;
    for (int i = 0; i < 4; ++i) {
        w[i] = make_uint4(0u, 0u, 0u, 0u);
        w1[i] = w[i];
    }
    if (live) {
        const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
        for (int i = 0; i < 4; ++i) {
            w[i] = __ldg(wp + i);
        }
        gt = load_gt(tp, grp);
        if (kAhead2 && g0 + 1u < g1) {
            const uint4* wq = reinterpret_cast<const uint4*>(tp + kT + lane * 64u);
            for (int i = 0; i < 4; ++i) {
                w1[i] = __ldg(wq + i);
            }
            gt1 = load_gt(tp + kT, grp);
        }
    }
    LOOPY_PDL_ENTRY_IF(PDL);
    if (!GU && !live) {
        return;
    }

    float acc[NTG][4];
    #pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[tg][i] = 0.0f;
        }
    }

    if (live) {
    if constexpr (NTG >= 4 && PL == 1) {
        // SMEM-free, __syncthreads()-free multi-octet path for n=17..64 (NTG=4, 6, 8):
        // processes 2 octets at a time so c0/c1 + bq0/bq1 stay small (0 spills, high occupancy)
        // while keeping bit-exact fmaf accumulation matching NTG=1 and glm_gemm_tiled_kernel.
        constexpr bool kPrefetchW = (NTG <= 6);
        for (uint32_t g = g0; g < g1; ++g) {
            uint4 w2[4];
            float4 gt2 = gt;
            const bool more = g + 1u < g1;
            if constexpr (kPrefetchW) {
                if (more) {
                    const uint8_t* np = tp + kT;
                    const uint4* wp = reinterpret_cast<const uint4*>(np + lane * 64u);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        w2[i] = __ldg(wp + i);
                    }
                    gt2 = load_gt(np, grp);
                }
            }
            #pragma unroll
            for (uint32_t tg0 = 0; tg0 < static_cast<uint32_t>(NTG); tg0 += 2u) {
                if (tok0 + tg0 * 8u < a.n_tok) {
                    const bool has1 = (tok0 + (tg0 + 1u) * 8u) < a.n_tok;
                    const uint32_t ta0 = tok0 + tg0 * 8u + 2u * tig;
                    const uint32_t ta1 = tok0 + (tg0 + 1u) * 8u + 2u * tig;
                    const int32_t sa0 = ta0 < a.n_tok ? loopy_ld_act(a.gsum + static_cast<uint64_t>(ta0) * a.gsum_stride + g) : 0;
                    const int32_t sb0 = ta0 + 1u < a.n_tok ? loopy_ld_act(a.gsum + static_cast<uint64_t>(ta0 + 1u) * a.gsum_stride + g) : 0;
                    const int32_t sa1 = (has1 && ta1 < a.n_tok) ? loopy_ld_act(a.gsum + static_cast<uint64_t>(ta1) * a.gsum_stride + g) : 0;
                    const int32_t sb1 = (has1 && ta1 + 1u < a.n_tok) ? loopy_ld_act(a.gsum + static_cast<uint64_t>(ta1 + 1u) * a.gsum_stride + g) : 0;
                    int32_t c0[4] = {-8 * sa0, -8 * sb0, -8 * sa0, -8 * sb0};
                    int32_t c1[4] = {-8 * sa1, -8 * sb1, -8 * sa1, -8 * sb1};
                    const uint32_t tok_b0 = tok0 + tg0 * 8u + grp;
                    const uint32_t tok_b1 = tok0 + (tg0 + 1u) * 8u + grp;
                    const uint64_t base0 = static_cast<uint64_t>(tok_b0) * a.code_stride + g * 256u + tig * 64u;
                    const uint64_t base1 = static_cast<uint64_t>(tok_b1) * a.code_stride + g * 256u + tig * 64u;
                    #pragma unroll
                    for (uint32_t hb = 0; hb < 2u; ++hb) {
                        uint4 bq0[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
                        uint4 bq1[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
                        if (tok_b0 < a.n_tok) {
                            bq0[0] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + base0 + hb * 32u));
                            bq0[1] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + base0 + hb * 32u + 16u));
                        }
                        if (has1 && tok_b1 < a.n_tok) {
                            bq1[0] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + base1 + hb * 32u));
                            bq1[1] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + base1 + hb * 32u + 16u));
                        }
                        #pragma unroll
                        for (uint32_t s4 = 0; s4 < 4u; ++s4) {
                            const uint32_t s = hb * 4u + s4;
                            const uint4 wv = w[s >> 1];
                            const uint32_t lo = (s & 1u) ? wv.z : wv.x;
                            const uint32_t hi = (s & 1u) ? wv.w : wv.y;
                            const uint32_t av[4] = {
                                lo & 0x0F0F0F0Fu,
                                hi & 0x0F0F0F0Fu,
                                (lo >> 4) & 0x0F0F0F0Fu,
                                (hi >> 4) & 0x0F0F0F0Fu,
                            };
                            const uint4 bv0 = bq0[s4 >> 1];
                            mma_s8(c0, av, (s4 & 1u) ? bv0.z : bv0.x, (s4 & 1u) ? bv0.w : bv0.y);
                            if (has1) {
                                const uint4 bv1 = bq1[s4 >> 1];
                                mma_s8(c1, av, (s4 & 1u) ? bv1.z : bv1.x, (s4 & 1u) ? bv1.w : bv1.y);
                            }
                        }
                    }
                    const float fa0 = static_cast<float>(sa0);
                    const float fb0 = static_cast<float>(sb0);
                    acc[tg0][0] = fmaf(gt.x, static_cast<float>(c0[0]), fmaf(gt.y, fa0, acc[tg0][0]));
                    acc[tg0][1] = fmaf(gt.x, static_cast<float>(c0[1]), fmaf(gt.y, fb0, acc[tg0][1]));
                    acc[tg0][2] = fmaf(gt.z, static_cast<float>(c0[2]), fmaf(gt.w, fa0, acc[tg0][2]));
                    acc[tg0][3] = fmaf(gt.z, static_cast<float>(c0[3]), fmaf(gt.w, fb0, acc[tg0][3]));
                    if (has1) {
                        const float fa1 = static_cast<float>(sa1);
                        const float fb1 = static_cast<float>(sb1);
                        acc[tg0 + 1u][0] = fmaf(gt.x, static_cast<float>(c1[0]), fmaf(gt.y, fa1, acc[tg0 + 1u][0]));
                        acc[tg0 + 1u][1] = fmaf(gt.x, static_cast<float>(c1[1]), fmaf(gt.y, fb1, acc[tg0 + 1u][1]));
                        acc[tg0 + 1u][2] = fmaf(gt.z, static_cast<float>(c1[2]), fmaf(gt.w, fa1, acc[tg0 + 1u][2]));
                        acc[tg0 + 1u][3] = fmaf(gt.z, static_cast<float>(c1[3]), fmaf(gt.w, fb1, acc[tg0 + 1u][3]));
                    }
                }
            }
            tp += kT;
            if constexpr (kPrefetchW) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    w[i] = w2[i];
                }
                gt = gt2;
            } else if (more) {
                const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    w[i] = __ldg(wp + i);
                }
                gt = load_gt(tp, grp);
            }
        }
    } else {
    for (uint32_t g = g0; g < g1; ++g) {
        // Fetch a later tile while this one is multiplied.
        uint4 w2[4];
        float4 gt2 = gt1;
        for (int i = 0; i < 4; ++i) {
            w2[i] = w1[i];
        }
        if (g + (kAhead2 ? 2u : 1u) < g1) {
            const uint8_t* np = tp + (kAhead2 ? 2u : 1u) * kT;
            const uint4* wp = reinterpret_cast<const uint4*>(np + lane * 64u);
            for (int i = 0; i < 4; ++i) {
                w2[i] = __ldg(wp + i);
            }
            gt2 = load_gt(np, grp);
        }

        int32_t c[PL][NTG][4];
        for (int p = 0; p < PL; ++p) {
            for (int tg = 0; tg < NTG; ++tg) {
                for (int i = 0; i < 4; ++i) {
                    c[p][tg][i] = 0;
                }
            }
        }
        // Code sums of this lane's two output tokens, asked for before the MMAs.
        int32_t gs[NTG][2];
        for (int tg = 0; tg < NTG; ++tg) {
            const uint32_t ta = tok0 + static_cast<uint32_t>(tg) * 8u + 2u * tig;
            gs[tg][0] = ta < a.n_tok ? loopy_ld_act(a.gsum + static_cast<uint64_t>(ta) * a.gsum_stride + g) : 0;
            gs[tg][1] = ta + 1u < a.n_tok ? loopy_ld_act(a.gsum + static_cast<uint64_t>(ta + 1u) * a.gsum_stride + g) : 0;
        }
        // The codes of a token and group are stored in fragment order: this lane's B operands
        // of the 8 steps are 64 consecutive bytes at tig * 64. Half a group (4 steps) is read
        // in one burst of loads before its MMAs, so the loads overlap instead of each MMA
        // waiting for its own.
        for (uint32_t hb = 0; hb < 2u; ++hb) {
            uint4 bq[PL][NTG][2];
            for (int tg = 0; tg < NTG; ++tg) {
                const uint32_t tok = tok0 + static_cast<uint32_t>(tg) * 8u + grp;
                const uint64_t at = static_cast<uint64_t>(tok) * a.code_stride + g * 256u + tig * 64u + hb * 32u;
                for (int p = 0; p < PL; ++p) {
                    bq[p][tg][0] = make_uint4(0u, 0u, 0u, 0u);
                    bq[p][tg][1] = make_uint4(0u, 0u, 0u, 0u);
                }
                if (tok < a.n_tok) {
                    bq[0][tg][0] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + at));
                    bq[0][tg][1] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + at + 16u));
                    if (PL == 2) {
                        bq[PL - 1][tg][0] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes_hi + at));
                        bq[PL - 1][tg][1] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes_hi + at + 16u));
                    }
                }
            }
            for (uint32_t s4 = 0; s4 < 4u; ++s4) {
                const uint32_t s = hb * 4u + s4;
                const uint4 wv = w[s >> 1];
                const uint32_t lo = (s & 1u) ? wv.z : wv.x;
                const uint32_t hi = (s & 1u) ? wv.w : wv.y;
                const uint32_t av[4] = {
                    lo & 0x0F0F0F0Fu,
                    hi & 0x0F0F0F0Fu,
                    (lo >> 4) & 0x0F0F0F0Fu,
                    (hi >> 4) & 0x0F0F0F0Fu,
                };
                for (int tg = 0; tg < NTG; ++tg) {
                    const uint4 bv = bq[0][tg][s4 >> 1];
                    mma_s8(c[0][tg], av, (s4 & 1u) ? bv.z : bv.x, (s4 & 1u) ? bv.w : bv.y);
                    if (PL == 2) {
                        const uint4 hv = bq[PL - 1][tg][s4 >> 1];
                        mma_s8(c[PL - 1][tg], av, (s4 & 1u) ? hv.z : hv.x, (s4 & 1u) ? hv.w : hv.y);
                    }
                }
            }
        }

        // c[i]: i < 2 is row grp, i >= 2 is row grp + 8. Even i is token 2 tig, odd is 2 tig + 1.
        for (int tg = 0; tg < NTG; ++tg) {
            const int32_t sa = gs[tg][0];
            const int32_t sb = gs[tg][1];
            for (int i = 0; i < 4; ++i) {
                int32_t dot = c[0][tg][i];
                if (PL == 2) {
                    dot += c[PL - 1][tg][i] * 256;
                }
                const int32_t sg = (i & 1) ? sb : sa;
                const float sc = i < 2 ? gt.x : gt.z;
                const float cc = i < 2 ? gt.y : gt.w;
                acc[tg][i] = fmaf(sc, static_cast<float>(dot - 8 * sg), fmaf(cc, static_cast<float>(sg), acc[tg][i]));
            }
        }

        for (int i = 0; i < 4; ++i) {
            w[i] = kAhead2 ? w1[i] : w2[i];
            w1[i] = w2[i];
        }
        gt = kAhead2 ? gt1 : gt2;
        gt1 = gt2;
        tp += kT;
    }
    }
    }

    if constexpr (GU) {
        __shared__ float gate_sm[(WARPS > 1 ? WARPS / 2 : 1)][16][NTG * 8];
        if (live && !(warp & 1u)) {
            #pragma unroll
            for (int tg = 0; tg < NTG; ++tg) {
                const uint32_t ta = tok0 + static_cast<uint32_t>(tg) * 8u + 2u * tig;
                const uint32_t tb = ta + 1u;
                const float sc0 = ta < a.n_tok ? loopy_ld_act(a.scale + ta) : 0.0f;
                const float sc1 = tb < a.n_tok ? loopy_ld_act(a.scale + tb) : 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t tc = static_cast<uint32_t>(tg) * 8u + 2u * tig + (i & 1);
                    const uint32_t rr = grp + (i >= 2 ? 8u : 0u);
                    gate_sm[warp >> 1][rr][tc] = acc[tg][i] * ((i & 1) ? sc1 : sc0);
                }
            }
        }
        __syncthreads();
        if (live && (warp & 1u)) {
            const uint32_t out_cols = a.out_stride >> 1;
            #pragma unroll
            for (int tg = 0; tg < NTG; ++tg) {
                const uint32_t ta = tok0 + static_cast<uint32_t>(tg) * 8u + 2u * tig;
                const uint32_t tb = ta + 1u;
                const float sc0 = ta < a.n_tok ? loopy_ld_act(a.scale + ta) : 0.0f;
                const float sc1 = tb < a.n_tok ? loopy_ld_act(a.scale + tb) : 0.0f;
                float ma = 0.0f;
                float mb = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t tok = (i & 1) ? tb : ta;
                    if (tok < a.n_tok) {
                        const uint32_t tc = static_cast<uint32_t>(tg) * 8u + 2u * tig + (i & 1);
                        const uint32_t rr = grp + (i >= 2 ? 8u : 0u);
                        const float gate = gate_sm[warp >> 1][rr][tc];
                        float v = gate * sigmoidf(gate) * (acc[tg][i] * ((i & 1) ? sc1 : sc0));
                        if (a.ygu_bf16 != 0u) {
                            const __nv_bfloat16 bv = __float2bfloat16_rn(v);
                            reinterpret_cast<__nv_bfloat16*>(a.out)[static_cast<uint64_t>(tok) * out_cols + rt_base * 16u + rr] = bv;
                            v = __bfloat162float(bv);
                        } else {
                            a.out[static_cast<uint64_t>(tok) * out_cols + rt_base * 16u + rr] = v;
                        }
                        const float av = fabsf(v);
                        if (i & 1) mb = fmaxf(mb, av);
                        else ma = fmaxf(ma, av);
                    }
                }
                ma = fmaxf(ma, __shfl_xor_sync(0xFFFFFFFFu, ma, 4));
                ma = fmaxf(ma, __shfl_xor_sync(0xFFFFFFFFu, ma, 8));
                ma = fmaxf(ma, __shfl_xor_sync(0xFFFFFFFFu, ma, 16));
                mb = fmaxf(mb, __shfl_xor_sync(0xFFFFFFFFu, mb, 4));
                mb = fmaxf(mb, __shfl_xor_sync(0xFFFFFFFFu, mb, 8));
                mb = fmaxf(mb, __shfl_xor_sync(0xFFFFFFFFu, mb, 16));
                if (grp == 0u && a.amax != nullptr) {
                    if (ta < a.n_tok) atomicMax(a.amax + ta, __float_as_uint(ma));
                    if (tb < a.n_tok) atomicMax(a.amax + tb, __float_as_uint(mb));
                }
            }
        }
        return;
    }

    if (a.head_best != nullptr) {
        const uint32_t r0 = rt * 16u + grp;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (int tg = 0; tg < NTG; ++tg) {
            const uint32_t ta = tok0 + static_cast<uint32_t>(tg) * 8u + 2u * tig;
            const uint32_t tb = ta + 1u;
            uint64_t ka = 0ull;
            uint64_t kb = 0ull;
            if (ta < a.n_tok) {
                const float sc = loopy_ld_act(a.scale + ta);
                ka = u64_max(pack_argmax_key(acc[tg][0] * sc, r0), pack_argmax_key(acc[tg][2] * sc, r1));
            }
            if (tb < a.n_tok) {
                const float sc = loopy_ld_act(a.scale + tb);
                kb = u64_max(pack_argmax_key(acc[tg][1] * sc, r0), pack_argmax_key(acc[tg][3] * sc, r1));
            }
            #pragma unroll
            for (int d = 4; d <= 16; d <<= 1) {
                ka = u64_max(ka, static_cast<uint64_t>(__shfl_xor_sync(0xFFFFFFFFu, static_cast<unsigned long long>(ka), d)));
                kb = u64_max(kb, static_cast<uint64_t>(__shfl_xor_sync(0xFFFFFFFFu, static_cast<unsigned long long>(kb), d)));
            }
            if (grp == 0u) {
                if (ta < a.n_tok && ka != 0ull) atomic_max_u64_filtered(a.head_best + ta, ka);
                if (tb < a.n_tok && kb != 0ull) atomic_max_u64_filtered(a.head_best + tb, kb);
            }
        }
        return;
    }

    float* out = a.out + seg * a.out_seg_stride;
    #pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t tok = tok0 + static_cast<uint32_t>(tg) * 8u + 2u * tig + (i & 1);
            const uint32_t row = rt * 16u + grp + (i >= 2 ? 8u : 0u);
            if (tok < a.n_tok) {
                out[static_cast<uint64_t>(tok) * a.out_stride + row] = acc[tg][i] * loopy_ld_act(a.scale + tok);
            }
        }
    }
}

// Intra-CTA Split-K G256 GEMM for n_tok <= 64 (NTG = 1, 2, 4, 6, 8) with external k_split = 1.
// One CTA per row tile (16 rows); WARPS_K warps partition K groups contiguously with zero
// barriers inside the K-loop, then reduce via SMEM in deterministic warp order 0..WARPS_K-1
// with coalesced 64-byte global stores. Eliminates external Split-K FP32 DRAM traffic while
// staying bit-exact across T001..R064 (and T128+ via glm_gemm_tiled_kernel INTRA_FLUSH).
template <int NTG, int WARPS_K = 4, bool F16S = false, bool PDL = false>
__global__ void __launch_bounds__(WARPS_K * 32) glm_gemm_intra_split_kernel(GemmArgs a) {
    constexpr uint32_t kT = F16S ? 2112u : kTile;
    const auto load_gt = [&](const uint8_t* p, uint32_t grp) -> float4 {
        if constexpr (F16S) {
            const uint2 gh = __ldg(reinterpret_cast<const uint2*>(p + 2048u + grp * 8u));
            const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&gh.x));
            const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&gh.y));
            return make_float4(fa.x, fa.y, fb.x, fb.y);
        } else {
            return __ldg(reinterpret_cast<const float4*>(p + 2048u + grp * 16u));
        }
    };
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t tig = lane & 3u;
    const uint32_t grp = lane >> 2;
    const uint32_t rt = blockIdx.x;
    const uint32_t g0 = static_cast<uint32_t>(static_cast<uint64_t>(warp) * a.n_groups / static_cast<uint32_t>(WARPS_K));
    const uint32_t g1 = static_cast<uint32_t>(static_cast<uint64_t>(warp + 1u) * a.n_groups / static_cast<uint32_t>(WARPS_K));
    const bool live = (rt < a.n_rt) && (g0 < g1);
    const uint8_t* tp = a.tiles + (static_cast<uint64_t>(rt) * a.n_groups + g0) * kT;

    uint4 w[4];
    float4 gt = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        w[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (live) {
        const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[i] = __ldg(wp + i);
        }
        gt = load_gt(tp, grp);
    }
    LOOPY_PDL_ENTRY_IF(PDL);
    if (rt >= a.n_rt) {
        return;
    }

    float acc[NTG][4];
    #pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[tg][i] = 0.0f;
        }
    }

    if (live) {
        constexpr bool kPrefetchW = (NTG <= 2);
        for (uint32_t g = g0; g < g1; ++g) {
            uint4 w2[4];
            float4 gt2 = gt;
            const bool more = g + 1u < g1;
            if constexpr (kPrefetchW) {
                if (more) {
                    const uint8_t* np = tp + kT;
                    const uint4* wp = reinterpret_cast<const uint4*>(np + lane * 64u);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        w2[i] = __ldg(wp + i);
                    }
                    gt2 = load_gt(np, grp);
                }
            }
            if constexpr (NTG == 1) {
                const uint32_t ta0 = 2u * tig;
                const int32_t sa0 = ta0 < a.n_tok ? loopy_ld_act(a.gsum + static_cast<uint64_t>(ta0) * a.gsum_stride + g) : 0;
                const int32_t sb0 = ta0 + 1u < a.n_tok ? loopy_ld_act(a.gsum + static_cast<uint64_t>(ta0 + 1u) * a.gsum_stride + g) : 0;
                int32_t c0[4] = {-8 * sa0, -8 * sb0, -8 * sa0, -8 * sb0};
                const uint32_t tok_b0 = grp;
                const uint64_t base0 = static_cast<uint64_t>(tok_b0) * a.code_stride + g * 256u + tig * 64u;
                #pragma unroll
                for (uint32_t hb = 0; hb < 2u; ++hb) {
                    uint4 bq0[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
                    if (tok_b0 < a.n_tok) {
                        bq0[0] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + base0 + hb * 32u));
                        bq0[1] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + base0 + hb * 32u + 16u));
                    }
                    #pragma unroll
                    for (uint32_t s4 = 0; s4 < 4u; ++s4) {
                        const uint32_t s = hb * 4u + s4;
                        const uint4 wv = w[s >> 1];
                        const uint32_t lo = (s & 1u) ? wv.z : wv.x;
                        const uint32_t hi = (s & 1u) ? wv.w : wv.y;
                        const uint32_t av[4] = {
                            lo & 0x0F0F0F0Fu,
                            hi & 0x0F0F0F0Fu,
                            (lo >> 4) & 0x0F0F0F0Fu,
                            (hi >> 4) & 0x0F0F0F0Fu,
                        };
                        const uint4 bv0 = bq0[s4 >> 1];
                        mma_s8(c0, av, (s4 & 1u) ? bv0.z : bv0.x, (s4 & 1u) ? bv0.w : bv0.y);
                    }
                }
                const float fa0 = static_cast<float>(sa0);
                const float fb0 = static_cast<float>(sb0);
                acc[0][0] = fmaf(gt.x, static_cast<float>(c0[0]), fmaf(gt.y, fa0, acc[0][0]));
                acc[0][1] = fmaf(gt.x, static_cast<float>(c0[1]), fmaf(gt.y, fb0, acc[0][1]));
                acc[0][2] = fmaf(gt.z, static_cast<float>(c0[2]), fmaf(gt.w, fa0, acc[0][2]));
                acc[0][3] = fmaf(gt.z, static_cast<float>(c0[3]), fmaf(gt.w, fb0, acc[0][3]));
            } else {
                #pragma unroll
                for (uint32_t tg0 = 0; tg0 < static_cast<uint32_t>(NTG); tg0 += 2u) {
                    if (tg0 * 8u < a.n_tok) {
                        const bool has1 = (tg0 + 1u) * 8u < a.n_tok;
                        const uint32_t ta0 = tg0 * 8u + 2u * tig;
                        const uint32_t ta1 = (tg0 + 1u) * 8u + 2u * tig;
                        const int32_t sa0 = ta0 < a.n_tok ? loopy_ld_act(a.gsum + static_cast<uint64_t>(ta0) * a.gsum_stride + g) : 0;
                        const int32_t sb0 = ta0 + 1u < a.n_tok ? loopy_ld_act(a.gsum + static_cast<uint64_t>(ta0 + 1u) * a.gsum_stride + g) : 0;
                        const int32_t sa1 = (has1 && ta1 < a.n_tok) ? loopy_ld_act(a.gsum + static_cast<uint64_t>(ta1) * a.gsum_stride + g) : 0;
                        const int32_t sb1 = (has1 && ta1 + 1u < a.n_tok) ? loopy_ld_act(a.gsum + static_cast<uint64_t>(ta1 + 1u) * a.gsum_stride + g) : 0;
                        int32_t c0[4] = {-8 * sa0, -8 * sb0, -8 * sa0, -8 * sb0};
                        int32_t c1[4] = {-8 * sa1, -8 * sb1, -8 * sa1, -8 * sb1};
                        const uint32_t tok_b0 = tg0 * 8u + grp;
                        const uint32_t tok_b1 = (tg0 + 1u) * 8u + grp;
                        const uint64_t base0 = static_cast<uint64_t>(tok_b0) * a.code_stride + g * 256u + tig * 64u;
                        const uint64_t base1 = static_cast<uint64_t>(tok_b1) * a.code_stride + g * 256u + tig * 64u;
                        #pragma unroll
                        for (uint32_t hb = 0; hb < 2u; ++hb) {
                            uint4 bq0[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
                            uint4 bq1[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
                            if (tok_b0 < a.n_tok) {
                                bq0[0] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + base0 + hb * 32u));
                                bq0[1] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + base0 + hb * 32u + 16u));
                            }
                            if (has1 && tok_b1 < a.n_tok) {
                                bq1[0] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + base1 + hb * 32u));
                                bq1[1] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + base1 + hb * 32u + 16u));
                            }
                            #pragma unroll
                            for (uint32_t s4 = 0; s4 < 4u; ++s4) {
                                const uint32_t s = hb * 4u + s4;
                                const uint4 wv = w[s >> 1];
                                const uint32_t lo = (s & 1u) ? wv.z : wv.x;
                                const uint32_t hi = (s & 1u) ? wv.w : wv.y;
                                const uint32_t av[4] = {
                                    lo & 0x0F0F0F0Fu,
                                    hi & 0x0F0F0F0Fu,
                                    (lo >> 4) & 0x0F0F0F0Fu,
                                    (hi >> 4) & 0x0F0F0F0Fu,
                                };
                                const uint4 bv0 = bq0[s4 >> 1];
                                mma_s8(c0, av, (s4 & 1u) ? bv0.z : bv0.x, (s4 & 1u) ? bv0.w : bv0.y);
                                if (has1) {
                                    const uint4 bv1 = bq1[s4 >> 1];
                                    mma_s8(c1, av, (s4 & 1u) ? bv1.z : bv1.x, (s4 & 1u) ? bv1.w : bv1.y);
                                }
                            }
                        }
                        const float fa0 = static_cast<float>(sa0);
                        const float fb0 = static_cast<float>(sb0);
                        acc[tg0][0] = fmaf(gt.x, static_cast<float>(c0[0]), fmaf(gt.y, fa0, acc[tg0][0]));
                        acc[tg0][1] = fmaf(gt.x, static_cast<float>(c0[1]), fmaf(gt.y, fb0, acc[tg0][1]));
                        acc[tg0][2] = fmaf(gt.z, static_cast<float>(c0[2]), fmaf(gt.w, fa0, acc[tg0][2]));
                        acc[tg0][3] = fmaf(gt.z, static_cast<float>(c0[3]), fmaf(gt.w, fb0, acc[tg0][3]));
                        if (has1) {
                            const float fa1 = static_cast<float>(sa1);
                            const float fb1 = static_cast<float>(sb1);
                            acc[tg0 + 1u][0] = fmaf(gt.x, static_cast<float>(c1[0]), fmaf(gt.y, fa1, acc[tg0 + 1u][0]));
                            acc[tg0 + 1u][1] = fmaf(gt.x, static_cast<float>(c1[1]), fmaf(gt.y, fb1, acc[tg0 + 1u][1]));
                            acc[tg0 + 1u][2] = fmaf(gt.z, static_cast<float>(c1[2]), fmaf(gt.w, fa1, acc[tg0 + 1u][2]));
                            acc[tg0 + 1u][3] = fmaf(gt.z, static_cast<float>(c1[3]), fmaf(gt.w, fb1, acc[tg0 + 1u][3]));
                        }
                    }
                }
            }
            tp += kT;
            if constexpr (kPrefetchW) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    w[i] = w2[i];
                }
                gt = gt2;
            } else if (more) {
                const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    w[i] = __ldg(wp + i);
                }
                gt = load_gt(tp, grp);
            }
        }
    }

    __shared__ float sm[WARPS_K][NTG * 8][16];
    #pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t tc = static_cast<uint32_t>(tg) * 8u + 2u * tig + (i & 1);
            const uint32_t rr = grp + (i >= 2 ? 8u : 0u);
            sm[warp][tc][rr] = acc[tg][i];
        }
    }
    __syncthreads();
    const uint32_t total = a.n_tok * 16u;
    for (uint32_t idx = threadIdx.x; idx < total; idx += static_cast<uint32_t>(WARPS_K) * 32u) {
        const uint32_t tc = idx >> 4;
        const uint32_t rr = idx & 15u;
        const float sc = loopy_ld_act(a.scale + tc);
        // Disable FMA contraction so each partition rounds identically to external split-K + ld_parts.
        float sum = __fmul_rn(sm[0][tc][rr], sc);
        #pragma unroll
        for (int w_i = 1; w_i < WARPS_K; ++w_i) {
            sum = __fadd_rn(sum, __fmul_rn(sm[w_i][tc][rr], sc));
        }
        a.out[static_cast<uint64_t>(tc) * a.out_stride + rt * 16u + rr] = sum;
    }
}

// Opt-in Intra-CTA Split-K fused Gate+Up SwiGLU GEMM (2 * WARPS_K warps/CTA = gate/up pair
// each split across WARPS_K K partitions, reduced + SwiGLU + half-warp amax in SMEM epilogue).
template <int NTG, int WARPS_K = 2, bool F16S = false, bool PDL = false>
__global__ void __launch_bounds__(2 * WARPS_K * 32) glm_gemm_intra_gu_kernel(GemmArgs a) {
    constexpr uint32_t kT = F16S ? 2112u : kTile;
    const auto load_gt = [&](const uint8_t* p, uint32_t grp) -> float4 {
        if constexpr (F16S) {
            const uint2 gh = __ldg(reinterpret_cast<const uint2*>(p + 2048u + grp * 8u));
            const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&gh.x));
            const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&gh.y));
            return make_float4(fa.x, fa.y, fb.x, fb.y);
        } else {
            return __ldg(reinterpret_cast<const float4*>(p + 2048u + grp * 16u));
        }
    };
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t tig = lane & 3u;
    const uint32_t grp = lane >> 2;
    const uint32_t half_rt = a.n_rt >> 1;
    const uint32_t rt_base = blockIdx.x;
    const uint32_t is_up = warp & 1u;
    const uint32_t kw = warp >> 1;
    const uint32_t rt = rt_base + is_up * half_rt;
    const uint32_t g0 = static_cast<uint32_t>(static_cast<uint64_t>(kw) * a.n_groups / static_cast<uint32_t>(WARPS_K));
    const uint32_t g1 = static_cast<uint32_t>(static_cast<uint64_t>(kw + 1u) * a.n_groups / static_cast<uint32_t>(WARPS_K));
    const bool live = (rt_base < half_rt) && (g0 < g1);
    const uint8_t* tp = a.tiles + (static_cast<uint64_t>(rt) * a.n_groups + g0) * kT;

    uint4 w[4];
    float4 gt = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        w[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (live) {
        const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[i] = __ldg(wp + i);
        }
        gt = load_gt(tp, grp);
    }
    LOOPY_PDL_ENTRY_IF(PDL);
    if (rt_base >= half_rt) {
        return;
    }

    float acc[NTG][4];
    #pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[tg][i] = 0.0f;
        }
    }

    if (live) {
        constexpr bool kPrefetchW = (NTG <= 2);
        for (uint32_t g = g0; g < g1; ++g) {
            uint4 w2[4];
            float4 gt2 = gt;
            const bool more = g + 1u < g1;
            if constexpr (kPrefetchW) {
                if (more) {
                    const uint8_t* np = tp + kT;
                    const uint4* wp = reinterpret_cast<const uint4*>(np + lane * 64u);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        w2[i] = __ldg(wp + i);
                    }
                    gt2 = load_gt(np, grp);
                }
            }
            if constexpr (NTG == 1) {
                const uint32_t ta0 = 2u * tig;
                const int32_t sa0 = ta0 < a.n_tok ? loopy_ld_act(a.gsum + static_cast<uint64_t>(ta0) * a.gsum_stride + g) : 0;
                const int32_t sb0 = ta0 + 1u < a.n_tok ? loopy_ld_act(a.gsum + static_cast<uint64_t>(ta0 + 1u) * a.gsum_stride + g) : 0;
                int32_t c0[4] = {-8 * sa0, -8 * sb0, -8 * sa0, -8 * sb0};
                const uint32_t tok_b0 = grp;
                const uint64_t base0 = static_cast<uint64_t>(tok_b0) * a.code_stride + g * 256u + tig * 64u;
                #pragma unroll
                for (uint32_t hb = 0; hb < 2u; ++hb) {
                    uint4 bq0[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
                    if (tok_b0 < a.n_tok) {
                        bq0[0] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + base0 + hb * 32u));
                        bq0[1] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + base0 + hb * 32u + 16u));
                    }
                    #pragma unroll
                    for (uint32_t s4 = 0; s4 < 4u; ++s4) {
                        const uint32_t s = hb * 4u + s4;
                        const uint4 wv = w[s >> 1];
                        const uint32_t lo = (s & 1u) ? wv.z : wv.x;
                        const uint32_t hi = (s & 1u) ? wv.w : wv.y;
                        const uint32_t av[4] = {
                            lo & 0x0F0F0F0Fu,
                            hi & 0x0F0F0F0Fu,
                            (lo >> 4) & 0x0F0F0F0Fu,
                            (hi >> 4) & 0x0F0F0F0Fu,
                        };
                        const uint4 bv0 = bq0[s4 >> 1];
                        mma_s8(c0, av, (s4 & 1u) ? bv0.z : bv0.x, (s4 & 1u) ? bv0.w : bv0.y);
                    }
                }
                const float fa0 = static_cast<float>(sa0);
                const float fb0 = static_cast<float>(sb0);
                acc[0][0] = fmaf(gt.x, static_cast<float>(c0[0]), fmaf(gt.y, fa0, acc[0][0]));
                acc[0][1] = fmaf(gt.x, static_cast<float>(c0[1]), fmaf(gt.y, fb0, acc[0][1]));
                acc[0][2] = fmaf(gt.z, static_cast<float>(c0[2]), fmaf(gt.w, fa0, acc[0][2]));
                acc[0][3] = fmaf(gt.z, static_cast<float>(c0[3]), fmaf(gt.w, fb0, acc[0][3]));
            } else {
                #pragma unroll
                for (uint32_t tg0 = 0; tg0 < static_cast<uint32_t>(NTG); tg0 += 2u) {
                    if (tg0 * 8u < a.n_tok) {
                        const bool has1 = (tg0 + 1u) * 8u < a.n_tok;
                        const uint32_t ta0 = tg0 * 8u + 2u * tig;
                        const uint32_t ta1 = (tg0 + 1u) * 8u + 2u * tig;
                        const int32_t sa0 = ta0 < a.n_tok ? loopy_ld_act(a.gsum + static_cast<uint64_t>(ta0) * a.gsum_stride + g) : 0;
                        const int32_t sb0 = ta0 + 1u < a.n_tok ? loopy_ld_act(a.gsum + static_cast<uint64_t>(ta0 + 1u) * a.gsum_stride + g) : 0;
                        const int32_t sa1 = (has1 && ta1 < a.n_tok) ? loopy_ld_act(a.gsum + static_cast<uint64_t>(ta1) * a.gsum_stride + g) : 0;
                        const int32_t sb1 = (has1 && ta1 + 1u < a.n_tok) ? loopy_ld_act(a.gsum + static_cast<uint64_t>(ta1 + 1u) * a.gsum_stride + g) : 0;
                        int32_t c0[4] = {-8 * sa0, -8 * sb0, -8 * sa0, -8 * sb0};
                        int32_t c1[4] = {-8 * sa1, -8 * sb1, -8 * sa1, -8 * sb1};
                        const uint32_t tok_b0 = tg0 * 8u + grp;
                        const uint32_t tok_b1 = (tg0 + 1u) * 8u + grp;
                        const uint64_t base0 = static_cast<uint64_t>(tok_b0) * a.code_stride + g * 256u + tig * 64u;
                        const uint64_t base1 = static_cast<uint64_t>(tok_b1) * a.code_stride + g * 256u + tig * 64u;
                        #pragma unroll
                        for (uint32_t hb = 0; hb < 2u; ++hb) {
                            uint4 bq0[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
                            uint4 bq1[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
                            if (tok_b0 < a.n_tok) {
                                bq0[0] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + base0 + hb * 32u));
                                bq0[1] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + base0 + hb * 32u + 16u));
                            }
                            if (has1 && tok_b1 < a.n_tok) {
                                bq1[0] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + base1 + hb * 32u));
                                bq1[1] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + base1 + hb * 32u + 16u));
                            }
                            #pragma unroll
                            for (uint32_t s4 = 0; s4 < 4u; ++s4) {
                                const uint32_t s = hb * 4u + s4;
                                const uint4 wv = w[s >> 1];
                                const uint32_t lo = (s & 1u) ? wv.z : wv.x;
                                const uint32_t hi = (s & 1u) ? wv.w : wv.y;
                                const uint32_t av[4] = {
                                    lo & 0x0F0F0F0Fu,
                                    hi & 0x0F0F0F0Fu,
                                    (lo >> 4) & 0x0F0F0F0Fu,
                                    (hi >> 4) & 0x0F0F0F0Fu,
                                };
                                const uint4 bv0 = bq0[s4 >> 1];
                                mma_s8(c0, av, (s4 & 1u) ? bv0.z : bv0.x, (s4 & 1u) ? bv0.w : bv0.y);
                                if (has1) {
                                    const uint4 bv1 = bq1[s4 >> 1];
                                    mma_s8(c1, av, (s4 & 1u) ? bv1.z : bv1.x, (s4 & 1u) ? bv1.w : bv1.y);
                                }
                            }
                        }
                        const float fa0 = static_cast<float>(sa0);
                        const float fb0 = static_cast<float>(sb0);
                        acc[tg0][0] = fmaf(gt.x, static_cast<float>(c0[0]), fmaf(gt.y, fa0, acc[tg0][0]));
                        acc[tg0][1] = fmaf(gt.x, static_cast<float>(c0[1]), fmaf(gt.y, fb0, acc[tg0][1]));
                        acc[tg0][2] = fmaf(gt.z, static_cast<float>(c0[2]), fmaf(gt.w, fa0, acc[tg0][2]));
                        acc[tg0][3] = fmaf(gt.z, static_cast<float>(c0[3]), fmaf(gt.w, fb0, acc[tg0][3]));
                        if (has1) {
                            const float fa1 = static_cast<float>(sa1);
                            const float fb1 = static_cast<float>(sb1);
                            acc[tg0 + 1u][0] = fmaf(gt.x, static_cast<float>(c1[0]), fmaf(gt.y, fa1, acc[tg0 + 1u][0]));
                            acc[tg0 + 1u][1] = fmaf(gt.x, static_cast<float>(c1[1]), fmaf(gt.y, fb1, acc[tg0 + 1u][1]));
                            acc[tg0 + 1u][2] = fmaf(gt.z, static_cast<float>(c1[2]), fmaf(gt.w, fa1, acc[tg0 + 1u][2]));
                            acc[tg0 + 1u][3] = fmaf(gt.z, static_cast<float>(c1[3]), fmaf(gt.w, fb1, acc[tg0 + 1u][3]));
                        }
                    }
                }
            }
            tp += kT;
            if constexpr (kPrefetchW) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    w[i] = w2[i];
                }
                gt = gt2;
            } else if (more) {
                const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    w[i] = __ldg(wp + i);
                }
                gt = load_gt(tp, grp);
            }
        }
    }

    __shared__ float sm[2][WARPS_K][NTG * 8][16];
    #pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t tc = static_cast<uint32_t>(tg) * 8u + 2u * tig + (i & 1);
            const uint32_t rr = grp + (i >= 2 ? 8u : 0u);
            sm[is_up][kw][tc][rr] = acc[tg][i];
        }
    }
    __syncthreads();
    const uint32_t total = a.n_tok * 16u;
    const uint32_t out_cols = a.out_stride >> 1;
    constexpr uint32_t kStride = static_cast<uint32_t>(2 * WARPS_K) * 32u;
    for (uint32_t base = 0u; base < total; base += kStride) {
        const uint32_t idx = base + threadIdx.x;
        const bool active = idx < total;
        const uint32_t tc = idx >> 4;
        const uint32_t rr = idx & 15u;
        float mv = 0.0f;
        if (active) {
            const float sc = loopy_ld_act(a.scale + tc);
            float gsum = sm[0][0][tc][rr];
            float usum = sm[1][0][tc][rr];
            #pragma unroll
            for (int w_i = 1; w_i < WARPS_K; ++w_i) {
                gsum += sm[0][w_i][tc][rr];
                usum += sm[1][w_i][tc][rr];
            }
            const float gate = gsum * sc;
            const float v = gate * sigmoidf(gate) * (usum * sc);
            a.out[static_cast<uint64_t>(tc) * out_cols + rt_base * 16u + rr] = v;
            mv = fabsf(v);
        }
        if (a.amax != nullptr) {
            mv = fmaxf(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, 1));
            mv = fmaxf(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, 2));
            mv = fmaxf(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, 4));
            mv = fmaxf(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, 8));
            if (active && rr == 0u) {
                atomicMax(a.amax + tc, __float_as_uint(mv));
            }
        }
    }
}

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_all;\n" ::);
}

// Bytes of shared memory per stage of glm_gemm_tiled_kernel<NOCT>:
// PIPE=false holds activations+gsums; PIPE=true adds 2048 B/warp of nibble weights (scales stay __ldg).
#define GLM_TILED_SLAB(noct) ((noct) * 2080u)
#define GLM_TILED_PIPE_SLAB(noct, warps) (GLM_TILED_SLAB(noct) + static_cast<uint32_t>(warps) * 2048u)

// The matmul of passes with many tokens (int8 codes). glm_gemm_kernel reads a token's codes
// again for every row tile, which for a long pass is far more traffic than the weights. Here a
// CTA owns WARPS*16 rows (a row tile per warp), 8 * NOCT tokens and a run of column groups, and
// keeps the codes of its tokens for one group in shared memory: a slab holds them as the B
// operands the warps read ([octet of tokens][quarter of the group][lane], 16 bytes each),
// followed by the tokens' code sums. When PIPE=true, STAGES=2 or 3 cp.async stages overlap
// both activation and weight tile loads (cp.async.commit_group + wait_group<STAGES-2>) with
// the MMA loop at zero weight-prefetch register cost. Sums and float steps per (row, token)
// are those of glm_gemm_kernel, so both give the same bits.
template <int NOCT, bool PIPE = false, bool GU = false, int WARPS = (PIPE ? 8 : 16), bool F16S = false, bool PDL = false, int STAGES = 2>
__global__ void __launch_bounds__(WARPS * 32, PIPE ? 1 : (WARPS <= 4 ? 4 : (WARPS <= 8 ? (NOCT >= 8 ? 1 : 2) : 1))) glm_gemm_tiled_kernel(GemmArgs a) {
    constexpr uint32_t kT = F16S ? 2112u : kTile;
    const auto load_gt = [&](const uint8_t* p, uint32_t grp) -> float4 {
        if constexpr (F16S) {
            const uint2 gh = __ldg(reinterpret_cast<const uint2*>(p + 2048u + grp * 8u));
            const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&gh.x));
            const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&gh.y));
            return make_float4(fa.x, fa.y, fb.x, fb.y);
        } else {
            return __ldg(reinterpret_cast<const float4*>(p + 2048u + grp * 16u));
        }
    };
    extern __shared__ __align__(16) uint8_t gsm[];
    constexpr uint32_t kSlab = PIPE ? GLM_TILED_PIPE_SLAB(NOCT, WARPS) : GLM_TILED_SLAB(NOCT);
    constexpr uint32_t tokens_per_load = static_cast<uint32_t>(WARPS) * 2u;
    constexpr uint32_t copies = 8u * static_cast<uint32_t>(NOCT) / tokens_per_load;
    constexpr uint32_t kSums = NOCT * 2048u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t tig = lane & 3u;
    const uint32_t grp = lane >> 2;
    const uint32_t tok0 = blockIdx.x * (8u * NOCT);
    const uint32_t rb = blockIdx.y / a.k_split;
    const uint32_t seg = blockIdx.y - rb * a.k_split;
    const uint32_t local = rb * static_cast<uint32_t>(WARPS) + warp;
    // In a fused gate/up CTA adjacent warps consume matching row tiles.
    const uint32_t rt = GU ? local/2u + (warp & 1u)*(a.n_rt/2u) : local;
    const uint32_t g0 = static_cast<uint32_t>(static_cast<uint64_t>(seg) * a.n_groups / a.k_split);
    const uint32_t g1 = static_cast<uint32_t>(static_cast<uint64_t>(seg + 1u) * a.n_groups / a.k_split);
    const bool live = local < a.n_rt && g0 < g1;
    const uint8_t* const tp0 = a.tiles + (static_cast<uint64_t>(rt) * a.n_groups + g0) * kT;
    const uint8_t* tp = tp0;

    // The first tile is read before the PDL entry: weights never change.
    uint4 wn[4];
    float4 gn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = 0; i < 4; ++i) {
        wn[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (live && !PIPE) {
        const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
        for (int i = 0; i < 4; ++i) {
            wn[i] = __ldg(wp + i);
        }
        gn = load_gt(tp, grp);
    }
    LOOPY_PDL_ENTRY_IF(PDL);
    if (g0 >= g1) {
        return;
    }

    // Moving a slab: the 16 chunks of 16 bytes of a token's group go to 16 neighbouring lanes,
    // so a warp asks for whole cache lines. Chunk `ch` holds quarter ch % 4 of the B operands
    // of lanes with tig = ch / 4. A thread also moves the code sum of one token.
    const uint32_t ch = threadIdx.x & 15u;
    const uint32_t tl0 = threadIdx.x >> 4;
    const uint32_t dst0 = (tl0 >> 3) * 2048u + (tl0 & 7u) * 64u + ((ch & 3u) * 32u + (ch >> 2)) * 16u;
    const int8_t* src0 = a.codes + static_cast<uint64_t>(tok0 + tl0) * a.code_stride + ch * 16u;
    const uint64_t src_step = static_cast<uint64_t>(a.code_stride) * tokens_per_load;
    const bool sum_live = threadIdx.x < 8u * NOCT && tok0 + threadIdx.x < a.n_tok;
    // Tokens past the end multiply by zero.
    for (uint32_t b = 0; b < static_cast<uint32_t>(STAGES); ++b) {
        for (uint32_t j = 0; j < copies; ++j) {
            if (tok0 + tl0 + j * tokens_per_load >= a.n_tok) {
                *reinterpret_cast<uint4*>(gsm + b * kSlab + dst0 + j * tokens_per_load * 256u) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (threadIdx.x < 8u * NOCT && !sum_live) {
            *reinterpret_cast<int32_t*>(gsm + b * kSlab + kSums + threadIdx.x * 4u) = 0;
        }
    }
    const auto wbuf = [&](uint32_t b) {
        return gsm + b * kSlab + GLM_TILED_SLAB(NOCT) + warp * 2048u;
    };
    const auto fetch = [&](uint32_t g, uint32_t b) {
        for (uint32_t j = 0; j < copies; ++j) {
            if (tok0 + tl0 + j * tokens_per_load < a.n_tok) {
                cp_async16(gsm + b * kSlab + dst0 + j * tokens_per_load * 256u, src0 + j * src_step + g * 256u);
            }
        }
        if constexpr (PIPE) {
            if (live) {
                const uint8_t* src = tp0 + static_cast<uint64_t>(g - g0) * kT;
                uint8_t* dst = wbuf(b);
                #pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) {
                    const uint32_t off = j * 512u + lane * 16u;
                    cp_async16(dst + off, src + off);
                }
            }
        }
        if (sum_live) {
            cp_async4(
                gsm + b * kSlab + kSums + threadIdx.x * 4u,
                a.gsum + static_cast<uint64_t>(tok0 + threadIdx.x) * a.gsum_stride + g);
        }
    };
    if constexpr (STAGES == 3) {
        fetch(g0, 0u);
        cp_async_commit();
        if (g0 + 1u < g1) {
            fetch(g0 + 1u, 1u);
        }
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();
    } else {
        fetch(g0, 0u);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
    }

    float acc[NOCT][4];
    #pragma unroll
    for (int o = 0; o < NOCT; ++o) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[o][i] = 0.0f;
        }
    }

    uint32_t b = 0u;
    for (uint32_t g = g0; g < g1; ++g) {
        const bool more = g + 1u < g1;
        // Early register prefetch only at NOCT == 4 when !PIPE (16 accum regs; NOCT == 8 hits
        // REG=128/STACK=8 spills). PIPE=true overlaps weights asynchronously in SMEM.
        constexpr bool kEarlyPrefetch = (NOCT == 4) && !PIPE;
        float4 gt;
        if constexpr (PIPE) {
            if (live) {
                const uint4* wp = reinterpret_cast<const uint4*>(wbuf(b) + lane * 64u);
                #pragma unroll
                for (int i = 0; i < 4; ++i) wn[i] = wp[i];
                gt = load_gt(tp0 + static_cast<uint64_t>(g - g0) * kT, grp);
            } else {
                gt = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        } else {
            gt = gn;
        }
        uint4 wn_next[4];
        float4 gn_next = gn;
        if constexpr (STAGES == 3) {
            const uint32_t b_fetch = b == 0u ? 2u : (b == 1u ? 0u : 1u);
            if (g + 2u < g1) {
                fetch(g + 2u, b_fetch);
            }
            cp_async_commit();
        } else {
            if (more) {
                fetch(g + 1u, b ^ 1u);
            }
            cp_async_commit();
        }
        if constexpr (kEarlyPrefetch) {
            if (live && more) {
                tp += kT;
                const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    wn_next[i] = __ldg(wp + i);
                }
                gn_next = load_gt(tp, grp);
            }
        }
        if (live) {
            const uint4* cb = reinterpret_cast<const uint4*>(gsm + b * kSlab);
            const int32_t* sums = reinterpret_cast<const int32_t*>(gsm + b * kSlab + kSums);
            // Full compile-time unroll without dynamic break keeps acc[NOCT][4] 100% in registers
            // (STACK == 0). For NOCT <= 8 skip dead octet pairs (e.g. R048 skips octets 6..7;
            // R024 skips octet 3); NOCT == 16 stays pure branchless.
            #pragma unroll
            for (uint32_t o = 0; o < NOCT; o += 2u) {
                const bool live_pair = (NOCT > 8) || (tok0 + o * 8u < a.n_tok);
                if (live_pair) {
                    const bool has1 = (NOCT != 4) || ((tok0 + (o + 1u) * 8u) < a.n_tok);
                    const int32_t sa0 = sums[o * 8u + 2u * tig];
                    const int32_t sb0 = sums[o * 8u + 2u * tig + 1u];
                    const int32_t sa1 = has1 ? sums[o * 8u + 8u + 2u * tig] : 0;
                    const int32_t sb1 = has1 ? sums[o * 8u + 8u + 2u * tig + 1u] : 0;
                    int32_t c0[4] = {-8 * sa0, -8 * sb0, -8 * sa0, -8 * sb0};
                    int32_t c1[4] = {-8 * sa1, -8 * sb1, -8 * sa1, -8 * sb1};
                    #pragma unroll
                    for (uint32_t i = 0; i < 4u; ++i) {
                        const uint4 wv = wn[i];
                        const uint4 x0 = cb[(o * 4u + i) * 32u + lane];
                        const uint4 x1 = has1 ? cb[(o * 4u + 4u + i) * 32u + lane] : make_uint4(0u, 0u, 0u, 0u);
                        {
                            const uint32_t av[4] = {
                                wv.x & 0x0F0F0F0Fu,
                                wv.y & 0x0F0F0F0Fu,
                                (wv.x >> 4) & 0x0F0F0F0Fu,
                                (wv.y >> 4) & 0x0F0F0F0Fu,
                            };
                            mma_s8(c0, av, x0.x, x0.y);
                            if (has1) mma_s8(c1, av, x1.x, x1.y);
                        }
                        {
                            const uint32_t av[4] = {
                                wv.z & 0x0F0F0F0Fu,
                                wv.w & 0x0F0F0F0Fu,
                                (wv.z >> 4) & 0x0F0F0F0Fu,
                                (wv.w >> 4) & 0x0F0F0F0Fu,
                            };
                            mma_s8(c0, av, x0.z, x0.w);
                            if (has1) mma_s8(c1, av, x1.z, x1.w);
                        }
                    }
                    const float fa0 = static_cast<float>(sa0);
                    const float fb0 = static_cast<float>(sb0);
                    acc[o][0] = fmaf(gt.x, static_cast<float>(c0[0]), fmaf(gt.y, fa0, acc[o][0]));
                    acc[o][1] = fmaf(gt.x, static_cast<float>(c0[1]), fmaf(gt.y, fb0, acc[o][1]));
                    acc[o][2] = fmaf(gt.z, static_cast<float>(c0[2]), fmaf(gt.w, fa0, acc[o][2]));
                    acc[o][3] = fmaf(gt.z, static_cast<float>(c0[3]), fmaf(gt.w, fb0, acc[o][3]));
                    if (has1) {
                        const float fa1 = static_cast<float>(sa1);
                        const float fb1 = static_cast<float>(sb1);
                        acc[o + 1u][0] = fmaf(gt.x, static_cast<float>(c1[0]), fmaf(gt.y, fa1, acc[o + 1u][0]));
                        acc[o + 1u][1] = fmaf(gt.x, static_cast<float>(c1[1]), fmaf(gt.y, fb1, acc[o + 1u][1]));
                        acc[o + 1u][2] = fmaf(gt.z, static_cast<float>(c1[2]), fmaf(gt.w, fa1, acc[o + 1u][2]));
                        acc[o + 1u][3] = fmaf(gt.z, static_cast<float>(c1[3]), fmaf(gt.w, fb1, acc[o + 1u][3]));
                    }
                }
            }
            if constexpr (!PIPE && !kEarlyPrefetch) {
                if (more) {
                    tp += kT;
                    const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        wn[i] = __ldg(wp + i);
                    }
                    gn = load_gt(tp, grp);
                }
            } else if constexpr (kEarlyPrefetch) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    wn[i] = wn_next[i];
                }
                gn = gn_next;
            }
        }
        if (more) {
            if constexpr (STAGES == 3) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
        }
        b = (STAGES == 3) ? (b == 2u ? 0u : b + 1u) : (b ^ 1u);
    }
    if constexpr (STAGES == 3) {
        cp_async_wait<0>();
    }
    if constexpr (GU) {
        __syncthreads();
        // Reuse the pipeline after its last consumer. Up warps only read
        // from their paired gate warp, including on a partial final tile.
        float* gates = reinterpret_cast<float*>(gsm) + (warp/2)*NOCT*128 + lane*4;
        if (live && !(warp & 1u)) {
            #pragma unroll
            for (int o=0;o<NOCT;++o) for (int i=0;i<4;++i) gates[o*128+i] = acc[o][i];
        }
        __syncthreads();
        if (live && (warp & 1u)) {
            #pragma unroll
            for (int o = 0; o < NOCT; ++o) {
                const uint32_t ta = tok0 + static_cast<uint32_t>(o) * 8u + 2u * tig;
                const uint32_t tb = ta + 1u;
                const float sa = ta < a.n_tok ? loopy_ld_act(a.scale + ta) : 0.0f;
                const float sb = tb < a.n_tok ? loopy_ld_act(a.scale + tb) : 0.0f;
                float ma = 0.0f;
                float mb = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    const uint32_t tok = (i & 1) ? tb : ta;
                    if (tok >= a.n_tok) continue;
                    const uint32_t row = (local / 2u) * 16u + grp + (i >= 2 ? 8u : 0u);
                    const float sc = (i & 1) ? sb : sa;
                    const float gate = gates[o * 128 + i] * sc;
                    float v = gate * sigmoidf(gate) * (acc[o][i] * sc);
                    if (a.ygu_bf16 != 0u) {
                        const __nv_bfloat16 bv = __float2bfloat16_rn(v);
                        reinterpret_cast<__nv_bfloat16*>(a.out)[static_cast<uint64_t>(tok) * (a.out_stride >> 1) + row] = bv;
                        v = __bfloat162float(bv);
                    } else {
                        a.out[static_cast<uint64_t>(tok) * (a.out_stride >> 1) + row] = v;
                    }
                    const float av = fabsf(v);
                    if (i & 1) mb = fmaxf(mb, av);
                    else ma = fmaxf(ma, av);
                }
                if (a.amax != nullptr) {
                    ma = fmaxf(ma, __shfl_xor_sync(0xFFFFFFFFu, ma, 4));
                    ma = fmaxf(ma, __shfl_xor_sync(0xFFFFFFFFu, ma, 8));
                    ma = fmaxf(ma, __shfl_xor_sync(0xFFFFFFFFu, ma, 16));
                    mb = fmaxf(mb, __shfl_xor_sync(0xFFFFFFFFu, mb, 4));
                    mb = fmaxf(mb, __shfl_xor_sync(0xFFFFFFFFu, mb, 8));
                    mb = fmaxf(mb, __shfl_xor_sync(0xFFFFFFFFu, mb, 16));
                    if (grp == 0u) {
                        if (ta < a.n_tok) atomicMax(a.amax + ta, __float_as_uint(ma));
                        if (tb < a.n_tok) atomicMax(a.amax + tb, __float_as_uint(mb));
                    }
                }
            }
        }
        return;
    }
    if constexpr (!GU && NOCT <= 8) {
        if (a.head_best != nullptr) {
            __syncthreads();
            uint64_t* sm_best = reinterpret_cast<uint64_t*>(gsm);
            constexpr uint32_t kMaxT = 8u * NOCT;
            #pragma unroll
            for (uint32_t o = 0; o < NOCT; ++o) {
                const uint32_t ta = tok0 + o * 8u + 2u * tig;
                const uint32_t tb = ta + 1u;
                uint64_t ka = 0ull;
                uint64_t kb = 0ull;
                if (live) {
                    const uint32_t r0 = rt * 16u + grp;
                    const uint32_t r1 = r0 + 8u;
                    if (ta < a.n_tok) {
                        const float sc = loopy_ld_act(a.scale + ta);
                        ka = u64_max(pack_argmax_key(acc[o][0] * sc, r0), pack_argmax_key(acc[o][2] * sc, r1));
                    }
                    if (tb < a.n_tok) {
                        const float sc = loopy_ld_act(a.scale + tb);
                        kb = u64_max(pack_argmax_key(acc[o][1] * sc, r0), pack_argmax_key(acc[o][3] * sc, r1));
                    }
                }
                #pragma unroll
                for (int d = 4; d <= 16; d <<= 1) {
                    ka = u64_max(ka, static_cast<uint64_t>(__shfl_xor_sync(0xFFFFFFFFu, static_cast<unsigned long long>(ka), d)));
                    kb = u64_max(kb, static_cast<uint64_t>(__shfl_xor_sync(0xFFFFFFFFu, static_cast<unsigned long long>(kb), d)));
                }
                if (grp == 0u) {
                    sm_best[warp * kMaxT + o * 8u + 2u * tig] = ka;
                    sm_best[warp * kMaxT + o * 8u + 2u * tig + 1u] = kb;
                }
            }
            __syncthreads();
            for (uint32_t tc = threadIdx.x; tc < kMaxT; tc += static_cast<uint32_t>(WARPS) * 32u) {
                const uint32_t tok = tok0 + tc;
                if (tok < a.n_tok) {
                    uint64_t best = sm_best[tc];
                    for (uint32_t w = 1u; w < static_cast<uint32_t>(WARPS); ++w) {
                        best = u64_max(best, sm_best[w * kMaxT + tc]);
                    }
                    if (best != 0ull) {
                        atomic_max_u64_filtered(a.head_best + tok, best);
                    }
                }
            }
            return;
        }
    }
    if (!live) {
        return;
    }

    float* out = a.out + seg * a.out_seg_stride;
    #pragma unroll
    for (uint32_t o = 0; o < NOCT; ++o) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t tok = tok0 + o * 8u + 2u * tig + (i & 1);
            const uint32_t row = rt * 16u + grp + (i >= 2 ? 8u : 0u);
            if (tok < a.n_tok) {
                out[static_cast<uint64_t>(tok) * a.out_stride + row] = acc[o][i] * loopy_ld_act(a.scale + tok);
            }
        }
    }
}

#include "glimmer_gemm_v5.cuh"

// ---------------------------------------------------------------------------------------------
// Opt-in Blackwell precision experiment. Repack a single projection at a
// time to avoid holding a second model on the card. The same scale conventions
// and hardware encodings are used in inkling2_prefill_mm.cuh.
namespace glm_fp4 {
// Converts two floats (v0 low nibble, v1 high nibble) to packed e2m1x2 byte.
// On sm_120a this uses cvt.rn.satfinite.e2m1x2.f32 (v1 first, v0 second per PTX ISA / cuda_fp4.h).
__device__ __forceinline__ uint32_t pf_e2m1x2_code(float v0, float v1) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    unsigned short r;
    asm("{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, %2, %1; mov.b16 %0, {p, 0}; }" : "=h"(r) : "f"(v0), "f"(v1));
    uint32_t out = static_cast<uint32_t>(r) & 0xFFu;
    out &= 0x77u | (((out & 0x77u) + 0x77u) & 0x88u);
    return out;
#else
    __trap();
    return 0;
#endif
}

// Smallest UE4M3 code whose value is >= s (s > 0), capped at 448 (code 0x7E). 0 for s <= 0.
__device__ __forceinline__ uint32_t pf_ue4m3_up(float s) {
    if (!(s > 0.0f)) return 0u;
    if (s >= 448.0f) return 0x7Eu;
    if (s < 0.015625f) {
        // Subnormal codes hold m * 2^-9. s * 512 is exact.
        return static_cast<uint32_t>(ceilf(s * 512.0f));
    }
    const uint32_t b = __float_as_uint(s);
    int e = static_cast<int>((b >> 23) & 0xFFu) - 127;
    uint32_t m = ((b & 0x7FFFFFu) + 0xFFFFFu) >> 20;
    if (m == 8u) {
        m = 0u;
        ++e;
    }
    const uint32_t c = (static_cast<uint32_t>(e + 7) << 3) | m;
    return c > 0x7Eu ? 0x7Eu : c;
}

// Value of a UE4M3 code (the hardware decoding, twice GGML's).
__device__ __forceinline__ float pf_ue4m3_val(uint32_t c) {
    const uint32_t e = (c >> 3) & 0xFu;
    const uint32_t m = c & 7u;
    if (e == 0u) return static_cast<float>(m) * 0.001953125f;
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ void omma(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1, uint32_t sfa,
                                     uint32_t sfb) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
    (void)c;
    (void)a;
    (void)b0;
    (void)b1;
    (void)sfa;
    (void)sfb;
    __trap();
#endif
}

struct Block {
    uint32_t x[8], scales;
};
struct Args {
    GemmArgs a;
    Block *weights, *acts;
};

// Four lanes encode a 64-column row segment, one scale byte per lane.
template <bool WEIGHT>
__global__ void convert(Args p) {
    LOOPY_PDL_ENTRY();
    const GemmArgs& a = p.a;
    const uint32_t idx = blockIdx.x * 64 + threadIdx.x / 4, part = threadIdx.x % 4;
    const uint32_t row = idx / (a.n_groups * 4), group = (idx / 4) % a.n_groups;
    if (row >= (WEIGHT ? a.n_rt * 16 : a.n_tok)) return;
    const uint32_t offset = (idx % 4) * 64 + part * 16;
    const uint8_t* tile = a.tiles + (uint64_t(row / 16) * a.n_groups + group) * kTile;
    float v[16], peak = 0;
    for (int j = 0; j < 16; ++j) {
        const uint32_t k = offset + j;
        if (WEIGHT) {
            const uint32_t lane = (row % 8) * 4 + (k % 16) / 4;
            const uint32_t nib = 8 * ((row / 8) % 2) + 2 * (k % 4) + ((k / 16) % 2);
            const auto word = __ldg(reinterpret_cast<const unsigned long long*>(tile + lane * 64) + k / 32);
            const float2 sc = __ldg(reinterpret_cast<const float2*>(tile + 2048) + (row % 8) * 2 + (row / 8) % 2);
            v[j] = ((int((word >> (4 * nib)) & 15) - 8) * sc.x + sc.y) * 1024.f;
        } else {
            const uint32_t col = ((k % 16) / 4) * 64 + (k / 32) * 8 + ((k / 16) % 2) * 4 + k % 4;
            v[j] = float(loopy_ld_act(a.codes + uint64_t(row) * a.code_stride + group * 256 + col));
        }
        peak = fmaxf(peak, fabsf(v[j]));
    }
    const uint32_t sc = pf_ue4m3_up(peak / 6.f);
    const float inv = sc ? 1.f / pf_ue4m3_val(sc) : 0.f;
    Block& dst = (WEIGHT ? p.weights : p.acts)[idx];
    for (int h = 0; h < 2; ++h) {
        uint32_t word = 0;
        for (int j = 0; j < 8; j += 2) word |= pf_e2m1x2_code(v[8 * h + j] * inv, v[8 * h + j + 1] * inv) << (4 * j);
        dst.x[part * 2 + h] = word;
    }
    uint32_t bits = sc << (part * 8);
    bits |= __shfl_xor_sync(__activemask(), bits, 1);
    bits |= __shfl_xor_sync(__activemask(), bits, 2);
    if (!part) dst.scales = bits;
}

__global__ void product(Args p) {
    LOOPY_PDL_ENTRY();
    const GemmArgs& a = p.a;
    const uint32_t rt = blockIdx.x * 8 + threadIdx.x / 32;
    if (rt >= a.n_rt) return;
    const uint32_t g = threadIdx.x % 32 / 4, lane = threadIdx.x % 4, k = a.n_groups * 4;
    const uint32_t row = rt * 16 + g;
    float acc[8][4] = {};
    for (uint32_t z = 0; z < k; ++z) {
        const Block& x = p.weights[row * k + z];
        const Block& y = p.weights[(row + 8) * k + z];
        const uint32_t w[4] = {x.x[lane], y.x[lane], x.x[lane + 4], y.x[lane + 4]};
        for (int j = 0; j < 8; ++j) {
            const Block& b = p.acts[min(blockIdx.y * 64 + j * 8 + g, a.n_tok - 1) * k + z];
            omma(acc[j], w, b.x[lane], b.x[lane + 4], (lane & 1) ? y.scales : x.scales, b.scales);
        }
    }
    for (int j = 0; j < 8; ++j)
        for (int i = 0; i < 4; ++i) {
            const uint32_t t = blockIdx.y * 64 + j * 8 + lane * 2 + (i & 1);
            if (t < a.n_tok)
                a.out[uint64_t(t) * a.out_stride + row + (i / 2) * 8] =
                    acc[j][i] * (loopy_ld_act(a.scale + t) / 1024.f);
        }
}
}  // namespace glm_fp4

// Attention
// ---------------------------------------------------------------------------------------------

// Loads `epl` elements of a head vector for one lane.
__device__ __forceinline__ void head_load(
    const float* y, uint64_t seg_stride, uint32_t n_seg, uint64_t at, uint32_t epl, float v[4]
) {
    for (uint32_t j = 0; j < 4u; ++j) {
        v[j] = j < epl ? ld_parts(y, seg_stride, n_seg, at + j) : 0.0f;
    }
}

// Per-head RMS norm with weights, then RoPE at `pos`. Runs on a whole warp: lane L holds
// elements L * epl .. L * epl + epl - 1 of the head. `freq` null skips RoPE. neox 0 rotates
// pairs (2 i, 2 i + 1), neox 1 rotates pairs (i, i + head_dim / 2).
__device__ __forceinline__ void head_norm_rope(
    float v[4], uint32_t epl, uint32_t lane, uint32_t head_dim, const float* gamma, float eps,
    const float* freq, uint32_t pos, uint32_t neox
) {
    float ss = 0.0f;
    for (uint32_t j = 0; j < epl; ++j) {
        ss += v[j] * v[j];
    }
    ss = warp_sum(ss);
    const float inv = 1.0f / sqrtf(ss / static_cast<float>(head_dim) + eps);
    for (uint32_t j = 0; j < epl; ++j) {
        v[j] = v[j] * inv * __ldg(gamma + lane * epl + j);
    }
    if (freq == nullptr) {
        return;
    }
    const float pf = static_cast<float>(pos);
    if (neox == 0u) {
        for (uint32_t jj = 0; jj < epl / 2u; ++jj) {
            float sn;
            float cs;
            sincosf(pf * __ldg(freq + lane * (epl / 2u) + jj), &sn, &cs);
            const float x0 = v[2u * jj];
            const float x1 = v[2u * jj + 1u];
            v[2u * jj] = x0 * cs - x1 * sn;
            v[2u * jj + 1u] = x0 * sn + x1 * cs;
        }
    } else {
        for (uint32_t j = 0; j < epl; ++j) {
            const float other = __shfl_xor_sync(0xFFFFFFFFu, v[j], 16);
            float sn;
            float cs;
            sincosf(pf * __ldg(freq + (lane & 15u) * epl + j), &sn, &cs);
            v[j] = lane < 16u ? v[j] * cs - other * sn : other * sn + v[j] * cs;
        }
    }
}

struct KvArgs {
    const GlmStep* st;
    const float* y;        // matmul output holding the K and V rows
    const float* k_norm;   // [head_dim]
    const float* freq;     // [head_dim / 2] or null
    __half* kv_k;          // [cap][n_kv_heads * head_dim]
    __half* kv_v;
    uint64_t y_seg_stride;
    uint32_t y_seg;
    uint32_t y_stride;
    uint32_t k_off;
    uint32_t v_off;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t neox;
    uint32_t mma;          // 1 = the fragment layout glm_attn_mma_kernel reads
    float eps;
    // Tree pass: rows go to the node buffers instead of the cache, see GlmTree.
    const GlmTree* tree;
    __half* node_k;        // [node][n_kv_heads][head_dim], dims in the cache's K order
    __half* node_v;        // [node][n_kv_heads][head_dim], dims in order
    // Multi-user batching: stride in __half elements between slots (0 when max_batch == 1).
    uint64_t kv_slot_stride;
    const GlmBatch* batch;
};

// Fragment layout of the target's cache (mma = 1). It holds the same f16 values as the plain
// rows, placed where the tensor-core attention loads them with one 8-byte read per MMA:
//   K, key j: dims of every block of 16 in the order 0 1 8 9 2 3 10 11 4 5 12 13 6 7 14 15.
//   V, tile of 16 keys j / 16: [dim][16 keys], the keys of a dim in that same order.
__device__ __forceinline__ uint32_t frag16(uint32_t r) {
    return ((r & 7u) >> 1) * 4u + (r >> 3) * 2u + (r & 1u);
}

// One warp per (KV head, token): normalized, rotated K and raw V as f16 cache rows.
__device__ __forceinline__ void write_kv(const KvArgs& a, uint32_t c, uint32_t t) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t hd = a.head_dim;
    const uint32_t epl = hd / 32u;
    const uint32_t slot = a.batch != nullptr ? loopy_ld_act(&a.batch->slot[t]) : loopy_ld_act(&a.st->slot0);
    const uint32_t pos = a.batch != nullptr
        ? loopy_ld_act(&a.batch->pos[t])
        : (loopy_ld_act(&a.st->pos0) + (a.tree != nullptr ? loopy_ld_act(&a.tree->depth[t]) : t));
    __half* const kv_k = a.kv_k + static_cast<uint64_t>(slot) * a.kv_slot_stride;
    __half* const kv_v = a.kv_v + static_cast<uint64_t>(slot) * a.kv_slot_stride;
    const uint64_t row = static_cast<uint64_t>(pos) * a.n_kv_heads * hd + c * hd + lane * epl;
    const uint64_t at = static_cast<uint64_t>(t) * a.y_stride + c * hd + lane * epl;
    float k[4];
    float v[4];
    head_load(a.y, a.y_seg_stride, a.y_seg, at + a.k_off, epl, k);
    head_norm_rope(k, epl, lane, hd, a.k_norm, a.eps, a.freq, pos, a.neox);
    head_load(a.y, a.y_seg_stride, a.y_seg, at + a.v_off, epl, v);
    if (a.tree != nullptr) {
        const uint64_t nrow = (static_cast<uint64_t>(t) * a.n_kv_heads + c) * hd;
        for (uint32_t j = 0; j < epl; ++j) {
            const uint32_t e = lane * epl + j;
            a.node_k[nrow + (e & ~15u) + frag16(e & 15u)] = __float2half_rn(k[j]);
            a.node_v[nrow + e] = __float2half_rn(v[j]);
        }
        return;
    }
    if (a.mma != 0u) {
        const uint64_t krow = (static_cast<uint64_t>(pos) * a.n_kv_heads + c) * hd;
        const uint64_t vtile = (static_cast<uint64_t>(pos / 16u) * a.n_kv_heads + c) * hd * 16u;
        const uint32_t vslot = frag16(pos & 15u);
        for (uint32_t j = 0; j < epl; ++j) {
            const uint32_t e = lane * epl + j;
            kv_k[krow + (e & ~15u) + frag16(e & 15u)] = __float2half_rn(k[j]);
            kv_v[vtile + e * 16u + vslot] = __float2half_rn(v[j]);
        }
        return;
    }
    for (uint32_t j = 0; j < epl; ++j) {
        kv_k[row + j] = __float2half_rn(k[j]);
        kv_v[row + j] = __float2half_rn(v[j]);
    }
}

__global__ void __launch_bounds__(32) glm_kv_kernel(KvArgs a) {
    LOOPY_PDL_ENTRY();
    write_kv(a, blockIdx.x, blockIdx.y);
}

// ---- tensor-core attention of the target ----

__device__ __forceinline__ void mma_f16(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_bf16(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t f32_to_tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void mma_tf32(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    return static_cast<uint32_t>(__half_as_ushort(__float2half_rn(lo)))
        | (static_cast<uint32_t>(__half_as_ushort(__float2half_rn(hi))) << 16);
}

__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
    return static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(lo)))
        | (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(hi))) << 16);
}

__device__ __forceinline__ uint32_t h2_to_bf2(uint32_t h2) {
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    return pack_bf2(f.x, f.y);
}

// x as an f16 high part and an f16 low part: hi + lo keeps about 22 bits of x.
__device__ __forceinline__ void split_h(float x, float& hi, float& lo) {
    hi = __half2float(__float2half_rn(x));
    lo = x - hi;
}

struct AttnMmaArgs {
    KvArgs append;
    bool prefill;
    const GlmStep* st;
    const float* y;         // matmul output holding the Q rows
    const float* q_norm;    // [head_dim]
    const float* freq;      // [head_dim / 2] or null
    const __half* kv_k;     // fragment layout, see glm_kv_kernel
    const __half* kv_v;
    float* part;            // [token group][KV head][slice][16 * head_dim + 32]
    uint64_t y_seg_stride;
    uint32_t y_seg;
    uint32_t y_stride;
    uint32_t q_off;
    uint32_t n_tok;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;      // 64 or 128
    uint32_t window;        // 0 = every key, else keys at distance < window
    uint32_t causal;        // 1 = keys up to the query, 0 = keys up to the end of the pass
    uint32_t neox;
    uint32_t tpc;           // tokens per CTA
    uint32_t n_slice;
    uint32_t spc;           // slices per CTA
    float eps;
    float kq_scale;
    // Tree pass (tpc must be 1), see GlmTree and glm_kv_kernel.
    const GlmTree* tree;
    bool direct;
    bool fast;
    uint32_t prec;          // 0=hi+lo FP16, 1=1-pass FP16, 2=TF32, 3=BF16, 4=QK:hi+lo FP16 + PV:BF16
    float* single_out;
    uint32_t gate;
    const __half* node_k;
    const __half* node_v;
    uint32_t* q_amax;       // [n_tok] optional atomicMax target for FAST single-slice drafter attention
    // Multi-user batching (tpc must be 1 when batch != nullptr).
    uint64_t kv_slot_stride;
    const GlmBatch* batch;
};

constexpr uint32_t kAttnWarps = 8;
constexpr uint32_t kAttnQf = 8u * 32u * 4u;  // words of one Q fragment plane
constexpr size_t kAttnSmem = (2u * kAttnQf) * sizeof(uint32_t) + (16u * 128u + 2u * kAttnWarps * 16u) * sizeof(float);

// Extra shared memory of a tree pass: the key tiles that hold the pass positions, K and V.
constexpr uint32_t kTreeTiles = (kTreeDepth + 30u) / 16u;
__host__ __forceinline__ size_t attn_tree_smem(uint32_t head_dim) {
    return 2u * kTreeTiles * 16u * head_dim * sizeof(__half);
}

// Key slot of a V tile back to the key's index in the tile (inverse of frag16).
__device__ __forceinline__ uint32_t frag16_inv(uint32_t s) {
    return ((s >> 1) & 1u) * 8u + (s >> 2) * 2u + (s & 1u);
}

// Floats of one slice's partial result: the 16 x head_dim weighted value sums, then the 16 row
// maxima and the 16 row sums.
__device__ __host__ __forceinline__ uint32_t attn_part_stride(uint32_t head_dim) {
    return 16u * head_dim + 32u;
}

// Attention on tensor cores. A CTA owns one KV head, `tpc` tokens and one slice of their keys;
// the 16 rows of its MMAs are (token, query head of the KV head) pairs: the heads of one token
// for the target, 4 heads of 4 tokens for the drafter. Keys are read in tiles of 16. The tiles
// of the CTA's tokens are cut into n_slice * 8 contiguous runs, one per warp of every slice.
// A warp keeps a running softmax over its run (max m, sum l and the 16 x head_dim weighted
// value sum in registers), the eight runs of a slice are merged in warp order and written to
// `part`; glm_attn_merge_kernel then merges the slices in order. With one token per CTA the
// cut depends only on the token's position, so it gets the same bits in every pass shape.
//   S = Q K^T: Q is split in f16 hi + lo parts, K is f16, f32 accumulate.
//   O += P V: P is split in f16 hi + lo parts, V is f16, f32 accumulate.
// A CTA runs `spc` slices one after the other. With few CTAs (STAGE) the kernel is all memory
// latency, so a tile's V and the next tile's K are asked for before the tile's scores are
// computed; with many CTAs that costs registers and the second CTA of an SM instead.
//
// Tree pass: the token stands at pos0 + depth and its keys from pos0 on are its ancestors. The
// (at most two) tiles that hold those positions are built in shared memory: the committed keys
// of the first tile from the cache, the ancestors from the node buffers, each in the slot its
// position has. The tile loop reads these two tiles from shared memory and is otherwise
// unchanged, so the sums run in the order plain decoding at that position uses.
// PREC: 0=hi+lo FP16 (22-bit exact), 1=1-pass FP16, 2=TF32 m16n8k8, 3=BF16 m16n8k16, 4=QK:hi+lo FP16 + PV:BF16.
template <int HD, bool STAGE, int PREC, bool DIRECT, bool APPEND, bool PDL = false>
__global__ void __launch_bounds__(256, STAGE ? 1 : 2) glm_attn_mma_kernel(AttnMmaArgs a) {
    extern __shared__ __align__(16) uint32_t smu[];
    uint32_t* qf = smu;                                              // [hi, lo][step][lane][4]
    float* tot = reinterpret_cast<float*>(smu + 2u * kAttnQf);       // [16][128]
    float* mrow = tot + 16u * 128u;                                  // [warp][16]
    float* lrow = mrow + kAttnWarps * 16u;                           // [warp][16]
    __half* sk = reinterpret_cast<__half*>(lrow + kAttnWarps * 16u); // tree: [kTreeTiles * 16 keys][HD]
    __half* sv = sk + (kTreeTiles * 16u) * HD;                       // tree: [kTreeTiles tiles][HD][16]
    LOOPY_PDL_ENTRY_IF(PDL);
    const uint32_t c = blockIdx.x;
    const uint32_t tg = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    constexpr uint32_t hd = HD;
    constexpr uint32_t epl = HD / 32u;
    constexpr uint32_t n_step = HD / 16u;
    constexpr uint32_t n_oct = HD / 8u;
    const uint32_t group = a.n_heads / a.n_kv_heads;
    const uint32_t rows = group * a.tpc;
    const uint32_t pos0 = loopy_ld_act(&a.st->pos0);
    const uint32_t t0 = tg * a.tpc;
    const uint32_t t_hi = min(t0 + a.tpc, a.n_tok) - 1u;
    const uint32_t p_end = pos0 + a.n_tok - 1u;
    const bool batched = a.batch != nullptr;
    const uint32_t kv_slot = batched ? loopy_ld_act(&a.batch->slot[t0]) : loopy_ld_act(&a.st->slot0);
    const uint32_t bpos = batched ? loopy_ld_act(&a.batch->pos[t0]) : 0u;
    const __half* const kv_k = a.kv_k + static_cast<uint64_t>(kv_slot) * a.kv_slot_stride;
    const __half* const kv_v = a.kv_v + static_cast<uint64_t>(kv_slot) * a.kv_slot_stride;
    const bool tree = !APPEND && !batched && a.tree != nullptr;
    const uint32_t dep = tree ? loopy_ld_act(&a.tree->depth[t0]) : 0u;
    // With one new linear token only the final slice can consume the last tile.
    // Its first warp writes the row before the existing CTA barrier.
    if (APPEND && blockIdx.z + 1 == gridDim.z && warp == 0) write_kv(a.append, c, 0);
    // First tile read from shared memory.
    const uint32_t tile_sm = tree ? pos0 / 16u : 0xFFFFFFFFu;

    // Keys [first, last] of a row; a row without a token gets none.
    const auto range = [&](uint32_t r, uint32_t& first, uint32_t& last) {
        const uint32_t t = t0 + r / group;
        if (r >= rows || t >= a.n_tok) {
            first = 1u;
            last = 0u;
            return;
        }
        const uint32_t p = batched ? bpos : (tree ? pos0 + dep : pos0 + t);
        first = a.window != 0u && p + 1u > a.window ? p + 1u - a.window : 0u;
        last = (batched || a.causal != 0u) ? p : p_end;
    };
    uint32_t fa, la, fb, lb;
    range(grp, fa, la);
    range(grp + 8u, fb, lb);

    // The CTA's tiles, from the first key of its first token to the last key of its last.
    const uint32_t p_lo = batched ? bpos : (tree ? pos0 + dep : pos0 + t0);
    const uint32_t kmin = a.window != 0u && p_lo + 1u > a.window ? p_lo + 1u - a.window : 0u;
    const uint32_t kmax = (batched || tree) ? p_lo : (a.causal != 0u ? pos0 + t_hi : p_end);
    const uint32_t t_first = kmin / 16u;
    const uint32_t n_tiles = kmax / 16u - t_first + 1u;
    const uint32_t n_runs = a.n_slice * kAttnWarps;
    const uint32_t sl_first = blockIdx.z * a.spc;
    const uint32_t sl_end = min(a.n_slice, sl_first + a.spc);
    const uint32_t run1_max = t_first + static_cast<uint32_t>(static_cast<uint64_t>(sl_end * kAttnWarps) * n_tiles / n_runs);
    const uint32_t n_old = pos0 & 15u;
    const uint32_t n_tree_tiles = tree ? ((n_old + dep) / 16u + 1u) : 0u;
    const bool need_sm = tree && !DIRECT && (run1_max > tile_sm);
    typedef unsigned long long u64;
    const uint64_t k_oct = static_cast<uint64_t>(8u) * a.n_kv_heads * hd;
    // Query fragments. Rows without a token stay zero.
    constexpr uint32_t kQfWords = (PREC == 1 || PREC == 3) ? kAttnQf : (2u * kAttnQf);
    for (uint32_t i = threadIdx.x; i < kQfWords; i += 256u) {
        qf[i] = 0u;
    }
    if (need_sm) {
        // Committed keys of the first tile; every other slot up to n_tree_tiles is zero.
        const __half zero = __float2half_rn(0.0f);
        const uint32_t sm_elems = n_tree_tiles * 16u * HD;
        for (uint32_t i = threadIdx.x; i < sm_elems; i += 256u) {
            const uint32_t lk = i / HD;
            const uint32_t e = i - lk * HD;
            sk[i] = lk < n_old
                ? loopy_ld_act(kv_k + (static_cast<uint64_t>(tile_sm * 16u + lk) * a.n_kv_heads + c) * hd + e)
                : zero;
        }
        for (uint32_t i = threadIdx.x; i < sm_elems; i += 256u) {
            sv[i] = i < 16u * HD && frag16_inv(i & 15u) < n_old
                ? loopy_ld_act(kv_v + (static_cast<uint64_t>(tile_sm) * a.n_kv_heads + c) * hd * 16u + i)
                : zero;
        }
    }
    __syncthreads();
    if (need_sm) {
        // The token's ancestors and itself, each at the slot of its position.
        for (uint32_t i = threadIdx.x; i < (dep + 1u) * HD; i += 256u) {
            const uint32_t j = i / HD;
            const uint32_t e = i - j * HD;
            const uint32_t node = loopy_ld_act(&a.tree->anc[t0][j]);
            const uint64_t nrow = (static_cast<uint64_t>(node) * a.n_kv_heads + c) * hd;
            const uint32_t lk = n_old + j;
            sk[lk * HD + e] = loopy_ld_act(a.node_k + nrow + e);
            sv[(lk / 16u) * 16u * HD + e * 16u + frag16(lk & 15u)] = loopy_ld_act(a.node_v + nrow + e);
        }
    }
    for (uint32_t r = warp; r < rows; r += kAttnWarps) {
        const uint32_t t = t0 + r / group;
        if (t >= a.n_tok) {
            continue;
        }
        float qv[4];
        head_load(a.y, a.y_seg_stride, a.y_seg,
                  static_cast<uint64_t>(t) * a.y_stride + a.q_off + (c * group + r % group) * hd + lane * epl, epl, qv);
        head_norm_rope(qv, epl, lane, hd, a.q_norm, a.eps, a.freq, batched ? bpos : (tree ? pos0 + dep : pos0 + t), a.neox);
        for (uint32_t jj = 0; jj < epl; jj += 2u) {
            const uint32_t e = lane * epl + jj;
            const uint32_t er = e & 15u;
            const uint32_t slot = (((e >> 4) * 8u + (r & 7u)) * 4u + ((er & 7u) >> 1)) * 4u + (r >> 3) + 2u * (er >> 3);
            if constexpr (PREC == 1) {
                qf[slot] = pack_h2(qv[jj], qv[jj + 1u]);
            } else if constexpr (PREC == 2) {
                // Even/odd split matches frag16's 4-half layout with zero shuffles in m16n8k8 TF32.
                qf[slot] = f32_to_tf32(qv[jj]);
                qf[kAttnQf + slot] = f32_to_tf32(qv[jj + 1u]);
            } else if constexpr (PREC == 3) {
                qf[slot] = pack_bf2(qv[jj], qv[jj + 1u]);
            } else {
                float h0, l0, h1, l1;
                split_h(qv[jj], h0, l0);
                split_h(qv[jj + 1u], h1, l1);
                qf[slot] = pack_h2(h0, h1);
                qf[kAttnQf + slot] = pack_h2(l0, l1);
            }
        }
    }
    __syncthreads();

    // K of step `st`: keys grp (h = 0) and grp + 8 (h = 1) of the tile.
    const auto k_at = [&](uint32_t tile, uint32_t st, uint32_t h) -> u64 {
        if (tile >= tile_sm && DIRECT) {
            const uint32_t pos = tile * 16u + grp + h * 8u;
            if (pos > pos0 + dep) return 0;
            if (pos >= pos0) {
                const uint32_t node = loopy_ld_act(&a.tree->anc[t0][pos - pos0]);
                return loopy_ld_act(reinterpret_cast<const u64*>(a.node_k + (uint64_t(node)*a.n_kv_heads+c)*HD + tig*4u + st*16u));
            }
        }
        if (tile >= tile_sm && !DIRECT) {
            return *reinterpret_cast<const u64*>(sk + ((tile - tile_sm) * 16u + grp + h * 8u) * HD + tig * 4u + st * 16u);
        }
        const __half* k0 = kv_k + (static_cast<uint64_t>(tile * 16u + grp) * a.n_kv_heads + c) * hd + tig * 4u;
        return loopy_ld_act(reinterpret_cast<const u64*>(k0 + h * k_oct + st * 16u));
    };
    const auto load_k = [&](uint32_t tile, u64 k[HD / 16][2]) {
        for (uint32_t st = 0; st < n_step; ++st) {
            k[st][0] = k_at(tile, st, 0u);
            k[st][1] = k_at(tile, st, 1u);
        }
    };
    const auto load_v = [&](uint32_t tile, uint32_t oc) -> u64 {
        if (tile >= tile_sm && DIRECT) {
            u64 word = 0;
            for (uint32_t j = 0; j < 4; ++j) {
                const uint32_t slot = tig * 4u + j;
                const uint32_t pos = tile * 16u + frag16_inv(slot);
                const uint32_t e = grp + oc * 8u;
                if (pos > pos0 + dep) continue;
                const __half* src;
                if (pos < pos0) src = kv_v + ((uint64_t(tile)*a.n_kv_heads+c)*HD+e)*16u + slot;
                else {
                    const uint32_t node = loopy_ld_act(&a.tree->anc[t0][pos-pos0]);
                    src = a.node_v + (uint64_t(node)*a.n_kv_heads+c)*HD + e;
                }
                word |= u64(loopy_ld_act(reinterpret_cast<const uint16_t*>(src))) << (16u*j);
            }
            return word;
        }
        if (tile >= tile_sm && !DIRECT) {
            return *reinterpret_cast<const u64*>(sv + (tile - tile_sm) * 16u * HD + grp * 16u + tig * 4u + oc * 128u);
        }
        const __half* vt = kv_v + (static_cast<uint64_t>(tile) * a.n_kv_heads + c) * hd * 16u + grp * 16u + tig * 4u;
        return loopy_ld_act(reinterpret_cast<const u64*>(vt + oc * 128u));
    };

    for (uint32_t sl = sl_first; sl < sl_end; ++sl) {
    const uint32_t ri = sl * kAttnWarps + warp;
    const uint32_t run0 = t_first + static_cast<uint32_t>(static_cast<uint64_t>(ri) * n_tiles / n_runs);
    const uint32_t run1 = t_first + static_cast<uint32_t>(static_cast<uint64_t>(ri + 1u) * n_tiles / n_runs);
    float o[HD / 8][4];
    for (uint32_t i = 0; i < n_oct; ++i) {
        o[i][0] = 0.0f; o[i][1] = 0.0f; o[i][2] = 0.0f; o[i][3] = 0.0f;
    }
    float m0 = -INFINITY;  // running max of row grp
    float m1 = -INFINITY;  // running max of row grp + 8
    float l0 = 0.0f;       // this lane's part of the row sums
    float l1 = 0.0f;
    u64 kc[HD / 16][2];
    if (STAGE && run0 < run1) {
        load_k(run0, kc);
    }
    for (uint32_t tile = run0; tile < run1; ++tile) {
        u64 vv[HD / 8];
        u64 kn[HD / 16][2];
        if (STAGE) {
            for (uint32_t oc = 0; oc < n_oct; ++oc) {
                vv[oc] = load_v(tile, oc);
            }
            if (tile + 1u < run1) {
                load_k(tile + 1u, kn);
            }
        }
        // Scores of 16 rows against 16 keys: sc[octet][i], i < 2 is row grp, i >= 2 is row
        // grp + 8, even i is key 2 tig of the octet, odd i is key 2 tig + 1.
        float sc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        for (uint32_t st = 0; st < n_step; ++st) {
            const uint4 ah = *reinterpret_cast<const uint4*>(qf + (st * 32u + lane) * 4u);
            const u64 b0 = STAGE ? kc[st][0] : k_at(tile, st, 0u);
            const u64 b1 = STAGE ? kc[st][1] : k_at(tile, st, 1u);
            if constexpr (PREC == 2) {
                const uint4 ao = *reinterpret_cast<const uint4*>(qf + kAttnQf + (st * 32u + lane) * 4u);
                const uint32_t b0_lo_u = static_cast<uint32_t>(b0);
                const uint32_t b0_hi_u = static_cast<uint32_t>(b0 >> 32);
                const float2 k0_lo = __half22float2(*reinterpret_cast<const __half2*>(&b0_lo_u));
                const float2 k0_hi = __half22float2(*reinterpret_cast<const __half2*>(&b0_hi_u));
                mma_tf32(sc[0], ah.x, ah.y, ah.z, ah.w, __float_as_uint(k0_lo.x), __float_as_uint(k0_hi.x));
                mma_tf32(sc[0], ao.x, ao.y, ao.z, ao.w, __float_as_uint(k0_lo.y), __float_as_uint(k0_hi.y));
                const uint32_t b1_lo_u = static_cast<uint32_t>(b1);
                const uint32_t b1_hi_u = static_cast<uint32_t>(b1 >> 32);
                const float2 k1_lo = __half22float2(*reinterpret_cast<const __half2*>(&b1_lo_u));
                const float2 k1_hi = __half22float2(*reinterpret_cast<const __half2*>(&b1_hi_u));
                mma_tf32(sc[1], ah.x, ah.y, ah.z, ah.w, __float_as_uint(k1_lo.x), __float_as_uint(k1_hi.x));
                mma_tf32(sc[1], ao.x, ao.y, ao.z, ao.w, __float_as_uint(k1_lo.y), __float_as_uint(k1_hi.y));
            } else if constexpr (PREC == 3) {
                mma_bf16(sc[0], ah.x, ah.y, ah.z, ah.w, h2_to_bf2(static_cast<uint32_t>(b0)), h2_to_bf2(static_cast<uint32_t>(b0 >> 32)));
                mma_bf16(sc[1], ah.x, ah.y, ah.z, ah.w, h2_to_bf2(static_cast<uint32_t>(b1)), h2_to_bf2(static_cast<uint32_t>(b1 >> 32)));
            } else {
                mma_f16(sc[0], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b0), static_cast<uint32_t>(b0 >> 32));
                mma_f16(sc[1], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b1), static_cast<uint32_t>(b1 >> 32));
                if constexpr (PREC == 0 || PREC == 4) {
                    const uint4 al = *reinterpret_cast<const uint4*>(qf + kAttnQf + (st * 32u + lane) * 4u);
                    mma_f16(sc[0], al.x, al.y, al.z, al.w, static_cast<uint32_t>(b0), static_cast<uint32_t>(b0 >> 32));
                    mma_f16(sc[1], al.x, al.y, al.z, al.w, static_cast<uint32_t>(b1), static_cast<uint32_t>(b1 >> 32));
                }
            }
        }
        float t0m = -INFINITY;
        float t1m = -INFINITY;
        for (uint32_t oc = 0; oc < 2u; ++oc) {
            for (uint32_t i = 0; i < 4u; ++i) {
                const uint32_t key = tile * 16u + oc * 8u + 2u * tig + (i & 1u);
                const bool in = i < 2u ? key >= fa && key <= la : key >= fb && key <= lb;
                const float v = in ? sc[oc][i] * a.kq_scale : -INFINITY;
                sc[oc][i] = v;
                if (i < 2u) {
                    t0m = fmaxf(t0m, v);
                } else {
                    t1m = fmaxf(t1m, v);
                }
            }
        }
        t0m = fmaxf(t0m, __shfl_xor_sync(0xFFFFFFFFu, t0m, 1));
        t0m = fmaxf(t0m, __shfl_xor_sync(0xFFFFFFFFu, t0m, 2));
        t1m = fmaxf(t1m, __shfl_xor_sync(0xFFFFFFFFu, t1m, 1));
        t1m = fmaxf(t1m, __shfl_xor_sync(0xFFFFFFFFu, t1m, 2));
        const float n0 = fmaxf(m0, t0m);
        const float n1 = fmaxf(m1, t1m);
        // A larger maximum rescales what the run has summed so far.
        if (n0 != m0 || n1 != m1) {
            const float f0 = n0 != m0 ? expf(m0 - n0) : 1.0f;
            const float f1 = n1 != m1 ? expf(m1 - n1) : 1.0f;
            for (uint32_t oc = 0; oc < n_oct; ++oc) {
                o[oc][0] *= f0; o[oc][1] *= f0; o[oc][2] *= f1; o[oc][3] *= f1;
            }
            l0 *= f0;
            l1 *= f1;
            m0 = n0;
            m1 = n1;
        }
        uint32_t ph[4];
        uint32_t pl[4];
        for (uint32_t oc = 0; oc < 2u; ++oc) {
            float pr[4];
            for (uint32_t i = 0; i < 4u; ++i) {
                const float mx = i < 2u ? m0 : m1;
                pr[i] = sc[oc][i] == -INFINITY ? 0.0f : expf(sc[oc][i] - mx);
            }
            l0 += pr[0];
            l0 += pr[1];
            l1 += pr[2];
            l1 += pr[3];
            if constexpr (PREC == 1) {
                ph[oc * 2u] = pack_h2(pr[0], pr[1]);
                ph[oc * 2u + 1u] = pack_h2(pr[2], pr[3]);
            } else if constexpr (PREC == 2) {
                // ph = even-key TF32 (pr[0], pr[2]), pl = odd-key TF32 (pr[1], pr[3]).
                ph[oc * 2u] = f32_to_tf32(pr[0]);
                ph[oc * 2u + 1u] = f32_to_tf32(pr[2]);
                pl[oc * 2u] = f32_to_tf32(pr[1]);
                pl[oc * 2u + 1u] = f32_to_tf32(pr[3]);
            } else if constexpr (PREC == 3 || PREC == 4) {
                // Full 8-bit FP32 exponent preserves small softmax tail weights without subnormal loss.
                ph[oc * 2u] = pack_bf2(pr[0], pr[1]);
                ph[oc * 2u + 1u] = pack_bf2(pr[2], pr[3]);
            } else {
                float h[4];
                float lw[4];
                for (uint32_t i = 0; i < 4u; ++i) {
                    split_h(pr[i], h[i], lw[i]);
                }
                ph[oc * 2u] = pack_h2(h[0], h[1]);
                ph[oc * 2u + 1u] = pack_h2(h[2], h[3]);
                pl[oc * 2u] = pack_h2(lw[0], lw[1]);
                pl[oc * 2u + 1u] = pack_h2(lw[2], lw[3]);
            }
        }
        for (uint32_t oc = 0; oc < n_oct; ++oc) {
            const u64 b = STAGE ? vv[oc] : load_v(tile, oc);
            if constexpr (PREC == 2) {
                const uint32_t b_lo_u = static_cast<uint32_t>(b);
                const uint32_t b_hi_u = static_cast<uint32_t>(b >> 32);
                const float2 v_lo = __half22float2(*reinterpret_cast<const __half2*>(&b_lo_u));
                const float2 v_hi = __half22float2(*reinterpret_cast<const __half2*>(&b_hi_u));
                mma_tf32(o[oc], ph[0], ph[1], ph[2], ph[3], __float_as_uint(v_lo.x), __float_as_uint(v_hi.x));
                mma_tf32(o[oc], pl[0], pl[1], pl[2], pl[3], __float_as_uint(v_lo.y), __float_as_uint(v_hi.y));
            } else if constexpr (PREC == 3 || PREC == 4) {
                mma_bf16(o[oc], ph[0], ph[1], ph[2], ph[3], h2_to_bf2(static_cast<uint32_t>(b)), h2_to_bf2(static_cast<uint32_t>(b >> 32)));
            } else {
                mma_f16(o[oc], ph[0], ph[1], ph[2], ph[3], static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32));
                if constexpr (PREC == 0) {
                    mma_f16(o[oc], pl[0], pl[1], pl[2], pl[3], static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32));
                }
            }
        }
        if (STAGE) {
            for (uint32_t st = 0; st < n_step; ++st) {
                kc[st][0] = kn[st][0];
                kc[st][1] = kn[st][1];
            }
        }
    }

    // Row sums of the run: the four lanes of a row add up.
    l0 = l0 + __shfl_xor_sync(0xFFFFFFFFu, l0, 1);
    l0 = l0 + __shfl_xor_sync(0xFFFFFFFFu, l0, 2);
    l1 = l1 + __shfl_xor_sync(0xFFFFFFFFu, l1, 1);
    l1 = l1 + __shfl_xor_sync(0xFFFFFFFFu, l1, 2);
    if (tig == 0u) {
        mrow[warp * 16u + grp] = m0;
        mrow[warp * 16u + grp + 8u] = m1;
        lrow[warp * 16u + grp] = l0;
        lrow[warp * 16u + grp + 8u] = l1;
    }
    __syncthreads();

    // Merge the runs in warp order: weights exp(m_w - m).
    float g0 = -INFINITY;
    float g1 = -INFINITY;
    for (uint32_t w = 0; w < kAttnWarps; ++w) {
        g0 = fmaxf(g0, mrow[w * 16u + grp]);
        g1 = fmaxf(g1, mrow[w * 16u + grp + 8u]);
    }
    const float f0 = m0 == g0 ? 1.0f : expf(m0 - g0);
    const float f1 = m1 == g1 ? 1.0f : expf(m1 - g1);

    for (uint32_t w = 0; w < kAttnWarps; ++w) {
        if (warp == w) {
            for (uint32_t oc = 0; oc < n_oct; ++oc) {
                for (uint32_t i = 0; i < 4u; ++i) {
                    const uint32_t at = (grp + (i >> 1) * 8u) * 128u + oc * 8u + 2u * tig + (i & 1u);
                    const float v = o[oc][i] * (i < 2u ? f0 : f1);
                    tot[at] = w == 0u ? v : tot[at] + v;
                }
            }
        }
        __syncthreads();
    }

    // A single slice already owns the final numerator. Finish the gate + q_amax here
    // for ALL precision modes (exact hi+lo FP16, TF32, and FAST), eliminating attn_merge
    // and partial-buffer DRAM traffic without adding live registers to the tile loop.
    if (a.n_slice == 1u && a.single_out != nullptr) {
        float mx_cta = 0.0f;
        for (uint32_t i = threadIdx.x; i < rows * n_oct; i += 256u) {
            const uint32_t row = i / n_oct;
            const uint32_t t = t0 + row / group;
            if (t >= a.n_tok) continue;
            float gm = -INFINITY, sum = 0.0f;
            for (uint32_t w = 0; w < kAttnWarps; ++w) gm = fmaxf(gm, mrow[w * 16u + row]);
            for (uint32_t w = 0; w < kAttnWarps; ++w) {
                const float mw = mrow[w * 16u + row];
                sum += lrow[w * 16u + row] * (mw == gm ? 1.0f : expf(mw - gm));
            }
            const uint32_t dim = (i % n_oct) * 8u;
            const uint32_t off = (c * group + row % group) * hd + dim;
            float gate[8], y[8];
            if (a.gate != kNone) {
                ld8_parts(a.y, a.y_seg_stride, a.y_seg, static_cast<uint64_t>(t) * a.y_stride + a.gate + off, gate);
            }
            float mx = 0.0f;
            for (int j = 0; j < 8; ++j) {
                y[j] = tot[row * 128u + dim + j] / sum * (a.gate == kNone ? 1.0f : sigmoidf(gate[j]));
                mx = fmaxf(mx, fabsf(y[j]));
            }
            st8(a.single_out + static_cast<uint64_t>(t) * a.n_heads * hd + off, y);
            if (a.tpc == 1u) {
                mx_cta = fmaxf(mx_cta, mx);
            } else if (a.q_amax != nullptr) {
                atomicMax(a.q_amax + t, __float_as_uint(mx));
            }
        }
        if (a.q_amax != nullptr && a.tpc == 1u) {
            mx_cta = warp_max(mx_cta);
            if (lane == 0u && mx_cta > 0.0f) {
                atomicMax(a.q_amax + t0, __float_as_uint(mx_cta));
            }
        }
        return;
    }

    // The slice's partial result: a thread owns 8 consecutive dims of one row.
    float* part = a.part + ((static_cast<uint64_t>(tg) * a.n_kv_heads + c) * a.n_slice + sl) * attn_part_stride(hd);
    for (uint32_t i = threadIdx.x; i < 16u * n_oct; i += 256u) {
        const uint32_t row = i / n_oct;
        const uint32_t d0 = (i - row * n_oct) * 8u;
        st8(part + row * hd + d0, tot + row * 128u + d0);
    }
    if (threadIdx.x < 16u) {
        const uint32_t row = threadIdx.x;
        float gm = -INFINITY;
        for (uint32_t w = 0; w < kAttnWarps; ++w) {
            gm = fmaxf(gm, mrow[w * 16u + row]);
        }
        float lsum = 0.0f;
        for (uint32_t w = 0; w < kAttnWarps; ++w) {
            const float mw = mrow[w * 16u + row];
            lsum += lrow[w * 16u + row] * (mw == gm ? 1.0f : expf(mw - gm));
        }
        part[16u * hd + row] = gm;
        part[16u * hd + 16u + row] = lsum;
    }
    __syncthreads();
    }
}

// Experimental prefill for Glimmer's 16:1 GQA. Each warp owns one query
// position. Eight positions reuse a K/V tile. Online softmax and the output
// gate stay in registers. Changing the reduction order is opt-in.
__global__ void __launch_bounds__(256) glm_attn_prefill_kernel(AttnMmaArgs a) {
    LOOPY_PDL_ENTRY();
    using u64 = unsigned long long;
    constexpr uint32_t HD = 128, n_step = 8, n_oct = 16;
    __shared__ u64 keys[512], vals[512];
    __shared__ uint32_t qbuf[8][1024];
    const uint32_t lane = threadIdx.x % 32, warp = threadIdx.x / 32, grp = lane / 4, tig = lane % 4;
    const uint32_t c = blockIdx.x, t0 = blockIdx.y * 8, t = min(t0 + warp, a.n_tok - 1);
    const uint32_t base = loopy_ld_act(&a.st->pos0), pos = base + t;
    const auto lower = [&](uint32_t x) { return a.window && x + 1 > a.window ? x + 1 - a.window : 0u; };
    const uint32_t first = lower(pos);
    for (uint32_t r = 0; r < 16; ++r) {
        float v[4];
        head_load(a.y, a.y_seg_stride, a.y_seg, uint64_t(t) * a.y_stride + (c * 16 + r) * HD + lane * 4, 4, v);
        head_norm_rope(v, 4, lane, HD, a.q_norm, a.eps, a.freq, pos, a.neox);
        for (uint32_t j = 0; j < 4; j += 2) {
            const uint32_t e = lane * 4 + j;
            const uint32_t slot = (((e >> 4) * 8 + (r & 7)) * 4 + ((e & 7) >> 1)) * 4 + (r >> 3) + 2 * ((e & 15) >> 3);
            qbuf[warp][slot] = pack_h2(v[j], v[j + 1]);
        }
    }
    __syncwarp();
    uint4 q[8];
    for (int st = 0; st < 8; ++st) q[st] = *reinterpret_cast<uint4*>(&qbuf[warp][(st * 32 + lane) * 4]);
    float o[16][4] = {}, m0 = -INFINITY, m1 = -INFINITY, l0 = 0, l1 = 0;
    const uint32_t end = (base + min(t0 + 7, a.n_tok - 1)) / 16;
    for (uint32_t tile = lower(base + t0) / 16; tile <= end; ++tile) {
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < 512; i += 256) {
            const uint64_t row = uint64_t(tile * 16 + i / 32) * a.n_kv_heads + c;
            keys[i] = loopy_ld_act(reinterpret_cast<const u64*>(a.kv_k + row * HD) + i % 32);
            vals[i] =
                loopy_ld_act(reinterpret_cast<const u64*>(a.kv_v) + (uint64_t(tile) * a.n_kv_heads + c) * 512 + i);
        }
        __syncthreads();
        // Scores of 16 rows against 16 keys: sc[octet][i], i < 2 is row grp, i >= 2 is row
        // grp + 8, even i is key 2 tig of the octet, odd i is key 2 tig + 1.
        float sc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        for (uint32_t st = 0; st < n_step; ++st) {
            const uint4 ah = q[st];
            const u64 b0 = keys[(grp * HD + tig * 4 + st * 16) / 4];
            const u64 b1 = keys[((grp + 8) * HD + tig * 4 + st * 16) / 4];
            mma_f16(sc[0], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b0), static_cast<uint32_t>(b0 >> 32));
            mma_f16(sc[1], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b1), static_cast<uint32_t>(b1 >> 32));
        }
        float t0m = -INFINITY;
        float t1m = -INFINITY;
        for (uint32_t oc = 0; oc < 2u; ++oc) {
            for (uint32_t i = 0; i < 4u; ++i) {
                const uint32_t key = tile * 16u + oc * 8u + 2u * tig + (i & 1u);
                const bool in = key >= first && key <= pos;
                const float v = in ? sc[oc][i] * a.kq_scale : -INFINITY;
                sc[oc][i] = v;
                if (i < 2u) {
                    t0m = fmaxf(t0m, v);
                } else {
                    t1m = fmaxf(t1m, v);
                }
            }
        }
        t0m = fmaxf(t0m, __shfl_xor_sync(0xFFFFFFFFu, t0m, 1));
        t0m = fmaxf(t0m, __shfl_xor_sync(0xFFFFFFFFu, t0m, 2));
        t1m = fmaxf(t1m, __shfl_xor_sync(0xFFFFFFFFu, t1m, 1));
        t1m = fmaxf(t1m, __shfl_xor_sync(0xFFFFFFFFu, t1m, 2));
        const float n0 = fmaxf(m0, t0m);
        const float n1 = fmaxf(m1, t1m);
        // A larger maximum rescales what the run has summed so far.
        if (n0 != m0 || n1 != m1) {
            const float f0 = n0 != m0 ? expf(m0 - n0) : 1.0f;
            const float f1 = n1 != m1 ? expf(m1 - n1) : 1.0f;
            for (uint32_t oc = 0; oc < n_oct; ++oc) {
                o[oc][0] *= f0;
                o[oc][1] *= f0;
                o[oc][2] *= f1;
                o[oc][3] *= f1;
            }
            l0 *= f0;
            l1 *= f1;
            m0 = n0;
            m1 = n1;
        }
        uint32_t ph[4];
        for (uint32_t oc = 0; oc < 2u; ++oc) {
            float pr[4];
            for (uint32_t i = 0; i < 4u; ++i) {
                const float mx = i < 2u ? m0 : m1;
                pr[i] = sc[oc][i] == -INFINITY ? 0.0f : expf(sc[oc][i] - mx);
            }
            l0 += pr[0];
            l0 += pr[1];
            l1 += pr[2];
            l1 += pr[3];
            float h[4];
            float lw[4];
            for (uint32_t i = 0; i < 4u; ++i) {
                split_h(pr[i], h[i], lw[i]);
            }
            ph[oc * 2u] = pack_h2(h[0], h[1]);
            ph[oc * 2u + 1u] = pack_h2(h[2], h[3]);
        }
        for (uint32_t oc = 0; oc < n_oct; ++oc) {
            const u64 b = vals[(grp * 16 + tig * 4 + oc * 128) / 4];
            mma_f16(o[oc], ph[0], ph[1], ph[2], ph[3], static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32));
        }
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    if (t0 + warp >= a.n_tok) return;
    for (int oc = 0; oc < 16; ++oc)
        for (int i = 0; i < 4; ++i) {
            const uint32_t e = (c * 16 + grp + (i / 2) * 8) * HD + oc * 8 + tig * 2 + (i & 1);
            const float g = ld_parts(a.y, a.y_seg_stride, a.y_seg, uint64_t(t) * a.y_stride + a.gate + e);
            a.single_out[uint64_t(t) * a.n_heads * HD + e] = o[oc][i] / (i < 2 ? l0 : l1) * sigmoidf(g);
        }
}

struct LayerKV {
    const __half *node_k, *node_v;
    __half *kv_k, *kv_v;
};

struct TreeCommitArgs {
    const GlmStep* st;
    const GlmTree* tree;
    const LayerKV* layers;
    uint32_t n_kv_heads;
    uint32_t head_dim;
};

// Cache rows of the accepted path of a tree pass: token keep[j] becomes position pos0 + j.
// One CTA per KV head.
__global__ void __launch_bounds__(256) glm_tree_commit_kernel(TreeCommitArgs a) {
    LOOPY_PDL_ENTRY();
    const LayerKV l = a.layers[blockIdx.y];
    const uint32_t c = blockIdx.x;
    const uint32_t hd = a.head_dim;
    const uint32_t pos0 = loopy_ld_act(&a.st->pos0);
    const uint32_t n_keep = loopy_ld_act(&a.tree->n_keep);
    for (uint32_t i = threadIdx.x; i < n_keep * hd; i += 256u) {
        const uint32_t j = i / hd;
        const uint32_t e = i - j * hd;
        const uint32_t node = loopy_ld_act(&a.tree->keep[j]);
        const uint32_t pos = pos0 + j;
        const uint64_t nrow = (static_cast<uint64_t>(node) * a.n_kv_heads + c) * hd;
        l.kv_k[(static_cast<uint64_t>(pos) * a.n_kv_heads + c) * hd + e] = loopy_ld_act(l.node_k + nrow + e);
        l.kv_v[(static_cast<uint64_t>(pos / 16u) * a.n_kv_heads + c) * hd * 16u + e * 16u + frag16(pos & 15u)] =
            loopy_ld_act(l.node_v + nrow + e);
    }
}

struct TreeRowsArgs {
    const GlmTree* tree;
    float* rows;        // [token][stride]
    uint32_t stride;
};

// Moves the rows of the accepted path to the front: row keep[j] becomes row j. keep[j] >= j
// and the path is walked root first, so a row is read before anything overwrites it.
__global__ void __launch_bounds__(1024) glm_tree_rows_kernel(TreeRowsArgs a) {
    LOOPY_PDL_ENTRY();
    const uint32_t n_keep = loopy_ld_act(&a.tree->n_keep);
    for (uint32_t j = 0; j < n_keep; ++j) {
        const uint32_t node = loopy_ld_act(&a.tree->keep[j]);
        if (node != j) {
            const float* src = a.rows + static_cast<uint64_t>(node) * a.stride;
            float* dst = a.rows + static_cast<uint64_t>(j) * a.stride;
            for (uint32_t i = blockIdx.x * 1024u + threadIdx.x; i < a.stride; i += gridDim.x * 1024u) {
                dst[i] = loopy_ld_act(src + i);
            }
        }
        __syncthreads();
    }
}

struct AttnMergeArgs {
    VecArgs quant;
    const float* part;      // see glm_attn_mma_kernel
    const float* y;         // matmul output holding the gate rows
    float* out;             // [n_tok][n_heads * head_dim]
    uint64_t y_seg_stride;
    uint32_t y_seg;
    uint32_t y_stride;
    uint32_t gate_off;      // kNone = no output gate
    uint32_t n_tok;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t tpc;
    uint32_t n_slice;
};

// Merges the slices of glm_attn_mma_kernel in order, normalizes and applies the output gate.
// One CTA per (KV head, token group); a thread owns 8 consecutive dims of one row.
template<bool FUSED, bool PDL = false>
__global__ void __launch_bounds__(FUSED ? 512 : 256) glm_attn_merge_kernel(AttnMergeArgs a) {
    LOOPY_PDL_ENTRY_IF(PDL);
    __shared__ float red[16];
    float amax = 0.0f;
    float r[8];
    const uint32_t tg = blockIdx.y;
    const uint32_t hd = a.head_dim;
    const uint32_t n_oct = hd / 8u;
    const uint32_t group = a.n_heads / a.n_kv_heads;
    const uint32_t stride = attn_part_stride(hd);
    const uint32_t width = group * a.tpc * n_oct;
    const uint32_t total = FUSED ? (width * a.n_kv_heads) : width;
    if constexpr (FUSED) {
        const uint32_t col = threadIdx.x;
        if (col < total) {
            const uint32_t c = col / width;
            const uint32_t i = col - c * width;
            const float* part = a.part + (static_cast<uint64_t>(tg) * a.n_kv_heads + c) * a.n_slice * stride;
            const uint32_t row = i / n_oct;
            const uint32_t d0 = (i - row * n_oct) * 8u;
            const uint32_t t = tg;
            float gm = -INFINITY;
            for (uint32_t s = 0; s < a.n_slice; ++s) {
                gm = fmaxf(gm, loopy_ld_act(part + static_cast<uint64_t>(s) * stride + 16u * hd + row));
            }
            float lsum = 0.0f;
            float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t s = 0; s < a.n_slice; ++s) {
                const float* ps = part + static_cast<uint64_t>(s) * stride;
                const float mw = loopy_ld_act(ps + 16u * hd + row);
                const float f = mw == gm ? 1.0f : expf(mw - gm);
                lsum += loopy_ld_act(ps + 16u * hd + 16u + row) * f;
                float x[8];
                ld8_act(ps + row * hd + d0, x);
                for (uint32_t j = 0; j < 8u; ++j) {
                    v[j] += x[j] * f;
                }
            }
            const uint32_t h = c * group + row;
            if (a.gate_off != kNone) {
                float gate[8];
                ld8_parts(a.y, a.y_seg_stride, a.y_seg, static_cast<uint64_t>(t) * a.y_stride + a.gate_off + h * hd + d0, gate);
                for (uint32_t j = 0; j < 8u; ++j) {
                    r[j] = v[j] / lsum * sigmoidf(gate[j]);
                }
            } else {
                for (uint32_t j = 0; j < 8u; ++j) {
                    r[j] = v[j] / lsum;
                }
            }
            for (uint32_t j = 0; j < 8u; ++j) {
                amax = fmaxf(amax, fabsf(r[j]));
            }
        }
        amax = block_max(amax, red, 16u);
        const float lim = a.quant.act16 != 0u ? 32639.0f : 127.0f;
        float scale = fmaxf(amax / lim, 5.9604645e-8f);
        if (a.quant.act16 == 0u) {
            scale = __half2float(__float2half_rn(scale));
            if (isinf(scale)) {
                scale = 65504.0f;
            }
        }
        if (threadIdx.x == 0u) {
            a.quant.scale[tg] = scale;
        }
        if (col < total) {
            const uint32_t lane = threadIdx.x & 31u;
            const uint32_t warp = threadIdx.x >> 5;
            const int32_t ilim = static_cast<int32_t>(lim);
            unsigned long long lo = 0ull;
            unsigned long long hi = 0ull;
            int32_t gs = 0;
            for (uint32_t j = 0; j < 8u; ++j) {
                int32_t code = __float2int_rn(r[j] / scale);
                code = max(-ilim, min(ilim, code));
                gs += code;
                const int32_t l = static_cast<int32_t>(static_cast<int8_t>(code & 0xFF));
                lo |= static_cast<unsigned long long>(static_cast<uint8_t>(l)) << (8u * j);
                hi |= static_cast<unsigned long long>(static_cast<uint8_t>((code - l) >> 8)) << (8u * j);
            }
            const uint32_t q = lane & 3u;
            const uint64_t at = static_cast<uint64_t>(tg) * a.quant.code_stride + warp * 256u
                + (q & 1u) * 128u + (lane >> 2) * 8u + (q >> 1) * 4u;
            *reinterpret_cast<uint32_t*>(a.quant.codes + at) = static_cast<uint32_t>(lo);
            *reinterpret_cast<uint32_t*>(a.quant.codes + at + 64u) = static_cast<uint32_t>(lo >> 32);
            if (a.quant.act16 != 0u) {
                *reinterpret_cast<uint32_t*>(a.quant.codes_hi + at) = static_cast<uint32_t>(hi);
                *reinterpret_cast<uint32_t*>(a.quant.codes_hi + at + 64u) = static_cast<uint32_t>(hi >> 32);
            }
            gs = warp_sum_i(gs);
            if (lane == 0u) {
                a.quant.gsum[static_cast<uint64_t>(tg) * a.quant.gsum_stride + warp] = gs;
            }
        }
        return;
    }
    for (uint32_t col = threadIdx.x; col < total; col += blockDim.x) {
        const uint32_t c = blockIdx.x;
        const uint32_t i = col;
        const float* part = a.part + (static_cast<uint64_t>(tg) * a.n_kv_heads + c) * a.n_slice * stride;
        const uint32_t row = i / n_oct;
        const uint32_t d0 = (i - row * n_oct) * 8u;
        const uint32_t t = tg * a.tpc + row / group;
        if (t >= a.n_tok) {
            continue;
        }
        float gm = -INFINITY;
        for (uint32_t s = 0; s < a.n_slice; ++s) {
            gm = fmaxf(gm, loopy_ld_act(part + static_cast<uint64_t>(s) * stride + 16u * hd + row));
        }
        float lsum = 0.0f;
        float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t s = 0; s < a.n_slice; ++s) {
            const float* ps = part + static_cast<uint64_t>(s) * stride;
            const float mw = loopy_ld_act(ps + 16u * hd + row);
            const float f = mw == gm ? 1.0f : expf(mw - gm);
            lsum += loopy_ld_act(ps + 16u * hd + 16u + row) * f;
            float x[8];
            ld8_act(ps + row * hd + d0, x);
            for (uint32_t j = 0; j < 8u; ++j) {
                v[j] += x[j] * f;
            }
        }
        const uint32_t h = c * group + row % group;
        if (a.gate_off != kNone) {
            float gate[8];
            ld8_parts(a.y, a.y_seg_stride, a.y_seg, static_cast<uint64_t>(t) * a.y_stride + a.gate_off + h * hd + d0, gate);
            for (uint32_t j = 0; j < 8u; ++j) {
                r[j] = v[j] / lsum * sigmoidf(gate[j]);
            }
        } else {
            for (uint32_t j = 0; j < 8u; ++j) {
                r[j] = v[j] / lsum;
            }
        }
        st8(a.out + static_cast<uint64_t>(t) * a.n_heads * hd + h * hd + d0, r);
    }
}

// ---------------------------------------------------------------------------------------------
// Greedy head
// ---------------------------------------------------------------------------------------------

struct ArgmaxArgs {
    GlmStep* st;
    const float* y;       // [n_tok][y_stride] raw LM head rows
    uint32_t n_rows;
    uint32_t y_stride;
    float logit_scale;
    float softcap;
};

// One CTA per token. Scale and soft cap are monotonic, so the argmax runs on the raw rows. Ties
// go to the lower token id.
__global__ void __launch_bounds__(1024) glm_argmax_kernel(ArgmaxArgs a) {
    __shared__ float rv[32];
    __shared__ uint32_t ri[32];
    LOOPY_PDL_ENTRY();
    const uint32_t t = blockIdx.x;
    const float* y = a.y + static_cast<uint64_t>(t) * a.y_stride;
    float best = -INFINITY;
    uint32_t bi = kNone;
    for (uint32_t r = threadIdx.x; r < a.n_rows; r += 1024u) {
        const float v = loopy_ld_act(y + r);
        if (v > best || bi == kNone) {
            best = v;
            bi = r;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best, o);
        const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (oi != kNone && (bi == kNone || ov > best || (ov == best && oi < bi))) {
            best = ov;
            bi = oi;
        }
    }
    if ((threadIdx.x & 31u) == 0) {
        rv[threadIdx.x >> 5] = best;
        ri[threadIdx.x >> 5] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (uint32_t w = 1; w < 32u; ++w) {
            if (ri[w] != kNone && (bi == kNone || rv[w] > best || (rv[w] == best && ri[w] < bi))) {
                best = rv[w];
                bi = ri[w];
            }
        }
        float v = best * a.logit_scale;
        if (a.softcap > 0.0f) {
            v = a.softcap * tanhf(v / a.softcap);
        }
        a.st->out_tok[t] = bi;
        a.st->out_val[t] = v;
    }
}

// ---------------------------------------------------------------------------------------------
// Drafter kernels
// ---------------------------------------------------------------------------------------------

struct GemvArgs {
    bool native;
    const uint16_t* w; // bf16 [n_rows][k]
    const float* x;    // [n_tok][k]
    float* out;        // [k_split][n_tok][n_rows]
    uint64_t out_seg_stride;
    uint32_t k_split;
    uint32_t n_rows;
    uint32_t k;
    uint32_t n_tok;    // at most GLM_MAX_BLOCK
};

constexpr uint32_t kGemvWarps = 4;
constexpr uint32_t kGemvBatch = 6;
constexpr uint32_t kGemvMaxSplit = 4;

// out[seg][t][r] = partial sum over k of w[r][k] x[t][k] on tensor cores: one CTA per
// (16 rows, column split), every token at once.
__global__ void __launch_bounds__(kGemvWarps * 32) glm_gemv_bf16_kernel(GemvArgs a) {
    __shared__ float part[kGemvWarps][16][GLM_MAX_BLOCK];
    LOOPY_PDL_ENTRY();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t r0 = blockIdx.x * 16u;
    const uint32_t seg = blockIdx.y;
    const uint32_t n_seg = a.k_split > 0u ? a.k_split : 1u;
    const uint32_t n_step = a.k / 16u;
    const uint32_t total_warps = n_seg * kGemvWarps;
    const uint32_t g_warp = seg * kGemvWarps + warp;
    const uint32_t s0 = static_cast<uint32_t>(static_cast<uint64_t>(g_warp) * n_step / total_warps);
    const uint32_t s1 = static_cast<uint32_t>(static_cast<uint64_t>(g_warp + 1u) * n_step / total_warps);
    const bool row_a = r0 + grp < a.n_rows;
    const bool row_b = r0 + grp + 8u < a.n_rows;
    const uint16_t* wa = a.w + static_cast<uint64_t>(r0 + grp) * a.k + tig * 2u;
    const uint16_t* wb = wa + static_cast<uint64_t>(8u) * a.k;
    const float* xa = a.x + static_cast<uint64_t>(grp) * a.k + tig * 2u;
    const float* xb = xa + static_cast<uint64_t>(8u) * a.k;
    const bool tok_a = grp < a.n_tok;
    const bool tok_b = grp + 8u < a.n_tok;
    // c[octet][i]: i < 2 is row grp, i >= 2 is row grp + 8; even i is token 2 tig of the
    // octet, odd i is token 2 tig + 1.
    float c[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    const auto h2 = [](uint32_t v) {
        return pack_h2(bf16_to_f32(static_cast<uint16_t>(v)), bf16_to_f32(static_cast<uint16_t>(v >> 16)));
    };
    for (uint32_t sb = s0; sb < s1; sb += kGemvBatch) {
        uint32_t w[kGemvBatch][4];
        float2 x[kGemvBatch][2][2];
        for (uint32_t j = 0; j < kGemvBatch; ++j) {
            const uint32_t k = (sb + j) * 16u;
            const bool on = sb + j < s1;
            w[j][0] = on && row_a ? __ldg(reinterpret_cast<const uint32_t*>(wa + k)) : 0u;
            w[j][2] = on && row_a ? __ldg(reinterpret_cast<const uint32_t*>(wa + k + 8u)) : 0u;
            w[j][1] = on && row_b ? __ldg(reinterpret_cast<const uint32_t*>(wb + k)) : 0u;
            w[j][3] = on && row_b ? __ldg(reinterpret_cast<const uint32_t*>(wb + k + 8u)) : 0u;
            const float2 z = make_float2(0.0f, 0.0f);
            x[j][0][0] = on && tok_a ? loopy_ld_act(reinterpret_cast<const float2*>(xa + k)) : z;
            x[j][0][1] = on && tok_a ? loopy_ld_act(reinterpret_cast<const float2*>(xa + k + 8u)) : z;
            x[j][1][0] = on && tok_b ? loopy_ld_act(reinterpret_cast<const float2*>(xb + k)) : z;
            x[j][1][1] = on && tok_b ? loopy_ld_act(reinterpret_cast<const float2*>(xb + k + 8u)) : z;
        }
        for (uint32_t j = 0; j < kGemvBatch; ++j) {
            const uint32_t a0 = h2(w[j][0]);
            const uint32_t a1 = h2(w[j][1]);
            const uint32_t a2 = h2(w[j][2]);
            const uint32_t a3 = h2(w[j][3]);
            for (uint32_t oc = 0; oc < 2u; ++oc) {
                if (a.native) {
                    const auto bits = [](float2 v) {
                        return uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(v.x))) | (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(v.y))) << 16);
                    };
                    mma_bf16(c[oc], w[j][0], w[j][1], w[j][2], w[j][3], bits(x[j][oc][0]), bits(x[j][oc][1]));
                    continue;
                }
                float h[4];
                float l[4];
                split_h(x[j][oc][0].x, h[0], l[0]);
                split_h(x[j][oc][0].y, h[1], l[1]);
                split_h(x[j][oc][1].x, h[2], l[2]);
                split_h(x[j][oc][1].y, h[3], l[3]);
                mma_f16(c[oc], a0, a1, a2, a3, pack_h2(h[0], h[1]), pack_h2(h[2], h[3]));
                mma_f16(c[oc], a0, a1, a2, a3, pack_h2(l[0], l[1]), pack_h2(l[2], l[3]));
            }
        }
    }
    for (uint32_t oc = 0; oc < 2u; ++oc) {
        for (uint32_t i = 0; i < 4u; ++i) {
            part[warp][grp + (i >> 1) * 8u][oc * 8u + 2u * tig + (i & 1u)] = c[oc][i];
        }
    }
    __syncthreads();
    for (uint32_t idx = threadIdx.x; idx < 256u; idx += kGemvWarps * 32u) {
        const uint32_t row = idx >> 4;
        const uint32_t tok = idx & 15u;
        if (r0 + row < a.n_rows && tok < a.n_tok) {
            float sum = part[0][row][tok];
            for (uint32_t ww = 1; ww < kGemvWarps; ++ww) {
                sum += part[ww][row][tok];
            }
            a.out[static_cast<uint64_t>(seg) * a.out_seg_stride + static_cast<uint64_t>(tok) * a.n_rows + r0 + row] = sum;
        }
    }
}

// Block-wide top `n_out` of `val[0 .. n)` in shared memory, ties to the lower `key`. Winners are
// written to out_slot / out_val and removed from `val`. Every thread of a 1024-thread CTA calls
// it. `rv`, `ri` and `rs` are 32 entries of shared memory each.
__device__ __forceinline__ void block_top(
    float* val, const uint32_t* key, uint32_t n, uint32_t n_out, uint32_t* out_slot, float* out_val,
    float* rv, uint32_t* ri, uint32_t* rs
) {
    for (uint32_t round = 0; round < n_out; ++round) {
        float best = -INFINITY;
        uint32_t bk = kNone;
        uint32_t bs = kNone;
        for (uint32_t s = threadIdx.x; s < n; s += 1024u) {
            const float v = val[s];
            const uint32_t kk = key[s];
            if (bs == kNone || v > best || (v == best && kk < bk)) {
                best = v;
                bk = kk;
                bs = s;
            }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best, o);
            const uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, bk, o);
            const uint32_t os = __shfl_xor_sync(0xFFFFFFFFu, bs, o);
            if (os != kNone && (bs == kNone || ov > best || (ov == best && ok < bk))) {
                best = ov;
                bk = ok;
                bs = os;
            }
        }
        if ((threadIdx.x & 31u) == 0) {
            rv[threadIdx.x >> 5] = best;
            ri[threadIdx.x >> 5] = bk;
            rs[threadIdx.x >> 5] = bs;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (uint32_t w = 1; w < 32u; ++w) {
                if (rs[w] != kNone && (bs == kNone || rv[w] > best || (rv[w] == best && ri[w] < bk))) {
                    best = rv[w];
                    bk = ri[w];
                    bs = rs[w];
                }
            }
            out_slot[round] = bs;
            out_val[round] = best;
            if (bs != kNone) {
                val[bs] = -INFINITY;
            }
        }
        __syncthreads();
    }
}

// Repack the requested prompt rows from G256 without dequantizing. Each
// warp writes all 16 rows for one column group, including scale and offset.
__global__ void gather_head_rows(const uint8_t* src, uint8_t* dst, const uint32_t* ids, uint32_t groups) {
    const uint32_t group = blockIdx.x % groups;
    const uint32_t lane = threadIdx.x;
    uint8_t* tile = dst + uint64_t(blockIdx.x)*kTile;
    ids += (blockIdx.x / groups)*16;
    for (uint32_t half=0; half<2; ++half) {
        const uint32_t id = ids[lane/4 + 8*half];
        const uint8_t* old = src + (uint64_t(id/16)*groups+group)*kTile;
        const uint32_t old_lane = (id%8)*4+lane%4;
        const uint32_t* old32 = reinterpret_cast<const uint32_t*>(old + old_lane * 64u);
        uint32_t* out32 = reinterpret_cast<uint32_t*>(tile + lane * 64u);
        const uint32_t src_half = (id / 8u) & 1u;
        for (uint32_t step = 0; step < 8; ++step) {
            out32[step * 2u + half] = old32[step * 2u + src_half];
        }
        if (!(lane%4)) {
            reinterpret_cast<float2*>(tile+2048)[lane/4*2+half] =
                reinterpret_cast<const float2*>(old+2048)[id%8*2+(id/8)%2];
        }
    }
}

struct TopkArgs {
    const uint32_t* prompt_ids;
    uint32_t base_rows;
    const float* y;      // [n_tok][y_stride] block logits before scale and cap
    uint32_t* cand;      // [n_tok][GLM_MAX_TOPK]
    float* unary;        // [n_tok][GLM_MAX_TOPK]
    uint32_t n_rows;
    uint32_t y_stride;
    uint32_t top_k;
    float logit_scale;   // 0 = none
    float softcap;       // 0 = none
};

// Top-k rows of one token, ordered by value and then by lower row. Thread i takes the best of
// rows i, i + 1024, ... as its bucket. The top-k rows all lie in the top_k buckets with the best
// leaders, so only those are ranked.
__global__ void __launch_bounds__(1024) glm_topk_kernel(TopkArgs a) {
    extern __shared__ __align__(16) uint32_t smu[];
    LOOPY_PDL_ENTRY();
    const uint32_t t = blockIdx.x;
    const uint32_t bucket = (a.n_rows + 1023u) / 1024u;
    const uint32_t n_cand = a.top_k * bucket;
    float* rv = reinterpret_cast<float*>(smu);
    uint32_t* ri = smu + 32;
    uint32_t* rs = smu + 64;
    uint32_t* sel = smu + 96;
    float* sel_v = reinterpret_cast<float*>(smu + 96 + GLM_MAX_TOPK);
    float* bmax = reinterpret_cast<float*>(smu + 96 + 2 * GLM_MAX_TOPK);
    uint32_t* bkey = smu + 96 + 2 * GLM_MAX_TOPK + 1024;
    float* cval = reinterpret_cast<float*>(bkey + 1024);
    uint32_t* ckey = reinterpret_cast<uint32_t*>(cval) + n_cand;
    const float* y = a.y + static_cast<uint64_t>(t) * a.y_stride;

    float best = -INFINITY;
    uint32_t brow = kNone;
    for (uint32_t r = threadIdx.x; r < a.n_rows; r += 1024u) {
        const float v = loopy_ld_act(y + r);
        if (brow == kNone || v > best) {
            best = v;
            brow = r;
        }
    }
    bmax[threadIdx.x] = best;
    bkey[threadIdx.x] = brow;
    __syncthreads();
    block_top(bmax, bkey, 1024u, a.top_k, sel, sel_v, rv, ri, rs);

    for (uint32_t s = threadIdx.x; s < n_cand; s += 1024u) {
        const uint32_t b = sel[s / bucket];
        const uint32_t row = b + (s % bucket) * 1024u;
        const bool ok = b != kNone && row < a.n_rows;
        cval[s] = ok ? loopy_ld_act(y + row) : -INFINITY;
        ckey[s] = ok ? row : kNone;
    }
    __syncthreads();
    block_top(cval, ckey, n_cand, a.top_k, sel, sel_v, rv, ri, rs);
    if (threadIdx.x < a.top_k) {
        float v = sel_v[threadIdx.x];
        if (a.logit_scale != 0.0f) {
            v *= a.logit_scale;
        }
        if (a.softcap > 0.0f) {
            v = a.softcap * tanhf(v / a.softcap);
        }
        const uint32_t row = ckey[sel[threadIdx.x]];
        a.cand[t * GLM_MAX_TOPK + threadIdx.x] =
            a.prompt_ids && row >= a.base_rows ? a.prompt_ids[row - a.base_rows] : row;
        a.unary[t * GLM_MAX_TOPK + threadIdx.x] = v;
    }
}

// ---------------------------------------------------------------------------------------------
// Two-stage drafter LM head: 1-bit sign(W) x int8(H) coarse -> exact G256 row-major refine.
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ uint32_t spread1_pm1(uint32_t v) {
    // Bit positions {0,1,2,3} map cleanly to byte LSBs {0,8,16,24} with no carries.
    // Invert so weight >= 0 -> 0x00 -> +1 (0x01), weight < 0 -> 0x01 -> -1 (0xFF).
    const uint32_t s = ((~v & 15u) * 0x00204081u) & 0x01010101u;
    return (s * 0xFEu) | 0x01010101u;
}

__global__ void __launch_bounds__(32) glm_build_head_2stage_kernel(
    const uint8_t* src_tiles, uint4* head_1b, uint8_t* head_row_q, float2* head_row_sc,
    uint32_t vocab, uint32_t n_groups
) {
    __shared__ uint8_t tile_q[16][256];
    const uint32_t rt = blockIdx.x;
    const uint32_t g = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint8_t* tile = src_tiles + (static_cast<uint64_t>(rt) * n_groups + g) * kTile;
    const uint64_t* w64 = reinterpret_cast<const uint64_t*>(tile + lane * 64u);
    const float4 gt = __ldg(reinterpret_cast<const float4*>(tile + 2048u + grp * 16u));
    uint16_t m[8];
    for (uint32_t s = 0; s < 8u; ++s) {
        const uint64_t w = __ldg(w64 + s);
        uint16_t ms = 0u;
        for (uint32_t n = 0; n < 16u; ++n) {
            const uint32_t hi = (n >> 2) & 1u;
            const uint32_t wnib = (hi << 3) | ((n & 3u) << 1) | (n >> 3);
            const uint32_t q = static_cast<uint32_t>((w >> (4u * wnib)) & 15u);
            const float sc = hi ? gt.z : gt.x;
            const float cc = hi ? gt.w : gt.y;
            if (fmaf(sc, static_cast<float>(static_cast<int>(q) - 8), cc) >= 0.0f) {
                ms |= static_cast<uint16_t>(1u << n);
            }
            const uint32_t row_in_tile = grp + (hi ? 8u : 0u);
            const uint32_t p = tig * 64u + s * 8u + (n >> 3) * 4u + (n & 3u);
            tile_q[row_in_tile][p] = static_cast<uint8_t>(q);
        }
        m[s] = ms;
    }
    head_1b[(static_cast<uint64_t>(rt) * n_groups + g) * 32u + lane] = make_uint4(
        static_cast<uint32_t>(m[0]) | (static_cast<uint32_t>(m[1]) << 16),
        static_cast<uint32_t>(m[2]) | (static_cast<uint32_t>(m[3]) << 16),
        static_cast<uint32_t>(m[4]) | (static_cast<uint32_t>(m[5]) << 16),
        static_cast<uint32_t>(m[6]) | (static_cast<uint32_t>(m[7]) << 16));
    __syncwarp();
    for (uint32_t r = 0; r < 16u; ++r) {
        const uint32_t row = rt * 16u + r;
        if (row >= vocab) continue;
        uint32_t p4 = 0u;
        for (uint32_t k = 0; k < 4u; ++k) {
            const uint8_t b = static_cast<uint8_t>(tile_q[r][lane * 8u + k] | (tile_q[r][lane * 8u + 4u + k] << 4));
            p4 |= static_cast<uint32_t>(b) << (8u * k);
        }
        *reinterpret_cast<uint32_t*>(head_row_q + (static_cast<uint64_t>(row) * n_groups + g) * 128u + lane * 4u) = p4;
    }
    if (tig == 0u) {
        const uint32_t r0 = rt * 16u + grp;
        if (r0 < vocab) head_row_sc[static_cast<uint64_t>(r0) * n_groups + g] = make_float2(gt.x, gt.y);
        if (r0 + 8u < vocab) head_row_sc[static_cast<uint64_t>(r0 + 8u) * n_groups + g] = make_float2(gt.z, gt.w);
    }
}

struct Head1bArgs {
    const uint4* head_1b;   // [n_rt][n_groups][32]
    const int8_t* codes;    // [n_tok][code_stride], offset to slot 1
    int16_t* out;           // [n_tok][vocab]
    uint32_t n_rt;
    uint32_t vocab;
    uint32_t n_groups;
    uint32_t n_tok;         // <= 16
    uint32_t code_stride;
};

template <int WARPS>
__global__ void __launch_bounds__(WARPS * 32) glm_head_1b_kernel(Head1bArgs a) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t rt = blockIdx.x * static_cast<uint32_t>(WARPS) + warp;
    if (rt >= a.n_rt) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint4* wp = a.head_1b + static_cast<uint64_t>(rt) * a.n_groups * 32u + lane;
    uint4 w = __ldg(wp);
    int32_t c[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    for (uint32_t g = 0; g < a.n_groups; ++g) {
        const uint4 wn = (g + 1u < a.n_groups) ? __ldg(wp + (g + 1u) * 32u) : w;
        for (uint32_t hb = 0; hb < 2u; ++hb) {
            uint4 bq[2][2];
            for (int tg = 0; tg < 2; ++tg) {
                const uint32_t tok = static_cast<uint32_t>(tg) * 8u + grp;
                if (tok < a.n_tok) {
                    const uint64_t at = static_cast<uint64_t>(tok) * a.code_stride + g * 256u + tig * 64u + hb * 32u;
                    bq[tg][0] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + at));
                    bq[tg][1] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + at + 16u));
                } else {
                    bq[tg][0] = make_uint4(0u, 0u, 0u, 0u);
                    bq[tg][1] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            for (uint32_t s4 = 0; s4 < 4u; ++s4) {
                const uint32_t s = hb * 4u + s4;
                const uint32_t wpair = (s >> 1) == 0u ? w.x : ((s >> 1) == 1u ? w.y : ((s >> 1) == 2u ? w.z : w.w));
                const uint32_t ms = (s & 1u) ? (wpair >> 16) : wpair;
                const uint32_t av[4] = {
                    spread1_pm1(ms), spread1_pm1(ms >> 4), spread1_pm1(ms >> 8), spread1_pm1(ms >> 12)
                };
                const uint4 bv0 = bq[0][s4 >> 1];
                mma_s8(c[0], av, (s4 & 1u) ? bv0.z : bv0.x, (s4 & 1u) ? bv0.w : bv0.y);
                if (a.n_tok > 8u) {
                    const uint4 bv1 = bq[1][s4 >> 1];
                    mma_s8(c[1], av, (s4 & 1u) ? bv1.z : bv1.x, (s4 & 1u) ? bv1.w : bv1.y);
                }
            }
        }
        w = wn;
    }
    const uint32_t r0 = rt * 16u + grp;
    const uint32_t r1 = r0 + 8u;
    for (int tg = 0; tg < 2; ++tg) {
        const uint32_t ta = static_cast<uint32_t>(tg) * 8u + 2u * tig;
        const uint32_t tb = ta + 1u;
        for (int i = 0; i < 4; ++i) {
            const uint32_t tok = (i & 1) ? tb : ta;
            const uint32_t row = i < 2 ? r0 : r1;
            if (tok < a.n_tok && row < a.vocab) {
                const int32_t q = max(-32768, min(32767, c[tg][i] >> 5));
                a.out[static_cast<uint64_t>(tok) * a.vocab + row] = static_cast<int16_t>(q);
            }
        }
    }
}

struct CoarseTopmArgs {
    const int16_t* scores;  // [n_tok][vocab]
    uint32_t* cands;        // [n_tok][m]
    uint32_t vocab;
    uint32_t m;
};

__global__ void __launch_bounds__(1024) glm_coarse_topm_kernel(CoarseTopmArgs a) {
    __shared__ uint32_t hist[1024];
    __shared__ uint32_t s_tb, s_cum, s_rem, s_above, s_eq;
    const uint32_t t = blockIdx.x;
    uint32_t* out = a.cands + static_cast<uint64_t>(t) * a.m;
    if (a.vocab <= a.m) {
        for (uint32_t i = threadIdx.x; i < a.vocab; i += 1024u) out[i] = i;
        return;
    }
    const int16_t* row_s = a.scores + static_cast<uint64_t>(t) * a.vocab;
    hist[threadIdx.x] = 0u;
    __syncthreads();
    const uint32_t n8 = a.vocab >> 3;
    const uint4* v8 = reinterpret_cast<const uint4*>(row_s);
    for (uint32_t i = threadIdx.x; i < n8; i += 1024u) {
        const uint4 p = __ldg(v8 + i);
        const uint32_t words[4] = {p.x, p.y, p.z, p.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t b0 = ((words[k] & 0xFFFFu) ^ 0x8000u) >> 6;
            const uint32_t b1 = ((words[k] >> 16) ^ 0x8000u) >> 6;
            atomicAdd(&hist[b0], 1u);
            atomicAdd(&hist[b1], 1u);
        }
    }
    for (uint32_t i = (n8 << 3) + threadIdx.x; i < a.vocab; i += 1024u) {
        const uint32_t b = (static_cast<uint32_t>(static_cast<uint16_t>(__ldg(row_s + i))) ^ 0x8000u) >> 6;
        atomicAdd(&hist[b], 1u);
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        uint32_t cum = 0u;
        uint32_t tb = 0u;
        for (int b = 1023; b >= 0; --b) {
            const uint32_t cnt = hist[b];
            if (cum + cnt >= a.m) {
                tb = static_cast<uint32_t>(b);
                break;
            }
            cum += cnt;
        }
        s_tb = tb;
        s_cum = cum;
        s_rem = a.m - cum;
        s_above = 0u;
        s_eq = 0u;
    }
    __syncthreads();
    const uint32_t tb = s_tb;
    const uint32_t ca = s_cum;
    const uint32_t rm = s_rem;
    for (uint32_t i = threadIdx.x; i < n8; i += 1024u) {
        const uint4 p = __ldg(v8 + i);
        const uint32_t words[4] = {p.x, p.y, p.z, p.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t base = (i << 3) + static_cast<uint32_t>(k << 1);
            const uint32_t b0 = ((words[k] & 0xFFFFu) ^ 0x8000u) >> 6;
            if (b0 > tb) out[atomicAdd(&s_above, 1u)] = base;
            else if (b0 == tb) {
                const uint32_t pos = atomicAdd(&s_eq, 1u);
                if (pos < rm) out[ca + pos] = base;
            }
            const uint32_t b1 = ((words[k] >> 16) ^ 0x8000u) >> 6;
            if (b1 > tb) out[atomicAdd(&s_above, 1u)] = base + 1u;
            else if (b1 == tb) {
                const uint32_t pos = atomicAdd(&s_eq, 1u);
                if (pos < rm) out[ca + pos] = base + 1u;
            }
        }
    }
    for (uint32_t i = (n8 << 3) + threadIdx.x; i < a.vocab; i += 1024u) {
        const uint32_t b = (static_cast<uint32_t>(static_cast<uint16_t>(__ldg(row_s + i))) ^ 0x8000u) >> 6;
        if (b > tb) out[atomicAdd(&s_above, 1u)] = i;
        else if (b == tb) {
            const uint32_t pos = atomicAdd(&s_eq, 1u);
            if (pos < rm) out[ca + pos] = i;
        }
    }
}

struct HeadRefineArgs {
    const uint8_t* head_row_q;  // [vocab][n_groups * 128]
    const float2* head_row_sc;  // [vocab][n_groups]
    const int8_t* codes;        // [n_tok][code_stride], offset to slot 1
    const float* scale;         // [n_tok], offset to slot 1
    const int32_t* gsum;        // [n_tok][gsum_stride], offset to slot 1
    const uint32_t* cands;      // [n_tok][m]
    float* out;                 // [n_tok][m]
    uint32_t m;
    uint32_t n_groups;
    uint32_t code_stride;
    uint32_t gsum_stride;
};

__global__ void __launch_bounds__(128) glm_head_refine_kernel(HeadRefineArgs a) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t m_idx = blockIdx.x * 4u + warp;
    if (m_idx >= a.m) return;
    const uint32_t t = blockIdx.y;
    const uint32_t row = loopy_ld_act(a.cands + static_cast<uint64_t>(t) * a.m + m_idx);
    const uint8_t* wrow = a.head_row_q + static_cast<uint64_t>(row) * a.n_groups * 128u + lane * 4u;
    const int8_t* arow = a.codes + static_cast<uint64_t>(t) * a.code_stride + lane * 8u;
    const float2* srow = a.head_row_sc + static_cast<uint64_t>(row) * a.n_groups;
    const int32_t* grow = a.gsum + static_cast<uint64_t>(t) * a.gsum_stride;
    float acc = 0.0f;
    for (uint32_t g = 0; g < a.n_groups; ++g) {
        const uint32_t packed = __ldg(reinterpret_cast<const uint32_t*>(wrow + g * 128u));
        const uint2 act8 = __ldg(reinterpret_cast<const uint2*>(arow + g * 256u));
        const int32_t q_lo = static_cast<int32_t>(packed & 0x0F0F0F0Fu);
        const int32_t q_hi = static_cast<int32_t>((packed >> 4) & 0x0F0F0F0Fu);
        int32_t dot = __dp4a(q_lo, static_cast<int32_t>(act8.x), __dp4a(q_hi, static_cast<int32_t>(act8.y), 0));
        dot = warp_sum_i(dot);
        if (lane == 0u) {
            const float2 sc = __ldg(srow + g);
            const int32_t gs = loopy_ld_act(grow + g);
            acc = fmaf(sc.x, static_cast<float>(dot - 8 * gs), fmaf(sc.y, static_cast<float>(gs), acc));
        }
    }
    if (lane == 0u) {
        a.out[static_cast<uint64_t>(t) * a.m + m_idx] = acc * loopy_ld_act(a.scale + t);
    }
}

struct TargetHeadRefineArgmaxArgs {
    const uint8_t* head_row_q;  // [vocab][n_groups * 128]
    const float2* head_row_sc;  // [vocab][n_groups]
    const int8_t* codes;        // [n_tok][code_stride]
    const float* scale;         // [n_tok]
    const int32_t* gsum;        // [n_tok][gsum_stride]
    const uint32_t* cands;      // [n_tok][m]
    uint64_t* head_best;        // [n_tok] sortable-u64 argmax target
    uint32_t vocab;
    uint32_t m;
    uint32_t n_groups;
    uint32_t code_stride;
    uint32_t gsum_stride;
};

// Multi-octet 1-bit sign(W) x int8(H) coarse LM head supporting target n=1..64 (NTG=1,2,4,6,8).
// Identical per-token arithmetic across all NTG so T001 and R016..R064 produce bit-exact scores.
template <int NTG, int WARPS = 4>
__global__ void __launch_bounds__(WARPS * 32) glm_target_head_1b_kernel(Head1bArgs a) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t rt = blockIdx.x * static_cast<uint32_t>(WARPS) + warp;
    if (rt >= a.n_rt) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint4* wp = a.head_1b + static_cast<uint64_t>(rt) * a.n_groups * 32u + lane;
    uint4 w = __ldg(wp);
    int32_t c[NTG][4];
    #pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) c[tg][i] = 0;
    }
    for (uint32_t g = 0; g < a.n_groups; ++g) {
        const uint4 wn = (g + 1u < a.n_groups) ? __ldg(wp + (g + 1u) * 32u) : w;
        if constexpr (NTG == 1) {
            const uint32_t tok = grp;
            for (uint32_t hb = 0; hb < 2u; ++hb) {
                uint4 bq0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 bq1 = make_uint4(0u, 0u, 0u, 0u);
                if (tok < a.n_tok) {
                    const uint64_t at = static_cast<uint64_t>(tok) * a.code_stride + g * 256u + tig * 64u + hb * 32u;
                    bq0 = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + at));
                    bq1 = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + at + 16u));
                }
                #pragma unroll
                for (uint32_t s4 = 0; s4 < 4u; ++s4) {
                    const uint32_t s = hb * 4u + s4;
                    const uint32_t wpair = (s >> 1) == 0u ? w.x : ((s >> 1) == 1u ? w.y : ((s >> 1) == 2u ? w.z : w.w));
                    const uint32_t ms = (s & 1u) ? (wpair >> 16) : wpair;
                    const uint32_t av[4] = {
                        spread1_pm1(ms), spread1_pm1(ms >> 4), spread1_pm1(ms >> 8), spread1_pm1(ms >> 12)
                    };
                    const uint4 bv = (s4 >> 1) ? bq1 : bq0;
                    mma_s8(c[0], av, (s4 & 1u) ? bv.z : bv.x, (s4 & 1u) ? bv.w : bv.y);
                }
            }
        } else {
            #pragma unroll
            for (uint32_t tg0 = 0; tg0 < static_cast<uint32_t>(NTG); tg0 += 2u) {
                if (tg0 * 8u < a.n_tok) {
                    const bool has1 = (tg0 + 1u) * 8u < a.n_tok;
                    const uint32_t tok0 = tg0 * 8u + grp;
                    const uint32_t tok1 = (tg0 + 1u) * 8u + grp;
                    const uint64_t base0 = static_cast<uint64_t>(tok0) * a.code_stride + g * 256u + tig * 64u;
                    const uint64_t base1 = static_cast<uint64_t>(tok1) * a.code_stride + g * 256u + tig * 64u;
                    #pragma unroll
                    for (uint32_t hb = 0; hb < 2u; ++hb) {
                        uint4 bq0[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
                        uint4 bq1[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
                        if (tok0 < a.n_tok) {
                            bq0[0] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + base0 + hb * 32u));
                            bq0[1] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + base0 + hb * 32u + 16u));
                        }
                        if (has1 && tok1 < a.n_tok) {
                            bq1[0] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + base1 + hb * 32u));
                            bq1[1] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + base1 + hb * 32u + 16u));
                        }
                        #pragma unroll
                        for (uint32_t s4 = 0; s4 < 4u; ++s4) {
                            const uint32_t s = hb * 4u + s4;
                            const uint32_t wpair = (s >> 1) == 0u ? w.x : ((s >> 1) == 1u ? w.y : ((s >> 1) == 2u ? w.z : w.w));
                            const uint32_t ms = (s & 1u) ? (wpair >> 16) : wpair;
                            const uint32_t av[4] = {
                                spread1_pm1(ms), spread1_pm1(ms >> 4), spread1_pm1(ms >> 8), spread1_pm1(ms >> 12)
                            };
                            const uint4 bv0 = bq0[s4 >> 1];
                            mma_s8(c[tg0], av, (s4 & 1u) ? bv0.z : bv0.x, (s4 & 1u) ? bv0.w : bv0.y);
                            if (has1) {
                                const uint4 bv1 = bq1[s4 >> 1];
                                mma_s8(c[tg0 + 1u], av, (s4 & 1u) ? bv1.z : bv1.x, (s4 & 1u) ? bv1.w : bv1.y);
                            }
                        }
                    }
                }
            }
        }
        w = wn;
    }
    const uint32_t r0 = rt * 16u + grp;
    const uint32_t r1 = r0 + 8u;
    #pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
        const uint32_t ta = static_cast<uint32_t>(tg) * 8u + 2u * tig;
        const uint32_t tb = ta + 1u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t tok = (i & 1) ? tb : ta;
            const uint32_t row = i < 2 ? r0 : r1;
            if (tok < a.n_tok && row < a.vocab) {
                const int32_t q = max(-32768, min(32767, c[tg][i] >> 5));
                a.out[static_cast<uint64_t>(tok) * a.vocab + row] = static_cast<int16_t>(q);
            }
        }
    }
}

// SMEM-tiled 1-bit sign(W) x int8(H) coarse LM head for target n=9..64 (NOCT=2,4,6,8, WARPS=16).
// Double-buffers activation codes in SMEM via cp.async (8..32 KB) so 16 warps share one L2 read
// and unpacks each weight step ONCE across all NOCT octets (bit-exact with glm_target_head_1b_kernel).
template <int NOCT, int WARPS = 16>
__global__ void __launch_bounds__(WARPS * 32, NOCT <= 4 ? 2 : 1) glm_target_head_1b_tiled_kernel(Head1bArgs a) {
    if (a.n_groups == 0u) return;
    extern __shared__ __align__(16) uint8_t gsm[];
    constexpr uint32_t kSlab = static_cast<uint32_t>(NOCT) * 2048u;
    constexpr uint32_t kTokens = static_cast<uint32_t>(NOCT) * 8u;
    constexpr uint32_t kTokensPerLoad = static_cast<uint32_t>(WARPS) * 2u;
    constexpr uint32_t kCopies = (kTokens + kTokensPerLoad - 1u) / kTokensPerLoad;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t rt = blockIdx.x * static_cast<uint32_t>(WARPS) + warp;
    const bool live = rt < a.n_rt;
    const uint4* wp = a.head_1b + static_cast<uint64_t>(rt) * a.n_groups * 32u + lane;

    const uint32_t ch = threadIdx.x & 15u;
    const uint32_t tl0 = threadIdx.x >> 4;
    for (uint32_t b_i = 0u; b_i < 2u; ++b_i) {
        #pragma unroll
        for (uint32_t j = 0u; j < kCopies; ++j) {
            const uint32_t tloc = tl0 + j * kTokensPerLoad;
            if (tloc < kTokens && tloc >= a.n_tok) {
                const uint32_t dst_off = (tloc >> 3) * 2048u + (tloc & 7u) * 64u + ((ch & 3u) * 32u + (ch >> 2)) * 16u;
                *reinterpret_cast<uint4*>(gsm + b_i * kSlab + dst_off) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    const auto fetch = [&](uint32_t g, uint32_t b) {
        #pragma unroll
        for (uint32_t j = 0u; j < kCopies; ++j) {
            const uint32_t tloc = tl0 + j * kTokensPerLoad;
            if (tloc < kTokens && tloc < a.n_tok) {
                const uint32_t dst_off = (tloc >> 3) * 2048u + (tloc & 7u) * 64u + ((ch & 3u) * 32u + (ch >> 2)) * 16u;
                cp_async16(gsm + b * kSlab + dst_off, a.codes + static_cast<uint64_t>(tloc) * a.code_stride + g * 256u + ch * 16u);
            }
        }
    };

    uint4 w = live ? __ldg(wp) : make_uint4(0u, 0u, 0u, 0u);
    fetch(0u, 0u);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    int32_t c[NOCT][4];
    #pragma unroll
    for (int o = 0; o < NOCT; ++o) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) c[o][i] = 0;
    }

    uint32_t b = 0u;
    for (uint32_t g = 0u; g < a.n_groups; ++g) {
        const bool more = (g + 1u) < a.n_groups;
        if (more) {
            fetch(g + 1u, b ^ 1u);
            cp_async_commit();
        }
        const uint4 wn = (live && more) ? __ldg(wp + (g + 1u) * 32u) : w;
        if (live) {
            const uint4* cb = reinterpret_cast<const uint4*>(gsm + b * kSlab);
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t wpair = (i == 0u) ? w.x : ((i == 1u) ? w.y : ((i == 2u) ? w.z : w.w));
                const uint32_t ms0 = wpair;
                const uint32_t ms1 = wpair >> 16;
                const uint32_t av0[4] = {
                    spread1_pm1(ms0), spread1_pm1(ms0 >> 4), spread1_pm1(ms0 >> 8), spread1_pm1(ms0 >> 12)
                };
                const uint32_t av1[4] = {
                    spread1_pm1(ms1), spread1_pm1(ms1 >> 4), spread1_pm1(ms1 >> 8), spread1_pm1(ms1 >> 12)
                };
                #pragma unroll
                for (uint32_t o = 0u; o < static_cast<uint32_t>(NOCT); ++o) {
                    const uint4 x = cb[(o * 4u + i) * 32u + lane];
                    mma_s8(c[o], av0, x.x, x.y);
                    mma_s8(c[o], av1, x.z, x.w);
                }
            }
        }
        w = wn;
        if (more) {
            cp_async_wait<0>();
            __syncthreads();
        }
        b ^= 1u;
    }

    // Reuse SMEM to transpose each octet (8 tokens x 256 rows x 2 B = 4 KB <= 2*kSlab)
    // into 100% coalesced 32-bit global stores (4 full 128-byte cache lines per token/CTA).
    int16_t* sm_out = reinterpret_cast<int16_t*>(gsm);
    const uint32_t row_base = blockIdx.x * (static_cast<uint32_t>(WARPS) * 16u);
    #pragma unroll
    for (uint32_t o = 0u; o < static_cast<uint32_t>(NOCT); ++o) {
        if (o * 8u < a.n_tok) {
            __syncthreads();
            if (live) {
                const uint32_t r0 = warp * 16u + grp;
                const uint32_t r1 = r0 + 8u;
                const uint32_t t0 = 2u * tig;
                const uint32_t t1 = t0 + 1u;
                sm_out[t0 * 256u + r0] = static_cast<int16_t>(max(-32768, min(32767, c[o][0] >> 5)));
                sm_out[t1 * 256u + r0] = static_cast<int16_t>(max(-32768, min(32767, c[o][1] >> 5)));
                sm_out[t0 * 256u + r1] = static_cast<int16_t>(max(-32768, min(32767, c[o][2] >> 5)));
                sm_out[t1 * 256u + r1] = static_cast<int16_t>(max(-32768, min(32767, c[o][3] >> 5)));
            }
            __syncthreads();
            #pragma unroll
            for (uint32_t k = 0u; k < 2u; ++k) {
                const uint32_t idx = k * 512u + threadIdx.x;
                const uint32_t t8 = idx >> 7;
                const uint32_t pair = idx & 127u;
                const uint32_t tok = o * 8u + t8;
                const uint32_t row0 = row_base + pair * 2u;
                if (tok < a.n_tok && row0 < a.vocab) {
                    const uint32_t packed = *reinterpret_cast<const uint32_t*>(sm_out + t8 * 256u + pair * 2u);
                    *reinterpret_cast<uint32_t*>(a.out + static_cast<uint64_t>(tok) * a.vocab + row0) = packed;
                }
            }
        }
    }
}

// Exact G256 candidate refinement fused directly into sortable-u64 atomicMax argmax.
__global__ void __launch_bounds__(128) glm_target_head_refine_argmax_kernel(TargetHeadRefineArgmaxArgs a) {
    __shared__ uint64_t sm_k[4];
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t m_eff = a.m < a.vocab ? a.m : a.vocab;
    const uint32_t m_idx = blockIdx.x * 4u + warp;
    const uint32_t t = blockIdx.y;
    uint64_t key = 0ull;
    if (m_idx < m_eff) {
        const uint32_t row = loopy_ld_act(a.cands + static_cast<uint64_t>(t) * a.m + m_idx);
        const uint8_t* wrow = a.head_row_q + static_cast<uint64_t>(row) * a.n_groups * 128u + lane * 4u;
        const int8_t* arow = a.codes + static_cast<uint64_t>(t) * a.code_stride + lane * 8u;
        const float2* srow = a.head_row_sc + static_cast<uint64_t>(row) * a.n_groups;
        const int32_t* grow = a.gsum + static_cast<uint64_t>(t) * a.gsum_stride;
        float acc = 0.0f;
        for (uint32_t g = 0; g < a.n_groups; ++g) {
            const uint32_t packed = __ldg(reinterpret_cast<const uint32_t*>(wrow + g * 128u));
            const uint2 act8 = __ldg(reinterpret_cast<const uint2*>(arow + g * 256u));
            const int32_t q_lo = static_cast<int32_t>(packed & 0x0F0F0F0Fu);
            const int32_t q_hi = static_cast<int32_t>((packed >> 4) & 0x0F0F0F0Fu);
            int32_t dot = __dp4a(q_lo, static_cast<int32_t>(act8.x), __dp4a(q_hi, static_cast<int32_t>(act8.y), 0));
            dot = warp_sum_i(dot);
            if (lane == 0u) {
                const float2 sc = __ldg(srow + g);
                const int32_t gs = loopy_ld_act(grow + g);
                acc = fmaf(sc.x, static_cast<float>(dot - 8 * gs), fmaf(sc.y, static_cast<float>(gs), acc));
            }
        }
        if (lane == 0u) {
            key = pack_argmax_key(acc * loopy_ld_act(a.scale + t), row);
        }
    }
    if (lane == 0u) {
        sm_k[warp] = key;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        uint64_t best = u64_max(u64_max(sm_k[0], sm_k[1]), u64_max(sm_k[2], sm_k[3]));
        if (best != 0ull) {
            atomic_max_u64_filtered(a.head_best + t, best);
        }
    }
}

struct TopkIndexedArgs {
    const float* val;    // [n_tok][m]
    const uint32_t* key; // [n_tok][m]
    uint32_t* cand;      // [n_tok][GLM_MAX_TOPK]
    float* unary;        // [n_tok][GLM_MAX_TOPK]
    uint32_t m;
    uint32_t top_k;
    float logit_scale;
    float softcap;
};

__global__ void __launch_bounds__(1024) glm_topk_indexed_kernel(TopkIndexedArgs a) {
    __shared__ float cval[4096];
    __shared__ uint32_t ckey[4096];
    __shared__ float rv[32];
    __shared__ uint32_t ri[32];
    __shared__ uint32_t rs[32];
    __shared__ uint32_t sel[GLM_MAX_TOPK];
    __shared__ float sel_v[GLM_MAX_TOPK];
    const uint32_t t = blockIdx.x;
    const float* v = a.val + static_cast<uint64_t>(t) * a.m;
    const uint32_t* k = a.key + static_cast<uint64_t>(t) * a.m;
    for (uint32_t s = threadIdx.x; s < a.m; s += 1024u) {
        cval[s] = loopy_ld_act(v + s);
        ckey[s] = loopy_ld_act(k + s);
    }
    __syncthreads();
    block_top(cval, ckey, a.m, a.top_k, sel, sel_v, rv, ri, rs);
    if (threadIdx.x < a.top_k) {
        float x = sel_v[threadIdx.x];
        if (a.logit_scale != 0.0f) x *= a.logit_scale;
        if (a.softcap > 0.0f) x = a.softcap * tanhf(x / a.softcap);
        a.cand[t * GLM_MAX_TOPK + threadIdx.x] = ckey[sel[threadIdx.x]];
        a.unary[t * GLM_MAX_TOPK + threadIdx.x] = x;
    }
}

struct SelectorArgs {
    const GlmStep* st;
    const uint32_t* cand;   // [n_slots][GLM_MAX_TOPK], slot s is block token s + 1
    const float* unary;     // [n_slots][GLM_MAX_TOPK]
    const float* gate;      // [gate_seg][n_slots][rank]
    uint64_t gate_seg_stride;
    uint32_t gate_seg;
    const uint16_t* prev;   // bf16 [vocab][rank]
    const uint16_t* next;   // bf16 [vocab][rank]
    float* scores;          // [n_slots][GLM_MAX_TOPK * GLM_MAX_TOPK], index i + top_k * j
    uint32_t rank;
    uint32_t top_k;
    float softcap;          // applied after the correction when > 0
};

// scores[i + top_k * j] = unary[i] + sum_r next[cand_i][r] * (prev[pred_j][r] * gate[r]). The
// predecessor of the first slot is the anchor token for every j.
__global__ void __launch_bounds__(256) glm_selector_kernel(SelectorArgs a) {
    LOOPY_PDL_ENTRY();
    const uint32_t s = blockIdx.x;
    const uint32_t i = threadIdx.x % GLM_MAX_TOPK;
    const uint32_t j = threadIdx.x / GLM_MAX_TOPK;
    if (i >= a.top_k || j >= a.top_k) {
        return;
    }
    const uint32_t tok = loopy_ld_act(a.cand + s * GLM_MAX_TOPK + i);
    const uint32_t pred = s == 0u
        ? loopy_ld_act(&a.st->tok[0])
        : loopy_ld_act(a.cand + (s - 1u) * GLM_MAX_TOPK + j);
    const uint16_t* nx = a.next + static_cast<uint64_t>(tok) * a.rank;
    const uint16_t* pv = a.prev + static_cast<uint64_t>(pred) * a.rank;
    const uint32_t gseg = a.gate_seg > 0u ? a.gate_seg : 1u;
    float acc = 0.0f;
    for (uint32_t r = 0; r < a.rank; ++r) {
        const float gv = ld_parts(a.gate, a.gate_seg_stride, gseg, static_cast<uint64_t>(s) * a.rank + r);
        acc = fmaf(bf16_to_f32(__ldg(nx + r)), bf16_to_f32(__ldg(pv + r)) * gv, acc);
    }
    float v = loopy_ld_act(a.unary + s * GLM_MAX_TOPK + i) + acc;
    if (a.softcap > 0.0f) {
        v = a.softcap * tanhf(v / a.softcap);
    }
    a.scores[static_cast<uint64_t>(s) * GLM_MAX_TOPK * GLM_MAX_TOPK + i + a.top_k * j] = v;
}

// ---------------------------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------------------------

#define GLM_TRY(expr)                               \
    do {                                            \
        const cudaError_t glm_e_ = (expr);          \
        if (glm_e_ != cudaSuccess) {                \
            return glm_e_;                          \
        }                                           \
    } while (0)

struct Mat {
    uint8_t* tiles = nullptr;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t n_rt = 0;
    uint32_t n_groups = 0;
    uint32_t split = 1;
    uint32_t intra_k = 1;
    bool f16_scales = false;
};

// Device allocations of one context, freed together.
struct Arena {
    std::vector<void*> ptrs;
    uint64_t bytes = 0;

    template <typename T>
    cudaError_t alloc(T** out, uint64_t n) {
        void* p = nullptr;
        const uint64_t nb = (n == 0 ? 1 : n) * sizeof(T);
        GLM_TRY(cudaMalloc(&p, nb));
        ptrs.push_back(p);
        bytes += nb;
        *out = static_cast<T*>(p);
        return cudaSuccess;
    }

    template <typename T>
    cudaError_t upload(T** out, const T* src, uint64_t n) {
        GLM_TRY(alloc(out, n));
        return cudaMemcpy(*out, src, n * sizeof(T), cudaMemcpyHostToDevice);
    }

    void release() {
        for (void* p : ptrs) {
            cudaFree(p);
        }
        ptrs.clear();
        bytes = 0;
    }
};

// Activation buffers a chain of matmuls shares.
struct ActBufs {
    int8_t* codes = nullptr;
    int8_t* codes_hi = nullptr;
    float* scale = nullptr;
    int32_t* gsum = nullptr;
    uint32_t* amax_u32 = nullptr;
    uint32_t code_stride = 0;
    uint32_t gsum_stride = 0;
};

// LOOPY_GLIMMER_PROFILE=1: every launch runs alone between two stream syncs (no graphs, no
// overlap) and its time is summed by pass and tag. The table goes to stderr when the target
// context is destroyed.
struct Prof {
    bool on = false;
    std::map<std::string, std::pair<double, uint64_t>> t;
};

Prof& prof() {
    static Prof p = [] {
        Prof q;
        const char* e = getenv("LOOPY_GLIMMER_PROFILE");
        q.on = e != nullptr && e[0] == '1';
        return q;
    }();
    return p;
}

void prof_dump() {
    Prof& p = prof();
    if (!p.on || p.t.empty()) {
        return;
    }
    std::vector<std::pair<std::string, std::pair<double, uint64_t>>> rows(p.t.begin(), p.t.end());
    std::map<std::string, double> pass_ms;
    for (const auto& r : rows) {
        pass_ms[r.first.substr(0, r.first.find(' '))] += r.second.first;
    }
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    fprintf(stderr, "[glimmer profile] pass tag: total ms, launches, us per launch, share of the pass\n");
    for (const auto& r : rows) {
        const double tot = pass_ms[r.first.substr(0, r.first.find(' '))];
        fprintf(stderr, "[glimmer profile] %-28s %10.2f ms %8llu  %9.1f us  %5.1f%%\n", r.first.c_str(), r.second.first,
                static_cast<unsigned long long>(r.second.second), 1000.0 * r.second.first / static_cast<double>(r.second.second),
                100.0 * r.second.first / tot);
    }
    p.t.clear();
}

uint32_t sm_count() {
    static const uint32_t n = [] {
        int dev = 0;
        int sm = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sm <= 0) {
            return 128u;
        }
        return static_cast<uint32_t>(sm);
    }();
    return n;
}

uint32_t max_smem_optin() {
    static const uint32_t n = [] {
        int dev = 0;
        int smem = 0;
        if (cudaGetDevice(&dev) != cudaSuccess
            || cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess
            || smem <= 0) {
            return 49152u;
        }
        return static_cast<uint32_t>(smem);
    }();
    return n;
}

bool gemm_tiled_on() {
    static const bool on = [] {
        const char* v = std::getenv("LOOPY_GLIMMER_TILED");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

// Largest pass that still takes SMEM-free glm_gemm_kernel on o/qkvg/down (LOOPY_GLIMMER_TILED_MIN).
// Default 32 uses glm_gemm_kernel<4> on qkvg/o/down at n=17..32 (best R024=11.57, R032=12.06)
// and piped glm_gemm_tiled_kernel on gu (n>=17) and all matrices at n>=33.
uint32_t gemm_tiled_min() {
    static const uint32_t n = [] {
        const char* v = std::getenv("LOOPY_GLIMMER_TILED_MIN");
        const int x = v != nullptr ? atoi(v) : 32;
        return static_cast<uint32_t>(x < 16 ? 16 : (x > 128 ? 128 : x));
    }();
    return n;
}

uint32_t env_u32(const char*, uint32_t);

struct Launcher {
    cudaStream_t stream = nullptr;
    bool pdl = true;
    bool act16 = false;
    bool is_dfl = false;
    // Passes of more than 16 tokens use glm_gemm_tiled_kernel (LOOPY_GLIMMER_TILED=0: never).
    bool tiled = gemm_tiled_on();
    glm_fp4::Block *fp_weights = nullptr, *fp_acts = nullptr;
    float *scratch = nullptr, *maxima = nullptr;
    uint32_t n_sm = sm_count();
    // Profile labels: the pass ("T016" is a target pass of 16 tokens) and the next launch.
    mutable char pass[16] = "?";
    mutable const char* tag = nullptr;

    template <typename K, typename A>
    cudaError_t run(K kernel, dim3 grid, dim3 block, size_t smem, const A& args) const {
        Prof& p = prof();
        if (!p.on) {
            return loopy_launch_pdl_if(pdl, kernel, grid, block, smem, stream, args);
        }
        cudaStreamSynchronize(stream);
        const auto t0 = std::chrono::steady_clock::now();
        const cudaError_t err = loopy_launch_pdl_if(false, kernel, grid, block, smem, stream, args);
        cudaStreamSynchronize(stream);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        auto& e = p.t[std::string(pass) + " " + (tag != nullptr ? tag : "other")];
        e.first += ms;
        e.second += 1;
        tag = nullptr;
        return err;
    }

    cudaError_t quant_direct(const QuantDirectArgs& qa, uint32_t n_tok) const {
        if (env_u32("LOOPY_GLIMMER_QUANT_WARPS", 8u) == 4u) {
            const dim3 grid((qa.k / 256u + 3u) / 4u, n_tok);
            return pdl ? run(glm_quant_direct_v5_kernel<4u, true>, grid, dim3(128), 0, qa)
                       : run(glm_quant_direct_v5_kernel<4u, false>, grid, dim3(128), 0, qa);
        }
        const dim3 grid((qa.k / 256u + 7u) / 8u, n_tok);
        return pdl ? run(glm_quant_direct_pdl_kernel, grid, dim3(256), 0, qa)
                   : run(glm_quant_direct_kernel, grid, dim3(256), 0, qa);
    }

    cudaError_t vec(const VecArgs& a, uint32_t n_tok) const {
        if (tag == nullptr) {
            tag = "vec";
        }
        if (a.mode == 0u && a.conv_dyn == nullptr && a.wide == nullptr && a.k <= 8192u && a.k % 256u == 0u
            && env_u32("LOOPY_GLIMMER_VEC_REG", 1u)) {
            if (env_u32("LOOPY_GLIMMER_VEC_REG_V5", 0u)) {
                const dim3 blk((a.k / 256u) * 32u);
                if (a.raw_seg <= 1u) {
                    return pdl ? run(glm_vec_reg_v5_kernel<true, 1>, dim3(n_tok), blk, 0, a)
                               : run(glm_vec_reg_v5_kernel<false, 1>, dim3(n_tok), blk, 0, a);
                }
                if (a.raw_seg == 4u) {
                    return pdl ? run(glm_vec_reg_v5_kernel<true, 4>, dim3(n_tok), blk, 0, a)
                               : run(glm_vec_reg_v5_kernel<false, 4>, dim3(n_tok), blk, 0, a);
                }
                if (a.raw_seg == 6u) {
                    return pdl ? run(glm_vec_reg_v5_kernel<true, 6>, dim3(n_tok), blk, 0, a)
                               : run(glm_vec_reg_v5_kernel<false, 6>, dim3(n_tok), blk, 0, a);
                }
            }
            return pdl ? run(glm_vec_reg_kernel<true>, dim3(n_tok), dim3((a.k / 256u) * 32u), 0, a)
                       : run(glm_vec_reg_kernel<false>, dim3(n_tok), dim3((a.k / 256u) * 32u), 0, a);
        }
        if (scratch && (a.mode == 1u || (a.conv_dyn && !a.conv_side && a.codes && !a.res)) && n_tok <= 16) {
            PackArgs p = {a,scratch,maxima,(a.k+2047u)/2048u};
            GLM_TRY(run(glm_transform_kernel, dim3(p.chunks,n_tok),dim3(256),0,p));
            tag = "vec_pack";
            return run(glm_pack_kernel, dim3(n_tok),dim3(512),0,p);
        }
        const uint32_t in_smem = a.wide != nullptr ? 0u : a.k;
        return run(glm_vec_kernel, dim3(n_tok), dim3(kVThreads), (kVWarps + in_smem) * sizeof(float), a);
    }

    // out[split][..][m.rows] = m . codes for tokens tok_off .. tok_off + n_tok of the buffers.
    cudaError_t gemm(const Mat& m, const ActBufs& b, uint32_t tok_off, uint32_t n_tok, float* out, uint64_t out_seg_stride, bool fuse_gu = false, uint64_t* head_best = nullptr, bool ygu_bf16 = false) const {
        const char* label = tag != nullptr ? tag : "gemm";
        const auto args = [&](uint32_t off, uint32_t n) {
            GemmArgs a = {};
            a.tiles = m.tiles;
            a.codes = b.codes + static_cast<uint64_t>(tok_off + off) * b.code_stride;
            a.codes_hi = b.codes_hi != nullptr ? b.codes_hi + static_cast<uint64_t>(tok_off + off) * b.code_stride : nullptr;
            a.scale = b.scale + tok_off + off;
            a.gsum = b.gsum + static_cast<uint64_t>(tok_off + off) * b.gsum_stride;
            a.out = out + static_cast<uint64_t>(off) * (fuse_gu ? (m.rows >> 1) : m.rows);
            a.amax = (fuse_gu && b.amax_u32 != nullptr) ? (b.amax_u32 + tok_off + off) : nullptr;
            a.head_best = head_best != nullptr ? (head_best + off) : nullptr;
            a.out_seg_stride = out_seg_stride;
            a.n_rt = m.n_rt;
            a.n_groups = m.n_groups;
            a.k_split = m.split;
            a.n_tok = n;
            a.code_stride = b.code_stride;
            a.gsum_stride = b.gsum_stride;
            a.out_stride = m.rows;
            a.intra_k = m.intra_k;
            a.ygu_bf16 = (fuse_gu && ygu_bf16) ? 1u : 0u;
            return a;
        };
        if (fp_weights && n_tok >= 128 && m.split == 1 && !act16 && head_best == nullptr) {
            glm_fp4::Args p = {args(0, n_tok), fp_weights, fp_acts};
            const uint32_t k = m.n_groups * 4;
            GLM_TRY(run(glm_fp4::convert<true>, dim3((m.rows * k + 63) / 64), dim3(256), 0, p));
            GLM_TRY(run(glm_fp4::convert<false>, dim3((n_tok * k + 63) / 64), dim3(256), 0, p));
            return run(glm_fp4::product, dim3((m.n_rt + 7) / 8, (n_tok + 63) / 64), dim3(256), 0, p);
        }
        // Vocab LM head (n_rt >= 4096) and fused GU use SMEM-tiled kernels for n_tok > 16;
        // o/qkvg/down use zero-spill glm_gemm_intra_split_kernel (y_seg=1) when pass_matrix
        // activates intra_k (n <= LOOPY_GLIMMER_INTRA_MAX_N, default 16), and exact matching
        // external split-K with 170-SM balanced WARPS=16 glm_gemm_v5_w16_kernel for n = 17..64.
        const uint32_t tiled_min = m.n_rt >= 4096u
            ? env_u32("LOOPY_GLIMMER_TILED_MIN_HEAD", 16u)
            : (fuse_gu ? env_u32("LOOPY_GLIMMER_TILED_MIN_GU", 16u) : gemm_tiled_min());
        const bool use_intra = !act16 && !is_dfl && !fuse_gu && head_best == nullptr && m.split == 1u && m.intra_k > 1u;
        if (use_intra) {
            const uint32_t wk = m.intra_k;
            const bool gemm4_v5 = env_u32("LOOPY_GLIMMER_GEMM4_V5", 1u) != 0u;
            const auto run_intra = [&](auto ntg_c, auto wk_c, auto f16_c, const GemmArgs& a) {
                constexpr int N = decltype(ntg_c)::value;
                constexpr int WK = decltype(wk_c)::value;
                constexpr bool F = decltype(f16_c)::value;
                return pdl
                    ? run(glm_gemm_intra_split_kernel<N, WK, F, true>, dim3(m.n_rt), dim3(WK * 32u), 0, a)
                    : run(glm_gemm_intra_split_kernel<N, WK, F, false>, dim3(m.n_rt), dim3(WK * 32u), 0, a);
            };
            const auto run_intra_v5 = [&](auto noct_c, auto wk_c, auto f16_c, const GemmArgs& a) {
                constexpr int NC = decltype(noct_c)::value;
                constexpr int WK = decltype(wk_c)::value;
                constexpr bool F = decltype(f16_c)::value;
                return pdl
                    ? run(glm_gemm_intra_v5_kernel<NC, WK, F, true>, dim3(m.n_rt), dim3(WK * 32u), 0, a)
                    : run(glm_gemm_intra_v5_kernel<NC, WK, F, false>, dim3(m.n_rt), dim3(WK * 32u), 0, a);
            };
            const auto disp_wk = [&](auto ntg_c, auto f16_c, const GemmArgs& a) -> cudaError_t {
                if (wk == 2u) return run_intra(ntg_c, std::integral_constant<int, 2>{}, f16_c, a);
                if (wk == 6u) return run_intra(ntg_c, std::integral_constant<int, 6>{}, f16_c, a);
                if (wk == 8u) return run_intra(ntg_c, std::integral_constant<int, 8>{}, f16_c, a);
                return run_intra(ntg_c, std::integral_constant<int, 4>{}, f16_c, a);
            };
            const auto disp_intra = [&](uint32_t ntg, auto f16_c, const GemmArgs& a) -> cudaError_t {
                if (ntg == 1u) return disp_wk(std::integral_constant<int, 1>{}, f16_c, a);
                if (ntg == 2u) return disp_wk(std::integral_constant<int, 2>{}, f16_c, a);
                if (ntg == 4u) return disp_wk(std::integral_constant<int, 4>{}, f16_c, a);
                if (ntg == 6u) return disp_wk(std::integral_constant<int, 6>{}, f16_c, a);
                return disp_wk(std::integral_constant<int, 8>{}, f16_c, a);
            };
            const auto disp_intra_v5 = [&](uint32_t n_sub, auto f16_c, const GemmArgs& a) -> cudaError_t {
                if (n_sub <= 24u) {
                    return (wk == 6u)
                        ? run_intra_v5(std::integral_constant<int, 3>{}, std::integral_constant<int, 6>{}, f16_c, a)
                        : run_intra_v5(std::integral_constant<int, 3>{}, std::integral_constant<int, 4>{}, f16_c, a);
                }
                return (wk == 6u)
                    ? run_intra_v5(std::integral_constant<int, 4>{}, std::integral_constant<int, 6>{}, f16_c, a)
                    : run_intra_v5(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, f16_c, a);
            };
            for (uint32_t off = 0u; off < n_tok; off += 64u) {
                const uint32_t n = n_tok - off < 64u ? n_tok - off : 64u;
                const GemmArgs a = args(off, n);
                tag = label;
                if (gemm4_v5 && (wk == 4u || wk == 6u) && n >= 17u && n <= 32u) {
                    GLM_TRY(m.f16_scales ? disp_intra_v5(n, std::true_type{}, a) : disp_intra_v5(n, std::false_type{}, a));
                } else {
                    const uint32_t ntg = n <= 8u ? 1u : (n <= 16u ? 2u : (n <= 32u ? 4u : (n <= 48u ? 6u : 8u)));
                    GLM_TRY(m.f16_scales ? disp_intra(ntg, std::true_type{}, a) : disp_intra(ntg, std::false_type{}, a));
                }
            }
            tag = nullptr;
            return cudaSuccess;
        }
        // Wave 5.4: Full-NOCT single-pass weight-unpack WARPS=16 piped GEMM (NOCT=2|4|6|8, 1-group-ahead
        // scale prefetch, wide 2/4-barrier coalesced float4 GU epilogue, 170-SM balanced, STACK == 0).
        // Knobs (defaults match #157 proven winner: GU=1, GU_MIN_N=8, BAL=1, OTHER=0, COALESCE_EPI=1):
        //   LOOPY_GLIMMER_V5_W16_GU=1|0          (default 1: piped full-NOCT; 0: legacy)
        //   LOOPY_GLIMMER_V5_W16_GU_MIN_N=8      (default 8: R016..R064; sweep 8|16|32)
        //   LOOPY_GLIMMER_V5_W16_OTHER=0|1|2     (default 0: legacy; 1: piped; 2: unpiped __ldg-w 168-SM)
        //   LOOPY_GLIMMER_V5_W16_OTHER_MIN_N=32  (default 32; sweep 16|32)
        //   LOOPY_GLIMMER_V5_W16_BAL=1|0         (default 1: 170/168-SM balanced; 0: 156/136/104)
        //   LOOPY_GLIMMER_V5_GU_COALESCE_EPI=1|0 (default 1: wide float4 2/4-bar; 0: 2-bar direct)
        if (!act16 && !is_dfl && tiled && head_best == nullptr && m.n_rt < 4096u && n_tok <= 64u) {
            const uint32_t gu_min_n = env_u32("LOOPY_GLIMMER_V5_W16_GU_MIN_N", 8u);
            const uint32_t oth_min_n = env_u32("LOOPY_GLIMMER_V5_W16_OTHER_MIN_N", 32u);
            const uint32_t oth_mode = env_u32("LOOPY_GLIMMER_V5_W16_OTHER", 0u);
            if (!fuse_gu && oth_mode == 2u && n_tok > oth_min_n && n_tok > 16u) {
                const uint32_t noct = n_tok <= 32u ? 4u : (n_tok <= 48u ? 6u : 8u);
                const uint32_t smem_u = 2u * GLM_TILED_SLAB(noct);
                const GemmArgs a = args(0u, n_tok);
                const bool bal = env_u32("LOOPY_GLIMMER_V5_W16_BAL", 1u) != 0u;
                const uint32_t min_rb = (m.n_rt + 15u) / 16u;
                const uint32_t target_rb = (n_sm > 0u) ? (n_sm / m.split) : min_rb;
                const uint32_t n_rb = (bal && target_rb > 0u && m.n_rt >= target_rb && min_rb <= target_rb) ? target_rb : min_rb;
                const dim3 ugrid(n_rb, m.split);
                tag = label;
                const auto run_unp = [&](auto noct_c, auto f16_c) {
                    constexpr int NC = decltype(noct_c)::value;
                    constexpr bool F = decltype(f16_c)::value;
                    return pdl
                        ? run(glm_gemm_v5_other_unpiped_kernel<NC, F, true>, ugrid, dim3(512), smem_u, a)
                        : run(glm_gemm_v5_other_unpiped_kernel<NC, F, false>, ugrid, dim3(512), smem_u, a);
                };
                const auto disp_unp = [&](auto f16_c) -> cudaError_t {
                    if (noct == 4u) return run_unp(std::integral_constant<int, 4>{}, f16_c);
                    if (noct == 6u) return run_unp(std::integral_constant<int, 6>{}, f16_c);
                    return run_unp(std::integral_constant<int, 8>{}, f16_c);
                };
                return m.f16_scales ? disp_unp(std::true_type{}) : disp_unp(std::false_type{});
            }
            const bool use_v5 = !pdl && (fuse_gu
                ? (m.split == 1u && n_tok > gu_min_n && env_u32("LOOPY_GLIMMER_V5_W16_GU", 1u) != 0u)
                : (n_tok > oth_min_n && oth_mode == 1u));
            if (use_v5) {
                const uint32_t noct = n_tok <= 16u ? 2u : (n_tok <= 32u ? 4u : (n_tok <= 48u ? 6u : 8u));
                const bool coal_epi = fuse_gu && env_u32("LOOPY_GLIMMER_V5_GU_COALESCE_EPI", 1u) != 0u;
                const uint32_t smem_v5 = 2u * GLM_TILED_PIPE_SLAB(noct, 16u);
                if (smem_v5 <= max_smem_optin()) {
                    const GemmArgs a = args(0u, n_tok);
                    const bool bal = env_u32("LOOPY_GLIMMER_V5_W16_BAL", 1u) != 0u;
                    dim3 v5_grid;
                    if (fuse_gu) {
                        const uint32_t half_rt = m.n_rt >> 1;
                        const uint32_t min_ctas = (half_rt + 7u) / 8u;
                        const uint32_t g_ctas = (bal && n_sm > 0u && half_rt >= n_sm && min_ctas <= n_sm) ? n_sm : min_ctas;
                        v5_grid = dim3(g_ctas, 1u);
                    } else {
                        const uint32_t min_rb = (m.n_rt + 15u) / 16u;
                        const uint32_t target_rb = (n_sm > 0u) ? (n_sm / m.split) : min_rb;
                        const uint32_t n_rb = (bal && target_rb > 0u && m.n_rt >= target_rb && min_rb <= target_rb) ? target_rb : min_rb;
                        v5_grid = dim3(n_rb, m.split);
                    }
                    tag = label;
                    const auto run_v5_w16 = [&](auto noct_c, auto gu_c, auto f16_c, auto coal_c) {
                        constexpr int NC = decltype(noct_c)::value;
                        constexpr bool G = decltype(gu_c)::value;
                        constexpr bool F = decltype(f16_c)::value;
                        constexpr bool CE = decltype(coal_c)::value;
                        return run(glm_gemm_v5_w16_kernel<NC, G, F, false, CE>, v5_grid, dim3(512), smem_v5, a);
                    };
                    const auto disp_v5_gp = [&](auto noct_c, auto f16_c) -> cudaError_t {
                        if (fuse_gu) {
                            return coal_epi
                                ? run_v5_w16(noct_c, std::true_type{}, f16_c, std::true_type{})
                                : run_v5_w16(noct_c, std::true_type{}, f16_c, std::false_type{});
                        }
                        return run_v5_w16(noct_c, std::false_type{}, f16_c, std::false_type{});
                    };
                    const auto disp_v5 = [&](auto f16_c) -> cudaError_t {
                        if (noct == 2u) return disp_v5_gp(std::integral_constant<int, 2>{}, f16_c);
                        if (noct == 4u) return disp_v5_gp(std::integral_constant<int, 4>{}, f16_c);
                        if (noct == 6u) return disp_v5_gp(std::integral_constant<int, 6>{}, f16_c);
                        return disp_v5_gp(std::integral_constant<int, 8>{}, f16_c);
                    };
                    return m.f16_scales ? disp_v5(std::true_type{}) : disp_v5(std::false_type{});
                }
            }
        }
        if (!act16 && tiled && n_tok > tiled_min) {
            const GemmArgs a = args(0u, n_tok);
            const uint32_t tiled_warps = env_u32("LOOPY_GLIMMER_TILED_WARPS", 0u);
            const uint32_t gu_pipe_w = env_u32("LOOPY_GLIMMER_GU_PIPE_W", 0u);
            // 0=off, 1=all piped (2s W16 / 3s W8), 2=all 2-stage, 3=3-stage W8,
            // 4=default hybrid (2-stage for noct==4 / n<=32, unpiped for noct==8 / n>=33).
            const uint32_t pipe_mode = env_u32("LOOPY_GLIMMER_TILED_PIPE", 4u);
            const uint32_t noct = n_tok <= 32u ? 4u : (n_tok <= 64u ? 8u : 16u);
            const uint32_t gx = (n_tok + 8u * noct - 1u) / (8u * noct);
            uint32_t w;
            if (fuse_gu && noct == 4u && (gu_pipe_w == 8u || gu_pipe_w == 16u)) {
                w = gu_pipe_w;
            } else if (tiled_warps == 4u || tiled_warps == 8u || tiled_warps == 16u) {
                w = tiled_warps;
            } else if (pipe_mode == 3u && noct <= 8u) {
                w = 8u;
            } else {
                w = (fuse_gu && noct == 8u) ? 8u : 16u;
            }
            const uint32_t wf = fuse_gu
                ? (w < 8u ? 8u : w)
                : ((noct == 16u && w == 4u) ? 8u : w);
            const dim3 tgrid(gx, ((m.n_rt + wf - 1u) / wf) * m.split);
            tag = label;
            const uint32_t max_smem = max_smem_optin();
            const bool use_pipe = !pdl && pipe_mode != 0u && noct <= 8u && (wf == 8u || wf == 16u)
                && (pipe_mode != 4u || noct == 4u);
            if (use_pipe) {
                const uint32_t want_stages = (wf == 8u && pipe_mode != 2u && pipe_mode != 4u) ? 3u : 2u;
                const uint32_t smem3 = 3u * GLM_TILED_PIPE_SLAB(noct, wf);
                const uint32_t smem2 = 2u * GLM_TILED_PIPE_SLAB(noct, wf);
                const uint32_t stages = (want_stages == 3u && smem3 <= max_smem)
                    ? 3u
                    : (smem2 <= max_smem ? 2u : 0u);
                if (stages != 0u) {
                    const uint32_t pbytes = stages * GLM_TILED_PIPE_SLAB(noct, wf);
                    const auto run_pipe = [&](auto noct_c, auto gu_c, auto w_c, auto f16_c, auto st_c) {
                        constexpr int NC = decltype(noct_c)::value;
                        constexpr bool G = decltype(gu_c)::value;
                        constexpr int W = decltype(w_c)::value;
                        constexpr bool F = decltype(f16_c)::value;
                        constexpr int ST = decltype(st_c)::value;
                        return run(glm_gemm_tiled_kernel<NC, true, G, W, F, false, ST>, tgrid, dim3(W * 32u), pbytes, a);
                    };
                    const auto disp_pipe = [&](auto f16_c) -> cudaError_t {
                        if (fuse_gu) {
                            if (noct == 4u) {
                                if (wf == 8u) return stages == 3u
                                    ? run_pipe(std::integral_constant<int, 4>{}, std::true_type{}, std::integral_constant<int, 8>{}, f16_c, std::integral_constant<int, 3>{})
                                    : run_pipe(std::integral_constant<int, 4>{}, std::true_type{}, std::integral_constant<int, 8>{}, f16_c, std::integral_constant<int, 2>{});
                                return run_pipe(std::integral_constant<int, 4>{}, std::true_type{}, std::integral_constant<int, 16>{}, f16_c, std::integral_constant<int, 2>{});
                            }
                            if (wf == 8u) return stages == 3u
                                ? run_pipe(std::integral_constant<int, 8>{}, std::true_type{}, std::integral_constant<int, 8>{}, f16_c, std::integral_constant<int, 3>{})
                                : run_pipe(std::integral_constant<int, 8>{}, std::true_type{}, std::integral_constant<int, 8>{}, f16_c, std::integral_constant<int, 2>{});
                            return run_pipe(std::integral_constant<int, 8>{}, std::true_type{}, std::integral_constant<int, 16>{}, f16_c, std::integral_constant<int, 2>{});
                        }
                        if (noct == 4u) {
                            if (wf == 8u) return stages == 3u
                                ? run_pipe(std::integral_constant<int, 4>{}, std::false_type{}, std::integral_constant<int, 8>{}, f16_c, std::integral_constant<int, 3>{})
                                : run_pipe(std::integral_constant<int, 4>{}, std::false_type{}, std::integral_constant<int, 8>{}, f16_c, std::integral_constant<int, 2>{});
                            return run_pipe(std::integral_constant<int, 4>{}, std::false_type{}, std::integral_constant<int, 16>{}, f16_c, std::integral_constant<int, 2>{});
                        }
                        if (wf == 8u) return stages == 3u
                            ? run_pipe(std::integral_constant<int, 8>{}, std::false_type{}, std::integral_constant<int, 8>{}, f16_c, std::integral_constant<int, 3>{})
                            : run_pipe(std::integral_constant<int, 8>{}, std::false_type{}, std::integral_constant<int, 8>{}, f16_c, std::integral_constant<int, 2>{});
                        return run_pipe(std::integral_constant<int, 8>{}, std::false_type{}, std::integral_constant<int, 16>{}, f16_c, std::integral_constant<int, 2>{});
                    };
                    return m.f16_scales ? disp_pipe(std::true_type{}) : disp_pipe(std::false_type{});
                }
            }
            const auto run_tiled = [&](auto noct_c, auto gu_c, auto w_c, auto f16_c) {
                constexpr int NC = decltype(noct_c)::value;
                constexpr bool G = decltype(gu_c)::value;
                constexpr int W = decltype(w_c)::value;
                constexpr bool F = decltype(f16_c)::value;
                return pdl
                    ? run(glm_gemm_tiled_kernel<NC, false, G, W, F, true>, tgrid, dim3(W * 32u), 2u * GLM_TILED_SLAB(NC), a)
                    : run(glm_gemm_tiled_kernel<NC, false, G, W, F, false>, tgrid, dim3(W * 32u), 2u * GLM_TILED_SLAB(NC), a);
            };
            const auto dispatch_tiled = [&](auto f16_c) -> cudaError_t {
                if (fuse_gu) {
                    if (noct == 4u) {
                        return wf == 8u ? run_tiled(std::integral_constant<int, 4>{}, std::true_type{}, std::integral_constant<int, 8>{}, f16_c)
                                        : run_tiled(std::integral_constant<int, 4>{}, std::true_type{}, std::integral_constant<int, 16>{}, f16_c);
                    }
                    if (noct == 8u) {
                        return wf == 8u ? run_tiled(std::integral_constant<int, 8>{}, std::true_type{}, std::integral_constant<int, 8>{}, f16_c)
                                        : run_tiled(std::integral_constant<int, 8>{}, std::true_type{}, std::integral_constant<int, 16>{}, f16_c);
                    }
                    return cudaErrorInvalidValue;
                }
                if (noct == 4u) {
                    if (wf == 4u) return run_tiled(std::integral_constant<int, 4>{}, std::false_type{}, std::integral_constant<int, 4>{}, f16_c);
                    return wf == 8u ? run_tiled(std::integral_constant<int, 4>{}, std::false_type{}, std::integral_constant<int, 8>{}, f16_c)
                                    : run_tiled(std::integral_constant<int, 4>{}, std::false_type{}, std::integral_constant<int, 16>{}, f16_c);
                }
                if (noct == 8u) {
                    if (wf == 4u) return run_tiled(std::integral_constant<int, 8>{}, std::false_type{}, std::integral_constant<int, 4>{}, f16_c);
                    return wf == 8u ? run_tiled(std::integral_constant<int, 8>{}, std::false_type{}, std::integral_constant<int, 8>{}, f16_c)
                                    : run_tiled(std::integral_constant<int, 8>{}, std::false_type{}, std::integral_constant<int, 16>{}, f16_c);
                }
                return wf == 8u ? run_tiled(std::integral_constant<int, 16>{}, std::false_type{}, std::integral_constant<int, 8>{}, f16_c)
                                : run_tiled(std::integral_constant<int, 16>{}, std::false_type{}, std::integral_constant<int, 16>{}, f16_c);
            };
            return m.f16_scales ? dispatch_tiled(std::true_type{}) : dispatch_tiled(std::false_type{});
        }
        // glm_gemm_kernel takes up to 128 tokens (NTG=1,2,4,6,8 single-chunk for !act16 n<=64).
        const uint32_t gwarps = is_dfl
            ? env_u32("LOOPY_GLIMMER_DFL_WARPS", act16 ? 8u : 1u)
            : env_u32("LOOPY_GLIMMER_GEMM_WARPS", 1u);
        const uint32_t gu_warps_env = env_u32("LOOPY_GLIMMER_GU_WARPS", 0u);
        const uint32_t ahead2_mask = env_u32("LOOPY_GLIMMER_AHEAD2", 2u); // bit 0: ntg=1, bit 1: ntg=2, bit 2: ntg=4
        for (uint32_t off = 0; off < n_tok; off += 128u) {
            const uint32_t n = n_tok - off < 128u ? n_tok - off : 128u;
            GemmArgs a = args(off, n);
            const uint32_t ntg = (!act16 && n <= 64u)
                ? (n <= 8u ? 1u : (n <= 16u ? 2u : (n <= 32u ? 4u : (n <= 48u ? 6u : 8u))))
                : (n <= 8u ? 1u : (n <= 16u ? 2u : 4u));
            const uint32_t chunks = (n + 8u * ntg - 1u) / (8u * ntg);
            a.tcc = chunks;
            if (fuse_gu && !act16 && chunks == 1u && m.split == 1u) {
                if (!is_dfl && env_u32("LOOPY_GLIMMER_INTRA_SPLIT_GU", 0u) == 2u) {
                    const dim3 igrid(m.n_rt >> 1);
                    const dim3 iblock(4u * 32u);
                    tag = label;
                    const auto run_igu = [&](auto ntg_c, auto f16_c) {
                        constexpr int N = decltype(ntg_c)::value;
                        constexpr bool F = decltype(f16_c)::value;
                        return pdl
                            ? run(glm_gemm_intra_gu_kernel<N, 2, F, true>, igrid, iblock, 0, a)
                            : run(glm_gemm_intra_gu_kernel<N, 2, F, false>, igrid, iblock, 0, a);
                    };
                    const auto disp_igu = [&](auto f16_c) -> cudaError_t {
                        if (ntg == 1u) return run_igu(std::integral_constant<int, 1>{}, f16_c);
                        if (ntg == 2u) return run_igu(std::integral_constant<int, 2>{}, f16_c);
                        if (ntg == 4u) return run_igu(std::integral_constant<int, 4>{}, f16_c);
                        if (ntg == 6u) return run_igu(std::integral_constant<int, 6>{}, f16_c);
                        return run_igu(std::integral_constant<int, 8>{}, f16_c);
                    };
                    GLM_TRY(m.f16_scales ? disp_igu(std::true_type{}) : disp_igu(std::false_type{}));
                    continue;
                }
                const uint32_t w = (ntg <= 2u)
                    ? ((gu_warps_env == 2u || gu_warps_env == 4u || gu_warps_env == 8u)
                        ? gu_warps_env
                        : (ntg == 1u ? 4u : 2u))
                    : 2u;
                const uint32_t pairs = w / 2u;
                a.upc = w;
                const dim3 grid((m.n_rt / 2u + pairs - 1u) / pairs);
                const dim3 block(w * 32u);
                tag = label;
                const auto run_gu = [&](auto ntg_c, auto w_c, auto f16_c) {
                    constexpr int N = decltype(ntg_c)::value;
                    constexpr int W = decltype(w_c)::value;
                    constexpr bool F = decltype(f16_c)::value;
                    constexpr bool A2 = (N == 2);
                    return pdl
                        ? run(glm_gemm_kernel<N, 1, W, A2, true, F, true>, grid, block, 0, a)
                        : run(glm_gemm_kernel<N, 1, W, A2, true, F, false>, grid, block, 0, a);
                };
                const auto disp_gu = [&](auto f16_c) -> cudaError_t {
                    if (ntg == 1u) {
                        if (w == 2u) return run_gu(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{}, f16_c);
                        if (w == 8u) return run_gu(std::integral_constant<int, 1>{}, std::integral_constant<int, 8>{}, f16_c);
                        return run_gu(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{}, f16_c);
                    }
                    if (ntg == 2u) {
                        if (w == 2u) return run_gu(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}, f16_c);
                        if (w == 8u) return run_gu(std::integral_constant<int, 2>{}, std::integral_constant<int, 8>{}, f16_c);
                        return run_gu(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, f16_c);
                    }
                    if (ntg == 4u) return run_gu(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, f16_c);
                    if (ntg == 6u) return run_gu(std::integral_constant<int, 6>{}, std::integral_constant<int, 2>{}, f16_c);
                    return run_gu(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, f16_c);
                };
                GLM_TRY(m.f16_scales ? disp_gu(std::true_type{}) : disp_gu(std::false_type{}));
                continue;
            }
            const uint32_t warps = (chunks == 1u && (gwarps == 1u || gwarps == 2u || gwarps == 4u)) ? gwarps : 8u;
            a.upc = warps / chunks;
            const uint32_t units = m.n_rt * m.split;
            const dim3 grid((units + a.upc - 1u) / a.upc);
            const dim3 block(warps * 32u);
            tag = label;
            if (!act16 && ntg >= 4u && chunks == 1u) {
                // Wave 5.5: zero-SMEM 3/4-octet single-pass rolling-prefetch upgrade to glm_gemm_kernel<4>
                // for qkvg/o/down at n=17..32 (LOOPY_GLIMMER_GEMM4_V5=1|0, default 1).
                if (!is_dfl && head_best == nullptr && n >= 17u && n <= 32u
                    && (m.rows & 15u) == 0u && (out_seg_stride & 3u) == 0u
                    && env_u32("LOOPY_GLIMMER_GEMM4_V5", 1u) != 0u) {
                    const dim3 g4_grid(m.n_rt, m.split);
                    const dim3 g4_block(32u);
                    const auto run_g4 = [&](auto noct_c, auto f16_c) {
                        constexpr int NC = decltype(noct_c)::value;
                        constexpr bool F = decltype(f16_c)::value;
                        return pdl
                            ? run(glm_gemm4_v5_kernel<NC, F, true>, g4_grid, g4_block, 0, a)
                            : run(glm_gemm4_v5_kernel<NC, F, false>, g4_grid, g4_block, 0, a);
                    };
                    const auto disp_g4 = [&](auto f16_c) -> cudaError_t {
                        return (n <= 24u)
                            ? run_g4(std::integral_constant<int, 3>{}, f16_c)
                            : run_g4(std::integral_constant<int, 4>{}, f16_c);
                    };
                    GLM_TRY(m.f16_scales ? disp_g4(std::true_type{}) : disp_g4(std::false_type{}));
                    continue;
                }
                const uint32_t wn = (warps == 2u) ? 2u : 1u;
                a.upc = wn;
                const dim3 ngrid((units + wn - 1u) / wn);
                const dim3 nblock(wn * 32u);
                const auto run_wide = [&](auto ntg_c, auto w_c, auto f16_c) {
                    constexpr int N = decltype(ntg_c)::value;
                    constexpr int W = decltype(w_c)::value;
                    constexpr bool F = decltype(f16_c)::value;
                    return pdl
                        ? run(glm_gemm_kernel<N, 1, W, false, false, F, true>, ngrid, nblock, 0, a)
                        : run(glm_gemm_kernel<N, 1, W, false, false, F, false>, ngrid, nblock, 0, a);
                };
                const auto disp_wide = [&](auto f16_c) -> cudaError_t {
                    if (ntg == 4u) return wn == 2u ? run_wide(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, f16_c)
                                                   : run_wide(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{}, f16_c);
                    if (ntg == 6u) return wn == 2u ? run_wide(std::integral_constant<int, 6>{}, std::integral_constant<int, 2>{}, f16_c)
                                                   : run_wide(std::integral_constant<int, 6>{}, std::integral_constant<int, 1>{}, f16_c);
                    return wn == 2u ? run_wide(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, f16_c)
                                    : run_wide(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{}, f16_c);
                };
                GLM_TRY(m.f16_scales ? disp_wide(std::true_type{}) : disp_wide(std::false_type{}));
                continue;
            }
            if (m.f16_scales) {
                if (!act16 && ntg <= 2u && warps == 1u) {
                    if (ntg == 1u) GLM_TRY(pdl ? run(glm_gemm_kernel<1, 1, 1, false, false, true, true>, grid, block, 0, a)
                                               : run(glm_gemm_kernel<1, 1, 1, false, false, true, false>, grid, block, 0, a));
                    else GLM_TRY(pdl ? run(glm_gemm_kernel<2, 1, 1, true, false, true, true>, grid, block, 0, a)
                                     : run(glm_gemm_kernel<2, 1, 1, true, false, true, false>, grid, block, 0, a));
                    continue;
                }
                if (!act16 && warps == 8u) {
                    if (ntg == 1u) GLM_TRY(pdl ? run(glm_gemm_kernel<1, 1, 8, false, false, true, true>, grid, block, 0, a)
                                               : run(glm_gemm_kernel<1, 1, 8, false, false, true, false>, grid, block, 0, a));
                    else if (ntg == 2u) GLM_TRY(pdl ? run(glm_gemm_kernel<2, 1, 8, true, false, true, true>, grid, block, 0, a)
                                                    : run(glm_gemm_kernel<2, 1, 8, true, false, true, false>, grid, block, 0, a));
                    else GLM_TRY(pdl ? run(glm_gemm_kernel<4, 1, 8, false, false, true, true>, grid, block, 0, a)
                                     : run(glm_gemm_kernel<4, 1, 8, false, false, true, false>, grid, block, 0, a));
                    continue;
                }
                return cudaErrorInvalidValue;
            }
            const auto run_g = [&](auto ntg_c, auto pl_c, auto w_c) {
                constexpr int N = decltype(ntg_c)::value;
                constexpr int P = decltype(pl_c)::value;
                constexpr int W = decltype(w_c)::value;
                const bool a2 = (ahead2_mask & (N == 1 ? 1u : (N == 2 ? 2u : 4u))) != 0u;
                if (pdl) {
                    return a2 ? run(glm_gemm_kernel<N, P, W, true, false, false, true>, grid, block, 0, a)
                              : run(glm_gemm_kernel<N, P, W, false, false, false, true>, grid, block, 0, a);
                }
                return a2 ? run(glm_gemm_kernel<N, P, W, true, false, false, false>, grid, block, 0, a)
                          : run(glm_gemm_kernel<N, P, W, false, false, false, false>, grid, block, 0, a);
            };
            const auto dispatch_w = [&](auto ntg_c, auto pl_c) {
                switch (warps) {
                    case 1: return run_g(ntg_c, pl_c, std::integral_constant<int, 1>{});
                    case 2: return run_g(ntg_c, pl_c, std::integral_constant<int, 2>{});
                    case 4: return run_g(ntg_c, pl_c, std::integral_constant<int, 4>{});
                    default: return run_g(ntg_c, pl_c, std::integral_constant<int, 8>{});
                }
            };
            if (act16) {
                switch (ntg) {
                    case 1: GLM_TRY(dispatch_w(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{})); break;
                    case 2: GLM_TRY(dispatch_w(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{})); break;
                    default: GLM_TRY(dispatch_w(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{})); break;
                }
            } else {
                switch (ntg) {
                    case 1: GLM_TRY(dispatch_w(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{})); break;
                    case 2: GLM_TRY(dispatch_w(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{})); break;
                    default: GLM_TRY(dispatch_w(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{})); break;
                }
            }
        }
        tag = nullptr;
        return cudaSuccess;
    }
};

#include "glimmer_attn_fd.cuh"

// Attention slices of every (KV head, token group): LOOPY_GLIMMER_ATTN_SLICES, 1 to 16.
uint32_t attn_slices() {
    static const uint32_t n = [] {
        const char* v = std::getenv("LOOPY_GLIMMER_ATTN_SLICES");
        const int x = v != nullptr ? atoi(v) : 2;
        return static_cast<uint32_t>(x < 1 ? 1 : (x > 16 ? 16 : x));
    }();
    return n;
}

// Tokens per CTA of glm_attn_mma_kernel: its 16 rows hold whole groups of query heads.
uint32_t attn_tpc(uint32_t n_heads, uint32_t n_kv_heads) {
    const uint32_t group = n_heads / n_kv_heads;
    return group >= 16u ? 1u : 16u / group;
}

// Target attention precision policy:
//   0 = hi+lo FP16 (22-bit exact; default: 20/20 tests pass, PPL <= 9.00551)
//   1 = single-pass FP16 (when ATTN_EXACT=0 explicitly)
//   2 = single-pass TF32 m16n8k8 (opt-in via LOOPY_GLIMMER_ATTN_TF32=1)
//   3 = full BF16 m16n8k16 (opt-in via LOOPY_GLIMMER_ATTN_BF16=1)
//   4 = hybrid QK:hi+lo FP16 + PV:BF16 (opt-in via LOOPY_GLIMMER_ATTN_BF16=2)
uint32_t target_attn_prec(bool act16) {
    const char* ex = std::getenv("LOOPY_GLIMMER_ATTN_EXACT");
    if (ex != nullptr && ex[0] != '\0') {
        return atoi(ex) != 0 ? 0u : 1u;
    }
    if (act16 || env_u32("LOOPY_GLIMMER_F16_SCALES", 1u) == 0u) {
        return 0u;
    }
    const uint32_t bf16 = env_u32("LOOPY_GLIMMER_ATTN_BF16", 0u);
    if (bf16 == 1u) return 3u;
    if (bf16 == 2u) return 4u;
    return env_u32("LOOPY_GLIMMER_ATTN_TF32", 0u) != 0u ? 2u : 0u;
}

uint32_t clamp_slices(int x) {
    return static_cast<uint32_t>(x < 1 ? 1 : (x > 32 ? 32 : x));
}

// Target attention slice policy: uniform across T001..R064 per layer (bit-exact verify parity).
// Supports independent LOOPY_GLIMMER_ATTN_SWA_SLICES and LOOPY_GLIMMER_ATTN_GLOBAL_SLICES
// overrides (1..32), plus opt-in device-side n_ctx-adaptive slicing via
// LOOPY_GLIMMER_ATTN_ADAPTIVE_SLICE (0=off, 1=Global 2->4, 2=SWA+Global 2->4 at ADAPT_TILES).
uint32_t target_attn_slices(bool act16, bool swa) {
    (void)act16;
    if (swa) {
        const char* sv = std::getenv("LOOPY_GLIMMER_ATTN_SWA_SLICES");
        if (sv != nullptr && sv[0] != '\0') {
            return clamp_slices(atoi(sv));
        }
    } else {
        const char* gv = std::getenv("LOOPY_GLIMMER_ATTN_GLOBAL_SLICES");
        if (gv != nullptr && gv[0] != '\0') {
            return clamp_slices(atoi(gv));
        }
    }
    const char* v = std::getenv("LOOPY_GLIMMER_ATTN_SLICES");
    if (v != nullptr && v[0] != '\0') {
        return clamp_slices(atoi(v));
    }
    const uint32_t adapt = target_attn_adaptive_mode();
    if ((!swa && adapt >= 1u) || (swa && adapt >= 2u)) {
        return 4u;
    }
    return attn_slices();
}

uint32_t target_attn_max_slices(bool act16) {
    const uint32_t s_swa = target_attn_slices(act16, true);
    const uint32_t s_glb = target_attn_slices(act16, false);
    const uint32_t s_def = attn_slices();
    uint32_t m = s_swa > s_glb ? s_swa : s_glb;
    return m > s_def ? m : s_def;
}

// `tpc` tokens share a CTA. The target passes 1: the runs of a token's keys must not depend
// on the tokens next to it in the pass.
cudaError_t launch_attn(const Launcher& ln, const char* tag, AttnMmaArgs at, uint32_t tpc, float* out, uint32_t gate_off, VecArgs* quant = nullptr) {
    at.tpc = tpc;
    at.direct = at.tree && env_u32("LOOPY_GLIMMER_TREE_DIRECT", 0);
    at.prec = at.causal ? target_attn_prec(ln.act16) : (env_u32("LOOPY_GLIMMER_DFL_FAST_ATTN", 0) != 0u ? 1u : 0u);
    at.fast = (at.prec == 1u);
    at.n_slice = at.causal ? target_attn_slices(ln.act16, at.window != 0u) : (at.fast ? 1u : attn_slices());
    at.single_out = out;
    at.gate = gate_off;
    if (at.prefill && !at.tree && at.head_dim == 128 && at.n_heads == 16*at.n_kv_heads &&
        at.n_tok >= 32 && env_u32("LOOPY_GLIMMER_PF_ATTN", 0)) {
        ln.tag = "attn_prefill";
        return ln.run(glm_attn_prefill_kernel,dim3(at.n_kv_heads,(at.n_tok+7)/8),dim3(256),0,at);
    }
    const uint32_t n_tg = (at.n_tok + at.tpc - 1u) / at.tpc;
    // Allow up to 2 CTAs/SM (stage=false, __launch_bounds__(256, 2), 41 KB tree SMEM * 2 <= 100 KB
    // on sm_120) before collapsing slices per CTA (spc *= 2), eliminating the R048/R064 spc=2 cliff.
    const uint32_t max_cta_per_sm = env_u32("LOOPY_GLIMMER_ATTN_MAX_CTA_PER_SM", 2u);
    at.spc = 1u;
    while (at.spc < at.n_slice && at.n_kv_heads * n_tg * ((at.n_slice + at.spc - 1u) / at.spc) > ln.n_sm * max_cta_per_sm) {
        at.spc *= 2u;
    }
    const uint32_t nz = (at.n_slice + at.spc - 1u) / at.spc;
    const bool stage = at.n_kv_heads * n_tg * nz <= ln.n_sm;
    const dim3 grid(at.n_kv_heads, n_tg, nz);
    ln.tag = tag;
    if (at.tree != nullptr && tpc != 1u) {
        return cudaErrorInvalidValue;
    }
    const size_t smem = kAttnSmem + (at.tree != nullptr && !at.direct ? attn_tree_smem(at.head_dim) : 0u);
    // Keep direct gathers and precision modes statically specialized to avoid register spills.
    const auto dispatch_prec = [&](auto dim, auto pdl_c, auto prec_c) {
        constexpr int HD = decltype(dim)::value;
        constexpr bool P = decltype(pdl_c)::value;
        constexpr int PR = decltype(prec_c)::value;
        if (at.append.st) {
            return ln.run(glm_attn_mma_kernel<HD, true, PR, false, true, P>, grid, dim3(256), smem, at);
        }
        if (at.direct) {
            return ln.run(glm_attn_mma_kernel<HD, true, PR, true, false, P>, grid, dim3(256), smem, at);
        }
        return stage ? ln.run(glm_attn_mma_kernel<HD, true, PR, false, false, P>, grid, dim3(256), smem, at)
                     : ln.run(glm_attn_mma_kernel<HD, false, PR, false, false, P>, grid, dim3(256), smem, at);
    };
    const auto dispatch = [&](auto dim, auto pdl_c) {
        if (at.prec == 1u) return dispatch_prec(dim, pdl_c, std::integral_constant<int, 1>{});
        if (at.prec == 2u) return dispatch_prec(dim, pdl_c, std::integral_constant<int, 2>{});
        if (at.prec == 3u) return dispatch_prec(dim, pdl_c, std::integral_constant<int, 3>{});
        if (at.prec == 4u) return dispatch_prec(dim, pdl_c, std::integral_constant<int, 4>{});
        return dispatch_prec(dim, pdl_c, std::integral_constant<int, 0>{});
    };
    const auto dispatch_pdl = [&](auto dim) {
        return ln.pdl ? dispatch(dim, std::true_type{}) : dispatch(dim, std::false_type{});
    };
    GLM_TRY((at.head_dim == 64u ? dispatch_pdl(std::integral_constant<int,64>{}) : dispatch_pdl(std::integral_constant<int,128>{})));
    if (at.n_slice == 1u && at.single_out != nullptr) return cudaSuccess;
    AttnMergeArgs mg = {};
    mg.part = at.part;
    mg.y = at.y;
    mg.out = out;
    mg.y_seg_stride = at.y_seg_stride;
    mg.y_seg = at.y_seg;
    mg.y_stride = at.y_stride;
    mg.gate_off = gate_off;
    mg.n_tok = at.n_tok;
    mg.n_heads = at.n_heads;
    mg.n_kv_heads = at.n_kv_heads;
    mg.head_dim = at.head_dim;
    mg.tpc = at.tpc;
    mg.n_slice = at.n_slice;
    ln.tag = "attn_merge";
    if (quant && tpc == 1 && quant->k <= 4096 && env_u32("LOOPY_GLIMMER_FUSE_ATTN", 1)) {
        mg.quant = *quant;
        quant->codes = nullptr;
        return ln.pdl ? ln.run(glm_attn_merge_kernel<true, true>, dim3(1,n_tg), dim3(512), 0, mg)
                      : ln.run(glm_attn_merge_kernel<true, false>, dim3(1,n_tg), dim3(512), 0, mg);
    }
    return ln.pdl ? ln.run(glm_attn_merge_kernel<false, true>, dim3(at.n_kv_heads, n_tg), dim3(256), 0, mg)
                  : ln.run(glm_attn_merge_kernel<false, false>, dim3(at.n_kv_heads, n_tg), dim3(256), 0, mg);
}

cudaError_t set_mat(Arena& arena, Mat& m, const uint8_t* tiles, uint64_t n_bytes, uint32_t rows, uint32_t cols, uint32_t want_rows, uint32_t want_cols, uint32_t split, bool allow_f16s = true) {
    if (tiles == nullptr || rows != want_rows || cols != want_cols || rows % 16u != 0u || cols % 256u != 0u || m.tiles != nullptr) {
        return cudaErrorInvalidValue;
    }
    const uint64_t want = static_cast<uint64_t>(rows / 16u) * (cols / 256u) * kTile;
    if (n_bytes != want) {
        return cudaErrorInvalidValue;
    }
    const bool f16s = allow_f16s && env_u32("LOOPY_GLIMMER_F16_SCALES", 1u) != 0u;
    if (f16s) {
        const uint64_t n_tiles = static_cast<uint64_t>(rows / 16u) * (cols / 256u);
        std::vector<uint8_t> packed(n_tiles * 2112u);
        for (uint64_t i = 0; i < n_tiles; ++i) {
            const uint8_t* src = tiles + i * kTile;
            uint8_t* dst = packed.data() + i * 2112u;
            memcpy(dst, src, 2048u);
            const float* sf = reinterpret_cast<const float*>(src + 2048u);
            uint16_t* sh = reinterpret_cast<uint16_t*>(dst + 2048u);
            for (int j = 0; j < 32; ++j) {
                uint32_t x;
                memcpy(&x, sf + j, 4);
                const uint32_t sign = (x >> 16) & 0x8000u;
                int exp = int((x >> 23) & 0xFFu) - 127 + 15;
                uint32_t mant = x & 0x7FFFFFu;
                uint16_t h;
                if (exp <= 0) {
                    if (exp < -10) h = static_cast<uint16_t>(sign);
                    else {
                        mant |= 0x800000u;
                        const uint32_t shift = uint32_t(14 - exp);
                        uint32_t m = mant >> shift;
                        const uint32_t rem = mant & ((1u << shift) - 1u);
                        const uint32_t half = 1u << (shift - 1u);
                        if (rem > half || (rem == half && (m & 1u))) ++m;
                        h = static_cast<uint16_t>(sign | m);
                    }
                } else if (exp >= 31) {
                    h = static_cast<uint16_t>(sign | 0x7BFFu);
                } else {
                    uint32_t m = mant >> 13;
                    const uint32_t rem = mant & 0x1FFFu;
                    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
                        ++m;
                        if (m == 0x400u) { m = 0u; ++exp; if (exp >= 31) { m = 0x3FFu; exp = 30; } }
                    }
                    h = static_cast<uint16_t>(sign | (uint32_t(exp) << 10) | m);
                }
                sh[j] = h;
            }
        }
        GLM_TRY(arena.upload(&m.tiles, packed.data(), packed.size()));
        m.f16_scales = true;
    } else {
        GLM_TRY(arena.upload(&m.tiles, tiles, n_bytes));
        m.f16_scales = false;
    }
    m.rows = rows;
    m.cols = cols;
    m.n_rt = rows / 16u;
    m.n_groups = cols / 256u;
    m.split = split == 0u ? 1u : split;
    if (m.split > m.n_groups) {
        m.split = m.n_groups;
    }
    if (m.split > GLM_MAX_SPLIT) {
        m.split = GLM_MAX_SPLIT;
    }
    return cudaSuccess;
}

// Runs `record` directly, or through a captured graph keyed by `key`.
template <typename F>
cudaError_t run_pass(cudaStream_t stream, bool use_graph, std::map<uint64_t, cudaGraphExec_t>& graphs, uint64_t key, F&& record) {
    if (!use_graph || prof().on) {
        return record();
    }
    auto it = graphs.find(key);
    if (it == graphs.end()) {
        cudaGraph_t graph = nullptr;
        GLM_TRY(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        const cudaError_t rec = record();
        const cudaError_t end = cudaStreamEndCapture(stream, &graph);
        if (rec != cudaSuccess) {
            if (graph != nullptr) {
                cudaGraphDestroy(graph);
            }
            return rec;
        }
        GLM_TRY(end);
        cudaGraphExec_t exec = nullptr;
        const cudaError_t inst = cudaGraphInstantiateWithFlags(&exec, graph, 0);
        cudaGraphDestroy(graph);
        GLM_TRY(inst);
        it = graphs.emplace(key, exec).first;
    }
    return cudaGraphLaunch(it->second, stream);
}

struct Layer {
    Mat qkvg, o, gu, down;
    float* attn_norm = nullptr;
    float* post_attn = nullptr;
    float* ffn_norm = nullptr;
    float* post_ffn = nullptr;
    float* q_norm = nullptr;
    float* k_norm = nullptr;
    __half* kv_k = nullptr;
    __half* kv_v = nullptr;
    // K and V rows of the tokens of a tree pass, see glm_kv_kernel.
    __half* node_k = nullptr;
    __half* node_v = nullptr;
    bool swa = false;
};

struct Dfl;

struct Ctx {
    GlmDesc d = {};
    Arena arena;
    Launcher ln;
    bool use_graph = true;
    bool finalized = false;
    std::vector<Layer> layers;
    LayerKV* kv_table = nullptr;
    cudaEvent_t inject_done = nullptr;
    cudaEvent_t taps_done = nullptr;
    Dfl* attached_dfl = nullptr;
    uint32_t max_tap = kNone;
    uint32_t auto_inject_pos = 0;
    uint32_t auto_inject_len = 0;
    bool auto_inject_on = false;
    uint8_t* embd = nullptr;
    uint64_t embd_row_bytes = 0;
    Mat head;
    float* out_norm = nullptr;
    float* freq = nullptr;  // interleaved RoPE frequencies [head_dim / 2]
    // Activations.
    ActBufs act;
    float* x = nullptr;
    float* f = nullptr;
    float* attn_out = nullptr;
    float* attn_part = nullptr;
    float* hidden = nullptr;
    float* y_qkvg = nullptr;
    float* y_o = nullptr;
    float* y_gu = nullptr;
    float* y_dn = nullptr;
    float* y_head = nullptr;
    uint64_t* head_best = nullptr;
    // Opt-in 2-stage target LM head (LOOPY_GLIMMER_TARGET_HEAD_2STAGE=1): 1-bit coarse -> exact G256 refine+argmax.
    uint4* head_1b = nullptr;
    uint8_t* head_row_q = nullptr;
    float2* head_row_sc = nullptr;
    int16_t* head_coarse = nullptr;
    uint32_t* head_cands = nullptr;
    uint32_t head_m = 0;
    float* taps = nullptr;
    GlmStep* step = nullptr;
    GlmStep* host_step = nullptr;
    GlmTree* tree = nullptr;
    GlmTree* host_tree = nullptr;
    GlmBatch* batch = nullptr;
    GlmBatch* host_batch = nullptr;
    uint64_t* host_head_best = nullptr;
    uint8_t tree_parent[GLM_MAX_TREE] = {};
    // Tokens of a tree pass that waits for loopy_glm_tree_commit, else 0.
    uint32_t tree_pending = 0;
    uint32_t max_batch = 1;
    uint64_t kv_slot_stride = 0; // __half elements per KV slot (0 when max_batch == 1)
    std::vector<uint32_t> slot_seq_len;
    uint32_t seq_len = 0;
    uint32_t last_n = 0;
    uint32_t last_head = GLM_HEAD_NONE;
    bool logits_valid = false;
    std::map<uint64_t, cudaGraphExec_t> graphs;

    uint32_t q_dim() const { return d.n_heads * d.head_dim; }
    uint32_t kv_dim() const { return d.n_kv_heads * d.head_dim; }
    uint32_t qkvg_rows() const { return 2u * q_dim() + 2u * kv_dim(); }
    int tap_slot(uint32_t layer) const {
        for (uint32_t i = 0; i < d.n_taps; ++i) {
            if (d.tap_layers[i] == layer) {
                return static_cast<int>(i);
            }
        }
        return -1;
    }
};

Ctx* as_ctx(uint64_t h) {
    return reinterpret_cast<Ctx*>(h);
}

VecArgs vec_base(const Ctx* c, const ActBufs& b, uint32_t k, bool act16) {
    VecArgs a = {};
    a.k = k;
    a.codes = b.codes;
    a.codes_hi = b.codes_hi;
    a.scale = b.scale;
    a.gsum = b.gsum;
    a.code_stride = b.code_stride;
    a.gsum_stride = b.gsum_stride;
    a.act16 = act16 ? 1u : 0u;
    a.eps = c->d.eps;
    a.post_eps = c->d.post_eps;
    a.raw_seg = 1;
    return a;
}

Mat pass_matrix(Mat m, uint32_t prefill_n, uint32_t n, const char* override_name) {
    if (prefill_n >= 128u && env_u32("LOOPY_GLIMMER_PF_FP4", 0u)) m.split = 1u;
    if (prefill_n >= 32u && env_u32("LOOPY_GLIMMER_DYNAMIC_SPLIT", 0u) && !getenv(override_name)) m.split = 1u;
    const uint32_t intra_max = env_u32("LOOPY_GLIMMER_INTRA_MAX_N", 16u);
    if (n <= intra_max && m.intra_k > 1u && m.intra_k == m.split) {
        // Use zero-external-traffic intra-CTA split-K (y_seg = 1) with identical K partitions.
        m.split = 1u;
        return m;
    }
    m.intra_k = 1u;
    if (n > gemm_tiled_min() && n <= 64u && !getenv(override_name)) {
        const uint32_t ts = env_u32("LOOPY_GLIMMER_TILED_SPLIT", 1u);
        if (ts > 1u && m.split > 1u) {
            uint32_t s = m.split * ts;
            if (s > m.n_groups) s = m.n_groups;
            if (s > GLM_MAX_SPLIT) s = GLM_MAX_SPLIT;
            m.split = s;
        }
    }
    return m;
}

bool use_fused_head(const Ctx* c, uint32_t n, uint32_t head_mode) {
    return (head_mode == GLM_HEAD_LAST || (head_mode == GLM_HEAD_ALL && n <= GLM_MAX_TREE))
        && c->head.split == 1u
        && c->head_best != nullptr
        && env_u32("LOOPY_GLIMMER_FUSED_HEAD", 1u) != 0u;
}

// All launches of one target pass of `n` tokens.
cudaError_t record_forward(Ctx* c, uint32_t n, uint32_t head_mode, bool tree = false, bool batch = false) {
    const GlmDesc& d = c->d;
    // Never use a rounding-changing prefill kernel to verify a speculative
    // window or multi-user batch decode. Its logits must follow exactly the single-token decode path.
    const bool prefill = !batch && head_mode != GLM_HEAD_ALL;
    const uint32_t prefill_n = prefill ? n : 0u;
    Launcher ln = c->ln;
    if (!prefill) ln.fp_weights = nullptr;
    const uint32_t q_dim = c->q_dim();
    const uint32_t kv_dim = c->kv_dim();
    const bool a16 = d.act16 != 0u;
    const bool fuse_kv = !tree && !batch && n == 1u && env_u32("LOOPY_GLIMMER_FUSE_KV", 1u) != 0u;
    const bool fused_head = use_fused_head(c, n, head_mode);

    EmbedArgs e = {};
    e.st = c->step;
    e.embd = c->embd;
    e.out = c->x;
    e.row_bytes = c->embd_row_bytes;
    e.d = d.d;
    e.norm = 1;
    e.eps = d.eps;
    snprintf(ln.pass, sizeof(ln.pass), batch ? "B%03u" : (tree ? "R%03u" : "T%03u"), n);
    ln.tag = "embed";
    GLM_TRY(ln.run(glm_embed_kernel, dim3(n), dim3(kVecThreads), (kVecWarps + d.d) * sizeof(float), e));

    const uint64_t ns = n;
    for (uint32_t il = 0; il <= d.n_layers; ++il) {
        // Layer entry: finish the previous layer's FFN residual, tap, pre norm, quantize.
        VecArgs v = vec_base(c, c->act, d.d, a16);
        if (il == 0u) {
            v.res = c->x;
        } else {
            const Layer& pl = c->layers[il - 1u];
            v.res = c->f;
            v.raw = c->y_dn;
            v.raw_seg = pass_matrix(pl.down, prefill_n, n, "LOOPY_GLIMMER_SPLIT_DOWN").split;
            v.raw_seg_stride = ns * pl.down.rows;
            v.raw_stride = pl.down.rows;
            v.post_gamma = pl.post_ffn;
            v.x_out = c->x;
        }
        const int slot = c->tap_slot(il);
        if (slot >= 0) {
            v.tap_out = c->taps + static_cast<uint64_t>(slot) * d.d;
            v.tap_stride = d.n_taps * d.d;
        }
        if (il == d.n_layers) {
            v.gamma = c->out_norm;
            v.h_out = c->hidden;
            v.head_best_reset = fused_head ? c->head_best : nullptr;
            ln.tag = "vec_in";
            GLM_TRY(ln.vec(v, n));
            if (slot >= 0 && il == c->max_tap && c->auto_inject_on && c->taps_done != nullptr
                && !tree && head_mode == GLM_HEAD_ALL && !prof().on) {
                cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
                GLM_TRY(cudaStreamIsCapturing(ln.stream, &cap));
                GLM_TRY(cudaEventRecordWithFlags(c->taps_done, ln.stream,
                    cap != cudaStreamCaptureStatusNone ? cudaEventRecordExternal : cudaEventRecordDefault));
            }
            break;
        }
        const Layer& l = c->layers[il];
        const Mat qkvg = pass_matrix(l.qkvg, prefill_n, n, "LOOPY_GLIMMER_SPLIT_QKVG");
        const Mat o = pass_matrix(l.o, prefill_n, n, "LOOPY_GLIMMER_SPLIT_O");
        const Mat gu = pass_matrix(l.gu, prefill_n, n, "LOOPY_GLIMMER_SPLIT_GU");
        const Mat down = pass_matrix(l.down, prefill_n, n, "LOOPY_GLIMMER_SPLIT_DOWN");
        const uint32_t layer_slices = target_attn_slices(a16, l.swa);
        const uint32_t layer_prec = target_attn_prec(a16);
        const bool use_fd = layer_slices >= 2u && target_attn_fd_enabled()
            && (d.head_dim == 128u || layer_prec <= 1u)
            && !(prefill && !tree && c->max_batch == 1u && d.head_dim == 128u && d.n_heads == 16u * d.n_kv_heads
                 && n >= 32u && env_u32("LOOPY_GLIMMER_PF_ATTN", 0u));
        const bool fuse_attn_quant = !a16 && layer_slices == 1u && c->act.amax_u32 != nullptr;
        v.gamma = l.attn_norm;
        v.amax_reset = fuse_attn_quant ? c->act.amax_u32 : nullptr;
        ln.tag = "vec_in";
        GLM_TRY(ln.vec(v, n));
        if (slot >= 0 && il == c->max_tap && c->auto_inject_on && c->taps_done != nullptr
            && !tree && head_mode == GLM_HEAD_ALL && !prof().on) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            GLM_TRY(cudaStreamIsCapturing(ln.stream, &cap));
            GLM_TRY(cudaEventRecordWithFlags(c->taps_done, ln.stream,
                cap != cudaStreamCaptureStatusNone ? cudaEventRecordExternal : cudaEventRecordDefault));
        }

        ln.tag = "gemm_qkvg";
        GLM_TRY(ln.gemm(qkvg, c->act, 0, n, c->y_qkvg, ns * l.qkvg.rows));

        KvArgs kv = {};
        kv.st = c->step;
        kv.y = c->y_qkvg;
        kv.k_norm = l.k_norm;
        kv.freq = l.swa ? c->freq : nullptr;
        kv.kv_k = l.kv_k;
        kv.kv_v = l.kv_v;
        kv.y_seg_stride = ns * l.qkvg.rows;
        kv.y_seg = qkvg.split;
        kv.y_stride = l.qkvg.rows;
        kv.k_off = q_dim;
        kv.v_off = q_dim + kv_dim;
        kv.n_kv_heads = d.n_kv_heads;
        kv.head_dim = d.head_dim;
        kv.neox = 0;
        kv.mma = 1;
        kv.eps = d.eps;
        kv.kv_slot_stride = c->kv_slot_stride;
        if (batch) {
            kv.batch = c->batch;
        }
        if (tree) {
            kv.tree = c->tree;
            kv.node_k = l.node_k;
            kv.node_v = l.node_v;
        }
        AttnMmaArgs at = {};
        at.prefill = prefill && c->max_batch == 1u;
        if (fuse_kv) {
            at.append = kv;
        } else if (use_fd) {
            GLM_TRY(launch_kv_v5(ln, kv, n));
        } else {
            ln.tag = "kv";
            GLM_TRY(ln.run(glm_kv_kernel, dim3(d.n_kv_heads, n), dim3(32), 0, kv));
        }
        at.st = c->step;
        at.y = c->y_qkvg;
        at.q_norm = l.q_norm;
        at.freq = kv.freq;
        at.kv_k = l.kv_k;
        at.kv_v = l.kv_v;
        at.part = c->attn_part;
        at.y_seg_stride = kv.y_seg_stride;
        at.y_seg = kv.y_seg;
        at.y_stride = kv.y_stride;
        at.q_off = 0;
        at.n_tok = n;
        at.causal = 1;
        at.neox = 0;
        at.n_heads = d.n_heads;
        at.n_kv_heads = d.n_kv_heads;
        at.head_dim = d.head_dim;
        at.window = l.swa ? d.window : 0u;
        at.eps = d.eps;
        at.kq_scale = 1.0f / sqrtf(static_cast<float>(d.head_dim));
        at.q_amax = fuse_attn_quant ? c->act.amax_u32 : nullptr;
        at.kv_slot_stride = c->kv_slot_stride;
        if (batch) {
            at.batch = c->batch;
        }
        if (tree) {
            at.tree = c->tree;
            at.node_k = l.node_k;
            at.node_v = l.node_v;
        }
        VecArgs vq = vec_base(c, c->act, q_dim, a16);
        if (use_fd) {
            at.tpc = 1u;
            at.prec = layer_prec;
            at.fast = (layer_prec == 1u);
            at.n_slice = layer_slices;
            GLM_TRY(launch_attn_v5(ln, l.swa ? "attn_local" : "attn_global", at, c->attn_out, q_dim + 2u * kv_dim, &vq));
        } else {
            GLM_TRY(launch_attn(ln, l.swa ? "attn_local" : "attn_global", at, 1u, c->attn_out, q_dim + 2u * kv_dim, &vq));
        }

        // Gated attention output -> codes -> attn_output.
        if (fuse_attn_quant) {
            QuantDirectArgs qa = {
                c->attn_out, c->act.amax_u32, c->act.codes, c->act.scale, c->act.gsum,
                q_dim, c->act.code_stride, c->act.gsum_stride
            };
            ln.tag = "quant_attn";
            GLM_TRY(ln.quant_direct(qa, n));
        } else {
            vq.res = c->attn_out;
            ln.tag = "vec_attn";
            if (vq.codes) GLM_TRY(ln.vec(vq, n));
        }
        ln.tag = "gemm_o";
        GLM_TRY(ln.gemm(o, c->act, 0, n, c->y_o, ns * l.o.rows));

        // Post norm, residual, FFN pre norm.
        VecArgs vf = vec_base(c, c->act, d.d, a16);
        vf.res = c->x;
        vf.raw = c->y_o;
        vf.raw_seg = o.split;
        vf.raw_seg_stride = ns * l.o.rows;
        vf.raw_stride = l.o.rows;
        vf.post_gamma = l.post_attn;
        vf.x_out = c->f;
        vf.gamma = l.ffn_norm;
        const uint32_t fuse_gu_max = env_u32("LOOPY_GLIMMER_FUSE_GU_MAX", 64u);
        const uint32_t tiled_min_gu = env_u32("LOOPY_GLIMMER_TILED_MIN_GU", 16u);
        const bool fuse_gu = !ln.fp_weights && !a16 && gu.split == 1u && c->act.amax_u32 != nullptr && n <= fuse_gu_max
            && ((n <= 64u && n <= tiled_min_gu && env_u32("LOOPY_GLIMMER_FUSE_GU_SMALL", 1u))
                || (ln.tiled && n > tiled_min_gu && env_u32("LOOPY_GLIMMER_FUSE_GU", 1u)));
        const bool ygu_bf16 = fuse_gu && !ln.is_dfl && n <= 64u
            && env_u32("LOOPY_GLIMMER_INTRA_SPLIT_GU", 0u) != 2u
            && env_u32("LOOPY_GLIMMER_YGU_BF16", 0u) != 0u;
        vf.amax_reset = fuse_gu ? c->act.amax_u32 : nullptr;
        ln.tag = "vec_ffn_in";
        GLM_TRY(ln.vec(vf, n));
        ln.tag = "gemm_gu";
        GLM_TRY(ln.gemm(gu, c->act, 0, n, c->y_gu, ns * l.gu.rows, fuse_gu, nullptr, ygu_bf16));

        if (fuse_gu) {
            QuantDirectArgs qa = {
                c->y_gu, c->act.amax_u32, c->act.codes, c->act.scale, c->act.gsum,
                d.ff, c->act.code_stride, c->act.gsum_stride, ygu_bf16 ? 1u : 0u
            };
            ln.tag = "quant_gu";
            GLM_TRY(ln.quant_direct(qa, n));
        } else {
            VecArgs vs = vec_base(c, c->act, d.ff, a16);
            vs.mode = 1;
            vs.raw = c->y_gu;
            vs.raw_seg = gu.split;
            vs.raw_seg_stride = ns * l.gu.rows;
            vs.raw_stride = l.gu.rows;
            ln.tag = "vec_swiglu";
            GLM_TRY(ln.vec(vs, n));
        }
        ln.tag = "gemm_down";
        GLM_TRY(ln.gemm(down, c->act, 0, n, c->y_dn, ns * l.down.rows));
    }

    if (head_mode == GLM_HEAD_NONE) {
        return cudaSuccess;
    }
    const uint32_t off = head_mode == GLM_HEAD_LAST ? n - 1u : 0u;
    const uint32_t hn = head_mode == GLM_HEAD_LAST ? 1u : n;
    if (fused_head && c->head_1b != nullptr && hn <= GLM_MAX_TREE) {
        Head1bArgs h1 = {
            c->head_1b,
            c->act.codes + static_cast<uint64_t>(off) * c->act.code_stride,
            c->head_coarse,
            c->head.n_rt,
            d.vocab,
            c->head.n_groups,
            hn,
            c->act.code_stride
        };
        const uint32_t h1_blocks = (c->head.n_rt + 3u) / 4u;
        const bool h1_tiled = env_u32("LOOPY_GLIMMER_HEAD_1B_TILED", 1u) != 0u;
        ln.tag = "head_1b";
        if (hn <= 8u) {
            GLM_TRY(ln.run(glm_target_head_1b_kernel<1, 4>, dim3(h1_blocks), dim3(128), 0, h1));
        } else if (h1_tiled) {
            const uint32_t ht_blocks = (c->head.n_rt + 15u) / 16u;
            if (hn <= 16u) {
                GLM_TRY(ln.run(glm_target_head_1b_tiled_kernel<2, 16>, dim3(ht_blocks), dim3(512), 2u * 2u * 2048u, h1));
            } else if (hn <= 32u) {
                GLM_TRY(ln.run(glm_target_head_1b_tiled_kernel<4, 16>, dim3(ht_blocks), dim3(512), 2u * 4u * 2048u, h1));
            } else if (hn <= 48u) {
                GLM_TRY(ln.run(glm_target_head_1b_tiled_kernel<6, 16>, dim3(ht_blocks), dim3(512), 2u * 6u * 2048u, h1));
            } else {
                GLM_TRY(ln.run(glm_target_head_1b_tiled_kernel<8, 16>, dim3(ht_blocks), dim3(512), 2u * 8u * 2048u, h1));
            }
        } else if (hn <= 16u) {
            GLM_TRY(ln.run(glm_target_head_1b_kernel<2, 4>, dim3(h1_blocks), dim3(128), 0, h1));
        } else if (hn <= 32u) {
            GLM_TRY(ln.run(glm_target_head_1b_kernel<4, 4>, dim3(h1_blocks), dim3(128), 0, h1));
        } else if (hn <= 48u) {
            GLM_TRY(ln.run(glm_target_head_1b_kernel<6, 4>, dim3(h1_blocks), dim3(128), 0, h1));
        } else {
            GLM_TRY(ln.run(glm_target_head_1b_kernel<8, 4>, dim3(h1_blocks), dim3(128), 0, h1));
        }
        CoarseTopmArgs tm = {c->head_coarse, c->head_cands, d.vocab, c->head_m};
        ln.tag = "head_topm";
        GLM_TRY(ln.run(glm_coarse_topm_kernel, dim3(hn), dim3(1024), 0, tm));
        const uint32_t m_eff = c->head_m < d.vocab ? c->head_m : d.vocab;
        TargetHeadRefineArgmaxArgs rf = {
            c->head_row_q,
            c->head_row_sc,
            c->act.codes + static_cast<uint64_t>(off) * c->act.code_stride,
            c->act.scale + off,
            c->act.gsum + static_cast<uint64_t>(off) * c->act.gsum_stride,
            c->head_cands,
            c->head_best,
            d.vocab,
            c->head_m,
            c->head.n_groups,
            c->act.code_stride,
            c->act.gsum_stride
        };
        ln.tag = "head_refine";
        return ln.run(glm_target_head_refine_argmax_kernel, dim3((m_eff + 3u) / 4u, hn), dim3(128), 0, rf);
    }
    ln.tag = "gemm_head";
    if (fused_head) {
        return ln.gemm(c->head, c->act, off, hn, c->y_head, static_cast<uint64_t>(hn) * c->head.rows, false, c->head_best);
    }
    GLM_TRY(ln.gemm(c->head, c->act, off, hn, c->y_head, static_cast<uint64_t>(hn) * c->head.rows));
    ln.tag = "argmax";
    ArgmaxArgs am = {};
    am.st = c->step;
    am.y = c->y_head;
    am.n_rows = d.vocab;
    am.y_stride = c->head.rows;
    am.logit_scale = d.logit_scale;
    am.softcap = d.softcap;
    return ln.run(glm_argmax_kernel, dim3(hn), dim3(1024), 0, am);
}

// Commits the accepted path of the last tree pass: tap rows first (so drafter inject can
// start immediately via c->taps_done), then K/V cache rows of every layer.
cudaError_t record_tree_commit(Ctx* c) {
    const GlmDesc& d = c->d;
    const Launcher& ln = c->ln;
    snprintf(ln.pass, sizeof(ln.pass), "C%03u", 0u);
    if (d.n_taps != 0u) {
        TreeRowsArgs r = {};
        r.tree = c->tree;
        r.rows = c->taps;
        r.stride = d.n_taps * d.d;
        ln.tag = "tree_taps";
        GLM_TRY(ln.run(glm_tree_rows_kernel, dim3(d.n_taps), dim3(1024), 0, r));
        if (c->attached_dfl != nullptr && c->taps_done != nullptr && !c->auto_inject_on && !prof().on) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            GLM_TRY(cudaStreamIsCapturing(ln.stream, &cap));
            GLM_TRY(cudaEventRecordWithFlags(c->taps_done, ln.stream,
                cap != cudaStreamCaptureStatusNone ? cudaEventRecordExternal : cudaEventRecordDefault));
        }
    }
    TreeCommitArgs a = {c->step, c->tree, c->kv_table, d.n_kv_heads, d.head_dim};
    ln.tag = "tree_commit";
    GLM_TRY(ln.run(glm_tree_commit_kernel, dim3(d.n_kv_heads, d.n_layers), dim3(256), 0, a));
    return cudaSuccess;
}

// ---- drafter ----

#include "glimmer_dfl_opt.cuh"

struct DflDevOut {
    uint32_t cand[GLM_MAX_BLOCK * GLM_MAX_TOPK];
    float scores[GLM_MAX_BLOCK * GLM_MAX_TOPK * GLM_MAX_TOPK];
    float lse[GLM_MAX_BLOCK];
};

struct DflPinnedHost {
    uint32_t pos0;
    uint32_t n_tok;
    uint32_t tok[GLM_MAX_BLOCK];
    uint32_t inj_pos[4][2];
    DflDevOut out;
};

struct DflLayer {
    Mat qkv, o, gu, down;
    float* attn_norm = nullptr;
    float* ffn_norm = nullptr;
    float* q_norm = nullptr;
    float* k_norm = nullptr;
    float* attn_conv_base = nullptr;
    float* ffn_conv_base = nullptr;
    uint16_t* attn_conv_proj = nullptr;
    uint16_t* ffn_conv_proj = nullptr;
    DflBf16Mat attn_conv_bf16;
    DflBf16Mat ffn_conv_bf16;
    DflFp8Mat attn_conv_fp8;
    DflFp8Mat ffn_conv_fp8;
    DflI8Mat attn_conv_i8;
    DflI8Mat ffn_conv_i8;
    DflQ3Mat qkv_q3;
    DflQ3Mat o_q3;
    DflQ3Mat gu_q3;
    DflQ3Mat down_q3;
    DflQ2Mat gu_q2;
    DflQ2Mat down_q2;
    __half* ctx_k = nullptr;
    __half* ctx_v = nullptr;
};

struct Dfl {
    GlmDflDesc d = {};
    Ctx* target = nullptr;
    Arena arena;
    Launcher ln;
    bool finalized = false;
    bool conv_bf16_packed = false;
    bool conv_fp8 = false;
    bool conv_i8 = false;
    bool ffn_q3 = false;
    bool ffn_q2 = false;
    bool attn_q3 = false;
    std::vector<DflLayer> layers;
    Mat shortlist;
    bool head_2stage = false;
    uint32_t head_m = 0;
    uint32_t head_warps = 8;
    uint32_t head_keep_grps = 0;
    uint4* head_1b = nullptr;
    uint4* head_1b_pruned = nullptr;
    uint32_t* head_grp_map = nullptr;
    uint8_t* head_row_q = nullptr;
    float2* head_row_sc = nullptr;
    int16_t* head_coarse = nullptr;
    uint32_t* head_cands = nullptr;
    float* head_refine = nullptr;
    uint32_t base_rows = 0;
    uint32_t* prompt_ids = nullptr;
    Launcher inj;
    cudaEvent_t ready = nullptr;
    cudaEvent_t inject_l0_done = nullptr;
    cudaEvent_t inject_kv_done = nullptr;
    cudaEvent_t sel_fork_ev = nullptr;
    cudaEvent_t sel_join_ev = nullptr;
    GlmStep* inj_step = nullptr;
    uint32_t inj_host_pos[2] = {};
    uint32_t inj_ring = 0;
    ActBufs inj_act;
    Mat fc, kv_all;
    float* enc_norm = nullptr;
    float* out_norm = nullptr;
    float* wide = nullptr;  // [max_tok][n_taps * d] vector kernel working values
    uint32_t smem_max = kVecSmemMax;  // longest vector kept in shared memory
    uint16_t* sel_hidden = nullptr;
    DflBf16Mat sel_hidden_bf16;
    DflFp8Mat sel_hidden_fp8;
    DflI8Mat sel_hidden_i8;
    uint16_t* sel_prev = nullptr;
    uint16_t* sel_next = nullptr;
    float* freq = nullptr;  // rotate-half RoPE frequencies [head_dim / 2]
    ActBufs act;
    float* x = nullptr;
    float* f = nullptr;
    float* hbuf_a = nullptr;
    float* hbuf_b = nullptr;
    uint16_t* h_bf16 = nullptr;  // [GLM_MAX_BLOCK][d] L2-resident pre-cast bf16 for packed bf16 gemv
    uint8_t* h_fp8 = nullptr;    // [GLM_MAX_BLOCK][code_stride] E4M3 fragment-order h for native FP8 gemv
    float* h_fp8_sc = nullptr;   // [GLM_MAX_BLOCK] per-token E4M3 scale (amax / 448)
    float* conv_tmp = nullptr;   // [GLM_MAX_BLOCK][d] multi-CTA split conv working buffer
    float* conv_part = nullptr;  // [GLM_MAX_BLOCK][8] per-CTA partial sum/max for split conv
    float* dyn_a = nullptr;
    float* dyn_f = nullptr;
    float* attn_out = nullptr;
    float* attn_part = nullptr;
    float* hidden = nullptr;
    float* y_fc = nullptr;
    float* y_kv = nullptr;
    float* y_qkv = nullptr;
    float* y_o = nullptr;
    float* y_gu = nullptr;
    float* y_dn = nullptr;
    float* y_head = nullptr;
    float* gate = nullptr;
    DflDevOut* dev_out = nullptr;
    uint32_t* cand = nullptr;
    float* unary = nullptr;
    float* scores = nullptr;
    float* head_lse = nullptr;
    GlmStep* step = nullptr;
    DflPinnedHost* host = nullptr;
    uint32_t n_ctx = 0;
    uint32_t max_tok = 0;   // largest inject pass (the target's max_tok)
    uint32_t last_block = 0;
    std::map<uint64_t, cudaGraphExec_t> graphs;

    uint32_t q_dim() const { return d.n_heads * d.head_dim; }
    uint32_t kv_dim() const { return d.n_kv_heads * d.head_dim; }
    uint32_t proj() const { return 2u * d.conv_kernel * (d.d / d.conv_group); }
};

Dfl* as_dfl(uint64_t h) {
    return reinterpret_cast<Dfl*>(h);
}

VecArgs dfl_vec(const Dfl* f, uint32_t k) {
    VecArgs a = {};
    a.k = k;
    a.codes = f->act.codes;
    a.codes_hi = f->act.codes_hi;
    a.scale = f->act.scale;
    a.gsum = f->act.gsum;
    a.code_stride = f->act.code_stride;
    a.gsum_stride = f->act.gsum_stride;
    a.act16 = f->d.act16;
    a.eps = f->d.eps;
    a.post_eps = f->d.eps;
    a.raw_seg = 1;
    a.wide = k > f->smem_max ? f->wide : nullptr;
    return a;
}

void dfl_conv(const Dfl* f, VecArgs& a, const float* dyn, const float* base, uint32_t side) {
    a.conv_dyn = dyn;
    a.conv_base = base;
    a.conv_kernel = f->d.conv_kernel;
    a.conv_groups = f->d.d / f->d.conv_group;
    a.conv_gs = f->d.conv_group;
    a.conv_side = side;
}

cudaError_t dfl_run_vec(
    const Launcher& ln, const Dfl* f, const VecArgs& a, uint32_t nb,
    uint16_t* h_bf16 = nullptr, uint8_t* h_fp8 = nullptr, float* h_fp8_sc = nullptr
) {
    if (a.mode == 0u && a.conv_dyn != nullptr && a.post_gamma == nullptr && a.wide == nullptr
        && a.k <= 8192u && a.k % 256u == 0u && env_u32("LOOPY_GLIMMER_DFL_VEC_REG", 1u)) {
        const bool has_gamma = a.gamma != nullptr;
        const bool has_codes = a.codes != nullptr;
        const uint32_t raw_split = env_u32("LOOPY_GLIMMER_DFL_VEC_SPLIT", 1u);
        const uint32_t n_groups = a.k / 256u;
        const uint32_t n_cta = (raw_split >= 8u) ? 8u : ((raw_split >= 4u) ? 4u : ((raw_split >= 2u) ? 2u : 1u));
        if (!a.act16 && h_fp8 == nullptr && n_cta >= 2u && n_groups >= n_cta && (has_gamma != has_codes)
            && f->conv_tmp != nullptr && f->conv_part != nullptr) {
            DflVecSplitArgs sa = {a, f->conv_tmp, f->conv_part, h_bf16, n_cta};
            const dim3 grid(n_cta, nb);
            ln.tag = "vec";
            if (has_gamma) {
                GLM_TRY(ln.run(glm_dfl_vec_conv_p1_kernel<true>, grid, dim3(256), 0, sa));
                ln.tag = "vec";
                return ln.run(glm_dfl_vec_conv_p2_kernel<true>, grid, dim3(256), 0, sa);
            }
            GLM_TRY(ln.run(glm_dfl_vec_conv_p1_kernel<false>, grid, dim3(256), 0, sa));
            ln.tag = "vec";
            return ln.run(glm_dfl_vec_conv_p2_kernel<false>, grid, dim3(256), 0, sa);
        }
        if (ln.tag == nullptr) ln.tag = "vec";
        DflVecConvArgs ca = {a, h_bf16, h_fp8, h_fp8_sc};
        const dim3 blk((a.k / 256u) * 32u);
        const bool vec_fast = env_u32("LOOPY_GLIMMER_DFL_VEC_FAST", 1u) != 0u;
        const uint32_t rs = vec_fast ? a.raw_seg : 0u;
        if (has_gamma && has_codes) {
            if (rs == 3u) return ln.run(glm_dfl_vec_conv_reg_kernel<true, true, 3>, dim3(nb), blk, 0, ca);
            if (rs == 2u) return ln.run(glm_dfl_vec_conv_reg_kernel<true, true, 2>, dim3(nb), blk, 0, ca);
            if (rs == 1u) return ln.run(glm_dfl_vec_conv_reg_kernel<true, true, 1>, dim3(nb), blk, 0, ca);
            return ln.run(glm_dfl_vec_conv_reg_kernel<true, true, 0>, dim3(nb), blk, 0, ca);
        }
        if (has_gamma) {
            if (rs == 3u) return ln.run(glm_dfl_vec_conv_reg_kernel<true, false, 3>, dim3(nb), blk, 0, ca);
            if (rs == 2u) return ln.run(glm_dfl_vec_conv_reg_kernel<true, false, 2>, dim3(nb), blk, 0, ca);
            if (rs == 1u) return ln.run(glm_dfl_vec_conv_reg_kernel<true, false, 1>, dim3(nb), blk, 0, ca);
            return ln.run(glm_dfl_vec_conv_reg_kernel<true, false, 0>, dim3(nb), blk, 0, ca);
        }
        if (has_codes) {
            if (rs == 1u) return ln.run(glm_dfl_vec_conv_reg_kernel<false, true, 1>, dim3(nb), blk, 0, ca);
            return ln.run(glm_dfl_vec_conv_reg_kernel<false, true, 0>, dim3(nb), blk, 0, ca);
        }
        return ln.run(glm_dfl_vec_conv_reg_kernel<false, false, 0>, dim3(nb), blk, 0, ca);
    }
    return ln.vec(a, nb);
}

cudaError_t dfl_run_gemv(
    const Launcher& ln, const Dfl* f, const DflBf16Mat& bf16m, const DflFp8Mat& fp8m,
    const DflI8Mat& i8m, const uint16_t* bf16_w, const float* x_f32, uint32_t tok_off,
    uint32_t n_tok, float* out, uint64_t out_seg_stride, uint32_t n_rows, uint32_t split,
    bool native_bf16, bool use_h_bf16, bool use_h_fp8, uint32_t bf16_warps, uint32_t fp8_warps
) {
    ln.tag = "gemv";
    if (f->conv_i8 && i8m.w_i8 != nullptr) {
        DflGemvI8Args ga = {
            i8m.w_i8,
            i8m.w_sc,
            f->act.codes + static_cast<uint64_t>(tok_off) * f->act.code_stride,
            f->act.scale + tok_off,
            out,
            out_seg_stride,
            split,
            n_rows,
            i8m.n_rt,
            i8m.n_groups,
            n_tok,
            f->act.code_stride
        };
        const dim3 grid(i8m.n_rt, split);
        return n_tok <= 8u
            ? ln.run(glm_dfl_gemv_i8_kernel<1>, grid, dim3(32), 0, ga)
            : ln.run(glm_dfl_gemv_i8_kernel<2>, grid, dim3(32), 0, ga);
    }
    if (use_h_fp8 && f->conv_fp8 && fp8m.w_fp8 != nullptr && f->h_fp8 != nullptr) {
        DflGemvFp8Args fa = {
            fp8m.w_fp8,
            fp8m.w_sc,
            f->h_fp8 + static_cast<uint64_t>(tok_off) * f->act.code_stride,
            f->h_fp8_sc + tok_off,
            out,
            out_seg_stride,
            split,
            n_rows,
            fp8m.n_rt,
            fp8m.n_groups,
            n_tok,
            f->act.code_stride
        };
        const dim3 grid(fp8m.n_rt, split);
        const bool fp8_pair = env_u32("LOOPY_GLIMMER_DFL_FP8_PAIR", 0u) != 0u;
        if (fp8_warps == 1u) {
            return n_tok <= 8u
                ? ln.run(glm_dfl_gemv_fp8_kernel<1, 1>, grid, dim3(32), 0, fa)
                : ln.run(glm_dfl_gemv_fp8_kernel<2, 1>, grid, dim3(32), 0, fa);
        }
        if (fp8_warps == 8u) {
            if (fp8_pair) {
                return n_tok <= 8u
                    ? ln.run(glm_dfl_gemv_fp8_pair_kernel<1, 8>, grid, dim3(256), 0, fa)
                    : ln.run(glm_dfl_gemv_fp8_pair_kernel<2, 8>, grid, dim3(256), 0, fa);
            }
            return n_tok <= 8u
                ? ln.run(glm_dfl_gemv_fp8_kernel<1, 8>, grid, dim3(256), 0, fa)
                : ln.run(glm_dfl_gemv_fp8_kernel<2, 8>, grid, dim3(256), 0, fa);
        }
        if (fp8_pair) {
            return n_tok <= 8u
                ? ln.run(glm_dfl_gemv_fp8_pair_kernel<1, 4>, grid, dim3(128), 0, fa)
                : ln.run(glm_dfl_gemv_fp8_pair_kernel<2, 4>, grid, dim3(128), 0, fa);
        }
        return n_tok <= 8u
            ? ln.run(glm_dfl_gemv_fp8_kernel<1, 4>, grid, dim3(128), 0, fa)
            : ln.run(glm_dfl_gemv_fp8_kernel<2, 4>, grid, dim3(128), 0, fa);
    }
    if (use_h_bf16 && f->conv_bf16_packed && bf16m.w_mma != nullptr && f->h_bf16 != nullptr) {
        DflGemvBf16PackedArgs ba = {
            bf16m.w_mma,
            f->h_bf16 + static_cast<uint64_t>(tok_off) * f->d.d,
            out,
            out_seg_stride,
            split,
            n_rows,
            bf16m.n_rt,
            bf16m.n_step,
            f->d.d,
            n_tok
        };
        const dim3 grid(bf16m.n_rt, split);
        if (bf16_warps == 4u) {
            return n_tok <= 8u
                ? ln.run(glm_dfl_gemv_bf16_packed_kernel<1, 4>, grid, dim3(128), 0, ba)
                : ln.run(glm_dfl_gemv_bf16_packed_kernel<2, 4>, grid, dim3(128), 0, ba);
        }
        return n_tok <= 8u
            ? ln.run(glm_dfl_gemv_bf16_packed_kernel<1, 8>, grid, dim3(256), 0, ba)
            : ln.run(glm_dfl_gemv_bf16_packed_kernel<2, 8>, grid, dim3(256), 0, ba);
    }
    GemvArgs pa = {};
    pa.native = native_bf16;
    pa.w = bf16_w;
    pa.x = x_f32;
    pa.out = out;
    pa.out_seg_stride = out_seg_stride;
    pa.k_split = split;
    pa.n_rows = n_rows;
    pa.k = f->d.d;
    pa.n_tok = n_tok;
    const dim3 grid((n_rows + 15u) / 16u, split);
    return native_bf16
        ? ln.run(glm_dfl_gemv_bf16_kernel<true, 2>, grid, dim3(64), 0, pa)
        : ln.run(glm_dfl_gemv_bf16_kernel<false, 2>, grid, dim3(64), 0, pa);
}

cudaError_t dfl_run_gemm_q3(
    const Launcher& ln, const DflQ3Mat& m, const ActBufs& b, uint32_t nb,
    float* out, uint64_t out_seg_stride, bool fuse_gu
) {
    GemmArgs a = {};
    a.tiles = m.tiles;
    a.codes = b.codes;
    a.scale = b.scale;
    a.gsum = b.gsum;
    a.out = out;
    a.amax = (fuse_gu && b.amax_u32 != nullptr) ? b.amax_u32 : nullptr;
    a.out_seg_stride = out_seg_stride;
    a.n_rt = m.n_rt;
    a.n_groups = m.n_groups;
    a.k_split = m.split;
    a.n_tok = nb;
    a.code_stride = b.code_stride;
    a.gsum_stride = b.gsum_stride;
    a.out_stride = m.rows;
    a.tcc = 1u;
    const bool use_pipe = nb <= 16u && m.n_groups > 0u && env_u32("LOOPY_GLIMMER_DFL_Q3_PIPE", 1u) != 0u;
    if (use_pipe) {
        const uint32_t stages = env_u32("LOOPY_GLIMMER_DFL_Q3_PIPE_STAGES", 3u) == 2u ? 2u : 3u;
        const uint32_t ntg = nb <= 8u ? 1u : 2u;
        if (fuse_gu && m.split == 1u) {
            const uint32_t gu_env = env_u32("LOOPY_GLIMMER_DFL_Q3_GU_WARPS", 12u);
            const uint32_t gu_w = (gu_env == 6u || gu_env == 8u) ? gu_env : 12u;
            const uint32_t pairs_per_cta = gu_w >> 1;
            const dim3 grid(((m.n_rt >> 1) + pairs_per_cta - 1u) / pairs_per_cta);
            const size_t smem = static_cast<size_t>(stages) * dfl_q3_pipe_slab(ntg, gu_w);
            if (gu_w == 6u) {
                return nb <= 8u
                    ? ln.run(glm_dfl_gemm_q3_pipe_kernel<1, 6, true, 3>, grid, dim3(192), static_cast<size_t>(3u) * dfl_q3_pipe_slab(1u, 6u), a)
                    : ln.run(glm_dfl_gemm_q3_pipe_kernel<2, 6, true, 3>, grid, dim3(192), static_cast<size_t>(3u) * dfl_q3_pipe_slab(2u, 6u), a);
            }
            if (gu_w == 8u) {
                return nb <= 8u
                    ? ln.run(glm_dfl_gemm_q3_pipe_kernel<1, 8, true, 2>, grid, dim3(256), static_cast<size_t>(2u) * dfl_q3_pipe_slab(1u, 8u), a)
                    : ln.run(glm_dfl_gemm_q3_pipe_kernel<2, 8, true, 2>, grid, dim3(256), static_cast<size_t>(2u) * dfl_q3_pipe_slab(2u, 8u), a);
            }
            if (stages == 2u) {
                return nb <= 8u
                    ? ln.run(glm_dfl_gemm_q3_pipe_kernel<1, 12, true, 2>, grid, dim3(384), smem, a)
                    : ln.run(glm_dfl_gemm_q3_pipe_kernel<2, 12, true, 2>, grid, dim3(384), smem, a);
            }
            return nb <= 8u
                ? ln.run(glm_dfl_gemm_q3_pipe_kernel<1, 12, true, 3>, grid, dim3(384), smem, a)
                : ln.run(glm_dfl_gemm_q3_pipe_kernel<2, 12, true, 3>, grid, dim3(384), smem, a);
        }
        const uint32_t ow_env = env_u32("LOOPY_GLIMMER_DFL_Q3_OTHER_WARPS", 0u);
        const uint32_t ow = (ow_env == 4u || ow_env == 6u || ow_env == 8u)
            ? ow_env
            : (m.n_rt * m.split <= 1020u ? 6u : 8u);
        const uint32_t n_rb = (m.n_rt + ow - 1u) / ow;
        const dim3 grid(n_rb * m.split);
        const size_t smem = static_cast<size_t>(stages) * dfl_q3_pipe_slab(ntg, ow);
        if (ow == 4u) {
            return nb <= 8u
                ? ln.run(glm_dfl_gemm_q3_pipe_kernel<1, 4, false, 3>, grid, dim3(128), static_cast<size_t>(3u) * dfl_q3_pipe_slab(1u, 4u), a)
                : ln.run(glm_dfl_gemm_q3_pipe_kernel<2, 4, false, 3>, grid, dim3(128), static_cast<size_t>(3u) * dfl_q3_pipe_slab(2u, 4u), a);
        }
        if (ow == 6u) {
            if (stages == 2u) {
                return nb <= 8u
                    ? ln.run(glm_dfl_gemm_q3_pipe_kernel<1, 6, false, 2>, grid, dim3(192), smem, a)
                    : ln.run(glm_dfl_gemm_q3_pipe_kernel<2, 6, false, 2>, grid, dim3(192), smem, a);
            }
            return nb <= 8u
                ? ln.run(glm_dfl_gemm_q3_pipe_kernel<1, 6, false, 3>, grid, dim3(192), smem, a)
                : ln.run(glm_dfl_gemm_q3_pipe_kernel<2, 6, false, 3>, grid, dim3(192), smem, a);
        }
        if (stages == 2u) {
            return nb <= 8u
                ? ln.run(glm_dfl_gemm_q3_pipe_kernel<1, 8, false, 2>, grid, dim3(256), smem, a)
                : ln.run(glm_dfl_gemm_q3_pipe_kernel<2, 8, false, 2>, grid, dim3(256), smem, a);
        }
        return nb <= 8u
            ? ln.run(glm_dfl_gemm_q3_pipe_kernel<1, 8, false, 3>, grid, dim3(256), smem, a)
            : ln.run(glm_dfl_gemm_q3_pipe_kernel<2, 8, false, 3>, grid, dim3(256), smem, a);
    }
    const bool wide_w = env_u32("LOOPY_GLIMMER_DFL_Q_WARPS", 0u) != 0u;
    if (fuse_gu && m.split == 1u) {
        if (wide_w) {
            a.upc = 8u;
            const dim3 grid(((m.n_rt / 2u) + 3u) / 4u);
            return nb <= 8u
                ? ln.run(glm_dfl_gemm_q3_kernel<1, 8, true>, grid, dim3(256), 0, a)
                : ln.run(glm_dfl_gemm_q3_kernel<2, 8, true>, grid, dim3(256), 0, a);
        }
        a.upc = 2u;
        const dim3 grid(m.n_rt / 2u);
        return nb <= 8u
            ? ln.run(glm_dfl_gemm_q3_kernel<1, 2, true>, grid, dim3(64), 0, a)
            : ln.run(glm_dfl_gemm_q3_kernel<2, 2, true>, grid, dim3(64), 0, a);
    }
    if (wide_w) {
        a.upc = 4u;
        const dim3 grid((m.n_rt * m.split + 3u) / 4u);
        return nb <= 8u
            ? ln.run(glm_dfl_gemm_q3_kernel<1, 4, false>, grid, dim3(128), 0, a)
            : ln.run(glm_dfl_gemm_q3_kernel<2, 4, false>, grid, dim3(128), 0, a);
    }
    a.upc = 1u;
    const dim3 grid(m.n_rt * m.split);
    return nb <= 8u
        ? ln.run(glm_dfl_gemm_q3_kernel<1, 1, false>, grid, dim3(32), 0, a)
        : ln.run(glm_dfl_gemm_q3_kernel<2, 1, false>, grid, dim3(32), 0, a);
}

cudaError_t dfl_run_gemm_q2(
    const Launcher& ln, const DflQ2Mat& m, const ActBufs& b, uint32_t nb,
    float* out, uint64_t out_seg_stride, bool fuse_gu
) {
    GemmArgs a = {};
    a.tiles = m.tiles;
    a.codes = b.codes;
    a.scale = b.scale;
    a.gsum = b.gsum;
    a.out = out;
    a.amax = (fuse_gu && b.amax_u32 != nullptr) ? b.amax_u32 : nullptr;
    a.out_seg_stride = out_seg_stride;
    a.n_rt = m.n_rt;
    a.n_groups = m.n_groups;
    a.k_split = m.split;
    a.n_tok = nb;
    a.code_stride = b.code_stride;
    a.gsum_stride = b.gsum_stride;
    a.out_stride = m.rows;
    a.tcc = 1u;
    const bool wide_w = env_u32("LOOPY_GLIMMER_DFL_Q_WARPS", 0u) != 0u;
    if (fuse_gu && m.split == 1u) {
        if (wide_w) {
            a.upc = 8u;
            const dim3 grid(((m.n_rt / 2u) + 3u) / 4u);
            return nb <= 8u
                ? ln.run(glm_dfl_gemm_q2_kernel<1, 8, true>, grid, dim3(256), 0, a)
                : ln.run(glm_dfl_gemm_q2_kernel<2, 8, true>, grid, dim3(256), 0, a);
        }
        a.upc = 2u;
        const dim3 grid(m.n_rt / 2u);
        return nb <= 8u
            ? ln.run(glm_dfl_gemm_q2_kernel<1, 2, true>, grid, dim3(64), 0, a)
            : ln.run(glm_dfl_gemm_q2_kernel<2, 2, true>, grid, dim3(64), 0, a);
    }
    if (wide_w) {
        a.upc = 4u;
        const dim3 grid((m.n_rt * m.split + 3u) / 4u);
        return nb <= 8u
            ? ln.run(glm_dfl_gemm_q2_kernel<1, 4, false>, grid, dim3(128), 0, a)
            : ln.run(glm_dfl_gemm_q2_kernel<2, 4, false>, grid, dim3(128), 0, a);
    }
    a.upc = 1u;
    const dim3 grid(m.n_rt * m.split);
    return nb <= 8u
        ? ln.run(glm_dfl_gemm_q2_kernel<1, 1, false>, grid, dim3(32), 0, a)
        : ln.run(glm_dfl_gemm_q2_kernel<2, 1, false>, grid, dim3(32), 0, a);
}

KvArgs dfl_kv(const Dfl* f, const DflLayer& l, const float* y, const Mat& m, uint32_t k_off, uint32_t v_off) {
    KvArgs kv = {};
    kv.st = f->step;
    kv.y = y;
    kv.k_norm = l.k_norm;
    kv.freq = f->freq;
    kv.kv_k = l.ctx_k;
    kv.kv_v = l.ctx_v;
    kv.y_seg_stride = static_cast<uint64_t>(f->max_tok) * m.rows;
    kv.y_seg = m.split;
    kv.y_stride = m.rows;
    kv.k_off = k_off;
    kv.v_off = v_off;
    kv.n_kv_heads = f->d.n_kv_heads;
    kv.head_dim = f->d.head_dim;
    kv.neox = 1;
    kv.mma = 1;
    kv.eps = f->d.eps;
    return kv;
}

cudaError_t dfl_launch_kv_batch_step(
    const Launcher& ln, const Dfl* f, const GlmStep* st, const float* y, const Mat& m, uint32_t n,
    uint32_t layer_start, uint32_t layer_count
) {
    const GlmDflDesc& d = f->d;
    const uint32_t kv_dim = f->kv_dim();
    const uint64_t ns = n;
    if (layer_count <= kDflMaxLayers) {
        DflKvAllArgs ka = {};
        ka.st = st;
        ka.y = y;
        ka.freq = f->freq;
        ka.y_seg_stride = ns * m.rows;
        ka.y_seg = m.split;
        ka.y_stride = m.rows;
        ka.kv_dim = kv_dim;
        ka.n_kv_heads = d.n_kv_heads;
        ka.head_dim = d.head_dim;
        ka.eps = d.eps;
        for (uint32_t li = 0; li < layer_count; ++li) {
            const DflLayer& l = f->layers[layer_start + li];
            ka.k_norm[li] = l.k_norm;
            ka.ctx_k[li] = l.ctx_k;
            ka.ctx_v[li] = l.ctx_v;
        }
        ln.tag = "kv";
        return ln.run(glm_dfl_kv_all_kernel, dim3(d.n_kv_heads, n, layer_count), dim3(32), 0, ka);
    }
    for (uint32_t li = 0; li < layer_count; ++li) {
        KvArgs kv = dfl_kv(f, f->layers[layer_start + li], y, m, li * 2u * kv_dim, li * 2u * kv_dim + kv_dim);
        kv.y_seg_stride = ns * m.rows;
        kv.st = st;
        ln.tag = "kv";
        GLM_TRY(ln.run(glm_kv_kernel, dim3(d.n_kv_heads, n), dim3(32), 0, kv));
    }
    return cudaSuccess;
}

cudaError_t dfl_launch_kv_batch(
    const Launcher& ln, const Dfl* f, const float* y, const Mat& m, uint32_t n,
    uint32_t layer_start, uint32_t layer_count
) {
    return dfl_launch_kv_batch_step(ln, f, f->inj_step, y, m, n, layer_start, layer_count);
}

// Refresh temporary KV cache rows [pos0 .. pos0 + n - 1] from Block 1's final normalized
// hidden states (f->hidden[0 .. n - 1]) via enc_norm + kv_all before chaining Block 2.
cudaError_t record_chain_refresh_kv(Dfl* f, uint32_t n) {
    const GlmDflDesc& d = f->d;
    const Launcher& ln = f->ln;
    snprintf(ln.pass, sizeof(ln.pass), "C%03u", n);
    VecArgs g = dfl_vec(f, d.d);
    g.res = f->hidden;
    g.gamma = f->enc_norm;
    ln.tag = "chain_norm";
    GLM_TRY(ln.vec(g, n));
    ln.tag = "chain_kv";
    GLM_TRY(ln.gemm(f->kv_all, f->act, 0, n, f->y_kv, static_cast<uint64_t>(n) * f->kv_all.rows));
    return dfl_launch_kv_batch_step(ln, f, f->step, f->y_kv, f->kv_all, n, 0u, d.n_layers);
}

// Context rows of the first `n` tokens of the target's last pass.
cudaError_t record_inject(Dfl* f, uint32_t n) {
    const GlmDflDesc& d = f->d;
    Launcher ln = f->inj;
    const bool fast = n > 16u && env_u32("LOOPY_GLIMMER_INJECT_INT8", 0u);
    if (fast) ln.act16 = false;
    const auto vec = [&](uint32_t width) {
        VecArgs a = dfl_vec(f, width);
        a.act16 = ln.act16;
        a.codes = f->inj_act.codes;
        a.codes_hi = f->inj_act.codes_hi;
        a.scale = f->inj_act.scale;
        a.gsum = f->inj_act.gsum;
        return a;
    };
    Mat fc = f->fc, kv_all = f->kv_all;
    if (fast) fc.split = kv_all.split = 1;
    snprintf(ln.pass, sizeof(ln.pass), "I%03u", n);
    const uint64_t ns = n;
    const uint32_t fc_in = d.n_taps * d.d;

    if (!ln.act16 && (fc_in % 256u == 0u) && env_u32("LOOPY_GLIMMER_DFL_QUANT_TAPS", 1u) != 0u) {
        DflQuantTapsArgs qt = {
            f->target->taps,
            f->inj_act.codes,
            f->inj_act.scale,
            f->inj_act.gsum,
            fc_in,
            f->act.code_stride,
            f->act.gsum_stride
        };
        ln.tag = "vec";
        GLM_TRY(ln.run(glm_dfl_quant_taps_kernel, dim3(n), dim3(512), 0, qt));
    } else {
        VecArgs v = vec(fc_in);
        v.res = f->target->taps;
        GLM_TRY(ln.vec(v, n));
    }

    // Once vec(fc_in) finishes reading target->taps into inj_act, the next target forward pass
    // (e.g. on a lookup-skip step) can overwrite target->taps without blocking on fc + kv_all.
    if (f->ready != nullptr && f->target->inject_done != nullptr && !prof().on
        && env_u32("LOOPY_GLIMMER_DFL_TAPS_EARLY_RELEASE", 1u) != 0u) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        GLM_TRY(cudaStreamIsCapturing(ln.stream, &cap));
        GLM_TRY(cudaEventRecordWithFlags(f->target->inject_done, ln.stream,
            cap != cudaStreamCaptureStatusNone ? cudaEventRecordExternal : cudaEventRecordDefault));
    }

    GLM_TRY(ln.gemm(fc, f->inj_act, 0, n, f->y_fc, ns * f->fc.rows));

    VecArgs g = vec(d.d);
    g.raw = f->y_fc;
    g.raw_seg = fc.split;
    g.raw_seg_stride = ns * f->fc.rows;
    g.raw_stride = f->fc.rows;
    g.gamma = f->enc_norm;
    GLM_TRY(ln.vec(g, n));

    const uint32_t kv_dim = f->kv_dim();
    if (f->ready != nullptr && f->inject_l0_done != nullptr && d.n_layers > 1u && !prof().on) {
        // Split kv_all into L0 (signaled immediately via inject_l0_done) + L1..L-1 (overlapped
        // with draft Layer 0).
        const uint64_t kT = kv_all.f16_scales ? 2112ull : static_cast<uint64_t>(kTile);
        Mat kv_l0 = kv_all;
        kv_l0.rows = 2u * kv_dim;
        kv_l0.n_rt = kv_l0.rows / 16u;
        GLM_TRY(ln.gemm(kv_l0, f->inj_act, 0, n, f->y_kv, ns * kv_l0.rows));
        GLM_TRY(dfl_launch_kv_batch(ln, f, f->y_kv, kv_l0, n, 0u, 1u));

        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        GLM_TRY(cudaStreamIsCapturing(ln.stream, &cap));
        GLM_TRY(cudaEventRecordWithFlags(f->inject_l0_done, ln.stream,
            cap != cudaStreamCaptureStatusNone ? cudaEventRecordExternal : cudaEventRecordDefault));

        Mat kv_rest = kv_all;
        kv_rest.rows = (d.n_layers - 1u) * 2u * kv_dim;
        kv_rest.n_rt = kv_rest.rows / 16u;
        kv_rest.tiles = kv_all.tiles + static_cast<uint64_t>(kv_l0.n_rt) * kv_all.n_groups * kT;
        GLM_TRY(ln.gemm(kv_rest, f->inj_act, 0, n, f->y_kv, ns * kv_rest.rows));
        return dfl_launch_kv_batch(ln, f, f->y_kv, kv_rest, n, 1u, d.n_layers - 1u);
    }

    GLM_TRY(ln.gemm(kv_all, f->inj_act, 0, n, f->y_kv, ns * f->kv_all.rows));
    return dfl_launch_kv_batch(ln, f, f->y_kv, kv_all, n, 0u, d.n_layers);
}

// One draft pass over a block of `nb` tokens, up to the selector scores.
// phase: 0 = full pass, 1 = embed..L0 qkv, 2 = L0 attn..L1 qkv, 3 = L1 attn..end, 4 = L0 attn..end (1L).
cudaError_t record_draft(Dfl* f, uint32_t nb, int phase, uint32_t attn_n_slice = 1u) {
    const GlmDflDesc& d = f->d;
    const Launcher& ln = f->ln;
    snprintf(ln.pass, sizeof(ln.pass), "D%03u", nb);
    const Ctx* tg = f->target;
    const uint64_t mt = nb;
    const uint32_t q_dim = f->q_dim();
    const uint32_t kv_dim = f->kv_dim();
    const uint32_t proj = f->proj();
    const bool native_bf16 = env_u32("LOOPY_GLIMMER_DFL_BF16", 0u) != 0u;
    const bool use_conv_i8 = f->conv_i8;
    const bool vec_reg_ok = d.d <= 8192u && d.d % 256u == 0u && d.d <= f->smem_max
        && env_u32("LOOPY_GLIMMER_DFL_VEC_REG", 1u) != 0u;
    const bool use_h_fp8 = !use_conv_i8 && f->conv_fp8 && vec_reg_ok;
    const bool use_h_bf16 = !use_conv_i8 && !use_h_fp8 && native_bf16 && f->conv_bf16_packed && vec_reg_ok;
    const uint32_t bf16_warps = env_u32("LOOPY_GLIMMER_DFL_BF16_WARPS", 8u) == 4u ? 4u : 8u;
    const uint32_t fp8_warps_raw = env_u32("LOOPY_GLIMMER_DFL_FP8_WARPS", 8u);
    const uint32_t fp8_warps = (fp8_warps_raw == 1u || fp8_warps_raw == 4u) ? fp8_warps_raw : 8u;
    const uint32_t n_d_grps = std::max(1u, d.d / 256u);
    const uint32_t raw_gemv_split = use_conv_i8
        ? env_u32("LOOPY_GLIMMER_DFL_CONV_SPLIT", 4u)
        : (use_h_fp8 ? env_u32("LOOPY_GLIMMER_DFL_FP8_SPLIT", 3u)
                     : (use_h_bf16 ? env_u32("LOOPY_GLIMMER_DFL_BF16_SPLIT", 3u)
                                   : env_u32("LOOPY_GLIMMER_GEMV_SPLIT", 2u)));
    const uint32_t max_split = (use_conv_i8 || use_h_fp8) ? std::min(kGemvMaxSplit, n_d_grps) : kGemvMaxSplit;
    const uint32_t gemv_split = std::max(1u, std::min(max_split, raw_gemv_split));
    const bool dfl_fuse_attn = !f->d.act16 && f->act.amax_u32 != nullptr && env_u32("LOOPY_GLIMMER_DFL_FUSE_ATTN", 0u) != 0u;
    const bool dfl_fuse_gu = !f->d.act16 && f->act.amax_u32 != nullptr && env_u32("LOOPY_GLIMMER_DFL_FUSE_GU", 1u) != 0u;
    const bool dfl_fast_attn = env_u32("LOOPY_GLIMMER_DFL_FAST_ATTN", 1u) != 0u;
    const bool use_dfl_attn = dfl_fast_attn && (d.head_dim == 64u || d.head_dim == 128u);
    const bool fuse_dfl_attn_quant = use_dfl_attn && !f->d.act16 && f->act.amax_u32 != nullptr
        && env_u32("LOOPY_GLIMMER_DFL_ATTN_FUSE_QUANT", 1u) != 0u;

    if (phase == 0 || phase == 1) {
        if (d.d <= 8192u && d.d % 256u == 0u && d.d <= f->smem_max) {
            DflEmbedNormArgs en = {};
            en.st = f->step;
            en.embd = tg->embd;
            en.gamma = f->layers[0].attn_norm;
            en.x_out = f->x;
            en.h_out = f->hbuf_a;
            en.h_bf16 = use_h_bf16 ? f->h_bf16 : nullptr;
            en.h_fp8 = use_h_fp8 ? f->h_fp8 : nullptr;
            en.h_fp8_sc = use_h_fp8 ? f->h_fp8_sc : nullptr;
            en.codes = use_conv_i8 ? f->act.codes : nullptr;
            en.scale = f->act.scale;
            en.gsum = f->act.gsum;
            en.row_bytes = tg->embd_row_bytes;
            en.d = d.d;
            en.code_stride = f->act.code_stride;
            en.gsum_stride = f->act.gsum_stride;
            en.eps = d.eps;
            ln.tag = "embed";
            GLM_TRY(ln.run(glm_dfl_embed_norm_kernel, dim3(nb), dim3((d.d / 256u) * 32u), 0, en));
        } else {
            EmbedArgs e = {};
            e.st = f->step;
            e.embd = tg->embd;
            e.out = f->x;
            e.row_bytes = tg->embd_row_bytes;
            e.d = d.d;
            e.norm = 0;
            e.eps = d.eps;
            ln.tag = "embed";
            GLM_TRY(ln.run(glm_embed_kernel, dim3(nb), dim3(kVecThreads), (kVecWarps + d.d) * sizeof(float), e));

            VecArgs h0 = dfl_vec(f, d.d);
            h0.codes = use_conv_i8 ? f->act.codes : nullptr;
            h0.res = f->x;
            h0.gamma = f->layers[0].attn_norm;
            h0.h_out = f->hbuf_a;
            GLM_TRY(ln.vec(h0, nb));
        }
    }

    const uint32_t il_start = (phase == 3) ? 1u : 0u;
    const uint64_t dyn_seg_stride = static_cast<uint64_t>(nb) * proj;
    for (uint32_t il = il_start; il < d.n_layers; ++il) {
        const DflLayer& l = f->layers[il];
        const bool skip_pre_attn = (phase == 2 && il == 0u) || (phase == 3 && il == 1u) || (phase == 4 && il == 0u);
        if (!skip_pre_attn) {
            GLM_TRY(dfl_run_gemv(
                ln, f, l.attn_conv_bf16, l.attn_conv_fp8, l.attn_conv_i8, l.attn_conv_proj,
                f->hbuf_a, 0u, nb, f->dyn_a, dyn_seg_stride, proj, gemv_split,
                native_bf16, use_h_bf16, use_h_fp8, bf16_warps, fp8_warps));

            VecArgs ci = dfl_vec(f, d.d);
            ci.raw = f->hbuf_a;
            ci.raw_stride = d.d;
            dfl_conv(f, ci, f->dyn_a, l.attn_conv_base, 0);
            ci.conv_dyn_seg = gemv_split;
            ci.conv_dyn_seg_stride = dyn_seg_stride;
            ci.amax_reset = (fuse_dfl_attn_quant || (dfl_fuse_attn && dfl_fast_attn && !use_dfl_attn))
                ? f->act.amax_u32 : nullptr;
            GLM_TRY(dfl_run_vec(ln, f, ci, nb));
            ln.tag = "gemm_qkv";
            if (f->attn_q3 && l.qkv_q3.tiles != nullptr) {
                GLM_TRY(dfl_run_gemm_q3(ln, l.qkv_q3, f->act, nb, f->y_qkv, mt * l.qkv.rows, false));
            } else {
                GLM_TRY(ln.gemm(l.qkv, f->act, 0, nb, f->y_qkv, mt * l.qkv.rows));
            }
        }
        if ((phase == 1 && il == 0u) || (phase == 2 && il == 1u)) {
            return cudaSuccess;
        }

        if (use_dfl_attn) {
            // Fused block KV + pre-built tail tiles + branchless STAGE prefix loop + fused q_amax.
            const uint32_t tpc = attn_tpc(d.n_heads, d.n_kv_heads);
            const uint32_t n_tg = (nb + tpc - 1u) / tpc;
            DflAttnArgs da = {};
            da.st = f->step;
            da.y = f->y_qkv;
            da.q_norm = l.q_norm;
            da.k_norm = l.k_norm;
            da.freq = f->freq;
            da.kv_k = l.ctx_k;
            da.kv_v = l.ctx_v;
            da.out = f->attn_out;
            da.part = f->attn_part;
            da.q_amax = fuse_dfl_attn_quant ? f->act.amax_u32 : nullptr;
            da.y_seg_stride = mt * l.qkv.rows;
            da.y_seg = l.qkv.split;
            da.y_stride = l.qkv.rows;
            da.k_off = q_dim;
            da.v_off = q_dim + kv_dim;
            da.n_tok = nb;
            da.n_heads = d.n_heads;
            da.n_kv_heads = d.n_kv_heads;
            da.window = d.window;
            da.tpc = tpc;
            da.eps = d.eps;
            da.kq_scale = 1.0f / sqrtf(static_cast<float>(d.head_dim));
            ln.tag = "attn";
            if (attn_n_slice >= 4u) {
                const dim3 grid(d.n_kv_heads, n_tg, 4u);
                if (d.head_dim == 64u) GLM_TRY(ln.run(glm_dfl_attn_kernel<64, 4>, grid, dim3(256), 0, da));
                else GLM_TRY(ln.run(glm_dfl_attn_kernel<128, 4>, grid, dim3(256), 0, da));
                DflAttnMergeArgs mg = {
                    f->attn_part, f->attn_out, fuse_dfl_attn_quant ? f->act.amax_u32 : nullptr,
                    nb, d.n_heads, d.n_kv_heads, d.head_dim, tpc, 4u
                };
                ln.tag = "attn_merge";
                GLM_TRY(ln.run(glm_dfl_attn_merge_kernel<4>, dim3(d.n_kv_heads, n_tg), dim3(256), 0, mg));
            } else if (attn_n_slice >= 2u) {
                const dim3 grid(d.n_kv_heads, n_tg, 2u);
                if (d.head_dim == 64u) GLM_TRY(ln.run(glm_dfl_attn_kernel<64, 2>, grid, dim3(256), 0, da));
                else GLM_TRY(ln.run(glm_dfl_attn_kernel<128, 2>, grid, dim3(256), 0, da));
                DflAttnMergeArgs mg = {
                    f->attn_part, f->attn_out, fuse_dfl_attn_quant ? f->act.amax_u32 : nullptr,
                    nb, d.n_heads, d.n_kv_heads, d.head_dim, tpc, 2u
                };
                ln.tag = "attn_merge";
                GLM_TRY(ln.run(glm_dfl_attn_merge_kernel<2>, dim3(d.n_kv_heads, n_tg), dim3(256), 0, mg));
            } else {
                const dim3 grid(d.n_kv_heads, n_tg, 1u);
                if (d.head_dim == 64u) GLM_TRY(ln.run(glm_dfl_attn_kernel<64, 1>, grid, dim3(256), 0, da));
                else GLM_TRY(ln.run(glm_dfl_attn_kernel<128, 1>, grid, dim3(256), 0, da));
            }
            if (fuse_dfl_attn_quant) {
                QuantDirectArgs qa = {
                    f->attn_out, f->act.amax_u32, f->act.codes, f->act.scale, f->act.gsum,
                    q_dim, f->act.code_stride, f->act.gsum_stride
                };
                ln.tag = "quant_attn";
                GLM_TRY(ln.pdl
                    ? ln.run(glm_quant_direct_pdl_kernel, dim3((q_dim / 256u + 7u) / 8u, nb), dim3(256), 0, qa)
                    : ln.run(glm_quant_direct_kernel, dim3((q_dim / 256u + 7u) / 8u, nb), dim3(256), 0, qa));
            } else {
                VecArgs vq = dfl_vec(f, q_dim);
                vq.res = f->attn_out;
                GLM_TRY(ln.vec(vq, nb));
            }
        } else {
            KvArgs kv = dfl_kv(f, l, f->y_qkv, l.qkv, q_dim, q_dim + kv_dim);
            kv.y_seg_stride = mt * l.qkv.rows;
            ln.tag = "kv";
            GLM_TRY(ln.run(glm_kv_kernel, dim3(d.n_kv_heads, nb), dim3(32), 0, kv));

            AttnMmaArgs at = {};
            at.st = f->step;
            at.y = f->y_qkv;
            at.q_norm = l.q_norm;
            at.freq = f->freq;
            at.kv_k = l.ctx_k;
            at.kv_v = l.ctx_v;
            at.part = f->attn_part;
            at.y_seg_stride = kv.y_seg_stride;
            at.y_seg = kv.y_seg;
            at.y_stride = kv.y_stride;
            at.q_off = 0;
            at.n_tok = nb;
            at.n_heads = d.n_heads;
            at.n_kv_heads = d.n_kv_heads;
            at.head_dim = d.head_dim;
            at.window = d.window;
            at.causal = 0;
            at.neox = 1;
            at.eps = d.eps;
            at.kq_scale = 1.0f / sqrtf(static_cast<float>(d.head_dim));
            const bool fuse_this_attn = dfl_fuse_attn && dfl_fast_attn;
            at.q_amax = fuse_this_attn ? f->act.amax_u32 : nullptr;
            VecArgs vq = dfl_vec(f, q_dim);
            GLM_TRY(launch_attn(ln, "attn", at, attn_tpc(d.n_heads, d.n_kv_heads), f->attn_out, kNone, &vq));

            if (fuse_this_attn) {
                QuantDirectArgs qa = {
                    f->attn_out, f->act.amax_u32, f->act.codes, f->act.scale, f->act.gsum,
                    q_dim, f->act.code_stride, f->act.gsum_stride
                };
                ln.tag = "quant_attn";
                GLM_TRY(ln.run(glm_quant_direct_kernel, dim3((q_dim / 256u + 7u) / 8u, nb), dim3(256), 0, qa));
            } else {
                vq.res = f->attn_out;
                if (vq.codes) GLM_TRY(ln.vec(vq, nb));
            }
        }
        ln.tag = "gemm_o";
        if (f->attn_q3 && l.o_q3.tiles != nullptr) {
            GLM_TRY(dfl_run_gemm_q3(ln, l.o_q3, f->act, nb, f->y_o, mt * l.o.rows, false));
        } else {
            GLM_TRY(ln.gemm(l.o, f->act, 0, nb, f->y_o, mt * l.o.rows));
        }

        // f = x + conv(attn_output), FFN pre norm (+ INT8 quantize hbuf_b for ffn_conv_proj when conv_i8).
        VecArgs co = dfl_vec(f, d.d);
        if (!use_conv_i8) co.codes = nullptr;
        co.res = f->x;
        co.raw = f->y_o;
        co.raw_seg = l.o.split;
        co.raw_seg_stride = mt * l.o.rows;
        co.raw_stride = l.o.rows;
        dfl_conv(f, co, f->dyn_a, l.attn_conv_base, 1);
        co.conv_dyn_seg = gemv_split;
        co.conv_dyn_seg_stride = dyn_seg_stride;
        co.x_out = f->f;
        co.gamma = l.ffn_norm;
        co.h_out = f->hbuf_b;
        GLM_TRY(dfl_run_vec(ln, f, co, nb,
            use_h_bf16 ? f->h_bf16 : nullptr,
            use_h_fp8 ? f->h_fp8 : nullptr,
            use_h_fp8 ? f->h_fp8_sc : nullptr));

        GLM_TRY(dfl_run_gemv(
            ln, f, l.ffn_conv_bf16, l.ffn_conv_fp8, l.ffn_conv_i8, l.ffn_conv_proj,
            f->hbuf_b, 0u, nb, f->dyn_f, dyn_seg_stride, proj, gemv_split,
            native_bf16, use_h_bf16, use_h_fp8, bf16_warps, fp8_warps));

        VecArgs fi = dfl_vec(f, d.d);
        fi.raw = f->hbuf_b;
        fi.raw_stride = d.d;
        dfl_conv(f, fi, f->dyn_f, l.ffn_conv_base, 0);
        fi.conv_dyn_seg = gemv_split;
        fi.conv_dyn_seg_stride = dyn_seg_stride;
        const bool fuse_this_gu = dfl_fuse_gu && l.gu.split == 1u;
        fi.amax_reset = fuse_this_gu ? f->act.amax_u32 : nullptr;
        GLM_TRY(dfl_run_vec(ln, f, fi, nb));
        ln.tag = "gemm_gu";
        if (f->ffn_q2 && l.gu_q2.tiles != nullptr) {
            GLM_TRY(dfl_run_gemm_q2(ln, l.gu_q2, f->act, nb, f->y_gu, mt * l.gu.rows, fuse_this_gu));
        } else if (f->ffn_q3 && l.gu_q3.tiles != nullptr) {
            GLM_TRY(dfl_run_gemm_q3(ln, l.gu_q3, f->act, nb, f->y_gu, mt * l.gu.rows, fuse_this_gu));
        } else {
            GLM_TRY(ln.gemm(l.gu, f->act, 0, nb, f->y_gu, mt * l.gu.rows, fuse_this_gu));
        }

        if (fuse_this_gu) {
            QuantDirectArgs qa = {
                f->y_gu, f->act.amax_u32, f->act.codes, f->act.scale, f->act.gsum,
                d.ff, f->act.code_stride, f->act.gsum_stride
            };
            ln.tag = "quant_gu";
            GLM_TRY(ln.pdl
                ? ln.run(glm_quant_direct_pdl_kernel, dim3((d.ff / 256u + 7u) / 8u, nb), dim3(256), 0, qa)
                : ln.run(glm_quant_direct_kernel, dim3((d.ff / 256u + 7u) / 8u, nb), dim3(256), 0, qa));
        } else {
            VecArgs vs = dfl_vec(f, d.ff);
            vs.mode = 1;
            vs.raw = f->y_gu;
            vs.raw_seg = l.gu.split;
            vs.raw_seg_stride = mt * l.gu.rows;
            vs.raw_stride = l.gu.rows;
            GLM_TRY(ln.vec(vs, nb));
        }
        ln.tag = "gemm_down";
        if (f->ffn_q2 && l.down_q2.tiles != nullptr) {
            GLM_TRY(dfl_run_gemm_q2(ln, l.down_q2, f->act, nb, f->y_dn, mt * l.down.rows, false));
        } else if (f->ffn_q3 && l.down_q3.tiles != nullptr) {
            GLM_TRY(dfl_run_gemm_q3(ln, l.down_q3, f->act, nb, f->y_dn, mt * l.down.rows, false));
        } else {
            GLM_TRY(ln.gemm(l.down, f->act, 0, nb, f->y_dn, mt * l.down.rows));
        }

        // x = f + conv(ffn_down), then the next layer's pre norm or the final norm.
        const bool last = il + 1u == d.n_layers;
        VecArgs fo = dfl_vec(f, d.d);
        fo.res = f->f;
        fo.raw = f->y_dn;
        fo.raw_seg = l.down.split;
        fo.raw_seg_stride = mt * l.down.rows;
        fo.raw_stride = l.down.rows;
        dfl_conv(f, fo, f->dyn_f, l.ffn_conv_base, 1);
        fo.conv_dyn_seg = gemv_split;
        fo.conv_dyn_seg_stride = dyn_seg_stride;
        fo.x_out = last ? nullptr : f->x;
        if (last) {
            fo.gamma = f->out_norm;
            fo.h_out = f->hidden;
        } else {
            if (!use_conv_i8) fo.codes = nullptr;
            fo.gamma = f->layers[il + 1u].attn_norm;
            fo.h_out = f->hbuf_a;
        }
        GLM_TRY(dfl_run_vec(ln, f, fo, nb,
            use_h_bf16 ? f->h_bf16 : nullptr,
            use_h_fp8 ? f->h_fp8 : nullptr,
            use_h_fp8 ? f->h_fp8_sc : nullptr));
    }

    // Shared LM head on slots 1.., candidates, selector.
    // Overlap sel_hidden GEMV on f->inj.stream in parallel with LM head (disjoint buffers,
    // natively captured as a fork/join inside the same CUDA graph!).
    const uint32_t ns = nb - 1u;
    const bool post = d.softcap_post != 0u;
    const uint64_t gate_seg_stride = static_cast<uint64_t>(ns) * d.rank;
    const bool overlap_sel = !prof().on && f->inj.stream != ln.stream
        && f->sel_fork_ev != nullptr && f->sel_join_ev != nullptr;
    if (overlap_sel) {
        GLM_TRY(cudaEventRecord(f->sel_fork_ev, ln.stream));
        GLM_TRY(cudaStreamWaitEvent(f->inj.stream, f->sel_fork_ev, 0));
        Launcher sel_ln = ln;
        sel_ln.stream = f->inj.stream;
        GLM_TRY(dfl_run_gemv(
            sel_ln, f, f->sel_hidden_bf16, f->sel_hidden_fp8, f->sel_hidden_i8, f->sel_hidden,
            f->hidden + d.d, 1u, ns, f->gate, gate_seg_stride, d.rank, gemv_split,
            native_bf16, use_h_bf16, use_h_fp8, bf16_warps, fp8_warps));
        GLM_TRY(cudaEventRecord(f->sel_join_ev, f->inj.stream));
    }

    if (f->head_2stage) {
        const uint32_t n_groups = f->shortlist.n_groups;
        const uint32_t full_vocab = f->target->d.vocab;
        // Opt-in BPE-frequency prefix vocab shortlist for drafter head_1b + topm only
        // (target ALWAYS verifies full vocab 100% losslessly; zero token remap needed!).
        const uint32_t vlim_env = env_u32("LOOPY_GLIMMER_DFL_VOCAB_LIMIT", 0u);
        const uint32_t dfl_vocab = (vlim_env >= 1024u && vlim_env < full_vocab)
            ? (vlim_env & ~15u)
            : full_vocab;
        const uint32_t n_rt = (dfl_vocab < full_vocab) ? (dfl_vocab / 16u) : f->shortlist.n_rt;
        const bool pruned = f->head_keep_grps > 0u && f->head_keep_grps < n_groups && f->head_1b_pruned != nullptr;
        const uint32_t hw = f->head_warps;
        const dim3 hgrid((n_rt + hw - 1u) / hw);
        const dim3 hblk(hw * 32u);
        ln.tag = "head_1b";
        if (pruned) {
            DflHead1bPrunedArgs h1 = {
                f->head_1b_pruned,
                f->head_grp_map,
                f->act.codes + f->act.code_stride,
                f->head_coarse,
                n_rt,
                dfl_vocab,
                f->head_keep_grps,
                ns,
                f->act.code_stride
            };
            switch (hw) {
                case 1: GLM_TRY(ln.run(glm_dfl_head_1b_pruned_kernel<1>, hgrid, hblk, 0, h1)); break;
                case 2: GLM_TRY(ln.run(glm_dfl_head_1b_pruned_kernel<2>, hgrid, hblk, 0, h1)); break;
                case 8: GLM_TRY(ln.run(glm_dfl_head_1b_pruned_kernel<8>, hgrid, hblk, 0, h1)); break;
                default: GLM_TRY(ln.run(glm_dfl_head_1b_pruned_kernel<4>, hgrid, hblk, 0, h1)); break;
            }
        } else {
            Head1bArgs h1 = {
                f->head_1b,
                f->act.codes + f->act.code_stride,
                f->head_coarse,
                n_rt,
                dfl_vocab,
                n_groups,
                ns,
                f->act.code_stride
            };
            if (env_u32("LOOPY_GLIMMER_DFL_HEAD_FAST", 1u) != 0u) {
                if (ns <= 8u) {
                    switch (hw) {
                        case 1: GLM_TRY(ln.run(glm_dfl_head_1b_kernel<1, 1>, hgrid, hblk, 0, h1)); break;
                        case 2: GLM_TRY(ln.run(glm_dfl_head_1b_kernel<1, 2>, hgrid, hblk, 0, h1)); break;
                        case 4: GLM_TRY(ln.run(glm_dfl_head_1b_kernel<1, 4>, hgrid, hblk, 0, h1)); break;
                        default: GLM_TRY(ln.run(glm_dfl_head_1b_kernel<1, 8>, hgrid, hblk, 0, h1)); break;
                    }
                } else {
                    switch (hw) {
                        case 1: GLM_TRY(ln.run(glm_dfl_head_1b_kernel<2, 1>, hgrid, hblk, 0, h1)); break;
                        case 2: GLM_TRY(ln.run(glm_dfl_head_1b_kernel<2, 2>, hgrid, hblk, 0, h1)); break;
                        case 4: GLM_TRY(ln.run(glm_dfl_head_1b_kernel<2, 4>, hgrid, hblk, 0, h1)); break;
                        default: GLM_TRY(ln.run(glm_dfl_head_1b_kernel<2, 8>, hgrid, hblk, 0, h1)); break;
                    }
                }
            } else {
                switch (hw) {
                    case 1: GLM_TRY(ln.run(glm_head_1b_kernel<1>, hgrid, hblk, 0, h1)); break;
                    case 2: GLM_TRY(ln.run(glm_head_1b_kernel<2>, hgrid, hblk, 0, h1)); break;
                    case 8: GLM_TRY(ln.run(glm_head_1b_kernel<8>, hgrid, hblk, 0, h1)); break;
                    default: GLM_TRY(ln.run(glm_head_1b_kernel<4>, hgrid, hblk, 0, h1)); break;
                }
            }
        }
        const uint32_t topm_fast_def = env_u32("LOOPY_GLIMMER_DFL_TOPM_FAST", 1u);
        const bool topm_exact = env_u32("LOOPY_GLIMMER_DFL_TOPM_EXACT", topm_fast_def) != 0u;
        const bool refine_fast = env_u32("LOOPY_GLIMMER_DFL_HEAD_REFINE_FAST", topm_fast_def) != 0u;
        CoarseTopmArgs tm = {f->head_coarse, f->head_cands, dfl_vocab, f->head_m};
        ln.tag = "head_topm";
        if (topm_exact) {
            GLM_TRY(ln.run(glm_dfl_topm_exact_kernel, dim3(ns), dim3(1024), 0, tm));
        } else {
            GLM_TRY(ln.run(glm_coarse_topm_kernel, dim3(ns), dim3(1024), 0, tm));
        }
        HeadRefineArgs rf = {
            f->head_row_q,
            f->head_row_sc,
            f->act.codes + f->act.code_stride,
            f->act.scale + 1,
            f->act.gsum + f->act.gsum_stride,
            f->head_cands,
            f->head_refine,
            f->head_m,
            n_groups,
            f->act.code_stride,
            f->act.gsum_stride
        };
        ln.tag = "head_refine";
        if (refine_fast) {
            GLM_TRY(ln.run(glm_dfl_head_refine_fast_kernel, dim3((f->head_m + 3u) / 4u, ns), dim3(128), 0, rf));
        } else {
            GLM_TRY(ln.run(glm_head_refine_kernel, dim3((f->head_m + 3u) / 4u, ns), dim3(128), 0, rf));
        }
        DflTopkIndexedArgs tki = {
            f->head_refine,
            f->head_cands,
            f->cand,
            f->unary,
            f->head_lse,
            f->head_m,
            d.top_k,
            d.logit_scale,
            post ? 0.0f : d.softcap,
            d.softcap
        };
        ln.tag = "head_topk";
        if (refine_fast && f->head_m <= 512u) {
            GLM_TRY(ln.run(glm_dfl_topk_small_kernel, dim3(ns), dim3(256), 0, tki));
        } else {
            GLM_TRY(ln.run(glm_dfl_topk_indexed_kernel, dim3(ns), dim3(256), 0, tki));
        }
    } else {
        ln.tag = "gemm_head";
        GLM_TRY(ln.gemm(f->shortlist, f->act, 1, ns, f->y_head, static_cast<uint64_t>(GLM_MAX_BLOCK) * f->shortlist.rows));
        TopkArgs tk = {};
        tk.prompt_ids = f->prompt_ids;
        tk.base_rows = f->base_rows;
        tk.y = f->y_head;
        tk.cand = f->cand;
        tk.unary = f->unary;
        tk.n_rows = f->shortlist.rows;
        tk.y_stride = f->shortlist.rows;
        tk.top_k = d.top_k;
        tk.logit_scale = d.logit_scale;
        tk.softcap = post ? 0.0f : d.softcap;
        const uint32_t bucket = (f->shortlist.rows + 1023u) / 1024u;
        const size_t tk_smem = (96u + 2u * GLM_MAX_TOPK + 2048u + 2u * d.top_k * bucket) * sizeof(uint32_t);
        ln.tag = "topk";
        GLM_TRY(ln.run(glm_topk_kernel, dim3(ns), dim3(1024), tk_smem, tk));
    }

    if (overlap_sel) {
        GLM_TRY(cudaStreamWaitEvent(ln.stream, f->sel_join_ev, 0));
    } else {
        GLM_TRY(dfl_run_gemv(
            ln, f, f->sel_hidden_bf16, f->sel_hidden_fp8, f->sel_hidden_i8, f->sel_hidden,
            f->hidden + d.d, 1u, ns, f->gate, gate_seg_stride, d.rank, gemv_split,
            native_bf16, use_h_bf16, use_h_fp8, bf16_warps, fp8_warps));
    }

    SelectorArgs se = {};
    se.st = f->step;
    se.cand = f->cand;
    se.unary = f->unary;
    se.gate = f->gate;
    se.gate_seg = gemv_split;
    se.gate_seg_stride = gate_seg_stride;
    se.prev = f->sel_prev;
    se.next = f->sel_next;
    se.scores = f->scores;
    se.rank = d.rank;
    se.top_k = d.top_k;
    se.softcap = post ? d.softcap : 0.0f;
    ln.tag = "selector";
    const bool use_sel_mma = !f->d.act16 && native_bf16;
    if (d.rank <= (use_sel_mma ? 512u : 480u) && (d.rank & 15u) == 0u) {
        const size_t sel_smem = static_cast<size_t>(d.rank) * (use_sel_mma ? 68u : 100u);
        DflSelectorArgs dse = {se, d.mask_token};
        return use_sel_mma
            ? ln.run(glm_dfl_selector_kernel<true>, dim3(ns), dim3(256), sel_smem, dse)
            : ln.run(glm_dfl_selector_kernel<false>, dim3(ns), dim3(256), sel_smem, dse);
    }
    return ln.run(glm_selector_kernel, dim3(ns), dim3(256), 0, se);
}

void destroy_graphs(std::map<uint64_t, cudaGraphExec_t>& graphs) {
    for (auto& kv : graphs) {
        cudaGraphExecDestroy(kv.second);
    }
    graphs.clear();
}

cudaError_t allow_smem(const void* kernel, size_t bytes) {
    if (bytes <= 48u * 1024u) {
        return cudaSuccess;
    }
    return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
}

uint32_t env_u32(const char* name, uint32_t fallback) {
    const char* e = getenv(name);
    if (e == nullptr || e[0] == '\0') {
        return fallback;
    }
    return static_cast<uint32_t>(strtoul(e, nullptr, 10));
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// C ABI: target
// ---------------------------------------------------------------------------------------------

extern "C" {

int32_t loopy_glm_create(const GlmDesc* desc, const uint8_t* layer_is_swa, uint64_t* out_handle) {
    return loopy_glm_create_batch(desc, layer_is_swa, 1u, out_handle);
}

int32_t loopy_glm_create_batch(
    const GlmDesc* desc, const uint8_t* layer_is_swa, uint32_t max_batch, uint64_t* out_handle
) {
    if (desc == nullptr || layer_is_swa == nullptr || out_handle == nullptr
        || max_batch == 0u || max_batch > GLM_MAX_BATCH) {
        return cudaErrorInvalidValue;
    }
    const GlmDesc& d = *desc;
    const uint32_t q_dim = d.n_heads * d.head_dim;
    if (d.n_layers == 0 || d.d % 256u != 0u || d.ff % 256u != 0u || q_dim % 256u != 0u
        || d.head_dim % 64u != 0u || d.head_dim > 128u || d.n_kv_heads == 0
        || d.n_heads % d.n_kv_heads != 0u || (d.n_kv_heads * d.head_dim) % 16u != 0u
        || d.n_heads / d.n_kv_heads > 16u || d.vocab % 16u != 0u || d.max_tok == 0 || d.max_tok > GLM_MAX_TOK || d.kv_cap == 0
        || d.n_taps > GLM_MAX_TAPS || d.window == 0) {
        return cudaErrorInvalidValue;
    }
    Ctx* c = new (std::nothrow) Ctx();
    if (c == nullptr) {
        return cudaErrorMemoryAllocation;
    }
    c->d = d;
    c->max_batch = max_batch;
    c->slot_seq_len.assign(max_batch, 0u);
    c->layers.resize(d.n_layers);
    for (uint32_t i = 0; i < d.n_layers; ++i) {
        c->layers[i].swa = layer_is_swa[i] != 0;
    }
    c->use_graph = (d.flags & GLM_FLAG_GRAPH) != 0u;
    c->ln.pdl = (d.flags & GLM_FLAG_PDL) != 0u;
    c->ln.act16 = d.act16 != 0u;
    const auto fail = [&](cudaError_t err) -> int32_t {
        if (c->host_batch != nullptr) cudaFreeHost(c->host_batch);
        if (c->host_head_best != nullptr) cudaFreeHost(c->host_head_best);
        if (c->host_tree != nullptr) cudaFreeHost(c->host_tree);
        if (c->host_step != nullptr) cudaFreeHost(c->host_step);
        if (c->ln.stream != nullptr) cudaStreamDestroy(c->ln.stream);
        delete c;
        return err;
    };
    cudaError_t e = cudaStreamCreate(&c->ln.stream);
    if (e != cudaSuccess) return fail(e);
    e = cudaMallocHost(reinterpret_cast<void**>(&c->host_step), sizeof(GlmStep));
    if (e != cudaSuccess) return fail(e);
    memset(c->host_step, 0, sizeof(GlmStep));
    e = cudaMallocHost(reinterpret_cast<void**>(&c->host_tree), sizeof(GlmTree));
    if (e != cudaSuccess) return fail(e);
    memset(c->host_tree, 0, sizeof(GlmTree));
    e = cudaMallocHost(reinterpret_cast<void**>(&c->host_head_best), GLM_MAX_TOK * sizeof(uint64_t));
    if (e != cudaSuccess) return fail(e);
    memset(c->host_head_best, 0, GLM_MAX_TOK * sizeof(uint64_t));
    if (max_batch > 1u) {
        e = cudaMallocHost(reinterpret_cast<void**>(&c->host_batch), sizeof(GlmBatch));
        if (e != cudaSuccess) return fail(e);
        memset(c->host_batch, 0, sizeof(GlmBatch));
    }
    *out_handle = reinterpret_cast<uint64_t>(c);
    return cudaSuccess;
}

void loopy_glm_destroy(uint64_t handle) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr) {
        return;
    }
    cudaStreamSynchronize(c->ln.stream);
    prof_dump();
    destroy_graphs(c->graphs);
    c->arena.release();
    if (c->host_batch != nullptr) cudaFreeHost(c->host_batch);
    if (c->host_head_best != nullptr) cudaFreeHost(c->host_head_best);
    if (c->host_tree != nullptr) cudaFreeHost(c->host_tree);
    if (c->host_step != nullptr) cudaFreeHost(c->host_step);
    cudaStreamDestroy(c->ln.stream);
    delete c;
}

int32_t loopy_glm_set_embd(uint64_t handle, const uint8_t* rows, uint64_t n_bytes) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || rows == nullptr || c->embd != nullptr) {
        return cudaErrorInvalidValue;
    }
    const uint64_t row_bytes = (c->d.d / 256u) * 8u + c->d.d / 2u;
    if (n_bytes != row_bytes * c->d.vocab) {
        return cudaErrorInvalidValue;
    }
    c->embd_row_bytes = row_bytes;
    return c->arena.upload(&c->embd, rows, n_bytes);
}

int32_t loopy_glm_set_matrix(
    uint64_t handle, uint32_t layer, uint32_t slot, const uint8_t* tiles, uint64_t n_bytes,
    uint32_t n_rows, uint32_t n_cols
) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || slot > GLM_MAT_HEAD || (slot != GLM_MAT_HEAD && layer >= c->d.n_layers)) {
        return cudaErrorInvalidValue;
    }
    const GlmDesc& d = c->d;
    // Hybrid bit-exact Split-K: {4, 4, 1, 6, 1} default (WikiText-2 PPL = 9.00165, 100% bit-exact to W3).
    // Passes n <= LOOPY_GLIMMER_INTRA_MAX_N (default 16) fold K splits inside the CTA (y_seg = 1);
    // passes n > 16 use matching external split-K so every pass size n=1..512+ is 0-ULP bit-exact.
    const uint32_t intra_def = !d.act16 ? env_u32("LOOPY_GLIMMER_INTRA_SPLIT", 4u) : 0u;
    const uint32_t intra_down = !d.act16 ? env_u32("LOOPY_GLIMMER_INTRA_SPLIT_DOWN", intra_def > 1u ? 6u : 0u) : 0u;
    const auto clamp_ik = [](uint32_t v) -> uint32_t {
        return (v == 2u || v == 4u || v == 6u || v == 8u) ? v : 1u;
    };
    const uint32_t slot_ik[5] = {
        clamp_ik(intra_def),
        clamp_ik(intra_def),
        1u,
        clamp_ik(intra_down),
        1u,
    };
    static const uint32_t kDefaultSplit[5] = {4, 4, 1, 6, 1};
    static const char* const kEnv[5] = {
        "LOOPY_GLIMMER_SPLIT_QKVG", "LOOPY_GLIMMER_SPLIT_O", "LOOPY_GLIMMER_SPLIT_GU",
        "LOOPY_GLIMMER_SPLIT_DOWN", "LOOPY_GLIMMER_SPLIT_HEAD",
    };
    const uint32_t def_split = slot_ik[slot] > 1u ? slot_ik[slot] : kDefaultSplit[slot];
    const uint32_t split = env_u32(kEnv[slot], d.split[slot] != 0u ? d.split[slot] : def_split);
    const auto set_intra = [&](Mat& m) {
        m.intra_k = (slot_ik[slot] > 1u && clamp_ik(m.split) > 1u) ? m.split : 1u;
    };
    switch (slot) {
        case GLM_MAT_QKVG: {
            const cudaError_t err = set_mat(c->arena, c->layers[layer].qkvg, tiles, n_bytes, n_rows, n_cols, c->qkvg_rows(), d.d, split, !d.act16);
            if (err == cudaSuccess) set_intra(c->layers[layer].qkvg);
            return err;
        }
        case GLM_MAT_O: {
            const cudaError_t err = set_mat(c->arena, c->layers[layer].o, tiles, n_bytes, n_rows, n_cols, d.d, c->q_dim(), split, !d.act16);
            if (err == cudaSuccess) set_intra(c->layers[layer].o);
            return err;
        }
        case GLM_MAT_GU:
            return set_mat(c->arena, c->layers[layer].gu, tiles, n_bytes, n_rows, n_cols, 2u * d.ff, d.d, split, !d.act16);
        case GLM_MAT_DOWN: {
            const cudaError_t err = set_mat(c->arena, c->layers[layer].down, tiles, n_bytes, n_rows, n_cols, d.d, d.ff, split, !d.act16);
            if (err == cudaSuccess) set_intra(c->layers[layer].down);
            return err;
        }
        default:
            return set_mat(c->arena, c->head, tiles, n_bytes, n_rows, n_cols, d.vocab, d.d, split, false);
    }
}

int32_t loopy_glm_set_vector(uint64_t handle, uint32_t layer, uint32_t slot, const float* values, uint32_t n) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || values == nullptr || slot > GLM_VEC_OUT_NORM
        || (slot != GLM_VEC_OUT_NORM && layer >= c->d.n_layers)) {
        return cudaErrorInvalidValue;
    }
    float** dst = nullptr;
    uint32_t want = c->d.d;
    switch (slot) {
        case GLM_VEC_ATTN_NORM: dst = &c->layers[layer].attn_norm; break;
        case GLM_VEC_POST_ATTN: dst = &c->layers[layer].post_attn; break;
        case GLM_VEC_FFN_NORM: dst = &c->layers[layer].ffn_norm; break;
        case GLM_VEC_POST_FFN: dst = &c->layers[layer].post_ffn; break;
        case GLM_VEC_Q_NORM: dst = &c->layers[layer].q_norm; want = c->d.head_dim; break;
        case GLM_VEC_K_NORM: dst = &c->layers[layer].k_norm; want = c->d.head_dim; break;
        default: dst = &c->out_norm; break;
    }
    if (n != want || *dst != nullptr) {
        return cudaErrorInvalidValue;
    }
    return c->arena.upload(dst, values, n);
}

int32_t loopy_glm_finalize(uint64_t handle) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || c->finalized) {
        return cudaErrorInvalidValue;
    }
    const GlmDesc& d = c->d;
    if (c->embd == nullptr || c->head.tiles == nullptr || c->out_norm == nullptr) {
        return cudaErrorInvalidValue;
    }
    for (const Layer& l : c->layers) {
        if (l.qkvg.tiles == nullptr || l.o.tiles == nullptr || l.gu.tiles == nullptr || l.down.tiles == nullptr
            || l.attn_norm == nullptr || l.post_attn == nullptr || l.ffn_norm == nullptr || l.post_ffn == nullptr
            || l.q_norm == nullptr || l.k_norm == nullptr) {
            return cudaErrorInvalidValue;
        }
    }
    const uint64_t mt = d.max_tok;
    const uint32_t q_dim = c->q_dim();
    const uint32_t kv_dim = c->kv_dim();
    Arena& ar = c->arena;

    // Interleaved RoPE: pair i rotates by pos * theta^(-2 i / head_dim).
    std::vector<float> freq(d.head_dim / 2u);
    for (uint32_t i = 0; i < d.head_dim / 2u; ++i) {
        freq[i] = powf(d.rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(d.head_dim));
    }
    GLM_TRY(ar.upload(&c->freq, freq.data(), freq.size()));

    uint32_t kmax = d.d;
    if (q_dim > kmax) kmax = q_dim;
    if (d.ff > kmax) kmax = d.ff;
    if (env_u32("LOOPY_GLIMMER_PF_FP4", 0) && !d.act16) {
        cudaFuncAttributes attr = {};
        GLM_TRY(cudaFuncGetAttributes(&attr, glm_fp4::product));
        if (attr.binaryVersion != 120 || attr.ptxVersion != 120 || c->ln.pdl) return cudaErrorNotSupported;
        GLM_TRY(ar.alloc(&c->ln.fp_weights, std::max({uint64_t(d.vocab) * d.d, uint64_t(c->qkvg_rows()) * d.d,
                                                      uint64_t(d.ff) * 2 * d.d, uint64_t(d.d) * q_dim}) /
                                                64));
        GLM_TRY(ar.alloc(&c->ln.fp_acts, mt * kmax / 64));
    }
    c->ln.scratch = c->ln.maxima = nullptr;
    if (env_u32("LOOPY_GLIMMER_VEC_SPLIT", 0u)) {
        GLM_TRY(ar.alloc(&c->ln.scratch, 16ull * kmax));
        GLM_TRY(ar.alloc(&c->ln.maxima, 16ull * ((kmax + 2047) / 2048)));
    }
    c->act.code_stride = kmax;
    c->act.gsum_stride = kmax / 256u;
    GLM_TRY(ar.alloc(&c->act.codes, mt * kmax));
    if (d.act16 != 0u) {
        GLM_TRY(ar.alloc(&c->act.codes_hi, mt * kmax));
    }
    GLM_TRY(ar.alloc(&c->act.scale, mt));
    GLM_TRY(ar.alloc(&c->act.gsum, mt * (kmax / 256u)));
    GLM_TRY(ar.alloc(&c->act.amax_u32, mt));
    GLM_TRY(ar.alloc(&c->x, mt * d.d));
    GLM_TRY(ar.alloc(&c->f, mt * d.d));
    GLM_TRY(ar.alloc(&c->hidden, mt * d.d));
    GLM_TRY(ar.alloc(&c->attn_out, mt * q_dim));
    GLM_TRY(ar.alloc(&c->attn_part, mt * d.n_kv_heads * target_attn_max_slices(d.act16 != 0u) * attn_part_stride(d.head_dim)));
    uint32_t s_qkvg = 1, s_o = 1, s_gu = 1, s_dn = 1;
    for (const Layer& l : c->layers) {
        if (l.qkvg.split > s_qkvg) s_qkvg = l.qkvg.split;
        if (l.o.split > s_o) s_o = l.o.split;
        if (l.gu.split > s_gu) s_gu = l.gu.split;
        if (l.down.split > s_dn) s_dn = l.down.split;
    }
    const uint32_t ts = env_u32("LOOPY_GLIMMER_TILED_SPLIT", 1u);
    const auto split_cap = [&](uint32_t s) -> uint64_t {
        const uint32_t st = (ts > 1u && s > 1u) ? (s * ts > GLM_MAX_SPLIT ? GLM_MAX_SPLIT : s * ts) : s;
        const uint64_t a = static_cast<uint64_t>(s) * mt;
        const uint64_t b = static_cast<uint64_t>(st) * (mt < 64u ? mt : 64u);
        return a > b ? a : b;
    };
    GLM_TRY(ar.alloc(&c->y_qkvg, split_cap(s_qkvg) * c->qkvg_rows()));
    GLM_TRY(ar.alloc(&c->y_o, split_cap(s_o) * d.d));
    GLM_TRY(ar.alloc(&c->y_gu, s_gu * mt * 2u * d.ff));
    GLM_TRY(ar.alloc(&c->y_dn, split_cap(s_dn) * d.d));
    GLM_TRY(ar.alloc(&c->y_head, static_cast<uint64_t>(c->head.split) * mt * d.vocab));
    GLM_TRY(ar.alloc(&c->head_best, mt));
    if (!d.act16 && c->head.split == 1u && !c->head.f16_scales && env_u32("LOOPY_GLIMMER_TARGET_HEAD_2STAGE", 1u) != 0u) {
        uint32_t m = env_u32("LOOPY_GLIMMER_TARGET_HEAD_M", 1024u);
        if (m < 64u) m = 64u;
        if (m > 4096u) m = 4096u;
        c->head_m = m;
        const uint32_t ng = c->head.n_groups;
        const uint32_t n_rt = c->head.n_rt;
        const uint32_t max_h = mt < GLM_MAX_TREE ? static_cast<uint32_t>(mt) : GLM_MAX_TREE;
        GLM_TRY(ar.alloc(&c->head_1b, static_cast<uint64_t>(n_rt) * ng * 32u));
        GLM_TRY(ar.alloc(&c->head_row_q, static_cast<uint64_t>(d.vocab) * ng * 128u));
        GLM_TRY(ar.alloc(&c->head_row_sc, static_cast<uint64_t>(d.vocab) * ng));
        GLM_TRY(ar.alloc(&c->head_coarse, static_cast<uint64_t>(max_h) * d.vocab));
        GLM_TRY(ar.alloc(&c->head_cands, static_cast<uint64_t>(max_h) * m));
        glm_build_head_2stage_kernel<<<dim3(n_rt, ng), dim3(32), 0, c->ln.stream>>>(
            c->head.tiles, c->head_1b, c->head_row_q, c->head_row_sc, d.vocab, ng);
        GLM_TRY(cudaGetLastError());
        GLM_TRY(cudaStreamSynchronize(c->ln.stream));
    }
    GLM_TRY(ar.alloc(&c->taps, mt * (d.n_taps == 0 ? 1u : d.n_taps) * d.d));
    GLM_TRY(ar.alloc(&c->step, 1));
    GLM_TRY(cudaMemset(c->step, 0, sizeof(GlmStep)));
    GLM_TRY(ar.alloc(&c->tree, 1));
    if (c->max_batch > 1u) {
        GLM_TRY(ar.alloc(&c->batch, 1));
    }
    for (Layer& l : c->layers) {
        GLM_TRY(ar.alloc(&l.node_k, static_cast<uint64_t>(GLM_MAX_TREE) * kv_dim));
        GLM_TRY(ar.alloc(&l.node_v, static_cast<uint64_t>(GLM_MAX_TREE) * kv_dim));
    }
    const uint64_t cap16 = (static_cast<uint64_t>(d.kv_cap) + 15u) / 16u * 16u;
    const uint64_t slot_elems = cap16 * kv_dim;
    c->kv_slot_stride = (c->max_batch > 1u) ? slot_elems : 0u;
    for (Layer& l : c->layers) {
        // Whole tiles of 16 keys, zeroed: the attention reads a tile's unused keys and
        // multiplies them by zero.
        const uint64_t total_elems = static_cast<uint64_t>(c->max_batch) * slot_elems;
        GLM_TRY(ar.alloc(&l.kv_k, total_elems));
        GLM_TRY(ar.alloc(&l.kv_v, total_elems));
        GLM_TRY(cudaMemset(l.kv_k, 0, total_elems * sizeof(__half)));
        GLM_TRY(cudaMemset(l.kv_v, 0, total_elems * sizeof(__half)));
    }
    GLM_TRY(allow_smem(reinterpret_cast<const void*>(glm_vec_kernel), (kVWarps + kmax) * sizeof(float)));
    GLM_TRY(allow_smem(reinterpret_cast<const void*>(glm_gemm_tiled_kernel<16, false, false, 16, false, false>), 2u * GLM_TILED_SLAB(16u)));
    GLM_TRY(allow_smem(reinterpret_cast<const void*>(glm_gemm_tiled_kernel<16, false, false, 16, false, true>), 2u * GLM_TILED_SLAB(16u)));
    GLM_TRY(allow_smem(reinterpret_cast<const void*>(glm_gemm_tiled_kernel<16, false, false, 16, true, false>), 2u * GLM_TILED_SLAB(16u)));
    GLM_TRY(allow_smem(reinterpret_cast<const void*>(glm_gemm_tiled_kernel<16, false, false, 16, true, true>), 2u * GLM_TILED_SLAB(16u)));
    GLM_TRY(allow_smem(reinterpret_cast<const void*>(glm_gemm_tiled_kernel<16, false, false, 8, false, false>), 2u * GLM_TILED_SLAB(16u)));
    GLM_TRY(allow_smem(reinterpret_cast<const void*>(glm_gemm_tiled_kernel<16, false, false, 8, false, true>), 2u * GLM_TILED_SLAB(16u)));
    GLM_TRY(allow_smem(reinterpret_cast<const void*>(glm_gemm_tiled_kernel<16, false, false, 8, true, false>), 2u * GLM_TILED_SLAB(16u)));
    GLM_TRY(allow_smem(reinterpret_cast<const void*>(glm_gemm_tiled_kernel<16, false, false, 8, true, true>), 2u * GLM_TILED_SLAB(16u)));
    const uint32_t max_smem = max_smem_optin();
    const auto allow_pipe = [&](const void* k, uint32_t bytes) -> cudaError_t {
        return bytes <= max_smem ? allow_smem(k, bytes) : cudaSuccess;
    };
    const auto reg_pipe_pair = [&](auto noct_c, auto gu_c, auto w_c, auto st_c) -> cudaError_t {
        constexpr int NC = decltype(noct_c)::value;
        constexpr bool G = decltype(gu_c)::value;
        constexpr int W = decltype(w_c)::value;
        constexpr int ST = decltype(st_c)::value;
        constexpr uint32_t bytes = static_cast<uint32_t>(ST) * GLM_TILED_PIPE_SLAB(NC, W);
        GLM_TRY(allow_pipe(reinterpret_cast<const void*>(glm_gemm_tiled_kernel<NC, true, G, W, false, false, ST>), bytes));
        GLM_TRY(allow_pipe(reinterpret_cast<const void*>(glm_gemm_tiled_kernel<NC, true, G, W, true, false, ST>), bytes));
        return cudaSuccess;
    };
    GLM_TRY(reg_pipe_pair(std::integral_constant<int, 4>{}, std::false_type{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{}));
    GLM_TRY(reg_pipe_pair(std::integral_constant<int, 4>{}, std::true_type{},  std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{}));
    GLM_TRY(reg_pipe_pair(std::integral_constant<int, 4>{}, std::false_type{}, std::integral_constant<int, 8>{},  std::integral_constant<int, 2>{}));
    GLM_TRY(reg_pipe_pair(std::integral_constant<int, 4>{}, std::true_type{},  std::integral_constant<int, 8>{},  std::integral_constant<int, 2>{}));
    GLM_TRY(reg_pipe_pair(std::integral_constant<int, 4>{}, std::false_type{}, std::integral_constant<int, 8>{},  std::integral_constant<int, 3>{}));
    GLM_TRY(reg_pipe_pair(std::integral_constant<int, 4>{}, std::true_type{},  std::integral_constant<int, 8>{},  std::integral_constant<int, 3>{}));
    GLM_TRY(reg_pipe_pair(std::integral_constant<int, 8>{}, std::false_type{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{}));
    GLM_TRY(reg_pipe_pair(std::integral_constant<int, 8>{}, std::true_type{},  std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{}));
    GLM_TRY(reg_pipe_pair(std::integral_constant<int, 8>{}, std::false_type{}, std::integral_constant<int, 8>{},  std::integral_constant<int, 2>{}));
    GLM_TRY(reg_pipe_pair(std::integral_constant<int, 8>{}, std::true_type{},  std::integral_constant<int, 8>{},  std::integral_constant<int, 2>{}));
    GLM_TRY(reg_pipe_pair(std::integral_constant<int, 8>{}, std::false_type{}, std::integral_constant<int, 8>{},  std::integral_constant<int, 3>{}));
    GLM_TRY(reg_pipe_pair(std::integral_constant<int, 8>{}, std::true_type{},  std::integral_constant<int, 8>{},  std::integral_constant<int, 3>{}));
    // Opt-in dynamic SMEM (>48 KB) for Wave 5.4 WARPS=16 piped GEMM
    // (NOCT=2: 73856 B, NOCT=4: 82176 B, NOCT=6: 90496 B, NOCT=8: 98816 B <= 101376 B on RTX 5090).
    const auto reg_v5_w16 = [&](auto noct_c, auto gu_c, auto coal_c) -> cudaError_t {
        constexpr int NC = decltype(noct_c)::value;
        constexpr bool G = decltype(gu_c)::value;
        constexpr bool CE = decltype(coal_c)::value;
        constexpr uint32_t bytes = 2u * GLM_TILED_PIPE_SLAB(NC, 16u);
        GLM_TRY(allow_pipe(reinterpret_cast<const void*>(glm_gemm_v5_w16_kernel<NC, G, false, false, CE>), bytes));
        GLM_TRY(allow_pipe(reinterpret_cast<const void*>(glm_gemm_v5_w16_kernel<NC, G, true, false, CE>), bytes));
        return cudaSuccess;
    };
    GLM_TRY(reg_v5_w16(std::integral_constant<int, 2>{}, std::false_type{}, std::false_type{}));
    GLM_TRY(reg_v5_w16(std::integral_constant<int, 2>{}, std::true_type{},  std::true_type{}));
    GLM_TRY(reg_v5_w16(std::integral_constant<int, 2>{}, std::true_type{},  std::false_type{}));
    GLM_TRY(reg_v5_w16(std::integral_constant<int, 4>{}, std::false_type{}, std::false_type{}));
    GLM_TRY(reg_v5_w16(std::integral_constant<int, 4>{}, std::true_type{},  std::true_type{}));
    GLM_TRY(reg_v5_w16(std::integral_constant<int, 4>{}, std::true_type{},  std::false_type{}));
    GLM_TRY(reg_v5_w16(std::integral_constant<int, 6>{}, std::false_type{}, std::false_type{}));
    GLM_TRY(reg_v5_w16(std::integral_constant<int, 6>{}, std::true_type{},  std::true_type{}));
    GLM_TRY(reg_v5_w16(std::integral_constant<int, 6>{}, std::true_type{},  std::false_type{}));
    GLM_TRY(reg_v5_w16(std::integral_constant<int, 8>{}, std::false_type{}, std::false_type{}));
    GLM_TRY(reg_v5_w16(std::integral_constant<int, 8>{}, std::true_type{},  std::true_type{}));
    GLM_TRY(reg_v5_w16(std::integral_constant<int, 8>{}, std::true_type{},  std::false_type{}));
    std::vector<LayerKV> table;
    for (const Layer& l : c->layers) table.push_back({l.node_k, l.node_v, l.kv_k, l.kv_v});
    GLM_TRY(ar.upload(&c->kv_table, table.data(), table.size()));
    c->finalized = true;
    return cudaSuccess;
}

int32_t loopy_glm_seq_len(uint64_t handle, uint32_t* out) {
    return loopy_glm_seq_len_slot(handle, 0u, out);
}

int32_t loopy_glm_seq_len_slot(uint64_t handle, uint32_t slot, uint32_t* out) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || out == nullptr || slot >= c->max_batch) {
        return cudaErrorInvalidValue;
    }
    *out = c->slot_seq_len[slot];
    return cudaSuccess;
}

int32_t loopy_glm_truncate(uint64_t handle, uint32_t len) {
    return loopy_glm_truncate_slot(handle, 0u, len);
}

int32_t loopy_glm_truncate_slot(uint64_t handle, uint32_t slot, uint32_t len) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || slot >= c->max_batch) {
        return cudaErrorInvalidValue;
    }
    if (len < c->slot_seq_len[slot]) {
        c->slot_seq_len[slot] = len;
        if (slot == 0u) {
            c->seq_len = len;
            if (c->auto_inject_len > 0u) {
                c->auto_inject_len = (len > c->auto_inject_pos)
                    ? std::min(c->auto_inject_len, len - c->auto_inject_pos)
                    : 0u;
            }
        }
    }
    return cudaSuccess;
}

int32_t loopy_glm_forward(
    uint64_t handle, const uint32_t* tokens, uint32_t n, uint32_t head_mode, uint32_t* out_tok,
    float* out_val
) {
    return loopy_glm_forward_slot(handle, 0u, tokens, n, head_mode, out_tok, out_val);
}

int32_t loopy_glm_forward_slot(
    uint64_t handle, uint32_t slot, const uint32_t* tokens, uint32_t n, uint32_t head_mode,
    uint32_t* out_tok, float* out_val
) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || !c->finalized || slot >= c->max_batch || tokens == nullptr || n == 0 || n > c->d.max_tok
        || head_mode > GLM_HEAD_SCORE || static_cast<uint64_t>(c->slot_seq_len[slot]) + n > c->d.kv_cap) {
        return cudaErrorInvalidValue;
    }
    for (uint32_t i = 0; i < n; ++i) {
        if (tokens[i] >= c->d.vocab) {
            return cudaErrorInvalidValue;
        }
    }
    const cudaStream_t s = c->ln.stream;
    if (c->inject_done) GLM_TRY(cudaStreamWaitEvent(s, c->inject_done, 0));
    c->auto_inject_len = 0;
    c->host_step->pos0 = c->slot_seq_len[slot];
    c->host_step->n_tok = n;
    c->host_step->slot0 = slot;
    memcpy(c->host_step->tok, tokens, n * sizeof(uint32_t));
    const size_t step_h2d = offsetof(GlmStep, tok) + n * sizeof(uint32_t);
    GLM_TRY(cudaMemcpyAsync(c->step, c->host_step, step_h2d, cudaMemcpyHostToDevice, s));
    if (c->max_batch > 1u) {
        GLM_TRY(cudaMemcpyAsync(&c->step->slot0, &c->host_step->slot0, sizeof(uint32_t), cudaMemcpyHostToDevice, s));
    }
    const bool fused_head = use_fused_head(c, n, head_mode);
    const uint64_t key = static_cast<uint64_t>(n)
        | (static_cast<uint64_t>(head_mode) << 32)
        | (static_cast<uint64_t>(fused_head) << 42);
    GLM_TRY(run_pass(s, c->use_graph, c->graphs, key, [&] { return record_forward(c, n, head_mode); }));
    Dfl* af = c->attached_dfl;
    if (slot == 0u && af != nullptr && c->auto_inject_on && c->taps_done != nullptr && head_mode == GLM_HEAD_ALL
        && !prof().on && af->n_ctx == c->seq_len && static_cast<uint64_t>(af->n_ctx) + n + GLM_MAX_BLOCK <= af->d.ctx_cap) {
        af->inj_host_pos[0] = af->n_ctx;
        af->inj_host_pos[1] = n;
        GLM_TRY(cudaMemcpyAsync(af->inj_step, af->inj_host_pos, 2u * sizeof(uint32_t), cudaMemcpyHostToDevice, af->inj.stream));
        GLM_TRY(cudaStreamWaitEvent(af->inj.stream, c->taps_done, 0));
        GLM_TRY(run_pass(af->inj.stream, c->use_graph, af->graphs, static_cast<uint64_t>(n), [&] { return record_inject(af, n); }));
        GLM_TRY(cudaEventRecord(c->inject_done, af->inj.stream));
        c->auto_inject_pos = af->n_ctx;
        c->auto_inject_len = n;
    }
    const uint32_t hn = head_mode == GLM_HEAD_NONE ? 0u : (head_mode == GLM_HEAD_LAST ? 1u : n);
    if (hn != 0u) {
        if (fused_head) {
            GLM_TRY(cudaMemcpyAsync(c->host_head_best, c->head_best, hn * sizeof(uint64_t), cudaMemcpyDeviceToHost, s));
        } else {
            GLM_TRY(cudaMemcpyAsync(c->host_step->out_tok, c->step->out_tok, hn * sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
            GLM_TRY(cudaMemcpyAsync(c->host_step->out_val, c->step->out_val, hn * sizeof(float), cudaMemcpyDeviceToHost, s));
        }
    }
    GLM_TRY(cudaStreamSynchronize(s));
    if (hn != 0u && fused_head) {
        for (uint32_t i = 0; i < hn; ++i) {
            const uint64_t kv = c->host_head_best[i];
            const uint32_t tok = ~static_cast<uint32_t>(kv);
            float v = ordered_u32_to_f32(static_cast<uint32_t>(kv >> 32)) * c->d.logit_scale;
            if (c->d.softcap > 0.0f) {
                v = c->d.softcap * tanhf(v / c->d.softcap);
            }
            if (out_tok != nullptr) out_tok[i] = tok;
            if (out_val != nullptr) out_val[i] = v;
        }
    } else if (hn != 0u) {
        if (out_tok != nullptr) {
            memcpy(out_tok, c->host_step->out_tok, hn * sizeof(uint32_t));
        }
        if (out_val != nullptr) {
            memcpy(out_val, c->host_step->out_val, hn * sizeof(float));
        }
    }
    c->slot_seq_len[slot] += n;
    if (slot == 0u) c->seq_len = c->slot_seq_len[0];
    c->last_n = n;
    c->last_head = head_mode;
    c->logits_valid = (head_mode != GLM_HEAD_NONE && !fused_head);
    c->tree_pending = 0;
    return cudaSuccess;
}

int32_t loopy_glm_forward_batch(
    uint64_t handle, const uint32_t* slots, const uint32_t* tokens, uint32_t n, uint32_t* out_tok,
    float* out_val
) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || !c->finalized || slots == nullptr || tokens == nullptr || n == 0u
        || n > c->max_batch || n > GLM_MAX_BATCH || n > c->d.max_tok) {
        return cudaErrorInvalidValue;
    }
    if (n == 1u) {
        return loopy_glm_forward_slot(handle, slots[0], tokens, 1u, GLM_HEAD_ALL, out_tok, out_val);
    }
    uint64_t seen = 0ull;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t sl = slots[i];
        if (sl >= c->max_batch || tokens[i] >= c->d.vocab || (seen & (1ull << sl)) != 0ull
            || static_cast<uint64_t>(c->slot_seq_len[sl]) + 1u > c->d.kv_cap) {
            return cudaErrorInvalidValue;
        }
        seen |= (1ull << sl);
        c->host_batch->slot[i] = sl;
        c->host_batch->pos[i] = c->slot_seq_len[sl];
    }
    const cudaStream_t s = c->ln.stream;
    if (c->inject_done) GLM_TRY(cudaStreamWaitEvent(s, c->inject_done, 0));
    c->auto_inject_len = 0;
    c->host_step->pos0 = 0u;
    c->host_step->n_tok = n;
    c->host_step->slot0 = 0u;
    memcpy(c->host_step->tok, tokens, n * sizeof(uint32_t));
    const size_t step_h2d = offsetof(GlmStep, tok) + n * sizeof(uint32_t);
    GLM_TRY(cudaMemcpyAsync(c->step, c->host_step, step_h2d, cudaMemcpyHostToDevice, s));
    GLM_TRY(cudaMemcpyAsync(c->batch, c->host_batch, sizeof(GlmBatch), cudaMemcpyHostToDevice, s));
    const bool fused_head = use_fused_head(c, n, GLM_HEAD_ALL);
    const uint64_t key = static_cast<uint64_t>(n)
        | (static_cast<uint64_t>(GLM_HEAD_ALL) << 32)
        | (static_cast<uint64_t>(fused_head) << 42)
        | (1ull << 43);
    GLM_TRY(run_pass(s, c->use_graph, c->graphs, key, [&] { return record_forward(c, n, GLM_HEAD_ALL, false, true); }));
    if (fused_head) {
        GLM_TRY(cudaMemcpyAsync(c->host_head_best, c->head_best, n * sizeof(uint64_t), cudaMemcpyDeviceToHost, s));
    } else {
        GLM_TRY(cudaMemcpyAsync(c->host_step->out_tok, c->step->out_tok, n * sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
        GLM_TRY(cudaMemcpyAsync(c->host_step->out_val, c->step->out_val, n * sizeof(float), cudaMemcpyDeviceToHost, s));
    }
    GLM_TRY(cudaStreamSynchronize(s));
    if (fused_head) {
        for (uint32_t i = 0; i < n; ++i) {
            const uint64_t kv = c->host_head_best[i];
            const uint32_t tok = ~static_cast<uint32_t>(kv);
            float v = ordered_u32_to_f32(static_cast<uint32_t>(kv >> 32)) * c->d.logit_scale;
            if (c->d.softcap > 0.0f) {
                v = c->d.softcap * tanhf(v / c->d.softcap);
            }
            if (out_tok != nullptr) out_tok[i] = tok;
            if (out_val != nullptr) out_val[i] = v;
        }
    } else {
        if (out_tok != nullptr) memcpy(out_tok, c->host_step->out_tok, n * sizeof(uint32_t));
        if (out_val != nullptr) memcpy(out_val, c->host_step->out_val, n * sizeof(float));
    }
    for (uint32_t i = 0; i < n; ++i) {
        c->slot_seq_len[slots[i]] += 1u;
    }
    c->seq_len = c->slot_seq_len[0];
    c->last_n = n;
    c->last_head = GLM_HEAD_ALL;
    c->logits_valid = !fused_head;
    c->tree_pending = 0;
    return cudaSuccess;
}

int32_t loopy_glm_forward_tree(
    uint64_t handle, const uint32_t* tokens, const uint8_t* parent, uint32_t n, uint32_t* out_tok,
    float* out_val
) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || !c->finalized || tokens == nullptr || parent == nullptr || out_tok == nullptr
        || n == 0 || n > GLM_MAX_TREE || n > c->d.max_tok) {
        return cudaErrorInvalidValue;
    }
    GlmTree& tr = *c->host_tree;
    uint32_t max_depth = 0;
    tr.depth[0] = 0;
    tr.anc[0][0] = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (tokens[i] >= c->d.vocab) {
            return cudaErrorInvalidValue;
        }
        if (i == 0u) {
            continue;
        }
        const uint32_t p = parent[i];
        if (p >= i || tr.depth[p] + 1u >= kTreeDepth) {
            return cudaErrorInvalidValue;
        }
        tr.depth[i] = static_cast<uint8_t>(tr.depth[p] + 1u);
        memcpy(tr.anc[i], tr.anc[p], tr.depth[i]);
        tr.anc[i][tr.depth[i]] = static_cast<uint8_t>(i);
        c->tree_parent[i] = static_cast<uint8_t>(p);
        if (tr.depth[i] > max_depth) {
            max_depth = tr.depth[i];
        }
    }
    if (static_cast<uint64_t>(c->seq_len) + max_depth + 1u > c->d.kv_cap) {
        return cudaErrorInvalidValue;
    }
    const cudaStream_t s = c->ln.stream;
    if (c->inject_done) GLM_TRY(cudaStreamWaitEvent(s, c->inject_done, 0));
    c->auto_inject_len = 0;
    c->host_step->pos0 = c->seq_len;
    c->host_step->n_tok = n;
    c->host_step->slot0 = 0u;
    memcpy(c->host_step->tok, tokens, n * sizeof(uint32_t));
    const size_t step_h2d = offsetof(GlmStep, tok) + n * sizeof(uint32_t);
    const size_t tree_h2d = sizeof(tr.depth) + n * kTreeDepth;
    GLM_TRY(cudaMemcpyAsync(c->step, c->host_step, step_h2d, cudaMemcpyHostToDevice, s));
    GLM_TRY(cudaMemcpyAsync(c->tree->depth, tr.depth, tree_h2d, cudaMemcpyHostToDevice, s));
    const bool fused_head = use_fused_head(c, n, GLM_HEAD_ALL);
    const uint64_t key = static_cast<uint64_t>(n)
        | (static_cast<uint64_t>(GLM_HEAD_ALL) << 32)
        | (1ull << 40)
        | (static_cast<uint64_t>(fused_head) << 42);
    GLM_TRY(run_pass(s, c->use_graph, c->graphs, key, [&] { return record_forward(c, n, GLM_HEAD_ALL, true); }));
    if (fused_head) {
        GLM_TRY(cudaMemcpyAsync(c->host_head_best, c->head_best, n * sizeof(uint64_t), cudaMemcpyDeviceToHost, s));
    } else {
        GLM_TRY(cudaMemcpyAsync(c->host_step->out_tok, c->step->out_tok, n * sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
        GLM_TRY(cudaMemcpyAsync(c->host_step->out_val, c->step->out_val, n * sizeof(float), cudaMemcpyDeviceToHost, s));
    }
    GLM_TRY(cudaStreamSynchronize(s));
    if (fused_head) {
        for (uint32_t i = 0; i < n; ++i) {
            const uint64_t kv = c->host_head_best[i];
            out_tok[i] = ~static_cast<uint32_t>(kv);
            if (out_val != nullptr) {
                float v = ordered_u32_to_f32(static_cast<uint32_t>(kv >> 32)) * c->d.logit_scale;
                if (c->d.softcap > 0.0f) {
                    v = c->d.softcap * tanhf(v / c->d.softcap);
                }
                out_val[i] = v;
            }
        }
    } else {
        memcpy(out_tok, c->host_step->out_tok, n * sizeof(uint32_t));
        if (out_val != nullptr) {
            memcpy(out_val, c->host_step->out_val, n * sizeof(float));
        }
    }
    c->last_n = n;
    c->last_head = GLM_HEAD_ALL;
    c->logits_valid = !fused_head;
    c->tree_pending = n;
    return cudaSuccess;
}

int32_t loopy_glm_tree_commit(uint64_t handle, const uint32_t* keep, uint32_t n_keep) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || keep == nullptr || c->tree_pending == 0u || n_keep == 0u || n_keep > kTreeDepth
        || keep[0] != 0u) {
        return cudaErrorInvalidValue;
    }
    GlmTree& tr = *c->host_tree;
    for (uint32_t j = 1; j < n_keep; ++j) {
        if (keep[j] >= c->tree_pending || c->tree_parent[keep[j]] != keep[j - 1u]) {
            return cudaErrorInvalidValue;
        }
    }
    tr.n_keep = n_keep;
    memcpy(tr.keep, keep, n_keep * sizeof(uint32_t));
    const cudaStream_t s = c->ln.stream;
    GLM_TRY(cudaMemcpyAsync(c->tree, &tr, offsetof(GlmTree, depth), cudaMemcpyHostToDevice, s));
    GLM_TRY(run_pass(s, c->use_graph, c->graphs, 1ull << 41, [&] { return record_tree_commit(c); }));
    c->seq_len += n_keep;
    c->slot_seq_len[0] = c->seq_len;
    c->tree_pending = 0;
    c->auto_inject_len = 0;
    return cudaSuccess;
}

int32_t loopy_glm_read(uint64_t handle, uint32_t what, uint32_t tok, float* out, uint32_t n) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || !c->finalized || out == nullptr || tok >= c->last_n) {
        return cudaErrorInvalidValue;
    }
    const GlmDesc& d = c->d;
    GLM_TRY(cudaStreamSynchronize(c->ln.stream));
    switch (what) {
        case GLM_READ_LOGITS: {
            if (n != d.vocab || c->last_head == GLM_HEAD_NONE || c->head.split != 1u) {
                return cudaErrorInvalidValue;
            }
            uint32_t row = tok;
            if (c->last_head == GLM_HEAD_LAST) {
                if (tok + 1u != c->last_n) {
                    return cudaErrorInvalidValue;
                }
                row = 0;
            }
            if (!c->logits_valid) {
                const uint32_t act_tok = c->last_head == GLM_HEAD_LAST ? (c->last_n - 1u) : tok;
                GLM_TRY(c->ln.gemm(c->head, c->act, act_tok, 1u, c->y_head, d.vocab));
                GLM_TRY(cudaStreamSynchronize(c->ln.stream));
                return cudaMemcpy(out, c->y_head, n * sizeof(float), cudaMemcpyDeviceToHost);
            }
            return cudaMemcpy(out, c->y_head + static_cast<uint64_t>(row) * d.vocab, n * sizeof(float), cudaMemcpyDeviceToHost);
        }
        case GLM_READ_HIDDEN:
            if (n != d.d) {
                return cudaErrorInvalidValue;
            }
            return cudaMemcpy(out, c->hidden + static_cast<uint64_t>(tok) * d.d, n * sizeof(float), cudaMemcpyDeviceToHost);
        case GLM_READ_TAPS:
            if (n != d.n_taps * d.d || d.n_taps == 0) {
                return cudaErrorInvalidValue;
            }
            return cudaMemcpy(out, c->taps + static_cast<uint64_t>(tok) * n, n * sizeof(float), cudaMemcpyDeviceToHost);
        default:
            return cudaErrorInvalidValue;
    }
}

int32_t loopy_glm_device_bytes(uint64_t handle, uint64_t* out) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || out == nullptr) {
        return cudaErrorInvalidValue;
    }
    *out = c->arena.bytes;
    return cudaSuccess;
}

// ---------------------------------------------------------------------------------------------
// C ABI: drafter
// ---------------------------------------------------------------------------------------------

int32_t loopy_glm_dfl_create(uint64_t target, const GlmDflDesc* desc, uint64_t* out_handle) {
    Ctx* tg = as_ctx(target);
    if (tg == nullptr || desc == nullptr || out_handle == nullptr || !tg->finalized) {
        return cudaErrorInvalidValue;
    }
    const GlmDflDesc& d = *desc;
    const uint32_t q_dim = d.n_heads * d.head_dim;
    const uint32_t kv_dim = d.n_kv_heads * d.head_dim;
    if (d.n_layers == 0 || d.d != tg->d.d || d.n_taps != tg->d.n_taps || d.n_taps == 0
        || d.ff % 256u != 0u || q_dim % 256u != 0u || d.head_dim % 64u != 0u || d.head_dim > 128u
        || d.n_kv_heads == 0 || d.n_heads % d.n_kv_heads != 0u || kv_dim % 16u != 0u
        || d.n_heads / d.n_kv_heads > 16u || d.block_size < 2u || d.block_size > GLM_MAX_BLOCK || d.conv_kernel == 0
        || d.conv_group == 0 || d.d % d.conv_group != 0u || d.rank == 0 || d.top_k == 0
        || d.top_k > GLM_MAX_TOPK || d.top_k > tg->d.vocab || d.mask_token >= tg->d.vocab
        || d.ctx_cap <= GLM_MAX_BLOCK || tg->head.split != 1u) {
        return cudaErrorInvalidValue;
    }
    Dfl* f = new (std::nothrow) Dfl();
    if (f == nullptr) {
        return cudaErrorMemoryAllocation;
    }
    f->d = d;
    f->target = tg;
    f->layers.resize(d.n_layers);
    f->ln = tg->ln;
    f->ln.fp_weights = f->ln.fp_acts = nullptr;
    f->ln.act16 = d.act16 != 0u;
    f->ln.is_dfl = true;
    f->max_tok = tg->d.max_tok < GLM_MAX_BLOCK ? GLM_MAX_BLOCK : tg->d.max_tok;
    *out_handle = reinterpret_cast<uint64_t>(f);
    return cudaSuccess;
}

void loopy_glm_dfl_destroy(uint64_t handle) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr) {
        return;
    }
    cudaStreamSynchronize(f->ln.stream);
    if (f->inj.stream && f->inj.stream != f->ln.stream) {
        cudaStreamSynchronize(f->inj.stream);
        cudaStreamDestroy(f->inj.stream);
        if (f->ready) cudaEventDestroy(f->ready);
        if (f->inject_l0_done) cudaEventDestroy(f->inject_l0_done);
        if (f->inject_kv_done) cudaEventDestroy(f->inject_kv_done);
        if (f->sel_fork_ev) cudaEventDestroy(f->sel_fork_ev);
        if (f->sel_join_ev) cudaEventDestroy(f->sel_join_ev);
        if (f->target->taps_done) cudaEventDestroy(f->target->taps_done);
        if (f->target->inject_done) cudaEventDestroy(f->target->inject_done);
        f->target->taps_done = nullptr;
        f->target->inject_done = nullptr;
        f->target->attached_dfl = nullptr;
        f->target->auto_inject_on = false;
        f->target->auto_inject_len = 0;
    }
    destroy_graphs(f->graphs);
    if (f->host != nullptr) {
        cudaFreeHost(f->host);
        f->host = nullptr;
    }
    f->arena.release();
    delete f;
}

int32_t loopy_glm_dfl_set_matrix(
    uint64_t handle, uint32_t layer, uint32_t slot, const uint8_t* tiles, uint64_t n_bytes,
    uint32_t n_rows, uint32_t n_cols
) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr || slot > GLM_DFL_MAT_DOWN || (slot >= GLM_DFL_MAT_QKV && layer >= f->d.n_layers)) {
        return cudaErrorInvalidValue;
    }
    const GlmDflDesc& d = f->d;
    static const uint32_t kDefaultSplit[6] = {2, 2, 2, 2, 1, 3};
    static const char* const kDflEnv[6] = {
        "LOOPY_GLIMMER_DFL_SPLIT_FC", "LOOPY_GLIMMER_DFL_SPLIT_KV", "LOOPY_GLIMMER_DFL_SPLIT_QKV",
        "LOOPY_GLIMMER_DFL_SPLIT_O", "LOOPY_GLIMMER_DFL_SPLIT_GU", "LOOPY_GLIMMER_DFL_SPLIT_DOWN",
    };
    const uint32_t split = env_u32(kDflEnv[slot], d.split[slot] != 0u ? d.split[slot] : kDefaultSplit[slot]);
    const uint32_t q_dim = f->q_dim();
    const uint32_t kv_dim = f->kv_dim();
    switch (slot) {
        case GLM_DFL_MAT_FC:
            return set_mat(f->arena, f->fc, tiles, n_bytes, n_rows, n_cols, d.d, d.n_taps * d.d, split, !d.act16);
        case GLM_DFL_MAT_KV_ALL:
            return set_mat(f->arena, f->kv_all, tiles, n_bytes, n_rows, n_cols, d.n_layers * 2u * kv_dim, d.d, split, !d.act16);
        case GLM_DFL_MAT_QKV:
            return set_mat(f->arena, f->layers[layer].qkv, tiles, n_bytes, n_rows, n_cols, q_dim + 2u * kv_dim, d.d, split, !d.act16);
        case GLM_DFL_MAT_O:
            return set_mat(f->arena, f->layers[layer].o, tiles, n_bytes, n_rows, n_cols, d.d, q_dim, split, !d.act16);
        case GLM_DFL_MAT_GU:
            return set_mat(f->arena, f->layers[layer].gu, tiles, n_bytes, n_rows, n_cols, 2u * d.ff, d.d, split, !d.act16);
        default:
            return set_mat(f->arena, f->layers[layer].down, tiles, n_bytes, n_rows, n_cols, d.d, d.ff, split, !d.act16);
    }
}

int32_t loopy_glm_dfl_set_f32(uint64_t handle, uint32_t layer, uint32_t slot, const float* values, uint64_t n) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr || values == nullptr || slot > GLM_DFL_F32_OUT_NORM
        || (slot < GLM_DFL_F32_ENC_NORM && layer >= f->d.n_layers)) {
        return cudaErrorInvalidValue;
    }
    const GlmDflDesc& d = f->d;
    float** dst = nullptr;
    uint64_t want = d.d;
    switch (slot) {
        case GLM_DFL_F32_ATTN_NORM: dst = &f->layers[layer].attn_norm; break;
        case GLM_DFL_F32_FFN_NORM: dst = &f->layers[layer].ffn_norm; break;
        case GLM_DFL_F32_Q_NORM: dst = &f->layers[layer].q_norm; want = d.head_dim; break;
        case GLM_DFL_F32_K_NORM: dst = &f->layers[layer].k_norm; want = d.head_dim; break;
        case GLM_DFL_F32_ATTN_CONV_BASE: dst = &f->layers[layer].attn_conv_base; want = 2ull * d.conv_kernel * d.d; break;
        case GLM_DFL_F32_FFN_CONV_BASE: dst = &f->layers[layer].ffn_conv_base; want = 2ull * d.conv_kernel * d.d; break;
        case GLM_DFL_F32_ENC_NORM: dst = &f->enc_norm; break;
        default: dst = &f->out_norm; break;
    }
    if (n != want || *dst != nullptr) {
        return cudaErrorInvalidValue;
    }
    return f->arena.upload(dst, values, n);
}

int32_t loopy_glm_dfl_set_bf16(uint64_t handle, uint32_t layer, uint32_t slot, const uint16_t* values, uint64_t n) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr || values == nullptr || slot > GLM_DFL_BF16_FFN_CONV_PROJ
        || (slot >= GLM_DFL_BF16_ATTN_CONV_PROJ && layer >= f->d.n_layers)) {
        return cudaErrorInvalidValue;
    }
    const GlmDflDesc& d = f->d;
    uint16_t** dst = nullptr;
    uint64_t want = static_cast<uint64_t>(f->target->d.vocab) * d.rank;
    switch (slot) {
        case GLM_DFL_BF16_SEL_PREV: dst = &f->sel_prev; break;
        case GLM_DFL_BF16_SEL_NEXT: dst = &f->sel_next; break;
        case GLM_DFL_BF16_SEL_HIDDEN: dst = &f->sel_hidden; want = static_cast<uint64_t>(d.rank) * d.d; break;
        case GLM_DFL_BF16_ATTN_CONV_PROJ: dst = &f->layers[layer].attn_conv_proj; want = static_cast<uint64_t>(f->proj()) * d.d; break;
        default: dst = &f->layers[layer].ffn_conv_proj; want = static_cast<uint64_t>(f->proj()) * d.d; break;
    }
    if (n != want || *dst != nullptr) {
        return cudaErrorInvalidValue;
    }
    return f->arena.upload(dst, values, n);
}

int32_t loopy_glm_dfl_finalize(uint64_t handle) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr || f->finalized) {
        return cudaErrorInvalidValue;
    }
    const GlmDflDesc& d = f->d;
    if (f->fc.tiles == nullptr || f->kv_all.tiles == nullptr || f->enc_norm == nullptr || f->out_norm == nullptr
        || f->sel_hidden == nullptr || f->sel_prev == nullptr || f->sel_next == nullptr) {
        return cudaErrorInvalidValue;
    }
    for (const DflLayer& l : f->layers) {
        if (l.qkv.tiles == nullptr || l.o.tiles == nullptr || l.gu.tiles == nullptr || l.down.tiles == nullptr
            || l.attn_norm == nullptr || l.ffn_norm == nullptr || l.q_norm == nullptr || l.k_norm == nullptr
            || l.attn_conv_base == nullptr || l.ffn_conv_base == nullptr || l.attn_conv_proj == nullptr
            || l.ffn_conv_proj == nullptr) {
            return cudaErrorInvalidValue;
        }
    }
    const uint64_t mt = f->max_tok;
    const uint64_t nb = GLM_MAX_BLOCK;
    const uint32_t q_dim = f->q_dim();
    const uint32_t kv_dim = f->kv_dim();
    const uint32_t vocab = f->target->d.vocab;
    Arena& ar = f->arena;

    // Rotate-half RoPE: pair i rotates by pos / theta^(2 i / head_dim).
    std::vector<float> freq(d.head_dim / 2u);
    for (uint32_t i = 0; i < d.head_dim / 2u; ++i) {
        freq[i] = 1.0f / powf(d.rope_theta, 2.0f * static_cast<float>(i) / static_cast<float>(d.head_dim));
    }
    GLM_TRY(ar.upload(&f->freq, freq.data(), freq.size()));

    uint32_t kmax = d.n_taps * d.d;
    if (q_dim > kmax) kmax = q_dim;
    if (d.ff > kmax) kmax = d.ff;
    f->ln.scratch = f->ln.maxima = nullptr;
    f->act.code_stride = kmax;
    f->act.gsum_stride = kmax / 256u;
    GLM_TRY(ar.alloc(&f->act.codes, mt * kmax));
    if (d.act16 != 0u) {
        GLM_TRY(ar.alloc(&f->act.codes_hi, mt * kmax));
    }
    GLM_TRY(ar.alloc(&f->act.scale, mt));
    GLM_TRY(ar.alloc(&f->act.gsum, mt * (kmax / 256u)));
    GLM_TRY(ar.alloc(&f->act.amax_u32, mt));
    // LOOPY_GLIMMER_VEC_SMEM lowers the limit so tests reach the global-memory path.
    if (const char* e = getenv("LOOPY_GLIMMER_VEC_SMEM")) {
        const long v = atol(e);
        if (v >= 256 && v < static_cast<long>(kVecSmemMax)) {
            f->smem_max = static_cast<uint32_t>(v);
        }
    }
    if (kmax > f->smem_max) {
        if (kmax > kVecSmemMax && (d.ff > kVecSmemMax || q_dim > kVecSmemMax || d.d > kVecSmemMax)) {
            return cudaErrorInvalidValue;
        }
        GLM_TRY(ar.alloc(&f->wide, mt * kmax));
    }
    GLM_TRY(ar.alloc(&f->x, nb * d.d));
    GLM_TRY(ar.alloc(&f->f, nb * d.d));
    GLM_TRY(ar.alloc(&f->hbuf_a, nb * d.d));
    GLM_TRY(ar.alloc(&f->hbuf_b, nb * d.d));
    GLM_TRY(ar.alloc(&f->h_bf16, nb * d.d));
    GLM_TRY(ar.alloc(&f->h_fp8, nb * f->act.code_stride));
    GLM_TRY(ar.alloc(&f->h_fp8_sc, nb));
    GLM_TRY(ar.alloc(&f->conv_tmp, nb * d.d));
    GLM_TRY(ar.alloc(&f->conv_part, nb * 8u));
    GLM_TRY(ar.alloc(&f->hidden, nb * d.d));
    GLM_TRY(ar.alloc(&f->dyn_a, static_cast<uint64_t>(kGemvMaxSplit) * nb * f->proj()));
    GLM_TRY(ar.alloc(&f->dyn_f, static_cast<uint64_t>(kGemvMaxSplit) * nb * f->proj()));
    GLM_TRY(ar.alloc(&f->attn_out, nb * q_dim));
    {
        const uint64_t n_tg = (nb + attn_tpc(d.n_heads, d.n_kv_heads) - 1u) / attn_tpc(d.n_heads, d.n_kv_heads);
        const uint64_t n_sl = std::max(4u, attn_slices());
        GLM_TRY(ar.alloc(&f->attn_part, n_tg * d.n_kv_heads * n_sl * attn_part_stride(d.head_dim)));
    }
    uint32_t s_qkv = 1, s_o = 1, s_gu = 1, s_dn = 1;
    for (const DflLayer& l : f->layers) {
        if (l.qkv.split > s_qkv) s_qkv = l.qkv.split;
        if (l.o.split > s_o) s_o = l.o.split;
        if (l.gu.split > s_gu) s_gu = l.gu.split;
        if (l.down.split > s_dn) s_dn = l.down.split;
    }
    GLM_TRY(ar.alloc(&f->y_fc, f->fc.split * mt * d.d));
    GLM_TRY(ar.alloc(&f->y_kv, f->kv_all.split * mt * f->kv_all.rows));
    GLM_TRY(ar.alloc(&f->y_qkv, s_qkv * mt * (q_dim + 2u * kv_dim)));
    GLM_TRY(ar.alloc(&f->y_o, s_o * mt * d.d));
    GLM_TRY(ar.alloc(&f->y_gu, s_gu * mt * 2u * d.ff));
    GLM_TRY(ar.alloc(&f->y_dn, s_dn * mt * d.d));
    GLM_TRY(ar.alloc(&f->y_head, nb * vocab));
    GLM_TRY(ar.alloc(&f->gate, static_cast<uint64_t>(kGemvMaxSplit) * nb * d.rank));
    GLM_TRY(ar.alloc(&f->dev_out, 1));
    f->cand = f->dev_out->cand;
    f->scores = f->dev_out->scores;
    f->head_lse = f->dev_out->lse;
    GLM_TRY(ar.alloc(&f->unary, nb * GLM_MAX_TOPK));
    GLM_TRY(ar.alloc(&f->step, 1));
    GLM_TRY(cudaMemset(f->step, 0, sizeof(GlmStep)));
    GLM_TRY(cudaHostAlloc(reinterpret_cast<void**>(&f->host), sizeof(DflPinnedHost), cudaHostAllocDefault));
    memset(f->host, 0, sizeof(DflPinnedHost));
    for (uint32_t i = 0; i < GLM_MAX_BLOCK; ++i) {
        f->host->out.lse[i] = NAN;
    }

    // Load-time per-row symmetric INT8 quantization of conv_proj/sel_hidden (opt-in; default 0
    // because per-row INT8 dropped orbital-512 acceptance by -3.3%).
    if (!d.act16 && d.d % 256u == 0u && env_u32("LOOPY_GLIMMER_DFL_CONV_INT8", 0u) != 0u) {
        const auto pack_i8 = [&](const uint16_t* src, uint32_t n_rows, DflI8Mat& dst) -> cudaError_t {
            const uint32_t n_rt = (n_rows + 15u) / 16u;
            const uint32_t ng = d.d / 256u;
            dst.n_rows = n_rows;
            dst.n_rt = n_rt;
            dst.n_groups = ng;
            GLM_TRY(ar.alloc(&dst.w_i8, static_cast<uint64_t>(n_rt) * ng * 8u * 32u));
            GLM_TRY(ar.alloc(&dst.w_sc, static_cast<uint64_t>(n_rt) * 16u));
            glm_dfl_pack_bf16_to_i8_kernel<<<dim3(n_rt), dim3(32), 0, f->ln.stream>>>(
                src, dst.w_i8, dst.w_sc, n_rows, d.d);
            return cudaGetLastError();
        };
        const uint32_t proj = f->proj();
        for (DflLayer& l : f->layers) {
            GLM_TRY(pack_i8(l.attn_conv_proj, proj, l.attn_conv_i8));
            GLM_TRY(pack_i8(l.ffn_conv_proj, proj, l.ffn_conv_i8));
        }
        GLM_TRY(pack_i8(f->sel_hidden, d.rank, f->sel_hidden_i8));
        GLM_TRY(cudaStreamSynchronize(f->ln.stream));
        f->conv_i8 = true;
    } else if (!d.act16 && d.d % 256u == 0u && env_u32("LOOPY_GLIMMER_DFL_CONV_FP8", 1u) != 0u) {
        // Default fast path: native hardware FP8 E4M3 mma.m16n8k32 (5.54 MB per conv_proj, half of BF16,
        // 0.0% acceptance loss on orbital-512, zero bit-unpacking, zero shuffles).
        const auto pack_fp8 = [&](const uint16_t* src, uint32_t n_rows, DflFp8Mat& dst) -> cudaError_t {
            const uint32_t n_rt = (n_rows + 15u) / 16u;
            const uint32_t ng = d.d / 256u;
            dst.n_rows = n_rows;
            dst.n_rt = n_rt;
            dst.n_groups = ng;
            GLM_TRY(ar.alloc(&dst.w_fp8, static_cast<uint64_t>(n_rt) * ng * 8u * 32u));
            GLM_TRY(ar.alloc(&dst.w_sc, static_cast<uint64_t>(n_rt) * 16u));
            glm_dfl_pack_bf16_to_fp8_kernel<<<dim3(n_rt), dim3(32), 0, f->ln.stream>>>(
                src, dst.w_fp8, dst.w_sc, n_rows, d.d);
            return cudaGetLastError();
        };
        const uint32_t proj = f->proj();
        for (DflLayer& l : f->layers) {
            GLM_TRY(pack_fp8(l.attn_conv_proj, proj, l.attn_conv_fp8));
            GLM_TRY(pack_fp8(l.ffn_conv_proj, proj, l.ffn_conv_fp8));
        }
        GLM_TRY(pack_fp8(f->sel_hidden, d.rank, f->sel_hidden_fp8));
        GLM_TRY(cudaStreamSynchronize(f->ln.stream));
        f->conv_fp8 = true;
    } else if (!d.act16 && d.d % 16u == 0u && env_u32("LOOPY_GLIMMER_DFL_BF16_PACK", 1u) != 0u) {
        // Default zero-loss fast path: pre-pack exact BF16 conv_proj & sel_hidden weights into
        // mma_bf16 uint4 fragment order for 100% coalesced 128-bit loads & 1-wave 156-CTA occupancy.
        const auto pack_bf16 = [&](const uint16_t* src, uint32_t n_rows, DflBf16Mat& dst) -> cudaError_t {
            const uint32_t n_rt = (n_rows + 15u) / 16u;
            const uint32_t n_step = d.d / 16u;
            dst.n_rows = n_rows;
            dst.n_rt = n_rt;
            dst.n_step = n_step;
            GLM_TRY(ar.alloc(&dst.w_mma, static_cast<uint64_t>(n_rt) * n_step * 32u));
            glm_dfl_pack_bf16_mma_kernel<<<dim3(n_rt), dim3(32), 0, f->ln.stream>>>(
                src, dst.w_mma, n_rows, d.d);
            return cudaGetLastError();
        };
        const uint32_t proj = f->proj();
        for (DflLayer& l : f->layers) {
            GLM_TRY(pack_bf16(l.attn_conv_proj, proj, l.attn_conv_bf16));
            GLM_TRY(pack_bf16(l.ffn_conv_proj, proj, l.ffn_conv_bf16));
        }
        GLM_TRY(pack_bf16(f->sel_hidden, d.rank, f->sel_hidden_bf16));
        GLM_TRY(cudaStreamSynchronize(f->ln.stream));
        f->conv_bf16_packed = true;
    }
    // LOOPY_GLIMMER_DFL_2BIT: 0 = off, 1 = all layers FFN Q2_G32, 2 = middle layers (1..n_layers-2) Q2_G32 + first/last Q3_G64.
    const uint32_t q2_mode = !d.act16 ? env_u32("LOOPY_GLIMMER_DFL_2BIT", 0u) : 0u;
    const auto layer_is_q2 = [&](uint32_t il) -> bool {
        if (q2_mode == 1u) return true;
        if (q2_mode == 2u) return d.n_layers >= 3u && il > 0u && il + 1u < d.n_layers;
        return false;
    };
    if (q2_mode != 0u) {
        const auto pack_q2 = [&](const Mat& src, DflQ2Mat& dst) -> cudaError_t {
            dst.rows = src.rows;
            dst.n_rt = src.n_rt;
            dst.n_groups = src.n_groups;
            dst.split = src.split;
            const uint64_t n_tiles = static_cast<uint64_t>(src.n_rt) * src.n_groups;
            GLM_TRY(ar.alloc(&dst.tiles, n_tiles * kDflQ2Tile));
            glm_dfl_pack_g256_to_q2_kernel<<<dim3(src.n_rt, src.n_groups), dim3(32), 0, f->ln.stream>>>(
                src.tiles, dst.tiles, src.n_groups, src.f16_scales);
            return cudaGetLastError();
        };
        for (uint32_t il = 0; il < d.n_layers; ++il) {
            if (layer_is_q2(il)) {
                GLM_TRY(pack_q2(f->layers[il].gu, f->layers[il].gu_q2));
                GLM_TRY(pack_q2(f->layers[il].down, f->layers[il].down_q2));
            }
        }
        GLM_TRY(cudaStreamSynchronize(f->ln.stream));
        f->ffn_q2 = true;
    }
    if (!d.act16 && env_u32("LOOPY_GLIMMER_DFL_3BIT", 1u) != 0u) {
        const bool pack_attn = env_u32("LOOPY_GLIMMER_DFL_3BIT_ATTN", 1u) != 0u;
        const auto pack_q3 = [&](const Mat& src, DflQ3Mat& dst) -> cudaError_t {
            dst.rows = src.rows;
            dst.n_rt = src.n_rt;
            dst.n_groups = src.n_groups;
            dst.split = src.split;
            const uint64_t n_tiles = static_cast<uint64_t>(src.n_rt) * src.n_groups;
            GLM_TRY(ar.alloc(&dst.tiles, n_tiles * kDflQ3Tile));
            glm_dfl_pack_g256_to_q3_kernel<<<dim3(src.n_rt, src.n_groups), dim3(32), 0, f->ln.stream>>>(
                src.tiles, dst.tiles, src.n_groups, src.f16_scales);
            return cudaGetLastError();
        };
        bool any_ffn_q3 = false;
        for (uint32_t il = 0; il < d.n_layers; ++il) {
            DflLayer& l = f->layers[il];
            if (pack_attn) {
                GLM_TRY(pack_q3(l.qkv, l.qkv_q3));
                GLM_TRY(pack_q3(l.o, l.o_q3));
            }
            if (!layer_is_q2(il)) {
                GLM_TRY(pack_q3(l.gu, l.gu_q3));
                GLM_TRY(pack_q3(l.down, l.down_q3));
                any_ffn_q3 = true;
            }
        }
        GLM_TRY(cudaStreamSynchronize(f->ln.stream));
        f->ffn_q3 = any_ffn_q3;
        f->attn_q3 = pack_attn;
        GLM_TRY(allow_smem(reinterpret_cast<const void*>(glm_dfl_gemm_q3_pipe_kernel<1, 12, true, 3>), 3u * dfl_q3_pipe_slab(1u, 12u)));
        GLM_TRY(allow_smem(reinterpret_cast<const void*>(glm_dfl_gemm_q3_pipe_kernel<2, 12, true, 3>), 3u * dfl_q3_pipe_slab(2u, 12u)));
        GLM_TRY(allow_smem(reinterpret_cast<const void*>(glm_dfl_gemm_q3_pipe_kernel<1, 8, false, 3>), 3u * dfl_q3_pipe_slab(1u, 8u)));
        GLM_TRY(allow_smem(reinterpret_cast<const void*>(glm_dfl_gemm_q3_pipe_kernel<2, 8, false, 3>), 3u * dfl_q3_pipe_slab(2u, 8u)));
    }
    for (DflLayer& l : f->layers) {
        const uint64_t cap16 = (static_cast<uint64_t>(d.ctx_cap) + 15u) / 16u * 16u;
        GLM_TRY(ar.alloc(&l.ctx_k, cap16 * kv_dim));
        GLM_TRY(ar.alloc(&l.ctx_v, cap16 * kv_dim));
        GLM_TRY(cudaMemset(l.ctx_k, 0, cap16 * kv_dim * sizeof(__half)));
        GLM_TRY(cudaMemset(l.ctx_v, 0, cap16 * kv_dim * sizeof(__half)));
    }
    uint32_t tk = f->target->act.code_stride;
    if (kmax > tk && kmax <= kVecSmemMax) tk = kmax;
    GLM_TRY(allow_smem(reinterpret_cast<const void*>(glm_vec_kernel), (kVWarps + tk) * sizeof(float)));
    const uint32_t bucket = (vocab + 1023u) / 1024u;
    GLM_TRY(allow_smem(reinterpret_cast<const void*>(glm_topk_kernel), (96u + 2u * GLM_MAX_TOPK + 2048u + 2u * d.top_k * bucket) * sizeof(uint32_t)));
    // Prefix rows are already contiguous in the target's packed head.
    // The selector therefore sees original vocabulary IDs with no remap.
    f->shortlist = f->target->head;
    const uint32_t rows = env_u32("LOOPY_GLIMMER_DFL_SHORTLIST", 0u) & ~15u;
    if (rows >= d.top_k && rows < vocab) {
        f->shortlist.rows = rows;
        f->shortlist.n_rt = rows / 16u;
        const uint32_t extra = std::min(vocab-rows, env_u32("LOOPY_GLIMMER_DFL_PROMPT_ROWS",0) & ~15u);
        if (extra) {
            f->base_rows = rows;
            f->shortlist.rows += extra;
            f->shortlist.n_rt += extra / 16;
            const uint64_t bytes = uint64_t(f->shortlist.n_rt)*f->shortlist.n_groups*kTile;
            GLM_TRY(ar.alloc(&f->shortlist.tiles, bytes));
            GLM_TRY(cudaMemcpy(f->shortlist.tiles, f->target->head.tiles, bytes, cudaMemcpyDeviceToDevice));
            std::vector<uint32_t> initial(extra);
            for (uint32_t i=0; i<extra; ++i) initial[i] = rows+i;
            GLM_TRY(ar.upload(&f->prompt_ids, initial.data(), extra));
        }
    }
    const uint32_t h2_mode = env_u32("LOOPY_GLIMMER_DFL_HEAD_2STAGE", 1u);
    if (!f->d.act16 && f->shortlist.rows == vocab && !f->target->head.f16_scales
        && ((h2_mode == 1u && vocab > 4096u) || h2_mode == 2u)) {
        const uint32_t n_rt = f->shortlist.n_rt;
        const uint32_t ng = f->shortlist.n_groups;
        const uint32_t m_raw = env_u32("LOOPY_GLIMMER_DFL_HEAD_M", 512u);
        f->head_m = std::min(std::max(m_raw, d.top_k), std::min(vocab, 4096u));
        const uint32_t hw = env_u32("LOOPY_GLIMMER_DFL_HEAD_WARPS", 8u);
        f->head_warps = (hw == 1u || hw == 2u || hw == 4u || hw == 8u) ? hw : 8u;
        GLM_TRY(ar.alloc(&f->head_1b, static_cast<uint64_t>(n_rt) * ng * 32u));
        GLM_TRY(ar.alloc(&f->head_row_q, static_cast<uint64_t>(vocab) * ng * 128u));
        GLM_TRY(ar.alloc(&f->head_row_sc, static_cast<uint64_t>(vocab) * ng));
        GLM_TRY(ar.alloc(&f->head_coarse, static_cast<uint64_t>(GLM_MAX_BLOCK) * vocab));
        GLM_TRY(ar.alloc(&f->head_cands, static_cast<uint64_t>(GLM_MAX_BLOCK) * 4096u));
        GLM_TRY(ar.alloc(&f->head_refine, static_cast<uint64_t>(GLM_MAX_BLOCK) * 4096u));
        glm_build_head_2stage_kernel<<<dim3(n_rt, ng), dim3(32), 0, f->ln.stream>>>(
            f->target->head.tiles, f->head_1b, f->head_row_q, f->head_row_sc, vocab, ng);
        GLM_TRY(cudaGetLastError());

        // Optional Tier-2 knob: keep top-K importance-sorted 256-col groups in coarse head_1b only
        // (head_refine always stays 100% exact over all ng groups). Default = ng (exact).
        const uint32_t keep_env = env_u32("LOOPY_GLIMMER_DFL_HEAD_KEEP_GRPS", ng);
        f->head_keep_grps = (keep_env == 0u || keep_env >= ng) ? ng : keep_env;
        if (f->head_keep_grps < ng) {
            float* imp_dev = nullptr;
            GLM_TRY(cudaMalloc(reinterpret_cast<void**>(&imp_dev), ng * sizeof(float)));
            glm_dfl_group_importance_kernel<<<dim3(ng), dim3(256), 0, f->ln.stream>>>(
                f->out_norm, f->head_row_sc, imp_dev, vocab, ng);
            std::vector<float> imp_host(ng, 0.0f);
            const cudaError_t cp_err = cudaMemcpyAsync(imp_host.data(), imp_dev, ng * sizeof(float), cudaMemcpyDeviceToHost, f->ln.stream);
            const cudaError_t sy_err = cudaStreamSynchronize(f->ln.stream);
            cudaFree(imp_dev);
            GLM_TRY(cp_err);
            GLM_TRY(sy_err);
            std::vector<uint32_t> order(ng);
            for (uint32_t g = 0; g < ng; ++g) order[g] = g;
            std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                return imp_host[a] > imp_host[b];
            });
            order.resize(f->head_keep_grps);
            std::sort(order.begin(), order.end());
            GLM_TRY(ar.upload(&f->head_grp_map, order.data(), order.size()));
            GLM_TRY(ar.alloc(&f->head_1b_pruned, static_cast<uint64_t>(n_rt) * f->head_keep_grps * 32u));
            glm_dfl_compact_head_1b_kernel<<<dim3(n_rt, f->head_keep_grps), dim3(32), 0, f->ln.stream>>>(
                f->head_1b, f->head_1b_pruned, f->head_grp_map, ng, f->head_keep_grps);
            GLM_TRY(cudaGetLastError());
        }
        GLM_TRY(cudaStreamSynchronize(f->ln.stream));
        f->head_2stage = true;
    }
    f->inj = f->ln;
    f->inj_step = f->step;
    f->inj_act = f->act;
    if (env_u32("LOOPY_GLIMMER_OVERLAP", 0u) && !prof().on && d.d <= f->smem_max && q_dim <= f->smem_max && d.ff <= f->smem_max) {
        GLM_TRY(cudaStreamCreateWithFlags(&f->inj.stream, cudaStreamNonBlocking));
        GLM_TRY(cudaEventCreateWithFlags(&f->ready, cudaEventDisableTiming));
        GLM_TRY(cudaEventCreateWithFlags(&f->inject_l0_done, cudaEventDisableTiming));
        GLM_TRY(cudaEventCreateWithFlags(&f->inject_kv_done, cudaEventDisableTiming));
        GLM_TRY(cudaEventCreateWithFlags(&f->sel_fork_ev, cudaEventDisableTiming));
        GLM_TRY(cudaEventCreateWithFlags(&f->sel_join_ev, cudaEventDisableTiming));
        GLM_TRY(cudaEventCreateWithFlags(&f->target->inject_done, cudaEventDisableTiming));
        GLM_TRY(cudaEventCreateWithFlags(&f->target->taps_done, cudaEventDisableTiming));
        f->target->attached_dfl = f;
        f->target->auto_inject_len = 0;
        f->target->max_tap = 0;
        for (uint32_t i = 0; i < f->target->d.n_taps; ++i) {
            if (f->target->d.tap_layers[i] > f->target->max_tap) f->target->max_tap = f->target->d.tap_layers[i];
        }
        f->target->auto_inject_on = f->target->d.n_taps > 0u && env_u32("LOOPY_GLIMMER_AUTO_INJECT", 0u) != 0u;
        destroy_graphs(f->target->graphs);
        GLM_TRY(ar.alloc(&f->inj_step, 1));
        GLM_TRY(cudaMemset(f->inj_step, 0, sizeof(GlmStep)));
        GLM_TRY(ar.alloc(&f->inj_act.codes, mt * kmax));
        if (d.act16) GLM_TRY(ar.alloc(&f->inj_act.codes_hi, mt * kmax));
        GLM_TRY(ar.alloc(&f->inj_act.scale, mt));
        GLM_TRY(ar.alloc(&f->inj_act.gsum, mt * (kmax / 256u)));
    }
    f->finalized = true;
    return cudaSuccess;
}

int32_t loopy_glm_dfl_ctx_len(uint64_t handle, uint32_t* out) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr || out == nullptr) {
        return cudaErrorInvalidValue;
    }
    *out = f->n_ctx;
    return cudaSuccess;
}

int32_t loopy_glm_dfl_truncate(uint64_t handle, uint32_t len) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (len < f->n_ctx) {
        f->n_ctx = len;
        if (f->target != nullptr) {
            f->target->auto_inject_len = 0;
        }
    }
    return cudaSuccess;
}

int32_t loopy_glm_dfl_prompt(uint64_t handle, const uint32_t* tokens, uint32_t n) {
    Dfl* f = as_dfl(handle);
    if (!f || !f->finalized || !tokens) return cudaErrorInvalidValue;
    if (!f->prompt_ids) return cudaSuccess;
    const uint32_t extra = f->shortlist.rows - f->base_rows;
    std::vector<uint8_t> seen(f->target->d.vocab);
    std::vector<uint32_t> ids;
    const auto add = [&](uint32_t id) {
        if (id >= f->base_rows && id < seen.size() && !seen[id]) {
            seen[id] = 1;
            ids.push_back(id);
        }
    };
    for (uint32_t j=n; j && ids.size()<extra; --j) add(tokens[j-1]);
    for (uint32_t i=f->base_rows; ids.size()<extra; ++i) add(i);
    const auto s = f->ln.stream;
    GLM_TRY(cudaMemcpyAsync(f->prompt_ids,ids.data(),extra*sizeof(uint32_t),cudaMemcpyHostToDevice,s));
    const uint32_t g = f->shortlist.n_groups;
    uint8_t* dst = f->shortlist.tiles + uint64_t(f->base_rows/16)*g*kTile;
    gather_head_rows<<<extra/16*g,32,0,s>>>(f->target->head.tiles,dst,f->prompt_ids,g);
    return cudaGetLastError();
}

int32_t loopy_glm_dfl_inject(uint64_t handle, uint32_t n) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr || !f->finalized || n == 0 || n > f->target->last_n
        || static_cast<uint64_t>(f->n_ctx) + n + GLM_MAX_BLOCK > f->d.ctx_cap) {
        return cudaErrorInvalidValue;
    }
    if (f->target->auto_inject_len >= n && f->target->auto_inject_pos == f->n_ctx && !f->target->tree_pending) {
        if (f->ready != nullptr && f->inject_kv_done != nullptr) {
            GLM_TRY(cudaEventRecord(f->inject_kv_done, f->inj.stream));
        }
        f->n_ctx += n;
        f->target->auto_inject_len = 0;
        return cudaSuccess;
    }
    f->target->auto_inject_len = 0;
    const cudaStream_t s = f->inj.stream;
    if (f->ready) {
        if (!f->target->auto_inject_on && f->target->taps_done != nullptr && !prof().on) {
            // If target stream is idle (e.g. after forward which synced), taps are already ready.
            // If busy (async tree_commit), taps_done was recorded right after tree_taps before tree_commit.
            const cudaError_t q = cudaStreamQuery(f->ln.stream);
            if (q == cudaErrorNotReady) {
                GLM_TRY(cudaStreamWaitEvent(s, f->target->taps_done, 0));
            } else if (q != cudaSuccess) {
                return q;
            }
        } else {
            GLM_TRY(cudaEventRecord(f->ready, f->ln.stream));
            GLM_TRY(cudaStreamWaitEvent(s, f->ready, 0));
        }
    }
    const uint32_t rslot = (f->inj_ring++) & 3u;
    f->host->inj_pos[rslot][0] = f->n_ctx;
    f->host->inj_pos[rslot][1] = n;
    GLM_TRY(cudaMemcpyAsync(f->inj_step, f->host->inj_pos[rslot], 2u * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
    GLM_TRY(run_pass(s, f->target->use_graph, f->graphs, static_cast<uint64_t>(n), [&] { return record_inject(f, n); }));
    if (f->ready) {
        if (prof().on || env_u32("LOOPY_GLIMMER_DFL_TAPS_EARLY_RELEASE", 1u) == 0u) {
            GLM_TRY(cudaEventRecord(f->target->inject_done, s));
        }
        GLM_TRY(cudaEventRecord(f->inject_kv_done, s));
    }
    f->n_ctx += n;
    return cudaSuccess;
}

int32_t loopy_glm_dfl_lattice(uint64_t handle, uint32_t* cand, float* scores, uint32_t n_slots) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr || cand == nullptr || scores == nullptr || f->last_block < 2u || n_slots > f->last_block - 1u) {
        return cudaErrorInvalidValue;
    }
    const uint32_t top_k = f->d.top_k;
    for (uint32_t i = 0; i < n_slots; ++i) {
        memcpy(cand + i * top_k, f->host->out.cand + i * GLM_MAX_TOPK, top_k * sizeof(uint32_t));
        memcpy(scores + static_cast<size_t>(i) * top_k * top_k,
               f->host->out.scores + static_cast<size_t>(i) * GLM_MAX_TOPK * GLM_MAX_TOPK,
               static_cast<size_t>(top_k) * top_k * sizeof(float));
    }
    return cudaSuccess;
}

int32_t loopy_glm_dfl_last_lse(uint64_t handle, float* out, uint32_t n_slots) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr || out == nullptr || f->last_block < 2u || n_slots > f->last_block - 1u) {
        return cudaErrorInvalidValue;
    }
    memcpy(out, f->host->out.lse, static_cast<size_t>(n_slots) * sizeof(float));
    return cudaSuccess;
}

static int32_t dfl_draft_impl(
    Dfl* f, const uint32_t* prefix, uint32_t n_prefix, uint32_t n_block, float p_min,
    uint32_t* out_tok, float* out_conf, uint32_t* n_out, bool wait_inject
) {
    if (f == nullptr || !f->finalized || prefix == nullptr || out_tok == nullptr || n_out == nullptr
        || n_prefix == 0u || n_prefix >= n_block || n_block > f->d.block_size) {
        return cudaErrorInvalidValue;
    }
    for (uint32_t i = 0; i < n_prefix; ++i) {
        if (prefix[i] >= f->target->d.vocab) {
            return cudaErrorInvalidValue;
        }
    }
    const cudaStream_t s = f->ln.stream;
    const uint32_t ns = n_block - 1u;
    const uint32_t top_k = f->d.top_k;
    f->host->pos0 = f->n_ctx;
    f->host->n_tok = n_block;
    for (uint32_t i = 0; i < n_prefix; ++i) {
        f->host->tok[i] = prefix[i];
    }
    for (uint32_t i = n_prefix; i < n_block; ++i) {
        f->host->tok[i] = f->d.mask_token;
    }
    // Pinned H2D of only (2 + n_block) u32s = 72 B at n_block=16 (vs 8,200 B pageable GlmStep).
    GLM_TRY(cudaMemcpyAsync(f->step, f->host, (2u + n_block) * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
    const uint32_t sl_env = env_u32("LOOPY_GLIMMER_DFL_ATTN_SLICES", 0u);
    const uint32_t attn_sl = sl_env >= 4u ? 4u
        : (sl_env >= 2u ? 2u
        : (sl_env == 1u ? 1u
        : (f->n_ctx > 512u ? 2u : 1u)));
    const uint64_t sbit = (attn_sl >= 4u ? 2ull : (attn_sl >= 2u ? 1ull : 0ull)) << 43;
    const uint64_t key = (1ull << 32) | n_block;
    bool need_wait = wait_inject && f->ready != nullptr;
    if (need_wait && f->inject_kv_done != nullptr && !prof().on) {
        const cudaError_t eq = cudaEventQuery(f->inject_kv_done);
        if (eq == cudaSuccess) {
            need_wait = false;
        } else if (eq != cudaErrorNotReady) {
            return eq;
        }
    }
    if (need_wait) {
        GLM_TRY(run_pass(s, f->target->use_graph, f->graphs, key | (1ull << 40),
                         [&] { return record_draft(f, n_block, 1, 1u); }));
        if (f->inject_l0_done != nullptr && f->d.n_layers > 1u && !prof().on) {
            GLM_TRY(cudaStreamWaitEvent(s, f->inject_l0_done, 0));
            GLM_TRY(run_pass(s, f->target->use_graph, f->graphs, key | sbit | (2ull << 40),
                             [&] { return record_draft(f, n_block, 2, attn_sl); }));
            GLM_TRY(cudaStreamWaitEvent(s, f->inject_kv_done, 0));
            GLM_TRY(run_pass(s, f->target->use_graph, f->graphs, key | sbit | (3ull << 40),
                             [&] { return record_draft(f, n_block, 3, attn_sl); }));
        } else {
            GLM_TRY(cudaStreamWaitEvent(s, f->inject_kv_done, 0));
            GLM_TRY(run_pass(s, f->target->use_graph, f->graphs, key | sbit | (4ull << 40),
                             [&] { return record_draft(f, n_block, 4, attn_sl); }));
        }
    } else {
        GLM_TRY(run_pass(s, f->target->use_graph, f->graphs, key | sbit,
                         [&] { return record_draft(f, n_block, 0, attn_sl); }));
    }
    // Single contiguous pinned D2H copy for cand + scores + lse.
    GLM_TRY(cudaMemcpyAsync(&f->host->out, f->dev_out, sizeof(DflDevOut), cudaMemcpyDeviceToHost, s));
    GLM_TRY(cudaStreamSynchronize(s));
    if (!f->head_2stage) {
        for (uint32_t i = 0; i < ns; ++i) {
            f->host->out.lse[i] = NAN;
        }
    }
    f->last_block = n_block;

    // Greedy walk over mask slots (n_prefix - 1 .. ns - 1): slot n_prefix - 1 is conditioned
    // directly on prefix[n_prefix - 1] in glm_dfl_selector_kernel for all j, so pred = 0.
    const uint32_t* cand = f->host->out.cand;
    const float* scores = f->host->out.scores;
    uint32_t pred = 0;
    uint32_t count = 0;
    for (uint32_t i = n_prefix - 1u; i < ns; ++i) {
        const float* col = scores + static_cast<size_t>(i) * GLM_MAX_TOPK * GLM_MAX_TOPK + pred * top_k;
        uint32_t best = 0;
        for (uint32_t k = 1; k < top_k; ++k) {
            if (col[k] > col[best]) {
                best = k;
            }
        }
        float sum = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) {
            sum += expf(col[k] - col[best]);
        }
        const float p = 1.0f / sum;
        if (p < p_min) {
            break;
        }
        pred = best;
        out_tok[count] = cand[i * GLM_MAX_TOPK + best];
        if (out_conf != nullptr) {
            out_conf[count] = p;
        }
        ++count;
    }
    *n_out = count;
    return cudaSuccess;
}

int32_t loopy_glm_dfl_draft(
    uint64_t handle, uint32_t anchor, uint32_t n_block, float p_min, uint32_t* out_tok,
    float* out_conf, uint32_t* n_out
) {
    return dfl_draft_impl(as_dfl(handle), &anchor, 1u, n_block, p_min, out_tok, out_conf, n_out, true);
}

int32_t loopy_glm_dfl_draft_prefix(
    uint64_t handle, const uint32_t* prefix, uint32_t n_prefix, uint32_t n_block, float p_min,
    uint32_t* out_tok, float* out_conf, uint32_t* n_out
) {
    Dfl* f = as_dfl(handle);
    const bool wait_inj = (n_prefix == 1u)
        || (f != nullptr && f->ready != nullptr && f->inject_kv_done != nullptr
            && cudaEventQuery(f->inject_kv_done) == cudaErrorNotReady);
    return dfl_draft_impl(f, prefix, n_prefix, n_block, p_min, out_tok, out_conf, n_out, wait_inj);
}

int32_t loopy_glm_dfl_chain(uint64_t handle, uint32_t anchor, uint32_t n_block, float p_min,
                             uint32_t* out_tok, float* out_conf, uint32_t* n_out) {
    Dfl* f = as_dfl(handle);
    if (!f || !f->finalized || f->last_block != n_block || n_block < 2 || n_block > GLM_MAX_BLOCK ||
        uint64_t(f->n_ctx) + 2 * n_block - 1 > f->d.ctx_cap) return cudaErrorInvalidValue;
    const uint32_t n_prev = n_block - 1u;
    if (env_u32("LOOPY_GLIMMER_DFL_CHAIN_REFRESH_KV", 1u) != 0u) {
        // Refresh temporary ctx_k/v[n_ctx .. n_ctx + n_prev - 1] from Block 1's final normalized
        // hidden states f->hidden[0 .. n_prev - 1] via enc_norm + kv_all (~25 us graphed).
        const cudaStream_t s = f->ln.stream;
        f->host->pos0 = f->n_ctx;
        f->host->n_tok = n_prev;
        GLM_TRY(cudaMemcpyAsync(f->step, f->host, 2u * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
        const uint64_t ckey = (2ull << 32) | n_prev;
        GLM_TRY(run_pass(s, f->target->use_graph, f->graphs, ckey,
                         [&] { return record_chain_refresh_kv(f, n_prev); }));
    }
    f->n_ctx += n_prev;
    const int32_t status = dfl_draft_impl(f, &anchor, 1u, n_block, p_min, out_tok, out_conf, n_out, false);
    f->n_ctx -= n_prev;
    return status;
}

int32_t loopy_glm_dfl_read(uint64_t handle, uint32_t what, uint32_t tok, float* out, uint32_t n) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr || !f->finalized || out == nullptr || tok >= f->last_block) {
        return cudaErrorInvalidValue;
    }
    const GlmDflDesc& d = f->d;
    GLM_TRY(cudaStreamSynchronize(f->ln.stream));
    switch (what) {
        case GLM_DFL_READ_HIDDEN:
            if (n != d.d) {
                return cudaErrorInvalidValue;
            }
            return cudaMemcpy(out, f->hidden + static_cast<uint64_t>(tok) * d.d, n * sizeof(float), cudaMemcpyDeviceToHost);
        case GLM_DFL_READ_CANDS: {
            if (n != d.top_k || tok == 0) {
                return cudaErrorInvalidValue;
            }
            uint32_t ids[GLM_MAX_TOPK];
            GLM_TRY(cudaMemcpy(ids, f->cand + (tok - 1u) * GLM_MAX_TOPK, sizeof(ids), cudaMemcpyDeviceToHost));
            for (uint32_t i = 0; i < n; ++i) {
                out[i] = static_cast<float>(ids[i]);
            }
            return cudaSuccess;
        }
        case GLM_DFL_READ_SCORES:
            if (n != d.top_k * d.top_k || tok == 0) {
                return cudaErrorInvalidValue;
            }
            return cudaMemcpy(out, f->scores + static_cast<uint64_t>(tok - 1u) * GLM_MAX_TOPK * GLM_MAX_TOPK, n * sizeof(float), cudaMemcpyDeviceToHost);
        default:
            return cudaErrorInvalidValue;
    }
}

int32_t loopy_glm_dfl_device_bytes(uint64_t handle, uint64_t* out) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr || out == nullptr) {
        return cudaErrorInvalidValue;
    }
    *out = f->arena.bytes;
    return cudaSuccess;
}

// Both K rows and the transposed 16-token V tiles are contiguous at a
// 64-token boundary. The host owns this page until the stream has drained.
int32_t loopy_glm_prefix_page(uint64_t handle, uint64_t drafter, uint32_t pos,
                              uint16_t* data, uint64_t elements, uint32_t restore) {
    Ctx* c = as_ctx(handle);
    Dfl* f = as_dfl(drafter);
    constexpr uint32_t page = 64;
    const uint64_t end = uint64_t(pos) + page;
    if (!c || !c->finalized || !data || pos % page || end > c->d.kv_cap || c->tree_pending ||
        (restore ? c->seq_len != pos : end > c->seq_len) ||
        (f && (!f->finalized || f->target != c || f->n_ctx != c->seq_len ||
               end + GLM_MAX_BLOCK > f->d.ctx_cap))) return cudaErrorInvalidValue;
    uint64_t width = uint64_t(c->kv_dim()) * c->layers.size();
    if (f) width += uint64_t(f->kv_dim()) * f->layers.size();
    if (elements != 2 * page * width) return cudaErrorInvalidValue;
    const cudaStream_t s = c->ln.stream;
    if (c->inject_done) GLM_TRY(cudaStreamWaitEvent(s, c->inject_done, 0));
    if (f && f->inject_kv_done) GLM_TRY(cudaStreamWaitEvent(s, f->inject_kv_done, 0));
    c->auto_inject_len = 0;
    cudaError_t error = cudaSuccess;
    const auto copy = [&](const auto& layers, uint32_t dim, auto keys, auto values) {
        const size_t count = size_t(page) * dim;
        for (const auto& l : layers) {
            for (auto base : {keys(l), values(l)}) {
                if (error != cudaSuccess) return;
                auto device = base + uint64_t(pos) * dim;
                error = restore ? cudaMemcpyAsync(device, data, count * sizeof(__half), cudaMemcpyHostToDevice, s)
                                : cudaMemcpyAsync(data, device, count * sizeof(__half), cudaMemcpyDeviceToHost, s);
                data += count;
            }
        }
    };
    copy(c->layers, c->kv_dim(), [](const Layer& l){ return l.kv_k; }, [](const Layer& l){ return l.kv_v; });
    if (f) copy(f->layers, f->kv_dim(), [](const DflLayer& l){ return l.ctx_k; }, [](const DflLayer& l){ return l.ctx_v; });
    GLM_TRY(cudaStreamSynchronize(s));
    if (error != cudaSuccess) return error;
    if (restore) {
        c->seq_len = static_cast<uint32_t>(end);
        c->slot_seq_len[0] = c->seq_len;
        c->last_n = 0;
        c->last_head = GLM_HEAD_NONE;
        if (f) {
            f->n_ctx = c->seq_len;
            f->last_block = 0;
        }
    }
    return cudaSuccess;
}

}  // extern "C"
