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

// Block reductions for CTAs of `nw` warps. `red` is `nw` floats of shared memory. Every thread
// must call them, and every thread gets the same value.
__device__ __forceinline__ float block_sum(float v, float* red, uint32_t nw = kVecWarps) {
    v = warp_sum(v);
    if ((threadIdx.x & 31u) == 0) {
        red[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    float s = red[0];
    for (uint32_t w = 1; w < nw; ++w) {
        s += red[w];
    }
    __syncthreads();
    return s;
}

__device__ __forceinline__ float block_max(float v, float* red, uint32_t nw = kVecWarps) {
    v = warp_max(v);
    if ((threadIdx.x & 31u) == 0) {
        red[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    float s = red[0];
    for (uint32_t w = 1; w < nw; ++w) {
        s = fmaxf(s, red[w]);
    }
    __syncthreads();
    return s;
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
    const float* conv_dyn;    // [n_tok][2 * conv_kernel * conv_groups] or null (no convolution)
    const float* conv_base;   // [2][conv_kernel][k]
    float* x_out;             // [n_tok][k] or null
    float* tap_out;           // [n_tok][tap_stride], already offset to the tap slot, or null
    float* h_out;             // [n_tok][k] or null
    int8_t* codes;            // [n_tok][code_stride] or null (no quantization)
    int8_t* codes_hi;         // high plane, int16 mode
    float* scale;             // [n_tok]
    int32_t* gsum;            // [n_tok][gsum_stride] code sums per 256 columns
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
        const float w = loopy_ld_act(a.conv_dyn + static_cast<uint64_t>(t) * proj + slot * a.conv_groups + e / a.conv_gs)
            + __ldg(a.conv_base + static_cast<uint64_t>(slot) * a.k + e);
        const float x = ld_parts(a.raw, a.raw_seg_stride, a.raw_seg, static_cast<uint64_t>(t - tap) * a.raw_stride + e);
        s += w * x;
    }
    return s;
}

__global__ void __launch_bounds__(kVThreads) glm_vec_kernel(VecArgs a) {
    extern __shared__ __align__(16) float sm[];
    float* red = sm;
    LOOPY_PDL_ENTRY();
    const uint32_t t = blockIdx.x;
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

    // Activation codes: q = rtne(h / scale), clamped. int8 uses an f16 scale.
    amax = block_max(amax, red, kVWarps);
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
    for (uint32_t g = warp; g < n_groups; g += kVWarps) {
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

// ---------------------------------------------------------------------------------------------
// G256 integer matmul
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ void mma_s8(int32_t c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Four nibbles in the low 16 bits to four bytes.
__device__ __forceinline__ uint32_t spread4(uint32_t n16) {
    uint32_t v = n16 & 0xFFFFu;
    v = (v | (v << 8)) & 0x00FF00FFu;
    v = (v | (v << 4)) & 0x0F0F0F0Fu;
    return v;
}

struct GemmArgs {
    const uint8_t* tiles;
    const int8_t* codes;     // [n_tok][code_stride]
    const int8_t* codes_hi;  // high plane (PL == 2)
    const float* scale;      // [n_tok]
    const int32_t* gsum;     // [n_tok][gsum_stride]
    float* out;              // [k_split][..][out_stride]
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
};

// One warp owns a (row tile, column split, token chunk): 16 rows, a run of column groups and
// 8 * NTG tokens. The row tile's weights are the A operand (16 rows by 32 columns per MMA), the
// activation codes of 8 tokens are the B operand. Per group of 256 columns the integer sums of
// 8 MMAs become one fmaf per (row, token). Warps of a CTA that differ only in the token chunk
// read the same tile, so a tile is fetched from DRAM once per CTA.
template <int NTG, int PL>
__global__ void __launch_bounds__(256) glm_gemm_kernel(GemmArgs a) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t tig = lane & 3u;
    const uint32_t grp = lane >> 2;
    const uint32_t unit = blockIdx.x * a.upc + warp / a.tcc;
    const uint32_t chunk = warp % a.tcc;
    const uint32_t rt = unit / a.k_split;
    const uint32_t seg = unit - rt * a.k_split;
    const uint32_t tok0 = chunk * (8u * NTG);
    const uint32_t g0 = static_cast<uint32_t>(static_cast<uint64_t>(seg) * a.n_groups / a.k_split);
    const uint32_t g1 = static_cast<uint32_t>(static_cast<uint64_t>(seg + 1u) * a.n_groups / a.k_split);
    const bool live = warp < a.upc * a.tcc && rt < a.n_rt && tok0 < a.n_tok && g0 < g1;
    const uint8_t* tp = a.tiles + (static_cast<uint64_t>(rt) * a.n_groups + g0) * kTile;

    // The first tiles are read before the PDL entry: weights never change. A tile is asked for
    // one group before its use, or two in the int8 kernel of 9 to 16 tokens (the verify pass
    // of speculative decoding), where that measured faster; elsewhere it measured slower.
    constexpr bool kAhead2 = NTG == 2 && PL == 1;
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
        gt = __ldg(reinterpret_cast<const float4*>(tp + 2048u + grp * 16u));
        if (kAhead2 && g0 + 1u < g1) {
            const uint4* wq = reinterpret_cast<const uint4*>(tp + kTile + lane * 64u);
            for (int i = 0; i < 4; ++i) {
                w1[i] = __ldg(wq + i);
            }
            gt1 = __ldg(reinterpret_cast<const float4*>(tp + kTile + 2048u + grp * 16u));
        }
    }
    LOOPY_PDL_ENTRY();
    if (!live) {
        return;
    }

    float acc[NTG][4];
    for (int tg = 0; tg < NTG; ++tg) {
        for (int i = 0; i < 4; ++i) {
            acc[tg][i] = 0.0f;
        }
    }

    for (uint32_t g = g0; g < g1; ++g) {
        // Fetch a later tile while this one is multiplied.
        uint4 w2[4];
        float4 gt2 = gt1;
        for (int i = 0; i < 4; ++i) {
            w2[i] = w1[i];
        }
        if (g + (kAhead2 ? 2u : 1u) < g1) {
            const uint8_t* np = tp + (kAhead2 ? 2u : 1u) * kTile;
            const uint4* wp = reinterpret_cast<const uint4*>(np + lane * 64u);
            for (int i = 0; i < 4; ++i) {
                w2[i] = __ldg(wp + i);
            }
            gt2 = __ldg(reinterpret_cast<const float4*>(np + 2048u + grp * 16u));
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
                const uint32_t av[4] = {spread4(lo), spread4(lo >> 16), spread4(hi), spread4(hi >> 16)};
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
        tp += kTile;
    }

    float* out = a.out + seg * a.out_seg_stride;
    for (int tg = 0; tg < NTG; ++tg) {
        for (int i = 0; i < 4; ++i) {
            const uint32_t tok = tok0 + static_cast<uint32_t>(tg) * 8u + 2u * tig + (i & 1);
            const uint32_t row = rt * 16u + grp + (i >= 2 ? 8u : 0u);
            if (tok < a.n_tok) {
                out[static_cast<uint64_t>(tok) * a.out_stride + row] = acc[tg][i] * loopy_ld_act(a.scale + tok);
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
__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_all;\n" ::);
}

// Bytes of shared memory of glm_gemm_tiled_kernel<NOCT>: two slabs.
#define GLM_TILED_SLAB(noct) ((noct) * 2080u)

// The matmul of passes with many tokens (int8 codes). glm_gemm_kernel reads a token's codes
// again for every row tile, which for a long pass is far more traffic than the weights. Here a
// CTA owns 256 rows (a row tile per warp), 8 * NOCT tokens and a run of column groups, and
// keeps the codes of its tokens for one group in shared memory: a slab holds them as the B
// operands the warps read ([octet of tokens][quarter of the group][lane], 16 bytes each),
// followed by the tokens' code sums. The slab of the next group arrives by cp.async while this
// one is multiplied. The kernel is bound by how many instructions its warps issue, so it runs
// 16 warps on an SM and keeps a thread below 128 registers. Sums and float steps per
// (row, token) are those of glm_gemm_kernel, so both give the same bits.
template <int NOCT>
__global__ void __launch_bounds__(512, 1) glm_gemm_tiled_kernel(GemmArgs a) {
    extern __shared__ __align__(16) uint8_t gsm[];
    constexpr uint32_t kSlab = GLM_TILED_SLAB(NOCT);
    constexpr uint32_t kSums = NOCT * 2048u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t tig = lane & 3u;
    const uint32_t grp = lane >> 2;
    const uint32_t tok0 = blockIdx.x * (8u * NOCT);
    const uint32_t rb = blockIdx.y / a.k_split;
    const uint32_t seg = blockIdx.y - rb * a.k_split;
    const uint32_t rt = rb * 16u + warp;
    const uint32_t g0 = static_cast<uint32_t>(static_cast<uint64_t>(seg) * a.n_groups / a.k_split);
    const uint32_t g1 = static_cast<uint32_t>(static_cast<uint64_t>(seg + 1u) * a.n_groups / a.k_split);
    const bool live = rt < a.n_rt && g0 < g1;
    const uint8_t* tp = a.tiles + (static_cast<uint64_t>(rt) * a.n_groups + g0) * kTile;

    // The first tile is read before the PDL entry: weights never change.
    uint4 wn[4];
    float4 gn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = 0; i < 4; ++i) {
        wn[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (live) {
        const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
        for (int i = 0; i < 4; ++i) {
            wn[i] = __ldg(wp + i);
        }
        gn = __ldg(reinterpret_cast<const float4*>(tp + 2048u + grp * 16u));
    }
    LOOPY_PDL_ENTRY();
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
    const uint64_t src_step = static_cast<uint64_t>(a.code_stride) * 32u;
    const bool sum_live = threadIdx.x < 8u * NOCT && tok0 + threadIdx.x < a.n_tok;
    // Tokens past the end multiply by zero.
    for (uint32_t b = 0; b < 2u; ++b) {
        for (uint32_t j = 0; j < NOCT / 4u; ++j) {
            if (tok0 + tl0 + j * 32u >= a.n_tok) {
                *reinterpret_cast<uint4*>(gsm + b * kSlab + dst0 + j * 8192u) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (threadIdx.x < 8u * NOCT && !sum_live) {
            *reinterpret_cast<int32_t*>(gsm + b * kSlab + kSums + threadIdx.x * 4u) = 0;
        }
    }
    const auto fetch = [&](uint32_t g, uint32_t b) {
        for (uint32_t j = 0; j < NOCT / 4u; ++j) {
            if (tok0 + tl0 + j * 32u < a.n_tok) {
                cp_async16(gsm + b * kSlab + dst0 + j * 8192u, src0 + j * src_step + g * 256u);
            }
        }
        if (sum_live) {
            cp_async4(
                gsm + b * kSlab + kSums + threadIdx.x * 4u,
                a.gsum + static_cast<uint64_t>(tok0 + threadIdx.x) * a.gsum_stride + g);
        }
    };
    fetch(g0, 0u);
    cp_async_wait_all();
    __syncthreads();

    float acc[NOCT][4];
    for (int o = 0; o < NOCT; ++o) {
        for (int i = 0; i < 4; ++i) {
            acc[o][i] = 0.0f;
        }
    }

    for (uint32_t g = g0; g < g1; ++g) {
        const uint32_t b = (g - g0) & 1u;
        // This tile's A operands of the 8 steps.
        uint32_t av[8][4];
        const float4 gt = gn;
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint4 wv = wn[s >> 1];
            const uint32_t lo = (s & 1u) ? wv.z : wv.x;
            const uint32_t hi = (s & 1u) ? wv.w : wv.y;
            av[s][0] = spread4(lo);
            av[s][1] = spread4(lo >> 16);
            av[s][2] = spread4(hi);
            av[s][3] = spread4(hi >> 16);
        }
        const bool more = g + 1u < g1;
        if (more) {
            fetch(g + 1u, b ^ 1u);
        }
        if (live) {
            const uint4* cb = reinterpret_cast<const uint4*>(gsm + b * kSlab);
            const int32_t* sums = reinterpret_cast<const int32_t*>(gsm + b * kSlab + kSums);
            for (uint32_t o = 0; o < NOCT; o += 2u) {
                // c[h][i]: i < 2 is row grp, i >= 2 is row grp + 8. Even i is token 2 tig of
                // octet o + h, odd i is 2 tig + 1. Starting at -8 * sum gives dot - 8 * sum, as
                // in glm_gemm_kernel. Two octets are interleaved: an MMA waits for the one
                // before it on the same accumulators.
                const int32_t sa0 = sums[o * 8u + 2u * tig];
                const int32_t sb0 = sums[o * 8u + 2u * tig + 1u];
                const int32_t sa1 = sums[o * 8u + 8u + 2u * tig];
                const int32_t sb1 = sums[o * 8u + 8u + 2u * tig + 1u];
                int32_t c0[4] = {-8 * sa0, -8 * sb0, -8 * sa0, -8 * sb0};
                int32_t c1[4] = {-8 * sa1, -8 * sb1, -8 * sa1, -8 * sb1};
                for (uint32_t i = 0; i < 4u; ++i) {
                    const uint4 x0 = cb[(o * 4u + i) * 32u + lane];
                    const uint4 x1 = cb[(o * 4u + 4u + i) * 32u + lane];
                    mma_s8(c0, av[2u * i], x0.x, x0.y);
                    mma_s8(c1, av[2u * i], x1.x, x1.y);
                    mma_s8(c0, av[2u * i + 1u], x0.z, x0.w);
                    mma_s8(c1, av[2u * i + 1u], x1.z, x1.w);
                }
                const float fa0 = static_cast<float>(sa0);
                const float fb0 = static_cast<float>(sb0);
                const float fa1 = static_cast<float>(sa1);
                const float fb1 = static_cast<float>(sb1);
                acc[o][0] = fmaf(gt.x, static_cast<float>(c0[0]), fmaf(gt.y, fa0, acc[o][0]));
                acc[o][1] = fmaf(gt.x, static_cast<float>(c0[1]), fmaf(gt.y, fb0, acc[o][1]));
                acc[o][2] = fmaf(gt.z, static_cast<float>(c0[2]), fmaf(gt.w, fa0, acc[o][2]));
                acc[o][3] = fmaf(gt.z, static_cast<float>(c0[3]), fmaf(gt.w, fb0, acc[o][3]));
                acc[o + 1u][0] = fmaf(gt.x, static_cast<float>(c1[0]), fmaf(gt.y, fa1, acc[o + 1u][0]));
                acc[o + 1u][1] = fmaf(gt.x, static_cast<float>(c1[1]), fmaf(gt.y, fb1, acc[o + 1u][1]));
                acc[o + 1u][2] = fmaf(gt.z, static_cast<float>(c1[2]), fmaf(gt.w, fa1, acc[o + 1u][2]));
                acc[o + 1u][3] = fmaf(gt.z, static_cast<float>(c1[3]), fmaf(gt.w, fb1, acc[o + 1u][3]));
            }
            // The next tile is asked for only now, when the registers of this one are free.
            if (more) {
                tp += kTile;
                const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
                for (int i = 0; i < 4; ++i) {
                    wn[i] = __ldg(wp + i);
                }
                gn = __ldg(reinterpret_cast<const float4*>(tp + 2048u + grp * 16u));
            }
        }
        if (more) {
            cp_async_wait_all();
            __syncthreads();
        }
    }
    if (!live) {
        return;
    }

    float* out = a.out + seg * a.out_seg_stride;
    for (uint32_t o = 0; o < NOCT; ++o) {
        for (int i = 0; i < 4; ++i) {
            const uint32_t tok = tok0 + o * 8u + 2u * tig + (i & 1);
            const uint32_t row = rt * 16u + grp + (i >= 2 ? 8u : 0u);
            if (tok < a.n_tok) {
                out[static_cast<uint64_t>(tok) * a.out_stride + row] = acc[o][i] * loopy_ld_act(a.scale + tok);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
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
};

// Fragment layout of the target's cache (mma = 1). It holds the same f16 values as the plain
// rows, placed where the tensor-core attention loads them with one 8-byte read per MMA:
//   K, key j: dims of every block of 16 in the order 0 1 8 9 2 3 10 11 4 5 12 13 6 7 14 15.
//   V, tile of 16 keys j / 16: [dim][16 keys], the keys of a dim in that same order.
__device__ __forceinline__ uint32_t frag16(uint32_t r) {
    return ((r & 7u) >> 1) * 4u + (r >> 3) * 2u + (r & 1u);
}

// One warp per (KV head, token): normalized, rotated K and raw V as f16 cache rows.
__global__ void __launch_bounds__(32) glm_kv_kernel(KvArgs a) {
    LOOPY_PDL_ENTRY();
    const uint32_t c = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t hd = a.head_dim;
    const uint32_t epl = hd / 32u;
    const uint32_t pos = loopy_ld_act(&a.st->pos0) + (a.tree != nullptr ? loopy_ld_act(&a.tree->depth[t]) : t);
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
            a.kv_k[krow + (e & ~15u) + frag16(e & 15u)] = __float2half_rn(k[j]);
            a.kv_v[vtile + e * 16u + vslot] = __float2half_rn(v[j]);
        }
        return;
    }
    for (uint32_t j = 0; j < epl; ++j) {
        a.kv_k[row + j] = __float2half_rn(k[j]);
        a.kv_v[row + j] = __float2half_rn(v[j]);
    }
}

// ---- tensor-core attention of the target ----

__device__ __forceinline__ void mma_f16(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    return static_cast<uint32_t>(__half_as_ushort(__float2half_rn(lo)))
        | (static_cast<uint32_t>(__half_as_ushort(__float2half_rn(hi))) << 16);
}

// x as an f16 high part and an f16 low part: hi + lo keeps about 22 bits of x.
__device__ __forceinline__ void split_h(float x, float& hi, float& lo) {
    hi = __half2float(__float2half_rn(x));
    lo = x - hi;
}

struct AttnMmaArgs {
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
    const __half* node_k;
    const __half* node_v;
};

constexpr uint32_t kAttnWarps = 8;
constexpr uint32_t kAttnQf = 8u * 32u * 4u;  // words of one Q fragment plane
constexpr size_t kAttnSmem = (2u * kAttnQf) * sizeof(uint32_t) + (16u * 128u + 2u * kAttnWarps * 16u) * sizeof(float);

// Extra shared memory of a tree pass: the two key tiles that hold the pass positions, K and V.
__host__ __forceinline__ size_t attn_tree_smem(uint32_t head_dim) {
    return 4u * 16u * head_dim * sizeof(__half);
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
template <int HD, bool STAGE>
__global__ void __launch_bounds__(256, STAGE ? 1 : 2) glm_attn_mma_kernel(AttnMmaArgs a) {
    extern __shared__ __align__(16) uint32_t smu[];
    uint32_t* qf = smu;                                              // [hi, lo][step][lane][4]
    float* tot = reinterpret_cast<float*>(smu + 2u * kAttnQf);       // [16][128]
    float* mrow = tot + 16u * 128u;                                  // [warp][16]
    float* lrow = mrow + kAttnWarps * 16u;                           // [warp][16]
    __half* sk = reinterpret_cast<__half*>(lrow + kAttnWarps * 16u); // tree: [32 keys][HD]
    __half* sv = sk + 32u * HD;                                      // tree: [2 tiles][HD][16]
    LOOPY_PDL_ENTRY();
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
    const bool tree = a.tree != nullptr;
    const uint32_t dep = tree ? loopy_ld_act(&a.tree->depth[t0]) : 0u;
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
        const uint32_t p = tree ? pos0 + dep : pos0 + t;
        first = a.window != 0u && p + 1u > a.window ? p + 1u - a.window : 0u;
        last = a.causal != 0u ? p : p_end;
    };
    uint32_t fa, la, fb, lb;
    range(grp, fa, la);
    range(grp + 8u, fb, lb);

    // The CTA's tiles, from the first key of its first token to the last key of its last.
    const uint32_t p_lo = tree ? pos0 + dep : pos0 + t0;
    const uint32_t kmin = a.window != 0u && p_lo + 1u > a.window ? p_lo + 1u - a.window : 0u;
    const uint32_t kmax = tree ? p_lo : (a.causal != 0u ? pos0 + t_hi : p_end);
    const uint32_t t_first = kmin / 16u;
    const uint32_t n_tiles = kmax / 16u - t_first + 1u;
    const uint32_t n_runs = a.n_slice * kAttnWarps;
    typedef unsigned long long u64;
    const uint64_t k_oct = static_cast<uint64_t>(8u) * a.n_kv_heads * hd;
    // Query fragments. Rows without a token stay zero.
    for (uint32_t i = threadIdx.x; i < 2u * kAttnQf; i += 256u) {
        qf[i] = 0u;
    }
    if (tree) {
        // Committed keys of the first tile; every other slot is zero.
        const uint32_t n_old = pos0 & 15u;
        const __half zero = __float2half_rn(0.0f);
        for (uint32_t i = threadIdx.x; i < 32u * HD; i += 256u) {
            const uint32_t lk = i / HD;
            const uint32_t e = i - lk * HD;
            sk[i] = lk < n_old
                ? loopy_ld_act(a.kv_k + (static_cast<uint64_t>(tile_sm * 16u + lk) * a.n_kv_heads + c) * hd + e)
                : zero;
        }
        for (uint32_t i = threadIdx.x; i < 32u * HD; i += 256u) {
            sv[i] = i < 16u * HD && frag16_inv(i & 15u) < n_old
                ? loopy_ld_act(a.kv_v + (static_cast<uint64_t>(tile_sm) * a.n_kv_heads + c) * hd * 16u + i)
                : zero;
        }
    }
    __syncthreads();
    if (tree) {
        // The token's ancestors and itself, each at the slot of its position.
        for (uint32_t i = threadIdx.x; i < (dep + 1u) * HD; i += 256u) {
            const uint32_t j = i / HD;
            const uint32_t e = i - j * HD;
            const uint32_t node = loopy_ld_act(&a.tree->anc[t0][j]);
            const uint64_t nrow = (static_cast<uint64_t>(node) * a.n_kv_heads + c) * hd;
            const uint32_t lk = (pos0 & 15u) + j;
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
        head_norm_rope(qv, epl, lane, hd, a.q_norm, a.eps, a.freq, tree ? pos0 + dep : pos0 + t, a.neox);
        for (uint32_t jj = 0; jj < epl; jj += 2u) {
            const uint32_t e = lane * epl + jj;
            const uint32_t er = e & 15u;
            const uint32_t slot = (((e >> 4) * 8u + (r & 7u)) * 4u + ((er & 7u) >> 1)) * 4u + (r >> 3) + 2u * (er >> 3);
            float h0, l0, h1, l1;
            split_h(qv[jj], h0, l0);
            split_h(qv[jj + 1u], h1, l1);
            qf[slot] = pack_h2(h0, h1);
            qf[kAttnQf + slot] = pack_h2(l0, l1);
        }
    }
    __syncthreads();

    // K of step `st`: keys grp (h = 0) and grp + 8 (h = 1) of the tile.
    const auto k_at = [&](uint32_t tile, uint32_t st, uint32_t h) -> u64 {
        if (tile >= tile_sm) {
            return *reinterpret_cast<const u64*>(sk + ((tile - tile_sm) * 16u + grp + h * 8u) * HD + tig * 4u + st * 16u);
        }
        const __half* k0 = a.kv_k + (static_cast<uint64_t>(tile * 16u + grp) * a.n_kv_heads + c) * hd + tig * 4u;
        return loopy_ld_act(reinterpret_cast<const u64*>(k0 + h * k_oct + st * 16u));
    };
    const auto load_k = [&](uint32_t tile, u64 k[HD / 16][2]) {
        for (uint32_t st = 0; st < n_step; ++st) {
            k[st][0] = k_at(tile, st, 0u);
            k[st][1] = k_at(tile, st, 1u);
        }
    };
    const auto load_v = [&](uint32_t tile, uint32_t oc) -> u64 {
        if (tile >= tile_sm) {
            return *reinterpret_cast<const u64*>(sv + (tile - tile_sm) * 16u * HD + grp * 16u + tig * 4u + oc * 128u);
        }
        const __half* vt = a.kv_v + (static_cast<uint64_t>(tile) * a.n_kv_heads + c) * hd * 16u + grp * 16u + tig * 4u;
        return loopy_ld_act(reinterpret_cast<const u64*>(vt + oc * 128u));
    };

    const uint32_t sl_end = min(a.n_slice, (blockIdx.z + 1u) * a.spc);
    for (uint32_t sl = blockIdx.z * a.spc; sl < sl_end; ++sl) {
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
            const uint4 al = *reinterpret_cast<const uint4*>(qf + kAttnQf + (st * 32u + lane) * 4u);
            const u64 b0 = STAGE ? kc[st][0] : k_at(tile, st, 0u);
            const u64 b1 = STAGE ? kc[st][1] : k_at(tile, st, 1u);
            mma_f16(sc[0], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b0), static_cast<uint32_t>(b0 >> 32));
            mma_f16(sc[1], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b1), static_cast<uint32_t>(b1 >> 32));
            mma_f16(sc[0], al.x, al.y, al.z, al.w, static_cast<uint32_t>(b0), static_cast<uint32_t>(b0 >> 32));
            mma_f16(sc[1], al.x, al.y, al.z, al.w, static_cast<uint32_t>(b1), static_cast<uint32_t>(b1 >> 32));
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
        for (uint32_t oc = 0; oc < n_oct; ++oc) {
            const u64 b = STAGE ? vv[oc] : load_v(tile, oc);
            mma_f16(o[oc], ph[0], ph[1], ph[2], ph[3], static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32));
            mma_f16(o[oc], pl[0], pl[1], pl[2], pl[3], static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32));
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

struct TreeCommitArgs {
    const GlmStep* st;
    const GlmTree* tree;
    const __half* node_k;
    const __half* node_v;
    __half* kv_k;
    __half* kv_v;
    uint32_t n_kv_heads;
    uint32_t head_dim;
};

// Cache rows of the accepted path of a tree pass: token keep[j] becomes position pos0 + j.
// One CTA per KV head.
__global__ void __launch_bounds__(256) glm_tree_commit_kernel(TreeCommitArgs a) {
    LOOPY_PDL_ENTRY();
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
        a.kv_k[(static_cast<uint64_t>(pos) * a.n_kv_heads + c) * hd + e] = loopy_ld_act(a.node_k + nrow + e);
        a.kv_v[(static_cast<uint64_t>(pos / 16u) * a.n_kv_heads + c) * hd * 16u + e * 16u + frag16(pos & 15u)] =
            loopy_ld_act(a.node_v + nrow + e);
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
            for (uint32_t i = threadIdx.x; i < a.stride; i += 1024u) {
                dst[i] = loopy_ld_act(src + i);
            }
        }
        __syncthreads();
    }
}

struct AttnMergeArgs {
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
__global__ void __launch_bounds__(256) glm_attn_merge_kernel(AttnMergeArgs a) {
    LOOPY_PDL_ENTRY();
    const uint32_t c = blockIdx.x;
    const uint32_t tg = blockIdx.y;
    const uint32_t hd = a.head_dim;
    const uint32_t n_oct = hd / 8u;
    const uint32_t group = a.n_heads / a.n_kv_heads;
    const uint32_t stride = attn_part_stride(hd);
    const float* part = a.part + (static_cast<uint64_t>(tg) * a.n_kv_heads + c) * a.n_slice * stride;
    for (uint32_t i = threadIdx.x; i < group * a.tpc * n_oct; i += 256u) {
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
        float r[8];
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
    const uint16_t* w; // bf16 [n_rows][k]
    const float* x;    // [n_tok][k]
    float* out;        // [n_tok][n_rows]
    uint32_t n_rows;
    uint32_t k;
    uint32_t n_tok;    // at most GLM_MAX_BLOCK
};

constexpr uint32_t kGemvWarps = 16;
constexpr uint32_t kGemvBatch = 6;

// out[t][r] = sum over k of w[r][k] x[t][k] on tensor cores: one CTA per 16 rows, every token
// at once, so the inputs are read once per 16 rows. The bf16 weights are the f16 A operand, an
// input is split in f16 hi + lo parts (about 22 bits). Each warp sums a contiguous run of
// 16-column steps and the partial sums are added in warp order. The kernel is all memory
// latency, so a warp asks for the operands of several steps at once. k is a multiple of 16.
__global__ void __launch_bounds__(kGemvWarps * 32) glm_gemv_bf16_kernel(GemvArgs a) {
    __shared__ float part[kGemvWarps][16][GLM_MAX_BLOCK];
    LOOPY_PDL_ENTRY();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t r0 = blockIdx.x * 16u;
    const uint32_t n_step = a.k / 16u;
    const uint32_t s0 = static_cast<uint32_t>(static_cast<uint64_t>(warp) * n_step / kGemvWarps);
    const uint32_t s1 = static_cast<uint32_t>(static_cast<uint64_t>(warp + 1u) * n_step / kGemvWarps);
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
    const uint32_t row = threadIdx.x >> 4;
    const uint32_t tok = threadIdx.x & 15u;
    if (threadIdx.x < 256u && r0 + row < a.n_rows && tok < a.n_tok) {
        float sum = part[0][row][tok];
        for (uint32_t ww = 1; ww < kGemvWarps; ++ww) {
            sum += part[ww][row][tok];
        }
        a.out[static_cast<uint64_t>(tok) * a.n_rows + r0 + row] = sum;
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

struct TopkArgs {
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
        a.cand[t * GLM_MAX_TOPK + threadIdx.x] = ckey[sel[threadIdx.x]];
        a.unary[t * GLM_MAX_TOPK + threadIdx.x] = v;
    }
}

struct SelectorArgs {
    const GlmStep* st;
    const uint32_t* cand;   // [n_slots][GLM_MAX_TOPK], slot s is block token s + 1
    const float* unary;     // [n_slots][GLM_MAX_TOPK]
    const float* gate;      // [n_slots][rank]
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
    const float* gate = a.gate + static_cast<uint64_t>(s) * a.rank;
    float acc = 0.0f;
    for (uint32_t r = 0; r < a.rank; ++r) {
        acc = fmaf(bf16_to_f32(__ldg(nx + r)), bf16_to_f32(__ldg(pv + r)) * loopy_ld_act(gate + r), acc);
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

bool gemm_tiled_on() {
    static const bool on = [] {
        const char* v = std::getenv("LOOPY_GLIMMER_TILED");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

// Largest pass that still takes glm_gemm_kernel (LOOPY_GLIMMER_TILED_MIN, 16 to 128).
uint32_t gemm_tiled_min() {
    static const uint32_t n = [] {
        const char* v = std::getenv("LOOPY_GLIMMER_TILED_MIN");
        const int x = v != nullptr ? atoi(v) : 16;
        return static_cast<uint32_t>(x < 16 ? 16 : (x > 128 ? 128 : x));
    }();
    return n;
}

struct Launcher {
    cudaStream_t stream = nullptr;
    bool pdl = true;
    bool act16 = false;
    // Passes of more than 16 tokens use glm_gemm_tiled_kernel (LOOPY_GLIMMER_TILED=0: never).
    bool tiled = gemm_tiled_on();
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

    cudaError_t vec(const VecArgs& a, uint32_t n_tok) const {
        if (tag == nullptr) {
            tag = "vec";
        }
        const uint32_t in_smem = a.wide != nullptr ? 0u : a.k;
        return run(glm_vec_kernel, dim3(n_tok), dim3(kVThreads), (kVWarps + in_smem) * sizeof(float), a);
    }

    // out[split][..][m.rows] = m . codes for tokens tok_off .. tok_off + n_tok of the buffers.
    cudaError_t gemm(const Mat& m, const ActBufs& b, uint32_t tok_off, uint32_t n_tok, float* out, uint64_t out_seg_stride) const {
        const char* label = tag != nullptr ? tag : "gemm";
        const auto args = [&](uint32_t off, uint32_t n) {
            GemmArgs a = {};
            a.tiles = m.tiles;
            a.codes = b.codes + static_cast<uint64_t>(tok_off + off) * b.code_stride;
            a.codes_hi = b.codes_hi != nullptr ? b.codes_hi + static_cast<uint64_t>(tok_off + off) * b.code_stride : nullptr;
            a.scale = b.scale + tok_off + off;
            a.gsum = b.gsum + static_cast<uint64_t>(tok_off + off) * b.gsum_stride;
            a.out = out + static_cast<uint64_t>(off) * m.rows;
            a.out_seg_stride = out_seg_stride;
            a.n_rt = m.n_rt;
            a.n_groups = m.n_groups;
            a.k_split = m.split;
            a.n_tok = n;
            a.code_stride = b.code_stride;
            a.gsum_stride = b.gsum_stride;
            a.out_stride = m.rows;
            return a;
        };
        if (!act16 && tiled && n_tok > gemm_tiled_min()) {
            const GemmArgs a = args(0u, n_tok);
            const uint32_t noct = n_tok <= 64u ? 8u : 16u;
            const dim3 tgrid((n_tok + 8u * noct - 1u) / (8u * noct), ((m.n_rt + 15u) / 16u) * m.split);
            tag = label;
            if (noct == 8u) {
                return run(glm_gemm_tiled_kernel<8>, tgrid, dim3(512), 2u * GLM_TILED_SLAB(8u), a);
            }
            return run(glm_gemm_tiled_kernel<16>, tgrid, dim3(512), 2u * GLM_TILED_SLAB(16u), a);
        }
        // glm_gemm_kernel takes up to 128 tokens.
        for (uint32_t off = 0; off < n_tok; off += 128u) {
            const uint32_t n = n_tok - off < 128u ? n_tok - off : 128u;
            GemmArgs a = args(off, n);
            const uint32_t ntg = n <= 8u ? 1u : (n <= 16u ? 2u : 4u);
            const uint32_t chunks = (n + 8u * ntg - 1u) / (8u * ntg);
            a.tcc = chunks;
            a.upc = 8u / chunks;
            const uint32_t units = m.n_rt * m.split;
            const dim3 grid((units + a.upc - 1u) / a.upc);
            const dim3 block(256);
            tag = label;
            if (act16) {
                switch (ntg) {
                    case 1: GLM_TRY(run(glm_gemm_kernel<1, 2>, grid, block, 0, a)); break;
                    case 2: GLM_TRY(run(glm_gemm_kernel<2, 2>, grid, block, 0, a)); break;
                    default: GLM_TRY(run(glm_gemm_kernel<4, 2>, grid, block, 0, a)); break;
                }
            } else {
                switch (ntg) {
                    case 1: GLM_TRY(run(glm_gemm_kernel<1, 1>, grid, block, 0, a)); break;
                    case 2: GLM_TRY(run(glm_gemm_kernel<2, 1>, grid, block, 0, a)); break;
                    default: GLM_TRY(run(glm_gemm_kernel<4, 1>, grid, block, 0, a)); break;
                }
            }
        }
        tag = nullptr;
        return cudaSuccess;
    }
};

// Attention slices of every (KV head, token group): LOOPY_GLIMMER_ATTN_SLICES, 1 to 16.
uint32_t attn_slices() {
    static const uint32_t n = [] {
        const char* v = std::getenv("LOOPY_GLIMMER_ATTN_SLICES");
        const int x = v != nullptr ? atoi(v) : 4;
        return static_cast<uint32_t>(x < 1 ? 1 : (x > 16 ? 16 : x));
    }();
    return n;
}

// Tokens per CTA of glm_attn_mma_kernel: its 16 rows hold whole groups of query heads.
uint32_t attn_tpc(uint32_t n_heads, uint32_t n_kv_heads) {
    const uint32_t group = n_heads / n_kv_heads;
    return group >= 16u ? 1u : 16u / group;
}

// `tpc` tokens share a CTA. The target passes 1: the runs of a token's keys must not depend
// on the tokens next to it in the pass.
cudaError_t launch_attn(const Launcher& ln, const char* tag, AttnMmaArgs at, uint32_t tpc, float* out, uint32_t gate_off) {
    at.tpc = tpc;
    at.n_slice = attn_slices();
    const uint32_t n_tg = (at.n_tok + at.tpc - 1u) / at.tpc;
    // As many CTAs as fit on the SMs at once; a pass with more of them than that takes the
    // kernel without staged loads, two CTAs to an SM.
    at.spc = 1u;
    while (at.spc < at.n_slice && at.n_kv_heads * n_tg * ((at.n_slice + at.spc - 1u) / at.spc) > ln.n_sm) {
        at.spc *= 2u;
    }
    const uint32_t nz = (at.n_slice + at.spc - 1u) / at.spc;
    const bool stage = at.n_kv_heads * n_tg * nz <= ln.n_sm;
    const dim3 grid(at.n_kv_heads, n_tg, nz);
    ln.tag = tag;
    if (at.tree != nullptr && tpc != 1u) {
        return cudaErrorInvalidValue;
    }
    const size_t smem = kAttnSmem + (at.tree != nullptr ? attn_tree_smem(at.head_dim) : 0u);
    if (at.head_dim == 64u) {
        GLM_TRY(stage ? ln.run(glm_attn_mma_kernel<64, true>, grid, dim3(256), smem, at)
                      : ln.run(glm_attn_mma_kernel<64, false>, grid, dim3(256), smem, at));
    } else {
        GLM_TRY(stage ? ln.run(glm_attn_mma_kernel<128, true>, grid, dim3(256), smem, at)
                      : ln.run(glm_attn_mma_kernel<128, false>, grid, dim3(256), smem, at));
    }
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
    return ln.run(glm_attn_merge_kernel, dim3(at.n_kv_heads, n_tg), dim3(256), 0, mg);
}

cudaError_t set_mat(Arena& arena, Mat& m, const uint8_t* tiles, uint64_t n_bytes, uint32_t rows, uint32_t cols, uint32_t want_rows, uint32_t want_cols, uint32_t split) {
    if (tiles == nullptr || rows != want_rows || cols != want_cols || rows % 16u != 0u || cols % 256u != 0u || m.tiles != nullptr) {
        return cudaErrorInvalidValue;
    }
    const uint64_t want = static_cast<uint64_t>(rows / 16u) * (cols / 256u) * kTile;
    if (n_bytes != want) {
        return cudaErrorInvalidValue;
    }
    GLM_TRY(arena.upload(&m.tiles, tiles, n_bytes));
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

struct Ctx {
    GlmDesc d = {};
    Arena arena;
    Launcher ln;
    bool use_graph = true;
    bool finalized = false;
    std::vector<Layer> layers;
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
    float* taps = nullptr;
    GlmStep* step = nullptr;
    GlmStep host_step = {};
    GlmTree* tree = nullptr;
    GlmTree host_tree = {};
    uint8_t tree_parent[GLM_MAX_TREE] = {};
    // Tokens of a tree pass that waits for loopy_glm_tree_commit, else 0.
    uint32_t tree_pending = 0;
    uint32_t seq_len = 0;
    uint32_t last_n = 0;
    uint32_t last_head = GLM_HEAD_NONE;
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

// All launches of one target pass of `n` tokens.
cudaError_t record_forward(Ctx* c, uint32_t n, uint32_t head_mode, bool tree = false) {
    const GlmDesc& d = c->d;
    const Launcher& ln = c->ln;
    const uint32_t q_dim = c->q_dim();
    const uint32_t kv_dim = c->kv_dim();
    const uint64_t mt = d.max_tok;
    const bool a16 = d.act16 != 0u;

    EmbedArgs e = {};
    e.st = c->step;
    e.embd = c->embd;
    e.out = c->x;
    e.row_bytes = c->embd_row_bytes;
    e.d = d.d;
    e.norm = 1;
    e.eps = d.eps;
    snprintf(ln.pass, sizeof(ln.pass), tree ? "R%03u" : "T%03u", n);
    ln.tag = "embed";
    GLM_TRY(ln.run(glm_embed_kernel, dim3(n), dim3(kVecThreads), (kVecWarps + d.d) * sizeof(float), e));

    for (uint32_t il = 0; il <= d.n_layers; ++il) {
        // Layer entry: finish the previous layer's FFN residual, tap, pre norm, quantize.
        VecArgs v = vec_base(c, c->act, d.d, a16);
        if (il == 0u) {
            v.res = c->x;
        } else {
            const Layer& pl = c->layers[il - 1u];
            v.res = c->f;
            v.raw = c->y_dn;
            v.raw_seg = pl.down.split;
            v.raw_seg_stride = mt * pl.down.rows;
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
            ln.tag = "vec_in";
            GLM_TRY(ln.vec(v, n));
            break;
        }
        const Layer& l = c->layers[il];
        v.gamma = l.attn_norm;
        ln.tag = "vec_in";
        GLM_TRY(ln.vec(v, n));

        ln.tag = "gemm_qkvg";
        GLM_TRY(ln.gemm(l.qkvg, c->act, 0, n, c->y_qkvg, mt * l.qkvg.rows));

        KvArgs kv = {};
        kv.st = c->step;
        kv.y = c->y_qkvg;
        kv.k_norm = l.k_norm;
        kv.freq = l.swa ? c->freq : nullptr;
        kv.kv_k = l.kv_k;
        kv.kv_v = l.kv_v;
        kv.y_seg_stride = mt * l.qkvg.rows;
        kv.y_seg = l.qkvg.split;
        kv.y_stride = l.qkvg.rows;
        kv.k_off = q_dim;
        kv.v_off = q_dim + kv_dim;
        kv.n_kv_heads = d.n_kv_heads;
        kv.head_dim = d.head_dim;
        kv.neox = 0;
        kv.mma = 1;
        kv.eps = d.eps;
        if (tree) {
            kv.tree = c->tree;
            kv.node_k = l.node_k;
            kv.node_v = l.node_v;
        }
        ln.tag = "kv";
        GLM_TRY(ln.run(glm_kv_kernel, dim3(d.n_kv_heads, n), dim3(32), 0, kv));

        AttnMmaArgs at = {};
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
        if (tree) {
            at.tree = c->tree;
            at.node_k = l.node_k;
            at.node_v = l.node_v;
        }
        GLM_TRY(launch_attn(ln, l.swa ? "attn_local" : "attn_global", at, 1u, c->attn_out, q_dim + 2u * kv_dim));

        // Gated attention output -> codes -> attn_output.
        VecArgs vq = vec_base(c, c->act, q_dim, a16);
        vq.res = c->attn_out;
        ln.tag = "vec_attn";
        GLM_TRY(ln.vec(vq, n));
        ln.tag = "gemm_o";
        GLM_TRY(ln.gemm(l.o, c->act, 0, n, c->y_o, mt * l.o.rows));

        // Post norm, residual, FFN pre norm.
        VecArgs vf = vec_base(c, c->act, d.d, a16);
        vf.res = c->x;
        vf.raw = c->y_o;
        vf.raw_seg = l.o.split;
        vf.raw_seg_stride = mt * l.o.rows;
        vf.raw_stride = l.o.rows;
        vf.post_gamma = l.post_attn;
        vf.x_out = c->f;
        vf.gamma = l.ffn_norm;
        ln.tag = "vec_ffn_in";
        GLM_TRY(ln.vec(vf, n));
        ln.tag = "gemm_gu";
        GLM_TRY(ln.gemm(l.gu, c->act, 0, n, c->y_gu, mt * l.gu.rows));

        VecArgs vs = vec_base(c, c->act, d.ff, a16);
        vs.mode = 1;
        vs.raw = c->y_gu;
        vs.raw_seg = l.gu.split;
        vs.raw_seg_stride = mt * l.gu.rows;
        vs.raw_stride = l.gu.rows;
        ln.tag = "vec_swiglu";
        GLM_TRY(ln.vec(vs, n));
        ln.tag = "gemm_down";
        GLM_TRY(ln.gemm(l.down, c->act, 0, n, c->y_dn, mt * l.down.rows));
    }

    if (head_mode == GLM_HEAD_NONE) {
        return cudaSuccess;
    }
    const uint32_t off = head_mode == GLM_HEAD_LAST ? n - 1u : 0u;
    const uint32_t hn = head_mode == GLM_HEAD_LAST ? 1u : n;
    ln.tag = "gemm_head";
    GLM_TRY(ln.gemm(c->head, c->act, off, hn, c->y_head, mt * c->head.rows));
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

// Commits the accepted path of the last tree pass: cache rows of every layer and the tap rows.
cudaError_t record_tree_commit(Ctx* c) {
    const GlmDesc& d = c->d;
    const Launcher& ln = c->ln;
    snprintf(ln.pass, sizeof(ln.pass), "C%03u", 0u);
    for (const Layer& l : c->layers) {
        TreeCommitArgs a = {};
        a.st = c->step;
        a.tree = c->tree;
        a.node_k = l.node_k;
        a.node_v = l.node_v;
        a.kv_k = l.kv_k;
        a.kv_v = l.kv_v;
        a.n_kv_heads = d.n_kv_heads;
        a.head_dim = d.head_dim;
        ln.tag = "tree_commit";
        GLM_TRY(ln.run(glm_tree_commit_kernel, dim3(d.n_kv_heads), dim3(256), 0, a));
    }
    if (d.n_taps != 0u) {
        TreeRowsArgs r = {};
        r.tree = c->tree;
        r.rows = c->taps;
        r.stride = d.n_taps * d.d;
        ln.tag = "tree_taps";
        GLM_TRY(ln.run(glm_tree_rows_kernel, dim3(1), dim3(1024), 0, r));
    }
    return cudaSuccess;
}

// ---- drafter ----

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
    __half* ctx_k = nullptr;
    __half* ctx_v = nullptr;
};

struct Dfl {
    GlmDflDesc d = {};
    Ctx* target = nullptr;
    Arena arena;
    Launcher ln;
    bool finalized = false;
    std::vector<DflLayer> layers;
    Mat fc, kv_all;
    float* enc_norm = nullptr;
    float* out_norm = nullptr;
    float* wide = nullptr;  // [max_tok][n_taps * d] vector kernel working values
    uint32_t smem_max = kVecSmemMax;  // longest vector kept in shared memory
    uint16_t* sel_hidden = nullptr;
    uint16_t* sel_prev = nullptr;
    uint16_t* sel_next = nullptr;
    float* freq = nullptr;  // rotate-half RoPE frequencies [head_dim / 2]
    ActBufs act;
    float* x = nullptr;
    float* f = nullptr;
    float* hbuf_a = nullptr;
    float* hbuf_b = nullptr;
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
    uint32_t* cand = nullptr;
    float* unary = nullptr;
    float* scores = nullptr;
    GlmStep* step = nullptr;
    GlmStep host_step = {};
    uint32_t n_ctx = 0;
    uint32_t max_tok = 0;   // largest inject pass (the target's max_tok)
    uint32_t last_block = 0;
    // Host copy of the last draft's candidates and selector scores, device layout.
    uint32_t host_cand[GLM_MAX_BLOCK * GLM_MAX_TOPK] = {};
    float host_scores[GLM_MAX_BLOCK * GLM_MAX_TOPK * GLM_MAX_TOPK] = {};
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

// Context rows of the first `n` tokens of the target's last pass.
cudaError_t record_inject(Dfl* f, uint32_t n) {
    const GlmDflDesc& d = f->d;
    const Launcher& ln = f->ln;
    snprintf(ln.pass, sizeof(ln.pass), "I%03u", n);
    const uint64_t mt = f->max_tok;
    const uint32_t fc_in = d.n_taps * d.d;

    VecArgs v = dfl_vec(f, fc_in);
    v.res = f->target->taps;
    GLM_TRY(ln.vec(v, n));
    GLM_TRY(ln.gemm(f->fc, f->act, 0, n, f->y_fc, mt * f->fc.rows));

    VecArgs g = dfl_vec(f, d.d);
    g.raw = f->y_fc;
    g.raw_seg = f->fc.split;
    g.raw_seg_stride = mt * f->fc.rows;
    g.raw_stride = f->fc.rows;
    g.gamma = f->enc_norm;
    GLM_TRY(ln.vec(g, n));
    GLM_TRY(ln.gemm(f->kv_all, f->act, 0, n, f->y_kv, mt * f->kv_all.rows));

    const uint32_t kv_dim = f->kv_dim();
    for (uint32_t il = 0; il < d.n_layers; ++il) {
        const KvArgs kv = dfl_kv(f, f->layers[il], f->y_kv, f->kv_all, il * 2u * kv_dim, il * 2u * kv_dim + kv_dim);
        GLM_TRY(ln.run(glm_kv_kernel, dim3(d.n_kv_heads, n), dim3(32), 0, kv));
    }
    return cudaSuccess;
}

// One draft pass over a block of `nb` tokens, up to the selector scores.
cudaError_t record_draft(Dfl* f, uint32_t nb) {
    const GlmDflDesc& d = f->d;
    const Launcher& ln = f->ln;
    snprintf(ln.pass, sizeof(ln.pass), "D%03u", nb);
    const Ctx* tg = f->target;
    const uint64_t mt = f->max_tok;
    const uint32_t q_dim = f->q_dim();
    const uint32_t kv_dim = f->kv_dim();
    const uint32_t proj = f->proj();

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
    h0.codes = nullptr;
    h0.res = f->x;
    h0.gamma = f->layers[0].attn_norm;
    h0.h_out = f->hbuf_a;
    GLM_TRY(ln.vec(h0, nb));

    for (uint32_t il = 0; il < d.n_layers; ++il) {
        const DflLayer& l = f->layers[il];
        GemvArgs pa = {};
        pa.w = l.attn_conv_proj;
        pa.x = f->hbuf_a;
        pa.out = f->dyn_a;
        pa.n_rows = proj;
        pa.k = d.d;
        pa.n_tok = nb;
        ln.tag = "gemv";
        GLM_TRY(ln.run(glm_gemv_bf16_kernel, dim3((proj + 15u) / 16u), dim3(kGemvWarps * 32u), 0, pa));

        VecArgs ci = dfl_vec(f, d.d);
        ci.raw = f->hbuf_a;
        ci.raw_stride = d.d;
        dfl_conv(f, ci, f->dyn_a, l.attn_conv_base, 0);
        GLM_TRY(ln.vec(ci, nb));
        ln.tag = "gemm_qkv";
        GLM_TRY(ln.gemm(l.qkv, f->act, 0, nb, f->y_qkv, mt * l.qkv.rows));

        const KvArgs kv = dfl_kv(f, l, f->y_qkv, l.qkv, q_dim, q_dim + kv_dim);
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
        GLM_TRY(launch_attn(ln, "attn", at, attn_tpc(d.n_heads, d.n_kv_heads), f->attn_out, kNone));

        VecArgs vq = dfl_vec(f, q_dim);
        vq.res = f->attn_out;
        GLM_TRY(ln.vec(vq, nb));
        ln.tag = "gemm_o";
        GLM_TRY(ln.gemm(l.o, f->act, 0, nb, f->y_o, mt * l.o.rows));

        // f = x + conv(attn_output), FFN pre norm.
        VecArgs co = dfl_vec(f, d.d);
        co.codes = nullptr;
        co.res = f->x;
        co.raw = f->y_o;
        co.raw_seg = l.o.split;
        co.raw_seg_stride = mt * l.o.rows;
        co.raw_stride = l.o.rows;
        dfl_conv(f, co, f->dyn_a, l.attn_conv_base, 1);
        co.x_out = f->f;
        co.gamma = l.ffn_norm;
        co.h_out = f->hbuf_b;
        GLM_TRY(ln.vec(co, nb));

        GemvArgs pf = pa;
        pf.w = l.ffn_conv_proj;
        pf.x = f->hbuf_b;
        pf.out = f->dyn_f;
        ln.tag = "gemv";
        GLM_TRY(ln.run(glm_gemv_bf16_kernel, dim3((proj + 15u) / 16u), dim3(kGemvWarps * 32u), 0, pf));

        VecArgs fi = dfl_vec(f, d.d);
        fi.raw = f->hbuf_b;
        fi.raw_stride = d.d;
        dfl_conv(f, fi, f->dyn_f, l.ffn_conv_base, 0);
        GLM_TRY(ln.vec(fi, nb));
        ln.tag = "gemm_gu";
        GLM_TRY(ln.gemm(l.gu, f->act, 0, nb, f->y_gu, mt * l.gu.rows));

        VecArgs vs = dfl_vec(f, d.ff);
        vs.mode = 1;
        vs.raw = f->y_gu;
        vs.raw_seg = l.gu.split;
        vs.raw_seg_stride = mt * l.gu.rows;
        vs.raw_stride = l.gu.rows;
        GLM_TRY(ln.vec(vs, nb));
        ln.tag = "gemm_down";
        GLM_TRY(ln.gemm(l.down, f->act, 0, nb, f->y_dn, mt * l.down.rows));

        // x = f + conv(ffn_down), then the next layer's pre norm or the final norm.
        const bool last = il + 1u == d.n_layers;
        VecArgs fo = dfl_vec(f, d.d);
        fo.res = f->f;
        fo.raw = f->y_dn;
        fo.raw_seg = l.down.split;
        fo.raw_seg_stride = mt * l.down.rows;
        fo.raw_stride = l.down.rows;
        dfl_conv(f, fo, f->dyn_f, l.ffn_conv_base, 1);
        fo.x_out = f->x;
        if (last) {
            fo.gamma = f->out_norm;
            fo.h_out = f->hidden;
        } else {
            fo.codes = nullptr;
            fo.gamma = f->layers[il + 1u].attn_norm;
            fo.h_out = f->hbuf_a;
        }
        GLM_TRY(ln.vec(fo, nb));
    }

    // Shared LM head on slots 1.., candidates, selector.
    const uint32_t ns = nb - 1u;
    ln.tag = "gemm_head";
    GLM_TRY(ln.gemm(tg->head, f->act, 1, ns, f->y_head, static_cast<uint64_t>(GLM_MAX_BLOCK) * tg->head.rows));
    const bool post = d.softcap_post != 0u;
    TopkArgs tk = {};
    tk.y = f->y_head;
    tk.cand = f->cand;
    tk.unary = f->unary;
    tk.n_rows = tg->d.vocab;
    tk.y_stride = tg->head.rows;
    tk.top_k = d.top_k;
    tk.logit_scale = d.logit_scale;
    tk.softcap = post ? 0.0f : d.softcap;
    const uint32_t bucket = (tg->d.vocab + 1023u) / 1024u;
    const size_t tk_smem = (96u + 2u * GLM_MAX_TOPK + 2048u + 2u * d.top_k * bucket) * sizeof(uint32_t);
    ln.tag = "topk";
    GLM_TRY(ln.run(glm_topk_kernel, dim3(ns), dim3(1024), tk_smem, tk));

    GemvArgs sg = {};
    sg.w = f->sel_hidden;
    sg.x = f->hidden + d.d;
    sg.out = f->gate;
    sg.n_rows = d.rank;
    sg.k = d.d;
    sg.n_tok = ns;
    ln.tag = "gemv";
    GLM_TRY(ln.run(glm_gemv_bf16_kernel, dim3((d.rank + 15u) / 16u), dim3(kGemvWarps * 32u), 0, sg));

    SelectorArgs se = {};
    se.st = f->step;
    se.cand = f->cand;
    se.unary = f->unary;
    se.gate = f->gate;
    se.prev = f->sel_prev;
    se.next = f->sel_next;
    se.scores = f->scores;
    se.rank = d.rank;
    se.top_k = d.top_k;
    se.softcap = post ? d.softcap : 0.0f;
    ln.tag = "selector";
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
    if (desc == nullptr || layer_is_swa == nullptr || out_handle == nullptr) {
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
    c->layers.resize(d.n_layers);
    for (uint32_t i = 0; i < d.n_layers; ++i) {
        c->layers[i].swa = layer_is_swa[i] != 0;
    }
    c->use_graph = (d.flags & GLM_FLAG_GRAPH) != 0u;
    c->ln.pdl = (d.flags & GLM_FLAG_PDL) != 0u;
    c->ln.act16 = d.act16 != 0u;
    const cudaError_t e = cudaStreamCreate(&c->ln.stream);
    if (e != cudaSuccess) {
        delete c;
        return e;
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
    static const uint32_t kDefaultSplit[5] = {4, 4, 2, 6, 1};
    static const char* const kEnv[5] = {
        "LOOPY_GLIMMER_SPLIT_QKVG", "LOOPY_GLIMMER_SPLIT_O", "LOOPY_GLIMMER_SPLIT_GU",
        "LOOPY_GLIMMER_SPLIT_DOWN", "LOOPY_GLIMMER_SPLIT_HEAD",
    };
    const uint32_t split = env_u32(kEnv[slot], d.split[slot] != 0u ? d.split[slot] : kDefaultSplit[slot]);
    switch (slot) {
        case GLM_MAT_QKVG:
            return set_mat(c->arena, c->layers[layer].qkvg, tiles, n_bytes, n_rows, n_cols, c->qkvg_rows(), d.d, split);
        case GLM_MAT_O:
            return set_mat(c->arena, c->layers[layer].o, tiles, n_bytes, n_rows, n_cols, d.d, c->q_dim(), split);
        case GLM_MAT_GU:
            return set_mat(c->arena, c->layers[layer].gu, tiles, n_bytes, n_rows, n_cols, 2u * d.ff, d.d, split);
        case GLM_MAT_DOWN:
            return set_mat(c->arena, c->layers[layer].down, tiles, n_bytes, n_rows, n_cols, d.d, d.ff, split);
        default:
            return set_mat(c->arena, c->head, tiles, n_bytes, n_rows, n_cols, d.vocab, d.d, split);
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
    c->act.code_stride = kmax;
    c->act.gsum_stride = kmax / 256u;
    GLM_TRY(ar.alloc(&c->act.codes, mt * kmax));
    if (d.act16 != 0u) {
        GLM_TRY(ar.alloc(&c->act.codes_hi, mt * kmax));
    }
    GLM_TRY(ar.alloc(&c->act.scale, mt));
    GLM_TRY(ar.alloc(&c->act.gsum, mt * (kmax / 256u)));
    GLM_TRY(ar.alloc(&c->x, mt * d.d));
    GLM_TRY(ar.alloc(&c->f, mt * d.d));
    GLM_TRY(ar.alloc(&c->hidden, mt * d.d));
    GLM_TRY(ar.alloc(&c->attn_out, mt * q_dim));
    GLM_TRY(ar.alloc(&c->attn_part, mt * d.n_kv_heads * attn_slices() * attn_part_stride(d.head_dim)));
    uint32_t s_qkvg = 1, s_o = 1, s_gu = 1, s_dn = 1;
    for (const Layer& l : c->layers) {
        if (l.qkvg.split > s_qkvg) s_qkvg = l.qkvg.split;
        if (l.o.split > s_o) s_o = l.o.split;
        if (l.gu.split > s_gu) s_gu = l.gu.split;
        if (l.down.split > s_dn) s_dn = l.down.split;
    }
    GLM_TRY(ar.alloc(&c->y_qkvg, s_qkvg * mt * c->qkvg_rows()));
    GLM_TRY(ar.alloc(&c->y_o, s_o * mt * d.d));
    GLM_TRY(ar.alloc(&c->y_gu, s_gu * mt * 2u * d.ff));
    GLM_TRY(ar.alloc(&c->y_dn, s_dn * mt * d.d));
    GLM_TRY(ar.alloc(&c->y_head, static_cast<uint64_t>(c->head.split) * mt * d.vocab));
    GLM_TRY(ar.alloc(&c->taps, mt * (d.n_taps == 0 ? 1u : d.n_taps) * d.d));
    GLM_TRY(ar.alloc(&c->step, 1));
    GLM_TRY(ar.alloc(&c->tree, 1));
    for (Layer& l : c->layers) {
        GLM_TRY(ar.alloc(&l.node_k, static_cast<uint64_t>(GLM_MAX_TREE) * kv_dim));
        GLM_TRY(ar.alloc(&l.node_v, static_cast<uint64_t>(GLM_MAX_TREE) * kv_dim));
    }
    for (Layer& l : c->layers) {
        // Whole tiles of 16 keys, zeroed: the attention reads a tile's unused keys and
        // multiplies them by zero.
        const uint64_t cap16 = (static_cast<uint64_t>(d.kv_cap) + 15u) / 16u * 16u;
        GLM_TRY(ar.alloc(&l.kv_k, cap16 * kv_dim));
        GLM_TRY(ar.alloc(&l.kv_v, cap16 * kv_dim));
        GLM_TRY(cudaMemset(l.kv_k, 0, cap16 * kv_dim * sizeof(__half)));
        GLM_TRY(cudaMemset(l.kv_v, 0, cap16 * kv_dim * sizeof(__half)));
    }
    GLM_TRY(allow_smem(reinterpret_cast<const void*>(glm_vec_kernel), (kVWarps + kmax) * sizeof(float)));
    GLM_TRY(allow_smem(reinterpret_cast<const void*>(glm_gemm_tiled_kernel<16>), 2u * GLM_TILED_SLAB(16u)));
    c->finalized = true;
    return cudaSuccess;
}

int32_t loopy_glm_seq_len(uint64_t handle, uint32_t* out) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || out == nullptr) {
        return cudaErrorInvalidValue;
    }
    *out = c->seq_len;
    return cudaSuccess;
}

int32_t loopy_glm_truncate(uint64_t handle, uint32_t len) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (len < c->seq_len) {
        c->seq_len = len;
    }
    return cudaSuccess;
}

int32_t loopy_glm_forward(
    uint64_t handle, const uint32_t* tokens, uint32_t n, uint32_t head_mode, uint32_t* out_tok,
    float* out_val
) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || !c->finalized || tokens == nullptr || n == 0 || n > c->d.max_tok
        || head_mode > GLM_HEAD_LAST || static_cast<uint64_t>(c->seq_len) + n > c->d.kv_cap) {
        return cudaErrorInvalidValue;
    }
    for (uint32_t i = 0; i < n; ++i) {
        if (tokens[i] >= c->d.vocab) {
            return cudaErrorInvalidValue;
        }
    }
    const cudaStream_t s = c->ln.stream;
    c->host_step.pos0 = c->seq_len;
    c->host_step.n_tok = n;
    memcpy(c->host_step.tok, tokens, n * sizeof(uint32_t));
    GLM_TRY(cudaMemcpyAsync(c->step, &c->host_step, offsetof(GlmStep, out_tok), cudaMemcpyHostToDevice, s));
    const uint64_t key = static_cast<uint64_t>(n) | (static_cast<uint64_t>(head_mode) << 32);
    GLM_TRY(run_pass(s, c->use_graph, c->graphs, key, [&] { return record_forward(c, n, head_mode); }));
    const uint32_t hn = head_mode == GLM_HEAD_NONE ? 0u : (head_mode == GLM_HEAD_LAST ? 1u : n);
    if (hn != 0u) {
        GLM_TRY(cudaMemcpyAsync(c->host_step.out_tok, c->step->out_tok, hn * sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
        GLM_TRY(cudaMemcpyAsync(c->host_step.out_val, c->step->out_val, hn * sizeof(float), cudaMemcpyDeviceToHost, s));
    }
    GLM_TRY(cudaStreamSynchronize(s));
    if (out_tok != nullptr) {
        memcpy(out_tok, c->host_step.out_tok, hn * sizeof(uint32_t));
    }
    if (out_val != nullptr) {
        memcpy(out_val, c->host_step.out_val, hn * sizeof(float));
    }
    c->seq_len += n;
    c->last_n = n;
    c->last_head = head_mode;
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
    GlmTree& tr = c->host_tree;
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
    c->host_step.pos0 = c->seq_len;
    c->host_step.n_tok = n;
    memcpy(c->host_step.tok, tokens, n * sizeof(uint32_t));
    GLM_TRY(cudaMemcpyAsync(c->step, &c->host_step, offsetof(GlmStep, out_tok), cudaMemcpyHostToDevice, s));
    GLM_TRY(cudaMemcpyAsync(c->tree, &tr, sizeof(GlmTree), cudaMemcpyHostToDevice, s));
    const uint64_t key = static_cast<uint64_t>(n) | (static_cast<uint64_t>(GLM_HEAD_ALL) << 32) | (1ull << 40);
    GLM_TRY(run_pass(s, c->use_graph, c->graphs, key, [&] { return record_forward(c, n, GLM_HEAD_ALL, true); }));
    GLM_TRY(cudaMemcpyAsync(c->host_step.out_tok, c->step->out_tok, n * sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
    GLM_TRY(cudaMemcpyAsync(c->host_step.out_val, c->step->out_val, n * sizeof(float), cudaMemcpyDeviceToHost, s));
    GLM_TRY(cudaStreamSynchronize(s));
    memcpy(out_tok, c->host_step.out_tok, n * sizeof(uint32_t));
    if (out_val != nullptr) {
        memcpy(out_val, c->host_step.out_val, n * sizeof(float));
    }
    c->last_n = n;
    c->last_head = GLM_HEAD_ALL;
    c->tree_pending = n;
    return cudaSuccess;
}

int32_t loopy_glm_tree_commit(uint64_t handle, const uint32_t* keep, uint32_t n_keep) {
    Ctx* c = as_ctx(handle);
    if (c == nullptr || keep == nullptr || c->tree_pending == 0u || n_keep == 0u || n_keep > kTreeDepth
        || keep[0] != 0u) {
        return cudaErrorInvalidValue;
    }
    GlmTree& tr = c->host_tree;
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
    c->tree_pending = 0;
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
    f->ln.act16 = d.act16 != 0u;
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
    destroy_graphs(f->graphs);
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
    static const uint32_t kDefaultSplit[6] = {8, 2, 4, 4, 2, 8};
    const uint32_t split = d.split[slot] != 0u ? d.split[slot] : kDefaultSplit[slot];
    const uint32_t q_dim = f->q_dim();
    const uint32_t kv_dim = f->kv_dim();
    switch (slot) {
        case GLM_DFL_MAT_FC:
            return set_mat(f->arena, f->fc, tiles, n_bytes, n_rows, n_cols, d.d, d.n_taps * d.d, split);
        case GLM_DFL_MAT_KV_ALL:
            return set_mat(f->arena, f->kv_all, tiles, n_bytes, n_rows, n_cols, d.n_layers * 2u * kv_dim, d.d, split);
        case GLM_DFL_MAT_QKV:
            return set_mat(f->arena, f->layers[layer].qkv, tiles, n_bytes, n_rows, n_cols, q_dim + 2u * kv_dim, d.d, split);
        case GLM_DFL_MAT_O:
            return set_mat(f->arena, f->layers[layer].o, tiles, n_bytes, n_rows, n_cols, d.d, q_dim, split);
        case GLM_DFL_MAT_GU:
            return set_mat(f->arena, f->layers[layer].gu, tiles, n_bytes, n_rows, n_cols, 2u * d.ff, d.d, split);
        default:
            return set_mat(f->arena, f->layers[layer].down, tiles, n_bytes, n_rows, n_cols, d.d, d.ff, split);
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
    f->act.code_stride = kmax;
    f->act.gsum_stride = kmax / 256u;
    GLM_TRY(ar.alloc(&f->act.codes, mt * kmax));
    if (d.act16 != 0u) {
        GLM_TRY(ar.alloc(&f->act.codes_hi, mt * kmax));
    }
    GLM_TRY(ar.alloc(&f->act.scale, mt));
    GLM_TRY(ar.alloc(&f->act.gsum, mt * (kmax / 256u)));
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
    GLM_TRY(ar.alloc(&f->hidden, nb * d.d));
    GLM_TRY(ar.alloc(&f->dyn_a, nb * f->proj()));
    GLM_TRY(ar.alloc(&f->dyn_f, nb * f->proj()));
    GLM_TRY(ar.alloc(&f->attn_out, nb * q_dim));
    {
        const uint64_t n_tg = (nb + attn_tpc(d.n_heads, d.n_kv_heads) - 1u) / attn_tpc(d.n_heads, d.n_kv_heads);
        GLM_TRY(ar.alloc(&f->attn_part, n_tg * d.n_kv_heads * attn_slices() * attn_part_stride(d.head_dim)));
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
    GLM_TRY(ar.alloc(&f->gate, nb * d.rank));
    GLM_TRY(ar.alloc(&f->cand, nb * GLM_MAX_TOPK));
    GLM_TRY(ar.alloc(&f->unary, nb * GLM_MAX_TOPK));
    GLM_TRY(ar.alloc(&f->scores, nb * GLM_MAX_TOPK * GLM_MAX_TOPK));
    GLM_TRY(ar.alloc(&f->step, 1));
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
    }
    return cudaSuccess;
}

int32_t loopy_glm_dfl_inject(uint64_t handle, uint32_t n) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr || !f->finalized || n == 0 || n > f->target->last_n
        || static_cast<uint64_t>(f->n_ctx) + n + GLM_MAX_BLOCK > f->d.ctx_cap) {
        return cudaErrorInvalidValue;
    }
    const cudaStream_t s = f->ln.stream;
    f->host_step.pos0 = f->n_ctx;
    f->host_step.n_tok = n;
    GLM_TRY(cudaMemcpyAsync(f->step, &f->host_step, 2u * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
    GLM_TRY(run_pass(s, f->target->use_graph, f->graphs, static_cast<uint64_t>(n), [&] { return record_inject(f, n); }));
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
        memcpy(cand + i * top_k, f->host_cand + i * GLM_MAX_TOPK, top_k * sizeof(uint32_t));
        memcpy(scores + static_cast<size_t>(i) * top_k * top_k,
               f->host_scores + static_cast<size_t>(i) * GLM_MAX_TOPK * GLM_MAX_TOPK, static_cast<size_t>(top_k) * top_k * sizeof(float));
    }
    return cudaSuccess;
}

int32_t loopy_glm_dfl_draft(
    uint64_t handle, uint32_t anchor, uint32_t n_block, float p_min, uint32_t* out_tok,
    float* out_conf, uint32_t* n_out
) {
    Dfl* f = as_dfl(handle);
    if (f == nullptr || !f->finalized || out_tok == nullptr || n_out == nullptr || n_block < 2u
        || n_block > f->d.block_size || anchor >= f->target->d.vocab) {
        return cudaErrorInvalidValue;
    }
    const cudaStream_t s = f->ln.stream;
    const uint32_t ns = n_block - 1u;
    const uint32_t top_k = f->d.top_k;
    f->host_step.pos0 = f->n_ctx;
    f->host_step.n_tok = n_block;
    f->host_step.tok[0] = anchor;
    for (uint32_t i = 1; i < n_block; ++i) {
        f->host_step.tok[i] = f->d.mask_token;
    }
    GLM_TRY(cudaMemcpyAsync(f->step, &f->host_step, offsetof(GlmStep, out_tok), cudaMemcpyHostToDevice, s));
    const uint64_t key = (1ull << 32) | n_block;
    GLM_TRY(run_pass(s, f->target->use_graph, f->graphs, key, [&] { return record_draft(f, n_block); }));
    uint32_t* cand = f->host_cand;
    float* scores = f->host_scores;
    GLM_TRY(cudaMemcpyAsync(cand, f->cand, ns * GLM_MAX_TOPK * sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
    GLM_TRY(cudaMemcpyAsync(scores, f->scores, static_cast<size_t>(ns) * GLM_MAX_TOPK * GLM_MAX_TOPK * sizeof(float), cudaMemcpyDeviceToHost, s));
    GLM_TRY(cudaStreamSynchronize(s));
    f->last_block = n_block;

    // Greedy walk: each slot takes its best candidate given the one chosen before it.
    uint32_t pred = 0;
    uint32_t count = 0;
    for (uint32_t i = 0; i < ns; ++i) {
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

}  // extern "C"
