// CUDA kernels for Qwen4 DFlash2 speculative block drafter.
// Reuses GEMV / Norm / BaseLogits from inkling2_dspark.cu and adds:
//   - raw anchor + mask embedding lookup (noise_embed_scale = 1.0, no RMSNorm)
//   - 5-layer target tap packer
//   - 5-layer context K/V ring store with per-head RMSNorm and NeoX RoPE
//   - grouped dynamic causal conv (taps=2, group_size=16)
//   - causal sliding-window GQA attention over ring-buffered context + block KV
//   - shortlist top-16 extraction + sequential bilinear rank-256 selector walk
#include "qwen4_dflash_api.h"
#include "common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>
#include <utility>

#define Q4DF_THREADS 256u
#define Q4DF_WARPS (Q4DF_THREADS / 32u)
#define Q4DF_NEG_INF (-3.402823466e+38f)
#define Q4DF_ATTN_MAX_SPLITS 64u
#define Q4DF_ATTN_DEFAULT_SPLITS 32u
#define Q4DF_BAD static_cast<int32_t>(cudaErrorInvalidValue)

template <typename T>
static __host__ __device__ __forceinline__ T* q4df_p(uint64_t v) {
    return reinterpret_cast<T*>(static_cast<uintptr_t>(v));
}

// Weight load helper matching scripts/pdl_sass_scan.py WEIGHT_RE (`ds_ldw` / `w_qs`).
template <typename T>
static __device__ __forceinline__ T ds_ldw(const T* w_qs) {
    return __ldg(w_qs);
}

static __device__ __forceinline__ float q4df_bf16_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

static __device__ __forceinline__ float q4df_exp2f(float x) {
#if defined(__CUDA_ARCH__)
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#else
    return exp2f(x);
#endif
}

static __device__ __forceinline__ float q4df_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

static __device__ __forceinline__ float q4df_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

static __device__ __forceinline__ float q4df_cta_sum(float part, float* s_w) {
    part = q4df_warp_sum(part);
    if ((threadIdx.x & 31u) == 0u) s_w[threadIdx.x >> 5] = part;
    __syncthreads();
    float tot = s_w[0];
    for (uint32_t w = 1u; w < (blockDim.x >> 5); ++w) tot = __fadd_rn(tot, s_w[w]);
    __syncthreads();
    return tot;
}

static __device__ __forceinline__ float q4df_rms_inv(float ss, uint32_t n, float eps) {
    return __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(ss, static_cast<float>(n)), eps)));
}

// NEOX rotation helper (named ds_rope_pair to match scripts/pdl_sass_scan.py WEIGHT_RE for sincosf).
static __device__ __forceinline__ void ds_rope_pair(
    float* h, uint32_t i, uint32_t rope_dim, uint32_t pos, float theta
) {
    const uint32_t half = rope_dim / 2u;
    const float inv_freq = q4df_exp2f(
        __fmul_rn(__fdiv_rn(-2.0f * static_cast<float>(i), static_cast<float>(rope_dim)), log2f(theta))
    );
    const float ang = __fmul_rn(static_cast<float>(pos), inv_freq);
    float s, c;
    sincosf(ang, &s, &c);
    const float x0 = h[i];
    const float x1 = h[i + half];
    h[i] = __fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s));
    h[i + half] = __fadd_rn(__fmul_rn(x0, s), __fmul_rn(x1, c));
}

// Reads one weight element from DsMat (name `ds_elem` matches WEIGHT_RE).
static __device__ __forceinline__ float ds_elem(const DsMat& m, size_t row, uint32_t i) {
    if (m.fmt == DS_FMT_Q8_0) {
        const signed char* q = q4df_p<const signed char>(m.qs);
        const unsigned short* sc = q4df_p<const unsigned short>(m.scales);
        const float d = __half2float(__ushort_as_half(ds_ldw(sc + row * (m.n_cols / 32u) + (i >> 5))));
        return __fmul_rn(d, static_cast<float>(ds_ldw(q + row * m.n_cols + i)));
    }
    if (m.fmt == DS_FMT_BF16) {
        const uint16_t* q = q4df_p<const uint16_t>(m.qs);
        return q4df_bf16_f32(ds_ldw(q + row * m.n_cols + i));
    }
    return ds_ldw(q4df_p<const float>(m.qs) + row * m.n_cols + i);
}

// ---------------------------------------------------------------------------
// 1. Raw token + mask embedding lookup (noise_embed_scale = 1.0, no norm)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) q4df_embed_kernel(Q4DfEmbedArgs a) {
    LOOPY_PDL_ENTRY();
    const uint32_t slot = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (slot >= a.len) return;
    DsStep* st = q4df_p<DsStep>(a.st);
    uint32_t tok = (slot == 0u) ? loopy_ld_act(&st->anchor) : a.mask_tok_id;
    if (tok >= a.embd.n_rows) tok = a.embd.n_rows - 1u;
    if (slot == 0u && tid == 0u) st->prev = tok;
    float* out = q4df_p<float>(a.out) + static_cast<size_t>(slot) * a.d;
    for (uint32_t i = tid; i < a.d; i += blockDim.x) {
        out[i] = ds_elem(a.embd, tok, i);
    }
}

// ---------------------------------------------------------------------------
// 2. Concatenate 5 target taps [n_tok, d] -> [n_tok, 5 * d]
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) q4df_tap_concat_kernel(Q4DfTapConcatArgs a) {
    LOOPY_PDL_ENTRY();
    const uint32_t tap_idx = blockIdx.x;
    const uint32_t tok_idx = blockIdx.y;
    if (tap_idx >= a.n_taps || tok_idx >= a.n_tok) return;
    const uint32_t d4 = a.d >> 2;
    const float4* src = reinterpret_cast<const float4*>(
        q4df_p<const float>(a.taps[tap_idx]) + static_cast<size_t>(a.tap_tok_off + tok_idx) * a.d
    );
    float4* dst = reinterpret_cast<float4*>(
        q4df_p<float>(a.out) + (static_cast<size_t>(tok_idx) * a.n_taps + tap_idx) * a.d
    );
    for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
        dst[i] = loopy_ld_act(src + i);
    }
}

// ---------------------------------------------------------------------------
// 3. Context K/V ring store for 5 DFlash2 layers
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(128) q4df_ctx_kv_store_kernel(Q4DfCtxStoreArgs a) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_h[256];
    __shared__ float s_w[4];
    const uint32_t l = blockIdx.x / a.n_kv_heads;
    const uint32_t kvh = blockIdx.x % a.n_kv_heads;
    const uint32_t t = blockIdx.y;
    if (l >= a.n_layers || t >= a.n_tok) return;
    const uint32_t hd = a.head_dim;
    const uint32_t kv_dim = a.n_kv_heads * hd;
    const uint32_t abs_pos = a.inj_pos0 + t;
    const uint32_t ring_pos = abs_pos & (a.ring_cap - 1u);

    const float* kr = q4df_p<const float>(a.k_raw[l]) + static_cast<size_t>(t) * kv_dim + kvh * hd;
    const float* vr = q4df_p<const float>(a.v_raw[l]) + static_cast<size_t>(t) * kv_dim + kvh * hd;
    float part = 0.0f;
    for (uint32_t i = threadIdx.x; i < hd; i += blockDim.x) {
        const float v = loopy_ld_act(kr + i);
        part = fmaf(v, v, part);
    }
    const float inv = q4df_rms_inv(q4df_cta_sum(part, s_w), hd, a.eps);
    const float* gw = q4df_p<const float>(a.k_norm[l]);
    for (uint32_t i = threadIdx.x; i < hd; i += blockDim.x) {
        s_h[i] = __fmul_rn(__fmul_rn(loopy_ld_act(kr + i), inv), ds_ldw(gw + i));
    }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < a.rope_dim / 2u; i += blockDim.x) {
        ds_rope_pair(s_h, i, a.rope_dim, abs_pos, a.theta);
    }
    __syncthreads();

    __half* ck = q4df_p<__half>(a.ctx_k[l]) + static_cast<size_t>(ring_pos) * kv_dim + kvh * hd;
    __half* cv = q4df_p<__half>(a.ctx_v[l]) + static_cast<size_t>(ring_pos) * kv_dim + kvh * hd;
    for (uint32_t i = threadIdx.x; i < hd; i += blockDim.x) {
        ck[i] = __float2half_rn(s_h[i]);
        cv[i] = __float2half_rn(loopy_ld_act(vr + i));
    }
}

// ---------------------------------------------------------------------------
// 4. Grouped dynamic causal convolution (taps = 2, group_size = 16)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) q4df_grouped_conv_kernel(Q4DfConvArgs a) {
    LOOPY_PDL_ENTRY();
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (c >= a.d || r >= a.block_size) return;

    const uint32_t ng = a.num_groups;
    const uint32_t g = (c * ng) / a.d;
    const float* x = q4df_p<const float>(a.x);
    const float* delta = q4df_p<const float>(a.delta) + (static_cast<size_t>(r) * 2u + a.side) * 2u * ng;
    const float* base_side = q4df_p<const float>(a.base_side);

    const float c0 = __fadd_rn(ds_ldw(base_side + c), loopy_ld_act(delta + g));
    float v = __fmul_rn(c0, loopy_ld_act(x + static_cast<size_t>(r) * a.d + c));
    if (r >= 1u) {
        const float c1 = __fadd_rn(ds_ldw(base_side + a.d + c), loopy_ld_act(delta + ng + g));
        v = fmaf(c1, loopy_ld_act(x + static_cast<size_t>(r - 1u) * a.d + c), v);
    }
    q4df_p<float>(a.out)[static_cast<size_t>(r) * a.d + c] = v;
}

// ---------------------------------------------------------------------------
// 5. Causal sliding-window GQA attention over ring context + block KV
// ---------------------------------------------------------------------------

template <uint32_t GQ, uint32_t PER>
__global__ void __launch_bounds__(256) q4df_causal_attn_split_kernel(Q4DfAttnArgs a) {
    LOOPY_PDL_ENTRY();
    extern __shared__ float q4df_attn_smem[];
    const uint32_t n_splits = a.n_splits;
    const uint32_t s_id = blockIdx.x / a.n_kv_heads;
    const uint32_t kvh = blockIdx.x % a.n_kv_heads;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t hd = PER << 5;
    const uint32_t L = a.len;
    const uint32_t q_dim = a.n_heads * hd;
    const uint32_t kv_dim = a.n_kv_heads * hd;
    const DsStep* st = q4df_p<const DsStep>(a.st);
    const uint32_t n = loopy_ld_act(&st->n_ctx);

    const uint32_t p_lo = (a.window > 0u && n + t + 1u > a.window) ? (n + t + 1u - a.window) : 0u;
    const uint32_t n_c = n - p_lo;
    // Causal within the block: row t attends to context [p_lo .. n-1] and block rows [0 .. t].
    const uint32_t n_keys = n_c + t + 1u;
    const uint32_t per_s = (n_keys + n_splits - 1u) / n_splits;
    const uint32_t k0 = min(n_keys, s_id * per_s);
    const uint32_t k1 = min(n_keys, k0 + per_s);

    float* scratch = q4df_p<float>(a.scratch);
    const uint32_t pstride = hd + 2u;
    if (k0 >= k1) {
        if (tid < GQ) {
            const uint32_t h = kvh * GQ + tid;
            const size_t pb = ((static_cast<size_t>(t) * a.n_heads + h) * n_splits + s_id) * pstride;
            scratch[pb + hd] = Q4DF_NEG_INF;
            scratch[pb + hd + 1u] = 0.0f;
        }
        return;
    }

    const uint32_t L_vis = t + 1u;
    float* s_q = q4df_attn_smem;             // [GQ][hd]
    float* s_k = s_q + GQ * hd;              // [L_vis][hd]
    float* s_v = s_k + L_vis * hd;           // [L_vis][hd]

    const float* q_raw = q4df_p<const float>(a.q);
    const float* k_raw = q4df_p<const float>(a.k);
    const float* v_raw = q4df_p<const float>(a.v);
    const float* qn_w = q4df_p<const float>(a.q_norm);
    const float* kn_w = q4df_p<const float>(a.k_norm);

    for (uint32_t vi = warp; vi < GQ + L_vis; vi += Q4DF_WARPS) {
        const float* src;
        const float* gw;
        float* dst;
        if (vi < GQ) {
            src = q_raw + static_cast<size_t>(t) * q_dim + (kvh * GQ + vi) * hd;
            gw = qn_w;
            dst = s_q + vi * hd;
        } else {
            src = k_raw + static_cast<size_t>(vi - GQ) * kv_dim + kvh * hd;
            gw = kn_w;
            dst = s_k + (vi - GQ) * hd;
        }
        float ss = 0.0f;
        for (uint32_t i = lane; i < hd; i += 32u) {
            const float v = loopy_ld_act(src + i);
            ss = fmaf(v, v, ss);
        }
        const float inv = q4df_rms_inv(q4df_warp_sum(ss), hd, a.eps);
        for (uint32_t i = lane; i < hd; i += 32u) {
            dst[i] = __fmul_rn(__fmul_rn(loopy_ld_act(src + i), inv), ds_ldw(gw + i));
        }
    }
    for (uint32_t e = tid; e < L_vis * hd; e += blockDim.x) {
        const uint32_t j = e / hd;
        const uint32_t i = e % hd;
        s_v[e] = loopy_ld_act(v_raw + static_cast<size_t>(j) * kv_dim + kvh * hd + i);
    }
    __syncthreads();

    const uint32_t half = a.rope_dim / 2u;
    for (uint32_t e = tid; e < (GQ + L_vis) * half; e += blockDim.x) {
        const uint32_t vi = e / half;
        const uint32_t i = e % half;
        if (vi < GQ) {
            ds_rope_pair(s_q + vi * hd, i, a.rope_dim, n + t, a.theta);
        } else {
            ds_rope_pair(s_k + (vi - GQ) * hd, i, a.rope_dim, n + (vi - GQ), a.theta);
        }
    }
    __syncthreads();

    const __half* ctx_k = q4df_p<const __half>(a.ctx_k);
    const __half* ctx_v = q4df_p<const __half>(a.ctx_v);
    const uint32_t ring_mask = a.ring_cap - 1u;
    const bool kv_vec4 = (PER == 4u) && (((a.ctx_k | a.ctx_v) & 7u) == 0u) && ((kv_dim & 3u) == 0u);
    const uint32_t c0 = lane * PER;

    float m_w[GQ];
    float l_w[GQ];
    float acc[GQ][PER];
    float q_reg[GQ][PER];
#pragma unroll
    for (uint32_t g = 0u; g < GQ; ++g) {
        m_w[g] = Q4DF_NEG_INF;
        l_w[g] = 0.0f;
#pragma unroll
        for (uint32_t m = 0u; m < PER; ++m) {
            acc[g][m] = 0.0f;
            q_reg[g][m] = s_q[g * hd + c0 + m];
        }
    }
    for (uint32_t kk = k0 + warp; kk < k1; kk += Q4DF_WARPS) {
        float key[PER];
        if (kk < n_c) {
            const uint32_t rpos = (p_lo + kk) & ring_mask;
            const __half* gkey = ctx_k + static_cast<size_t>(rpos) * kv_dim + kvh * hd;
            if (kv_vec4) {
                const uint2 u = loopy_ld_act(reinterpret_cast<const uint2*>(gkey) + lane);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
                key[0] = f0.x; key[1] = f0.y; key[2] = f1.x; key[3] = f1.y;
            } else {
#pragma unroll
                for (uint32_t m = 0u; m < PER; ++m) key[m] = __half2float(loopy_ld_act(gkey + c0 + m));
            }
        } else {
            const float* sk = s_k + (kk - n_c) * hd + c0;
#pragma unroll
            for (uint32_t m = 0u; m < PER; ++m) key[m] = sk[m];
        }

        float wt[GQ];
        constexpr float M_LOG2E_F = 1.4426950408889634f;
#pragma unroll
        for (uint32_t g = 0u; g < GQ; ++g) {
            float dot = 0.0f;
#pragma unroll
            for (uint32_t m = 0u; m < PER; ++m) dot = fmaf(q_reg[g][m], key[m], dot);
            const float score = __fmul_rn(q4df_warp_sum(dot), a.scale);
            if (score > m_w[g]) {
                const float alpha = q4df_exp2f(__fmul_rn(__fsub_rn(m_w[g], score), M_LOG2E_F));
                l_w[g] = __fadd_rn(__fmul_rn(l_w[g], alpha), 1.0f);
#pragma unroll
                for (uint32_t m = 0u; m < PER; ++m) acc[g][m] = __fmul_rn(acc[g][m], alpha);
                m_w[g] = score;
                wt[g] = 1.0f;
            } else {
                const float w = q4df_exp2f(__fmul_rn(__fsub_rn(score, m_w[g]), M_LOG2E_F));
                l_w[g] = __fadd_rn(l_w[g], w);
                wt[g] = w;
            }
        }

        float val[PER];
        if (kk < n_c) {
            const uint32_t rpos = (p_lo + kk) & ring_mask;
            const __half* gval = ctx_v + static_cast<size_t>(rpos) * kv_dim + kvh * hd;
            if (kv_vec4) {
                const uint2 u = loopy_ld_act(reinterpret_cast<const uint2*>(gval) + lane);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
                val[0] = f0.x; val[1] = f0.y; val[2] = f1.x; val[3] = f1.y;
            } else {
#pragma unroll
                for (uint32_t m = 0u; m < PER; ++m) val[m] = __half2float(loopy_ld_act(gval + c0 + m));
            }
        } else {
            const float* sv = s_v + (kk - n_c) * hd + c0;
#pragma unroll
            for (uint32_t m = 0u; m < PER; ++m) val[m] = sv[m];
        }
#pragma unroll
        for (uint32_t g = 0u; g < GQ; ++g) {
#pragma unroll
            for (uint32_t m = 0u; m < PER; ++m) {
                acc[g][m] = fmaf(wt[g], val[m], acc[g][m]);
            }
        }
    }

    __syncthreads();
    float* s_o = q4df_attn_smem;             // [Q4DF_WARPS][hd]
    float* s_m = s_o + Q4DF_WARPS * hd;      // [Q4DF_WARPS]
    float* s_l = s_m + Q4DF_WARPS;           // [Q4DF_WARPS]
#pragma unroll
    for (uint32_t g = 0u; g < GQ; ++g) {
        if (lane == 0u) {
            s_m[warp] = m_w[g];
            s_l[warp] = l_w[g];
        }
#pragma unroll
        for (uint32_t m = 0u; m < PER; ++m) {
            s_o[warp * hd + c0 + m] = acc[g][m];
        }
        __syncthreads();
        const uint32_t h = kvh * GQ + g;
        const size_t pb = ((static_cast<size_t>(t) * a.n_heads + h) * n_splits + s_id) * pstride;
        float m_sp = Q4DF_NEG_INF;
#pragma unroll
        for (uint32_t w = 0u; w < Q4DF_WARPS; ++w) m_sp = fmaxf(m_sp, s_m[w]);
        float alpha[Q4DF_WARPS];
        float l_sp = 0.0f;
        constexpr float M_LOG2E_F = 1.4426950408889634f;
#pragma unroll
        for (uint32_t w = 0u; w < Q4DF_WARPS; ++w) {
            const float aw = (s_l[w] > 0.0f) ? q4df_exp2f(__fmul_rn(__fsub_rn(s_m[w], m_sp), M_LOG2E_F)) : 0.0f;
            alpha[w] = aw;
            l_sp = __fadd_rn(l_sp, __fmul_rn(s_l[w], aw));
        }
        for (uint32_t c = tid; c < hd; c += blockDim.x) {
            float o = 0.0f;
#pragma unroll
            for (uint32_t w = 0u; w < Q4DF_WARPS; ++w) o = fmaf(alpha[w], s_o[w * hd + c], o);
            scratch[pb + c] = o;
        }
        if (tid == 0u) {
            scratch[pb + hd] = l_sp > 0.0f ? m_sp : Q4DF_NEG_INF;
            scratch[pb + hd + 1u] = l_sp;
        }
        if (g + 1u < GQ) __syncthreads();
    }
    (void)L;
}

__global__ void __launch_bounds__(128) q4df_qkv_norm_rope_kernel(Q4DfAttnArgs a) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_h[128];
    __shared__ float s_w[4];
    const uint32_t hd = a.head_dim;
    const uint32_t idx = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (t >= a.len || idx >= a.n_heads + a.n_kv_heads) return;
    const DsStep* st = q4df_p<const DsStep>(a.st);
    const uint32_t n = loopy_ld_act(&st->n_ctx);

    float* ptr;
    const float* gw;
    if (idx < a.n_heads) {
        ptr = q4df_p<float>(a.q) + static_cast<size_t>(t) * (a.n_heads * hd) + idx * hd;
        gw = q4df_p<const float>(a.q_norm);
    } else {
        const uint32_t kvh = idx - a.n_heads;
        ptr = q4df_p<float>(a.k) + static_cast<size_t>(t) * (a.n_kv_heads * hd) + kvh * hd;
        gw = q4df_p<const float>(a.k_norm);
    }
    const float x = (tid < hd) ? loopy_ld_act(ptr + tid) : 0.0f;
    const float inv = q4df_rms_inv(q4df_cta_sum(fmaf(x, x, 0.0f), s_w), hd, a.eps);
    if (tid < hd) {
        s_h[tid] = __fmul_rn(__fmul_rn(x, inv), ds_ldw(gw + tid));
    }
    __syncthreads();
    if (tid < a.rope_dim / 2u) {
        ds_rope_pair(s_h, tid, a.rope_dim, n + t, a.theta);
    }
    __syncthreads();
    if (tid < hd) {
        ptr[tid] = s_h[tid];
    }
}

template <uint32_t GQ, uint32_t L_BLK, uint32_t PER>
__global__ void __launch_bounds__(256) q4df_causal_attn_split_v2_kernel(Q4DfAttnArgs a) {
    LOOPY_PDL_ENTRY();
    constexpr uint32_t HD = PER << 5;
    constexpr uint32_t BK = 8u;
    __shared__ float s_k[BK][HD];
    __shared__ float s_v[BK][HD];
    __shared__ uint32_t s_pos[BK];

    const uint32_t n_splits = a.n_splits;
    const uint32_t s_id = blockIdx.x / a.n_kv_heads;
    const uint32_t kvh = blockIdx.x % a.n_kv_heads;
    const uint32_t t_base = blockIdx.y * L_BLK;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t g = tid >> 5; // 0..GQ-1 (GQ=8)
    const uint32_t h = kvh * GQ + g;
    const uint32_t pstride = HD + 2u;

    const DsStep* st = q4df_p<const DsStep>(a.st);
    const uint32_t n = loopy_ld_act(&st->n_ctx);
    const uint32_t p_lo_0 = (a.window > 0u && n + 1u > a.window) ? (n + 1u - a.window) : 0u;
    const uint32_t n_c0 = n - p_lo_0;
    const uint32_t n_all = n_c0 + a.len;
    const uint32_t per_s = (n_all + n_splits - 1u) / n_splits;
    const uint32_t k0 = min(n_all, s_id * per_s);
    const uint32_t k1 = min(n_all, k0 + per_s);
    const uint32_t t_end = min(a.len, t_base + L_BLK);

    float* scratch = q4df_p<float>(a.scratch);
    if (k0 >= k1 || k0 >= n_c0 + t_end || t_base >= a.len) {
        if (lane == 0u && g < GQ) {
#pragma unroll
            for (uint32_t tl = 0u; tl < L_BLK; ++tl) {
                const uint32_t t = t_base + tl;
                if (t < a.len) {
                    const size_t pb = ((static_cast<size_t>(t) * a.n_heads + h) * n_splits + s_id) * pstride;
                    scratch[pb + HD] = Q4DF_NEG_INF;
                    scratch[pb + HD + 1u] = 0.0f;
                }
            }
        }
        return;
    }

    const uint32_t q_dim = a.n_heads * HD;
    const uint32_t kv_dim = a.n_kv_heads * HD;
    const uint32_t c0 = lane * PER;
    const float* q_normed = q4df_p<const float>(a.q);
    float q_reg[L_BLK][PER];
    float acc[L_BLK][PER];
    float m_w[L_BLK];
    float l_w[L_BLK];
#pragma unroll
    for (uint32_t tl = 0u; tl < L_BLK; ++tl) {
        const uint32_t t = t_base + tl;
        m_w[tl] = Q4DF_NEG_INF;
        l_w[tl] = 0.0f;
        const float* qp = (t < a.len) ? (q_normed + static_cast<size_t>(t) * q_dim + h * HD + c0) : nullptr;
#pragma unroll
        for (uint32_t m = 0u; m < PER; ++m) {
            acc[tl][m] = 0.0f;
            q_reg[tl][m] = (qp != nullptr) ? loopy_ld_act(qp + m) : 0.0f;
        }
    }

    const __half* ctx_k = q4df_p<const __half>(a.ctx_k);
    const __half* ctx_v = q4df_p<const __half>(a.ctx_v);
    const float* blk_k = q4df_p<const float>(a.k);
    const float* blk_v = q4df_p<const float>(a.v);
    const uint32_t ring_mask = a.ring_cap - 1u;
    const bool kv_vec4 = (PER == 4u) && (((a.ctx_k | a.ctx_v) & 7u) == 0u) && ((kv_dim & 3u) == 0u);
    const bool blk_vec4 = (PER == 4u) && (((a.k | a.v) & 15u) == 0u) && ((kv_dim & 3u) == 0u);
    const uint32_t ki = tid >> 5;
    constexpr float M_LOG2E_F = 1.4426950408889634f;

    for (uint32_t kb = k0; kb < k1; kb += BK) {
        const uint32_t kk = kb + ki;
        const uint32_t k_cnt = min(BK, k1 - kb);
        if (kk < k1) {
            if (kk < n_c0) {
                const uint32_t ap = p_lo_0 + kk;
                const uint32_t rpos = ap & ring_mask;
                if (lane == 0u) s_pos[ki] = ap;
                const __half* gk = ctx_k + static_cast<size_t>(rpos) * kv_dim + kvh * HD;
                const __half* gv = ctx_v + static_cast<size_t>(rpos) * kv_dim + kvh * HD;
                if (kv_vec4) {
                    const uint2 uk = loopy_ld_act(reinterpret_cast<const uint2*>(gk) + lane);
                    const uint2 uv = loopy_ld_act(reinterpret_cast<const uint2*>(gv) + lane);
                    const float2 fk0 = __half22float2(*reinterpret_cast<const __half2*>(&uk.x));
                    const float2 fk1 = __half22float2(*reinterpret_cast<const __half2*>(&uk.y));
                    const float2 fv0 = __half22float2(*reinterpret_cast<const __half2*>(&uv.x));
                    const float2 fv1 = __half22float2(*reinterpret_cast<const __half2*>(&uv.y));
                    s_k[ki][c0] = fk0.x; s_k[ki][c0 + 1u] = fk0.y; s_k[ki][c0 + 2u] = fk1.x; s_k[ki][c0 + 3u] = fk1.y;
                    s_v[ki][c0] = fv0.x; s_v[ki][c0 + 1u] = fv0.y; s_v[ki][c0 + 2u] = fv1.x; s_v[ki][c0 + 3u] = fv1.y;
                } else {
#pragma unroll
                    for (uint32_t m = 0u; m < PER; ++m) {
                        s_k[ki][c0 + m] = __half2float(loopy_ld_act(gk + c0 + m));
                        s_v[ki][c0 + m] = __half2float(loopy_ld_act(gv + c0 + m));
                    }
                }
            } else {
                const uint32_t bj = kk - n_c0;
                if (lane == 0u) s_pos[ki] = n + bj;
                const float* gk = blk_k + static_cast<size_t>(bj) * kv_dim + kvh * HD;
                const float* gv = blk_v + static_cast<size_t>(bj) * kv_dim + kvh * HD;
                if (blk_vec4) {
                    const float4 fk = loopy_ld_act(reinterpret_cast<const float4*>(gk + c0));
                    const float4 fv = loopy_ld_act(reinterpret_cast<const float4*>(gv + c0));
                    *reinterpret_cast<float4*>(&s_k[ki][c0]) = fk;
                    *reinterpret_cast<float4*>(&s_v[ki][c0]) = fv;
                } else {
#pragma unroll
                    for (uint32_t m = 0u; m < PER; ++m) {
                        s_k[ki][c0 + m] = loopy_ld_act(gk + c0 + m);
                        s_v[ki][c0 + m] = loopy_ld_act(gv + c0 + m);
                    }
                }
            }
        }
        __syncthreads();

        for (uint32_t j = 0u; j < k_cnt; ++j) {
            float key[PER];
#pragma unroll
            for (uint32_t m = 0u; m < PER; ++m) key[m] = s_k[j][c0 + m];
            float dot[L_BLK];
#pragma unroll
            for (uint32_t tl = 0u; tl < L_BLK; ++tl) dot[tl] = 0.0f;
#pragma unroll
            for (uint32_t tl = 0u; tl < L_BLK; ++tl) {
#pragma unroll
                for (uint32_t m = 0u; m < PER; ++m) dot[tl] = fmaf(q_reg[tl][m], key[m], dot[tl]);
            }
            float val[PER];
#pragma unroll
            for (uint32_t m = 0u; m < PER; ++m) val[m] = s_v[j][c0 + m];
            const uint32_t abs_p = s_pos[j];
#pragma unroll
            for (uint32_t tl = 0u; tl < L_BLK; ++tl) {
                const float score = __fmul_rn(q4df_warp_sum(dot[tl]), a.scale);
                const uint32_t t = t_base + tl;
                const uint32_t t_pos = n + t;
                if (t < a.len && abs_p <= t_pos && (a.window == 0u || (t_pos - abs_p) < a.window)) {
                    if (score > m_w[tl]) {
                        const float alpha = q4df_exp2f(__fmul_rn(__fsub_rn(m_w[tl], score), M_LOG2E_F));
                        l_w[tl] = __fadd_rn(__fmul_rn(l_w[tl], alpha), 1.0f);
#pragma unroll
                        for (uint32_t m = 0u; m < PER; ++m) {
                            acc[tl][m] = fmaf(acc[tl][m], alpha, val[m]);
                        }
                        m_w[tl] = score;
                    } else {
                        const float w = q4df_exp2f(__fmul_rn(__fsub_rn(score, m_w[tl]), M_LOG2E_F));
                        l_w[tl] = __fadd_rn(l_w[tl], w);
#pragma unroll
                        for (uint32_t m = 0u; m < PER; ++m) {
                            acc[tl][m] = fmaf(w, val[m], acc[tl][m]);
                        }
                    }
                }
            }
        }
        if (kb + BK < k1) __syncthreads();
    }

#pragma unroll
    for (uint32_t tl = 0u; tl < L_BLK; ++tl) {
        const uint32_t t = t_base + tl;
        if (t < a.len) {
            const size_t pb = ((static_cast<size_t>(t) * a.n_heads + h) * n_splits + s_id) * pstride;
#pragma unroll
            for (uint32_t m = 0u; m < PER; ++m) {
                scratch[pb + c0 + m] = acc[tl][m];
            }
            if (lane == 0u) {
                scratch[pb + HD] = (l_w[tl] > 0.0f) ? m_w[tl] : Q4DF_NEG_INF;
                scratch[pb + HD + 1u] = l_w[tl];
            }
        }
    }
}

__global__ void __launch_bounds__(256) q4df_causal_attn_reduce_kernel(Q4DfAttnArgs a) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_w[Q4DF_ATTN_MAX_SPLITS];
    const uint32_t n_splits = a.n_splits;
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t hd = a.head_dim;
    const uint32_t pstride = hd + 2u;
    const float* scratch = q4df_p<const float>(a.scratch);
    const size_t hbase = (static_cast<size_t>(t) * a.n_heads + h) * n_splits * pstride;

    if (tid < 32u) {
        float m_loc = Q4DF_NEG_INF;
        float l_loc = 0.0f;
        for (uint32_t s = tid; s < n_splits; s += 32u) {
            const float ms = loopy_ld_act(scratch + hbase + static_cast<size_t>(s) * pstride + hd);
            const float ls = loopy_ld_act(scratch + hbase + static_cast<size_t>(s) * pstride + hd + 1u);
            if (ls > 0.0f) {
                if (ms > m_loc) {
                    l_loc = __fadd_rn(__fmul_rn(l_loc, expf(__fsub_rn(m_loc, ms))), ls);
                    m_loc = ms;
                } else {
                    l_loc = __fadd_rn(l_loc, __fmul_rn(ls, expf(__fsub_rn(ms, m_loc))));
                }
            }
        }
        const float m_all = q4df_warp_max(m_loc);
        const float l_contrib = (l_loc > 0.0f) ? __fmul_rn(l_loc, expf(__fsub_rn(m_loc, m_all))) : 0.0f;
        const float l_all = q4df_warp_sum(l_contrib);
        const float inv_l = l_all > 0.0f ? __fdiv_rn(1.0f, l_all) : 0.0f;
        if (tid == 0u) s_w[0] = m_all;
        __syncwarp();
        const float mg = s_w[0];
        __syncwarp();
        for (uint32_t s = tid; s < n_splits; s += 32u) {
            const float ms = loopy_ld_act(scratch + hbase + static_cast<size_t>(s) * pstride + hd);
            const float ls = loopy_ld_act(scratch + hbase + static_cast<size_t>(s) * pstride + hd + 1u);
            s_w[s] = (ls > 0.0f) ? __fmul_rn(expf(__fsub_rn(ms, mg)), inv_l) : 0.0f;
        }
    }
    __syncthreads();

    if (tid >= hd) return;
    float acc = 0.0f;
    for (uint32_t s = 0u; s < n_splits; ++s) {
        const float w = s_w[s];
        if (w != 0.0f) acc = fmaf(w, loopy_ld_act(scratch + hbase + static_cast<size_t>(s) * pstride + tid), acc);
    }
    q4df_p<float>(a.out)[(static_cast<size_t>(t) * a.n_heads + h) * hd + tid] = acc;
}

// ---------------------------------------------------------------------------
// 6. Shortlist top-16 extraction + sequential bilinear rank-256 selector
// ---------------------------------------------------------------------------

static __device__ __forceinline__ bool q4df_better(float v1, uint32_t id1, float v2, uint32_t id2) {
    return (v1 > v2) || (v1 == v2 && id1 < id2);
}

__global__ void __launch_bounds__(256) q4df_topk16_stage1_kernel(Q4DfSelectArgs a) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_v[256];
    __shared__ uint32_t s_id[256];
    __shared__ float s_top_v[16];
    __shared__ uint32_t s_top_id[16];
    __shared__ uint32_t s_wcnt[8];

    const uint32_t cta = blockIdx.x;
    const uint32_t e = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (e >= a.n_draft || cta >= a.n_ctas) return;

    const DsStep* st = q4df_p<const DsStep>(a.st);
    const uint32_t live = min(a.n_short, loopy_ld_act(&st->n_short));
    const uint32_t* ids = q4df_p<const uint32_t>(a.ids);
    const float* base = q4df_p<const float>(a.base) + static_cast<size_t>(e) * a.n_short;

    if (tid < 16u) {
        s_top_v[tid] = Q4DF_NEG_INF;
        s_top_id[tid] = 0xFFFFFFFFu;
    }
    __syncthreads();

    const uint32_t stride = a.n_ctas * 256u;
    for (uint32_t base_r = cta * 256u; base_r < live; base_r += stride) {
        const uint32_t r = base_r + tid;
        const bool valid = r < live;
        const float v = valid ? loopy_ld_act(base + r) : Q4DF_NEG_INF;
        const uint32_t id = valid
            ? ((r < a.n_base) ? r : loopy_ld_act(ids + (r - a.n_base)))
            : 0xFFFFFFFFu;
        if (base_r > cta * 256u) {
            const float min_v = s_top_v[15];
            const uint32_t min_id = s_top_id[15];
            const bool pass = valid && q4df_better(v, id, min_v, min_id);
            const int k_pass = __syncthreads_count(pass);
            if (k_pass == 0) {
                continue;
            }
            if (k_pass <= 16) {
                const uint32_t lane = tid & 31u;
                const uint32_t warp = tid >> 5;
                const uint32_t mask = __ballot_sync(0xffffffffu, pass);
                if (lane == 0u) s_wcnt[warp] = static_cast<uint32_t>(__popc(mask));
                __syncthreads();
                uint32_t woff = 0u;
#pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    if (w < warp) woff += s_wcnt[w];
                }
                const uint32_t lo_mask = mask & ((1u << lane) - 1u);
                if (pass) {
                    const uint32_t pos = woff + static_cast<uint32_t>(__popc(lo_mask));
                    s_v[pos] = v;
                    s_id[pos] = id;
                }
                if (tid < 16u && tid >= static_cast<uint32_t>(k_pass)) {
                    s_v[tid] = Q4DF_NEG_INF;
                    s_id[tid] = 0xFFFFFFFFu;
                }
                __syncthreads();
                if (tid < 32u) {
                    float sv = (tid < 16u) ? s_v[tid] : Q4DF_NEG_INF;
                    uint32_t sid = (tid < 16u) ? s_id[tid] : 0xFFFFFFFFu;
                    if (tid < 16u) {
                        for (uint32_t k = 2u; k <= 16u; k <<= 1) {
                            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                                const float ov = __shfl_xor_sync(0x0000ffffu, sv, static_cast<int>(j), 16);
                                const uint32_t oi = __shfl_xor_sync(0x0000ffffu, sid, static_cast<int>(j), 16);
                                const bool dir = ((tid & k) == 0u) ^ ((tid & j) != 0u);
                                if (dir ? q4df_better(ov, oi, sv, sid) : q4df_better(sv, sid, ov, oi)) {
                                    sv = ov;
                                    sid = oi;
                                }
                            }
                        }
                    }
                    const float sv_rev = __shfl_sync(0xffffffffu, sv, static_cast<int>(31u - tid));
                    const uint32_t sid_rev = __shfl_sync(0xffffffffu, sid, static_cast<int>(31u - tid));
                    float mv = (tid < 16u) ? s_top_v[tid] : sv_rev;
                    uint32_t mi = (tid < 16u) ? s_top_id[tid] : sid_rev;
#pragma unroll
                    for (uint32_t j = 16u; j > 0u; j >>= 1) {
                        const float ov = __shfl_xor_sync(0xffffffffu, mv, static_cast<int>(j));
                        const uint32_t oi = __shfl_xor_sync(0xffffffffu, mi, static_cast<int>(j));
                        const bool take = ((tid & j) == 0u) ? q4df_better(ov, oi, mv, mi) : q4df_better(mv, mi, ov, oi);
                        if (take) {
                            mv = ov;
                            mi = oi;
                        }
                    }
                    if (tid < 16u) {
                        s_top_v[tid] = mv;
                        s_top_id[tid] = mi;
                    }
                }
                __syncthreads();
                continue;
            }
        }
        s_v[tid] = v;
        s_id[tid] = id;
        __syncthreads();

        // Bitonic sort 256 elements descending (tie-break smaller id) -> best 16 in s_[0..15].
        for (uint32_t k = 2u; k <= 256u; k <<= 1) {
            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                const uint32_t ixj = tid ^ j;
                if (ixj > tid) {
                    const bool desc = (tid & k) == 0u;
                    const float vt = s_v[tid];
                    const uint32_t it = s_id[tid];
                    const float vx = s_v[ixj];
                    const uint32_t ix = s_id[ixj];
                    const bool do_swap = desc ? q4df_better(vx, ix, vt, it) : q4df_better(vt, it, vx, ix);
                    if (do_swap) {
                        s_v[tid] = vx;
                        s_id[tid] = ix;
                        s_v[ixj] = vt;
                        s_id[ixj] = it;
                    }
                }
                __syncthreads();
            }
        }

        // Merge sorted s_top[0..15] and s_v[0..15] inside warp 0.
        if (tid < 32u) {
            float mv = (tid < 16u) ? s_top_v[tid] : s_v[31u - tid];
            uint32_t mi = (tid < 16u) ? s_top_id[tid] : s_id[31u - tid];
#pragma unroll
            for (uint32_t j = 16u; j > 0u; j >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, mv, static_cast<int>(j));
                const uint32_t oi = __shfl_xor_sync(0xffffffffu, mi, static_cast<int>(j));
                const bool take = ((tid & j) == 0u) ? q4df_better(ov, oi, mv, mi) : q4df_better(mv, mi, ov, oi);
                if (take) {
                    mv = ov;
                    mi = oi;
                }
            }
            if (tid < 16u) {
                s_top_v[tid] = mv;
                s_top_id[tid] = mi;
            }
        }
        __syncthreads();
    }

    if (tid < 16u) {
        const size_t out_off = (static_cast<size_t>(e) * a.n_ctas + cta) * Q4DF_TOP_K + tid;
        q4df_p<float>(a.part_vals)[out_off] = s_top_v[tid];
        q4df_p<uint32_t>(a.part_ids)[out_off] = s_top_id[tid];
    }
}

__global__ void __launch_bounds__(256) q4df_selector_walk_kernel(Q4DfSelectArgs a) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_cv[Q4DF_TOPK_CTAS * Q4DF_TOP_K];
    __shared__ uint32_t s_ci[Q4DF_TOPK_CTAS * Q4DF_TOP_K];
    __shared__ float s_sel_val[Q4DF_TOP_K];
    __shared__ uint32_t s_sel_id[Q4DF_TOP_K];
    __shared__ float s_score[Q4DF_TOP_K];
    __shared__ uint32_t s_prev;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    DsStep* st = q4df_p<DsStep>(a.st);
    const uint32_t n_cand = a.n_ctas * Q4DF_TOP_K; // <= 512
    const uint16_t* A = q4df_p<const uint16_t>(a.codebook_a);
    const uint16_t* B = q4df_p<const uint16_t>(a.codebook_b);
    const float* g = q4df_p<const float>(a.g);
    const uint32_t R = a.rank; // 256

    if (tid == 0u) {
        s_prev = loopy_ld_act(&st->anchor);
    }
    __syncthreads();

    for (uint32_t e = 0u; e < a.n_draft; ++e) {
        const float* pvals = q4df_p<const float>(a.part_vals) + static_cast<size_t>(e) * n_cand;
        const uint32_t* pids = q4df_p<const uint32_t>(a.part_ids) + static_cast<size_t>(e) * n_cand;

        auto warp_sort32_desc = [&](float& v, uint32_t& id) {
            for (uint32_t k = 2u; k <= 32u; k <<= 1) {
                for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, v, static_cast<int>(j));
                    const uint32_t oi = __shfl_xor_sync(0xffffffffu, id, static_cast<int>(j));
                    const bool dir = ((lane & k) == 0u) ^ ((lane & j) != 0u);
                    const bool take = dir ? q4df_better(ov, oi, v, id) : q4df_better(v, id, ov, oi);
                    if (take) { v = ov; id = oi; }
                }
            }
        };
        auto warp_merge32_desc = [&](float& v, uint32_t& id) {
#pragma unroll
            for (uint32_t j = 16u; j > 0u; j >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, v, static_cast<int>(j));
                const uint32_t oi = __shfl_xor_sync(0xffffffffu, id, static_cast<int>(j));
                const bool want_better = (lane & j) == 0u;
                const bool take = want_better ? q4df_better(ov, oi, v, id) : q4df_better(v, id, ov, oi);
                if (take) { v = ov; id = oi; }
            }
        };

        // 8 warps each extract top-16 from 64 candidates, then tree-merge 8->4->2->1 (4 barriers/slot).
        const uint32_t i0 = warp * 64u + lane;
        const uint32_t i1 = i0 + 32u;
        float va = (i0 < n_cand) ? loopy_ld_act(pvals + i0) : Q4DF_NEG_INF;
        uint32_t ida = (i0 < n_cand) ? loopy_ld_act(pids + i0) : 0xFFFFFFFFu;
        float vb = (i1 < n_cand) ? loopy_ld_act(pvals + i1) : Q4DF_NEG_INF;
        uint32_t idb = (i1 < n_cand) ? loopy_ld_act(pids + i1) : 0xFFFFFFFFu;
        warp_sort32_desc(va, ida);
        warp_sort32_desc(vb, idb);
        const float vb_rev = __shfl_sync(0xffffffffu, vb, static_cast<int>(31u - lane));
        const uint32_t idb_rev = __shfl_sync(0xffffffffu, idb, static_cast<int>(31u - lane));
        float mv = (lane < 16u) ? va : vb_rev;
        uint32_t mid = (lane < 16u) ? ida : idb_rev;
        warp_merge32_desc(mv, mid);
        if (lane < 16u) {
            s_cv[warp * 16u + lane] = mv;
            s_ci[warp * 16u + lane] = mid;
        }
        __syncthreads();

        for (uint32_t hw = 4u; hw >= 1u; hw >>= 1) {
            if (warp < hw) {
                const uint32_t idx = (lane < 16u)
                    ? (warp * 16u + lane)
                    : ((warp + hw) * 16u + (31u - lane));
                float tv = s_cv[idx];
                uint32_t tid_c = s_ci[idx];
                warp_merge32_desc(tv, tid_c);
                if (lane < 16u) {
                    if (hw == 1u) {
                        s_sel_val[lane] = tv;
                        s_sel_id[lane] = tid_c;
                    } else {
                        s_cv[warp * 16u + lane] = tv;
                        s_ci[warp * 16u + lane] = tid_c;
                    }
                }
            }
            __syncthreads();
        }

        // Compute A[prev] * g[e] dot B[cand[c]] across all 16 candidates:
        // 1 warp (32 lanes x uint4 = 256 BF16 dims) handles 2 candidates across 8 warps in parallel.
        const uint32_t prev = s_prev;
        const uint4 a_u = (prev < a.vocab_size)
            ? ds_ldw(reinterpret_cast<const uint4*>(A + static_cast<size_t>(prev) * R) + lane)
            : make_uint4(0u, 0u, 0u, 0u);
        const float4* g4 = reinterpret_cast<const float4*>(g + static_cast<size_t>(e) * R) + (lane << 1);
        const float4 g_lo = loopy_ld_act(g4);
        const float4 g_hi = loopy_ld_act(g4 + 1);
        const float ag0 = __fmul_rn(q4df_bf16_f32(static_cast<uint16_t>(a_u.x & 0xFFFFu)), g_lo.x);
        const float ag1 = __fmul_rn(q4df_bf16_f32(static_cast<uint16_t>(a_u.x >> 16)), g_lo.y);
        const float ag2 = __fmul_rn(q4df_bf16_f32(static_cast<uint16_t>(a_u.y & 0xFFFFu)), g_lo.z);
        const float ag3 = __fmul_rn(q4df_bf16_f32(static_cast<uint16_t>(a_u.y >> 16)), g_lo.w);
        const float ag4 = __fmul_rn(q4df_bf16_f32(static_cast<uint16_t>(a_u.z & 0xFFFFu)), g_hi.x);
        const float ag5 = __fmul_rn(q4df_bf16_f32(static_cast<uint16_t>(a_u.z >> 16)), g_hi.y);
        const float ag6 = __fmul_rn(q4df_bf16_f32(static_cast<uint16_t>(a_u.w & 0xFFFFu)), g_hi.z);
        const float ag7 = __fmul_rn(q4df_bf16_f32(static_cast<uint16_t>(a_u.w >> 16)), g_hi.w);

        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t c = warp + pass * Q4DF_WARPS;
            if (c < a.top_k) {
                const uint32_t cid = s_sel_id[c];
                if (cid < a.vocab_size) {
                    const uint4 b_u = ds_ldw(reinterpret_cast<const uint4*>(B + static_cast<size_t>(cid) * R) + lane);
                    float dot = __fmul_rn(ag0, q4df_bf16_f32(static_cast<uint16_t>(b_u.x & 0xFFFFu)));
                    dot = fmaf(ag1, q4df_bf16_f32(static_cast<uint16_t>(b_u.x >> 16)), dot);
                    dot = fmaf(ag2, q4df_bf16_f32(static_cast<uint16_t>(b_u.y & 0xFFFFu)), dot);
                    dot = fmaf(ag3, q4df_bf16_f32(static_cast<uint16_t>(b_u.y >> 16)), dot);
                    dot = fmaf(ag4, q4df_bf16_f32(static_cast<uint16_t>(b_u.z & 0xFFFFu)), dot);
                    dot = fmaf(ag5, q4df_bf16_f32(static_cast<uint16_t>(b_u.z >> 16)), dot);
                    dot = fmaf(ag6, q4df_bf16_f32(static_cast<uint16_t>(b_u.w & 0xFFFFu)), dot);
                    dot = fmaf(ag7, q4df_bf16_f32(static_cast<uint16_t>(b_u.w >> 16)), dot);
                    dot = q4df_warp_sum(dot);
                    if (lane == 0u) {
                        s_score[c] = __fadd_rn(s_sel_val[c], dot);
                    }
                } else if (lane == 0u) {
                    s_score[c] = Q4DF_NEG_INF;
                }
            }
        }
        __syncthreads();

        if (tid < a.top_k) {
            const uint32_t cid = s_sel_id[tid];
            if (a.dbg_cand != 0u) {
                q4df_p<uint32_t>(a.dbg_cand)[static_cast<size_t>(e) * a.top_k + tid] = cid;
            }
            if (a.dbg_unary != 0u) {
                q4df_p<float>(a.dbg_unary)[static_cast<size_t>(e) * a.top_k + tid] = s_sel_val[tid];
            }
            if (a.dbg_scores != 0u) {
                q4df_p<float>(a.dbg_scores)[static_cast<size_t>(e) * a.top_k + tid] = s_score[tid];
            }
        }
        __syncthreads();

        if (tid == 0u) {
            float best_s = Q4DF_NEG_INF;
            uint32_t best_c = 0u;
            uint32_t best_tok = 0xFFFFFFFFu;
            for (uint32_t c = 0u; c < a.top_k; ++c) {
                const uint32_t cid = s_sel_id[c];
                const float sc = s_score[c];
                if (cid < a.vocab_size && (best_tok == 0xFFFFFFFFu || sc > best_s || (sc == best_s && cid < best_tok))) {
                    best_s = sc;
                    best_c = c;
                    best_tok = cid;
                }
            }
            float sum_e = 0.0f;
            if (best_tok < a.vocab_size) {
                for (uint32_t c = 0u; c < a.top_k; ++c) {
                    if (s_sel_id[c] < a.vocab_size) {
                        sum_e = __fadd_rn(sum_e, expf(__fsub_rn(s_score[c], best_s)));
                    }
                }
            }
            const float conf = (sum_e > 0.0f) ? __fdiv_rn(1.0f, sum_e) : 0.0f;
            st->tok[e] = best_tok;
            st->conf[e] = conf;
            s_prev = best_tok;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) q4df_topk16_stage2_kernel(Q4DfSelectArgs a) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_cv[Q4DF_TOPK_CTAS * Q4DF_TOP_K];
    __shared__ uint32_t s_ci[Q4DF_TOPK_CTAS * Q4DF_TOP_K];
    const uint32_t e = blockIdx.x;
    if (e >= a.n_draft) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t n_cand = a.n_ctas * Q4DF_TOP_K;
    float* pvals = q4df_p<float>(a.part_vals) + static_cast<size_t>(e) * n_cand;
    uint32_t* pids = q4df_p<uint32_t>(a.part_ids) + static_cast<size_t>(e) * n_cand;

    auto warp_sort32_desc = [&](float& v, uint32_t& id) {
        for (uint32_t k = 2u; k <= 32u; k <<= 1) {
            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, v, static_cast<int>(j));
                const uint32_t oi = __shfl_xor_sync(0xffffffffu, id, static_cast<int>(j));
                const bool dir = ((lane & k) == 0u) ^ ((lane & j) != 0u);
                if (dir ? q4df_better(ov, oi, v, id) : q4df_better(v, id, ov, oi)) { v = ov; id = oi; }
            }
        }
    };
    auto warp_merge32_desc = [&](float& v, uint32_t& id) {
#pragma unroll
        for (uint32_t j = 16u; j > 0u; j >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, static_cast<int>(j));
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, id, static_cast<int>(j));
            const bool want_better = (lane & j) == 0u;
            if (want_better ? q4df_better(ov, oi, v, id) : q4df_better(v, id, ov, oi)) { v = ov; id = oi; }
        }
    };

    const uint32_t i0 = warp * 64u + lane;
    const uint32_t i1 = i0 + 32u;
    float va = (i0 < n_cand) ? loopy_ld_act(pvals + i0) : Q4DF_NEG_INF;
    uint32_t ida = (i0 < n_cand) ? loopy_ld_act(pids + i0) : 0xFFFFFFFFu;
    float vb = (i1 < n_cand) ? loopy_ld_act(pvals + i1) : Q4DF_NEG_INF;
    uint32_t idb = (i1 < n_cand) ? loopy_ld_act(pids + i1) : 0xFFFFFFFFu;
    warp_sort32_desc(va, ida);
    warp_sort32_desc(vb, idb);
    const float vb_rev = __shfl_sync(0xffffffffu, vb, static_cast<int>(31u - lane));
    const uint32_t idb_rev = __shfl_sync(0xffffffffu, idb, static_cast<int>(31u - lane));
    float mv = (lane < 16u) ? va : vb_rev;
    uint32_t mid = (lane < 16u) ? ida : idb_rev;
    warp_merge32_desc(mv, mid);
    if (lane < 16u) {
        s_cv[warp * 16u + lane] = mv;
        s_ci[warp * 16u + lane] = mid;
    }
    __syncthreads();

    for (uint32_t hw = 4u; hw >= 1u; hw >>= 1) {
        if (warp < hw) {
            const uint32_t idx = (lane < 16u)
                ? (warp * 16u + lane)
                : ((warp + hw) * 16u + (31u - lane));
            float tv = s_cv[idx];
            uint32_t tid_c = s_ci[idx];
            warp_merge32_desc(tv, tid_c);
            if (lane < 16u) {
                if (hw == 1u) {
                    pvals[lane] = tv;
                    pids[lane] = tid_c;
                } else {
                    s_cv[warp * 16u + lane] = tv;
                    s_ci[warp * 16u + lane] = tid_c;
                }
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(512) q4df_selector_walk_v2_kernel(Q4DfSelectArgs a) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_sel_val[Q4DF_TOP_K];
    __shared__ uint32_t s_sel_id[Q4DF_TOP_K];
    __shared__ float s_score[Q4DF_TOP_K];
    __shared__ float s_ag[256];
    __shared__ uint32_t s_prev;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    DsStep* st = q4df_p<DsStep>(a.st);
    const uint32_t n_cand = a.n_ctas * Q4DF_TOP_K;
    const uint16_t* A = q4df_p<const uint16_t>(a.codebook_a);
    const uint16_t* B = q4df_p<const uint16_t>(a.codebook_b);
    const float* g = q4df_p<const float>(a.g);
    const uint32_t R = a.rank;

    if (tid == 0u) {
        s_prev = loopy_ld_act(&st->anchor);
    }
    __syncthreads();

    for (uint32_t e = 0u; e < a.n_draft; ++e) {
        const float* pvals = q4df_p<const float>(a.part_vals) + static_cast<size_t>(e) * n_cand;
        const uint32_t* pids = q4df_p<const uint32_t>(a.part_ids) + static_cast<size_t>(e) * n_cand;
        if (tid < 16u) {
            s_sel_val[tid] = loopy_ld_act(pvals + tid);
            s_sel_id[tid] = loopy_ld_act(pids + tid);
        }
        if (warp == 0u) {
            const uint32_t prev = s_prev;
            const uint4 a_u = (prev < a.vocab_size)
                ? ds_ldw(reinterpret_cast<const uint4*>(A + static_cast<size_t>(prev) * R) + lane)
                : make_uint4(0u, 0u, 0u, 0u);
            const float4* g4 = reinterpret_cast<const float4*>(g + static_cast<size_t>(e) * R) + (lane << 1);
            const float4 g_lo = loopy_ld_act(g4);
            const float4 g_hi = loopy_ld_act(g4 + 1);
            s_ag[lane * 8u + 0u] = __fmul_rn(q4df_bf16_f32(static_cast<uint16_t>(a_u.x & 0xFFFFu)), g_lo.x);
            s_ag[lane * 8u + 1u] = __fmul_rn(q4df_bf16_f32(static_cast<uint16_t>(a_u.x >> 16)), g_lo.y);
            s_ag[lane * 8u + 2u] = __fmul_rn(q4df_bf16_f32(static_cast<uint16_t>(a_u.y & 0xFFFFu)), g_lo.z);
            s_ag[lane * 8u + 3u] = __fmul_rn(q4df_bf16_f32(static_cast<uint16_t>(a_u.y >> 16)), g_lo.w);
            s_ag[lane * 8u + 4u] = __fmul_rn(q4df_bf16_f32(static_cast<uint16_t>(a_u.z & 0xFFFFu)), g_hi.x);
            s_ag[lane * 8u + 5u] = __fmul_rn(q4df_bf16_f32(static_cast<uint16_t>(a_u.z >> 16)), g_hi.y);
            s_ag[lane * 8u + 6u] = __fmul_rn(q4df_bf16_f32(static_cast<uint16_t>(a_u.w & 0xFFFFu)), g_hi.z);
            s_ag[lane * 8u + 7u] = __fmul_rn(q4df_bf16_f32(static_cast<uint16_t>(a_u.w >> 16)), g_hi.w);
        }
        __syncthreads();

        if (warp < a.top_k) {
            const uint32_t cid = s_sel_id[warp];
            if (cid < a.vocab_size) {
                const uint4 b_u = ds_ldw(reinterpret_cast<const uint4*>(B + static_cast<size_t>(cid) * R) + lane);
                float dot = __fmul_rn(s_ag[lane * 8u + 0u], q4df_bf16_f32(static_cast<uint16_t>(b_u.x & 0xFFFFu)));
                dot = fmaf(s_ag[lane * 8u + 1u], q4df_bf16_f32(static_cast<uint16_t>(b_u.x >> 16)), dot);
                dot = fmaf(s_ag[lane * 8u + 2u], q4df_bf16_f32(static_cast<uint16_t>(b_u.y & 0xFFFFu)), dot);
                dot = fmaf(s_ag[lane * 8u + 3u], q4df_bf16_f32(static_cast<uint16_t>(b_u.y >> 16)), dot);
                dot = fmaf(s_ag[lane * 8u + 4u], q4df_bf16_f32(static_cast<uint16_t>(b_u.z & 0xFFFFu)), dot);
                dot = fmaf(s_ag[lane * 8u + 5u], q4df_bf16_f32(static_cast<uint16_t>(b_u.z >> 16)), dot);
                dot = fmaf(s_ag[lane * 8u + 6u], q4df_bf16_f32(static_cast<uint16_t>(b_u.w & 0xFFFFu)), dot);
                dot = fmaf(s_ag[lane * 8u + 7u], q4df_bf16_f32(static_cast<uint16_t>(b_u.w >> 16)), dot);
                dot = q4df_warp_sum(dot);
                if (lane == 0u) {
                    s_score[warp] = __fadd_rn(s_sel_val[warp], dot);
                }
            } else if (lane == 0u) {
                s_score[warp] = Q4DF_NEG_INF;
            }
        }
        __syncthreads();

        if (tid < a.top_k) {
            const uint32_t cid = s_sel_id[tid];
            if (a.dbg_cand != 0u) {
                q4df_p<uint32_t>(a.dbg_cand)[static_cast<size_t>(e) * a.top_k + tid] = cid;
            }
            if (a.dbg_unary != 0u) {
                q4df_p<float>(a.dbg_unary)[static_cast<size_t>(e) * a.top_k + tid] = s_sel_val[tid];
            }
            if (a.dbg_scores != 0u) {
                q4df_p<float>(a.dbg_scores)[static_cast<size_t>(e) * a.top_k + tid] = s_score[tid];
            }
        }
        __syncthreads();

        if (tid < 16u) {
            const uint32_t cid0 = s_sel_id[tid];
            float bv = (cid0 < a.vocab_size) ? s_score[tid] : Q4DF_NEG_INF;
            uint32_t bi = (cid0 < a.vocab_size) ? cid0 : 0xFFFFFFFFu;
#pragma unroll
            for (int j = 8; j > 0; j >>= 1) {
                const float ov = __shfl_xor_sync(0x0000ffffu, bv, j, 16);
                const uint32_t oi = __shfl_xor_sync(0x0000ffffu, bi, j, 16);
                if (oi != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || q4df_better(ov, oi, bv, bi))) {
                    bv = ov;
                    bi = oi;
                }
            }
            const float ev = (cid0 < a.vocab_size && bi < a.vocab_size)
                ? expf(__fsub_rn(s_score[tid], bv))
                : 0.0f;
            float se = ev;
#pragma unroll
            for (int j = 8; j > 0; j >>= 1) {
                se = __fadd_rn(se, __shfl_xor_sync(0x0000ffffu, se, j, 16));
            }
            if (tid == 0u) {
                const float conf = (se > 0.0f) ? __fdiv_rn(1.0f, se) : 0.0f;
                st->tok[e] = bi;
                st->conf[e] = conf;
                s_prev = bi;
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Host launchers
// ---------------------------------------------------------------------------

template <typename... KArgs, typename... Args>
static int32_t q4df_launch(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, uint64_t stream, Args&&... args) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    return static_cast<int32_t>(loopy_launch_pdl(kernel, grid, block, smem, st, std::forward<Args>(args)...));
}

extern "C" int32_t loopy_cuda_q4df_embed(uint64_t stream, const Q4DfEmbedArgs* args) {
    const Q4DfEmbedArgs a = *args;
    if (a.len == 0u || a.len > DS_MAX_TOK || a.d == 0u || a.embd.n_cols != a.d) return Q4DF_BAD;
    return q4df_launch(q4df_embed_kernel, dim3(a.len), dim3(256), 0, stream, a);
}

extern "C" int32_t loopy_cuda_q4df_tap_concat(uint64_t stream, const Q4DfTapConcatArgs* args) {
    const Q4DfTapConcatArgs a = *args;
    if (a.n_taps == 0u || a.n_taps > Q4DF_MAX_TAPS || a.n_tok == 0u || a.n_tok > DS_MAX_TOK || (a.d & 3u) != 0u) {
        return Q4DF_BAD;
    }
    return q4df_launch(q4df_tap_concat_kernel, dim3(a.n_taps, a.n_tok), dim3(256), 0, stream, a);
}

extern "C" int32_t loopy_cuda_q4df_ctx_kv_store(uint64_t stream, const Q4DfCtxStoreArgs* args) {
    const Q4DfCtxStoreArgs a = *args;
    if (a.n_layers == 0u || a.n_layers > Q4DF_MAX_LAYERS || a.n_tok == 0u || a.n_tok > DS_MAX_TOK) return Q4DF_BAD;
    if (a.head_dim == 0u || a.head_dim > 256u || a.rope_dim > a.head_dim || (a.rope_dim & 1u) != 0u) return Q4DF_BAD;
    if (a.ring_cap == 0u || (a.ring_cap & (a.ring_cap - 1u)) != 0u) return Q4DF_BAD;
    return q4df_launch(q4df_ctx_kv_store_kernel, dim3(a.n_layers * a.n_kv_heads, a.n_tok), dim3(128), 0, stream, a);
}

extern "C" int32_t loopy_cuda_q4df_grouped_conv(uint64_t stream, const Q4DfConvArgs* args) {
    const Q4DfConvArgs a = *args;
    if (a.block_size == 0u || a.block_size > DS_MAX_TOK || a.d == 0u || (a.d & 255u) != 0u) return Q4DF_BAD;
    if (a.num_groups == 0u || a.side > 1u || a.x == a.out) return Q4DF_BAD;
    return q4df_launch(q4df_grouped_conv_kernel, dim3(a.d >> 8, a.block_size), dim3(256), 0, stream, a);
}

extern "C" int32_t loopy_cuda_q4df_attn(uint64_t stream, const Q4DfAttnArgs* args) {
    const Q4DfAttnArgs a = *args;
    if (a.len == 0u || a.len > DS_MAX_TOK || a.n_kv_heads == 0u || a.n_heads != a.n_kv_heads * 8u) return Q4DF_BAD;
    if (a.head_dim != 128u || a.rope_dim > a.head_dim || (a.rope_dim & 1u) != 0u) return Q4DF_BAD;
    if (a.ring_cap == 0u || (a.ring_cap & (a.ring_cap - 1u)) != 0u) return Q4DF_BAD;
    if (a.n_splits == 0u || a.n_splits > Q4DF_ATTN_MAX_SPLITS) return Q4DF_BAD;
    static const bool attn_v2 = getenv("LOOPY_Q4DF_ATTN_V2") == nullptr
        || getenv("LOOPY_Q4DF_ATTN_V2")[0] != '0';
    if (attn_v2) {
        Q4DfAttnArgs b = a;
        static const int env_sp = [] {
            const char* v = getenv("LOOPY_Q4DF_ATTN_SPLITS");
            return (v != nullptr && v[0] != '\0') ? atoi(v) : 64;
        }();
        if (env_sp > 0 && static_cast<uint32_t>(env_sp) <= b.n_splits) {
            b.n_splits = static_cast<uint32_t>(env_sp);
        }
        int32_t err = q4df_launch(
            q4df_qkv_norm_rope_kernel,
            dim3(b.n_heads + b.n_kv_heads, b.len), dim3(128), 0, stream, b
        );
        if (err != 0) return err;
        const uint32_t n_t_tiles = (b.len + 3u) >> 2;
        err = q4df_launch(
            q4df_causal_attn_split_v2_kernel<8u, 4u, 4u>,
            dim3(b.n_splits * b.n_kv_heads, n_t_tiles), dim3(256), 0, stream, b
        );
        if (err != 0) return err;
        return q4df_launch(q4df_causal_attn_reduce_kernel, dim3(b.n_heads, b.len), dim3(b.head_dim), 0, stream, b);
    }
    const size_t smem_p1 = static_cast<size_t>(8u + 2u * a.len) * a.head_dim;
    const size_t smem_p2 = static_cast<size_t>(Q4DF_WARPS) * (a.head_dim + 2u);
    const size_t smem = (smem_p1 > smem_p2 ? smem_p1 : smem_p2) * sizeof(float);
    if (smem > 48u * 1024u) return Q4DF_BAD;
    const dim3 grid_split(a.n_splits * a.n_kv_heads, a.len);
    int32_t err = q4df_launch(q4df_causal_attn_split_kernel<8u, 4u>, grid_split, dim3(256), smem, stream, a);
    if (err != 0) return err;
    return q4df_launch(q4df_causal_attn_reduce_kernel, dim3(a.n_heads, a.len), dim3(a.head_dim), 0, stream, a);
}

extern "C" int32_t loopy_cuda_q4df_select(uint64_t stream, const Q4DfSelectArgs* args) {
    const Q4DfSelectArgs a = *args;
    if (a.n_draft == 0u || a.n_draft >= DS_MAX_TOK || a.top_k != Q4DF_TOP_K || a.rank != Q4DF_SELECTOR_RANK) return Q4DF_BAD;
    if (a.n_ctas == 0u || a.n_ctas > Q4DF_TOPK_CTAS || a.n_short == 0u || a.n_base > a.n_short) return Q4DF_BAD;
    if ((a.codebook_a & 15u) != 0u || (a.codebook_b & 15u) != 0u || (a.g & 15u) != 0u) return Q4DF_BAD;
    int32_t err = q4df_launch(q4df_topk16_stage1_kernel, dim3(a.n_ctas, a.n_draft), dim3(256), 0, stream, a);
    if (err != 0) return err;
    static const bool select_v2 = getenv("LOOPY_Q4DF_SELECT_V2") == nullptr
        || getenv("LOOPY_Q4DF_SELECT_V2")[0] != '0';
    if (select_v2) {
        err = q4df_launch(q4df_topk16_stage2_kernel, dim3(a.n_draft), dim3(256), 0, stream, a);
        if (err != 0) return err;
        return q4df_launch(q4df_selector_walk_v2_kernel, dim3(1), dim3(512), 0, stream, a);
    }
    return q4df_launch(q4df_selector_walk_kernel, dim3(1), dim3(256), 0, stream, a);
}
