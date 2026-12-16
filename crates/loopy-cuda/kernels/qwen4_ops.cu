#include "common.cuh"
#include <mutex>
#include <stdlib.h>

// ---------------------------------------------------------------------------
// Qwen4-35B-A3B (`qwen4exp`) Architectural CUDA Kernels
// Exact FP32 math matching docs/qwen4_35b_a3b_spec.md §4 line-for-line.
// Supports single-token CUDA-Graph-safe decode (DeviceStepState), multi-token
// prefill/verify, and concurrent batched decode (Batch-8 / Batch-16).
// ---------------------------------------------------------------------------

struct Qwen4QsaCommitDesc {
    uint64_t kv_k;
    uint64_t kv_v;
    uint64_t k_raw;
    uint64_t k_pool;
    uint64_t idx_k_norm;
};

namespace {

__device__ __forceinline__ float qwen4_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float qwen4_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float qwen4_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// Precomputed 1 / powf(1e7f, 2*j/64) for Qwen4 IMRoPE (rope_dim = 64, rope_theta = 1e7).
__constant__ float kQwen4ImropeInvFreq1e7[32] = {
    0x1.0000000000000p+0f,  0x1.3566560000000p-1f,  0x1.75f0340000000p-2f,  0x1.c3f06c0000000p-3f,
    0x1.111aee0000000p-3f,  0x1.4a12ae0000000p-4f,  0x1.8eec7e0000000p-5f,  0x1.e222ec0000000p-6f,
    0x1.235a720000000p-6f,  0x1.6020a40000000p-7f,  0x1.a994280000000p-8f,  0x1.012cfa0000000p-8f,
    0x1.36d21a0000000p-9f,  0x1.77a7d80000000p-10f, 0x1.c603c40000000p-11f, 0x1.125c040000000p-11f,
    0x1.4b96be0000000p-12f, 0x1.90c1820000000p-13f, 0x1.e459c60000000p-14f, 0x1.24b0fe0000000p-14f,
    0x1.61bea20000000p-15f, 0x1.ab88840000000p-16f, 0x1.025b580000000p-16f, 0x1.383f880000000p-17f,
    0x1.7961820000000p-18f, 0x1.c8198c0000000p-19f, 0x1.139e960000000p-19f, 0x1.4d1c980000000p-20f,
    0x1.9298ac0000000p-21f, 0x1.e693380000000p-22f, 0x1.26091c0000000p-22f, 0x1.635e880000000p-23f,
};

// Exact partial NeoX / IMRoPE for text-only inputs (n_rot = 64, dims >= rope_dim untouched).
__device__ __forceinline__ void apply_qwen4_partial_imrope(
    float* __restrict__ vec,
    uint32_t pos,
    uint32_t rope_dim,
    float rope_theta,
    uint32_t tid,
    uint32_t stride
) {
    const uint32_t half = rope_dim >> 1;
    const float pos_f = static_cast<float>(pos);
    const float rope_dim_f = static_cast<float>(rope_dim);
    const bool fast_1e7 = (rope_dim == 64u) && (rope_theta == 10000000.0f);
    for (uint32_t j = tid; j < half; j += stride) {
        const float inv_freq = fast_1e7
            ? kQwen4ImropeInvFreq1e7[j]
            : (1.0f / powf(rope_theta, 2.0f * static_cast<float>(j) / rope_dim_f));
        float s, c;
        sincosf(pos_f * inv_freq, &s, &c);
        const float x0 = vec[j];
        const float x1 = vec[j + half];
        vec[j]        = x0 * c - x1 * s;
        vec[j + half] = x0 * s + x1 * c;
    }
}

__device__ __forceinline__ uint32_t resolve_qwen4_pos(
    uint32_t tok,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    const uint32_t* __restrict__ batch_pos
) {
    if (batch_pos != nullptr) {
        return loopy_ld_act(&batch_pos[tok]);
    }
    if (indirect_pos == 5) {
        return imm_start_pos + tok;
    }
    if (indirect_pos == 6) {
        return loopy_ld_act(&state->cur_pos) - 2u + tok;
    }
    if (indirect_pos == 3) {
        return loopy_ld_act(&state->cur_pos) - 1u + tok;
    }
    if (indirect_pos == 2) {
        return loopy_ld_act(&state->cur_pos) + imm_start_pos + tok;
    }
    if (indirect_pos) {
        return loopy_ld_act(&state->cur_pos) + tok;
    }
    return imm_start_pos + tok;
}

} // namespace

// ---------------------------------------------------------------------------
// 1. 4-Stream Hyper-Connections (HC)
// ---------------------------------------------------------------------------

__global__ void qwen4_hc_init_kernel(
    const float* __restrict__ embd,    // [n_tok, d]
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    float* __restrict__ res_hc         // [n_tok, hc, d]
) {
    LOOPY_PDL_ENTRY();
    const uint32_t t = blockIdx.y;
    if (t >= n_tok) return;
    if ((d & 3u) == 0u) {
        const uint32_t d4 = d >> 2;
        const uint32_t i4 = blockIdx.x * blockDim.x + threadIdx.x;
        if (i4 >= d4) return;
        const float4 v = loopy_ld_act(&reinterpret_cast<const float4*>(embd + static_cast<size_t>(t) * d)[i4]);
        for (uint32_t s = 0u; s < hc; ++s) {
            reinterpret_cast<float4*>(res_hc + (static_cast<size_t>(t) * hc + s) * d)[i4] = v;
        }
    } else {
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= d) return;
        const float v = loopy_ld_act(&embd[static_cast<size_t>(t) * d + i]);
        for (uint32_t s = 0u; s < hc; ++s) {
            res_hc[(static_cast<size_t>(t) * hc + s) * d + i] = v;
        }
    }
}

template <bool kPdl = true>
__global__ void qwen4_grouped_rmsnorm_kernel(
    const float* __restrict__ x,       // [n_tok, hc, d]
    const float* __restrict__ w,       // [hc, d] (optional)
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    float eps,
    float* __restrict__ out            // [n_tok, hc, d] (may alias x)
) {
    LOOPY_PDL_ENTRY_IF(kPdl);
    __shared__ float smem_warp[8];
    const uint32_t s = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (s >= hc || t >= n_tok) return;

    const size_t base = (static_cast<size_t>(t) * hc + s) * d;
    const float* xs = x + base;
    float* os = out + base;
    const float* ws = (w != nullptr) ? (w + static_cast<size_t>(s) * d) : nullptr;

    float sq = 0.0f;
    if ((d & 3u) == 0u) {
        const uint32_t d4 = d >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xs);
        float4* o4 = reinterpret_cast<float4*>(os);
        if (d4 <= blockDim.x * 2u) {
            const uint32_t i0 = threadIdx.x;
            const uint32_t i1 = threadIdx.x + blockDim.x;
            float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (i0 < d4) {
                v0 = loopy_ld_act(&x4[i0]);
                sq = fmaf(v0.x, v0.x, sq);
                sq = fmaf(v0.y, v0.y, sq);
                sq = fmaf(v0.z, v0.z, sq);
                sq = fmaf(v0.w, v0.w, sq);
            }
            if (i1 < d4) {
                v1 = loopy_ld_act(&x4[i1]);
                sq = fmaf(v1.x, v1.x, sq);
                sq = fmaf(v1.y, v1.y, sq);
                sq = fmaf(v1.z, v1.z, sq);
                sq = fmaf(v1.w, v1.w, sq);
            }
            sq = block_reduce_sum(sq, smem_warp);
            const float inv = rsqrtf((sq / static_cast<float>(d)) + eps);
            if (ws != nullptr) {
                const float4* w4 = reinterpret_cast<const float4*>(ws);
                if (i0 < d4) {
                    const float4 g0 = __ldg(&w4[i0]);
                    o4[i0] = make_float4(v0.x * inv * g0.x, v0.y * inv * g0.y, v0.z * inv * g0.z, v0.w * inv * g0.w);
                }
                if (i1 < d4) {
                    const float4 g1 = __ldg(&w4[i1]);
                    o4[i1] = make_float4(v1.x * inv * g1.x, v1.y * inv * g1.y, v1.z * inv * g1.z, v1.w * inv * g1.w);
                }
            } else {
                if (i0 < d4) {
                    o4[i0] = make_float4(v0.x * inv, v0.y * inv, v0.z * inv, v0.w * inv);
                }
                if (i1 < d4) {
                    o4[i1] = make_float4(v1.x * inv, v1.y * inv, v1.z * inv, v1.w * inv);
                }
            }
        } else {
            for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
                const float4 v = loopy_ld_act(&x4[i]);
                sq = fmaf(v.x, v.x, sq);
                sq = fmaf(v.y, v.y, sq);
                sq = fmaf(v.z, v.z, sq);
                sq = fmaf(v.w, v.w, sq);
            }
            sq = block_reduce_sum(sq, smem_warp);
            const float inv = rsqrtf((sq / static_cast<float>(d)) + eps);
            if (ws != nullptr) {
                const float4* w4 = reinterpret_cast<const float4*>(ws);
                for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
                    const float4 v = loopy_ld_act(&x4[i]);
                    const float4 g = __ldg(&w4[i]);
                    o4[i] = make_float4(v.x * inv * g.x, v.y * inv * g.y, v.z * inv * g.z, v.w * inv * g.w);
                }
            } else {
                for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
                    const float4 v = loopy_ld_act(&x4[i]);
                    o4[i] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
                }
            }
        }
    } else {
        for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
            const float v = loopy_ld_act(&xs[i]);
            sq = fmaf(v, v, sq);
        }
        sq = block_reduce_sum(sq, smem_warp);
        const float inv = rsqrtf((sq / static_cast<float>(d)) + eps);
        for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
            const float v = loopy_ld_act(&xs[i]);
            const float g = (ws != nullptr) ? __ldg(&ws[i]) : 1.0f;
            os[i] = v * inv * g;
        }
    }
}

template <bool kPdl = true>
__global__ void qwen4_hc_silu_scale_split_kernel(
    const float* __restrict__ lo_inject, // [n_tok, in_stride]
    uint32_t n_tok,
    uint32_t hc,
    uint32_t hc_lr,
    float* __restrict__ lo_out,          // [n_tok, hc_lr] (optional if hc_lr == 0)
    float* __restrict__ inject_out       // [n_tok, hc] (nullptr on final head)
) {
    LOOPY_PDL_ENTRY_IF(kPdl);
    const uint32_t t = blockIdx.y;
    if (t >= n_tok) return;
    const uint32_t in_stride = (inject_out != nullptr) ? (hc_lr + hc) : hc_lr;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= in_stride) return;

    const float inv_hc = 1.0f / static_cast<float>(hc);
    const float v = loopy_ld_act(&lo_inject[static_cast<size_t>(t) * in_stride + i]) * inv_hc;
    if (i < hc_lr) {
        if (lo_out != nullptr) {
            lo_out[static_cast<size_t>(t) * hc_lr + i] = qwen4_silu(v);
        }
    } else if (inject_out != nullptr) {
        inject_out[static_cast<size_t>(t) * hc + (i - hc_lr)] = v;
    }
}

template <bool kPdl = true>
__global__ void qwen4_hc_gate_collapse_kernel(
    const float* __restrict__ xn,      // [n_tok, hc, d]
    const float* __restrict__ gate,    // [n_tok, hc, d]
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    float* __restrict__ cur_out        // [n_tok, d]
) {
    LOOPY_PDL_ENTRY_IF(kPdl);
    const uint32_t t = blockIdx.y;
    if (t >= n_tok) return;
    const float inv_hc = 1.0f / static_cast<float>(hc);

    if ((d & 3u) == 0u) {
        const uint32_t d4 = d >> 2;
        const uint32_t i4 = blockIdx.x * blockDim.x + threadIdx.x;
        if (i4 >= d4) return;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t s = 0u; s < hc; ++s) {
            const size_t off = (static_cast<size_t>(t) * hc + s) * d;
            const float4 xv = loopy_ld_act(&reinterpret_cast<const float4*>(xn + off)[i4]);
            const float4 gv = loopy_ld_act(&reinterpret_cast<const float4*>(gate + off)[i4]);
            acc.x = fmaf(xv.x, qwen4_sigmoid(gv.x), acc.x);
            acc.y = fmaf(xv.y, qwen4_sigmoid(gv.y), acc.y);
            acc.z = fmaf(xv.z, qwen4_sigmoid(gv.z), acc.z);
            acc.w = fmaf(xv.w, qwen4_sigmoid(gv.w), acc.w);
        }
        reinterpret_cast<float4*>(cur_out + static_cast<size_t>(t) * d)[i4] = make_float4(
            acc.x * inv_hc, acc.y * inv_hc, acc.z * inv_hc, acc.w * inv_hc
        );
    } else {
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= d) return;
        float acc = 0.0f;
        for (uint32_t s = 0u; s < hc; ++s) {
            const size_t off = (static_cast<size_t>(t) * hc + s) * d + i;
            acc = fmaf(loopy_ld_act(&xn[off]), qwen4_sigmoid(loopy_ld_act(&gate[off])), acc);
        }
        cur_out[static_cast<size_t>(t) * d + i] = acc * inv_hc;
    }
}

template <bool kPdl = true>
__global__ void qwen4_hc_post_combine_kernel(
    float* __restrict__ res_hc,        // [n_tok, hc, d] in-place
    const float* __restrict__ block_out, // [n_tok, d]
    const float* __restrict__ inject,  // [n_tok, hc]
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d
) {
    LOOPY_PDL_ENTRY_IF(kPdl);
    const uint32_t t = blockIdx.y;
    if (t >= n_tok) return;

    if ((d & 3u) == 0u) {
        const uint32_t d4 = d >> 2;
        const uint32_t i4 = blockIdx.x * blockDim.x + threadIdx.x;
        if (i4 >= d4) return;
        const float4 bv = loopy_ld_act(&reinterpret_cast<const float4*>(block_out + static_cast<size_t>(t) * d)[i4]);
        for (uint32_t s = 0u; s < hc; ++s) {
            const float w = 2.0f * qwen4_sigmoid(loopy_ld_act(&inject[static_cast<size_t>(t) * hc + s]));
            float4* rp = reinterpret_cast<float4*>(res_hc + (static_cast<size_t>(t) * hc + s) * d);
            float4 rv = loopy_ld_act(&rp[i4]);
            rv.x = fmaf(w, bv.x, rv.x);
            rv.y = fmaf(w, bv.y, rv.y);
            rv.z = fmaf(w, bv.z, rv.z);
            rv.w = fmaf(w, bv.w, rv.w);
            rp[i4] = rv;
        }
    } else {
        const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= d) return;
        const float bv = loopy_ld_act(&block_out[static_cast<size_t>(t) * d + i]);
        for (uint32_t s = 0u; s < hc; ++s) {
            const float w = 2.0f * qwen4_sigmoid(loopy_ld_act(&inject[static_cast<size_t>(t) * hc + s]));
            const size_t off = (static_cast<size_t>(t) * hc + s) * d + i;
            res_hc[off] = fmaf(w, bv, loopy_ld_act(&res_hc[off]));
        }
    }
}


// Fused qwen4_hc_post_combine_kernel + qwen4_grouped_rmsnorm_kernel for one stream per CTA
// (grid = (hc, n_tok), 256 threads, d % 4 == 0, d / 4 <= 4 * blockDim.x). Per element it runs
// the same fmaf as post_combine, then the same sum-of-squares order, block reduction and scaling
// as grouped_rmsnorm, so res_hc and out are bit-identical to the two-kernel sequence.
template <bool kPdl = true>
__global__ void qwen4_hc_post_combine_rmsnorm_kernel(
    float* __restrict__ res_hc,          // [n_tok, hc, d] in-place
    const float* __restrict__ block_out, // [n_tok, d]
    const float* __restrict__ inject,    // [n_tok, hc]
    const float* __restrict__ w,         // [hc, d] (optional)
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    float eps,
    float* __restrict__ out              // [n_tok, hc, d]
) {
    const uint32_t s = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t d4 = d >> 2;
    float4 gw[4];
    const float4* w4 = (w != nullptr && s < hc && t < n_tok)
        ? reinterpret_cast<const float4*>(w + static_cast<size_t>(s) * d)
        : nullptr;
    if (w4 != nullptr) {
#pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) {
            const uint32_t i = threadIdx.x + k * blockDim.x;
            if (i < d4) gw[k] = __ldg(&w4[i]);
        }
    }
    LOOPY_PDL_ENTRY_IF(kPdl);
    __shared__ float smem_warp[8];
    if (s >= hc || t >= n_tok) return;

    const size_t base = (static_cast<size_t>(t) * hc + s) * d;
    float4* r4 = reinterpret_cast<float4*>(res_hc + base);
    const float4* b4 = reinterpret_cast<const float4*>(block_out + static_cast<size_t>(t) * d);
    const float wgt = 2.0f * qwen4_sigmoid(loopy_ld_act(&inject[static_cast<size_t>(t) * hc + s]));

    float4 v[4];
    float sq = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < 4u; ++k) {
        const uint32_t i = threadIdx.x + k * blockDim.x;
        if (i < d4) {
            const float4 bv = loopy_ld_act(&b4[i]);
            float4 rv = loopy_ld_act(&r4[i]);
            rv.x = fmaf(wgt, bv.x, rv.x);
            rv.y = fmaf(wgt, bv.y, rv.y);
            rv.z = fmaf(wgt, bv.z, rv.z);
            rv.w = fmaf(wgt, bv.w, rv.w);
            r4[i] = rv;
            v[k] = rv;
            sq = fmaf(rv.x, rv.x, sq);
            sq = fmaf(rv.y, rv.y, sq);
            sq = fmaf(rv.z, rv.z, sq);
            sq = fmaf(rv.w, rv.w, sq);
        }
    }
    sq = block_reduce_sum(sq, smem_warp);
    const float inv = rsqrtf((sq / static_cast<float>(d)) + eps);
    float4* o4 = reinterpret_cast<float4*>(out + base);
#pragma unroll
    for (uint32_t k = 0; k < 4u; ++k) {
        const uint32_t i = threadIdx.x + k * blockDim.x;
        if (i < d4) {
            const float4 x = v[k];
            if (w4 != nullptr) {
                const float4 g = gw[k];
                o4[i] = make_float4(x.x * inv * g.x, x.y * inv * g.y, x.z * inv * g.z, x.w * inv * g.w);
            } else {
                o4[i] = make_float4(x.x * inv, x.y * inv, x.z * inv, x.w * inv);
            }
        }
    }
}

// Fused 1-CTA-per-token (512 threads, d == 2048) post-combine + grouped RMSNorm for prefill.
__global__ void __launch_bounds__(512) qwen4_hc_post_combine_rmsnorm_1cta512_kernel(
    float* __restrict__ res_hc,          // [n_tok, hc, d] in-place
    const float* __restrict__ block_out, // [n_tok, d]
    const float* __restrict__ inject,    // [n_tok, hc]
    const float* __restrict__ w,         // [hc, d] (optional)
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    float eps,
    float* __restrict__ out              // [n_tok, hc, d]
) {
    const uint32_t t = blockIdx.x;
    const uint32_t i4 = threadIdx.x;
    if (t >= n_tok || i4 >= 512u) return;

    __shared__ float smem_warp[16];
    const float4 bv = loopy_ld_act(&reinterpret_cast<const float4*>(block_out + static_cast<size_t>(t) * d)[i4]);

    for (uint32_t s = 0u; s < hc; ++s) {
        const float inj_w = 2.0f * qwen4_sigmoid(loopy_ld_act(&inject[static_cast<size_t>(t) * hc + s]));
        const size_t base = (static_cast<size_t>(t) * hc + s) * d;
        float4* rp = reinterpret_cast<float4*>(res_hc + base);
        float4 rv = loopy_ld_act(&rp[i4]);
        rv.x = fmaf(inj_w, bv.x, rv.x);
        rv.y = fmaf(inj_w, bv.y, rv.y);
        rv.z = fmaf(inj_w, bv.z, rv.z);
        rv.w = fmaf(inj_w, bv.w, rv.w);
        rp[i4] = rv;

        float sq = fmaf(rv.x, rv.x, fmaf(rv.y, rv.y, fmaf(rv.z, rv.z, rv.w * rv.w)));
        sq = warp_reduce_sum(sq);
        if ((threadIdx.x & 31u) == 0u) {
            smem_warp[threadIdx.x >> 5] = sq;
        }
        __syncthreads();
        if (threadIdx.x < 32u) {
            float ws = (threadIdx.x < 16u) ? smem_warp[threadIdx.x] : 0.0f;
            ws += __shfl_xor_sync(0xFFFFFFFFu, ws, 8);
            ws += __shfl_xor_sync(0xFFFFFFFFu, ws, 4);
            ws += __shfl_xor_sync(0xFFFFFFFFu, ws, 2);
            ws += __shfl_xor_sync(0xFFFFFFFFu, ws, 1);
            if (threadIdx.x == 0u) smem_warp[0] = ws;
        }
        __syncthreads();

        const float inv = rsqrtf((smem_warp[0] / static_cast<float>(d)) + eps);
        float4* op = reinterpret_cast<float4*>(out + base);
        if (w != nullptr) {
            const float4* w4 = reinterpret_cast<const float4*>(w + static_cast<size_t>(s) * d);
            const float4 g = __ldg(&w4[i4]);
            op[i4] = make_float4(rv.x * inv * g.x, rv.y * inv * g.y, rv.z * inv * g.z, rv.w * inv * g.w);
        } else {
            op[i4] = make_float4(rv.x * inv, rv.y * inv, rv.z * inv, rv.w * inv);
        }
        if (s + 1u < hc) {
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------
// 2. PLE Fusion (Layer 1 only, §4.3)
// ---------------------------------------------------------------------------

__global__ void qwen4_ple_gate_norm_kernel(
    const float* __restrict__ key_raw,     // [n_tok, hc, d] or strided
    const float* __restrict__ value,       // [n_tok, d] or key_raw + hc * d
    const float* __restrict__ res_hc,      // [n_tok, hc, d]
    const float* __restrict__ norm_key,    // [hc, d]
    const float* __restrict__ norm_query,  // [hc, d]
    const float* __restrict__ norm_conv,   // [hc, d]
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    float eps,
    float* __restrict__ gated_out,         // [n_tok, hc, d]
    float* __restrict__ normed_out,        // [n_tok, hc, d]
    uint32_t kv_tok_stride = 0u
) {
    LOOPY_PDL_ENTRY();
    __shared__ float smem_warp[8];
    const uint32_t s = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (s >= hc || t >= n_tok) return;

    const size_t stream_off = (static_cast<size_t>(t) * hc + s) * d;
    const size_t w_off = static_cast<size_t>(s) * d;
    const size_t k_tok_stride = (kv_tok_stride > 0u) ? static_cast<size_t>(kv_tok_stride) : static_cast<size_t>(hc) * d;
    const size_t v_tok_stride = (kv_tok_stride > 0u) ? static_cast<size_t>(kv_tok_stride) : static_cast<size_t>(d);
    const float* k_ptr = key_raw + static_cast<size_t>(t) * k_tok_stride + static_cast<size_t>(s) * d;
    const float* q_ptr = res_hc + stream_off;
    const float* v_ptr = value + static_cast<size_t>(t) * v_tok_stride;
    const float* nk_ptr = norm_key + w_off;
    const float* nq_ptr = norm_query + w_off;
    const float* nc_ptr = norm_conv + w_off;
    float* g_out = gated_out + stream_off;
    float* n_out = normed_out + stream_off;

    // Pass 1: RMS norms for key and query.
    float sq_k = 0.0f;
    float sq_q = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        const float kv = loopy_ld_act(&k_ptr[i]);
        const float qv = loopy_ld_act(&q_ptr[i]);
        sq_k = fmaf(kv, kv, sq_k);
        sq_q = fmaf(qv, qv, sq_q);
    }
    sq_k = block_reduce_sum(sq_k, smem_warp);
    sq_q = block_reduce_sum(sq_q, smem_warp);
    const float inv_k = rsqrtf((sq_k / static_cast<float>(d)) + eps);
    const float inv_q = rsqrtf((sq_q / static_cast<float>(d)) + eps);

    // Pass 2: scaled dot product between RMS-normed key and query.
    float dot = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        const float kn = loopy_ld_act(&k_ptr[i]) * inv_k * __ldg(&nk_ptr[i]);
        const float qn = loopy_ld_act(&q_ptr[i]) * inv_q * __ldg(&nq_ptr[i]);
        dot = fmaf(kn, qn, dot);
    }
    dot = block_reduce_sum(dot, smem_warp) * rsqrtf(static_cast<float>(d));

    // Exact signed-sqrt sigmoid gate (§4.3 step 3).
    const float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
    const float gate = qwen4_sigmoid(sgn * sqrtf(fmaxf(fabsf(dot), 1.0e-6f)));

    // Pass 3: gated = value * gate, compute RMS norm for pre-conv norm.
    float sq_g = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        const float gv = loopy_ld_act(&v_ptr[i]) * gate;
        g_out[i] = gv;
        sq_g = fmaf(gv, gv, sq_g);
    }
    sq_g = block_reduce_sum(sq_g, smem_warp);
    const float inv_g = rsqrtf((sq_g / static_cast<float>(d)) + eps);

    // Pass 4: pre-conv grouped RMSNorm.
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        const float gv = loopy_ld_act(&v_ptr[i]) * gate;
        n_out[i] = gv * inv_g * __ldg(&nc_ptr[i]);
    }
}

template <uint32_t NT>
__device__ __forceinline__ float qwen4_ple_conv_scalar_update(
    float gv_plus_qv_0,
    float nv_0,
    float gv_plus_qv_1,
    float nv_1,
    const __half* __restrict__ s_cw,
    float* __restrict__ ple_conv_state,
    float* __restrict__ ple_conv_state_mid,
    size_t c,
    uint32_t c_local,
    size_t hc_d,
    uint32_t hist,
    uint32_t conv_kernel,
    uint32_t dilation,
    float* __restrict__ out_t1
) {
    float b[16];
    for (uint32_t i = 0u; i < hist; ++i) {
        b[i] = loopy_ld_act(&ple_conv_state[static_cast<size_t>(i) * hc_d + c]);
    }
    float w_reg[8];
    const size_t w_base = static_cast<size_t>(c_local) * conv_kernel;
    for (uint32_t k = 0u; k < conv_kernel; ++k) {
        w_reg[k] = __half2float(s_cw[w_base + k]);
    }
    float sum0 = 0.0f;
    for (uint32_t k = 0u; k + 1u < conv_kernel; ++k) {
        sum0 = fmaf(w_reg[k], b[k * dilation], sum0);
    }
    sum0 = fmaf(w_reg[conv_kernel - 1u], nv_0, sum0);
    const float out0 = gv_plus_qv_0 + qwen4_silu(sum0);
    for (uint32_t i = 0u; i + 1u < hist; ++i) {
        b[i] = b[i + 1u];
    }
    if (hist > 0u) {
        b[hist - 1u] = nv_0;
    }
    if (ple_conv_state_mid != nullptr) {
        for (uint32_t i = 0u; i < hist; ++i) {
            __stcs(&ple_conv_state_mid[static_cast<size_t>(i) * hc_d + c], b[i]);
        }
    }
    if constexpr (NT == 2u) {
        float sum1 = 0.0f;
        for (uint32_t k = 0u; k + 1u < conv_kernel; ++k) {
            sum1 = fmaf(w_reg[k], b[k * dilation], sum1);
        }
        sum1 = fmaf(w_reg[conv_kernel - 1u], nv_1, sum1);
        *out_t1 = gv_plus_qv_1 + qwen4_silu(sum1);
        for (uint32_t i = 0u; i + 1u < hist; ++i) {
            b[i] = b[i + 1u];
        }
        if (hist > 0u) {
            b[hist - 1u] = nv_1;
        }
    }
    for (uint32_t i = 0u; i < hist; ++i) {
        ple_conv_state[static_cast<size_t>(i) * hc_d + c] = b[i];
    }
    return out0;
}

template <uint32_t NT>
__global__ void __launch_bounds__(256) qwen4_ple_gate_norm_conv1d_add_kernel(
    const float* __restrict__ key_raw,
    const float* __restrict__ value,
    float* __restrict__ res_hc,
    const float* __restrict__ norm_key,
    const float* __restrict__ norm_query,
    const float* __restrict__ norm_conv,
    const __half* __restrict__ conv_w_f16,
    float* __restrict__ ple_conv_state,
    float* __restrict__ ple_conv_state_mid,
    uint32_t hc,
    uint32_t d,
    uint32_t conv_kernel,
    uint32_t dilation,
    uint32_t kv_tok_stride,
    float eps
) {
    extern __shared__ __half s_cw[];
    __shared__ float smem_warp[8];
    const uint32_t s = blockIdx.x;
    if (s >= hc) return;

    const uint32_t d4 = d >> 2;
    const size_t w4_off = (static_cast<size_t>(s) * d) >> 2;
    const float4* nk_ptr4 = reinterpret_cast<const float4*>(norm_key) + w4_off;
    const float4* nq_ptr4 = reinterpret_cast<const float4*>(norm_query) + w4_off;
    const float4* nc_ptr4 = reinterpret_cast<const float4*>(norm_conv) + w4_off;
    float4 nk4[2];
    float4 nq4[2];
    float4 nc4[2];
#pragma unroll
    for (uint32_t ch = 0u; ch < 2u; ++ch) {
        const uint32_t idx4 = threadIdx.x + ch * 256u;
        if (idx4 < d4) {
            nk4[ch] = __ldg(&nk_ptr4[idx4]);
            nq4[ch] = __ldg(&nq_ptr4[idx4]);
            nc4[ch] = __ldg(&nc_ptr4[idx4]);
        } else {
            nk4[ch] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            nq4[ch] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            nc4[ch] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    const __half* conv_w_stream = conv_w_f16 + static_cast<size_t>(s) * d * conv_kernel;
    const uint32_t total_cw = d * conv_kernel;
    for (uint32_t i = threadIdx.x; i < total_cw; i += 256u) {
        s_cw[i] = __ldg(&conv_w_stream[i]);
    }

    LOOPY_PDL_ENTRY();
    __syncthreads();

    const size_t k_tok_stride = (kv_tok_stride > 0u) ? static_cast<size_t>(kv_tok_stride) : static_cast<size_t>(hc) * d;
    const size_t v_tok_stride = (kv_tok_stride > 0u) ? static_cast<size_t>(kv_tok_stride) : static_cast<size_t>(d);

    float4 gv_plus_qv_0[2];
    float4 nv_0[2];
    float4 gv_plus_qv_1[2];
    float4 nv_1[2];
#pragma unroll
    for (uint32_t ch = 0u; ch < 2u; ++ch) {
        gv_plus_qv_0[ch] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        nv_0[ch] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        gv_plus_qv_1[ch] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        nv_1[ch] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

#pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) {
        const size_t k_base = static_cast<size_t>(t) * k_tok_stride + static_cast<size_t>(s) * d;
        const size_t stream_off = (static_cast<size_t>(t) * hc + s) * d;
        const float4* k4p = reinterpret_cast<const float4*>(key_raw + k_base);
        const float4* q4p = reinterpret_cast<const float4*>(res_hc + stream_off);
        const float4* v4p = reinterpret_cast<const float4*>(value + static_cast<size_t>(t) * v_tok_stride);

        float4 k_reg[2];
        float4 q_reg[2];
        float sq_k = 0.0f;
        float sq_q = 0.0f;
#pragma unroll
        for (uint32_t ch = 0u; ch < 2u; ++ch) {
            const uint32_t idx4 = threadIdx.x + ch * 256u;
            if (idx4 < d4) {
                const float4 kv = loopy_ld_act(&k4p[idx4]);
                const float4 qv = loopy_ld_act(&q4p[idx4]);
                k_reg[ch] = kv;
                q_reg[ch] = qv;
                sq_k = fmaf(kv.x, kv.x, sq_k);
                sq_k = fmaf(kv.y, kv.y, sq_k);
                sq_k = fmaf(kv.z, kv.z, sq_k);
                sq_k = fmaf(kv.w, kv.w, sq_k);
                sq_q = fmaf(qv.x, qv.x, sq_q);
                sq_q = fmaf(qv.y, qv.y, sq_q);
                sq_q = fmaf(qv.z, qv.z, sq_q);
                sq_q = fmaf(qv.w, qv.w, sq_q);
            }
        }
        sq_k = block_reduce_sum(sq_k, smem_warp);
        sq_q = block_reduce_sum(sq_q, smem_warp);
        const float inv_k = rsqrtf((sq_k / static_cast<float>(d)) + eps);
        const float inv_q = rsqrtf((sq_q / static_cast<float>(d)) + eps);

        float dot = 0.0f;
#pragma unroll
        for (uint32_t ch = 0u; ch < 2u; ++ch) {
            const uint32_t idx4 = threadIdx.x + ch * 256u;
            if (idx4 < d4) {
                const float4 kv = k_reg[ch];
                const float4 qv = q_reg[ch];
                const float4 nk = nk4[ch];
                const float4 nq = nq4[ch];
                dot = fmaf(kv.x * inv_k * nk.x, qv.x * inv_q * nq.x, dot);
                dot = fmaf(kv.y * inv_k * nk.y, qv.y * inv_q * nq.y, dot);
                dot = fmaf(kv.z * inv_k * nk.z, qv.z * inv_q * nq.z, dot);
                dot = fmaf(kv.w * inv_k * nk.w, qv.w * inv_q * nq.w, dot);
            }
        }
        dot = block_reduce_sum(dot, smem_warp) * rsqrtf(static_cast<float>(d));
        const float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
        const float gate = qwen4_sigmoid(sgn * sqrtf(fmaxf(fabsf(dot), 1.0e-6f)));

        float4 g_reg[2];
        float sq_g = 0.0f;
#pragma unroll
        for (uint32_t ch = 0u; ch < 2u; ++ch) {
            const uint32_t idx4 = threadIdx.x + ch * 256u;
            if (idx4 < d4) {
                const float4 vv = loopy_ld_act(&v4p[idx4]);
                const float4 qv = q_reg[ch];
                const float gx = vv.x * gate;
                const float gy = vv.y * gate;
                const float gz = vv.z * gate;
                const float gw = vv.w * gate;
                sq_g = fmaf(gx, gx, sq_g);
                sq_g = fmaf(gy, gy, sq_g);
                sq_g = fmaf(gz, gz, sq_g);
                sq_g = fmaf(gw, gw, sq_g);
                g_reg[ch] = make_float4(gx, gy, gz, gw);
                const float4 gp = make_float4(qv.x + gx, qv.y + gy, qv.z + gz, qv.w + gw);
                if (t == 0u) gv_plus_qv_0[ch] = gp;
                else         gv_plus_qv_1[ch] = gp;
            }
        }
        sq_g = block_reduce_sum(sq_g, smem_warp);
        const float inv_g = rsqrtf((sq_g / static_cast<float>(d)) + eps);
#pragma unroll
        for (uint32_t ch = 0u; ch < 2u; ++ch) {
            const uint32_t idx4 = threadIdx.x + ch * 256u;
            if (idx4 < d4) {
                const float4 nc = nc4[ch];
                const float4 gv = g_reg[ch];
                const float4 nr = make_float4(
                    gv.x * inv_g * nc.x,
                    gv.y * inv_g * nc.y,
                    gv.z * inv_g * nc.z,
                    gv.w * inv_g * nc.w
                );
                if (t == 0u) nv_0[ch] = nr;
                else         nv_1[ch] = nr;
            }
        }
    }

    const uint32_t hist = (conv_kernel - 1u) * dilation;
    const size_t hc_d = static_cast<size_t>(hc) * d;
#pragma unroll
    for (uint32_t ch = 0u; ch < 2u; ++ch) {
        const uint32_t idx4 = threadIdx.x + ch * 256u;
        if (idx4 < d4) {
            const uint32_t c0_loc = idx4 * 4u;
            const size_t c_base = static_cast<size_t>(s) * d + c0_loc;
            float out1_x = 0.0f;
            float out1_y = 0.0f;
            float out1_z = 0.0f;
            float out1_w = 0.0f;
            const float out0_x = qwen4_ple_conv_scalar_update<NT>(
                gv_plus_qv_0[ch].x, nv_0[ch].x, gv_plus_qv_1[ch].x, nv_1[ch].x,
                s_cw, ple_conv_state, ple_conv_state_mid, c_base + 0u, c0_loc + 0u, hc_d, hist, conv_kernel, dilation, &out1_x);
            const float out0_y = qwen4_ple_conv_scalar_update<NT>(
                gv_plus_qv_0[ch].y, nv_0[ch].y, gv_plus_qv_1[ch].y, nv_1[ch].y,
                s_cw, ple_conv_state, ple_conv_state_mid, c_base + 1u, c0_loc + 1u, hc_d, hist, conv_kernel, dilation, &out1_y);
            const float out0_z = qwen4_ple_conv_scalar_update<NT>(
                gv_plus_qv_0[ch].z, nv_0[ch].z, gv_plus_qv_1[ch].z, nv_1[ch].z,
                s_cw, ple_conv_state, ple_conv_state_mid, c_base + 2u, c0_loc + 2u, hc_d, hist, conv_kernel, dilation, &out1_z);
            const float out0_w = qwen4_ple_conv_scalar_update<NT>(
                gv_plus_qv_0[ch].w, nv_0[ch].w, gv_plus_qv_1[ch].w, nv_1[ch].w,
                s_cw, ple_conv_state, ple_conv_state_mid, c_base + 3u, c0_loc + 3u, hc_d, hist, conv_kernel, dilation, &out1_w);
            reinterpret_cast<float4*>(res_hc + static_cast<size_t>(s) * d)[idx4] =
                make_float4(out0_x, out0_y, out0_z, out0_w);
            if constexpr (NT == 2u) {
                reinterpret_cast<float4*>(res_hc + (static_cast<size_t>(hc) + s) * d)[idx4] =
                    make_float4(out1_x, out1_y, out1_z, out1_w);
            }
        }
    }
}

// Dilated causal depthwise conv1d (kern=4, dilation=3 -> hist=9) with F16 weights [channels, kern]
// + SiLU + residual add `res_hc += gated + conv_out`.
// Supports res_hc == nullptr (update ple_conv_state only, e.g., for rs_replay rollback)
// and batch_slots != nullptr (batched 1-token-per-slot state update via batch_slots[b]).
__global__ void qwen4_ple_dilated_conv1d_add_kernel(
    const float* __restrict__ normed,      // [n_tok, channels]
    const float* __restrict__ gated,       // [n_tok, channels] (may be nullptr if res_hc == nullptr)
    const __half* __restrict__ conv_w_f16, // [channels, conv_kernel] (GGML [conv_kernel, channels])
    float* __restrict__ ple_conv_state,    // [hist, channels] (or [max_slots, batch_state_stride])
    uint32_t n_tok,
    uint32_t channels,
    uint32_t conv_kernel,
    uint32_t dilation,
    const uint32_t* __restrict__ batch_slots, // nullptr for single-stream, else [n_tok] slot ids
    size_t batch_state_stride,
    float* __restrict__ res_hc,            // [n_tok, channels] in-place (nullptr = state-only replay)
    float* __restrict__ ple_conv_state_mid,  // nullable; snapshot after t=0 for K=1/K=2 ping-pong
    float* __restrict__ ple_conv_state_mid1 = nullptr, // nullable; snapshot after t=1 for K=2 ping-pong
    float* __restrict__ ple_conv_state_dst = nullptr   // nullable; write final state here instead of ple_conv_state
) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t hist = (conv_kernel - 1u) * dilation;
    float w_reg[8];
    if (c < channels && hist <= 16u && conv_kernel <= 8u && res_hc != nullptr) {
        const size_t w_base = static_cast<size_t>(c) * conv_kernel;
        for (uint32_t k = 0u; k < conv_kernel; ++k) {
            w_reg[k] = __half2float(__ldg(&conv_w_f16[w_base + k]));
        }
    }
    LOOPY_PDL_ENTRY();
    if (c >= channels) return;
    if (hist > 16u || conv_kernel > 8u) return;

    if (batch_slots != nullptr) {
        const uint32_t b = blockIdx.y;
        if (b >= n_tok) return;
        const uint32_t slot = loopy_ld_act(&batch_slots[b]);
        float* st_ptr = ple_conv_state + static_cast<size_t>(slot) * batch_state_stride;
        float buf[16];
        for (uint32_t s = 0u; s < hist; ++s) {
            buf[s] = loopy_ld_act(&st_ptr[static_cast<size_t>(s) * channels + c]);
        }
        const size_t off = static_cast<size_t>(b) * channels + c;
        const float cur = loopy_ld_act(&normed[off]);
        if (res_hc != nullptr) {
            float sum = 0.0f;
            for (uint32_t k = 0u; k + 1u < conv_kernel; ++k) {
                sum = fmaf(w_reg[k], buf[k * dilation], sum);
            }
            sum = fmaf(w_reg[conv_kernel - 1u], cur, sum);
            const float gv = (gated != nullptr) ? loopy_ld_act(&gated[off]) : 0.0f;
            res_hc[off] = loopy_ld_act(&res_hc[off]) + gv + qwen4_silu(sum);
        }
        for (uint32_t s = 0u; s + 1u < hist; ++s) {
            st_ptr[static_cast<size_t>(s) * channels + c] = buf[s + 1u];
        }
        if (hist > 0u) {
            st_ptr[static_cast<size_t>(hist - 1u) * channels + c] = cur;
        }
    } else {
        float buf[16];
        for (uint32_t s = 0u; s < hist; ++s) {
            buf[s] = loopy_ld_act(&ple_conv_state[static_cast<size_t>(s) * channels + c]);
        }
        for (uint32_t t = 0u; t < n_tok; ++t) {
            const size_t off = static_cast<size_t>(t) * channels + c;
            const float cur = loopy_ld_act(&normed[off]);
            if (res_hc != nullptr) {
                float sum = 0.0f;
                for (uint32_t k = 0u; k + 1u < conv_kernel; ++k) {
                    sum = fmaf(w_reg[k], buf[k * dilation], sum);
                }
                sum = fmaf(w_reg[conv_kernel - 1u], cur, sum);
                const float gv = (gated != nullptr) ? loopy_ld_act(&gated[off]) : 0.0f;
                res_hc[off] = loopy_ld_act(&res_hc[off]) + gv + qwen4_silu(sum);
            }
            for (uint32_t s = 0u; s + 1u < hist; ++s) {
                buf[s] = buf[s + 1u];
            }
            if (hist > 0u) {
                buf[hist - 1u] = cur;
            }
            if (t == 0u && ple_conv_state_mid != nullptr) {
                for (uint32_t s = 0u; s < hist; ++s) {
                    __stcs(&ple_conv_state_mid[static_cast<size_t>(s) * channels + c], buf[s]);
                }
            } else if (t == 1u && ple_conv_state_mid1 != nullptr) {
                for (uint32_t s = 0u; s < hist; ++s) {
                    __stcs(&ple_conv_state_mid1[static_cast<size_t>(s) * channels + c], buf[s]);
                }
            }
        }
        float* final_st = (ple_conv_state_dst != nullptr) ? ple_conv_state_dst : ple_conv_state;
        for (uint32_t s = 0u; s < hist; ++s) {
            final_st[static_cast<size_t>(s) * channels + c] = buf[s];
        }
    }
}

__global__ void qwen4_ple_dilated_conv1d_add_prefill_kernel(
    const float* __restrict__ normed,      // [n_tok, channels]
    const float* __restrict__ gated,       // [n_tok, channels]
    const __half* __restrict__ conv_w_f16, // [channels, conv_kernel]
    const float* __restrict__ ple_conv_state, // [hist, channels] (read-only here)
    uint32_t n_tok,
    uint32_t channels,
    uint32_t conv_kernel,
    uint32_t dilation,
    float* __restrict__ res_hc             // [n_tok, channels] in-place
) {
    constexpr uint32_t T_PER_CTA = 16u;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t0 = blockIdx.y * T_PER_CTA;
    const uint32_t hist = (conv_kernel - 1u) * dilation;
    if (c >= channels || t0 >= n_tok || hist > 16u || conv_kernel > 8u) return;
    const uint32_t t1 = min(n_tok, t0 + T_PER_CTA);

    float w_reg[8];
    const size_t w_base = static_cast<size_t>(c) * conv_kernel;
    for (uint32_t k = 0u; k < conv_kernel; ++k) {
        w_reg[k] = __half2float(__ldg(&conv_w_f16[w_base + k]));
    }

    for (uint32_t t = t0; t < t1; ++t) {
        float sum = 0.0f;
        for (uint32_t k = 0u; k + 1u < conv_kernel; ++k) {
            const int32_t src_t = static_cast<int32_t>(t) - static_cast<int32_t>((conv_kernel - 1u - k) * dilation);
            const float xv = (src_t >= 0)
                ? loopy_ld_act(&normed[static_cast<size_t>(src_t) * channels + c])
                : loopy_ld_act(&ple_conv_state[static_cast<size_t>(static_cast<int32_t>(hist) + src_t) * channels + c]);
            sum = fmaf(w_reg[k], xv, sum);
        }
        const size_t off = static_cast<size_t>(t) * channels + c;
        const float cur = loopy_ld_act(&normed[off]);
        sum = fmaf(w_reg[conv_kernel - 1u], cur, sum);
        const float gv = (gated != nullptr) ? loopy_ld_act(&gated[off]) : 0.0f;
        res_hc[off] = loopy_ld_act(&res_hc[off]) + gv + qwen4_silu(sum);
    }
}

__global__ void qwen4_ple_conv_state_update_kernel(
    const float* __restrict__ normed,
    float* __restrict__ ple_conv_state,
    uint32_t n_tok,
    uint32_t channels,
    uint32_t hist
) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels || hist == 0u || hist > 16u) return;
    for (uint32_t s = 0u; s < hist; ++s) {
        const int32_t src_t = static_cast<int32_t>(n_tok) - static_cast<int32_t>(hist) + static_cast<int32_t>(s);
        const float v = (src_t >= 0)
            ? loopy_ld_act(&normed[static_cast<size_t>(src_t) * channels + c])
            : loopy_ld_act(&ple_conv_state[static_cast<size_t>(static_cast<int32_t>(s) + static_cast<int32_t>(n_tok)) * channels + c]);
        ple_conv_state[static_cast<size_t>(s) * channels + c] = v;
    }
}

__device__ __forceinline__ void qwen4_ple_tree3_advance(
    const float* __restrict__ w_reg,
    float* __restrict__ buf,
    uint32_t conv_kernel,
    uint32_t dilation,
    uint32_t hist,
    const float* __restrict__ normed,
    const float* __restrict__ gated,
    float* __restrict__ res_hc,
    size_t off
) {
    const float cur = loopy_ld_act(&normed[off]);
    if (res_hc != nullptr) {
        float sum = 0.0f;
        for (uint32_t k = 0u; k + 1u < conv_kernel; ++k) {
            sum = fmaf(w_reg[k], buf[k * dilation], sum);
        }
        sum = fmaf(w_reg[conv_kernel - 1u], cur, sum);
        const float gv = (gated != nullptr) ? loopy_ld_act(&gated[off]) : 0.0f;
        res_hc[off] = loopy_ld_act(&res_hc[off]) + gv + qwen4_silu(sum);
    }
    for (uint32_t s = 0u; s + 1u < hist; ++s) {
        buf[s] = buf[s + 1u];
    }
    if (hist > 0u) {
        buf[hist - 1u] = cur;
    }
}

__global__ void qwen4_ple_dilated_conv1d_add_tree3_kernel(
    const float* __restrict__ normed,
    const float* __restrict__ gated,
    const __half* __restrict__ conv_w_f16,
    const float* __restrict__ ple_conv_state_in,
    float* __restrict__ ple_conv_state_mid,
    float* __restrict__ ple_conv_state_a,
    float* __restrict__ ple_conv_state_b,
    uint32_t channels,
    uint32_t conv_kernel,
    uint32_t dilation,
    float* __restrict__ res_hc
) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t hist = (conv_kernel - 1u) * dilation;
    float w_reg[8];
    if (c < channels && hist <= 16u && conv_kernel <= 8u && res_hc != nullptr) {
        const size_t w_base = static_cast<size_t>(c) * conv_kernel;
        for (uint32_t k = 0u; k < conv_kernel; ++k) {
            w_reg[k] = __half2float(__ldg(&conv_w_f16[w_base + k]));
        }
    }
    LOOPY_PDL_ENTRY();
    if (c >= channels || hist > 16u || conv_kernel > 8u) return;

    float buf_mid[16];
    for (uint32_t s = 0u; s < hist; ++s) {
        buf_mid[s] = loopy_ld_act(&ple_conv_state_in[static_cast<size_t>(s) * channels + c]);
    }

    qwen4_ple_tree3_advance(w_reg, buf_mid, conv_kernel, dilation, hist, normed, gated, res_hc, c);
    if (ple_conv_state_mid != nullptr) {
        for (uint32_t s = 0u; s < hist; ++s) {
            __stcs(&ple_conv_state_mid[static_cast<size_t>(s) * channels + c], buf_mid[s]);
        }
    }

    float buf_a[16];
    float buf_b[16];
    for (uint32_t s = 0u; s < hist; ++s) {
        buf_a[s] = buf_mid[s];
        buf_b[s] = buf_mid[s];
    }

    qwen4_ple_tree3_advance(
        w_reg, buf_a, conv_kernel, dilation, hist, normed, gated, res_hc,
        static_cast<size_t>(channels) + c
    );
    if (ple_conv_state_a != nullptr) {
        for (uint32_t s = 0u; s < hist; ++s) {
            ple_conv_state_a[static_cast<size_t>(s) * channels + c] = buf_a[s];
        }
    }

    qwen4_ple_tree3_advance(
        w_reg, buf_b, conv_kernel, dilation, hist, normed, gated, res_hc,
        static_cast<size_t>(2u) * channels + c
    );
    if (ple_conv_state_b != nullptr) {
        for (uint32_t s = 0u; s < hist; ++s) {
            ple_conv_state_b[static_cast<size_t>(s) * channels + c] = buf_b[s];
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Gated DeltaNet (30 layers, §4.5)
// ---------------------------------------------------------------------------

__global__ void qwen4_gdn_beta_decay_kernel(
    const float* __restrict__ ba_or_beta, // [n_tok, 2*H_v] if alpha_in==nullptr else [n_tok, H_v]
    const float* __restrict__ alpha_in,   // optional split alpha [n_tok, H_v]
    const float* __restrict__ dt_bias,    // [H_v]
    const float* __restrict__ ssm_a,      // [H_v]
    uint32_t n_tok,
    uint32_t n_v_heads,
    float* __restrict__ beta_out,         // [n_tok, H_v]
    float* __restrict__ g_out             // [n_tok, H_v]
) {
    LOOPY_PDL_ENTRY();
    const uint32_t h = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (h >= n_v_heads || t >= n_tok) return;

    float beta_raw;
    float alpha_raw;
    if (alpha_in == nullptr) {
        const size_t base = static_cast<size_t>(t) * (2u * n_v_heads);
        beta_raw = loopy_ld_act(&ba_or_beta[base + h]);
        alpha_raw = loopy_ld_act(&ba_or_beta[base + n_v_heads + h]);
    } else {
        const size_t base = static_cast<size_t>(t) * n_v_heads;
        beta_raw = loopy_ld_act(&ba_or_beta[base + h]);
        alpha_raw = loopy_ld_act(&alpha_in[base + h]);
    }

    const size_t out_idx = static_cast<size_t>(t) * n_v_heads + h;
    beta_out[out_idx] = qwen4_sigmoid(beta_raw);
    const float x = alpha_raw + __ldg(&dt_bias[h]);
    g_out[out_idx] = qwen4_softplus(x) * __ldg(&ssm_a[h]);
}

// Fused GDN causal depthwise conv1d + SiLU + Q/K/V split + exact L2 norm on Q and K.
// Each CTA owns one head in [0 .. 2*h_k + h_v - 1].
// Supports head_dim <= 256, qkv_stride (12288 for merged qkvz or 8192 contiguous),
// batch_slots != nullptr (batched 1-token-per-slot via batch_slots[b]), and
// q_out/k_out/v_out == nullptr for state-only replay.
__global__ void qwen4_gdn_conv1d_silu_l2norm_kernel(
    const float* __restrict__ qkv_in,      // [n_tok, qkv_stride]
    uint32_t qkv_stride,
    const float* __restrict__ conv_w,      // [conv_ch, conv_kernel] (GGML [conv_kernel, conv_ch])
    float* __restrict__ conv_state,        // [hist, conv_ch] (or [max_slots, batch_state_stride])
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    uint32_t conv_kernel,
    float eps,
    const uint32_t* __restrict__ batch_slots, // nullptr for single-stream, else [n_tok] slot ids
    size_t batch_state_stride,
    float* __restrict__ q_out,             // [n_tok, h_k, head_k_dim] (nullable)
    float* __restrict__ k_out,             // [n_tok, h_k, head_k_dim] (nullable)
    float* __restrict__ v_out,             // [n_tok, h_v, head_v_dim] (nullable)
    float* __restrict__ conv_state_mid,    // nullable; snapshot after t=0 for K=1/K=2 ping-pong
    float* __restrict__ conv_state_mid1 = nullptr // nullable; snapshot after t=1 for K=2 ping-pong
) {
    LOOPY_PDL_ENTRY();
    __shared__ float smem_warp[8];

    const uint32_t head_global = blockIdx.x;
    const uint32_t total_heads = 2u * h_k + h_v;
    if (head_global >= total_heads) return;

    const uint32_t key_dim = h_k * head_k_dim;
    const uint32_t val_dim = h_v * head_v_dim;
    const uint32_t conv_ch = 2u * key_dim + val_dim;
    const uint32_t hist = conv_kernel - 1u;
    if (hist > 7u || conv_kernel > 8u) return;

    const bool is_q = (head_global < h_k);
    const bool is_k = (!is_q && head_global < 2u * h_k);
    const uint32_t h_loc = is_q ? head_global : (is_k ? (head_global - h_k) : (head_global - 2u * h_k));
    const uint32_t hdim = (is_q || is_k) ? head_k_dim : head_v_dim;
    const uint32_t ch_base = is_q
        ? (h_loc * head_k_dim)
        : (is_k ? (key_dim + h_loc * head_k_dim) : (2u * key_dim + h_loc * head_v_dim));

    const bool write_out = is_q ? (q_out != nullptr) : (is_k ? (k_out != nullptr) : (v_out != nullptr));

    const uint32_t d0 = threadIdx.x;
    const uint32_t d1 = threadIdx.x + blockDim.x;
    const bool v0 = (d0 < hdim);
    const bool v1 = (d1 < hdim);

    float w0[8], w1[8];
    if (write_out) {
        if (v0) {
            const size_t wb = static_cast<size_t>(ch_base + d0) * conv_kernel;
            for (uint32_t k = 0u; k < conv_kernel; ++k) w0[k] = __ldg(&conv_w[wb + k]);
        }
        if (v1) {
            const size_t wb = static_cast<size_t>(ch_base + d1) * conv_kernel;
            for (uint32_t k = 0u; k < conv_kernel; ++k) w1[k] = __ldg(&conv_w[wb + k]);
        }
    }

    const bool is_batched = (batch_slots != nullptr);
    const uint32_t t_start = is_batched ? blockIdx.y : 0u;
    const uint32_t t_end = is_batched ? (blockIdx.y + 1u) : n_tok;
    if (t_start >= n_tok) return;

    float* st_ptr = is_batched
        ? (conv_state + static_cast<size_t>(loopy_ld_act(&batch_slots[blockIdx.y])) * batch_state_stride)
        : conv_state;

    float b0[8], b1[8];
    if (v0) {
        for (uint32_t s = 0u; s < hist; ++s) {
            b0[s] = loopy_ld_act(&st_ptr[static_cast<size_t>(s) * conv_ch + (ch_base + d0)]);
        }
    }
    if (v1) {
        for (uint32_t s = 0u; s < hist; ++s) {
            b1[s] = loopy_ld_act(&st_ptr[static_cast<size_t>(s) * conv_ch + (ch_base + d1)]);
        }
    }

    for (uint32_t t = t_start; t < t_end; ++t) {
        const float* in_row = qkv_in + static_cast<size_t>(t) * qkv_stride + ch_base;
        float y0 = 0.0f;
        float y1 = 0.0f;
        if (v0) {
            const float cur = loopy_ld_act(&in_row[d0]);
            if (write_out) {
                float sum = 0.0f;
                for (uint32_t k = 0u; k + 1u < conv_kernel; ++k) sum = fmaf(w0[k], b0[k], sum);
                sum = fmaf(w0[conv_kernel - 1u], cur, sum);
                y0 = qwen4_silu(sum);
            }
            for (uint32_t s = 0u; s + 1u < hist; ++s) b0[s] = b0[s + 1u];
            if (hist > 0u) b0[hist - 1u] = cur;
        }
        if (v1) {
            const float cur = loopy_ld_act(&in_row[d1]);
            if (write_out) {
                float sum = 0.0f;
                for (uint32_t k = 0u; k + 1u < conv_kernel; ++k) sum = fmaf(w1[k], b1[k], sum);
                sum = fmaf(w1[conv_kernel - 1u], cur, sum);
                y1 = qwen4_silu(sum);
            }
            for (uint32_t s = 0u; s + 1u < hist; ++s) b1[s] = b1[s + 1u];
            if (hist > 0u) b1[hist - 1u] = cur;
        }

        if (write_out) {
            if (is_q || is_k) {
                // Exact L2 norm: x / sqrt(sum(x^2) + eps) (NOT RMSNorm!).
                float sq = 0.0f;
                if (v0) sq = fmaf(y0, y0, sq);
                if (v1) sq = fmaf(y1, y1, sq);
                sq = block_reduce_sum(sq, smem_warp);
                const float inv = rsqrtf(sq + eps);
                float* dst = (is_q ? q_out : k_out) + (static_cast<size_t>(t) * h_k + h_loc) * head_k_dim;
                if (v0) dst[d0] = y0 * inv;
                if (v1) dst[d1] = y1 * inv;
            } else {
                float* dst = v_out + (static_cast<size_t>(t) * h_v + h_loc) * head_v_dim;
                if (v0) dst[d0] = y0;
                if (v1) dst[d1] = y1;
            }
        }
        if (t == 0u && !is_batched && conv_state_mid != nullptr) {
            if (v0) {
                for (uint32_t s = 0u; s < hist; ++s) {
                    __stcs(&conv_state_mid[static_cast<size_t>(s) * conv_ch + (ch_base + d0)], b0[s]);
                }
            }
            if (v1) {
                for (uint32_t s = 0u; s < hist; ++s) {
                    __stcs(&conv_state_mid[static_cast<size_t>(s) * conv_ch + (ch_base + d1)], b1[s]);
                }
            }
        } else if (t == 1u && !is_batched && conv_state_mid1 != nullptr) {
            if (v0) {
                for (uint32_t s = 0u; s < hist; ++s) {
                    __stcs(&conv_state_mid1[static_cast<size_t>(s) * conv_ch + (ch_base + d0)], b0[s]);
                }
            }
            if (v1) {
                for (uint32_t s = 0u; s < hist; ++s) {
                    __stcs(&conv_state_mid1[static_cast<size_t>(s) * conv_ch + (ch_base + d1)], b1[s]);
                }
            }
        }
    }

    if (v0) {
        for (uint32_t s = 0u; s < hist; ++s) {
            st_ptr[static_cast<size_t>(s) * conv_ch + (ch_base + d0)] = b0[s];
        }
    }
    if (v1) {
        for (uint32_t s = 0u; s < hist; ++s) {
            st_ptr[static_cast<size_t>(s) * conv_ch + (ch_base + d1)] = b1[s];
        }
    }
}

// Identical to qwen4_dot_f4 in qwen4_quant.cu (F32 small-m GEMV per-thread dot).
__device__ __forceinline__ float qwen4_ba_dot_f4(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

// 1-token single-stream GDN conv1d + SiLU + L2 norm fused in parallel with the F32 [beta | alpha]
// projection across grid = n_ba_rows + total_heads (128 CTAs -> 2x SM occupancy on RTX 5090):
// CTAs 0..n_ba_rows-1 compute ba rows (with exact gemv_f32_1tok_small_m_kernel math), while CTAs
// n_ba_rows..n_ba_rows+total_heads-1 prefetch conv_w before PDL and compute conv1d+SiLU+L2 norm.
__global__ void __launch_bounds__(256) qwen4_gdn_conv1d_ba_1tok_kernel(
    const float* __restrict__ qkv_in,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    uint32_t conv_kernel,
    float eps,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    const float* __restrict__ ba_w,   // [n_ba_rows, n_cols] F32
    uint32_t n_ba_rows,
    uint32_t n_cols,
    const float* __restrict__ x,      // [n_cols]
    float* __restrict__ ba_out        // [n_ba_rows]
) {
    __shared__ float smem_warp[8];
    const uint32_t bid = blockIdx.x;
    if (bid < n_ba_rows) {
        const uint32_t c4 = n_cols >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(ba_w + static_cast<size_t>(bid) * n_cols);
        float4 pw[2];
#pragma unroll
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint32_t i = threadIdx.x + k * blockDim.x;
            if (i < c4) pw[k] = __ldg(&w4[i]);
        }
        LOOPY_PDL_ENTRY();
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float acc = 0.0f;
#pragma unroll
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint32_t i = threadIdx.x + k * blockDim.x;
            if (i < c4) acc += qwen4_ba_dot_f4(pw[k], loopy_ld_act(&x4[i]));
        }
        for (uint32_t i = threadIdx.x + 2u * blockDim.x; i < c4; i += blockDim.x) {
            acc += qwen4_ba_dot_f4(__ldg(&w4[i]), loopy_ld_act(&x4[i]));
        }
        const float total = block_reduce_sum(acc, smem_warp);
        if (threadIdx.x == 0u) {
            ba_out[bid] = total;
        }
        return;
    }

    const uint32_t head_global = bid - n_ba_rows;
    const uint32_t total_heads = 2u * h_k + h_v;
    if (head_global >= total_heads) {
        LOOPY_PDL_ENTRY();
        return;
    }
    const uint32_t key_dim = h_k * head_k_dim;
    const uint32_t val_dim = h_v * head_v_dim;
    const uint32_t conv_ch = 2u * key_dim + val_dim;
    const uint32_t hist = conv_kernel - 1u;

    const bool is_q = (head_global < h_k);
    const bool is_k = (!is_q && head_global < 2u * h_k);
    const uint32_t h_loc = is_q ? head_global : (is_k ? (head_global - h_k) : (head_global - 2u * h_k));
    const uint32_t hdim = (is_q || is_k) ? head_k_dim : head_v_dim;
    const uint32_t ch_base = is_q
        ? (h_loc * head_k_dim)
        : (is_k ? (key_dim + h_loc * head_k_dim) : (2u * key_dim + h_loc * head_v_dim));

    const uint32_t d0 = threadIdx.x;
    const bool v0 = (d0 < hdim);
    float w0[8];
    if (v0) {
        const size_t wb = static_cast<size_t>(ch_base + d0) * conv_kernel;
        for (uint32_t k = 0u; k < conv_kernel; ++k) w0[k] = __ldg(&conv_w[wb + k]);
    }
    LOOPY_PDL_ENTRY();

    float y0 = 0.0f;
    if (v0) {
        float b0[8];
        for (uint32_t s = 0u; s < hist; ++s) {
            b0[s] = loopy_ld_act(&conv_state[static_cast<size_t>(s) * conv_ch + (ch_base + d0)]);
        }
        const float cur = loopy_ld_act(&qkv_in[ch_base + d0]);
        float sum = 0.0f;
        for (uint32_t k = 0u; k + 1u < conv_kernel; ++k) sum = fmaf(w0[k], b0[k], sum);
        sum = fmaf(w0[conv_kernel - 1u], cur, sum);
        y0 = qwen4_silu(sum);
        for (uint32_t s = 0u; s + 1u < hist; ++s) b0[s] = b0[s + 1u];
        if (hist > 0u) b0[hist - 1u] = cur;
        for (uint32_t s = 0u; s < hist; ++s) {
            conv_state[static_cast<size_t>(s) * conv_ch + (ch_base + d0)] = b0[s];
        }
    }
    if (is_q || is_k) {
        float sq = 0.0f;
        if (v0) sq = fmaf(y0, y0, sq);
        sq = block_reduce_sum(sq, smem_warp);
        const float inv = rsqrtf(sq + eps);
        float* dst = (is_q ? q_out : k_out) + static_cast<size_t>(h_loc) * head_k_dim;
        if (v0) dst[d0] = y0 * inv;
    } else {
        if (v0) v_out[static_cast<size_t>(h_loc) * head_v_dim + d0] = y0;
    }
}

static inline bool qwen4_gdn_conv_wide_enabled() {
    static const bool v = [] {
        const char* e = getenv("LOOPY_QWEN4_GDN_CONV_WIDE");
        return e != nullptr && e[0] == '1';
    }();
    return v;
}

extern "C" int32_t loopy_cuda_qwen4_gdn_conv1d_ba_1tok(
    uint64_t stream, uint64_t qkv_in, uint64_t conv_w, uint64_t conv_state,
    uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim, uint32_t conv_kernel, float eps,
    uint64_t q_out, uint64_t k_out, uint64_t v_out,
    uint64_t ba_w, uint32_t n_ba_rows, uint32_t n_cols, uint64_t x, uint64_t ba_out
) {
    const uint32_t total_heads = 2u * h_k + h_v;
    // The beta/alpha part reproduces qwen4_gemv_f32_1tok_small_m_kernel, which launch_f32_gemm
    // runs for one token only when n_rows <= 512, n_cols >= 512 and n_cols % 4 == 0.
    if (total_heads == 0u || n_ba_rows == 0u || n_ba_rows > 512u
        || head_k_dim > 256u || head_v_dim > 256u
        || conv_kernel == 0u || conv_kernel > 8u || (n_cols & 3u) != 0u || n_cols < 512u) {
        return -1;
    }
    const uint32_t threads = (qwen4_gdn_conv_wide_enabled() && head_k_dim <= 128u && head_v_dim <= 128u)
        ? 128u : 256u;
    loopy_launch_pdl(qwen4_gdn_conv1d_ba_1tok_kernel, n_ba_rows + total_heads, threads, 0, reinterpret_cast<cudaStream_t>(stream),
        reinterpret_cast<const float*>(qkv_in), reinterpret_cast<const float*>(conv_w),
        reinterpret_cast<float*>(conv_state), h_k, h_v, head_k_dim, head_v_dim, conv_kernel, eps,
        reinterpret_cast<float*>(q_out), reinterpret_cast<float*>(k_out), reinterpret_cast<float*>(v_out),
        reinterpret_cast<const float*>(ba_w), n_ba_rows, n_cols, reinterpret_cast<const float*>(x),
        reinterpret_cast<float*>(ba_out));
    return static_cast<int32_t>(cudaGetLastError());
}

// Multi-token (n_tok = 2..8, single-stream) parallel-CTA GDN conv1d + SiLU + L2 norm and
// F32 [beta | alpha] GEMM + beta/decay directly to beta_out and g_out across grid = n_ba_rows + total_heads.
template <uint32_t TC>
__global__ void __launch_bounds__(256) qwen4_gdn_conv1d_ba_ntok_kernel(
    const float* __restrict__ qkv_in,
    uint32_t qkv_stride,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    uint32_t conv_kernel,
    float eps,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    const float* __restrict__ ba_w,
    uint32_t n_ba_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ beta_out,
    float* __restrict__ g_out,
    float* __restrict__ conv_state_mid,
    float* __restrict__ conv_state_mid1 = nullptr,
    float* __restrict__ conv_state_dst = nullptr
) {
    __shared__ float s_red[8][TC];
    __shared__ float smem_warp[8];
    const uint32_t bid = blockIdx.x;

    if (bid < n_ba_rows) {
        const uint32_t c4 = n_cols >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(ba_w + static_cast<size_t>(bid) * n_cols);
        float4 pw[2];
#pragma unroll
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint32_t i = threadIdx.x + k * blockDim.x;
            if (i < c4) pw[k] = __ldg(&w4[i]);
        }
        float dt_b = 0.0f, sa = 0.0f;
        if (bid >= h_v) {
            const uint32_t hv = bid - h_v;
            if (hv < h_v) {
                dt_b = __ldg(&dt_bias[hv]);
                sa = __ldg(&ssm_a[hv]);
            }
        }
        LOOPY_PDL_ENTRY();

        const float4* x4 = reinterpret_cast<const float4*>(x);
        float acc[TC];
#pragma unroll
        for (uint32_t t = 0u; t < TC; ++t) acc[t] = 0.0f;
#pragma unroll
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint32_t i = threadIdx.x + k * blockDim.x;
            if (i < c4) {
#pragma unroll
                for (uint32_t t = 0u; t < TC; ++t) {
                    if (t < n_tok) acc[t] += qwen4_ba_dot_f4(pw[k], loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + i]));
                }
            }
        }
        for (uint32_t i = threadIdx.x + 2u * blockDim.x; i < c4; i += blockDim.x) {
            const float4 wv = __ldg(&w4[i]);
#pragma unroll
            for (uint32_t t = 0u; t < TC; ++t) {
                if (t < n_tok) acc[t] += qwen4_ba_dot_f4(wv, loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + i]));
            }
        }
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t warp = threadIdx.x >> 5;
        const uint32_t n_warps = (blockDim.x + 31u) >> 5;
#pragma unroll
        for (uint32_t t = 0u; t < TC; ++t) {
            if (t < n_tok) {
                const float v = warp_reduce_sum(acc[t]);
                if (lane == 0u) s_red[warp][t] = v;
            }
        }
        __syncthreads();
        if (warp == 0u) {
            for (uint32_t t = 0u; t < n_tok; ++t) {
                float total = (lane < n_warps) ? s_red[lane][t] : 0.0f;
                total = warp_reduce_sum(total);
                if (lane == 0u) {
                    if (bid < h_v) {
                        beta_out[static_cast<size_t>(t) * h_v + bid] = qwen4_sigmoid(total);
                    } else {
                        const uint32_t hv = bid - h_v;
                        if (hv < h_v) {
                            const float gx = total + dt_b;
                            g_out[static_cast<size_t>(t) * h_v + hv] = qwen4_softplus(gx) * sa;
                        }
                    }
                }
            }
        }
        return;
    }

    const uint32_t head_global = bid - n_ba_rows;
    const uint32_t total_heads = 2u * h_k + h_v;
    if (head_global >= total_heads) {
        LOOPY_PDL_ENTRY();
        return;
    }
    const uint32_t key_dim = h_k * head_k_dim;
    const uint32_t val_dim = h_v * head_v_dim;
    const uint32_t conv_ch = 2u * key_dim + val_dim;
    const uint32_t hist = conv_kernel - 1u;

    const bool is_q = (head_global < h_k);
    const bool is_k = (!is_q && head_global < 2u * h_k);
    const uint32_t h_loc = is_q ? head_global : (is_k ? (head_global - h_k) : (head_global - 2u * h_k));
    const uint32_t hdim = (is_q || is_k) ? head_k_dim : head_v_dim;
    const uint32_t ch_base = is_q
        ? (h_loc * head_k_dim)
        : (is_k ? (key_dim + h_loc * head_k_dim) : (2u * key_dim + h_loc * head_v_dim));

    const uint32_t d0 = threadIdx.x;
    const bool v0 = (d0 < hdim);
    float w0[8];
    if (v0) {
        const size_t wb = static_cast<size_t>(ch_base + d0) * conv_kernel;
        for (uint32_t k = 0u; k < conv_kernel; ++k) w0[k] = __ldg(&conv_w[wb + k]);
    }
    LOOPY_PDL_ENTRY();

    if (conv_kernel == 4u) {
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
        if (v0) {
            b0 = loopy_ld_act(&conv_state[static_cast<size_t>(0u) * conv_ch + (ch_base + d0)]);
            b1 = loopy_ld_act(&conv_state[static_cast<size_t>(1u) * conv_ch + (ch_base + d0)]);
            b2 = loopy_ld_act(&conv_state[static_cast<size_t>(2u) * conv_ch + (ch_base + d0)]);
        }
        for (uint32_t t = 0u; t < n_tok; ++t) {
            const float* in_row = qkv_in + static_cast<size_t>(t) * qkv_stride + ch_base;
            float y0 = 0.0f;
            if (v0) {
                const float cur = loopy_ld_act(&in_row[d0]);
                float sum = fmaf(w0[0], b0, 0.0f);
                sum = fmaf(w0[1], b1, sum);
                sum = fmaf(w0[2], b2, sum);
                sum = fmaf(w0[3], cur, sum);
                y0 = qwen4_silu(sum);
                b0 = b1;
                b1 = b2;
                b2 = cur;
            }
            if (is_q || is_k) {
                float sq = v0 ? (y0 * y0) : 0.0f;
                sq = block_reduce_sum(sq, smem_warp);
                const float inv = rsqrtf(sq + eps);
                float* dst = (is_q ? q_out : k_out) + (static_cast<size_t>(t) * h_k + h_loc) * head_k_dim;
                if (v0) dst[d0] = y0 * inv;
            } else {
                if (v0) v_out[(static_cast<size_t>(t) * h_v + h_loc) * head_v_dim + d0] = y0;
            }
            if (t == 0u && conv_state_mid != nullptr && v0) {
                __stcs(&conv_state_mid[static_cast<size_t>(0u) * conv_ch + (ch_base + d0)], b0);
                __stcs(&conv_state_mid[static_cast<size_t>(1u) * conv_ch + (ch_base + d0)], b1);
                __stcs(&conv_state_mid[static_cast<size_t>(2u) * conv_ch + (ch_base + d0)], b2);
            } else if (t == 1u && conv_state_mid1 != nullptr && v0) {
                __stcs(&conv_state_mid1[static_cast<size_t>(0u) * conv_ch + (ch_base + d0)], b0);
                __stcs(&conv_state_mid1[static_cast<size_t>(1u) * conv_ch + (ch_base + d0)], b1);
                __stcs(&conv_state_mid1[static_cast<size_t>(2u) * conv_ch + (ch_base + d0)], b2);
            }
        }
        if (v0) {
            float* final_st = (conv_state_dst != nullptr) ? conv_state_dst : conv_state;
            final_st[static_cast<size_t>(0u) * conv_ch + (ch_base + d0)] = b0;
            final_st[static_cast<size_t>(1u) * conv_ch + (ch_base + d0)] = b1;
            final_st[static_cast<size_t>(2u) * conv_ch + (ch_base + d0)] = b2;
        }
    } else {
        float b0[8];
        if (v0) {
            for (uint32_t s = 0u; s < hist; ++s) {
                b0[s] = loopy_ld_act(&conv_state[static_cast<size_t>(s) * conv_ch + (ch_base + d0)]);
            }
        }

        for (uint32_t t = 0u; t < n_tok; ++t) {
            const float* in_row = qkv_in + static_cast<size_t>(t) * qkv_stride + ch_base;
            float y0 = 0.0f;
            if (v0) {
                const float cur = loopy_ld_act(&in_row[d0]);
                float sum = 0.0f;
                for (uint32_t k = 0u; k + 1u < conv_kernel; ++k) sum = fmaf(w0[k], b0[k], sum);
                sum = fmaf(w0[conv_kernel - 1u], cur, sum);
                y0 = qwen4_silu(sum);
                for (uint32_t s = 0u; s + 1u < hist; ++s) b0[s] = b0[s + 1u];
                if (hist > 0u) b0[hist - 1u] = cur;
            }
            if (is_q || is_k) {
                float sq = v0 ? (y0 * y0) : 0.0f;
                sq = block_reduce_sum(sq, smem_warp);
                const float inv = rsqrtf(sq + eps);
                float* dst = (is_q ? q_out : k_out) + (static_cast<size_t>(t) * h_k + h_loc) * head_k_dim;
                if (v0) dst[d0] = y0 * inv;
            } else {
                if (v0) v_out[(static_cast<size_t>(t) * h_v + h_loc) * head_v_dim + d0] = y0;
            }
            if (t == 0u && conv_state_mid != nullptr && v0) {
                for (uint32_t s = 0u; s < hist; ++s) {
                    __stcs(&conv_state_mid[static_cast<size_t>(s) * conv_ch + (ch_base + d0)], b0[s]);
                }
            } else if (t == 1u && conv_state_mid1 != nullptr && v0) {
                for (uint32_t s = 0u; s < hist; ++s) {
                    __stcs(&conv_state_mid1[static_cast<size_t>(s) * conv_ch + (ch_base + d0)], b0[s]);
                }
            }
        }

        if (v0) {
            float* final_st = (conv_state_dst != nullptr) ? conv_state_dst : conv_state;
            for (uint32_t s = 0u; s < hist; ++s) {
                final_st[static_cast<size_t>(s) * conv_ch + (ch_base + d0)] = b0[s];
            }
        }
    }
}

static int32_t loopy_cuda_qwen4_gdn_conv1d_ba_ntok_impl(
    uint64_t stream, uint64_t qkv_in, uint32_t qkv_stride, uint64_t conv_w, uint64_t conv_state,
    uint32_t n_tok, uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint32_t conv_kernel, float eps, uint64_t q_out, uint64_t k_out, uint64_t v_out,
    uint64_t ba_w, uint32_t n_ba_rows, uint32_t n_cols, uint64_t x,
    uint64_t dt_bias, uint64_t ssm_a, uint64_t beta_out, uint64_t g_out, uint64_t conv_state_mid,
    uint64_t conv_state_mid1, uint64_t conv_state_dst = 0ULL
) {
    const uint32_t total_heads = 2u * h_k + h_v;
    if (n_tok < 2u || n_tok > 8u || total_heads == 0u || n_ba_rows == 0u || n_ba_rows != 2u * h_v
        || n_ba_rows > 512u || head_k_dim > 256u || head_v_dim > 256u
        || conv_kernel == 0u || conv_kernel > 8u || (n_cols & 3u) != 0u || n_cols < 512u) {
        return -1;
    }
    const uint32_t grid = n_ba_rows + total_heads;
    const uint32_t threads = (qwen4_gdn_conv_wide_enabled() && head_k_dim <= 128u && head_v_dim <= 128u)
        ? 128u : 256u;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (n_tok <= 2u) {
        loopy_launch_pdl(qwen4_gdn_conv1d_ba_ntok_kernel<2u>, grid, threads, 0, st,
            reinterpret_cast<const float*>(qkv_in), qkv_stride, reinterpret_cast<const float*>(conv_w),
            reinterpret_cast<float*>(conv_state), n_tok, h_k, h_v, head_k_dim, head_v_dim, conv_kernel, eps,
            reinterpret_cast<float*>(q_out), reinterpret_cast<float*>(k_out), reinterpret_cast<float*>(v_out),
            reinterpret_cast<const float*>(ba_w), n_ba_rows, n_cols, reinterpret_cast<const float*>(x),
            reinterpret_cast<const float*>(dt_bias), reinterpret_cast<const float*>(ssm_a),
            reinterpret_cast<float*>(beta_out), reinterpret_cast<float*>(g_out),
            reinterpret_cast<float*>(conv_state_mid), reinterpret_cast<float*>(conv_state_mid1),
            reinterpret_cast<float*>(conv_state_dst));
    } else if (n_tok <= 4u) {
        loopy_launch_pdl(qwen4_gdn_conv1d_ba_ntok_kernel<4u>, grid, threads, 0, st,
            reinterpret_cast<const float*>(qkv_in), qkv_stride, reinterpret_cast<const float*>(conv_w),
            reinterpret_cast<float*>(conv_state), n_tok, h_k, h_v, head_k_dim, head_v_dim, conv_kernel, eps,
            reinterpret_cast<float*>(q_out), reinterpret_cast<float*>(k_out), reinterpret_cast<float*>(v_out),
            reinterpret_cast<const float*>(ba_w), n_ba_rows, n_cols, reinterpret_cast<const float*>(x),
            reinterpret_cast<const float*>(dt_bias), reinterpret_cast<const float*>(ssm_a),
            reinterpret_cast<float*>(beta_out), reinterpret_cast<float*>(g_out),
            reinterpret_cast<float*>(conv_state_mid), reinterpret_cast<float*>(conv_state_mid1),
            reinterpret_cast<float*>(conv_state_dst));
    } else {
        loopy_launch_pdl(qwen4_gdn_conv1d_ba_ntok_kernel<8u>, grid, threads, 0, st,
            reinterpret_cast<const float*>(qkv_in), qkv_stride, reinterpret_cast<const float*>(conv_w),
            reinterpret_cast<float*>(conv_state), n_tok, h_k, h_v, head_k_dim, head_v_dim, conv_kernel, eps,
            reinterpret_cast<float*>(q_out), reinterpret_cast<float*>(k_out), reinterpret_cast<float*>(v_out),
            reinterpret_cast<const float*>(ba_w), n_ba_rows, n_cols, reinterpret_cast<const float*>(x),
            reinterpret_cast<const float*>(dt_bias), reinterpret_cast<const float*>(ssm_a),
            reinterpret_cast<float*>(beta_out), reinterpret_cast<float*>(g_out),
            reinterpret_cast<float*>(conv_state_mid), reinterpret_cast<float*>(conv_state_mid1),
            reinterpret_cast<float*>(conv_state_dst));
    }
    return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t loopy_cuda_qwen4_gdn_conv1d_ba_ntok(
    uint64_t stream, uint64_t qkv_in, uint32_t qkv_stride, uint64_t conv_w, uint64_t conv_state,
    uint32_t n_tok, uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint32_t conv_kernel, float eps, uint64_t q_out, uint64_t k_out, uint64_t v_out,
    uint64_t ba_w, uint32_t n_ba_rows, uint32_t n_cols, uint64_t x,
    uint64_t dt_bias, uint64_t ssm_a, uint64_t beta_out, uint64_t g_out
) {
    return loopy_cuda_qwen4_gdn_conv1d_ba_ntok_impl(
        stream, qkv_in, qkv_stride, conv_w, conv_state, n_tok, h_k, h_v, head_k_dim, head_v_dim,
        conv_kernel, eps, q_out, k_out, v_out, ba_w, n_ba_rows, n_cols, x, dt_bias, ssm_a,
        beta_out, g_out, 0ULL, 0ULL, 0ULL);
}

extern "C" int32_t loopy_cuda_qwen4_gdn_conv1d_ba_ntok_pp(
    uint64_t stream, uint64_t qkv_in, uint32_t qkv_stride, uint64_t conv_w, uint64_t conv_state,
    uint32_t n_tok, uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint32_t conv_kernel, float eps, uint64_t q_out, uint64_t k_out, uint64_t v_out,
    uint64_t ba_w, uint32_t n_ba_rows, uint32_t n_cols, uint64_t x,
    uint64_t dt_bias, uint64_t ssm_a, uint64_t beta_out, uint64_t g_out, uint64_t conv_state_mid
) {
    return loopy_cuda_qwen4_gdn_conv1d_ba_ntok_impl(
        stream, qkv_in, qkv_stride, conv_w, conv_state, n_tok, h_k, h_v, head_k_dim, head_v_dim,
        conv_kernel, eps, q_out, k_out, v_out, ba_w, n_ba_rows, n_cols, x, dt_bias, ssm_a,
        beta_out, g_out, conv_state_mid, 0ULL, 0ULL);
}

extern "C" int32_t loopy_cuda_qwen4_gdn_conv1d_ba_ntok_pp2(
    uint64_t stream, uint64_t qkv_in, uint32_t qkv_stride, uint64_t conv_w, uint64_t conv_state,
    uint32_t n_tok, uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint32_t conv_kernel, float eps, uint64_t q_out, uint64_t k_out, uint64_t v_out,
    uint64_t ba_w, uint32_t n_ba_rows, uint32_t n_cols, uint64_t x,
    uint64_t dt_bias, uint64_t ssm_a, uint64_t beta_out, uint64_t g_out,
    uint64_t conv_state_mid, uint64_t conv_state_mid1
) {
    return loopy_cuda_qwen4_gdn_conv1d_ba_ntok_impl(
        stream, qkv_in, qkv_stride, conv_w, conv_state, n_tok, h_k, h_v, head_k_dim, head_v_dim,
        conv_kernel, eps, q_out, k_out, v_out, ba_w, n_ba_rows, n_cols, x, dt_bias, ssm_a,
        beta_out, g_out, conv_state_mid, conv_state_mid1, 0ULL);
}

extern "C" int32_t loopy_cuda_qwen4_gdn_conv1d_ba_ntok_dst(
    uint64_t stream, uint64_t qkv_in, uint32_t qkv_stride, uint64_t conv_w, uint64_t conv_state,
    uint32_t n_tok, uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint32_t conv_kernel, float eps, uint64_t q_out, uint64_t k_out, uint64_t v_out,
    uint64_t ba_w, uint32_t n_ba_rows, uint32_t n_cols, uint64_t x,
    uint64_t dt_bias, uint64_t ssm_a, uint64_t beta_out, uint64_t g_out,
    uint64_t conv_state_dst
) {
    return loopy_cuda_qwen4_gdn_conv1d_ba_ntok_impl(
        stream, qkv_in, qkv_stride, conv_w, conv_state, n_tok, h_k, h_v, head_k_dim, head_v_dim,
        conv_kernel, eps, q_out, k_out, v_out, ba_w, n_ba_rows, n_cols, x, dt_bias, ssm_a,
        beta_out, g_out, 0ULL, 0ULL, conv_state_dst);
}

// Batched multi-token (n_tok = 1..16, distinct batch slots) parallel-CTA GDN conv1d + SiLU + L2 norm
// and F32 [beta | alpha] GEMM + beta/decay to beta_out and g_out.
// CTAs 0..n_ba_rows-1 handle all n_tok tokens for one beta/alpha row with 256 threads (0-ULP to 1tok).
// CTAs n_ba_rows..n_ba_rows + n_tok*total_heads - 1 each process one (t, head_global) pair with 256
// threads, matching qwen4_gdn_conv1d_ba_1tok_kernel bit-for-bit across distinct batch slots.
template <uint32_t TC>
__global__ void __launch_bounds__(256) qwen4_gdn_conv1d_ba_batched_kernel(
    const float* __restrict__ qkv_in,
    uint32_t qkv_stride,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    const uint32_t* __restrict__ batch_slots,
    size_t batch_state_stride,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    uint32_t conv_kernel,
    float eps,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    const float* __restrict__ ba_w,
    uint32_t n_ba_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ beta_out,
    float* __restrict__ g_out
) {
    __shared__ float s_red[8][TC];
    __shared__ float smem_warp[8];
    const uint32_t bid = blockIdx.x;

    if (bid < n_ba_rows) {
        const uint32_t c4 = n_cols >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(ba_w + static_cast<size_t>(bid) * n_cols);
        float4 pw[2];
#pragma unroll
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint32_t i = threadIdx.x + k * blockDim.x;
            if (i < c4) pw[k] = __ldg(&w4[i]);
        }
        float dt_b = 0.0f, sa = 0.0f;
        if (bid >= h_v) {
            const uint32_t hv = bid - h_v;
            if (hv < h_v) {
                dt_b = __ldg(&dt_bias[hv]);
                sa = __ldg(&ssm_a[hv]);
            }
        }
        LOOPY_PDL_ENTRY();

        const float4* x4 = reinterpret_cast<const float4*>(x);
        float acc[TC];
#pragma unroll
        for (uint32_t t = 0u; t < TC; ++t) acc[t] = 0.0f;
#pragma unroll
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint32_t i = threadIdx.x + k * blockDim.x;
            if (i < c4) {
#pragma unroll
                for (uint32_t t = 0u; t < TC; ++t) {
                    if (t < n_tok) acc[t] += qwen4_ba_dot_f4(pw[k], loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + i]));
                }
            }
        }
        for (uint32_t i = threadIdx.x + 2u * blockDim.x; i < c4; i += blockDim.x) {
            const float4 wv = __ldg(&w4[i]);
#pragma unroll
            for (uint32_t t = 0u; t < TC; ++t) {
                if (t < n_tok) acc[t] += qwen4_ba_dot_f4(wv, loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + i]));
            }
        }
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t warp = threadIdx.x >> 5;
        const uint32_t n_warps = (blockDim.x + 31u) >> 5;
#pragma unroll
        for (uint32_t t = 0u; t < TC; ++t) {
            if (t < n_tok) {
                const float v = warp_reduce_sum(acc[t]);
                if (lane == 0u) s_red[warp][t] = v;
            }
        }
        __syncthreads();
        if (warp == 0u) {
            for (uint32_t t = 0u; t < n_tok; ++t) {
                float total = (lane < n_warps) ? s_red[lane][t] : 0.0f;
                total = warp_reduce_sum(total);
                if (lane == 0u) {
                    if (bid < h_v) {
                        beta_out[static_cast<size_t>(t) * h_v + bid] = qwen4_sigmoid(total);
                    } else {
                        const uint32_t hv = bid - h_v;
                        if (hv < h_v) {
                            const float gx = total + dt_b;
                            g_out[static_cast<size_t>(t) * h_v + hv] = qwen4_softplus(gx) * sa;
                        }
                    }
                }
            }
        }
        return;
    }

    const uint32_t hg_flat = bid - n_ba_rows;
    const uint32_t total_heads = 2u * h_k + h_v;
    const uint32_t t = hg_flat / total_heads;
    const uint32_t head_global = hg_flat - t * total_heads;
    if (t >= n_tok || head_global >= total_heads) {
        LOOPY_PDL_ENTRY();
        return;
    }
    const uint32_t key_dim = h_k * head_k_dim;
    const uint32_t val_dim = h_v * head_v_dim;
    const uint32_t conv_ch = 2u * key_dim + val_dim;
    const uint32_t hist = conv_kernel - 1u;

    const bool is_q = (head_global < h_k);
    const bool is_k = (!is_q && head_global < 2u * h_k);
    const uint32_t h_loc = is_q ? head_global : (is_k ? (head_global - h_k) : (head_global - 2u * h_k));
    const uint32_t hdim = (is_q || is_k) ? head_k_dim : head_v_dim;
    const uint32_t ch_base = is_q
        ? (h_loc * head_k_dim)
        : (is_k ? (key_dim + h_loc * head_k_dim) : (2u * key_dim + h_loc * head_v_dim));

    const uint32_t d0 = threadIdx.x;
    const bool v0 = (d0 < hdim);
    const size_t wb = static_cast<size_t>(ch_base + d0) * conv_kernel;
    float w0_0 = 0.0f, w0_1 = 0.0f, w0_2 = 0.0f, w0_3 = 0.0f;
    if (v0 && conv_kernel == 4u) {
        w0_0 = __ldg(&conv_w[wb + 0u]);
        w0_1 = __ldg(&conv_w[wb + 1u]);
        w0_2 = __ldg(&conv_w[wb + 2u]);
        w0_3 = __ldg(&conv_w[wb + 3u]);
    }
    LOOPY_PDL_ENTRY();

    const uint32_t slot = loopy_ld_act(&batch_slots[t]);
    float* slot_conv = conv_state + static_cast<size_t>(slot) * batch_state_stride;
    const float* in_row = qkv_in + static_cast<size_t>(t) * qkv_stride + ch_base;

    float y0 = 0.0f;
    if (v0) {
        const float cur = loopy_ld_act(&in_row[d0]);
        float sum = 0.0f;
        if (conv_kernel == 4u) {
            const float b0 = loopy_ld_act(&slot_conv[ch_base + d0]);
            const float b1 = loopy_ld_act(&slot_conv[static_cast<size_t>(conv_ch) + (ch_base + d0)]);
            const float b2 = loopy_ld_act(&slot_conv[static_cast<size_t>(2u) * conv_ch + (ch_base + d0)]);
            sum = fmaf(w0_0, b0, sum);
            sum = fmaf(w0_1, b1, sum);
            sum = fmaf(w0_2, b2, sum);
            sum = fmaf(w0_3, cur, sum);
            slot_conv[ch_base + d0] = b1;
            slot_conv[static_cast<size_t>(conv_ch) + (ch_base + d0)] = b2;
            slot_conv[static_cast<size_t>(2u) * conv_ch + (ch_base + d0)] = cur;
        } else {
            for (uint32_t k = 0u; k < hist; ++k) {
                const float bk = loopy_ld_act(&slot_conv[static_cast<size_t>(k) * conv_ch + (ch_base + d0)]);
                sum = fmaf(__ldg(&conv_w[wb + k]), bk, sum);
            }
            sum = fmaf(__ldg(&conv_w[wb + (conv_kernel - 1u)]), cur, sum);
            for (uint32_t s = 1u; s < hist; ++s) {
                slot_conv[static_cast<size_t>(s - 1u) * conv_ch + (ch_base + d0)] =
                    loopy_ld_act(&slot_conv[static_cast<size_t>(s) * conv_ch + (ch_base + d0)]);
            }
            if (hist > 0u) {
                slot_conv[static_cast<size_t>(hist - 1u) * conv_ch + (ch_base + d0)] = cur;
            }
        }
        y0 = qwen4_silu(sum);
    }
    if (is_q || is_k) {
        float sq = v0 ? fmaf(y0, y0, 0.0f) : 0.0f;
        sq = block_reduce_sum(sq, smem_warp);
        const float inv = rsqrtf(sq + eps);
        float* dst = (is_q ? q_out : k_out) + (static_cast<size_t>(t) * h_k + h_loc) * head_k_dim;
        if (v0) dst[d0] = y0 * inv;
    } else {
        if (v0) v_out[(static_cast<size_t>(t) * h_v + h_loc) * head_v_dim + d0] = y0;
    }
}

extern "C" int32_t loopy_cuda_qwen4_gdn_conv1d_ba_batched(
    uint64_t stream, uint64_t qkv_in, uint32_t qkv_stride, uint64_t conv_w, uint64_t conv_state,
    uint64_t batch_slots, uint64_t batch_state_stride, uint32_t n_tok,
    uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint32_t conv_kernel, float eps, uint64_t q_out, uint64_t k_out, uint64_t v_out,
    uint64_t ba_w, uint32_t n_ba_rows, uint32_t n_cols, uint64_t x,
    uint64_t dt_bias, uint64_t ssm_a, uint64_t beta_out, uint64_t g_out
) {
    const uint32_t total_heads = 2u * h_k + h_v;
    if (n_tok == 0u || n_tok > 16u || batch_slots == 0ULL || total_heads == 0u
        || n_ba_rows == 0u || n_ba_rows != 2u * h_v || n_ba_rows > 512u
        || head_k_dim > 256u || head_v_dim > 256u
        || conv_kernel == 0u || conv_kernel > 8u || (n_cols & 3u) != 0u || n_cols < 512u) {
        return -1;
    }
    const uint32_t grid = n_ba_rows + n_tok * total_heads;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (n_tok <= 4u) {
        loopy_launch_pdl(qwen4_gdn_conv1d_ba_batched_kernel<4u>, grid, 256u, 0, st,
            reinterpret_cast<const float*>(qkv_in), qkv_stride, reinterpret_cast<const float*>(conv_w),
            reinterpret_cast<float*>(conv_state), reinterpret_cast<const uint32_t*>(batch_slots),
            static_cast<size_t>(batch_state_stride), n_tok, h_k, h_v, head_k_dim, head_v_dim,
            conv_kernel, eps, reinterpret_cast<float*>(q_out), reinterpret_cast<float*>(k_out),
            reinterpret_cast<float*>(v_out), reinterpret_cast<const float*>(ba_w), n_ba_rows, n_cols,
            reinterpret_cast<const float*>(x), reinterpret_cast<const float*>(dt_bias),
            reinterpret_cast<const float*>(ssm_a), reinterpret_cast<float*>(beta_out),
            reinterpret_cast<float*>(g_out));
    } else if (n_tok <= 8u) {
        loopy_launch_pdl(qwen4_gdn_conv1d_ba_batched_kernel<8u>, grid, 256u, 0, st,
            reinterpret_cast<const float*>(qkv_in), qkv_stride, reinterpret_cast<const float*>(conv_w),
            reinterpret_cast<float*>(conv_state), reinterpret_cast<const uint32_t*>(batch_slots),
            static_cast<size_t>(batch_state_stride), n_tok, h_k, h_v, head_k_dim, head_v_dim,
            conv_kernel, eps, reinterpret_cast<float*>(q_out), reinterpret_cast<float*>(k_out),
            reinterpret_cast<float*>(v_out), reinterpret_cast<const float*>(ba_w), n_ba_rows, n_cols,
            reinterpret_cast<const float*>(x), reinterpret_cast<const float*>(dt_bias),
            reinterpret_cast<const float*>(ssm_a), reinterpret_cast<float*>(beta_out),
            reinterpret_cast<float*>(g_out));
    } else {
        loopy_launch_pdl(qwen4_gdn_conv1d_ba_batched_kernel<16u>, grid, 256u, 0, st,
            reinterpret_cast<const float*>(qkv_in), qkv_stride, reinterpret_cast<const float*>(conv_w),
            reinterpret_cast<float*>(conv_state), reinterpret_cast<const uint32_t*>(batch_slots),
            static_cast<size_t>(batch_state_stride), n_tok, h_k, h_v, head_k_dim, head_v_dim,
            conv_kernel, eps, reinterpret_cast<float*>(q_out), reinterpret_cast<float*>(k_out),
            reinterpret_cast<float*>(v_out), reinterpret_cast<const float*>(ba_w), n_ba_rows, n_cols,
            reinterpret_cast<const float*>(x), reinterpret_cast<const float*>(dt_bias),
            reinterpret_cast<const float*>(ssm_a), reinterpret_cast<float*>(beta_out),
            reinterpret_cast<float*>(g_out));
    }
    return static_cast<int32_t>(cudaGetLastError());
}

__device__ __forceinline__ void qwen4_gdn_conv_tree3_step(
    uint32_t t,
    float* __restrict__ b_st,
    const float* __restrict__ w0,
    const float* __restrict__ qkv_in,
    uint32_t qkv_stride,
    uint32_t ch_base,
    uint32_t d0,
    bool v0,
    uint32_t conv_kernel,
    uint32_t hist,
    bool is_q,
    bool is_k,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t h_loc,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    float eps,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ smem_warp
) {
    const float* in_row = qkv_in + static_cast<size_t>(t) * qkv_stride + ch_base;
    float y0 = 0.0f;
    if (v0) {
        const float cur = loopy_ld_act(&in_row[d0]);
        float sum = 0.0f;
        if (conv_kernel == 4u) {
            sum = fmaf(w0[0], b_st[0], 0.0f);
            sum = fmaf(w0[1], b_st[1], sum);
            sum = fmaf(w0[2], b_st[2], sum);
            sum = fmaf(w0[3], cur, sum);
            b_st[0] = b_st[1];
            b_st[1] = b_st[2];
            b_st[2] = cur;
        } else {
            for (uint32_t k = 0u; k + 1u < conv_kernel; ++k) sum = fmaf(w0[k], b_st[k], sum);
            sum = fmaf(w0[conv_kernel - 1u], cur, sum);
            for (uint32_t s = 0u; s + 1u < hist; ++s) b_st[s] = b_st[s + 1u];
            if (hist > 0u) b_st[hist - 1u] = cur;
        }
        y0 = qwen4_silu(sum);
    }
    if (is_q || is_k) {
        float sq = v0 ? (y0 * y0) : 0.0f;
        sq = block_reduce_sum(sq, smem_warp);
        const float inv = rsqrtf(sq + eps);
        float* dst = (is_q ? q_out : k_out) + (static_cast<size_t>(t) * h_k + h_loc) * head_k_dim;
        if (v0) dst[d0] = y0 * inv;
    } else {
        if (v0) v_out[(static_cast<size_t>(t) * h_v + h_loc) * head_v_dim + d0] = y0;
    }
}

__global__ void __launch_bounds__(256) qwen4_gdn_conv1d_ba_tree3_kernel(
    const float* __restrict__ qkv_in,
    uint32_t qkv_stride,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_state_in,
    float* __restrict__ conv_state_mid,
    float* __restrict__ conv_state_a,
    float* __restrict__ conv_state_b,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    uint32_t conv_kernel,
    float eps,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    const float* __restrict__ ba_w,
    uint32_t n_ba_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ beta_out,
    float* __restrict__ g_out
) {
    __shared__ float s_red[8][3];
    __shared__ float smem_warp[8];
    const uint32_t bid = blockIdx.x;

    if (bid < n_ba_rows) {
        const uint32_t c4 = n_cols >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(ba_w + static_cast<size_t>(bid) * n_cols);
        float4 pw[2];
#pragma unroll
        for (uint32_t k = 0u; k < 2u; ++k) {
            const uint32_t i = threadIdx.x + k * blockDim.x;
            if (i < c4) pw[k] = __ldg(&w4[i]);
        }
        float dt_b = 0.0f, sa = 0.0f;
        if (bid >= h_v) {
            const uint32_t hv = bid - h_v;
            if (hv < h_v) {
                dt_b = __ldg(&dt_bias[hv]);
                sa = __ldg(&ssm_a[hv]);
            }
        }
        LOOPY_PDL_ENTRY();

        const float4* x4 = reinterpret_cast<const float4*>(x);
        float acc[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t k = 0u; k < 2u; ++k) {
            const uint32_t i = threadIdx.x + k * blockDim.x;
            if (i < c4) {
#pragma unroll
                for (uint32_t t = 0u; t < 3u; ++t) {
                    acc[t] += qwen4_ba_dot_f4(pw[k], loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + i]));
                }
            }
        }
        for (uint32_t i = threadIdx.x + 2u * blockDim.x; i < c4; i += blockDim.x) {
            const float4 wv = __ldg(&w4[i]);
#pragma unroll
            for (uint32_t t = 0u; t < 3u; ++t) {
                acc[t] += qwen4_ba_dot_f4(wv, loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + i]));
            }
        }
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t warp = threadIdx.x >> 5;
        const uint32_t n_warps = (blockDim.x + 31u) >> 5;
#pragma unroll
        for (uint32_t t = 0u; t < 3u; ++t) {
            const float v = warp_reduce_sum(acc[t]);
            if (lane == 0u) s_red[warp][t] = v;
        }
        __syncthreads();
        if (warp == 0u) {
            for (uint32_t t = 0u; t < 3u; ++t) {
                float total = (lane < n_warps) ? s_red[lane][t] : 0.0f;
                total = warp_reduce_sum(total);
                if (lane == 0u) {
                    if (bid < h_v) {
                        beta_out[static_cast<size_t>(t) * h_v + bid] = qwen4_sigmoid(total);
                    } else {
                        const uint32_t hv = bid - h_v;
                        if (hv < h_v) {
                            const float gx = total + dt_b;
                            g_out[static_cast<size_t>(t) * h_v + hv] = qwen4_softplus(gx) * sa;
                        }
                    }
                }
            }
        }
        return;
    }

    const uint32_t head_global = bid - n_ba_rows;
    const uint32_t total_heads = 2u * h_k + h_v;
    if (head_global >= total_heads) {
        LOOPY_PDL_ENTRY();
        return;
    }
    const uint32_t key_dim = h_k * head_k_dim;
    const uint32_t val_dim = h_v * head_v_dim;
    const uint32_t conv_ch = 2u * key_dim + val_dim;
    const uint32_t hist = conv_kernel - 1u;

    const bool is_q = (head_global < h_k);
    const bool is_k = (!is_q && head_global < 2u * h_k);
    const uint32_t h_loc = is_q ? head_global : (is_k ? (head_global - h_k) : (head_global - 2u * h_k));
    const uint32_t hdim = (is_q || is_k) ? head_k_dim : head_v_dim;
    const uint32_t ch_base = is_q
        ? (h_loc * head_k_dim)
        : (is_k ? (key_dim + h_loc * head_k_dim) : (2u * key_dim + h_loc * head_v_dim));

    const uint32_t d0 = threadIdx.x;
    const bool v0 = (d0 < hdim);
    float w0[8];
    if (v0) {
        const size_t wb = static_cast<size_t>(ch_base + d0) * conv_kernel;
        for (uint32_t k = 0u; k < conv_kernel; ++k) w0[k] = __ldg(&conv_w[wb + k]);
    }
    LOOPY_PDL_ENTRY();

    float b_mid[8];
    if (v0) {
        for (uint32_t s = 0u; s < hist; ++s) {
            b_mid[s] = loopy_ld_act(&conv_state_in[static_cast<size_t>(s) * conv_ch + (ch_base + d0)]);
        }
    }

    qwen4_gdn_conv_tree3_step(0u, b_mid, w0, qkv_in, qkv_stride, ch_base, d0, v0, conv_kernel, hist,
        is_q, is_k, h_k, h_v, h_loc, head_k_dim, head_v_dim, eps, q_out, k_out, v_out, smem_warp);
    if (conv_state_mid != nullptr && v0) {
        for (uint32_t s = 0u; s < hist; ++s) {
            __stcs(&conv_state_mid[static_cast<size_t>(s) * conv_ch + (ch_base + d0)], b_mid[s]);
        }
    }

    float b_a[8];
    float b_b[8];
    if (v0) {
        for (uint32_t s = 0u; s < hist; ++s) {
            b_a[s] = b_mid[s];
            b_b[s] = b_mid[s];
        }
    }

    qwen4_gdn_conv_tree3_step(1u, b_a, w0, qkv_in, qkv_stride, ch_base, d0, v0, conv_kernel, hist,
        is_q, is_k, h_k, h_v, h_loc, head_k_dim, head_v_dim, eps, q_out, k_out, v_out, smem_warp);
    if (conv_state_a != nullptr && v0) {
        for (uint32_t s = 0u; s < hist; ++s) {
            conv_state_a[static_cast<size_t>(s) * conv_ch + (ch_base + d0)] = b_a[s];
        }
    }

    qwen4_gdn_conv_tree3_step(2u, b_b, w0, qkv_in, qkv_stride, ch_base, d0, v0, conv_kernel, hist,
        is_q, is_k, h_k, h_v, h_loc, head_k_dim, head_v_dim, eps, q_out, k_out, v_out, smem_warp);
    if (conv_state_b != nullptr && v0) {
        for (uint32_t s = 0u; s < hist; ++s) {
            conv_state_b[static_cast<size_t>(s) * conv_ch + (ch_base + d0)] = b_b[s];
        }
    }
}

extern "C" int32_t loopy_cuda_qwen4_gdn_conv1d_ba_tree3(
    uint64_t stream, uint64_t qkv_in, uint32_t qkv_stride, uint64_t conv_w,
    uint64_t conv_state_in, uint64_t conv_state_mid, uint64_t conv_state_a, uint64_t conv_state_b,
    uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint32_t conv_kernel, float eps, uint64_t q_out, uint64_t k_out, uint64_t v_out,
    uint64_t ba_w, uint32_t n_ba_rows, uint32_t n_cols, uint64_t x,
    uint64_t dt_bias, uint64_t ssm_a, uint64_t beta_out, uint64_t g_out
) {
    const uint32_t total_heads = 2u * h_k + h_v;
    if (total_heads == 0u || n_ba_rows == 0u || n_ba_rows != 2u * h_v
        || n_ba_rows > 512u || head_k_dim > 256u || head_v_dim > 256u
        || conv_kernel == 0u || conv_kernel > 8u || (n_cols & 3u) != 0u || n_cols < 512u) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    const uint32_t grid = n_ba_rows + total_heads;
    loopy_launch_pdl(
        qwen4_gdn_conv1d_ba_tree3_kernel, grid, 256, 0, reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(qkv_in)), qkv_stride,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(conv_w)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(conv_state_in)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(conv_state_mid)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(conv_state_a)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(conv_state_b)),
        h_k, h_v, head_k_dim, head_v_dim, conv_kernel, eps,
        reinterpret_cast<float*>(static_cast<uintptr_t>(q_out)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(k_out)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(v_out)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(ba_w)), n_ba_rows, n_cols,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(x)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(dt_bias)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(ssm_a)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(beta_out)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(g_out))
    );
    return static_cast<int32_t>(cudaGetLastError());
}

// Token-parallel prefill variant (single stream, n_tok > 1): grid (heads, ceil(n_tok / 16)).
// Each output token only needs inputs t-hist..t, so CTAs read history straight from qkv_in
// (or the old conv_state for t < hist). conv_state is rewritten by a separate kernel afterwards.
__global__ void qwen4_gdn_conv1d_silu_l2norm_prefill_kernel(
    const float* __restrict__ qkv_in,
    uint32_t qkv_stride,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_state,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    uint32_t conv_kernel,
    float eps,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out
) {
    constexpr uint32_t T_PER_CTA = 16u;
    __shared__ float smem_warp[8];

    const uint32_t head_global = blockIdx.x;
    const uint32_t total_heads = 2u * h_k + h_v;
    if (head_global >= total_heads) return;
    const uint32_t key_dim = h_k * head_k_dim;
    const uint32_t val_dim = h_v * head_v_dim;
    const uint32_t conv_ch = 2u * key_dim + val_dim;
    const uint32_t hist = conv_kernel - 1u;
    if (hist > 7u || conv_kernel > 8u) return;

    const bool is_q = (head_global < h_k);
    const bool is_k = (!is_q && head_global < 2u * h_k);
    const uint32_t h_loc = is_q ? head_global : (is_k ? (head_global - h_k) : (head_global - 2u * h_k));
    const uint32_t hdim = (is_q || is_k) ? head_k_dim : head_v_dim;
    const uint32_t ch_base = is_q
        ? (h_loc * head_k_dim)
        : (is_k ? (key_dim + h_loc * head_k_dim) : (2u * key_dim + h_loc * head_v_dim));
    float* dst_base = is_q ? q_out : (is_k ? k_out : v_out);
    if (dst_base == nullptr) return;

    const uint32_t t0 = blockIdx.y * T_PER_CTA;
    if (t0 >= n_tok) return;
    const uint32_t t1 = min(n_tok, t0 + T_PER_CTA);

    const uint32_t d0 = threadIdx.x;
    const uint32_t d1 = threadIdx.x + blockDim.x;
    const bool v0 = (d0 < hdim);
    const bool v1 = (d1 < hdim);
    float w0[8], w1[8];
    if (v0) for (uint32_t k = 0u; k < conv_kernel; ++k) w0[k] = __ldg(&conv_w[static_cast<size_t>(ch_base + d0) * conv_kernel + k]);
    if (v1) for (uint32_t k = 0u; k < conv_kernel; ++k) w1[k] = __ldg(&conv_w[static_cast<size_t>(ch_base + d1) * conv_kernel + k]);

    if (conv_kernel == 4u) {
        auto load_tap = [&](int32_t src_t, uint32_t d_idx) -> float {
            const float* row = (src_t >= 0)
                ? (qkv_in + static_cast<size_t>(src_t) * qkv_stride)
                : (conv_state + static_cast<size_t>(static_cast<int32_t>(hist) + src_t) * conv_ch);
            return loopy_ld_act(&row[ch_base + d_idx]);
        };
        float x0_0 = 0.0f, x0_1 = 0.0f, x0_2 = 0.0f;
        float x1_0 = 0.0f, x1_1 = 0.0f, x1_2 = 0.0f;
        if (v0) {
            x0_0 = load_tap(static_cast<int32_t>(t0) - 3, d0);
            x0_1 = load_tap(static_cast<int32_t>(t0) - 2, d0);
            x0_2 = load_tap(static_cast<int32_t>(t0) - 1, d0);
        }
        if (v1) {
            x1_0 = load_tap(static_cast<int32_t>(t0) - 3, d1);
            x1_1 = load_tap(static_cast<int32_t>(t0) - 2, d1);
            x1_2 = load_tap(static_cast<int32_t>(t0) - 1, d1);
        }
        for (uint32_t t = t0; t < t1; ++t) {
            const float* row_t = qkv_in + static_cast<size_t>(t) * qkv_stride;
            float y0 = 0.0f, y1 = 0.0f;
            if (v0) {
                const float x0_3 = loopy_ld_act(&row_t[ch_base + d0]);
                const float s0 = fmaf(w0[3], x0_3, fmaf(w0[2], x0_2, fmaf(w0[1], x0_1, w0[0] * x0_0)));
                x0_0 = x0_1; x0_1 = x0_2; x0_2 = x0_3;
                y0 = qwen4_silu(s0);
            }
            if (v1) {
                const float x1_3 = loopy_ld_act(&row_t[ch_base + d1]);
                const float s1 = fmaf(w1[3], x1_3, fmaf(w1[2], x1_2, fmaf(w1[1], x1_1, w1[0] * x1_0)));
                x1_0 = x1_1; x1_1 = x1_2; x1_2 = x1_3;
                y1 = qwen4_silu(s1);
            }
            if (is_q || is_k) {
                float sq = 0.0f;
                if (v0) sq = fmaf(y0, y0, sq);
                if (v1) sq = fmaf(y1, y1, sq);
                sq = block_reduce_sum(sq, smem_warp);
                const float inv = rsqrtf(sq + eps);
                float* dst = dst_base + (static_cast<size_t>(t) * h_k + h_loc) * head_k_dim;
                if (v0) dst[d0] = y0 * inv;
                if (v1) dst[d1] = y1 * inv;
            } else {
                float* dst = dst_base + (static_cast<size_t>(t) * h_v + h_loc) * head_v_dim;
                if (v0) dst[d0] = y0;
                if (v1) dst[d1] = y1;
            }
        }
        return;
    }

    for (uint32_t t = t0; t < t1; ++t) {
        float y0 = 0.0f, y1 = 0.0f;
        float s0 = 0.0f, s1 = 0.0f;
        for (uint32_t k = 0u; k < conv_kernel; ++k) {
            // Tap k reads the input at time t - hist + k.
            const int32_t src_t = static_cast<int32_t>(t) - static_cast<int32_t>(hist) + static_cast<int32_t>(k);
            const float* row = (src_t >= 0)
                ? (qkv_in + static_cast<size_t>(src_t) * qkv_stride)
                : (conv_state + static_cast<size_t>(static_cast<int32_t>(hist) + src_t) * conv_ch);
            if (v0) s0 = fmaf(w0[k], loopy_ld_act(&row[ch_base + d0]), s0);
            if (v1) s1 = fmaf(w1[k], loopy_ld_act(&row[ch_base + d1]), s1);
        }
        if (v0) y0 = qwen4_silu(s0);
        if (v1) y1 = qwen4_silu(s1);
        if (is_q || is_k) {
            float sq = 0.0f;
            if (v0) sq = fmaf(y0, y0, sq);
            if (v1) sq = fmaf(y1, y1, sq);
            sq = block_reduce_sum(sq, smem_warp);
            const float inv = rsqrtf(sq + eps);
            float* dst = dst_base + (static_cast<size_t>(t) * h_k + h_loc) * head_k_dim;
            if (v0) dst[d0] = y0 * inv;
            if (v1) dst[d1] = y1 * inv;
        } else {
            float* dst = dst_base + (static_cast<size_t>(t) * h_v + h_loc) * head_v_dim;
            if (v0) dst[d0] = y0;
            if (v1) dst[d1] = y1;
        }
    }
}

// conv_state[s] = input at time n_tok - hist + s (falls back to old state when n_tok < hist).
// Runs after the prefill conv kernel, which still reads the old state.
__global__ void qwen4_gdn_conv_state_update_kernel(
    const float* __restrict__ qkv_in,
    uint32_t qkv_stride,
    float* __restrict__ conv_state,
    uint32_t n_tok,
    uint32_t conv_ch,
    uint32_t hist
) {
    const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_ch || hist == 0u || hist > 7u) return;
    float nv[8];
    for (uint32_t s = 0u; s < hist; ++s) {
        const int32_t src_t = static_cast<int32_t>(n_tok) - static_cast<int32_t>(hist) + static_cast<int32_t>(s);
        nv[s] = (src_t >= 0)
            ? qkv_in[static_cast<size_t>(src_t) * qkv_stride + ch]
            : conv_state[static_cast<size_t>(s + n_tok) * conv_ch + ch];
    }
    for (uint32_t s = 0u; s < hist; ++s) {
        conv_state[static_cast<size_t>(s) * conv_ch + ch] = nv[s];
    }
}

// Specialized Blackwell fast GDN recurrence for head_k_dim == 128 (single-token & batched decode).
// State layout: ssm_state[hv, j, i] = S_hv[i, j] (row j has 128 contiguous floats = 32 float4s).
// CRITICAL: hk = hv % h_k (modulo, NOT hv / 2!).
// 4 warps/CTA (1,024 CTAs = 6 CTAs/SM for n_tok=1); supports batch_slots and out == nullptr (rs_replay).
__global__ void qwen4_gdn_recurrence_k128_1tok_kernel(
    const float* __restrict__ q,          // [n_tok, h_k, 128] (nullable if out == nullptr)
    const float* __restrict__ k,          // [n_tok, h_k, 128]
    const float* __restrict__ v,          // [n_tok, h_v, head_v_dim]
    const float* __restrict__ g,          // [n_tok, h_v]
    const float* __restrict__ beta,       // [n_tok, h_v]
    float* __restrict__ ssm_state,        // [h_v, head_v_dim, 128] (or [max_slots, batch_state_stride])
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_v_dim,
    const uint32_t* __restrict__ batch_slots, // nullptr for single-stream, else [n_tok] slot ids
    size_t batch_state_stride,
    float* __restrict__ out,              // [n_tok, h_v, head_v_dim] (nullable for rs_replay)
    const float* __restrict__ z,          // optional [n_tok, z_stride] base for fused gated RMSNorm
    uint32_t z_stride,
    uint32_t z_offset,
    const float* __restrict__ ssm_norm,   // optional [head_v_dim] RMSNorm weight
    float eps,
    unsigned int* __restrict__ gdn_done   // optional zeroed [n_tok * h_v] atomic counter
) {
    LOOPY_PDL_ENTRY();
    const uint32_t hv = blockIdx.x;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t j = blockIdx.y * 4u + warp;
    const bool is_batched = (batch_slots != nullptr);
    const uint32_t b = is_batched ? blockIdx.z : 0u;
    if (hv >= h_v || b >= n_tok) return;

    if (j < head_v_dim) {
        const uint32_t hk = hv % h_k;
        const float scale = rsqrtf(128.0f);

        float* st_base = is_batched
            ? (ssm_state + static_cast<size_t>(loopy_ld_act(&batch_slots[b])) * batch_state_stride)
            : ssm_state;
        const size_t row_off = (static_cast<size_t>(hv) * head_v_dim + j) * 32u + lane;
        float4* st4 = reinterpret_cast<float4*>(st_base);
        float4 s_reg = loopy_ld_act(&st4[row_off]);

        const float4* k4_ptr = reinterpret_cast<const float4*>(k + (static_cast<size_t>(b) * h_k + hk) * 128u);
        const float4 kv_in = loopy_ld_act(&k4_ptr[lane]);

        const float decay = expf(loopy_ld_act(&g[static_cast<size_t>(b) * h_v + hv]));
        const float b_val = loopy_ld_act(&beta[static_cast<size_t>(b) * h_v + hv]);
        const float vj = loopy_ld_act(&v[(static_cast<size_t>(b) * h_v + hv) * head_v_dim + j]);

        s_reg.x *= decay;
        s_reg.y *= decay;
        s_reg.z *= decay;
        s_reg.w *= decay;

        float kv_dot = fmaf(s_reg.x, kv_in.x, fmaf(s_reg.y, kv_in.y, fmaf(s_reg.z, kv_in.z, s_reg.w * kv_in.w)));
        kv_dot = warp_reduce_sum(kv_dot);

        const float delta = (vj - kv_dot) * b_val;
        s_reg.x = fmaf(kv_in.x, delta, s_reg.x);
        s_reg.y = fmaf(kv_in.y, delta, s_reg.y);
        s_reg.z = fmaf(kv_in.z, delta, s_reg.z);
        s_reg.w = fmaf(kv_in.w, delta, s_reg.w);

        st4[row_off] = s_reg;

        if (out != nullptr) {
            const float4* q4_ptr = reinterpret_cast<const float4*>(q + (static_cast<size_t>(b) * h_k + hk) * 128u);
            const float4 qv_in = loopy_ld_act(&q4_ptr[lane]);
            float q_dot = fmaf(s_reg.x, qv_in.x, fmaf(s_reg.y, qv_in.y, fmaf(s_reg.z, qv_in.z, s_reg.w * qv_in.w)));
            q_dot = warp_reduce_sum(q_dot);
            if (lane == 0u) {
                out[(static_cast<size_t>(b) * h_v + hv) * head_v_dim + j] = scale * q_dot;
            }
        }
    }

    if (out != nullptr && z != nullptr && ssm_norm != nullptr && gdn_done != nullptr && head_v_dim <= 256u) {
        __shared__ bool s_last;
        __shared__ float smem_warp[8];
        __syncthreads();
        const size_t done_idx = static_cast<size_t>(b) * h_v + hv;
        if (threadIdx.x == 0u) {
            __threadfence();
            const unsigned int prev = atomicInc(&gdn_done[done_idx], gridDim.y - 1u);
            s_last = (prev == gridDim.y - 1u);
        }
        __syncthreads();
        if (!s_last) return;
        __threadfence();

        float* o_ptr = out + (static_cast<size_t>(b) * h_v + hv) * head_v_dim;
        const float* z_ptr = z + static_cast<size_t>(b) * z_stride + z_offset + static_cast<size_t>(hv) * head_v_dim;
        const uint32_t i0 = threadIdx.x;
        const uint32_t i1 = threadIdx.x + blockDim.x;
        const float v0 = (i0 < head_v_dim) ? __ldcg(&o_ptr[i0]) : 0.0f;
        const float v1 = (i1 < head_v_dim) ? __ldcg(&o_ptr[i1]) : 0.0f;
        float sq = fmaf(v0, v0, v1 * v1);
        sq = block_reduce_sum(sq, smem_warp);
        const float inv = rsqrtf((sq / static_cast<float>(head_v_dim)) + eps);
        if (i0 < head_v_dim) {
            o_ptr[i0] = (v0 * inv * __ldg(&ssm_norm[i0])) * qwen4_sigmoid(loopy_ld_act(&z_ptr[i0]));
        }
        if (i1 < head_v_dim) {
            o_ptr[i1] = (v1 * inv * __ldg(&ssm_norm[i1])) * qwen4_sigmoid(loopy_ld_act(&z_ptr[i1]));
        }
    }
}

// 1-token GDN recurrence (head_k_dim 128, single stream) with qwen4_gdn_beta_decay folded in:
// reads the merged [beta | alpha] projection and computes beta = sigmoid(beta_raw) and
// g = softplus(alpha_raw + dt_bias) * ssm_a exactly as qwen4_gdn_beta_decay_kernel does, then
// runs the qwen4_gdn_recurrence_k128_1tok_kernel math unchanged.
__global__ void qwen4_gdn_recurrence_k128_1tok_ba_kernel(
    const float* __restrict__ q,          // [h_k, 128]
    const float* __restrict__ k,          // [h_k, 128]
    const float* __restrict__ v,          // [h_v, head_v_dim]
    const float* __restrict__ ba,         // [2 * h_v] = [beta_raw | alpha_raw]
    const float* __restrict__ dt_bias,    // [h_v]
    const float* __restrict__ ssm_a,      // [h_v]
    float* __restrict__ ssm_state,        // [h_v, head_v_dim, 128]
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_v_dim,
    float* __restrict__ out,              // [h_v, head_v_dim]
    const float* __restrict__ z,          // optional fused gate [1, z_stride]
    uint32_t z_stride,
    uint32_t z_offset,
    const float* __restrict__ ssm_norm,   // optional [head_v_dim]
    float eps,
    unsigned int* __restrict__ gdn_done   // optional zeroed [h_v] atomic counter
) {
    const uint32_t hv = blockIdx.x;
    const float dt_b = (hv < h_v) ? __ldg(&dt_bias[hv]) : 0.0f;
    const float sa = (hv < h_v) ? __ldg(&ssm_a[hv]) : 0.0f;
    LOOPY_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t j = blockIdx.y * 4u + warp;
    if (hv >= h_v) return;

    if (j < head_v_dim) {
        const uint32_t hk = hv % h_k;
        const float scale = rsqrtf(128.0f);

        const size_t row_off = (static_cast<size_t>(hv) * head_v_dim + j) * 32u + lane;
        float4* st4 = reinterpret_cast<float4*>(ssm_state);
        float4 s_reg = loopy_ld_act(&st4[row_off]);

        const float4* k4_ptr = reinterpret_cast<const float4*>(k + static_cast<size_t>(hk) * 128u);
        const float4 kv_in = loopy_ld_act(&k4_ptr[lane]);

        float b_val = 0.0f;
        float decay = 0.0f;
        if (lane == 0u) {
            const float beta_raw = loopy_ld_act(&ba[hv]);
            const float alpha_raw = loopy_ld_act(&ba[h_v + hv]);
            b_val = qwen4_sigmoid(beta_raw);
            const float g_val = qwen4_softplus(alpha_raw + dt_b) * sa;
            decay = expf(g_val);
        }
        b_val = __shfl_sync(0xFFFFFFFFu, b_val, 0);
        decay = __shfl_sync(0xFFFFFFFFu, decay, 0);
        const float vj = loopy_ld_act(&v[static_cast<size_t>(hv) * head_v_dim + j]);

        s_reg.x *= decay;
        s_reg.y *= decay;
        s_reg.z *= decay;
        s_reg.w *= decay;

        float kv_dot = fmaf(s_reg.x, kv_in.x, fmaf(s_reg.y, kv_in.y, fmaf(s_reg.z, kv_in.z, s_reg.w * kv_in.w)));
        kv_dot = warp_reduce_sum(kv_dot);

        const float delta = (vj - kv_dot) * b_val;
        s_reg.x = fmaf(kv_in.x, delta, s_reg.x);
        s_reg.y = fmaf(kv_in.y, delta, s_reg.y);
        s_reg.z = fmaf(kv_in.z, delta, s_reg.z);
        s_reg.w = fmaf(kv_in.w, delta, s_reg.w);

        st4[row_off] = s_reg;

        const float4* q4_ptr = reinterpret_cast<const float4*>(q + static_cast<size_t>(hk) * 128u);
        const float4 qv_in = loopy_ld_act(&q4_ptr[lane]);
        float q_dot = fmaf(s_reg.x, qv_in.x, fmaf(s_reg.y, qv_in.y, fmaf(s_reg.z, qv_in.z, s_reg.w * qv_in.w)));
        q_dot = warp_reduce_sum(q_dot);
        if (lane == 0u) {
            out[static_cast<size_t>(hv) * head_v_dim + j] = scale * q_dot;
        }
    }

    if (z != nullptr && ssm_norm != nullptr && gdn_done != nullptr && head_v_dim <= 256u) {
        __shared__ bool s_last;
        __shared__ float smem_warp[8];
        __syncthreads();
        if (threadIdx.x == 0u) {
            __threadfence();
            const unsigned int prev = atomicInc(&gdn_done[hv], gridDim.y - 1u);
            s_last = (prev == gridDim.y - 1u);
        }
        __syncthreads();
        if (!s_last) return;
        __threadfence();

        float* o_ptr = out + static_cast<size_t>(hv) * head_v_dim;
        const float* z_ptr = z + z_offset + static_cast<size_t>(hv) * head_v_dim;
        const uint32_t i0 = threadIdx.x;
        const uint32_t i1 = threadIdx.x + blockDim.x;
        const float v0 = (i0 < head_v_dim) ? __ldcg(&o_ptr[i0]) : 0.0f;
        const float v1 = (i1 < head_v_dim) ? __ldcg(&o_ptr[i1]) : 0.0f;
        float sq = fmaf(v0, v0, v1 * v1);
        sq = block_reduce_sum(sq, smem_warp);
        const float inv = rsqrtf((sq / static_cast<float>(head_v_dim)) + eps);
        if (i0 < head_v_dim) {
            o_ptr[i0] = (v0 * inv * __ldg(&ssm_norm[i0])) * qwen4_sigmoid(loopy_ld_act(&z_ptr[i0]));
        }
        if (i1 < head_v_dim) {
            o_ptr[i1] = (v1 * inv * __ldg(&ssm_norm[i1])) * qwen4_sigmoid(loopy_ld_act(&z_ptr[i1]));
        }
    }
}

// Single-CTA-per-(head, token) batched GDN recurrence + fused gated RMSNorm (k=128, v=128, n_tok>=5).
// Eliminates cross-CTA atomics, __threadfence(), global pre-norm roundtrip, and redundant k/q loads
// while preserving 0-ULP arithmetic equivalence to qwen4_gdn_recurrence_k128_1tok_kernel.
__global__ void __launch_bounds__(256, 3) qwen4_gdn_recurrence_k128_b16_1cta_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    float* __restrict__ ssm_state,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    const uint32_t* __restrict__ batch_slots,
    size_t batch_state_stride,
    float* __restrict__ out,
    const float* __restrict__ z,
    uint32_t z_stride,
    uint32_t z_offset,
    const float* __restrict__ ssm_norm,
    float eps
) {
    __shared__ float s_out[128];
    __shared__ float smem_warp[8];
    const uint32_t hv = blockIdx.x;
    const uint32_t b = blockIdx.y;
    if (hv >= h_v || b >= n_tok) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t hk = hv % h_k;
    const float scale = rsqrtf(128.0f);

    float* st_base = ssm_state + static_cast<size_t>(loopy_ld_act(&batch_slots[b])) * batch_state_stride;
    float4* st4 = reinterpret_cast<float4*>(st_base);
    const float4 kv_in = loopy_ld_act(&reinterpret_cast<const float4*>(k + (static_cast<size_t>(b) * h_k + hk) * 128u)[lane]);
    const float4 qv_in = loopy_ld_act(&reinterpret_cast<const float4*>(q + (static_cast<size_t>(b) * h_k + hk) * 128u)[lane]);
    const float decay = expf(loopy_ld_act(&g[static_cast<size_t>(b) * h_v + hv]));
    const float b_val = loopy_ld_act(&beta[static_cast<size_t>(b) * h_v + hv]);

    for (uint32_t jj = 0u; jj < 16u; ++jj) {
        const uint32_t j = jj * 8u + warp;
        const size_t row_off = (static_cast<size_t>(hv) * 128u + j) * 32u + lane;
        float4 s_reg = loopy_ld_act(&st4[row_off]);
        const float vj = loopy_ld_act(&v[(static_cast<size_t>(b) * h_v + hv) * 128u + j]);

        s_reg.x *= decay;
        s_reg.y *= decay;
        s_reg.z *= decay;
        s_reg.w *= decay;

        float kv_dot = fmaf(s_reg.x, kv_in.x, fmaf(s_reg.y, kv_in.y, fmaf(s_reg.z, kv_in.z, s_reg.w * kv_in.w)));
        kv_dot = warp_reduce_sum(kv_dot);

        const float delta = (vj - kv_dot) * b_val;
        s_reg.x = fmaf(kv_in.x, delta, s_reg.x);
        s_reg.y = fmaf(kv_in.y, delta, s_reg.y);
        s_reg.z = fmaf(kv_in.z, delta, s_reg.z);
        s_reg.w = fmaf(kv_in.w, delta, s_reg.w);
        st4[row_off] = s_reg;

        float q_dot = fmaf(s_reg.x, qv_in.x, fmaf(s_reg.y, qv_in.y, fmaf(s_reg.z, qv_in.z, s_reg.w * qv_in.w)));
        q_dot = warp_reduce_sum(q_dot);
        if (lane == 0u) {
            s_out[j] = scale * q_dot;
        }
    }
    __syncthreads();

    const float v0 = (threadIdx.x < 128u) ? s_out[threadIdx.x] : 0.0f;
    const float sq = block_reduce_sum(fmaf(v0, v0, 0.0f), smem_warp);
    if (threadIdx.x < 128u) {
        const float inv = rsqrtf((sq / 128.0f) + eps);
        float* o_ptr = out + (static_cast<size_t>(b) * h_v + hv) * 128u;
        const float* z_ptr = z + static_cast<size_t>(b) * z_stride + z_offset + static_cast<size_t>(hv) * 128u;
        o_ptr[threadIdx.x] = (v0 * inv * __ldg(&ssm_norm[threadIdx.x])) * qwen4_sigmoid(loopy_ld_act(&z_ptr[threadIdx.x]));
    }
}

extern "C" int32_t loopy_cuda_qwen4_gdn_recurrence_1tok_ba(
    uint64_t stream, uint64_t q, uint64_t k, uint64_t v, uint64_t ba, uint64_t dt_bias, uint64_t ssm_a,
    uint64_t ssm_state, uint32_t h_k, uint32_t h_v, uint32_t head_v_dim, uint64_t out
) {
    if (h_k == 0u || h_v == 0u || head_v_dim == 0u) return 0;
    dim3 grid(h_v, (head_v_dim + 3u) / 4u, 1u);
    loopy_launch_pdl(qwen4_gdn_recurrence_k128_1tok_ba_kernel, grid, 128, 0, reinterpret_cast<cudaStream_t>(stream),
        reinterpret_cast<const float*>(q), reinterpret_cast<const float*>(k), reinterpret_cast<const float*>(v),
        reinterpret_cast<const float*>(ba), reinterpret_cast<const float*>(dt_bias),
        reinterpret_cast<const float*>(ssm_a), reinterpret_cast<float*>(ssm_state),
        h_k, h_v, head_v_dim, reinterpret_cast<float*>(out),
        nullptr, 0u, 0u, nullptr, 0.0f, nullptr);
    return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t loopy_cuda_qwen4_gdn_recurrence_1tok_ba_gated(
    uint64_t stream, uint64_t q, uint64_t k, uint64_t v, uint64_t ba, uint64_t dt_bias, uint64_t ssm_a,
    uint64_t ssm_state, uint32_t h_k, uint32_t h_v, uint32_t head_v_dim, uint64_t out,
    uint64_t z, uint32_t z_stride, uint32_t z_offset, uint64_t ssm_norm, float eps, uint64_t gdn_done
) {
    if (h_k == 0u || h_v == 0u || head_v_dim == 0u) return 0;
    dim3 grid(h_v, (head_v_dim + 3u) / 4u, 1u);
    loopy_launch_pdl(qwen4_gdn_recurrence_k128_1tok_ba_kernel, grid, 128, 0, reinterpret_cast<cudaStream_t>(stream),
        reinterpret_cast<const float*>(q), reinterpret_cast<const float*>(k), reinterpret_cast<const float*>(v),
        reinterpret_cast<const float*>(ba), reinterpret_cast<const float*>(dt_bias),
        reinterpret_cast<const float*>(ssm_a), reinterpret_cast<float*>(ssm_state),
        h_k, h_v, head_v_dim, reinterpret_cast<float*>(out),
        reinterpret_cast<const float*>(z), z_stride, z_offset,
        reinterpret_cast<const float*>(ssm_norm), eps, reinterpret_cast<unsigned int*>(gdn_done));
    return static_cast<int32_t>(cudaGetLastError());
}

// Specialized Blackwell fast GDN prefill/verify recurrence for head_k_dim == 128 (n_tok > 1, single-stream).
// 8 warps/CTA (8 rows j share SMEM q/k -> 2x less Q/K global traffic) + SMEM-staged coalesced V reads & O writes.
// Keeps S[i, j] in registers across ALL n_tok tokens (reads/writes 2 MiB state ONCE even for pp2048!).
template <uint32_t T_TILE = 16u>
__global__ void __launch_bounds__(256) qwen4_gdn_recurrence_k128_prefill_kernel(
    const float* __restrict__ q,          // [n_tok, h_k, 128] (nullable if out == nullptr)
    const float* __restrict__ k,          // [n_tok, h_k, 128]
    const float* __restrict__ v,          // [n_tok, h_v, head_v_dim]
    const float* __restrict__ g,          // [n_tok, h_v]
    const float* __restrict__ beta,       // [n_tok, h_v]
    float* __restrict__ ssm_state,        // [h_v, head_v_dim, 128]
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_v_dim,
    float* __restrict__ out,              // [n_tok, h_v, head_v_dim] (nullable for rs_replay)
    const float* __restrict__ z,          // optional fused gate [n_tok, z_stride]
    uint32_t z_stride,
    uint32_t z_offset,
    const float* __restrict__ ssm_norm,   // optional [head_v_dim]
    float eps,
    unsigned int* __restrict__ gdn_done,  // optional zeroed [h_v] atomic counter
    float* __restrict__ ssm_state_mid,    // nullable; snapshot after t=0 for K=1/K=2 ping-pong
    float* __restrict__ ssm_state_mid1 = nullptr, // nullable; snapshot after t=1 for K=2 ping-pong
    float* __restrict__ ssm_state_dst = nullptr   // nullable; write final state here instead of ssm_state
) {
    LOOPY_PDL_ENTRY();
    __shared__ float4 smem_q4[T_TILE][32];
    __shared__ float4 smem_k4[T_TILE][32];
    __shared__ float smem_decay[T_TILE];
    __shared__ float smem_beta[T_TILE];
    __shared__ float smem_v[T_TILE][8];
    __shared__ float smem_o[T_TILE][8];

    const uint32_t hv = blockIdx.x;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t j_base = blockIdx.y * 8u;
    const uint32_t j = j_base + warp;
    if (hv >= h_v) return;
    const bool valid_row = (j < head_v_dim);
    const uint32_t hk = hv % h_k;
    const float scale = rsqrtf(128.0f);

    const size_t row_off = (static_cast<size_t>(hv) * head_v_dim + j) * 32u + lane;
    float4* st4 = reinterpret_cast<float4*>(ssm_state);
    float4 s_reg = valid_row ? loopy_ld_act(&st4[row_off]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (uint32_t t_base = 0u; t_base < n_tok; t_base += T_TILE) {
        const uint32_t tc = min(T_TILE, n_tok - t_base);
        const uint32_t total_vec = tc * 32u;
        for (uint32_t idx = threadIdx.x; idx < total_vec; idx += 256u) {
            const uint32_t ti = idx >> 5;
            const uint32_t l = idx & 31u;
            const size_t qk_off = (static_cast<size_t>(t_base + ti) * h_k + hk) * 128u;
            if (out != nullptr) {
                smem_q4[ti][l] = loopy_ld_act(&reinterpret_cast<const float4*>(q + qk_off)[l]);
            }
            smem_k4[ti][l] = loopy_ld_act(&reinterpret_cast<const float4*>(k + qk_off)[l]);
        }
        // Coalesced load of V[t_base..t_base+tc, hv, j_base..j_base+7] (up to 128 floats, 128 threads).
        if (threadIdx.x < tc * 8u) {
            const uint32_t ti = threadIdx.x >> 3;
            const uint32_t w = threadIdx.x & 7u;
            const uint32_t jg = j_base + w;
            smem_v[ti][w] = (jg < head_v_dim)
                ? loopy_ld_act(&v[(static_cast<size_t>(t_base + ti) * h_v + hv) * head_v_dim + jg])
                : 0.0f;
        }
        if (threadIdx.x < tc) {
            const size_t gb_off = static_cast<size_t>(t_base + threadIdx.x) * h_v + hv;
            smem_decay[threadIdx.x] = expf(loopy_ld_act(&g[gb_off]));
            smem_beta[threadIdx.x] = loopy_ld_act(&beta[gb_off]);
        }
        __syncthreads();

        if (valid_row) {
            for (uint32_t ti = 0u; ti < tc; ++ti) {
                const float4 kv_in = smem_k4[ti][lane];
                const float decay = smem_decay[ti];
                const float b_val = smem_beta[ti];
                const float vj = smem_v[ti][warp];

                s_reg.x *= decay;
                s_reg.y *= decay;
                s_reg.z *= decay;
                s_reg.w *= decay;

                float kv_dot = fmaf(s_reg.x, kv_in.x, fmaf(s_reg.y, kv_in.y, fmaf(s_reg.z, kv_in.z, s_reg.w * kv_in.w)));
                kv_dot = warp_reduce_sum(kv_dot);

                const float delta = (vj - kv_dot) * b_val;
                s_reg.x = fmaf(kv_in.x, delta, s_reg.x);
                s_reg.y = fmaf(kv_in.y, delta, s_reg.y);
                s_reg.z = fmaf(kv_in.z, delta, s_reg.z);
                s_reg.w = fmaf(kv_in.w, delta, s_reg.w);

                if (out != nullptr) {
                    const float4 qv_in = smem_q4[ti][lane];
                    float q_dot = fmaf(s_reg.x, qv_in.x, fmaf(s_reg.y, qv_in.y, fmaf(s_reg.z, qv_in.z, s_reg.w * qv_in.w)));
                    q_dot = warp_reduce_sum(q_dot);
                    if (lane == 0u) {
                        smem_o[ti][warp] = scale * q_dot;
                    }
                }
                if (t_base == 0u && ti == 0u && ssm_state_mid != nullptr) {
                    __stcs(&reinterpret_cast<float4*>(ssm_state_mid)[row_off], s_reg);
                } else if (t_base == 0u && ti == 1u && ssm_state_mid1 != nullptr) {
                    __stcs(&reinterpret_cast<float4*>(ssm_state_mid1)[row_off], s_reg);
                }
            }
        }
        __syncthreads();

        // Coalesced store of out[t_base..t_base+tc, hv, j_base..j_base+7].
        if (out != nullptr && threadIdx.x < tc * 8u) {
            const uint32_t ti = threadIdx.x >> 3;
            const uint32_t w = threadIdx.x & 7u;
            const uint32_t jg = j_base + w;
            if (jg < head_v_dim) {
                out[(static_cast<size_t>(t_base + ti) * h_v + hv) * head_v_dim + jg] = smem_o[ti][w];
            }
        }
        if (t_base + T_TILE < n_tok) {
            __syncthreads();
        }
    }

    if (valid_row) {
        float4* dst4 = (ssm_state_dst != nullptr) ? reinterpret_cast<float4*>(ssm_state_dst) : st4;
        dst4[row_off] = s_reg;
    }

    if (out != nullptr && z != nullptr && ssm_norm != nullptr && gdn_done != nullptr && head_v_dim <= 256u) {
        __shared__ bool s_last;
        __shared__ float smem_warp_norm[8];
        __syncthreads();
        if (threadIdx.x == 0u) {
            __threadfence();
            const unsigned int prev = atomicInc(&gdn_done[hv], gridDim.y - 1u);
            s_last = (prev == gridDim.y - 1u);
        }
        __syncthreads();
        if (!s_last) return;
        __threadfence();

        for (uint32_t t = 0u; t < n_tok; ++t) {
            float* o_ptr = out + (static_cast<size_t>(t) * h_v + hv) * head_v_dim;
            const float* z_ptr = z + static_cast<size_t>(t) * z_stride + z_offset + static_cast<size_t>(hv) * head_v_dim;
            const uint32_t i0 = threadIdx.x;
            const uint32_t i1 = threadIdx.x + 128u;
            const float v0 = (threadIdx.x < 128u && i0 < head_v_dim) ? __ldcg(&o_ptr[i0]) : 0.0f;
            const float v1 = (threadIdx.x < 128u && i1 < head_v_dim) ? __ldcg(&o_ptr[i1]) : 0.0f;
            float sq = fmaf(v0, v0, v1 * v1);
            sq = block_reduce_sum(sq, smem_warp_norm);
            const float inv = rsqrtf((sq / static_cast<float>(head_v_dim)) + eps);
            if (threadIdx.x < 128u) {
                if (i0 < head_v_dim) {
                    o_ptr[i0] = (v0 * inv * __ldg(&ssm_norm[i0])) * qwen4_sigmoid(loopy_ld_act(&z_ptr[i0]));
                }
                if (i1 < head_v_dim) {
                    o_ptr[i1] = (v1 * inv * __ldg(&ssm_norm[i1])) * qwen4_sigmoid(loopy_ld_act(&z_ptr[i1]));
                }
            }
            if (t + 1u < n_tok) __syncthreads();
        }
    }
}

// 2-rows-per-warp GDN K128 recurrence kernel (grid = (h_v, ceil(head_v_dim/16)) -> 256 CTAs vs 512):
// halves redundant Q/K/decay/beta loads and optionally omits inter-CTA fences in favor of PDL norm tail.
template <uint32_t T_TILE = 16u, bool FUSED_NORM = true>
__global__ void __launch_bounds__(256) qwen4_gdn_recurrence_k128_r2_prefill_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    float* __restrict__ ssm_state,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_v_dim,
    float* __restrict__ out,
    const float* __restrict__ z,
    uint32_t z_stride,
    uint32_t z_offset,
    const float* __restrict__ ssm_norm,
    float eps,
    unsigned int* __restrict__ gdn_done,
    float* __restrict__ ssm_state_mid,
    float* __restrict__ ssm_state_mid1 = nullptr
) {
    const uint32_t hv = blockIdx.x;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t j_base = blockIdx.y * 16u;
    const uint32_t j0 = j_base + warp * 2u;
    const uint32_t j1 = j0 + 1u;
    const bool active = (hv < h_v);
    const bool valid0 = active && (j0 < head_v_dim);
    const bool valid1 = active && (j1 < head_v_dim);
    const size_t row_off0 = (static_cast<size_t>(hv) * head_v_dim + j0) * 32u + lane;
    const size_t row_off1 = row_off0 + 32u;
    float4* st4 = reinterpret_cast<float4*>(ssm_state);
    float4 s_reg0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s_reg1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    LOOPY_PDL_ENTRY();
    __shared__ float4 smem_q4[T_TILE][32];
    __shared__ float4 smem_k4[T_TILE][32];
    __shared__ float smem_decay[T_TILE];
    __shared__ float smem_beta[T_TILE];
    __shared__ float smem_v[T_TILE][16];
    __shared__ float smem_o[T_TILE][16];

    if (!active) return;
    const uint32_t hk = hv % h_k;
    const float scale = rsqrtf(128.0f);
    if (valid0) s_reg0 = loopy_ld_act(&st4[row_off0]);
    if (valid1) s_reg1 = loopy_ld_act(&st4[row_off1]);

    for (uint32_t t_base = 0u; t_base < n_tok; t_base += T_TILE) {
        const uint32_t tc = min(T_TILE, n_tok - t_base);
        const uint32_t total_vec = tc * 32u;
        for (uint32_t idx = threadIdx.x; idx < total_vec; idx += 256u) {
            const uint32_t ti = idx >> 5;
            const uint32_t l = idx & 31u;
            const size_t qk_off = (static_cast<size_t>(t_base + ti) * h_k + hk) * 128u;
            if (out != nullptr) {
                smem_q4[ti][l] = loopy_ld_act(&reinterpret_cast<const float4*>(q + qk_off)[l]);
            }
            smem_k4[ti][l] = loopy_ld_act(&reinterpret_cast<const float4*>(k + qk_off)[l]);
        }
        if (threadIdx.x < tc * 16u) {
            const uint32_t ti = threadIdx.x >> 4;
            const uint32_t w = threadIdx.x & 15u;
            const uint32_t jg = j_base + w;
            smem_v[ti][w] = (jg < head_v_dim)
                ? loopy_ld_act(&v[(static_cast<size_t>(t_base + ti) * h_v + hv) * head_v_dim + jg])
                : 0.0f;
        }
        if (threadIdx.x < tc) {
            const size_t gb_off = static_cast<size_t>(t_base + threadIdx.x) * h_v + hv;
            smem_decay[threadIdx.x] = expf(loopy_ld_act(&g[gb_off]));
            smem_beta[threadIdx.x] = loopy_ld_act(&beta[gb_off]);
        }
        __syncthreads();

        for (uint32_t ti = 0u; ti < tc; ++ti) {
            const float4 kv_in = smem_k4[ti][lane];
            const float4 qv_in = (out != nullptr) ? smem_q4[ti][lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float decay = smem_decay[ti];
            const float b_val = smem_beta[ti];
            if (valid0) {
                const float vj0 = smem_v[ti][warp * 2u];
                s_reg0.x *= decay; s_reg0.y *= decay; s_reg0.z *= decay; s_reg0.w *= decay;
                float kv_dot0 = warp_reduce_sum(fmaf(s_reg0.x, kv_in.x, fmaf(s_reg0.y, kv_in.y, fmaf(s_reg0.z, kv_in.z, s_reg0.w * kv_in.w))));
                const float d0 = (vj0 - kv_dot0) * b_val;
                s_reg0.x = fmaf(kv_in.x, d0, s_reg0.x);
                s_reg0.y = fmaf(kv_in.y, d0, s_reg0.y);
                s_reg0.z = fmaf(kv_in.z, d0, s_reg0.z);
                s_reg0.w = fmaf(kv_in.w, d0, s_reg0.w);
                if (out != nullptr) {
                    const float qd0 = warp_reduce_sum(fmaf(s_reg0.x, qv_in.x, fmaf(s_reg0.y, qv_in.y, fmaf(s_reg0.z, qv_in.z, s_reg0.w * qv_in.w))));
                    if (lane == 0u) smem_o[ti][warp * 2u] = scale * qd0;
                }
            }
            if (valid1) {
                const float vj1 = smem_v[ti][warp * 2u + 1u];
                s_reg1.x *= decay; s_reg1.y *= decay; s_reg1.z *= decay; s_reg1.w *= decay;
                float kv_dot1 = warp_reduce_sum(fmaf(s_reg1.x, kv_in.x, fmaf(s_reg1.y, kv_in.y, fmaf(s_reg1.z, kv_in.z, s_reg1.w * kv_in.w))));
                const float d1 = (vj1 - kv_dot1) * b_val;
                s_reg1.x = fmaf(kv_in.x, d1, s_reg1.x);
                s_reg1.y = fmaf(kv_in.y, d1, s_reg1.y);
                s_reg1.z = fmaf(kv_in.z, d1, s_reg1.z);
                s_reg1.w = fmaf(kv_in.w, d1, s_reg1.w);
                if (out != nullptr) {
                    const float qd1 = warp_reduce_sum(fmaf(s_reg1.x, qv_in.x, fmaf(s_reg1.y, qv_in.y, fmaf(s_reg1.z, qv_in.z, s_reg1.w * qv_in.w))));
                    if (lane == 0u) smem_o[ti][warp * 2u + 1u] = scale * qd1;
                }
            }
            if (t_base == 0u && ti == 0u && ssm_state_mid != nullptr) {
                if (valid0) __stcs(&reinterpret_cast<float4*>(ssm_state_mid)[row_off0], s_reg0);
                if (valid1) __stcs(&reinterpret_cast<float4*>(ssm_state_mid)[row_off1], s_reg1);
            } else if (t_base == 0u && ti == 1u && ssm_state_mid1 != nullptr) {
                if (valid0) __stcs(&reinterpret_cast<float4*>(ssm_state_mid1)[row_off0], s_reg0);
                if (valid1) __stcs(&reinterpret_cast<float4*>(ssm_state_mid1)[row_off1], s_reg1);
            }
        }
        __syncthreads();

        if (out != nullptr && threadIdx.x < tc * 16u) {
            const uint32_t ti = threadIdx.x >> 4;
            const uint32_t w = threadIdx.x & 15u;
            const uint32_t jg = j_base + w;
            if (jg < head_v_dim) {
                out[(static_cast<size_t>(t_base + ti) * h_v + hv) * head_v_dim + jg] = smem_o[ti][w];
            }
        }
        if (t_base + T_TILE < n_tok) {
            __syncthreads();
        }
    }

    if (valid0) st4[row_off0] = s_reg0;
    if (valid1) st4[row_off1] = s_reg1;

    if constexpr (FUSED_NORM) {
        if (out != nullptr && z != nullptr && ssm_norm != nullptr && gdn_done != nullptr && head_v_dim <= 256u) {
            __shared__ bool s_last;
            __shared__ float smem_warp_norm[8];
            __syncthreads();
            if (threadIdx.x == 0u) {
                __threadfence();
                const unsigned int prev = atomicInc(&gdn_done[hv], gridDim.y - 1u);
                s_last = (prev == gridDim.y - 1u);
            }
            __syncthreads();
            if (!s_last) return;
            __threadfence();

            for (uint32_t t = 0u; t < n_tok; ++t) {
                float* o_ptr = out + (static_cast<size_t>(t) * h_v + hv) * head_v_dim;
                const float* z_ptr = z + static_cast<size_t>(t) * z_stride + z_offset + static_cast<size_t>(hv) * head_v_dim;
                const uint32_t i0 = threadIdx.x;
                const uint32_t i1 = threadIdx.x + 128u;
                const float v0 = (threadIdx.x < 128u && i0 < head_v_dim) ? __ldcg(&o_ptr[i0]) : 0.0f;
                const float v1 = (threadIdx.x < 128u && i1 < head_v_dim) ? __ldcg(&o_ptr[i1]) : 0.0f;
                float sq = fmaf(v0, v0, v1 * v1);
                sq = block_reduce_sum(sq, smem_warp_norm);
                const float inv = rsqrtf((sq / static_cast<float>(head_v_dim)) + eps);
                if (threadIdx.x < 128u) {
                    if (i0 < head_v_dim) {
                        o_ptr[i0] = (v0 * inv * __ldg(&ssm_norm[i0])) * qwen4_sigmoid(loopy_ld_act(&z_ptr[i0]));
                    }
                    if (i1 < head_v_dim) {
                        o_ptr[i1] = (v1 * inv * __ldg(&ssm_norm[i1])) * qwen4_sigmoid(loopy_ld_act(&z_ptr[i1]));
                    }
                }
                if (t + 1u < n_tok) __syncthreads();
            }
        }
    }
}

__device__ __forceinline__ float qwen4_gdn_k128_step(
    float4& s_reg,
    const float4 kv_in,
    float decay,
    float b_val,
    float vj,
    bool has_out,
    const float4 qv_in,
    float scale
) {
    s_reg.x *= decay;
    s_reg.y *= decay;
    s_reg.z *= decay;
    s_reg.w *= decay;

    float kv_dot = fmaf(s_reg.x, kv_in.x, fmaf(s_reg.y, kv_in.y, fmaf(s_reg.z, kv_in.z, s_reg.w * kv_in.w)));
    kv_dot = warp_reduce_sum(kv_dot);

    const float delta = (vj - kv_dot) * b_val;
    s_reg.x = fmaf(kv_in.x, delta, s_reg.x);
    s_reg.y = fmaf(kv_in.y, delta, s_reg.y);
    s_reg.z = fmaf(kv_in.z, delta, s_reg.z);
    s_reg.w = fmaf(kv_in.w, delta, s_reg.w);

    if (!has_out) return 0.0f;
    float q_dot = fmaf(s_reg.x, qv_in.x, fmaf(s_reg.y, qv_in.y, fmaf(s_reg.z, qv_in.z, s_reg.w * qv_in.w)));
    return scale * warp_reduce_sum(q_dot);
}

__global__ void __launch_bounds__(256) qwen4_gdn_recurrence_k128_tree3_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* __restrict__ ssm_state_in,
    float* __restrict__ ssm_state_mid,
    float* __restrict__ ssm_state_a,
    float* __restrict__ ssm_state_b,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_v_dim,
    float* __restrict__ out,
    const float* __restrict__ z,
    uint32_t z_stride,
    uint32_t z_offset,
    const float* __restrict__ ssm_norm,
    float eps,
    unsigned int* __restrict__ gdn_done
) {
    LOOPY_PDL_ENTRY();
    __shared__ float4 smem_q4[3][32];
    __shared__ float4 smem_k4[3][32];
    __shared__ float smem_decay[3];
    __shared__ float smem_beta[3];
    __shared__ float smem_v[3][8];
    __shared__ float smem_o[3][8];

    const uint32_t hv = blockIdx.x;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t j_base = blockIdx.y * 8u;
    const uint32_t j = j_base + warp;
    if (hv >= h_v) return;
    const bool valid_row = (j < head_v_dim);
    const uint32_t hk = hv % h_k;
    const float scale = rsqrtf(128.0f);

    const size_t row_off = (static_cast<size_t>(hv) * head_v_dim + j) * 32u + lane;
    const float4* st_in4 = reinterpret_cast<const float4*>(ssm_state_in);
    float4 s_mid = valid_row ? loopy_ld_act(&st_in4[row_off]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (uint32_t idx = threadIdx.x; idx < 96u; idx += 256u) {
        const uint32_t ti = idx >> 5;
        const uint32_t l = idx & 31u;
        const size_t qk_off = (static_cast<size_t>(ti) * h_k + hk) * 128u;
        if (out != nullptr) {
            smem_q4[ti][l] = loopy_ld_act(&reinterpret_cast<const float4*>(q + qk_off)[l]);
        }
        smem_k4[ti][l] = loopy_ld_act(&reinterpret_cast<const float4*>(k + qk_off)[l]);
    }
    if (threadIdx.x < 24u) {
        const uint32_t ti = threadIdx.x >> 3;
        const uint32_t w = threadIdx.x & 7u;
        const uint32_t jg = j_base + w;
        smem_v[ti][w] = (jg < head_v_dim)
            ? loopy_ld_act(&v[(static_cast<size_t>(ti) * h_v + hv) * head_v_dim + jg])
            : 0.0f;
    }
    if (threadIdx.x < 3u) {
        const size_t gb_off = static_cast<size_t>(threadIdx.x) * h_v + hv;
        smem_decay[threadIdx.x] = expf(loopy_ld_act(&g[gb_off]));
        smem_beta[threadIdx.x] = loopy_ld_act(&beta[gb_off]);
    }
    __syncthreads();

    if (valid_row) {
        const bool has_out = (out != nullptr);
        const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float o0 = qwen4_gdn_k128_step(
            s_mid, smem_k4[0][lane], smem_decay[0], smem_beta[0], smem_v[0][warp],
            has_out, has_out ? smem_q4[0][lane] : zero4, scale
        );
        if (has_out && lane == 0u) smem_o[0][warp] = o0;
        if (ssm_state_mid != nullptr) {
            __stcs(&reinterpret_cast<float4*>(ssm_state_mid)[row_off], s_mid);
        }

        float4 s_a = s_mid;
        const float o1 = qwen4_gdn_k128_step(
            s_a, smem_k4[1][lane], smem_decay[1], smem_beta[1], smem_v[1][warp],
            has_out, has_out ? smem_q4[1][lane] : zero4, scale
        );
        if (has_out && lane == 0u) smem_o[1][warp] = o1;
        if (ssm_state_a != nullptr) {
            reinterpret_cast<float4*>(ssm_state_a)[row_off] = s_a;
        }

        float4 s_b = s_mid;
        const float o2 = qwen4_gdn_k128_step(
            s_b, smem_k4[2][lane], smem_decay[2], smem_beta[2], smem_v[2][warp],
            has_out, has_out ? smem_q4[2][lane] : zero4, scale
        );
        if (has_out && lane == 0u) smem_o[2][warp] = o2;
        if (ssm_state_b != nullptr) {
            reinterpret_cast<float4*>(ssm_state_b)[row_off] = s_b;
        }
    }
    __syncthreads();

    if (out != nullptr && threadIdx.x < 24u) {
        const uint32_t ti = threadIdx.x >> 3;
        const uint32_t w = threadIdx.x & 7u;
        const uint32_t jg = j_base + w;
        if (jg < head_v_dim) {
            out[(static_cast<size_t>(ti) * h_v + hv) * head_v_dim + jg] = smem_o[ti][w];
        }
    }

    if (out != nullptr && z != nullptr && ssm_norm != nullptr && gdn_done != nullptr && head_v_dim <= 256u) {
        __shared__ bool s_last;
        __shared__ float smem_warp_norm[8];
        __syncthreads();
        if (threadIdx.x == 0u) {
            __threadfence();
            const unsigned int prev = atomicInc(&gdn_done[hv], gridDim.y - 1u);
            s_last = (prev == gridDim.y - 1u);
        }
        __syncthreads();
        if (!s_last) return;
        __threadfence();

        for (uint32_t t = 0u; t < 3u; ++t) {
            float* o_ptr = out + (static_cast<size_t>(t) * h_v + hv) * head_v_dim;
            const float* z_ptr = z + static_cast<size_t>(t) * z_stride + z_offset + static_cast<size_t>(hv) * head_v_dim;
            const uint32_t i0 = threadIdx.x;
            const uint32_t i1 = threadIdx.x + 128u;
            const float v0 = (threadIdx.x < 128u && i0 < head_v_dim) ? __ldcg(&o_ptr[i0]) : 0.0f;
            const float v1 = (threadIdx.x < 128u && i1 < head_v_dim) ? __ldcg(&o_ptr[i1]) : 0.0f;
            float sq = fmaf(v0, v0, v1 * v1);
            sq = block_reduce_sum(sq, smem_warp_norm);
            const float inv = rsqrtf((sq / static_cast<float>(head_v_dim)) + eps);
            if (threadIdx.x < 128u) {
                if (i0 < head_v_dim) {
                    o_ptr[i0] = (v0 * inv * __ldg(&ssm_norm[i0])) * qwen4_sigmoid(loopy_ld_act(&z_ptr[i0]));
                }
                if (i1 < head_v_dim) {
                    o_ptr[i1] = (v1 * inv * __ldg(&ssm_norm[i1])) * qwen4_sigmoid(loopy_ld_act(&z_ptr[i1]));
                }
            }
            if (t + 1u < 3u) __syncthreads();
        }
    }
}

// GDN prefill recurrence v2 for head_k_dim == 128 and n_tok > 16 (prompt chunks only; MTP verify
// windows of 2..16 tokens keep the kernel above, which matches the 1-token decode bit for bit).
// 8 lanes per state row (16 floats each, float4 chunks l8, l8 + 8, l8 + 16, l8 + 24), 4 rows per
// warp, 16 rows per CTA. Dot products reduce over 8 lanes (3 shuffles instead of 5) and one smem
// read of k / q serves 4 rows. q / k / v / g / beta for the next 16-token tile load with cp.async
// while the current tile runs. Same math and the same summation order as the kernel above and
// the 1-token kernel, so all three give the same bits: lane l8 holds chunks l8 + 8m, the 32-lane
// warp_reduce_sum there adds chunk pairs 16 apart first, then 8 apart, then 4, 2 and 1, so here
// the in-lane sum is (m0 + m2) + (m1 + m3) and the shuffles go 4, 2, 1.
namespace gdn_v2 {
constexpr uint32_t T_TILE = 16u;

__device__ __forceinline__ void cp16(void* smem_dst, const void* gmem_src, bool valid) {
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(d), "l"(gmem_src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp4(void* smem_dst, const void* gmem_src, bool valid) {
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(d), "l"(gmem_src), "r"(valid ? 4 : 0));
}
__device__ __forceinline__ float dot4(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}
} // namespace gdn_v2

// ROWS state rows per CTA (ROWS / 4 warps).
template <uint32_t ROWS>
__global__ void __launch_bounds__(ROWS * 8) qwen4_gdn_recurrence_k128_prefill_v2_kernel(
    const float* __restrict__ q,          // [n_tok, h_k, 128] (nullable if out == nullptr)
    const float* __restrict__ k,          // [n_tok, h_k, 128]
    const float* __restrict__ v,          // [n_tok, h_v, head_v_dim]
    const float* __restrict__ g,          // [n_tok, h_v]
    const float* __restrict__ beta,       // [n_tok, h_v]
    float* __restrict__ ssm_state,        // [h_v, head_v_dim, 128]
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_v_dim,
    float* __restrict__ out               // [n_tok, h_v, head_v_dim] (nullable)
) {
    using namespace gdn_v2;
    constexpr uint32_t NTH = ROWS * 8u;
    constexpr uint32_t VQ = ROWS / 4u;        // float4 per token of v / out
    static_assert(NTH >= 2u * T_TILE && (T_TILE * 32u) % NTH == 0u, "bad GDN v2 config");
    __shared__ __align__(16) float4 sk[2][T_TILE][32];
    __shared__ __align__(16) float4 sq[2][T_TILE][32];
    __shared__ __align__(16) float sv[2][T_TILE][ROWS];
    __shared__ float sg[2][T_TILE];
    __shared__ float sb[2][T_TILE];
    __shared__ __align__(16) float so[T_TILE][ROWS];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t sub = lane >> 3;           // row within the warp
    const uint32_t l8 = lane & 7u;
    const uint32_t r_loc = warp * 4u + sub;   // row within the CTA
    const uint32_t hv = blockIdx.x;
    const uint32_t hk = hv % h_k;
    const uint32_t j_base = blockIdx.y * ROWS;
    const uint32_t j = j_base + r_loc;
    const float scale = rsqrtf(128.0f);
    const bool has_q = out != nullptr;

    float4* st4 = reinterpret_cast<float4*>(ssm_state) + (static_cast<size_t>(hv) * head_v_dim + j) * 32u;
    float4 s[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) s[m] = st4[l8 + 8u * m];

    auto load_tile = [&](uint32_t buf, uint32_t t_base) {
        // q / k: T_TILE tokens x 32 float4 each.
#pragma unroll
        for (uint32_t it = 0; it < (T_TILE * 32u) / NTH; ++it) {
            const uint32_t idx = tid + it * NTH;
            const uint32_t ti = idx >> 5;
            const uint32_t c = idx & 31u;
            const bool ok = t_base + ti < n_tok;
            const size_t off = (static_cast<size_t>(ok ? t_base + ti : 0u) * h_k + hk) * 128u + c * 4u;
            cp16(&sk[buf][ti][c], k + off, ok);
            if (has_q) cp16(&sq[buf][ti][c], q + off, ok);
        }
        // v: T_TILE tokens x ROWS rows = VQ float4 per token.
        for (uint32_t idx = tid; idx < T_TILE * VQ; idx += NTH) {
            const uint32_t ti = idx / VQ;
            const uint32_t c = idx % VQ;
            const bool ok = t_base + ti < n_tok;
            const size_t off = (static_cast<size_t>(ok ? t_base + ti : 0u) * h_v + hv) * head_v_dim + j_base + c * 4u;
            cp16(&sv[buf][ti][c * 4u], v + off, ok);
        }
        if (tid < 2u * T_TILE) {
            const uint32_t ti = tid % T_TILE;
            const bool ok = t_base + ti < n_tok;
            const size_t off = static_cast<size_t>(ok ? t_base + ti : 0u) * h_v + hv;
            if (tid < T_TILE) cp4(&sg[buf][ti], g + off, ok);
            else cp4(&sb[buf][ti], beta + off, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    const uint32_t n_tiles = (n_tok + T_TILE - 1u) / T_TILE;
    load_tile(0u, 0u);
    for (uint32_t tile = 0; tile < n_tiles; ++tile) {
        const uint32_t buf = tile & 1u;
        const uint32_t t_base = tile * T_TILE;
        if (tile + 1u < n_tiles) {
            load_tile(buf ^ 1u, t_base + T_TILE);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        const uint32_t tc = min(T_TILE, n_tok - t_base);
        for (uint32_t ti = 0; ti < tc; ++ti) {
            float4 kk[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) kk[m] = sk[buf][ti][l8 + 8u * m];
            const float decay = expf(sg[buf][ti]);
            const float b_val = sb[buf][ti];
            const float vj = sv[buf][ti][r_loc];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                s[m].x *= decay;
                s[m].y *= decay;
                s[m].z *= decay;
                s[m].w *= decay;
            }
            float p = (dot4(s[0], kk[0]) + dot4(s[2], kk[2])) + (dot4(s[1], kk[1]) + dot4(s[3], kk[3]));
            p += __shfl_xor_sync(0xffffffffu, p, 4);
            p += __shfl_xor_sync(0xffffffffu, p, 2);
            p += __shfl_xor_sync(0xffffffffu, p, 1);
            const float delta = (vj - p) * b_val;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                s[m].x = fmaf(kk[m].x, delta, s[m].x);
                s[m].y = fmaf(kk[m].y, delta, s[m].y);
                s[m].z = fmaf(kk[m].z, delta, s[m].z);
                s[m].w = fmaf(kk[m].w, delta, s[m].w);
            }
            if (has_q) {
                float4 qq[4];
#pragma unroll
                for (int m = 0; m < 4; ++m) qq[m] = sq[buf][ti][l8 + 8u * m];
                float o = (dot4(s[0], qq[0]) + dot4(s[2], qq[2])) + (dot4(s[1], qq[1]) + dot4(s[3], qq[3]));
                o += __shfl_xor_sync(0xffffffffu, o, 4);
                o += __shfl_xor_sync(0xffffffffu, o, 2);
                o += __shfl_xor_sync(0xffffffffu, o, 1);
                if (l8 == 0u) so[ti][r_loc] = scale * o;
            }
        }
        __syncthreads();
        if (has_q) {
            for (uint32_t idx = tid; idx < T_TILE * VQ; idx += NTH) {
                const uint32_t ti = idx / VQ;
                const uint32_t c = idx % VQ;
                if (ti < tc) {
                    float4* dst = reinterpret_cast<float4*>(out + (static_cast<size_t>(t_base + ti) * h_v + hv) * head_v_dim + j_base) + c;
                    *dst = *reinterpret_cast<const float4*>(&so[ti][c * 4u]);
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) st4[l8 + 8u * m] = s[m];
}

namespace gdn_wy {

constexpr int kWyMaxDevices = 16;
constexpr uint32_t kChunk = 32u;

struct Qwen4GdnWyScratch {
    std::mutex mu;
    float* ptr = nullptr;
    size_t cap_bytes = 0;
};

static Qwen4GdnWyScratch g_gdn_wy_scratch[kWyMaxDevices];

static inline size_t wy_align256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

static inline bool acquire_scratch(uint32_t n_chunks, uint32_t h_v, float*& w_buf, float*& u_buf,
                                   float*& q_sc, float*& k_sc, float*& qk_buf, float*& g_end) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kWyMaxDevices) return false;
    const size_t n_ch = static_cast<size_t>(n_chunks) * h_v;
    const size_t chunk_vec = wy_align256(n_ch * kChunk * 128u * sizeof(float));
    const size_t chunk_qk  = wy_align256(n_ch * kChunk * kChunk * sizeof(float));
    const size_t chunk_ge  = wy_align256(n_ch * sizeof(float));
    const size_t need = 4u * chunk_vec + chunk_qk + chunk_ge;
    Qwen4GdnWyScratch& st = g_gdn_wy_scratch[dev];
    std::lock_guard<std::mutex> lock(st.mu);
    if (need > st.cap_bytes) {
        if (st.ptr != nullptr) {
            cudaFree(st.ptr);
            st.ptr = nullptr;
            st.cap_bytes = 0;
        }
        if (cudaMalloc(&st.ptr, need) != cudaSuccess) {
            st.ptr = nullptr;
            return false;
        }
        st.cap_bytes = need;
    }
    uint8_t* base = reinterpret_cast<uint8_t*>(st.ptr);
    w_buf  = reinterpret_cast<float*>(base);
    u_buf  = reinterpret_cast<float*>(base + chunk_vec);
    q_sc   = reinterpret_cast<float*>(base + 2u * chunk_vec);
    k_sc   = reinterpret_cast<float*>(base + 3u * chunk_vec);
    qk_buf = reinterpret_cast<float*>(base + 4u * chunk_vec);
    g_end  = reinterpret_cast<float*>(base + 4u * chunk_vec + chunk_qk);
    return true;
}

} // namespace gdn_wy

// Chunked WY preparation kernel (`C = 32`, `head_k_dim == head_v_dim == 128`, pure FP32).
// Grid: `(n_chunks, h_v)`, Block: `256` threads (8 warps).
__global__ void __launch_bounds__(256) qwen4_gdn_wy_prep_kernel(
    const float* __restrict__ q,      // [n_tok, h_k, 128]
    const float* __restrict__ k,      // [n_tok, h_k, 128]
    const float* __restrict__ v,      // [n_tok, h_v, 128]
    const float* __restrict__ g,      // [n_tok, h_v]
    const float* __restrict__ beta,   // [n_tok, h_v]
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    float* __restrict__ W_out,        // [n_chunks, h_v, 32, 128]
    float* __restrict__ U_out,        // [n_chunks, h_v, 32, 128]
    float* __restrict__ Q_sc_out,     // [n_chunks, h_v, 32, 128]
    float* __restrict__ K_sc_out,     // [n_chunks, h_v, 32, 128]
    float* __restrict__ QK_out,       // [n_chunks, h_v, 32, 32]
    float* __restrict__ G_end_out     // [n_chunks, h_v]
) {
    constexpr uint32_t C = 32u;
    const uint32_t c = blockIdx.x;
    const uint32_t hv = blockIdx.y;
    const uint32_t t_base = c * C;
    if (hv >= h_v || t_base >= n_tok) return;
    const uint32_t L = min(C, n_tok - t_base);
    const uint32_t hk = hv % h_k;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float scale = rsqrtf(128.0f);

    alignas(16) __shared__ float s_k[C][132];
    alignas(16) __shared__ float s_qv[C][132];
    __shared__ float s_A[C][33];
    __shared__ float s_T[C][33];
    __shared__ float s_QK[C][33];
    __shared__ float s_G[C];
    __shared__ float s_beta[C];

    if (tid < L) {
        const size_t gb_off = static_cast<size_t>(t_base + tid) * h_v + hv;
        s_G[tid] = loopy_ld_act(&g[gb_off]);
        s_beta[tid] = loopy_ld_act(&beta[gb_off]);
    }
    const uint32_t total_vec = L * 32u;
    for (uint32_t idx = tid; idx < total_vec; idx += 256u) {
        const uint32_t ti = idx >> 5;
        const uint32_t l = idx & 31u;
        const size_t qk_off = (static_cast<size_t>(t_base + ti) * h_k + hk) * 128u;
        reinterpret_cast<float4*>(s_k[ti])[l] = loopy_ld_act(&reinterpret_cast<const float4*>(k + qk_off)[l]);
        reinterpret_cast<float4*>(s_qv[ti])[l] = loopy_ld_act(&reinterpret_cast<const float4*>(q + qk_off)[l]);
    }
    __syncthreads();

    if (tid == 0u) {
        float run = 0.0f;
        for (uint32_t i = 0u; i < L; ++i) {
            run += s_G[i];
            s_G[i] = run;
        }
        G_end_out[static_cast<size_t>(c) * h_v + hv] = run;
    }
    __syncthreads();

    const float g_end = s_G[L - 1u];

    // Pairwise lower-triangular QK^T and KK^T across all 8 warps with balanced row pairing.
    for (uint32_t step = 0u; step < 4u; ++step) {
        const uint32_t i = (step == 0u) ? warp
                         : (step == 1u) ? (15u - warp)
                         : (step == 2u) ? (16u + warp)
                         : (31u - warp);
        if (i < L) {
            const float4 ki4 = reinterpret_cast<const float4*>(s_k[i])[lane];
            const float4 qi4 = reinterpret_cast<const float4*>(s_qv[i])[lane];
            const float gi = s_G[i];
            const float bi = s_beta[i];
            for (uint32_t r = 0u; r <= i; ++r) {
                const float4 kr4 = reinterpret_cast<const float4*>(s_k[r])[lane];
                float kd = gdn_v2::dot4(ki4, kr4);
                float qd = gdn_v2::dot4(qi4, kr4);
                kd = warp_reduce_sum(kd);
                qd = warp_reduce_sum(qd);
                if (lane == 0u) {
                    const float g_exp = expf(gi - s_G[r]);
                    s_QK[i][r] = scale * g_exp * qd;
                    if (r < i) s_A[i][r] = bi * g_exp * kd;
                }
            }
        }
    }
    __syncthreads();

    const size_t chunk_head = static_cast<size_t>(c) * h_v + hv;

    // Warp 0 computes T = (I + A)^{-1} column-by-column in parallel; warps 1..7 write QK, Q_sc, K_sc.
    if (warp == 0u) {
        if (lane < L) {
            const uint32_t r = lane;
            s_T[r][r] = 1.0f;
            for (uint32_t i = r + 1u; i < L; ++i) {
                float sum = s_A[i][r];
                for (uint32_t m = r + 1u; m < i; ++m) {
                    sum = fmaf(s_A[i][m], s_T[m][r], sum);
                }
                s_T[i][r] = -sum;
            }
        }
    } else {
        const uint32_t wtid = tid - 32u;
        float4* qk4 = reinterpret_cast<float4*>(QK_out + chunk_head * (C * C));
        for (uint32_t idx = wtid; idx < 256u; idx += 224u) {
            const uint32_t row = idx >> 3;
            const uint32_t col0 = (idx & 7u) << 2;
            float4 outv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (row < L) {
                if (col0 <= row)      outv.x = s_QK[row][col0];
                if (col0 + 1u <= row) outv.y = s_QK[row][col0 + 1u];
                if (col0 + 2u <= row) outv.z = s_QK[row][col0 + 2u];
                if (col0 + 3u <= row) outv.w = s_QK[row][col0 + 3u];
            }
            qk4[idx] = outv;
        }
        float4* qsc4 = reinterpret_cast<float4*>(Q_sc_out + chunk_head * (C * 128u));
        float4* ksc4 = reinterpret_cast<float4*>(K_sc_out + chunk_head * (C * 128u));
        for (uint32_t idx = wtid; idx < total_vec; idx += 224u) {
            const uint32_t ti = idx >> 5;
            const uint32_t l = idx & 31u;
            const float sg = scale * expf(s_G[ti]);
            const float eg = expf(g_end - s_G[ti]);
            const float4 qv = reinterpret_cast<const float4*>(s_qv[ti])[l];
            const float4 kv = reinterpret_cast<const float4*>(s_k[ti])[l];
            qsc4[idx] = make_float4(qv.x * sg, qv.y * sg, qv.z * sg, qv.w * sg);
            ksc4[idx] = make_float4(kv.x * eg, kv.y * eg, kv.z * eg, kv.w * eg);
        }
    }
    __syncthreads();

    // Scale s_k in-place -> B_k = (beta * exp(G)) * k, load V * beta -> B_v into s_qv.
    for (uint32_t idx = tid; idx < total_vec; idx += 256u) {
        const uint32_t ti = idx >> 5;
        const uint32_t l = idx & 31u;
        const float b = s_beta[ti];
        const float be = b * expf(s_G[ti]);
        const float4 kv = reinterpret_cast<const float4*>(s_k[ti])[l];
        reinterpret_cast<float4*>(s_k[ti])[l] = make_float4(kv.x * be, kv.y * be, kv.z * be, kv.w * be);
        const size_t v_off = (static_cast<size_t>(t_base + ti) * h_v + hv) * 128u;
        const float4 vv = loopy_ld_act(&reinterpret_cast<const float4*>(v + v_off)[l]);
        reinterpret_cast<float4*>(s_qv[ti])[l] = make_float4(vv.x * b, vv.y * b, vv.z * b, vv.w * b);
    }
    __syncthreads();

    // Compute and write W = T @ B_k and U = T @ B_v in coalesced 16B stores.
    float4* w4 = reinterpret_cast<float4*>(W_out + chunk_head * (C * 128u));
    float4* u4 = reinterpret_cast<float4*>(U_out + chunk_head * (C * 128u));
    for (uint32_t idx = tid; idx < total_vec; idx += 256u) {
        const uint32_t ti = idx >> 5;
        const uint32_t l = idx & 31u;
        float4 wa = reinterpret_cast<const float4*>(s_k[ti])[l];
        float4 ua = reinterpret_cast<const float4*>(s_qv[ti])[l];
        for (uint32_t r = 0u; r < ti; ++r) {
            const float t_ir = s_T[ti][r];
            const float4 bkr = reinterpret_cast<const float4*>(s_k[r])[l];
            const float4 bvr = reinterpret_cast<const float4*>(s_qv[r])[l];
            wa.x = fmaf(t_ir, bkr.x, wa.x);
            wa.y = fmaf(t_ir, bkr.y, wa.y);
            wa.z = fmaf(t_ir, bkr.z, wa.z);
            wa.w = fmaf(t_ir, bkr.w, wa.w);
            ua.x = fmaf(t_ir, bvr.x, ua.x);
            ua.y = fmaf(t_ir, bvr.y, ua.y);
            ua.z = fmaf(t_ir, bvr.z, ua.z);
            ua.w = fmaf(t_ir, bvr.w, ua.w);
        }
        w4[idx] = wa;
        u4[idx] = ua;
    }
}

// Chunked WY GDN recurrence kernel (`C = 32`, `RV = 16`, `head_k_dim == head_v_dim == 128`).
// Grid: `(h_v, 8)`, Block: `128` threads (`2` CTAs per SM -> 256 active CTAs across 170 SMs).
__global__ void __launch_bounds__(128, 2) qwen4_gdn_wy_recurrence_kernel(
    const float* __restrict__ W,      // [n_chunks, h_v, 32, 128]
    const float* __restrict__ U,      // [n_chunks, h_v, 32, 128]
    const float* __restrict__ Q_sc,   // [n_chunks, h_v, 32, 128]
    const float* __restrict__ K_sc,   // [n_chunks, h_v, 32, 128]
    const float* __restrict__ QK,     // [n_chunks, h_v, 32, 32]
    const float* __restrict__ G_end,  // [n_chunks, h_v]
    float* __restrict__ ssm_state,    // [h_v, 128, 128]
    uint32_t n_tok,
    uint32_t h_v,
    float* __restrict__ out           // [n_tok, h_v, 128]
) {
    constexpr uint32_t C = 32u;
    constexpr uint32_t RV = 16u;
    const uint32_t hv = blockIdx.x;
    const uint32_t j_base = blockIdx.y * RV;
    if (hv >= h_v || j_base >= 128u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t sub = lane >> 3;
    const uint32_t l8 = lane & 7u;
    const uint32_t r_loc = warp * 4u + sub;
    const uint32_t j = j_base + r_loc;

    alignas(16) __shared__ float4 s_A[C][32];  // W, then K_sc
    alignas(16) __shared__ float4 s_B[C][32];  // Q_sc
    alignas(16) __shared__ float  s_U[C][RV];  // U -> overwritten with Delta = U - W * S^T
    alignas(16) __shared__ float  s_O[C][RV];  // O_inter = Q_sc * S^T
    alignas(16) __shared__ float  s_QK[C][36]; // 16B-aligned row stride + zero bank conflict

    float4* st4 = reinterpret_cast<float4*>(ssm_state) + (static_cast<size_t>(hv) * 128u + j) * 32u;
    float4 s[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) s[m] = loopy_ld_act(&st4[l8 + 8u * m]);

    const uint32_t n_chunks = (n_tok + C - 1u) / C;
    for (uint32_t c = 0u; c < n_chunks; ++c) {
        const uint32_t t_base = c * C;
        const uint32_t L = min(C, n_tok - t_base);
        const size_t chunk_head = static_cast<size_t>(c) * h_v + hv;
        const float* Wc = W + chunk_head * (C * 128u);
        const float* Uc = U + chunk_head * (C * 128u);
        const float* Qc = Q_sc + chunk_head * (C * 128u);
        const float* Kc = K_sc + chunk_head * (C * 128u);
        const float* QKc = QK + chunk_head * (C * C);

        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            const uint32_t ti = idx >> 5;
            const uint32_t col = idx & 31u;
            const bool ok = ti < L;
            const size_t off = static_cast<size_t>(ti) * 128u + col * 4u;
            gdn_v2::cp16(&s_A[ti][col], Wc + off, ok);
            gdn_v2::cp16(&s_B[ti][col], Qc + off, ok);
        }
        {
            const uint32_t uti = tid >> 2;
            const uint32_t uc4 = tid & 3u;
            gdn_v2::cp16(&s_U[uti][uc4 * 4u], Uc + static_cast<size_t>(uti) * 128u + j_base + uc4 * 4u, uti < L);
        }
        for (uint32_t idx = tid; idx < 256u; idx += 128u) {
            const uint32_t qti = idx >> 3;
            const uint32_t qc4 = idx & 7u;
            gdn_v2::cp16(&s_QK[qti][qc4 * 4u], QKc + static_cast<size_t>(qti) * 32u + qc4 * 4u, qti < L);
        }
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();

        // Compute Delta = U - W @ S^T and O_inter = Q_sc @ S^T, 4 tokens at a time.
        for (uint32_t i0 = 0u; i0 < L; i0 += 4u) {
            const uint32_t cnt = min(4u, L - i0);
            float wp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                if (u < cnt) {
                    float4 kk[4];
#pragma unroll
                    for (int m = 0; m < 4; ++m) kk[m] = s_A[i0 + u][l8 + 8u * m];
                    float p = (gdn_v2::dot4(s[0], kk[0]) + gdn_v2::dot4(s[2], kk[2]))
                            + (gdn_v2::dot4(s[1], kk[1]) + gdn_v2::dot4(s[3], kk[3]));
                    p += __shfl_xor_sync(0xffffffffu, p, 4);
                    p += __shfl_xor_sync(0xffffffffu, p, 2);
                    p += __shfl_xor_sync(0xffffffffu, p, 1);
                    wp[u] = p;
                }
            }
            if (l8 == 0u) {
#pragma unroll
                for (uint32_t u = 0u; u < 4u; ++u) {
                    if (u < cnt) s_U[i0 + u][r_loc] -= wp[u];
                }
            }
            float qp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                if (u < cnt) {
                    float4 qq[4];
#pragma unroll
                    for (int m = 0; m < 4; ++m) qq[m] = s_B[i0 + u][l8 + 8u * m];
                    float p = (gdn_v2::dot4(s[0], qq[0]) + gdn_v2::dot4(s[2], qq[2]))
                            + (gdn_v2::dot4(s[1], qq[1]) + gdn_v2::dot4(s[3], qq[3]));
                    p += __shfl_xor_sync(0xffffffffu, p, 4);
                    p += __shfl_xor_sync(0xffffffffu, p, 2);
                    p += __shfl_xor_sync(0xffffffffu, p, 1);
                    qp[u] = p;
                }
            }
            if (l8 == 0u) {
#pragma unroll
                for (uint32_t u = 0u; u < 4u; ++u) {
                    if (u < cnt) s_O[i0 + u][r_loc] = qp[u];
                }
            }
        }
        __syncthreads();

        // Issue async load of K_sc into s_A overlapped with intra-chunk O = O_inter + QK @ Delta.
        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            const uint32_t ti = idx >> 5;
            const uint32_t col = idx & 31u;
            const bool ok = ti < L;
            gdn_v2::cp16(&s_A[ti][col], Kc + static_cast<size_t>(ti) * 128u + col * 4u, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::);

        const uint32_t rv = tid & 15u;
        for (uint32_t i = (tid >> 4); i < L; i += 8u) {
            float sum = s_O[i][rv];
            for (uint32_t r = 0u; r <= i; ++r) {
                sum = fmaf(s_QK[i][r], s_U[r][rv], sum);
            }
            out[(static_cast<size_t>(t_base + i) * h_v + hv) * 128u + j_base + rv] = sum;
        }

        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();

        const float d_end = expf(loopy_ld_act(&G_end[chunk_head]));
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            s[m].x *= d_end;
            s[m].y *= d_end;
            s[m].z *= d_end;
            s[m].w *= d_end;
        }
#pragma unroll 4
        for (uint32_t i = 0u; i < L; ++i) {
            const float dv = s_U[i][r_loc];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const float4 kv = s_A[i][l8 + 8u * m];
                s[m].x = fmaf(dv, kv.x, s[m].x);
                s[m].y = fmaf(dv, kv.y, s[m].y);
                s[m].z = fmaf(dv, kv.z, s[m].z);
                s[m].w = fmaf(dv, kv.w, s[m].w);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int m = 0; m < 4; ++m) st4[l8 + 8u * m] = s[m];
}

// Generic GDN recurrence for synthetic/arbitrary head_k_dim <= 256 (exact same semantics).
__global__ void qwen4_gdn_recurrence_generic_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    float* __restrict__ ssm_state,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    const uint32_t* __restrict__ batch_slots,
    size_t batch_state_stride,
    float* __restrict__ out,
    float* __restrict__ ssm_state_mid,
    float* __restrict__ ssm_state_mid1 = nullptr
) {
    const uint32_t hv = blockIdx.x;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t j = blockIdx.y * 4u + warp;
    if (hv >= h_v || j >= head_v_dim) return;
    if (head_k_dim > 256u) return;

    const uint32_t hk = hv % h_k;
    const float scale = rsqrtf(static_cast<float>(head_k_dim));
    const bool is_batched = (batch_slots != nullptr);
    const uint32_t t_start = is_batched ? blockIdx.z : 0u;
    const uint32_t t_end = is_batched ? (blockIdx.z + 1u) : n_tok;
    if (t_start >= n_tok) return;

    float* st_base = is_batched
        ? (ssm_state + static_cast<size_t>(batch_slots[blockIdx.z]) * batch_state_stride)
        : ssm_state;
    float* st_row = st_base + (static_cast<size_t>(hv) * head_v_dim + j) * head_k_dim;

    float s_reg[8];
    const uint32_t n_iters = (head_k_dim + 31u) >> 5;
    for (uint32_t it = 0u; it < n_iters; ++it) {
        const uint32_t i = it * 32u + lane;
        s_reg[it] = (i < head_k_dim) ? st_row[i] : 0.0f;
    }

    for (uint32_t t = t_start; t < t_end; ++t) {
        const float* k_ptr = k + (static_cast<size_t>(t) * h_k + hk) * head_k_dim;
        const float decay = expf(loopy_ld_act(&g[static_cast<size_t>(t) * h_v + hv]));
        const float b_val = loopy_ld_act(&beta[static_cast<size_t>(t) * h_v + hv]);
        const size_t v_off = (static_cast<size_t>(t) * h_v + hv) * head_v_dim + j;
        const float vj = loopy_ld_act(&v[v_off]);

        float kv_dot = 0.0f;
        for (uint32_t it = 0u; it < n_iters; ++it) {
            const uint32_t i = it * 32u + lane;
            s_reg[it] *= decay;
            if (i < head_k_dim) {
                kv_dot = fmaf(s_reg[it], loopy_ld_act(&k_ptr[i]), kv_dot);
            }
        }
        kv_dot = warp_reduce_sum(kv_dot);

        const float delta = (vj - kv_dot) * b_val;
        float q_dot = 0.0f;
        const float* q_ptr = (out != nullptr) ? (q + (static_cast<size_t>(t) * h_k + hk) * head_k_dim) : nullptr;
        for (uint32_t it = 0u; it < n_iters; ++it) {
            const uint32_t i = it * 32u + lane;
            if (i < head_k_dim) {
                s_reg[it] = fmaf(loopy_ld_act(&k_ptr[i]), delta, s_reg[it]);
                if (q_ptr != nullptr) {
                    q_dot = fmaf(s_reg[it], loopy_ld_act(&q_ptr[i]), q_dot);
                }
            }
        }
        if (out != nullptr) {
            q_dot = warp_reduce_sum(q_dot);
            if (lane == 0u) {
                out[v_off] = scale * q_dot;
            }
        }
        if (t == 0u && !is_batched && ssm_state_mid != nullptr) {
            float* st_mid_row = ssm_state_mid + (static_cast<size_t>(hv) * head_v_dim + j) * head_k_dim;
            for (uint32_t it = 0u; it < n_iters; ++it) {
                const uint32_t i = it * 32u + lane;
                if (i < head_k_dim) {
                    st_mid_row[i] = s_reg[it];
                }
            }
        } else if (t == 1u && !is_batched && ssm_state_mid1 != nullptr) {
            float* st_mid_row = ssm_state_mid1 + (static_cast<size_t>(hv) * head_v_dim + j) * head_k_dim;
            for (uint32_t it = 0u; it < n_iters; ++it) {
                const uint32_t i = it * 32u + lane;
                if (i < head_k_dim) {
                    st_mid_row[i] = s_reg[it];
                }
            }
        }
    }

    for (uint32_t it = 0u; it < n_iters; ++it) {
        const uint32_t i = it * 32u + lane;
        if (i < head_k_dim) {
            st_row[i] = s_reg[it];
        }
    }
}

// Register-cached single-pass per-V-head RMSNorm(out, ssm_norm, eps) * sigmoid(z).
template <bool kPdl = true>
__global__ void qwen4_gdn_sigmoid_gated_rmsnorm_kernel(
    const float* __restrict__ out,      // [n_tok, h_v, head_v_dim]
    const float* __restrict__ z,        // [n_tok, z_stride] (offset z_offset)
    uint32_t z_stride,
    uint32_t z_offset,
    const float* __restrict__ ssm_norm, // [head_v_dim]
    uint32_t n_tok,
    uint32_t h_v,
    uint32_t head_v_dim,
    float eps,
    float* __restrict__ dst             // [n_tok, h_v, head_v_dim] (may alias out)
) {
    LOOPY_PDL_ENTRY_IF(kPdl);
    __shared__ float smem_warp[8];
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (h >= h_v || t >= n_tok) return;

    const size_t base = (static_cast<size_t>(t) * h_v + h) * head_v_dim;
    const float* o_ptr = out + base;
    const float* z_ptr = z + static_cast<size_t>(t) * z_stride + z_offset + static_cast<size_t>(h) * head_v_dim;
    float* d_ptr = dst + base;

    if (head_v_dim <= 256u) {
        const uint32_t i0 = threadIdx.x;
        const uint32_t i1 = threadIdx.x + blockDim.x;
        const float v0 = (i0 < head_v_dim) ? loopy_ld_act(&o_ptr[i0]) : 0.0f;
        const float v1 = (i1 < head_v_dim) ? loopy_ld_act(&o_ptr[i1]) : 0.0f;
        float sq = fmaf(v0, v0, v1 * v1);
        sq = block_reduce_sum(sq, smem_warp);
        const float inv = rsqrtf((sq / static_cast<float>(head_v_dim)) + eps);
        if (i0 < head_v_dim) {
            d_ptr[i0] = (v0 * inv * __ldg(&ssm_norm[i0])) * qwen4_sigmoid(loopy_ld_act(&z_ptr[i0]));
        }
        if (i1 < head_v_dim) {
            d_ptr[i1] = (v1 * inv * __ldg(&ssm_norm[i1])) * qwen4_sigmoid(loopy_ld_act(&z_ptr[i1]));
        }
        return;
    }

    float sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < head_v_dim; i += blockDim.x) {
        const float v = loopy_ld_act(&o_ptr[i]);
        sq = fmaf(v, v, sq);
    }
    sq = block_reduce_sum(sq, smem_warp);
    const float inv = rsqrtf((sq / static_cast<float>(head_v_dim)) + eps);

    for (uint32_t i = threadIdx.x; i < head_v_dim; i += blockDim.x) {
        const float v = loopy_ld_act(&o_ptr[i]) * inv * __ldg(&ssm_norm[i]);
        const float zg = qwen4_sigmoid(loopy_ld_act(&z_ptr[i]));
        d_ptr[i] = v * zg;
    }
}

// ---------------------------------------------------------------------------
// 4. Qwen Sparse Attention (QSA — 10 trunk layers + MTP blk.40, §4.6)
// ---------------------------------------------------------------------------

// De-interleaves q_full [n_tok, n_heads, 2*head_dim] -> q_out + gate_out,
// applies Q/K RMSNorm + partial IMRoPE (n_rot=64), writes FP16 KV cache (NO V-norm!).
__global__ void qwen4_qsa_qknorm_rope_kvwrite_kernel(
    const float* __restrict__ q_full,   // [n_tok, n_heads, 2 * head_dim] (or strided by qkv_stride)
    const float* __restrict__ k,        // [n_tok, n_kv, head_dim]
    const float* __restrict__ v,        // [n_tok, n_kv, head_dim]
    const float* __restrict__ q_norm,   // [head_dim]
    const float* __restrict__ k_norm,   // [head_dim]
    __half* __restrict__ kv_k,
    __half* __restrict__ kv_v,
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t head_dim,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    const uint32_t* __restrict__ batch_pos,
    const uint64_t* __restrict__ batch_k_offsets,
    const uint64_t* __restrict__ batch_v_offsets,
    float* __restrict__ q_out,          // [n_tok, n_heads, head_dim]
    float* __restrict__ gate_out,       // [n_tok, n_heads, head_dim]
    uint32_t qkv_stride = 0u
) {
    LOOPY_PDL_ENTRY();
    __shared__ float smem_head[512];
    __shared__ float smem_warp[8];

    const uint32_t h_all = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    if (tok >= n_tok || head_dim > 512u) return;

    const uint32_t pos = resolve_qwen4_pos(tok, imm_start_pos, state, indirect_pos, batch_pos);
    const uint32_t rope_pos = ((indirect_pos == 4 || indirect_pos == 5) && tok == 2u) ? (pos - 1u) : pos;
    const size_t q_row_stride = (qkv_stride != 0u) ? static_cast<size_t>(qkv_stride) : static_cast<size_t>(n_heads) * (2u * head_dim);
    const size_t kv_row_stride = (qkv_stride != 0u) ? static_cast<size_t>(qkv_stride) : static_cast<size_t>(n_kv) * head_dim;

    const bool kv_only = (q_full == nullptr);
    if (!kv_only && h_all < n_heads) {
        const float* qg_src = q_full + static_cast<size_t>(tok) * q_row_stride + static_cast<size_t>(h_all) * (2u * head_dim);
        float* q_dst = q_out + (static_cast<size_t>(tok) * n_heads + h_all) * head_dim;
        float* g_dst = gate_out + (static_cast<size_t>(tok) * n_heads + h_all) * head_dim;

        float sq = 0.0f;
        for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
            const float qv = loopy_ld_act(&qg_src[i]);
            smem_head[i] = qv;
            sq = fmaf(qv, qv, sq);
            g_dst[i] = loopy_ld_act(&qg_src[head_dim + i]);
        }
        if (q_norm != nullptr) {
            sq = block_reduce_sum(sq, smem_warp);
            const float inv = rsqrtf((sq / static_cast<float>(head_dim)) + eps);
            for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
                smem_head[i] = smem_head[i] * inv * __ldg(&q_norm[i]);
            }
        }
        __syncthreads();
        apply_qwen4_partial_imrope(smem_head, rope_pos, rope_dim, rope_theta, threadIdx.x, blockDim.x);
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
            q_dst[i] = smem_head[i];
        }
    } else if (k != nullptr && v != nullptr) {
        const uint32_t kvh = kv_only ? h_all : (h_all - n_heads);
        if (kvh >= n_kv) return;

        const size_t k_base = (batch_k_offsets != nullptr) ? static_cast<size_t>(loopy_ld_act(&batch_k_offsets[tok])) : 0u;
        const size_t v_base = (batch_v_offsets != nullptr) ? static_cast<size_t>(loopy_ld_act(&batch_v_offsets[tok])) : 0u;
        const size_t kv_off = (static_cast<size_t>(pos) * n_kv + kvh) * head_dim;

        // 1. Write raw V directly as FP16 (Qwen4 has NO V-norm!).
        const float* vh = v + static_cast<size_t>(tok) * kv_row_stride + static_cast<size_t>(kvh) * head_dim;
        for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
            kv_v[v_base + kv_off + i] = __float2half_rn(loopy_ld_act(&vh[i]));
        }

        // 2. K RMSNorm + partial IMRoPE -> FP16 kv_k.
        const float* kh = k + static_cast<size_t>(tok) * kv_row_stride + static_cast<size_t>(kvh) * head_dim;
        float sq = 0.0f;
        for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
            const float kv = loopy_ld_act(&kh[i]);
            smem_head[i] = kv;
            sq = fmaf(kv, kv, sq);
        }
        if (k_norm != nullptr) {
            sq = block_reduce_sum(sq, smem_warp);
            const float inv = rsqrtf((sq / static_cast<float>(head_dim)) + eps);
            for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
                smem_head[i] = smem_head[i] * inv * __ldg(&k_norm[i]);
            }
        }
        __syncthreads();
        apply_qwen4_partial_imrope(smem_head, rope_pos, rope_dim, rope_theta, threadIdx.x, blockDim.x);
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
            kv_k[k_base + kv_off + i] = __float2half_rn(smem_head[i]);
        }
    }
}

__global__ void qwen4_qsa_sigmoid_gate_kernel(
    float* __restrict__ attn_out,
    const float* __restrict__ gate,
    size_t count
) {
    LOOPY_PDL_ENTRY();
    const size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t base = idx4 * 4u;
    if (base + 3u < count) {
        float4* a4 = reinterpret_cast<float4*>(attn_out);
        const float4* g4 = reinterpret_cast<const float4*>(gate);
        float4 av = loopy_ld_act(&a4[idx4]);
        const float4 gv = loopy_ld_act(&g4[idx4]);
        av.x *= qwen4_sigmoid(gv.x);
        av.y *= qwen4_sigmoid(gv.y);
        av.z *= qwen4_sigmoid(gv.z);
        av.w *= qwen4_sigmoid(gv.w);
        a4[idx4] = av;
    } else {
        for (size_t i = base; i < count; ++i) {
            attn_out[i] = loopy_ld_act(&attn_out[i]) * qwen4_sigmoid(loopy_ld_act(&gate[i]));
        }
    }
}

// Lightning Indexer Step A: cache raw pre-norm indexer K [n_tok, indexer_head_dim].
__global__ void qwen4_qsa_indexer_write_kraw_kernel(
    const float* __restrict__ k_raw_in,    // [n_tok, indexer_head_dim]
    float* __restrict__ k_raw_cache,
    uint32_t n_tok,
    uint32_t head_dim,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    const uint32_t* __restrict__ batch_pos,
    const uint32_t* __restrict__ batch_slots,
    size_t kraw_slot_stride
) {
    LOOPY_PDL_ENTRY();
    const uint32_t tok = blockIdx.y;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= n_tok || i >= head_dim) return;

    const uint32_t pos = resolve_qwen4_pos(tok, imm_start_pos, state, indirect_pos, batch_pos);
    const size_t base = (batch_slots != nullptr) ? (static_cast<size_t>(loopy_ld_act(&batch_slots[tok])) * kraw_slot_stride) : 0u;
    k_raw_cache[base + static_cast<size_t>(pos) * head_dim + i] = loopy_ld_act(&k_raw_in[static_cast<size_t>(tok) * head_dim + i]);
}

// Lightning Indexer Step B: for any token completing a kpool block ((pos+1) % kpool == 0),
// compute mean(k_raw[4b..4b+3]) -> RMSNorm(k_norm) -> IMRoPE(pos = 4b) -> k_pool_cache[b].
__global__ void qwen4_qsa_indexer_build_kpool_kernel(
    const float* __restrict__ k_raw_cache,
    const float* __restrict__ indexer_k_norm, // [head_dim]
    float* __restrict__ k_pool_cache,
    uint32_t n_tok,
    uint32_t head_dim,
    uint32_t kpool,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    const uint32_t* __restrict__ batch_pos,
    const uint32_t* __restrict__ batch_slots,
    size_t kraw_slot_stride,
    size_t kpool_slot_stride
) {
    LOOPY_PDL_ENTRY();
    __shared__ float smem_k[256];
    __shared__ float smem_warp[8];

    const uint32_t tok = blockIdx.x;
    if (tok >= n_tok || head_dim > 256u) return;

    if ((indirect_pos == 4 || indirect_pos == 5) && tok == 2u) return;
    const uint32_t pos = resolve_qwen4_pos(tok, imm_start_pos, state, indirect_pos, batch_pos);
    if (((pos + 1u) % kpool) != 0u) return;

    const uint32_t b = pos / kpool;
    const uint32_t blk_start_pos = b * kpool;
    const size_t raw_base = (batch_slots != nullptr) ? (static_cast<size_t>(loopy_ld_act(&batch_slots[tok])) * kraw_slot_stride) : 0u;
    const size_t pool_base = (batch_slots != nullptr) ? (static_cast<size_t>(loopy_ld_act(&batch_slots[tok])) * kpool_slot_stride) : 0u;
    const float inv_kp = 1.0f / static_cast<float>(kpool);

    float sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t m = 0u; m < kpool; ++m) {
            acc += loopy_ld_act(&k_raw_cache[raw_base + static_cast<size_t>(blk_start_pos + m) * head_dim + i]);
        }
        const float mean_v = acc * inv_kp;
        smem_k[i] = mean_v;
        sq = fmaf(mean_v, mean_v, sq);
    }
    sq = block_reduce_sum(sq, smem_warp);
    const float inv = rsqrtf((sq / static_cast<float>(head_dim)) + eps);
    for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
        smem_k[i] = smem_k[i] * inv * __ldg(&indexer_k_norm[i]);
    }
    __syncthreads();
    apply_qwen4_partial_imrope(smem_k, blk_start_pos, rope_dim, rope_theta, threadIdx.x, blockDim.x);
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
        k_pool_cache[pool_base + static_cast<size_t>(b) * head_dim + i] = smem_k[i];
    }
}

// Race-free fused Lightning Indexer Step A + Step B for single-token / batched decode (grid = n_tok)
// or single-stream short verify windows (grid = 1, sequential across tok = 0..n_tok-1).
__global__ void qwen4_qsa_indexer_update_pool_fused_kernel(
    const float* __restrict__ k_raw_in,       // [n_tok, indexer_head_dim]
    const float* __restrict__ indexer_k_norm, // [indexer_head_dim]
    float* __restrict__ k_raw_cache,
    float* __restrict__ k_pool_cache,
    uint32_t n_tok,
    uint32_t head_dim,
    uint32_t kpool,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    const uint32_t* __restrict__ batch_pos,
    const uint32_t* __restrict__ batch_slots,
    size_t kraw_slot_stride,
    size_t kpool_slot_stride
) {
    LOOPY_PDL_ENTRY();
    __shared__ float smem_k[256];
    __shared__ float smem_warp[8];
    if (head_dim > 256u || kpool == 0u) return;

    const bool sequential = (gridDim.x == 1u && batch_slots == nullptr && n_tok > 1u);
    const uint32_t t_start = sequential ? 0u : blockIdx.x;
    const uint32_t t_end = sequential ? n_tok : (blockIdx.x + 1u);
    if (t_start >= n_tok) return;

    const float inv_kp = 1.0f / static_cast<float>(kpool);
    for (uint32_t tok = t_start; tok < t_end; ++tok) {
        const uint32_t pos = resolve_qwen4_pos(tok, imm_start_pos, state, indirect_pos, batch_pos);
        const size_t raw_base = (batch_slots != nullptr) ? (static_cast<size_t>(loopy_ld_act(&batch_slots[tok])) * kraw_slot_stride) : 0u;
        const size_t pool_base = (batch_slots != nullptr) ? (static_cast<size_t>(loopy_ld_act(&batch_slots[tok])) * kpool_slot_stride) : 0u;
        const bool is_tree3_b = ((indirect_pos == 4 || indirect_pos == 5) && tok == 2u);
        const bool do_pool = (((pos + 1u) % kpool) == 0u) && !is_tree3_b;
        const uint32_t b = pos / kpool;
        const uint32_t blk_start_pos = b * kpool;

        float sq = 0.0f;
        for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
            const float cur_v = loopy_ld_act(&k_raw_in[static_cast<size_t>(tok) * head_dim + i]);
            k_raw_cache[raw_base + static_cast<size_t>(pos) * head_dim + i] = cur_v;
            if (do_pool) {
                float acc = 0.0f;
                for (uint32_t m = 0u; m + 1u < kpool; ++m) {
                    acc += loopy_ld_act(&k_raw_cache[raw_base + static_cast<size_t>(blk_start_pos + m) * head_dim + i]);
                }
                acc += cur_v;
                const float mean_v = acc * inv_kp;
                smem_k[i] = mean_v;
                sq = fmaf(mean_v, mean_v, sq);
            }
        }
        if (do_pool) {
            sq = block_reduce_sum(sq, smem_warp);
            const float inv = rsqrtf((sq / static_cast<float>(head_dim)) + eps);
            for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
                smem_k[i] = smem_k[i] * inv * __ldg(&indexer_k_norm[i]);
            }
            __syncthreads();
            apply_qwen4_partial_imrope(smem_k, blk_start_pos, rope_dim, rope_theta, threadIdx.x, blockDim.x);
            __syncthreads();
            for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
                k_pool_cache[pool_base + static_cast<size_t>(b) * head_dim + i] = smem_k[i];
            }
        }
        if (sequential && tok + 1u < t_end) {
            __syncthreads();
        }
    }
}

// Fused BF16 indexer.k_proj GEMV/GEMM + k_raw_cache write + conditional mean pool + norm + IMRoPE.
// When no token completes a kpool block ((pos + 1) % kpool == 0), zero atomics or barriers run.
template <uint32_t TC, bool PF>
__global__ void __launch_bounds__(256) qwen4_qsa_indexer_kproj_update_pool_bf16_kernel(
    const uint16_t* __restrict__ w_bf16,
    uint32_t n_cols,
    const float* __restrict__ x,
    const float* __restrict__ indexer_k_norm,
    float* __restrict__ k_raw_cache,
    float* __restrict__ k_pool_cache,
    uint32_t n_tok,
    uint32_t head_dim,
    uint32_t kpool,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    unsigned int* __restrict__ done_counter
) {
    __shared__ float s_warp[8];
    __shared__ float s_red[8][TC];
    __shared__ float smem_k[256];
    __shared__ uint32_t s_base_pos;
    __shared__ bool s_last;

    const uint32_t r = blockIdx.x;
    const uint32_t cols8 = n_cols >> 3;
    const uint32_t c4 = n_cols >> 2;
    const uint4* w8 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r) * n_cols);
    uint4 pw[2];
    if constexpr (PF) {
        if (r < head_dim) {
#pragma unroll
            for (uint32_t i = 0; i < 2u; ++i) {
                const uint32_t j = threadIdx.x + i * blockDim.x;
                if (j < cols8) pw[i] = __ldg(&w8[j]);
            }
        }
    }
    LOOPY_PDL_ENTRY();
    if (r >= head_dim || head_dim > 256u || kpool == 0u) return;

    const uint32_t tc = (TC == 1u) ? 1u : min(TC, n_tok);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float k_val[TC];
    if constexpr (TC == 1u) {
        float acc = 0.0f;
        uint32_t j0 = threadIdx.x;
        if constexpr (PF) {
#pragma unroll
            for (uint32_t i = 0; i < 2u; ++i) {
                const uint32_t j = threadIdx.x + i * blockDim.x;
                if (j < cols8) {
                    acc += qwen4_dot_bf16x8_f4(pw[i], loopy_ld_act(&x4[j * 2u]), loopy_ld_act(&x4[j * 2u + 1u]));
                }
            }
            j0 = threadIdx.x + 2u * blockDim.x;
        }
        for (uint32_t j = j0; j < cols8; j += blockDim.x) {
            acc += qwen4_dot_bf16x8_f4(__ldg(&w8[j]), loopy_ld_act(&x4[j * 2u]), loopy_ld_act(&x4[j * 2u + 1u]));
        }
        k_val[0] = block_reduce_sum(acc, s_warp);
    } else {
        float acc[TC];
#pragma unroll
        for (uint32_t t = 0; t < TC; ++t) acc[t] = 0.0f;
        uint32_t j0 = threadIdx.x;
        if constexpr (PF) {
#pragma unroll
            for (uint32_t i = 0; i < 2u; ++i) {
                const uint32_t j = threadIdx.x + i * blockDim.x;
                if (j < cols8) {
#pragma unroll
                    for (uint32_t t = 0; t < TC; ++t) {
                        if (t < tc) {
                            acc[t] += qwen4_dot_bf16x8_f4(
                                pw[i],
                                loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + j * 2u]),
                                loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + j * 2u + 1u]));
                        }
                    }
                }
            }
            j0 = threadIdx.x + 2u * blockDim.x;
        }
        for (uint32_t j = j0; j < cols8; j += blockDim.x) {
            const uint4 wv = __ldg(&w8[j]);
#pragma unroll
            for (uint32_t t = 0; t < TC; ++t) {
                if (t < tc) {
                    acc[t] += qwen4_dot_bf16x8_f4(
                        wv,
                        loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + j * 2u]),
                        loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + j * 2u + 1u]));
                }
            }
        }
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t warp = threadIdx.x >> 5;
        const uint32_t n_warps = (blockDim.x + 31u) >> 5;
#pragma unroll
        for (uint32_t t = 0; t < TC; ++t) {
            const float v = warp_reduce_sum(acc[t]);
            if (lane == 0u) s_red[warp][t] = v;
        }
        __syncthreads();
        if (warp == 0u) {
            for (uint32_t t = 0; t < tc; ++t) {
                float total = (lane < n_warps) ? s_red[lane][t] : 0.0f;
                k_val[t] = warp_reduce_sum(total);
            }
        }
    }

    if (threadIdx.x == 0u) {
        const uint32_t base_pos = resolve_qwen4_pos(0u, imm_start_pos, state, indirect_pos, nullptr);
        s_base_pos = base_pos;
        bool need_pool = false;
        for (uint32_t t = 0; t < tc; ++t) {
            const uint32_t pos = base_pos + t;
            k_raw_cache[static_cast<size_t>(pos) * head_dim + r] = k_val[t];
            if (!((indirect_pos == 4 || indirect_pos == 5) && t == 2u)) {
                need_pool |= (((pos + 1u) % kpool) == 0u);
            }
        }
        if (need_pool) {
            __threadfence();
            const unsigned int prev = atomicInc(done_counter, gridDim.x - 1u);
            s_last = (prev == gridDim.x - 1u);
        } else {
            s_last = false;
        }
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    const uint32_t base_pos = s_base_pos;
    const float inv_kp = 1.0f / static_cast<float>(kpool);
    for (uint32_t tok = 0u; tok < tc; ++tok) {
        if ((indirect_pos == 4 || indirect_pos == 5) && tok == 2u) continue;
        const uint32_t pos = base_pos + tok;
        if (((pos + 1u) % kpool) != 0u) continue;
        const uint32_t b = pos / kpool;
        const uint32_t blk_start_pos = b * kpool;
        float sq = 0.0f;
        for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
            float acc = 0.0f;
            for (uint32_t m = 0u; m < kpool; ++m) {
                acc += __ldcg(&k_raw_cache[static_cast<size_t>(blk_start_pos + m) * head_dim + i]);
            }
            const float mean_v = acc * inv_kp;
            smem_k[i] = mean_v;
            sq = fmaf(mean_v, mean_v, sq);
        }
        sq = block_reduce_sum(sq, s_warp);
        const float inv = rsqrtf((sq / static_cast<float>(head_dim)) + eps);
        for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
            smem_k[i] = smem_k[i] * inv * __ldg(&indexer_k_norm[i]);
        }
        __syncthreads();
        apply_qwen4_partial_imrope(smem_k, blk_start_pos, rope_dim, rope_theta, threadIdx.x, blockDim.x);
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
            k_pool_cache[static_cast<size_t>(b) * head_dim + i] = smem_k[i];
        }
        if (tok + 1u < tc) __syncthreads();
    }
}

// Lightning Indexer Kernel 1: compute block scores `score[b] = (1/sqrt(head_dim)) * sum_h max(0, dot(q_idx_h, k_pool[b]))`.
template <bool kPdl = true>
__global__ void qwen4_qsa_indexer_score_blocks_kernel(
    const float* __restrict__ q_idx_in,       // [n_tok, indexer_n_heads, indexer_head_dim]
    const float* __restrict__ indexer_q_norm, // [indexer_head_dim]
    const float* __restrict__ k_pool_cache,
    uint32_t n_tok,
    uint32_t indexer_n_heads,
    uint32_t indexer_head_dim,
    uint32_t kpool,
    uint32_t n_top_pool,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    const uint32_t* __restrict__ batch_pos,
    const uint32_t* __restrict__ batch_slots,
    size_t kpool_slot_stride,
    uint32_t max_blocks,
    float* __restrict__ block_scores          // [n_tok, max_blocks]
) {
    LOOPY_PDL_ENTRY_IF(kPdl);
    alignas(16) __shared__ float smem_q[8][256];
    __shared__ float smem_warp[8];

    const uint32_t tok = blockIdx.y;
    if (tok >= n_tok || indexer_n_heads > 8u || indexer_head_dim > 256u) return;

    const bool is_tree3_b = ((indirect_pos == 4 || indirect_pos == 5) && tok == 2u);
    const uint32_t base_pos = resolve_qwen4_pos(0u, imm_start_pos, state, indirect_pos, batch_pos);
    const uint32_t pos = is_tree3_b ? (base_pos + 1u)
        : resolve_qwen4_pos(tok, imm_start_pos, state, indirect_pos, batch_pos);
    const uint32_t L = pos + 1u;
    const uint32_t n_complete = L / kpool;
    const uint32_t eff_complete = (n_complete < max_blocks) ? n_complete : max_blocks;
    if (n_complete <= n_top_pool || blockIdx.x * (blockDim.x >> 5) >= eff_complete) return;

    // 1. Cooperative RMSNorm + IMRoPE of all indexer_n_heads Q heads into SMEM.
    const float* q_tok = q_idx_in + static_cast<size_t>(tok) * indexer_n_heads * indexer_head_dim;
    for (uint32_t h = 0u; h < indexer_n_heads; ++h) {
        const float* qh = q_tok + static_cast<size_t>(h) * indexer_head_dim;
        float sq = 0.0f;
        for (uint32_t i = threadIdx.x; i < indexer_head_dim; i += blockDim.x) {
            const float v = loopy_ld_act(&qh[i]);
            smem_q[h][i] = v;
            sq = fmaf(v, v, sq);
        }
        sq = block_reduce_sum(sq, smem_warp);
        const float inv = rsqrtf((sq / static_cast<float>(indexer_head_dim)) + eps);
        for (uint32_t i = threadIdx.x; i < indexer_head_dim; i += blockDim.x) {
            smem_q[h][i] = smem_q[h][i] * inv * __ldg(&indexer_q_norm[i]);
        }
        __syncthreads();
        apply_qwen4_partial_imrope(smem_q[h], pos, rope_dim, rope_theta, threadIdx.x, blockDim.x);
        __syncthreads();
    }

    // 2. Score complete blocks across warps.
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t global_warp = blockIdx.x * n_warps + warp;
    const uint32_t total_warps = gridDim.x * n_warps;
    const size_t pool_base = (batch_slots != nullptr) ? (static_cast<size_t>(loopy_ld_act(&batch_slots[tok])) * kpool_slot_stride) : 0u;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(indexer_head_dim));
    float* dst_scores = block_scores + static_cast<size_t>(tok) * max_blocks;

    if (indexer_head_dim == 128u) {
        for (uint32_t b = global_warp; b < eff_complete; b += total_warps) {
            const float4* kp4 = reinterpret_cast<const float4*>(
                k_pool_cache + pool_base + static_cast<size_t>(b) * 128u
            );
            const float4 kv = loopy_ld_act(&kp4[lane]);
            float total = 0.0f;
            for (uint32_t h = 0u; h < indexer_n_heads; ++h) {
                const float4 qv = reinterpret_cast<const float4*>(smem_q[h])[lane];
                float dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
                dot = warp_reduce_sum(dot);
                total += fmaxf(0.0f, dot);
            }
            if (lane == 0u) {
                dst_scores[b] = total * inv_sqrt_d;
            }
        }
    } else {
        for (uint32_t b = global_warp; b < eff_complete; b += total_warps) {
            const float* kp = k_pool_cache + pool_base + static_cast<size_t>(b) * indexer_head_dim;
            float total = 0.0f;
            for (uint32_t h = 0u; h < indexer_n_heads; ++h) {
                float dot = 0.0f;
                for (uint32_t i = lane; i < indexer_head_dim; i += 32u) {
                    dot = fmaf(smem_q[h][i], loopy_ld_act(&kp[i]), dot);
                }
                dot = warp_reduce_sum(dot);
                total += fmaxf(0.0f, dot);
            }
            if (lane == 0u) {
                dst_scores[b] = total * inv_sqrt_d;
            }
        }
    }
}

// Lightning Indexer Kernel 2: exact, deterministic 8-bit radix top-K over non-negative block scores.
// Caches up to 4096 block keys (16K context) in SMEM -> 1 global read, 4 passes, parallel 256-bin scan!
// Lower block index wins ties; writes selected block indices in ascending order for DRAM locality.
static inline bool qwen4_idx_fast_enabled() {
    static const bool on = [] {
        const char* e = getenv("LOOPY_QWEN4_IDX_FAST");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return on;
}

template <bool IDX_FAST = false, bool kPdl = true>
__global__ void qwen4_qsa_indexer_select_topk_kernel(
    const float* __restrict__ block_scores,   // [n_tok, max_blocks]
    uint32_t n_tok,
    uint32_t kpool,
    uint32_t n_top_pool,
    uint32_t max_blocks,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    const uint32_t* __restrict__ batch_pos,
    int32_t* __restrict__ top_blocks          // [n_tok, n_top_pool]
) {
    LOOPY_PDL_ENTRY_IF(kPdl);
    constexpr uint32_t kSmemKeysCap = 4096u;
    __shared__ uint32_t smem_keys[kSmemKeysCap];
    __shared__ uint32_t smem_hist[256];
    __shared__ uint32_t smem_warp_sum[8];
    __shared__ uint32_t smem_warp_off[8];
    __shared__ uint32_t smem_prefix;
    __shared__ uint32_t smem_rem;
    __shared__ uint32_t smem_gt_total;
    __shared__ uint32_t smem_w_eq[8];
    __shared__ uint32_t smem_w_take[8];
    __shared__ uint32_t smem_off_eq[8];
    __shared__ uint32_t smem_off_take[8];
    __shared__ uint32_t smem_eq_seen;
    __shared__ uint32_t smem_out_seen;

    const uint32_t tok = blockIdx.x;
    if (tok >= n_tok) return;

    const bool is_tree3_b = ((indirect_pos == 4 || indirect_pos == 5) && tok == 2u);
    const uint32_t base_pos = resolve_qwen4_pos(0u, imm_start_pos, state, indirect_pos, batch_pos);
    const uint32_t pos = is_tree3_b ? (base_pos + 1u)
        : resolve_qwen4_pos(tok, imm_start_pos, state, indirect_pos, batch_pos);
    const uint32_t raw_complete = (pos + 1u) / kpool;
    const uint32_t n_complete = (raw_complete < max_blocks) ? raw_complete : max_blocks;
    if (n_complete <= n_top_pool) return;

    const float* scores = block_scores + static_cast<size_t>(tok) * max_blocks;
    int32_t* dst = top_blocks + static_cast<size_t>(tok) * n_top_pool;
    const bool use_smem = (n_complete <= kSmemKeysCap);

    if (use_smem) {
        for (uint32_t b = threadIdx.x; b < n_complete; b += blockDim.x) {
            const float s = loopy_ld_act(&scores[b]);
            smem_keys[b] = (s > 0.0f) ? __float_as_uint(s) : 0u;
        }
    }
    if (threadIdx.x == 0u) {
        smem_prefix = 0u;
        smem_rem = n_top_pool;
    }
    __syncthreads();

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t lane_mask = (1u << lane) - 1u;

    // 4 passes of 8-bit radix selection with parallel 256-thread suffix scan!
    for (int shift = 24; shift >= 0; shift -= 8) {
        smem_hist[threadIdx.x] = 0u;
        __syncthreads();

        // Read both before any thread of this pass can update them (the update below is
        // separated from these reads by barriers, so no warp sees a half-updated state).
        const uint32_t pref = smem_prefix;
        const uint32_t rem = smem_rem;
        const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        if (use_smem) {
            if constexpr (IDX_FAST) {
                for (uint32_t b_base = 0u; b_base < n_complete; b_base += blockDim.x) {
                    const uint32_t b = b_base + threadIdx.x;
                    const bool valid = (b < n_complete);
                    const uint32_t key = valid ? smem_keys[b] : 0u;
                    const bool match = valid && ((key & mask) == pref);
                    const uint32_t active_mask = __ballot_sync(0xFFFFFFFFu, match);
                    if (match) {
                        const uint32_t digit = (key >> shift) & 0xFFu;
                        const uint32_t peers = __match_any_sync(active_mask, digit);
                        if (lane == static_cast<uint32_t>(__ffs(static_cast<int>(peers)) - 1)) {
                            atomicAdd(&smem_hist[digit], static_cast<uint32_t>(__popc(peers)));
                        }
                    }
                }
            } else {
                for (uint32_t b = threadIdx.x; b < n_complete; b += blockDim.x) {
                    const uint32_t key = smem_keys[b];
                    if ((key & mask) == pref) {
                        atomicAdd(&smem_hist[(key >> shift) & 0xFFu], 1u);
                    }
                }
            }
        } else {
            for (uint32_t b = threadIdx.x; b < n_complete; b += blockDim.x) {
                const float s = loopy_ld_act(&scores[b]);
                const uint32_t key = (s > 0.0f) ? __float_as_uint(s) : 0u;
                if ((key & mask) == pref) {
                    atomicAdd(&smem_hist[(key >> shift) & 0xFFu], 1u);
                }
            }
        }
        __syncthreads();

        // Parallel descending suffix scan: tid=0 owns d=255, ..., tid=255 owns d=0.
        const uint32_t d = 255u - threadIdx.x;
        const uint32_t val = smem_hist[d];
        uint32_t w_inc = val;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t other = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
            if (lane >= static_cast<uint32_t>(off)) w_inc += other;
        }
        if (lane == 31u) smem_warp_sum[warp] = w_inc;
        __syncthreads();

        if (threadIdx.x == 0u) {
            uint32_t run = 0u;
            for (uint32_t w = 0u; w < 8u; ++w) {
                smem_warp_off[w] = run;
                run += smem_warp_sum[w];
            }
        }
        __syncthreads();

        const uint32_t inc = smem_warp_off[warp] + w_inc;
        const uint32_t exc = inc - val;
        if (exc < rem && inc >= rem) {
            smem_prefix = pref | (d << shift);
            smem_rem = rem - exc;
        }
        __syncthreads();
    }

    // Count strictly greater keys so we know exact eq_need = n_top_pool - gt_total.
    const uint32_t thresh = smem_prefix;
    if (threadIdx.x == 0u) {
        smem_gt_total = 0u;
        smem_eq_seen = 0u;
        smem_out_seen = 0u;
    }
    __syncthreads();

    uint32_t local_gt = 0u;
    if (use_smem) {
        for (uint32_t b = threadIdx.x; b < n_complete; b += blockDim.x) {
            if (smem_keys[b] > thresh) local_gt += 1u;
        }
    } else {
        for (uint32_t b = threadIdx.x; b < n_complete; b += blockDim.x) {
            const float s = loopy_ld_act(&scores[b]);
            const uint32_t key = (s > 0.0f) ? __float_as_uint(s) : 0u;
            if (key > thresh) local_gt += 1u;
        }
    }
    uint32_t gt_warp = local_gt;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        gt_warp += __shfl_down_sync(0xFFFFFFFFu, gt_warp, off);
    }
    if (lane == 0u) smem_warp_sum[warp] = gt_warp;
    __syncthreads();
    if (warp == 0u && lane < 8u) {
        uint32_t tot = smem_warp_sum[lane];
        tot += __shfl_down_sync(0xFFu, tot, 4);
        tot += __shfl_down_sync(0xFFu, tot, 2);
        tot += __shfl_down_sync(0xFFu, tot, 1);
        if (lane == 0u) {
            smem_gt_total = tot;
            smem_eq_seen = 0u;
            smem_out_seen = 0u;
        }
    }
    __syncthreads();

    const uint32_t eq_need = n_top_pool - smem_gt_total;

    // Deterministic ascending-order collection (lower block id wins ties).
    for (uint32_t b_base = 0u; b_base < n_complete; b_base += 256u) {
        const uint32_t b = b_base + threadIdx.x;
        bool is_gt = false;
        bool is_eq = false;
        if (b < n_complete) {
            const uint32_t key = use_smem
                ? smem_keys[b]
                : ((loopy_ld_act(&scores[b]) > 0.0f) ? __float_as_uint(loopy_ld_act(&scores[b])) : 0u);
            is_gt = (key > thresh);
            is_eq = (key == thresh);
        }

        const uint32_t m_eq = __ballot_sync(0xFFFFFFFFu, is_eq);
        if (lane == 0u) smem_w_eq[warp] = __popc(m_eq);
        __syncthreads();
        if (warp == 0u && lane < 8u) {
            const uint32_t my_eq = smem_w_eq[lane];
            uint32_t incl = my_eq;
            uint32_t s1 = __shfl_up_sync(0xFFu, incl, 1);
            if (lane >= 1u) incl += s1;
            uint32_t s2 = __shfl_up_sync(0xFFu, incl, 2);
            if (lane >= 2u) incl += s2;
            uint32_t s4 = __shfl_up_sync(0xFFu, incl, 4);
            if (lane >= 4u) incl += s4;
            smem_off_eq[lane] = incl - my_eq;
        }
        __syncthreads();

        const uint32_t cur_eq_seen = smem_eq_seen;
        const uint32_t cur_out_seen = smem_out_seen;
        const uint32_t my_eq_rank = cur_eq_seen + smem_off_eq[warp] + __popc(m_eq & lane_mask);
        const bool take = is_gt || (is_eq && my_eq_rank < eq_need);

        const uint32_t m_take = __ballot_sync(0xFFFFFFFFu, take);
        if (lane == 0u) smem_w_take[warp] = __popc(m_take);
        __syncthreads();
        if (warp == 0u && lane < 8u) {
            const uint32_t my_take = smem_w_take[lane];
            uint32_t incl = my_take;
            uint32_t s1 = __shfl_up_sync(0xFFu, incl, 1);
            if (lane >= 1u) incl += s1;
            uint32_t s2 = __shfl_up_sync(0xFFu, incl, 2);
            if (lane >= 2u) incl += s2;
            uint32_t s4 = __shfl_up_sync(0xFFu, incl, 4);
            if (lane >= 4u) incl += s4;
            smem_off_take[lane] = incl - my_take;
            if (lane == 7u) {
                smem_eq_seen = cur_eq_seen + smem_off_eq[7] + smem_w_eq[7];
                smem_out_seen = cur_out_seen + incl;
            }
        }
        __syncthreads();

        if (take) {
            const uint32_t out_idx = cur_out_seen + smem_off_take[warp] + __popc(m_take & lane_mask);
            if (out_idx < n_top_pool) {
                dst[out_idx] = static_cast<int32_t>(b);
            }
        }
    }
}

// Static BSS workspace (up to 64 splits) for GQA-grouped Split-K sparse QSA attention (100% CUDA-Graph-safe).
// Default uses 32 splits for 1-token decode and verify windows; LOOPY_QWEN4_SPARSE_SPLITS overrides up to 64 splits.
constexpr uint32_t kQsaSparseGqaMaxTok = 16u;
constexpr uint32_t kQsaSparseGqaMaxHeads = 16u;
constexpr uint32_t kQsaSparseGqaSplits = 32u;
constexpr uint32_t kQsaSparseGqaMaxSplits = 64u;
constexpr uint32_t kQsaSparseGqaCapSlots = kQsaSparseGqaMaxTok * kQsaSparseGqaMaxHeads * kQsaSparseGqaMaxSplits;

__device__ float g_qsa_sparse_o[kQsaSparseGqaCapSlots * 256u];
__device__ float g_qsa_sparse_ml[kQsaSparseGqaCapSlots * 2u];

// GQA 8:1 Split-K sparse attention (head_dim == 256, 8 Q heads share SMEM K/V tiles -> 8x less HBM/L2 traffic!).
// Grid: dim3(n_kv, n_splits, n_tok), blockDim = 256 (warp w owns Q head kv_h * 8 + w).
template <bool kPdl = true>
__global__ void qwen4_qsa_sparse_attn_gqa8_splitk_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ kv_k,
    const __half* __restrict__ kv_v,
    const int32_t* __restrict__ top_blocks,
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t kpool,
    uint32_t n_top_pool,
    uint32_t n_splits,
    float attn_scale,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    const uint32_t* __restrict__ batch_pos,
    const uint64_t* __restrict__ batch_k_offsets,
    const uint64_t* __restrict__ batch_v_offsets
) {
    LOOPY_PDL_ENTRY_IF(kPdl);
    __shared__ uint4 smem_k[8][32];
    __shared__ uint4 smem_v[8][32];

    const uint32_t kv_h = blockIdx.x;
    const uint32_t split = blockIdx.y;
    const uint32_t tok = blockIdx.z;
    if (kv_h >= n_kv || split >= n_splits || tok >= n_tok) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h = kv_h * 8u + warp;

    const bool is_tree3_b = ((indirect_pos == 4 || indirect_pos == 5) && tok == 2u);
    const uint32_t base_pos = resolve_qwen4_pos(0u, imm_start_pos, state, indirect_pos, batch_pos);
    const uint32_t pos = is_tree3_b ? (base_pos + 1u)
        : resolve_qwen4_pos(tok, imm_start_pos, state, indirect_pos, batch_pos);
    const uint32_t L = pos + 1u;
    const uint32_t n_complete = L / kpool;
    const uint32_t n_tail = L % kpool;
    const uint32_t tail_start = n_complete * kpool;
    const bool use_sparse = (n_complete > n_top_pool);
    const uint32_t n_top_toks = n_top_pool * kpool;
    const uint32_t n_sel = use_sparse ? (n_top_toks + n_tail) : L;

    const uint32_t chunk = (n_sel + n_splits - 1u) / n_splits;
    const uint32_t idx_lo = split * chunk;
    const uint32_t idx_hi = min(n_sel, idx_lo + chunk);

    const size_t ml_off = ((static_cast<size_t>(tok) * n_heads + h) * n_splits + split) * 2u;
    const size_t po_off = ((static_cast<size_t>(tok) * n_heads + h) * n_splits + split) * 256u;

    if (idx_lo >= idx_hi) {
        if (lane == 0u) {
            g_qsa_sparse_ml[ml_off] = -INFINITY;
            g_qsa_sparse_ml[ml_off + 1u] = 0.0f;
        }
        return;
    }

    const size_t k_base = (batch_k_offsets != nullptr) ? static_cast<size_t>(loopy_ld_act(&batch_k_offsets[tok])) : 0u;
    const size_t v_base = (batch_v_offsets != nullptr) ? static_cast<size_t>(loopy_ld_act(&batch_v_offsets[tok])) : 0u;
    const float4* q4 = reinterpret_cast<const float4*>(q + (static_cast<size_t>(tok) * n_heads + h) * 256u);
    const int32_t* tb_tok = top_blocks + static_cast<size_t>(tok) * n_top_pool;

    const float4 qa = loopy_ld_act(&q4[lane * 2u]);
    const float4 qb = loopy_ld_act(&q4[lane * 2u + 1u]);
    float q_reg[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (uint32_t idx_base = idx_lo; idx_base < idx_hi; idx_base += 8u) {
        const uint32_t tile_len = min(8u, idx_hi - idx_base);
        if (warp < tile_len) {
            const uint32_t idx = idx_base + warp;
            uint32_t kv_pos;
            if (!use_sparse) {
                kv_pos = (is_tree3_b && idx == base_pos + 1u) ? (base_pos + 2u) : idx;
            } else if (idx < n_top_toks) {
                const uint32_t blk_id = static_cast<uint32_t>(loopy_ld_act(&tb_tok[idx / kpool]));
                kv_pos = blk_id * kpool + (idx % kpool);
            } else {
                const uint32_t tail_pos = tail_start + (idx - n_top_toks);
                kv_pos = (is_tree3_b && tail_pos == base_pos + 1u) ? (base_pos + 2u) : tail_pos;
            }
            const size_t kv_off = (static_cast<size_t>(kv_pos) * n_kv + kv_h) * 256u;
            smem_k[warp][lane] = loopy_ld_act(&reinterpret_cast<const uint4*>(kv_k + k_base + kv_off)[lane]);
            smem_v[warp][lane] = loopy_ld_act(&reinterpret_cast<const uint4*>(kv_v + v_base + kv_off)[lane]);
        }
        __syncthreads();

        for (uint32_t ti = 0u; ti < tile_len; ++ti) {
            const uint4 ku4 = smem_k[ti][lane];
            Half2U32 kh0, kh1, kh2, kh3;
            kh0.u32 = ku4.x; kh1.u32 = ku4.y; kh2.u32 = ku4.z; kh3.u32 = ku4.w;
            const float2 kf0 = __half22float2(kh0.h2);
            const float2 kf1 = __half22float2(kh1.h2);
            const float2 kf2 = __half22float2(kh2.h2);
            const float2 kf3 = __half22float2(kh3.h2);
            float dot = fmaf(q_reg[0], kf0.x, fmaf(q_reg[1], kf0.y,
                        fmaf(q_reg[2], kf1.x, fmaf(q_reg[3], kf1.y,
                        fmaf(q_reg[4], kf2.x, fmaf(q_reg[5], kf2.y,
                        fmaf(q_reg[6], kf3.x, q_reg[7] * kf3.y)))))));
            dot = warp_reduce_sum(dot) * attn_scale;

            const float m_new = fmaxf(m_val, dot);
            const float alpha = (m_val == -INFINITY) ? 0.0f : expf(m_val - m_new);
            const float beta = expf(dot - m_new);
            l_val = l_val * alpha + beta;
            m_val = m_new;

            const uint4 vu4 = smem_v[ti][lane];
            Half2U32 vh0, vh1, vh2, vh3;
            vh0.u32 = vu4.x; vh1.u32 = vu4.y; vh2.u32 = vu4.z; vh3.u32 = vu4.w;
            const float2 vf0 = __half22float2(vh0.h2);
            const float2 vf1 = __half22float2(vh1.h2);
            const float2 vf2 = __half22float2(vh2.h2);
            const float2 vf3 = __half22float2(vh3.h2);
            o_reg[0] = fmaf(beta, vf0.x, o_reg[0] * alpha);
            o_reg[1] = fmaf(beta, vf0.y, o_reg[1] * alpha);
            o_reg[2] = fmaf(beta, vf1.x, o_reg[2] * alpha);
            o_reg[3] = fmaf(beta, vf1.y, o_reg[3] * alpha);
            o_reg[4] = fmaf(beta, vf2.x, o_reg[4] * alpha);
            o_reg[5] = fmaf(beta, vf2.y, o_reg[5] * alpha);
            o_reg[6] = fmaf(beta, vf3.x, o_reg[6] * alpha);
            o_reg[7] = fmaf(beta, vf3.y, o_reg[7] * alpha);
        }
        __syncthreads();
    }

    if (lane == 0u) {
        g_qsa_sparse_ml[ml_off] = m_val;
        g_qsa_sparse_ml[ml_off + 1u] = l_val;
    }
    float4* po4 = reinterpret_cast<float4*>(g_qsa_sparse_o + po_off);
    po4[lane * 2u]      = make_float4(o_reg[0], o_reg[1], o_reg[2], o_reg[3]);
    po4[lane * 2u + 1u] = make_float4(o_reg[4], o_reg[5], o_reg[6], o_reg[7]);
}

static inline bool qwen4_sparse_red_fast() {
    static const bool on = [] {
        const char* e = getenv("LOOPY_QWEN4_SPARSE_RED_FAST");
        return e == nullptr || e[0] == '\0' || e[0] != '0';
    }();
    return on;
}

template <bool FAST_RED = false, bool kPdl = true>
__global__ void qwen4_qsa_sparse_attn_gqa8_reduce_kernel(
    uint32_t n_heads,
    uint32_t n_splits,
    float* __restrict__ attn_out,
    const float* __restrict__ gate = nullptr
) {
    LOOPY_PDL_ENTRY_IF(kPdl);
    __shared__ float smem_scale[kQsaSparseGqaMaxSplits];
    __shared__ float smem_ls[kQsaSparseGqaMaxSplits];
    __shared__ float smem_wmax[8];
    __shared__ uint16_t smem_act[kQsaSparseGqaMaxSplits];
    __shared__ uint32_t smem_n_act;
    __shared__ float smem_inv_l;

    const uint32_t h = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    if (h >= n_heads) return;

    const size_t ml_base = (static_cast<size_t>(tok) * n_heads + h) * n_splits * 2u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (n_splits <= 32u) {
        if (warp == 0u) {
            const bool active_s = (lane < n_splits);
            const float ls = active_s ? loopy_ld_act(&g_qsa_sparse_ml[ml_base + lane * 2u + 1u]) : 0.0f;
            const float ms = (active_s && ls > 0.0f) ? loopy_ld_act(&g_qsa_sparse_ml[ml_base + lane * 2u]) : -INFINITY;
            const float m_max = warp_reduce_max(ms);
            if (active_s) {
                smem_ls[lane] = ls;
                smem_scale[lane] = (ls > 0.0f) ? expf(ms - m_max) : 0.0f;
            }
            if (lane == 0u) {
                float l_tot = 0.0f;
                for (uint32_t s = 0u; s < n_splits; ++s) {
                    const float l_s = smem_ls[s];
                    if (l_s > 0.0f) {
                        l_tot += l_s * smem_scale[s];
                    }
                }
                smem_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            }
        }
    } else if constexpr (FAST_RED) {
        const bool active_s = (threadIdx.x < n_splits);
        const float ls = active_s ? loopy_ld_act(&g_qsa_sparse_ml[ml_base + threadIdx.x * 2u + 1u]) : 0.0f;
        const float ms = (active_s && ls > 0.0f) ? loopy_ld_act(&g_qsa_sparse_ml[ml_base + threadIdx.x * 2u]) : -INFINITY;
        const float wm = warp_reduce_max(ms);
        if (lane == 0u) smem_wmax[warp] = wm;
        __syncthreads();
        if (warp == 0u) {
            const uint32_t n_warps = blockDim.x >> 5;
            const float bmx = (lane < n_warps) ? smem_wmax[lane] : -INFINITY;
            const float mm = warp_reduce_max(bmx);
            if (lane == 0u) smem_wmax[0] = mm;
        }
        __syncthreads();
        const float m_max = smem_wmax[0];
        if (active_s) {
            smem_ls[threadIdx.x] = ls;
            smem_scale[threadIdx.x] = (ls > 0.0f) ? expf(ms - m_max) : 0.0f;
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            float l_tot = 0.0f;
            uint32_t na = 0u;
            for (uint32_t s = 0u; s < n_splits; ++s) {
                const float l_s = smem_ls[s];
                if (l_s > 0.0f) {
                    l_tot += l_s * smem_scale[s];
                    smem_act[na++] = static_cast<uint16_t>(s);
                }
            }
            smem_n_act = na;
            smem_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        }
    } else if (threadIdx.x == 0u) {
        float m_max = -INFINITY;
        for (uint32_t s = 0u; s < n_splits; ++s) {
            if (loopy_ld_act(&g_qsa_sparse_ml[ml_base + s * 2u + 1u]) > 0.0f) {
                m_max = fmaxf(m_max, loopy_ld_act(&g_qsa_sparse_ml[ml_base + s * 2u]));
            }
        }
        float l_tot = 0.0f;
        for (uint32_t s = 0u; s < n_splits; ++s) {
            const float ls = loopy_ld_act(&g_qsa_sparse_ml[ml_base + s * 2u + 1u]);
            if (ls > 0.0f) {
                const float w = expf(loopy_ld_act(&g_qsa_sparse_ml[ml_base + s * 2u]) - m_max);
                smem_scale[s] = w;
                l_tot += ls * w;
            } else {
                smem_scale[s] = 0.0f;
            }
        }
        smem_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    }
    __syncthreads();

    const float inv_l = smem_inv_l;
    const size_t po_base = (static_cast<size_t>(tok) * n_heads + h) * n_splits * 256u;
    const size_t head_off = (static_cast<size_t>(tok) * n_heads + h) * 256u;
    float* dst = attn_out + head_off;

    for (uint32_t d_i = threadIdx.x; d_i < 256u; d_i += blockDim.x) {
        float acc = 0.0f;
        if constexpr (FAST_RED) {
            if (n_splits > 32u) {
                const uint32_t n_act = smem_n_act;
                for (uint32_t k = 0u; k < n_act; ++k) {
                    const uint32_t s = smem_act[k];
                    acc = fmaf(smem_scale[s], loopy_ld_act(&g_qsa_sparse_o[po_base + static_cast<size_t>(s) * 256u + d_i]), acc);
                }
            } else {
                for (uint32_t s = 0u; s < n_splits; ++s) {
                    const float sc = smem_scale[s];
                    if (sc > 0.0f) {
                        acc = fmaf(sc, loopy_ld_act(&g_qsa_sparse_o[po_base + static_cast<size_t>(s) * 256u + d_i]), acc);
                    }
                }
            }
        } else {
            for (uint32_t s = 0u; s < n_splits; ++s) {
                const float sc = smem_scale[s];
                if (sc > 0.0f) {
                    acc = fmaf(sc, loopy_ld_act(&g_qsa_sparse_o[po_base + static_cast<size_t>(s) * 256u + d_i]), acc);
                }
            }
        }
        float val = acc * inv_l;
        if (gate != nullptr) {
            val *= qwen4_sigmoid(loopy_ld_act(&gate[head_off + d_i]));
        }
        dst[d_i] = val;
    }
}

// GQA 8:1 Split-K dense attention (head_dim == 256, 8 Q heads share SMEM K/V tiles -> 8x less HBM/L2 traffic).
// Supports optional width-2 depth-1 tree3_mode where tok=2 attends to {0..=base_pos, base_pos+2}.
template <bool kPdl = true>
__global__ void qwen4_qsa_dense_attn_gqa8_splitk_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ kv_k,
    const __half* __restrict__ kv_v,
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t n_splits,
    float attn_scale,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    int tree3_mode,
    const uint32_t* __restrict__ batch_pos,
    const uint64_t* __restrict__ batch_k_offsets,
    const uint64_t* __restrict__ batch_v_offsets
) {
    LOOPY_PDL_ENTRY_IF(kPdl);
    __shared__ uint4 smem_k[8][32];
    __shared__ uint4 smem_v[8][32];

    const uint32_t kv_h = blockIdx.x;
    const uint32_t split = blockIdx.y;
    const uint32_t tok = blockIdx.z;
    if (kv_h >= n_kv || split >= n_splits || tok >= n_tok) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h = kv_h * 8u + warp;

    const bool is_tree_b = (tree3_mode != 0 && tok == 2u);
    const uint32_t base_pos = resolve_qwen4_pos(0u, imm_start_pos, state, indirect_pos, batch_pos);
    const uint32_t pos = resolve_qwen4_pos(tok, imm_start_pos, state, indirect_pos, batch_pos);
    const uint32_t n_sel = is_tree_b ? (base_pos + 2u) : (pos + 1u);

    const uint32_t chunk = (n_sel + n_splits - 1u) / n_splits;
    const uint32_t idx_lo = split * chunk;
    const uint32_t idx_hi = min(n_sel, idx_lo + chunk);

    const size_t ml_off = ((static_cast<size_t>(tok) * n_heads + h) * n_splits + split) * 2u;
    const size_t po_off = ((static_cast<size_t>(tok) * n_heads + h) * n_splits + split) * 256u;

    if (idx_lo >= idx_hi) {
        if (lane == 0u) {
            g_qsa_sparse_ml[ml_off] = -INFINITY;
            g_qsa_sparse_ml[ml_off + 1u] = 0.0f;
        }
        return;
    }

    const size_t k_base = (batch_k_offsets != nullptr) ? static_cast<size_t>(loopy_ld_act(&batch_k_offsets[tok])) : 0u;
    const size_t v_base = (batch_v_offsets != nullptr) ? static_cast<size_t>(loopy_ld_act(&batch_v_offsets[tok])) : 0u;
    const float4* q4 = reinterpret_cast<const float4*>(q + (static_cast<size_t>(tok) * n_heads + h) * 256u);

    const float4 qa = loopy_ld_act(&q4[lane * 2u]);
    const float4 qb = loopy_ld_act(&q4[lane * 2u + 1u]);
    float q_reg[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (uint32_t idx_base = idx_lo; idx_base < idx_hi; idx_base += 8u) {
        const uint32_t tile_len = min(8u, idx_hi - idx_base);
        if (warp < tile_len) {
            const uint32_t idx = idx_base + warp;
            const uint32_t kv_pos = (is_tree_b && idx == base_pos + 1u) ? (base_pos + 2u) : idx;
            const size_t kv_off = (static_cast<size_t>(kv_pos) * n_kv + kv_h) * 256u;
            smem_k[warp][lane] = loopy_ld_act(&reinterpret_cast<const uint4*>(kv_k + k_base + kv_off)[lane]);
            smem_v[warp][lane] = loopy_ld_act(&reinterpret_cast<const uint4*>(kv_v + v_base + kv_off)[lane]);
        }
        __syncthreads();

        for (uint32_t ti = 0u; ti < tile_len; ++ti) {
            const uint4 ku4 = smem_k[ti][lane];
            Half2U32 kh0, kh1, kh2, kh3;
            kh0.u32 = ku4.x; kh1.u32 = ku4.y; kh2.u32 = ku4.z; kh3.u32 = ku4.w;
            const float2 kf0 = __half22float2(kh0.h2);
            const float2 kf1 = __half22float2(kh1.h2);
            const float2 kf2 = __half22float2(kh2.h2);
            const float2 kf3 = __half22float2(kh3.h2);
            float dot = fmaf(q_reg[0], kf0.x, fmaf(q_reg[1], kf0.y,
                        fmaf(q_reg[2], kf1.x, fmaf(q_reg[3], kf1.y,
                        fmaf(q_reg[4], kf2.x, fmaf(q_reg[5], kf2.y,
                        fmaf(q_reg[6], kf3.x, q_reg[7] * kf3.y)))))));
            dot = warp_reduce_sum(dot) * attn_scale;

            const float m_new = fmaxf(m_val, dot);
            const float alpha = (m_val == -INFINITY) ? 0.0f : expf(m_val - m_new);
            const float beta = expf(dot - m_new);
            l_val = l_val * alpha + beta;
            m_val = m_new;

            const uint4 vu4 = smem_v[ti][lane];
            Half2U32 vh0, vh1, vh2, vh3;
            vh0.u32 = vu4.x; vh1.u32 = vu4.y; vh2.u32 = vu4.z; vh3.u32 = vu4.w;
            const float2 vf0 = __half22float2(vh0.h2);
            const float2 vf1 = __half22float2(vh1.h2);
            const float2 vf2 = __half22float2(vh2.h2);
            const float2 vf3 = __half22float2(vh3.h2);
            o_reg[0] = fmaf(beta, vf0.x, o_reg[0] * alpha);
            o_reg[1] = fmaf(beta, vf0.y, o_reg[1] * alpha);
            o_reg[2] = fmaf(beta, vf1.x, o_reg[2] * alpha);
            o_reg[3] = fmaf(beta, vf1.y, o_reg[3] * alpha);
            o_reg[4] = fmaf(beta, vf2.x, o_reg[4] * alpha);
            o_reg[5] = fmaf(beta, vf2.y, o_reg[5] * alpha);
            o_reg[6] = fmaf(beta, vf3.x, o_reg[6] * alpha);
            o_reg[7] = fmaf(beta, vf3.y, o_reg[7] * alpha);
        }
        __syncthreads();
    }

    if (lane == 0u) {
        g_qsa_sparse_ml[ml_off] = m_val;
        g_qsa_sparse_ml[ml_off + 1u] = l_val;
    }
    float4* po4 = reinterpret_cast<float4*>(g_qsa_sparse_o + po_off);
    po4[lane * 2u]      = make_float4(o_reg[0], o_reg[1], o_reg[2], o_reg[3]);
    po4[lane * 2u + 1u] = make_float4(o_reg[4], o_reg[5], o_reg[6], o_reg[7]);
}

// GQA 8:1 single-pass sparse attention for long prefill (n_tok > 8, head_dim == 256):
// 8 Q heads share SMEM K/V tiles -> 8x less K/V bandwidth across all 3029 tokens!
__global__ void qwen4_qsa_sparse_attn_gqa8_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ kv_k,
    const __half* __restrict__ kv_v,
    const int32_t* __restrict__ top_blocks,
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t kpool,
    uint32_t n_top_pool,
    float attn_scale,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    const uint32_t* __restrict__ batch_pos,
    const uint64_t* __restrict__ batch_k_offsets,
    const uint64_t* __restrict__ batch_v_offsets,
    float* __restrict__ attn_out,
    const float* __restrict__ gate = nullptr
) {
    LOOPY_PDL_ENTRY();
    __shared__ uint4 smem_k[8][32];
    __shared__ uint4 smem_v[8][32];

    const uint32_t kv_h = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    if (kv_h >= n_kv || tok >= n_tok) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h = kv_h * 8u + warp;

    const bool is_tree3_b = ((indirect_pos == 4 || indirect_pos == 5) && tok == 2u);
    const uint32_t base_pos = resolve_qwen4_pos(0u, imm_start_pos, state, indirect_pos, batch_pos);
    const uint32_t pos = is_tree3_b ? (base_pos + 1u)
        : resolve_qwen4_pos(tok, imm_start_pos, state, indirect_pos, batch_pos);
    const uint32_t L = pos + 1u;
    const uint32_t n_complete = L / kpool;
    const uint32_t n_tail = L % kpool;
    const uint32_t tail_start = n_complete * kpool;
    const bool use_sparse = (n_complete > n_top_pool);
    const uint32_t n_top_toks = n_top_pool * kpool;
    const uint32_t n_sel = use_sparse ? (n_top_toks + n_tail) : L;

    const size_t k_base = (batch_k_offsets != nullptr) ? static_cast<size_t>(loopy_ld_act(&batch_k_offsets[tok])) : 0u;
    const size_t v_base = (batch_v_offsets != nullptr) ? static_cast<size_t>(loopy_ld_act(&batch_v_offsets[tok])) : 0u;
    const size_t head_off = (static_cast<size_t>(tok) * n_heads + h) * 256u;
    const float4* q4 = reinterpret_cast<const float4*>(q + head_off);
    const int32_t* tb_tok = top_blocks + static_cast<size_t>(tok) * n_top_pool;

    const float4 qa = loopy_ld_act(&q4[lane * 2u]);
    const float4 qb = loopy_ld_act(&q4[lane * 2u + 1u]);
    float q_reg[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (uint32_t idx_base = 0u; idx_base < n_sel; idx_base += 8u) {
        const uint32_t tile_len = min(8u, n_sel - idx_base);
        if (warp < tile_len) {
            const uint32_t idx = idx_base + warp;
            uint32_t kv_pos;
            if (!use_sparse) {
                kv_pos = (is_tree3_b && idx == base_pos + 1u) ? (base_pos + 2u) : idx;
            } else if (idx < n_top_toks) {
                const uint32_t blk_id = static_cast<uint32_t>(loopy_ld_act(&tb_tok[idx / kpool]));
                kv_pos = blk_id * kpool + (idx % kpool);
            } else {
                const uint32_t tail_pos = tail_start + (idx - n_top_toks);
                kv_pos = (is_tree3_b && tail_pos == base_pos + 1u) ? (base_pos + 2u) : tail_pos;
            }
            const size_t kv_off = (static_cast<size_t>(kv_pos) * n_kv + kv_h) * 256u;
            smem_k[warp][lane] = loopy_ld_act(&reinterpret_cast<const uint4*>(kv_k + k_base + kv_off)[lane]);
            smem_v[warp][lane] = loopy_ld_act(&reinterpret_cast<const uint4*>(kv_v + v_base + kv_off)[lane]);
        }
        __syncthreads();

        for (uint32_t ti = 0u; ti < tile_len; ++ti) {
            const uint4 ku4 = smem_k[ti][lane];
            Half2U32 kh0, kh1, kh2, kh3;
            kh0.u32 = ku4.x; kh1.u32 = ku4.y; kh2.u32 = ku4.z; kh3.u32 = ku4.w;
            const float2 kf0 = __half22float2(kh0.h2);
            const float2 kf1 = __half22float2(kh1.h2);
            const float2 kf2 = __half22float2(kh2.h2);
            const float2 kf3 = __half22float2(kh3.h2);
            float dot = fmaf(q_reg[0], kf0.x, fmaf(q_reg[1], kf0.y,
                        fmaf(q_reg[2], kf1.x, fmaf(q_reg[3], kf1.y,
                        fmaf(q_reg[4], kf2.x, fmaf(q_reg[5], kf2.y,
                        fmaf(q_reg[6], kf3.x, q_reg[7] * kf3.y)))))));
            dot = warp_reduce_sum(dot) * attn_scale;

            const float m_new = fmaxf(m_val, dot);
            const float alpha = (m_val == -INFINITY) ? 0.0f : expf(m_val - m_new);
            const float beta = expf(dot - m_new);
            l_val = l_val * alpha + beta;
            m_val = m_new;

            const uint4 vu4 = smem_v[ti][lane];
            Half2U32 vh0, vh1, vh2, vh3;
            vh0.u32 = vu4.x; vh1.u32 = vu4.y; vh2.u32 = vu4.z; vh3.u32 = vu4.w;
            const float2 vf0 = __half22float2(vh0.h2);
            const float2 vf1 = __half22float2(vh1.h2);
            const float2 vf2 = __half22float2(vh2.h2);
            const float2 vf3 = __half22float2(vh3.h2);
            o_reg[0] = fmaf(beta, vf0.x, o_reg[0] * alpha);
            o_reg[1] = fmaf(beta, vf0.y, o_reg[1] * alpha);
            o_reg[2] = fmaf(beta, vf1.x, o_reg[2] * alpha);
            o_reg[3] = fmaf(beta, vf1.y, o_reg[3] * alpha);
            o_reg[4] = fmaf(beta, vf2.x, o_reg[4] * alpha);
            o_reg[5] = fmaf(beta, vf2.y, o_reg[5] * alpha);
            o_reg[6] = fmaf(beta, vf3.x, o_reg[6] * alpha);
            o_reg[7] = fmaf(beta, vf3.y, o_reg[7] * alpha);
        }
        __syncthreads();
    }

    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    float4* dst4 = reinterpret_cast<float4*>(attn_out + head_off);
    float g0 = 1.0f, g1 = 1.0f, g2 = 1.0f, g3 = 1.0f;
    float g4 = 1.0f, g5 = 1.0f, g6 = 1.0f, g7 = 1.0f;
    if (gate != nullptr) {
        const float4* gate4 = reinterpret_cast<const float4*>(gate + head_off);
        const float4 ga = loopy_ld_act(&gate4[lane * 2u]);
        const float4 gb = loopy_ld_act(&gate4[lane * 2u + 1u]);
        g0 = qwen4_sigmoid(ga.x); g1 = qwen4_sigmoid(ga.y); g2 = qwen4_sigmoid(ga.z); g3 = qwen4_sigmoid(ga.w);
        g4 = qwen4_sigmoid(gb.x); g5 = qwen4_sigmoid(gb.y); g6 = qwen4_sigmoid(gb.z); g7 = qwen4_sigmoid(gb.w);
    }
    dst4[lane * 2u]      = make_float4(o_reg[0] * inv_l * g0, o_reg[1] * inv_l * g1, o_reg[2] * inv_l * g2, o_reg[3] * inv_l * g3);
    dst4[lane * 2u + 1u] = make_float4(o_reg[4] * inv_l * g4, o_reg[5] * inv_l * g5, o_reg[6] * inv_l * g6, o_reg[7] * inv_l * g7);
}

// Generic fallback sparse GQA FlashAttention (synthetic / non-GQA-8:1 / non-256 head_dim).
__global__ void qwen4_qsa_sparse_attn_kernel(
    const float* __restrict__ q,          // [n_tok, n_heads, head_dim]
    const __half* __restrict__ kv_k,
    const __half* __restrict__ kv_v,
    const int32_t* __restrict__ top_blocks, // [n_tok, n_top_pool]
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t head_dim,
    uint32_t kpool,
    uint32_t n_top_pool,
    float attn_scale,
    uint32_t imm_start_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    const uint32_t* __restrict__ batch_pos,
    const uint64_t* __restrict__ batch_k_offsets,
    const uint64_t* __restrict__ batch_v_offsets,
    float* __restrict__ attn_out,         // [n_tok, n_heads, head_dim]
    const float* __restrict__ gate = nullptr
) {
    LOOPY_PDL_ENTRY();
    // 8 warps/CTA = 256 threads; supports head_dim <= 256 (8 floats/lane -> 8*32=256).
    __shared__ float smem_m[8];
    __shared__ float smem_l[8];
    __shared__ float smem_o[8][256];

    const uint32_t h = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    if (h >= n_heads || tok >= n_tok || head_dim > 256u) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t kv_h = h / (n_heads / n_kv);
    const bool is_tree3_b = ((indirect_pos == 4 || indirect_pos == 5) && tok == 2u);
    const uint32_t base_pos = resolve_qwen4_pos(0u, imm_start_pos, state, indirect_pos, batch_pos);
    const uint32_t pos = is_tree3_b ? (base_pos + 1u)
        : resolve_qwen4_pos(tok, imm_start_pos, state, indirect_pos, batch_pos);
    const uint32_t L = pos + 1u;
    const uint32_t n_complete = L / kpool;
    const uint32_t n_tail = L % kpool;
    const uint32_t tail_start = n_complete * kpool;
    const bool use_sparse = (n_complete > n_top_pool);
    const uint32_t n_top_toks = n_top_pool * kpool;
    const uint32_t n_sel = use_sparse ? (n_top_toks + n_tail) : L;

    const size_t k_base = (batch_k_offsets != nullptr) ? static_cast<size_t>(loopy_ld_act(&batch_k_offsets[tok])) : 0u;
    const size_t v_base = (batch_v_offsets != nullptr) ? static_cast<size_t>(loopy_ld_act(&batch_v_offsets[tok])) : 0u;
    const size_t head_off = (static_cast<size_t>(tok) * n_heads + h) * head_dim;
    const float* qh = q + head_off;
    const int32_t* tb_tok = top_blocks + static_cast<size_t>(tok) * n_top_pool;

    // Load Q into registers (for head_dim==256: 8 contiguous elems/lane matching uint4 K/V loads!).
    float q_reg[8];
    float o_reg[8];
    const bool vec8 = (head_dim == 256u);
    const uint32_t n_it = (head_dim + 31u) >> 5;
    if (vec8) {
        const float4* q4 = reinterpret_cast<const float4*>(qh);
        const float4 qa = loopy_ld_act(&q4[lane * 2u]);
        const float4 qb = loopy_ld_act(&q4[lane * 2u + 1u]);
        q_reg[0] = qa.x; q_reg[1] = qa.y; q_reg[2] = qa.z; q_reg[3] = qa.w;
        q_reg[4] = qb.x; q_reg[5] = qb.y; q_reg[6] = qb.z; q_reg[7] = qb.w;
        for (uint32_t it = 0u; it < 8u; ++it) o_reg[it] = 0.0f;
    } else {
        for (uint32_t it = 0u; it < n_it; ++it) {
            const uint32_t d_i = it * 32u + lane;
            q_reg[it] = (d_i < head_dim) ? loopy_ld_act(&qh[d_i]) : 0.0f;
            o_reg[it] = 0.0f;
        }
    }

    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (uint32_t idx = warp; idx < n_sel; idx += 8u) {
        uint32_t kv_pos;
        if (!use_sparse) {
            kv_pos = (is_tree3_b && idx == base_pos + 1u) ? (base_pos + 2u) : idx;
        } else if (idx < n_top_toks) {
            const uint32_t blk_id = static_cast<uint32_t>(loopy_ld_act(&tb_tok[idx / kpool]));
            kv_pos = blk_id * kpool + (idx % kpool);
        } else {
            const uint32_t tail_pos = tail_start + (idx - n_top_toks);
            kv_pos = (is_tree3_b && tail_pos == base_pos + 1u) ? (base_pos + 2u) : tail_pos;
        }

        const size_t kv_off = (static_cast<size_t>(kv_pos) * n_kv + kv_h) * head_dim;
        const __half* kp = kv_k + k_base + kv_off;
        const __half* vp = kv_v + v_base + kv_off;

        if (vec8) {
            const uint4 ku4 = loopy_ld_act(&reinterpret_cast<const uint4*>(kp)[lane]);
            Half2U32 kh0, kh1, kh2, kh3;
            kh0.u32 = ku4.x; kh1.u32 = ku4.y; kh2.u32 = ku4.z; kh3.u32 = ku4.w;
            const float2 kf0 = __half22float2(kh0.h2);
            const float2 kf1 = __half22float2(kh1.h2);
            const float2 kf2 = __half22float2(kh2.h2);
            const float2 kf3 = __half22float2(kh3.h2);
            float dot = fmaf(q_reg[0], kf0.x, fmaf(q_reg[1], kf0.y,
                        fmaf(q_reg[2], kf1.x, fmaf(q_reg[3], kf1.y,
                        fmaf(q_reg[4], kf2.x, fmaf(q_reg[5], kf2.y,
                        fmaf(q_reg[6], kf3.x, q_reg[7] * kf3.y)))))));
            dot = warp_reduce_sum(dot) * attn_scale;

            const float m_new = fmaxf(m_val, dot);
            const float alpha = (m_val == -INFINITY) ? 0.0f : expf(m_val - m_new);
            const float beta = expf(dot - m_new);
            l_val = l_val * alpha + beta;
            m_val = m_new;

            const uint4 vu4 = loopy_ld_act(&reinterpret_cast<const uint4*>(vp)[lane]);
            Half2U32 vh0, vh1, vh2, vh3;
            vh0.u32 = vu4.x; vh1.u32 = vu4.y; vh2.u32 = vu4.z; vh3.u32 = vu4.w;
            const float2 vf0 = __half22float2(vh0.h2);
            const float2 vf1 = __half22float2(vh1.h2);
            const float2 vf2 = __half22float2(vh2.h2);
            const float2 vf3 = __half22float2(vh3.h2);
            o_reg[0] = fmaf(beta, vf0.x, o_reg[0] * alpha);
            o_reg[1] = fmaf(beta, vf0.y, o_reg[1] * alpha);
            o_reg[2] = fmaf(beta, vf1.x, o_reg[2] * alpha);
            o_reg[3] = fmaf(beta, vf1.y, o_reg[3] * alpha);
            o_reg[4] = fmaf(beta, vf2.x, o_reg[4] * alpha);
            o_reg[5] = fmaf(beta, vf2.y, o_reg[5] * alpha);
            o_reg[6] = fmaf(beta, vf3.x, o_reg[6] * alpha);
            o_reg[7] = fmaf(beta, vf3.y, o_reg[7] * alpha);
        } else {
            float dot = 0.0f;
            for (uint32_t it = 0u; it < n_it; ++it) {
                const uint32_t d_i = it * 32u + lane;
                if (d_i < head_dim) {
                    dot = fmaf(q_reg[it], __half2float(loopy_ld_act(&kp[d_i])), dot);
                }
            }
            dot = warp_reduce_sum(dot) * attn_scale;

            const float m_new = fmaxf(m_val, dot);
            const float alpha = (m_val == -INFINITY) ? 0.0f : expf(m_val - m_new);
            const float beta = expf(dot - m_new);
            l_val = l_val * alpha + beta;
            m_val = m_new;

            for (uint32_t it = 0u; it < n_it; ++it) {
                const uint32_t d_i = it * 32u + lane;
                if (d_i < head_dim) {
                    o_reg[it] = fmaf(beta, __half2float(loopy_ld_act(&vp[d_i])), o_reg[it] * alpha);
                }
            }
        }
    }

    if (lane == 0u) {
        smem_m[warp] = m_val;
        smem_l[warp] = l_val;
    }
    if (vec8) {
        const uint32_t base_d = lane * 8u;
        for (uint32_t k = 0u; k < 8u; ++k) {
            smem_o[warp][base_d + k] = o_reg[k];
        }
    } else {
        for (uint32_t it = 0u; it < n_it; ++it) {
            const uint32_t d_i = it * 32u + lane;
            if (d_i < head_dim) {
                smem_o[warp][d_i] = o_reg[it];
            }
        }
    }
    __syncthreads();

    // Exact cross-warp combine into attn_out.
    float* dst = attn_out + head_off;
    for (uint32_t d_i = threadIdx.x; d_i < head_dim; d_i += blockDim.x) {
        float g_m = -INFINITY;
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (smem_l[w] > 0.0f) g_m = fmaxf(g_m, smem_m[w]);
        }
        float g_l = 0.0f;
        float g_o = 0.0f;
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (smem_l[w] > 0.0f) {
                const float scale = expf(smem_m[w] - g_m);
                g_l += smem_l[w] * scale;
                g_o = fmaf(smem_o[w][d_i], scale, g_o);
            }
        }
        float val = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
        if (gate != nullptr) {
            val *= qwen4_sigmoid(loopy_ld_act(&gate[head_off + d_i]));
        }
        dst[d_i] = val;
    }
}

// ---------------------------------------------------------------------------
// 5. Qwen4 MoE Router & Built-in MTP Prep (§4.7, §4.9)
// ---------------------------------------------------------------------------

// Exact F32 softmax -> top-K (lower-id tie-break) -> renorm by max(sum, 2^-14).
__global__ void qwen4_router_softmax_topk_kernel(
    const float* __restrict__ logits,     // [n_tok, n_experts]
    uint32_t n_tok,
    uint32_t n_experts,
    uint32_t top_k,
    int32_t* __restrict__ topk_experts,   // [n_tok, top_k]
    float* __restrict__ topk_weights      // [n_tok, top_k]
) {
    LOOPY_PDL_ENTRY();
    __shared__ float smem_p[1024];
    __shared__ float smem_warp[8];
    __shared__ float smem_best_v[8];
    __shared__ uint32_t smem_best_i[8];
    __shared__ float smem_sel_w[32];

    const uint32_t t = blockIdx.x;
    if (t >= n_tok || n_experts > 1024u || top_k > 32u) return;

    const float* row = logits + static_cast<size_t>(t) * n_experts;

    // 1. Softmax over n_experts.
    float max_v = -INFINITY;
    for (uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
        max_v = fmaxf(max_v, loopy_ld_act(&row[e]));
    }
    max_v = block_reduce_max(max_v, smem_warp);

    float sum_e = 0.0f;
    for (uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
        const float ev = expf(loopy_ld_act(&row[e]) - max_v);
        smem_p[e] = ev;
        sum_e += ev;
    }
    sum_e = block_reduce_sum(sum_e, smem_warp);
    const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    for (uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
        smem_p[e] *= inv_sum;
    }
    __syncthreads();

    // 2. Top-K selection with exact lower-id tie-break.
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    int32_t* dst_e = topk_experts + static_cast<size_t>(t) * top_k;
    float* dst_w = topk_weights + static_cast<size_t>(t) * top_k;

    for (uint32_t k = 0u; k < top_k; ++k) {
        float bv = -INFINITY;
        uint32_t bi = 0xFFFFFFFFu;
        for (uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
            const float v = smem_p[e];
            if (v > bv || (v == bv && e < bi)) {
                bv = v;
                bi = e;
            }
        }
        warp_argmax(bv, bi);
        if (lane == 0u) {
            smem_best_v[warp] = bv;
            smem_best_i[warp] = bi;
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            float gv = -INFINITY;
            uint32_t gi = 0xFFFFFFFFu;
            for (uint32_t w = 0u; w < 8u; ++w) {
                const float v = smem_best_v[w];
                const uint32_t idx = smem_best_i[w];
                if (v > gv || (v == gv && idx < gi)) {
                    gv = v;
                    gi = idx;
                }
            }
            dst_e[k] = static_cast<int32_t>(gi);
            smem_sel_w[k] = gv;
            smem_p[gi] = -INFINITY;
        }
        __syncthreads();
    }

    // 3. Renormalize by max(sum, 2^-14).
    if (threadIdx.x == 0u) {
        float w_sum = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) w_sum += smem_sel_w[k];
        const float denom = fmaxf(w_sum, LOOPY_MOE_RENORM_EPS);
        const float inv_d = 1.0f / denom;
        for (uint32_t k = 0u; k < top_k; ++k) {
            dst_w[k] = smem_sel_w[k] * inv_d;
        }
    }
}

// Built-in MTP prep (§4.9): RMSNorm(embd, enorm) + GroupedRMSNorm(h_nextn, hnorm) -> [e_norm ; h_norm_s].
__global__ void qwen4_mtp_eh_concat_kernel(
    const float* __restrict__ embd,      // [n_tok, d]
    const float* __restrict__ h_nextn,   // [n_tok, hc, d]
    const float* __restrict__ enorm_w,   // [d]
    const float* __restrict__ hnorm_w,   // [hc, d]
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    float eps,
    float* __restrict__ out_concat       // [n_tok * hc, 2 * d]
) {
    LOOPY_PDL_ENTRY();
    __shared__ float smem_warp[8];
    const uint32_t s = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (s >= hc || t >= n_tok) return;

    const float* e_ptr = embd + static_cast<size_t>(t) * d;
    const float* h_ptr = h_nextn + (static_cast<size_t>(t) * hc + s) * d;
    const float* hw_ptr = hnorm_w + static_cast<size_t>(s) * d;
    float* dst = out_concat + (static_cast<size_t>(t) * hc + s) * (2u * d);

    float sq_e = 0.0f;
    float sq_h = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        const float ev = loopy_ld_act(&e_ptr[i]);
        const float hv = loopy_ld_act(&h_ptr[i]);
        sq_e = fmaf(ev, ev, sq_e);
        sq_h = fmaf(hv, hv, sq_h);
    }
    sq_e = block_reduce_sum(sq_e, smem_warp);
    sq_h = block_reduce_sum(sq_h, smem_warp);
    const float inv_e = rsqrtf((sq_e / static_cast<float>(d)) + eps);
    const float inv_h = rsqrtf((sq_h / static_cast<float>(d)) + eps);

    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        dst[i]     = loopy_ld_act(&e_ptr[i]) * inv_e * loopy_ld_act(&enorm_w[i]);
        dst[d + i] = loopy_ld_act(&h_ptr[i]) * inv_h * loopy_ld_act(&hw_ptr[i]);
    }
}

__device__ __forceinline__ void qwen4_copy_half_row(__half* buf, uint32_t dst_pos, uint32_t src_pos, size_t elems) {
    __half* dst = buf + static_cast<size_t>(dst_pos) * elems;
    const __half* src = buf + static_cast<size_t>(src_pos) * elems;
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u && (elems & 7u) == 0u) {
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        const size_t n4 = elems >> 3;
        for (size_t i = threadIdx.x; i < n4; i += blockDim.x) {
            d4[i] = s4[i];
        }
    } else {
        for (size_t i = threadIdx.x; i < elems; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

__global__ void qwen4_qsa_tree3_commit_kv_kernel(
    const Qwen4QsaCommitDesc* __restrict__ descs,
    uint32_t n_layers,
    uint32_t n_kv,
    uint32_t head_dim,
    uint32_t value_dim,
    uint32_t idx_head_dim,
    uint32_t kpool,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    uint32_t imm_base_pos,
    const DeviceStepState* __restrict__ state,
    int indirect_pos,
    const uint32_t* __restrict__ branch_choice_ptr,
    uint32_t imm_branch_choice
) {
    __shared__ float smem_k[256];
    __shared__ float smem_warp[8];

    const uint32_t branch = (branch_choice_ptr != nullptr) ? *branch_choice_ptr : imm_branch_choice;
    if (branch != 2u) return;

    const uint32_t il = blockIdx.x;
    if (il >= n_layers) return;

    const Qwen4QsaCommitDesc d = descs[il];
    const uint32_t base_pos = (indirect_pos != 0 && state != nullptr) ? state->cur_pos : imm_base_pos;
    const uint32_t src_pos = base_pos + 2u;
    const uint32_t dst_pos = base_pos + 1u;

    if (d.kv_k != 0ULL) {
        qwen4_copy_half_row(
            reinterpret_cast<__half*>(static_cast<uintptr_t>(d.kv_k)),
            dst_pos, src_pos, static_cast<size_t>(n_kv) * head_dim
        );
    }
    if (d.kv_v != 0ULL) {
        qwen4_copy_half_row(
            reinterpret_cast<__half*>(static_cast<uintptr_t>(d.kv_v)),
            dst_pos, src_pos, static_cast<size_t>(n_kv) * value_dim
        );
    }
    if (d.k_raw != 0ULL && idx_head_dim > 0u) {
        float* kr = reinterpret_cast<float*>(static_cast<uintptr_t>(d.k_raw));
        const size_t s_off = static_cast<size_t>(src_pos) * idx_head_dim;
        const size_t d_off = static_cast<size_t>(dst_pos) * idx_head_dim;
        for (uint32_t i = threadIdx.x; i < idx_head_dim; i += blockDim.x) {
            kr[d_off + i] = kr[s_off + i];
        }
        __syncthreads();
        if (d.k_pool != 0ULL && d.idx_k_norm != 0ULL && kpool > 0u
            && ((dst_pos + 1u) % kpool) == 0u && idx_head_dim <= 256u) {
            const uint32_t b = dst_pos / kpool;
            const uint32_t blk_start_pos = b * kpool;
            const float inv_kp = 1.0f / static_cast<float>(kpool);
            float sq = 0.0f;
            for (uint32_t i = threadIdx.x; i < idx_head_dim; i += blockDim.x) {
                float acc = 0.0f;
                for (uint32_t m = 0u; m < kpool; ++m) {
                    acc += kr[static_cast<size_t>(blk_start_pos + m) * idx_head_dim + i];
                }
                const float mean_v = acc * inv_kp;
                smem_k[i] = mean_v;
                sq = fmaf(mean_v, mean_v, sq);
            }
            sq = block_reduce_sum(sq, smem_warp);
            const float inv = rsqrtf((sq / static_cast<float>(idx_head_dim)) + eps);
            const float* k_norm = reinterpret_cast<const float*>(static_cast<uintptr_t>(d.idx_k_norm));
            for (uint32_t i = threadIdx.x; i < idx_head_dim; i += blockDim.x) {
                smem_k[i] = smem_k[i] * inv * __ldg(&k_norm[i]);
            }
            __syncthreads();
            apply_qwen4_partial_imrope(smem_k, blk_start_pos, rope_dim, rope_theta, threadIdx.x, blockDim.x);
            __syncthreads();
            float* kp = reinterpret_cast<float*>(static_cast<uintptr_t>(d.k_pool));
            for (uint32_t i = threadIdx.x; i < idx_head_dim; i += blockDim.x) {
                kp[static_cast<size_t>(b) * idx_head_dim + i] = smem_k[i];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Extern C launchers
// ---------------------------------------------------------------------------

extern "C" {

void launch_qwen4_hc_init(
    cudaStream_t stream,
    const float* embd,
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    float* res_hc
) {
    if (n_tok == 0u || hc == 0u || d == 0u) return;
    const uint32_t n_units = ((d & 3u) == 0u) ? (d >> 2) : d;
    dim3 grid((n_units + 255u) / 256u, n_tok);
    loopy_launch_pdl(qwen4_hc_init_kernel, grid, 256, 0, stream, embd, n_tok, hc, d, res_hc);
}

void launch_qwen4_grouped_rmsnorm(
    cudaStream_t stream,
    const float* x,
    const float* w,
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    float eps,
    float* out
) {
    if (n_tok == 0u || hc == 0u || d == 0u) return;
    dim3 grid(hc, n_tok);
    loopy_launch_pdl_or_plain(loopy_prefill_plain(n_tok), qwen4_grouped_rmsnorm_kernel<true>,
        qwen4_grouped_rmsnorm_kernel<false>, grid, 256, 0, stream, x, w, n_tok, hc, d, eps, out);
}

void launch_qwen4_hc_silu_scale_split(
    cudaStream_t stream,
    const float* lo_inject,
    uint32_t n_tok,
    uint32_t hc,
    uint32_t hc_lr,
    float* lo_out,
    float* inject_out
) {
    if (n_tok == 0u || hc == 0u) return;
    const uint32_t in_stride = (inject_out != nullptr) ? (hc_lr + hc) : hc_lr;
    if (in_stride == 0u) return;
    dim3 grid((in_stride + 255u) / 256u, n_tok);
    loopy_launch_pdl_or_plain(loopy_prefill_plain(n_tok), qwen4_hc_silu_scale_split_kernel<true>,
        qwen4_hc_silu_scale_split_kernel<false>, grid, 256, 0, stream,
        lo_inject, n_tok, hc, hc_lr, lo_out, inject_out
    );
}

void launch_qwen4_hc_gate_collapse(
    cudaStream_t stream,
    const float* xn,
    const float* gate,
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    float* cur_out
) {
    if (n_tok == 0u || hc == 0u || d == 0u) return;
    const uint32_t n_units = ((d & 3u) == 0u) ? (d >> 2) : d;
    dim3 grid((n_units + 255u) / 256u, n_tok);
    loopy_launch_pdl_or_plain(loopy_prefill_plain(n_tok), qwen4_hc_gate_collapse_kernel<true>,
        qwen4_hc_gate_collapse_kernel<false>, grid, 256, 0, stream, xn, gate, n_tok, hc, d, cur_out);
}

void launch_qwen4_hc_post_combine(
    cudaStream_t stream,
    float* res_hc,
    const float* block_out,
    const float* inject,
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d
) {
    if (n_tok == 0u || hc == 0u || d == 0u) return;
    const uint32_t n_units = ((d & 3u) == 0u) ? (d >> 2) : d;
    dim3 grid((n_units + 255u) / 256u, n_tok);
    loopy_launch_pdl_or_plain(loopy_prefill_plain(n_tok), qwen4_hc_post_combine_kernel<true>,
        qwen4_hc_post_combine_kernel<false>, grid, 256, 0, stream, res_hc, block_out, inject, n_tok, hc, d);
}

void launch_qwen4_hc_post_combine_rmsnorm(
    cudaStream_t stream,
    float* res_hc,
    const float* block_out,
    const float* inject,
    const float* w,
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    float eps,
    float* out
) {
    if (n_tok == 0u || hc == 0u || d == 0u) return;
    static const bool use_1cta = getenv("LOOPY_QWEN4_HC_POSTNORM_1CTA") != nullptr
        && getenv("LOOPY_QWEN4_HC_POSTNORM_1CTA")[0] == '1';
    if (use_1cta && n_tok >= 64u && (d & 3u) == 0u && (d >> 2) == 512u && hc <= 8u) {
        qwen4_hc_post_combine_rmsnorm_1cta512_kernel<<<n_tok, 512, 0, stream>>>(
            res_hc, block_out, inject, w, n_tok, hc, d, eps, out
        );
        return;
    }
    if ((d & 3u) != 0u || (d >> 2) > 4u * 256u || loopy_prefill_split_postnorm(n_tok)) {
        launch_qwen4_hc_post_combine(stream, res_hc, block_out, inject, n_tok, hc, d);
        launch_qwen4_grouped_rmsnorm(stream, res_hc, w, n_tok, hc, d, eps, out);
        return;
    }
    dim3 grid(hc, n_tok);
    loopy_launch_pdl_or_plain(n_tok > 4u, qwen4_hc_post_combine_rmsnorm_kernel<true>,
        qwen4_hc_post_combine_rmsnorm_kernel<false>, grid, 256, 0, stream,
        res_hc, block_out, inject, w, n_tok, hc, d, eps, out);
}

void launch_qwen4_ple_gate_norm_strided(
    cudaStream_t stream,
    const float* key_raw,
    const float* value,
    const float* res_hc,
    const float* norm_key,
    const float* norm_query,
    const float* norm_conv,
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    uint32_t kv_tok_stride,
    float eps,
    float* gated_out,
    float* normed_out
) {
    if (n_tok == 0u || hc == 0u || d == 0u) return;
    dim3 grid(hc, n_tok);
    loopy_launch_pdl(qwen4_ple_gate_norm_kernel, grid, 256, 0, stream,
        key_raw, value, res_hc, norm_key, norm_query, norm_conv,
        n_tok, hc, d, eps, gated_out, normed_out, kv_tok_stride
    );
}

void launch_qwen4_ple_gate_norm(
    cudaStream_t stream,
    const float* key_raw,
    const float* value,
    const float* res_hc,
    const float* norm_key,
    const float* norm_query,
    const float* norm_conv,
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    float eps,
    float* gated_out,
    float* normed_out
) {
    launch_qwen4_ple_gate_norm_strided(
        stream, key_raw, value, res_hc, norm_key, norm_query, norm_conv,
        n_tok, hc, d, 0u, eps, gated_out, normed_out
    );
}

static void launch_qwen4_ple_dilated_conv1d_add_internal(
    cudaStream_t stream,
    const float* normed,
    const float* gated,
    const __half* conv_w_f16,
    float* ple_conv_state,
    uint32_t n_tok,
    uint32_t channels,
    uint32_t conv_kernel,
    uint32_t dilation,
    const uint32_t* batch_slots,
    uint64_t batch_state_stride,
    float* res_hc,
    float* ple_conv_state_mid,
    float* ple_conv_state_mid1,
    float* ple_conv_state_dst
) {
    if (n_tok == 0u || channels == 0u || conv_kernel == 0u) return;
    const uint32_t hist = (conv_kernel - 1u) * dilation;
    if (batch_slots == nullptr && ple_conv_state_mid == nullptr && ple_conv_state_mid1 == nullptr
        && ple_conv_state_dst == nullptr && n_tok >= 16u && hist <= 16u && conv_kernel <= 8u) {
        if (res_hc != nullptr) {
            dim3 pgrid((channels + 255u) / 256u, (n_tok + 15u) / 16u);
            qwen4_ple_dilated_conv1d_add_prefill_kernel<<<pgrid, 256, 0, stream>>>(
                normed, gated, conv_w_f16, ple_conv_state, n_tok, channels, conv_kernel, dilation, res_hc
            );
        }
        qwen4_ple_conv_state_update_kernel<<<(channels + 255u) / 256u, 256, 0, stream>>>(
            normed, ple_conv_state, n_tok, channels, hist
        );
        return;
    }
    dim3 grid((channels + 255u) / 256u, (batch_slots != nullptr) ? n_tok : 1u);
    loopy_launch_pdl(qwen4_ple_dilated_conv1d_add_kernel, grid, 256, 0, stream,
        normed, gated, conv_w_f16, ple_conv_state,
        n_tok, channels, conv_kernel, dilation,
        batch_slots, static_cast<size_t>(batch_state_stride), res_hc,
        ple_conv_state_mid, ple_conv_state_mid1, ple_conv_state_dst
    );
}

void launch_qwen4_ple_dilated_conv1d_add_pp2(
    cudaStream_t stream,
    const float* normed,
    const float* gated,
    const __half* conv_w_f16,
    float* ple_conv_state,
    uint32_t n_tok,
    uint32_t channels,
    uint32_t conv_kernel,
    uint32_t dilation,
    const uint32_t* batch_slots,
    uint64_t batch_state_stride,
    float* res_hc,
    float* ple_conv_state_mid,
    float* ple_conv_state_mid1
) {
    launch_qwen4_ple_dilated_conv1d_add_internal(
        stream, normed, gated, conv_w_f16, ple_conv_state,
        n_tok, channels, conv_kernel, dilation, batch_slots, batch_state_stride, res_hc,
        ple_conv_state_mid, ple_conv_state_mid1, nullptr
    );
}

void launch_qwen4_ple_dilated_conv1d_add_dst(
    cudaStream_t stream,
    const float* normed,
    const float* gated,
    const __half* conv_w_f16,
    float* ple_conv_state,
    uint32_t n_tok,
    uint32_t channels,
    uint32_t conv_kernel,
    uint32_t dilation,
    const uint32_t* batch_slots,
    uint64_t batch_state_stride,
    float* res_hc,
    float* ple_conv_state_dst
) {
    launch_qwen4_ple_dilated_conv1d_add_internal(
        stream, normed, gated, conv_w_f16, ple_conv_state,
        n_tok, channels, conv_kernel, dilation, batch_slots, batch_state_stride, res_hc,
        nullptr, nullptr, ple_conv_state_dst
    );
}

void launch_qwen4_ple_dilated_conv1d_add_pp(
    cudaStream_t stream,
    const float* normed,
    const float* gated,
    const __half* conv_w_f16,
    float* ple_conv_state,
    uint32_t n_tok,
    uint32_t channels,
    uint32_t conv_kernel,
    uint32_t dilation,
    const uint32_t* batch_slots,
    uint64_t batch_state_stride,
    float* res_hc,
    float* ple_conv_state_mid
) {
    launch_qwen4_ple_dilated_conv1d_add_pp2(
        stream, normed, gated, conv_w_f16, ple_conv_state,
        n_tok, channels, conv_kernel, dilation, batch_slots, batch_state_stride, res_hc,
        ple_conv_state_mid, nullptr
    );
}

void launch_qwen4_ple_dilated_conv1d_add(
    cudaStream_t stream,
    const float* normed,
    const float* gated,
    const __half* conv_w_f16,
    float* ple_conv_state,
    uint32_t n_tok,
    uint32_t channels,
    uint32_t conv_kernel,
    uint32_t dilation,
    const uint32_t* batch_slots,
    uint64_t batch_state_stride,
    float* res_hc
) {
    launch_qwen4_ple_dilated_conv1d_add_pp(
        stream, normed, gated, conv_w_f16, ple_conv_state,
        n_tok, channels, conv_kernel, dilation, batch_slots, batch_state_stride, res_hc, nullptr
    );
}

void launch_qwen4_gdn_beta_decay(
    cudaStream_t stream,
    const float* ba_or_beta,
    const float* alpha_in,
    const float* dt_bias,
    const float* ssm_a,
    uint32_t n_tok,
    uint32_t n_v_heads,
    float* beta_out,
    float* g_out
) {
    if (n_tok == 0u || n_v_heads == 0u) return;
    dim3 grid((n_v_heads + 63u) / 64u, n_tok);
    loopy_launch_pdl(qwen4_gdn_beta_decay_kernel, grid, 64, 0, stream,
        ba_or_beta, alpha_in, dt_bias, ssm_a, n_tok, n_v_heads, beta_out, g_out
    );
}

void launch_qwen4_gdn_conv1d_silu_l2norm_pp2(
    cudaStream_t stream,
    const float* qkv_in,
    uint32_t qkv_stride,
    const float* conv_w,
    float* conv_state,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    uint32_t conv_kernel,
    float eps,
    const uint32_t* batch_slots,
    uint64_t batch_state_stride,
    float* q_out,
    float* k_out,
    float* v_out,
    float* conv_state_mid,
    float* conv_state_mid1
) {
    if (n_tok == 0u || h_k == 0u || h_v == 0u) return;
    if (conv_state_mid == nullptr && conv_state_mid1 == nullptr && batch_slots == nullptr
        && n_tok >= 8u && conv_kernel >= 1u && conv_kernel <= 8u
        && head_k_dim <= 256u && head_v_dim <= 256u) {
        const uint32_t conv_ch = 2u * h_k * head_k_dim + h_v * head_v_dim;
        dim3 pgrid(2u * h_k + h_v, (n_tok + 15u) / 16u);
        qwen4_gdn_conv1d_silu_l2norm_prefill_kernel<<<pgrid, 128, 0, stream>>>(
            qkv_in, qkv_stride, conv_w, conv_state,
            n_tok, h_k, h_v, head_k_dim, head_v_dim, conv_kernel, eps,
            q_out, k_out, v_out
        );
        qwen4_gdn_conv_state_update_kernel<<<(conv_ch + 255u) / 256u, 256, 0, stream>>>(
            qkv_in, qkv_stride, conv_state, n_tok, conv_ch, conv_kernel - 1u
        );
        return;
    }
    dim3 grid(2u * h_k + h_v, (batch_slots != nullptr) ? n_tok : 1u);
    loopy_launch_pdl(qwen4_gdn_conv1d_silu_l2norm_kernel, grid, 128, 0, stream,
        qkv_in, qkv_stride, conv_w, conv_state,
        n_tok, h_k, h_v, head_k_dim, head_v_dim, conv_kernel, eps,
        batch_slots, static_cast<size_t>(batch_state_stride),
        q_out, k_out, v_out, conv_state_mid, conv_state_mid1
    );
}

void launch_qwen4_gdn_conv1d_silu_l2norm_pp(
    cudaStream_t stream,
    const float* qkv_in,
    uint32_t qkv_stride,
    const float* conv_w,
    float* conv_state,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    uint32_t conv_kernel,
    float eps,
    const uint32_t* batch_slots,
    uint64_t batch_state_stride,
    float* q_out,
    float* k_out,
    float* v_out,
    float* conv_state_mid
) {
    launch_qwen4_gdn_conv1d_silu_l2norm_pp2(
        stream, qkv_in, qkv_stride, conv_w, conv_state, n_tok, h_k, h_v, head_k_dim, head_v_dim,
        conv_kernel, eps, batch_slots, batch_state_stride, q_out, k_out, v_out, conv_state_mid, nullptr
    );
}

void launch_qwen4_gdn_conv1d_silu_l2norm(
    cudaStream_t stream,
    const float* qkv_in,
    uint32_t qkv_stride,
    const float* conv_w,
    float* conv_state,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    uint32_t conv_kernel,
    float eps,
    const uint32_t* batch_slots,
    uint64_t batch_state_stride,
    float* q_out,
    float* k_out,
    float* v_out
) {
    launch_qwen4_gdn_conv1d_silu_l2norm_pp(
        stream, qkv_in, qkv_stride, conv_w, conv_state, n_tok, h_k, h_v, head_k_dim, head_v_dim,
        conv_kernel, eps, batch_slots, batch_state_stride, q_out, k_out, v_out, nullptr
    );
}

bool launch_qwen4_gdn_wy_prefill_impl(
    cudaStream_t stream,
    const float* q,
    const float* k,
    const float* v,
    const float* g,
    const float* beta,
    float* ssm_state,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    float* out
) {
    if (n_tok == 0u || h_k == 0u || h_v == 0u || head_k_dim != 128u || head_v_dim != 128u || out == nullptr) {
        return false;
    }
    const bool aligned = ((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k)
                           | reinterpret_cast<uintptr_t>(v) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0u;
    if (!aligned) return false;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess || cap_status != cudaStreamCaptureStatusNone) {
        return false;
    }
    const uint32_t n_chunks = (n_tok + gdn_wy::kChunk - 1u) / gdn_wy::kChunk;
    float* w_buf = nullptr;
    float* u_buf = nullptr;
    float* q_sc = nullptr;
    float* k_sc = nullptr;
    float* qk_buf = nullptr;
    float* g_end = nullptr;
    if (!gdn_wy::acquire_scratch(n_chunks, h_v, w_buf, u_buf, q_sc, k_sc, qk_buf, g_end)) {
        return false;
    }
    dim3 g_prep(n_chunks, h_v, 1u);
    qwen4_gdn_wy_prep_kernel<<<g_prep, 256, 0, stream>>>(
        q, k, v, g, beta, n_tok, h_k, h_v, w_buf, u_buf, q_sc, k_sc, qk_buf, g_end
    );
    dim3 g_rec(h_v, 8u, 1u);
    qwen4_gdn_wy_recurrence_kernel<<<g_rec, 128, 0, stream>>>(
        w_buf, u_buf, q_sc, k_sc, qk_buf, g_end, ssm_state, n_tok, h_v, out
    );
    return true;
}

void launch_qwen4_gdn_wy_prefill(
    cudaStream_t stream,
    const float* q,
    const float* k,
    const float* v,
    const float* g,
    const float* beta,
    float* ssm_state,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    float* out
) {
    if (launch_qwen4_gdn_wy_prefill_impl(stream, q, k, v, g, beta, ssm_state, n_tok, h_k, h_v, head_k_dim, head_v_dim, out)) {
        return;
    }
    const bool aligned = ((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k)
                           | reinterpret_cast<uintptr_t>(v)) & 15u) == 0u;
    if (head_k_dim == 128u && n_tok > 16u && aligned && (head_v_dim % 16u) == 0u) {
        dim3 grid(h_v, head_v_dim / 16u, 1u);
        qwen4_gdn_recurrence_k128_prefill_v2_kernel<16><<<grid, 128, 0, stream>>>(
            q, k, v, g, beta, ssm_state, n_tok, h_k, h_v, head_v_dim, out
        );
    } else if (head_k_dim == 128u) {
        dim3 grid(h_v, (head_v_dim + 7u) / 8u, 1u);
        loopy_launch_pdl(qwen4_gdn_recurrence_k128_prefill_kernel<16u>, grid, 256, 0, stream,
            q, k, v, g, beta, ssm_state, n_tok, h_k, h_v, head_v_dim, out,
            nullptr, 0u, 0u, nullptr, 0.0f, nullptr, nullptr, nullptr, nullptr
        );
    } else {
        dim3 grid(h_v, (head_v_dim + 3u) / 4u, 1u);
        qwen4_gdn_recurrence_generic_kernel<<<grid, 128, 0, stream>>>(
            q, k, v, g, beta, ssm_state, n_tok, h_k, h_v, head_k_dim, head_v_dim, nullptr, 0u, out, nullptr, nullptr
        );
    }
}

void launch_qwen4_gdn_recurrence_pp_internal(
    cudaStream_t stream,
    const float* q,
    const float* k,
    const float* v,
    const float* g,
    const float* beta,
    float* ssm_state,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    const uint32_t* batch_slots,
    uint64_t batch_state_stride,
    float* out,
    float* ssm_state_mid,
    float* ssm_state_mid1 = nullptr
) {
    if (n_tok == 0u || h_k == 0u || h_v == 0u) return;
    if (head_k_dim == 128u) {
        if ((batch_slots != nullptr || n_tok == 1u) && ssm_state_mid == nullptr && ssm_state_mid1 == nullptr) {
            dim3 grid(h_v, (head_v_dim + 3u) / 4u, (batch_slots != nullptr) ? n_tok : 1u);
            loopy_launch_pdl(qwen4_gdn_recurrence_k128_1tok_kernel, grid, 128, 0, stream,
                q, k, v, g, beta, ssm_state,
                n_tok, h_k, h_v, head_v_dim,
                batch_slots, static_cast<size_t>(batch_state_stride), out,
                static_cast<const float*>(nullptr), 0u, 0u, static_cast<const float*>(nullptr), 0.0f,
                static_cast<unsigned int*>(nullptr)
            );
        } else {
            static const bool wy_enabled = getenv("LOOPY_QWEN4_GDN_WY") != nullptr
                && getenv("LOOPY_QWEN4_GDN_WY")[0] == '1';
            if (wy_enabled && ssm_state_mid == nullptr && ssm_state_mid1 == nullptr
                && n_tok >= 128u && head_v_dim == 128u
                && launch_qwen4_gdn_wy_prefill_impl(
                    stream, q, k, v, g, beta, ssm_state, n_tok, h_k, h_v, head_k_dim, head_v_dim, out)) {
                return;
            }
            // LOOPY_QWEN4_GDN_PREFILL_V2=0 keeps prompt chunks on the kernel below.
            static const bool v2 = getenv("LOOPY_QWEN4_GDN_PREFILL_V2") == nullptr
                || getenv("LOOPY_QWEN4_GDN_PREFILL_V2")[0] != '0';
            const bool aligned = ((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k)
                                   | reinterpret_cast<uintptr_t>(v)) & 15u) == 0u;
            if (ssm_state_mid == nullptr && ssm_state_mid1 == nullptr && v2 && n_tok > 16u && aligned && (head_v_dim % 16u) == 0u) {
                // 16 rows per CTA measured best (8: pp2048 -8%, 32: -4%).
                dim3 grid(h_v, head_v_dim / 16u, 1u);
                qwen4_gdn_recurrence_k128_prefill_v2_kernel<16><<<grid, 128, 0, stream>>>(
                    q, k, v, g, beta, ssm_state, n_tok, h_k, h_v, head_v_dim, out
                );
                return;
            }
            dim3 grid(h_v, (head_v_dim + 7u) / 8u, 1u);
            auto kern = (n_tok <= 2u)
                ? qwen4_gdn_recurrence_k128_prefill_kernel<2u>
                : ((n_tok <= 4u) ? qwen4_gdn_recurrence_k128_prefill_kernel<4u>
                                 : ((n_tok <= 8u) ? qwen4_gdn_recurrence_k128_prefill_kernel<8u>
                                                  : qwen4_gdn_recurrence_k128_prefill_kernel<16u>));
            loopy_launch_pdl(kern, grid, 256, 0, stream,
                q, k, v, g, beta, ssm_state,
                n_tok, h_k, h_v, head_v_dim, out,
                nullptr, 0u, 0u, nullptr, 0.0f, nullptr, ssm_state_mid, ssm_state_mid1, nullptr
            );
        }
    } else {
        dim3 grid(h_v, (head_v_dim + 3u) / 4u, (batch_slots != nullptr) ? n_tok : 1u);
        qwen4_gdn_recurrence_generic_kernel<<<grid, 128, 0, stream>>>(
            q, k, v, g, beta, ssm_state,
            n_tok, h_k, h_v, head_k_dim, head_v_dim,
            batch_slots, static_cast<size_t>(batch_state_stride), out, ssm_state_mid, ssm_state_mid1
        );
    }
}

void launch_qwen4_gdn_recurrence(
    cudaStream_t stream,
    const float* q,
    const float* k,
    const float* v,
    const float* g,
    const float* beta,
    float* ssm_state,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    const uint32_t* batch_slots,
    uint64_t batch_state_stride,
    float* out
) {
    launch_qwen4_gdn_recurrence_pp_internal(
        stream, q, k, v, g, beta, ssm_state, n_tok, h_k, h_v, head_k_dim, head_v_dim,
        batch_slots, batch_state_stride, out, nullptr
    );
}

void launch_qwen4_gdn_sigmoid_gated_rmsnorm(
    cudaStream_t stream,
    const float* out,
    const float* z,
    uint32_t z_stride,
    uint32_t z_offset,
    const float* ssm_norm,
    uint32_t n_tok,
    uint32_t h_v,
    uint32_t head_v_dim,
    float eps,
    float* dst
) {
    if (n_tok == 0u || h_v == 0u || head_v_dim == 0u) return;
    dim3 grid(h_v, n_tok);
    loopy_launch_pdl_or_plain(loopy_prefill_plain(n_tok), qwen4_gdn_sigmoid_gated_rmsnorm_kernel<true>,
        qwen4_gdn_sigmoid_gated_rmsnorm_kernel<false>, grid, 128, 0, stream,
        out, z, z_stride, z_offset, ssm_norm, n_tok, h_v, head_v_dim, eps, dst
    );
}

void launch_qwen4_gdn_recurrence_gated_pp2(
    cudaStream_t stream,
    const float* q,
    const float* k,
    const float* v,
    const float* g,
    const float* beta,
    float* ssm_state,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    const uint32_t* batch_slots,
    uint64_t batch_state_stride,
    float* out,
    const float* z,
    uint32_t z_stride,
    uint32_t z_offset,
    const float* ssm_norm,
    float eps,
    unsigned int* gdn_done,
    float* ssm_state_mid,
    float* ssm_state_mid1
) {
    if (n_tok == 0u || h_k == 0u || h_v == 0u) return;
    if (head_k_dim == 128u && batch_slots == nullptr && n_tok >= 2u && n_tok <= 16u
        && out != nullptr && z != nullptr && ssm_norm != nullptr && gdn_done != nullptr && head_v_dim <= 256u) {
        static const int gdn_fast = [] {
            const char* e = getenv("LOOPY_QWEN4_GDN_FAST");
            return (e != nullptr && e[0] != '\0') ? atoi(e) : 2;
        }();
        if (gdn_fast == 1) {
            dim3 grid(h_v, (head_v_dim + 15u) / 16u, 1u);
            auto kern = (n_tok <= 2u)
                ? qwen4_gdn_recurrence_k128_r2_prefill_kernel<2u, true>
                : ((n_tok <= 4u) ? qwen4_gdn_recurrence_k128_r2_prefill_kernel<4u, true>
                                 : qwen4_gdn_recurrence_k128_r2_prefill_kernel<16u, true>);
            loopy_launch_pdl(kern, grid, 256, 0, stream,
                q, k, v, g, beta, ssm_state,
                n_tok, h_k, h_v, head_v_dim, out,
                z, z_stride, z_offset, ssm_norm, eps, gdn_done, ssm_state_mid, ssm_state_mid1
            );
            return;
        }
        if (gdn_fast == 2) {
            dim3 grid(h_v, (head_v_dim + 7u) / 8u, 1u);
            auto kern = (n_tok <= 2u)
                ? qwen4_gdn_recurrence_k128_prefill_kernel<2u>
                : ((n_tok <= 4u) ? qwen4_gdn_recurrence_k128_prefill_kernel<4u>
                                 : ((n_tok <= 8u) ? qwen4_gdn_recurrence_k128_prefill_kernel<8u>
                                                  : qwen4_gdn_recurrence_k128_prefill_kernel<16u>));
            loopy_launch_pdl(kern, grid, 256, 0, stream,
                q, k, v, g, beta, ssm_state,
                n_tok, h_k, h_v, head_v_dim, out,
                nullptr, 0u, 0u, nullptr, 0.0f, nullptr, ssm_state_mid, ssm_state_mid1, nullptr
            );
            launch_qwen4_gdn_sigmoid_gated_rmsnorm(stream, out, z, z_stride, z_offset, ssm_norm,
                n_tok, h_v, head_v_dim, eps, out);
            return;
        }
        if (gdn_fast == 3) {
            dim3 grid(h_v, (head_v_dim + 15u) / 16u, 1u);
            auto kern = (n_tok <= 2u)
                ? qwen4_gdn_recurrence_k128_r2_prefill_kernel<2u, false>
                : ((n_tok <= 4u) ? qwen4_gdn_recurrence_k128_r2_prefill_kernel<4u, false>
                                 : qwen4_gdn_recurrence_k128_r2_prefill_kernel<16u, false>);
            loopy_launch_pdl(kern, grid, 256, 0, stream,
                q, k, v, g, beta, ssm_state,
                n_tok, h_k, h_v, head_v_dim, out,
                nullptr, 0u, 0u, nullptr, 0.0f, nullptr, ssm_state_mid, ssm_state_mid1
            );
            launch_qwen4_gdn_sigmoid_gated_rmsnorm(stream, out, z, z_stride, z_offset, ssm_norm,
                n_tok, h_v, head_v_dim, eps, out);
            return;
        }
        dim3 grid(h_v, (head_v_dim + 7u) / 8u, 1u);
        auto kern = (n_tok <= 2u)
            ? qwen4_gdn_recurrence_k128_prefill_kernel<2u>
            : ((n_tok <= 4u) ? qwen4_gdn_recurrence_k128_prefill_kernel<4u>
                             : ((n_tok <= 8u) ? qwen4_gdn_recurrence_k128_prefill_kernel<8u>
                                              : qwen4_gdn_recurrence_k128_prefill_kernel<16u>));
        loopy_launch_pdl(kern, grid, 256, 0, stream,
            q, k, v, g, beta, ssm_state,
            n_tok, h_k, h_v, head_v_dim, out,
            z, z_stride, z_offset, ssm_norm, eps, gdn_done, ssm_state_mid, ssm_state_mid1, nullptr
        );
        return;
    }
    if (head_k_dim == 128u && batch_slots != nullptr && ssm_state_mid == nullptr && ssm_state_mid1 == nullptr) {
        const bool fuse_norm = (out != nullptr && z != nullptr && ssm_norm != nullptr && gdn_done != nullptr && head_v_dim <= 256u);
        static const bool b16_1cta = getenv("LOOPY_QWEN4_GDN_B16_1CTA") == nullptr
            || getenv("LOOPY_QWEN4_GDN_B16_1CTA")[0] != '0';
        if (b16_1cta && fuse_norm && head_v_dim == 128u && n_tok >= 5u) {
            dim3 grid(h_v, n_tok);
            qwen4_gdn_recurrence_k128_b16_1cta_kernel<<<grid, 256, 0, stream>>>(
                q, k, v, g, beta, ssm_state,
                n_tok, h_k, h_v,
                batch_slots, static_cast<size_t>(batch_state_stride), out,
                z, z_stride, z_offset, ssm_norm, eps
            );
            return;
        }
        dim3 grid(h_v, (head_v_dim + 3u) / 4u, n_tok);
        loopy_launch_pdl(qwen4_gdn_recurrence_k128_1tok_kernel, grid, 128, 0, stream,
            q, k, v, g, beta, ssm_state,
            n_tok, h_k, h_v, head_v_dim,
            batch_slots, static_cast<size_t>(batch_state_stride), out,
            fuse_norm ? z : static_cast<const float*>(nullptr),
            fuse_norm ? z_stride : 0u,
            fuse_norm ? z_offset : 0u,
            fuse_norm ? ssm_norm : static_cast<const float*>(nullptr),
            fuse_norm ? eps : 0.0f,
            fuse_norm ? gdn_done : static_cast<unsigned int*>(nullptr)
        );
        if (!fuse_norm && out != nullptr && z != nullptr && ssm_norm != nullptr) {
            launch_qwen4_gdn_sigmoid_gated_rmsnorm(stream, out, z, z_stride, z_offset, ssm_norm,
                n_tok, h_v, head_v_dim, eps, out);
        }
        return;
    }
    launch_qwen4_gdn_recurrence_pp_internal(stream, q, k, v, g, beta, ssm_state, n_tok, h_k, h_v, head_k_dim, head_v_dim,
        batch_slots, batch_state_stride, out, ssm_state_mid, ssm_state_mid1);
    if (out != nullptr && z != nullptr && ssm_norm != nullptr) {
        launch_qwen4_gdn_sigmoid_gated_rmsnorm(stream, out, z, z_stride, z_offset, ssm_norm,
            n_tok, h_v, head_v_dim, eps, out);
    }
}

void launch_qwen4_gdn_recurrence_gated_pp(
    cudaStream_t stream,
    const float* q,
    const float* k,
    const float* v,
    const float* g,
    const float* beta,
    float* ssm_state,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    const uint32_t* batch_slots,
    uint64_t batch_state_stride,
    float* out,
    const float* z,
    uint32_t z_stride,
    uint32_t z_offset,
    const float* ssm_norm,
    float eps,
    unsigned int* gdn_done,
    float* ssm_state_mid
) {
    launch_qwen4_gdn_recurrence_gated_pp2(
        stream, q, k, v, g, beta, ssm_state, n_tok, h_k, h_v, head_k_dim, head_v_dim,
        batch_slots, batch_state_stride, out, z, z_stride, z_offset, ssm_norm, eps, gdn_done,
        ssm_state_mid, nullptr
    );
}

void launch_qwen4_gdn_recurrence_gated(
    cudaStream_t stream,
    const float* q,
    const float* k,
    const float* v,
    const float* g,
    const float* beta,
    float* ssm_state,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    const uint32_t* batch_slots,
    uint64_t batch_state_stride,
    float* out,
    const float* z,
    uint32_t z_stride,
    uint32_t z_offset,
    const float* ssm_norm,
    float eps,
    unsigned int* gdn_done
) {
    launch_qwen4_gdn_recurrence_gated_pp(
        stream, q, k, v, g, beta, ssm_state, n_tok, h_k, h_v, head_k_dim, head_v_dim,
        batch_slots, batch_state_stride, out, z, z_stride, z_offset, ssm_norm, eps, gdn_done, nullptr
    );
}

void launch_qwen4_gdn_recurrence_gated_dst(
    cudaStream_t stream,
    const float* q,
    const float* k,
    const float* v,
    const float* g,
    const float* beta,
    float* ssm_state,
    uint32_t n_tok,
    uint32_t h_k,
    uint32_t h_v,
    uint32_t head_k_dim,
    uint32_t head_v_dim,
    const uint32_t* batch_slots,
    uint64_t batch_state_stride,
    float* out,
    const float* z,
    uint32_t z_stride,
    uint32_t z_offset,
    const float* ssm_norm,
    float eps,
    unsigned int* gdn_done,
    float* ssm_state_dst
) {
    (void)batch_slots;
    (void)batch_state_stride;
    (void)gdn_done;
    if (n_tok == 0u || h_k == 0u || h_v == 0u || head_k_dim != 128u || head_v_dim > 256u) return;
    dim3 grid(h_v, (head_v_dim + 7u) / 8u, 1u);
    auto kern = (n_tok <= 2u)
        ? qwen4_gdn_recurrence_k128_prefill_kernel<2u>
        : ((n_tok <= 4u) ? qwen4_gdn_recurrence_k128_prefill_kernel<4u>
                         : ((n_tok <= 8u) ? qwen4_gdn_recurrence_k128_prefill_kernel<8u>
                                          : qwen4_gdn_recurrence_k128_prefill_kernel<16u>));
    loopy_launch_pdl(kern, grid, 256, 0, stream,
        q, k, v, g, beta, ssm_state,
        n_tok, h_k, h_v, head_v_dim, out,
        nullptr, 0u, 0u, nullptr, 0.0f, nullptr, nullptr, nullptr, ssm_state_dst
    );
    if (out != nullptr && z != nullptr && ssm_norm != nullptr) {
        launch_qwen4_gdn_sigmoid_gated_rmsnorm(stream, out, z, z_stride, z_offset, ssm_norm,
            n_tok, h_v, head_v_dim, eps, out);
    }
}

void launch_qwen4_qsa_qknorm_rope_kvwrite_packed(
    cudaStream_t stream,
    const float* q_full,
    const float* k,
    const float* v,
    const float* q_norm,
    const float* k_norm,
    __half* kv_k,
    __half* kv_v,
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t head_dim,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    uint32_t imm_start_pos,
    const DeviceStepState* state,
    int indirect_pos,
    const uint32_t* batch_pos,
    const uint64_t* batch_k_offsets,
    const uint64_t* batch_v_offsets,
    float* q_out,
    float* gate_out,
    uint32_t qkv_stride
) {
    const bool has_q = (q_full != nullptr);
    const bool has_kv = (k != nullptr && v != nullptr);
    if (n_tok == 0u || (!has_q && !has_kv) || (has_q && n_heads == 0u) || (has_kv && n_kv == 0u)) return;
    dim3 grid((has_q ? n_heads : 0u) + (has_kv ? n_kv : 0u), n_tok);
    loopy_launch_pdl(qwen4_qsa_qknorm_rope_kvwrite_kernel, grid, 256, 0, stream,
        q_full, k, v, q_norm, k_norm, kv_k, kv_v,
        n_tok, n_heads, n_kv, head_dim, rope_dim, rope_theta, eps,
        imm_start_pos, state, indirect_pos, batch_pos, batch_k_offsets, batch_v_offsets,
        q_out, gate_out, qkv_stride
    );
}

void launch_qwen4_qsa_qknorm_rope_kvwrite(
    cudaStream_t stream,
    const float* q_full,
    const float* k,
    const float* v,
    const float* q_norm,
    const float* k_norm,
    __half* kv_k,
    __half* kv_v,
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t head_dim,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    uint32_t imm_start_pos,
    const DeviceStepState* state,
    int indirect_pos,
    const uint32_t* batch_pos,
    const uint64_t* batch_k_offsets,
    const uint64_t* batch_v_offsets,
    float* q_out,
    float* gate_out
) {
    launch_qwen4_qsa_qknorm_rope_kvwrite_packed(stream, q_full, k, v, q_norm, k_norm, kv_k, kv_v,
        n_tok, n_heads, n_kv, head_dim, rope_dim, rope_theta, eps,
        imm_start_pos, state, indirect_pos, batch_pos, batch_k_offsets, batch_v_offsets,
        q_out, gate_out, 0u);
}

void launch_qwen4_qsa_sigmoid_gate(
    cudaStream_t stream,
    float* attn_out,
    const float* gate,
    uint32_t count
) {
    if (count == 0u) return;
    const uint32_t vec4 = (count + 3u) / 4u;
    loopy_launch_pdl(qwen4_qsa_sigmoid_gate_kernel, (vec4 + 255u) / 256u, 256, 0, stream,
        attn_out, gate, static_cast<size_t>(count)
    );
}

void launch_qwen4_qsa_indexer_update_pool(
    cudaStream_t stream,
    const float* k_raw_in,
    const float* indexer_k_norm,
    float* k_raw_cache,
    float* k_pool_cache,
    uint32_t n_tok,
    uint32_t indexer_head_dim,
    uint32_t kpool,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    uint32_t imm_start_pos,
    const DeviceStepState* state,
    int indirect_pos,
    const uint32_t* batch_pos,
    const uint32_t* batch_slots,
    uint64_t kraw_slot_stride,
    uint64_t kpool_slot_stride
) {
    if (n_tok == 0u || indexer_head_dim == 0u || kpool == 0u) return;
    if (indexer_head_dim <= 256u && (n_tok == 1u || batch_slots != nullptr || n_tok <= 8u)) {
        const uint32_t grid_x = (n_tok == 1u || batch_slots != nullptr) ? n_tok : 1u;
        loopy_launch_pdl(qwen4_qsa_indexer_update_pool_fused_kernel, grid_x, 128, 0, stream,
            k_raw_in, indexer_k_norm, k_raw_cache, k_pool_cache,
            n_tok, indexer_head_dim, kpool, rope_dim, rope_theta, eps,
            imm_start_pos, state, indirect_pos, batch_pos,
            batch_slots, static_cast<size_t>(kraw_slot_stride), static_cast<size_t>(kpool_slot_stride)
        );
        return;
    }
    dim3 g_write((indexer_head_dim + 127u) / 128u, n_tok);
    loopy_launch_pdl(qwen4_qsa_indexer_write_kraw_kernel, g_write, 128, 0, stream,
        k_raw_in, k_raw_cache, n_tok, indexer_head_dim,
        imm_start_pos, state, indirect_pos, batch_pos,
        batch_slots, static_cast<size_t>(kraw_slot_stride)
    );
    loopy_launch_pdl(qwen4_qsa_indexer_build_kpool_kernel, n_tok, 128, 0, stream,
        k_raw_cache, indexer_k_norm, k_pool_cache,
        n_tok, indexer_head_dim, kpool, rope_dim, rope_theta, eps,
        imm_start_pos, state, indirect_pos, batch_pos,
        batch_slots, static_cast<size_t>(kraw_slot_stride), static_cast<size_t>(kpool_slot_stride)
    );
}

extern "C" int32_t loopy_cuda_qwen4_qsa_indexer_kproj_update_pool_bf16(
    uint64_t stream, uint64_t w_bf16, uint32_t n_cols, uint64_t x, uint64_t indexer_k_norm,
    uint64_t k_raw_cache, uint64_t k_pool_cache, uint32_t n_tok, uint32_t indexer_head_dim,
    uint32_t kpool, uint32_t rope_dim, float rope_theta, float eps,
    uint32_t imm_start_pos, uint64_t state, int32_t indirect_pos, uint64_t done_counter
) {
    if (done_counter == 0u || n_tok == 0u || n_tok > 8u || indexer_head_dim == 0u
        || indexer_head_dim > 256u || kpool == 0u || (n_cols & 7u) != 0u || n_cols < 512u) {
        return -1;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (n_tok == 1u) {
        loopy_launch_pdl(qwen4_qsa_indexer_kproj_update_pool_bf16_kernel<1u, true>, indexer_head_dim, 256, 0, st,
            reinterpret_cast<const uint16_t*>(w_bf16), n_cols, reinterpret_cast<const float*>(x),
            reinterpret_cast<const float*>(indexer_k_norm), reinterpret_cast<float*>(k_raw_cache),
            reinterpret_cast<float*>(k_pool_cache), n_tok, indexer_head_dim, kpool, rope_dim, rope_theta, eps,
            imm_start_pos, reinterpret_cast<const DeviceStepState*>(state), indirect_pos,
            reinterpret_cast<unsigned int*>(done_counter));
    } else if (n_tok <= 4u) {
        loopy_launch_pdl(qwen4_qsa_indexer_kproj_update_pool_bf16_kernel<4u, true>, indexer_head_dim, 256, 0, st,
            reinterpret_cast<const uint16_t*>(w_bf16), n_cols, reinterpret_cast<const float*>(x),
            reinterpret_cast<const float*>(indexer_k_norm), reinterpret_cast<float*>(k_raw_cache),
            reinterpret_cast<float*>(k_pool_cache), n_tok, indexer_head_dim, kpool, rope_dim, rope_theta, eps,
            imm_start_pos, reinterpret_cast<const DeviceStepState*>(state), indirect_pos,
            reinterpret_cast<unsigned int*>(done_counter));
    } else {
        loopy_launch_pdl(qwen4_qsa_indexer_kproj_update_pool_bf16_kernel<8u, false>, indexer_head_dim, 256, 0, st,
            reinterpret_cast<const uint16_t*>(w_bf16), n_cols, reinterpret_cast<const float*>(x),
            reinterpret_cast<const float*>(indexer_k_norm), reinterpret_cast<float*>(k_raw_cache),
            reinterpret_cast<float*>(k_pool_cache), n_tok, indexer_head_dim, kpool, rope_dim, rope_theta, eps,
            imm_start_pos, reinterpret_cast<const DeviceStepState*>(state), indirect_pos,
            reinterpret_cast<unsigned int*>(done_counter));
    }
    return static_cast<int32_t>(cudaGetLastError());
}

static inline int qwen4_qsa_tok_grid_mode() {
    static const int v = [] {
        const char* e = getenv("LOOPY_QWEN4_QSA_TOK_GRID");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 0;
    }();
    return v;
}

int32_t loopy_cuda_qwen4_qsa_dense_attn_gqa8_gated(
    uint64_t stream, uint64_t q_attn, uint64_t kv_k, uint64_t kv_v,
    uint32_t n_tok, uint32_t n_heads, uint32_t n_kv, uint32_t head_dim, uint32_t n_splits,
    float attn_scale, uint32_t imm_start_pos, uint64_t state, int32_t indirect_pos, int32_t tree3_mode,
    uint64_t batch_pos, uint64_t batch_k_offsets, uint64_t batch_v_offsets,
    uint64_t attn_out, uint64_t gate
) {
    if (n_tok == 0u || n_tok > kQsaSparseGqaMaxTok || n_kv == 0u || n_heads != n_kv * 8u
        || n_heads > kQsaSparseGqaMaxHeads || head_dim != 256u) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    const int qsa_mode = qwen4_qsa_tok_grid_mode();
    const uint32_t def_sp = (qsa_mode == 1 || qsa_mode == 3)
        ? 28u
        : ((qsa_mode == 2) ? 16u : kQsaSparseGqaSplits);
    uint32_t sp = (n_splits == 0u) ? def_sp : n_splits;
    if (sp > kQsaSparseGqaSplits) sp = kQsaSparseGqaSplits;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    dim3 g_split(n_kv, sp, n_tok);
    const bool plain_pdl = (n_tok > 4u);
    loopy_launch_pdl_or_plain(plain_pdl, qwen4_qsa_dense_attn_gqa8_splitk_kernel<true>,
        qwen4_qsa_dense_attn_gqa8_splitk_kernel<false>, g_split, 256, 0, st,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(q_attn)),
        reinterpret_cast<const __half*>(static_cast<uintptr_t>(kv_k)),
        reinterpret_cast<const __half*>(static_cast<uintptr_t>(kv_v)),
        n_tok, n_heads, n_kv, sp, attn_scale, imm_start_pos,
        reinterpret_cast<const DeviceStepState*>(static_cast<uintptr_t>(state)),
        indirect_pos, tree3_mode,
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(batch_pos)),
        reinterpret_cast<const uint64_t*>(static_cast<uintptr_t>(batch_k_offsets)),
        reinterpret_cast<const uint64_t*>(static_cast<uintptr_t>(batch_v_offsets))
    );
    dim3 g_red(n_heads, n_tok);
    loopy_launch_pdl_or_plain(plain_pdl, qwen4_qsa_sparse_attn_gqa8_reduce_kernel<false, true>,
        qwen4_qsa_sparse_attn_gqa8_reduce_kernel<false, false>, g_red, 128, 0, st,
        n_heads, sp,
        reinterpret_cast<float*>(static_cast<uintptr_t>(attn_out)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(gate))
    );
    return static_cast<int32_t>(cudaGetLastError());
}

static inline uint32_t qwen4_sparse_gqa_splits() {
    static const uint32_t v = [] {
        const char* e = getenv("LOOPY_QWEN4_SPARSE_SPLITS");
        if (e == nullptr || e[0] == '\0') {
            return (qwen4_qsa_tok_grid_mode() == 3) ? 28u : kQsaSparseGqaMaxSplits;
        }
        const int n = atoi(e);
        if (n < 1) return 1u;
        if (n > static_cast<int>(kQsaSparseGqaMaxSplits)) return kQsaSparseGqaMaxSplits;
        return static_cast<uint32_t>(n);
    }();
    return v;
}

void launch_qwen4_qsa_indexer_topk_and_attn_gated(
    cudaStream_t stream,
    const float* q_idx_in,
    const float* indexer_q_norm,
    const float* k_pool_cache,
    const float* q_attn,
    const __half* kv_k,
    const __half* kv_v,
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t head_dim,
    uint32_t indexer_n_heads,
    uint32_t indexer_head_dim,
    uint32_t kpool,
    uint32_t indexer_top_k,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    float attn_scale,
    uint32_t imm_start_pos,
    const DeviceStepState* state,
    int indirect_pos,
    const uint32_t* batch_pos,
    const uint64_t* batch_k_offsets,
    const uint64_t* batch_v_offsets,
    const uint32_t* batch_slots,
    uint64_t kpool_slot_stride,
    uint32_t max_blocks,
    float* block_scores_scratch,
    int32_t* top_blocks_scratch,
    float* attn_out,
    const float* gate
) {
    if (n_tok == 0u || n_heads == 0u || kpool == 0u) return;
    const uint32_t n_top_pool = indexer_top_k / kpool;

    // 1. Score all complete pooled blocks (no-op on GPU if n_complete <= n_top_pool).
    // For n_tok >= 32, 1 CTA/token avoids redundant Q norm+RoPE while already saturating 170 SMs.
    uint32_t score_ctas = 1u;
    if (n_tok < 32u) {
        score_ctas = (max_blocks + 63u) / 64u;
        if (score_ctas < 1u) score_ctas = 1u;
        if (score_ctas > 64u) score_ctas = 64u;
    }
    dim3 g_score(score_ctas, n_tok);
    const bool plain_pdl = (n_tok > 4u);
    loopy_launch_pdl_or_plain(plain_pdl, qwen4_qsa_indexer_score_blocks_kernel<true>,
        qwen4_qsa_indexer_score_blocks_kernel<false>, g_score, 256, 0, stream,
        q_idx_in, indexer_q_norm, k_pool_cache,
        n_tok, indexer_n_heads, indexer_head_dim, kpool, n_top_pool,
        rope_dim, rope_theta, eps,
        imm_start_pos, state, indirect_pos, batch_pos,
        batch_slots, static_cast<size_t>(kpool_slot_stride),
        max_blocks, block_scores_scratch
    );

    // 2. Select exact deterministic top n_top_pool blocks.
    loopy_launch_pdl_or_plain(
        plain_pdl,
        qwen4_idx_fast_enabled()
            ? qwen4_qsa_indexer_select_topk_kernel<true, true>
            : qwen4_qsa_indexer_select_topk_kernel<false, true>,
        qwen4_idx_fast_enabled()
            ? qwen4_qsa_indexer_select_topk_kernel<true, false>
            : qwen4_qsa_indexer_select_topk_kernel<false, false>,
        n_tok, 256, 0, stream,
        block_scores_scratch, n_tok, kpool, n_top_pool, max_blocks,
        imm_start_pos, state, indirect_pos, batch_pos, top_blocks_scratch
    );

    // 3. Sparse GQA FlashAttention over selected blocks + tail (or dense 0..pos if L <= top_k + kpool - 1).
    const bool gqa8_hd256 = (head_dim == 256u) && (n_kv > 0u) && (n_heads == n_kv * 8u);
    if (gqa8_hd256 && n_tok <= kQsaSparseGqaMaxTok && n_heads <= kQsaSparseGqaMaxHeads) {
        const uint32_t n_splits = qwen4_sparse_gqa_splits();
        dim3 g_split(n_kv, n_splits, n_tok);
        loopy_launch_pdl_or_plain(plain_pdl, qwen4_qsa_sparse_attn_gqa8_splitk_kernel<true>,
            qwen4_qsa_sparse_attn_gqa8_splitk_kernel<false>, g_split, 256, 0, stream,
            q_attn, kv_k, kv_v, top_blocks_scratch,
            n_tok, n_heads, n_kv, kpool, n_top_pool, n_splits, attn_scale,
            imm_start_pos, state, indirect_pos, batch_pos, batch_k_offsets, batch_v_offsets
        );
        dim3 g_red(n_heads, n_tok);
        if (qwen4_sparse_red_fast()) {
            loopy_launch_pdl_or_plain(plain_pdl, qwen4_qsa_sparse_attn_gqa8_reduce_kernel<true, true>,
                qwen4_qsa_sparse_attn_gqa8_reduce_kernel<true, false>, g_red, 256, 0, stream,
                n_heads, n_splits, attn_out, gate
            );
        } else {
            loopy_launch_pdl_or_plain(plain_pdl, qwen4_qsa_sparse_attn_gqa8_reduce_kernel<false, true>,
                qwen4_qsa_sparse_attn_gqa8_reduce_kernel<false, false>, g_red, 128, 0, stream,
                n_heads, n_splits, attn_out, gate
            );
        }
    } else if (gqa8_hd256) {
        dim3 g_attn(n_kv, n_tok);
        loopy_launch_pdl(qwen4_qsa_sparse_attn_gqa8_kernel, g_attn, 256, 0, stream,
            q_attn, kv_k, kv_v, top_blocks_scratch,
            n_tok, n_heads, n_kv, kpool, n_top_pool, attn_scale,
            imm_start_pos, state, indirect_pos, batch_pos, batch_k_offsets, batch_v_offsets,
            attn_out, gate
        );
    } else {
        dim3 g_attn(n_heads, n_tok);
        loopy_launch_pdl(qwen4_qsa_sparse_attn_kernel, g_attn, 256, 0, stream,
            q_attn, kv_k, kv_v, top_blocks_scratch,
            n_tok, n_heads, n_kv, head_dim, kpool, n_top_pool, attn_scale,
            imm_start_pos, state, indirect_pos, batch_pos, batch_k_offsets, batch_v_offsets,
            attn_out, gate
        );
    }
}

void launch_qwen4_qsa_indexer_topk_and_attn(
    cudaStream_t stream,
    const float* q_idx_in,
    const float* indexer_q_norm,
    const float* k_pool_cache,
    const float* q_attn,
    const __half* kv_k,
    const __half* kv_v,
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t n_kv,
    uint32_t head_dim,
    uint32_t indexer_n_heads,
    uint32_t indexer_head_dim,
    uint32_t kpool,
    uint32_t indexer_top_k,
    uint32_t rope_dim,
    float rope_theta,
    float eps,
    float attn_scale,
    uint32_t imm_start_pos,
    const DeviceStepState* state,
    int indirect_pos,
    const uint32_t* batch_pos,
    const uint64_t* batch_k_offsets,
    const uint64_t* batch_v_offsets,
    const uint32_t* batch_slots,
    uint64_t kpool_slot_stride,
    uint32_t max_blocks,
    float* block_scores_scratch,
    int32_t* top_blocks_scratch,
    float* attn_out
) {
    launch_qwen4_qsa_indexer_topk_and_attn_gated(stream, q_idx_in, indexer_q_norm, k_pool_cache,
        q_attn, kv_k, kv_v, n_tok, n_heads, n_kv, head_dim,
        indexer_n_heads, indexer_head_dim, kpool, indexer_top_k,
        rope_dim, rope_theta, eps, attn_scale, imm_start_pos, state, indirect_pos,
        batch_pos, batch_k_offsets, batch_v_offsets, batch_slots, kpool_slot_stride,
        max_blocks, block_scores_scratch, top_blocks_scratch, attn_out, nullptr);
}

void launch_qwen4_router_softmax_topk(
    cudaStream_t stream,
    const float* logits,
    uint32_t n_tok,
    uint32_t n_experts,
    uint32_t top_k,
    int32_t* topk_experts,
    float* topk_weights
) {
    if (n_tok == 0u || n_experts == 0u || top_k == 0u) return;
    loopy_launch_pdl(qwen4_router_softmax_topk_kernel, n_tok, 256, 0, stream,
        logits, n_tok, n_experts, top_k, topk_experts, topk_weights
    );
}

void launch_qwen4_mtp_eh_concat(
    cudaStream_t stream,
    const float* embd,
    const float* h_nextn,
    const float* enorm_w,
    const float* hnorm_w,
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    float eps,
    float* out_concat
) {
    if (n_tok == 0u || hc == 0u || d == 0u) return;
    dim3 grid(hc, n_tok);
    loopy_launch_pdl(qwen4_mtp_eh_concat_kernel, grid, 256, 0, stream,
        embd, h_nextn, enorm_w, hnorm_w, n_tok, hc, d, eps, out_concat
    );
}

int32_t loopy_cuda_qwen4_ple_dilated_conv1d_add_tree3(
    uint64_t stream, uint64_t normed, uint64_t gated, uint64_t conv_w_f16,
    uint64_t ple_conv_state_in, uint64_t ple_conv_state_mid, uint64_t ple_conv_state_a, uint64_t ple_conv_state_b,
    uint32_t channels, uint32_t conv_kernel, uint32_t dilation, uint64_t res_hc
) {
    if (channels == 0u || conv_kernel == 0u) return 0;
    const uint32_t gx = (channels + 255u) / 256u;
    loopy_launch_pdl(
        qwen4_ple_dilated_conv1d_add_tree3_kernel, gx, 256, 0,
        reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(normed)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(gated)),
        reinterpret_cast<const __half*>(static_cast<uintptr_t>(conv_w_f16)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(ple_conv_state_in)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(ple_conv_state_mid)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(ple_conv_state_a)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(ple_conv_state_b)),
        channels, conv_kernel, dilation,
        reinterpret_cast<float*>(static_cast<uintptr_t>(res_hc))
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_gdn_recurrence_k128_tree3(
    uint64_t stream, uint64_t q, uint64_t k, uint64_t v, uint64_t g, uint64_t beta,
    uint64_t ssm_state_in, uint64_t ssm_state_mid, uint64_t ssm_state_a, uint64_t ssm_state_b,
    uint32_t h_k, uint32_t h_v, uint32_t head_v_dim, uint64_t out,
    uint64_t z, uint32_t z_stride, uint32_t z_offset,
    uint64_t ssm_norm, float eps, uint64_t gdn_done
) {
    if (h_k == 0u || h_v == 0u || head_v_dim == 0u) return 0;
    if (gdn_done != 0ULL && head_v_dim > 256u) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    dim3 grid(h_v, (head_v_dim + 7u) / 8u, 1u);
    loopy_launch_pdl(
        qwen4_gdn_recurrence_k128_tree3_kernel, grid, 256, 0,
        reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(q)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(k)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(v)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(g)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(beta)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(ssm_state_in)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(ssm_state_mid)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(ssm_state_a)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(ssm_state_b)),
        h_k, h_v, head_v_dim,
        reinterpret_cast<float*>(static_cast<uintptr_t>(out)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(z)),
        z_stride, z_offset,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(ssm_norm)),
        eps,
        reinterpret_cast<unsigned int*>(static_cast<uintptr_t>(gdn_done))
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_qsa_tree3_commit_kv(
    uint64_t stream, uint64_t descs, uint32_t n_layers,
    uint32_t n_kv, uint32_t head_dim, uint32_t value_dim,
    uint32_t idx_head_dim, uint32_t kpool, uint32_t rope_dim, float rope_theta, float eps,
    uint32_t imm_base_pos, uint64_t state, int32_t indirect_pos,
    uint64_t branch_choice_ptr, uint32_t imm_branch_choice
) {
    if (n_layers == 0u || descs == 0ULL) return 0;
    qwen4_qsa_tree3_commit_kv_kernel<<<dim3(n_layers, 1u), 256u, 0u, reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream))>>>(
        reinterpret_cast<const Qwen4QsaCommitDesc*>(static_cast<uintptr_t>(descs)),
        n_layers, n_kv, head_dim, value_dim, idx_head_dim, kpool, rope_dim, rope_theta, eps,
        imm_base_pos, reinterpret_cast<const DeviceStepState*>(static_cast<uintptr_t>(state)),
        indirect_pos, reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(branch_choice_ptr)),
        imm_branch_choice
    );
    return static_cast<int32_t>(cudaGetLastError());
}

} // extern "C"

// ---------------------------------------------------------------------------
// GPU PLE gather: hashes token n-grams and dequantizes rows of the host-resident
// per_layer_token_embd table, read zero-copy from pinned (cudaHostRegister'd) memory.
//
// params (u64): [ngram_size multipliers][n_heads offsets][n_heads vocab sizes]
// state != nullptr: CUDA-Graph decode mode. n_tok must be 1, the token comes from
// state->cur_tok at state->cur_pos, and the kernel records it into hist[cur_pos].
// state == nullptr: hist[start_pos .. start_pos + n_tok) was uploaded by the host.
// ggml_type: 0 F32, 1 F16, 6 Q5_0, 8 Q8_0.
// ---------------------------------------------------------------------------
__global__ void qwen4_ple_gather_kernel(
    const uint8_t* __restrict__ table,
    int ggml_type,
    uint64_t row_bytes,
    uint64_t n_rows,
    uint32_t head_dim,
    uint32_t n_heads,
    uint32_t heads_per_ngram,
    uint32_t ngram_size,
    uint32_t eos,
    const uint64_t* __restrict__ params,
    uint32_t* hist,
    const DeviceStepState* __restrict__ state,
    uint32_t start_pos,
    uint32_t n_tok,
    float scale,
    float* __restrict__ out,
    const uint32_t* __restrict__ tok_ids,
    int tree3_mode,
    const uint32_t* __restrict__ batch_pos,
    const uint32_t* __restrict__ batch_slots,
    uint64_t hist_slot_stride
) {
    LOOPY_PDL_ENTRY();
    extern __shared__ __align__(16) uint8_t s_ple_row[];
    __shared__ uint64_t s_rowidx;
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (h >= n_heads || t >= n_tok) return;

    if (threadIdx.x == 0u) {
        const bool is_batched = (batch_slots != nullptr && batch_pos != nullptr);
        uint32_t* slot_hist = is_batched
            ? (hist + static_cast<size_t>(loopy_ld_act(&batch_slots[t])) * hist_slot_stride)
            : hist;
        const uint32_t base_pos = is_batched
            ? loopy_ld_act(&batch_pos[t])
            : ((state != nullptr) ? loopy_ld_act(&state->cur_pos) : start_pos);
        const bool is_tree_b = (!is_batched && tree3_mode != 0 && t == 2u);
        const uint32_t pos = is_batched ? base_pos : (is_tree_b ? (base_pos + 1u) : (base_pos + t));
        const uint32_t cur = (tok_ids != nullptr)
            ? loopy_ld_act(&tok_ids[t])
            : ((state != nullptr) ? loopy_ld_act(&state->cur_tok) : loopy_ld_act(&slot_hist[pos]));
        if ((state != nullptr || tok_ids != nullptr) && h == 0u && !is_tree_b) slot_hist[pos] = cur;
        const uint64_t* mult = params;
        const uint64_t* offs = params + ngram_size;
        const uint64_t* vocab = offs + n_heads;
        const uint32_t order = h / heads_per_ngram + 1u;
        uint64_t mixed = static_cast<uint64_t>(cur) * mult[0];
        bool cut = false;
        for (uint32_t s = 1u; s <= order; ++s) {
            uint32_t ctx;
            if (cut || pos < s) {
                cut = true;
                ctx = eos;
            } else {
                uint32_t prev;
                if (is_tree_b) {
                    prev = (s == 1u && tok_ids != nullptr)
                        ? loopy_ld_act(&tok_ids[0])
                        : loopy_ld_act(&slot_hist[pos - s]);
                } else {
                    prev = (!is_batched && tok_ids != nullptr && t >= s)
                        ? loopy_ld_act(&tok_ids[t - s])
                        : loopy_ld_act(&slot_hist[pos - s]);
                }
                if (prev == eos) {
                    cut = true;
                    ctx = eos;
                } else {
                    ctx = prev;
                }
            }
            mixed ^= static_cast<uint64_t>(ctx) * mult[s];
        }
        s_rowidx = (mixed % vocab[h]) + offs[h];
    }
    __syncthreads();

    float* dst = out + (static_cast<size_t>(t) * n_heads + h) * head_dim;
    const uint64_t row = s_rowidx;
    if (row >= n_rows) {
        for (uint32_t e = threadIdx.x; e < head_dim; e += blockDim.x) dst[e] = 0.0f;
        return;
    }

    // Stage the row bytes in SMEM with the widest aligned loads (each one is a PCIe read).
    const uint8_t* src = table + row * row_bytes;
    if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u && (row_bytes & 15u) == 0u) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(s_ple_row);
        for (uint32_t i = threadIdx.x; i < row_bytes / 16u; i += blockDim.x) d4[i] = s4[i];
    } else if ((reinterpret_cast<uintptr_t>(src) & 3u) == 0u && (row_bytes & 3u) == 0u) {
        const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src);
        uint32_t* d4 = reinterpret_cast<uint32_t*>(s_ple_row);
        for (uint32_t i = threadIdx.x; i < row_bytes / 4u; i += blockDim.x) d4[i] = s4[i];
    } else if ((reinterpret_cast<uintptr_t>(src) & 1u) == 0u && (row_bytes & 1u) == 0u) {
        const uint16_t* s2 = reinterpret_cast<const uint16_t*>(src);
        uint16_t* d2 = reinterpret_cast<uint16_t*>(s_ple_row);
        for (uint32_t i = threadIdx.x; i < row_bytes / 2u; i += blockDim.x) d2[i] = s2[i];
    } else {
        for (uint32_t i = threadIdx.x; i < row_bytes; i += blockDim.x) s_ple_row[i] = src[i];
    }
    __syncthreads();

    for (uint32_t e = threadIdx.x; e < head_dim; e += blockDim.x) {
        float v = 0.0f;
        if (ggml_type == 6) {  // Q5_0: half d, u8 qh[4], u8 qs[16]
            const uint8_t* blk = s_ple_row + (e >> 5) * 22u;
            const uint32_t j = e & 31u;
            const float d = __half2float(*reinterpret_cast<const __half*>(blk));
            const uint32_t qh = static_cast<uint32_t>(blk[2]) | (static_cast<uint32_t>(blk[3]) << 8)
                | (static_cast<uint32_t>(blk[4]) << 16) | (static_cast<uint32_t>(blk[5]) << 24);
            int32_t q;
            if (j < 16u) {
                q = static_cast<int32_t>((blk[6 + j] & 0x0Fu) | (((qh >> j) & 1u) << 4));
            } else {
                const uint32_t jj = j - 16u;
                q = static_cast<int32_t>((blk[6 + jj] >> 4) | (((qh >> (jj + 16u)) & 1u) << 4));
            }
            v = static_cast<float>(q - 16) * d;
        } else if (ggml_type == 8) {  // Q8_0: half d, i8 qs[32]
            const uint8_t* blk = s_ple_row + (e >> 5) * 34u;
            const float d = __half2float(*reinterpret_cast<const __half*>(blk));
            v = static_cast<float>(reinterpret_cast<const int8_t*>(blk + 2)[e & 31u]) * d;
        } else if (ggml_type == 1) {
            v = __half2float(reinterpret_cast<const __half*>(s_ple_row)[e]);
        } else {
            v = reinterpret_cast<const float*>(s_ple_row)[e];
        }
        dst[e] = v * scale;
    }
}

static void launch_qwen4_ple_gather_impl(
    cudaStream_t stream,
    const uint8_t* table, int ggml_type, uint64_t row_bytes, uint64_t n_rows,
    uint32_t head_dim, uint32_t n_heads, uint32_t heads_per_ngram, uint32_t ngram_size, uint32_t eos,
    const uint64_t* params, uint32_t* hist, const DeviceStepState* state,
    uint32_t start_pos, uint32_t n_tok, float scale, float* out, const uint32_t* tok_ids,
    int tree3_mode, const uint32_t* batch_pos, const uint32_t* batch_slots, uint64_t hist_slot_stride
) {
    if (n_tok == 0u || n_heads == 0u) return;
    const size_t smem = (static_cast<size_t>(row_bytes) + 15u) & ~static_cast<size_t>(15u);
    loopy_launch_pdl(qwen4_ple_gather_kernel, dim3(n_heads, n_tok), 128, smem, stream,
        table, ggml_type, row_bytes, n_rows, head_dim, n_heads, heads_per_ngram, ngram_size, eos,
        params, hist, state, start_pos, n_tok, scale, out, tok_ids, tree3_mode,
        batch_pos, batch_slots, hist_slot_stride
    );
}

extern "C" void launch_qwen4_ple_gather(
    cudaStream_t stream,
    const uint8_t* table, int ggml_type, uint64_t row_bytes, uint64_t n_rows,
    uint32_t head_dim, uint32_t n_heads, uint32_t heads_per_ngram, uint32_t ngram_size, uint32_t eos,
    const uint64_t* params, uint32_t* hist, const DeviceStepState* state,
    uint32_t start_pos, uint32_t n_tok, float scale, float* out
) {
    launch_qwen4_ple_gather_impl(
        stream, table, ggml_type, row_bytes, n_rows, head_dim, n_heads, heads_per_ngram, ngram_size, eos,
        params, hist, state, start_pos, n_tok, scale, out, nullptr, 0, nullptr, nullptr, 0ULL
    );
}

extern "C" void launch_qwen4_ple_gather_window(
    cudaStream_t stream,
    const uint8_t* table, int ggml_type, uint64_t row_bytes, uint64_t n_rows,
    uint32_t head_dim, uint32_t n_heads, uint32_t heads_per_ngram, uint32_t ngram_size, uint32_t eos,
    const uint64_t* params, uint32_t* hist, const DeviceStepState* state,
    uint32_t start_pos, uint32_t n_tok, float scale, float* out, const uint32_t* tok_ids
) {
    launch_qwen4_ple_gather_impl(
        stream, table, ggml_type, row_bytes, n_rows, head_dim, n_heads, heads_per_ngram, ngram_size, eos,
        params, hist, state, start_pos, n_tok, scale, out, tok_ids, 0, nullptr, nullptr, 0ULL
    );
}

extern "C" void launch_qwen4_ple_gather_tree3(
    cudaStream_t stream,
    const uint8_t* table, int ggml_type, uint64_t row_bytes, uint64_t n_rows,
    uint32_t head_dim, uint32_t n_heads, uint32_t heads_per_ngram, uint32_t ngram_size, uint32_t eos,
    const uint64_t* params, uint32_t* hist, const DeviceStepState* state,
    uint32_t start_pos, float scale, float* out, const uint32_t* tok_ids
) {
    launch_qwen4_ple_gather_impl(
        stream, table, ggml_type, row_bytes, n_rows, head_dim, n_heads, heads_per_ngram, ngram_size, eos,
        params, hist, state, start_pos, 3u, scale, out, tok_ids, 1, nullptr, nullptr, 0ULL
    );
}

extern "C" void launch_qwen4_ple_gather_batched(
    cudaStream_t stream,
    const uint8_t* table, int ggml_type, uint64_t row_bytes, uint64_t n_rows,
    uint32_t head_dim, uint32_t n_heads, uint32_t heads_per_ngram, uint32_t ngram_size, uint32_t eos,
    const uint64_t* params, uint32_t* hist, uint64_t hist_slot_stride,
    const uint32_t* batch_pos, const uint32_t* batch_slots, const uint32_t* tok_ids,
    uint32_t n_tok, float scale, float* out
) {
    launch_qwen4_ple_gather_impl(
        stream, table, ggml_type, row_bytes, n_rows, head_dim, n_heads, heads_per_ngram, ngram_size, eos,
        params, hist, nullptr, 0u, n_tok, scale, out, tok_ids, 0, batch_pos, batch_slots, hist_slot_stride
    );
}

extern "C" int32_t loopy_cuda_qwen4_ple_gate_norm_strided(
    uint64_t stream,
    uint64_t key_raw,
    uint64_t value,
    uint64_t res_hc,
    uint64_t norm_key,
    uint64_t norm_query,
    uint64_t norm_conv,
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    uint32_t kv_tok_stride,
    float eps,
    uint64_t gated_out,
    uint64_t normed_out
) {
    if (n_tok == 0u || hc == 0u || d == 0u) return static_cast<int32_t>(cudaSuccess);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    launch_qwen4_ple_gate_norm_strided(
        st,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(key_raw)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(value)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(res_hc)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(norm_key)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(norm_query)),
        reinterpret_cast<const float*>(static_cast<uintptr_t>(norm_conv)),
        n_tok, hc, d, kv_tok_stride, eps,
        reinterpret_cast<float*>(static_cast<uintptr_t>(gated_out)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(normed_out))
    );
    return static_cast<int32_t>(cudaGetLastError());
}

extern "C" int32_t loopy_cuda_qwen4_ple_gate_norm_conv1d_add(
    uint64_t stream,
    uint64_t key_raw,
    uint64_t value,
    uint64_t res_hc,
    uint64_t norm_key,
    uint64_t norm_query,
    uint64_t norm_conv,
    uint64_t conv_w_f16,
    uint64_t ple_conv_state,
    uint64_t ple_conv_state_mid,
    uint64_t gated_scratch,
    uint64_t normed_scratch,
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    uint32_t conv_kernel,
    uint32_t dilation,
    uint32_t kv_tok_stride,
    float eps
) {
    if (n_tok == 0u || hc == 0u || d == 0u || conv_kernel == 0u) return static_cast<int32_t>(cudaSuccess);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    const float* k_ptr = reinterpret_cast<const float*>(static_cast<uintptr_t>(key_raw));
    const float* v_ptr = reinterpret_cast<const float*>(static_cast<uintptr_t>(value));
    float* r_ptr = reinterpret_cast<float*>(static_cast<uintptr_t>(res_hc));
    const float* nk_ptr = reinterpret_cast<const float*>(static_cast<uintptr_t>(norm_key));
    const float* nq_ptr = reinterpret_cast<const float*>(static_cast<uintptr_t>(norm_query));
    const float* nc_ptr = reinterpret_cast<const float*>(static_cast<uintptr_t>(norm_conv));
    const __half* cw_ptr = reinterpret_cast<const __half*>(static_cast<uintptr_t>(conv_w_f16));
    float* st_ptr = reinterpret_cast<float*>(static_cast<uintptr_t>(ple_conv_state));
    float* mid_ptr = reinterpret_cast<float*>(static_cast<uintptr_t>(ple_conv_state_mid));

    const uint32_t hist = (conv_kernel - 1u) * dilation;
    if ((n_tok == 1u || n_tok == 2u) && d <= 2048u && (d & 3u) == 0u && hist <= 16u && conv_kernel <= 8u && r_ptr != nullptr && st_ptr != nullptr) {
        const size_t smem_bytes = static_cast<size_t>(d) * conv_kernel * sizeof(__half);
        if (n_tok == 1u) {
            loopy_launch_pdl(qwen4_ple_gate_norm_conv1d_add_kernel<1u>, hc, 256, smem_bytes, st,
                k_ptr, v_ptr, r_ptr, nk_ptr, nq_ptr, nc_ptr, cw_ptr, st_ptr, mid_ptr,
                hc, d, conv_kernel, dilation, kv_tok_stride, eps);
        } else {
            loopy_launch_pdl(qwen4_ple_gate_norm_conv1d_add_kernel<2u>, hc, 256, smem_bytes, st,
                k_ptr, v_ptr, r_ptr, nk_ptr, nq_ptr, nc_ptr, cw_ptr, st_ptr, mid_ptr,
                hc, d, conv_kernel, dilation, kv_tok_stride, eps);
        }
        return static_cast<int32_t>(cudaGetLastError());
    }

    float* g_ptr = reinterpret_cast<float*>(static_cast<uintptr_t>(gated_scratch));
    float* n_ptr = reinterpret_cast<float*>(static_cast<uintptr_t>(normed_scratch));
    if (g_ptr == nullptr || n_ptr == nullptr) return static_cast<int32_t>(cudaErrorInvalidValue);
    launch_qwen4_ple_gate_norm_strided(st, k_ptr, v_ptr, r_ptr, nk_ptr, nq_ptr, nc_ptr, n_tok, hc, d, kv_tok_stride, eps, g_ptr, n_ptr);
    launch_qwen4_ple_dilated_conv1d_add_pp(st, n_ptr, g_ptr, cw_ptr, st_ptr, n_tok, hc * d, conv_kernel, dilation, nullptr, 0ull, r_ptr, mid_ptr);
    return static_cast<int32_t>(cudaGetLastError());
}
