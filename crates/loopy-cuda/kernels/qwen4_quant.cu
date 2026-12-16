#include <vector>
#include <cstdio>
#include <cmath>
#include "common.cuh"
#include <cublas_v2.h>
#include <stddef.h>
#include <string.h>
#include <mutex>
#include <atomic>
#include <cstdlib>
#include <type_traits>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

#if defined(CUBLAS_VER_MAJOR) && (CUBLAS_VER_MAJOR > 12 || (CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR >= 5))
#define QWEN4_HAS_CUBLAS_GROUPED_BATCHED 1
#else
#define QWEN4_HAS_CUBLAS_GROUPED_BATCHED 0
#endif

#define QWEN4_MOE_MAX_EXPERTS 256
#define QWEN4_MOE_MAX_PAIRS   16384
#define QWEN4_SMEM_MAX_FLOATS 11520u
#define QWEN4_SMEM_MAX_HALFS  22528u
// Default LOOPY_QWEN4_PX bitmask (see qwen4_px_flags): all three f32-activation paths on.
#ifndef QWEN4_PX_DEFAULT
#define QWEN4_PX_DEFAULT 7
#endif
#define QWEN4_KTILE_FLOATS    512u
#define QWEN4_KTILE_Q8_BLKS   16u
#define QWEN4_KTILE_QK_BLKS   2u

// GPU-built expert grouping plan for Qwen4-35B-A3B (up to 256 experts x 16384 pairs).
// Fits inside the 200704-byte (196 KiB) plan_buf workspace contracted with engine-cuda.
struct Qwen4MoePlan {
    int32_t n_active_experts;
    int32_t total_pairs;
    int32_t active_expert_ids[QWEN4_MOE_MAX_EXPERTS];
    int32_t expert_offsets[QWEN4_MOE_MAX_EXPERTS + 1];
    int32_t pair_token_idx[QWEN4_MOE_MAX_PAIRS];
    int32_t pair_slot_idx[QWEN4_MOE_MAX_PAIRS];
    float   pair_weights[QWEN4_MOE_MAX_PAIRS];
};
static_assert(sizeof(Qwen4MoePlan) <= 200704u, "Qwen4MoePlan exceeds 200704-byte plan_buf contract");

// ---------------------------------------------------------------------------
// Pre-warmed per-device cuBLAS State for Qwen4 Prefill (n_tok > 16, outside capture)
// ---------------------------------------------------------------------------

namespace {

constexpr int kQwen4MaxDevices = 16;

struct Qwen4MoePlanHeaderHost {
    int32_t n_active_experts;
    int32_t total_pairs;
    int32_t active_expert_ids[QWEN4_MOE_MAX_EXPERTS];
    int32_t expert_offsets[QWEN4_MOE_MAX_EXPERTS + 1];
};

static_assert(
    sizeof(Qwen4MoePlanHeaderHost) == offsetof(Qwen4MoePlan, pair_token_idx),
    "Qwen4MoePlanHeaderHost must match prefix of Qwen4MoePlan"
);

struct Qwen4CublasState {
    cublasHandle_t handle = nullptr;
    void* scratch = nullptr;
    size_t scratch_bytes = 0;
    Qwen4MoePlanHeaderHost* h_plan_hdr = nullptr;
    void** h_ptrs = nullptr; // 6 * QWEN4_MOE_MAX_EXPERTS pinned host pointers
};

std::mutex g_qwen4_cublas_mu;
Qwen4CublasState g_qwen4_cublas_states[kQwen4MaxDevices];

inline size_t qwen4_align256(size_t n) {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

inline uint32_t qwen4_min_u32(uint32_t a, uint32_t b) {
    return (a < b) ? a : b;
}

inline size_t qwen4_max_sz(size_t a, size_t b) {
    return (a > b) ? a : b;
}

inline bool qwen4_is_stream_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &status) == cudaSuccess) {
        return status != cudaStreamCaptureStatusNone;
    }
    return false;
}

Qwen4CublasState* qwen4_acquire_cublas_locked(size_t need_bytes, bool need_moe_host) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kQwen4MaxDevices) {
        return nullptr;
    }
    Qwen4CublasState& st = g_qwen4_cublas_states[dev];
    if (st.handle == nullptr) {
        if (cublasCreate(&st.handle) != CUBLAS_STATUS_SUCCESS) {
            st.handle = nullptr;
            return nullptr;
        }
        cublasSetMathMode(st.handle, CUBLAS_DEFAULT_MATH);
    }
    if (need_bytes > st.scratch_bytes) {
        if (st.scratch != nullptr) {
            cudaFree(st.scratch);
            st.scratch = nullptr;
            st.scratch_bytes = 0;
        }
        const size_t alloc_bytes = qwen4_align256(need_bytes);
        if (cudaMalloc(&st.scratch, alloc_bytes) != cudaSuccess) {
            st.scratch = nullptr;
            st.scratch_bytes = 0;
            return nullptr;
        }
        st.scratch_bytes = alloc_bytes;
    }
    if (need_moe_host) {
        if (st.h_plan_hdr == nullptr) {
            if (cudaMallocHost(
                    reinterpret_cast<void**>(&st.h_plan_hdr),
                    sizeof(Qwen4MoePlanHeaderHost)) != cudaSuccess) {
                st.h_plan_hdr = nullptr;
                return nullptr;
            }
        }
        if (st.h_ptrs == nullptr) {
            const size_t ptr_bytes = 6u * QWEN4_MOE_MAX_EXPERTS * sizeof(void*);
            if (cudaMallocHost(reinterpret_cast<void**>(&st.h_ptrs), ptr_bytes) != cudaSuccess) {
                st.h_ptrs = nullptr;
                return nullptr;
            }
        }
    }
    return &st;
}

// Graph-capture-safe scratch lookup: returns preallocated cuBLAS workspace directly when large enough.
inline void* qwen4_get_graph_scratch(cudaStream_t stream, size_t need_bytes) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kQwen4MaxDevices) {
        return nullptr;
    }
    Qwen4CublasState& st = g_qwen4_cublas_states[dev];
    if (st.scratch != nullptr && st.scratch_bytes >= need_bytes) {
        return st.scratch;
    }
    if (qwen4_is_stream_capturing(stream)) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_qwen4_cublas_mu);
    Qwen4CublasState* locked = qwen4_acquire_cublas_locked(need_bytes, false);
    return (locked != nullptr) ? locked->scratch : nullptr;
}

void qwen4_run_grouped_gemm_chunk(
    cublasHandle_t handle,
    int chunk_len,
    int out_dim,
    int k_dim,
    const int* m_arr,
    void** d_A_chunk,
    void** d_B_chunk,
    void** d_C_chunk,
    void* const* h_A_chunk,
    void* const* h_B_chunk,
    void* const* h_C_chunk
) {
#if QWEN4_HAS_CUBLAS_GROUPED_BATCHED
    if (chunk_len > 1 && chunk_len <= 8) {
        cublasOperation_t transa[8];
        cublasOperation_t transb[8];
        int m_cu[8];
        int n_cu[8];
        int k_cu[8];
        int lda[8];
        int ldb[8];
        int ldc[8];
        int grp_sz[8];
        float alphas[8];
        float betas[8];
        for (int i = 0; i < chunk_len; ++i) {
            transa[i] = CUBLAS_OP_T;
            transb[i] = CUBLAS_OP_N;
            m_cu[i] = out_dim;
            n_cu[i] = m_arr[i];
            k_cu[i] = k_dim;
            lda[i] = k_dim;
            ldb[i] = k_dim;
            ldc[i] = out_dim;
            grp_sz[i] = 1;
            alphas[i] = 1.0f;
            betas[i] = 0.0f;
        }
        cublasStatus_t gst = cublasGemmGroupedBatchedEx(
            handle,
            transa, transb,
            m_cu, n_cu, k_cu,
            alphas,
            reinterpret_cast<const void* const*>(d_A_chunk), CUDA_R_16F, lda,
            reinterpret_cast<const void* const*>(d_B_chunk), CUDA_R_16F, ldb,
            betas,
            reinterpret_cast<void* const*>(d_C_chunk), CUDA_R_32F, ldc,
            chunk_len, grp_sz,
            CUBLAS_COMPUTE_32F
        );
        if (gst == CUBLAS_STATUS_SUCCESS) {
            return;
        }
    }
#else
    (void)d_A_chunk;
    (void)d_B_chunk;
    (void)d_C_chunk;
#endif
    const float alpha = 1.0f;
    const float beta = 0.0f;
    for (int i = 0; i < chunk_len; ++i) {
        cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            out_dim, m_arr[i], k_dim,
            &alpha,
            h_A_chunk[i], CUDA_R_16F, k_dim,
            h_B_chunk[i], CUDA_R_16F, k_dim,
            &beta,
            h_C_chunk[i], CUDA_R_32F, out_dim,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Core Device Helpers (Tensor Core MMA, Zero-I2F __byte_perm Q8_0 / Q4_K / BF16)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void qwen4_mma_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

__device__ __forceinline__ float qwen4_silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float qwen4_sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float qwen4_bf16_to_f32(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ uint16_t qwen4_f32_to_bf16_rne(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float qwen4_warp_reduce_sum_width(float v, uint32_t width) {
    if (width >= 32u) v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    if (width >= 16u) v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    if (width >= 8u)  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    if (width >= 4u)  v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    if (width >= 2u)  v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float qwen4_dot_f4(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

// Bit-exact zero-I2F unpack of 4 signed int8s -> two __half2s scaled by 1/128 ([-1.0, +127/128]).
// Uses FP16 exponent 0x4800 (8.0f, ULP = 1/128): (0x4800 | (s ^ 0x80)) - 9.0f == s / 128.0f exact.
// Prevents FP16 overflow in __hfma2 up to |x| = 32,000!
__device__ __forceinline__ void qwen4_s8x4_to_h2_div128(uint32_t q, __half2& d0, __half2& d1) {
    const uint32_t u = q ^ 0x80808080u;
    const __half2 bias = __floats2half2_rn(9.0f, 9.0f);
    Half2U32 w0, w1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    w0.u32 = __byte_perm(u, 0x48484848u, 0x4140u);
    w1.u32 = __byte_perm(u, 0x48484848u, 0x4342u);
#else
    w0.u32 = (u & 0x000000FFu) | ((u & 0x0000FF00u) << 8) | 0x48004800u;
    w1.u32 = ((u >> 16) & 0x000000FFu) | (((u >> 16) & 0x0000FF00u) << 8) | 0x48004800u;
#endif
    d0 = __hsub2(w0.h2, bias);
    d1 = __hsub2(w1.h2, bias);
}

// Bit-exact zero-I2F unpack of 2 signed int8s -> __half2 scaled by d2 (for mma.m16n8k16).
__device__ __forceinline__ uint32_t qwen4_s8x2_to_h2_u32_scaled(uint16_t q16, __half2 d2) {
    const uint32_t u = static_cast<uint32_t>(q16) ^ 0x00008080u;
    Half2U32 w;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    w.u32 = __byte_perm(u, 0x64646464u, 0x4140u);
#else
    w.u32 = (u & 0x00FFu) | ((u & 0xFF00u) << 8) | 0x64006400u;
#endif
    Half2U32 out;
    out.h2 = __hmul2(__hsub2(w.h2, __floats2half2_rn(1152.0f, 1152.0f)), d2);
    return out.u32;
}

// Bit-exact zero-I2F unpack of 4 signed int8s -> uint2 (two __half2s) scaled by d2 (for dequant).
__device__ __forceinline__ uint2 qwen4_s8x4_to_h2u2_scaled(uint32_t q, __half2 d2) {
    const uint32_t u = q ^ 0x80808080u;
    const __half2 bias = __floats2half2_rn(1152.0f, 1152.0f);
    Half2U32 w0, w1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    w0.u32 = __byte_perm(u, 0x64646464u, 0x4140u);
    w1.u32 = __byte_perm(u, 0x64646464u, 0x4342u);
#else
    w0.u32 = (u & 0x000000FFu) | ((u & 0x0000FF00u) << 8) | 0x64006400u;
    w1.u32 = ((u >> 16) & 0x000000FFu) | (((u >> 16) & 0x0000FF00u) << 8) | 0x64006400u;
#endif
    w0.h2 = __hmul2(__hsub2(w0.h2, bias), d2);
    w1.h2 = __hmul2(__hsub2(w1.h2, bias), d2);
    return make_uint2(w0.u32, w1.u32);
}

// Exact FP32-FMA dot of 4 __half2 weights against uint4 (8 __half activations), zero I2F!
__device__ __forceinline__ float qwen4_dot_h2x4_u4(
    __half2 w0, __half2 w1, __half2 w2, __half2 w3, uint4 xv
) {
    Half2U32 x0, x1, x2, x3;
    x0.u32 = xv.x;
    x1.u32 = xv.y;
    x2.u32 = xv.z;
    x3.u32 = xv.w;
    const float2 wf0 = __half22float2(w0), xf0 = __half22float2(x0.h2);
    const float2 wf1 = __half22float2(w1), xf1 = __half22float2(x1.h2);
    const float2 wf2 = __half22float2(w2), xf2 = __half22float2(x2.h2);
    const float2 wf3 = __half22float2(w3), xf3 = __half22float2(x3.h2);
    float acc0 = fmaf(wf0.x, xf0.x, wf0.y * xf0.y);
    float acc1 = fmaf(wf1.x, xf1.x, wf1.y * xf1.y);
    acc0 = fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, acc0));
    acc1 = fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, acc1));
    return acc0 + acc1;
}

// Fast 8-element Q8_0 dot (uint2 = 8 int8s) against uint4 (8 halfs in SMEM), zero I2F.
// Uses identical f16(s * d) weights + FP32 FMA as mma.m16n8k16 & cuBLAS -> 0.000e+00 divergence!
__device__ __forceinline__ float qwen4_dot_q8_x8_h2_u4(uint2 q, __half d_h, uint4 xv) {
    const __half2 d2 = __half2half2(d_h);
    const uint2 a = qwen4_s8x4_to_h2u2_scaled(q.x, d2);
    const uint2 b = qwen4_s8x4_to_h2u2_scaled(q.y, d2);
    Half2U32 w0, w1, w2, w3;
    w0.u32 = a.x;
    w1.u32 = a.y;
    w2.u32 = b.x;
    w3.u32 = b.y;
    return qwen4_dot_h2x4_u4(w0.h2, w1.h2, w2.h2, w3.h2, xv);
}

// Bit-exact zero-I2F unpack of 4 unsigned 4-bit nibbles (low nibble of each byte) -> two __half2s div 16.
// Uses FP16 exponent 0x5400 (64.0f, ULP = 1/16): (0x5400 | n) - 64.0f == n / 16.0f exact.
__device__ __forceinline__ void qwen4_u4x4_to_h2_div16(uint32_t u, __half2& d0, __half2& d1) {
    const __half2 bias = __floats2half2_rn(64.0f, 64.0f);
    Half2U32 w0, w1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    w0.u32 = __byte_perm(u, 0x54545454u, 0x4140u);
    w1.u32 = __byte_perm(u, 0x54545454u, 0x4342u);
#else
    w0.u32 = (u & 0x0000000Fu) | ((u & 0x00000F00u) << 8) | 0x54005400u;
    w1.u32 = ((u >> 16) & 0x0000000Fu) | (((u >> 16) & 0x00000F00u) << 8) | 0x54005400u;
#endif
    d0 = __hsub2(w0.h2, bias);
    d1 = __hsub2(w1.h2, bias);
}

// Zero-I2F dequant of 4 unsigned 4-bit nibbles (low nibble of each byte) -> uint2 of __half2: d * n - m.
__device__ __forceinline__ uint2 qwen4_pack_u4x4_f16(uint32_t word, __half2 d_h2, __half2 neg_m_h2) {
    const __half2 bias = __floats2half2_rn(1024.0f, 1024.0f);
    Half2U32 w0, w1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 500
    w0.u32 = __byte_perm(word, 0x64646464u, 0x4140u);
    w1.u32 = __byte_perm(word, 0x64646464u, 0x4342u);
#else
    w0.u32 = (word & 0x0000000Fu) | ((word & 0x00000F00u) << 8) | 0x64006400u;
    w1.u32 = ((word >> 16) & 0x0000000Fu) | (((word >> 16) & 0x00000F00u) << 8) | 0x64006400u;
#endif
    w0.h2 = __hfma2(d_h2, __hsub2(w0.h2, bias), neg_m_h2);
    w1.h2 = __hfma2(d_h2, __hsub2(w1.h2, bias), neg_m_h2);
    return make_uint2(w0.u32, w1.u32);
}

// Unpack Q4_K scales and mins for 64-element group g in [0..3] from 3 uint32 words.
__device__ __forceinline__ void qwen4_unpack_q4_k_group_scales(
    uint32_t w0,
    uint32_t w1,
    uint32_t w2,
    uint32_t g,
    __half2 dm_h2,
    float& d1,
    float& min1,
    float& d2,
    float& min2
) {
    const float2 dm = __half22float2(dm_h2);
    uint32_t sc0, m0, sc1, m1;
    if (g < 2u) {
        const uint32_t sh = g * 16u;
        sc0 = (w0 >> sh) & 63u;
        m0  = (w1 >> sh) & 63u;
        sc1 = (w0 >> (sh + 8u)) & 63u;
        m1  = (w1 >> (sh + 8u)) & 63u;
    } else {
        const uint32_t sh = (g - 2u) * 16u;
        sc0 = ((w2 >> sh) & 0x0Fu) | (((w0 >> sh) & 0xC0u) >> 2);
        m0  = ((w2 >> (sh + 4u)) & 0x0Fu) | (((w1 >> sh) & 0xC0u) >> 2);
        sc1 = ((w2 >> (sh + 8u)) & 0x0Fu) | (((w0 >> (sh + 8u)) & 0xC0u) >> 2);
        m1  = ((w2 >> (sh + 12u)) & 0x0Fu) | (((w1 >> (sh + 8u)) & 0xC0u) >> 2);
    }
    d1   = dm.x * static_cast<float>(sc0);
    min1 = dm.y * static_cast<float>(m0);
    d2   = dm.x * static_cast<float>(sc1);
    min2 = dm.y * static_cast<float>(m1);
}

// Unpack one half-warp lane (sub_lane in 0..15) of CudaPackedQ4_K into 8 __half2 weights (div16) + scales.
__device__ __forceinline__ void qwen4_unpack_q4_k_halfwarp_h2(
    const uint4* __restrict__ qs_blk8,
    const uint4* __restrict__ sc_dm_blk,
    uint32_t sub_lane,
    __half2 w[8],
    float& d1_x16,
    float& min1,
    float& d2_x16,
    float& min2
) {
    const uint32_t g = sub_lane >> 2;
    const uint4 scdm = __ldg(sc_dm_blk);
    const uint2 qpair = __ldg(&reinterpret_cast<const uint2*>(qs_blk8)[sub_lane]);
    Half2U32 dm;
    dm.u32 = scdm.w;
    float d1, d2;
    qwen4_unpack_q4_k_group_scales(scdm.x, scdm.y, scdm.z, g, dm.h2, d1, min1, d2, min2);
    d1_x16 = d1 * 16.0f;
    d2_x16 = d2 * 16.0f;
    qwen4_u4x4_to_h2_div16(qpair.x & 0x0F0F0F0Fu, w[0], w[1]);
    qwen4_u4x4_to_h2_div16(qpair.y & 0x0F0F0F0Fu, w[2], w[3]);
    qwen4_u4x4_to_h2_div16((qpair.x >> 4) & 0x0F0F0F0Fu, w[4], w[5]);
    qwen4_u4x4_to_h2_div16((qpair.y >> 4) & 0x0F0F0F0Fu, w[6], w[7]);
}

// Sum 8 __halfs packed in uint4 into FP32.
__device__ __forceinline__ float qwen4_sum_h2x4_u4(uint4 xv) {
    Half2U32 x0, x1, x2, x3;
    x0.u32 = xv.x;
    x1.u32 = xv.y;
    x2.u32 = xv.z;
    x3.u32 = xv.w;
    const __half2 s = __hadd2(__hadd2(x0.h2, x1.h2), __hadd2(x2.h2, x3.h2));
    const float2 sf = __half22float2(s);
    return sf.x + sf.y;
}

// Zero-I2F bank-conflict-free partial dot of pre-unpacked Q4_K half-warp weights against uint4 (8 halfs) SMEM.
// Each 256-elem block is 32 uint4s: group g in 0..3 -> lo = g*8 + c, hi = g*8 + 4 + c.
// Check banks for sub_lane 0..7: g=0 c=0..3 -> 0..3 (banks 0..15), g=1 c=0..3 -> 8..11 -> 8%8=0..3?
// Use flip = g & 1 to pick lo vs hi first -> lanes 0..3 hit 0..3 (banks 0..15), lanes 4..7 hit 12..15 (banks 16..31) -> ZERO BANK CONFLICTS!
__device__ __forceinline__ float qwen4_dot_q4_k_unpacked_h2(
    const __half2 w[8],
    float d1_x16,
    float min1,
    float d2_x16,
    float min2,
    const uint4* __restrict__ x_blk32,
    uint32_t sub_lane
) {
    const uint32_t g = sub_lane >> 2;
    const uint32_t c = sub_lane & 3u;
    const uint32_t base = g * 8u + c;
    const uint32_t flip = (g & 1u) << 2; // 0 or 4
    const uint4 va = x_blk32[base + flip];
    const uint4 vb = x_blk32[base + (4u - flip)];
    const uint4 xlo = flip ? vb : va;
    const uint4 xhi = flip ? va : vb;

    const float lo_dot = qwen4_dot_h2x4_u4(w[0], w[1], w[2], w[3], xlo);
    const float lo_sum = qwen4_sum_h2x4_u4(xlo);
    const float hi_dot = qwen4_dot_h2x4_u4(w[4], w[5], w[6], w[7], xhi);
    const float hi_sum = qwen4_sum_h2x4_u4(xhi);

    return fmaf(d1_x16, lo_dot, fmaf(-min1, lo_sum, fmaf(d2_x16, hi_dot, -min2 * hi_sum)));
}

__device__ __forceinline__ float qwen4_dot_q4_k_h2_halfwarp(
    const uint4* __restrict__ qs_blk8,
    const uint4* __restrict__ sc_dm_blk,
    const uint4* __restrict__ x_blk32,
    uint32_t sub_lane
) {
    __half2 w[8];
    float d1_x16, min1, d2_x16, min2;
    qwen4_unpack_q4_k_halfwarp_h2(qs_blk8, sc_dm_blk, sub_lane, w, d1_x16, min1, d2_x16, min2);
    return qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, x_blk32, sub_lane);
}

// Transposed warp all-reduce of N independent sums. Produces bit-identical results to running
// the xor butterfly (offsets 16, 8, 4, 2, 1; own + partner) on each of the N values, but each
// stage hands half of the remaining values to the partner lane, so the shuffle count drops
// from 5 * N to about N. After the call lane `l` holds qwen4_xpose_count<N>() values; value i
// is the reduced sum of original index i + qwen4_xpose_offset<N>(l).
template <uint32_t N>
__device__ __forceinline__ void qwen4_warp_xpose_reduce(float (&v)[N], uint32_t lane) {
#pragma unroll
    for (uint32_t s = 0; s < 5u; ++s) {
        const uint32_t m = 16u >> s;
        const uint32_t c = N >> s;
        if (c >= 2u) {
            const uint32_t h = c >> 1;
            const bool up = (lane & m) != 0u;
#pragma unroll
            for (uint32_t i = 0; i < h; ++i) {
                const float send = up ? v[i] : v[i + h];
                const float keep = up ? v[i + h] : v[i];
                v[i] = keep + __shfl_xor_sync(0xFFFFFFFFu, send, m);
            }
        } else {
            v[0] = v[0] + __shfl_xor_sync(0xFFFFFFFFu, v[0], m);
        }
    }
}

template <uint32_t N>
__host__ __device__ constexpr uint32_t qwen4_xpose_count() {
    return (N >= 32u) ? (N >> 5) : 1u;
}

// Original index offset of the values lane `lane` holds after qwen4_warp_xpose_reduce<N>.
template <uint32_t N>
__device__ __forceinline__ uint32_t qwen4_xpose_offset(uint32_t lane) {
    uint32_t off = 0u;
#pragma unroll
    for (uint32_t s = 0; s < 5u; ++s) {
        const uint32_t m = 16u >> s;
        const uint32_t c = N >> s;
        if (c >= 2u && (lane & m) != 0u) off += c >> 1;
    }
    return off;
}

// True for the one lane among duplicates that should write (N < 32 leaves copies).
template <uint32_t N>
__device__ __forceinline__ bool qwen4_xpose_writer(uint32_t lane) {
    uint32_t dup = 0u;
#pragma unroll
    for (uint32_t s = 0; s < 5u; ++s) {
        if ((N >> s) < 2u) dup |= 16u >> s;
    }
    return (lane & dup) == 0u;
}

// Programmatic dependent launch for the bit-exact 2..16-token Q8_0 GEMM and LM head kernels
// (row-blocked and per-tile): windows of up to LOOPY_QWEN4_NTOK_PDL tokens get it (default 4,
// 0 = never). It speeds up MTP verify (2 tokens) by about 2%, but costs batch8 decode 4% and
// batch16 1%, probably because those kernels run long and the dependents that launch early
// hold SM slots while they wait.
// The kernels start with LOOPY_PDL_ENTRY() either way, so the arithmetic does not change.
static bool qwen4_ntok_pdl_enabled(uint32_t n_tok) {
    static const uint32_t max_tok = [] {
        const char* v = getenv("LOOPY_QWEN4_NTOK_PDL");
        return v == nullptr || v[0] == '\0' ? 4u : static_cast<uint32_t>(atoi(v));
    }();
    return n_tok <= max_tok;
}

static bool qwen4_env_on(const char* name, bool dflt) {
    const char* v = getenv(name);
    if (v == nullptr || v[0] == '\0') return dflt;
    return v[0] != '0';
}

// Row-blocked exact kernels (LOOPY_QWEN4_EXACT_ROWS, default on). LOOPY_QWEN4_EXACT_ROWS_GEMM=0
// and LOOPY_QWEN4_EXACT_ROWS_LMHEAD=0 turn off only the GEMM or only the LM head part.
static bool qwen4_exact_rows_gemm_enabled() {
    static const bool on = qwen4_env_on("LOOPY_QWEN4_EXACT_ROWS", true)
        && qwen4_env_on("LOOPY_QWEN4_EXACT_ROWS_GEMM", true);
    return on;
}
static bool qwen4_exact_rows_lmhead_enabled() {
    static const bool on = qwen4_env_on("LOOPY_QWEN4_EXACT_ROWS", true)
        && qwen4_env_on("LOOPY_QWEN4_EXACT_ROWS_LMHEAD", true);
    return on;
}
// LOOPY_QWEN4_EXACT_ROWS_T2 (default on): run 2-token windows (MTP K=1 verify) with a T=2 token
// tile instead of T=4, so each lane carries half the accumulators. About +1% MTP decode.
static bool qwen4_exact_rows_t2_enabled() {
    static const bool on = qwen4_env_on("LOOPY_QWEN4_EXACT_ROWS_T2", true);
    return on;
}
// LOOPY_QWEN4_EXACT_ROWS_MIN_TOK (default 2): smallest window the row-blocked GEMM takes;
// smaller windows run the per-tile exact kernels.
static uint32_t qwen4_exact_rows_min_tok() {
    static const uint32_t v = [] {
        const char* e = getenv("LOOPY_QWEN4_EXACT_ROWS_MIN_TOK");
        const int n = e ? atoi(e) : 2;
        return static_cast<uint32_t>(n < 2 ? 2 : (n > 17 ? 17 : n));
    }();
    return v;
}

// Cooperative CTA copy of n_floats into __half2 SMEM (2 bytes/elem, 16B-aligned src).
__device__ __forceinline__ void qwen4_load_f32_to_h2_smem_cta(
    const float* __restrict__ src,
    uint32_t n_floats,
    uint2* __restrict__ dst_h2u2
) {
    const uint32_t n4 = n_floats >> 2;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 v = loopy_ld_act(&s4[i]);
        Half2U32 a, b;
        a.h2 = __floats2half2_rn(v.x, v.y);
        b.h2 = __floats2half2_rn(v.z, v.w);
        dst_h2u2[i] = make_uint2(a.u32, b.u32);
    }
}

// ---------------------------------------------------------------------------
// LOOPY_QWEN4_PX: f32-activation, exact-weight dot products for the decode kernels.
// The default path stages activations as f16 and, for Q8_0, rounds q * d to f16 before the
// FP32 FMA. PX keeps activations in f32 and multiplies exact integer weights, applying the
// block scale once per 8-element partial. Bitmask: 1 = dense Q8_0 GEMV + its 2..16-token
// verify twin, 2 = 1..16-token routed MoE + fused shared expert, 4 = Q8_0 LM head (decode
// argmax, verify argmax, logits). Each decode kernel and its verify twin use the same per-output
// arithmetic in PX mode, so speculative verify still reproduces Off bit for bit.
// LOOPY_QWEN4_PX=0 restores the f16-staged kernels.
// ---------------------------------------------------------------------------
// Per-thread override (-1 = none). The batched engine turns PX off while it encodes: its
// sequences don't need the decode / verify bit match, and PX cost it 2 to 3 percent there.
static thread_local int g_qwen4_px_override = -1;

extern "C" int loopy_cuda_qwen4_set_px_override(int flags) {
    const int prev = g_qwen4_px_override;
    g_qwen4_px_override = flags;
    return prev;
}

static int qwen4_px_flags() {
    if (g_qwen4_px_override >= 0) return g_qwen4_px_override;
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("LOOPY_QWEN4_PX");
        cached = (v != nullptr && v[0] != '\0') ? atoi(v) : QWEN4_PX_DEFAULT;
    }
    return cached;
}

__device__ __forceinline__ void qwen4_load_f32_smem_cta(
    const float* __restrict__ src,
    uint32_t n_floats,
    float* __restrict__ dst
) {
    const uint32_t n4 = n_floats >> 2;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
        d4[i] = loopy_ld_act(&s4[i]);
    }
}

// Exact int8 -> f32 for byte `sel & 3` of u = q ^ 0x80808080 (2^23 + b - (2^23 + 128)).
#define QWEN4_PX_S8(u, sel) (__uint_as_float(__byte_perm((u), 0x4B000000u, (sel))) - 8388736.0f)

// Exact f32 values of the 8 int8 weights in q (element order of the Q8_0 block).
__device__ __forceinline__ void qwen4_px_w8(uint2 q, float (&w)[8]) {
    const uint32_t u0 = q.x ^ 0x80808080u;
    const uint32_t u1 = q.y ^ 0x80808080u;
    w[0] = QWEN4_PX_S8(u0, 0x7540u);
    w[1] = QWEN4_PX_S8(u0, 0x7541u);
    w[2] = QWEN4_PX_S8(u0, 0x7542u);
    w[3] = QWEN4_PX_S8(u0, 0x7543u);
    w[4] = QWEN4_PX_S8(u1, 0x7540u);
    w[5] = QWEN4_PX_S8(u1, 0x7541u);
    w[6] = QWEN4_PX_S8(u1, 0x7542u);
    w[7] = QWEN4_PX_S8(u1, 0x7543u);
}

// PX dot of 8 exact weights against 8 f32 activations: two interleaved chains, then a + b.
// Every PX Q8_0 kernel goes through this function (directly or via qwen4_px_dot8), so the
// 1-token kernels and their n_tok twins round identically. __fmul_rn keeps the compiler from
// contracting the first products into the chains.
__device__ __forceinline__ float qwen4_px_dot8_w(const float (&w)[8], float4 x0, float4 x1) {
    float a = __fmul_rn(w[0], x0.x);
    float b = __fmul_rn(w[1], x0.y);
    a = fmaf(w[2], x0.z, a);
    b = fmaf(w[3], x0.w, b);
    a = fmaf(w[4], x1.x, a);
    b = fmaf(w[5], x1.y, b);
    a = fmaf(w[6], x1.z, a);
    b = fmaf(w[7], x1.w, b);
    return __fadd_rn(a, b);
}

// Exact-weight dot of 8 int8 (uint2) against 8 f32 activations. Callers apply the scale.
__device__ __forceinline__ float qwen4_px_dot8(uint2 q, float4 x0, float4 x1) {
    float w[8];
    qwen4_px_w8(q, w);
    return qwen4_px_dot8_w(w, x0, x1);
}

// Stage n_floats (a multiple of 8) of f32 x into SMEM with each 8-float chunk split in halves:
// float4 j (0 or 1) of chunk c goes to dst[j * (n_floats / 8) + c]. Lanes that read consecutive
// chunks then read consecutive float4s (no bank conflicts); the values are unchanged.
__device__ __forceinline__ void qwen4_load_f32_split_smem_cta(
    const float* __restrict__ src,
    uint32_t n_floats,
    float4* __restrict__ dst
) {
    const uint32_t n8 = n_floats >> 3;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    for (uint32_t i = threadIdx.x; i < 2u * n8; i += blockDim.x) {
        dst[(i & 1u) * n8 + (i >> 1)] = loopy_ld_act(&s4[i]);
    }
}

// Exact 4-bit nibble (bits sh..sh+3 of w) -> f32.
__device__ __forceinline__ float qwen4_px_nib(uint32_t w, uint32_t sh) {
    return __uint_as_float(0x4B000000u | ((w >> sh) & 0xFu)) - 8388608.0f;
}

// Unpack 4 low nibbles (bits 0,8,16,24) and 4 high nibbles (bits 4,12,20,28) of `w` into exact
// IEEE-754 f32 values `0.0f..15.0f` via half2 bias 1024.0h (`0x6400`), preserving 0-ULP exactness.
__device__ __forceinline__ void qwen4_px_nib8(
    uint32_t w,
    float (&lo)[4],
    float (&hi)[4]
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
    const uint32_t u_lo = w & 0x0F0F0F0Fu;
    const uint32_t u_hi = (w >> 4) & 0x0F0F0F0Fu;
    Half2U32 h_lo0, h_lo1, h_hi0, h_hi1;
    h_lo0.u32 = __byte_perm(u_lo, 0x64646464u, 0x4140u);
    h_lo1.u32 = __byte_perm(u_lo, 0x64646464u, 0x4342u);
    h_hi0.u32 = __byte_perm(u_hi, 0x64646464u, 0x4140u);
    h_hi1.u32 = __byte_perm(u_hi, 0x64646464u, 0x4342u);
    const __half2 bias = __floats2half2_rn(1024.0f, 1024.0f);
    const float2 l0 = __half22float2(__hsub2(h_lo0.h2, bias));
    const float2 l1 = __half22float2(__hsub2(h_lo1.h2, bias));
    const float2 r0 = __half22float2(__hsub2(h_hi0.h2, bias));
    const float2 r1 = __half22float2(__hsub2(h_hi1.h2, bias));
    lo[0] = l0.x; lo[1] = l0.y; lo[2] = l1.x; lo[3] = l1.y;
    hi[0] = r0.x; hi[1] = r0.y; hi[2] = r1.x; hi[3] = r1.y;
#else
    lo[0] = qwen4_px_nib(w, 0u);  hi[0] = qwen4_px_nib(w, 4u);
    lo[1] = qwen4_px_nib(w, 8u);  hi[1] = qwen4_px_nib(w, 12u);
    lo[2] = qwen4_px_nib(w, 16u); hi[2] = qwen4_px_nib(w, 20u);
    lo[3] = qwen4_px_nib(w, 24u); hi[3] = qwen4_px_nib(w, 28u);
#endif
}

// Unpack 8 nibbles of `w` directly into 4 IEEE half2 values matching sh2 layout.
__device__ __forceinline__ void qwen4_px_nib8_h2(uint32_t w, __half2 (&wh)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
    const uint32_t u_lo = w & 0x0F0F0F0Fu;
    const uint32_t u_hi = (w >> 4) & 0x0F0F0F0Fu;
    Half2U32 h_lo0, h_lo1, h_hi0, h_hi1;
    h_lo0.u32 = __byte_perm(u_lo, 0x64646464u, 0x4140u);
    h_lo1.u32 = __byte_perm(u_lo, 0x64646464u, 0x4342u);
    h_hi0.u32 = __byte_perm(u_hi, 0x64646464u, 0x4140u);
    h_hi1.u32 = __byte_perm(u_hi, 0x64646464u, 0x4342u);
    const __half2 bias = __floats2half2_rn(1024.0f, 1024.0f);
    wh[0] = __hsub2(h_lo0.h2, bias);
    wh[1] = __hsub2(h_lo1.h2, bias);
    wh[2] = __hsub2(h_hi0.h2, bias);
    wh[3] = __hsub2(h_hi1.h2, bias);
#else
    wh[0] = __floats2half2_rn(qwen4_px_nib(w, 0u),  qwen4_px_nib(w, 8u));
    wh[1] = __floats2half2_rn(qwen4_px_nib(w, 16u), qwen4_px_nib(w, 24u));
    wh[2] = __floats2half2_rn(qwen4_px_nib(w, 4u),  qwen4_px_nib(w, 12u));
    wh[3] = __floats2half2_rn(qwen4_px_nib(w, 20u), qwen4_px_nib(w, 28u));
#endif
}

// f32 twin of qwen4_dot_q4_k_h2_halfwarp (same lane -> element mapping): sub_lane covers the
// 8 low-nibble and 8 high-nibble elements of 64-element group g = sub_lane >> 2.
// x_blk = 256 f32 activations of this super-block.
__device__ __forceinline__ float qwen4_px_dot_q4_k_from_xlh(
    uint4 scdm,
    uint2 qp,
    uint32_t g,
    float4 l0,
    float4 l1,
    float4 h0,
    float4 h1,
    float lsum,
    float hsum
) {
    Half2U32 dm;
    dm.u32 = scdm.w;
    float d1, min1, d2, min2;
    qwen4_unpack_q4_k_group_scales(scdm.x, scdm.y, scdm.z, g, dm.h2, d1, min1, d2, min2);
    float wx_lo[4], wx_hi[4], wy_lo[4], wy_hi[4];
    qwen4_px_nib8(qp.x, wx_lo, wx_hi);
    qwen4_px_nib8(qp.y, wy_lo, wy_hi);
    float lo = wx_lo[0] * l0.x;
    float hi = wx_hi[0] * h0.x;
    lo = fmaf(wx_lo[1], l0.y, lo);
    hi = fmaf(wx_hi[1], h0.y, hi);
    lo = fmaf(wx_lo[2], l0.z, lo);
    hi = fmaf(wx_hi[2], h0.z, hi);
    lo = fmaf(wx_lo[3], l0.w, lo);
    hi = fmaf(wx_hi[3], h0.w, hi);
    lo = fmaf(wy_lo[0], l1.x, lo);
    hi = fmaf(wy_hi[0], h1.x, hi);
    lo = fmaf(wy_lo[1], l1.y, lo);
    hi = fmaf(wy_hi[1], h1.y, hi);
    lo = fmaf(wy_lo[2], l1.z, lo);
    hi = fmaf(wy_hi[2], h1.z, hi);
    lo = fmaf(wy_lo[3], l1.w, lo);
    hi = fmaf(wy_hi[3], h1.w, hi);
    return fmaf(d1, lo, fmaf(-min1, lsum, fmaf(d2, hi, -min2 * hsum)));
}

__device__ __forceinline__ float qwen4_px_dot_q4_k_halfwarp_vals(
    uint4 scdm,
    uint2 qp,
    const float* __restrict__ x_blk,
    uint32_t sub_lane
) {
    const uint32_t g = sub_lane >> 2;
    const uint32_t c = sub_lane & 3u;
    const float4* xl = reinterpret_cast<const float4*>(x_blk + g * 64u + c * 8u);
    const float4* xh = reinterpret_cast<const float4*>(x_blk + g * 64u + 32u + c * 8u);
    const float4 l0 = xl[0], l1 = xl[1], h0 = xh[0], h1 = xh[1];
    const float lsum = ((l0.x + l0.y) + (l0.z + l0.w)) + ((l1.x + l1.y) + (l1.z + l1.w));
    const float hsum = ((h0.x + h0.y) + (h0.z + h0.w)) + ((h1.x + h1.y) + (h1.z + h1.w));
    return qwen4_px_dot_q4_k_from_xlh(scdm, qp, g, l0, l1, h0, h1, lsum, hsum);
}

__device__ __forceinline__ float qwen4_px_dot_q4_k_halfwarp(
    const uint4* __restrict__ qs_blk8,
    const uint4* __restrict__ sc_dm_blk,
    const float* __restrict__ x_blk,
    uint32_t sub_lane
) {
    const uint4 scdm = __ldg(sc_dm_blk);
    const uint2 qp = __ldg(&reinterpret_cast<const uint2*>(qs_blk8)[sub_lane]);
    return qwen4_px_dot_q4_k_halfwarp_vals(scdm, qp, x_blk, sub_lane);
}

// XOR swizzle across 8-float4 (128-byte) SMEM bank cycle: zero bank conflicts for
// sequential float4 stores and Q4_K / Q6_K / Q8_0 reads across all 32 warp lanes.
__device__ __forceinline__ uint32_t qwen4_swz_f4(uint32_t i4) {
    return (i4 & ~7u) | ((i4 & 7u) ^ (((i4 >> 3) ^ (i4 >> 4)) & 7u));
}

struct Qwen4Q4KUnpacked {
    float d1, min1, d2, min2;
    float wx_lo[4], wx_hi[4], wy_lo[4], wy_hi[4];
};

__device__ __forceinline__ void qwen4_px_unpack_q4_k_halfwarp(
    uint4 scdm,
    uint2 qp,
    uint32_t sub_lane,
    Qwen4Q4KUnpacked& out
) {
    const uint32_t g = sub_lane >> 2;
    Half2U32 dm;
    dm.u32 = scdm.w;
    qwen4_unpack_q4_k_group_scales(scdm.x, scdm.y, scdm.z, g, dm.h2, out.d1, out.min1, out.d2, out.min2);
    qwen4_px_nib8(qp.x, out.wx_lo, out.wx_hi);
    qwen4_px_nib8(qp.y, out.wy_lo, out.wy_hi);
}

__device__ __forceinline__ float qwen4_px_dot_q4_k_from_regs(
    const Qwen4Q4KUnpacked& w,
    float4 l0,
    float4 l1,
    float4 h0,
    float4 h1
) {
    float lo = w.wx_lo[0] * l0.x;
    float hi = w.wx_hi[0] * h0.x;
    lo = fmaf(w.wx_lo[1], l0.y, lo);
    hi = fmaf(w.wx_hi[1], h0.y, hi);
    lo = fmaf(w.wx_lo[2], l0.z, lo);
    hi = fmaf(w.wx_hi[2], h0.z, hi);
    lo = fmaf(w.wx_lo[3], l0.w, lo);
    hi = fmaf(w.wx_hi[3], h0.w, hi);
    lo = fmaf(w.wy_lo[0], l1.x, lo);
    hi = fmaf(w.wy_hi[0], h1.x, hi);
    lo = fmaf(w.wy_lo[1], l1.y, lo);
    hi = fmaf(w.wy_hi[1], h1.y, hi);
    lo = fmaf(w.wy_lo[2], l1.z, lo);
    hi = fmaf(w.wy_hi[2], h1.z, hi);
    lo = fmaf(w.wy_lo[3], l1.w, lo);
    hi = fmaf(w.wy_hi[3], h1.w, hi);
    const float lsum = ((l0.x + l0.y) + (l0.z + l0.w)) + ((l1.x + l1.y) + (l1.z + l1.w));
    const float hsum = ((h0.x + h0.y) + (h0.z + h0.w)) + ((h1.x + h1.y) + (h1.z + h1.w));
    return fmaf(w.d1, lo, fmaf(-w.min1, lsum, fmaf(w.d2, hi, -w.min2 * hsum)));
}

__device__ __forceinline__ float qwen4_px_dot_q4_k_unpacked_swz(
    const Qwen4Q4KUnpacked& w,
    const float4* __restrict__ s_x_tok,
    uint32_t b_f4_off,
    uint32_t sub_lane
) {
    const uint32_t g = sub_lane >> 2;
    const uint32_t c = sub_lane & 3u;
    const uint32_t base = b_f4_off + g * 16u + c * 2u;
    const float4 l0 = s_x_tok[qwen4_swz_f4(base)];
    const float4 l1 = s_x_tok[qwen4_swz_f4(base + 1u)];
    const float4 h0 = s_x_tok[qwen4_swz_f4(base + 8u)];
    const float4 h1 = s_x_tok[qwen4_swz_f4(base + 9u)];
    return qwen4_px_dot_q4_k_from_regs(w, l0, l1, h0, h1);
}

__device__ __forceinline__ float qwen4_dot_q6_k_unpacked_f32_swz(
    int32_t q1, int32_t q2, int32_t q3, int32_t q4,
    int32_t s0, int32_t s2, int32_t s4, int32_t s6,
    const float4* __restrict__ s_x_tok,
    uint32_t b_f4_off,
    uint32_t sub_lane
) {
    const uint32_t half_idx = sub_lane >> 3;
    const uint32_t k = sub_lane & 7u;
    const uint32_t base = b_f4_off + (half_idx << 5) + k;
    const float4 x0 = s_x_tok[qwen4_swz_f4(base)];
    const float4 x1 = s_x_tok[qwen4_swz_f4(base + 8u)];
    const float4 x2 = s_x_tok[qwen4_swz_f4(base + 16u)];
    const float4 x3 = s_x_tok[qwen4_swz_f4(base + 24u)];
    return fmaf(static_cast<float>(s0), dot_s8x4_f4(q1, x0),
           fmaf(static_cast<float>(s2), dot_s8x4_f4(q2, x1),
           fmaf(static_cast<float>(s4), dot_s8x4_f4(q3, x2),
                static_cast<float>(s6) * dot_s8x4_f4(q4, x3))));
}

// Dual gate+up f32 Q4_K dot from preloaded (sc_dm, qp) registers.
__device__ __forceinline__ void qwen4_px_dot_q4_k_halfwarp_dual_vals(
    uint4 g_scdm,
    uint2 gqp,
    uint4 u_scdm,
    uint2 uqp,
    const float* __restrict__ x_blk,
    uint32_t sub_lane,
    float& g_out,
    float& u_out
) {
    const uint32_t g = sub_lane >> 2;
    const uint32_t c = sub_lane & 3u;

    const float4* xl = reinterpret_cast<const float4*>(x_blk + g * 64u + c * 8u);
    const float4* xh = reinterpret_cast<const float4*>(x_blk + g * 64u + 32u + c * 8u);
    const float4 l0 = xl[0], l1 = xl[1], h0 = xh[0], h1 = xh[1];
    const float lsum = ((l0.x + l0.y) + (l0.z + l0.w)) + ((l1.x + l1.y) + (l1.z + l1.w));
    const float hsum = ((h0.x + h0.y) + (h0.z + h0.w)) + ((h1.x + h1.y) + (h1.z + h1.w));

    Half2U32 gdm;
    gdm.u32 = g_scdm.w;
    float gd1, gmin1, gd2, gmin2;
    qwen4_unpack_q4_k_group_scales(g_scdm.x, g_scdm.y, g_scdm.z, g, gdm.h2, gd1, gmin1, gd2, gmin2);
    float gx_lo[4], gx_hi[4], gy_lo[4], gy_hi[4];
    qwen4_px_nib8(gqp.x, gx_lo, gx_hi);
    qwen4_px_nib8(gqp.y, gy_lo, gy_hi);
    float glo = gx_lo[0] * l0.x;
    float ghi = gx_hi[0] * h0.x;
    glo = fmaf(gx_lo[1], l0.y, glo);
    ghi = fmaf(gx_hi[1], h0.y, ghi);
    glo = fmaf(gx_lo[2], l0.z, glo);
    ghi = fmaf(gx_hi[2], h0.z, ghi);
    glo = fmaf(gx_lo[3], l0.w, glo);
    ghi = fmaf(gx_hi[3], h0.w, ghi);
    glo = fmaf(gy_lo[0], l1.x, glo);
    ghi = fmaf(gy_hi[0], h1.x, ghi);
    glo = fmaf(gy_lo[1], l1.y, glo);
    ghi = fmaf(gy_hi[1], h1.y, ghi);
    glo = fmaf(gy_lo[2], l1.z, glo);
    ghi = fmaf(gy_hi[2], h1.z, ghi);
    glo = fmaf(gy_lo[3], l1.w, glo);
    ghi = fmaf(gy_hi[3], h1.w, ghi);
    g_out = fmaf(gd1, glo, fmaf(-gmin1, lsum, fmaf(gd2, ghi, -gmin2 * hsum)));

    Half2U32 udm;
    udm.u32 = u_scdm.w;
    float ud1, umin1, ud2, umin2;
    qwen4_unpack_q4_k_group_scales(u_scdm.x, u_scdm.y, u_scdm.z, g, udm.h2, ud1, umin1, ud2, umin2);
    float ux_lo[4], ux_hi[4], uy_lo[4], uy_hi[4];
    qwen4_px_nib8(uqp.x, ux_lo, ux_hi);
    qwen4_px_nib8(uqp.y, uy_lo, uy_hi);
    float ulo = ux_lo[0] * l0.x;
    float uhi = ux_hi[0] * h0.x;
    ulo = fmaf(ux_lo[1], l0.y, ulo);
    uhi = fmaf(ux_hi[1], h0.y, uhi);
    ulo = fmaf(ux_lo[2], l0.z, ulo);
    uhi = fmaf(ux_hi[2], h0.z, uhi);
    ulo = fmaf(ux_lo[3], l0.w, ulo);
    uhi = fmaf(ux_hi[3], h0.w, uhi);
    ulo = fmaf(uy_lo[0], l1.x, ulo);
    uhi = fmaf(uy_hi[0], h1.x, uhi);
    ulo = fmaf(uy_lo[1], l1.y, ulo);
    uhi = fmaf(uy_hi[1], h1.y, uhi);
    ulo = fmaf(uy_lo[2], l1.z, ulo);
    uhi = fmaf(uy_hi[2], h1.z, uhi);
    ulo = fmaf(uy_lo[3], l1.w, ulo);
    uhi = fmaf(uy_hi[3], h1.w, uhi);
    u_out = fmaf(ud1, ulo, fmaf(-umin1, lsum, fmaf(ud2, uhi, -umin2 * hsum)));
}

// Dual gate+up f32 Q4_K dot for one half-warp lane: loads x_blk once and computes lsum/hsum once,
// matching two separate qwen4_px_dot_q4_k_halfwarp calls bit-for-bit.
__device__ __forceinline__ void qwen4_px_dot_q4_k_halfwarp_dual(
    const uint4* __restrict__ g_qs8,
    const uint4* __restrict__ g_sc_dm,
    const uint4* __restrict__ u_qs8,
    const uint4* __restrict__ u_sc_dm,
    const float* __restrict__ x_blk,
    uint32_t sub_lane,
    float& g_out,
    float& u_out
) {
    const uint4 g_scdm = __ldg(g_sc_dm);
    const uint2 gqp = __ldg(&reinterpret_cast<const uint2*>(g_qs8)[sub_lane]);
    const uint4 u_scdm = __ldg(u_sc_dm);
    const uint2 uqp = __ldg(&reinterpret_cast<const uint2*>(u_qs8)[sub_lane]);
    qwen4_px_dot_q4_k_halfwarp_dual_vals(g_scdm, gqp, u_scdm, uqp, x_blk, sub_lane, g_out, u_out);
}

// Dual gate+up Q4_K d=2048 (nb=8) row dot using 256-bit global loads across the warp.
__device__ __forceinline__ void qwen4_moe_gate_up_q4_k_nb8_ldg256(
    const uint4* __restrict__ g_qs,
    const uint4* __restrict__ g_sc_dm,
    const uint4* __restrict__ u_qs,
    const uint4* __restrict__ u_sc_dm,
    size_t row_blk,
    const float* __restrict__ x_smem,
    uint32_t lane,
    float& g_out,
    float& u_out
) {
    const uint32_t blk_lane = lane >> 4;
    const uint32_t sub_lane = lane & 15u;
    const uint32_t g = sub_lane >> 2;
    const uint32_t c = sub_lane & 3u;
    const uint32_t src_b = lane >> 2;
    const uint32_t src_g = lane & 3u;
    const Qwen4U32x8 gq = qwen4_ldg256_u2x4(&g_qs[(row_blk + src_b) * 8u + src_g * 2u]);
    const Qwen4U32x8 uq = qwen4_ldg256_u2x4(&u_qs[(row_blk + src_b) * 8u + src_g * 2u]);
    uint4 g_sc_row = make_uint4(0u, 0u, 0u, 0u);
    uint4 u_sc_row = make_uint4(0u, 0u, 0u, 0u);
    if (lane < 8u) {
        g_sc_row = __ldg(&g_sc_dm[row_blk + lane]);
        u_sc_row = __ldg(&u_sc_dm[row_blk + lane]);
    }
    float acc_g = 0.0f;
    float acc_u = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t b = blk_lane + k * 2u;
        const uint32_t src_lane = b * 4u + g;
        const uint4 g_scdm = make_uint4(
            __shfl_sync(0xffffffffu, g_sc_row.x, b),
            __shfl_sync(0xffffffffu, g_sc_row.y, b),
            __shfl_sync(0xffffffffu, g_sc_row.z, b),
            __shfl_sync(0xffffffffu, g_sc_row.w, b));
        const uint4 u_scdm = make_uint4(
            __shfl_sync(0xffffffffu, u_sc_row.x, b),
            __shfl_sync(0xffffffffu, u_sc_row.y, b),
            __shfl_sync(0xffffffffu, u_sc_row.z, b),
            __shfl_sync(0xffffffffu, u_sc_row.w, b));
        const uint2 g0 = make_uint2(__shfl_sync(0xffffffffu, gq.u[0].x, src_lane), __shfl_sync(0xffffffffu, gq.u[0].y, src_lane));
        const uint2 g1 = make_uint2(__shfl_sync(0xffffffffu, gq.u[1].x, src_lane), __shfl_sync(0xffffffffu, gq.u[1].y, src_lane));
        const uint2 g2 = make_uint2(__shfl_sync(0xffffffffu, gq.u[2].x, src_lane), __shfl_sync(0xffffffffu, gq.u[2].y, src_lane));
        const uint2 g3 = make_uint2(__shfl_sync(0xffffffffu, gq.u[3].x, src_lane), __shfl_sync(0xffffffffu, gq.u[3].y, src_lane));
        const uint2 gqp = (c == 0u) ? g0 : ((c == 1u) ? g1 : ((c == 2u) ? g2 : g3));
        const uint2 u0 = make_uint2(__shfl_sync(0xffffffffu, uq.u[0].x, src_lane), __shfl_sync(0xffffffffu, uq.u[0].y, src_lane));
        const uint2 u1 = make_uint2(__shfl_sync(0xffffffffu, uq.u[1].x, src_lane), __shfl_sync(0xffffffffu, uq.u[1].y, src_lane));
        const uint2 u2 = make_uint2(__shfl_sync(0xffffffffu, uq.u[2].x, src_lane), __shfl_sync(0xffffffffu, uq.u[2].y, src_lane));
        const uint2 u3 = make_uint2(__shfl_sync(0xffffffffu, uq.u[3].x, src_lane), __shfl_sync(0xffffffffu, uq.u[3].y, src_lane));
        const uint2 uqp = (c == 0u) ? u0 : ((c == 1u) ? u1 : ((c == 2u) ? u2 : u3));
        float dg = 0.0f, du = 0.0f;
        qwen4_px_dot_q4_k_halfwarp_dual_vals(
            g_scdm, gqp, u_scdm, uqp, x_smem + b * 256u, sub_lane, dg, du);
        acc_g += dg;
        acc_u += du;
    }
    g_out = warp_reduce_sum(acc_g);
    u_out = warp_reduce_sum(acc_u);
}

static inline int qwen4_moe_q4k_direct_mode() {
    static const int v = [] {
        const char* e = getenv("LOOPY_QWEN4_MOE_Q4K_DIRECT");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 0;
    }();
    return v;
}

// Zero-shuffle direct LDG256 Gate+Up Q4_K d=2048 (nb=8) row dot:
// lane (0..31) directly handles super-block src_b=(lane>>2) and 64-elem group src_g=(lane&3),
// keeping all 4 uint2 weight chunks in registers and reducing once per lane after the c=0..3 loop.
__device__ __forceinline__ void qwen4_moe_gate_up_q4_k_nb8_direct_ldg256(
    const uint4* __restrict__ g_qs,
    const uint4* __restrict__ g_sc_dm,
    const uint4* __restrict__ u_qs,
    const uint4* __restrict__ u_sc_dm,
    size_t row_blk,
    const float* __restrict__ x_smem,
    uint32_t lane,
    float& g_out,
    float& u_out
) {
    const uint32_t src_b = lane >> 2;
    const uint32_t src_g = lane & 3u;
    const Qwen4U32x8 gq = qwen4_ldg256_u2x4(&g_qs[(row_blk + src_b) * 8u + src_g * 2u]);
    const Qwen4U32x8 uq = qwen4_ldg256_u2x4(&u_qs[(row_blk + src_b) * 8u + src_g * 2u]);
    uint4 g_sc_row = make_uint4(0u, 0u, 0u, 0u);
    uint4 u_sc_row = make_uint4(0u, 0u, 0u, 0u);
    if (lane < 8u) {
        g_sc_row = __ldg(&g_sc_dm[row_blk + lane]);
        u_sc_row = __ldg(&u_sc_dm[row_blk + lane]);
    }
    const uint4 g_scdm = make_uint4(
        __shfl_sync(0xffffffffu, g_sc_row.x, src_b),
        __shfl_sync(0xffffffffu, g_sc_row.y, src_b),
        __shfl_sync(0xffffffffu, g_sc_row.z, src_b),
        __shfl_sync(0xffffffffu, g_sc_row.w, src_b));
    const uint4 u_scdm = make_uint4(
        __shfl_sync(0xffffffffu, u_sc_row.x, src_b),
        __shfl_sync(0xffffffffu, u_sc_row.y, src_b),
        __shfl_sync(0xffffffffu, u_sc_row.z, src_b),
        __shfl_sync(0xffffffffu, u_sc_row.w, src_b));

    Half2U32 gdm, udm;
    gdm.u32 = g_scdm.w;
    udm.u32 = u_scdm.w;
    float gd1, gmin1, gd2, gmin2;
    float ud1, umin1, ud2, umin2;
    qwen4_unpack_q4_k_group_scales(g_scdm.x, g_scdm.y, g_scdm.z, src_g, gdm.h2, gd1, gmin1, gd2, gmin2);
    qwen4_unpack_q4_k_group_scales(u_scdm.x, u_scdm.y, u_scdm.z, src_g, udm.h2, ud1, umin1, ud2, umin2);

    const float* x_grp = x_smem + src_b * 256u + src_g * 64u;
    float glo = 0.0f, ghi = 0.0f, ulo = 0.0f, uhi = 0.0f, lsum = 0.0f, hsum = 0.0f;
#pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        const float4* xl = reinterpret_cast<const float4*>(x_grp + c * 8u);
        const float4* xh = reinterpret_cast<const float4*>(x_grp + 32u + c * 8u);
        const float4 l0 = xl[0], l1 = xl[1], h0 = xh[0], h1 = xh[1];
        lsum += ((l0.x + l0.y) + (l0.z + l0.w)) + ((l1.x + l1.y) + (l1.z + l1.w));
        hsum += ((h0.x + h0.y) + (h0.z + h0.w)) + ((h1.x + h1.y) + (h1.z + h1.w));

        const uint2 gqp = gq.u[c];
        float wx_lo[4], wx_hi[4], wy_lo[4], wy_hi[4];
        qwen4_px_nib8(gqp.x, wx_lo, wx_hi);
        qwen4_px_nib8(gqp.y, wy_lo, wy_hi);
        glo = fmaf(wx_lo[0], l0.x, fmaf(wx_lo[1], l0.y, fmaf(wx_lo[2], l0.z, fmaf(wx_lo[3], l0.w,
              fmaf(wy_lo[0], l1.x, fmaf(wy_lo[1], l1.y, fmaf(wy_lo[2], l1.z, fmaf(wy_lo[3], l1.w, glo))))))));
        ghi = fmaf(wx_hi[0], h0.x, fmaf(wx_hi[1], h0.y, fmaf(wx_hi[2], h0.z, fmaf(wx_hi[3], h0.w,
              fmaf(wy_hi[0], h1.x, fmaf(wy_hi[1], h1.y, fmaf(wy_hi[2], h1.z, fmaf(wy_hi[3], h1.w, ghi))))))));

        const uint2 uqp = uq.u[c];
        qwen4_px_nib8(uqp.x, wx_lo, wx_hi);
        qwen4_px_nib8(uqp.y, wy_lo, wy_hi);
        ulo = fmaf(wx_lo[0], l0.x, fmaf(wx_lo[1], l0.y, fmaf(wx_lo[2], l0.z, fmaf(wx_lo[3], l0.w,
              fmaf(wy_lo[0], l1.x, fmaf(wy_lo[1], l1.y, fmaf(wy_lo[2], l1.z, fmaf(wy_lo[3], l1.w, ulo))))))));
        uhi = fmaf(wx_hi[0], h0.x, fmaf(wx_hi[1], h0.y, fmaf(wx_hi[2], h0.z, fmaf(wx_hi[3], h0.w,
              fmaf(wy_hi[0], h1.x, fmaf(wy_hi[1], h1.y, fmaf(wy_hi[2], h1.z, fmaf(wy_hi[3], h1.w, uhi))))))));
    }
    const float acc_g = fmaf(gd1, glo, fmaf(-gmin1, lsum, fmaf(gd2, ghi, -gmin2 * hsum)));
    const float acc_u = fmaf(ud1, ulo, fmaf(-umin1, lsum, fmaf(ud2, uhi, -umin2 * hsum)));
    g_out = warp_reduce_sum(acc_g);
    u_out = warp_reduce_sum(acc_u);
}

// Single-pass direct LDG256 Q4_K MoE Down for top_k=8, moe_ff=512 (total_sb = 16 superblocks).
// Maps 64 threads/row as (flat = row_tid >> 2) in 0..15 and (g = row_tid & 3) in 0..3:
// one 256-bit weight load + 4 SMEM dots per thread, zero superblock serial loop.
__device__ __forceinline__ float qwen4_moe_down_q4_k_direct_ldg256(
    uint32_t r,
    uint32_t row_tid,
    uint32_t n_experts,
    uint32_t d,
    const int32_t s_exp[16],
    const float s_w[16],
    const float* __restrict__ rt_sm,
    const void* down_p0,
    const void* down_p1
) {
    const uint32_t flat = row_tid >> 2;
    const uint32_t g = row_tid & 3u;
    const uint32_t slot = flat >> 1;
    const uint32_t b = flat & 1u;
    const int32_t exp_id = s_exp[slot];
    if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) return 0.0f;

    const float w_s = s_w[slot];
    const size_t gi = (static_cast<size_t>(exp_id) * d + r) * 2u + b;
    const uint4* qs = reinterpret_cast<const uint4*>(down_p0);
    const uint4* sc_dm = reinterpret_cast<const uint4*>(down_p1);
    const uint4 scdm = __ldg(&sc_dm[gi]);
    const Qwen4U32x8 qp4 = qwen4_ldg256_u2x4(&qs[gi * 8u + g * 2u]);

    Half2U32 dm;
    dm.u32 = scdm.w;
    float d1, min1, d2, min2;
    qwen4_unpack_q4_k_group_scales(scdm.x, scdm.y, scdm.z, g, dm.h2, d1, min1, d2, min2);

    const float* x_grp = rt_sm + (static_cast<size_t>(slot) * 2u + b) * 256u + g * 64u;
    float lo = 0.0f, hi = 0.0f, lsum = 0.0f, hsum = 0.0f;
#pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        const float4* xl = reinterpret_cast<const float4*>(x_grp + c * 8u);
        const float4* xh = reinterpret_cast<const float4*>(x_grp + 32u + c * 8u);
        const float4 l0 = xl[0], l1 = xl[1], h0 = xh[0], h1 = xh[1];
        lsum += ((l0.x + l0.y) + (l0.z + l0.w)) + ((l1.x + l1.y) + (l1.z + l1.w));
        hsum += ((h0.x + h0.y) + (h0.z + h0.w)) + ((h1.x + h1.y) + (h1.z + h1.w));
        const uint2 qp = qp4.u[c];
        float wx_lo[4], wx_hi[4], wy_lo[4], wy_hi[4];
        qwen4_px_nib8(qp.x, wx_lo, wx_hi);
        qwen4_px_nib8(qp.y, wy_lo, wy_hi);
        lo = fmaf(wx_lo[0], l0.x, fmaf(wx_lo[1], l0.y, fmaf(wx_lo[2], l0.z, fmaf(wx_lo[3], l0.w,
             fmaf(wy_lo[0], l1.x, fmaf(wy_lo[1], l1.y, fmaf(wy_lo[2], l1.z, fmaf(wy_lo[3], l1.w, lo))))))));
        hi = fmaf(wx_hi[0], h0.x, fmaf(wx_hi[1], h0.y, fmaf(wx_hi[2], h0.z, fmaf(wx_hi[3], h0.w,
             fmaf(wy_hi[0], h1.x, fmaf(wy_hi[1], h1.y, fmaf(wy_hi[2], h1.z, fmaf(wy_hi[3], h1.w, hi))))))));
    }
    const float v = fmaf(d1, lo, fmaf(-min1, lsum, fmaf(d2, hi, -min2 * hsum)));
    return w_s * v;
}

// Cooperative CTA load of tc tokens x tile_f4 float4s starting at k_off4 into FP32 SMEM.
__device__ __forceinline__ void qwen4_load_ktile_f4_cta(
    const float4* __restrict__ x_base4,
    uint32_t stride_f4,
    uint32_t k_off4,
    uint32_t tile_f4,
    uint32_t tc,
    float4* __restrict__ dst_smem4
) {
    const uint32_t total = tc * tile_f4;
    for (uint32_t idx = threadIdx.x; idx < total; idx += blockDim.x) {
        const uint32_t ti = idx / tile_f4;
        const uint32_t col = idx - ti * tile_f4;
        dst_smem4[idx] = loopy_ld_act(&x_base4[static_cast<size_t>(ti) * stride_f4 + k_off4 + col]);
    }
}

// Cooperative CTA load of tc tokens x tile_f4 float4s starting at k_off4 into __half2 (uint2) SMEM.
__device__ __forceinline__ void qwen4_load_ktile_h2_cta(
    const float4* __restrict__ x_base4,
    uint32_t stride_f4,
    uint32_t k_off4,
    uint32_t tile_f4,
    uint32_t tc,
    uint2* __restrict__ dst_smem2
) {
    const uint32_t total = tc * tile_f4;
    for (uint32_t idx = threadIdx.x; idx < total; idx += blockDim.x) {
        const uint32_t ti = idx / tile_f4;
        const uint32_t col = idx - ti * tile_f4;
        const float4 v = loopy_ld_act(&x_base4[static_cast<size_t>(ti) * stride_f4 + k_off4 + col]);
        Half2U32 a, b;
        a.h2 = __floats2half2_rn(v.x, v.y);
        b.h2 = __floats2half2_rn(v.z, v.w);
        dst_smem2[idx] = make_uint2(a.u32, b.u32);
    }
}

// ---------------------------------------------------------------------------
// 1. Repack Kernels: Raw GGML Q8_0 & Q4_K -> CudaPacked SOA
// ---------------------------------------------------------------------------

__global__ void qwen4_repack_q8_0_raw_to_cuda_kernel(
    const uint8_t* __restrict__ raw_src,
    uint4* __restrict__ dst_qs,
    __half* __restrict__ dst_scales,
    uint32_t n_rows,
    uint32_t n_blocks,
    uint32_t dst_row_offset
) {
    const size_t total_blocks = static_cast<size_t>(n_rows) * n_blocks;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_blocks) return;

    const size_t row = idx / n_blocks;
    const size_t b = idx - row * n_blocks;
    const uint8_t* src = raw_src + idx * 34u;

    __half dh;
    uint4 q0, q1;
    memcpy(&dh, src, 2u);
    memcpy(&q0, src + 2u, 16u);
    memcpy(&q1, src + 18u, 16u);

    const size_t dst_blk = (static_cast<size_t>(dst_row_offset) + row) * n_blocks + b;
    dst_scales[dst_blk] = dh;
    dst_qs[dst_blk * 2u] = q0;
    dst_qs[dst_blk * 2u + 1u] = q1;
}

__global__ void qwen4_repack_q4_k_raw_to_cuda_kernel(
    const uint8_t* __restrict__ raw_src,
    uint4* __restrict__ dst_qs,
    uint32_t* __restrict__ dst_scales,
    __half2* __restrict__ dst_dm,
    uint32_t n_rows,
    uint32_t n_blocks,
    uint32_t dst_row_offset
) {
    const size_t total_blocks = static_cast<size_t>(n_rows) * n_blocks;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_blocks) return;

    const size_t row = idx / n_blocks;
    const size_t b = idx - row * n_blocks;
    const uint8_t* src = raw_src + idx * 144u;

    uint32_t dm_u32, sc0, sc1, sc2;
    memcpy(&dm_u32, src, 4u);
    memcpy(&sc0, src + 4u, 4u);
    memcpy(&sc1, src + 8u, 4u);
    memcpy(&sc2, src + 12u, 4u);

    const size_t dst_blk = (static_cast<size_t>(dst_row_offset) + row) * n_blocks + b;
    (void)dst_dm;
    reinterpret_cast<uint4*>(dst_scales)[dst_blk] = make_uint4(sc0, sc1, sc2, dm_u32);

    uint4* q_dst = dst_qs + dst_blk * 8u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint4 qv;
        memcpy(&qv, src + 16u + i * 16u, 16u);
        q_dst[i] = qv;
    }
}

// ---------------------------------------------------------------------------
// 2. Fast Zero-I2F Dequantization & Cast Kernels for cuBLAS Prefill (n_tok > 16)
// ---------------------------------------------------------------------------

__global__ void qwen4_cast_f32_to_f16_kernel(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    size_t count
) {
    const size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t base = idx4 * 4u;
    if (base + 3u < count) {
        const float4 v = loopy_ld_act(&reinterpret_cast<const float4*>(src)[idx4]);
        Half2U32 h0, h1;
        h0.h2 = __floats2half2_rn(v.x, v.y);
        h1.h2 = __floats2half2_rn(v.z, v.w);
        reinterpret_cast<uint2*>(dst)[idx4] = make_uint2(h0.u32, h1.u32);
    } else {
        for (size_t i = base; i < count; ++i) {
            dst[i] = __float2half_rn(loopy_ld_act(&src[i]));
        }
    }
}

__global__ void qwen4_cast_f32_to_bf16_kernel(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    size_t count
) {
    const size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t base = idx4 * 4u;
    if (base + 3u < count) {
        const float4 v = loopy_ld_act(&reinterpret_cast<const float4*>(src)[idx4]);
        const uint32_t p0 = static_cast<uint32_t>(qwen4_f32_to_bf16_rne(v.x))
                          | (static_cast<uint32_t>(qwen4_f32_to_bf16_rne(v.y)) << 16);
        const uint32_t p1 = static_cast<uint32_t>(qwen4_f32_to_bf16_rne(v.z))
                          | (static_cast<uint32_t>(qwen4_f32_to_bf16_rne(v.w)) << 16);
        reinterpret_cast<uint2*>(dst)[idx4] = make_uint2(p0, p1);
    } else {
        for (size_t i = base; i < count; ++i) {
            dst[i] = qwen4_f32_to_bf16_rne(loopy_ld_act(&src[i]));
        }
    }
}

// 1 thread per uint4 (16 int8s -> 16 __halfs = 2 uint4s), ZERO I2F via __byte_perm.
__global__ void qwen4_dequant_q8_0_to_f16_kernel(
    const uint4* __restrict__ qs,
    const __half* __restrict__ scales,
    uint4* __restrict__ dst_u4,
    size_t total_u4
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_u4) return;
    const size_t blk = idx >> 1;
    const __half2 d2 = __half2half2(__ldg(&scales[blk]));
    const uint4 q = __ldg(&qs[idx]);
    const uint2 a = qwen4_s8x4_to_h2u2_scaled(q.x, d2);
    const uint2 b = qwen4_s8x4_to_h2u2_scaled(q.y, d2);
    const uint2 c = qwen4_s8x4_to_h2u2_scaled(q.z, d2);
    const uint2 e = qwen4_s8x4_to_h2u2_scaled(q.w, d2);
    dst_u4[idx * 2u]      = make_uint4(a.x, a.y, b.x, b.y);
    dst_u4[idx * 2u + 1u] = make_uint4(c.x, c.y, e.x, e.y);
}

// 1 thread per uint32 word (8 nibbles -> 8 __halfs = 1 uint4), ZERO I2F via lop3.
__global__ void qwen4_dequant_q4_0_to_f16_kernel(
    const uint32_t* __restrict__ qs_u32,
    const __half* __restrict__ scales,
    uint4* __restrict__ dst_u4,
    size_t total_words
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_words) return;
    const size_t blk = idx >> 2;
    const uint32_t word = __ldg(&qs_u32[idx]);
    const __half2 d2 = __half2half2(__ldg(&scales[blk]));
    Half2U32 h0, h1, h2, h3;
    h0.h2 = __hmul2(lop3_unpack_q4_pair_bias(word), d2);
    h1.h2 = __hmul2(lop3_unpack_q4_pair_bias(word >> 4), d2);
    h2.h2 = __hmul2(lop3_unpack_q4_pair_bias(word >> 8), d2);
    h3.h2 = __hmul2(lop3_unpack_q4_pair_bias(word >> 12), d2);
    dst_u4[idx] = make_uint4(h0.u32, h1.u32, h2.u32, h3.u32);
}

// 16 threads per Q4_K super-block (256 elems -> 32 uint4s), ZERO I2F via __byte_perm + __hfma2.
__global__ void qwen4_dequant_q4_k_to_f16_kernel(
    const uint4* __restrict__ qs,
    const uint32_t* __restrict__ scales,
    const __half2* __restrict__ dm,
    uint4* __restrict__ dst_u4,
    size_t total_blocks
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t blk = tid >> 4;
    if (blk >= total_blocks) return;
    const uint32_t sub_lane = static_cast<uint32_t>(tid & 15u);
    const uint32_t g = sub_lane >> 2;
    const uint32_t c = sub_lane & 3u;

    (void)dm;
    const uint4 scdm = __ldg(reinterpret_cast<const uint4*>(scales) + blk);
    const uint2 qpair = __ldg(&reinterpret_cast<const uint2*>(qs + blk * 8u)[sub_lane]);
    Half2U32 dm_u;
    dm_u.u32 = scdm.w;
    float d1, min1, d2, min2;
    qwen4_unpack_q4_k_group_scales(
        scdm.x, scdm.y, scdm.z, g, dm_u.h2, d1, min1, d2, min2
    );
    const __half2 d1_h2 = __floats2half2_rn(d1, d1);
    const __half2 nm1_h2 = __floats2half2_rn(-min1, -min1);
    const __half2 d2_h2 = __floats2half2_rn(d2, d2);
    const __half2 nm2_h2 = __floats2half2_rn(-min2, -min2);

    const uint2 lo0 = qwen4_pack_u4x4_f16(qpair.x & 0x0F0F0F0Fu, d1_h2, nm1_h2);
    const uint2 lo1 = qwen4_pack_u4x4_f16(qpair.y & 0x0F0F0F0Fu, d1_h2, nm1_h2);
    const uint2 hi0 = qwen4_pack_u4x4_f16((qpair.x >> 4) & 0x0F0F0F0Fu, d2_h2, nm2_h2);
    const uint2 hi1 = qwen4_pack_u4x4_f16((qpair.y >> 4) & 0x0F0F0F0Fu, d2_h2, nm2_h2);

    const size_t base = blk * 32u + static_cast<size_t>(g) * 8u + c;
    dst_u4[base]      = make_uint4(lo0.x, lo0.y, lo1.x, lo1.y);
    dst_u4[base + 4u] = make_uint4(hi0.x, hi0.y, hi1.x, hi1.y);
}

// 16 threads per Q6_K super-block (256 elems -> 64 uint2s), ZERO I2F via __byte_perm + __hmul2.
__global__ void qwen4_dequant_q6_k_to_f16_kernel(
    const uint8_t* __restrict__ ql,
    const uint8_t* __restrict__ qh,
    const int8_t* __restrict__ scales,
    const __half* __restrict__ d_arr,
    uint2* __restrict__ dst_u2,
    size_t total_blocks
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t blk = tid >> 4;
    if (blk >= total_blocks) return;
    const uint32_t sub_lane = static_cast<uint32_t>(tid & 15u);
    const uint32_t half_idx = sub_lane >> 3;
    const uint32_t k = sub_lane & 7u;

    __half2 w[8];
    float s0, s2, s4, s6;
    unpack_q6_k_halfwarp_h2(
        ql + blk * 128u, qh + blk * 64u, scales + blk * 16u,
        sub_lane, w, s0, s2, s4, s6
    );
    const float d = __half2float(__ldg(&d_arr[blk]));
    const __half2 ds0 = __floats2half2_rn(d * s0, d * s0);
    const __half2 ds2 = __floats2half2_rn(d * s2, d * s2);
    const __half2 ds4 = __floats2half2_rn(d * s4, d * s4);
    const __half2 ds6 = __floats2half2_rn(d * s6, d * s6);

    Half2U32 a, b;
    const size_t base = blk * 64u + static_cast<size_t>(half_idx) * 32u + k;
    a.h2 = __hmul2(w[0], ds0); b.h2 = __hmul2(w[1], ds0); dst_u2[base]       = make_uint2(a.u32, b.u32);
    a.h2 = __hmul2(w[2], ds2); b.h2 = __hmul2(w[3], ds2); dst_u2[base + 8u]  = make_uint2(a.u32, b.u32);
    a.h2 = __hmul2(w[4], ds4); b.h2 = __hmul2(w[5], ds4); dst_u2[base + 16u] = make_uint2(a.u32, b.u32);
    a.h2 = __hmul2(w[6], ds6); b.h2 = __hmul2(w[7], ds6); dst_u2[base + 24u] = make_uint2(a.u32, b.u32);
}

// ---------------------------------------------------------------------------
// 3. Q8_0 Embedding Lookup (NO sqrt(d) scaling) & Q8_0 LM Head (Zero-I2F + Tensor Core)
// ---------------------------------------------------------------------------

__global__ void qwen4_embed_lookup_q8_0_kernel(
    const uint4* __restrict__ embd_qs,
    const __half* __restrict__ embd_scales,
    uint32_t vocab_size,
    uint32_t d,
    const uint32_t* __restrict__ tok_ids,
    const DeviceStepState* __restrict__ state,
    uint32_t imm_tok_id,
    int indirect,
    float* __restrict__ out,
    uint32_t hc_count,
    float* __restrict__ res_hc
) {
    LOOPY_PDL_ENTRY();
    const uint32_t tok_idx = blockIdx.y;
    const uint32_t tok_id = indirect
        ? loopy_ld_act(&state->cur_tok)
        : ((tok_ids != nullptr) ? loopy_ld_act(&tok_ids[tok_idx]) : imm_tok_id);
    if (tok_id >= vocab_size) return;

    const uint32_t n_blocks = d / 32u;
    const uint32_t blk_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t b = blk_idx >> 3;
    const uint32_t sub = blk_idx & 7u;
    if (b >= n_blocks) return;

    const size_t gi = static_cast<size_t>(tok_id) * n_blocks + b;
    const float sc = __half2float(__ldg(&embd_scales[gi]));
    const int32_t* qp = reinterpret_cast<const int32_t*>(embd_qs + gi * 2u);
    const int32_t q = __ldg(&qp[sub]);

    const float4 v = make_float4(
        static_cast<float>(static_cast<int8_t>(q & 0xFF)) * sc,
        static_cast<float>(static_cast<int8_t>((q >> 8) & 0xFF)) * sc,
        static_cast<float>(static_cast<int8_t>((q >> 16) & 0xFF)) * sc,
        static_cast<float>(static_cast<int8_t>((q >> 24) & 0xFF)) * sc
    );
    if (out != nullptr) {
        reinterpret_cast<float4*>(out + static_cast<size_t>(tok_idx) * d)[b * 8u + sub] = v;
    }
    if (res_hc != nullptr && hc_count > 0u) {
        const uint32_t f4_idx = b * 8u + sub;
        for (uint32_t s = 0u; s < hc_count; ++s) {
            reinterpret_cast<float4*>(res_hc + (static_cast<size_t>(tok_idx) * hc_count + s) * d)[f4_idx] = v;
        }
    }
}

// 2..16-token Q8_0 LM head argmax for MTP verify. Same lane layout and per-token arithmetic as
// qwen4_lm_head_q8_0_1tok_argmax_stage1_kernel (smem path), but each weight load feeds up to TC
// tokens. Verify logits therefore match decode logits bit for bit, and the head is read once.
// Partial results are [token][group] like the other ntok stage-1 kernels.
template <uint32_t TC>
__global__ void qwen4_lm_head_q8_0_ntok_argmax_dot_stage1_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ partial_vals,
    uint32_t* __restrict__ partial_idxs,
    int px
) {
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float smem_wval[8][TC];
    __shared__ uint32_t smem_widx[8][TC];
    LOOPY_PDL_ENTRY();

    const uint32_t t_base = blockIdx.y * TC;
    if (t_base >= n_tok) return;
    const uint32_t tc = min(TC, n_tok - t_base);
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t stride = gridDim.x * n_warps;

    for (uint32_t t = 0; t < tc; ++t) {
        if (px) {
            qwen4_load_f32_smem_cta(
                x + static_cast<size_t>(t_base + t) * n_cols, n_cols,
                qwen4_smem_f32 + static_cast<size_t>(t) * n_cols
            );
        } else {
            qwen4_load_f32_to_h2_smem_cta(
                x + static_cast<size_t>(t_base + t) * n_cols, n_cols,
                reinterpret_cast<uint2*>(qwen4_smem_f32) + static_cast<size_t>(t) * (n_cols / 4u)
            );
        }
    }
    __syncthreads();

    const uint2* w_u2 = reinterpret_cast<const uint2*>(w_qs);
    const uint4* sm_u4 = reinterpret_cast<const uint4*>(qwen4_smem_f32);
    const uint32_t tok_u4 = n_cols / 8u;

    float best_v[TC];
    uint32_t best_i[TC];
#pragma unroll
    for (uint32_t t = 0; t < TC; ++t) {
        best_v[t] = -INFINITY;
        best_i[t] = 0xFFFFFFFFu;
    }

    for (uint32_t r = blockIdx.x * n_warps + warp; r < n_rows; r += stride) {
        const size_t row_blk = static_cast<size_t>(r) * n_blocks;
        const uint2* r_qs = w_u2 + row_blk * 4u;
        const __half* r_sc = w_scales + row_blk;
        float acc[TC];
#pragma unroll
        for (uint32_t t = 0; t < TC; ++t) acc[t] = 0.0f;
        if (px) {
            const float4* sm_f4 = reinterpret_cast<const float4*>(qwen4_smem_f32);
            const uint32_t tok_f4 = n_cols / 4u;
#pragma unroll 4
            for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
                const uint32_t idx8 = b * 4u + sub;
                const uint2 q = __ldg(&r_qs[idx8]);
                const float d = __half2float(__ldg(&r_sc[b]));
#pragma unroll
                for (uint32_t t = 0; t < TC; ++t) {
                    if (t < tc) {
                        const float4* xt = sm_f4 + t * tok_f4;
                        acc[t] = fmaf(d, qwen4_px_dot8(q, xt[idx8 * 2u], xt[idx8 * 2u + 1u]), acc[t]);
                    }
                }
            }
        } else {
#pragma unroll 4
        for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
            const uint32_t idx8 = b * 4u + sub;
            const uint2 q = __ldg(&r_qs[idx8]);
            const __half d = __ldg(&r_sc[b]);
#pragma unroll
            for (uint32_t t = 0; t < TC; ++t) {
                if (t < tc) acc[t] += qwen4_dot_q8_x8_h2_u4(q, d, sm_u4[t * tok_u4 + idx8]);
            }
        }
        }
#pragma unroll
        for (uint32_t t = 0; t < TC; ++t) {
            const float dot = warp_reduce_sum(acc[t]);
            if (dot > best_v[t] || (dot == best_v[t] && r < best_i[t])) {
                best_v[t] = dot;
                best_i[t] = r;
            }
        }
    }

    if (lane == 0u) {
#pragma unroll
        for (uint32_t t = 0; t < TC; ++t) {
            smem_wval[warp][t] = best_v[t];
            smem_widx[warp][t] = best_i[t];
        }
    }
    __syncthreads();

    if (warp == 0u) {
        for (uint32_t t = 0; t < tc; ++t) {
            float bv = (lane < n_warps) ? smem_wval[lane][t] : -INFINITY;
            uint32_t bi = (lane < n_warps) ? smem_widx[lane][t] : 0xFFFFFFFFu;
            warp_argmax(bv, bi);
            if (lane == 0u) {
                partial_vals[static_cast<size_t>(t_base + t) * gridDim.x + blockIdx.x] = bv;
                partial_idxs[static_cast<size_t>(t_base + t) * gridDim.x + blockIdx.x] = bi;
            }
        }
    }
}

// Row-blocked 2..16-token Q8_0 LM head argmax (LOOPY_QWEN4_EXACT_ROWS). Per-row dots use the
// arithmetic of qwen4_lm_head_q8_0_1tok_argmax_stage1_kernel (smem path), but one CTA stages
// all T tokens of x, so the head is read once per step instead of once per 4 tokens, and a
// warp owns R rows so each staged x chunk is read once for R rows. Argmax ties pick the
// smaller row, so the visiting order of rows does not change the result.
template <uint32_t R, uint32_t T>
__global__ void __launch_bounds__(512) qwen4_lm_head_q8_0_ntok_argmax_rows_stage1_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ partial_vals,
    uint32_t* __restrict__ partial_idxs
) {
    constexpr uint32_t N = R * T;
    constexpr uint32_t NF = qwen4_xpose_count<N>();
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_val[16][32][NF];
    __shared__ uint32_t s_idx[16][32][NF];
    LOOPY_PDL_ENTRY();

    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t tc = min(T, n_tok);

    for (uint32_t t = 0; t < tc; ++t) {
        qwen4_load_f32_to_h2_smem_cta(
            x + static_cast<size_t>(t) * n_cols, n_cols,
            reinterpret_cast<uint2*>(qwen4_smem_f32) + static_cast<size_t>(t) * (n_cols / 4u));
    }
    __syncthreads();

    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);
    const uint4* sm_u4 = reinterpret_cast<const uint4*>(qwen4_smem_f32);
    const uint32_t tok_u4 = n_cols / 8u;
    const uint32_t off = qwen4_xpose_offset<N>(lane);

    float best_v[NF];
    uint32_t best_i[NF];
#pragma unroll
    for (uint32_t i = 0; i < NF; ++i) {
        best_v[i] = -INFINITY;
        best_i[i] = 0xFFFFFFFFu;
    }

    const uint32_t n_groups = (n_rows + R - 1u) / R;
    for (uint32_t g = blockIdx.x * n_warps + warp; g < n_groups; g += gridDim.x * n_warps) {
        const uint32_t r0 = g * R;
        float acc[N];
#pragma unroll
        for (uint32_t i = 0; i < N; ++i) acc[i] = 0.0f;
#pragma unroll 2
        for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
            const uint32_t idx8 = b * 4u + sub;
            Half2U32 w[R][4];
#pragma unroll
            for (uint32_t rr = 0; rr < R; ++rr) {
                const uint32_t r = r0 + rr;
                uint2 q = make_uint2(0u, 0u);
                __half d_h = __float2half(0.0f);
                if (r < n_rows) {
                    const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                    q = __ldg(&wq[row_blk * 4u + idx8]);
                    d_h = __ldg(&w_scales[row_blk + b]);
                }
                const __half2 d2 = __half2half2(d_h);
                const uint2 a = qwen4_s8x4_to_h2u2_scaled(q.x, d2);
                const uint2 c = qwen4_s8x4_to_h2u2_scaled(q.y, d2);
                w[rr][0].u32 = a.x;
                w[rr][1].u32 = a.y;
                w[rr][2].u32 = c.x;
                w[rr][3].u32 = c.y;
            }
#pragma unroll
            for (uint32_t t = 0; t < T; ++t) {
                if (t < tc) {
                    const uint4 xv = sm_u4[t * tok_u4 + idx8];
#pragma unroll
                    for (uint32_t rr = 0; rr < R; ++rr) {
                        acc[t * R + rr] += qwen4_dot_h2x4_u4(w[rr][0].h2, w[rr][1].h2, w[rr][2].h2, w[rr][3].h2, xv);
                    }
                }
            }
        }
        qwen4_warp_xpose_reduce<N>(acc, lane);
#pragma unroll
        for (uint32_t i = 0; i < NF; ++i) {
            const uint32_t o = off + i;
            const uint32_t r = r0 + (o % R);
            const float dot = acc[i];
            if (r < n_rows && (dot > best_v[i] || (dot == best_v[i] && r < best_i[i]))) {
                best_v[i] = dot;
                best_i[i] = r;
            }
        }
    }

#pragma unroll
    for (uint32_t i = 0; i < NF; ++i) {
        s_val[warp][lane][i] = best_v[i];
        s_idx[warp][lane][i] = best_i[i];
    }
    __syncthreads();
    // One thread per token scans the (warp, lane, i) slots that hold that token.
    if (threadIdx.x < tc) {
        const uint32_t t = threadIdx.x;
        float bv = -INFINITY;
        uint32_t bi = 0xFFFFFFFFu;
        for (uint32_t w = 0; w < n_warps; ++w) {
            for (uint32_t l = 0; l < 32u; ++l) {
                const uint32_t lo = qwen4_xpose_offset<N>(l);
#pragma unroll
                for (uint32_t i = 0; i < NF; ++i) {
                    if ((lo + i) / R != t) continue;
                    const float v = s_val[w][l][i];
                    const uint32_t ix = s_idx[w][l][i];
                    if (v > bv || (v == bv && ix < bi)) {
                        bv = v;
                        bi = ix;
                    }
                }
            }
        }
        partial_vals[static_cast<size_t>(t) * gridDim.x + blockIdx.x] = bv;
        partial_idxs[static_cast<size_t>(t) * gridDim.x + blockIdx.x] = bi;
    }
}

// PX twin of qwen4_lm_head_q8_0_ntok_argmax_rows_stage1_kernel (LOOPY_QWEN4_PX bit 4): f32 x of
// all T tokens in dynamic SMEM (each 8-float group split in halves, see
// qwen4_load_f32_split_smem_cta), per-row dots with the arithmetic of the 1-token PX LM head.
template <uint32_t R, uint32_t T, uint32_t NPF = 0u, bool LDG256 = false>
__global__ void __launch_bounds__(512) qwen4_lm_head_q8_0_ntok_argmax_rows_px_stage1_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ partial_vals,
    uint32_t* __restrict__ partial_idxs,
    uint32_t t_split,
    unsigned int* __restrict__ done_counter = nullptr,
    uint32_t* __restrict__ out_tokens = nullptr,
    DeviceStepState* __restrict__ state = nullptr,
    int update_state = 0
) {
    constexpr uint32_t N = R * T;
    constexpr uint32_t NF = qwen4_xpose_count<N>();
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_val[16][32][NF];
    __shared__ uint32_t s_idx[16][32][NF];

    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t n_cta = gridDim.x / t_split;
    const uint32_t cta = blockIdx.x / t_split;
    const uint32_t n_groups = (n_rows + R - 1u) / R;
    const uint32_t g0 = cta * n_warps + warp;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);

    constexpr uint32_t NP = (NPF > 0u) ? NPF : 1u;
    uint2 pq[R][NP];
    __half pd[R][NP];
    if constexpr (NPF > 0u) {
        if (g0 < n_groups) {
            const uint32_t r0 = g0 * R;
#pragma unroll
            for (uint32_t rr = 0; rr < R; ++rr) {
                const uint32_t r = r0 + rr;
                if (r < n_rows) {
                    const size_t row_blk = static_cast<size_t>(r) * n_blocks;
#pragma unroll
                    for (uint32_t i = 0; i < NPF; ++i) {
                        const uint32_t b = blk_lane + i * 8u;
                        if (b < n_blocks) {
                            pq[rr][i] = __ldg(&wq[row_blk * 4u + b * 4u + sub]);
                            pd[rr][i] = __ldg(&w_scales[row_blk + b]);
                        }
                    }
                }
            }
        }
    }
    LOOPY_PDL_ENTRY();

    // t_split = 2 when the f32 x of all tokens does not fit in SMEM: CTA pair (2c, 2c + 1) then
    // covers tokens [0, T) and [T, n_tok) of the same rows, so the second weight read of a row
    // mostly hits L2. Partials stay indexed [token][cta], with gridDim.x / t_split CTAs per token.
    const uint32_t t0 = (blockIdx.x % t_split) * T;
    const uint32_t tc = min(T, n_tok - t0);
    const uint32_t c4 = n_cols >> 2;
    const uint32_t n8 = n_cols >> 3;
    float4* sx4 = reinterpret_cast<float4*>(qwen4_smem_f32);

    for (uint32_t t = 0; t < tc; ++t) {
        qwen4_load_f32_split_smem_cta(x + static_cast<size_t>(t0 + t) * n_cols, n_cols, sx4 + static_cast<size_t>(t) * c4);
    }
    __syncthreads();

    const uint32_t off = qwen4_xpose_offset<N>(lane);

    float best_v[NF];
    uint32_t best_i[NF];
#pragma unroll
    for (uint32_t i = 0; i < NF; ++i) {
        best_v[i] = -INFINITY;
        best_i[i] = 0xFFFFFFFFu;
    }

    for (uint32_t g = g0; g < n_groups; g += n_cta * n_warps) {
        const uint32_t r0 = g * R;
        float acc[N];
#pragma unroll
        for (uint32_t i = 0; i < N; ++i) acc[i] = 0.0f;
        uint32_t b0 = blk_lane;
        if constexpr (NPF > 0u) {
            if (g == g0) {
#pragma unroll
                for (uint32_t i = 0; i < NPF; ++i) {
                    const uint32_t b = blk_lane + i * 8u;
                    if (b < n_blocks) {
                        const uint32_t idx8 = b * 4u + sub;
                        float w[R][8];
                        float dsc[R];
#pragma unroll
                        for (uint32_t rr = 0; rr < R; ++rr) {
                            const uint32_t r = r0 + rr;
                            if (r < n_rows) {
                                qwen4_px_w8(pq[rr][i], w[rr]);
                                dsc[rr] = __half2float(pd[rr][i]);
                            } else {
#pragma unroll
                                for (uint32_t k = 0; k < 8u; ++k) w[rr][k] = 0.0f;
                                dsc[rr] = 0.0f;
                            }
                        }
#pragma unroll
                        for (uint32_t t = 0; t < T; ++t) {
                            if (t < tc) {
                                const float4 xf0 = sx4[t * c4 + idx8];
                                const float4 xf1 = sx4[t * c4 + n8 + idx8];
#pragma unroll
                                for (uint32_t rr = 0; rr < R; ++rr) {
                                    acc[t * R + rr] = fmaf(dsc[rr], qwen4_px_dot8_w(w[rr], xf0, xf1), acc[t * R + rr]);
                                }
                            }
                        }
                    }
                }
                b0 = blk_lane + NPF * 8u;
            }
        }
        uint32_t b_rem = b0;
        if constexpr (LDG256) {
            uint32_t b_base = b0 - blk_lane;
            const uint32_t quad_base = lane & ~3u;
            for (; b_base + 32u <= n_blocks; b_base += 32u) {
                const uint32_t b_ld = b_base + sub * 8u + blk_lane;
#pragma unroll
                for (uint32_t rr = 0; rr < R; ++rr) {
                    const uint32_t r = r0 + rr;
                    if (r < n_rows) {
                        const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                        Qwen4U32x8 q4 = qwen4_ldg256_u2x4(&wq[row_blk * 4u + b_ld * 4u]);
                        qwen4_xpose_quad_u2(q4, sub);
                        const float d_mine = __half2float(__ldg(&w_scales[row_blk + b_ld]));
#pragma unroll
                        for (uint32_t kk = 0u; kk < 4u; ++kk) {
                            const uint32_t b = b_base + kk * 8u + blk_lane;
                            const uint32_t idx8 = b * 4u + sub;
                            float w[8];
                            qwen4_px_w8(q4.u[kk], w);
                            const float dsc = __shfl_sync(0xffffffffu, d_mine, quad_base + kk);
#pragma unroll
                            for (uint32_t t = 0; t < T; ++t) {
                                if (t < tc) {
                                    const float4 xf0 = sx4[t * c4 + idx8];
                                    const float4 xf1 = sx4[t * c4 + n8 + idx8];
                                    acc[t * R + rr] = fmaf(dsc, qwen4_px_dot8_w(w, xf0, xf1), acc[t * R + rr]);
                                }
                            }
                        }
                    }
                }
            }
            b_rem = b_base + blk_lane;
        }
#pragma unroll 2
        for (uint32_t b = b_rem; b < n_blocks; b += 8u) {
            const uint32_t idx8 = b * 4u + sub;
            float w[R][8];
            float dsc[R];
#pragma unroll
            for (uint32_t rr = 0; rr < R; ++rr) {
                const uint32_t r = r0 + rr;
                uint2 q = make_uint2(0u, 0u);
                __half d_h = __float2half(0.0f);
                if (r < n_rows) {
                    const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                    q = __ldg(&wq[row_blk * 4u + idx8]);
                    d_h = __ldg(&w_scales[row_blk + b]);
                }
                qwen4_px_w8(q, w[rr]);
                dsc[rr] = __half2float(d_h);
            }
#pragma unroll
            for (uint32_t t = 0; t < T; ++t) {
                if (t < tc) {
                    const float4 xf0 = sx4[t * c4 + idx8];
                    const float4 xf1 = sx4[t * c4 + n8 + idx8];
#pragma unroll
                    for (uint32_t rr = 0; rr < R; ++rr) {
                        acc[t * R + rr] = fmaf(dsc[rr], qwen4_px_dot8_w(w[rr], xf0, xf1), acc[t * R + rr]);
                    }
                }
            }
        }
        qwen4_warp_xpose_reduce<N>(acc, lane);
#pragma unroll
        for (uint32_t i = 0; i < NF; ++i) {
            const uint32_t o = off + i;
            const uint32_t r = r0 + (o % R);
            const float dot = acc[i];
            if (r < n_rows && (dot > best_v[i] || (dot == best_v[i] && r < best_i[i]))) {
                best_v[i] = dot;
                best_i[i] = r;
            }
        }
    }

#pragma unroll
    for (uint32_t i = 0; i < NF; ++i) {
        s_val[warp][lane][i] = best_v[i];
        s_idx[warp][lane][i] = best_i[i];
    }
    __syncthreads();
    if (warp < tc) {
        const uint32_t t = warp;
        float bv = -INFINITY;
        uint32_t bi = 0xFFFFFFFFu;
        const uint32_t lo = qwen4_xpose_offset<N>(lane);
        for (uint32_t w = 0u; w < n_warps; ++w) {
#pragma unroll
            for (uint32_t i = 0u; i < NF; ++i) {
                if ((lo + i) / R != t) continue;
                const float v = s_val[w][lane][i];
                const uint32_t ix = s_idx[w][lane][i];
                if (v > bv || (v == bv && ix < bi)) {
                    bv = v;
                    bi = ix;
                }
            }
        }
        warp_argmax(bv, bi);
        if (lane == 0u) {
            partial_vals[static_cast<size_t>(t0 + t) * n_cta + cta] = bv;
            partial_idxs[static_cast<size_t>(t0 + t) * n_cta + cta] = bi;
        }
    }
    if (done_counter != nullptr && t_split == 1u) {
        __syncthreads();
        if (threadIdx.x == 0u) {
            __threadfence();
            const unsigned int prev = atomicInc(done_counter, n_cta - 1u);
            s_idx[0][0][0] = (prev == n_cta - 1u) ? 1u : 0u;
        }
        __syncthreads();
        const bool is_last = (s_idx[0][0][0] != 0u);
        __syncthreads();
        if (!is_last) return;
        __threadfence();
        if (warp < n_tok) {
            const uint32_t t = warp;
            const float* pvals = partial_vals + static_cast<size_t>(t) * n_cta;
            const uint32_t* pidxs = partial_idxs + static_cast<size_t>(t) * n_cta;
            float bv = -INFINITY;
            uint32_t bi = 0xFFFFFFFFu;
            for (uint32_t i = lane; i < n_cta; i += 32u) {
                const float v = __ldcg(&pvals[i]);
                const uint32_t ix = __ldcg(&pidxs[i]);
                if (v > bv || (v == bv && ix < bi)) {
                    bv = v;
                    bi = ix;
                }
            }
            warp_argmax(bv, bi);
            if (lane == 0u) {
                out_tokens[t] = bi;
                if (update_state && t == 0u && state != nullptr) {
                    state->out_tok = bi;
                    state->cur_tok = bi;
                    state->cur_pos = loopy_ld_act(&state->cur_pos) + 1u;
                    const uint32_t chain_len = loopy_ld_act(&state->chain_len);
                    if (chain_len < 64u) {
                        state->chain_tokens[chain_len] = bi;
                        state->chain_len = chain_len + 1u;
                    }
                }
            }
        }
    }
}

// 1-token PX LM head argmax with 1 wave (n_sm * k, 16 warps/CTA, R=2 rows/warp) and pre-wait weight prefetch.
template <uint32_t R, uint32_t NPF, bool LDG256 = false>
__global__ void __launch_bounds__(512) qwen4_lm_head_q8_0_1tok_argmax_rows_px_stage1_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    float* __restrict__ partial_vals,
    uint32_t* __restrict__ partial_idxs,
    unsigned int* __restrict__ done_counter = nullptr,
    uint32_t* __restrict__ out_tokens = nullptr,
    DeviceStepState* __restrict__ state = nullptr,
    int update_state = 0
) {
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float smem_wval[16];
    __shared__ uint32_t smem_widx[16];
    __shared__ bool s_last;

    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t n_groups = (n_rows + R - 1u) / R;
    const uint32_t g0 = blockIdx.x * n_warps + warp;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);

    constexpr uint32_t NP = (NPF > 0u) ? NPF : 1u;
    uint2 pq[R][NP];
    __half pd[R][NP];
    if constexpr (NPF > 0u) {
        if (g0 < n_groups) {
            const uint32_t r0 = g0 * R;
#pragma unroll
            for (uint32_t rr = 0; rr < R; ++rr) {
                const uint32_t r = r0 + rr;
                if (r < n_rows) {
                    const size_t row_blk = static_cast<size_t>(r) * n_blocks;
#pragma unroll
                    for (uint32_t i = 0; i < NPF; ++i) {
                        const uint32_t b = blk_lane + i * 8u;
                        if (b < n_blocks) {
                            pq[rr][i] = __ldg(&wq[row_blk * 4u + b * 4u + sub]);
                            pd[rr][i] = __ldg(&w_scales[row_blk + b]);
                        }
                    }
                }
            }
        }
    }
    LOOPY_PDL_ENTRY();

    qwen4_load_f32_split_smem_cta(x, n_cols, reinterpret_cast<float4*>(qwen4_smem_f32));
    __syncthreads();

    const float4* sx4 = reinterpret_cast<const float4*>(qwen4_smem_f32);
    const uint32_t n8 = n_cols >> 3;
    float best_v = -INFINITY;
    uint32_t best_i = 0xFFFFFFFFu;

    for (uint32_t g = g0; g < n_groups; g += gridDim.x * n_warps) {
        const uint32_t r0 = g * R;
        float acc[R];
#pragma unroll
        for (uint32_t rr = 0; rr < R; ++rr) acc[rr] = 0.0f;
        uint32_t b0 = blk_lane;
        if constexpr (NPF > 0u) {
            if (g == g0) {
#pragma unroll
                for (uint32_t i = 0; i < NPF; ++i) {
                    const uint32_t b = blk_lane + i * 8u;
                    if (b < n_blocks) {
                        const uint32_t idx8 = b * 4u + sub;
                        const float4 xf0 = sx4[idx8];
                        const float4 xf1 = sx4[n8 + idx8];
#pragma unroll
                        for (uint32_t rr = 0; rr < R; ++rr) {
                            const uint32_t r = r0 + rr;
                            if (r < n_rows) {
                                acc[rr] = fmaf(__half2float(pd[rr][i]), qwen4_px_dot8(pq[rr][i], xf0, xf1), acc[rr]);
                            }
                        }
                    }
                }
                b0 = blk_lane + NPF * 8u;
            }
        }
        uint32_t b_rem = b0;
        if constexpr (LDG256) {
            uint32_t b_base = b0 - blk_lane;
            const uint32_t quad_base = lane & ~3u;
            for (; b_base + 32u <= n_blocks; b_base += 32u) {
                const uint32_t b_ld = b_base + sub * 8u + blk_lane;
#pragma unroll
                for (uint32_t rr = 0; rr < R; ++rr) {
                    const uint32_t r = r0 + rr;
                    if (r < n_rows) {
                        const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                        Qwen4U32x8 q4 = qwen4_ldg256_u2x4(&wq[row_blk * 4u + b_ld * 4u]);
                        qwen4_xpose_quad_u2(q4, sub);
                        const float d_mine = __half2float(__ldg(&w_scales[row_blk + b_ld]));
#pragma unroll
                        for (uint32_t kk = 0u; kk < 4u; ++kk) {
                            const uint32_t b = b_base + kk * 8u + blk_lane;
                            const uint32_t idx8 = b * 4u + sub;
                            const float4 xf0 = sx4[idx8];
                            const float4 xf1 = sx4[n8 + idx8];
                            const float dsc = __shfl_sync(0xffffffffu, d_mine, quad_base + kk);
                            acc[rr] = fmaf(dsc, qwen4_px_dot8(q4.u[kk], xf0, xf1), acc[rr]);
                        }
                    }
                }
            }
            b_rem = b_base + blk_lane;
        }
#pragma unroll 4
        for (uint32_t b = b_rem; b < n_blocks; b += 8u) {
            const uint32_t idx8 = b * 4u + sub;
            const float4 xf0 = sx4[idx8];
            const float4 xf1 = sx4[n8 + idx8];
#pragma unroll
            for (uint32_t rr = 0; rr < R; ++rr) {
                const uint32_t r = r0 + rr;
                if (r < n_rows) {
                    const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                    acc[rr] = fmaf(__half2float(__ldg(&w_scales[row_blk + b])),
                                   qwen4_px_dot8(__ldg(&wq[row_blk * 4u + idx8]), xf0, xf1), acc[rr]);
                }
            }
        }
#pragma unroll
        for (uint32_t rr = 0; rr < R; ++rr) {
            const uint32_t r = r0 + rr;
            const float dot = warp_reduce_sum(acc[rr]);
            if (r < n_rows && (dot > best_v || (dot == best_v && r < best_i))) {
                best_v = dot;
                best_i = r;
            }
        }
    }

    if (lane == 0u) {
        smem_wval[warp] = best_v;
        smem_widx[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0u) {
        float bv = (lane < n_warps) ? smem_wval[lane] : -INFINITY;
        uint32_t bi = (lane < n_warps) ? smem_widx[lane] : 0xFFFFFFFFu;
        warp_argmax(bv, bi);
        if (lane == 0u) {
            partial_vals[blockIdx.x] = bv;
            partial_idxs[blockIdx.x] = bi;
        }
    }
    if (done_counter != nullptr) {
        __syncthreads();
        if (threadIdx.x == 0u) {
            __threadfence();
            const unsigned int prev = atomicInc(done_counter, gridDim.x - 1u);
            s_last = (prev == gridDim.x - 1u);
        }
        __syncthreads();
        if (!s_last) return;
        __threadfence();

        const uint32_t n_groups = gridDim.x;
        float bv = -INFINITY;
        uint32_t bi = 0xFFFFFFFFu;
        for (uint32_t i = threadIdx.x; i < n_groups; i += blockDim.x) {
            const float v = __ldcg(&partial_vals[i]);
            const uint32_t idx = __ldcg(&partial_idxs[i]);
            if (v > bv || (v == bv && idx < bi)) {
                bv = v;
                bi = idx;
            }
        }
        warp_argmax(bv, bi);
        if (lane == 0u) {
            smem_wval[warp] = bv;
            smem_widx[warp] = bi;
        }
        __syncthreads();
        if (warp == 0u) {
            float fbv = (lane < n_warps) ? smem_wval[lane] : -INFINITY;
            uint32_t fbi = (lane < n_warps) ? smem_widx[lane] : 0xFFFFFFFFu;
            warp_argmax(fbv, fbi);
            if (lane == 0u) {
                out_tokens[0] = fbi;
                if (update_state && state != nullptr) {
                    state->out_tok = fbi;
                    state->cur_tok = fbi;
                    state->cur_pos = loopy_ld_act(&state->cur_pos) + 1u;
                    const uint32_t chain_len = loopy_ld_act(&state->chain_len);
                    if (chain_len < 64u) {
                        state->chain_tokens[chain_len] = fbi;
                        state->chain_len = chain_len + 1u;
                    }
                }
            }
        }
    }
}

// Raises the dynamic SMEM limit of every row-blocked LM head kernel (f16 and PX, all T) to the
// opt-in maximum minus 4 KiB of static SMEM, once. cudaFuncSetAttribute during a stream capture
// invalidates the capture (CUDA error 901 at the end of capture), so launch_qwen4_quant_warmup
// calls this before any graph is captured.
// -1 = not set yet. Atomic plus a mutex around the setup, so engines on several host threads can
// reach this at the same time.
static std::atomic<int> g_qwen4_lmh_rows_smem_limit{-1};
static std::atomic<int> g_qwen4_batch_smem_limit{-1};
static void qwen4_batch_smem_init_attrs();

static std::mutex g_qwen4_lmh_rows_mu;

static void qwen4_lm_head_rows_init_attrs() {
    if (g_qwen4_lmh_rows_smem_limit.load(std::memory_order_acquire) >= 0) return;
    std::lock_guard<std::mutex> lock(g_qwen4_lmh_rows_mu);
    if (g_qwen4_lmh_rows_smem_limit.load(std::memory_order_acquire) >= 0) return;
    int dev = 0, optin = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    const int limit = optin - 4096;
    if (limit <= 48 * 1024) {
        g_qwen4_lmh_rows_smem_limit.store(48 * 1024, std::memory_order_release);
        return;
    }
    cudaFuncSetAttribute(qwen4_lm_head_q8_0_ntok_argmax_rows_stage1_kernel<2u, 2u>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
    cudaFuncSetAttribute(qwen4_lm_head_q8_0_ntok_argmax_rows_stage1_kernel<2u, 4u>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
    cudaFuncSetAttribute(qwen4_lm_head_q8_0_ntok_argmax_rows_stage1_kernel<2u, 8u>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
    cudaFuncSetAttribute(qwen4_lm_head_q8_0_ntok_argmax_rows_stage1_kernel<2u, 16u>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
    cudaFuncSetAttribute(qwen4_lm_head_q8_0_ntok_argmax_rows_px_stage1_kernel<2u, 2u>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
    cudaFuncSetAttribute(qwen4_lm_head_q8_0_ntok_argmax_rows_px_stage1_kernel<2u, 2u, 1u>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
    cudaFuncSetAttribute(qwen4_lm_head_q8_0_ntok_argmax_rows_px_stage1_kernel<2u, 4u>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
    cudaFuncSetAttribute(qwen4_lm_head_q8_0_ntok_argmax_rows_px_stage1_kernel<2u, 8u>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
    cudaFuncSetAttribute(qwen4_lm_head_q8_0_ntok_argmax_rows_px_stage1_kernel<2u, 16u>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
    cudaFuncSetAttribute(qwen4_lm_head_q8_0_ntok_argmax_rows_px_stage1_kernel<2u, 2u, 0u, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
    cudaFuncSetAttribute(qwen4_lm_head_q8_0_ntok_argmax_rows_px_stage1_kernel<2u, 2u, 1u, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
    cudaFuncSetAttribute(qwen4_lm_head_q8_0_ntok_argmax_rows_px_stage1_kernel<2u, 4u, 0u, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
    cudaFuncSetAttribute(qwen4_lm_head_q8_0_ntok_argmax_rows_px_stage1_kernel<2u, 8u, 0u, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
    cudaFuncSetAttribute(qwen4_lm_head_q8_0_ntok_argmax_rows_px_stage1_kernel<2u, 16u, 0u, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit);
    g_qwen4_lmh_rows_smem_limit.store(limit, std::memory_order_release);
}

struct Qwen4LmhRowsDevAttrs {
    int n_sm = 128;
    int smem_optin = 0;
    int smem_per_sm = 0;
    int max_threads_per_sm = 1536;
};

// Device attributes for the LM head rows launcher, read once (thread-safe static init).
static const Qwen4LmhRowsDevAttrs& qwen4_lmh_rows_dev_attrs() {
    static const Qwen4LmhRowsDevAttrs a = [] {
        Qwen4LmhRowsDevAttrs r;
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&r.n_sm, cudaDevAttrMultiProcessorCount, dev);
        cudaDeviceGetAttribute(&r.smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        cudaDeviceGetAttribute(&r.smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev);
        cudaDeviceGetAttribute(&r.max_threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, dev);
        if (r.n_sm <= 0) r.n_sm = 128;
        if (r.max_threads_per_sm <= 0) r.max_threads_per_sm = 1536;
        return r;
    }();
    return a;
}

static inline bool qwen4_lmh_fuse_argmax_enabled() {
    static const bool v = [] {
        const char* e = getenv("LOOPY_QWEN4_LMH_FUSE_ARGMAX");
        return e == nullptr || e[0] != '0';
    }();
    return v;
}

static inline bool qwen4_wave_tune_enabled() {
    static const bool v = [] {
        const char* e = getenv("LOOPY_QWEN4_WAVE_TUNE");
        return e != nullptr && e[0] == '1';
    }();
    return v;
}

static inline uint32_t qwen4_wave_tune_grid(uint32_t grid, uint32_t n_sm) {
    if (grid > n_sm && (grid % n_sm) * 8u <= n_sm) {
        return grid - (grid % n_sm);
    }
    return grid;
}

static inline bool qwen4_router_warp_topk_enabled() {
    static const bool v = [] {
        const char* e = getenv("LOOPY_QWEN4_ROUTER_WARP_TOPK");
        return e == nullptr || e[0] != '0';
    }();
    return v;
}

static inline bool qwen4_router_t3_fast_enabled() {
    static const bool v = [] {
        const char* e = getenv("LOOPY_QWEN4_ROUTER_T3_FAST");
        return e == nullptr || e[0] != '0';
    }();
    return v;
}

static inline bool qwen4_ldg256_enabled() {
    static const bool v = [] {
        const char* e = getenv("LOOPY_QWEN4_LDG256");
        return e != nullptr && e[0] == '1';
    }();
    return v;
}

static inline __host__ __device__ bool qwen4_ptr32_aligned(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 31u) == 0u;
}

static inline bool qwen4_tight_smem_enabled() {
    static const bool v = [] {
        const char* e = getenv("LOOPY_QWEN4_TIGHT_SMEM");
        return e != nullptr && e[0] == '1';
    }();
    return v;
}

static inline bool qwen4_hcup_v2_enabled() {
    static const bool v = [] {
        const char* e = getenv("LOOPY_QWEN4_HCUP_V2");
        return e == nullptr || e[0] != '0';
    }();
    return v;
}

static inline bool qwen4_moe_tn_v2_enabled() {
    static const bool v = [] {
        const char* e = getenv("LOOPY_QWEN4_MOE_TN_V2");
        return e != nullptr && e[0] == '1';
    }();
    return v;
}

template <uint32_t T>
static void qwen4_launch_lm_head_q8_0_ntok_rows_t(
    cudaStream_t stream, const uint4* w_qs, const __half* w_scales,
    uint32_t n_rows, uint32_t n_cols, const float* x, uint32_t n_tok,
    float* partial_vals, uint32_t* partial_idxs, uint32_t n_groups, size_t smem_bytes, bool px,
    uint32_t t_split, unsigned int* done_counter, uint32_t* out_tokens, DeviceStepState* state, int update_state
) {
    constexpr uint32_t R = 2u;
    if (px) {
        constexpr uint32_t NPF = (T <= 2u) ? 1u : 0u;
        const bool use_ldg256 = qwen4_ldg256_enabled() && qwen4_ptr32_aligned(w_qs);
        auto kern = use_ldg256
            ? qwen4_lm_head_q8_0_ntok_argmax_rows_px_stage1_kernel<R, T, NPF, true>
            : qwen4_lm_head_q8_0_ntok_argmax_rows_px_stage1_kernel<R, T, NPF, false>;
        loopy_launch_pdl_if(qwen4_ntok_pdl_enabled(n_tok), kern,
            n_groups * t_split, 512, smem_bytes, stream,
            w_qs, w_scales, n_rows, n_cols, x, n_tok, partial_vals, partial_idxs, t_split,
            done_counter, out_tokens, state, update_state);
    } else {
        loopy_launch_pdl_if(qwen4_ntok_pdl_enabled(n_tok), qwen4_lm_head_q8_0_ntok_argmax_rows_stage1_kernel<R, T>,
            n_groups, 512, smem_bytes, stream,
            w_qs, w_scales, n_rows, n_cols, x, n_tok, partial_vals, partial_idxs);
    }
}

// Returns true if the row-blocked kernel handled the 2..16-token LM head argmax stage 1.
static bool qwen4_lm_head_q8_0_ntok_rows(
    cudaStream_t stream, const uint4* w_qs, const __half* w_scales,
    uint32_t n_rows, uint32_t n_cols, const float* x, uint32_t n_tok,
    float* partial_vals, uint32_t* partial_idxs, uint32_t* n_groups_out,
    unsigned int* lmh_done, uint32_t* out_tokens, DeviceStepState* state, int update_state,
    bool* stage2_done_out
) {
    *stage2_done_out = false;
    const bool px = (qwen4_px_flags() & 4) != 0;
    if (!qwen4_exact_rows_lmhead_enabled() || n_tok < 2u || n_tok > 16u || (n_cols % 32u) != 0u
        || n_cols > (px ? QWEN4_SMEM_MAX_HALFS / 2u : QWEN4_SMEM_MAX_HALFS)) {
        return false;
    }
    uint32_t T = (n_tok <= 2u && qwen4_exact_rows_t2_enabled())
        ? 2u : ((n_tok <= 4u) ? 4u : ((n_tok <= 8u) ? 8u : 16u));
    size_t smem_bytes = static_cast<size_t>(n_tok) * n_cols * (px ? sizeof(float) : sizeof(__half));
    const Qwen4LmhRowsDevAttrs& da = qwen4_lmh_rows_dev_attrs();
    const int n_sm = da.n_sm;
    const int smem_optin = da.smem_optin;
    const int smem_per_sm = da.smem_per_sm;
    // With PX the f32 x of 9..16 tokens can exceed SMEM; then two CTAs per row group split the
    // tokens 8 + (n_tok - 8) (see t_split in the PX kernel). LOOPY_QWEN4_LMHEAD_PX_SPLIT=0 keeps
    // the old fallback to the dot kernel.
    uint32_t t_split = 1u;
    static const bool px_split = getenv("LOOPY_QWEN4_LMHEAD_PX_SPLIT") == nullptr || getenv("LOOPY_QWEN4_LMHEAD_PX_SPLIT")[0] != '0';
    if (px && px_split && T == 16u && smem_bytes + 4096u > static_cast<size_t>(smem_optin > 0 ? smem_optin : 48 * 1024)) {
        T = 8u;
        t_split = 2u;
        smem_bytes = static_cast<size_t>(8u) * n_cols * sizeof(float);
    }
    // Static smem (per-lane argmax slots) is small; keep 4 KiB of headroom for it. Over 48 KiB
    // the kernel needs the raised limit, which can only be set outside a graph capture.
    if (smem_bytes + 4096u > static_cast<size_t>(smem_optin > 0 ? smem_optin : 48 * 1024)) return false;
    if (smem_bytes > 48u * 1024u) {
        if (g_qwen4_lmh_rows_smem_limit.load(std::memory_order_acquire) < 0) {
            if (qwen4_is_stream_capturing(stream)) return false;
            qwen4_lm_head_rows_init_attrs();
        }
        if (smem_bytes > static_cast<size_t>(g_qwen4_lmh_rows_smem_limit.load(std::memory_order_acquire))) return false;
    }
    // One wave of CTAs: x is staged once per CTA, then rows are grid-strided.
    const size_t per_cta = smem_bytes + 4096u;
    uint32_t per_sm = (smem_per_sm > 0) ? static_cast<uint32_t>(static_cast<size_t>(smem_per_sm) / per_cta) : 1u;
    const uint32_t max_cta_per_sm = static_cast<uint32_t>(da.max_threads_per_sm / 512);
    const uint32_t cap_per_sm = max_cta_per_sm < 1u ? 1u : (max_cta_per_sm > 4u ? 4u : max_cta_per_sm);
    per_sm = per_sm < 1u ? 1u : (per_sm > cap_per_sm ? cap_per_sm : per_sm);
    uint32_t n_groups = static_cast<uint32_t>(n_sm) * per_sm;
    if (n_groups > 2048u) n_groups = 2048u;
    n_groups = (n_groups + t_split - 1u) / t_split;  // keep one wave when CTA pairs share rows
    unsigned int* fused_done = (px && t_split == 1u && lmh_done != nullptr && qwen4_lmh_fuse_argmax_enabled())
        ? lmh_done : nullptr;
    if (T == 2u) {
        qwen4_launch_lm_head_q8_0_ntok_rows_t<2u>(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, partial_vals, partial_idxs, n_groups, smem_bytes, px, t_split, fused_done, out_tokens, state, update_state);
    } else if (T == 4u) {
        qwen4_launch_lm_head_q8_0_ntok_rows_t<4u>(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, partial_vals, partial_idxs, n_groups, smem_bytes, px, t_split, fused_done, out_tokens, state, update_state);
    } else if (T == 8u) {
        qwen4_launch_lm_head_q8_0_ntok_rows_t<8u>(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, partial_vals, partial_idxs, n_groups, smem_bytes, px, t_split, fused_done, out_tokens, state, update_state);
    } else {
        qwen4_launch_lm_head_q8_0_ntok_rows_t<16u>(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, partial_vals, partial_idxs, n_groups, smem_bytes, px, t_split, fused_done, out_tokens, state, update_state);
    }
    *n_groups_out = n_groups;
    *stage2_done_out = (fused_done != nullptr);
    return true;
}

// 1-token Q8_0 LM head argmax: 4 lanes/block (8 blocks/warp = 256B coalesced LDG.E.64),
// 4 KiB __half2 SMEM (0 bank conflicts!), zero-I2F 0x4800 __byte_perm + 2-term __hfma2 -> FP32!
template <bool PX>
__global__ void qwen4_lm_head_q8_0_1tok_argmax_stage1_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    float* __restrict__ partial_vals,
    uint32_t* __restrict__ partial_idxs
) {
    constexpr bool px = PX;
    LOOPY_PDL_ENTRY();
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float smem_wval[8];
    __shared__ uint32_t smem_widx[8];

    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk_lane = lane >> 2;  // 0..7 (8 blocks in flight per warp!)
    const uint32_t sub = lane & 3u;       // 0..3 (8 elems = uint2 per lane)
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t stride = gridDim.x * n_warps;

    const bool use_smem = px ? (n_cols <= QWEN4_SMEM_MAX_HALFS / 2u) : (n_cols <= QWEN4_SMEM_MAX_HALFS);
    if (use_smem) {
        if (px) {
            qwen4_load_f32_split_smem_cta(x, n_cols, reinterpret_cast<float4*>(qwen4_smem_f32));
        } else {
            qwen4_load_f32_to_h2_smem_cta(x, n_cols, reinterpret_cast<uint2*>(qwen4_smem_f32));
        }
        __syncthreads();
    }

    const uint2* w_u2 = reinterpret_cast<const uint2*>(w_qs);
    const uint4* sm_u4 = reinterpret_cast<const uint4*>(qwen4_smem_f32);
    const float4* gx4 = reinterpret_cast<const float4*>(x);
    const float4* xs4 = use_smem ? reinterpret_cast<const float4*>(qwen4_smem_f32) : gx4;
    const uint32_t xm = use_smem ? 1u : 2u;            // SMEM split layout vs interleaved global x
    const uint32_t xo = use_smem ? (n_cols >> 3) : 1u;

    float best_v = -INFINITY;
    uint32_t best_i = 0xFFFFFFFFu;

    for (uint32_t r = blockIdx.x * n_warps + warp; r < n_rows; r += stride) {
        const size_t row_blk = static_cast<size_t>(r) * n_blocks;
        const uint2* r_qs = w_u2 + row_blk * 4u;
        const __half* r_sc = w_scales + row_blk;
        float acc = 0.0f;
        if (px && use_smem) {
#pragma unroll 4
            for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
                const uint32_t idx8 = b * 4u + sub;
                acc = fmaf(__half2float(__ldg(&r_sc[b])),
                           qwen4_px_dot8(__ldg(&r_qs[idx8]), xs4[idx8 * xm], xs4[idx8 * xm + xo]), acc);
            }
        } else if (px) {
            // x too large for SMEM: read it from global with coherent loads (PDL rule).
#pragma unroll 4
            for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
                const uint32_t idx8 = b * 4u + sub;
                acc = fmaf(__half2float(__ldg(&r_sc[b])),
                           qwen4_px_dot8(__ldg(&r_qs[idx8]), loopy_ld_act(&gx4[idx8 * xm]),
                                         loopy_ld_act(&gx4[idx8 * xm + xo])), acc);
            }
        } else if (use_smem) {
#pragma unroll 4
            for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
                const uint32_t idx8 = b * 4u + sub;
                acc += qwen4_dot_q8_x8_h2_u4(__ldg(&r_qs[idx8]), __ldg(&r_sc[b]), sm_u4[idx8]);
            }
        } else {
            for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
                const uint32_t idx8 = b * 4u + sub;
                const uint2 q = __ldg(&r_qs[idx8]);
                const float d = __half2float(__ldg(&r_sc[b]));
                const float4 x0 = loopy_ld_act(&gx4[idx8 * 2u]);
                const float4 x1 = loopy_ld_act(&gx4[idx8 * 2u + 1u]);
                acc = fmaf(d, dot_s8x4_f4(static_cast<int32_t>(q.x), x0) + dot_s8x4_f4(static_cast<int32_t>(q.y), x1), acc);
            }
        }
        const float dot = warp_reduce_sum(acc);
        if (dot > best_v || (dot == best_v && r < best_i)) {
            best_v = dot;
            best_i = r;
        }
    }

    if (lane == 0u) {
        smem_wval[warp] = best_v;
        smem_widx[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0u) {
        float bv = (lane < n_warps) ? smem_wval[lane] : -INFINITY;
        uint32_t bi = (lane < n_warps) ? smem_widx[lane] : 0xFFFFFFFFu;
        warp_argmax(bv, bi);
        if (lane == 0u) {
            partial_vals[blockIdx.x] = bv;
            partial_idxs[blockIdx.x] = bi;
        }
    }
}

// Tensor Core (mma.sync.aligned.m16n8k16) multi-token Q8_0 LM head argmax (n_tok >= 2).
// Each warp computes 16 vocab rows x up to 8 tokens in FP16->FP32 Tensor Cores!
// 100% CUDA-Graph-safe, zero SMEM bank conflicts (padded stride = cols_h2 + 4), reads 540 MB ONCE for Batch-8!
__global__ void qwen4_lm_head_q8_0_ntok_argmax_mma_stage1_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ partial_vals,
    uint32_t* __restrict__ partial_idxs
) {
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float smem_wval[8 * 8];
    __shared__ uint32_t smem_widx[8 * 8];

    const uint32_t cols_h2 = n_cols >> 1;
    const uint32_t sm_stride_h2 = cols_h2 + 4u; // +4 uint32s -> 0 SMEM bank conflicts across gid=0..7!
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gid = lane >> 2;  // 0..7
    const uint32_t tig = lane & 3u;  // 0..3
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t row_stride = gridDim.x * n_warps * 16u;

    const uint16_t* w_u16 = reinterpret_cast<const uint16_t*>(w_qs);
    uint32_t* sm_h2 = reinterpret_cast<uint32_t*>(qwen4_smem_f32);

    for (uint32_t t_base = 0u; t_base < n_tok; t_base += 8u) {
        const uint32_t tc = min(8u, n_tok - t_base);
        const uint32_t cols4 = n_cols >> 2;
        const float4* x_base4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t_base) * n_cols);
        const uint32_t tot4 = tc * cols4;
        for (uint32_t idx = threadIdx.x; idx < tot4; idx += blockDim.x) {
            const uint32_t ti = idx / cols4;
            const uint32_t c4 = idx - ti * cols4;
            const float4 v = loopy_ld_act(&x_base4[idx]);
            Half2U32 a, b;
            a.h2 = __floats2half2_rn(v.x, v.y);
            b.h2 = __floats2half2_rn(v.z, v.w);
            sm_h2[ti * sm_stride_h2 + c4 * 2u]      = a.u32;
            sm_h2[ti * sm_stride_h2 + c4 * 2u + 1u] = b.u32;
        }
        // Zero unused token slots in [tc..8) so gid >= tc loads valid zeros.
        if (tc < 8u) {
            const uint32_t rem_h2 = (8u - tc) * sm_stride_h2;
            for (uint32_t idx = threadIdx.x; idx < rem_h2; idx += blockDim.x) {
                sm_h2[tc * sm_stride_h2 + idx] = 0u;
            }
        }
        __syncthreads();

        float bv0 = -INFINITY, bv1 = -INFINITY;
        uint32_t bi0 = 0xFFFFFFFFu, bi1 = 0xFFFFFFFFu;
        const uint32_t* xb_row = sm_h2 + gid * sm_stride_h2;

        for (uint32_t r_base = (blockIdx.x * n_warps + warp) * 16u; r_base < n_rows; r_base += row_stride) {
            const uint32_t r0 = r_base + gid;
            const uint32_t r1 = r0 + 8u;
            const bool v0 = (r0 < n_rows);
            const bool v1 = (r1 < n_rows);
            const size_t blk0 = static_cast<size_t>(v0 ? r0 : 0u) * n_blocks;
            const size_t blk1 = static_cast<size_t>(v1 ? r1 : 0u) * n_blocks;
            const uint16_t* q0_ptr = w_u16 + blk0 * 16u;
            const uint16_t* q1_ptr = w_u16 + blk1 * 16u;
            const __half* s0_ptr = w_scales + blk0;
            const __half* s1_ptr = w_scales + blk1;

            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

            for (uint32_t b = 0u; b < n_blocks; ++b) {
                const __half2 d0 = v0 ? __half2half2(__ldg(&s0_ptr[b])) : __floats2half2_rn(0.0f, 0.0f);
                const __half2 d1 = v1 ? __half2half2(__ldg(&s1_ptr[b])) : __floats2half2_rn(0.0f, 0.0f);
                const uint32_t bo = b * 16u;

                const uint32_t a0_lo = v0 ? qwen4_s8x2_to_h2_u32_scaled(__ldg(&q0_ptr[bo + tig]), d0) : 0u;
                const uint32_t a1_lo = v1 ? qwen4_s8x2_to_h2_u32_scaled(__ldg(&q1_ptr[bo + tig]), d1) : 0u;
                const uint32_t a2_lo = v0 ? qwen4_s8x2_to_h2_u32_scaled(__ldg(&q0_ptr[bo + 4u + tig]), d0) : 0u;
                const uint32_t a3_lo = v1 ? qwen4_s8x2_to_h2_u32_scaled(__ldg(&q1_ptr[bo + 4u + tig]), d1) : 0u;

                qwen4_mma_m16n8k16_f32(
                    acc0, acc1, acc2, acc3,
                    a0_lo, a1_lo, a2_lo, a3_lo,
                    xb_row[bo + tig], xb_row[bo + 4u + tig],
                    acc0, acc1, acc2, acc3
                );

                const uint32_t a0_hi = v0 ? qwen4_s8x2_to_h2_u32_scaled(__ldg(&q0_ptr[bo + 8u + tig]), d0) : 0u;
                const uint32_t a1_hi = v1 ? qwen4_s8x2_to_h2_u32_scaled(__ldg(&q1_ptr[bo + 8u + tig]), d1) : 0u;
                const uint32_t a2_hi = v0 ? qwen4_s8x2_to_h2_u32_scaled(__ldg(&q0_ptr[bo + 12u + tig]), d0) : 0u;
                const uint32_t a3_hi = v1 ? qwen4_s8x2_to_h2_u32_scaled(__ldg(&q1_ptr[bo + 12u + tig]), d1) : 0u;

                qwen4_mma_m16n8k16_f32(
                    acc0, acc1, acc2, acc3,
                    a0_hi, a1_hi, a2_hi, a3_hi,
                    xb_row[bo + 8u + tig], xb_row[bo + 12u + tig],
                    acc0, acc1, acc2, acc3
                );
            }

            // acc0=(r0, tig*2), acc1=(r0, tig*2+1), acc2=(r1, tig*2), acc3=(r1, tig*2+1)
            if (v0) {
                if (acc0 > bv0 || (acc0 == bv0 && r0 < bi0)) { bv0 = acc0; bi0 = r0; }
                if (acc1 > bv1 || (acc1 == bv1 && r0 < bi1)) { bv1 = acc1; bi1 = r0; }
            }
            if (v1) {
                if (acc2 > bv0 || (acc2 == bv0 && r1 < bi0)) { bv0 = acc2; bi0 = r1; }
                if (acc3 > bv1 || (acc3 == bv1 && r1 < bi1)) { bv1 = acc3; bi1 = r1; }
            }
        }

        // Reduce across gid=0..7 (stride 4 in lane index -> keeps tig fixed!).
#pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            const float ov0 = __shfl_xor_sync(0xFFFFFFFFu, bv0, off);
            const uint32_t oi0 = __shfl_xor_sync(0xFFFFFFFFu, bi0, off);
            if (ov0 > bv0 || (ov0 == bv0 && oi0 < bi0)) { bv0 = ov0; bi0 = oi0; }
            const float ov1 = __shfl_xor_sync(0xFFFFFFFFu, bv1, off);
            const uint32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, bi1, off);
            if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) { bv1 = ov1; bi1 = oi1; }
        }
        if (gid == 0u) {
            const uint32_t t0 = tig * 2u;
            const uint32_t t1 = t0 + 1u;
            if (t0 < tc) { smem_wval[t0 * n_warps + warp] = bv0; smem_widx[t0 * n_warps + warp] = bi0; }
            if (t1 < tc) { smem_wval[t1 * n_warps + warp] = bv1; smem_widx[t1 * n_warps + warp] = bi1; }
        }
        __syncthreads();

        if (warp == 0u) {
            for (uint32_t ti = 0u; ti < tc; ++ti) {
                float best_v = (lane < n_warps) ? smem_wval[ti * n_warps + lane] : -INFINITY;
                uint32_t best_i = (lane < n_warps) ? smem_widx[ti * n_warps + lane] : 0xFFFFFFFFu;
                warp_argmax(best_v, best_i);
                if (lane == 0u) {
                    partial_vals[static_cast<size_t>(t_base + ti) * gridDim.x + blockIdx.x] = best_v;
                    partial_idxs[static_cast<size_t>(t_base + ti) * gridDim.x + blockIdx.x] = best_i;
                }
            }
        }
        __syncthreads();
    }
}

// Fallback multi-token Q8_0 LM head argmax when 8 * (n_cols/2 + 4) * 4 > 46 KiB.
__global__ void qwen4_lm_head_q8_0_ntok_argmax_fallback_stage1_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ partial_vals,
    uint32_t* __restrict__ partial_idxs
) {
    __shared__ float smem_wval[8 * 8];
    __shared__ uint32_t smem_widx[8 * 8];

    const uint32_t cols4 = n_cols >> 2;
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk_lane = lane >> 3;
    const uint32_t sub = lane & 7u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t stride = gridDim.x * n_warps;
    const int32_t* w_i32 = reinterpret_cast<const int32_t*>(w_qs);

    for (uint32_t t_base = 0u; t_base < n_tok; t_base += 8u) {
        const uint32_t tc = min(8u, n_tok - t_base);
        const float4* gx4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t_base) * n_cols);
        float bv[8];
        uint32_t bi[8];
#pragma unroll
        for (int ti = 0; ti < 8; ++ti) { bv[ti] = -INFINITY; bi[ti] = 0xFFFFFFFFu; }

        for (uint32_t r = blockIdx.x * n_warps + warp; r < n_rows; r += stride) {
            const size_t row_blk = static_cast<size_t>(r) * n_blocks;
            const int32_t* r_qs = w_i32 + row_blk * 8u;
            const __half* r_sc = w_scales + row_blk;
            float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (uint32_t b = blk_lane; b < n_blocks; b += 4u) {
                const uint32_t idx4 = b * 8u + sub;
                const int32_t q = __ldg(&r_qs[idx4]);
                const float d = __half2float(__ldg(&r_sc[b]));
                for (uint32_t ti = 0u; ti < tc; ++ti) {
                    a[ti] = fmaf(d, dot_s8x4_f4(q, loopy_ld_act(&gx4[static_cast<size_t>(ti) * cols4 + idx4])), a[ti]);
                }
            }
            for (uint32_t ti = 0u; ti < tc; ++ti) {
                const float d = warp_reduce_sum(a[ti]);
                if (d > bv[ti] || (d == bv[ti] && r < bi[ti])) { bv[ti] = d; bi[ti] = r; }
            }
        }

        if (lane == 0u) {
            for (uint32_t ti = 0u; ti < tc; ++ti) {
                smem_wval[ti * n_warps + warp] = bv[ti];
                smem_widx[ti * n_warps + warp] = bi[ti];
            }
        }
        __syncthreads();
        if (warp == 0u) {
            for (uint32_t ti = 0u; ti < tc; ++ti) {
                float best_v = (lane < n_warps) ? smem_wval[ti * n_warps + lane] : -INFINITY;
                uint32_t best_i = (lane < n_warps) ? smem_widx[ti * n_warps + lane] : 0xFFFFFFFFu;
                warp_argmax(best_v, best_i);
                if (lane == 0u) {
                    partial_vals[static_cast<size_t>(t_base + ti) * gridDim.x + blockIdx.x] = best_v;
                    partial_idxs[static_cast<size_t>(t_base + ti) * gridDim.x + blockIdx.x] = best_i;
                }
            }
        }
        __syncthreads();
    }
}

__global__ void qwen4_lm_head_argmax_stage2_kernel(
    const float* __restrict__ partial_vals,
    const uint32_t* __restrict__ partial_idxs,
    uint32_t n_groups,
    uint32_t n_tok,
    uint32_t* __restrict__ out_tokens,
    DeviceStepState* __restrict__ state,
    int update_state
) {
    LOOPY_PDL_ENTRY();
    const uint32_t t = blockIdx.x;
    if (t >= n_tok) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    __shared__ float smem_val[16];
    __shared__ uint32_t smem_idx[16];

    const float* pvals = partial_vals + static_cast<size_t>(t) * n_groups;
    const uint32_t* pidxs = partial_idxs + static_cast<size_t>(t) * n_groups;

    float bv = -INFINITY;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = threadIdx.x; i < n_groups; i += blockDim.x) {
        const float v = loopy_ld_act(&pvals[i]);
        const uint32_t idx = loopy_ld_act(&pidxs[i]);
        if (v > bv || (v == bv && idx < bi)) {
            bv = v;
            bi = idx;
        }
    }
    warp_argmax(bv, bi);
    if (lane == 0u) {
        smem_val[warp] = bv;
        smem_idx[warp] = bi;
    }
    __syncthreads();

    if (warp == 0u) {
        float fbv = (lane < n_warps) ? smem_val[lane] : -INFINITY;
        uint32_t fbi = (lane < n_warps) ? smem_idx[lane] : 0xFFFFFFFFu;
        warp_argmax(fbv, fbi);
        if (lane == 0u) {
            out_tokens[t] = fbi;
            if (update_state && t == 0u && state != nullptr) {
                state->out_tok = fbi;
                state->cur_tok = fbi;
                state->cur_pos = loopy_ld_act(&state->cur_pos) + 1u;
                const uint32_t chain_len = loopy_ld_act(&state->chain_len);
                if (chain_len < 64u) {
                    state->chain_tokens[chain_len] = fbi;
                    state->chain_len = chain_len + 1u;
                }
            }
        }
    }
}

__device__ __forceinline__ uint32_t qwen4_f32_to_ordered_u32(float v) {
    uint32_t u = __float_as_uint(v);
    return u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}

__device__ __forceinline__ float qwen4_ordered_u32_to_f32(uint32_t u) {
    u ^= (u & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(u);
}

// Precomputes 4-bit high bitplane weights (w_hi: 1024 B/row when n_cols=2048, layout matching
// qwen4_px_nib8) and residual L2 norm (r_norm_out: __half/row rounded up with 0.2% margin).
__global__ void __launch_bounds__(256) qwen4_split_q8_0_bitplane4_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    uint32_t* __restrict__ w_hi_out,
    __half* __restrict__ r_norm_out
) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * 8u + warp;
    if (r >= n_rows) return;

    const uint32_t n_blocks = n_cols >> 5;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);
    const size_t row_blk = static_cast<size_t>(r) * n_blocks;
    float sum_r2 = 0.0f;

    for (uint32_t b_base = 0u; b_base < n_blocks; b_base += 64u) {
#pragma unroll
        for (uint32_t k = 0u; k < 2u; ++k) {
            const uint32_t b = b_base + lane * 2u + k;
            if (b < n_blocks) {
                const float d = __half2float(__ldg(&w_scales[row_blk + b]));
                float blk_r2 = 0.0f;
#pragma unroll
                for (uint32_t sub = 0u; sub < 4u; ++sub) {
                    const uint2 q = __ldg(&wq[(row_blk + b) * 4u + sub]);
                    const uint32_t u0 = q.x ^ 0x80808080u;
                    const uint32_t u1 = q.y ^ 0x80808080u;
                    const uint32_t hi0 = (u0 >> 4) & 0x0F0F0F0Fu;
                    const uint32_t hi1 = (u1 >> 4) & 0x0F0F0F0Fu;
                    w_hi_out[(row_blk + b) * 4u + sub] = hi0 | (hi1 << 4);
#pragma unroll
                    for (uint32_t byte_i = 0u; byte_i < 4u; ++byte_i) {
                        const uint32_t sh = byte_i * 8u;
                        const float r0 = static_cast<float>((u0 >> sh) & 0xFu) - 7.5f;
                        const float r1 = static_cast<float>((u1 >> sh) & 0xFu) - 7.5f;
                        blk_r2 = fmaf(r0, r0, fmaf(r1, r1, blk_r2));
                    }
                }
                sum_r2 = fmaf(d * d, blk_r2, sum_r2);
            }
        }
    }
    sum_r2 = warp_reduce_sum(sum_r2);
    if (lane == 0u) {
        r_norm_out[r] = __float2half_ru(sqrtf(sum_r2) * 1.002f);
    }
}

// Prologue for B=4 exact LM head pruning: computes safe x_norm per token and exact seed lower
// bound over rows 0..31 plus seed_tok_ids[0..n_tok).
__global__ void __launch_bounds__(256) qwen4_lm_head_q8_0_prune4_seed_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    const uint32_t* __restrict__ seed_tok_ids,
    float* __restrict__ x_norm_out,
    uint32_t* __restrict__ g_lb_u32
) {
    LOOPY_PDL_ENTRY();
    __shared__ float sx[2048];
    __shared__ float s_xnorm_part[8];
    __shared__ float s_max[8];
    __shared__ uint32_t s_seed_rows[16];

    const uint32_t t = blockIdx.x;
    if (t >= n_tok || n_cols > 2048u) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const float* xt = x + static_cast<size_t>(t) * n_cols;

    float sum_x2 = 0.0f;
    for (uint32_t i = threadIdx.x; i < n_cols; i += 256u) {
        const float xv = loopy_ld_act(&xt[i]);
        sx[i] = xv;
        sum_x2 = fmaf(xv, xv, sum_x2);
    }
    sum_x2 = warp_reduce_sum(sum_x2);
    if (lane == 0u) s_xnorm_part[warp] = sum_x2;
    if (seed_tok_ids != nullptr && threadIdx.x < n_tok && threadIdx.x < 16u) {
        s_seed_rows[threadIdx.x] = loopy_ld_act(&seed_tok_ids[threadIdx.x]);
    }
    __syncthreads();

    if (warp == 0u) {
        float bx2 = (lane < 8u) ? s_xnorm_part[lane] : 0.0f;
        bx2 = warp_reduce_sum(bx2);
        if (lane == 0u) {
            x_norm_out[t] = sqrtf(bx2) * 1.001f + 1e-5f;
        }
    }

    const uint32_t n_blocks = n_cols >> 5;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);
    const uint32_t n_seeds = 32u + ((seed_tok_ids != nullptr) ? min(n_tok, 16u) : 0u);

    float max_dot = -INFINITY;
    for (uint32_t idx = warp; idx < n_seeds; idx += 8u) {
        const uint32_t r = (idx < 32u) ? idx : s_seed_rows[idx - 32u];
        if (r < n_rows) {
            const size_t row_blk = static_cast<size_t>(r) * n_blocks;
            float acc = 0.0f;
            for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
                const uint32_t off = b * 32u + sub * 8u;
                const float4 xf0 = *reinterpret_cast<const float4*>(&sx[off]);
                const float4 xf1 = *reinterpret_cast<const float4*>(&sx[off + 4u]);
                acc = fmaf(__half2float(__ldg(&w_scales[row_blk + b])),
                           qwen4_px_dot8(__ldg(&wq[row_blk * 4u + b * 4u + sub]), xf0, xf1), acc);
            }
            const float dot = warp_reduce_sum(acc);
            if (lane == 0u && dot > max_dot) {
                max_dot = dot;
            }
        }
    }
    if (lane == 0u) s_max[warp] = max_dot;
    __syncthreads();

    if (warp == 0u) {
        float mv = (lane < 8u) ? s_max[lane] : -INFINITY;
        uint32_t dummy = 0u;
        warp_argmax(mv, dummy);
        if (lane == 0u) {
            g_lb_u32[t] = qwen4_f32_to_ordered_u32(mv);
        }
    }
}

// B=4 bit-plane Cauchy-Schwarz pruned Q8_0 LM head (100% bit-exact argmax, n_cols == 2048,
// 1 <= n_tok <= T <= 8) with fused atomicInc completion argmax.
template <uint32_t T>
__global__ void __launch_bounds__(512) qwen4_lm_head_q8_0_ntok_prune4_stage1_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    const uint32_t* __restrict__ w_hi,
    const __half* __restrict__ w_r_norm,
    uint32_t n_rows,
    const float* __restrict__ x,
    const float* __restrict__ x_norm_in,
    uint32_t* __restrict__ g_lb_u32,
    float* __restrict__ partial_vals,
    uint32_t* __restrict__ partial_idxs,
    unsigned int* __restrict__ done_counter,
    uint32_t* __restrict__ out_tokens,
    DeviceStepState* __restrict__ state,
    int update_state,
    uint32_t n_tok
) {
    extern __shared__ float qwen4_smem_f32[];
    __shared__ __align__(8) float s_xbias[T][64];
    __shared__ float s_val[16][T];
    __shared__ uint32_t s_idx[16][T];
    __shared__ float s_lb[16][T];
    __shared__ float s_xnorm[T];
    __shared__ float s_lb_init[T];
    __shared__ bool s_last;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t r0 = blockIdx.x * 16u + warp;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);
    const uint2* w_hi_u2 = reinterpret_cast<const uint2*>(w_hi);
    const __half2* w_scales2 = reinterpret_cast<const __half2*>(w_scales);

    Qwen4U32x8 pre_hi;
    __half2 pre_d2 = __floats2half2_rn(0.0f, 0.0f);
    float pre_rnorm = 0.0f;
    if (r0 < n_rows) {
        pre_hi = qwen4_ldg256_u2x4(&w_hi_u2[static_cast<size_t>(r0) * 128u + lane * 4u]);
        pre_d2 = __ldg(&w_scales2[static_cast<size_t>(r0) * 32u + lane]);
        pre_rnorm = __half2float(__ldg(&w_r_norm[r0]));
    }
    LOOPY_PDL_ENTRY();

    float4* sx4 = reinterpret_cast<float4*>(qwen4_smem_f32);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint32_t b_st = threadIdx.x >> 3;
    const uint32_t c8_st = threadIdx.x & 7u;
    const uint32_t dst_st = (b_st >> 1) * 17u + (b_st & 1u) * 8u + c8_st;
#pragma unroll
    for (uint32_t t = 0u; t < T; ++t) {
        if (t < n_tok) {
            const float4 xv = loopy_ld_act(&x4[static_cast<size_t>(t) * 512u + threadIdx.x]);
            sx4[static_cast<size_t>(t) * 544u + dst_st] = xv;
            float s4 = (xv.x + xv.y) + (xv.z + xv.w);
            s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 4u);
            s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 2u);
            s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 1u);
            if (c8_st == 0u) {
                s_xbias[t][b_st] = -120.5f * s4;
            }
        }
    }
    if (threadIdx.x < T && threadIdx.x < n_tok) {
        s_xnorm[threadIdx.x] = loopy_ld_act(&x_norm_in[threadIdx.x]);
        s_lb_init[threadIdx.x] = qwen4_ordered_u32_to_f32(loopy_ld_act(&g_lb_u32[threadIdx.x]));
    }
    __syncthreads();

    if (lane < T && lane < n_tok) {
        s_val[warp][lane] = -INFINITY;
        s_idx[warp][lane] = 0xFFFFFFFFu;
        s_lb[warp][lane] = s_lb_init[lane];
    }
    __syncwarp();

    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t s4_ex_base = (blk_lane >> 1) * 17u + (blk_lane & 1u) * 8u + sub * 2u;

    uint32_t iter = 0u;
    for (uint32_t r = r0; r < n_rows; r += gridDim.x * 16u) {
        if (iter > 0u) {
            pre_hi = qwen4_ldg256_u2x4(&w_hi_u2[static_cast<size_t>(r) * 128u + lane * 4u]);
            pre_d2 = __ldg(&w_scales2[static_cast<size_t>(r) * 32u + lane]);
            pre_rnorm = __half2float(__ldg(&w_r_norm[r]));
        }

        float d0_sum[T];
        float d1_sum[T];
#pragma unroll
        for (uint32_t t = 0u; t < T; ++t) {
            d0_sum[t] = 0.0f;
            d1_sum[t] = 0.0f;
        }
        const uint32_t b0_words[4] = { pre_hi.u[0].x, pre_hi.u[0].y, pre_hi.u[1].x, pre_hi.u[1].y };
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            float w_lo[4], w_hi_f[4];
            qwen4_px_nib8(b0_words[s], w_lo, w_hi_f);
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) {
                if (t < n_tok) {
                    const float4* bp = &sx4[static_cast<size_t>(t) * 544u + lane * 17u + s * 2u];
                    const float4 x0 = bp[0];
                    const float4 x1 = bp[1];
                    float acc_s = fmaf(w_lo[0], x0.x, d0_sum[t]);
                    acc_s = fmaf(w_lo[1], x0.y, acc_s);
                    acc_s = fmaf(w_lo[2], x0.z, acc_s);
                    acc_s = fmaf(w_lo[3], x0.w, acc_s);
                    acc_s = fmaf(w_hi_f[0], x1.x, acc_s);
                    acc_s = fmaf(w_hi_f[1], x1.y, acc_s);
                    acc_s = fmaf(w_hi_f[2], x1.z, acc_s);
                    d0_sum[t] = fmaf(w_hi_f[3], x1.w, acc_s);
                }
            }
        }
        const uint32_t b1_words[4] = { pre_hi.u[2].x, pre_hi.u[2].y, pre_hi.u[3].x, pre_hi.u[3].y };
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            float w_lo[4], w_hi_f[4];
            qwen4_px_nib8(b1_words[s], w_lo, w_hi_f);
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) {
                if (t < n_tok) {
                    const float4* bp = &sx4[static_cast<size_t>(t) * 544u + lane * 17u + 8u + s * 2u];
                    const float4 x0 = bp[0];
                    const float4 x1 = bp[1];
                    float acc_s = fmaf(w_lo[0], x0.x, d1_sum[t]);
                    acc_s = fmaf(w_lo[1], x0.y, acc_s);
                    acc_s = fmaf(w_lo[2], x0.z, acc_s);
                    acc_s = fmaf(w_lo[3], x0.w, acc_s);
                    acc_s = fmaf(w_hi_f[0], x1.x, acc_s);
                    acc_s = fmaf(w_hi_f[1], x1.y, acc_s);
                    acc_s = fmaf(w_hi_f[2], x1.z, acc_s);
                    d1_sum[t] = fmaf(w_hi_f[3], x1.w, acc_s);
                }
            }
        }

        const float2 d2f = __half22float2(pre_d2);
        uint32_t survive_mask = 0u;
#pragma unroll
        for (uint32_t t = 0u; t < T; ++t) {
            if (t < n_tok) {
                const float2 xb = *reinterpret_cast<const float2*>(&s_xbias[t][2u * lane]);
                const float lane_hi = fmaf(
                    d2f.x, fmaf(16.0f, d0_sum[t], xb.x),
                    fmaf(d2f.y, fmaf(16.0f, d1_sum[t], xb.y), 0.0f)
                );
                const float dot_hi = warp_reduce_sum(lane_hi);
                if (lane == 0u) {
                    const float xn = s_xnorm[t];
                    const float ub = fmaf(pre_rnorm, xn, dot_hi) + 1e-4f * xn + 1e-4f;
                    if (ub >= s_lb[warp][t]) {
                        survive_mask |= (1u << t);
                    }
                }
            }
        }
        survive_mask = __shfl_sync(0xFFFFFFFFu, survive_mask, 0);

        if (survive_mask != 0u) {
            const size_t row_blk = static_cast<size_t>(r) * 64u;
            float acc_ex[T];
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) acc_ex[t] = 0.0f;
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t b = blk_lane + k * 8u;
                const uint2 q = __ldg(&wq[row_blk * 4u + b * 4u + sub]);
                const float dsc = __half2float(__ldg(&w_scales[row_blk + b]));
                const uint32_t s4_off = s4_ex_base + k * 68u;
#pragma unroll
                for (uint32_t t = 0u; t < T; ++t) {
                    if ((survive_mask >> t) & 1u) {
                        const float4 xf0 = sx4[static_cast<size_t>(t) * 544u + s4_off];
                        const float4 xf1 = sx4[static_cast<size_t>(t) * 544u + s4_off + 1u];
                        acc_ex[t] = fmaf(dsc, qwen4_px_dot8(q, xf0, xf1), acc_ex[t]);
                    }
                }
            }
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) {
                if ((survive_mask >> t) & 1u) {
                    const float dot_ex = warp_reduce_sum(acc_ex[t]);
                    if (lane == 0u) {
                        const float bv = s_val[warp][t];
                        const uint32_t bi = s_idx[warp][t];
                        if (dot_ex > bv || (dot_ex == bv && r < bi)) {
                            s_val[warp][t] = dot_ex;
                            s_idx[warp][t] = r;
                        }
                        if (dot_ex > s_lb[warp][t]) {
                            s_lb[warp][t] = dot_ex;
                            atomicMax(&g_lb_u32[t], qwen4_f32_to_ordered_u32(dot_ex));
                        }
                    }
                }
            }
        }

        if ((iter & 7u) == 7u && lane == 0u) {
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) {
                if (t < n_tok) {
                    const float glb = qwen4_ordered_u32_to_f32(__ldcg(&g_lb_u32[t]));
                    if (glb > s_lb[warp][t]) s_lb[warp][t] = glb;
                }
            }
        }
        ++iter;
    }

    __syncthreads();

    if (warp < T && warp < n_tok) {
        const uint32_t t = warp;
        float bv = (lane < 16u) ? s_val[lane][t] : -INFINITY;
        uint32_t bi = (lane < 16u) ? s_idx[lane][t] : 0xFFFFFFFFu;
        warp_argmax(bv, bi);
        if (lane == 0u) {
            partial_vals[static_cast<size_t>(t) * gridDim.x + blockIdx.x] = bv;
            partial_idxs[static_cast<size_t>(t) * gridDim.x + blockIdx.x] = bi;
        }
    }

    if (done_counter != nullptr) {
        __syncthreads();
        if (threadIdx.x == 0u) {
            __threadfence();
            const unsigned int prev = atomicInc(done_counter, gridDim.x - 1u);
            s_last = (prev == gridDim.x - 1u);
        }
        __syncthreads();
        if (!s_last) return;
        __threadfence();

        if (warp < T && warp < n_tok) {
            const uint32_t t = warp;
            const float* pvals = partial_vals + static_cast<size_t>(t) * gridDim.x;
            const uint32_t* pidxs = partial_idxs + static_cast<size_t>(t) * gridDim.x;
            float bv = -INFINITY;
            uint32_t bi = 0xFFFFFFFFu;
            for (uint32_t i = lane; i < gridDim.x; i += 32u) {
                const float v = __ldcg(&pvals[i]);
                const uint32_t ix = __ldcg(&pidxs[i]);
                if (v > bv || (v == bv && ix < bi)) {
                    bv = v;
                    bi = ix;
                }
            }
            warp_argmax(bv, bi);
            if (lane == 0u) {
                out_tokens[t] = bi;
                if (update_state && t == 0u && state != nullptr) {
                    state->out_tok = bi;
                    state->cur_tok = bi;
                    state->cur_pos = loopy_ld_act(&state->cur_pos) + 1u;
                    const uint32_t chain_len = loopy_ld_act(&state->chain_len);
                    if (chain_len < 64u) {
                        state->chain_tokens[chain_len] = bi;
                        state->chain_len = chain_len + 1u;
                    }
                }
            }
        }
    }
}

// Tensor-Core (mma.sync.aligned.m16n8k16) B=4 bit-plane pruned LM head (n_tok = 5..16).
// 8 or 16 warps/CTA (128 or 256 vocab rows per wave), normalized x/x_norm FP16 in SMEM; computes conservative
// high-bitplane upper bound via Tensor Cores and evaluates surviving rows with exact FP32 PX dot.
template <uint32_t T, uint32_t WARPS = (T > 8u ? 16u : 8u)>
__global__ void __launch_bounds__(WARPS * 32u, (WARPS == 16u) ? 1 : 2) qwen4_lm_head_q8_0_ntok_prune4_mma_stage1_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    const uint32_t* __restrict__ w_hi,
    const __half* __restrict__ w_r_norm,
    uint32_t n_rows,
    const float* __restrict__ x,
    const float* __restrict__ x_norm_in,
    uint32_t* __restrict__ g_lb_u32,
    float* __restrict__ partial_vals,
    uint32_t* __restrict__ partial_idxs,
    unsigned int* __restrict__ done_counter,
    uint32_t* __restrict__ out_tokens,
    DeviceStepState* __restrict__ state,
    int update_state,
    uint32_t n_tok
) {
    constexpr uint32_t BLOCK_THREADS = WARPS * 32u;
    constexpr uint32_t ROWS_PER_TILE = WARPS * 16u;
    constexpr uint32_t NT = T / 8u;
    constexpr uint32_t SM_STRIDE_H2 = 1028u;
    extern __shared__ uint32_t qwen4_lmh_mma_smem[];
    __shared__ float s_val[WARPS][T];
    __shared__ uint32_t s_idx[WARPS][T];
    __shared__ float s_lb[WARPS][T];
    __shared__ float s_xnorm[T];
    __shared__ float s_lb_init[T];
    __shared__ bool s_last;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gid = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;

    uint32_t* sm_h2 = qwen4_lmh_mma_smem;
    const float4* x4 = reinterpret_cast<const float4*>(x);
#pragma unroll
    for (uint32_t t = 0u; t < T; ++t) {
        if (t < n_tok) {
            const float xn_t = loopy_ld_act(&x_norm_in[t]);
            const float inv_xn = (xn_t > 1e-12f) ? (1.0f / xn_t) : 0.0f;
            if (threadIdx.x == 0u) {
                s_xnorm[t] = xn_t;
                s_lb_init[t] = qwen4_ordered_u32_to_f32(loopy_ld_act(&g_lb_u32[t]));
            }
            for (uint32_t i = threadIdx.x; i < 512u; i += BLOCK_THREADS) {
                const float4 xv = loopy_ld_act(&x4[static_cast<size_t>(t) * 512u + i]);
                Half2U32 h0, h1;
                h0.h2 = __floats2half2_rn(xv.x * inv_xn, xv.y * inv_xn);
                h1.h2 = __floats2half2_rn(xv.z * inv_xn, xv.w * inv_xn);
                sm_h2[static_cast<size_t>(t) * SM_STRIDE_H2 + i * 2u]      = h0.u32;
                sm_h2[static_cast<size_t>(t) * SM_STRIDE_H2 + i * 2u + 1u] = h1.u32;
            }
        }
    }
    __syncthreads();

    if (lane < n_tok && lane < T) {
        s_val[warp][lane] = -INFINITY;
        s_idx[warp][lane] = 0xFFFFFFFFu;
        s_lb[warp][lane] = s_lb_init[lane];
    }
    __syncwarp();

    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);
    const uint4* w_hi_u4 = reinterpret_cast<const uint4*>(w_hi);
    const __half2 h_bias = __floats2half2_rn(1024.0f, 1024.0f);
    const __half2 h_16 = __floats2half2_rn(16.0f, 16.0f);
    const __half2 h_neg_120_5 = __floats2half2_rn(-120.5f, -120.5f);
    auto unpack_hi_a = [&](uint32_t word, __half2 dx16, __half2 nb) -> uint32_t {
        const uint32_t u = (word >> (((tig & 1u) << 4) + ((tig & 2u) << 1))) & 0x00000F0Fu;
        Half2U32 h;
        h.u32 = __byte_perm(u, 0x64646464u, 0x4140u);
        h.h2 = __hfma2(dx16, __hsub2(h.h2, h_bias), nb);
        return h.u32;
    };

    uint32_t iter = 0u;
    for (uint32_t r_tile_base = blockIdx.x * ROWS_PER_TILE; r_tile_base < n_rows; r_tile_base += gridDim.x * ROWS_PER_TILE) {
        const uint32_t r_base = r_tile_base + warp * 16u;
        const uint32_t r0 = r_base + gid;
        const uint32_t r1 = r0 + 8u;
        const bool v0 = (r0 < n_rows);
        const bool v1 = (r1 < n_rows);

        float acc[NT][4];
#pragma unroll
        for (uint32_t nt = 0u; nt < NT; ++nt) {
            acc[nt][0] = 0.0f;
            acc[nt][1] = 0.0f;
            acc[nt][2] = 0.0f;
            acc[nt][3] = 0.0f;
        }

        const size_t hi_base0 = static_cast<size_t>(v0 ? r0 : 0u) * 64u;
        const size_t hi_base1 = static_cast<size_t>(v1 ? r1 : 0u) * 64u;
        for (uint32_t b_base = 0u; b_base < 64u; b_base += 4u) {
            const uint4 w0_ld = v0 ? __ldg(&w_hi_u4[hi_base0 + b_base + tig]) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 w1_ld = v1 ? __ldg(&w_hi_u4[hi_base1 + b_base + tig]) : make_uint4(0u, 0u, 0u, 0u);
            const uint16_t d0_ld = v0 ? __half_as_ushort(__ldg(&w_scales[hi_base0 + b_base + tig])) : 0u;
            const uint16_t d1_ld = v1 ? __half_as_ushort(__ldg(&w_scales[hi_base1 + b_base + tig])) : 0u;

#pragma unroll
            for (uint32_t bk = 0u; bk < 4u; ++bk) {
                const uint32_t src_lane = (lane & ~3u) + bk;
                const uint4 w0_b = make_uint4(
                    __shfl_sync(0xFFFFFFFFu, w0_ld.x, src_lane),
                    __shfl_sync(0xFFFFFFFFu, w0_ld.y, src_lane),
                    __shfl_sync(0xFFFFFFFFu, w0_ld.z, src_lane),
                    __shfl_sync(0xFFFFFFFFu, w0_ld.w, src_lane));
                const uint4 w1_b = make_uint4(
                    __shfl_sync(0xFFFFFFFFu, w1_ld.x, src_lane),
                    __shfl_sync(0xFFFFFFFFu, w1_ld.y, src_lane),
                    __shfl_sync(0xFFFFFFFFu, w1_ld.z, src_lane),
                    __shfl_sync(0xFFFFFFFFu, w1_ld.w, src_lane));
                const __half2 d0_h2 = __half2half2(__ushort_as_half(static_cast<uint16_t>(__shfl_sync(0xFFFFFFFFu, d0_ld, src_lane))));
                const __half2 d1_h2 = __half2half2(__ushort_as_half(static_cast<uint16_t>(__shfl_sync(0xFFFFFFFFu, d1_ld, src_lane))));
                const __half2 d0_x16 = __hmul2(d0_h2, h_16);
                const __half2 d1_x16 = __hmul2(d1_h2, h_16);
                const __half2 d0_nb = __hmul2(d0_h2, h_neg_120_5);
                const __half2 d1_nb = __hmul2(d1_h2, h_neg_120_5);

                const uint32_t b = b_base + bk;
                {
                    const uint32_t a0 = unpack_hi_a(w0_b.x, d0_x16, d0_nb);
                    const uint32_t a1 = unpack_hi_a(w1_b.x, d1_x16, d1_nb);
                    const uint32_t a2 = unpack_hi_a(w0_b.y, d0_x16, d0_nb);
                    const uint32_t a3 = unpack_hi_a(w1_b.y, d1_x16, d1_nb);
#pragma unroll
                    for (uint32_t nt = 0u; nt < NT; ++nt) {
                        const uint32_t t_col = min(nt * 8u + gid, n_tok - 1u);
                        const uint32_t* bp = sm_h2 + static_cast<size_t>(t_col) * SM_STRIDE_H2 + b * 16u;
                        qwen4_mma_m16n8k16_f32(
                            acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                            a0, a1, a2, a3, bp[tig], bp[4u + tig],
                            acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
                    }
                }
                {
                    const uint32_t a0 = unpack_hi_a(w0_b.z, d0_x16, d0_nb);
                    const uint32_t a1 = unpack_hi_a(w1_b.z, d1_x16, d1_nb);
                    const uint32_t a2 = unpack_hi_a(w0_b.w, d0_x16, d0_nb);
                    const uint32_t a3 = unpack_hi_a(w1_b.w, d1_x16, d1_nb);
#pragma unroll
                    for (uint32_t nt = 0u; nt < NT; ++nt) {
                        const uint32_t t_col = min(nt * 8u + gid, n_tok - 1u);
                        const uint32_t* bp = sm_h2 + static_cast<size_t>(t_col) * SM_STRIDE_H2 + b * 16u;
                        qwen4_mma_m16n8k16_f32(
                            acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                            a0, a1, a2, a3, bp[8u + tig], bp[12u + tig],
                            acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
                    }
                }
            }
        }

        const float rn0 = v0 ? __half2float(__ldg(&w_r_norm[r0])) : 0.0f;
        const float rn1 = v1 ? __half2float(__ldg(&w_r_norm[r1])) : 0.0f;
        uint32_t m0 = 0u, m1 = 0u;
#pragma unroll
        for (uint32_t nt = 0u; nt < NT; ++nt) {
#pragma unroll
            for (uint32_t e = 0u; e < 2u; ++e) {
                const uint32_t t = nt * 8u + tig * 2u + e;
                if (t < n_tok) {
                    const float xn = s_xnorm[t];
                    const float lb = s_lb[warp][t];
                    if (v0) {
                        const float dot0 = (e == 0u) ? acc[nt][0] : acc[nt][1];
                        const float ub0 = fmaf(fmaf(1.15f, rn0, dot0), xn, 4e-3f * xn + 3e-3f * fabsf(dot0) * xn + 1e-3f);
                        if (ub0 >= lb) m0 |= (1u << t);
                    }
                    if (v1) {
                        const float dot1 = (e == 0u) ? acc[nt][2] : acc[nt][3];
                        const float ub1 = fmaf(fmaf(1.15f, rn1, dot1), xn, 4e-3f * xn + 3e-3f * fabsf(dot1) * xn + 1e-3f);
                        if (ub1 >= lb) m1 |= (1u << t);
                    }
                }
            }
        }
        m0 |= __shfl_xor_sync(0xFFFFFFFFu, m0, 1u);
        m0 |= __shfl_xor_sync(0xFFFFFFFFu, m0, 2u);
        m1 |= __shfl_xor_sync(0xFFFFFFFFu, m1, 1u);
        m1 |= __shfl_xor_sync(0xFFFFFFFFu, m1, 2u);

        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t my_r = (pass == 0u) ? r0 : r1;
            const uint32_t my_m = (pass == 0u) ? m0 : m1;
            uint32_t bits = __ballot_sync(0xFFFFFFFFu, (tig == 0u) && (my_m != 0u));
            while (bits != 0u) {
                const uint32_t leader = static_cast<uint32_t>(__ffs(static_cast<int>(bits)) - 1);
                bits &= (bits - 1u);
                const uint32_t sr = __shfl_sync(0xFFFFFFFFu, my_r, leader);
                const uint32_t sm = __shfl_sync(0xFFFFFFFFu, my_m, leader);
                const size_t row_blk = static_cast<size_t>(sr) * 64u;
                float acc_ex[T];
#pragma unroll
                for (uint32_t t = 0u; t < T; ++t) acc_ex[t] = 0.0f;
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint32_t b = blk_lane + k * 8u;
                    const uint2 q = __ldg(&wq[row_blk * 4u + b * 4u + sub]);
                    const float dsc = __half2float(__ldg(&w_scales[row_blk + b]));
                    float w[8];
                    qwen4_px_w8(q, w);
                    const uint32_t x4_off = (b << 3) + (sub << 1);
#pragma unroll
                    for (uint32_t t = 0u; t < T; ++t) {
                        if ((sm >> t) & 1u) {
                            const float4 xf0 = loopy_ld_act(&x4[static_cast<size_t>(t) * 512u + x4_off]);
                            const float4 xf1 = loopy_ld_act(&x4[static_cast<size_t>(t) * 512u + x4_off + 1u]);
                            acc_ex[t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0, xf1), acc_ex[t]);
                        }
                    }
                }
#pragma unroll
                for (uint32_t t = 0u; t < T; ++t) {
                    if ((sm >> t) & 1u) {
                        const float dot_ex = warp_reduce_sum(acc_ex[t]);
                        if (lane == 0u) {
                            const float bv = s_val[warp][t];
                            const uint32_t bi = s_idx[warp][t];
                            if (dot_ex > bv || (dot_ex == bv && sr < bi)) {
                                s_val[warp][t] = dot_ex;
                                s_idx[warp][t] = sr;
                            }
                            if (dot_ex > s_lb[warp][t]) {
                                s_lb[warp][t] = dot_ex;
                                atomicMax(&g_lb_u32[t], qwen4_f32_to_ordered_u32(dot_ex));
                            }
                        }
                    }
                }
            }
        }
        __syncwarp();

        if ((iter & 1u) == 1u && lane == 0u) {
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) {
                if (t < n_tok) {
                    const float glb = qwen4_ordered_u32_to_f32(__ldcg(&g_lb_u32[t]));
                    if (glb > s_lb[warp][t]) s_lb[warp][t] = glb;
                }
            }
        }
        __syncwarp();
        ++iter;
    }

    __syncthreads();

    for (uint32_t t = warp; t < n_tok; t += WARPS) {
        float bv = (lane < WARPS) ? s_val[lane][t] : -INFINITY;
        uint32_t bi = (lane < WARPS) ? s_idx[lane][t] : 0xFFFFFFFFu;
        warp_argmax(bv, bi);
        if (lane == 0u) {
            partial_vals[static_cast<size_t>(t) * gridDim.x + blockIdx.x] = bv;
            partial_idxs[static_cast<size_t>(t) * gridDim.x + blockIdx.x] = bi;
        }
    }

    if (done_counter != nullptr) {
        __syncthreads();
        if (threadIdx.x == 0u) {
            __threadfence();
            const unsigned int prev = atomicInc(done_counter, gridDim.x - 1u);
            s_last = (prev == gridDim.x - 1u);
        }
        __syncthreads();
        if (!s_last) return;
        __threadfence();

        for (uint32_t t = warp; t < n_tok; t += WARPS) {
            const float* pvals = partial_vals + static_cast<size_t>(t) * gridDim.x;
            const uint32_t* pidxs = partial_idxs + static_cast<size_t>(t) * gridDim.x;
            float bv = -INFINITY;
            uint32_t bi = 0xFFFFFFFFu;
            for (uint32_t i = lane; i < gridDim.x; i += 32u) {
                const float v = __ldcg(&pvals[i]);
                const uint32_t ix = __ldcg(&pidxs[i]);
                if (v > bv || (v == bv && ix < bi)) {
                    bv = v;
                    bi = ix;
                }
            }
            warp_argmax(bv, bi);
            if (lane == 0u) {
                out_tokens[t] = bi;
                if (update_state && t == 0u && state != nullptr) {
                    state->out_tok = bi;
                    state->cur_tok = bi;
                    state->cur_pos = loopy_ld_act(&state->cur_pos) + 1u;
                    const uint32_t chain_len = loopy_ld_act(&state->chain_len);
                    if (chain_len < 64u) {
                        state->chain_tokens[chain_len] = bi;
                        state->chain_len = chain_len + 1u;
                    }
                }
            }
        }
    }
}

// Single-pass B=4 bit-plane pruned LM head storing activations as __half2 in SMEM (5..16 tokens)
// and running exact FP32 dot against global L2-cached x only for surviving candidates.
template <uint32_t T>
__global__ void __launch_bounds__(512) qwen4_lm_head_q8_0_ntok_prune4_h2_stage1_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    const uint32_t* __restrict__ w_hi,
    const __half* __restrict__ w_r_norm,
    uint32_t n_rows,
    const float* __restrict__ x,
    const float* __restrict__ x_norm_in,
    uint32_t* __restrict__ g_lb_u32,
    float* __restrict__ partial_vals,
    uint32_t* __restrict__ partial_idxs,
    unsigned int* __restrict__ done_counter,
    uint32_t* __restrict__ out_tokens,
    DeviceStepState* __restrict__ state,
    int update_state,
    uint32_t n_tok
) {
    extern __shared__ uint2 qwen4_smem_u2[];
    __shared__ __align__(8) float s_xbias[T][64];
    __shared__ float s_val[16][T];
    __shared__ uint32_t s_idx[16][T];
    __shared__ float s_lb[16][T];
    __shared__ float s_xnorm[T];
    __shared__ float s_lb_init[T];
    __shared__ bool s_last;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t r0 = blockIdx.x * 16u + warp;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);
    const uint2* w_hi_u2 = reinterpret_cast<const uint2*>(w_hi);
    const __half2* w_scales2 = reinterpret_cast<const __half2*>(w_scales);

    Qwen4U32x8 pre_hi;
    __half2 pre_d2 = __floats2half2_rn(0.0f, 0.0f);
    float pre_rnorm = 0.0f;
    if (r0 < n_rows) {
        pre_hi = qwen4_ldg256_u2x4(&w_hi_u2[static_cast<size_t>(r0) * 128u + lane * 4u]);
        pre_d2 = __ldg(&w_scales2[static_cast<size_t>(r0) * 32u + lane]);
        pre_rnorm = __half2float(__ldg(&w_r_norm[r0]));
    }
    LOOPY_PDL_ENTRY();

    uint2* sh2 = qwen4_smem_u2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint32_t b_st = threadIdx.x >> 3;
    const uint32_t c8_st = threadIdx.x & 7u;
    const uint32_t dst_st = (b_st >> 1) * 17u + (b_st & 1u) * 8u + c8_st;
#pragma unroll
    for (uint32_t t = 0u; t < T; ++t) {
        if (t < n_tok) {
            const float xn_t = loopy_ld_act(&x_norm_in[t]);
            const float inv_xn = (xn_t > 1e-12f) ? (1.0f / xn_t) : 0.0f;
            if (threadIdx.x == 0u) {
                s_xnorm[t] = xn_t;
                s_lb_init[t] = qwen4_ordered_u32_to_f32(loopy_ld_act(&g_lb_u32[t]));
            }
            const float4 xv = loopy_ld_act(&x4[static_cast<size_t>(t) * 512u + threadIdx.x]);
            Half2U32 h0, h1;
            h0.h2 = __floats2half2_rn(xv.x * inv_xn, xv.y * inv_xn);
            h1.h2 = __floats2half2_rn(xv.z * inv_xn, xv.w * inv_xn);
            sh2[static_cast<size_t>(t) * 544u + dst_st] = make_uint2(h0.u32, h1.u32);
            float s4 = ((xv.x + xv.y) + (xv.z + xv.w)) * inv_xn;
            s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 4u);
            s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 2u);
            s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 1u);
            if (c8_st == 0u) {
                s_xbias[t][b_st] = -120.5f * s4;
            }
        }
    }
    __syncthreads();

    if (lane < T && lane < n_tok) {
        s_val[warp][lane] = -INFINITY;
        s_idx[warp][lane] = 0xFFFFFFFFu;
        s_lb[warp][lane] = s_lb_init[lane];
    }
    __syncwarp();

    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const __half2 hzero = __floats2half2_rn(0.0f, 0.0f);

    uint32_t iter = 0u;
    for (uint32_t r = r0; r < n_rows; r += gridDim.x * 16u) {
        if (iter > 0u) {
            pre_hi = qwen4_ldg256_u2x4(&w_hi_u2[static_cast<size_t>(r) * 128u + lane * 4u]);
            pre_d2 = __ldg(&w_scales2[static_cast<size_t>(r) * 32u + lane]);
            pre_rnorm = __half2float(__ldg(&w_r_norm[r]));
        }

        constexpr uint32_t TK = 4u;
        uint32_t survive_mask = 0u;
#pragma unroll
        for (uint32_t tc = 0u; tc < T; tc += TK) {
            if (tc < n_tok) {
                __half2 d_sum[TK];
#pragma unroll
                for (uint32_t k = 0u; k < TK; ++k) d_sum[k] = hzero;
                float lane_hi[TK];
                const uint32_t b0_words[4] = { pre_hi.u[0].x, pre_hi.u[0].y, pre_hi.u[1].x, pre_hi.u[1].y };
#pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    __half2 wh[4];
                    qwen4_px_nib8_h2(b0_words[s], wh);
#pragma unroll
                    for (uint32_t k = 0u; k < TK; ++k) {
                        const uint32_t t = tc + k;
                        if (t < n_tok) {
                            const uint2* bp = &sh2[static_cast<size_t>(t) * 544u + lane * 17u + s * 2u];
                            const uint2 p0 = bp[0];
                            const uint2 p1 = bp[1];
                            Half2U32 u;
                            u.u32 = p0.x; d_sum[k] = __hfma2(wh[0], u.h2, d_sum[k]);
                            u.u32 = p0.y; d_sum[k] = __hfma2(wh[1], u.h2, d_sum[k]);
                            u.u32 = p1.x; d_sum[k] = __hfma2(wh[2], u.h2, d_sum[k]);
                            u.u32 = p1.y; d_sum[k] = __hfma2(wh[3], u.h2, d_sum[k]);
                        }
                    }
                }
                {
                    const float dx = __low2float(pre_d2);
#pragma unroll
                    for (uint32_t k = 0u; k < TK; ++k) {
                        const uint32_t t = tc + k;
                        if (t < n_tok) {
                            const float2 ds = __half22float2(d_sum[k]);
                            lane_hi[k] = dx * fmaf(16.0f, ds.x + ds.y, s_xbias[t][2u * lane]);
                            d_sum[k] = hzero;
                        }
                    }
                }
                const uint32_t b1_words[4] = { pre_hi.u[2].x, pre_hi.u[2].y, pre_hi.u[3].x, pre_hi.u[3].y };
#pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    __half2 wh[4];
                    qwen4_px_nib8_h2(b1_words[s], wh);
#pragma unroll
                    for (uint32_t k = 0u; k < TK; ++k) {
                        const uint32_t t = tc + k;
                        if (t < n_tok) {
                            const uint2* bp = &sh2[static_cast<size_t>(t) * 544u + lane * 17u + 8u + s * 2u];
                            const uint2 p0 = bp[0];
                            const uint2 p1 = bp[1];
                            Half2U32 u;
                            u.u32 = p0.x; d_sum[k] = __hfma2(wh[0], u.h2, d_sum[k]);
                            u.u32 = p0.y; d_sum[k] = __hfma2(wh[1], u.h2, d_sum[k]);
                            u.u32 = p1.x; d_sum[k] = __hfma2(wh[2], u.h2, d_sum[k]);
                            u.u32 = p1.y; d_sum[k] = __hfma2(wh[3], u.h2, d_sum[k]);
                        }
                    }
                }
                {
                    const float dy = __high2float(pre_d2);
#pragma unroll
                    for (uint32_t k = 0u; k < TK; ++k) {
                        const uint32_t t = tc + k;
                        if (t < n_tok) {
                            const float2 ds = __half22float2(d_sum[k]);
                            const float lhi = fmaf(dy, fmaf(16.0f, ds.x + ds.y, s_xbias[t][2u * lane + 1u]), lane_hi[k]);
                            const float dot_hi = warp_reduce_sum(lhi);
                            if (lane == 0u) {
                                const float xn = s_xnorm[t];
                                const float ub = fmaf(fmaf(1.15f, pre_rnorm, dot_hi), xn, 3e-3f * xn + 2e-3f * fabsf(dot_hi) * xn + 1e-3f);
                                if (ub >= s_lb[warp][t]) {
                                    survive_mask |= (1u << t);
                                }
                            }
                        }
                    }
                }
            }
        }
        survive_mask = __shfl_sync(0xFFFFFFFFu, survive_mask, 0);

        if (survive_mask != 0u) {
            const size_t row_blk = static_cast<size_t>(r) * 64u;
            float acc_ex[T];
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) acc_ex[t] = 0.0f;
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t b = blk_lane + k * 8u;
                const uint2 q = __ldg(&wq[row_blk * 4u + b * 4u + sub]);
                const float dsc = __half2float(__ldg(&w_scales[row_blk + b]));
                float w[8];
                qwen4_px_w8(q, w);
                const uint32_t x4_off = (b << 3) + (sub << 1);
#pragma unroll
                for (uint32_t t = 0u; t < T; ++t) {
                    if ((survive_mask >> t) & 1u) {
                        const float4 xf0 = loopy_ld_act(&x4[static_cast<size_t>(t) * 512u + x4_off]);
                        const float4 xf1 = loopy_ld_act(&x4[static_cast<size_t>(t) * 512u + x4_off + 1u]);
                        acc_ex[t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0, xf1), acc_ex[t]);
                    }
                }
            }
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) {
                if ((survive_mask >> t) & 1u) {
                    const float dot_ex = warp_reduce_sum(acc_ex[t]);
                    if (lane == 0u) {
                        const float bv = s_val[warp][t];
                        const uint32_t bi = s_idx[warp][t];
                        if (dot_ex > bv || (dot_ex == bv && r < bi)) {
                            s_val[warp][t] = dot_ex;
                            s_idx[warp][t] = r;
                        }
                        if (dot_ex > s_lb[warp][t]) {
                            s_lb[warp][t] = dot_ex;
                            atomicMax(&g_lb_u32[t], qwen4_f32_to_ordered_u32(dot_ex));
                        }
                    }
                }
            }
        }

        if ((iter & 7u) == 7u && lane == 0u) {
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) {
                if (t < n_tok) {
                    const float glb = qwen4_ordered_u32_to_f32(__ldcg(&g_lb_u32[t]));
                    if (glb > s_lb[warp][t]) s_lb[warp][t] = glb;
                }
            }
        }
        ++iter;
    }

    __syncthreads();

    if (warp < T && warp < n_tok) {
        const uint32_t t = warp;
        float bv = (lane < 16u) ? s_val[lane][t] : -INFINITY;
        uint32_t bi = (lane < 16u) ? s_idx[lane][t] : 0xFFFFFFFFu;
        warp_argmax(bv, bi);
        if (lane == 0u) {
            partial_vals[static_cast<size_t>(t) * gridDim.x + blockIdx.x] = bv;
            partial_idxs[static_cast<size_t>(t) * gridDim.x + blockIdx.x] = bi;
        }
    }

    if (done_counter != nullptr) {
        __syncthreads();
        if (threadIdx.x == 0u) {
            __threadfence();
            const unsigned int prev = atomicInc(done_counter, gridDim.x - 1u);
            s_last = (prev == gridDim.x - 1u);
        }
        __syncthreads();
        if (!s_last) return;
        __threadfence();

        if (warp < T && warp < n_tok) {
            const uint32_t t = warp;
            const float* pvals = partial_vals + static_cast<size_t>(t) * gridDim.x;
            const uint32_t* pidxs = partial_idxs + static_cast<size_t>(t) * gridDim.x;
            float bv = -INFINITY;
            uint32_t bi = 0xFFFFFFFFu;
            for (uint32_t i = lane; i < gridDim.x; i += 32u) {
                const float v = __ldcg(&pvals[i]);
                const uint32_t ix = __ldcg(&pidxs[i]);
                if (v > bv || (v == bv && ix < bi)) {
                    bv = v;
                    bi = ix;
                }
            }
            warp_argmax(bv, bi);
            if (lane == 0u) {
                out_tokens[t] = bi;
                if (update_state && t == 0u && state != nullptr) {
                    state->out_tok = bi;
                    state->cur_tok = bi;
                    state->cur_pos = loopy_ld_act(&state->cur_pos) + 1u;
                    const uint32_t chain_len = loopy_ld_act(&state->chain_len);
                    if (chain_len < 64u) {
                        state->chain_tokens[chain_len] = bi;
                        state->chain_len = chain_len + 1u;
                    }
                }
            }
        }
    }
}

__global__ void qwen4_lm_head_q8_0_logits_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ logits,
    int px
) {
    extern __shared__ float qwen4_smem_f32[];
    const uint32_t t = blockIdx.y;
    if (t >= n_tok) return;

    const uint32_t n_blocks = n_cols / 32u;
    const float* xptr = x + static_cast<size_t>(t) * n_cols;
    const bool use_smem = px ? (n_cols <= QWEN4_SMEM_MAX_HALFS / 2u) : (n_cols <= QWEN4_SMEM_MAX_HALFS);
    if (use_smem) {
        if (px) {
            qwen4_load_f32_smem_cta(xptr, n_cols, qwen4_smem_f32);
        } else {
            qwen4_load_f32_to_h2_smem_cta(xptr, n_cols, reinterpret_cast<uint2*>(qwen4_smem_f32));
        }
        __syncthreads();
    }

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t r = blockIdx.x * n_warps + warp;
    if (r >= n_rows) return;

    const size_t row_blk = static_cast<size_t>(r) * n_blocks;
    const uint2* r_qs = reinterpret_cast<const uint2*>(w_qs) + row_blk * 4u;
    const __half* r_sc = w_scales + row_blk;
    const uint4* sm_u4 = reinterpret_cast<const uint4*>(qwen4_smem_f32);
    const float4* gx4 = reinterpret_cast<const float4*>(xptr);

    float acc = 0.0f;
    if (px) {
        const float4* xs4 = use_smem ? reinterpret_cast<const float4*>(qwen4_smem_f32) : gx4;
        for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
            const uint32_t idx8 = b * 4u + sub;
            acc = fmaf(__half2float(__ldg(&r_sc[b])),
                       qwen4_px_dot8(__ldg(&r_qs[idx8]), xs4[idx8 * 2u], xs4[idx8 * 2u + 1u]), acc);
        }
    } else if (use_smem) {
        for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
            const uint32_t idx8 = b * 4u + sub;
            acc += qwen4_dot_q8_x8_h2_u4(__ldg(&r_qs[idx8]), __ldg(&r_sc[b]), sm_u4[idx8]);
        }
    } else {
        for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
            const uint32_t idx8 = b * 4u + sub;
            const uint2 q = __ldg(&r_qs[idx8]);
            const float d = __half2float(__ldg(&r_sc[b]));
            acc = fmaf(d, dot_s8x4_f4(static_cast<int32_t>(q.x), loopy_ld_act(&gx4[idx8 * 2u]))
                        + dot_s8x4_f4(static_cast<int32_t>(q.y), loopy_ld_act(&gx4[idx8 * 2u + 1u])), acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        logits[static_cast<size_t>(t) * n_rows + r] = acc;
    }
}

// ---------------------------------------------------------------------------
// 4. Dense GEMV (Zero-I2F 0x4800) & Tensor Core MMA GEMM (Q8_0, Q4_K, Q6_K, BF16, F32)
// ---------------------------------------------------------------------------

// 1-row/CTA, 256-thread/row, 0-SMEM zero-I2F Q8_0 GEMV for small-n_rows / large-K
// (hc_*_down_inject [260, 8192] x 80 = 181 MB/tok -> 260 CTAs, 64 blocks/iter = 2 KB coalesced!).
// PF: the first QWEN4_GEMV_PF_ITERS iterations' weights are loaded into registers before the
// PDL wait, so a CTA that launches early streams weights while the previous kernel finishes.
// The accumulation order is unchanged, so the result is bit-identical with PF off.
#define QWEN4_GEMV_PF_ITERS 8u
// LOOPY_QWEN4_GEMV_PF: 0 = no pre-wait weight loads, 1 = 8 iterations, 2 = 16 iterations,
// 3 (default) = 8 iterations for rows of <= 64 Q8_0 blocks, else 16, for the LANE_W=32 Q8_0 GEMV
// (other kernels use their fixed prefetch for any non-zero mode).
static int qwen4_gemv_pf_mode() {
    static const int mode = [] {
        const char* e = getenv("LOOPY_QWEN4_GEMV_PF");
        if (e == nullptr || e[0] == '\0') return 3;
        if (e[0] == '0') return 0;
        if (e[0] == '1') return 1;
        if (e[0] == '3') return 3;
        return 2;
    }();
    return mode;
}
static bool qwen4_gemv_pf_enabled() {
    return qwen4_gemv_pf_mode() != 0;
}

// Kernel that launch_q8_0_gemm_packed runs for one token. The fused kernels that reproduce one
// of these routes check it, so a fused launch only ever replaces the route it matches.
enum Qwen4Q8Gemv1Route {
    QWEN4_Q8_GEMV1_SMALL_M,     // qwen4_gemv_q8_0_1tok_small_m_kernel
    QWEN4_Q8_GEMV1_LANE4,       // qwen4_gemv_q8_0_1tok_kernel<4>
    QWEN4_Q8_GEMV1_LANE16,      // qwen4_gemv_q8_0_1tok_kernel<16>
    QWEN4_Q8_GEMV1_LANE32_SMEM, // qwen4_gemv_q8_0_1tok_kernel<32>, x staged in SMEM (f16, or f32 with px)
    QWEN4_Q8_GEMV1_LANE32_GMEM, // qwen4_gemv_q8_0_1tok_kernel<32>, x read from global
};

// px = LOOPY_QWEN4_PX bit 1 is on (f32 x in SMEM halves the K that fits).
static Qwen4Q8Gemv1Route qwen4_q8_0_gemv1_route(uint32_t n_rows, uint32_t n_cols, int px) {
    const uint32_t n_blocks = n_cols / 32u;
    if (n_rows <= 512u && n_blocks >= 32u) return QWEN4_Q8_GEMV1_SMALL_M;
    if (n_blocks < 4u) return QWEN4_Q8_GEMV1_LANE4;
    if (n_blocks < 8u) return QWEN4_Q8_GEMV1_LANE16;
    const uint32_t smem_max = px ? QWEN4_SMEM_MAX_HALFS / 2u : QWEN4_SMEM_MAX_HALFS;
    return (n_cols <= smem_max) ? QWEN4_Q8_GEMV1_LANE32_SMEM : QWEN4_Q8_GEMV1_LANE32_GMEM;
}

// True when launch_f32_gemm runs qwen4_gemv_f32_1tok_small_m_kernel for one token.
static bool qwen4_f32_gemv1_small_m(uint32_t n_rows, uint32_t n_cols) {
    return n_rows > 0u && n_rows <= 512u && n_cols >= 512u && (n_cols & 3u) == 0u;
}

template <bool PF>
__global__ void qwen4_gemv_q8_0_1tok_small_m_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    float* __restrict__ out,
    int px
) {
    __shared__ float s_warp[8];
    const uint32_t r = blockIdx.x;
    if (r >= n_rows) {
        LOOPY_PDL_ENTRY();
        return;
    }

    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t blk_tid = threadIdx.x >> 2;  // 0..63 (64 blocks in flight per CTA!)
    const uint32_t sub = threadIdx.x & 3u;      // 0..3 (8 elems = uint2 per lane)
    const size_t row_blk = static_cast<size_t>(r) * n_blocks;
    const uint2* r_qs = reinterpret_cast<const uint2*>(w_qs) + row_blk * 4u;
    const __half* r_sc = w_scales + row_blk;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    uint32_t b0 = blk_tid;
    if (PF) {
        constexpr uint32_t NP = 4u;
        uint2 pq[NP];
        __half pd[NP];
#pragma unroll
        for (uint32_t i = 0; i < NP; ++i) {
            const uint32_t b = blk_tid + i * 64u;
            if (b < n_blocks) {
                pq[i] = __ldg(&r_qs[b * 4u + sub]);
                pd[i] = __ldg(&r_sc[b]);
            }
        }
        LOOPY_PDL_ENTRY();
#pragma unroll
        for (uint32_t i = 0; i < NP; ++i) {
            const uint32_t b = blk_tid + i * 64u;
            if (b < n_blocks) {
                const uint32_t idx8 = b * 4u + sub;
                const float4 xf0 = loopy_ld_act(&x4[idx8 * 2u]);
                const float4 xf1 = loopy_ld_act(&x4[idx8 * 2u + 1u]);
                if (px) {
                    acc = fmaf(__half2float(pd[i]), qwen4_px_dot8(pq[i], xf0, xf1), acc);
                    continue;
                }
                Half2U32 h0, h1, h2, h3;
                h0.h2 = __floats2half2_rn(xf0.x, xf0.y);
                h1.h2 = __floats2half2_rn(xf0.z, xf0.w);
                h2.h2 = __floats2half2_rn(xf1.x, xf1.y);
                h3.h2 = __floats2half2_rn(xf1.z, xf1.w);
                acc += qwen4_dot_q8_x8_h2_u4(pq[i], pd[i], make_uint4(h0.u32, h1.u32, h2.u32, h3.u32));
            }
        }
        b0 = blk_tid + NP * 64u;
    } else {
        LOOPY_PDL_ENTRY();
    }
#pragma unroll 4
    for (uint32_t b = b0; b < n_blocks; b += 64u) {
        const uint32_t idx8 = b * 4u + sub;
        const uint2 q = __ldg(&r_qs[idx8]);
        const __half d_h = __ldg(&r_sc[b]);
        const float4 xf0 = loopy_ld_act(&x4[idx8 * 2u]);
        const float4 xf1 = loopy_ld_act(&x4[idx8 * 2u + 1u]);
        if (px) {
            acc = fmaf(__half2float(d_h), qwen4_px_dot8(q, xf0, xf1), acc);
            continue;
        }
        Half2U32 h0, h1, h2, h3;
        h0.h2 = __floats2half2_rn(xf0.x, xf0.y);
        h1.h2 = __floats2half2_rn(xf0.z, xf0.w);
        h2.h2 = __floats2half2_rn(xf1.x, xf1.y);
        h3.h2 = __floats2half2_rn(xf1.z, xf1.w);
        acc += qwen4_dot_q8_x8_h2_u4(q, d_h, make_uint4(h0.u32, h1.u32, h2.u32, h3.u32));
    }
    const float total = block_reduce_sum(acc, s_warp);
    if (threadIdx.x == 0u) {
        out[r] = total;
    }
}

// Zero-I2F bank-conflict-free Q8_0 1-token GEMV: 4 lanes/block (8 blocks/warp = 256B coalesced!).
// LANE_W=32 for n_blocks >= 8 (8 blocks/iter), LANE_W=16 for n_blocks 4..7, LANE_W=4 for n_blocks 1..3.
// PF: see qwen4_gemv_q8_0_1tok_small_m_kernel (weights for the first iterations load before
// the PDL wait; accumulation order unchanged).
// px (LOOPY_QWEN4_PX bit 1): x stays f32 (in SMEM when n_cols <= QWEN4_SMEM_MAX_HALFS / 2,
// else read from global, same values either way) and each 8-element partial is
// fmaf(d, qwen4_px_dot8(q, x), acc).
template <uint32_t LANE_W, uint32_t NPF, bool PX, bool LDG256 = false>
__global__ void qwen4_gemv_q8_0_1tok_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    float* __restrict__ out
) {
    constexpr bool px = PX;
    extern __shared__ float qwen4_smem_f32[];
    const uint32_t n_blocks = n_cols / 32u;
    const bool use_smem = px ? (n_cols <= QWEN4_SMEM_MAX_HALFS / 2u) : (n_cols <= QWEN4_SMEM_MAX_HALFS);

    const uint32_t rows_per_cta = blockDim.x / LANE_W;
    const uint32_t local_row = threadIdx.x / LANE_W;
    const uint32_t group_lane = threadIdx.x & (LANE_W - 1u);
    const uint32_t blk_lane = group_lane >> 2;
    const uint32_t sub = group_lane & 3u;
    const uint32_t blk_step = LANE_W >> 2;
    const uint32_t r0 = blockIdx.x * rows_per_cta + local_row;
    const uint32_t r_stride = gridDim.x * rows_per_cta;

    constexpr bool PF = NPF > 0u;
    constexpr uint32_t NP = PF ? NPF : 1u;
    uint2 pq[NP];
    __half pd[NP];
    if (PF && use_smem && r0 < n_rows) {
        const size_t row_blk0 = static_cast<size_t>(r0) * n_blocks;
        const uint2* r_qs0 = reinterpret_cast<const uint2*>(w_qs) + row_blk0 * 4u;
        const __half* r_sc0 = w_scales + row_blk0;
#pragma unroll
        for (uint32_t i = 0; i < NP; ++i) {
            const uint32_t b = blk_lane + i * blk_step;
            if (b < n_blocks) {
                pq[i] = __ldg(&r_qs0[b * 4u + sub]);
                pd[i] = __ldg(&r_sc0[b]);
            }
        }
    }
    LOOPY_PDL_ENTRY();
    if (use_smem) {
        if (px) {
            qwen4_load_f32_split_smem_cta(x, n_cols, reinterpret_cast<float4*>(qwen4_smem_f32));
        } else {
            qwen4_load_f32_to_h2_smem_cta(x, n_cols, reinterpret_cast<uint2*>(qwen4_smem_f32));
        }
        __syncthreads();
    }

    const uint4* sm_u4 = reinterpret_cast<const uint4*>(qwen4_smem_f32);
    const float4* gx4 = reinterpret_cast<const float4*>(x);
    for (uint32_t r = r0; r < n_rows; r += r_stride) {
        const size_t row_blk = static_cast<size_t>(r) * n_blocks;
        const uint2* r_qs = reinterpret_cast<const uint2*>(w_qs) + row_blk * 4u;
        const __half* r_sc = w_scales + row_blk;
        const bool pf_row = PF && use_smem && (r == r0);
        float acc = 0.0f;
        if (px) {
            // SMEM holds the split layout (halves of chunk c at c and n8 + c); global x is interleaved.
            const float4* xs4 = use_smem ? reinterpret_cast<const float4*>(qwen4_smem_f32) : gx4;
            const uint32_t xm = use_smem ? 1u : 2u;
            const uint32_t xo = use_smem ? (n_cols >> 3) : 1u;
            uint32_t b0 = blk_lane;
            if (pf_row) {
#pragma unroll
                for (uint32_t i = 0; i < NP; ++i) {
                    const uint32_t b = blk_lane + i * blk_step;
                    if (b < n_blocks) {
                        const uint32_t idx8 = b * 4u + sub;
                        acc = fmaf(__half2float(pd[i]), qwen4_px_dot8(pq[i], xs4[idx8 * xm], xs4[idx8 * xm + xo]), acc);
                    }
                }
                b0 = blk_lane + NP * blk_step;
            }
            if (use_smem) {
                uint32_t b_rem = b0;
                if constexpr (LDG256 && LANE_W == 32u) {
                    uint32_t b_base = b0 - blk_lane;
                    const uint32_t quad_base = group_lane & ~3u;
                    for (; b_base + 32u <= n_blocks; b_base += 32u) {
                        const uint32_t b_ld = b_base + sub * 8u + blk_lane;
                        Qwen4U32x8 q4 = qwen4_ldg256_u2x4(&r_qs[b_ld * 4u]);
                        qwen4_xpose_quad_u2(q4, sub);
                        const float d_mine = __half2float(__ldg(&r_sc[b_ld]));
#pragma unroll
                        for (uint32_t kk = 0u; kk < 4u; ++kk) {
                            const uint32_t b = b_base + kk * 8u + blk_lane;
                            const uint32_t idx8 = b * 4u + sub;
                            const float d = __shfl_sync(0xffffffffu, d_mine, quad_base + kk);
                            acc = fmaf(d, qwen4_px_dot8(q4.u[kk], xs4[idx8 * xm], xs4[idx8 * xm + xo]), acc);
                        }
                    }
                    b_rem = b_base + blk_lane;
                }
#pragma unroll 4
                for (uint32_t b = b_rem; b < n_blocks; b += blk_step) {
                    const uint32_t idx8 = b * 4u + sub;
                    acc = fmaf(__half2float(__ldg(&r_sc[b])),
                               qwen4_px_dot8(__ldg(&r_qs[idx8]), xs4[idx8 * xm], xs4[idx8 * xm + xo]), acc);
                }
            } else {
                // x too large for SMEM: coherent global loads (PDL rule, see common.cuh).
                uint32_t b_rem = b0;
                if constexpr (LDG256 && LANE_W == 32u) {
                    uint32_t b_base = b0 - blk_lane;
                    const uint32_t quad_base = group_lane & ~3u;
                    for (; b_base + 32u <= n_blocks; b_base += 32u) {
                        const uint32_t b_ld = b_base + sub * 8u + blk_lane;
                        Qwen4U32x8 q4 = qwen4_ldg256_u2x4(&r_qs[b_ld * 4u]);
                        qwen4_xpose_quad_u2(q4, sub);
                        const float d_mine = __half2float(__ldg(&r_sc[b_ld]));
#pragma unroll
                        for (uint32_t kk = 0u; kk < 4u; ++kk) {
                            const uint32_t b = b_base + kk * 8u + blk_lane;
                            const uint32_t idx8 = b * 4u + sub;
                            const float d = __shfl_sync(0xffffffffu, d_mine, quad_base + kk);
                            acc = fmaf(d, qwen4_px_dot8(q4.u[kk], loopy_ld_act(&gx4[idx8 * xm]),
                                                        loopy_ld_act(&gx4[idx8 * xm + xo])), acc);
                        }
                    }
                    b_rem = b_base + blk_lane;
                }
#pragma unroll 4
                for (uint32_t b = b_rem; b < n_blocks; b += blk_step) {
                    const uint32_t idx8 = b * 4u + sub;
                    acc = fmaf(__half2float(__ldg(&r_sc[b])),
                               qwen4_px_dot8(__ldg(&r_qs[idx8]), loopy_ld_act(&gx4[idx8 * xm]),
                                             loopy_ld_act(&gx4[idx8 * xm + xo])), acc);
                }
            }
        } else if (use_smem) {
            uint32_t b0 = blk_lane;
            if (pf_row) {
#pragma unroll
                for (uint32_t i = 0; i < NP; ++i) {
                    const uint32_t b = blk_lane + i * blk_step;
                    if (b < n_blocks) {
                        acc += qwen4_dot_q8_x8_h2_u4(pq[i], pd[i], sm_u4[b * 4u + sub]);
                    }
                }
                b0 = blk_lane + NP * blk_step;
            }
            uint32_t b_rem = b0;
            if constexpr (LDG256 && LANE_W == 32u) {
                uint32_t b_base = b0 - blk_lane;
                const uint32_t quad_base = group_lane & ~3u;
                for (; b_base + 32u <= n_blocks; b_base += 32u) {
                    const uint32_t b_ld = b_base + sub * 8u + blk_lane;
                    Qwen4U32x8 q4 = qwen4_ldg256_u2x4(&r_qs[b_ld * 4u]);
                    qwen4_xpose_quad_u2(q4, sub);
                    const uint16_t d_u16 = __half_as_ushort(__ldg(&r_sc[b_ld]));
#pragma unroll
                    for (uint32_t kk = 0u; kk < 4u; ++kk) {
                        const uint32_t b = b_base + kk * 8u + blk_lane;
                        const uint32_t idx8 = b * 4u + sub;
                        const __half d_h = __ushort_as_half(static_cast<uint16_t>(
                            __shfl_sync(0xffffffffu, d_u16, quad_base + kk)));
                        acc += qwen4_dot_q8_x8_h2_u4(q4.u[kk], d_h, sm_u4[idx8]);
                    }
                }
                b_rem = b_base + blk_lane;
            }
#pragma unroll 4
            for (uint32_t b = b_rem; b < n_blocks; b += blk_step) {
                const uint32_t idx8 = b * 4u + sub;
                acc += qwen4_dot_q8_x8_h2_u4(__ldg(&r_qs[idx8]), __ldg(&r_sc[b]), sm_u4[idx8]);
            }
        } else {
            for (uint32_t b = blk_lane; b < n_blocks; b += blk_step) {
                const uint32_t idx8 = b * 4u + sub;
                const uint2 q = __ldg(&r_qs[idx8]);
                const float d = __half2float(__ldg(&r_sc[b]));
                acc = fmaf(d, dot_s8x4_f4(static_cast<int32_t>(q.x), loopy_ld_act(&gx4[idx8 * 2u]))
                            + dot_s8x4_f4(static_cast<int32_t>(q.y), loopy_ld_act(&gx4[idx8 * 2u + 1u])), acc);
            }
        }
        acc = qwen4_warp_reduce_sum_width(acc, LANE_W);
        if (group_lane == 0u) {
            out[r] = acc;
        }
    }
}

// Fused 1-token HC gate tail: qwen4_hc_silu_scale_split + hc_*_up Q8_0 GEMV + qwen4_hc_gate_collapse.
// CTA handles output columns col = blockIdx.x, blockIdx.x + gridDim.x, ... across all hc streams:
// warp s owns up-proj row s * d + col (blockDim = 32 * hc, grid = min(d, 3 * n_sm) = 510 CTAs ->
// 1 single wave on 170 SMs!). Stages x once and prefetches column blockIdx.x's full 256-col row
// before LOOPY_PDL_ENTRY(). Bit-identical to the three-kernel sequence.
template <bool PF, bool PX>
__global__ void qwen4_hc_up_collapse_q8_0_1tok_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t hc,
    uint32_t d,
    uint32_t hc_lr,
    const float* __restrict__ lo_inject, // [hc_lr (+ hc)]
    float* __restrict__ inject_out,      // [hc] or nullptr
    const float* __restrict__ xn,        // [hc, d]
    float* __restrict__ cur_out          // [d]
) {
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_gate[16];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t s = threadIdx.x >> 5;
    const uint32_t n_blocks = hc_lr / 32u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t col0 = blockIdx.x;
    uint2* s_x = reinterpret_cast<uint2*>(qwen4_smem_f32);
    float4* s_xf = reinterpret_cast<float4*>(qwen4_smem_f32);

    constexpr uint32_t NP = 1u;
    uint2 pq;
    __half pd = __float2half(0.0f);
    if (PF && col0 < d && s < hc) {
        const size_t row_blk0 = static_cast<size_t>(s * d + col0) * n_blocks;
        const uint2* r_qs0 = reinterpret_cast<const uint2*>(w_qs) + row_blk0 * 4u;
        const __half* r_sc0 = w_scales + row_blk0;
        if (blk_lane < n_blocks) {
            pq = __ldg(&r_qs0[blk_lane * 4u + sub]);
            pd = __ldg(&r_sc0[blk_lane]);
        }
    }
    LOOPY_PDL_ENTRY();

    const float inv_hc = 1.0f / static_cast<float>(hc);
    const float4* lo4 = reinterpret_cast<const float4*>(lo_inject);
    for (uint32_t j = threadIdx.x; j < (hc_lr >> 2); j += blockDim.x) {
        const float4 v = loopy_ld_act(&lo4[j]);
        if (PX) {
            s_xf[(j & 1u) * (hc_lr >> 3) + (j >> 1)] = make_float4(
                qwen4_silu_f32(v.x * inv_hc), qwen4_silu_f32(v.y * inv_hc),
                qwen4_silu_f32(v.z * inv_hc), qwen4_silu_f32(v.w * inv_hc));
        } else {
            Half2U32 a, b;
            a.h2 = __floats2half2_rn(qwen4_silu_f32(v.x * inv_hc), qwen4_silu_f32(v.y * inv_hc));
            b.h2 = __floats2half2_rn(qwen4_silu_f32(v.z * inv_hc), qwen4_silu_f32(v.w * inv_hc));
            s_x[j] = make_uint2(a.u32, b.u32);
        }
    }
    if (inject_out != nullptr && blockIdx.x == 0u && threadIdx.x < hc) {
        inject_out[threadIdx.x] = loopy_ld_act(&lo_inject[hc_lr + threadIdx.x]) * inv_hc;
    }
    __syncthreads();

    const uint4* sm_u4 = reinterpret_cast<const uint4*>(s_x);
    for (uint32_t col = col0; col < d; col += gridDim.x) {
        const size_t row_blk = static_cast<size_t>(s * d + col) * n_blocks;
        const uint2* r_qs = reinterpret_cast<const uint2*>(w_qs) + row_blk * 4u;
        const __half* r_sc = w_scales + row_blk;
        float acc = 0.0f;
        uint32_t b0 = blk_lane;
        const bool pf_this = PF && (col == col0);
        if (PX) {
            if (pf_this && blk_lane < n_blocks) {
                const uint32_t idx8 = blk_lane * 4u + sub;
                acc = fmaf(__half2float(pd), qwen4_px_dot8(pq, s_xf[idx8], s_xf[(hc_lr >> 3) + idx8]), acc);
                b0 = blk_lane + 8u;
            }
            for (uint32_t b = b0; b < n_blocks; b += 8u) {
                const uint32_t idx8 = b * 4u + sub;
                acc = fmaf(__half2float(__ldg(&r_sc[b])),
                           qwen4_px_dot8(__ldg(&r_qs[idx8]), s_xf[idx8], s_xf[(hc_lr >> 3) + idx8]), acc);
            }
        } else {
            if (pf_this && blk_lane < n_blocks) {
                acc += qwen4_dot_q8_x8_h2_u4(pq, pd, sm_u4[blk_lane * 4u + sub]);
                b0 = blk_lane + 8u;
            }
            for (uint32_t b = b0; b < n_blocks; b += 8u) {
                const uint32_t idx8 = b * 4u + sub;
                acc += qwen4_dot_q8_x8_h2_u4(__ldg(&r_qs[idx8]), __ldg(&r_sc[b]), sm_u4[idx8]);
            }
        }
        acc = qwen4_warp_reduce_sum_width(acc, 32u);
        if (lane == 0u) s_gate[s] = acc;
        __syncthreads();
        if (threadIdx.x == 0u) {
            float a = 0.0f;
            for (uint32_t ss = 0u; ss < hc; ++ss) {
                a = fmaf(loopy_ld_act(&xn[static_cast<size_t>(ss) * d + col]), qwen4_sigmoid_f32(s_gate[ss]), a);
            }
            cur_out[col] = a * inv_hc;
        }
        if (col + gridDim.x < d) __syncthreads();
    }
    (void)NP;
}

// Multi-token (2..16) fused qwen4_hc_silu_scale_split + Q8_0 hc up GEMM + qwen4_hc_gate_collapse.
// One CTA owns 1 column per wave across grid = min(d, 3 * n_sm) = 510 CTAs (128 threads/CTA),
// prefetching column col0's row before LOOPY_PDL_ENTRY() and eliminating Wave-2 tail stalls.
template <uint32_t T, bool PX, bool PF = true>
__global__ void __launch_bounds__(128) qwen4_hc_up_collapse_q8_0_ntok_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t hc,
    uint32_t d,
    uint32_t hc_lr,
    uint32_t lo_stride,
    const float* __restrict__ lo_inject, // [n_tok, lo_stride]
    uint32_t n_tok,
    float* __restrict__ inject_out,      // [n_tok, hc] or nullptr
    const float* __restrict__ xn,        // [n_tok, hc, d]
    float* __restrict__ cur_out          // [n_tok, d]
) {
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_gate[16][T];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t s = threadIdx.x >> 5;
    const uint32_t n_blocks = hc_lr / 32u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t col0 = blockIdx.x;
    uint2* s_x = reinterpret_cast<uint2*>(qwen4_smem_f32);
    float4* s_xf = reinterpret_cast<float4*>(qwen4_smem_f32);

    uint2 pq;
    __half pd = __float2half(0.0f);
    if constexpr (PF) {
        if (col0 < d && s < hc) {
            const size_t row_blk0 = static_cast<size_t>(s * d + col0) * n_blocks;
            const uint2* r_qs0 = reinterpret_cast<const uint2*>(w_qs) + row_blk0 * 4u;
            const __half* r_sc0 = w_scales + row_blk0;
            if (blk_lane < n_blocks) {
                pq = __ldg(&r_qs0[blk_lane * 4u + sub]);
                pd = __ldg(&r_sc0[blk_lane]);
            }
        }
    }
    LOOPY_PDL_ENTRY();

    const float inv_hc = 1.0f / static_cast<float>(hc);
    const uint32_t n4 = hc_lr >> 2;
    const uint32_t n8 = hc_lr >> 3;
    const uint32_t total4 = n_tok * n4;
    for (uint32_t idx = threadIdx.x; idx < total4; idx += blockDim.x) {
        const uint32_t t = idx / n4;
        const uint32_t j = idx - t * n4;
        const float4* lo4 = reinterpret_cast<const float4*>(lo_inject + static_cast<size_t>(t) * lo_stride);
        const float4 v = loopy_ld_act(&lo4[j]);
        if (PX) {
            s_xf[static_cast<size_t>(t) * n4 + (j & 1u) * n8 + (j >> 1)] = make_float4(
                qwen4_silu_f32(v.x * inv_hc), qwen4_silu_f32(v.y * inv_hc),
                qwen4_silu_f32(v.z * inv_hc), qwen4_silu_f32(v.w * inv_hc));
        } else {
            Half2U32 a, b;
            a.h2 = __floats2half2_rn(qwen4_silu_f32(v.x * inv_hc), qwen4_silu_f32(v.y * inv_hc));
            b.h2 = __floats2half2_rn(qwen4_silu_f32(v.z * inv_hc), qwen4_silu_f32(v.w * inv_hc));
            s_x[static_cast<size_t>(t) * n4 + j] = make_uint2(a.u32, b.u32);
        }
    }
    if (inject_out != nullptr && blockIdx.x == 0u && threadIdx.x < n_tok * hc) {
        const uint32_t t = threadIdx.x / hc;
        const uint32_t ss = threadIdx.x - t * hc;
        inject_out[static_cast<size_t>(t) * hc + ss] =
            loopy_ld_act(&lo_inject[static_cast<size_t>(t) * lo_stride + hc_lr + ss]) * inv_hc;
    }
    __syncthreads();

    const uint4* sm_u4 = reinterpret_cast<const uint4*>(s_x);
    const uint32_t n16 = n4 >> 1;
    for (uint32_t col = col0; col < d; col += gridDim.x) {
        const size_t row_blk = static_cast<size_t>(s * d + col) * n_blocks;
        const uint2* r_qs = reinterpret_cast<const uint2*>(w_qs) + row_blk * 4u;
        const __half* r_sc = w_scales + row_blk;
        float acc[T];
#pragma unroll
        for (uint32_t t = 0u; t < T; ++t) acc[t] = 0.0f;

        uint32_t b0 = blk_lane;
        const bool pf_this = PF && (col == col0);
        if (PX) {
            if (pf_this && blk_lane < n_blocks) {
                const uint32_t idx8 = blk_lane * 4u + sub;
                float w[8];
                qwen4_px_w8(pq, w);
                const float dsc = __half2float(pd);
#pragma unroll
                for (uint32_t t = 0u; t < T; ++t) {
                    if (t < n_tok) {
                        const float4 xf0 = s_xf[static_cast<size_t>(t) * n4 + idx8];
                        const float4 xf1 = s_xf[static_cast<size_t>(t) * n4 + n8 + idx8];
                        acc[t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0, xf1), acc[t]);
                    }
                }
                b0 = blk_lane + 8u;
            }
            for (uint32_t b = b0; b < n_blocks; b += 8u) {
                const uint32_t idx8 = b * 4u + sub;
                float w[8];
                qwen4_px_w8(__ldg(&r_qs[idx8]), w);
                const float dsc = __half2float(__ldg(&r_sc[b]));
#pragma unroll
                for (uint32_t t = 0u; t < T; ++t) {
                    if (t < n_tok) {
                        const float4 xf0 = s_xf[static_cast<size_t>(t) * n4 + idx8];
                        const float4 xf1 = s_xf[static_cast<size_t>(t) * n4 + n8 + idx8];
                        acc[t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0, xf1), acc[t]);
                    }
                }
            }
        } else {
            if (pf_this && blk_lane < n_blocks) {
                const uint32_t idx8 = blk_lane * 4u + sub;
#pragma unroll
                for (uint32_t t = 0u; t < T; ++t) {
                    if (t < n_tok) {
                        acc[t] += qwen4_dot_q8_x8_h2_u4(pq, pd, sm_u4[static_cast<size_t>(t) * n16 + idx8]);
                    }
                }
                b0 = blk_lane + 8u;
            }
            for (uint32_t b = b0; b < n_blocks; b += 8u) {
                const uint32_t idx8 = b * 4u + sub;
                const uint2 q = __ldg(&r_qs[idx8]);
                const __half d_h = __ldg(&r_sc[b]);
#pragma unroll
                for (uint32_t t = 0u; t < T; ++t) {
                    if (t < n_tok) {
                        acc[t] += qwen4_dot_q8_x8_h2_u4(q, d_h, sm_u4[static_cast<size_t>(t) * n16 + idx8]);
                    }
                }
            }
        }

#pragma unroll
        for (uint32_t t = 0u; t < T; ++t) {
            if (t < n_tok) {
                const float v = qwen4_warp_reduce_sum_width(acc[t], 32u);
                if (lane == 0u) s_gate[s][t] = v;
            }
        }
        __syncthreads();
        if (threadIdx.x < n_tok) {
            const uint32_t t = threadIdx.x;
            float a = 0.0f;
            for (uint32_t ss = 0u; ss < hc; ++ss) {
                a = fmaf(loopy_ld_act(&xn[(static_cast<size_t>(t) * hc + ss) * d + col]),
                         qwen4_sigmoid_f32(s_gate[ss][t]), a);
            }
            cur_out[static_cast<size_t>(t) * d + col] = a * inv_hc;
        }
        if (col + gridDim.x < d) __syncthreads();
    }
}

// Returns -1 when the shape is unsupported (caller runs the unfused path), else the CUDA error code.
extern "C" int loopy_cuda_qwen4_hc_up_collapse_q8_0(
    uint64_t stream, uint64_t w_qs, uint64_t w_scales, uint32_t hc, uint32_t d, uint32_t hc_lr,
    uint64_t lo_inject, uint64_t inject_out, uint64_t xn, uint64_t cur_out
) {
    if (hc == 0u || hc > 16u || (d & 1u) != 0u || hc_lr == 0u || (hc_lr % 32u) != 0u || hc_lr > 4096u) {
        return -1;
    }
    const bool px = (qwen4_px_flags() & 1) != 0;
    if (qwen4_q8_0_gemv1_route(hc * d, hc_lr, px ? 1 : 0) != QWEN4_Q8_GEMV1_LANE32_SMEM) {
        return -1;
    }
    const bool pf = qwen4_gemv_pf_enabled();
    const size_t smem = static_cast<size_t>(hc_lr) * (px ? sizeof(float) : sizeof(__half));
    const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
    const uint32_t grid = qwen4_min_u32(d, n_sm * 3u);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    auto kern = px ? (pf ? qwen4_hc_up_collapse_q8_0_1tok_kernel<true, true> : qwen4_hc_up_collapse_q8_0_1tok_kernel<false, true>)
                   : (pf ? qwen4_hc_up_collapse_q8_0_1tok_kernel<true, false> : qwen4_hc_up_collapse_q8_0_1tok_kernel<false, false>);
    loopy_launch_pdl(kern, grid, 32u * hc, smem, st,
        reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr,
        reinterpret_cast<const float*>(lo_inject), reinterpret_cast<float*>(inject_out),
        reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
    return static_cast<int>(cudaGetLastError());
}

// Coalesced 256-thread (8-warp) multi-column fused hc_silu_scale_split + Q8_0 hc_up + hc_gate_collapse
// for n_tok = 2..3 (hc = 4, PX = true). Each CTA handles 8 contiguous columns across 4 streams,
// reducing __syncthreads() to 2 per CTA and issuing coalesced 8-column xn reads / cur_out writes.
template <uint32_t T, bool PX, uint32_t NPF = 2u>
__global__ void __launch_bounds__(256) qwen4_hc_up_collapse_q8_0_ntok_v2_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t hc,
    uint32_t d,
    uint32_t hc_lr,
    uint32_t lo_stride,
    const float* __restrict__ lo_inject, // [n_tok, lo_stride]
    uint32_t n_tok,
    float* __restrict__ inject_out,      // [n_tok, hc] or nullptr
    const float* __restrict__ xn,        // [n_tok, hc, d]
    float* __restrict__ cur_out          // [n_tok, d]
) {
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_gate[4][T][8];
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t s = warp >> 1;
    const uint32_t c0 = (warp & 1u) * 4u;
    const uint32_t col_base = blockIdx.x * 8u;
    const uint32_t n_blocks = hc_lr / 32u;

    constexpr uint32_t NP = (NPF > 0u) ? NPF : 1u;
    uint2 pq[4][NP];
    __half pd[4][NP];
    if constexpr (NPF > 0u) {
        if (col_base < d && s < hc) {
#pragma unroll
            for (uint32_t rr = 0u; rr < 4u; ++rr) {
                const uint32_t col = col_base + c0 + rr;
                if (col < d) {
                    const size_t row_blk0 = static_cast<size_t>(s * d + col) * n_blocks;
                    const uint2* r_qs0 = reinterpret_cast<const uint2*>(w_qs) + row_blk0 * 4u;
                    const __half* r_sc0 = w_scales + row_blk0;
#pragma unroll
                    for (uint32_t i = 0u; i < NPF; ++i) {
                        const uint32_t b = blk_lane + i * 8u;
                        if (b < n_blocks) {
                            pq[rr][i] = __ldg(&r_qs0[b * 4u + sub]);
                            pd[rr][i] = __ldg(&r_sc0[b]);
                        }
                    }
                }
            }
        }
    }
    LOOPY_PDL_ENTRY();

    const float inv_hc = 1.0f / static_cast<float>(hc);
    const uint32_t n4 = hc_lr >> 2;
    const uint32_t n8 = hc_lr >> 3;
    const uint32_t total4 = n_tok * n4;
    float4* s_xf = reinterpret_cast<float4*>(qwen4_smem_f32);
    for (uint32_t idx = threadIdx.x; idx < total4; idx += 256u) {
        const uint32_t t = idx / n4;
        const uint32_t j = idx - t * n4;
        const float4* lo4 = reinterpret_cast<const float4*>(lo_inject + static_cast<size_t>(t) * lo_stride);
        const float4 v = loopy_ld_act(&lo4[j]);
        s_xf[static_cast<size_t>(t) * n4 + (j & 1u) * n8 + (j >> 1)] = make_float4(
            qwen4_silu_f32(v.x * inv_hc), qwen4_silu_f32(v.y * inv_hc),
            qwen4_silu_f32(v.z * inv_hc), qwen4_silu_f32(v.w * inv_hc));
    }
    if (inject_out != nullptr && blockIdx.x == 0u && threadIdx.x < n_tok * hc) {
        const uint32_t t = threadIdx.x / hc;
        const uint32_t ss = threadIdx.x - t * hc;
        inject_out[static_cast<size_t>(t) * hc + ss] =
            loopy_ld_act(&lo_inject[static_cast<size_t>(t) * lo_stride + hc_lr + ss]) * inv_hc;
    }
    __syncthreads();

    if (col_base < d && s < hc) {
        float acc[4][T];
#pragma unroll
        for (uint32_t rr = 0u; rr < 4u; ++rr) {
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) acc[rr][t] = 0.0f;
        }
        uint32_t b0 = blk_lane;
        if constexpr (NPF > 0u) {
#pragma unroll
            for (uint32_t i = 0u; i < NPF; ++i) {
                const uint32_t b = blk_lane + i * 8u;
                if (b < n_blocks) {
                    const uint32_t idx8 = b * 4u + sub;
                    float4 xf0[T], xf1[T];
#pragma unroll
                    for (uint32_t t = 0u; t < T; ++t) {
                        if (t < n_tok) {
                            xf0[t] = s_xf[static_cast<size_t>(t) * n4 + idx8];
                            xf1[t] = s_xf[static_cast<size_t>(t) * n4 + n8 + idx8];
                        }
                    }
#pragma unroll
                    for (uint32_t rr = 0u; rr < 4u; ++rr) {
                        const uint32_t col = col_base + c0 + rr;
                        if (col < d) {
                            float w[8];
                            qwen4_px_w8(pq[rr][i], w);
                            const float dsc = __half2float(pd[rr][i]);
#pragma unroll
                            for (uint32_t t = 0u; t < T; ++t) {
                                if (t < n_tok) {
                                    acc[rr][t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0[t], xf1[t]), acc[rr][t]);
                                }
                            }
                        }
                    }
                }
            }
            b0 = blk_lane + NPF * 8u;
        }
        for (uint32_t b = b0; b < n_blocks; b += 8u) {
            const uint32_t idx8 = b * 4u + sub;
            float4 xf0[T], xf1[T];
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) {
                if (t < n_tok) {
                    xf0[t] = s_xf[static_cast<size_t>(t) * n4 + idx8];
                    xf1[t] = s_xf[static_cast<size_t>(t) * n4 + n8 + idx8];
                }
            }
#pragma unroll
            for (uint32_t rr = 0u; rr < 4u; ++rr) {
                const uint32_t col = col_base + c0 + rr;
                if (col < d) {
                    const size_t row_blk = static_cast<size_t>(s * d + col) * n_blocks;
                    const uint2* r_qs = reinterpret_cast<const uint2*>(w_qs) + row_blk * 4u;
                    const __half* r_sc = w_scales + row_blk;
                    float w[8];
                    qwen4_px_w8(__ldg(&r_qs[idx8]), w);
                    const float dsc = __half2float(__ldg(&r_sc[b]));
#pragma unroll
                    for (uint32_t t = 0u; t < T; ++t) {
                        if (t < n_tok) {
                            acc[rr][t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0[t], xf1[t]), acc[rr][t]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (uint32_t rr = 0u; rr < 4u; ++rr) {
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) {
                if (t < n_tok) {
                    const float v = qwen4_warp_reduce_sum_width(acc[rr][t], 32u);
                    if (lane == 0u) s_gate[s][t][c0 + rr] = v;
                }
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < n_tok * 8u) {
        const uint32_t t = threadIdx.x >> 3;
        const uint32_t c = threadIdx.x & 7u;
        const uint32_t col = col_base + c;
        if (col < d) {
            float a = 0.0f;
#pragma unroll
            for (uint32_t ss = 0u; ss < 4u; ++ss) {
                a = fmaf(loopy_ld_act(&xn[(static_cast<size_t>(t) * 4u + ss) * d + col]),
                         qwen4_sigmoid_f32(s_gate[ss][t][c]), a);
            }
            cur_out[static_cast<size_t>(t) * d + col] = a * inv_hc;
        }
    }
}

template <uint32_t T, uint32_t COLS_PER_CTA>
__global__ void __launch_bounds__(128) qwen4_hc_up_collapse_q8_0_ntok_v3_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t hc,
    uint32_t d,
    uint32_t hc_lr,
    uint32_t lo_stride,
    const float* __restrict__ lo_inject, // [n_tok, lo_stride]
    uint32_t n_tok,
    float* __restrict__ inject_out,      // [n_tok, hc] or nullptr
    const float* __restrict__ xn,        // [n_tok, hc, d]
    float* __restrict__ cur_out          // [n_tok, d]
) {
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_gate[4][T][COLS_PER_CTA];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t s = threadIdx.x >> 5;
    const uint32_t col_base0 = blockIdx.x * COLS_PER_CTA;
    const uint32_t n_blocks = hc_lr / 32u;

    uint2 pq[COLS_PER_CTA];
    __half pd[COLS_PER_CTA];
    if (col_base0 < d && s < hc && blk_lane < n_blocks) {
#pragma unroll
        for (uint32_t rr = 0u; rr < COLS_PER_CTA; ++rr) {
            const uint32_t col = col_base0 + rr;
            if (col < d) {
                const size_t row_blk0 = static_cast<size_t>(s * d + col) * n_blocks;
                const uint2* r_qs0 = reinterpret_cast<const uint2*>(w_qs) + row_blk0 * 4u;
                const __half* r_sc0 = w_scales + row_blk0;
                pq[rr] = __ldg(&r_qs0[blk_lane * 4u + sub]);
                pd[rr] = __ldg(&r_sc0[blk_lane]);
            }
        }
    }
    LOOPY_PDL_ENTRY();

    const float inv_hc = 1.0f / static_cast<float>(hc);
    const uint32_t n4 = hc_lr >> 2;
    const uint32_t n8 = hc_lr >> 3;
    const uint32_t total4 = n_tok * n4;
    float4* s_xf = reinterpret_cast<float4*>(qwen4_smem_f32);
    for (uint32_t idx = threadIdx.x; idx < total4; idx += 128u) {
        const uint32_t t = idx / n4;
        const uint32_t j = idx - t * n4;
        const float4* lo4 = reinterpret_cast<const float4*>(lo_inject + static_cast<size_t>(t) * lo_stride);
        const float4 v = loopy_ld_act(&lo4[j]);
        s_xf[static_cast<size_t>(t) * n4 + (j & 1u) * n8 + (j >> 1)] = make_float4(
            qwen4_silu_f32(v.x * inv_hc), qwen4_silu_f32(v.y * inv_hc),
            qwen4_silu_f32(v.z * inv_hc), qwen4_silu_f32(v.w * inv_hc));
    }
    if (inject_out != nullptr && blockIdx.x == 0u && threadIdx.x < n_tok * hc) {
        const uint32_t t = threadIdx.x / hc;
        const uint32_t ss = threadIdx.x - t * hc;
        inject_out[static_cast<size_t>(t) * hc + ss] =
            loopy_ld_act(&lo_inject[static_cast<size_t>(t) * lo_stride + hc_lr + ss]) * inv_hc;
    }
    __syncthreads();

    for (uint32_t col_base = col_base0; col_base < d; col_base += gridDim.x * COLS_PER_CTA) {
        if (s < hc) {
            float acc[COLS_PER_CTA][T];
#pragma unroll
            for (uint32_t rr = 0u; rr < COLS_PER_CTA; ++rr) {
#pragma unroll
                for (uint32_t t = 0u; t < T; ++t) acc[rr][t] = 0.0f;
            }
            uint32_t b0 = blk_lane;
            if (col_base == col_base0 && blk_lane < n_blocks) {
                const uint32_t idx8 = blk_lane * 4u + sub;
                float4 xf0[T], xf1[T];
#pragma unroll
                for (uint32_t t = 0u; t < T; ++t) {
                    if (t < n_tok) {
                        xf0[t] = s_xf[static_cast<size_t>(t) * n4 + idx8];
                        xf1[t] = s_xf[static_cast<size_t>(t) * n4 + n8 + idx8];
                    }
                }
#pragma unroll
                for (uint32_t rr = 0u; rr < COLS_PER_CTA; ++rr) {
                    const uint32_t col = col_base + rr;
                    if (col < d) {
                        float w[8];
                        qwen4_px_w8(pq[rr], w);
                        const float dsc = __half2float(pd[rr]);
#pragma unroll
                        for (uint32_t t = 0u; t < T; ++t) {
                            if (t < n_tok) {
                                acc[rr][t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0[t], xf1[t]), acc[rr][t]);
                            }
                        }
                    }
                }
                b0 = blk_lane + 8u;
            }
            if (!(col_base == col_base0 && n_blocks <= 8u)) {
                for (uint32_t b = b0; b < n_blocks; b += 8u) {
                    const uint32_t idx8 = b * 4u + sub;
                    float4 xf0[T], xf1[T];
#pragma unroll
                    for (uint32_t t = 0u; t < T; ++t) {
                        if (t < n_tok) {
                            xf0[t] = s_xf[static_cast<size_t>(t) * n4 + idx8];
                            xf1[t] = s_xf[static_cast<size_t>(t) * n4 + n8 + idx8];
                        }
                    }
#pragma unroll
                    for (uint32_t rr = 0u; rr < COLS_PER_CTA; ++rr) {
                        const uint32_t col = col_base + rr;
                        if (col < d) {
                            const size_t row_blk = static_cast<size_t>(s * d + col) * n_blocks;
                            const uint2* r_qs = reinterpret_cast<const uint2*>(w_qs) + row_blk * 4u;
                            const __half* r_sc = w_scales + row_blk;
                            float w[8];
                            qwen4_px_w8(__ldg(&r_qs[idx8]), w);
                            const float dsc = __half2float(__ldg(&r_sc[b]));
#pragma unroll
                            for (uint32_t t = 0u; t < T; ++t) {
                                if (t < n_tok) {
                                    acc[rr][t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0[t], xf1[t]), acc[rr][t]);
                                }
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (uint32_t rr = 0u; rr < COLS_PER_CTA; ++rr) {
#pragma unroll
                for (uint32_t t = 0u; t < T; ++t) {
                    if (t < n_tok) {
                        const float v = qwen4_warp_reduce_sum_width(acc[rr][t], 32u);
                        if (lane == 0u) s_gate[s][t][rr] = v;
                    }
                }
            }
        }
        __syncthreads();
        if (threadIdx.x < n_tok * COLS_PER_CTA) {
            const uint32_t t = threadIdx.x / COLS_PER_CTA;
            const uint32_t rr = threadIdx.x - t * COLS_PER_CTA;
            const uint32_t col = col_base + rr;
            if (col < d) {
                float a = 0.0f;
#pragma unroll
                for (uint32_t ss = 0u; ss < 4u; ++ss) {
                    a = fmaf(loopy_ld_act(&xn[(static_cast<size_t>(t) * 4u + ss) * d + col]),
                             qwen4_sigmoid_f32(s_gate[ss][t][rr]), a);
                }
                cur_out[static_cast<size_t>(t) * d + col] = a * inv_hc;
            }
        }
        if (col_base + gridDim.x * COLS_PER_CTA < d) __syncthreads();
    }
}

// Wide (8 or 16 cols/CTA -> 256 or 128 CTAs) HC up-collapse PX kernel: passes 4 columns at a time
// to keep pq[4] / acc[4][T] register pressure tiny, reuses SMEM-staged lo_inject across 4 passes,
// and finishes with coalesced float4 xn reads + float4 cur_out stores.
template <uint32_t T, uint32_t COLS_PER_CTA>
__global__ void __launch_bounds__(128) qwen4_hc_up_collapse_q8_0_ntok_v4_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t hc,
    uint32_t d,
    uint32_t hc_lr,
    uint32_t lo_stride,
    const float* __restrict__ lo_inject,
    uint32_t n_tok,
    float* __restrict__ inject_out,
    const float* __restrict__ xn,
    float* __restrict__ cur_out
) {
    static_assert((COLS_PER_CTA & 3u) == 0u && COLS_PER_CTA >= 4u, "COLS_PER_CTA must be a multiple of 4");
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_gate[4][T][COLS_PER_CTA];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t s = threadIdx.x >> 5;
    const uint32_t col_base0 = blockIdx.x * COLS_PER_CTA;
    const uint32_t n_blocks = hc_lr / 32u;

    uint2 pq[4];
    __half pd[4];
    if (col_base0 < d && s < hc && blk_lane < n_blocks) {
#pragma unroll
        for (uint32_t rr = 0u; rr < 4u; ++rr) {
            const uint32_t col = col_base0 + rr;
            if (col < d) {
                const size_t row_blk0 = static_cast<size_t>(s * d + col) * n_blocks;
                const uint2* r_qs0 = reinterpret_cast<const uint2*>(w_qs) + row_blk0 * 4u;
                const __half* r_sc0 = w_scales + row_blk0;
                pq[rr] = __ldg(&r_qs0[blk_lane * 4u + sub]);
                pd[rr] = __ldg(&r_sc0[blk_lane]);
            }
        }
    }
    LOOPY_PDL_ENTRY();
    if (col_base0 >= d) return;

    const float inv_hc = 1.0f / static_cast<float>(hc);
    const uint32_t n4 = hc_lr >> 2;
    const uint32_t n8 = hc_lr >> 3;
    const uint32_t total4 = n_tok * n4;
    float4* s_xf = reinterpret_cast<float4*>(qwen4_smem_f32);
    for (uint32_t idx = threadIdx.x; idx < total4; idx += 128u) {
        const uint32_t t = idx / n4;
        const uint32_t j = idx - t * n4;
        const float4* lo4 = reinterpret_cast<const float4*>(lo_inject + static_cast<size_t>(t) * lo_stride);
        const float4 v = loopy_ld_act(&lo4[j]);
        s_xf[static_cast<size_t>(t) * n4 + (j & 1u) * n8 + (j >> 1)] = make_float4(
            qwen4_silu_f32(v.x * inv_hc), qwen4_silu_f32(v.y * inv_hc),
            qwen4_silu_f32(v.z * inv_hc), qwen4_silu_f32(v.w * inv_hc));
    }
    if (inject_out != nullptr && blockIdx.x == 0u && threadIdx.x < n_tok * hc) {
        const uint32_t t = threadIdx.x / hc;
        const uint32_t ss = threadIdx.x - t * hc;
        inject_out[static_cast<size_t>(t) * hc + ss] =
            loopy_ld_act(&lo_inject[static_cast<size_t>(t) * lo_stride + hc_lr + ss]) * inv_hc;
    }
    __syncthreads();

    if (s < hc) {
        for (uint32_t pass_col = 0u; pass_col < COLS_PER_CTA; pass_col += 4u) {
            const uint32_t col_pass = col_base0 + pass_col;
            if (col_pass >= d) break;
            float acc[4][T];
#pragma unroll
            for (uint32_t rr = 0u; rr < 4u; ++rr) {
#pragma unroll
                for (uint32_t t = 0u; t < T; ++t) acc[rr][t] = 0.0f;
            }
            uint32_t b0 = blk_lane;
            if (pass_col == 0u && blk_lane < n_blocks) {
                const uint32_t idx8 = blk_lane * 4u + sub;
                float4 xf0[T], xf1[T];
#pragma unroll
                for (uint32_t t = 0u; t < T; ++t) {
                    if (t < n_tok) {
                        xf0[t] = s_xf[static_cast<size_t>(t) * n4 + idx8];
                        xf1[t] = s_xf[static_cast<size_t>(t) * n4 + n8 + idx8];
                    }
                }
#pragma unroll
                for (uint32_t rr = 0u; rr < 4u; ++rr) {
                    const uint32_t col = col_pass + rr;
                    if (col < d) {
                        float w[8];
                        qwen4_px_w8(pq[rr], w);
                        const float dsc = __half2float(pd[rr]);
#pragma unroll
                        for (uint32_t t = 0u; t < T; ++t) {
                            if (t < n_tok) {
                                acc[rr][t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0[t], xf1[t]), acc[rr][t]);
                            }
                        }
                    }
                }
                b0 = blk_lane + 8u;
            }
            if (!(pass_col == 0u && n_blocks <= 8u)) {
                for (uint32_t b = b0; b < n_blocks; b += 8u) {
                    const uint32_t idx8 = b * 4u + sub;
                    float4 xf0[T], xf1[T];
#pragma unroll
                    for (uint32_t t = 0u; t < T; ++t) {
                        if (t < n_tok) {
                            xf0[t] = s_xf[static_cast<size_t>(t) * n4 + idx8];
                            xf1[t] = s_xf[static_cast<size_t>(t) * n4 + n8 + idx8];
                        }
                    }
#pragma unroll
                    for (uint32_t rr = 0u; rr < 4u; ++rr) {
                        const uint32_t col = col_pass + rr;
                        if (col < d) {
                            const size_t row_blk = static_cast<size_t>(s * d + col) * n_blocks;
                            const uint2* r_qs = reinterpret_cast<const uint2*>(w_qs) + row_blk * 4u;
                            const __half* r_sc = w_scales + row_blk;
                            float w[8];
                            qwen4_px_w8(__ldg(&r_qs[idx8]), w);
                            const float dsc = __half2float(__ldg(&r_sc[b]));
#pragma unroll
                            for (uint32_t t = 0u; t < T; ++t) {
                                if (t < n_tok) {
                                    acc[rr][t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0[t], xf1[t]), acc[rr][t]);
                                }
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (uint32_t rr = 0u; rr < 4u; ++rr) {
#pragma unroll
                for (uint32_t t = 0u; t < T; ++t) {
                    if (t < n_tok) {
                        const float v = qwen4_warp_reduce_sum_width(acc[rr][t], 32u);
                        if (lane == 0u) s_gate[s][t][pass_col + rr] = v;
                    }
                }
            }
        }
    }
    __syncthreads();

    constexpr uint32_t N_VEC4 = COLS_PER_CTA >> 2;
    if (col_base0 + COLS_PER_CTA <= d && (d & 3u) == 0u) {
        if (threadIdx.x < n_tok * N_VEC4) {
            const uint32_t t = threadIdx.x / N_VEC4;
            const uint32_t v4 = threadIdx.x - t * N_VEC4;
            const uint32_t off4 = v4 * 4u;
            const uint32_t col = col_base0 + off4;
            float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
#pragma unroll
            for (uint32_t ss = 0u; ss < 4u; ++ss) {
                const float4 xv = loopy_ld_act(reinterpret_cast<const float4*>(
                    xn + (static_cast<size_t>(t) * 4u + ss) * d + col));
                ax = fmaf(xv.x, qwen4_sigmoid_f32(s_gate[ss][t][off4 + 0u]), ax);
                ay = fmaf(xv.y, qwen4_sigmoid_f32(s_gate[ss][t][off4 + 1u]), ay);
                az = fmaf(xv.z, qwen4_sigmoid_f32(s_gate[ss][t][off4 + 2u]), az);
                aw = fmaf(xv.w, qwen4_sigmoid_f32(s_gate[ss][t][off4 + 3u]), aw);
            }
            *reinterpret_cast<float4*>(cur_out + static_cast<size_t>(t) * d + col) =
                make_float4(ax * inv_hc, ay * inv_hc, az * inv_hc, aw * inv_hc);
        }
    } else if (threadIdx.x < n_tok * COLS_PER_CTA) {
        const uint32_t t = threadIdx.x / COLS_PER_CTA;
        const uint32_t rr = threadIdx.x - t * COLS_PER_CTA;
        const uint32_t col = col_base0 + rr;
        if (col < d) {
            float a = 0.0f;
#pragma unroll
            for (uint32_t ss = 0u; ss < 4u; ++ss) {
                a = fmaf(loopy_ld_act(&xn[(static_cast<size_t>(t) * 4u + ss) * d + col]),
                         qwen4_sigmoid_f32(s_gate[ss][t][rr]), a);
            }
            cur_out[static_cast<size_t>(t) * d + col] = a * inv_hc;
        }
    }
}

static inline int qwen4_hcup_ldg256_mode() {
    static const int v = [] {
        const char* e = getenv("LOOPY_QWEN4_HCUP_LDG256");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 4;
    }();
    return v;
}

template <uint32_t T, uint32_t WARPS_CTA>
__global__ void __launch_bounds__(WARPS_CTA * 32u) qwen4_hc_up_collapse_q8_0_ntok_ldg256_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t hc,
    uint32_t d,
    uint32_t hc_lr,
    uint32_t lo_stride,
    const float* __restrict__ lo_inject,
    uint32_t n_tok,
    float* __restrict__ inject_out,
    const float* __restrict__ xn,
    float* __restrict__ cur_out
) {
    (void)hc;
    (void)hc_lr;
    extern __shared__ float qwen4_smem_f32[];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t s = lane >> 3;
    const uint32_t sub8 = lane & 7u;
    const uint32_t col0 = blockIdx.x * WARPS_CTA + warp;

    Qwen4U32x8 q4_pf{};
    float dsc_pf = 0.0f;
    if (col0 < d) {
        const size_t row_blk = static_cast<size_t>(s * d + col0) * 8u;
        q4_pf = qwen4_ldg256_u2x4(&w_qs[row_blk * 2u + sub8 * 2u]);
        dsc_pf = __half2float(__ldg(&w_scales[row_blk + sub8]));
    }
    LOOPY_PDL_ENTRY();

    constexpr float inv_hc = 0.25f;
    const uint32_t lo_stride4 = lo_stride >> 2;
    const uint32_t total4 = n_tok * 64u;
    float4* s_xf = reinterpret_cast<float4*>(qwen4_smem_f32);
    for (uint32_t idx = threadIdx.x; idx < total4; idx += WARPS_CTA * 32u) {
        const uint32_t t = idx >> 6;
        const uint32_t j = idx & 63u;
        const uint32_t b = j >> 3;
        const uint32_t c8 = j & 7u;
        const float4* lo4 = reinterpret_cast<const float4*>(lo_inject + static_cast<size_t>(t) * lo_stride);
        (void)lo_stride4;
        const float4 v = loopy_ld_act(&lo4[j]);
        s_xf[t * 72u + b * 9u + c8] = make_float4(
            qwen4_silu_f32(v.x * inv_hc), qwen4_silu_f32(v.y * inv_hc),
            qwen4_silu_f32(v.z * inv_hc), qwen4_silu_f32(v.w * inv_hc));
    }
    if (inject_out != nullptr && blockIdx.x == 0u && threadIdx.x < n_tok * 4u) {
        const uint32_t t = threadIdx.x >> 2;
        const uint32_t ss = threadIdx.x & 3u;
        inject_out[static_cast<size_t>(t) * 4u + ss] =
            loopy_ld_act(&lo_inject[static_cast<size_t>(t) * lo_stride + 256u + ss]) * inv_hc;
    }
    __syncthreads();

    for (uint32_t col = col0; col < d; col += gridDim.x * WARPS_CTA) {
        Qwen4U32x8 q4 = q4_pf;
        float dsc = dsc_pf;
        if (col != col0) {
            const size_t row_blk = static_cast<size_t>(s * d + col) * 8u;
            q4 = qwen4_ldg256_u2x4(&w_qs[row_blk * 2u + sub8 * 2u]);
            dsc = __half2float(__ldg(&w_scales[row_blk + sub8]));
        }
        float acc[T];
#pragma unroll
        for (uint32_t t = 0u; t < T; ++t) acc[t] = 0.0f;

    #pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
            float w[8];
            qwen4_px_w8(q4.u[c], w);
            const uint32_t off = sub8 * 9u + c * 2u;
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) {
                if (t < n_tok) {
                    const float4 xf0 = s_xf[t * 72u + off];
                    const float4 xf1 = s_xf[t * 72u + off + 1u];
                    acc[t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0, xf1), acc[t]);
                }
            }
        }

#pragma unroll
        for (uint32_t t = 0u; t < T; ++t) {
            if (t < n_tok) {
                float g = acc[t];
                g += __shfl_xor_sync(0xffffffffu, g, 4u, 8);
                g += __shfl_xor_sync(0xffffffffu, g, 2u, 8);
                g += __shfl_xor_sync(0xffffffffu, g, 1u, 8);
                float term = 0.0f;
                if (sub8 == 0u) {
                    const float xnv = loopy_ld_act(&xn[(static_cast<size_t>(t) * 4u + s) * d + col]);
                    term = qwen4_sigmoid_f32(g) * xnv;
                }
                term += __shfl_xor_sync(0xffffffffu, term, 8u);
                term += __shfl_xor_sync(0xffffffffu, term, 16u);
                if (lane == 0u) {
                    cur_out[static_cast<size_t>(t) * d + col] = term * inv_hc;
                }
            }
        }
    }
}

static inline int qwen4_hcup_fast_mode() {
    static const int v = [] {
        const char* e = getenv("LOOPY_QWEN4_HCUP_FAST");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 0;
    }();
    return v;
}

static inline int qwen4_hcup_v3_mode() {
    static const int v = [] {
        const char* e = getenv("LOOPY_QWEN4_HCUP_V3");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 1;
    }();
    return v;
}

static inline int qwen4_hcup_v4_mode() {
    static const int v = [] {
        const char* e = getenv("LOOPY_QWEN4_HCUP_V4");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 0;
    }();
    return v;
}

// D1c low-reg LDG256 HC up-collapse PX kernel (hc=4, hc_lr=256, 4 warps = 4 streams,
// 4 contiguous cols per CTA -> one 256-bit coalesced warp load across all 4 cols x 8 blocks).
// Reduction matches qwen4_warp_reduce_sum_width(32u) tree order (XOR 16,8,4 on blk; 2,1 on sub)
// bit-for-bit with zero spills and ~48 regs/thread.
template <uint32_t T>
__global__ void __launch_bounds__(128) qwen4_hc_up_collapse_q8_0_ntok_v5_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t hc,
    uint32_t d,
    uint32_t hc_lr,
    uint32_t lo_stride,
    const float* __restrict__ lo_inject,
    uint32_t n_tok,
    float* __restrict__ inject_out,
    const float* __restrict__ xn,
    float* __restrict__ cur_out
) {
    (void)hc;
    (void)hc_lr;
    (void)n_tok;
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_gate[4][T][4];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t s = threadIdx.x >> 5;
    const uint32_t row_off = lane >> 3;
    const uint32_t blk = lane & 7u;
    const uint32_t col_base0 = blockIdx.x * 4u;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);

    Qwen4U32x8 q4_pf{};
    float dsc_pf = 0.0f;
    if (col_base0 + 3u < d && s < 4u) {
        const size_t blk0 = static_cast<size_t>(s * d + col_base0) * 8u + lane;
        q4_pf = qwen4_ldg256_u2x4(&wq[blk0 * 4u]);
        dsc_pf = __half2float(__ldg(&w_scales[blk0]));
    }
    LOOPY_PDL_ENTRY();
    if (col_base0 + 3u >= d) return;

    constexpr float inv_hc = 0.25f;
    constexpr uint32_t total4 = T * 64u;
    float4* s_xf = reinterpret_cast<float4*>(qwen4_smem_f32);
    for (uint32_t idx = threadIdx.x; idx < total4; idx += 128u) {
        const uint32_t t = idx >> 6;
        const uint32_t j = idx & 63u;
        const uint32_t b = j >> 3;
        const uint32_t c8 = j & 7u;
        const float4* lo4 = reinterpret_cast<const float4*>(lo_inject + static_cast<size_t>(t) * lo_stride);
        const float4 v = loopy_ld_act(&lo4[j]);
        s_xf[t * 72u + b * 9u + c8] = make_float4(
            qwen4_silu_f32(v.x * inv_hc), qwen4_silu_f32(v.y * inv_hc),
            qwen4_silu_f32(v.z * inv_hc), qwen4_silu_f32(v.w * inv_hc));
    }
    if (inject_out != nullptr && blockIdx.x == 0u && threadIdx.x < T * 4u) {
        const uint32_t t = threadIdx.x >> 2;
        const uint32_t ss = threadIdx.x & 3u;
        inject_out[static_cast<size_t>(t) * 4u + ss] =
            loopy_ld_act(&lo_inject[static_cast<size_t>(t) * lo_stride + 256u + ss]) * inv_hc;
    }
    __syncthreads();

    for (uint32_t col_base = col_base0; col_base + 3u < d; col_base += gridDim.x * 4u) {
        if (col_base != col_base0 && s < 4u) {
            const size_t blki = static_cast<size_t>(s * d + col_base) * 8u + lane;
            q4_pf = qwen4_ldg256_u2x4(&wq[blki * 4u]);
            dsc_pf = __half2float(__ldg(&w_scales[blki]));
        }
        float acc[4][T];
    #pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
            float w[8];
            qwen4_px_w8(q4_pf.u[c], w);
            const uint32_t off = blk * 9u + c * 2u;
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) {
                const float4 xf0 = s_xf[t * 72u + off];
                const float4 xf1 = s_xf[t * 72u + off + 1u];
                acc[c][t] = fmaf(dsc_pf, qwen4_px_dot8_w(w, xf0, xf1), 0.0f);
            }
        }
#pragma unroll
        for (uint32_t t = 0u; t < T; ++t) {
            float a0 = acc[0][t], a1 = acc[1][t], a2 = acc[2][t], a3 = acc[3][t];
            a0 += __shfl_xor_sync(0xffffffffu, a0, 4u, 8);
            a1 += __shfl_xor_sync(0xffffffffu, a1, 4u, 8);
            a2 += __shfl_xor_sync(0xffffffffu, a2, 4u, 8);
            a3 += __shfl_xor_sync(0xffffffffu, a3, 4u, 8);
            a0 += __shfl_xor_sync(0xffffffffu, a0, 2u, 8);
            a1 += __shfl_xor_sync(0xffffffffu, a1, 2u, 8);
            a2 += __shfl_xor_sync(0xffffffffu, a2, 2u, 8);
            a3 += __shfl_xor_sync(0xffffffffu, a3, 2u, 8);
            a0 += __shfl_xor_sync(0xffffffffu, a0, 1u, 8);
            a1 += __shfl_xor_sync(0xffffffffu, a1, 1u, 8);
            a2 += __shfl_xor_sync(0xffffffffu, a2, 1u, 8);
            a3 += __shfl_xor_sync(0xffffffffu, a3, 1u, 8);
            const float gate = (a0 + a2) + (a1 + a3);
            if (blk == 0u) {
                s_gate[s][t][row_off] = gate;
            }
        }
        __syncthreads();
        if (threadIdx.x < T * 4u) {
            const uint32_t t = threadIdx.x >> 2;
            const uint32_t rr = threadIdx.x & 3u;
            const uint32_t col = col_base + rr;
            float a = 0.0f;
#pragma unroll
            for (uint32_t ss = 0u; ss < 4u; ++ss) {
                a = fmaf(loopy_ld_act(&xn[(static_cast<size_t>(t) * 4u + ss) * d + col]),
                         qwen4_sigmoid_f32(s_gate[ss][t][rr]), a);
            }
            cur_out[static_cast<size_t>(t) * d + col] = a * inv_hc;
        }
        if (col_base + gridDim.x * 4u + 3u < d) __syncthreads();
    }
}

static inline int qwen4_hcup_v6_mode() {
    static const int v = [] {
        const char* e = getenv("LOOPY_QWEN4_HCUP_V6");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 0;
    }();
    return v;
}

// D2c vectorized wave-balanced LDG256 HC up-collapse PX kernel:
// combines v5's coalesced LDG.E.256 weight reads and exact XOR (4,2,1) + (a0+a2)+(a1+a3)
// reduction order with PASSES (1 or 2) column groups per CTA and float4 vectorized xn/cur_out.
template <uint32_t T, uint32_t PASSES = 1u>
__global__ void __launch_bounds__(128) qwen4_hc_up_collapse_q8_0_ntok_v6_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t hc,
    uint32_t d,
    uint32_t hc_lr,
    uint32_t lo_stride,
    const float* __restrict__ lo_inject,
    uint32_t n_tok,
    float* __restrict__ inject_out,
    const float* __restrict__ xn,
    float* __restrict__ cur_out
) {
    (void)hc;
    (void)hc_lr;
    (void)n_tok;
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_gate[4][T][PASSES * 4u];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t s = threadIdx.x >> 5;
    const uint32_t row_off = lane >> 3;
    const uint32_t blk = lane & 7u;
    const uint32_t col_stride_cta = PASSES * 4u;
    const uint32_t col_base0 = blockIdx.x * col_stride_cta;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);

    Qwen4U32x8 q4_pf[PASSES];
    float dsc_pf[PASSES];
#pragma unroll
    for (uint32_t p = 0u; p < PASSES; ++p) {
        q4_pf[p] = Qwen4U32x8{};
        dsc_pf[p] = 0.0f;
        const uint32_t col_p = col_base0 + p * 4u;
        if (col_p + 3u < d && s < 4u) {
            const size_t blk_p = static_cast<size_t>(s * d + col_p) * 8u + lane;
            q4_pf[p] = qwen4_ldg256_u2x4(&wq[blk_p * 4u]);
            dsc_pf[p] = __half2float(__ldg(&w_scales[blk_p]));
        }
    }
    LOOPY_PDL_ENTRY();
    if (col_base0 + 3u >= d) return;

    constexpr float inv_hc = 0.25f;
    constexpr uint32_t total4 = T * 64u;
    float4* s_xf = reinterpret_cast<float4*>(qwen4_smem_f32);
    for (uint32_t idx = threadIdx.x; idx < total4; idx += 128u) {
        const uint32_t t = idx >> 6;
        const uint32_t j = idx & 63u;
        const uint32_t b = j >> 3;
        const uint32_t c8 = j & 7u;
        const float4* lo4 = reinterpret_cast<const float4*>(lo_inject + static_cast<size_t>(t) * lo_stride);
        const float4 v = loopy_ld_act(&lo4[j]);
        s_xf[t * 72u + b * 9u + c8] = make_float4(
            qwen4_silu_f32(v.x * inv_hc), qwen4_silu_f32(v.y * inv_hc),
            qwen4_silu_f32(v.z * inv_hc), qwen4_silu_f32(v.w * inv_hc));
    }
    if (inject_out != nullptr && blockIdx.x == 0u && threadIdx.x < T * 4u) {
        const uint32_t t = threadIdx.x >> 2;
        const uint32_t ss = threadIdx.x & 3u;
        inject_out[static_cast<size_t>(t) * 4u + ss] =
            loopy_ld_act(&lo_inject[static_cast<size_t>(t) * lo_stride + 256u + ss]) * inv_hc;
    }
    __syncthreads();

    for (uint32_t col_base = col_base0; col_base + 3u < d; col_base += gridDim.x * col_stride_cta) {
#pragma unroll
        for (uint32_t p = 0u; p < PASSES; ++p) {
            const uint32_t col_p = col_base + p * 4u;
            if (col_p + 3u >= d) break;
            if (col_base != col_base0 && s < 4u) {
                const size_t blki = static_cast<size_t>(s * d + col_p) * 8u + lane;
                q4_pf[p] = qwen4_ldg256_u2x4(&wq[blki * 4u]);
                dsc_pf[p] = __half2float(__ldg(&w_scales[blki]));
            }
            float acc[4][T];
        #pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
                float w[8];
                qwen4_px_w8(q4_pf[p].u[c], w);
                const uint32_t off = blk * 9u + c * 2u;
#pragma unroll
                for (uint32_t t = 0u; t < T; ++t) {
                    const float4 xf0 = s_xf[t * 72u + off];
                    const float4 xf1 = s_xf[t * 72u + off + 1u];
                    acc[c][t] = fmaf(dsc_pf[p], qwen4_px_dot8_w(w, xf0, xf1), 0.0f);
                }
            }
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) {
                float a0 = acc[0][t], a1 = acc[1][t], a2 = acc[2][t], a3 = acc[3][t];
                a0 += __shfl_xor_sync(0xffffffffu, a0, 4u, 8);
                a1 += __shfl_xor_sync(0xffffffffu, a1, 4u, 8);
                a2 += __shfl_xor_sync(0xffffffffu, a2, 4u, 8);
                a3 += __shfl_xor_sync(0xffffffffu, a3, 4u, 8);
                a0 += __shfl_xor_sync(0xffffffffu, a0, 2u, 8);
                a1 += __shfl_xor_sync(0xffffffffu, a1, 2u, 8);
                a2 += __shfl_xor_sync(0xffffffffu, a2, 2u, 8);
                a3 += __shfl_xor_sync(0xffffffffu, a3, 2u, 8);
                a0 += __shfl_xor_sync(0xffffffffu, a0, 1u, 8);
                a1 += __shfl_xor_sync(0xffffffffu, a1, 1u, 8);
                a2 += __shfl_xor_sync(0xffffffffu, a2, 1u, 8);
                a3 += __shfl_xor_sync(0xffffffffu, a3, 1u, 8);
                const float gate = (a0 + a2) + (a1 + a3);
                if (blk == 0u) {
                    s_gate[s][t][p * 4u + row_off] = gate;
                }
            }
        }
        __syncthreads();
        if (threadIdx.x < T * PASSES) {
            const uint32_t t = threadIdx.x / PASSES;
            const uint32_t p = threadIdx.x - t * PASSES;
            const uint32_t off4 = p * 4u;
            const uint32_t col = col_base + off4;
            if (col + 3u < d) {
                float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
#pragma unroll
                for (uint32_t ss = 0u; ss < 4u; ++ss) {
                    const float4 xv = loopy_ld_act(reinterpret_cast<const float4*>(
                        xn + (static_cast<size_t>(t) * 4u + ss) * d + col));
                    ax = fmaf(xv.x, qwen4_sigmoid_f32(s_gate[ss][t][off4 + 0u]), ax);
                    ay = fmaf(xv.y, qwen4_sigmoid_f32(s_gate[ss][t][off4 + 1u]), ay);
                    az = fmaf(xv.z, qwen4_sigmoid_f32(s_gate[ss][t][off4 + 2u]), az);
                    aw = fmaf(xv.w, qwen4_sigmoid_f32(s_gate[ss][t][off4 + 3u]), aw);
                }
                *reinterpret_cast<float4*>(cur_out + static_cast<size_t>(t) * d + col) =
                    make_float4(ax * inv_hc, ay * inv_hc, az * inv_hc, aw * inv_hc);
            }
        }
        if (col_base + gridDim.x * col_stride_cta + 3u < d) __syncthreads();
    }
}

template <uint32_t T_MAX, bool PRE_SILU = false>
__global__ void __launch_bounds__(128, 4) qwen4_hc_up_collapse_q8_0_b16_v8_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t hc,
    uint32_t d,
    uint32_t hc_lr,
    uint32_t lo_stride,
    const float* __restrict__ lo_inject,
    uint32_t n_tok,
    float* __restrict__ inject_out,
    const float* __restrict__ xn,
    float* __restrict__ cur_out
) {
    (void)hc;
    (void)hc_lr;
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_gate[4][T_MAX][4];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t s = threadIdx.x >> 5;
    const uint32_t row_off = lane >> 3;
    const uint32_t blk = lane & 7u;
    const uint32_t col_base = blockIdx.x * 4u;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);

    Qwen4U32x8 q4 = Qwen4U32x8{};
    float dsc = 0.0f;
    if (col_base + 3u < d && s < 4u) {
        const size_t blk_p = static_cast<size_t>(s * d + col_base) * 8u + lane;
        q4 = qwen4_ldg256_u2x4(&wq[blk_p * 4u]);
        dsc = __half2float(__ldg(&w_scales[blk_p]));
    }
    LOOPY_PDL_ENTRY();
    if (col_base + 3u >= d) return;

    constexpr float inv_hc = 0.25f;
    const uint32_t total4 = n_tok * 64u;
    float4* s_xf = reinterpret_cast<float4*>(qwen4_smem_f32);
    for (uint32_t idx = threadIdx.x; idx < total4; idx += 128u) {
        const uint32_t t = idx >> 6;
        const uint32_t j = idx & 63u;
        const uint32_t b = j >> 3;
        const uint32_t c8 = j & 7u;
        const float4* lo4 = reinterpret_cast<const float4*>(lo_inject + static_cast<size_t>(t) * lo_stride);
        const float4 v = loopy_ld_act(&lo4[j]);
        if constexpr (PRE_SILU) {
            s_xf[t * 72u + b * 9u + c8] = v;
        } else {
            s_xf[t * 72u + b * 9u + c8] = make_float4(
                qwen4_silu_f32(v.x * inv_hc), qwen4_silu_f32(v.y * inv_hc),
                qwen4_silu_f32(v.z * inv_hc), qwen4_silu_f32(v.w * inv_hc));
        }
    }
    if constexpr (!PRE_SILU) {
        if (inject_out != nullptr && blockIdx.x == 0u && threadIdx.x < n_tok * 4u) {
            const uint32_t t = threadIdx.x >> 2;
            const uint32_t ss = threadIdx.x & 3u;
            inject_out[static_cast<size_t>(t) * 4u + ss] =
                loopy_ld_act(&lo_inject[static_cast<size_t>(t) * lo_stride + 256u + ss]) * inv_hc;
        }
    }
    __syncthreads();

    float p02[T_MAX];
    float p13[T_MAX];
#pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        float w[8];
        qwen4_px_w8(q4.u[c], w);
        const uint32_t off = blk * 9u + c * 2u;
        for (uint32_t t = 0u; t < n_tok; ++t) {
            const float4 xf0 = s_xf[t * 72u + off];
            const float4 xf1 = s_xf[t * 72u + off + 1u];
            float a = fmaf(dsc, qwen4_px_dot8_w(w, xf0, xf1), 0.0f);
            a += __shfl_xor_sync(0xffffffffu, a, 4u, 8);
            a += __shfl_xor_sync(0xffffffffu, a, 2u, 8);
            a += __shfl_xor_sync(0xffffffffu, a, 1u, 8);
            if (blk == 0u) {
                if (c == 0u) {
                    p02[t] = a;
                } else if (c == 1u) {
                    p13[t] = a;
                } else if (c == 2u) {
                    p02[t] += a;
                } else {
                    s_gate[s][t][row_off] = p02[t] + (p13[t] + a);
                }
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < n_tok * 4u) {
        const uint32_t t = threadIdx.x >> 2;
        const uint32_t c = threadIdx.x & 3u;
        const uint32_t col = col_base + c;
        float acc = 0.0f;
#pragma unroll
        for (uint32_t ss = 0u; ss < 4u; ++ss) {
            const float xv = loopy_ld_act(&xn[(static_cast<size_t>(t) * 4u + ss) * d + col]);
            acc = fmaf(xv, qwen4_sigmoid_f32(s_gate[ss][t][c]), acc);
        }
        cur_out[static_cast<size_t>(t) * d + col] = acc * inv_hc;
    }
}

template <bool PRE_SILU>
static inline void qwen4_launch_hc_up_b16_v8_or_v9(
    cudaStream_t st,
    const uint4* w_qs, const __half* w_scales,
    uint32_t hc, uint32_t d, uint32_t hc_lr, uint32_t lo_stride,
    const float* lo_ptr, uint32_t n_tok, float* inject_out,
    const float* xn, float* cur_out
) {
    const uint32_t n_tiles = (d + 3u) >> 2;
    const size_t smem = static_cast<size_t>(n_tok) * 72u * sizeof(float4);
    if (n_tok <= 4u) {
        loopy_launch_pdl(qwen4_hc_up_collapse_q8_0_b16_v8_kernel<4u, PRE_SILU>, n_tiles, 128, smem, st,
            w_qs, w_scales, hc, d, hc_lr, lo_stride, lo_ptr, n_tok, inject_out, xn, cur_out);
    } else if (n_tok <= 8u) {
        loopy_launch_pdl(qwen4_hc_up_collapse_q8_0_b16_v8_kernel<8u, PRE_SILU>, n_tiles, 128, smem, st,
            w_qs, w_scales, hc, d, hc_lr, lo_stride, lo_ptr, n_tok, inject_out, xn, cur_out);
    } else {
        loopy_launch_pdl(qwen4_hc_up_collapse_q8_0_b16_v8_kernel<16u, PRE_SILU>, n_tiles, 128, smem, st,
            w_qs, w_scales, hc, d, hc_lr, lo_stride, lo_ptr, n_tok, inject_out, xn, cur_out);
    }
}

extern "C" int loopy_cuda_qwen4_hc_up_collapse_q8_0_ntok(
    uint64_t stream, uint64_t w_qs, uint64_t w_scales, uint32_t hc, uint32_t d, uint32_t hc_lr,
    uint32_t lo_stride, uint64_t lo_inject, uint32_t n_tok, uint64_t inject_out, uint64_t xn, uint64_t cur_out
) {
    if (n_tok < 2u || n_tok > 16u || hc == 0u || hc > 4u || (d & 1u) != 0u
        || hc_lr == 0u || (hc_lr % 32u) != 0u || (lo_stride & 3u) != 0u) {
        return -1;
    }
    const bool px = (qwen4_px_flags() & 1) != 0;
    if (qwen4_q8_0_gemv1_route(hc * d, hc_lr, px ? 1 : 0) != QWEN4_Q8_GEMV1_LANE32_SMEM) {
        return -1;
    }
    const size_t smem = static_cast<size_t>(n_tok) * hc_lr * (px ? sizeof(float) : sizeof(__half));
    if (smem + 2048u > 48u * 1024u) {
        return -1;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (px && hc == 4u && hc_lr == 256u && n_tok >= 2u && n_tok <= 16u
        && (d & 3u) == 0u && (w_qs & 31u) == 0u && ((xn & 15u) == 0u) && ((cur_out & 15u) == 0u)) {
        qwen4_launch_hc_up_b16_v8_or_v9<false>(
            st,
            reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales),
            hc, d, hc_lr, lo_stride, reinterpret_cast<const float*>(lo_inject),
            n_tok, reinterpret_cast<float*>(inject_out),
            reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
        return static_cast<int>(cudaGetLastError());
    }
    const int hcup_v6 = qwen4_hcup_v6_mode();
    if (px && hcup_v6 > 0 && hc == 4u && hc_lr == 256u && n_tok >= 2u && n_tok <= 4u
        && (d & 3u) == 0u && (w_qs & 31u) == 0u && ((xn & 15u) == 0u) && ((cur_out & 15u) == 0u)) {
        const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
        const size_t smem_v6 = static_cast<size_t>(n_tok) * 72u * sizeof(float4);
        auto launch_v6 = [&](uint32_t grid, auto k2, auto k3, auto k4) {
            if (n_tok == 2u) {
                loopy_launch_pdl(k2, grid, 128, smem_v6, st,
                    reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
                    reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
                    reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
            } else if (n_tok == 3u) {
                loopy_launch_pdl(k3, grid, 128, smem_v6, st,
                    reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
                    reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
                    reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
            } else {
                loopy_launch_pdl(k4, grid, 128, smem_v6, st,
                    reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
                    reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
                    reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
            }
        };
        if (hcup_v6 >= 3 && (d & 7u) == 0u) {
            const uint32_t grid = (hcup_v6 == 4)
                ? qwen4_min_u32((d + 7u) >> 3, n_sm)
                : qwen4_min_u32((d + 7u) >> 3, 256u);
            launch_v6(grid,
                qwen4_hc_up_collapse_q8_0_ntok_v6_kernel<2u, 2u>,
                qwen4_hc_up_collapse_q8_0_ntok_v6_kernel<3u, 2u>,
                qwen4_hc_up_collapse_q8_0_ntok_v6_kernel<4u, 2u>);
        } else {
            const uint32_t grid = (hcup_v6 == 2)
                ? ((d + 3u) >> 2)
                : qwen4_min_u32((d + 3u) >> 2, n_sm * 2u);
            launch_v6(grid,
                qwen4_hc_up_collapse_q8_0_ntok_v6_kernel<2u, 1u>,
                qwen4_hc_up_collapse_q8_0_ntok_v6_kernel<3u, 1u>,
                qwen4_hc_up_collapse_q8_0_ntok_v6_kernel<4u, 1u>);
        }
        return static_cast<int>(cudaGetLastError());
    }
    const int hcup_v4 = qwen4_hcup_v4_mode();
    if (px && hcup_v4 > 0 && hc == 4u && hc_lr == 256u && n_tok >= 2u && n_tok <= 4u
        && (d & 3u) == 0u && (w_qs & 31u) == 0u) {
        const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
        const size_t smem_v5 = static_cast<size_t>(n_tok) * 72u * sizeof(float4);
        uint32_t grid = (d + 3u) >> 2;
        if (hcup_v4 == 1) grid = qwen4_min_u32(grid, n_sm * 3u);
        else if (hcup_v4 == 3) grid = qwen4_min_u32(grid, n_sm * 2u);
        if (n_tok == 2u) {
            loopy_launch_pdl(qwen4_hc_up_collapse_q8_0_ntok_v5_kernel<2u>, grid, 128, smem_v5, st,
                reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
                reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
                reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
        } else if (n_tok == 3u) {
            loopy_launch_pdl(qwen4_hc_up_collapse_q8_0_ntok_v5_kernel<3u>, grid, 128, smem_v5, st,
                reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
                reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
                reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
        } else {
            loopy_launch_pdl(qwen4_hc_up_collapse_q8_0_ntok_v5_kernel<4u>, grid, 128, smem_v5, st,
                reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
                reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
                reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
        }
        return static_cast<int>(cudaGetLastError());
    }
    const int hcup_ldg256 = qwen4_hcup_ldg256_mode();
    if (px && hcup_ldg256 > 0 && hc == 4u && hc_lr == 256u && n_tok >= 2u && n_tok <= 4u && (w_qs & 31u) == 0u) {
        const size_t smem_ldg = static_cast<size_t>(n_tok) * 72u * sizeof(float4);
        const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
        auto launch_ldg = [&](uint32_t grid, uint32_t warps, auto k2_8, auto k3_8, auto k4_8, auto k2_4, auto k3_4, auto k4_4) {
            if (warps == 8u) {
                if (n_tok == 2u) {
                    loopy_launch_pdl(k2_8, grid, 256, smem_ldg, st,
                        reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
                        reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
                        reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
                } else if (n_tok == 3u) {
                    loopy_launch_pdl(k3_8, grid, 256, smem_ldg, st,
                        reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
                        reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
                        reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
                } else {
                    loopy_launch_pdl(k4_8, grid, 256, smem_ldg, st,
                        reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
                        reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
                        reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
                }
            } else {
                if (n_tok == 2u) {
                    loopy_launch_pdl(k2_4, grid, 128, smem_ldg, st,
                        reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
                        reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
                        reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
                } else if (n_tok == 3u) {
                    loopy_launch_pdl(k3_4, grid, 128, smem_ldg, st,
                        reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
                        reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
                        reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
                } else {
                    loopy_launch_pdl(k4_4, grid, 128, smem_ldg, st,
                        reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
                        reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
                        reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
                }
            }
        };
        uint32_t warps = (hcup_ldg256 == 1) ? 8u : ((hcup_ldg256 == 4) ? 12u : 4u);
        uint32_t grid = (hcup_ldg256 == 1) ? ((d + 7u) >> 3)
            : ((hcup_ldg256 == 4) ? ((d + 11u) / 12u)
            : ((hcup_ldg256 == 2) ? ((d + 3u) >> 2)
            : qwen4_min_u32((d + 3u) >> 2, n_sm * 2u)));
        if (warps == 12u) {
            if (n_tok == 2u) {
                loopy_launch_pdl(qwen4_hc_up_collapse_q8_0_ntok_ldg256_kernel<2u, 12u>, grid, 384, smem_ldg, st,
                    reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
                    reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
                    reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
            } else if (n_tok == 3u) {
                loopy_launch_pdl(qwen4_hc_up_collapse_q8_0_ntok_ldg256_kernel<3u, 12u>, grid, 384, smem_ldg, st,
                    reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
                    reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
                    reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
            } else {
                loopy_launch_pdl(qwen4_hc_up_collapse_q8_0_ntok_ldg256_kernel<4u, 12u>, grid, 384, smem_ldg, st,
                    reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
                    reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
                    reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
            }
            return static_cast<int>(cudaGetLastError());
        }
        launch_ldg(grid, warps,
            qwen4_hc_up_collapse_q8_0_ntok_ldg256_kernel<2u, 8u>,
            qwen4_hc_up_collapse_q8_0_ntok_ldg256_kernel<3u, 8u>,
            qwen4_hc_up_collapse_q8_0_ntok_ldg256_kernel<4u, 8u>,
            qwen4_hc_up_collapse_q8_0_ntok_ldg256_kernel<2u, 4u>,
            qwen4_hc_up_collapse_q8_0_ntok_ldg256_kernel<3u, 4u>,
            qwen4_hc_up_collapse_q8_0_ntok_ldg256_kernel<4u, 4u>);
        return static_cast<int>(cudaGetLastError());
    }
    const int hcup_fast = qwen4_hcup_fast_mode();
    if (px && hcup_fast > 0 && hc == 4u && (n_tok == 2u || n_tok == 3u) && (d & 7u) == 0u && hc_lr <= 1024u) {
        if (hcup_fast == 1) {
            const uint32_t grid = (d + 3u) >> 2;
            if (n_tok == 2u) {
                loopy_launch_pdl(qwen4_hc_up_collapse_q8_0_ntok_v4_kernel<2u, 8u>, grid, 128, smem, st,
                    reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
                    reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
                    reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
            } else {
                loopy_launch_pdl(qwen4_hc_up_collapse_q8_0_ntok_v4_kernel<3u, 8u>, grid, 128, smem, st,
                    reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
                    reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
                    reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
            }
        } else {
            const uint32_t grid = (d + 15u) >> 4;
            if (n_tok == 2u) {
                loopy_launch_pdl(qwen4_hc_up_collapse_q8_0_ntok_v4_kernel<2u, 16u>, grid, 128, smem, st,
                    reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
                    reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
                    reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
            } else {
                loopy_launch_pdl(qwen4_hc_up_collapse_q8_0_ntok_v4_kernel<3u, 16u>, grid, 128, smem, st,
                    reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
                    reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
                    reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
            }
        }
        return static_cast<int>(cudaGetLastError());
    }
    const int hcup_v3 = qwen4_hcup_v3_mode();
    if (px && hcup_v3 > 0 && hc == 4u && n_tok >= 2u && n_tok <= 4u && (d & 7u) == 0u && hc_lr <= 1024u) {
        const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
        auto launch_v3 = [&](uint32_t cols, uint32_t grid, auto k2, auto k3, auto k4) {
            (void)cols;
            if (n_tok == 2u) {
                loopy_launch_pdl(k2, grid, 128, smem, st,
                    reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
                    reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
                    reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
            } else if (n_tok == 3u) {
                loopy_launch_pdl(k3, grid, 128, smem, st,
                    reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
                    reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
                    reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
            } else {
                loopy_launch_pdl(k4, grid, 128, smem, st,
                    reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
                    reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
                    reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
            }
        };
        if (hcup_v3 == 2) {
            const uint32_t grid = qwen4_min_u32((d + 1u) >> 1, n_sm * 2u);
            launch_v3(2u, grid,
                qwen4_hc_up_collapse_q8_0_ntok_v3_kernel<2u, 2u>,
                qwen4_hc_up_collapse_q8_0_ntok_v3_kernel<3u, 2u>,
                qwen4_hc_up_collapse_q8_0_ntok_v3_kernel<4u, 2u>);
        } else {
            uint32_t grid = (d + 3u) >> 2;
            if (hcup_v3 == 3) grid = qwen4_min_u32(grid, n_sm * 3u);
            launch_v3(4u, grid,
                qwen4_hc_up_collapse_q8_0_ntok_v3_kernel<2u, 4u>,
                qwen4_hc_up_collapse_q8_0_ntok_v3_kernel<3u, 4u>,
                qwen4_hc_up_collapse_q8_0_ntok_v3_kernel<4u, 4u>);
        }
        return static_cast<int>(cudaGetLastError());
    }
    if (px && qwen4_hcup_v2_enabled() && hc == 4u && (n_tok == 2u || n_tok == 3u) && (d & 7u) == 0u && hc_lr <= 1024u) {
        const uint32_t grid_v2 = (d + 7u) >> 3;
        if (n_tok == 2u) {
            loopy_launch_pdl(qwen4_hc_up_collapse_q8_0_ntok_v2_kernel<2u, true, 2u>,
                grid_v2, 256, smem, st,
                reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
                reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
                reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
        } else {
            loopy_launch_pdl(qwen4_hc_up_collapse_q8_0_ntok_v2_kernel<3u, true, 2u>,
                grid_v2, 256, smem, st,
                reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
                reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
                reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
        }
        return static_cast<int>(cudaGetLastError());
    }
    const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
    const uint32_t grid = qwen4_min_u32(d, n_sm * 3u);
    if (n_tok <= 2u) {
        loopy_launch_pdl(px ? qwen4_hc_up_collapse_q8_0_ntok_kernel<2u, true, true> : qwen4_hc_up_collapse_q8_0_ntok_kernel<2u, false, true>,
            grid, 32u * hc, smem, st,
            reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
            reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
            reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
    } else if (n_tok <= 4u) {
        loopy_launch_pdl(px ? qwen4_hc_up_collapse_q8_0_ntok_kernel<4u, true, true> : qwen4_hc_up_collapse_q8_0_ntok_kernel<4u, false, true>,
            grid, 32u * hc, smem, st,
            reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
            reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
            reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
    } else if (n_tok <= 8u) {
        loopy_launch_pdl(px ? qwen4_hc_up_collapse_q8_0_ntok_kernel<8u, true, true> : qwen4_hc_up_collapse_q8_0_ntok_kernel<8u, false, true>,
            grid, 32u * hc, smem, st,
            reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
            reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
            reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
    } else {
        loopy_launch_pdl(px ? qwen4_hc_up_collapse_q8_0_ntok_kernel<16u, true, false> : qwen4_hc_up_collapse_q8_0_ntok_kernel<16u, false, false>,
            grid, 32u * hc, smem, st,
            reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
            reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
            reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
    }
    return static_cast<int>(cudaGetLastError());
}

// Single-token fused qwen4_hc_silu_scale_split + Q4_0 hc up GEMV + qwen4_hc_gate_collapse.
// Matches gemv_q4_packed_kernel's linear __half2 SMEM + dot_cuda_q4_block_smem_h2 arithmetic bit for bit.
template <bool PF>
__global__ void qwen4_hc_up_collapse_q4_0_1tok_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t hc,
    uint32_t d,
    uint32_t hc_lr,
    const float* __restrict__ lo_inject, // [hc_lr (+ hc)]
    float* __restrict__ inject_out,      // [hc] or nullptr
    const float* __restrict__ xn,        // [hc, d]
    float* __restrict__ cur_out          // [d]
) {
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_gate[32];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t s = warp >> 1;
    const uint32_t col = blockIdx.x * 2u + (warp & 1u);
    const uint32_t r = s * d + col;
    const uint32_t n_blocks = hc_lr / 32u;
    const size_t row_blk = static_cast<size_t>(r) * n_blocks;
    const uint4* r_qs = w_qs + row_blk;
    const __half* r_sc = w_scales + row_blk;
    uint2* s_x = reinterpret_cast<uint2*>(qwen4_smem_f32);
    __half2* s_xh2 = reinterpret_cast<__half2*>(qwen4_smem_f32);

    uint4 pq;
    __half pd = __float2half_rn(0.0f);
    if (PF && lane < n_blocks) {
        pq = __ldg(&r_qs[lane]);
        pd = __ldg(&r_sc[lane]);
    }
    LOOPY_PDL_ENTRY();

    const float inv_hc = 1.0f / static_cast<float>(hc);
    const float4* lo4 = reinterpret_cast<const float4*>(lo_inject);
    for (uint32_t j = threadIdx.x; j < (hc_lr >> 2); j += blockDim.x) {
        const float4 v = loopy_ld_act(&lo4[j]);
        Half2U32 a, b;
        a.h2 = __floats2half2_rn(qwen4_silu_f32(v.x * inv_hc), qwen4_silu_f32(v.y * inv_hc));
        b.h2 = __floats2half2_rn(qwen4_silu_f32(v.z * inv_hc), qwen4_silu_f32(v.w * inv_hc));
        s_x[j] = make_uint2(a.u32, b.u32);
    }
    if (inject_out != nullptr && blockIdx.x == 0u && threadIdx.x < hc) {
        inject_out[threadIdx.x] = loopy_ld_act(&lo_inject[hc_lr + threadIdx.x]) * inv_hc;
    }
    __syncthreads();

    float acc = 0.0f;
    uint32_t b0 = lane;
    if (PF && lane < n_blocks) {
        acc += dot_cuda_q4_block_smem_h2(pq, pd, s_xh2 + lane * 16u);
        b0 = lane + 32u;
    }
    for (uint32_t b = b0; b < n_blocks; b += 32u) {
        acc += dot_cuda_q4_block_smem_h2(__ldg(&r_qs[b]), __ldg(&r_sc[b]), s_xh2 + b * 16u);
    }
    acc = qwen4_warp_reduce_sum_width(acc, 32u);
    if (lane == 0u) s_gate[warp] = acc;
    __syncthreads();
    if (threadIdx.x < 2u) {
        const uint32_t c = blockIdx.x * 2u + threadIdx.x;
        float a = 0.0f;
        for (uint32_t ss = 0u; ss < hc; ++ss) {
            a = fmaf(loopy_ld_act(&xn[static_cast<size_t>(ss) * d + c]), qwen4_sigmoid_f32(s_gate[ss * 2u + threadIdx.x]), a);
        }
        cur_out[c] = a * inv_hc;
    }
}

// Multi-token (2..8) fused qwen4_hc_silu_scale_split + Q4_0 hc up GEMM + qwen4_hc_gate_collapse.
// Pre-unpacks each Q4_0 block once across all n_tok tokens and reproduces 1-token GEMV arithmetic.
template <uint32_t T>
__global__ void __launch_bounds__(256) qwen4_hc_up_collapse_q4_0_ntok_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t hc,
    uint32_t d,
    uint32_t hc_lr,
    uint32_t lo_stride,
    const float* __restrict__ lo_inject, // [n_tok, lo_stride]
    uint32_t n_tok,
    float* __restrict__ inject_out,      // [n_tok, hc] or nullptr
    const float* __restrict__ xn,        // [n_tok, hc, d]
    float* __restrict__ cur_out          // [n_tok, d]
) {
    LOOPY_PDL_ENTRY();
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_gate[32][T];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t s = warp >> 1;
    const uint32_t col = blockIdx.x * 2u + (warp & 1u);
    const uint32_t r = s * d + col;
    const uint32_t n_blocks = hc_lr / 32u;
    const size_t row_blk = static_cast<size_t>(r) * n_blocks;
    const uint4* r_qs = w_qs + row_blk;
    const __half* r_sc = w_scales + row_blk;
    uint2* s_x = reinterpret_cast<uint2*>(qwen4_smem_f32);
    __half2* s_xh2 = reinterpret_cast<__half2*>(qwen4_smem_f32);

    const float inv_hc = 1.0f / static_cast<float>(hc);
    const uint32_t n4 = hc_lr >> 2;
    const uint32_t total4 = n_tok * n4;
    for (uint32_t idx = threadIdx.x; idx < total4; idx += blockDim.x) {
        const uint32_t t = idx / n4;
        const uint32_t j = idx - t * n4;
        const float4* lo4 = reinterpret_cast<const float4*>(lo_inject + static_cast<size_t>(t) * lo_stride);
        const float4 v = loopy_ld_act(&lo4[j]);
        Half2U32 a, b;
        a.h2 = __floats2half2_rn(qwen4_silu_f32(v.x * inv_hc), qwen4_silu_f32(v.y * inv_hc));
        b.h2 = __floats2half2_rn(qwen4_silu_f32(v.z * inv_hc), qwen4_silu_f32(v.w * inv_hc));
        s_x[static_cast<size_t>(t) * n4 + j] = make_uint2(a.u32, b.u32);
    }
    if (inject_out != nullptr && blockIdx.x == 0u && threadIdx.x < n_tok * hc) {
        const uint32_t t = threadIdx.x / hc;
        const uint32_t ss = threadIdx.x - t * hc;
        inject_out[static_cast<size_t>(t) * hc + ss] =
            loopy_ld_act(&lo_inject[static_cast<size_t>(t) * lo_stride + hc_lr + ss]) * inv_hc;
    }
    __syncthreads();

    float acc[T];
#pragma unroll
    for (uint32_t t = 0u; t < T; ++t) acc[t] = 0.0f;

    for (uint32_t b = lane; b < n_blocks; b += 32u) {
        const uint4 q = __ldg(&r_qs[b]);
        const float d_w = __half2float(__ldg(&r_sc[b]));
        __half2 wh[16];
        unpack_cuda_q4_to_h2_16(q, wh);
#pragma unroll
        for (uint32_t t = 0u; t < T; ++t) {
            if (t < n_tok) {
                acc[t] += dot_cuda_q4_unpacked_h2_h2(
                    wh, d_w, s_xh2 + (static_cast<size_t>(t) * n_blocks + b) * 16u);
            }
        }
    }

#pragma unroll
    for (uint32_t t = 0u; t < T; ++t) {
        if (t < n_tok) {
            const float v = qwen4_warp_reduce_sum_width(acc[t], 32u);
            if (lane == 0u) s_gate[warp][t] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x < 2u * n_tok) {
        const uint32_t t = threadIdx.x >> 1;
        const uint32_t lc = threadIdx.x & 1u;
        const uint32_t c = blockIdx.x * 2u + lc;
        float a = 0.0f;
        for (uint32_t ss = 0u; ss < hc; ++ss) {
            a = fmaf(loopy_ld_act(&xn[(static_cast<size_t>(t) * hc + ss) * d + c]),
                     qwen4_sigmoid_f32(s_gate[ss * 2u + lc][t]), a);
        }
        cur_out[static_cast<size_t>(t) * d + c] = a * inv_hc;
    }
}

static inline int qwen4_hcup_q4_wave_mode() {
    static const int v = [] {
        const char* e = getenv("LOOPY_QWEN4_HCUP_Q4_WAVE");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 0;
    }();
    return v;
}

template <bool PF>
__global__ void __launch_bounds__(128) qwen4_hc_up_collapse_q4_0_1tok_wave_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t hc,
    uint32_t d,
    uint32_t hc_lr,
    const float* __restrict__ lo_inject,
    float* __restrict__ inject_out,
    const float* __restrict__ xn,
    float* __restrict__ cur_out
) {
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_gate[16];
    const uint32_t grp = threadIdx.x >> 3;
    const uint32_t sub = threadIdx.x & 7u;
    const uint32_t s = grp >> 2;
    const uint32_t lc = grp & 3u;
    const uint32_t n_blocks = hc_lr / 32u;
    uint2* s_x = reinterpret_cast<uint2*>(qwen4_smem_f32);
    __half2* s_xh2 = reinterpret_cast<__half2*>(qwen4_smem_f32);

    const uint32_t col0 = blockIdx.x * 4u + lc;
    uint4 pq = make_uint4(0u, 0u, 0u, 0u);
    __half pd = __float2half_rn(0.0f);
    if (PF && s < hc && col0 < d && sub < n_blocks) {
        const size_t row_blk0 = static_cast<size_t>(s * d + col0) * n_blocks;
        pq = __ldg(&w_qs[row_blk0 + sub]);
        pd = __ldg(&w_scales[row_blk0 + sub]);
    }
    LOOPY_PDL_ENTRY();

    const float inv_hc = 1.0f / static_cast<float>(hc);
    const float4* lo4 = reinterpret_cast<const float4*>(lo_inject);
    for (uint32_t j = threadIdx.x; j < (hc_lr >> 2); j += blockDim.x) {
        const float4 v = loopy_ld_act(&lo4[j]);
        Half2U32 a, b;
        a.h2 = __floats2half2_rn(qwen4_silu_f32(v.x * inv_hc), qwen4_silu_f32(v.y * inv_hc));
        b.h2 = __floats2half2_rn(qwen4_silu_f32(v.z * inv_hc), qwen4_silu_f32(v.w * inv_hc));
        s_x[j] = make_uint2(a.u32, b.u32);
    }
    if (inject_out != nullptr && blockIdx.x == 0u && threadIdx.x < hc) {
        inject_out[threadIdx.x] = loopy_ld_act(&lo_inject[hc_lr + threadIdx.x]) * inv_hc;
    }
    __syncthreads();

    for (uint32_t col_base = blockIdx.x * 4u; col_base < d; col_base += gridDim.x * 4u) {
        const uint32_t col = col_base + lc;
        float acc = 0.0f;
        if (s < hc && col < d) {
            const size_t row_blk = static_cast<size_t>(s * d + col) * n_blocks;
            const uint4* r_qs = w_qs + row_blk;
            const __half* r_sc = w_scales + row_blk;
            uint32_t b0 = sub;
            if (PF && col_base == blockIdx.x * 4u && sub < n_blocks) {
                acc += dot_cuda_q4_block_smem_h2(pq, pd, s_xh2 + sub * 16u);
                b0 = sub + 8u;
            }
            for (uint32_t b = b0; b < n_blocks; b += 8u) {
                acc += dot_cuda_q4_block_smem_h2(__ldg(&r_qs[b]), __ldg(&r_sc[b]), s_xh2 + b * 16u);
            }
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        if (sub == 0u) s_gate[grp] = acc;
        __syncthreads();
        if (threadIdx.x < 4u) {
            const uint32_t c = col_base + threadIdx.x;
            if (c < d) {
                float a = 0.0f;
                for (uint32_t ss = 0u; ss < hc; ++ss) {
                    a = fmaf(loopy_ld_act(&xn[static_cast<size_t>(ss) * d + c]),
                             qwen4_sigmoid_f32(s_gate[ss * 4u + threadIdx.x]), a);
                }
                cur_out[c] = a * inv_hc;
            }
        }
        if (col_base + gridDim.x * 4u < d) __syncthreads();
    }
}

extern "C" int loopy_cuda_qwen4_hc_up_collapse_q4_0(
    uint64_t stream, uint64_t w_qs, uint64_t w_scales, uint32_t hc, uint32_t d, uint32_t hc_lr,
    uint64_t lo_inject, uint64_t inject_out, uint64_t xn, uint64_t cur_out
) {
    if (hc == 0u || hc > 16u || (d & 1u) != 0u || hc_lr == 0u || (hc_lr % 32u) != 0u || hc_lr > 4096u) {
        return -1;
    }
    const bool pf = qwen4_gemv_pf_enabled();
    const size_t smem = static_cast<size_t>(hc_lr) * sizeof(__half);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const int wmode = qwen4_hcup_q4_wave_mode();
    if (wmode > 0 && hc == 4u && (d & 3u) == 0u && hc_lr <= 256u) {
        const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
        const uint32_t quads = d / 4u;
        const uint32_t grid = (wmode == 1) ? qwen4_min_u32(quads, n_sm)
            : ((wmode == 2) ? qwen4_min_u32(quads, n_sm * 2u)
            : ((wmode == 3) ? qwen4_min_u32(quads, n_sm * 3u) : quads));
        auto wkern = pf ? qwen4_hc_up_collapse_q4_0_1tok_wave_kernel<true> : qwen4_hc_up_collapse_q4_0_1tok_wave_kernel<false>;
        loopy_launch_pdl(wkern, grid, 128u, smem, st,
            reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr,
            reinterpret_cast<const float*>(lo_inject), reinterpret_cast<float*>(inject_out),
            reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
        return static_cast<int>(cudaGetLastError());
    }
    auto kern = pf ? qwen4_hc_up_collapse_q4_0_1tok_kernel<true> : qwen4_hc_up_collapse_q4_0_1tok_kernel<false>;
    loopy_launch_pdl(kern, d / 2u, 64u * hc, smem, st,
        reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr,
        reinterpret_cast<const float*>(lo_inject), reinterpret_cast<float*>(inject_out),
        reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
    return static_cast<int>(cudaGetLastError());
}

extern "C" int loopy_cuda_qwen4_hc_up_collapse_q4_0_ntok(
    uint64_t stream, uint64_t w_qs, uint64_t w_scales, uint32_t hc, uint32_t d, uint32_t hc_lr,
    uint32_t lo_stride, uint64_t lo_inject, uint32_t n_tok, uint64_t inject_out, uint64_t xn, uint64_t cur_out
) {
    if (n_tok < 2u || n_tok > 8u || hc == 0u || hc > 4u || (d & 1u) != 0u
        || hc_lr == 0u || (hc_lr % 32u) != 0u || (lo_stride & 3u) != 0u) {
        return -1;
    }
    const size_t smem = static_cast<size_t>(n_tok) * hc_lr * sizeof(__half);
    if (smem + 2048u > 48u * 1024u) {
        return -1;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (n_tok <= 2u) {
        loopy_launch_pdl(qwen4_hc_up_collapse_q4_0_ntok_kernel<2u>,
            d / 2u, 64u * hc, smem, st,
            reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
            reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
            reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
    } else if (n_tok <= 4u) {
        loopy_launch_pdl(qwen4_hc_up_collapse_q4_0_ntok_kernel<4u>,
            d / 2u, 64u * hc, smem, st,
            reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
            reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
            reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
    } else {
        loopy_launch_pdl(qwen4_hc_up_collapse_q4_0_ntok_kernel<8u>,
            d / 2u, 64u * hc, smem, st,
            reinterpret_cast<const uint4*>(w_qs), reinterpret_cast<const __half*>(w_scales), hc, d, hc_lr, lo_stride,
            reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
            reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
    }
    return static_cast<int>(cudaGetLastError());
}

// Fused BF16 HC gate tail (`output_hc` [hc*d, hc_lr], bit-exact with launch_bf16_gemm vec8<8u> +
// hc_silu_scale_split + hc_gate_collapse). 4 cols * hc streams = 32*hc threads/CTA (128 for hc=4),
// grid = min((d + 3) / 4, 3 * n_sm) = 510 CTAs (1 wave).
template <bool PF>
__global__ void qwen4_hc_up_collapse_bf16_1tok_kernel(
    const uint16_t* __restrict__ w_bf16,
    uint32_t hc,
    uint32_t d,
    uint32_t hc_lr,
    const float* __restrict__ lo_inject,
    float* __restrict__ inject_out,
    const float* __restrict__ xn,
    float* __restrict__ cur_out
) {
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_gate[16][4];
    const uint32_t group = threadIdx.x >> 3;
    const uint32_t s = group >> 2;
    const uint32_t col_g = group & 3u;
    const uint32_t sub_lane = threadIdx.x & 7u;
    const uint32_t cols8 = hc_lr >> 3;
    const uint32_t col_base0 = blockIdx.x * 4u;
    const uint32_t col0 = col_base0 + col_g;

    uint4 pw[2];
    if (PF && col0 < d && s < hc) {
        const uint4* w8_0 = reinterpret_cast<const uint4*>(w_bf16 + (static_cast<size_t>(s) * d + col0) * hc_lr);
#pragma unroll
        for (uint32_t i = 0; i < 2u; ++i) {
            const uint32_t lj = sub_lane + i * 8u;
            if (lj < cols8) pw[i] = __ldg(&w8_0[lj]);
        }
    }
    LOOPY_PDL_ENTRY();

    const float inv_hc = 1.0f / static_cast<float>(hc);
    const float4* lo4 = reinterpret_cast<const float4*>(lo_inject);
    float4* sm4 = reinterpret_cast<float4*>(qwen4_smem_f32);
    for (uint32_t j = threadIdx.x; j < (hc_lr >> 2); j += blockDim.x) {
        const float4 v = loopy_ld_act(&lo4[j]);
        sm4[j] = make_float4(
            qwen4_silu_f32(v.x * inv_hc), qwen4_silu_f32(v.y * inv_hc),
            qwen4_silu_f32(v.z * inv_hc), qwen4_silu_f32(v.w * inv_hc));
    }
    if (inject_out != nullptr && blockIdx.x == 0u && threadIdx.x < hc) {
        inject_out[threadIdx.x] = loopy_ld_act(&lo_inject[hc_lr + threadIdx.x]) * inv_hc;
    }
    __syncthreads();

    for (uint32_t col_base = col_base0; col_base < d; col_base += gridDim.x * 4u) {
        const uint32_t col = col_base + col_g;
        if (col < d && s < hc) {
            const uint4* w8 = reinterpret_cast<const uint4*>(w_bf16 + (static_cast<size_t>(s) * d + col) * hc_lr);
            float acc = 0.0f;
            uint32_t lj0 = sub_lane;
            if (PF && col_base == col_base0) {
#pragma unroll
                for (uint32_t i = 0; i < 2u; ++i) {
                    const uint32_t lj = sub_lane + i * 8u;
                    if (lj < cols8) {
                        acc += qwen4_dot_bf16x8_f4(pw[i], sm4[lj * 2u], sm4[lj * 2u + 1u]);
                    }
                }
                lj0 = sub_lane + 16u;
            }
            for (uint32_t lj = lj0; lj < cols8; lj += 8u) {
                acc += qwen4_dot_bf16x8_f4(__ldg(&w8[lj]), sm4[lj * 2u], sm4[lj * 2u + 1u]);
            }
            acc = qwen4_warp_reduce_sum_width(acc, 8u);
            if (sub_lane == 0u) s_gate[s][col_g] = acc;
        }
        __syncthreads();
        if (threadIdx.x < 4u) {
            const uint32_t c = col_base + threadIdx.x;
            if (c < d) {
                float a = 0.0f;
                for (uint32_t ss = 0u; ss < hc; ++ss) {
                    a = fmaf(loopy_ld_act(&xn[static_cast<size_t>(ss) * d + c]), qwen4_sigmoid_f32(s_gate[ss][threadIdx.x]), a);
                }
                cur_out[c] = a * inv_hc;
            }
        }
        if (col_base + gridDim.x * 4u < d) __syncthreads();
    }
}

template <uint32_t T>
__global__ void __launch_bounds__(128) qwen4_hc_up_collapse_bf16_ntok_kernel(
    const uint16_t* __restrict__ w_bf16,
    uint32_t hc,
    uint32_t d,
    uint32_t hc_lr,
    uint32_t lo_stride,
    const float* __restrict__ lo_inject,
    uint32_t n_tok,
    float* __restrict__ inject_out,
    const float* __restrict__ xn,
    float* __restrict__ cur_out
) {
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_gate[4][4][T];
    const uint32_t group = threadIdx.x >> 3;
    const uint32_t s = group >> 2;
    const uint32_t col_g = group & 3u;
    const uint32_t sub_lane = threadIdx.x & 7u;
    const uint32_t cols8 = hc_lr >> 3;
    const uint32_t col_base0 = blockIdx.x * 4u;
    const uint32_t col0 = col_base0 + col_g;

    uint4 pw[2];
    if (col0 < d && s < hc) {
        const uint4* w8_0 = reinterpret_cast<const uint4*>(w_bf16 + (static_cast<size_t>(s) * d + col0) * hc_lr);
#pragma unroll
        for (uint32_t i = 0; i < 2u; ++i) {
            const uint32_t lj = sub_lane + i * 8u;
            if (lj < cols8) pw[i] = __ldg(&w8_0[lj]);
        }
    }
    LOOPY_PDL_ENTRY();

    const float inv_hc = 1.0f / static_cast<float>(hc);
    const uint32_t n4 = hc_lr >> 2;
    const uint32_t total4 = n_tok * n4;
    float4* sm4 = reinterpret_cast<float4*>(qwen4_smem_f32);
    for (uint32_t idx = threadIdx.x; idx < total4; idx += blockDim.x) {
        const uint32_t t = idx / n4;
        const uint32_t j = idx - t * n4;
        const float4* lo4 = reinterpret_cast<const float4*>(lo_inject + static_cast<size_t>(t) * lo_stride);
        const float4 v = loopy_ld_act(&lo4[j]);
        sm4[static_cast<size_t>(t) * n4 + j] = make_float4(
            qwen4_silu_f32(v.x * inv_hc), qwen4_silu_f32(v.y * inv_hc),
            qwen4_silu_f32(v.z * inv_hc), qwen4_silu_f32(v.w * inv_hc));
    }
    if (inject_out != nullptr && blockIdx.x == 0u && threadIdx.x < n_tok * hc) {
        const uint32_t t = threadIdx.x / hc;
        const uint32_t ss = threadIdx.x - t * hc;
        inject_out[static_cast<size_t>(t) * hc + ss] =
            loopy_ld_act(&lo_inject[static_cast<size_t>(t) * lo_stride + hc_lr + ss]) * inv_hc;
    }
    __syncthreads();

    for (uint32_t col_base = col_base0; col_base < d; col_base += gridDim.x * 4u) {
        const uint32_t col = col_base + col_g;
        if (col < d && s < hc) {
            const uint4* w8 = reinterpret_cast<const uint4*>(w_bf16 + (static_cast<size_t>(s) * d + col) * hc_lr);
            float acc[T];
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) acc[t] = 0.0f;
            uint32_t lj0 = sub_lane;
            if (col_base == col_base0) {
#pragma unroll
                for (uint32_t i = 0; i < 2u; ++i) {
                    const uint32_t lj = sub_lane + i * 8u;
                    if (lj < cols8) {
#pragma unroll
                        for (uint32_t t = 0u; t < T; ++t) {
                            if (t < n_tok) {
                                const size_t xb = static_cast<size_t>(t) * n4 + lj * 2u;
                                acc[t] += qwen4_dot_bf16x8_f4(pw[i], sm4[xb], sm4[xb + 1u]);
                            }
                        }
                    }
                }
                lj0 = sub_lane + 16u;
            }
            for (uint32_t lj = lj0; lj < cols8; lj += 8u) {
                const uint4 wv = __ldg(&w8[lj]);
#pragma unroll
                for (uint32_t t = 0u; t < T; ++t) {
                    if (t < n_tok) {
                        const size_t xb = static_cast<size_t>(t) * n4 + lj * 2u;
                        acc[t] += qwen4_dot_bf16x8_f4(wv, sm4[xb], sm4[xb + 1u]);
                    }
                }
            }
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) {
                if (t < n_tok) {
                    const float v = qwen4_warp_reduce_sum_width(acc[t], 8u);
                    if (sub_lane == 0u) s_gate[s][col_g][t] = v;
                }
            }
        }
        __syncthreads();
        if (threadIdx.x < 4u * n_tok) {
            const uint32_t t = threadIdx.x >> 2;
            const uint32_t lc = threadIdx.x & 3u;
            const uint32_t c = col_base + lc;
            if (c < d) {
                float a = 0.0f;
                for (uint32_t ss = 0u; ss < hc; ++ss) {
                    a = fmaf(loopy_ld_act(&xn[(static_cast<size_t>(t) * hc + ss) * d + c]),
                             qwen4_sigmoid_f32(s_gate[ss][lc][t]), a);
                }
                cur_out[static_cast<size_t>(t) * d + c] = a * inv_hc;
            }
        }
        if (col_base + gridDim.x * 4u < d) __syncthreads();
    }
}

extern "C" int loopy_cuda_qwen4_hc_up_collapse_bf16(
    uint64_t stream, uint64_t w_bf16, uint32_t hc, uint32_t d, uint32_t hc_lr,
    uint64_t lo_inject, uint64_t inject_out, uint64_t xn, uint64_t cur_out
) {
    if (hc == 0u || hc > 16u || (d & 3u) != 0u || hc_lr == 0u || (hc_lr & 7u) != 0u || hc_lr > 256u) {
        return -1;
    }
    const size_t smem = static_cast<size_t>(hc_lr) * sizeof(float);
    const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
    const uint32_t grid = qwen4_min_u32((d + 3u) / 4u, n_sm * 3u);
    const bool pf = qwen4_gemv_pf_enabled();
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    loopy_launch_pdl(pf ? qwen4_hc_up_collapse_bf16_1tok_kernel<true> : qwen4_hc_up_collapse_bf16_1tok_kernel<false>,
        grid, 32u * hc, smem, st,
        reinterpret_cast<const uint16_t*>(w_bf16), hc, d, hc_lr,
        reinterpret_cast<const float*>(lo_inject), reinterpret_cast<float*>(inject_out),
        reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
    return static_cast<int>(cudaGetLastError());
}

extern "C" int loopy_cuda_qwen4_hc_up_collapse_bf16_ntok(
    uint64_t stream, uint64_t w_bf16, uint32_t hc, uint32_t d, uint32_t hc_lr,
    uint32_t lo_stride, uint64_t lo_inject, uint32_t n_tok, uint64_t inject_out, uint64_t xn, uint64_t cur_out
) {
    if (n_tok < 2u || n_tok > 16u || hc == 0u || hc > 4u || (d & 3u) != 0u
        || hc_lr == 0u || (hc_lr & 7u) != 0u || hc_lr > 256u || (lo_stride & 3u) != 0u) {
        return -1;
    }
    const size_t smem = static_cast<size_t>(n_tok) * hc_lr * sizeof(float);
    if (smem + 2048u > 48u * 1024u) {
        return -1;
    }
    const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
    const uint32_t grid = qwen4_min_u32((d + 3u) / 4u, n_sm * 3u);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (n_tok <= 2u) {
        loopy_launch_pdl(qwen4_hc_up_collapse_bf16_ntok_kernel<2u>, grid, 32u * hc, smem, st,
            reinterpret_cast<const uint16_t*>(w_bf16), hc, d, hc_lr, lo_stride,
            reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
            reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
    } else if (n_tok <= 4u) {
        loopy_launch_pdl(qwen4_hc_up_collapse_bf16_ntok_kernel<4u>, grid, 32u * hc, smem, st,
            reinterpret_cast<const uint16_t*>(w_bf16), hc, d, hc_lr, lo_stride,
            reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
            reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
    } else if (n_tok <= 8u) {
        loopy_launch_pdl(qwen4_hc_up_collapse_bf16_ntok_kernel<8u>, grid, 32u * hc, smem, st,
            reinterpret_cast<const uint16_t*>(w_bf16), hc, d, hc_lr, lo_stride,
            reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
            reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
    } else {
        loopy_launch_pdl(qwen4_hc_up_collapse_bf16_ntok_kernel<16u>, grid, 32u * hc, smem, st,
            reinterpret_cast<const uint16_t*>(w_bf16), hc, d, hc_lr, lo_stride,
            reinterpret_cast<const float*>(lo_inject), n_tok, reinterpret_cast<float*>(inject_out),
            reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
    }
    return static_cast<int>(cudaGetLastError());
}
// (LOOPY_QWEN4_EXACT_ROWS) take every shape they support; these per-tile kernels run the rest,
// windows below LOOPY_QWEN4_EXACT_ROWS_MIN_TOK, and everything when the rows kernels are off.
// Each output is computed with exactly the per-thread arithmetic of the 1-token GEMV that
// decode uses (same lane-to-block mapping, same f16 x rounding, same dot helper, same
// reduction tree), so a verify window reproduces Off decode logits bit for bit. Weights are
// read once per TC-token tile; x is staged as f16 in SMEM when it fits, otherwise converted
// inline (both give the same halves).
#define QWEN4_NTOK_EXACT_SMEM_HALFS 24576u

static thread_local int g_qwen4_ntok_exact = 1;
static thread_local int g_qwen4_batch_x16 = 0;

extern "C" int loopy_cuda_qwen4_set_ntok_exact(int on) {
    const int prev = g_qwen4_ntok_exact;
    g_qwen4_ntok_exact = on ? 1 : 0;
    return prev;
}

extern "C" int loopy_cuda_qwen4_set_batch_x16(int on) {
    const int prev = g_qwen4_batch_x16;
    g_qwen4_batch_x16 = on ? 1 : 0;
    return prev;
}

template <uint32_t TC, bool UNR>
__global__ void qwen4_gemm_q8_0_ntok_exact_small_m_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out,
    int px
) {
    __shared__ float s_red[8][TC];
    LOOPY_PDL_ENTRY();
    const uint32_t r = blockIdx.x;
    const uint32_t t_base = blockIdx.y * TC;
    if (r >= n_rows || t_base >= n_tok) return;
    const uint32_t tc = min(TC, n_tok - t_base);

    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t blk_tid = threadIdx.x >> 2;
    const uint32_t sub = threadIdx.x & 3u;
    const size_t row_blk = static_cast<size_t>(r) * n_blocks;
    const uint2* r_qs = reinterpret_cast<const uint2*>(w_qs) + row_blk * 4u;
    const __half* r_sc = w_scales + row_blk;
    const uint32_t c4 = n_cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x) + static_cast<size_t>(t_base) * c4;

    float acc[TC];
#pragma unroll
    for (uint32_t t = 0; t < TC; ++t) acc[t] = 0.0f;
    // Unrolling keeps more weight loads in flight; each acc[t] still sums blocks in the same
    // order, so outputs stay bit-identical to the 1-token kernel.
    auto body = [&](uint32_t b) {
        const uint32_t idx8 = b * 4u + sub;
        const uint2 q = __ldg(&r_qs[idx8]);
        const __half d_h = __ldg(&r_sc[b]);
#pragma unroll
        for (uint32_t t = 0; t < TC; ++t) {
            if (t < tc) {
                const float4 xf0 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u]);
                const float4 xf1 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u + 1u]);
                if (px) {
                    acc[t] = fmaf(__half2float(d_h), qwen4_px_dot8(q, xf0, xf1), acc[t]);
                    continue;
                }
                Half2U32 h0, h1, h2, h3;
                h0.h2 = __floats2half2_rn(xf0.x, xf0.y);
                h1.h2 = __floats2half2_rn(xf0.z, xf0.w);
                h2.h2 = __floats2half2_rn(xf1.x, xf1.y);
                h3.h2 = __floats2half2_rn(xf1.z, xf1.w);
                acc[t] += qwen4_dot_q8_x8_h2_u4(q, d_h, make_uint4(h0.u32, h1.u32, h2.u32, h3.u32));
            }
        }
    };
    if constexpr (UNR) {
#pragma unroll 4
        for (uint32_t b = blk_tid; b < n_blocks; b += 64u) body(b);
    } else {
        for (uint32_t b = blk_tid; b < n_blocks; b += 64u) body(b);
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
            total = warp_reduce_sum(total);
            if (lane == 0u) out[static_cast<size_t>(t_base + t) * n_rows + r] = total;
        }
    }
}

template <uint32_t LANE_W, uint32_t TC, bool UNR>
__global__ void qwen4_gemm_q8_0_ntok_exact_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    int stage_x,
    float* __restrict__ out,
    int px
) {
    extern __shared__ float qwen4_smem_f32[];
    LOOPY_PDL_ENTRY();
    const uint32_t t_base = blockIdx.y * TC;
    if (t_base >= n_tok) return;
    const uint32_t tc = min(TC, n_tok - t_base);
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t c4 = n_cols >> 2;
    const bool use_h = (n_cols <= QWEN4_SMEM_MAX_HALFS);
    const float4* gx4 = reinterpret_cast<const float4*>(x) + static_cast<size_t>(t_base) * c4;
    if (stage_x) {
        for (uint32_t t = 0; t < tc; ++t) {
            if (px) {
                qwen4_load_f32_smem_cta(
                    x + static_cast<size_t>(t_base + t) * n_cols, n_cols,
                    qwen4_smem_f32 + static_cast<size_t>(t) * n_cols);
            } else {
                qwen4_load_f32_to_h2_smem_cta(
                    x + static_cast<size_t>(t_base + t) * n_cols, n_cols,
                    reinterpret_cast<uint2*>(qwen4_smem_f32) + static_cast<size_t>(t) * c4);
            }
        }
        __syncthreads();
    }

    const uint32_t rows_per_cta = blockDim.x / LANE_W;
    const uint32_t local_row = threadIdx.x / LANE_W;
    const uint32_t group_lane = threadIdx.x & (LANE_W - 1u);
    const uint32_t blk_lane = group_lane >> 2;
    const uint32_t sub = group_lane & 3u;
    const uint32_t blk_step = LANE_W >> 2;
    const uint32_t r = blockIdx.x * rows_per_cta + local_row;

    float acc[TC];
#pragma unroll
    for (uint32_t t = 0; t < TC; ++t) acc[t] = 0.0f;
    if (r < n_rows) {
        const uint4* sm_u4 = reinterpret_cast<const uint4*>(qwen4_smem_f32);
        const size_t row_blk = static_cast<size_t>(r) * n_blocks;
        const uint2* r_qs = reinterpret_cast<const uint2*>(w_qs) + row_blk * 4u;
        const __half* r_sc = w_scales + row_blk;
        if (px) {
            const float4* xs4 = stage_x ? reinterpret_cast<const float4*>(qwen4_smem_f32) : gx4;
            auto body = [&](uint32_t b) {
                const uint32_t idx8 = b * 4u + sub;
                const uint2 q = __ldg(&r_qs[idx8]);
                const float d = __half2float(__ldg(&r_sc[b]));
#pragma unroll
                for (uint32_t t = 0; t < TC; ++t) {
                    if (t < tc) {
                        const float4* xt = xs4 + static_cast<size_t>(t) * c4;
                        if (stage_x) {
                            acc[t] = fmaf(d, qwen4_px_dot8(q, xt[idx8 * 2u], xt[idx8 * 2u + 1u]), acc[t]);
                        } else {
                            acc[t] = fmaf(d, qwen4_px_dot8(q, loopy_ld_act(&xt[idx8 * 2u]),
                                                           loopy_ld_act(&xt[idx8 * 2u + 1u])), acc[t]);
                        }
                    }
                }
            };
            if constexpr (UNR) {
#pragma unroll 4
                for (uint32_t b = blk_lane; b < n_blocks; b += blk_step) body(b);
            } else {
                for (uint32_t b = blk_lane; b < n_blocks; b += blk_step) body(b);
            }
        } else if (use_h) {
            auto body = [&](uint32_t b) {
                const uint32_t idx8 = b * 4u + sub;
                const uint2 q = __ldg(&r_qs[idx8]);
                const __half d_h = __ldg(&r_sc[b]);
#pragma unroll
                for (uint32_t t = 0; t < TC; ++t) {
                    if (t < tc) {
                        uint4 xv;
                        if (stage_x) {
                            xv = sm_u4[static_cast<size_t>(t) * (n_cols >> 3) + idx8];
                        } else {
                            const float4 xf0 = loopy_ld_act(&gx4[static_cast<size_t>(t) * c4 + idx8 * 2u]);
                            const float4 xf1 = loopy_ld_act(&gx4[static_cast<size_t>(t) * c4 + idx8 * 2u + 1u]);
                            Half2U32 h0, h1, h2, h3;
                            h0.h2 = __floats2half2_rn(xf0.x, xf0.y);
                            h1.h2 = __floats2half2_rn(xf0.z, xf0.w);
                            h2.h2 = __floats2half2_rn(xf1.x, xf1.y);
                            h3.h2 = __floats2half2_rn(xf1.z, xf1.w);
                            xv = make_uint4(h0.u32, h1.u32, h2.u32, h3.u32);
                        }
                        acc[t] += qwen4_dot_q8_x8_h2_u4(q, d_h, xv);
                    }
                }
            };
            if constexpr (UNR) {
#pragma unroll 4
                for (uint32_t b = blk_lane; b < n_blocks; b += blk_step) body(b);
            } else {
                for (uint32_t b = blk_lane; b < n_blocks; b += blk_step) body(b);
            }
        } else {
            for (uint32_t b = blk_lane; b < n_blocks; b += blk_step) {
                const uint32_t idx8 = b * 4u + sub;
                const uint2 q = __ldg(&r_qs[idx8]);
                const float d = __half2float(__ldg(&r_sc[b]));
#pragma unroll
                for (uint32_t t = 0; t < TC; ++t) {
                    if (t < tc) {
                        acc[t] = fmaf(d, dot_s8x4_f4(static_cast<int32_t>(q.x), loopy_ld_act(&gx4[static_cast<size_t>(t) * c4 + idx8 * 2u]))
                                    + dot_s8x4_f4(static_cast<int32_t>(q.y), loopy_ld_act(&gx4[static_cast<size_t>(t) * c4 + idx8 * 2u + 1u])), acc[t]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (uint32_t t = 0; t < TC; ++t) {
        const float v = qwen4_warp_reduce_sum_width(acc[t], LANE_W);
        if (group_lane == 0u && r < n_rows && t < tc) {
            out[static_cast<size_t>(t_base + t) * n_rows + r] = v;
        }
    }
}

// `LOOPY_QWEN4_NTOK_UNROLL=0` selects the non-unrolled verify kernels (A/B control).
static bool qwen4_ntok_unroll_enabled() {
    static const bool on = [] {
        const char* v = getenv("LOOPY_QWEN4_NTOK_UNROLL");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

template <uint32_t TC, bool UNR>
static void qwen4_launch_q8_0_ntok_exact_tc_u(
    cudaStream_t stream, const uint4* w_qs, const __half* w_scales,
    uint32_t n_rows, uint32_t n_cols, const float* x, uint32_t n_tok, float* out
) {
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t t_tiles = (n_tok + TC - 1u) / TC;
    const int px = (qwen4_px_flags() & 1) ? 1 : 0;
    if (n_rows <= 512u && n_blocks >= 32u) {
        dim3 grid(n_rows, t_tiles);
        loopy_launch_pdl_if(qwen4_ntok_pdl_enabled(n_tok), qwen4_gemm_q8_0_ntok_exact_small_m_kernel<TC, UNR>, grid, 256, 0, stream,
            w_qs, w_scales, n_rows, n_cols, x, n_tok, out, px);
        return;
    }
    const bool use_h = n_cols <= QWEN4_SMEM_MAX_HALFS;
    const int stage = px
        ? ((TC * n_cols <= QWEN4_NTOK_EXACT_SMEM_HALFS / 2u) ? 1 : 0)
        : ((use_h && TC * n_cols <= QWEN4_NTOK_EXACT_SMEM_HALFS) ? 1 : 0);
    const size_t smem = stage ? static_cast<size_t>(TC) * n_cols * (px ? sizeof(float) : sizeof(__half)) : 0u;
    if (n_blocks < 4u) {
        const uint32_t threads = 128u, rpc = threads / 4u;
        dim3 grid((n_rows + rpc - 1u) / rpc, t_tiles);
        loopy_launch_pdl_if(qwen4_ntok_pdl_enabled(n_tok), qwen4_gemm_q8_0_ntok_exact_kernel<4u, TC, UNR>, grid, threads, smem, stream,
            w_qs, w_scales, n_rows, n_cols, x, n_tok, stage, out, px);
    } else if (n_blocks < 8u) {
        const uint32_t threads = 128u, rpc = threads / 16u;
        dim3 grid((n_rows + rpc - 1u) / rpc, t_tiles);
        loopy_launch_pdl_if(qwen4_ntok_pdl_enabled(n_tok), qwen4_gemm_q8_0_ntok_exact_kernel<16u, TC, UNR>, grid, threads, smem, stream,
            w_qs, w_scales, n_rows, n_cols, x, n_tok, stage, out, px);
    } else {
        const uint32_t threads = (n_rows <= 4096u) ? 128u : 256u;
        const uint32_t rpc = threads / 32u;
        dim3 grid((n_rows + rpc - 1u) / rpc, t_tiles);
        loopy_launch_pdl_if(qwen4_ntok_pdl_enabled(n_tok), qwen4_gemm_q8_0_ntok_exact_kernel<32u, TC, UNR>, grid, threads, smem, stream,
            w_qs, w_scales, n_rows, n_cols, x, n_tok, stage, out, px);
    }
}

template <uint32_t TC>
static void qwen4_launch_q8_0_ntok_exact_tc(
    cudaStream_t stream, const uint4* w_qs, const __half* w_scales,
    uint32_t n_rows, uint32_t n_cols, const float* x, uint32_t n_tok, float* out
) {
    if (TC <= 4u && qwen4_ntok_unroll_enabled()) {
        qwen4_launch_q8_0_ntok_exact_tc_u<TC, true>(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    } else {
        qwen4_launch_q8_0_ntok_exact_tc_u<TC, false>(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    }
}

// Row-blocked bit-exact Q8_0 GEMM for n_tok = 2..16 (LOOPY_QWEN4_EXACT_ROWS, default on).
// Same per-output arithmetic as qwen4_gemv_q8_0_1tok_kernel<32> (smem path): lane l of the
// row's warp accumulates blocks b = l/4 (mod 8) of sub-chunk l%4 in ascending order with
// qwen4_dot_h2x4_u4 on f16(x), then the 32 lanes are summed by the xor butterfly. A warp now
// owns R rows, so each x chunk is loaded and rounded to f16 once for R rows and every
// weight byte is read once for all T tokens; the transposed reduction keeps the butterfly
// order per output.
template <uint32_t R, uint32_t T>
__global__ void __launch_bounds__(128) qwen4_gemm_q8_0_ntok_exact_rows_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    constexpr uint32_t N = R * T;
    LOOPY_PDL_ENTRY();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_g = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint32_t r0 = warp_g * R;
    if (r0 >= n_rows) return;
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t c4 = n_cols >> 2;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc[N];
#pragma unroll
    for (uint32_t i = 0; i < N; ++i) acc[i] = 0.0f;

#pragma unroll 2
    for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
        const uint32_t idx8 = b * 4u + sub;
        Half2U32 w[R][4];
#pragma unroll
        for (uint32_t rr = 0; rr < R; ++rr) {
            const uint32_t r = r0 + rr;
            uint2 q = make_uint2(0u, 0u);
            __half d_h = __float2half(0.0f);
            if (r < n_rows) {
                const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                q = __ldg(&wq[row_blk * 4u + idx8]);
                d_h = __ldg(&w_scales[row_blk + b]);
            }
            const __half2 d2 = __half2half2(d_h);
            const uint2 a = qwen4_s8x4_to_h2u2_scaled(q.x, d2);
            const uint2 c = qwen4_s8x4_to_h2u2_scaled(q.y, d2);
            w[rr][0].u32 = a.x;
            w[rr][1].u32 = a.y;
            w[rr][2].u32 = c.x;
            w[rr][3].u32 = c.y;
        }
#pragma unroll
        for (uint32_t t = 0; t < T; ++t) {
            if (t < n_tok) {
                const float4 xf0 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u]);
                const float4 xf1 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u + 1u]);
                Half2U32 h0, h1, h2, h3;
                h0.h2 = __floats2half2_rn(xf0.x, xf0.y);
                h1.h2 = __floats2half2_rn(xf0.z, xf0.w);
                h2.h2 = __floats2half2_rn(xf1.x, xf1.y);
                h3.h2 = __floats2half2_rn(xf1.z, xf1.w);
                const uint4 xv = make_uint4(h0.u32, h1.u32, h2.u32, h3.u32);
#pragma unroll
                for (uint32_t rr = 0; rr < R; ++rr) {
                    acc[rr * T + t] += qwen4_dot_h2x4_u4(w[rr][0].h2, w[rr][1].h2, w[rr][2].h2, w[rr][3].h2, xv);
                }
            }
        }
    }

    qwen4_warp_xpose_reduce<N>(acc, lane);
    if (qwen4_xpose_writer<N>(lane)) {
        const uint32_t off = qwen4_xpose_offset<N>(lane);
#pragma unroll
        for (uint32_t i = 0; i < qwen4_xpose_count<N>(); ++i) {
            const uint32_t o = off + i;
            const uint32_t rr = o / T;
            const uint32_t t = o % T;
            const uint32_t r = r0 + rr;
            if (r < n_rows && t < n_tok) out[static_cast<size_t>(t) * n_rows + r] = acc[i];
        }
    }
}

// Same arithmetic as qwen4_gemm_q8_0_ntok_exact_rows_kernel, but the CTA stages f16(x) for a
// K chunk of all tokens in SMEM once and every warp reads it from there. The chunk is a
// multiple of 8 blocks, so each lane still visits its blocks b = l/4 (mod 8) in ascending order.
// Without staging every warp pulled the whole f32 x through L1/L2 (x is T times wider than a
// weight row), which made x traffic many times the weight traffic.
template <uint32_t R, uint32_t T>
__global__ void __launch_bounds__(256) qwen4_gemm_q8_0_ntok_exact_rows_smem_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    constexpr uint32_t N = R * T;
    constexpr uint32_t KC = 16384u / T;   // chunk columns: T * KC halves = 32 KB
    constexpr uint32_t KC8 = KC / 8u;     // uint4 (8 halves) per token row of the chunk
    __shared__ uint4 s_x[T * KC8];
    LOOPY_PDL_ENTRY();
    {
        // blockIdx.y picks a group of T tokens (grid.y = 1 unless the launcher splits tokens).
        const uint32_t t0 = blockIdx.y * T;
        x += static_cast<size_t>(t0) * n_cols;
        out += static_cast<size_t>(t0) * n_rows;
        n_tok -= t0;
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warps = blockDim.x >> 5;
    const uint32_t r0 = (blockIdx.x * warps + (threadIdx.x >> 5)) * R;
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t c4 = n_cols >> 2;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint32_t tc = n_tok < T ? n_tok : T;

    float acc[N];
#pragma unroll
    for (uint32_t i = 0; i < N; ++i) acc[i] = 0.0f;

    for (uint32_t k0 = 0; k0 < n_cols; k0 += KC) {
        const uint32_t kc = (n_cols - k0) < KC ? (n_cols - k0) : KC;
        const uint32_t kc8 = kc >> 3;
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < tc * kc8; i += blockDim.x) {
            const uint32_t t = i / kc8;
            const uint32_t c8 = i - t * kc8;
            const size_t g = static_cast<size_t>(t) * c4 + ((k0 >> 2) + c8 * 2u);
            const float4 xf0 = loopy_ld_act(&x4[g]);
            const float4 xf1 = loopy_ld_act(&x4[g + 1u]);
            Half2U32 h0, h1, h2, h3;
            h0.h2 = __floats2half2_rn(xf0.x, xf0.y);
            h1.h2 = __floats2half2_rn(xf0.z, xf0.w);
            h2.h2 = __floats2half2_rn(xf1.x, xf1.y);
            h3.h2 = __floats2half2_rn(xf1.z, xf1.w);
            s_x[t * KC8 + c8] = make_uint4(h0.u32, h1.u32, h2.u32, h3.u32);
        }
        __syncthreads();
        if (r0 < n_rows) {
            const uint32_t nb = kc >> 5;
            const uint32_t b0 = k0 >> 5;
#pragma unroll 2
            for (uint32_t bl = blk_lane; bl < nb; bl += 8u) {
                const uint32_t b = b0 + bl;
                const uint32_t idx8 = b * 4u + sub;
                Half2U32 w[R][4];
#pragma unroll
                for (uint32_t rr = 0; rr < R; ++rr) {
                    const uint32_t r = r0 + rr;
                    uint2 q = make_uint2(0u, 0u);
                    __half d_h = __float2half(0.0f);
                    if (r < n_rows) {
                        const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                        q = __ldg(&wq[row_blk * 4u + idx8]);
                        d_h = __ldg(&w_scales[row_blk + b]);
                    }
                    const __half2 d2 = __half2half2(d_h);
                    const uint2 a = qwen4_s8x4_to_h2u2_scaled(q.x, d2);
                    const uint2 c = qwen4_s8x4_to_h2u2_scaled(q.y, d2);
                    w[rr][0].u32 = a.x;
                    w[rr][1].u32 = a.y;
                    w[rr][2].u32 = c.x;
                    w[rr][3].u32 = c.y;
                }
                const uint32_t sx = bl * 4u + sub;
#pragma unroll
                for (uint32_t t = 0; t < T; ++t) {
                    if (t < n_tok) {
                        const uint4 xv = s_x[t * KC8 + sx];
#pragma unroll
                        for (uint32_t rr = 0; rr < R; ++rr) {
                            acc[rr * T + t] += qwen4_dot_h2x4_u4(w[rr][0].h2, w[rr][1].h2, w[rr][2].h2, w[rr][3].h2, xv);
                        }
                    }
                }
            }
        }
    }
    if (r0 >= n_rows) return;

    qwen4_warp_xpose_reduce<N>(acc, lane);
    if (qwen4_xpose_writer<N>(lane)) {
        const uint32_t off = qwen4_xpose_offset<N>(lane);
#pragma unroll
        for (uint32_t i = 0; i < qwen4_xpose_count<N>(); ++i) {
            const uint32_t o = off + i;
            const uint32_t rr = o / T;
            const uint32_t t = o % T;
            const uint32_t r = r0 + rr;
            if (r < n_rows && t < n_tok) out[static_cast<size_t>(t) * n_rows + r] = acc[i];
        }
    }
}

// Row-blocked bit-exact twin of qwen4_gemv_q8_0_1tok_small_m_kernel (n_rows <= 512, K >= 1024):
// 256 threads per CTA, thread tid accumulates blocks b = tid/4 (mod 64) of sub-chunk tid%4,
// then block_reduce_sum order (warp butterfly, then warp 0 butterfly over the 8 warp sums with
// zero padding). The CTA owns R rows, so every x chunk is read and rounded once for R rows.
// blockIdx.y picks a group of T tokens, so a wide batch can be split over more CTAs: each CTA
// then streams only T rows of x, which is what limits this kernel (x is K floats per token).
template <uint32_t R, uint32_t T>
__global__ void __launch_bounds__(256) qwen4_gemm_q8_0_ntok_exact_small_m_rows_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    constexpr uint32_t N = R * T;
    __shared__ float s_red[8][N];
    LOOPY_PDL_ENTRY();
    const uint32_t r0 = blockIdx.x * R;
    if (r0 >= n_rows) return;
    {
        const uint32_t t0 = blockIdx.y * T;
        x += static_cast<size_t>(t0) * n_cols;
        out += static_cast<size_t>(t0) * n_rows;
        n_tok -= t0;
    }
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t blk_tid = threadIdx.x >> 2;
    const uint32_t sub = threadIdx.x & 3u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t c4 = n_cols >> 2;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc[N];
#pragma unroll
    for (uint32_t i = 0; i < N; ++i) acc[i] = 0.0f;

    for (uint32_t b = blk_tid; b < n_blocks; b += 64u) {
        const uint32_t idx8 = b * 4u + sub;
        Half2U32 w[R][4];
#pragma unroll
        for (uint32_t rr = 0; rr < R; ++rr) {
            const uint32_t r = r0 + rr;
            uint2 q = make_uint2(0u, 0u);
            __half d_h = __float2half(0.0f);
            if (r < n_rows) {
                const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                q = __ldg(&wq[row_blk * 4u + idx8]);
                d_h = __ldg(&w_scales[row_blk + b]);
            }
            const __half2 d2 = __half2half2(d_h);
            const uint2 a = qwen4_s8x4_to_h2u2_scaled(q.x, d2);
            const uint2 c = qwen4_s8x4_to_h2u2_scaled(q.y, d2);
            w[rr][0].u32 = a.x;
            w[rr][1].u32 = a.y;
            w[rr][2].u32 = c.x;
            w[rr][3].u32 = c.y;
        }
#pragma unroll
        for (uint32_t t = 0; t < T; ++t) {
            if (t < n_tok) {
                const float4 xf0 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u]);
                const float4 xf1 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u + 1u]);
                Half2U32 h0, h1, h2, h3;
                h0.h2 = __floats2half2_rn(xf0.x, xf0.y);
                h1.h2 = __floats2half2_rn(xf0.z, xf0.w);
                h2.h2 = __floats2half2_rn(xf1.x, xf1.y);
                h3.h2 = __floats2half2_rn(xf1.z, xf1.w);
                const uint4 xv = make_uint4(h0.u32, h1.u32, h2.u32, h3.u32);
#pragma unroll
                for (uint32_t rr = 0; rr < R; ++rr) {
                    acc[rr * T + t] += qwen4_dot_h2x4_u4(w[rr][0].h2, w[rr][1].h2, w[rr][2].h2, w[rr][3].h2, xv);
                }
            }
        }
    }

    qwen4_warp_xpose_reduce<N>(acc, lane);
    if (qwen4_xpose_writer<N>(lane)) {
        const uint32_t off = qwen4_xpose_offset<N>(lane);
#pragma unroll
        for (uint32_t i = 0; i < qwen4_xpose_count<N>(); ++i) s_red[warp][off + i] = acc[i];
    }
    __syncthreads();
    if (warp == 0u) {
        const uint32_t n_warps = blockDim.x >> 5;
        float v[N];
#pragma unroll
        for (uint32_t i = 0; i < N; ++i) v[i] = (lane < n_warps) ? s_red[lane][i] : 0.0f;
        qwen4_warp_xpose_reduce<N>(v, lane);
        if (qwen4_xpose_writer<N>(lane)) {
            const uint32_t off = qwen4_xpose_offset<N>(lane);
#pragma unroll
            for (uint32_t i = 0; i < qwen4_xpose_count<N>(); ++i) {
                const uint32_t o = off + i;
                const uint32_t rr = o / T;
                const uint32_t t = o % T;
                const uint32_t r = r0 + rr;
                if (r < n_rows && t < n_tok) out[static_cast<size_t>(t) * n_rows + r] = v[i];
            }
        }
    }
}

// PX twins of the three row-blocked kernels above (LOOPY_QWEN4_PX bit 1). Same lane-to-block
// map, same token tiles and the same transposed reductions, but each per-lane term is
// fmaf(d, qwen4_px_dot8_w(w, x), acc) on f32 x, exactly as in the 1-token PX GEMVs. The R rows'
// weights are converted to exact floats once per block and reused for all T tokens.
template <uint32_t R, uint32_t T>
__global__ void __launch_bounds__(128) qwen4_gemm_q8_0_ntok_exact_rows_px_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    constexpr uint32_t N = R * T;
    LOOPY_PDL_ENTRY();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_g = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint32_t r0 = warp_g * R;
    if (r0 >= n_rows) return;
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t c4 = n_cols >> 2;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc[N];
#pragma unroll
    for (uint32_t i = 0; i < N; ++i) acc[i] = 0.0f;

#pragma unroll 2
    for (uint32_t b = blk_lane; b < n_blocks; b += 8u) {
        const uint32_t idx8 = b * 4u + sub;
        float w[R][8];
        float dsc[R];
#pragma unroll
        for (uint32_t rr = 0; rr < R; ++rr) {
            const uint32_t r = r0 + rr;
            uint2 q = make_uint2(0u, 0u);
            __half d_h = __float2half(0.0f);
            if (r < n_rows) {
                const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                q = __ldg(&wq[row_blk * 4u + idx8]);
                d_h = __ldg(&w_scales[row_blk + b]);
            }
            qwen4_px_w8(q, w[rr]);
            dsc[rr] = __half2float(d_h);
        }
#pragma unroll
        for (uint32_t t = 0; t < T; ++t) {
            if (t < n_tok) {
                const float4 xf0 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u]);
                const float4 xf1 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u + 1u]);
#pragma unroll
                for (uint32_t rr = 0; rr < R; ++rr) {
                    acc[rr * T + t] = fmaf(dsc[rr], qwen4_px_dot8_w(w[rr], xf0, xf1), acc[rr * T + t]);
                }
            }
        }
    }

    qwen4_warp_xpose_reduce<N>(acc, lane);
    if (qwen4_xpose_writer<N>(lane)) {
        const uint32_t off = qwen4_xpose_offset<N>(lane);
#pragma unroll
        for (uint32_t i = 0; i < qwen4_xpose_count<N>(); ++i) {
            const uint32_t o = off + i;
            const uint32_t rr = o / T;
            const uint32_t t = o % T;
            const uint32_t r = r0 + rr;
            if (r < n_rows && t < n_tok) out[static_cast<size_t>(t) * n_rows + r] = acc[i];
        }
    }
}

// PX twin of qwen4_gemm_q8_0_ntok_exact_rows_smem_kernel. The CTA stages f32 x for a K chunk of
// all tokens in SMEM (up to KC_MAX = 12288 / T columns = 48 KB), each 8-float group split
// in halves so the lanes of a warp read consecutive float4s.
template <uint32_t R, uint32_t T, uint32_t KC_MAX = 12288u / T, uint32_t NPF = 0u, uint32_t T_SMEM = T>
__global__ void __launch_bounds__(256) qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    constexpr uint32_t N = R * T;
    constexpr uint32_t KC = KC_MAX;
    constexpr uint32_t KC8 = KC / 8u;
    static_assert(KC % 256u == 0u, "chunk must be a multiple of 8 Q8_0 blocks");
    __shared__ float4 s_x[T_SMEM * KC8 * 2u];

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warps = blockDim.x >> 5;
    const uint32_t base_r0 = (blockIdx.x * warps + (threadIdx.x >> 5)) * R;
    const uint32_t r_stride = gridDim.x * warps * R;
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);

    constexpr uint32_t NP = (NPF > 0u) ? NPF : 1u;
    uint2 pq[R][NP];
    __half pd[R][NP];
    if constexpr (NPF > 0u) {
        if (base_r0 < n_rows) {
            const uint32_t nb0 = ((n_cols < KC) ? n_cols : KC) >> 5;
#pragma unroll
            for (uint32_t i = 0; i < NPF; ++i) {
                const uint32_t bl = blk_lane + i * 8u;
                if (bl < nb0) {
                    const uint32_t idx8 = bl * 4u + sub;
#pragma unroll
                    for (uint32_t rr = 0; rr < R; ++rr) {
                        const uint32_t r = base_r0 + rr;
                        if (r < n_rows) {
                            const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                            pq[rr][i] = __ldg(&wq[row_blk * 4u + idx8]);
                            pd[rr][i] = __ldg(&w_scales[row_blk + bl]);
                        }
                    }
                }
            }
        }
    }
    LOOPY_PDL_ENTRY();
    {
        const uint32_t t0 = blockIdx.y * T;
        x += static_cast<size_t>(t0) * n_cols;
        out += static_cast<size_t>(t0) * n_rows;
        n_tok -= t0;
    }
    const uint32_t c4 = n_cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint32_t tc = n_tok < T_SMEM ? n_tok : T_SMEM;

    if (n_cols <= KC) {
        const uint32_t kc8 = n_cols >> 3;
        for (uint32_t i = threadIdx.x; i < tc * kc8 * 2u; i += blockDim.x) {
            const uint32_t t = i / (kc8 * 2u);
            const uint32_t j = i - t * (kc8 * 2u);
            s_x[t * (KC8 * 2u) + (j & 1u) * KC8 + (j >> 1)] =
                loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + j]);
        }
        __syncthreads();

        for (uint32_t r0 = base_r0; r0 < n_rows; r0 += r_stride) {
            float acc[N];
#pragma unroll
            for (uint32_t i = 0; i < N; ++i) acc[i] = 0.0f;
            uint32_t bl0 = blk_lane;
            if constexpr (NPF > 0u) {
                if (r0 == base_r0) {
#pragma unroll
                    for (uint32_t i = 0; i < NPF; ++i) {
                        const uint32_t bl = blk_lane + i * 8u;
                        if (bl < n_blocks) {
                            float w[R][8];
                            float dsc[R];
#pragma unroll
                            for (uint32_t rr = 0; rr < R; ++rr) {
                                const uint32_t r = r0 + rr;
                                if (r < n_rows) {
                                    qwen4_px_w8(pq[rr][i], w[rr]);
                                    dsc[rr] = __half2float(pd[rr][i]);
                                } else {
#pragma unroll
                                    for (uint32_t k = 0; k < 8u; ++k) w[rr][k] = 0.0f;
                                    dsc[rr] = 0.0f;
                                }
                            }
                            const uint32_t sx = bl * 4u + sub;
#pragma unroll
                            for (uint32_t t = 0; t < T_SMEM; ++t) {
                                if (t < n_tok) {
                                    const float4 xf0 = s_x[t * (KC8 * 2u) + sx];
                                    const float4 xf1 = s_x[t * (KC8 * 2u) + KC8 + sx];
#pragma unroll
                                    for (uint32_t rr = 0; rr < R; ++rr) {
                                        acc[rr * T + t] = fmaf(dsc[rr], qwen4_px_dot8_w(w[rr], xf0, xf1), acc[rr * T + t]);
                                    }
                                }
                            }
                        }
                    }
                    bl0 = blk_lane + NPF * 8u;
                }
            }
#pragma unroll 2
            for (uint32_t bl = bl0; bl < n_blocks; bl += 8u) {
                const uint32_t idx8 = bl * 4u + sub;
                float w[R][8];
                float dsc[R];
#pragma unroll
                for (uint32_t rr = 0; rr < R; ++rr) {
                    const uint32_t r = r0 + rr;
                    uint2 q = make_uint2(0u, 0u);
                    __half d_h = __float2half(0.0f);
                    if (r < n_rows) {
                        const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                        q = __ldg(&wq[row_blk * 4u + idx8]);
                        d_h = __ldg(&w_scales[row_blk + bl]);
                    }
                    qwen4_px_w8(q, w[rr]);
                    dsc[rr] = __half2float(d_h);
                }
                const uint32_t sx = bl * 4u + sub;
#pragma unroll
                for (uint32_t t = 0; t < T_SMEM; ++t) {
                    if (t < n_tok) {
                        const float4 xf0 = s_x[t * (KC8 * 2u) + sx];
                        const float4 xf1 = s_x[t * (KC8 * 2u) + KC8 + sx];
#pragma unroll
                        for (uint32_t rr = 0; rr < R; ++rr) {
                            acc[rr * T + t] = fmaf(dsc[rr], qwen4_px_dot8_w(w[rr], xf0, xf1), acc[rr * T + t]);
                        }
                    }
                }
            }
            qwen4_warp_xpose_reduce<N>(acc, lane);
            if (qwen4_xpose_writer<N>(lane)) {
                const uint32_t off = qwen4_xpose_offset<N>(lane);
#pragma unroll
                for (uint32_t i = 0; i < qwen4_xpose_count<N>(); ++i) {
                    const uint32_t o = off + i;
                    const uint32_t rr = o / T;
                    const uint32_t t = o % T;
                    const uint32_t r = r0 + rr;
                    if (r < n_rows && t < n_tok) out[static_cast<size_t>(t) * n_rows + r] = acc[i];
                }
            }
        }
        return;
    }

    const uint32_t cta_base = blockIdx.x * warps * R;
    const uint32_t warp = threadIdx.x >> 5;
    for (uint32_t pass_base = cta_base; pass_base < n_rows; pass_base += r_stride) {
        const uint32_t r0 = pass_base + warp * R;
        float acc[N];
#pragma unroll
        for (uint32_t i = 0; i < N; ++i) acc[i] = 0.0f;

        for (uint32_t k0 = 0; k0 < n_cols; k0 += KC) {
            const uint32_t kc = (n_cols - k0) < KC ? (n_cols - k0) : KC;
            const uint32_t kc8 = kc >> 3;
            __syncthreads();
            for (uint32_t i = threadIdx.x; i < tc * kc8 * 2u; i += blockDim.x) {
                const uint32_t t = i / (kc8 * 2u);
                const uint32_t j = i - t * (kc8 * 2u);
                s_x[t * (KC8 * 2u) + (j & 1u) * KC8 + (j >> 1)] =
                    loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + (k0 >> 2) + j]);
            }
            __syncthreads();
            if (r0 < n_rows) {
                const uint32_t nb = kc >> 5;
                const uint32_t b0 = k0 >> 5;
                uint32_t bl0 = blk_lane;
                if constexpr (NPF > 0u) {
                    if (pass_base == cta_base && k0 == 0u) {
#pragma unroll
                        for (uint32_t i = 0; i < NPF; ++i) {
                            const uint32_t bl = blk_lane + i * 8u;
                            if (bl < nb) {
                                float w[R][8];
                                float dsc[R];
#pragma unroll
                                for (uint32_t rr = 0; rr < R; ++rr) {
                                    const uint32_t r = r0 + rr;
                                    if (r < n_rows) {
                                        qwen4_px_w8(pq[rr][i], w[rr]);
                                        dsc[rr] = __half2float(pd[rr][i]);
                                    } else {
#pragma unroll
                                        for (uint32_t k = 0; k < 8u; ++k) w[rr][k] = 0.0f;
                                        dsc[rr] = 0.0f;
                                    }
                                }
                                const uint32_t sx = bl * 4u + sub;
#pragma unroll
                                for (uint32_t t = 0; t < T_SMEM; ++t) {
                                    if (t < n_tok) {
                                        const float4 xf0 = s_x[t * (KC8 * 2u) + sx];
                                        const float4 xf1 = s_x[t * (KC8 * 2u) + KC8 + sx];
#pragma unroll
                                        for (uint32_t rr = 0; rr < R; ++rr) {
                                            acc[rr * T + t] = fmaf(dsc[rr], qwen4_px_dot8_w(w[rr], xf0, xf1), acc[rr * T + t]);
                                        }
                                    }
                                }
                            }
                        }
                        bl0 = blk_lane + NPF * 8u;
                    }
                }
#pragma unroll 2
                for (uint32_t bl = bl0; bl < nb; bl += 8u) {
                    const uint32_t b = b0 + bl;
                    const uint32_t idx8 = b * 4u + sub;
                    float w[R][8];
                    float dsc[R];
#pragma unroll
                    for (uint32_t rr = 0; rr < R; ++rr) {
                        const uint32_t r = r0 + rr;
                        uint2 q = make_uint2(0u, 0u);
                        __half d_h = __float2half(0.0f);
                        if (r < n_rows) {
                            const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                            q = __ldg(&wq[row_blk * 4u + idx8]);
                            d_h = __ldg(&w_scales[row_blk + b]);
                        }
                        qwen4_px_w8(q, w[rr]);
                        dsc[rr] = __half2float(d_h);
                    }
                    const uint32_t sx = bl * 4u + sub;
#pragma unroll
                    for (uint32_t t = 0; t < T_SMEM; ++t) {
                        if (t < n_tok) {
                            const float4 xf0 = s_x[t * (KC8 * 2u) + sx];
                            const float4 xf1 = s_x[t * (KC8 * 2u) + KC8 + sx];
#pragma unroll
                            for (uint32_t rr = 0; rr < R; ++rr) {
                                acc[rr * T + t] = fmaf(dsc[rr], qwen4_px_dot8_w(w[rr], xf0, xf1), acc[rr * T + t]);
                            }
                        }
                    }
                }
            }
        }
        if (r0 < n_rows) {
            qwen4_warp_xpose_reduce<N>(acc, lane);
            if (qwen4_xpose_writer<N>(lane)) {
                const uint32_t off = qwen4_xpose_offset<N>(lane);
#pragma unroll
                for (uint32_t i = 0; i < qwen4_xpose_count<N>(); ++i) {
                    const uint32_t o = off + i;
                    const uint32_t rr = o / T;
                    const uint32_t t = o % T;
                    const uint32_t r = r0 + rr;
                    if (r < n_rows && t < n_tok) out[static_cast<size_t>(t) * n_rows + r] = acc[i];
                }
            }
        }
    }
}

// Register-reuse V2 of exact_rows_smem_px_kernel:
// Loads xf0/xf1 once per block and unpacks only ONE row (float w[8]) at a time to eliminate R=4 spills.
template <uint32_t R, uint32_t T, uint32_t KC_MAX, uint32_t NPF, uint32_t T_SMEM, uint32_t MAX_THR>
__global__ void __launch_bounds__(MAX_THR) qwen4_gemm_q8_0_ntok_exact_rows_smem_v2_px_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    constexpr uint32_t N = R * T;
    constexpr uint32_t KC = KC_MAX;
    constexpr uint32_t KC8 = KC / 8u;
    static_assert(KC % 256u == 0u, "chunk must be a multiple of 8 Q8_0 blocks");
    __shared__ float4 s_x[T_SMEM * KC8 * 2u];

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warps = blockDim.x >> 5;
    const uint32_t base_r0 = (blockIdx.x * warps + (threadIdx.x >> 5)) * R;
    const uint32_t r_stride = gridDim.x * warps * R;
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);

    constexpr uint32_t NP = (NPF > 0u) ? NPF : 1u;
    constexpr uint32_t R_PF = (NPF > 0u) ? R : 1u;
    uint2 pq[R_PF][NP];
    __half pd[R_PF][NP];
    if constexpr (NPF > 0u) {
        if (base_r0 < n_rows) {
            const uint32_t nb0 = ((n_cols < KC) ? n_cols : KC) >> 5;
#pragma unroll
            for (uint32_t i = 0; i < NPF; ++i) {
                const uint32_t bl = blk_lane + i * 8u;
                if (bl < nb0) {
                    const uint32_t idx8 = bl * 4u + sub;
#pragma unroll
                    for (uint32_t rr = 0; rr < R; ++rr) {
                        const uint32_t r = base_r0 + rr;
                        if (r < n_rows) {
                            const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                            pq[rr][i] = __ldg(&wq[row_blk * 4u + idx8]);
                            pd[rr][i] = __ldg(&w_scales[row_blk + bl]);
                        }
                    }
                }
            }
        }
    }
    LOOPY_PDL_ENTRY();
    {
        const uint32_t t0 = blockIdx.y * T;
        x += static_cast<size_t>(t0) * n_cols;
        out += static_cast<size_t>(t0) * n_rows;
        n_tok -= t0;
    }
    const uint32_t c4 = n_cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint32_t tc = n_tok < T_SMEM ? n_tok : T_SMEM;

    if (n_cols <= KC) {
        const uint32_t kc8 = n_cols >> 3;
        for (uint32_t i = threadIdx.x; i < tc * kc8 * 2u; i += blockDim.x) {
            const uint32_t t = i / (kc8 * 2u);
            const uint32_t j = i - t * (kc8 * 2u);
            s_x[t * (KC8 * 2u) + (j & 1u) * KC8 + (j >> 1)] =
                loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + j]);
        }
        __syncthreads();

        for (uint32_t r0 = base_r0; r0 < n_rows; r0 += r_stride) {
            float acc[N];
#pragma unroll
            for (uint32_t i = 0; i < N; ++i) acc[i] = 0.0f;
            uint32_t bl0 = blk_lane;
            if constexpr (NPF > 0u) {
                if (r0 == base_r0) {
#pragma unroll
                    for (uint32_t i = 0; i < NPF; ++i) {
                        const uint32_t bl = blk_lane + i * 8u;
                        if (bl < n_blocks) {
                            const uint32_t sx = bl * 4u + sub;
                            float4 xf0[T_SMEM], xf1[T_SMEM];
#pragma unroll
                            for (uint32_t t = 0u; t < T_SMEM; ++t) {
                                if (t < n_tok) {
                                    xf0[t] = s_x[t * (KC8 * 2u) + sx];
                                    xf1[t] = s_x[t * (KC8 * 2u) + KC8 + sx];
                                }
                            }
#pragma unroll
                            for (uint32_t rr = 0u; rr < R; ++rr) {
                                const uint32_t r = r0 + rr;
                                if (r < n_rows) {
                                    float w[8];
                                    qwen4_px_w8(pq[rr][i], w);
                                    const float dsc = __half2float(pd[rr][i]);
#pragma unroll
                                    for (uint32_t t = 0u; t < T_SMEM; ++t) {
                                        if (t < n_tok) {
                                            acc[rr * T + t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0[t], xf1[t]), acc[rr * T + t]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    bl0 = blk_lane + NPF * 8u;
                }
            }
#pragma unroll 2
            for (uint32_t bl = bl0; bl < n_blocks; bl += 8u) {
                const uint32_t idx8 = bl * 4u + sub;
                float4 xf0[T_SMEM], xf1[T_SMEM];
#pragma unroll
                for (uint32_t t = 0u; t < T_SMEM; ++t) {
                    if (t < n_tok) {
                        xf0[t] = s_x[t * (KC8 * 2u) + idx8];
                        xf1[t] = s_x[t * (KC8 * 2u) + KC8 + idx8];
                    }
                }
#pragma unroll
                for (uint32_t rr = 0u; rr < R; ++rr) {
                    const uint32_t r = r0 + rr;
                    if (r < n_rows) {
                        const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                        float w[8];
                        qwen4_px_w8(__ldg(&wq[row_blk * 4u + idx8]), w);
                        const float dsc = __half2float(__ldg(&w_scales[row_blk + bl]));
#pragma unroll
                        for (uint32_t t = 0u; t < T_SMEM; ++t) {
                            if (t < n_tok) {
                                acc[rr * T + t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0[t], xf1[t]), acc[rr * T + t]);
                            }
                        }
                    }
                }
            }
            qwen4_warp_xpose_reduce<N>(acc, lane);
            if (qwen4_xpose_writer<N>(lane)) {
                const uint32_t off = qwen4_xpose_offset<N>(lane);
#pragma unroll
                for (uint32_t i = 0; i < qwen4_xpose_count<N>(); ++i) {
                    const uint32_t o = off + i;
                    const uint32_t rr = o / T;
                    const uint32_t t = o % T;
                    const uint32_t r = r0 + rr;
                    if (r < n_rows && t < n_tok) out[static_cast<size_t>(t) * n_rows + r] = acc[i];
                }
            }
        }
        return;
    }

    const uint32_t cta_base = blockIdx.x * warps * R;
    const uint32_t warp = threadIdx.x >> 5;
    for (uint32_t pass_base = cta_base; pass_base < n_rows; pass_base += r_stride) {
        const uint32_t r0 = pass_base + warp * R;
        float acc[N];
#pragma unroll
        for (uint32_t i = 0; i < N; ++i) acc[i] = 0.0f;

        for (uint32_t k0 = 0; k0 < n_cols; k0 += KC) {
            const uint32_t kc = (n_cols - k0) < KC ? (n_cols - k0) : KC;
            const uint32_t kc8 = kc >> 3;
            __syncthreads();
            for (uint32_t i = threadIdx.x; i < tc * kc8 * 2u; i += blockDim.x) {
                const uint32_t t = i / (kc8 * 2u);
                const uint32_t j = i - t * (kc8 * 2u);
                s_x[t * (KC8 * 2u) + (j & 1u) * KC8 + (j >> 1)] =
                    loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + (k0 >> 2) + j]);
            }
            __syncthreads();
            if (r0 < n_rows) {
                const uint32_t nb = kc >> 5;
                const uint32_t b0 = k0 >> 5;
                uint32_t bl0 = blk_lane;
                if constexpr (NPF > 0u) {
                    if (pass_base == cta_base && k0 == 0u) {
#pragma unroll
                        for (uint32_t i = 0; i < NPF; ++i) {
                            const uint32_t bl = blk_lane + i * 8u;
                            if (bl < nb) {
                                const uint32_t sx = bl * 4u + sub;
                                float4 xf0[T_SMEM], xf1[T_SMEM];
#pragma unroll
                                for (uint32_t t = 0u; t < T_SMEM; ++t) {
                                    if (t < n_tok) {
                                        xf0[t] = s_x[t * (KC8 * 2u) + sx];
                                        xf1[t] = s_x[t * (KC8 * 2u) + KC8 + sx];
                                    }
                                }
#pragma unroll
                                for (uint32_t rr = 0u; rr < R; ++rr) {
                                    const uint32_t r = r0 + rr;
                                    if (r < n_rows) {
                                        float w[8];
                                        qwen4_px_w8(pq[rr][i], w);
                                        const float dsc = __half2float(pd[rr][i]);
#pragma unroll
                                        for (uint32_t t = 0u; t < T_SMEM; ++t) {
                                            if (t < n_tok) {
                                                acc[rr * T + t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0[t], xf1[t]), acc[rr * T + t]);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        bl0 = blk_lane + NPF * 8u;
                    }
                }
#pragma unroll 1
                for (uint32_t bl = bl0; bl < nb; bl += 8u) {
                    const uint32_t b = b0 + bl;
                    const uint32_t idx8 = b * 4u + sub;
                    const uint32_t sx = bl * 4u + sub;
                    float4 xf0[T_SMEM], xf1[T_SMEM];
#pragma unroll
                    for (uint32_t t = 0u; t < T_SMEM; ++t) {
                        if (t < n_tok) {
                            xf0[t] = s_x[t * (KC8 * 2u) + sx];
                            xf1[t] = s_x[t * (KC8 * 2u) + KC8 + sx];
                        }
                    }
#pragma unroll
                    for (uint32_t rr = 0u; rr < R; ++rr) {
                        const uint32_t r = r0 + rr;
                        if (r < n_rows) {
                            const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                            float w[8];
                            qwen4_px_w8(__ldg(&wq[row_blk * 4u + idx8]), w);
                            const float dsc = __half2float(__ldg(&w_scales[row_blk + b]));
#pragma unroll
                            for (uint32_t t = 0u; t < T_SMEM; ++t) {
                                if (t < n_tok) {
                                    acc[rr * T + t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0[t], xf1[t]), acc[rr * T + t]);
                                }
                            }
                        }
                    }
                }
            }
        }
        if (r0 < n_rows) {
            qwen4_warp_xpose_reduce<N>(acc, lane);
            if (qwen4_xpose_writer<N>(lane)) {
                const uint32_t off = qwen4_xpose_offset<N>(lane);
#pragma unroll
                for (uint32_t i = 0; i < qwen4_xpose_count<N>(); ++i) {
                    const uint32_t o = off + i;
                    const uint32_t rr = o / T;
                    const uint32_t t = o % T;
                    const uint32_t r = r0 + rr;
                    if (r < n_rows && t < n_tok) out[static_cast<size_t>(t) * n_rows + r] = acc[i];
                }
            }
        }
    }
}

// Single-shot / persistent LDG.E.256 exact-rows SMEM PX kernel:
// Steps 32 Q8_0 blocks per iteration using qwen4_ldg256_u2x4 + qwen4_xpose_quad_u2 across
// each 4-lane quad, cutting weight load instructions and scale global reads 4x.
template <uint32_t R, uint32_t T, uint32_t KC_MAX, uint32_t T_SMEM, uint32_t MAX_THR>
__global__ void __launch_bounds__(MAX_THR) qwen4_gemm_q8_0_ntok_exact_rows_ldg256_px_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    constexpr uint32_t N = R * T;
    constexpr uint32_t KC = KC_MAX;
    constexpr uint32_t KC8 = KC / 8u;
    static_assert(KC % 256u == 0u, "chunk must be a multiple of 8 Q8_0 blocks");
    __shared__ float4 s_x[T_SMEM * KC8 * 2u];

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warps = MAX_THR >> 5;
    const uint32_t base_r0 = (blockIdx.x * warps + (threadIdx.x >> 5)) * R;
    const uint32_t r_stride = gridDim.x * warps * R;
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t quad_base = lane & ~3u;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);

    Qwen4U32x8 pq4[R];
    float pd[R];
    {
        const uint32_t nb0 = ((n_cols < KC) ? n_cols : KC) >> 5;
        const uint32_t b_ld0 = blk_lane + sub * 8u;
#pragma unroll
        for (uint32_t rr = 0u; rr < R; ++rr) {
            pq4[rr] = Qwen4U32x8{};
            pd[rr] = 0.0f;
            const uint32_t r = base_r0 + rr;
            if (r < n_rows && b_ld0 < nb0) {
                const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                pq4[rr] = qwen4_ldg256_u2x4(&wq[row_blk * 4u + b_ld0 * 4u]);
                pd[rr] = __half2float(__ldg(&w_scales[row_blk + b_ld0]));
            }
        }
    }
    LOOPY_PDL_ENTRY();
    {
        const uint32_t t0 = blockIdx.y * T;
        x += static_cast<size_t>(t0) * n_cols;
        out += static_cast<size_t>(t0) * n_rows;
        n_tok -= t0;
    }
    const uint32_t c4 = n_cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint32_t tc = n_tok < T_SMEM ? n_tok : T_SMEM;

    if (n_cols <= KC) {
        const uint32_t kc8 = n_cols >> 3;
        for (uint32_t i = threadIdx.x; i < tc * kc8 * 2u; i += MAX_THR) {
            const uint32_t t = i / (kc8 * 2u);
            const uint32_t j = i - t * (kc8 * 2u);
            s_x[t * (KC8 * 2u) + (j & 1u) * KC8 + (j >> 1)] =
                loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + j]);
        }
        __syncthreads();

        for (uint32_t r0 = base_r0; r0 < n_rows; r0 += r_stride) {
            float acc[N];
#pragma unroll
            for (uint32_t i = 0; i < N; ++i) acc[i] = 0.0f;
            const bool use_pf = (r0 == base_r0);

#pragma unroll 1
            for (uint32_t b_base = 0u; b_base < n_blocks; b_base += 32u) {
                if (!(use_pf && b_base == 0u)) {
                    const uint32_t b_ld = b_base + blk_lane + sub * 8u;
#pragma unroll
                    for (uint32_t rr = 0u; rr < R; ++rr) {
                        pq4[rr] = Qwen4U32x8{};
                        pd[rr] = 0.0f;
                        const uint32_t r = r0 + rr;
                        if (r < n_rows && b_ld < n_blocks) {
                            const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                            pq4[rr] = qwen4_ldg256_u2x4(&wq[row_blk * 4u + b_ld * 4u]);
                            pd[rr] = __half2float(__ldg(&w_scales[row_blk + b_ld]));
                        }
                    }
                }
#pragma unroll
                for (uint32_t rr = 0u; rr < R; ++rr) {
                    qwen4_xpose_quad_u2(pq4[rr], sub);
                }
#pragma unroll
                for (uint32_t kk = 0u; kk < 4u; ++kk) {
                    const uint32_t bl = b_base + blk_lane + kk * 8u;
                    if (bl < n_blocks) {
                        const uint32_t sx = bl * 4u + sub;
                        float4 xf0[T_SMEM], xf1[T_SMEM];
#pragma unroll
                        for (uint32_t t = 0u; t < T_SMEM; ++t) {
                            if (t < n_tok) {
                                xf0[t] = s_x[t * (KC8 * 2u) + sx];
                                xf1[t] = s_x[t * (KC8 * 2u) + KC8 + sx];
                            }
                        }
#pragma unroll
                        for (uint32_t rr = 0u; rr < R; ++rr) {
                            const uint32_t r = r0 + rr;
                            const float dsc = __shfl_sync(0xffffffffu, pd[rr], quad_base + kk);
                            if (r < n_rows) {
                                float w[8];
                                qwen4_px_w8(pq4[rr].u[kk], w);
#pragma unroll
                                for (uint32_t t = 0u; t < T_SMEM; ++t) {
                                    if (t < n_tok) {
                                        acc[rr * T + t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0[t], xf1[t]), acc[rr * T + t]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            qwen4_warp_xpose_reduce<N>(acc, lane);
            if (qwen4_xpose_writer<N>(lane)) {
                const uint32_t off = qwen4_xpose_offset<N>(lane);
#pragma unroll
                for (uint32_t i = 0; i < qwen4_xpose_count<N>(); ++i) {
                    const uint32_t o = off + i;
                    const uint32_t rr = o / T;
                    const uint32_t t = o % T;
                    const uint32_t r = r0 + rr;
                    if (r < n_rows && t < n_tok) out[static_cast<size_t>(t) * n_rows + r] = acc[i];
                }
            }
        }
        return;
    }

    const uint32_t cta_base = blockIdx.x * warps * R;
    const uint32_t warp = threadIdx.x >> 5;
    for (uint32_t pass_base = cta_base; pass_base < n_rows; pass_base += r_stride) {
        const uint32_t r0 = pass_base + warp * R;
        float acc[N];
#pragma unroll
        for (uint32_t i = 0; i < N; ++i) acc[i] = 0.0f;

        for (uint32_t k0 = 0u; k0 < n_cols; k0 += KC) {
            const uint32_t kc = (n_cols - k0) < KC ? (n_cols - k0) : KC;
            const uint32_t kc8 = kc >> 3;
            __syncthreads();
            for (uint32_t i = threadIdx.x; i < tc * kc8 * 2u; i += MAX_THR) {
                const uint32_t t = i / (kc8 * 2u);
                const uint32_t j = i - t * (kc8 * 2u);
                s_x[t * (KC8 * 2u) + (j & 1u) * KC8 + (j >> 1)] =
                    loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + (k0 >> 2) + j]);
            }
            __syncthreads();
            if (r0 < n_rows) {
                const uint32_t nb = kc >> 5;
                const uint32_t b0 = k0 >> 5;
                const bool use_pf = (pass_base == cta_base && k0 == 0u);
#pragma unroll 1
                for (uint32_t b_base = 0u; b_base < nb; b_base += 32u) {
                    if (!(use_pf && b_base == 0u)) {
                        const uint32_t bl_ld = b_base + blk_lane + sub * 8u;
                        const uint32_t b_ld = b0 + bl_ld;
#pragma unroll
                        for (uint32_t rr = 0u; rr < R; ++rr) {
                            pq4[rr] = Qwen4U32x8{};
                            pd[rr] = 0.0f;
                            const uint32_t r = r0 + rr;
                            if (r < n_rows && bl_ld < nb) {
                                const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                                pq4[rr] = qwen4_ldg256_u2x4(&wq[row_blk * 4u + b_ld * 4u]);
                                pd[rr] = __half2float(__ldg(&w_scales[row_blk + b_ld]));
                            }
                        }
                    }
#pragma unroll
                    for (uint32_t rr = 0u; rr < R; ++rr) {
                        qwen4_xpose_quad_u2(pq4[rr], sub);
                    }
#pragma unroll
                    for (uint32_t kk = 0u; kk < 4u; ++kk) {
                        const uint32_t bl = b_base + blk_lane + kk * 8u;
                        if (bl < nb) {
                            const uint32_t sx = bl * 4u + sub;
                            float4 xf0[T_SMEM], xf1[T_SMEM];
#pragma unroll
                            for (uint32_t t = 0u; t < T_SMEM; ++t) {
                                if (t < n_tok) {
                                    xf0[t] = s_x[t * (KC8 * 2u) + sx];
                                    xf1[t] = s_x[t * (KC8 * 2u) + KC8 + sx];
                                }
                            }
#pragma unroll
                            for (uint32_t rr = 0u; rr < R; ++rr) {
                                const uint32_t r = r0 + rr;
                                const float dsc = __shfl_sync(0xffffffffu, pd[rr], quad_base + kk);
                                if (r < n_rows) {
                                    float w[8];
                                    qwen4_px_w8(pq4[rr].u[kk], w);
#pragma unroll
                                    for (uint32_t t = 0u; t < T_SMEM; ++t) {
                                        if (t < n_tok) {
                                            acc[rr * T + t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0[t], xf1[t]), acc[rr * T + t]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if (r0 < n_rows) {
            qwen4_warp_xpose_reduce<N>(acc, lane);
            if (qwen4_xpose_writer<N>(lane)) {
                const uint32_t off = qwen4_xpose_offset<N>(lane);
#pragma unroll
                for (uint32_t i = 0; i < qwen4_xpose_count<N>(); ++i) {
                    const uint32_t o = off + i;
                    const uint32_t rr = o / T;
                    const uint32_t t = o % T;
                    const uint32_t r = r0 + rr;
                    if (r < n_rows && t < n_tok) out[static_cast<size_t>(t) * n_rows + r] = acc[i];
                }
            }
        }
    }
}

// Single-shot pre-PDL small-M Q8_0 PX kernel for n_cols == 8192 (n_blocks == 256):
// - USE_LDG256=true (256 thr): 64 quads x 4 blocks = ALL 256 blocks loaded via 1 LDG256 per row before PDL entry.
// - USE_LDG256=false (512 thr): 128 quads x 2 uint2 = ALL 256 blocks loaded before PDL entry.
// Power-of-2 T_ACC (2 for T=2, 4 for T=3) keeps qwen4_warp_xpose_reduce<N> bit-exact to T=1.
template <uint32_t R, uint32_t T_ACC, uint32_t T_SMEM, bool USE_LDG256, uint32_t MAX_THR, uint32_t MIN_BLK>
__global__ void __launch_bounds__(MAX_THR, MIN_BLK) qwen4_gemm_q8_0_ntok_smallm_ldg256_px_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    constexpr uint32_t N = R * T_ACC;
    constexpr uint32_t N_WARPS = MAX_THR >> 5;
    static_assert((N & (N - 1u)) == 0u && N > 0u, "R * T_ACC must be a power of 2");
    __shared__ float s_red[N_WARPS][N];

    const uint32_t r0 = blockIdx.x * R;
    if (r0 >= n_rows) {
        LOOPY_PDL_ENTRY();
        return;
    }
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t blk_tid = threadIdx.x >> 2;
    const uint32_t sub = threadIdx.x & 3u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);

    Qwen4U32x8 pq4[R];
    float pd4[R];
    uint2 pq2[R][2];
    __half pd2[R][2];

    if constexpr (USE_LDG256) {
        const uint32_t b_ld = sub * 64u + blk_tid;
#pragma unroll
        for (uint32_t rr = 0u; rr < R; ++rr) {
            const uint32_t r = r0 + rr;
            if (r < n_rows) {
                const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                pq4[rr] = qwen4_ldg256_u2x4(&wq[row_blk * 4u + b_ld * 4u]);
                qwen4_xpose_quad_u2(pq4[rr], sub);
                pd4[rr] = __half2float(__ldg(&w_scales[row_blk + b_ld]));
            }
        }
    } else {
#pragma unroll
        for (uint32_t rr = 0u; rr < R; ++rr) {
            const uint32_t r = r0 + rr;
            if (r < n_rows) {
                const size_t row_blk = static_cast<size_t>(r) * n_blocks;
#pragma unroll
                for (uint32_t i = 0u; i < 2u; ++i) {
                    const uint32_t b = blk_tid + i * 128u;
                    pq2[rr][i] = __ldg(&wq[row_blk * 4u + b * 4u + sub]);
                    pd2[rr][i] = __ldg(&w_scales[row_blk + b]);
                }
            }
        }
    }
    LOOPY_PDL_ENTRY();

    const uint32_t c4 = n_cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc[N];
#pragma unroll
    for (uint32_t i = 0u; i < N; ++i) acc[i] = 0.0f;

    if constexpr (USE_LDG256) {
        const uint32_t quad_base = lane & ~3u;
#pragma unroll
        for (uint32_t kk = 0u; kk < 4u; ++kk) {
            const uint32_t b = blk_tid + kk * 64u;
            const uint32_t idx8 = b * 4u + sub;
            float4 xf0[T_SMEM], xf1[T_SMEM];
#pragma unroll
            for (uint32_t t = 0u; t < T_SMEM; ++t) {
                if (t < n_tok) {
                    xf0[t] = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u]);
                    xf1[t] = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u + 1u]);
                }
            }
#pragma unroll
            for (uint32_t rr = 0u; rr < R; ++rr) {
                const uint32_t r = r0 + rr;
                if (r < n_rows) {
                    float w[8];
                    qwen4_px_w8(pq4[rr].u[kk], w);
                    const float dsc = __shfl_sync(0xffffffffu, pd4[rr], quad_base + kk);
#pragma unroll
                    for (uint32_t t = 0u; t < T_SMEM; ++t) {
                        if (t < n_tok) {
                            acc[rr * T_ACC + t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0[t], xf1[t]), acc[rr * T_ACC + t]);
                        }
                    }
                }
            }
        }
    } else {
#pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
            const uint32_t b = blk_tid + i * 128u;
            const uint32_t idx8 = b * 4u + sub;
            float4 xf0[T_SMEM], xf1[T_SMEM];
#pragma unroll
            for (uint32_t t = 0u; t < T_SMEM; ++t) {
                if (t < n_tok) {
                    xf0[t] = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u]);
                    xf1[t] = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u + 1u]);
                }
            }
#pragma unroll
            for (uint32_t rr = 0u; rr < R; ++rr) {
                const uint32_t r = r0 + rr;
                if (r < n_rows) {
                    float w[8];
                    qwen4_px_w8(pq2[rr][i], w);
                    const float dsc = __half2float(pd2[rr][i]);
#pragma unroll
                    for (uint32_t t = 0u; t < T_SMEM; ++t) {
                        if (t < n_tok) {
                            acc[rr * T_ACC + t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0[t], xf1[t]), acc[rr * T_ACC + t]);
                        }
                    }
                }
            }
        }
    }

    qwen4_warp_xpose_reduce<N>(acc, lane);
    if (qwen4_xpose_writer<N>(lane)) {
        const uint32_t off = qwen4_xpose_offset<N>(lane);
#pragma unroll
        for (uint32_t i = 0u; i < qwen4_xpose_count<N>(); ++i) s_red[warp][off + i] = acc[i];
    }
    __syncthreads();
    if (warp == 0u) {
        float v[N];
#pragma unroll
        for (uint32_t i = 0u; i < N; ++i) v[i] = (lane < N_WARPS) ? s_red[lane][i] : 0.0f;
        qwen4_warp_xpose_reduce<N>(v, lane);
        if (qwen4_xpose_writer<N>(lane)) {
            const uint32_t off = qwen4_xpose_offset<N>(lane);
#pragma unroll
            for (uint32_t i = 0u; i < qwen4_xpose_count<N>(); ++i) {
                const uint32_t o = off + i;
                const uint32_t rr = o / T_ACC;
                const uint32_t t = o % T_ACC;
                const uint32_t r = r0 + rr;
                if (r < n_rows && t < n_tok) out[static_cast<size_t>(t) * n_rows + r] = v[i];
            }
        }
    }
}

// Row-blocked bit-exact twin of qwen4_gemm_q8_0_1tok_small_m_kernel (n_rows <= 512, K >= 1024).
// Stages nothing in dynamic SMEM; only uses s_red[8][R * T] for warp reduction.
template <uint32_t R, uint32_t T, uint32_t NPF = 0u>
__global__ void __launch_bounds__(256) qwen4_gemm_q8_0_ntok_exact_small_m_rows_px_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    constexpr uint32_t N = R * T;
    __shared__ float s_red[8][N];
    const uint32_t r0 = blockIdx.x * R;
    if (r0 >= n_rows) {
        LOOPY_PDL_ENTRY();
        return;
    }
    const uint32_t t0 = blockIdx.y * T;
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t blk_tid = threadIdx.x >> 2;
    const uint32_t sub = threadIdx.x & 3u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);

    constexpr uint32_t NP = (NPF > 0u) ? NPF : 1u;
    uint2 pq[R][NP];
    __half pd[R][NP];
    if constexpr (NPF > 0u) {
#pragma unroll
        for (uint32_t rr = 0; rr < R; ++rr) {
            const uint32_t r = r0 + rr;
            if (r < n_rows) {
                const size_t row_blk = static_cast<size_t>(r) * n_blocks;
#pragma unroll
                for (uint32_t i = 0; i < NPF; ++i) {
                    const uint32_t b = blk_tid + i * 64u;
                    if (b < n_blocks) {
                        pq[rr][i] = __ldg(&wq[row_blk * 4u + b * 4u + sub]);
                        pd[rr][i] = __ldg(&w_scales[row_blk + b]);
                    }
                }
            }
        }
    }
    LOOPY_PDL_ENTRY();

    x += static_cast<size_t>(t0) * n_cols;
    out += static_cast<size_t>(t0) * n_rows;
    n_tok -= t0;
    const uint32_t c4 = n_cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc[N];
#pragma unroll
    for (uint32_t i = 0; i < N; ++i) acc[i] = 0.0f;

    uint32_t b0 = blk_tid;
    if constexpr (NPF > 0u) {
#pragma unroll
        for (uint32_t i = 0; i < NPF; ++i) {
            const uint32_t b = blk_tid + i * 64u;
            if (b < n_blocks) {
                const uint32_t idx8 = b * 4u + sub;
                float w[R][8];
                float dsc[R];
#pragma unroll
                for (uint32_t rr = 0; rr < R; ++rr) {
                    const uint32_t r = r0 + rr;
                    if (r < n_rows) {
                        qwen4_px_w8(pq[rr][i], w[rr]);
                        dsc[rr] = __half2float(pd[rr][i]);
                    } else {
#pragma unroll
                        for (uint32_t k = 0; k < 8u; ++k) w[rr][k] = 0.0f;
                        dsc[rr] = 0.0f;
                    }
                }
#pragma unroll
                for (uint32_t t = 0; t < T; ++t) {
                    if (t < n_tok) {
                        const float4 xf0 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u]);
                        const float4 xf1 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u + 1u]);
#pragma unroll
                        for (uint32_t rr = 0; rr < R; ++rr) {
                            acc[rr * T + t] = fmaf(dsc[rr], qwen4_px_dot8_w(w[rr], xf0, xf1), acc[rr * T + t]);
                        }
                    }
                }
            }
        }
        b0 = blk_tid + NPF * 64u;
    }

    for (uint32_t b = b0; b < n_blocks; b += 64u) {
        const uint32_t idx8 = b * 4u + sub;
        float w[R][8];
        float dsc[R];
#pragma unroll
        for (uint32_t rr = 0; rr < R; ++rr) {
            const uint32_t r = r0 + rr;
            uint2 q = make_uint2(0u, 0u);
            __half d_h = __float2half(0.0f);
            if (r < n_rows) {
                const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                q = __ldg(&wq[row_blk * 4u + idx8]);
                d_h = __ldg(&w_scales[row_blk + b]);
            }
            qwen4_px_w8(q, w[rr]);
            dsc[rr] = __half2float(d_h);
        }
#pragma unroll
        for (uint32_t t = 0; t < T; ++t) {
            if (t < n_tok) {
                const float4 xf0 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u]);
                const float4 xf1 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u + 1u]);
#pragma unroll
                for (uint32_t rr = 0; rr < R; ++rr) {
                    acc[rr * T + t] = fmaf(dsc[rr], qwen4_px_dot8_w(w[rr], xf0, xf1), acc[rr * T + t]);
                }
            }
        }
    }

    qwen4_warp_xpose_reduce<N>(acc, lane);
    if (qwen4_xpose_writer<N>(lane)) {
        const uint32_t off = qwen4_xpose_offset<N>(lane);
#pragma unroll
        for (uint32_t i = 0; i < qwen4_xpose_count<N>(); ++i) s_red[warp][off + i] = acc[i];
    }
    __syncthreads();
    if (warp == 0u) {
        const uint32_t n_warps = blockDim.x >> 5;
        float v[N];
#pragma unroll
        for (uint32_t i = 0; i < N; ++i) v[i] = (lane < n_warps) ? s_red[lane][i] : 0.0f;
        qwen4_warp_xpose_reduce<N>(v, lane);
        if (qwen4_xpose_writer<N>(lane)) {
            const uint32_t off = qwen4_xpose_offset<N>(lane);
#pragma unroll
            for (uint32_t i = 0; i < qwen4_xpose_count<N>(); ++i) {
                const uint32_t o = off + i;
                const uint32_t rr = o / T;
                const uint32_t t = o % T;
                const uint32_t r = r0 + rr;
                if (r < n_rows && t < n_tok) out[static_cast<size_t>(t) * n_rows + r] = v[i];
            }
        }
    }
}

// Split-K=2 128-thread small-M Q8_0 PX kernel (grid = dim3(n_rows, 2), NPF = 4).
// Deterministic order across n_tok = 1..4 so decode (T=1) and verify (T=2..4) match bit for bit.
__device__ float g_qwen4_hclo_splitk_part[512u * 2u * 4u];
__device__ unsigned int g_qwen4_hclo_splitk_done[512u];

template <uint32_t T>
__global__ void __launch_bounds__(128) qwen4_gemm_q8_0_ntok_splitk2_px_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    __shared__ float s_w[4][T];
    __shared__ float s_p[T];
    __shared__ bool s_last;
    const uint32_t r = blockIdx.x;
    const uint32_t split = blockIdx.y;
    if (r >= n_rows || split >= 2u) {
        LOOPY_PDL_ENTRY();
        return;
    }
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t blk_tid = threadIdx.x >> 2;  // 0..31
    const uint32_t sub = threadIdx.x & 3u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const size_t row_blk = static_cast<size_t>(r) * n_blocks;
    const uint2* r_qs = reinterpret_cast<const uint2*>(w_qs) + row_blk * 4u;
    const __half* r_sc = w_scales + row_blk;

    constexpr uint32_t NPF = 4u;
    uint2 pq[NPF];
    __half pd[NPF];
#pragma unroll
    for (uint32_t i = 0u; i < NPF; ++i) {
        const uint32_t b = split * 32u + blk_tid + i * 64u;
        if (b < n_blocks) {
            pq[i] = __ldg(&r_qs[b * 4u + sub]);
            pd[i] = __ldg(&r_sc[b]);
        }
    }
    LOOPY_PDL_ENTRY();

    const uint32_t c4 = n_cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc[T];
#pragma unroll
    for (uint32_t t = 0u; t < T; ++t) acc[t] = 0.0f;

#pragma unroll
    for (uint32_t i = 0u; i < NPF; ++i) {
        const uint32_t b = split * 32u + blk_tid + i * 64u;
        if (b < n_blocks) {
            const uint32_t idx8 = b * 4u + sub;
            float w[8];
            qwen4_px_w8(pq[i], w);
            const float dsc = __half2float(pd[i]);
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) {
                if (t < n_tok) {
                    const float4 xf0 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u]);
                    const float4 xf1 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u + 1u]);
                    acc[t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0, xf1), acc[t]);
                }
            }
        }
    }
    for (uint32_t b = split * 32u + blk_tid + NPF * 64u; b < n_blocks; b += 64u) {
        const uint32_t idx8 = b * 4u + sub;
        float w[8];
        qwen4_px_w8(__ldg(&r_qs[idx8]), w);
        const float dsc = __half2float(__ldg(&r_sc[b]));
#pragma unroll
        for (uint32_t t = 0u; t < T; ++t) {
            if (t < n_tok) {
                const float4 xf0 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u]);
                const float4 xf1 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + idx8 * 2u + 1u]);
                acc[t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0, xf1), acc[t]);
            }
        }
    }

#pragma unroll
    for (uint32_t t = 0u; t < T; ++t) {
        if (t < n_tok) {
            const float v = warp_reduce_sum(acc[t]);
            if (lane == 0u) s_w[warp][t] = v;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
#pragma unroll
        for (uint32_t t = 0u; t < T; ++t) {
            if (t < n_tok) {
                const float pt = (s_w[0][t] + s_w[2][t]) + (s_w[1][t] + s_w[3][t]);
                s_p[t] = pt;
                g_qwen4_hclo_splitk_part[(static_cast<size_t>(r) * 2u + split) * 4u + t] = pt;
            }
        }
        __threadfence();
        const unsigned int prev = atomicInc(&g_qwen4_hclo_splitk_done[r], 1u);
        s_last = (prev == 1u);
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    if (threadIdx.x < n_tok) {
        const uint32_t t = threadIdx.x;
        const uint32_t other = split ^ 1u;
        const float p_mine = s_p[t];
        const float p_other = __ldcg(&g_qwen4_hclo_splitk_part[(static_cast<size_t>(r) * 2u + other) * 4u + t]);
        out[static_cast<size_t>(t) * n_rows + r] = (split == 0u) ? (p_mine + p_other) : (p_other + p_mine);
    }
}

static inline bool qwen4_hclo_splitk_enabled() {
    static const bool on = qwen4_env_on("LOOPY_QWEN4_HCLO_SPLITK", false);
    return on;
}

static inline int qwen4_out_wave_mode() {
    static const int v = [] {
        const char* e = getenv("LOOPY_QWEN4_OUT_MODE");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 0;
    }();
    return v;
}

static inline int qwen4_qkv_wave_mode() {
    static const int v = [] {
        const char* e = getenv("LOOPY_QWEN4_QKV_WAVE_MODE");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 0;
    }();
    return v;
}

template <uint32_t R, uint32_t T>
static void qwen4_launch_rows_smem_px_kc(
    cudaStream_t stream, bool pdl, uint32_t grid_x, uint32_t threads,
    const uint4* w_qs, const __half* w_scales, uint32_t n_rows, uint32_t n_cols,
    const float* x, uint32_t n_tok, float* out
) {
    if constexpr (T <= 2u) {
        constexpr uint32_t NPF = (R == 1u) ? 4u : 2u;
        if (n_cols <= 4096u) {
            loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<R, T, 2048u, NPF>,
                grid_x, threads, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
        } else {
            loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<R, T, 12288u / T, NPF>,
                grid_x, threads, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
        }
    }
}

template <uint32_t R, uint32_t T>
static void qwen4_launch_rows_smem_px_tight(
    cudaStream_t stream, bool pdl, uint32_t grid_x, uint32_t threads,
    const uint4* w_qs, const __half* w_scales, uint32_t n_rows, uint32_t n_cols,
    const float* x, uint32_t n_tok, float* out
) {
    if constexpr (T == 2u) {
        if (n_cols <= 2048u) {
            loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<R, 2u, 2048u, 0u, 2u>,
                grid_x, threads, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
        } else if (n_cols <= 4096u) {
            loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<R, 2u, 4096u, 0u, 2u>,
                grid_x, threads, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
        } else {
            loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<R, 2u, 6144u, 0u, 2u>,
                grid_x, threads, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
        }
    } else if constexpr (T == 4u) {
        if (n_tok == 3u) {
            if (n_cols <= 2048u) {
                loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<R, 4u, 2048u, 0u, 3u>,
                    grid_x, threads, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
            } else {
                loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<R, 4u, 4096u, 0u, 3u>,
                    grid_x, threads, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
            }
        } else {
            if (n_cols <= 2048u) {
                loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<R, 4u, 2048u, 0u, 4u>,
                    grid_x, threads, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
            } else {
                loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<R, 4u, 3072u, 0u, 4u>,
                    grid_x, threads, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
            }
        }
    }
}

static inline int qwen4_dense_pipe_mode() {
    static const int v = [] {
        const char* e = getenv("LOOPY_QWEN4_DENSE_PIPE");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 3;
    }();
    return v;
}

// D1a: Software-pipelined LDG.E.256 PX dense Q8_0 GEMM (dynamic exact-fit split SMEM, 0 static
// SMEM bloat). Mirrors exact_rows_smem_px summation order (0 ULP) while overlapping the next
// 32-block LDG256 fetch ahead of the current 4-iteration kk FMA loop.
template <uint32_t R, uint32_t T, uint32_t T_SMEM, uint32_t MAX_THR>
__global__ void __launch_bounds__(MAX_THR) qwen4_gemm_q8_0_ntok_pipe_ldg256_px_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    constexpr uint32_t N = R * T;
    extern __shared__ float qwen4_smem_f32[];
    float4* s_x = reinterpret_cast<float4*>(qwen4_smem_f32);

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warps = MAX_THR >> 5;
    const uint32_t base_r0 = (blockIdx.x * warps + (threadIdx.x >> 5)) * R;
    const uint32_t r_stride = gridDim.x * warps * R;
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t quad_base = lane & ~3u;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);

    Qwen4U32x8 cur_q[R];
    float cur_d[R];
    {
        const uint32_t b_ld0 = blk_lane + sub * 8u;
#pragma unroll
        for (uint32_t rr = 0u; rr < R; ++rr) {
            cur_q[rr] = Qwen4U32x8{};
            cur_d[rr] = 0.0f;
            const uint32_t r = base_r0 + rr;
            if (r < n_rows && b_ld0 < n_blocks) {
                const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                cur_q[rr] = qwen4_ldg256_u2x4(&wq[row_blk * 4u + b_ld0 * 4u]);
                cur_d[rr] = __half2float(__ldg(&w_scales[row_blk + b_ld0]));
            }
        }
    }
    LOOPY_PDL_ENTRY();
    {
        const uint32_t t0 = blockIdx.y * T;
        x += static_cast<size_t>(t0) * n_cols;
        out += static_cast<size_t>(t0) * n_rows;
        n_tok -= t0;
    }
    const uint32_t c4 = n_cols >> 2;
    const uint32_t n8 = n_cols >> 3;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint32_t tc = n_tok < T_SMEM ? n_tok : T_SMEM;

    for (uint32_t i = threadIdx.x; i < tc * c4; i += MAX_THR) {
        const uint32_t t = i / c4;
        const uint32_t j = i - t * c4;
        s_x[static_cast<size_t>(t) * c4 + (j & 1u) * n8 + (j >> 1)] =
            loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + j]);
    }
    __syncthreads();

    for (uint32_t r0 = base_r0; r0 < n_rows; r0 += r_stride) {
        float acc[N];
#pragma unroll
        for (uint32_t i = 0; i < N; ++i) acc[i] = 0.0f;

        if (r0 != base_r0) {
            const uint32_t b_ld = blk_lane + sub * 8u;
#pragma unroll
            for (uint32_t rr = 0u; rr < R; ++rr) {
                cur_q[rr] = Qwen4U32x8{};
                cur_d[rr] = 0.0f;
                const uint32_t r = r0 + rr;
                if (r < n_rows && b_ld < n_blocks) {
                    const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                    cur_q[rr] = qwen4_ldg256_u2x4(&wq[row_blk * 4u + b_ld * 4u]);
                    cur_d[rr] = __half2float(__ldg(&w_scales[row_blk + b_ld]));
                }
            }
        }

        for (uint32_t b_base = 0u; b_base < n_blocks; b_base += 32u) {
            Qwen4U32x8 nxt_q[R];
            float nxt_d[R];
            const uint32_t nxt_base = b_base + 32u;
            if (nxt_base < n_blocks) {
                const uint32_t b_ld = nxt_base + blk_lane + sub * 8u;
#pragma unroll
                for (uint32_t rr = 0u; rr < R; ++rr) {
                    nxt_q[rr] = Qwen4U32x8{};
                    nxt_d[rr] = 0.0f;
                    const uint32_t r = r0 + rr;
                    if (r < n_rows && b_ld < n_blocks) {
                        const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                        nxt_q[rr] = qwen4_ldg256_u2x4(&wq[row_blk * 4u + b_ld * 4u]);
                        nxt_d[rr] = __half2float(__ldg(&w_scales[row_blk + b_ld]));
                    }
                }
            }
#pragma unroll
            for (uint32_t rr = 0u; rr < R; ++rr) {
                qwen4_xpose_quad_u2(cur_q[rr], sub);
            }
#pragma unroll
            for (uint32_t kk = 0u; kk < 4u; ++kk) {
                const uint32_t bl = b_base + blk_lane + kk * 8u;
                if (bl < n_blocks) {
                    const uint32_t sx = bl * 4u + sub;
                    float4 xf0[T_SMEM], xf1[T_SMEM];
#pragma unroll
                    for (uint32_t t = 0u; t < T_SMEM; ++t) {
                        xf0[t] = s_x[static_cast<size_t>(t) * c4 + sx];
                        xf1[t] = s_x[static_cast<size_t>(t) * c4 + n8 + sx];
                    }
#pragma unroll
                    for (uint32_t rr = 0u; rr < R; ++rr) {
                        const uint32_t r = r0 + rr;
                        const float dsc = __shfl_sync(0xffffffffu, cur_d[rr], quad_base + kk);
                        if (r < n_rows) {
                            float w[8];
                            qwen4_px_w8(cur_q[rr].u[kk], w);
#pragma unroll
                            for (uint32_t t = 0u; t < T_SMEM; ++t) {
                                acc[rr * T + t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0[t], xf1[t]), acc[rr * T + t]);
                            }
                        }
                    }
                }
            }
            if (nxt_base < n_blocks) {
#pragma unroll
                for (uint32_t rr = 0u; rr < R; ++rr) {
                    cur_q[rr] = nxt_q[rr];
                    cur_d[rr] = nxt_d[rr];
                }
            }
        }

        qwen4_warp_xpose_reduce<N>(acc, lane);
        if (qwen4_xpose_writer<N>(lane)) {
            const uint32_t off = qwen4_xpose_offset<N>(lane);
#pragma unroll
            for (uint32_t i = 0; i < qwen4_xpose_count<N>(); ++i) {
                const uint32_t o = off + i;
                const uint32_t rr = o / T;
                const uint32_t t = o % T;
                const uint32_t r = r0 + rr;
                if (r < n_rows && t < tc) {
                    out[static_cast<size_t>(t) * n_rows + r] = acc[i];
                }
            }
        }
    }
}

template <uint32_t R, uint32_t T, uint32_t MAX_THR>
static void qwen4_launch_dense_pipe(
    cudaStream_t stream, bool pdl, uint32_t grid_x,
    const uint4* w_qs, const __half* w_scales, uint32_t n_rows, uint32_t n_cols,
    const float* x, uint32_t n_tok, float* out
) {
    if constexpr (T == 2u) {
        const size_t smem = static_cast<size_t>(2u) * n_cols * sizeof(float);
        loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_pipe_ldg256_px_kernel<R, 2u, 2u, MAX_THR>,
            grid_x, MAX_THR, smem, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    } else if (n_tok == 3u) {
        const size_t smem = static_cast<size_t>(3u) * n_cols * sizeof(float);
        loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_pipe_ldg256_px_kernel<R, 4u, 3u, MAX_THR>,
            grid_x, MAX_THR, smem, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    } else {
        const size_t smem = static_cast<size_t>(4u) * n_cols * sizeof(float);
        loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_pipe_ldg256_px_kernel<R, 4u, 4u, MAX_THR>,
            grid_x, MAX_THR, smem, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    }
}

static inline int qwen4_dense_v2_mode() {
    static const int v = [] {
        const char* e = getenv("LOOPY_QWEN4_DENSE_V2");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 7;
    }();
    return v;
}

// D2a: Low-register LDG.E.256 PX dense Q8_0 GEMM (no nxt_q/nxt_d double buffer, ~<=64 regs/thr)
// for high SM occupancy + 170-SM wave-aligned grids. Bit-exact 0-ULP summation order.
template <uint32_t R, uint32_t T, uint32_t T_SMEM, uint32_t MAX_THR>
__global__ void __launch_bounds__(MAX_THR) qwen4_gemm_q8_0_ntok_lowreg_ldg256_px_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    constexpr uint32_t N = R * T;
    extern __shared__ float qwen4_smem_f32[];
    float4* s_x = reinterpret_cast<float4*>(qwen4_smem_f32);

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warps = MAX_THR >> 5;
    const uint32_t base_r0 = (blockIdx.x * warps + (threadIdx.x >> 5)) * R;
    const uint32_t r_stride = gridDim.x * warps * R;
    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t quad_base = lane & ~3u;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);

    Qwen4U32x8 cur_q[R];
    float cur_d[R];
    {
        const uint32_t b_ld0 = blk_lane + sub * 8u;
#pragma unroll
        for (uint32_t rr = 0u; rr < R; ++rr) {
            cur_q[rr] = Qwen4U32x8{};
            cur_d[rr] = 0.0f;
            const uint32_t r = base_r0 + rr;
            if (r < n_rows && b_ld0 < n_blocks) {
                const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                cur_q[rr] = qwen4_ldg256_u2x4(&wq[row_blk * 4u + b_ld0 * 4u]);
                cur_d[rr] = __half2float(__ldg(&w_scales[row_blk + b_ld0]));
            }
        }
    }
    LOOPY_PDL_ENTRY();
    {
        const uint32_t t0 = blockIdx.y * T;
        x += static_cast<size_t>(t0) * n_cols;
        out += static_cast<size_t>(t0) * n_rows;
        n_tok -= t0;
    }
    const uint32_t c4 = n_cols >> 2;
    const uint32_t n8 = n_cols >> 3;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint32_t tc = n_tok < T_SMEM ? n_tok : T_SMEM;

    for (uint32_t i = threadIdx.x; i < tc * c4; i += MAX_THR) {
        const uint32_t t = i / c4;
        const uint32_t j = i - t * c4;
        s_x[static_cast<size_t>(t) * c4 + (j & 1u) * n8 + (j >> 1)] =
            loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + j]);
    }
    __syncthreads();

    for (uint32_t r0 = base_r0; r0 < n_rows; r0 += r_stride) {
        float acc[N];
#pragma unroll
        for (uint32_t i = 0; i < N; ++i) acc[i] = 0.0f;

        for (uint32_t b_base = 0u; b_base < n_blocks; b_base += 32u) {
            if (b_base > 0u || r0 != base_r0) {
                const uint32_t b_ld = b_base + blk_lane + sub * 8u;
#pragma unroll
                for (uint32_t rr = 0u; rr < R; ++rr) {
                    cur_q[rr] = Qwen4U32x8{};
                    cur_d[rr] = 0.0f;
                    const uint32_t r = r0 + rr;
                    if (r < n_rows && b_ld < n_blocks) {
                        const size_t row_blk = static_cast<size_t>(r) * n_blocks;
                        cur_q[rr] = qwen4_ldg256_u2x4(&wq[row_blk * 4u + b_ld * 4u]);
                        cur_d[rr] = __half2float(__ldg(&w_scales[row_blk + b_ld]));
                    }
                }
            }
#pragma unroll
            for (uint32_t rr = 0u; rr < R; ++rr) {
                qwen4_xpose_quad_u2(cur_q[rr], sub);
            }
#pragma unroll
            for (uint32_t kk = 0u; kk < 4u; ++kk) {
                const uint32_t bl = b_base + blk_lane + kk * 8u;
                if (bl < n_blocks) {
                    const uint32_t sx = bl * 4u + sub;
                    float4 xf0[T_SMEM], xf1[T_SMEM];
#pragma unroll
                    for (uint32_t t = 0u; t < T_SMEM; ++t) {
                        xf0[t] = s_x[static_cast<size_t>(t) * c4 + sx];
                        xf1[t] = s_x[static_cast<size_t>(t) * c4 + n8 + sx];
                    }
#pragma unroll
                    for (uint32_t rr = 0u; rr < R; ++rr) {
                        const uint32_t r = r0 + rr;
                        const float dsc = __shfl_sync(0xffffffffu, cur_d[rr], quad_base + kk);
                        if (r < n_rows) {
                            float w[8];
                            qwen4_px_w8(cur_q[rr].u[kk], w);
#pragma unroll
                            for (uint32_t t = 0u; t < T_SMEM; ++t) {
                                acc[rr * T + t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0[t], xf1[t]), acc[rr * T + t]);
                            }
                        }
                    }
                }
            }
        }

        qwen4_warp_xpose_reduce<N>(acc, lane);
        if (qwen4_xpose_writer<N>(lane)) {
            const uint32_t off = qwen4_xpose_offset<N>(lane);
#pragma unroll
            for (uint32_t i = 0; i < qwen4_xpose_count<N>(); ++i) {
                const uint32_t o = off + i;
                const uint32_t rr = o / T;
                const uint32_t t = o % T;
                const uint32_t r = r0 + rr;
                if (r < n_rows && t < tc) {
                    out[static_cast<size_t>(t) * n_rows + r] = acc[i];
                }
            }
        }
    }
}

template <uint32_t R, uint32_t T, uint32_t MAX_THR>
static void qwen4_launch_dense_lowreg(
    cudaStream_t stream, bool pdl, uint32_t grid_x,
    const uint4* w_qs, const __half* w_scales, uint32_t n_rows, uint32_t n_cols,
    const float* x, uint32_t n_tok, float* out
) {
    if constexpr (T == 2u) {
        const size_t smem = static_cast<size_t>(2u) * n_cols * sizeof(float);
        loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_lowreg_ldg256_px_kernel<R, 2u, 2u, MAX_THR>,
            grid_x, MAX_THR, smem, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    } else if (n_tok == 3u) {
        const size_t smem = static_cast<size_t>(3u) * n_cols * sizeof(float);
        loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_lowreg_ldg256_px_kernel<R, 4u, 3u, MAX_THR>,
            grid_x, MAX_THR, smem, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    } else {
        const size_t smem = static_cast<size_t>(4u) * n_cols * sizeof(float);
        loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_lowreg_ldg256_px_kernel<R, 4u, 4u, MAX_THR>,
            grid_x, MAX_THR, smem, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    }
}

static inline int qwen4_dense_ldg256_mode() {
    static const int v = [] {
        const char* e = getenv("LOOPY_QWEN4_DENSE_LDG256");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 0;
    }();
    return v;
}

template <uint32_t R, uint32_t T, uint32_t T_SMEM, uint32_t MAX_THR>
static void qwen4_launch_dense_ldg256_px(
    cudaStream_t stream, bool pdl, uint32_t grid_x,
    const uint4* w_qs, const __half* w_scales, uint32_t n_rows, uint32_t n_cols,
    const float* x, uint32_t n_tok, float* out
) {
    if (n_cols <= 2048u) {
        loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_rows_ldg256_px_kernel<R, T, 2048u, T_SMEM, MAX_THR>,
            grid_x, MAX_THR, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    } else if constexpr (T_SMEM == 2u) {
        loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_rows_ldg256_px_kernel<R, T, 4096u, T_SMEM, MAX_THR>,
            grid_x, MAX_THR, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    } else {
        loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_rows_ldg256_px_kernel<R, T, 2048u, T_SMEM, MAX_THR>,
            grid_x, MAX_THR, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    }
}

template <uint32_t R, uint32_t T, uint32_t NPF, uint32_t T_SMEM, uint32_t MAX_THR>
static void qwen4_launch_rows_v2_px(
    cudaStream_t stream, bool pdl, uint32_t grid_x,
    const uint4* w_qs, const __half* w_scales, uint32_t n_rows, uint32_t n_cols,
    const float* x, uint32_t n_tok, float* out
) {
    if (n_cols <= 2048u) {
        loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_rows_smem_v2_px_kernel<R, T, 2048u, NPF, T_SMEM, MAX_THR>,
            grid_x, MAX_THR, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    } else if constexpr (T_SMEM > 2u) {
        loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_rows_smem_v2_px_kernel<R, T, 4096u, NPF, T_SMEM, MAX_THR>,
            grid_x, MAX_THR, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    } else if (n_cols <= 4096u) {
        loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_rows_smem_v2_px_kernel<R, T, 4096u, NPF, T_SMEM, MAX_THR>,
            grid_x, MAX_THR, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    } else {
        loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_rows_smem_v2_px_kernel<R, T, 6144u, NPF, T_SMEM, MAX_THR>,
            grid_x, MAX_THR, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    }
}

// Split-K=8 LDG.E.256 PX Q8_0 small-M GEMM for n_tok = 5..16 (n_cols == 8192, n_rows <= 512).
// 8 rows/CTA in 2 chunks of 512 cols (dynamic SMEM <= 32 KiB, 3 CTAs/SM), preserving exact
// 0-ULP warp accumulation order to qwen4_gemm_q8_0_ntok_exact_small_m_rows_px_kernel.
// Split-K=8 LDG.E.256 PX Q8_0 GEMM for n_cols=8192 (0-ULP bit-exact to 1tok_small_m),
// R=2 rows/warp = 16 rows/CTA, 100% sub-lane utilization, software-pipelined chunks, no PDL.
template <uint32_t T_MAX>
__global__ void __launch_bounds__(256, 3) qwen4_gemm_q8_0_ntok_smallm_splitk_r2_px_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ partial
) {
    constexpr bool SINGLE_LOAD = (T_MAX <= 8u);
    extern __shared__ float qwen4_smem_f32[];
    float4* s_x = reinterpret_cast<float4*>(qwen4_smem_f32);
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r0 = blockIdx.x * 16u + warp * 2u;
    const uint32_t r1 = r0 + 1u;
    const uint32_t split = blockIdx.y;
    const uint32_t n_blocks = n_cols >> 5;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t quad_base = lane & ~3u;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);
    const uint32_t r_ld = (sub < 2u) ? r0 : r1;
    const uint32_t b_ld0 = (split << 3) + ((sub & 1u) << 6) + blk_lane;

    Qwen4U32x8 q_cur = Qwen4U32x8{};
    float d_cur = 0.0f;
    Qwen4U32x8 q_nxt = Qwen4U32x8{};
    float d_nxt = 0.0f;
    if (r_ld < n_rows) {
        const size_t row_blk = static_cast<size_t>(r_ld) * n_blocks;
        q_cur = qwen4_ldg256_u2x4(&wq[row_blk * 4u + b_ld0 * 4u]);
        d_cur = __half2float(__ldg(&w_scales[row_blk + b_ld0]));
        if constexpr (SINGLE_LOAD) {
            const uint32_t b_ld1 = 128u + b_ld0;
            q_nxt = qwen4_ldg256_u2x4(&wq[row_blk * 4u + b_ld1 * 4u]);
            d_nxt = __half2float(__ldg(&w_scales[row_blk + b_ld1]));
        }
    }
    LOOPY_PDL_ENTRY();

    const uint32_t c4 = n_cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint32_t tot4 = n_tok << 7;
    auto load_x = [&](uint32_t ch_off, uint32_t sx_base) {
        for (uint32_t i = threadIdx.x; i < tot4; i += 256u) {
            const uint32_t t = i >> 7;
            const uint32_t j = i & 127u;
            const uint32_t kl = j >> 6;
            const uint32_t c64 = j & 63u;
            const uint32_t b_blk = ch_off + (kl << 6) + (split << 3);
            s_x[sx_base + (t << 7) + (kl << 6) + (c64 & 1u) * 32u + (c64 >> 1)] =
                loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + (b_blk << 3) + c64]);
        }
    };

    if constexpr (SINGLE_LOAD) {
        for (uint32_t i = threadIdx.x; i < (tot4 << 1); i += 256u) {
            const uint32_t ch = (i >= tot4) ? 1u : 0u;
            const uint32_t ii = i - ch * tot4;
            const uint32_t t = ii >> 7;
            const uint32_t j = ii & 127u;
            const uint32_t kl = j >> 6;
            const uint32_t c64 = j & 63u;
            const uint32_t b_blk = (ch << 7) + (kl << 6) + (split << 3);
            s_x[ch * tot4 + (t << 7) + (kl << 6) + (c64 & 1u) * 32u + (c64 >> 1)] =
                loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + (b_blk << 3) + c64]);
        }
        __syncthreads();
    } else {
        load_x(0u, 0u);
        __syncthreads();
        if (r_ld < n_rows) {
            const size_t row_blk = static_cast<size_t>(r_ld) * n_blocks;
            const uint32_t b_ld1 = 128u + b_ld0;
            q_nxt = qwen4_ldg256_u2x4(&wq[row_blk * 4u + b_ld1 * 4u]);
            d_nxt = __half2float(__ldg(&w_scales[row_blk + b_ld1]));
        }
    }

    float acc0[T_MAX], acc1[T_MAX];
#pragma unroll
    for (uint32_t t = 0u; t < T_MAX; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    auto accum_chunk = [&](Qwen4U32x8& qv, float dv, uint32_t sx_base) {
        qwen4_xpose_quad_u2(qv, sub);
        if (r0 < n_rows || r1 < n_rows) {
#pragma unroll
            for (uint32_t kl = 0u; kl < 2u; ++kl) {
                float w0[8], w1[8];
                qwen4_px_w8(qv.u[kl], w0);
                qwen4_px_w8(qv.u[2u + kl], w1);
                const float dsc0 = __shfl_sync(0xffffffffu, dv, quad_base + kl);
                const float dsc1 = __shfl_sync(0xffffffffu, dv, quad_base + 2u + kl);
                const uint32_t sx = (kl << 6) + blk_lane * 4u + sub;
#pragma unroll
                for (uint32_t t = 0u; t < T_MAX; ++t) {
                    if (t < n_tok) {
                        const float4 xf0 = s_x[sx_base + (t << 7) + sx];
                        const float4 xf1 = s_x[sx_base + (t << 7) + 32u + sx];
                        if (r0 < n_rows) acc0[t] = fmaf(dsc0, qwen4_px_dot8_w(w0, xf0, xf1), acc0[t]);
                        if (r1 < n_rows) acc1[t] = fmaf(dsc1, qwen4_px_dot8_w(w1, xf0, xf1), acc1[t]);
                    }
                }
            }
        }
    };

    accum_chunk(q_cur, d_cur, 0u);
    if constexpr (SINGLE_LOAD) {
        accum_chunk(q_nxt, d_nxt, tot4);
    } else {
        __syncthreads();
        load_x(128u, 0u);
        __syncthreads();
        accum_chunk(q_nxt, d_nxt, 0u);
    }

    qwen4_warp_xpose_reduce<T_MAX>(acc0, lane);
    qwen4_warp_xpose_reduce<T_MAX>(acc1, lane);
    if (qwen4_xpose_writer<T_MAX>(lane)) {
        const uint32_t t = qwen4_xpose_offset<T_MAX>(lane);
        if (t < n_tok) {
            if (r0 < n_rows) partial[(static_cast<size_t>(split) * n_tok + t) * n_rows + r0] = acc0[0];
            if (r1 < n_rows) partial[(static_cast<size_t>(split) * n_tok + t) * n_rows + r1] = acc1[0];
        }
    }
}

// Split-K=8 LDG.E.256 PX Q8_0 GEMM for n_cols=8192 (0-ULP bit-exact to 1tok_small_m),
// R=1 row/warp = 8 rows/CTA (saturates 170+ SMs on n_rows=260), PDL-enabled.
template <uint32_t T_MAX>
__global__ void __launch_bounds__(256, 3) qwen4_gemm_q8_0_ntok_smallm_splitk_r1_px_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ partial
) {
    extern __shared__ float qwen4_smem_f32[];
    float4* s_x = reinterpret_cast<float4*>(qwen4_smem_f32);
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r0 = blockIdx.x * 8u + warp;
    const uint32_t split = blockIdx.y;
    const uint32_t n_blocks = n_cols >> 5;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t quad_base = lane & ~3u;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);
    const uint32_t b_ld0 = (split << 3) + ((sub & 1u) << 6) + blk_lane;

    Qwen4U32x8 q_cur = Qwen4U32x8{};
    float d_cur = 0.0f;
    if (sub < 2u && r0 < n_rows) {
        const size_t row_blk = static_cast<size_t>(r0) * n_blocks;
        q_cur = qwen4_ldg256_u2x4(&wq[row_blk * 4u + b_ld0 * 4u]);
        d_cur = __half2float(__ldg(&w_scales[row_blk + b_ld0]));
    }
    LOOPY_PDL_ENTRY();

    const uint32_t c4 = n_cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint32_t tot4 = n_tok << 7;
    auto load_x = [&](uint32_t ch_off) {
        for (uint32_t i = threadIdx.x; i < tot4; i += 256u) {
            const uint32_t t = i >> 7;
            const uint32_t j = i & 127u;
            const uint32_t kl = j >> 6;
            const uint32_t c64 = j & 63u;
            const uint32_t b_blk = ch_off + (kl << 6) + (split << 3);
            s_x[(t << 7) + (kl << 6) + (c64 & 1u) * 32u + (c64 >> 1)] =
                loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + (b_blk << 3) + c64]);
        }
    };

    load_x(0u);
    __syncthreads();

    Qwen4U32x8 q_nxt = Qwen4U32x8{};
    float d_nxt = 0.0f;
    if (sub < 2u && r0 < n_rows) {
        const size_t row_blk = static_cast<size_t>(r0) * n_blocks;
        const uint32_t b_ld1 = 128u + b_ld0;
        q_nxt = qwen4_ldg256_u2x4(&wq[row_blk * 4u + b_ld1 * 4u]);
        d_nxt = __half2float(__ldg(&w_scales[row_blk + b_ld1]));
    }

    float acc0[T_MAX];
#pragma unroll
    for (uint32_t t = 0u; t < T_MAX; ++t) {
        acc0[t] = 0.0f;
    }

    auto accum_chunk = [&](Qwen4U32x8& qv, float dv) {
        qwen4_xpose_quad_u2(qv, sub);
        if (r0 < n_rows) {
#pragma unroll
            for (uint32_t kl = 0u; kl < 2u; ++kl) {
                float w0[8];
                qwen4_px_w8(qv.u[kl], w0);
                const float dsc0 = __shfl_sync(0xffffffffu, dv, quad_base + kl);
                const uint32_t sx = (kl << 6) + blk_lane * 4u + sub;
#pragma unroll
                for (uint32_t t = 0u; t < T_MAX; ++t) {
                    if (t < n_tok) {
                        const float4 xf0 = s_x[(t << 7) + sx];
                        const float4 xf1 = s_x[(t << 7) + 32u + sx];
                        acc0[t] = fmaf(dsc0, qwen4_px_dot8_w(w0, xf0, xf1), acc0[t]);
                    }
                }
            }
        }
    };

    accum_chunk(q_cur, d_cur);
    __syncthreads();
    load_x(128u);
    __syncthreads();
    accum_chunk(q_nxt, d_nxt);

    qwen4_warp_xpose_reduce<T_MAX>(acc0, lane);
    if (qwen4_xpose_writer<T_MAX>(lane)) {
        const uint32_t t = qwen4_xpose_offset<T_MAX>(lane);
        if (t < n_tok && r0 < n_rows) {
            partial[(static_cast<size_t>(split) * n_tok + t) * n_rows + r0] = acc0[0];
        }
    }
}

__global__ void __launch_bounds__(256) qwen4_smallm_splitk_reduce_kernel(
    const float* __restrict__ partial,
    uint32_t n_rows,
    uint32_t n_tok,
    float* __restrict__ out
) {
    LOOPY_PDL_ENTRY();
    const size_t n = static_cast<size_t>(n_tok) * n_rows;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float p0 = loopy_ld_act(&partial[0u * n + i]);
    const float p1 = loopy_ld_act(&partial[1u * n + i]);
    const float p2 = loopy_ld_act(&partial[2u * n + i]);
    const float p3 = loopy_ld_act(&partial[3u * n + i]);
    const float p4 = loopy_ld_act(&partial[4u * n + i]);
    const float p5 = loopy_ld_act(&partial[5u * n + i]);
    const float p6 = loopy_ld_act(&partial[6u * n + i]);
    const float p7 = loopy_ld_act(&partial[7u * n + i]);
    const float a0 = p0 + p4;
    const float a1 = p1 + p5;
    const float a2 = p2 + p6;
    const float a3 = p3 + p7;
    out[i] = (a0 + a2) + (a1 + a3);
}

__global__ void __launch_bounds__(256) qwen4_smallm_splitk_hcsilu_reduce_kernel(
    const float* __restrict__ partial,
    uint32_t n_rows,
    uint32_t n_tok,
    uint32_t hc,
    uint32_t hc_lr,
    float* __restrict__ lo_silu_out,
    float* __restrict__ inject_out
) {
    LOOPY_PDL_ENTRY();
    const size_t n = static_cast<size_t>(n_tok) * n_rows;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float p0 = loopy_ld_act(&partial[0u * n + i]);
    const float p1 = loopy_ld_act(&partial[1u * n + i]);
    const float p2 = loopy_ld_act(&partial[2u * n + i]);
    const float p3 = loopy_ld_act(&partial[3u * n + i]);
    const float p4 = loopy_ld_act(&partial[4u * n + i]);
    const float p5 = loopy_ld_act(&partial[5u * n + i]);
    const float p6 = loopy_ld_act(&partial[6u * n + i]);
    const float p7 = loopy_ld_act(&partial[7u * n + i]);
    const float a0 = p0 + p4;
    const float a1 = p1 + p5;
    const float a2 = p2 + p6;
    const float a3 = p3 + p7;
    const float val = (a0 + a2) + (a1 + a3);
    const uint32_t t = static_cast<uint32_t>(i / n_rows);
    const uint32_t r = static_cast<uint32_t>(i - static_cast<size_t>(t) * n_rows);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    if (r < hc_lr) {
        lo_silu_out[static_cast<size_t>(t) * hc_lr + r] = qwen4_silu_f32(val * inv_hc);
    } else if (inject_out != nullptr) {
        const uint32_t s = r - hc_lr;
        if (s < hc) {
            inject_out[static_cast<size_t>(t) * hc + s] = val * inv_hc;
        }
    }
}

extern "C" int32_t loopy_cuda_qwen4_hc_down_up_q8_0_ntok(
    uint64_t stream,
    uint64_t down_qs, uint64_t down_scales, uint32_t down_rows,
    uint64_t up_qs, uint64_t up_scales,
    uint32_t hc, uint32_t d, uint32_t hc_lr,
    uint32_t n_tok, uint64_t xn, uint64_t lo_tmp, uint64_t inject_out, uint64_t cur_out
) {
    static const bool enabled = getenv("LOOPY_QWEN4_HC_DOWN_UP_FUSE") == nullptr
        || getenv("LOOPY_QWEN4_HC_DOWN_UP_FUSE")[0] != '0';
    const bool px = (qwen4_px_flags() & 1) != 0;
    if (!enabled || !px || n_tok < 2u || n_tok > 16u || hc != 4u || hc_lr != 256u
        || d == 0u || (d & 3u) != 0u || (hc * d) != 8192u
        || (down_rows != hc_lr && down_rows != hc_lr + hc)
        || !qwen4_ptr32_aligned(reinterpret_cast<const void*>(static_cast<uintptr_t>(down_qs)))
        || (up_qs & 31u) != 0u || (xn & 15u) != 0u || (cur_out & 15u) != 0u || lo_tmp == 0ULL) {
        return -1;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    const size_t part_bytes = static_cast<size_t>(8u) * n_tok * down_rows * sizeof(float);
    float* partial = reinterpret_cast<float*>(qwen4_get_graph_scratch(st, part_bytes));
    if (partial == nullptr) return -1;
    static const bool sm_splitk_r1 = getenv("LOOPY_QWEN4_SMALLM_SPLITK_R1") != nullptr
        && getenv("LOOPY_QWEN4_SMALLM_SPLITK_R1")[0] == '1';
    const dim3 grid_dn(sm_splitk_r1 ? ((down_rows + 7u) >> 3) : ((down_rows + 15u) >> 4), 8u);
    if (sm_splitk_r1) {
        const size_t smem_sm = static_cast<size_t>(n_tok) * 128u * sizeof(float4);
        if (n_tok <= 4u) {
            loopy_launch_pdl(qwen4_gemm_q8_0_ntok_smallm_splitk_r1_px_kernel<4u>,
                grid_dn, 256, smem_sm, st,
                reinterpret_cast<const uint4*>(down_qs), reinterpret_cast<const __half*>(down_scales),
                down_rows, hc * d, reinterpret_cast<const float*>(xn), n_tok, partial);
        } else if (n_tok <= 8u) {
            loopy_launch_pdl(qwen4_gemm_q8_0_ntok_smallm_splitk_r1_px_kernel<8u>,
                grid_dn, 256, smem_sm, st,
                reinterpret_cast<const uint4*>(down_qs), reinterpret_cast<const __half*>(down_scales),
                down_rows, hc * d, reinterpret_cast<const float*>(xn), n_tok, partial);
        } else {
            loopy_launch_pdl(qwen4_gemm_q8_0_ntok_smallm_splitk_r1_px_kernel<16u>,
                grid_dn, 256, smem_sm, st,
                reinterpret_cast<const uint4*>(down_qs), reinterpret_cast<const __half*>(down_scales),
                down_rows, hc * d, reinterpret_cast<const float*>(xn), n_tok, partial);
        }
    } else {
        if (n_tok <= 4u) {
            const size_t smem_r2 = static_cast<size_t>(n_tok) * 256u * sizeof(float4);
            loopy_launch_pdl(qwen4_gemm_q8_0_ntok_smallm_splitk_r2_px_kernel<4u>,
                grid_dn, 256, smem_r2, st,
                reinterpret_cast<const uint4*>(down_qs), reinterpret_cast<const __half*>(down_scales),
                down_rows, hc * d, reinterpret_cast<const float*>(xn), n_tok, partial);
        } else if (n_tok <= 8u) {
            const size_t smem_r2 = static_cast<size_t>(n_tok) * 256u * sizeof(float4);
            loopy_launch_pdl(qwen4_gemm_q8_0_ntok_smallm_splitk_r2_px_kernel<8u>,
                grid_dn, 256, smem_r2, st,
                reinterpret_cast<const uint4*>(down_qs), reinterpret_cast<const __half*>(down_scales),
                down_rows, hc * d, reinterpret_cast<const float*>(xn), n_tok, partial);
        } else {
            const size_t smem_sm = static_cast<size_t>(n_tok) * 128u * sizeof(float4);
            loopy_launch_pdl(qwen4_gemm_q8_0_ntok_smallm_splitk_r2_px_kernel<16u>,
                grid_dn, 256, smem_sm, st,
                reinterpret_cast<const uint4*>(down_qs), reinterpret_cast<const __half*>(down_scales),
                down_rows, hc * d, reinterpret_cast<const float*>(xn), n_tok, partial);
        }
    }
    const uint32_t r_grid = (n_tok * down_rows + 255u) >> 8;
    loopy_launch_pdl(qwen4_smallm_splitk_hcsilu_reduce_kernel, r_grid, 256, 0, st,
        partial, down_rows, n_tok, hc, hc_lr,
        reinterpret_cast<float*>(lo_tmp), reinterpret_cast<float*>(inject_out));
    qwen4_launch_hc_up_b16_v8_or_v9<true>(
        st,
        reinterpret_cast<const uint4*>(up_qs), reinterpret_cast<const __half*>(up_scales),
        hc, d, hc_lr, hc_lr, reinterpret_cast<const float*>(lo_tmp),
        n_tok, nullptr, reinterpret_cast<const float*>(xn), reinterpret_cast<float*>(cur_out));
    return static_cast<int32_t>(cudaGetLastError());
}

// Fixed 512-col K-chunked LDG.E.256 PX Q8_0 GEMM, R=1 row/warp = 8 rows/CTA, 0-ULP bit-exact.
template <uint32_t T_MAX, bool DBUF>
__global__ void __launch_bounds__(256, 3) qwen4_gemm_q8_0_ntok_kc_r1_w8_px_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    extern __shared__ float qwen4_smem_f32[];
    float4* s_x = reinterpret_cast<float4*>(qwen4_smem_f32);

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t r0 = blockIdx.x * 8u + warp;
    const uint32_t n_blocks = n_cols >> 5;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t quad_base = lane & ~3u;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);

    Qwen4U32x8 q_r0 = Qwen4U32x8{};
    float d_r0 = 0.0f;
    {
        const uint32_t b_ld = blk_lane + sub * 8u;
        if (sub < 2u && b_ld < n_blocks && r0 < n_rows) {
            const size_t rb = static_cast<size_t>(r0) * n_blocks;
            q_r0 = qwen4_ldg256_u2x4(&wq[rb * 4u + b_ld * 4u]);
            d_r0 = __half2float(__ldg(&w_scales[rb + b_ld]));
        }
    }
    LOOPY_PDL_ENTRY();

    const uint32_t c4 = n_cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint32_t tot4 = n_tok << 7;

    float acc0[T_MAX];
#pragma unroll
    for (uint32_t t = 0u; t < T_MAX; ++t) {
        acc0[t] = 0.0f;
    }

    for (uint32_t b_base = 0u; b_base < n_blocks; b_base += 16u) {
        const uint32_t buf = DBUF ? ((b_base >> 4) & 1u) : 0u;
        float4* s_xb = s_x + static_cast<size_t>(buf) * tot4;
        for (uint32_t i = threadIdx.x; i < tot4; i += 256u) {
            const uint32_t t = i >> 7;
            const uint32_t j = i & 127u;
            s_xb[(t << 7) + (j & 1u) * 64u + (j >> 1)] =
                loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + (b_base << 3) + j]);
        }
        qwen4_xpose_quad_u2(q_r0, sub);
        __syncthreads();

        const uint32_t b_nxt = b_base + 16u;
        Qwen4U32x8 q_nxt0 = Qwen4U32x8{};
        float d_nxt0 = 0.0f;
        if (b_nxt < n_blocks && sub < 2u && r0 < n_rows) {
            const uint32_t b_ld = b_nxt + blk_lane + sub * 8u;
            if (b_ld < n_blocks) {
                const size_t rb = static_cast<size_t>(r0) * n_blocks;
                q_nxt0 = qwen4_ldg256_u2x4(&wq[rb * 4u + b_ld * 4u]);
                d_nxt0 = __half2float(__ldg(&w_scales[rb + b_ld]));
            }
        }

#pragma unroll
        for (uint32_t kl = 0u; kl < 2u; ++kl) {
            const uint32_t sx = (kl * 8u + blk_lane) * 4u + sub;
            const float dsc0 = __shfl_sync(0xffffffffu, d_r0, quad_base + kl);
            float w0[8];
            qwen4_px_w8(q_r0.u[kl], w0);
#pragma unroll
            for (uint32_t t = 0u; t < T_MAX; ++t) {
                if (t < n_tok) {
                    const float4 xf0 = s_xb[(t << 7) + sx];
                    const float4 xf1 = s_xb[(t << 7) + 64u + sx];
                    if (r0 < n_rows) acc0[t] = fmaf(dsc0, qwen4_px_dot8_w(w0, xf0, xf1), acc0[t]);
                }
            }
        }
        q_r0 = q_nxt0;
        d_r0 = d_nxt0;
        if constexpr (!DBUF) {
            if (b_nxt < n_blocks) __syncthreads();
        }
    }

    qwen4_warp_xpose_reduce<T_MAX>(acc0, lane);
    if (qwen4_xpose_writer<T_MAX>(lane)) {
        const uint32_t t = qwen4_xpose_offset<T_MAX>(lane);
        if (t < n_tok && r0 < n_rows) {
            out[static_cast<size_t>(t) * n_rows + r0] = acc0[0];
        }
    }
}

// Fixed 512-col K-chunked LDG.E.256 PX Q8_0 GEMM, R=2 rows/warp = 16 rows/CTA, 0-ULP bit-exact.
template <uint32_t T_MAX, bool DBUF>
__global__ void __launch_bounds__(256, 2) qwen4_gemm_q8_0_ntok_kc_r2_px_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    extern __shared__ float qwen4_smem_f32[];
    float4* s_x = reinterpret_cast<float4*>(qwen4_smem_f32);

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t r0 = blockIdx.x * 16u + warp * 2u;
    const uint32_t n_blocks = n_cols >> 5;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t quad_base = lane & ~3u;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);

    Qwen4U32x8 q_r0 = Qwen4U32x8{}, q_r1 = Qwen4U32x8{};
    float d_r0 = 0.0f, d_r1 = 0.0f;
    {
        const uint32_t b_ld = blk_lane + sub * 8u;
        if (sub < 2u && b_ld < n_blocks) {
            if (r0 < n_rows) {
                const size_t rb = static_cast<size_t>(r0) * n_blocks;
                q_r0 = qwen4_ldg256_u2x4(&wq[rb * 4u + b_ld * 4u]);
                d_r0 = __half2float(__ldg(&w_scales[rb + b_ld]));
            }
            if (r0 + 1u < n_rows) {
                const size_t rb = static_cast<size_t>(r0 + 1u) * n_blocks;
                q_r1 = qwen4_ldg256_u2x4(&wq[rb * 4u + b_ld * 4u]);
                d_r1 = __half2float(__ldg(&w_scales[rb + b_ld]));
            }
        }
    }
    LOOPY_PDL_ENTRY();

    const uint32_t c4 = n_cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint32_t tot4 = n_tok << 7;

    float acc0[T_MAX], acc1[T_MAX];
#pragma unroll
    for (uint32_t t = 0u; t < T_MAX; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    for (uint32_t b_base = 0u; b_base < n_blocks; b_base += 16u) {
        const uint32_t buf = DBUF ? ((b_base >> 4) & 1u) : 0u;
        float4* s_xb = s_x + static_cast<size_t>(buf) * tot4;
        for (uint32_t i = threadIdx.x; i < tot4; i += 256u) {
            const uint32_t t = i >> 7;
            const uint32_t j = i & 127u;
            s_xb[(t << 7) + (j & 1u) * 64u + (j >> 1)] =
                loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + (b_base << 3) + j]);
        }
        qwen4_xpose_quad_u2(q_r0, sub);
        qwen4_xpose_quad_u2(q_r1, sub);
        __syncthreads();

        const uint32_t b_nxt = b_base + 16u;
        Qwen4U32x8 q_nxt0 = Qwen4U32x8{}, q_nxt1 = Qwen4U32x8{};
        float d_nxt0 = 0.0f, d_nxt1 = 0.0f;
        if (b_nxt < n_blocks && sub < 2u) {
            const uint32_t b_ld = b_nxt + blk_lane + sub * 8u;
            if (b_ld < n_blocks) {
                if (r0 < n_rows) {
                    const size_t rb = static_cast<size_t>(r0) * n_blocks;
                    q_nxt0 = qwen4_ldg256_u2x4(&wq[rb * 4u + b_ld * 4u]);
                    d_nxt0 = __half2float(__ldg(&w_scales[rb + b_ld]));
                }
                if (r0 + 1u < n_rows) {
                    const size_t rb = static_cast<size_t>(r0 + 1u) * n_blocks;
                    q_nxt1 = qwen4_ldg256_u2x4(&wq[rb * 4u + b_ld * 4u]);
                    d_nxt1 = __half2float(__ldg(&w_scales[rb + b_ld]));
                }
            }
        }

#pragma unroll
        for (uint32_t kl = 0u; kl < 2u; ++kl) {
            const uint32_t sx = (kl * 8u + blk_lane) * 4u + sub;
            const float dsc0 = __shfl_sync(0xffffffffu, d_r0, quad_base + kl);
            const float dsc1 = __shfl_sync(0xffffffffu, d_r1, quad_base + kl);
            float w0[8], w1[8];
            qwen4_px_w8(q_r0.u[kl], w0);
            qwen4_px_w8(q_r1.u[kl], w1);
#pragma unroll
            for (uint32_t t = 0u; t < T_MAX; ++t) {
                if (t < n_tok) {
                    const float4 xf0 = s_xb[(t << 7) + sx];
                    const float4 xf1 = s_xb[(t << 7) + 64u + sx];
                    if (r0 < n_rows) acc0[t] = fmaf(dsc0, qwen4_px_dot8_w(w0, xf0, xf1), acc0[t]);
                    if (r0 + 1u < n_rows) acc1[t] = fmaf(dsc1, qwen4_px_dot8_w(w1, xf0, xf1), acc1[t]);
                }
            }
        }
        q_r0 = q_nxt0;
        d_r0 = d_nxt0;
        q_r1 = q_nxt1;
        d_r1 = d_nxt1;
        if constexpr (!DBUF) {
            if (b_nxt < n_blocks) __syncthreads();
        }
    }

    qwen4_warp_xpose_reduce<T_MAX>(acc0, lane);
    qwen4_warp_xpose_reduce<T_MAX>(acc1, lane);
    if (qwen4_xpose_writer<T_MAX>(lane)) {
        const uint32_t t = qwen4_xpose_offset<T_MAX>(lane);
        if (t < n_tok) {
            if (r0 < n_rows) out[static_cast<size_t>(t) * n_rows + r0] = acc0[0];
            if (r0 + 1u < n_rows) out[static_cast<size_t>(t) * n_rows + r0 + 1u] = acc1[0];
        }
    }
}

static std::atomic<int> g_qwen4_fullx_smem_limit{-1};

// Persistent 1-CTA/SM opt-in SMEM Q8_0 dense GEMM (mirrors lm_head's 1.5+ TB/s staging):
// loads all 2048 cols of x once (zero K-loop barriers for n_cols == 2048), 0-ULP bit-exact.
template <uint32_t R, uint32_t T_MAX, bool MULTI_CHUNK>
__global__ void __launch_bounds__(512, 1) qwen4_gemm_q8_0_ntok_fullx_px_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    extern __shared__ float qwen4_smem_f32[];
    float4* sx4 = reinterpret_cast<float4*>(qwen4_smem_f32);

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t quad_base = lane & ~3u;
    const uint32_t n_blocks = n_cols >> 5;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);

    const uint32_t cta = blockIdx.x;
    const uint32_t n_cta = gridDim.x;
    const uint32_t row_lo = static_cast<uint32_t>((static_cast<uint64_t>(cta) * n_rows) / n_cta);
    const uint32_t row_hi = static_cast<uint32_t>((static_cast<uint64_t>(cta + 1u) * n_rows) / n_cta);

    if constexpr (!MULTI_CHUNK) {
        const uint32_t r0_first = row_lo + warp * R;
        Qwen4U32x8 q_lo[R];
        float d_lo[R];
#pragma unroll
        for (uint32_t rr = 0u; rr < R; ++rr) {
            q_lo[rr] = Qwen4U32x8{};
            d_lo[rr] = 0.0f;
            const uint32_t r = r0_first + rr;
            if (r < row_hi) {
                const uint32_t b_ld = sub * 8u + blk_lane;
                const size_t rb = static_cast<size_t>(r) * n_blocks;
                q_lo[rr] = qwen4_ldg256_u2x4(&wq[rb * 4u + b_ld * 4u]);
                d_lo[rr] = __half2float(__ldg(&w_scales[rb + b_ld]));
            }
        }
        LOOPY_PDL_ENTRY();

        for (uint32_t t = 0u; t < T_MAX; ++t) {
            if (t < n_tok) {
                qwen4_load_f32_split_smem_cta(
                    x + static_cast<size_t>(t) * 2048u, 2048u, sx4 + static_cast<size_t>(t) * 512u);
            }
        }
        __syncthreads();

        for (uint32_t r0 = r0_first; r0 < row_hi; r0 += 16u * R) {
            const uint32_t r0_nxt = r0 + 16u * R;
            Qwen4U32x8 q_hi[R];
            float d_hi[R];
#pragma unroll
            for (uint32_t rr = 0u; rr < R; ++rr) {
                q_hi[rr] = Qwen4U32x8{};
                d_hi[rr] = 0.0f;
                const uint32_t r = r0 + rr;
                if (r < row_hi) {
                    const uint32_t b_ld = 32u + sub * 8u + blk_lane;
                    const size_t rb = static_cast<size_t>(r) * n_blocks;
                    q_hi[rr] = qwen4_ldg256_u2x4(&wq[rb * 4u + b_ld * 4u]);
                    d_hi[rr] = __half2float(__ldg(&w_scales[rb + b_ld]));
                }
            }

            float acc[R][T_MAX];
#pragma unroll
            for (uint32_t rr = 0u; rr < R; ++rr) {
#pragma unroll
                for (uint32_t t = 0u; t < T_MAX; ++t) acc[rr][t] = 0.0f;
            }

            if constexpr (R == 2u) {
                const bool v0 = (r0 < row_hi);
                const bool v1 = (r0 + 1u < row_hi);
                if (v0) qwen4_xpose_quad_u2(q_lo[0], sub);
                if (v1) qwen4_xpose_quad_u2(q_lo[1], sub);
#pragma unroll
                for (uint32_t kk = 0u; kk < 4u; ++kk) {
                    const uint32_t b = kk * 8u + blk_lane;
                    const uint32_t idx8 = b * 4u + sub;
                    float w0[8], w1[8];
                    if (v0) qwen4_px_w8(q_lo[0].u[kk], w0);
                    if (v1) qwen4_px_w8(q_lo[1].u[kk], w1);
                    const float dsc0 = v0 ? __shfl_sync(0xffffffffu, d_lo[0], quad_base + kk) : 0.0f;
                    const float dsc1 = v1 ? __shfl_sync(0xffffffffu, d_lo[1], quad_base + kk) : 0.0f;
#pragma unroll
                    for (uint32_t t = 0u; t < T_MAX; ++t) {
                        if (t < n_tok) {
                            const float4 xf0 = sx4[t * 512u + idx8];
                            const float4 xf1 = sx4[t * 512u + 256u + idx8];
                            if (v0) acc[0][t] = fmaf(dsc0, qwen4_px_dot8_w(w0, xf0, xf1), acc[0][t]);
                            if (v1) acc[1][t] = fmaf(dsc1, qwen4_px_dot8_w(w1, xf0, xf1), acc[1][t]);
                        }
                    }
                }
            } else {
#pragma unroll
                for (uint32_t rr = 0u; rr < R; ++rr) {
                    if (r0 + rr < row_hi) {
                        qwen4_xpose_quad_u2(q_lo[rr], sub);
#pragma unroll
                        for (uint32_t kk = 0u; kk < 4u; ++kk) {
                            const uint32_t b = kk * 8u + blk_lane;
                            const uint32_t idx8 = b * 4u + sub;
                            float w[8];
                            qwen4_px_w8(q_lo[rr].u[kk], w);
                            const float dsc = __shfl_sync(0xffffffffu, d_lo[rr], quad_base + kk);
#pragma unroll
                            for (uint32_t t = 0u; t < T_MAX; ++t) {
                                if (t < n_tok) {
                                    const float4 xf0 = sx4[t * 512u + idx8];
                                    const float4 xf1 = sx4[t * 512u + 256u + idx8];
                                    acc[rr][t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0, xf1), acc[rr][t]);
                                }
                            }
                        }
                    }
                }
            }

#pragma unroll
            for (uint32_t rr = 0u; rr < R; ++rr) {
                const uint32_t r_nxt = r0_nxt + rr;
                if (r_nxt < row_hi) {
                    const uint32_t b_ld = sub * 8u + blk_lane;
                    const size_t rb = static_cast<size_t>(r_nxt) * n_blocks;
                    q_lo[rr] = qwen4_ldg256_u2x4(&wq[rb * 4u + b_ld * 4u]);
                    d_lo[rr] = __half2float(__ldg(&w_scales[rb + b_ld]));
                }
            }

            if constexpr (R == 2u) {
                const bool v0 = (r0 < row_hi);
                const bool v1 = (r0 + 1u < row_hi);
                if (v0) qwen4_xpose_quad_u2(q_hi[0], sub);
                if (v1) qwen4_xpose_quad_u2(q_hi[1], sub);
#pragma unroll
                for (uint32_t kk = 0u; kk < 4u; ++kk) {
                    const uint32_t b = 32u + kk * 8u + blk_lane;
                    const uint32_t idx8 = b * 4u + sub;
                    float w0[8], w1[8];
                    if (v0) qwen4_px_w8(q_hi[0].u[kk], w0);
                    if (v1) qwen4_px_w8(q_hi[1].u[kk], w1);
                    const float dsc0 = v0 ? __shfl_sync(0xffffffffu, d_hi[0], quad_base + kk) : 0.0f;
                    const float dsc1 = v1 ? __shfl_sync(0xffffffffu, d_hi[1], quad_base + kk) : 0.0f;
#pragma unroll
                    for (uint32_t t = 0u; t < T_MAX; ++t) {
                        if (t < n_tok) {
                            const float4 xf0 = sx4[t * 512u + idx8];
                            const float4 xf1 = sx4[t * 512u + 256u + idx8];
                            if (v0) acc[0][t] = fmaf(dsc0, qwen4_px_dot8_w(w0, xf0, xf1), acc[0][t]);
                            if (v1) acc[1][t] = fmaf(dsc1, qwen4_px_dot8_w(w1, xf0, xf1), acc[1][t]);
                        }
                    }
                }
#pragma unroll
                for (uint32_t rr = 0u; rr < 2u; ++rr) {
                    if (r0 + rr < row_hi) {
                        qwen4_warp_xpose_reduce<T_MAX>(acc[rr], lane);
                        if (qwen4_xpose_writer<T_MAX>(lane)) {
                            const uint32_t t = qwen4_xpose_offset<T_MAX>(lane);
                            if (t < n_tok) {
                                out[static_cast<size_t>(t) * n_rows + r0 + rr] = acc[rr][0];
                            }
                        }
                    }
                }
            } else {
#pragma unroll
                for (uint32_t rr = 0u; rr < R; ++rr) {
                    if (r0 + rr < row_hi) {
                        qwen4_xpose_quad_u2(q_hi[rr], sub);
#pragma unroll
                        for (uint32_t kk = 0u; kk < 4u; ++kk) {
                            const uint32_t b = 32u + kk * 8u + blk_lane;
                            const uint32_t idx8 = b * 4u + sub;
                            float w[8];
                            qwen4_px_w8(q_hi[rr].u[kk], w);
                            const float dsc = __shfl_sync(0xffffffffu, d_hi[rr], quad_base + kk);
#pragma unroll
                            for (uint32_t t = 0u; t < T_MAX; ++t) {
                                if (t < n_tok) {
                                    const float4 xf0 = sx4[t * 512u + idx8];
                                    const float4 xf1 = sx4[t * 512u + 256u + idx8];
                                    acc[rr][t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0, xf1), acc[rr][t]);
                                }
                            }
                        }
                        qwen4_warp_xpose_reduce<T_MAX>(acc[rr], lane);
                        if (qwen4_xpose_writer<T_MAX>(lane)) {
                            const uint32_t t = qwen4_xpose_offset<T_MAX>(lane);
                            if (t < n_tok) {
                                out[static_cast<size_t>(t) * n_rows + r0 + rr] = acc[rr][0];
                            }
                        }
                    }
                }
            }
        }
    } else {
        const uint32_t r_first = row_lo + warp;
        Qwen4U32x8 q_lo = Qwen4U32x8{};
        float d_lo = 0.0f;
        if (r_first < row_hi) {
            const uint32_t b_ld = sub * 8u + blk_lane;
            const size_t rb = static_cast<size_t>(r_first) * n_blocks;
            q_lo = qwen4_ldg256_u2x4(&wq[rb * 4u + b_ld * 4u]);
            d_lo = __half2float(__ldg(&w_scales[rb + b_ld]));
        }
        LOOPY_PDL_ENTRY();

        for (uint32_t r_base = row_lo; r_base < row_hi; r_base += 16u) {
            const uint32_t r = r_base + warp;
            const bool active_row = (r < row_hi);
            const size_t rb = active_row ? (static_cast<size_t>(r) * n_blocks) : 0u;
            if (r_base != row_lo && active_row) {
                const uint32_t b_ld = sub * 8u + blk_lane;
                q_lo = qwen4_ldg256_u2x4(&wq[rb * 4u + b_ld * 4u]);
                d_lo = __half2float(__ldg(&w_scales[rb + b_ld]));
            }
            float acc[T_MAX];
#pragma unroll
            for (uint32_t t = 0u; t < T_MAX; ++t) acc[t] = 0.0f;

            for (uint32_t k0 = 0u; k0 < n_cols; k0 += 2048u) {
                for (uint32_t t = 0u; t < T_MAX; ++t) {
                    if (t < n_tok) {
                        qwen4_load_f32_split_smem_cta(
                            x + static_cast<size_t>(t) * n_cols + k0,
                            2048u,
                            sx4 + static_cast<size_t>(t) * 512u);
                    }
                }
                __syncthreads();

                const uint32_t b0 = k0 >> 5;
                if (active_row) {
                    const uint32_t b_ld_hi = b0 + 32u + sub * 8u + blk_lane;
                    Qwen4U32x8 q_hi = qwen4_ldg256_u2x4(&wq[rb * 4u + b_ld_hi * 4u]);
                    const float d_hi = __half2float(__ldg(&w_scales[rb + b_ld_hi]));

                    qwen4_xpose_quad_u2(q_lo, sub);
#pragma unroll
                    for (uint32_t kk = 0u; kk < 4u; ++kk) {
                        const uint32_t b_loc = kk * 8u + blk_lane;
                        const uint32_t idx8 = b_loc * 4u + sub;
                        float w[8];
                        qwen4_px_w8(q_lo.u[kk], w);
                        const float dsc = __shfl_sync(0xffffffffu, d_lo, quad_base + kk);
#pragma unroll
                        for (uint32_t t = 0u; t < T_MAX; ++t) {
                            if (t < n_tok) {
                                const float4 xf0 = sx4[t * 512u + idx8];
                                const float4 xf1 = sx4[t * 512u + 256u + idx8];
                                acc[t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0, xf1), acc[t]);
                            }
                        }
                    }

                    if (k0 + 2048u < n_cols) {
                        const uint32_t b_ld_nxt = b0 + 64u + sub * 8u + blk_lane;
                        q_lo = qwen4_ldg256_u2x4(&wq[rb * 4u + b_ld_nxt * 4u]);
                        d_lo = __half2float(__ldg(&w_scales[rb + b_ld_nxt]));
                    }

                    qwen4_xpose_quad_u2(q_hi, sub);
#pragma unroll
                    for (uint32_t kk = 0u; kk < 4u; ++kk) {
                        const uint32_t b_loc = 32u + kk * 8u + blk_lane;
                        const uint32_t idx8 = b_loc * 4u + sub;
                        float w[8];
                        qwen4_px_w8(q_hi.u[kk], w);
                        const float dsc = __shfl_sync(0xffffffffu, d_hi, quad_base + kk);
#pragma unroll
                        for (uint32_t t = 0u; t < T_MAX; ++t) {
                            if (t < n_tok) {
                                const float4 xf0 = sx4[t * 512u + idx8];
                                const float4 xf1 = sx4[t * 512u + 256u + idx8];
                                acc[t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0, xf1), acc[t]);
                            }
                        }
                    }
                }
                if (k0 + 2048u < n_cols) __syncthreads();
            }

            if (active_row) {
                qwen4_warp_xpose_reduce<T_MAX>(acc, lane);
                if (qwen4_xpose_writer<T_MAX>(lane)) {
                    const uint32_t t = qwen4_xpose_offset<T_MAX>(lane);
                    if (t < n_tok) {
                        out[static_cast<size_t>(t) * n_rows + r] = acc[0];
                    }
                }
            }
            if (r_base + 16u < row_hi) __syncthreads();
        }
    }
}

static bool qwen4_try_batch_x16_dense(
    cudaStream_t stream, const void* w_qs, const void* w_scales,
    uint32_t n_rows, uint32_t n_cols, const float* x, uint32_t n_tok, float* out
);

template <uint32_t T>
static void qwen4_launch_q8_0_ntok_exact_rows_t(
    cudaStream_t stream, const uint4* w_qs, const __half* w_scales,
    uint32_t n_rows, uint32_t n_cols, const float* x, uint32_t n_tok, float* out
) {
    const uint32_t n_blocks = n_cols / 32u;
    const bool px = (qwen4_px_flags() & 1) != 0;
    const bool pdl = qwen4_ntok_pdl_enabled(n_tok);
    if (n_rows <= 512u && n_blocks >= 32u) {
        if (qwen4_hclo_splitk_enabled() && px && n_tok >= 2u && n_tok <= 4u && n_cols >= 4096u && (n_cols % 2048u) == 0u) {
            const dim3 grid(n_rows, 2u);
            if (n_tok == 2u) {
                loopy_launch_pdl(qwen4_gemm_q8_0_ntok_splitk2_px_kernel<2u>, grid, 128, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
            } else if (n_tok == 3u) {
                loopy_launch_pdl(qwen4_gemm_q8_0_ntok_splitk2_px_kernel<3u>, grid, 128, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
            } else {
                loopy_launch_pdl(qwen4_gemm_q8_0_ntok_splitk2_px_kernel<4u>, grid, 128, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
            }
            return;
        }
        static const int smallm_fast = [] {
            const char* e = getenv("LOOPY_QWEN4_SMALLM_FAST");
            return (e != nullptr && e[0] != '\0') ? atoi(e) : 1;
        }();
        if constexpr (T <= 4u) {
            if (px && smallm_fast > 0 && (n_tok == 2u || n_tok == 3u) && n_cols == 8192u && qwen4_ptr32_aligned(w_qs)) {
                auto launch_sm = [&](auto ta_tag, auto ts_tag) {
                    constexpr uint32_t TA = decltype(ta_tag)::value;
                    constexpr uint32_t TS = decltype(ts_tag)::value;
                    if (smallm_fast == 1) {
                        loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_smallm_ldg256_px_kernel<2u, TA, TS, true, 256u, 3u>,
                            (n_rows + 1u) >> 1, 256, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    } else if (smallm_fast == 2) {
                        loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_smallm_ldg256_px_kernel<1u, TA, TS, true, 256u, 4u>,
                            n_rows, 256, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    } else {
                        loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_smallm_ldg256_px_kernel<2u, TA, TS, false, 512u, 2u>,
                            (n_rows + 1u) >> 1, 512, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    }
                };
                if (n_tok == 2u) {
                    launch_sm(std::integral_constant<uint32_t, 2u>{}, std::integral_constant<uint32_t, 2u>{});
                } else {
                    launch_sm(std::integral_constant<uint32_t, 4u>{}, std::integral_constant<uint32_t, 3u>{});
                }
                return;
            }
        } else {
            if (px && smallm_fast > 0 && n_tok >= 5u && n_tok <= 16u && n_cols == 8192u && qwen4_ptr32_aligned(w_qs)) {
                const size_t part_bytes = static_cast<size_t>(8u) * n_tok * n_rows * sizeof(float);
                float* partial = reinterpret_cast<float*>(qwen4_get_graph_scratch(stream, part_bytes));
                if (partial != nullptr) {
                    static const bool sm_splitk_r1 = getenv("LOOPY_QWEN4_SMALLM_SPLITK_R1") != nullptr
                        && getenv("LOOPY_QWEN4_SMALLM_SPLITK_R1")[0] == '1';
                    const dim3 grid(sm_splitk_r1 ? ((n_rows + 7u) >> 3) : ((n_rows + 15u) >> 4), 8u);
                    if (sm_splitk_r1) {
                        const size_t smem_sm = static_cast<size_t>(n_tok) * 128u * sizeof(float4);
                        if (n_tok <= 8u) {
                            loopy_launch_pdl(qwen4_gemm_q8_0_ntok_smallm_splitk_r1_px_kernel<8u>,
                                grid, 256, smem_sm, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, partial);
                        } else {
                            loopy_launch_pdl(qwen4_gemm_q8_0_ntok_smallm_splitk_r1_px_kernel<16u>,
                                grid, 256, smem_sm, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, partial);
                        }
                    } else {
                        if (n_tok <= 8u) {
                            const size_t smem_r2 = static_cast<size_t>(n_tok) * 256u * sizeof(float4);
                            loopy_launch_pdl(qwen4_gemm_q8_0_ntok_smallm_splitk_r2_px_kernel<8u>,
                                grid, 256, smem_r2, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, partial);
                        } else {
                            const size_t smem_sm = static_cast<size_t>(n_tok) * 128u * sizeof(float4);
                            loopy_launch_pdl(qwen4_gemm_q8_0_ntok_smallm_splitk_r2_px_kernel<16u>,
                                grid, 256, smem_sm, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, partial);
                        }
                    }
                    const uint32_t r_grid = (n_tok * n_rows + 255u) >> 8;
                    loopy_launch_pdl(qwen4_smallm_splitk_reduce_kernel, r_grid, 256, 0, stream,
                        partial, n_rows, n_tok, out);
                    return;
                }
            }
        }
        static const bool tsplit = getenv("LOOPY_QWEN4_EXACT_SMALLM_TSPLIT") == nullptr || getenv("LOOPY_QWEN4_EXACT_SMALLM_TSPLIT")[0] != '0';
        static const int smallm_t2_r = [] {
            const char* e = getenv("LOOPY_QWEN4_SMALLM_T2_R");
            return (e != nullptr && e[0] != '\0') ? atoi(e) : 2;
        }();
        static const int smallm_t4_r = [] {
            const char* e = getenv("LOOPY_QWEN4_SMALLM_T4_R");
            return (e != nullptr && e[0] != '\0') ? atoi(e) : 2;
        }();
        if constexpr (T <= 2u) {
            if (px && smallm_t2_r > 0 && smallm_t2_r < 8) {
                if (smallm_t2_r == 1) {
                    constexpr uint32_t R = 1u;
                    loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_small_m_rows_px_kernel<R, T, 4u>,
                        (n_rows + R - 1u) / R, 256, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                } else if (smallm_t2_r == 2) {
                    constexpr uint32_t R = 2u;
                    loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_small_m_rows_px_kernel<R, T, 4u>,
                        (n_rows + R - 1u) / R, 256, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                } else {
                    constexpr uint32_t R = 4u;
                    loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_small_m_rows_px_kernel<R, T, 2u>,
                        (n_rows + R - 1u) / R, 256, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                }
                return;
            }
        }
        if constexpr (T == 4u) {
            if (px && smallm_t4_r > 0 && smallm_t4_r < 8) {
                if (smallm_t4_r <= 2) {
                    constexpr uint32_t R = 2u;
                    loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_small_m_rows_px_kernel<R, T, 4u>,
                        (n_rows + R - 1u) / R, 256, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                } else {
                    constexpr uint32_t R = 4u;
                    loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_small_m_rows_px_kernel<R, T, 2u>,
                        (n_rows + R - 1u) / R, 256, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                }
                return;
            }
        }
        if (tsplit) {
            constexpr uint32_t R = 8u;
            constexpr uint32_t TC = (T < 4u) ? T : 4u;
            const dim3 grid((n_rows + R - 1u) / R, (n_tok + TC - 1u) / TC);
            loopy_launch_pdl_if(pdl, px ? qwen4_gemm_q8_0_ntok_exact_small_m_rows_px_kernel<R, TC, 0u> : qwen4_gemm_q8_0_ntok_exact_small_m_rows_kernel<R, TC>,
                grid, 256, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
            return;
        }
        constexpr uint32_t R = 4u;
        loopy_launch_pdl_if(pdl, px ? qwen4_gemm_q8_0_ntok_exact_small_m_rows_px_kernel<R, T, 0u> : qwen4_gemm_q8_0_ntok_exact_small_m_rows_kernel<R, T>,
            (n_rows + R - 1u) / R, 256, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
        return;
    }
    static const bool smem_on = getenv("LOOPY_QWEN4_EXACT_ROWS_SMEM") == nullptr || getenv("LOOPY_QWEN4_EXACT_ROWS_SMEM")[0] != '0';
    static const uint32_t smem_w = [] {
        const char* v = getenv("LOOPY_QWEN4_EXACT_ROWS_SMEM_W");
        const int w = v ? atoi(v) : 8;
        return (w == 4 || w == 8) ? static_cast<uint32_t>(w) : 8u;
    }();
    static const int rows_t2_mode = [] {
        const char* v = getenv("LOOPY_QWEN4_ROWS_T2_MODE");
        return (v != nullptr && v[0] != '\0') ? atoi(v) : 0;
    }();
    if (smem_on) {
        const int dense_v2 = qwen4_dense_v2_mode();
        const int pipe_mode = qwen4_dense_pipe_mode();
        static const int fullx_mode = [] {
            const char* e = getenv("LOOPY_QWEN4_DENSE_FULLX");
            return (e != nullptr && e[0] != '\0') ? atoi(e) : 2;
        }();
        static const bool fullx_4096 = getenv("LOOPY_QWEN4_DENSE_FULLX_4096") == nullptr
            || getenv("LOOPY_QWEN4_DENSE_FULLX_4096")[0] != '0';
        static const bool fullx_t4 = getenv("LOOPY_QWEN4_DENSE_FULLX_T4") == nullptr
            || getenv("LOOPY_QWEN4_DENSE_FULLX_T4")[0] != '0';
        if constexpr (T > 4u) {
            static const int batch_x16_env = [] {
                const char* e = getenv("LOOPY_QWEN4_BATCH_X16");
                return (e != nullptr && e[0] != '\0') ? atoi(e) : 0;
            }();
            if (g_qwen4_batch_x16 && batch_x16_env > 0
                && qwen4_try_batch_x16_dense(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out)) {
                return;
            }
            if (px && dense_v2 > 0 && fullx_mode > 0 && n_tok >= 5u && n_tok <= 8u
                && qwen4_ptr32_aligned(w_qs) && (n_cols % 2048u) == 0u
                && (n_cols == 2048u || fullx_4096)) {
                const size_t fullx_smem = static_cast<size_t>(n_tok) * 2048u * sizeof(float);
                if (g_qwen4_fullx_smem_limit.load(std::memory_order_acquire) < 0 && !qwen4_is_stream_capturing(stream)) {
                    qwen4_batch_smem_init_attrs();
                }
                const int fullx_lim = g_qwen4_fullx_smem_limit.load(std::memory_order_acquire);
                const int avail = (fullx_lim >= 0) ? fullx_lim : (48 * 1024);
                if (static_cast<size_t>(avail) >= fullx_smem) {
                    const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
                    if (n_cols == 2048u) {
                        const bool use_r2 = (fullx_mode == 3) || (fullx_mode == 1 && n_rows > 4096u);
                        if (use_r2) {
                            loopy_launch_pdl(qwen4_gemm_q8_0_ntok_fullx_px_kernel<2u, 8u, false>,
                                n_sm, 512, fullx_smem, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                        } else {
                            loopy_launch_pdl(qwen4_gemm_q8_0_ntok_fullx_px_kernel<1u, 8u, false>,
                                n_sm, 512, fullx_smem, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                        }
                    } else {
                        loopy_launch_pdl(qwen4_gemm_q8_0_ntok_fullx_px_kernel<1u, 8u, true>,
                            n_sm, 512, fullx_smem, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    }
                    return;
                }
            }
            if (px && dense_v2 > 0 && n_tok >= 5u && n_tok <= 16u && qwen4_ptr32_aligned(w_qs) && (n_cols & 511u) == 0u) {
                const size_t kc_smem = static_cast<size_t>(n_tok) * 512u * sizeof(float);
                static const bool use_r1w8 = getenv("LOOPY_QWEN4_DENSE_KC_R1W8") == nullptr || getenv("LOOPY_QWEN4_DENSE_KC_R1W8")[0] != '0';
                static const bool use_dbuf = getenv("LOOPY_QWEN4_DENSE_KC_DBUF") == nullptr || getenv("LOOPY_QWEN4_DENSE_KC_DBUF")[0] != '0';
                if (kc_smem <= 48u * 1024u) {
                    const bool dbuf = use_dbuf && (2u * kc_smem <= 48u * 1024u);
                    const size_t launch_smem = dbuf ? (2u * kc_smem) : kc_smem;
                    auto launch_kc = [&](auto k8d, auto k8s, auto k16d, auto k16s, uint32_t grid) {
                        if (n_tok <= 8u) {
                            loopy_launch_pdl(dbuf ? k8d : k8s, grid, 256, launch_smem, stream,
                                w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                        } else {
                            loopy_launch_pdl(dbuf ? k16d : k16s, grid, 256, launch_smem, stream,
                                w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                        }
                    };
                    if (use_r1w8 && n_rows <= 2048u) {
                        launch_kc(
                            qwen4_gemm_q8_0_ntok_kc_r1_w8_px_kernel<8u, true>,
                            qwen4_gemm_q8_0_ntok_kc_r1_w8_px_kernel<8u, false>,
                            qwen4_gemm_q8_0_ntok_kc_r1_w8_px_kernel<16u, true>,
                            qwen4_gemm_q8_0_ntok_kc_r1_w8_px_kernel<16u, false>,
                            (n_rows + 7u) >> 3);
                    } else {
                        launch_kc(
                            qwen4_gemm_q8_0_ntok_kc_r2_px_kernel<8u, true>,
                            qwen4_gemm_q8_0_ntok_kc_r2_px_kernel<8u, false>,
                            qwen4_gemm_q8_0_ntok_kc_r2_px_kernel<16u, true>,
                            qwen4_gemm_q8_0_ntok_kc_r2_px_kernel<16u, false>,
                            (n_rows + 15u) >> 4);
                    }
                    return;
                }
            }
        }
        if constexpr (T == 2u || T == 4u) {
            const uint32_t tc = (T == 2u) ? 2u : (n_tok < 4u ? n_tok : 4u);
            if (px && dense_v2 > 0 && fullx_t4 && fullx_mode > 0 && qwen4_ptr32_aligned(w_qs)
                && (n_cols % 2048u) == 0u && (n_cols == 2048u || fullx_4096)) {
                const size_t fullx_smem = static_cast<size_t>(n_tok) * 2048u * sizeof(float);
                if (g_qwen4_fullx_smem_limit.load(std::memory_order_acquire) < 0 && !qwen4_is_stream_capturing(stream)) {
                    qwen4_batch_smem_init_attrs();
                }
                const int fullx_lim = g_qwen4_fullx_smem_limit.load(std::memory_order_acquire);
                const int avail = (fullx_lim >= 0) ? fullx_lim : (48 * 1024);
                if (static_cast<size_t>(avail) >= fullx_smem) {
                    const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
                    if (n_cols == 2048u) {
                        loopy_launch_pdl(qwen4_gemm_q8_0_ntok_fullx_px_kernel<1u, T, false>,
                            n_sm, 512, fullx_smem, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    } else {
                        loopy_launch_pdl(qwen4_gemm_q8_0_ntok_fullx_px_kernel<1u, T, true>,
                            n_sm, 512, fullx_smem, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    }
                    return;
                }
            }
            if (px && dense_v2 > 0 && qwen4_ptr32_aligned(w_qs) && (n_cols & 255u) == 0u
                && static_cast<size_t>(tc) * n_cols * sizeof(float) <= 49152u) {
                const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
                const size_t smem_need = static_cast<size_t>(tc) * n_cols * sizeof(float);
                if (n_rows < 8192u) {
                    if (dense_v2 == 1) {
                        const uint32_t max_waves = (smem_need > 32768u) ? (n_sm * 2u) : (n_sm * 3u);
                        const uint32_t grid = qwen4_min_u32((n_rows + 3u) >> 2, max_waves);
                        qwen4_launch_dense_lowreg<1u, T, 128u>(stream, pdl, grid, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    } else if (dense_v2 == 2) {
                        const uint32_t grid = qwen4_min_u32((n_rows + 15u) >> 4, 128u);
                        qwen4_launch_dense_pipe<1u, T, 512u>(stream, pdl, grid, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    } else if (dense_v2 == 3) {
                        const uint32_t grid = (T == 2u)
                            ? ((n_rows + 3u) >> 2)
                            : qwen4_min_u32((n_rows + 3u) >> 2, n_sm * 2u);
                        qwen4_launch_dense_lowreg<1u, T, 128u>(stream, pdl, grid, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    } else if (dense_v2 == 4) {
                        const uint32_t grid = qwen4_min_u32((n_rows + 3u) >> 2, n_sm * 2u);
                        qwen4_launch_dense_lowreg<1u, T, 128u>(stream, pdl, grid, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    } else if (dense_v2 == 7) {
                        const uint32_t grid = qwen4_min_u32((n_rows + 7u) >> 3, 256u);
                        qwen4_launch_dense_pipe<1u, T, 256u>(stream, pdl, grid, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    } else if (dense_v2 == 8) {
                        const uint32_t grid = qwen4_min_u32((n_rows + 11u) / 12u, 171u);
                        qwen4_launch_dense_lowreg<1u, T, 384u>(stream, pdl, grid, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    } else {
                        const uint32_t grid = qwen4_min_u32((n_rows + 7u) >> 3, 256u);
                        qwen4_launch_dense_lowreg<1u, T, 256u>(stream, pdl, grid, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    }
                    return;
                } else if (n_rows == 12288u) {
                    if (dense_v2 == 1) {
                        const uint32_t grid = qwen4_min_u32((n_rows + 3u) >> 2, n_sm * 3u);
                        qwen4_launch_dense_lowreg<1u, T, 128u>(stream, pdl, grid, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    } else if (dense_v2 == 2 || dense_v2 >= 6) {
                        const uint32_t grid = qwen4_min_u32((n_rows + 7u) >> 3, n_sm * 3u);
                        qwen4_launch_dense_lowreg<1u, T, 256u>(stream, pdl, grid, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    } else if (dense_v2 == 3) {
                        const uint32_t grid = qwen4_min_u32((n_rows + 3u) >> 2, n_sm * 3u);
                        qwen4_launch_dense_lowreg<1u, T, 128u>(stream, pdl, grid, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    } else if (dense_v2 == 4) {
                        if constexpr (T == 2u) {
                            const uint32_t grid = qwen4_min_u32((n_rows + 15u) >> 4, n_sm * 3u);
                            qwen4_launch_dense_pipe<1u, T, 512u>(stream, pdl, grid, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                        } else {
                            const uint32_t grid = qwen4_min_u32((n_rows + 7u) >> 3, n_sm * 2u);
                            qwen4_launch_dense_pipe<1u, T, 256u>(stream, pdl, grid, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                        }
                    } else {
                        const uint32_t grid = qwen4_min_u32((n_rows + 7u) >> 3, n_sm * 2u);
                        qwen4_launch_dense_lowreg<1u, T, 256u>(stream, pdl, grid, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    }
                    return;
                } else {
                    if (dense_v2 == 1) {
                        const uint32_t grid = qwen4_min_u32((n_rows + 3u) >> 2, n_sm * 3u);
                        qwen4_launch_dense_lowreg<1u, T, 128u>(stream, pdl, grid, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                        return;
                    } else if (dense_v2 == 5) {
                        const uint32_t grid = qwen4_min_u32((n_rows + 7u) >> 3, n_sm * 2u);
                        qwen4_launch_dense_lowreg<1u, T, 256u>(stream, pdl, grid, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                        return;
                    } else if (dense_v2 >= 6) {
                        const uint32_t grid = qwen4_min_u32((n_rows + 7u) >> 3, n_sm * 3u);
                        qwen4_launch_dense_lowreg<1u, T, 256u>(stream, pdl, grid, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                        return;
                    }
                    // dense_v2 == 2, 3, 4 fall through to exact_rows_smem_px for n_rows == 9216u.
                }
            } else if (px && pipe_mode > 0 && qwen4_ptr32_aligned(w_qs) && (n_cols & 255u) == 0u
                && static_cast<size_t>(tc) * n_cols * sizeof(float) <= 49152u) {
                const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
                if (n_rows >= 8192u) {
                    if (pipe_mode == 2) {
                        const uint32_t grid = qwen4_min_u32((n_rows + 15u) >> 4, n_sm * 3u);
                        qwen4_launch_dense_pipe<1u, T, 512u>(stream, pdl, grid, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    } else if (pipe_mode == 3) {
                        const uint32_t grid = qwen4_min_u32((n_rows + 31u) >> 5, n_sm * 2u);
                        qwen4_launch_dense_pipe<2u, T, 512u>(stream, pdl, grid, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    } else if (pipe_mode == 5) {
                        const uint32_t grid = qwen4_min_u32((n_rows + 7u) >> 3, n_sm * 2u);
                        qwen4_launch_dense_pipe<1u, T, 256u>(stream, pdl, grid, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    } else {
                        const uint32_t grid = qwen4_min_u32((n_rows + 7u) >> 3, n_sm * 3u);
                        qwen4_launch_dense_pipe<1u, T, 256u>(stream, pdl, grid, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    }
                    return;
                } else if (pipe_mode != 4) {
                    if (pipe_mode == 1) {
                        const uint32_t grid = qwen4_min_u32((n_rows + 15u) >> 4, 128u);
                        qwen4_launch_dense_pipe<2u, T, 256u>(stream, pdl, grid, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    } else if (pipe_mode == 3) {
                        const uint32_t grid = qwen4_min_u32((n_rows + 15u) >> 4, 128u);
                        qwen4_launch_dense_pipe<1u, T, 512u>(stream, pdl, grid, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    } else {
                        const uint32_t grid = qwen4_min_u32((n_rows + 7u) >> 3, n_sm);
                        qwen4_launch_dense_pipe<1u, T, 256u>(stream, pdl, grid, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    }
                    return;
                }
            }
        }
        const int ldg256_mode = qwen4_dense_ldg256_mode();
        if constexpr (T == 2u || T == 4u) {
            if (px && ldg256_mode > 0 && (T == 2u || n_tok == 3u) && qwen4_ptr32_aligned(w_qs) && (n_cols & 255u) == 0u) {
                constexpr uint32_t TS = (T == 2u) ? 2u : 3u;
                const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
                if (n_rows >= 8192u) {
                    if (ldg256_mode == 2) {
                        const uint32_t grid = qwen4_min_u32((n_rows + 3u) >> 2, n_sm * 6u);
                        qwen4_launch_dense_ldg256_px<1u, T, TS, 128u>(stream, pdl, grid, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    } else if (ldg256_mode == 3) {
                        const uint32_t grid = qwen4_min_u32((n_rows + 15u) >> 4, n_sm * 3u);
                        qwen4_launch_dense_ldg256_px<2u, T, TS, 256u>(stream, pdl, grid, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    } else {
                        qwen4_launch_dense_ldg256_px<2u, T, TS, 128u>(stream, pdl, (n_rows + 7u) >> 3, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    }
                } else {
                    if (ldg256_mode == 2) {
                        const uint32_t grid = qwen4_min_u32((n_rows + 7u) >> 3, n_sm * 2u);
                        qwen4_launch_dense_ldg256_px<2u, T, TS, 128u>(stream, pdl, grid, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    } else if (ldg256_mode == 3) {
                        const uint32_t grid = qwen4_min_u32((n_rows + 3u) >> 2, n_sm * 3u);
                        qwen4_launch_dense_ldg256_px<1u, T, TS, 128u>(stream, pdl, grid, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    } else {
                        qwen4_launch_dense_ldg256_px<1u, T, TS, 128u>(stream, pdl, (n_rows + 3u) >> 2, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    }
                }
                return;
            }
        }
        static const int v2_mode = [] {
            const char* v = getenv("LOOPY_QWEN4_EXACT_ROWS_V2");
            return (v != nullptr && v[0] != '\0') ? atoi(v) : 0;
        }();
        if constexpr (T == 2u || T == 4u) {
            if (px && v2_mode > 0 && (T == 2u || n_tok == 3u)) {
                constexpr uint32_t TS = (T == 2u) ? 2u : 3u;
                if (n_rows == 2048u) {
                    if (v2_mode == 1) {
                        qwen4_launch_rows_v2_px<1u, T, 1u, TS, 192u>(
                            stream, pdl, (n_rows + 5u) / 6u, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    } else if (v2_mode == 2) {
                        qwen4_launch_rows_v2_px<1u, T, 1u, TS, 128u>(
                            stream, pdl, (n_rows + 3u) >> 2, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    } else {
                        qwen4_launch_rows_v2_px<1u, T, 1u, TS, 256u>(
                            stream, pdl, (n_rows + 7u) >> 3, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    }
                    return;
                }
                if (n_rows >= 8192u) {
                    if (v2_mode == 3) {
                        qwen4_launch_rows_v2_px<2u, T, 0u, TS, 256u>(
                            stream, pdl, (n_rows + 15u) >> 4, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    } else {
                        qwen4_launch_rows_v2_px<4u, T, 0u, TS, 128u>(
                            stream, pdl, (n_rows + 15u) >> 4, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    }
                    return;
                }
                if (smem_w == 4u) {
                    qwen4_launch_rows_v2_px<2u, T, 0u, TS, 128u>(
                        stream, pdl, (n_rows + 7u) >> 3, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                } else {
                    qwen4_launch_rows_v2_px<2u, T, 0u, TS, 256u>(
                        stream, pdl, (n_rows + 15u) >> 4, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                }
                return;
            }
        }
        if constexpr (T <= 2u) {
            if (px && rows_t2_mode > 0) {
                if (n_rows >= 8192u) {
                    if (rows_t2_mode == 2) {
                        // Mode 2: 1-wave 510-CTA (6 warps for 9216, 8 warps otherwise), R=1, NPF=4
                        constexpr uint32_t R = 1u;
                        const uint32_t threads = (n_rows == 9216u) ? 192u : 256u;
                        const uint32_t rpc = (threads >> 5) * R;
                        const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
                        uint32_t grid = qwen4_min_u32((n_rows + rpc - 1u) / rpc, n_sm * 3u);
                        if (qwen4_wave_tune_enabled()) grid = qwen4_wave_tune_grid(grid, n_sm);
                        qwen4_launch_rows_smem_px_kc<R, T>(stream, pdl, grid, threads, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    } else if (rows_t2_mode == 3) {
                        // Mode 3: 4 warps x R=2 (rpc=8 -> 1024/1536 CTAs), tight static SMEM
                        constexpr uint32_t R = 2u;
                        const uint32_t rpc = 4u * R;
                        const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
                        uint32_t grid = (n_rows + rpc - 1u) / rpc;
                        if (qwen4_wave_tune_enabled()) grid = qwen4_wave_tune_grid(grid, n_sm);
                        qwen4_launch_rows_smem_px_kc<R, T>(stream, pdl, grid, 128, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    } else {
                        // Mode 1: 8 warps x R=4 (rpc=32), tight static SMEM (16 KB when K<=2048)
                        constexpr uint32_t R = 4u;
                        const uint32_t rpc = 8u * R;
                        const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
                        uint32_t grid = (n_rows + rpc - 1u) / rpc;
                        if (qwen4_wave_tune_enabled()) grid = qwen4_wave_tune_grid(grid, n_sm);
                        qwen4_launch_rows_smem_px_kc<R, T>(stream, pdl, grid, 256, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                    }
                } else {
                    // n_rows <= 4096 (e.g. ssm_out / attn_output 2048x4096)
                    // 4 warps x R=1 (rpc=4 -> 512 CTAs -> wave-tuned to 510, KC=2048 -> 16 KiB SMEM)
                    constexpr uint32_t R = 1u;
                    const uint32_t rpc = 4u * R;
                    const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
                    uint32_t grid = (n_rows + rpc - 1u) / rpc;
                    if (qwen4_wave_tune_enabled()) grid = qwen4_wave_tune_grid(grid, n_sm);
                    qwen4_launch_rows_smem_px_kc<R, T>(stream, pdl, grid, 128, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                }
                return;
            }
        }
        static const bool tsplit = getenv("LOOPY_QWEN4_EXACT_ROWS_TSPLIT") == nullptr || getenv("LOOPY_QWEN4_EXACT_ROWS_TSPLIT")[0] != '0';
        static const int t16_r = [] {
            const char* v = getenv("LOOPY_QWEN4_T16_ROWS_R");
            return (v != nullptr && v[0] != '\0') ? atoi(v) : 4;
        }();
        const uint32_t threads = smem_w * 32u;
        if (n_rows >= 8192u) {
            if (tsplit && T > 8u && n_tok > 8u && t16_r > 0) {
                if (t16_r == 4) {
                    constexpr uint32_t R = 4u;
                    const uint32_t rpc = smem_w * R;
                    const dim3 grid((n_rows + rpc - 1u) / rpc, (n_tok + 7u) / 8u);
                    loopy_launch_pdl_if(pdl, px ? qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<R, 8u> : qwen4_gemm_q8_0_ntok_exact_rows_smem_kernel<R, 8u>,
                        grid, threads, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                } else {
                    constexpr uint32_t R = 2u;
                    const uint32_t rpc = smem_w * R;
                    const dim3 grid((n_rows + rpc - 1u) / rpc, (n_tok + 7u) / 8u);
                    loopy_launch_pdl_if(pdl, px ? qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<R, 8u> : qwen4_gemm_q8_0_ntok_exact_rows_smem_kernel<R, 8u>,
                        grid, threads, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                }
            } else {
                const int qkv_mode = qwen4_qkv_wave_mode();
                if constexpr (T <= 4u) {
                    if (px && qkv_mode > 0 && n_cols == 2048u && (n_tok == 2u || n_tok == 3u)) {
                        const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
                        const uint32_t grid = (qkv_mode == 3) ? (n_sm * 4u) : (n_sm * 3u);
                        const uint32_t thr = (qkv_mode == 2) ? 256u
                            : ((qkv_mode == 5) ? ((n_rows == 9216u) ? 192u : 256u)
                            : ((qkv_mode == 6) ? 192u : 128u));
                        const bool use_r2 = (qkv_mode == 4 || qkv_mode == 6);
                        if constexpr (T == 2u) {
                            if (use_r2) {
                                loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<2u, 2u, 2048u, 2u, 2u>,
                                    grid, thr, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                            } else {
                                loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<1u, 2u, 2048u, 2u, 2u>,
                                    grid, thr, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                            }
                        } else if constexpr (T == 4u) {
                            if (n_tok == 3u) {
                                if (use_r2) {
                                    loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<2u, 4u, 2048u, 2u, 3u>,
                                        grid, thr, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                                } else {
                                    loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<1u, 4u, 2048u, 2u, 3u>,
                                        grid, thr, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                                }
                            } else {
                                constexpr uint32_t R = 4u;
                                const uint32_t rpc = smem_w * R;
                                const uint32_t g = (n_rows + rpc - 1u) / rpc;
                                loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<R, 4u>,
                                    g, threads, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                            }
                        }
                        return;
                    }
                }
                constexpr uint32_t R = 4u;
                const uint32_t rpc = smem_w * R;
                const uint32_t grid = (n_rows + rpc - 1u) / rpc;
                if constexpr (T <= 4u) {
                    if (px && qwen4_tight_smem_enabled()) {
                        qwen4_launch_rows_smem_px_tight<R, T>(stream, pdl, grid, threads, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                        return;
                    }
                }
                loopy_launch_pdl_if(pdl, px ? qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<R, T> : qwen4_gemm_q8_0_ntok_exact_rows_smem_kernel<R, T>,
                    grid, threads, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
            }
        } else {
            if (tsplit && T > 8u && n_tok > 8u) {
                constexpr uint32_t R = 2u;
                const uint32_t rpc = smem_w * R;
                const dim3 grid((n_rows + rpc - 1u) / rpc, (n_tok + 7u) / 8u);
                loopy_launch_pdl_if(pdl, px ? qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<R, 8u> : qwen4_gemm_q8_0_ntok_exact_rows_smem_kernel<R, 8u>,
                    grid, threads, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
            } else {
                const int out_mode = qwen4_out_wave_mode();
                if constexpr (T <= 4u) {
                    if (px && out_mode > 0 && n_rows == 2048u && n_cols == 4096u && (n_tok == 2u || n_tok == 3u)) {
                        const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
                        if constexpr (T == 2u) {
                            if (out_mode == 1) {
                                loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<1u, 2u, 2048u, 2u, 2u>,
                                    512u, 128u, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                            } else {
                                const uint32_t grid = (out_mode == 2) ? 512u
                                    : ((out_mode == 3) ? (n_sm * 2u)
                                    : ((out_mode == 4) ? n_sm : (n_sm * 3u)));
                                const uint32_t thr = (out_mode == 4) ? 256u : 128u;
                                loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<1u, 2u, 4096u, 2u, 2u>,
                                    grid, thr, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                            }
                        } else if constexpr (T == 4u) {
                            if (n_tok == 3u) {
                                if (out_mode == 1 || out_mode == 2) {
                                    loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<1u, 4u, 2048u, 2u, 3u>,
                                        512u, 128u, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                                } else {
                                    const uint32_t grid = (out_mode == 4) ? n_sm : (n_sm * 2u);
                                    const uint32_t thr = (out_mode == 4) ? 256u : 128u;
                                    loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<1u, 4u, 4096u, 2u, 3u>,
                                        grid, thr, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                                }
                            } else {
                                constexpr uint32_t R = 2u;
                                const uint32_t rpc = smem_w * R;
                                const uint32_t g = (n_rows + rpc - 1u) / rpc;
                                loopy_launch_pdl_if(pdl, qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<R, 4u>,
                                    g, threads, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                            }
                        }
                        return;
                    }
                }
                constexpr uint32_t R = 2u;
                const uint32_t rpc = smem_w * R;
                const uint32_t grid = (n_rows + rpc - 1u) / rpc;
                if constexpr (T <= 4u) {
                    if (px && qwen4_tight_smem_enabled()) {
                        qwen4_launch_rows_smem_px_tight<R, T>(stream, pdl, grid, threads, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
                        return;
                    }
                }
                loopy_launch_pdl_if(pdl, px ? qwen4_gemm_q8_0_ntok_exact_rows_smem_px_kernel<R, T> : qwen4_gemm_q8_0_ntok_exact_rows_smem_kernel<R, T>,
                    grid, threads, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
            }
        }
        return;
    }
    // 4 warps per CTA. Fewer rows per warp on narrow matrices keeps enough warps in flight.
    if (n_rows >= 8192u) {
        constexpr uint32_t R = 4u;
        const uint32_t warps = (n_rows + R - 1u) / R;
        loopy_launch_pdl_if(pdl, px ? qwen4_gemm_q8_0_ntok_exact_rows_px_kernel<R, T> : qwen4_gemm_q8_0_ntok_exact_rows_kernel<R, T>,
            (warps + 3u) / 4u, 128, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    } else {
        constexpr uint32_t R = 2u;
        const uint32_t warps = (n_rows + R - 1u) / R;
        loopy_launch_pdl_if(pdl, px ? qwen4_gemm_q8_0_ntok_exact_rows_px_kernel<R, T> : qwen4_gemm_q8_0_ntok_exact_rows_kernel<R, T>,
            (warps + 3u) / 4u, 128, 0, stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    }
}

// Returns true if the row-blocked exact kernels handle this shape (the shapes whose 1-token
// GEMV is the small-M kernel or the LANE_W=32 kernel: SMEM staged, or with px any K, since
// the PX GEMV reads the same f32 x from SMEM or global memory).
static bool qwen4_launch_q8_0_ntok_exact_rows(
    cudaStream_t stream, const uint4* w_qs, const __half* w_scales,
    uint32_t n_rows, uint32_t n_cols, const float* x, uint32_t n_tok, float* out
) {
    if (!qwen4_exact_rows_gemm_enabled() || n_tok < qwen4_exact_rows_min_tok() || n_tok > 16u
        || (n_cols % 32u) != 0u) {
        return false;
    }
    const uint32_t n_blocks = n_cols / 32u;
    const bool small_m = n_rows <= 512u && n_blocks >= 32u;
    const bool px = (qwen4_px_flags() & 1) != 0;
    if (!small_m && (n_blocks < 8u || (!px && n_cols > QWEN4_SMEM_MAX_HALFS))) return false;
    if (n_tok <= 2u && qwen4_exact_rows_t2_enabled()) {
        qwen4_launch_q8_0_ntok_exact_rows_t<2u>(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    } else if (n_tok <= 4u) {
        qwen4_launch_q8_0_ntok_exact_rows_t<4u>(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    } else if (n_tok <= 8u) {
        qwen4_launch_q8_0_ntok_exact_rows_t<8u>(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    } else {
        qwen4_launch_q8_0_ntok_exact_rows_t<16u>(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    }
    return true;
}

static void qwen4_launch_q8_0_ntok_exact(
    cudaStream_t stream, const uint4* w_qs, const __half* w_scales,
    uint32_t n_rows, uint32_t n_cols, const float* x, uint32_t n_tok, float* out
) {
    if (qwen4_launch_q8_0_ntok_exact_rows(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out)) {
        return;
    }
    if (n_tok <= 2u) {
        qwen4_launch_q8_0_ntok_exact_tc<2u>(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    } else if (n_tok <= 4u) {
        qwen4_launch_q8_0_ntok_exact_tc<4u>(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    } else {
        qwen4_launch_q8_0_ntok_exact_tc<8u>(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
    }
}

// Q8_0 GEMM for n_tok = 2..16 (decode batches, MTP verify), memory-bound on the weights.
// CTA = 16 rows x 4 warps; each warp streams its own quarter of K straight from global memory
// (no smem staging, no __syncthreads in the loop), dequantizes to f16 in registers and runs
// mma.m16n8k16. A 64-byte span of K is split as 16 bytes per thread; A and B use the same
// in-span permutation of k, which leaves every dot product unchanged.
// Requires n_cols % 64 == 0. NT = number of 8-token tiles (1 or 2).
template <int NT>
__global__ void __launch_bounds__(128) qwen4_gemm_q8_0_ntok_v2_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    __shared__ float red[4][16][NT * 8 + 1];
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t row0 = blockIdx.x * 16u;
    const uint32_t ra = row0 + g;
    const uint32_t rb = ra + 8u;
    const bool va = ra < n_rows;
    const bool vb = rb < n_rows;
    const uint32_t nb = n_cols / 32u;
    const uint32_t n_span = n_cols / 64u;
    const uint32_t u4_per_row = n_cols / 16u;
    const uint4* wa = w_qs + static_cast<size_t>(va ? ra : 0u) * u4_per_row;
    const uint4* wb = w_qs + static_cast<size_t>(vb ? rb : 0u) * u4_per_row;
    const __half* sa = w_scales + static_cast<size_t>(va ? ra : 0u) * nb;
    const __half* sb = w_scales + static_cast<size_t>(vb ? rb : 0u) * nb;

    const float4* xt[NT];
    bool vt[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const uint32_t tok = static_cast<uint32_t>(nt) * 8u + g;
        vt[nt] = tok < n_tok;
        xt[nt] = reinterpret_cast<const float4*>(x + static_cast<size_t>(vt[nt] ? tok : 0u) * n_cols);
    }

    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

#pragma unroll 2
    for (uint32_t s = warp; s < n_span; s += 4u) {
        const uint4 qa = va ? __ldg(&wa[s * 4u + tig]) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 qb = vb ? __ldg(&wb[s * 4u + tig]) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t blk = s * 2u + (tig >> 1);
        const __half2 da = __half2half2(va ? __ldg(&sa[blk]) : __float2half_rn(0.0f));
        const __half2 db = __half2half2(vb ? __ldg(&sb[blk]) : __float2half_rn(0.0f));
        const uint32_t qa_w[4] = {qa.x, qa.y, qa.z, qa.w};
        const uint32_t qb_w[4] = {qb.x, qb.y, qb.z, qb.w};

        uint32_t xb[NT][8];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                const float4 f = vt[nt] ? loopy_ld_act(&xt[nt][(s * 64u + tig * 16u) / 4u + i]) : make_float4(0.f, 0.f, 0.f, 0.f);
                Half2U32 lo, hi;
                lo.h2 = __floats2half2_rn(f.x, f.y);
                hi.h2 = __floats2half2_rn(f.z, f.w);
                xb[nt][2u * i] = lo.u32;
                xb[nt][2u * i + 1u] = hi.u32;
            }
        }

#pragma unroll
        for (uint32_t m = 0; m < 4u; ++m) {
            const uint32_t a0 = qwen4_s8x2_to_h2_u32_scaled(static_cast<uint16_t>(qa_w[m] & 0xFFFFu), da);
            const uint32_t a2 = qwen4_s8x2_to_h2_u32_scaled(static_cast<uint16_t>(qa_w[m] >> 16), da);
            const uint32_t a1 = qwen4_s8x2_to_h2_u32_scaled(static_cast<uint16_t>(qb_w[m] & 0xFFFFu), db);
            const uint32_t a3 = qwen4_s8x2_to_h2_u32_scaled(static_cast<uint16_t>(qb_w[m] >> 16), db);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                qwen4_mma_m16n8k16_f32(
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                    a0, a1, a2, a3,
                    xb[nt][2u * m], xb[nt][2u * m + 1u],
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]
                );
            }
        }
    }

#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const uint32_t tc = static_cast<uint32_t>(nt) * 8u + tig * 2u;
        red[warp][g][tc] = acc[nt][0];
        red[warp][g][tc + 1u] = acc[nt][1];
        red[warp][g + 8u][tc] = acc[nt][2];
        red[warp][g + 8u][tc + 1u] = acc[nt][3];
    }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < 16u * NT * 8u; i += blockDim.x) {
        const uint32_t r = i / (NT * 8u);
        const uint32_t t = i - r * (NT * 8u);
        const uint32_t gr = row0 + r;
        if (gr < n_rows && t < n_tok) {
            out[static_cast<size_t>(t) * n_rows + gr] = red[0][r][t] + red[1][r][t] + red[2][r][t] + red[3][r][t];
        }
    }
}

// Hardware Tensor Core (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32) Q8_0 GEMM for n_tok = 2..16!
// 100% CUDA-Graph-safe, 4 warps Split-K on 16 rows/CTA (128 threads, 1 uint4 LDG.E.128 per thread!),
// reads weights ONCE across ALL n_tok <= 16 tokens (NT_CNT=1 for n_tok<=8, NT_CNT=2 for n_tok=9..16).
template <int NT_CNT>
__global__ void qwen4_gemm_q8_0_mma_kernel(
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    __shared__ uint4 smem_w_qs[4][16][2];
    __shared__ __half smem_w_d[4][16];
    __shared__ union {
        uint32_t x[4][NT_CNT * 8][20]; // stride 20 uint32s -> 0 SMEM bank conflicts across gid=0..7!
        float red[4][16][NT_CNT * 8];
    } smem;

    const uint32_t row_base = blockIdx.x * 16u;
    if (row_base >= n_rows) return;

    const uint32_t n_blocks = n_cols / 32u;
    const uint32_t cols4 = n_cols >> 2;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gid = lane >> 2;
    const uint32_t tig = lane & 3u;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc[NT_CNT][4];
#pragma unroll
    for (int nt = 0; nt < NT_CNT; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    // 128 threads load 4 blocks x 16 rows x 2 uint4s = 128 uint4s (1 LDG.E.128 per thread!).
    const uint32_t w_bk = threadIdx.x >> 5;          // 0..3
    const uint32_t w_rloc = (threadIdx.x >> 1) & 15u; // 0..15
    const uint32_t w_u4i = threadIdx.x & 1u;          // 0..1
    const uint32_t w_grow = row_base + w_rloc;

    const uint32_t total_x_f4 = (NT_CNT * 8u) * 32u; // (8 or 16) tokens x 4 blocks x 8 float4s

    for (uint32_t b_base = 0u; b_base < n_blocks; b_base += 4u) {
        const uint32_t g_blk = b_base + w_bk;
        if (w_grow < n_rows && g_blk < n_blocks) {
            const size_t bi = static_cast<size_t>(w_grow) * n_blocks + g_blk;
            smem_w_qs[w_bk][w_rloc][w_u4i] = __ldg(&w_qs[bi * 2u + w_u4i]);
            if (w_u4i == 0u) {
                smem_w_d[w_bk][w_rloc] = __ldg(&w_scales[bi]);
            }
        } else {
            smem_w_qs[w_bk][w_rloc][w_u4i] = make_uint4(0u, 0u, 0u, 0u);
            if (w_u4i == 0u) {
                smem_w_d[w_bk][w_rloc] = __float2half_rn(0.0f);
            }
        }

        for (uint32_t idx = threadIdx.x; idx < total_x_f4; idx += 128u) {
            const uint32_t t_loc = idx >> 5;          // 0..7 or 0..15
            const uint32_t f4_in_tok = idx & 31u;     // 0..31
            const uint32_t bk = f4_in_tok >> 3;       // 0..3
            const uint32_t h2_pair = f4_in_tok & 7u;  // 0..7
            const uint32_t x_blk = b_base + bk;
            if (t_loc < n_tok && x_blk < n_blocks) {
                const float4 v = loopy_ld_act(&x4[static_cast<size_t>(t_loc) * cols4 + x_blk * 8u + h2_pair]);
                Half2U32 u0, u1;
                u0.h2 = __floats2half2_rn(v.x, v.y);
                u1.h2 = __floats2half2_rn(v.z, v.w);
                smem.x[bk][t_loc][h2_pair * 2u]      = u0.u32;
                smem.x[bk][t_loc][h2_pair * 2u + 1u] = u1.u32;
            } else {
                smem.x[bk][t_loc][h2_pair * 2u]      = 0u;
                smem.x[bk][t_loc][h2_pair * 2u + 1u] = 0u;
            }
        }
        __syncthreads();

        if (b_base + warp < n_blocks) {
            const uint16_t* q0 = reinterpret_cast<const uint16_t*>(&smem_w_qs[warp][gid][0]);
            const uint16_t* q1 = reinterpret_cast<const uint16_t*>(&smem_w_qs[warp][gid + 8u][0]);
            const __half2 d0 = __half2half2(smem_w_d[warp][gid]);
            const __half2 d1 = __half2half2(smem_w_d[warp][gid + 8u]);

            const uint32_t a0_lo = qwen4_s8x2_to_h2_u32_scaled(q0[tig], d0);
            const uint32_t a1_lo = qwen4_s8x2_to_h2_u32_scaled(q1[tig], d1);
            const uint32_t a2_lo = qwen4_s8x2_to_h2_u32_scaled(q0[4u + tig], d0);
            const uint32_t a3_lo = qwen4_s8x2_to_h2_u32_scaled(q1[4u + tig], d1);

            const uint32_t a0_hi = qwen4_s8x2_to_h2_u32_scaled(q0[8u + tig], d0);
            const uint32_t a1_hi = qwen4_s8x2_to_h2_u32_scaled(q1[8u + tig], d1);
            const uint32_t a2_hi = qwen4_s8x2_to_h2_u32_scaled(q0[12u + tig], d0);
            const uint32_t a3_hi = qwen4_s8x2_to_h2_u32_scaled(q1[12u + tig], d1);

#pragma unroll
            for (int nt = 0; nt < NT_CNT; ++nt) {
                const uint32_t n_col = static_cast<uint32_t>(nt) * 8u + gid;
                qwen4_mma_m16n8k16_f32(
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                    a0_lo, a1_lo, a2_lo, a3_lo,
                    smem.x[warp][n_col][tig], smem.x[warp][n_col][4u + tig],
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]
                );
                qwen4_mma_m16n8k16_f32(
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                    a0_hi, a1_hi, a2_hi, a3_hi,
                    smem.x[warp][n_col][8u + tig], smem.x[warp][n_col][12u + tig],
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]
                );
            }
        }
        __syncthreads();
    }

    // Reduce 4 Split-K warps via smem.red and write out[t, r].
#pragma unroll
    for (int nt = 0; nt < NT_CNT; ++nt) {
        const uint32_t t0 = static_cast<uint32_t>(nt) * 8u + tig * 2u;
        smem.red[warp][gid][t0]          = acc[nt][0];
        smem.red[warp][gid][t0 + 1u]     = acc[nt][1];
        smem.red[warp][gid + 8u][t0]     = acc[nt][2];
        smem.red[warp][gid + 8u][t0 + 1u]= acc[nt][3];
    }
    __syncthreads();

    const uint32_t total_out = 16u * (NT_CNT * 8u);
    for (uint32_t idx = threadIdx.x; idx < total_out; idx += 128u) {
        const uint32_t r_loc = idx / (NT_CNT * 8u);
        const uint32_t t_loc = idx - r_loc * (NT_CNT * 8u);
        const uint32_t g_row = row_base + r_loc;
        if (g_row < n_rows && t_loc < n_tok) {
            const float sum = smem.red[0][r_loc][t_loc] + smem.red[1][r_loc][t_loc]
                            + smem.red[2][r_loc][t_loc] + smem.red[3][r_loc][t_loc];
            out[static_cast<size_t>(t_loc) * n_rows + g_row] = sum;
        }
    }
}

// Zero-I2F 8-token K-tiled Q4_K GEMM (8 KiB __half2 SMEM -> 10+ CTAs/SM, 0 bank conflicts!).
__global__ void qwen4_gemm_q4_k_ntok_kernel(
    const uint4* __restrict__ w_qs,
    const uint32_t* __restrict__ w_scales,
    const __half2* __restrict__ w_dm,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    extern __shared__ float qwen4_smem_f32[];
    const uint32_t cols4 = n_cols >> 2;
    const uint32_t n_blocks = n_cols / 256u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk_lane = lane >> 4;
    const uint32_t sub_lane = lane & 15u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t r = blockIdx.x * n_warps + warp;

    const uint32_t t_base = blockIdx.y * 8u;
    if (t_base >= n_tok) return;
    const uint32_t tc = min(8u, n_tok - t_base);

    const float4* x_base4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t_base) * n_cols);
    uint2* sm2 = reinterpret_cast<uint2*>(qwen4_smem_f32);
    const uint4* sm_u4 = reinterpret_cast<const uint4*>(qwen4_smem_f32);
    const size_t row_blk = static_cast<size_t>(r) * n_blocks;

    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t b_tile = 0u; b_tile < n_blocks; b_tile += QWEN4_KTILE_QK_BLKS) {
        const uint32_t tb = min(QWEN4_KTILE_QK_BLKS, n_blocks - b_tile);
        const uint32_t tf4 = tb * 64u;
        const uint32_t tu4 = tb * 32u;
        qwen4_load_ktile_h2_cta(x_base4, cols4, b_tile * 64u, tf4, tc, sm2);
        __syncthreads();

        if (r < n_rows) {
            (void)w_dm;
            const uint4* sc_dm = reinterpret_cast<const uint4*>(w_scales);
            for (uint32_t lb = blk_lane; lb < tb; lb += 2u) {
                const size_t gi = row_blk + b_tile + lb;
                __half2 w[8];
                float d1_x16, min1, d2_x16, min2;
                qwen4_unpack_q4_k_halfwarp_h2(
                    w_qs + gi * 8u, sc_dm + gi, sub_lane, w, d1_x16, min1, d2_x16, min2
                );
                const uint32_t boff = lb * 32u;
                a[0] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + boff, sub_lane);
                if (tc > 1u) a[1] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + tu4 + boff, sub_lane);
                if (tc > 2u) a[2] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + 2u * tu4 + boff, sub_lane);
                if (tc > 3u) a[3] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + 3u * tu4 + boff, sub_lane);
                if (tc > 4u) a[4] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + 4u * tu4 + boff, sub_lane);
                if (tc > 5u) a[5] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + 5u * tu4 + boff, sub_lane);
                if (tc > 6u) a[6] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + 6u * tu4 + boff, sub_lane);
                if (tc > 7u) a[7] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + 7u * tu4 + boff, sub_lane);
            }
        }
        __syncthreads();
    }

    for (uint32_t ti = 0u; ti < tc; ++ti) {
        a[ti] = warp_reduce_sum(a[ti]);
    }
    if (lane == 0u && r < n_rows) {
        for (uint32_t ti = 0u; ti < tc; ++ti) {
            out[static_cast<size_t>(t_base + ti) * n_rows + r] = a[ti];
        }
    }
}

// Zero-I2F 8-token K-tiled Q6_K GEMM (8 KiB __half2 SMEM -> 10+ CTAs/SM).
__global__ void qwen4_gemm_q6_k_ntok_kernel(
    CudaPackedQ6KViewD w,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    extern __shared__ float qwen4_smem_f32[];
    const uint32_t n_cols = w.n_cols;
    const uint32_t n_rows = w.n_rows;
    const uint32_t cols4 = n_cols >> 2;
    const uint32_t n_blocks = n_cols / 256u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk_lane = lane >> 4;
    const uint32_t sub_lane = lane & 15u;
    const uint32_t half_idx = sub_lane >> 3;
    const uint32_t k_v = sub_lane & 7u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t r = blockIdx.x * n_warps + warp;

    const uint32_t t_base = blockIdx.y * 8u;
    if (t_base >= n_tok) return;
    const uint32_t tc = min(8u, n_tok - t_base);

    const float4* x_base4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t_base) * n_cols);
    uint2* sm2 = reinterpret_cast<uint2*>(qwen4_smem_f32);
    const size_t row_blk = static_cast<size_t>(r) * n_blocks;

    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t b_tile = 0u; b_tile < n_blocks; b_tile += QWEN4_KTILE_QK_BLKS) {
        const uint32_t tb = min(QWEN4_KTILE_QK_BLKS, n_blocks - b_tile);
        const uint32_t tf4 = tb * 64u;
        qwen4_load_ktile_h2_cta(x_base4, cols4, b_tile * 64u, tf4, tc, sm2);
        __syncthreads();

        if (r < n_rows) {
            for (uint32_t lb = blk_lane; lb < tb; lb += 2u) {
                const size_t gi = row_blk + b_tile + lb;
                __half2 wh[8];
                float s0, s2, s4, s6;
                unpack_q6_k_halfwarp_h2(
                    w.ql + gi * 128u, w.qh + gi * 64u, w.scales + gi * 16u,
                    sub_lane, wh, s0, s2, s4, s6
                );
                const float d = __half2float(__ldg(&w.d[gi]));
                const uint32_t boff = lb * 64u + half_idx * 32u;
                a[0] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + boff, k_v), a[0]);
                if (tc > 1u) a[1] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + tf4 + boff, k_v), a[1]);
                if (tc > 2u) a[2] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + 2u * tf4 + boff, k_v), a[2]);
                if (tc > 3u) a[3] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + 3u * tf4 + boff, k_v), a[3]);
                if (tc > 4u) a[4] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + 4u * tf4 + boff, k_v), a[4]);
                if (tc > 5u) a[5] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + 5u * tf4 + boff, k_v), a[5]);
                if (tc > 6u) a[6] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + 6u * tf4 + boff, k_v), a[6]);
                if (tc > 7u) a[7] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + 7u * tf4 + boff, k_v), a[7]);
            }
        }
        __syncthreads();
    }

    for (uint32_t ti = 0u; ti < tc; ++ti) {
        a[ti] = warp_reduce_sum(a[ti]);
    }
    if (lane == 0u && r < n_rows) {
        for (uint32_t ti = 0u; ti < tc; ++ti) {
            out[static_cast<size_t>(t_base + ti) * n_rows + r] = a[ti];
        }
    }
}

// 1-row/CTA, 256-thread/row, 0-SMEM BF16 GEMV for small-n_rows / large-K (output_hc_down [256, 8192]).
template <bool PF>
__global__ void qwen4_gemv_bf16_1tok_small_m_kernel(
    const uint16_t* __restrict__ w_bf16,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    float* __restrict__ out
) {
    __shared__ float s_warp[8];
    const uint32_t r = blockIdx.x;
    if (r >= n_rows) {
        LOOPY_PDL_ENTRY();
        return;
    }
    const uint32_t cols8 = n_cols >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r) * n_cols);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc = 0.0f;
    uint32_t j0 = threadIdx.x;
    if (PF) {
        // Weights for the first two strides load before the PDL wait (same accumulation order).
        uint4 pw[2];
#pragma unroll
        for (uint32_t i = 0; i < 2u; ++i) {
            const uint32_t j = threadIdx.x + i * blockDim.x;
            if (j < cols8) pw[i] = __ldg(&w8[j]);
        }
        LOOPY_PDL_ENTRY();
#pragma unroll
        for (uint32_t i = 0; i < 2u; ++i) {
            const uint32_t j = threadIdx.x + i * blockDim.x;
            if (j < cols8) acc += qwen4_dot_bf16x8_f4(pw[i], loopy_ld_act(&x4[j * 2u]), loopy_ld_act(&x4[j * 2u + 1u]));
        }
        j0 = threadIdx.x + 2u * blockDim.x;
    } else {
        LOOPY_PDL_ENTRY();
    }
    for (uint32_t j = j0; j < cols8; j += blockDim.x) {
        acc += qwen4_dot_bf16x8_f4(__ldg(&w8[j]), loopy_ld_act(&x4[j * 2u]), loopy_ld_act(&x4[j * 2u + 1u]));
    }
    const float total = block_reduce_sum(acc, s_warp);
    if (threadIdx.x == 0u) {
        out[r] = total;
    }
}

// 2..16-token twin of qwen4_gemv_bf16_1tok_small_m_kernel: same thread striding, dot helper
// and reduction tree per token, so verify windows match decode bit for bit (indexer q/k
// projections, output_hc_down).
template <uint32_t TC>
__global__ void qwen4_gemm_bf16_ntok_small_m_kernel(
    const uint16_t* __restrict__ w_bf16,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_red[8][TC];
    const uint32_t r = blockIdx.x;
    const uint32_t t_base = blockIdx.y * TC;
    if (r >= n_rows || t_base >= n_tok) return;
    const uint32_t tc = min(TC, n_tok - t_base);
    const uint32_t cols8 = n_cols >> 3;
    const uint32_t c4 = n_cols >> 2;
    const uint4* w8 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r) * n_cols);
    const float4* x4 = reinterpret_cast<const float4*>(x) + static_cast<size_t>(t_base) * c4;
    float acc[TC];
#pragma unroll
    for (uint32_t t = 0; t < TC; ++t) acc[t] = 0.0f;
    for (uint32_t j = threadIdx.x; j < cols8; j += blockDim.x) {
        const uint4 wv = __ldg(&w8[j]);
#pragma unroll
        for (uint32_t t = 0; t < TC; ++t) {
            if (t < tc) {
                acc[t] += qwen4_dot_bf16x8_f4(wv, loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + j * 2u]),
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
            total = warp_reduce_sum(total);
            if (lane == 0u) out[static_cast<size_t>(t_base + t) * n_rows + r] = total;
        }
    }
}

// 8-token K-tiled exact BF16 GEMM (K_TILE = 512 floats -> 16 KiB SMEM, n_cols % 8 == 0).
template <uint32_t LANE_W>
__global__ void qwen4_gemm_bf16_vec8_ntok_kernel(
    const uint16_t* __restrict__ w_bf16,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    LOOPY_PDL_ENTRY();
    extern __shared__ float qwen4_smem_f32[];
    const uint32_t cols4 = n_cols >> 2;
    const uint32_t cols8 = n_cols >> 3;
    const uint32_t rows_per_cta = blockDim.x / LANE_W;
    const uint32_t local_row = threadIdx.x / LANE_W;
    const uint32_t sub_lane = threadIdx.x & (LANE_W - 1u);
    const uint32_t r = blockIdx.x * rows_per_cta + local_row;

    const uint32_t t_base = blockIdx.y * 8u;
    if (t_base >= n_tok) return;
    const uint32_t tc = min(8u, n_tok - t_base);

    const float4* x_base4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t_base) * n_cols);
    float4* sm4 = reinterpret_cast<float4*>(qwen4_smem_f32);
    const uint4* w8 = (r < n_rows)
        ? reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(r) * n_cols)
        : nullptr;

    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    constexpr uint32_t kTile8 = QWEN4_KTILE_FLOATS / 8u;
    for (uint32_t j_tile = 0u; j_tile < cols8; j_tile += kTile8) {
        const uint32_t tj8 = min(kTile8, cols8 - j_tile);
        const uint32_t tf4 = tj8 * 2u;
        qwen4_load_ktile_f4_cta(x_base4, cols4, j_tile * 2u, tf4, tc, sm4);
        __syncthreads();

        if (r < n_rows) {
            for (uint32_t lj = sub_lane; lj < tj8; lj += LANE_W) {
                const uint4 wv = __ldg(&w8[j_tile + lj]);
                const uint32_t xoff = lj * 2u;
                a[0] += qwen4_dot_bf16x8_f4(wv, sm4[xoff], sm4[xoff + 1u]);
                if (tc > 1u) a[1] += qwen4_dot_bf16x8_f4(wv, sm4[tf4 + xoff], sm4[tf4 + xoff + 1u]);
                if (tc > 2u) a[2] += qwen4_dot_bf16x8_f4(wv, sm4[2u * tf4 + xoff], sm4[2u * tf4 + xoff + 1u]);
                if (tc > 3u) a[3] += qwen4_dot_bf16x8_f4(wv, sm4[3u * tf4 + xoff], sm4[3u * tf4 + xoff + 1u]);
                if (tc > 4u) a[4] += qwen4_dot_bf16x8_f4(wv, sm4[4u * tf4 + xoff], sm4[4u * tf4 + xoff + 1u]);
                if (tc > 5u) a[5] += qwen4_dot_bf16x8_f4(wv, sm4[5u * tf4 + xoff], sm4[5u * tf4 + xoff + 1u]);
                if (tc > 6u) a[6] += qwen4_dot_bf16x8_f4(wv, sm4[6u * tf4 + xoff], sm4[6u * tf4 + xoff + 1u]);
                if (tc > 7u) a[7] += qwen4_dot_bf16x8_f4(wv, sm4[7u * tf4 + xoff], sm4[7u * tf4 + xoff + 1u]);
            }
        }
        __syncthreads();
    }

    for (uint32_t ti = 0u; ti < tc; ++ti) {
        a[ti] = qwen4_warp_reduce_sum_width(a[ti], LANE_W);
    }
    if (sub_lane == 0u && r < n_rows) {
        for (uint32_t ti = 0u; ti < tc; ++ti) {
            out[static_cast<size_t>(t_base + ti) * n_rows + r] = a[ti];
        }
    }
}

// General scalar BF16 GEMM (handles tiny dims like output_hc_res [4, 4]).
__global__ void qwen4_gemm_bf16_scalar_kernel(
    const uint16_t* __restrict__ w_bf16,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    const uint32_t t = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t r = blockIdx.x * n_warps + warp;
    if (t >= n_tok || r >= n_rows) return;

    const uint16_t* wrow = w_bf16 + static_cast<size_t>(r) * n_cols;
    const float* xrow = x + static_cast<size_t>(t) * n_cols;
    float acc = 0.0f;
    for (uint32_t c = lane; c < n_cols; c += 32u) {
        acc = fmaf(qwen4_bf16_to_f32(__ldg(&wrow[c])), loopy_ld_act(&xrow[c]), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        out[static_cast<size_t>(t) * n_rows + r] = acc;
    }
}

// 1-row/CTA, 256-thread/row, 0-SMEM F32 GEMV for routers & ssm_beta_alpha (103 MB/tok).
template <bool PF>
__global__ void qwen4_gemv_f32_1tok_small_m_kernel(
    const float* __restrict__ w_f32,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    float* __restrict__ out
) {
    __shared__ float s_warp[8];
    const uint32_t r = blockIdx.x;
    if (r >= n_rows) {
        LOOPY_PDL_ENTRY();
        return;
    }
    const uint32_t c4 = n_cols >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(w_f32 + static_cast<size_t>(r) * n_cols);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc = 0.0f;
    uint32_t i0 = threadIdx.x;
    if (PF) {
        // Weights for the first two strides load before the PDL wait (same accumulation order).
        float4 pw[2];
#pragma unroll
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint32_t i = threadIdx.x + k * blockDim.x;
            if (i < c4) pw[k] = __ldg(&w4[i]);
        }
        LOOPY_PDL_ENTRY();
#pragma unroll
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint32_t i = threadIdx.x + k * blockDim.x;
            if (i < c4) acc += qwen4_dot_f4(pw[k], loopy_ld_act(&x4[i]));
        }
        i0 = threadIdx.x + 2u * blockDim.x;
    } else {
        LOOPY_PDL_ENTRY();
    }
    for (uint32_t i = i0; i < c4; i += blockDim.x) {
        acc += qwen4_dot_f4(__ldg(&w4[i]), loopy_ld_act(&x4[i]));
    }
    const float total = block_reduce_sum(acc, s_warp);
    if (threadIdx.x == 0u) {
        out[r] = total;
    }
}

// Fused 1-token MoE router: qwen4_gemv_f32_1tok_small_m_kernel (one CTA per expert row, same
// per-thread arithmetic) followed, in the last CTA to finish, by the softmax + top-k + renorm of
// qwen4_router_softmax_topk_kernel. Softmax uses the same 256-thread striding and reductions. The
// top-k picks each expert's rank (count of experts with a larger probability, ties to the lower
// id), which selects and orders exactly what the iterative arg-max does. The completion counter
// is caller-owned scratch (one per engine, so two engines on different streams never share it)
// and wraps back to 0 after each launch (atomicInc), so CUDA graph replays need no reset.
template <bool PF, bool WARP_TOPK = false>
__global__ void qwen4_router_gemv_topk_f32_kernel(
    const float* __restrict__ w_f32,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    float* __restrict__ logits,
    uint32_t top_k,
    int32_t* __restrict__ topk_experts,
    float* __restrict__ topk_weights,
    unsigned int* __restrict__ done_counter
) {
    __shared__ float s_warp[8];
    __shared__ float smem_p[512];
    __shared__ float smem_rw[8];
    __shared__ uint32_t smem_ri[8];
    __shared__ float smem_sel_w[32];
    __shared__ float smem_wtop_v[WARP_TOPK ? 64 : 1];
    __shared__ uint32_t smem_wtop_i[WARP_TOPK ? 64 : 1];
    __shared__ bool s_last;
    const uint32_t r = blockIdx.x;
    const uint32_t c4 = n_cols >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(w_f32 + static_cast<size_t>(r) * n_cols);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc = 0.0f;
    uint32_t i0 = threadIdx.x;
    if (PF) {
        float4 pw[2];
#pragma unroll
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint32_t i = threadIdx.x + k * blockDim.x;
            if (i < c4) pw[k] = __ldg(&w4[i]);
        }
        LOOPY_PDL_ENTRY();
#pragma unroll
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint32_t i = threadIdx.x + k * blockDim.x;
            if (i < c4) acc += qwen4_dot_f4(pw[k], loopy_ld_act(&x4[i]));
        }
        i0 = threadIdx.x + 2u * blockDim.x;
    } else {
        LOOPY_PDL_ENTRY();
    }
    for (uint32_t i = i0; i < c4; i += blockDim.x) {
        acc += qwen4_dot_f4(__ldg(&w4[i]), loopy_ld_act(&x4[i]));
    }
    const float total = block_reduce_sum(acc, s_warp);
    if (threadIdx.x == 0u) {
        logits[r] = total;
        __threadfence();
        const unsigned int prev = atomicInc(done_counter, gridDim.x - 1u);
        s_last = (prev == gridDim.x - 1u);
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    const uint32_t n_experts = n_rows;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = (blockDim.x + 31u) >> 5;
    if (n_experts <= blockDim.x) {
        __shared__ uint32_t s_win;
        const bool active = (threadIdx.x < n_experts);
        const float lv = active ? __ldcg(&logits[threadIdx.x]) : -INFINITY;
        const float max_v = block_reduce_max(lv, s_warp);
        const float ev = active ? expf(lv - max_v) : 0.0f;
        const float sum_e = block_reduce_sum(ev, s_warp);
        const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        float p = active ? (ev * inv_sum) : -INFINITY;
        if constexpr (WARP_TOPK) {
            if (n_experts == 256u && top_k == 8u && blockDim.x == 256u) {
                float my_v = p;
                const uint32_t my_i = threadIdx.x;
                for (uint32_t k = 0u; k < 8u; ++k) {
                    float bv = my_v;
                    uint32_t bi = my_i;
                    warp_argmax(bv, bi);
                    if (lane == 0u) {
                        smem_wtop_v[warp * 8u + k] = bv;
                        smem_wtop_i[warp * 8u + k] = bi;
                    }
                    bi = __shfl_sync(0xFFFFFFFFu, bi, 0);
                    if (my_i == bi) my_v = -INFINITY;
                }
                __syncthreads();
                if (warp == 0u) {
                    float v0 = smem_wtop_v[lane];
                    uint32_t i0 = smem_wtop_i[lane];
                    float v1 = smem_wtop_v[32u + lane];
                    uint32_t i1 = smem_wtop_i[32u + lane];
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        const bool use1 = (v1 > v0) || (v1 == v0 && i1 < i0);
                        float bv = use1 ? v1 : v0;
                        uint32_t bi = use1 ? i1 : i0;
                        warp_argmax(bv, bi);
                        if (lane == 0u) {
                            topk_experts[k] = static_cast<int32_t>(bi);
                            smem_sel_w[k] = bv;
                        }
                        bi = __shfl_sync(0xFFFFFFFFu, bi, 0);
                        if (i0 == bi) v0 = -INFINITY;
                        if (i1 == bi) v1 = -INFINITY;
                    }
                    if (lane == 0u) {
                        float w_sum = 0.0f;
                        for (uint32_t k = 0u; k < 8u; ++k) w_sum += smem_sel_w[k];
                        const float denom = fmaxf(w_sum, LOOPY_MOE_RENORM_EPS);
                        const float inv_d = 1.0f / denom;
                        for (uint32_t k = 0u; k < 8u; ++k) {
                            topk_weights[k] = smem_sel_w[k] * inv_d;
                        }
                    }
                }
                return;
            }
        }
        for (uint32_t k = 0u; k < top_k; ++k) {
            float bv = p;
            uint32_t bi = active ? threadIdx.x : 0xFFFFFFFFu;
            warp_argmax(bv, bi);
            if (lane == 0u) {
                smem_rw[warp] = bv;
                smem_ri[warp] = bi;
            }
            __syncthreads();
            if (warp == 0u) {
                float wv = (lane < n_warps) ? smem_rw[lane] : -INFINITY;
                uint32_t wi = (lane < n_warps) ? smem_ri[lane] : 0xFFFFFFFFu;
                warp_argmax(wv, wi);
                if (lane == 0u) {
                    topk_experts[k] = static_cast<int32_t>(wi);
                    smem_sel_w[k] = wv;
                    s_win = wi;
                }
            }
            if (k + 1u < top_k) {
                __syncthreads();
                if (threadIdx.x == s_win) p = -INFINITY;
            }
        }
        if (threadIdx.x == 0u) {
            float w_sum = 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) w_sum += smem_sel_w[k];
            const float denom = fmaxf(w_sum, LOOPY_MOE_RENORM_EPS);
            const float inv_d = 1.0f / denom;
            for (uint32_t k = 0u; k < top_k; ++k) {
                topk_weights[k] = smem_sel_w[k] * inv_d;
            }
        }
        return;
    }

    float max_v = -INFINITY;
    for (uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
        max_v = fmaxf(max_v, __ldcg(&logits[e]));
    }
    max_v = block_reduce_max(max_v, s_warp);

    float sum_e = 0.0f;
    for (uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
        const float ev = expf(__ldcg(&logits[e]) - max_v);
        smem_p[e] = ev;
        sum_e += ev;
    }
    sum_e = block_reduce_sum(sum_e, s_warp);
    const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    for (uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
        smem_p[e] *= inv_sum;
    }
    __syncthreads();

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
            smem_rw[warp] = bv;
            smem_ri[warp] = bi;
        }
        __syncthreads();
        if (warp == 0u) {
            float wv = (lane < n_warps) ? smem_rw[lane] : -INFINITY;
            uint32_t wi = (lane < n_warps) ? smem_ri[lane] : 0xFFFFFFFFu;
            warp_argmax(wv, wi);
            if (lane == 0u) {
                topk_experts[k] = static_cast<int32_t>(wi);
                smem_sel_w[k] = wv;
                smem_p[wi] = -INFINITY;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        float w_sum = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) w_sum += smem_sel_w[k];
        const float denom = fmaxf(w_sum, LOOPY_MOE_RENORM_EPS);
        const float inv_d = 1.0f / denom;
        for (uint32_t k = 0u; k < top_k; ++k) {
            topk_weights[k] = smem_sel_w[k] * inv_d;
        }
    }
}

static inline int qwen4_router_nofence_mode() {
    static const int v = [] {
        const char* e = getenv("LOOPY_QWEN4_ROUTER_NOFENCE");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 2;
    }();
    return v;
}

template <uint32_t TC, uint32_t R_CTA, bool kPdl = true>
__global__ void __launch_bounds__(256) qwen4_router_gemv_f32_nofence_kernel(
    const float* __restrict__ w_f32,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ logits
) {
    __shared__ float s_red[R_CTA][8][TC];
    const uint32_t r0 = blockIdx.x * R_CTA;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t c4 = n_cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float4 pw[R_CTA][2];
#pragma unroll
    for (uint32_t rr = 0u; rr < R_CTA; ++rr) {
        const uint32_t r = r0 + rr;
        if (r < n_rows) {
            const float4* w4 = reinterpret_cast<const float4*>(w_f32 + static_cast<size_t>(r) * n_cols);
            pw[rr][0] = __ldg(&w4[tid]);
            pw[rr][1] = __ldg(&w4[tid + 256u]);
        }
    }
    LOOPY_PDL_ENTRY_IF(kPdl);

    float acc[R_CTA][TC];
#pragma unroll
    for (uint32_t rr = 0u; rr < R_CTA; ++rr) {
#pragma unroll
        for (uint32_t t = 0u; t < TC; ++t) acc[rr][t] = 0.0f;
    }
#pragma unroll
    for (uint32_t t = 0u; t < TC; ++t) {
        if (t < n_tok) {
            const float4 x0 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + tid]);
            const float4 x1 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + tid + 256u]);
#pragma unroll
            for (uint32_t rr = 0u; rr < R_CTA; ++rr) {
                acc[rr][t] += qwen4_dot_f4(pw[rr][0], x0);
                acc[rr][t] += qwen4_dot_f4(pw[rr][1], x1);
            }
        }
    }
#pragma unroll
    for (uint32_t rr = 0u; rr < R_CTA; ++rr) {
#pragma unroll
        for (uint32_t t = 0u; t < TC; ++t) {
            const float v = warp_reduce_sum(acc[rr][t]);
            if (lane == 0u) s_red[rr][warp][t] = v;
        }
    }
    __syncthreads();
    if (warp < R_CTA) {
        const uint32_t r = r0 + warp;
        if (r < n_rows) {
#pragma unroll
            for (uint32_t t = 0u; t < TC; ++t) {
                if (t < n_tok) {
                    float tot = (lane < 8u) ? s_red[warp][lane][t] : 0.0f;
                    tot = warp_reduce_sum(tot);
                    if (lane == 0u) logits[static_cast<size_t>(t) * n_rows + r] = tot;
                }
            }
        }
    }
}

static inline int qwen4_router_sm_warp_mode() {
    static const int v = [] {
        const char* e = getenv("LOOPY_QWEN4_ROUTER_SM_WARP");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 1;
    }();
    return v;
}

template <bool FAST_TOP8, bool kPdl = true>
__global__ void __launch_bounds__(32) qwen4_router_softmax_topk_warp_kernel(
    const float* __restrict__ logits,
    uint32_t n_tok,
    int32_t* __restrict__ topk_experts,
    float* __restrict__ topk_weights
) {
    LOOPY_PDL_ENTRY_IF(kPdl);
    const uint32_t t = blockIdx.x;
    if (t >= n_tok) return;

    const uint32_t lane = threadIdx.x;
    const float4* lg4 = reinterpret_cast<const float4*>(logits + static_cast<size_t>(t) * 256u);
    const float4 a = loopy_ld_act(&lg4[lane]);
    const float4 b = loopy_ld_act(&lg4[lane + 32u]);

    float v0 = a.x, v1 = a.y, v2 = a.z, v3 = a.w;
    float v4 = b.x, v5 = b.y, v6 = b.z, v7 = b.w;

    const uint32_t i0 = lane * 4u + 0u;
    const uint32_t i1 = lane * 4u + 1u;
    const uint32_t i2 = lane * 4u + 2u;
    const uint32_t i3 = lane * 4u + 3u;
    const uint32_t i4 = 128u + lane * 4u + 0u;
    const uint32_t i5 = 128u + lane * 4u + 1u;
    const uint32_t i6 = 128u + lane * 4u + 2u;
    const uint32_t i7 = 128u + lane * 4u + 3u;

    float max_v = 0.0f;
    if constexpr (!FAST_TOP8) {
        const float lmax0 = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
        const float lmax1 = fmaxf(fmaxf(v4, v5), fmaxf(v6, v7));
        max_v = warp_reduce_max(fmaxf(lmax0, lmax1));
        v0 = expf(v0 - max_v);
        v1 = expf(v1 - max_v);
        v2 = expf(v2 - max_v);
        v3 = expf(v3 - max_v);
        v4 = expf(v4 - max_v);
        v5 = expf(v5 - max_v);
        v6 = expf(v6 - max_v);
        v7 = expf(v7 - max_v);
        float u0 = v0, u1 = v1, u2 = v2, u3 = v3;
        float u4 = v4, u5 = v5, u6 = v6, u7 = v7;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, off);
            u1 += __shfl_xor_sync(0xFFFFFFFFu, u1, off);
            u2 += __shfl_xor_sync(0xFFFFFFFFu, u2, off);
            u3 += __shfl_xor_sync(0xFFFFFFFFu, u3, off);
            u4 += __shfl_xor_sync(0xFFFFFFFFu, u4, off);
            u5 += __shfl_xor_sync(0xFFFFFFFFu, u5, off);
            u6 += __shfl_xor_sync(0xFFFFFFFFu, u6, off);
            u7 += __shfl_xor_sync(0xFFFFFFFFu, u7, off);
        }
        const float sw_lo = (u0 + u2) + (u1 + u3);
        const float sw_hi = (u4 + u6) + (u5 + u7);
        float sum_e = sw_lo + sw_hi;
        sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, 16);
        sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, 8);
        const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        v0 *= inv_sum;
        v1 *= inv_sum;
        v2 *= inv_sum;
        v3 *= inv_sum;
        v4 *= inv_sum;
        v5 *= inv_sum;
        v6 *= inv_sum;
        v7 *= inv_sum;
    }

    float my_sel_v = 0.0f;
    uint32_t my_sel_i = 0u;

    for (uint32_t k = 0u; k < 8u; ++k) {
        float bv = v0;
        uint32_t bi = i0;
        if (v1 > bv) { bv = v1; bi = i1; }
        if (v2 > bv) { bv = v2; bi = i2; }
        if (v3 > bv) { bv = v3; bi = i3; }
        if (v4 > bv) { bv = v4; bi = i4; }
        if (v5 > bv) { bv = v5; bi = i5; }
        if (v6 > bv) { bv = v6; bi = i6; }
        if (v7 > bv) { bv = v7; bi = i7; }
        warp_argmax(bv, bi);
        bv = __shfl_sync(0xFFFFFFFFu, bv, 0);
        bi = __shfl_sync(0xFFFFFFFFu, bi, 0);
        if constexpr (FAST_TOP8) {
            if (k == 0u) max_v = bv;
        }
        if (lane == k) {
            my_sel_v = bv;
            my_sel_i = bi;
        }
        if (i0 == bi) v0 = -INFINITY;
        if (i1 == bi) v1 = -INFINITY;
        if (i2 == bi) v2 = -INFINITY;
        if (i3 == bi) v3 = -INFINITY;
        if (i4 == bi) v4 = -INFINITY;
        if (i5 == bi) v5 = -INFINITY;
        if (i6 == bi) v6 = -INFINITY;
        if (i7 == bi) v7 = -INFINITY;
    }

    if constexpr (FAST_TOP8) {
        my_sel_v = (lane < 8u) ? expf(my_sel_v - max_v) : 0.0f;
    }
    float w_sum = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        w_sum += __shfl_sync(0xFFFFFFFFu, my_sel_v, k);
    }
    const float denom = fmaxf(w_sum, LOOPY_MOE_RENORM_EPS);
    const float inv_d = 1.0f / denom;
    if (lane < 8u) {
        const size_t base = static_cast<size_t>(t) * 8u + lane;
        topk_experts[base] = static_cast<int32_t>(my_sel_i);
        topk_weights[base] = my_sel_v * inv_d;
    }
}

static inline int qwen4_router_atomic_mode() {
    static const int v = [] {
        const char* e = getenv("LOOPY_QWEN4_ROUTER_ATOMIC");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 0;
    }();
    return v;
}

// D2b single-launch atomic-counter fused router GEMV + warp softmax + top-8 + renorm (2..4 tok):
// avoids both inter-CTA cooperative launch restrictions and the second softmax-kernel launch.
template <uint32_t TC, uint32_t R_CTA, bool FAST_TOP8>
__global__ void __launch_bounds__(256) qwen4_router_gemv_topk_atomic_f32_kernel(
    const float* __restrict__ w_f32,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ logits,
    int32_t* __restrict__ topk_experts,
    float* __restrict__ topk_weights,
    unsigned int* __restrict__ done_counter
) {
    __shared__ float s_red[R_CTA][8][TC];
    __shared__ bool s_last;
    const uint32_t r0 = blockIdx.x * R_CTA;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t c4 = n_cols >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float4 pw[R_CTA][2];
#pragma unroll
    for (uint32_t rr = 0u; rr < R_CTA; ++rr) {
        const uint32_t r = r0 + rr;
        if (r < n_rows) {
            const float4* w4 = reinterpret_cast<const float4*>(w_f32 + static_cast<size_t>(r) * n_cols);
            pw[rr][0] = __ldg(&w4[tid]);
            pw[rr][1] = __ldg(&w4[tid + 256u]);
        }
    }
    LOOPY_PDL_ENTRY();

    float acc[R_CTA][TC];
#pragma unroll
    for (uint32_t rr = 0u; rr < R_CTA; ++rr) {
#pragma unroll
        for (uint32_t t = 0u; t < TC; ++t) acc[rr][t] = 0.0f;
    }
#pragma unroll
    for (uint32_t t = 0u; t < TC; ++t) {
        if (t < n_tok) {
            const float4 x0 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + tid]);
            const float4 x1 = loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + tid + 256u]);
#pragma unroll
            for (uint32_t rr = 0u; rr < R_CTA; ++rr) {
                acc[rr][t] += qwen4_dot_f4(pw[rr][0], x0);
                acc[rr][t] += qwen4_dot_f4(pw[rr][1], x1);
            }
        }
    }
#pragma unroll
    for (uint32_t rr = 0u; rr < R_CTA; ++rr) {
#pragma unroll
        for (uint32_t t = 0u; t < TC; ++t) {
            const float v = warp_reduce_sum(acc[rr][t]);
            if (lane == 0u) s_red[rr][warp][t] = v;
        }
    }
    __syncthreads();
    if (warp < R_CTA) {
        const uint32_t r = r0 + warp;
        if (r < n_rows) {
#pragma unroll
            for (uint32_t t = 0u; t < TC; ++t) {
                if (t < n_tok) {
                    float tot = (lane < 8u) ? s_red[warp][lane][t] : 0.0f;
                    tot = warp_reduce_sum(tot);
                    if (lane == 0u) logits[static_cast<size_t>(t) * n_rows + r] = tot;
                }
            }
        }
    }
    __syncthreads();
    __threadfence();
    if (tid == 0u) {
        s_last = (atomicAdd(done_counter, 1u) == (gridDim.x - 1u));
    }
    __syncthreads();
    if (!s_last) return;

    const uint32_t t = warp;
    if (t < n_tok) {
        const float4* lg4 = reinterpret_cast<const float4*>(logits + static_cast<size_t>(t) * 256u);
        const float4 a = loopy_ld_act(&lg4[lane]);
        const float4 b = loopy_ld_act(&lg4[lane + 32u]);

        float v0 = a.x, v1 = a.y, v2 = a.z, v3 = a.w;
        float v4 = b.x, v5 = b.y, v6 = b.z, v7 = b.w;

        const uint32_t i0 = lane * 4u + 0u;
        const uint32_t i1 = lane * 4u + 1u;
        const uint32_t i2 = lane * 4u + 2u;
        const uint32_t i3 = lane * 4u + 3u;
        const uint32_t i4 = 128u + lane * 4u + 0u;
        const uint32_t i5 = 128u + lane * 4u + 1u;
        const uint32_t i6 = 128u + lane * 4u + 2u;
        const uint32_t i7 = 128u + lane * 4u + 3u;

        float max_v = 0.0f;
        if constexpr (!FAST_TOP8) {
            const float lmax0 = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
            const float lmax1 = fmaxf(fmaxf(v4, v5), fmaxf(v6, v7));
            max_v = warp_reduce_max(fmaxf(lmax0, lmax1));
            v0 = expf(v0 - max_v);
            v1 = expf(v1 - max_v);
            v2 = expf(v2 - max_v);
            v3 = expf(v3 - max_v);
            v4 = expf(v4 - max_v);
            v5 = expf(v5 - max_v);
            v6 = expf(v6 - max_v);
            v7 = expf(v7 - max_v);
            float u0 = v0, u1 = v1, u2 = v2, u3 = v3;
            float u4 = v4, u5 = v5, u6 = v6, u7 = v7;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                u0 += __shfl_xor_sync(0xFFFFFFFFu, u0, off);
                u1 += __shfl_xor_sync(0xFFFFFFFFu, u1, off);
                u2 += __shfl_xor_sync(0xFFFFFFFFu, u2, off);
                u3 += __shfl_xor_sync(0xFFFFFFFFu, u3, off);
                u4 += __shfl_xor_sync(0xFFFFFFFFu, u4, off);
                u5 += __shfl_xor_sync(0xFFFFFFFFu, u5, off);
                u6 += __shfl_xor_sync(0xFFFFFFFFu, u6, off);
                u7 += __shfl_xor_sync(0xFFFFFFFFu, u7, off);
            }
            const float sw_lo = (u0 + u2) + (u1 + u3);
            const float sw_hi = (u4 + u6) + (u5 + u7);
            float sum_e = sw_lo + sw_hi;
            sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, 16);
            sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, 8);
            const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
            v0 *= inv_sum;
            v1 *= inv_sum;
            v2 *= inv_sum;
            v3 *= inv_sum;
            v4 *= inv_sum;
            v5 *= inv_sum;
            v6 *= inv_sum;
            v7 *= inv_sum;
        }

        float my_sel_v = 0.0f;
        uint32_t my_sel_i = 0u;
        for (uint32_t k = 0u; k < 8u; ++k) {
            float bv = v0;
            uint32_t bi = i0;
            if (v1 > bv) { bv = v1; bi = i1; }
            if (v2 > bv) { bv = v2; bi = i2; }
            if (v3 > bv) { bv = v3; bi = i3; }
            if (v4 > bv) { bv = v4; bi = i4; }
            if (v5 > bv) { bv = v5; bi = i5; }
            if (v6 > bv) { bv = v6; bi = i6; }
            if (v7 > bv) { bv = v7; bi = i7; }
            warp_argmax(bv, bi);
            bv = __shfl_sync(0xFFFFFFFFu, bv, 0);
            bi = __shfl_sync(0xFFFFFFFFu, bi, 0);
            if constexpr (FAST_TOP8) {
                if (k == 0u) max_v = bv;
            }
            if (lane == k) {
                my_sel_v = bv;
                my_sel_i = bi;
            }
            if (i0 == bi) v0 = -INFINITY;
            if (i1 == bi) v1 = -INFINITY;
            if (i2 == bi) v2 = -INFINITY;
            if (i3 == bi) v3 = -INFINITY;
            if (i4 == bi) v4 = -INFINITY;
            if (i5 == bi) v5 = -INFINITY;
            if (i6 == bi) v6 = -INFINITY;
            if (i7 == bi) v7 = -INFINITY;
        }
        if constexpr (FAST_TOP8) {
            my_sel_v = (lane < 8u) ? expf(my_sel_v - max_v) : 0.0f;
        }
        float w_sum = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            w_sum += __shfl_sync(0xFFFFFFFFu, my_sel_v, k);
        }
        const float denom = fmaxf(w_sum, LOOPY_MOE_RENORM_EPS);
        const float inv_d = 1.0f / denom;
        if (lane < 8u) {
            const size_t base = static_cast<size_t>(t) * 8u + lane;
            topk_experts[base] = static_cast<int32_t>(my_sel_i);
            topk_weights[base] = my_sel_v * inv_d;
        }
    }
    if (tid == 0u) {
        *done_counter = 0u;
    }
}

__global__ void __launch_bounds__(256) qwen4_router_softmax_topk_fast_kernel(
    const float* __restrict__ logits,
    uint32_t n_tok,
    int32_t* __restrict__ topk_experts,
    float* __restrict__ topk_weights
) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_warp[8];
    __shared__ float smem_wtop_v[64];
    __shared__ uint32_t smem_wtop_i[64];
    __shared__ float smem_sel_w[8];

    const uint32_t t = blockIdx.x;
    if (t >= n_tok) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;

    const float lv = loopy_ld_act(&logits[static_cast<size_t>(t) * 256u + tid]);
    const float max_v = block_reduce_max(lv, s_warp);
    const float ev = expf(lv - max_v);
    const float sum_e = block_reduce_sum(ev, s_warp);
    const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    float my_v = ev * inv_sum;
    const uint32_t my_i = tid;

    for (uint32_t k = 0u; k < 8u; ++k) {
        float bv = my_v;
        uint32_t bi = my_i;
        warp_argmax(bv, bi);
        if (lane == 0u) {
            smem_wtop_v[warp * 8u + k] = bv;
            smem_wtop_i[warp * 8u + k] = bi;
        }
        bi = __shfl_sync(0xFFFFFFFFu, bi, 0);
        if (my_i == bi) my_v = -INFINITY;
    }
    __syncthreads();
    if (warp == 0u) {
        float v0 = smem_wtop_v[lane];
        uint32_t i0 = smem_wtop_i[lane];
        float v1 = smem_wtop_v[32u + lane];
        uint32_t i1 = smem_wtop_i[32u + lane];
        for (uint32_t k = 0u; k < 8u; ++k) {
            const bool use1 = (v1 > v0) || (v1 == v0 && i1 < i0);
            float bv = use1 ? v1 : v0;
            uint32_t bi = use1 ? i1 : i0;
            warp_argmax(bv, bi);
            if (lane == 0u) {
                topk_experts[static_cast<size_t>(t) * 8u + k] = static_cast<int32_t>(bi);
                smem_sel_w[k] = bv;
            }
            bi = __shfl_sync(0xFFFFFFFFu, bi, 0);
            if (i0 == bi) v0 = -INFINITY;
            if (i1 == bi) v1 = -INFINITY;
        }
        if (lane == 0u) {
            float w_sum = 0.0f;
            for (uint32_t k = 0u; k < 8u; ++k) w_sum += smem_sel_w[k];
            const float denom = fmaxf(w_sum, LOOPY_MOE_RENORM_EPS);
            const float inv_d = 1.0f / denom;
            for (uint32_t k = 0u; k < 8u; ++k) {
                topk_weights[static_cast<size_t>(t) * 8u + k] = smem_sel_w[k] * inv_d;
            }
        }
    }
}

// Returns -1 when the shape is unsupported (caller runs the unfused path), else the CUDA error code.
extern "C" int loopy_cuda_qwen4_router_gemv_topk_f32(
    uint64_t stream, uint64_t w_f32, uint32_t n_rows, uint32_t n_cols, uint64_t x, uint64_t logits,
    uint32_t top_k, uint64_t topk_experts, uint64_t topk_weights, uint64_t done_counter
) {
    // The GEMV part reproduces qwen4_gemv_f32_1tok_small_m_kernel, so only take shapes that
    // launch_f32_gemm sends to that kernel for one token.
    if (!qwen4_f32_gemv1_small_m(n_rows, n_cols) || done_counter == 0u
        || top_k == 0u || top_k > 32u || top_k > n_rows) {
        return -1;
    }
    const int nofence = qwen4_router_nofence_mode();
    if (nofence > 0 && n_rows == 256u && n_cols == 2048u && top_k == 8u) {
        cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
        if (nofence == 2) {
            loopy_launch_pdl(qwen4_router_gemv_f32_nofence_kernel<1u, 2u>, 128u, 256u, 0, st,
                reinterpret_cast<const float*>(w_f32), n_rows, n_cols, reinterpret_cast<const float*>(x),
                1u, reinterpret_cast<float*>(logits));
        } else {
            loopy_launch_pdl(qwen4_router_gemv_f32_nofence_kernel<1u, 1u>, 256u, 256u, 0, st,
                reinterpret_cast<const float*>(w_f32), n_rows, n_cols, reinterpret_cast<const float*>(x),
                1u, reinterpret_cast<float*>(logits));
        }
        const int sm_warp = qwen4_router_sm_warp_mode();
        if (sm_warp == 2) {
            loopy_launch_pdl(qwen4_router_softmax_topk_warp_kernel<true>, 1u, 32u, 0, st,
                reinterpret_cast<const float*>(logits), 1u,
                reinterpret_cast<int32_t*>(topk_experts), reinterpret_cast<float*>(topk_weights));
        } else if (sm_warp == 1) {
            loopy_launch_pdl(qwen4_router_softmax_topk_warp_kernel<false>, 1u, 32u, 0, st,
                reinterpret_cast<const float*>(logits), 1u,
                reinterpret_cast<int32_t*>(topk_experts), reinterpret_cast<float*>(topk_weights));
        } else {
            loopy_launch_pdl(qwen4_router_softmax_topk_fast_kernel, 1u, 256u, 0, st,
                reinterpret_cast<const float*>(logits), 1u,
                reinterpret_cast<int32_t*>(topk_experts), reinterpret_cast<float*>(topk_weights));
        }
        return static_cast<int>(cudaGetLastError());
    }
    const bool pf = qwen4_gemv_pf_enabled();
    const bool warp_topk = qwen4_router_warp_topk_enabled() && (n_rows == 256u) && (top_k == 8u);
    if (warp_topk) {
        loopy_launch_pdl(pf ? qwen4_router_gemv_topk_f32_kernel<true, true> : qwen4_router_gemv_topk_f32_kernel<false, true>,
            n_rows, 256, 0, reinterpret_cast<cudaStream_t>(stream),
            reinterpret_cast<const float*>(w_f32), n_rows, n_cols, reinterpret_cast<const float*>(x),
            reinterpret_cast<float*>(logits), top_k, reinterpret_cast<int32_t*>(topk_experts),
            reinterpret_cast<float*>(topk_weights), reinterpret_cast<unsigned int*>(done_counter));
    } else {
        loopy_launch_pdl(pf ? qwen4_router_gemv_topk_f32_kernel<true, false> : qwen4_router_gemv_topk_f32_kernel<false, false>,
            n_rows, 256, 0, reinterpret_cast<cudaStream_t>(stream),
            reinterpret_cast<const float*>(w_f32), n_rows, n_cols, reinterpret_cast<const float*>(x),
            reinterpret_cast<float*>(logits), top_k, reinterpret_cast<int32_t*>(topk_experts),
            reinterpret_cast<float*>(topk_weights), reinterpret_cast<unsigned int*>(done_counter));
    }
    return static_cast<int>(cudaGetLastError());
}

// Multi-token (2..8) fused F32 router GEMM + softmax + top-k + renorm.
// Uses per-token reductions identical to qwen4_gemm_f32_ntok_small_m_kernel so verify matches decode bit-for-bit.
template <uint32_t TC, bool WARP_TOPK = false>
__global__ void qwen4_router_gemv_topk_f32_ntok_kernel(
    const float* __restrict__ w_f32,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ logits,
    uint32_t top_k,
    int32_t* __restrict__ topk_experts,
    float* __restrict__ topk_weights,
    unsigned int* __restrict__ done_counter,
    bool fast_t3
) {
    __shared__ float s_red[8][TC];
    __shared__ float s_warp[8];
    __shared__ float smem_p[768];
    __shared__ float smem_rw[2][8];
    __shared__ uint32_t smem_ri[2][8];
    __shared__ float smem_sel_w2[3][32];
    __shared__ float smem_wtop_v[WARP_TOPK ? 64 : 1];
    __shared__ uint32_t smem_wtop_i[WARP_TOPK ? 64 : 1];
    __shared__ bool s_last;
    const uint32_t r = blockIdx.x;
    const uint32_t c4 = n_cols >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(w_f32 + static_cast<size_t>(r) * n_cols);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float4 pw[2];
#pragma unroll
    for (uint32_t k = 0; k < 2u; ++k) {
        const uint32_t i = threadIdx.x + k * blockDim.x;
        if (i < c4) pw[k] = __ldg(&w4[i]);
    }
    LOOPY_PDL_ENTRY();

    float acc[TC];
#pragma unroll
    for (uint32_t t = 0; t < TC; ++t) acc[t] = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < 2u; ++k) {
        const uint32_t i = threadIdx.x + k * blockDim.x;
        if (i < c4) {
#pragma unroll
            for (uint32_t t = 0; t < TC; ++t) {
                if (t < n_tok) acc[t] += qwen4_dot_f4(pw[k], loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + i]));
            }
        }
    }
    for (uint32_t i = threadIdx.x + 2u * blockDim.x; i < c4; i += blockDim.x) {
        const float4 wv = __ldg(&w4[i]);
#pragma unroll
        for (uint32_t t = 0; t < TC; ++t) {
            if (t < n_tok) acc[t] += qwen4_dot_f4(wv, loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + i]));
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
        for (uint32_t t = 0; t < n_tok; ++t) {
            float total = (lane < n_warps) ? s_red[lane][t] : 0.0f;
            total = warp_reduce_sum(total);
            if (lane == 0u) logits[static_cast<size_t>(t) * n_rows + r] = total;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        __threadfence();
        const unsigned int prev = atomicInc(done_counter, gridDim.x - 1u);
        s_last = (prev == gridDim.x - 1u);
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    const uint32_t n_experts = n_rows;
    if (n_tok == 2u && n_experts <= 256u) {
        const bool active = (threadIdx.x < n_experts);
        const float lv0 = active ? __ldcg(&logits[threadIdx.x]) : -INFINITY;
        const float lv1 = active ? __ldcg(&logits[static_cast<size_t>(n_experts) + threadIdx.x]) : -INFINITY;

        const float max_v0 = block_reduce_max(lv0, s_warp);
        const float ev0 = active ? expf(lv0 - max_v0) : 0.0f;
        const float sum_e0 = block_reduce_sum(ev0, s_warp);
        const float inv_sum0 = (sum_e0 > 0.0f) ? (1.0f / sum_e0) : 0.0f;
        if (active) smem_p[threadIdx.x] = ev0 * inv_sum0;

        const float max_v1 = block_reduce_max(lv1, s_warp);
        const float ev1 = active ? expf(lv1 - max_v1) : 0.0f;
        const float sum_e1 = block_reduce_sum(ev1, s_warp);
        const float inv_sum1 = (sum_e1 > 0.0f) ? (1.0f / sum_e1) : 0.0f;
        if (active) smem_p[256u + threadIdx.x] = ev1 * inv_sum1;
        __syncthreads();

        const uint32_t tw = warp >> 2;
        const uint32_t hw = warp & 3u;
        const uint32_t htid = threadIdx.x & 127u;
        if constexpr (WARP_TOPK) {
            if (n_experts == 256u && top_k == 8u && blockDim.x == 256u) {
                float v0 = smem_p[tw * 256u + htid];
                uint32_t i0 = htid;
                float v1 = smem_p[tw * 256u + htid + 128u];
                uint32_t i1 = htid + 128u;
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const bool use1 = (v1 > v0) || (v1 == v0 && i1 < i0);
                    float bv = use1 ? v1 : v0;
                    uint32_t bi = use1 ? i1 : i0;
                    warp_argmax(bv, bi);
                    if (lane == 0u) {
                        smem_wtop_v[tw * 32u + hw * 8u + k] = bv;
                        smem_wtop_i[tw * 32u + hw * 8u + k] = bi;
                    }
                    bi = __shfl_sync(0xFFFFFFFFu, bi, 0);
                    if (i0 == bi) v0 = -INFINITY;
                    if (i1 == bi) v1 = -INFINITY;
                }
                __syncthreads();
                if (hw == 0u) {
                    float cv = smem_wtop_v[tw * 32u + lane];
                    uint32_t ci = smem_wtop_i[tw * 32u + lane];
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        float bv = cv;
                        uint32_t bi = ci;
                        warp_argmax(bv, bi);
                        if (lane == 0u) {
                            topk_experts[static_cast<size_t>(tw) * 8u + k] = static_cast<int32_t>(bi);
                            smem_sel_w2[tw][k] = bv;
                        }
                        bi = __shfl_sync(0xFFFFFFFFu, bi, 0);
                        if (ci == bi) cv = -INFINITY;
                    }
                    if (lane == 0u) {
                        float w_sum = 0.0f;
                        for (uint32_t k = 0u; k < 8u; ++k) w_sum += smem_sel_w2[tw][k];
                        const float denom = fmaxf(w_sum, LOOPY_MOE_RENORM_EPS);
                        const float inv_d = 1.0f / denom;
                        float* t_w = topk_weights + static_cast<size_t>(tw) * 8u;
                        for (uint32_t k = 0u; k < 8u; ++k) t_w[k] = smem_sel_w2[tw][k] * inv_d;
                    }
                }
                return;
            }
        }
        for (uint32_t k = 0u; k < top_k; ++k) {
            float bv = -INFINITY;
            uint32_t bi = 0xFFFFFFFFu;
            for (uint32_t e = htid; e < n_experts; e += 128u) {
                const float v = smem_p[tw * 256u + e];
                if (v > bv || (v == bv && e < bi)) {
                    bv = v;
                    bi = e;
                }
            }
            warp_argmax(bv, bi);
            if (lane == 0u) {
                smem_rw[tw][hw] = bv;
                smem_ri[tw][hw] = bi;
            }
            __syncthreads();
            if (hw == 0u) {
                float wv = (lane < 4u) ? smem_rw[tw][lane] : -INFINITY;
                uint32_t wi = (lane < 4u) ? smem_ri[tw][lane] : 0xFFFFFFFFu;
                warp_argmax(wv, wi);
                if (lane == 0u) {
                    topk_experts[static_cast<size_t>(tw) * top_k + k] = static_cast<int32_t>(wi);
                    smem_sel_w2[tw][k] = wv;
                    smem_p[tw * 256u + wi] = -INFINITY;
                }
            }
            __syncthreads();
        }
        if (hw == 0u && lane == 0u) {
            float w_sum = 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) w_sum += smem_sel_w2[tw][k];
            const float denom = fmaxf(w_sum, LOOPY_MOE_RENORM_EPS);
            const float inv_d = 1.0f / denom;
            float* t_w = topk_weights + static_cast<size_t>(tw) * top_k;
            for (uint32_t k = 0u; k < top_k; ++k) t_w[k] = smem_sel_w2[tw][k] * inv_d;
        }
        return;
    }

    if constexpr (WARP_TOPK) {
        if (fast_t3 && n_tok == 3u && n_experts == 256u && top_k == 8u && blockDim.x == 256u) {
            const float lv0 = __ldcg(&logits[threadIdx.x]);
            const float lv1 = __ldcg(&logits[256u + threadIdx.x]);
            const float lv2 = __ldcg(&logits[512u + threadIdx.x]);

            const float max_v0 = block_reduce_max(lv0, s_warp);
            const float ev0 = expf(lv0 - max_v0);
            const float sum_e0 = block_reduce_sum(ev0, s_warp);
            const float inv_sum0 = (sum_e0 > 0.0f) ? (1.0f / sum_e0) : 0.0f;
            smem_p[threadIdx.x] = ev0 * inv_sum0;

            const float max_v1 = block_reduce_max(lv1, s_warp);
            const float ev1 = expf(lv1 - max_v1);
            const float sum_e1 = block_reduce_sum(ev1, s_warp);
            const float inv_sum1 = (sum_e1 > 0.0f) ? (1.0f / sum_e1) : 0.0f;
            smem_p[256u + threadIdx.x] = ev1 * inv_sum1;

            const float max_v2 = block_reduce_max(lv2, s_warp);
            const float ev2 = expf(lv2 - max_v2);
            const float sum_e2 = block_reduce_sum(ev2, s_warp);
            const float inv_sum2 = (sum_e2 > 0.0f) ? (1.0f / sum_e2) : 0.0f;
            smem_p[512u + threadIdx.x] = ev2 * inv_sum2;
            __syncthreads();

            const uint32_t tw = warp >> 1;
            const uint32_t hw = warp & 1u;
            const uint32_t htid = hw * 32u + lane;
            if (tw < 3u) {
                const uint32_t base = tw * 256u;
                float v0 = smem_p[base + htid];
                uint32_t i0 = htid;
                float v1 = smem_p[base + htid + 64u];
                uint32_t i1 = htid + 64u;
                float v2 = smem_p[base + htid + 128u];
                uint32_t i2 = htid + 128u;
                float v3 = smem_p[base + htid + 192u];
                uint32_t i3 = htid + 192u;
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const bool u01 = (v1 > v0) || (v1 == v0 && i1 < i0);
                    const float va = u01 ? v1 : v0;
                    const uint32_t ia = u01 ? i1 : i0;
                    const bool u23 = (v3 > v2) || (v3 == v2 && i3 < i2);
                    const float vb = u23 ? v3 : v2;
                    const uint32_t ib = u23 ? i3 : i2;
                    const bool uab = (vb > va) || (vb == va && ib < ia);
                    float bv = uab ? vb : va;
                    uint32_t bi = uab ? ib : ia;
                    warp_argmax(bv, bi);
                    if (lane == 0u) {
                        smem_wtop_v[tw * 16u + hw * 8u + k] = bv;
                        smem_wtop_i[tw * 16u + hw * 8u + k] = bi;
                    }
                    bi = __shfl_sync(0xFFFFFFFFu, bi, 0);
                    if (i0 == bi) v0 = -INFINITY;
                    if (i1 == bi) v1 = -INFINITY;
                    if (i2 == bi) v2 = -INFINITY;
                    if (i3 == bi) v3 = -INFINITY;
                }
            }
            __syncthreads();
            if (tw < 3u && hw == 0u) {
                float cv = (lane < 16u) ? smem_wtop_v[tw * 16u + lane] : -INFINITY;
                uint32_t ci = (lane < 16u) ? smem_wtop_i[tw * 16u + lane] : 0xFFFFFFFFu;
                for (uint32_t k = 0u; k < 8u; ++k) {
                    float bv = cv;
                    uint32_t bi = ci;
                    warp_argmax(bv, bi);
                    if (lane == 0u) {
                        topk_experts[static_cast<size_t>(tw) * 8u + k] = static_cast<int32_t>(bi);
                        smem_sel_w2[tw][k] = bv;
                    }
                    bi = __shfl_sync(0xFFFFFFFFu, bi, 0);
                    if (ci == bi) cv = -INFINITY;
                }
                if (lane == 0u) {
                    float w_sum = 0.0f;
                    for (uint32_t k = 0u; k < 8u; ++k) w_sum += smem_sel_w2[tw][k];
                    const float denom = fmaxf(w_sum, LOOPY_MOE_RENORM_EPS);
                    const float inv_d = 1.0f / denom;
                    float* t_w = topk_weights + static_cast<size_t>(tw) * 8u;
                    for (uint32_t k = 0u; k < 8u; ++k) t_w[k] = smem_sel_w2[tw][k] * inv_d;
                }
            }
            return;
        }
    }

    for (uint32_t t = 0u; t < n_tok; ++t) {
        const float* t_logits = logits + static_cast<size_t>(t) * n_experts;
        int32_t* t_exp = topk_experts + static_cast<size_t>(t) * top_k;
        float* t_w = topk_weights + static_cast<size_t>(t) * top_k;

        float max_v = -INFINITY;
        for (uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
            max_v = fmaxf(max_v, __ldcg(&t_logits[e]));
        }
        max_v = block_reduce_max(max_v, s_warp);

        float sum_e = 0.0f;
        for (uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
            const float ev = expf(__ldcg(&t_logits[e]) - max_v);
            smem_p[e] = ev;
            sum_e += ev;
        }
        sum_e = block_reduce_sum(sum_e, s_warp);
        const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        for (uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
            smem_p[e] *= inv_sum;
        }
        __syncthreads();

        if constexpr (WARP_TOPK) {
            if (n_experts == 256u && top_k == 8u && blockDim.x == 256u) {
                float my_v = smem_p[threadIdx.x];
                const uint32_t my_i = threadIdx.x;
                for (uint32_t k = 0u; k < 8u; ++k) {
                    float bv = my_v;
                    uint32_t bi = my_i;
                    warp_argmax(bv, bi);
                    if (lane == 0u) {
                        smem_wtop_v[warp * 8u + k] = bv;
                        smem_wtop_i[warp * 8u + k] = bi;
                    }
                    bi = __shfl_sync(0xFFFFFFFFu, bi, 0);
                    if (my_i == bi) my_v = -INFINITY;
                }
                __syncthreads();
                if (warp == 0u) {
                    float v0 = smem_wtop_v[lane];
                    uint32_t i0 = smem_wtop_i[lane];
                    float v1 = smem_wtop_v[32u + lane];
                    uint32_t i1 = smem_wtop_i[32u + lane];
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        const bool use1 = (v1 > v0) || (v1 == v0 && i1 < i0);
                        float bv = use1 ? v1 : v0;
                        uint32_t bi = use1 ? i1 : i0;
                        warp_argmax(bv, bi);
                        if (lane == 0u) {
                            t_exp[k] = static_cast<int32_t>(bi);
                            smem_sel_w2[0][k] = bv;
                        }
                        bi = __shfl_sync(0xFFFFFFFFu, bi, 0);
                        if (i0 == bi) v0 = -INFINITY;
                        if (i1 == bi) v1 = -INFINITY;
                    }
                    if (lane == 0u) {
                        float w_sum = 0.0f;
                        for (uint32_t k = 0u; k < 8u; ++k) w_sum += smem_sel_w2[0][k];
                        const float denom = fmaxf(w_sum, LOOPY_MOE_RENORM_EPS);
                        const float inv_d = 1.0f / denom;
                        for (uint32_t k = 0u; k < 8u; ++k) {
                            t_w[k] = smem_sel_w2[0][k] * inv_d;
                        }
                    }
                }
                if (t + 1u < n_tok) __syncthreads();
                continue;
            }
        }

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
                smem_rw[0][warp] = bv;
                smem_ri[0][warp] = bi;
            }
            __syncthreads();
            if (warp == 0u) {
                float wv = (lane < n_warps) ? smem_rw[0][lane] : -INFINITY;
                uint32_t wi = (lane < n_warps) ? smem_ri[0][lane] : 0xFFFFFFFFu;
                warp_argmax(wv, wi);
                if (lane == 0u) {
                    t_exp[k] = static_cast<int32_t>(wi);
                    smem_sel_w2[0][k] = wv;
                    smem_p[wi] = -INFINITY;
                }
            }
            __syncthreads();
        }
        if (threadIdx.x == 0u) {
            float w_sum = 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) w_sum += smem_sel_w2[0][k];
            const float denom = fmaxf(w_sum, LOOPY_MOE_RENORM_EPS);
            const float inv_d = 1.0f / denom;
            for (uint32_t k = 0u; k < top_k; ++k) {
                t_w[k] = smem_sel_w2[0][k] * inv_d;
            }
        }
        if (t + 1u < n_tok) __syncthreads();
    }
}

// 1-wave F32 router GEMM + softmax + warp-parallel top-8 + renorm for 256 experts x 2..3 tokens.
// 64 CTAs (R_CTA=4) or 128 CTAs (R_CTA=2) x 256 threads prefetches all weight rows pre-PDL,
// optionally stages x in SMEM once across all R_CTA rows, and keeps exact per-row reduction order.
template <uint32_t TC, uint32_t R_CTA, bool USE_SMEM>
__global__ void __launch_bounds__(256, 2) qwen4_router_gemv_topk_f32_1wave_kernel(
    const float* __restrict__ w_f32,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ logits,
    uint32_t top_k,
    int32_t* __restrict__ topk_experts,
    float* __restrict__ topk_weights,
    unsigned int* __restrict__ done_counter
) {
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_red[8][R_CTA][TC];
    __shared__ float s_warp[8];
    __shared__ float smem_p[768];
    __shared__ float smem_sel_w2[3][32];
    __shared__ float smem_wtop_v[64];
    __shared__ uint32_t smem_wtop_i[64];
    __shared__ bool s_last;

    const uint32_t r0 = blockIdx.x * R_CTA;
    const uint32_t c4 = n_cols >> 2;
    float4 pw[R_CTA][2];
#pragma unroll
    for (uint32_t rr = 0u; rr < R_CTA; ++rr) {
        const uint32_t r = r0 + rr;
        if (r < n_rows) {
            const float4* w4 = reinterpret_cast<const float4*>(w_f32 + static_cast<size_t>(r) * n_cols);
#pragma unroll
            for (uint32_t k = 0u; k < 2u; ++k) {
                const uint32_t i = threadIdx.x + k * 256u;
                if (i < c4) pw[rr][k] = __ldg(&w4[i]);
            }
        }
    }
    LOOPY_PDL_ENTRY();

    const float4* x4 = reinterpret_cast<const float4*>(x);
    if constexpr (USE_SMEM) {
        float4* s_x4 = reinterpret_cast<float4*>(qwen4_smem_f32);
        const uint32_t total4 = n_tok * c4;
        for (uint32_t idx = threadIdx.x; idx < total4; idx += 256u) {
            s_x4[idx] = loopy_ld_act(&x4[idx]);
        }
        __syncthreads();
        x4 = s_x4;
    }

    float acc[R_CTA][TC];
#pragma unroll
    for (uint32_t rr = 0u; rr < R_CTA; ++rr) {
#pragma unroll
        for (uint32_t t = 0u; t < TC; ++t) acc[rr][t] = 0.0f;
    }

#pragma unroll
    for (uint32_t k = 0u; k < 2u; ++k) {
        const uint32_t i = threadIdx.x + k * 256u;
        if (i < c4) {
            float4 xv[TC];
#pragma unroll
            for (uint32_t t = 0u; t < TC; ++t) {
                if (t < n_tok) {
                    const size_t xi = static_cast<size_t>(t) * c4 + i;
                    xv[t] = USE_SMEM ? x4[xi] : loopy_ld_act(&x4[xi]);
                }
            }
#pragma unroll
            for (uint32_t rr = 0u; rr < R_CTA; ++rr) {
#pragma unroll
                for (uint32_t t = 0u; t < TC; ++t) {
                    if (t < n_tok) acc[rr][t] += qwen4_dot_f4(pw[rr][k], xv[t]);
                }
            }
        }
    }
    for (uint32_t i = threadIdx.x + 512u; i < c4; i += 256u) {
        float4 xv[TC];
#pragma unroll
        for (uint32_t t = 0u; t < TC; ++t) {
            if (t < n_tok) {
                const size_t xi = static_cast<size_t>(t) * c4 + i;
                xv[t] = USE_SMEM ? x4[xi] : loopy_ld_act(&x4[xi]);
            }
        }
#pragma unroll
        for (uint32_t rr = 0u; rr < R_CTA; ++rr) {
            const uint32_t r = r0 + rr;
            if (r < n_rows) {
                const float4* w4 = reinterpret_cast<const float4*>(w_f32 + static_cast<size_t>(r) * n_cols);
                const float4 wv = __ldg(&w4[i]);
#pragma unroll
                for (uint32_t t = 0u; t < TC; ++t) {
                    if (t < n_tok) acc[rr][t] += qwen4_dot_f4(wv, xv[t]);
                }
            }
        }
    }

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
#pragma unroll
    for (uint32_t rr = 0u; rr < R_CTA; ++rr) {
#pragma unroll
        for (uint32_t t = 0u; t < TC; ++t) {
            const float v = warp_reduce_sum(acc[rr][t]);
            if (lane == 0u) s_red[warp][rr][t] = v;
        }
    }
    __syncthreads();
    if (warp == 0u) {
#pragma unroll
        for (uint32_t rr = 0u; rr < R_CTA; ++rr) {
            const uint32_t r = r0 + rr;
            if (r < n_rows) {
                for (uint32_t t = 0u; t < n_tok; ++t) {
                    float total = (lane < 8u) ? s_red[lane][rr][t] : 0.0f;
                    total = warp_reduce_sum(total);
                    if (lane == 0u) logits[static_cast<size_t>(t) * n_rows + r] = total;
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        __threadfence();
        const unsigned int prev = atomicInc(done_counter, gridDim.x - 1u);
        s_last = (prev == gridDim.x - 1u);
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    const uint32_t n_experts = n_rows;
    if (n_tok == 2u) {
        const float lv0 = __ldcg(&logits[threadIdx.x]);
        const float lv1 = __ldcg(&logits[256u + threadIdx.x]);

        const float max_v0 = block_reduce_max(lv0, s_warp);
        const float ev0 = expf(lv0 - max_v0);
        const float sum_e0 = block_reduce_sum(ev0, s_warp);
        smem_p[threadIdx.x] = ev0 * ((sum_e0 > 0.0f) ? (1.0f / sum_e0) : 0.0f);

        const float max_v1 = block_reduce_max(lv1, s_warp);
        const float ev1 = expf(lv1 - max_v1);
        const float sum_e1 = block_reduce_sum(ev1, s_warp);
        smem_p[256u + threadIdx.x] = ev1 * ((sum_e1 > 0.0f) ? (1.0f / sum_e1) : 0.0f);
        __syncthreads();

        const uint32_t tw = warp >> 2;
        const uint32_t hw = warp & 3u;
        const uint32_t htid = threadIdx.x & 127u;
        float v0 = smem_p[tw * 256u + htid];
        uint32_t i0 = htid;
        float v1 = smem_p[tw * 256u + htid + 128u];
        uint32_t i1 = htid + 128u;
        for (uint32_t k = 0u; k < 8u; ++k) {
            const bool use1 = (v1 > v0) || (v1 == v0 && i1 < i0);
            float bv = use1 ? v1 : v0;
            uint32_t bi = use1 ? i1 : i0;
            warp_argmax(bv, bi);
            if (lane == 0u) {
                smem_wtop_v[tw * 32u + hw * 8u + k] = bv;
                smem_wtop_i[tw * 32u + hw * 8u + k] = bi;
            }
            bi = __shfl_sync(0xFFFFFFFFu, bi, 0);
            if (i0 == bi) v0 = -INFINITY;
            if (i1 == bi) v1 = -INFINITY;
        }
        __syncthreads();
        if (hw == 0u) {
            float cv = smem_wtop_v[tw * 32u + lane];
            uint32_t ci = smem_wtop_i[tw * 32u + lane];
            for (uint32_t k = 0u; k < 8u; ++k) {
                float bv = cv;
                uint32_t bi = ci;
                warp_argmax(bv, bi);
                if (lane == 0u) {
                    topk_experts[static_cast<size_t>(tw) * 8u + k] = static_cast<int32_t>(bi);
                    smem_sel_w2[tw][k] = bv;
                }
                bi = __shfl_sync(0xFFFFFFFFu, bi, 0);
                if (ci == bi) cv = -INFINITY;
            }
            if (lane == 0u) {
                float w_sum = 0.0f;
                for (uint32_t k = 0u; k < 8u; ++k) w_sum += smem_sel_w2[tw][k];
                const float inv_d = 1.0f / fmaxf(w_sum, LOOPY_MOE_RENORM_EPS);
                float* t_w = topk_weights + static_cast<size_t>(tw) * 8u;
                for (uint32_t k = 0u; k < 8u; ++k) t_w[k] = smem_sel_w2[tw][k] * inv_d;
            }
        }
        return;
    }

    const float lv0 = __ldcg(&logits[threadIdx.x]);
    const float lv1 = __ldcg(&logits[256u + threadIdx.x]);
    const float lv2 = __ldcg(&logits[512u + threadIdx.x]);

    const float max_v0 = block_reduce_max(lv0, s_warp);
    const float ev0 = expf(lv0 - max_v0);
    const float sum_e0 = block_reduce_sum(ev0, s_warp);
    smem_p[threadIdx.x] = ev0 * ((sum_e0 > 0.0f) ? (1.0f / sum_e0) : 0.0f);

    const float max_v1 = block_reduce_max(lv1, s_warp);
    const float ev1 = expf(lv1 - max_v1);
    const float sum_e1 = block_reduce_sum(ev1, s_warp);
    smem_p[256u + threadIdx.x] = ev1 * ((sum_e1 > 0.0f) ? (1.0f / sum_e1) : 0.0f);

    const float max_v2 = block_reduce_max(lv2, s_warp);
    const float ev2 = expf(lv2 - max_v2);
    const float sum_e2 = block_reduce_sum(ev2, s_warp);
    smem_p[512u + threadIdx.x] = ev2 * ((sum_e2 > 0.0f) ? (1.0f / sum_e2) : 0.0f);
    __syncthreads();

    const uint32_t tw = warp >> 1;
    const uint32_t hw = warp & 1u;
    const uint32_t htid = hw * 32u + lane;
    if (tw < 3u) {
        const uint32_t base = tw * 256u;
        float v0 = smem_p[base + htid];
        uint32_t i0 = htid;
        float v1 = smem_p[base + htid + 64u];
        uint32_t i1 = htid + 64u;
        float v2 = smem_p[base + htid + 128u];
        uint32_t i2 = htid + 128u;
        float v3 = smem_p[base + htid + 192u];
        uint32_t i3 = htid + 192u;
        for (uint32_t k = 0u; k < 8u; ++k) {
            const bool u01 = (v1 > v0) || (v1 == v0 && i1 < i0);
            const float va = u01 ? v1 : v0;
            const uint32_t ia = u01 ? i1 : i0;
            const bool u23 = (v3 > v2) || (v3 == v2 && i3 < i2);
            const float vb = u23 ? v3 : v2;
            const uint32_t ib = u23 ? i3 : i2;
            const bool uab = (vb > va) || (vb == va && ib < ia);
            float bv = uab ? vb : va;
            uint32_t bi = uab ? ib : ia;
            warp_argmax(bv, bi);
            if (lane == 0u) {
                smem_wtop_v[tw * 16u + hw * 8u + k] = bv;
                smem_wtop_i[tw * 16u + hw * 8u + k] = bi;
            }
            bi = __shfl_sync(0xFFFFFFFFu, bi, 0);
            if (i0 == bi) v0 = -INFINITY;
            if (i1 == bi) v1 = -INFINITY;
            if (i2 == bi) v2 = -INFINITY;
            if (i3 == bi) v3 = -INFINITY;
        }
    }
    __syncthreads();
    if (tw < 3u && hw == 0u) {
        float cv = (lane < 16u) ? smem_wtop_v[tw * 16u + lane] : -INFINITY;
        uint32_t ci = (lane < 16u) ? smem_wtop_i[tw * 16u + lane] : 0xFFFFFFFFu;
        for (uint32_t k = 0u; k < 8u; ++k) {
            float bv = cv;
            uint32_t bi = ci;
            warp_argmax(bv, bi);
            if (lane == 0u) {
                topk_experts[static_cast<size_t>(tw) * 8u + k] = static_cast<int32_t>(bi);
                smem_sel_w2[tw][k] = bv;
            }
            bi = __shfl_sync(0xFFFFFFFFu, bi, 0);
            if (ci == bi) cv = -INFINITY;
        }
        if (lane == 0u) {
            float w_sum = 0.0f;
            for (uint32_t k = 0u; k < 8u; ++k) w_sum += smem_sel_w2[tw][k];
            const float inv_d = 1.0f / fmaxf(w_sum, LOOPY_MOE_RENORM_EPS);
            float* t_w = topk_weights + static_cast<size_t>(tw) * 8u;
            for (uint32_t k = 0u; k < 8u; ++k) t_w[k] = smem_sel_w2[tw][k] * inv_d;
        }
    }
}

extern "C" int loopy_cuda_qwen4_router_gemv_topk_f32_ntok(
    uint64_t stream, uint64_t w_f32, uint32_t n_rows, uint32_t n_cols, uint64_t x, uint32_t n_tok,
    uint64_t logits, uint32_t top_k, uint64_t topk_experts, uint64_t topk_weights, uint64_t done_counter
) {
    if (n_tok < 2u || n_tok > 16u || !qwen4_f32_gemv1_small_m(n_rows, n_cols) || done_counter == 0u
        || top_k == 0u || top_k > 32u || top_k > n_rows) {
        return -1;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const int router_atomic = qwen4_router_atomic_mode();
    if (router_atomic > 0 && n_rows == 256u && n_cols == 2048u && top_k == 8u && n_tok >= 2u && n_tok <= 4u) {
        auto launch_at = [&](auto tc_tag) {
            constexpr uint32_t TC = decltype(tc_tag)::value;
            if (router_atomic == 2) {
                loopy_launch_pdl(qwen4_router_gemv_topk_atomic_f32_kernel<TC, 2u, false>, 128u, 256u, 0, st,
                    reinterpret_cast<const float*>(w_f32), n_rows, n_cols, reinterpret_cast<const float*>(x),
                    n_tok, reinterpret_cast<float*>(logits), reinterpret_cast<int32_t*>(topk_experts),
                    reinterpret_cast<float*>(topk_weights), reinterpret_cast<unsigned int*>(done_counter));
            } else if (router_atomic == 3) {
                loopy_launch_pdl(qwen4_router_gemv_topk_atomic_f32_kernel<TC, 1u, true>, 256u, 256u, 0, st,
                    reinterpret_cast<const float*>(w_f32), n_rows, n_cols, reinterpret_cast<const float*>(x),
                    n_tok, reinterpret_cast<float*>(logits), reinterpret_cast<int32_t*>(topk_experts),
                    reinterpret_cast<float*>(topk_weights), reinterpret_cast<unsigned int*>(done_counter));
            } else if (router_atomic == 4) {
                loopy_launch_pdl(qwen4_router_gemv_topk_atomic_f32_kernel<TC, 2u, true>, 128u, 256u, 0, st,
                    reinterpret_cast<const float*>(w_f32), n_rows, n_cols, reinterpret_cast<const float*>(x),
                    n_tok, reinterpret_cast<float*>(logits), reinterpret_cast<int32_t*>(topk_experts),
                    reinterpret_cast<float*>(topk_weights), reinterpret_cast<unsigned int*>(done_counter));
            } else {
                loopy_launch_pdl(qwen4_router_gemv_topk_atomic_f32_kernel<TC, 1u, false>, 256u, 256u, 0, st,
                    reinterpret_cast<const float*>(w_f32), n_rows, n_cols, reinterpret_cast<const float*>(x),
                    n_tok, reinterpret_cast<float*>(logits), reinterpret_cast<int32_t*>(topk_experts),
                    reinterpret_cast<float*>(topk_weights), reinterpret_cast<unsigned int*>(done_counter));
            }
        };
        if (n_tok == 2u) launch_at(std::integral_constant<uint32_t, 2u>{});
        else if (n_tok == 3u) launch_at(std::integral_constant<uint32_t, 3u>{});
        else launch_at(std::integral_constant<uint32_t, 4u>{});
        return static_cast<int>(cudaGetLastError());
    }
    const int nofence = qwen4_router_nofence_mode();
    static const int router_rcta1 = [] {
        const char* e = getenv("LOOPY_QWEN4_ROUTER_RCTA1");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 2;
    }();
    if (nofence > 0 && n_rows == 256u && n_cols == 2048u && top_k == 8u && n_tok >= 2u && n_tok <= 16u) {
        auto launch_nf = [&](auto tc_tag) {
            constexpr uint32_t TC = decltype(tc_tag)::value;
            if (n_tok >= 5u) {
                if (router_rcta1 != 0) {
                    loopy_launch_pdl(qwen4_router_gemv_f32_nofence_kernel<TC, 1u, true>, 256u, 256u, 0, st,
                        reinterpret_cast<const float*>(w_f32), n_rows, n_cols, reinterpret_cast<const float*>(x),
                        n_tok, reinterpret_cast<float*>(logits));
                } else {
                    qwen4_router_gemv_f32_nofence_kernel<TC, 2u, false><<<128u, 256u, 0, st>>>(
                        reinterpret_cast<const float*>(w_f32), n_rows, n_cols, reinterpret_cast<const float*>(x),
                        n_tok, reinterpret_cast<float*>(logits));
                }
            } else if (nofence == 2) {
                loopy_launch_pdl(qwen4_router_gemv_f32_nofence_kernel<TC, 2u>, 128u, 256u, 0, st,
                    reinterpret_cast<const float*>(w_f32), n_rows, n_cols, reinterpret_cast<const float*>(x),
                    n_tok, reinterpret_cast<float*>(logits));
            } else {
                loopy_launch_pdl(qwen4_router_gemv_f32_nofence_kernel<TC, 1u>, 256u, 256u, 0, st,
                    reinterpret_cast<const float*>(w_f32), n_rows, n_cols, reinterpret_cast<const float*>(x),
                    n_tok, reinterpret_cast<float*>(logits));
            }
        };
        if (n_tok == 2u) launch_nf(std::integral_constant<uint32_t, 2u>{});
        else if (n_tok == 3u) launch_nf(std::integral_constant<uint32_t, 3u>{});
        else if (n_tok == 4u) launch_nf(std::integral_constant<uint32_t, 4u>{});
        else if (n_tok <= 8u) launch_nf(std::integral_constant<uint32_t, 8u>{});
        else launch_nf(std::integral_constant<uint32_t, 16u>{});
        const int sm_warp = qwen4_router_sm_warp_mode();
        if (n_tok >= 5u) {
            if (sm_warp == 2) {
                qwen4_router_softmax_topk_warp_kernel<true, false><<<n_tok, 32u, 0, st>>>(
                    reinterpret_cast<const float*>(logits), n_tok,
                    reinterpret_cast<int32_t*>(topk_experts), reinterpret_cast<float*>(topk_weights));
            } else if (sm_warp == 1) {
                qwen4_router_softmax_topk_warp_kernel<false, false><<<n_tok, 32u, 0, st>>>(
                    reinterpret_cast<const float*>(logits), n_tok,
                    reinterpret_cast<int32_t*>(topk_experts), reinterpret_cast<float*>(topk_weights));
            } else {
                loopy_launch_pdl(qwen4_router_softmax_topk_fast_kernel, n_tok, 256u, 0, st,
                    reinterpret_cast<const float*>(logits), n_tok,
                    reinterpret_cast<int32_t*>(topk_experts), reinterpret_cast<float*>(topk_weights));
            }
        } else {
            if (sm_warp == 2) {
                loopy_launch_pdl(qwen4_router_softmax_topk_warp_kernel<true>, n_tok, 32u, 0, st,
                    reinterpret_cast<const float*>(logits), n_tok,
                    reinterpret_cast<int32_t*>(topk_experts), reinterpret_cast<float*>(topk_weights));
            } else if (sm_warp == 1) {
                loopy_launch_pdl(qwen4_router_softmax_topk_warp_kernel<false>, n_tok, 32u, 0, st,
                    reinterpret_cast<const float*>(logits), n_tok,
                    reinterpret_cast<int32_t*>(topk_experts), reinterpret_cast<float*>(topk_weights));
            } else {
                loopy_launch_pdl(qwen4_router_softmax_topk_fast_kernel, n_tok, 256u, 0, st,
                    reinterpret_cast<const float*>(logits), n_tok,
                    reinterpret_cast<int32_t*>(topk_experts), reinterpret_cast<float*>(topk_weights));
            }
        }
        return static_cast<int>(cudaGetLastError());
    }
    static const int router_1wave = [] {
        const char* e = getenv("LOOPY_QWEN4_ROUTER_1WAVE");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 0;
    }();
    if (router_1wave > 0 && n_rows == 256u && top_k == 8u && (n_tok == 2u || n_tok == 3u)) {
        const size_t smem = static_cast<size_t>(n_tok) * n_cols * sizeof(float);
        auto launch_1w = [&](uint32_t r_cta, size_t dyn_smem, auto kfn) {
            loopy_launch_pdl(kfn, n_rows / r_cta, 256, dyn_smem, st,
                reinterpret_cast<const float*>(w_f32), n_rows, n_cols, reinterpret_cast<const float*>(x), n_tok,
                reinterpret_cast<float*>(logits), top_k, reinterpret_cast<int32_t*>(topk_experts),
                reinterpret_cast<float*>(topk_weights), reinterpret_cast<unsigned int*>(done_counter));
        };
        if (router_1wave == 3) {
            if (n_tok == 2u) launch_1w(4u, 0u, qwen4_router_gemv_topk_f32_1wave_kernel<2u, 4u, false>);
            else             launch_1w(4u, 0u, qwen4_router_gemv_topk_f32_1wave_kernel<3u, 4u, false>);
            return static_cast<int>(cudaGetLastError());
        } else if (smem <= 44u * 1024u) {
            if (router_1wave == 2) {
                if (n_tok == 2u) launch_1w(2u, smem, qwen4_router_gemv_topk_f32_1wave_kernel<2u, 2u, true>);
                else             launch_1w(2u, smem, qwen4_router_gemv_topk_f32_1wave_kernel<3u, 2u, true>);
            } else {
                if (n_tok == 2u) launch_1w(4u, smem, qwen4_router_gemv_topk_f32_1wave_kernel<2u, 4u, true>);
                else             launch_1w(4u, smem, qwen4_router_gemv_topk_f32_1wave_kernel<3u, 4u, true>);
            }
            return static_cast<int>(cudaGetLastError());
        }
    }
    const bool warp_topk = qwen4_router_warp_topk_enabled() && (n_rows == 256u) && (top_k == 8u);
    const bool fast_t3 = qwen4_router_t3_fast_enabled();
    auto launch_tc = [&](auto kern) {
        loopy_launch_pdl(kern, n_rows, 256, 0, st,
            reinterpret_cast<const float*>(w_f32), n_rows, n_cols, reinterpret_cast<const float*>(x), n_tok,
            reinterpret_cast<float*>(logits), top_k, reinterpret_cast<int32_t*>(topk_experts),
            reinterpret_cast<float*>(topk_weights), reinterpret_cast<unsigned int*>(done_counter), fast_t3);
    };
    if (n_tok <= 2u) {
        if (warp_topk) launch_tc(qwen4_router_gemv_topk_f32_ntok_kernel<2u, true>);
        else           launch_tc(qwen4_router_gemv_topk_f32_ntok_kernel<2u, false>);
    } else if (n_tok <= 4u) {
        if (warp_topk) launch_tc(qwen4_router_gemv_topk_f32_ntok_kernel<4u, true>);
        else           launch_tc(qwen4_router_gemv_topk_f32_ntok_kernel<4u, false>);
    } else if (n_tok <= 8u) {
        if (warp_topk) launch_tc(qwen4_router_gemv_topk_f32_ntok_kernel<8u, true>);
        else           launch_tc(qwen4_router_gemv_topk_f32_ntok_kernel<8u, false>);
    } else {
        if (warp_topk) launch_tc(qwen4_router_gemv_topk_f32_ntok_kernel<16u, true>);
        else           launch_tc(qwen4_router_gemv_topk_f32_ntok_kernel<16u, false>);
    }
    return static_cast<int>(cudaGetLastError());
}

// F32 GEMM for small n_rows (routers, GDN beta/alpha) and 2..16 tokens: one CTA per row and
// token tile. Per token, the arithmetic (thread striding, qwen4_dot_f4, block_reduce_sum tree)
// is exactly qwen4_gemv_f32_1tok_small_m_kernel's, so verify and decode produce bit-identical
// router logits and expert choices.
template <uint32_t TC>
__global__ void qwen4_gemm_f32_ntok_small_m_kernel(
    const float* __restrict__ w_f32,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_red[8][TC];
    const uint32_t r = blockIdx.x;
    const uint32_t t_base = blockIdx.y * TC;
    if (r >= n_rows || t_base >= n_tok) return;
    const uint32_t tc = min(TC, n_tok - t_base);
    const uint32_t c4 = n_cols >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(w_f32 + static_cast<size_t>(r) * n_cols);
    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t_base) * n_cols);
    float acc[TC];
#pragma unroll
    for (uint32_t t = 0; t < TC; ++t) acc[t] = 0.0f;
    for (uint32_t i = threadIdx.x; i < c4; i += blockDim.x) {
        const float4 wv = __ldg(&w4[i]);
#pragma unroll
        for (uint32_t t = 0; t < TC; ++t) {
            if (t < tc) acc[t] += qwen4_dot_f4(wv, loopy_ld_act(&x4[static_cast<size_t>(t) * c4 + i]));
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
            total = warp_reduce_sum(total);
            if (lane == 0u) out[static_cast<size_t>(t_base + t) * n_rows + r] = total;
        }
    }
}

// 8-token K-tiled F32 GEMM (K_TILE = 512 floats -> 16 KiB SMEM; handles any n_cols).
__global__ void qwen4_gemm_f32_ntok_kernel(
    const float* __restrict__ w_f32,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    uint32_t n_tok,
    float* __restrict__ out
) {
    extern __shared__ float qwen4_smem_f32[];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t r = blockIdx.x * n_warps + warp;

    const uint32_t t_base = blockIdx.y * 8u;
    if (t_base >= n_tok) return;
    const uint32_t tc = min(8u, n_tok - t_base);

    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if ((n_cols & 3u) == 0u) {
        const uint32_t cols4 = n_cols >> 2;
        const float4* x_base4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t_base) * n_cols);
        float4* sm4 = reinterpret_cast<float4*>(qwen4_smem_f32);
        const float4* w4 = (r < n_rows)
            ? reinterpret_cast<const float4*>(w_f32 + static_cast<size_t>(r) * n_cols)
            : nullptr;

        constexpr uint32_t kTile4 = QWEN4_KTILE_FLOATS / 4u;
        for (uint32_t k_tile = 0u; k_tile < cols4; k_tile += kTile4) {
            const uint32_t tf4 = min(kTile4, cols4 - k_tile);
            qwen4_load_ktile_f4_cta(x_base4, cols4, k_tile, tf4, tc, sm4);
            __syncthreads();

            if (r < n_rows) {
                for (uint32_t i = lane; i < tf4; i += 32u) {
                    const float4 wv = __ldg(&w4[k_tile + i]);
                    a[0] += qwen4_dot_f4(wv, sm4[i]);
                    if (tc > 1u) a[1] += qwen4_dot_f4(wv, sm4[tf4 + i]);
                    if (tc > 2u) a[2] += qwen4_dot_f4(wv, sm4[2u * tf4 + i]);
                    if (tc > 3u) a[3] += qwen4_dot_f4(wv, sm4[3u * tf4 + i]);
                    if (tc > 4u) a[4] += qwen4_dot_f4(wv, sm4[4u * tf4 + i]);
                    if (tc > 5u) a[5] += qwen4_dot_f4(wv, sm4[5u * tf4 + i]);
                    if (tc > 6u) a[6] += qwen4_dot_f4(wv, sm4[6u * tf4 + i]);
                    if (tc > 7u) a[7] += qwen4_dot_f4(wv, sm4[7u * tf4 + i]);
                }
            }
            __syncthreads();
        }
    } else if (r < n_rows) {
        const float* wrow = w_f32 + static_cast<size_t>(r) * n_cols;
        for (uint32_t i = lane; i < n_cols; i += 32u) {
            const float wv = __ldg(&wrow[i]);
            for (uint32_t ti = 0u; ti < tc; ++ti) {
                a[ti] = fmaf(wv, loopy_ld_act(&x[static_cast<size_t>(t_base + ti) * n_cols + i]), a[ti]);
            }
        }
    }

    for (uint32_t ti = 0u; ti < tc; ++ti) {
        a[ti] = warp_reduce_sum(a[ti]);
    }
    if (lane == 0u && r < n_rows) {
        for (uint32_t ti = 0u; ti < tc; ++ti) {
            out[static_cast<size_t>(t_base + ti) * n_rows + r] = a[ti];
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Routed MoE SwiGLU Kernels (256 experts, ZERO-I2F __hfma2 across all 4 qtypes)
// ---------------------------------------------------------------------------

// PX twin of qwen4_moe_dot_row_warp_h2: f32 activations in SMEM, exact integer weights.
__device__ __forceinline__ float qwen4_moe_dot_row_warp_px(
    int qtype,
    const void* p0,
    const void* p1,
    const void* p2,
    const void* p3,
    size_t row_idx,
    uint32_t cols,
    const float* __restrict__ xs,
    uint32_t lane
) {
    float acc = 0.0f;
    if (qtype == LOOPY_QTYPE_Q4_K) {
        (void)p2;
        const uint32_t nb = cols / 256u;
        const size_t row_blk = row_idx * nb;
        const uint4* qs = reinterpret_cast<const uint4*>(p0);
        const uint4* sc_dm = reinterpret_cast<const uint4*>(p1);
        const uint32_t blk_lane = lane >> 4;
        const uint32_t sub_lane = lane & 15u;
        for (uint32_t b = blk_lane; b < nb; b += 2u) {
            const size_t gi = row_blk + b;
            acc += qwen4_px_dot_q4_k_halfwarp(
                qs + gi * 8u, sc_dm + gi, xs + b * 256u, sub_lane
            );
        }
    } else if (qtype == LOOPY_QTYPE_Q6_K) {
        const uint32_t nb = cols / 256u;
        const size_t row_blk = row_idx * nb;
        const uint8_t* ql = reinterpret_cast<const uint8_t*>(p0);
        const uint8_t* qh = reinterpret_cast<const uint8_t*>(p1);
        const int8_t* sc = reinterpret_cast<const int8_t*>(p2);
        const __half* d_arr = reinterpret_cast<const __half*>(p3);
        const uint32_t blk_lane = lane >> 4;
        const uint32_t sub_lane = lane & 15u;
        for (uint32_t b = blk_lane; b < nb; b += 2u) {
            const size_t gi = row_blk + b;
            acc += dot_q6_k_f32_halfwarp(
                ql + gi * 128u, qh + gi * 64u, sc + gi * 16u, __ldg(&d_arr[gi]),
                reinterpret_cast<const float4*>(xs + b * 256u), sub_lane
            );
        }
    } else if (qtype == LOOPY_QTYPE_Q8_0) {
        const uint32_t nb = cols / 32u;
        const size_t row_blk = row_idx * nb;
        const uint2* r_qs = reinterpret_cast<const uint2*>(p0) + row_blk * 4u;
        const __half* r_sc = reinterpret_cast<const __half*>(p1) + row_blk;
        const float4* xs4 = reinterpret_cast<const float4*>(xs);
        const uint32_t blk_lane = lane >> 2;
        const uint32_t sub = lane & 3u;
        for (uint32_t b = blk_lane; b < nb; b += 8u) {
            const uint32_t idx8 = b * 4u + sub;
            acc = fmaf(__half2float(__ldg(&r_sc[b])),
                       qwen4_px_dot8(__ldg(&r_qs[idx8]), xs4[idx8 * 2u], xs4[idx8 * 2u + 1u]), acc);
        }
    } else if (qtype == LOOPY_QTYPE_Q4_0) {
        const uint32_t nb = cols / 32u;
        const size_t row_blk = row_idx * nb;
        const uint4* qs = reinterpret_cast<const uint4*>(p0);
        const __half* scales = reinterpret_cast<const __half*>(p1);
        for (uint32_t b = lane; b < nb; b += 32u) {
            const size_t gi = row_blk + b;
            acc += dot_cuda_q4_block_smem_f32(__ldg(&qs[gi]), __ldg(&scales[gi]), xs + b * 32u);
        }
    }
    return warp_reduce_sum(acc);
}

// Single-row warp dot for any of {Q4_K, Q6_K, Q8_0, Q4_0} against __half2 SMEM (zero I2F!).
__device__ __forceinline__ float qwen4_moe_dot_row_warp_h2(
    int qtype,
    const void* p0,
    const void* p1,
    const void* p2,
    const void* p3,
    size_t row_idx,
    uint32_t cols,
    const uint2* __restrict__ x_h2u2,
    uint32_t lane
) {
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_h2u2);
    const __half2* x_h2 = reinterpret_cast<const __half2*>(x_h2u2);
    float acc = 0.0f;
    if (qtype == LOOPY_QTYPE_Q4_K) {
        (void)p2;
        const uint32_t nb = cols / 256u;
        const size_t row_blk = row_idx * nb;
        const uint4* qs = reinterpret_cast<const uint4*>(p0);
        const uint4* sc_dm = reinterpret_cast<const uint4*>(p1);
        const uint32_t blk_lane = lane >> 4;
        const uint32_t sub_lane = lane & 15u;
        for (uint32_t b = blk_lane; b < nb; b += 2u) {
            const size_t gi = row_blk + b;
            acc += qwen4_dot_q4_k_h2_halfwarp(
                qs + gi * 8u, sc_dm + gi, x_u4 + b * 32u, sub_lane
            );
        }
    } else if (qtype == LOOPY_QTYPE_Q6_K) {
        const uint32_t nb = cols / 256u;
        const size_t row_blk = row_idx * nb;
        const uint8_t* ql = reinterpret_cast<const uint8_t*>(p0);
        const uint8_t* qh = reinterpret_cast<const uint8_t*>(p1);
        const int8_t* sc = reinterpret_cast<const int8_t*>(p2);
        const __half* d_arr = reinterpret_cast<const __half*>(p3);
        const uint32_t blk_lane = lane >> 4;
        const uint32_t sub_lane = lane & 15u;
        for (uint32_t b = blk_lane; b < nb; b += 2u) {
            const size_t gi = row_blk + b;
            acc += dot_q6_k_h2_halfwarp(
                ql + gi * 128u, qh + gi * 64u, sc + gi * 16u, __ldg(&d_arr[gi]),
                x_h2u2 + b * 64u, sub_lane
            );
        }
    } else if (qtype == LOOPY_QTYPE_Q8_0) {
        const uint32_t nb = cols / 32u;
        const size_t row_blk = row_idx * nb;
        const uint2* r_qs = reinterpret_cast<const uint2*>(p0) + row_blk * 4u;
        const __half* r_sc = reinterpret_cast<const __half*>(p1) + row_blk;
        const uint32_t blk_lane = lane >> 2;
        const uint32_t sub = lane & 3u;
        for (uint32_t b = blk_lane; b < nb; b += 8u) {
            const uint32_t idx8 = b * 4u + sub;
            acc += qwen4_dot_q8_x8_h2_u4(__ldg(&r_qs[idx8]), __ldg(&r_sc[b]), x_u4[idx8]);
        }
    } else if (qtype == LOOPY_QTYPE_Q4_0) {
        const uint32_t nb = cols / 32u;
        const size_t row_blk = row_idx * nb;
        const uint4* qs = reinterpret_cast<const uint4*>(p0);
        const __half* scales = reinterpret_cast<const __half*>(p1);
        for (uint32_t b = lane; b < nb; b += 32u) {
            const size_t gi = row_blk + b;
            acc += dot_cuda_q4_block_smem_h2(
                __ldg(&qs[gi]), __ldg(&scales[gi]), x_h2 + b * 16u
            );
        }
    }
    return warp_reduce_sum(acc);
}

// Accumulate 1..8 token dots for ONE K-tile [k_off .. k_off + tile_cols) in __half2 SMEM (zero I2F!).
__device__ __forceinline__ void qwen4_moe_accum_row_ktile_warp_h2(
    int qtype,
    const void* p0,
    const void* p1,
    const void* p2,
    const void* p3,
    size_t row_idx,
    uint32_t total_cols,
    uint32_t k_off,
    uint32_t tile_cols,
    const uint2* __restrict__ sm2, // [tc, tile_cols / 4] uint2 (= tile_cols halfs/tok)
    uint32_t tc,
    uint32_t lane,
    float a[8]
) {
    const uint32_t tf4 = tile_cols >> 2; // uint2 stride per token
    const uint32_t tu4 = tile_cols >> 3; // uint4 stride per token
    const uint4* sm_u4 = reinterpret_cast<const uint4*>(sm2);

    if (qtype == LOOPY_QTYPE_Q4_K) {
        (void)p2;
        const uint32_t nb_tot = total_cols / 256u;
        const uint32_t b_off = k_off / 256u;
        const uint32_t tb = tile_cols / 256u;
        const size_t row_blk = row_idx * nb_tot + b_off;
        const uint4* qs = reinterpret_cast<const uint4*>(p0);
        const uint4* sc_dm = reinterpret_cast<const uint4*>(p1);
        const uint32_t blk_lane = lane >> 4;
        const uint32_t sub_lane = lane & 15u;
        for (uint32_t lb = blk_lane; lb < tb; lb += 2u) {
            const size_t gi = row_blk + lb;
            __half2 w[8];
            float d1_x16, min1, d2_x16, min2;
            qwen4_unpack_q4_k_halfwarp_h2(
                qs + gi * 8u, sc_dm + gi, sub_lane, w, d1_x16, min1, d2_x16, min2
            );
            const uint32_t boff = lb * 32u;
            a[0] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + boff, sub_lane);
            if (tc > 1u) a[1] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + tu4 + boff, sub_lane);
            if (tc > 2u) a[2] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + 2u * tu4 + boff, sub_lane);
            if (tc > 3u) a[3] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + 3u * tu4 + boff, sub_lane);
            if (tc > 4u) a[4] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + 4u * tu4 + boff, sub_lane);
            if (tc > 5u) a[5] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + 5u * tu4 + boff, sub_lane);
            if (tc > 6u) a[6] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + 6u * tu4 + boff, sub_lane);
            if (tc > 7u) a[7] += qwen4_dot_q4_k_unpacked_h2(w, d1_x16, min1, d2_x16, min2, sm_u4 + 7u * tu4 + boff, sub_lane);
        }
    } else if (qtype == LOOPY_QTYPE_Q6_K) {
        const uint32_t nb_tot = total_cols / 256u;
        const uint32_t b_off = k_off / 256u;
        const uint32_t tb = tile_cols / 256u;
        const size_t row_blk = row_idx * nb_tot + b_off;
        const uint8_t* ql = reinterpret_cast<const uint8_t*>(p0);
        const uint8_t* qh = reinterpret_cast<const uint8_t*>(p1);
        const int8_t* sc = reinterpret_cast<const int8_t*>(p2);
        const __half* d_arr = reinterpret_cast<const __half*>(p3);
        const uint32_t blk_lane = lane >> 4;
        const uint32_t sub_lane = lane & 15u;
        const uint32_t half_idx = sub_lane >> 3;
        const uint32_t k_v = sub_lane & 7u;
        for (uint32_t lb = blk_lane; lb < tb; lb += 2u) {
            const size_t gi = row_blk + lb;
            __half2 wh[8];
            float s0, s2, s4, s6;
            unpack_q6_k_halfwarp_h2(
                ql + gi * 128u, qh + gi * 64u, sc + gi * 16u,
                sub_lane, wh, s0, s2, s4, s6
            );
            const float d = __half2float(__ldg(&d_arr[gi]));
            const uint32_t boff = lb * 64u + half_idx * 32u;
            a[0] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + boff, k_v), a[0]);
            if (tc > 1u) a[1] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + tf4 + boff, k_v), a[1]);
            if (tc > 2u) a[2] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + 2u * tf4 + boff, k_v), a[2]);
            if (tc > 3u) a[3] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + 3u * tf4 + boff, k_v), a[3]);
            if (tc > 4u) a[4] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + 4u * tf4 + boff, k_v), a[4]);
            if (tc > 5u) a[5] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + 5u * tf4 + boff, k_v), a[5]);
            if (tc > 6u) a[6] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + 6u * tf4 + boff, k_v), a[6]);
            if (tc > 7u) a[7] = fmaf(d, dot_q6_k_unpacked_h2(wh, s0, s2, s4, s6, sm2 + 7u * tf4 + boff, k_v), a[7]);
        }
    } else if (qtype == LOOPY_QTYPE_Q8_0) {
        const uint32_t nb_tot = total_cols / 32u;
        const uint32_t b_off = k_off / 32u;
        const uint32_t tb = tile_cols / 32u;
        const size_t row_blk = row_idx * nb_tot + b_off;
        const uint2* r_qs = reinterpret_cast<const uint2*>(p0) + row_blk * 4u;
        const __half* r_sc = reinterpret_cast<const __half*>(p1) + row_blk;
        const uint32_t blk_lane = lane >> 2;
        const uint32_t sub = lane & 3u;
        for (uint32_t lb = blk_lane; lb < tb; lb += 8u) {
            const uint32_t lidx = lb * 4u + sub;
            const uint2 q = __ldg(&r_qs[lidx]);
            const __half2 d2 = __half2half2(__ldg(&r_sc[lb]));
            const uint2 wa = qwen4_s8x4_to_h2u2_scaled(q.x, d2);
            const uint2 wb = qwen4_s8x4_to_h2u2_scaled(q.y, d2);
            Half2U32 w0, w1, w2, w3;
            w0.u32 = wa.x; w1.u32 = wa.y; w2.u32 = wb.x; w3.u32 = wb.y;
            a[0] += qwen4_dot_h2x4_u4(w0.h2, w1.h2, w2.h2, w3.h2, sm_u4[lidx]);
            if (tc > 1u) a[1] += qwen4_dot_h2x4_u4(w0.h2, w1.h2, w2.h2, w3.h2, sm_u4[tu4 + lidx]);
            if (tc > 2u) a[2] += qwen4_dot_h2x4_u4(w0.h2, w1.h2, w2.h2, w3.h2, sm_u4[2u * tu4 + lidx]);
            if (tc > 3u) a[3] += qwen4_dot_h2x4_u4(w0.h2, w1.h2, w2.h2, w3.h2, sm_u4[3u * tu4 + lidx]);
            if (tc > 4u) a[4] += qwen4_dot_h2x4_u4(w0.h2, w1.h2, w2.h2, w3.h2, sm_u4[4u * tu4 + lidx]);
            if (tc > 5u) a[5] += qwen4_dot_h2x4_u4(w0.h2, w1.h2, w2.h2, w3.h2, sm_u4[5u * tu4 + lidx]);
            if (tc > 6u) a[6] += qwen4_dot_h2x4_u4(w0.h2, w1.h2, w2.h2, w3.h2, sm_u4[6u * tu4 + lidx]);
            if (tc > 7u) a[7] += qwen4_dot_h2x4_u4(w0.h2, w1.h2, w2.h2, w3.h2, sm_u4[7u * tu4 + lidx]);
        }
    } else if (qtype == LOOPY_QTYPE_Q4_0) {
        const uint32_t nb_tot = total_cols / 32u;
        const uint32_t b_off = k_off / 32u;
        const uint32_t tb = tile_cols / 32u;
        const size_t row_blk = row_idx * nb_tot + b_off;
        const uint4* qs = reinterpret_cast<const uint4*>(p0);
        const __half* scales = reinterpret_cast<const __half*>(p1);
        const __half2* sm_h2 = reinterpret_cast<const __half2*>(sm2);
        const uint32_t th2 = tile_cols >> 1;
        for (uint32_t lb = lane; lb < tb; lb += 32u) {
            const size_t gi = row_blk + lb;
            __half2 wh[16];
            unpack_cuda_q4_to_h2_16(__ldg(&qs[gi]), wh);
            const float d = __half2float(__ldg(&scales[gi]));
            const uint32_t boff = lb * 16u;
            for (uint32_t ti = 0u; ti < tc; ++ti) {
                const uint4* x8 = reinterpret_cast<const uint4*>(sm_h2 + ti * th2 + boff);
                float acc_t = 0.0f;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint4 xv = x8[g];
                    Half2U32 h0, h1, h2, h3;
                    h0.u32 = xv.x; h1.u32 = xv.y; h2.u32 = xv.z; h3.u32 = xv.w;
                    const __half2 p0v = __hfma2(wh[g * 4 + 2], h2.h2, __hmul2(wh[g * 4 + 0], h0.h2));
                    const __half2 p1v = __hfma2(wh[g * 4 + 3], h3.h2, __hmul2(wh[g * 4 + 1], h1.h2));
                    const float2 f0 = __half22float2(p0v);
                    const float2 f1 = __half22float2(p1v);
                    acc_t += (f0.x + f0.y) + (f1.x + f1.y);
                }
                a[ti] = fmaf(d, acc_t, a[ti]);
            }
        }
    }
}

// Gate and up Q8_0 row dots of one warp in one loop: each iteration loads both rows' blocks, so the
// shared-expert warp waits on 8 rounds of loads instead of 16. Per lane, each accumulator sums the
// same terms in the same order as two qwen4_moe_dot_row_warp_h2 Q8_0 calls.
__device__ __forceinline__ void qwen4_dot2_q8_row_warp(
    const void* g_p0, const void* g_p1, const void* u_p0, const void* u_p1,
    size_t row_idx, uint32_t cols, const uint2* __restrict__ x_h2u2, uint32_t lane,
    float& g_out, float& u_out
) {
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_h2u2);
    const uint32_t nb = cols / 32u;
    const size_t row_blk = row_idx * nb;
    const uint2* g_qs = reinterpret_cast<const uint2*>(g_p0) + row_blk * 4u;
    const __half* g_sc = reinterpret_cast<const __half*>(g_p1) + row_blk;
    const uint2* u_qs = reinterpret_cast<const uint2*>(u_p0) + row_blk * 4u;
    const __half* u_sc = reinterpret_cast<const __half*>(u_p1) + row_blk;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    float ag = 0.0f;
    float au = 0.0f;
#pragma unroll 4
    for (uint32_t b = blk_lane; b < nb; b += 8u) {
        const uint32_t idx8 = b * 4u + sub;
        const uint2 qg = __ldg(&g_qs[idx8]);
        const __half sg = __ldg(&g_sc[b]);
        const uint2 qu = __ldg(&u_qs[idx8]);
        const __half su = __ldg(&u_sc[b]);
        const uint4 xv = x_u4[idx8];
        ag += qwen4_dot_q8_x8_h2_u4(qg, sg, xv);
        au += qwen4_dot_q8_x8_h2_u4(qu, su, xv);
    }
    g_out = warp_reduce_sum(ag);
    u_out = warp_reduce_sum(au);
}

// PX twin of qwen4_dot2_q8_row_warp: per lane each accumulator sums the same terms in the same
// order as two qwen4_moe_dot_row_warp_px Q8_0 calls (f32 x in SMEM).
__device__ __forceinline__ void qwen4_dot2_q8_row_warp_px(
    const void* g_p0, const void* g_p1, const void* u_p0, const void* u_p1,
    size_t row_idx, uint32_t cols, const float* __restrict__ xs, uint32_t lane,
    float& g_out, float& u_out
) {
    const float4* xs4 = reinterpret_cast<const float4*>(xs);
    const uint32_t nb = cols / 32u;
    const size_t row_blk = row_idx * nb;
    const uint2* g_qs = reinterpret_cast<const uint2*>(g_p0) + row_blk * 4u;
    const __half* g_sc = reinterpret_cast<const __half*>(g_p1) + row_blk;
    const uint2* u_qs = reinterpret_cast<const uint2*>(u_p0) + row_blk * 4u;
    const __half* u_sc = reinterpret_cast<const __half*>(u_p1) + row_blk;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    float ag = 0.0f;
    float au = 0.0f;
#pragma unroll 4
    for (uint32_t b = blk_lane; b < nb; b += 8u) {
        const uint32_t idx8 = b * 4u + sub;
        const uint2 qg = __ldg(&g_qs[idx8]);
        const __half sg = __ldg(&g_sc[b]);
        const uint2 qu = __ldg(&u_qs[idx8]);
        const __half su = __ldg(&u_sc[b]);
        const float4 x0 = xs4[idx8 * 2u];
        const float4 x1 = xs4[idx8 * 2u + 1u];
        ag = fmaf(__half2float(sg), qwen4_px_dot8(qg, x0, x1), ag);
        au = fmaf(__half2float(su), qwen4_px_dot8(qu, x0, x1), au);
    }
    g_out = warp_reduce_sum(ag);
    u_out = warp_reduce_sum(au);
}

static bool qwen4_moe_sh2_enabled() {
    static const bool on = [] {
        const char* e = getenv("LOOPY_QWEN4_MOE_SH2");
        return !(e != nullptr && e[0] == '0');
    }();
    return on;
}

// Output rows per CTA of the direct MoE kernels (gate_up: 32 threads per row, down: 64). Each
// CTA stages the whole activation vector in SMEM, so more rows per CTA means less staging per
// row; the per-row arithmetic does not depend on it. LOOPY_QWEN4_MOE_ROWS8: 0 (default) = 4 rows
// always, 1 = 8 rows when n_tok >= 2, 2 = 8 rows always. 8 rows measured slower on MTP and
// batch 8/16 (job intB-g12), so it stays off.
static uint32_t qwen4_moe_direct_rows(uint32_t n_tok) {
    static const int mode = [] {
        const char* e = getenv("LOOPY_QWEN4_MOE_ROWS8");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 0;
    }();
    return (mode >= 2 || (mode == 1 && n_tok >= 2u)) ? 8u : 4u;
}

static inline int qwen4_moe_dedup_mode() {
    static const int v = [] {
        const char* e = getenv("LOOPY_QWEN4_MOE_DEDUP");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 0;
    }();
    return v;
}

static inline int qwen4_moe_dedup_rows() {
    static const int v = [] {
        const char* e = getenv("LOOPY_QWEN4_MOE_DEDUP_R8");
        return (e != nullptr && e[0] == '1') ? 8 : 4;
    }();
    return v;
}

// Direct 1..16-token MoE Gate + Up + SwiGLU kernel (grid.z = n_tok, 4 KiB __half2 SMEM, zero-I2F dual-Q4_K & Q8_0!).
// Eliminates Qwen4MoePlan + empty CTAs + slot_out roundtrip, and keeps n_tok=1..16 bit-identical!
template <bool SH2, bool PX, bool LDG256 = false, bool DIRECT_Q4K = false, bool T_FAST = false>
__global__ void qwen4_moe_1tok_gate_up_swiglu_kernel(
    const int32_t* __restrict__ topk_experts,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* __restrict__ x,
    int gate_qtype, const void* gate_p0, const void* gate_p1, const void* gate_p2, const void* gate_p3,
    int up_qtype,   const void* up_p0,   const void* up_p1,   const void* up_p2,   const void* up_p3,
    float* __restrict__ slot_inter,
    // Optional fused shared expert (slot index top_k). sh_g_p0 == nullptr disables it.
    int sh_qtype, const void* sh_g_p0, const void* sh_g_p1, const void* sh_u_p0, const void* sh_u_p1,
    const float* __restrict__ sh_gate_inp,
    float* __restrict__ sh_gate_out
) {
    constexpr bool px = PX;
    LOOPY_PDL_ENTRY();
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_red[8];
    const bool has_sh = (sh_g_p0 != nullptr);
    const uint32_t slots = top_k + (has_sh ? 1u : 0u);
    const uint32_t t = T_FAST ? blockIdx.x : blockIdx.z;
    const uint32_t local_slot = blockIdx.y;
    const uint32_t row_tile = T_FAST ? blockIdx.z : blockIdx.x;
    if (t >= n_tok || local_slot >= slots) return;
    const size_t global_slot = static_cast<size_t>(t) * slots + local_slot;

    if (px) {
        qwen4_load_f32_smem_cta(x + static_cast<size_t>(t) * d, d, qwen4_smem_f32);
    } else {
        qwen4_load_f32_to_h2_smem_cta(
            x + static_cast<size_t>(t) * d, d, reinterpret_cast<uint2*>(qwen4_smem_f32)
        );
    }
    __syncthreads();

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t r = row_tile * n_warps + warp;

    if (has_sh && local_slot == top_k) {
        if (row_tile == 0u) {
            // Shared-expert scalar gate: sigmoid(gate_inp . x) in FP32.
            const float* xt = x + static_cast<size_t>(t) * d;
            if (sh_gate_inp != nullptr) {
                // Threads 0..127 with stride 128 whatever the CTA width (4 or 8 warps), so the
                // gate has the same bits for every launch shape (warps 4..7 add exact zeros).
                float gdot = 0.0f;
                if (threadIdx.x < 128u) {
                    for (uint32_t i = threadIdx.x; i < d; i += 128u) gdot = fmaf(__ldg(&sh_gate_inp[i]), loopy_ld_act(&xt[i]), gdot);
                }
                gdot = block_reduce_sum(gdot, s_red);
                if (threadIdx.x == 0u) sh_gate_out[t] = qwen4_sigmoid_f32(gdot);
            } else if (threadIdx.x == 0u) {
                sh_gate_out[t] = 1.0f;
            }
        }
        if (r >= moe_ff) return;
        const uint2* sm2s = reinterpret_cast<const uint2*>(qwen4_smem_f32);
        float g_sh, u_sh;
        if (px) {
            if (SH2 && sh_qtype == LOOPY_QTYPE_Q8_0) {
                qwen4_dot2_q8_row_warp_px(sh_g_p0, sh_g_p1, sh_u_p0, sh_u_p1, r, d, qwen4_smem_f32, lane, g_sh, u_sh);
            } else {
                g_sh = qwen4_moe_dot_row_warp_px(sh_qtype, sh_g_p0, sh_g_p1, nullptr, nullptr, r, d, qwen4_smem_f32, lane);
                u_sh = qwen4_moe_dot_row_warp_px(sh_qtype, sh_u_p0, sh_u_p1, nullptr, nullptr, r, d, qwen4_smem_f32, lane);
            }
        } else if (SH2 && sh_qtype == LOOPY_QTYPE_Q8_0) {
            qwen4_dot2_q8_row_warp(sh_g_p0, sh_g_p1, sh_u_p0, sh_u_p1, r, d, sm2s, lane, g_sh, u_sh);
        } else {
            g_sh = qwen4_moe_dot_row_warp_h2(sh_qtype, sh_g_p0, sh_g_p1, nullptr, nullptr, r, d, sm2s, lane);
            u_sh = qwen4_moe_dot_row_warp_h2(sh_qtype, sh_u_p0, sh_u_p1, nullptr, nullptr, r, d, sm2s, lane);
        }
        if (lane == 0u) {
            slot_inter[global_slot * moe_ff + r] = qwen4_silu_f32(g_sh) * u_sh;
        }
        return;
    }
    if (r >= moe_ff) return;

    const int32_t exp_id = loopy_ld_act(&topk_experts[static_cast<size_t>(t) * top_k + local_slot]);
    if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) {
        if (lane == 0u) {
            slot_inter[global_slot * moe_ff + r] = 0.0f;
        }
        return;
    }

    const uint2* sm2 = reinterpret_cast<const uint2*>(qwen4_smem_f32);
    const size_t exp_row = static_cast<size_t>(exp_id) * moe_ff + r;

    float g_val = 0.0f;
    float u_val = 0.0f;

    if (px && gate_qtype == LOOPY_QTYPE_Q4_K && up_qtype == LOOPY_QTYPE_Q4_K) {
        // Gate and up in one loop; each accumulator matches qwen4_moe_dot_row_warp_px Q4_K.
        (void)gate_p2;
        (void)up_p2;
        const uint32_t nb = d / 256u;
        const size_t row_blk = exp_row * nb;
        const uint4* g_qs = reinterpret_cast<const uint4*>(gate_p0);
        const uint4* g_sc_dm = reinterpret_cast<const uint4*>(gate_p1);
        const uint4* u_qs = reinterpret_cast<const uint4*>(up_p0);
        const uint4* u_sc_dm = reinterpret_cast<const uint4*>(up_p1);
        const uint32_t blk_lane = lane >> 4;
        const uint32_t sub_lane = lane & 15u;
        if constexpr (DIRECT_Q4K && px) {
            if (nb == 8u) {
                qwen4_moe_gate_up_q4_k_nb8_direct_ldg256(
                    g_qs, g_sc_dm, u_qs, u_sc_dm, row_blk, qwen4_smem_f32, lane, g_val, u_val);
            } else {
                float acc_g = 0.0f;
                float acc_u = 0.0f;
                for (uint32_t b = blk_lane; b < nb; b += 2u) {
                    const size_t gi = row_blk + b;
                    float dg = 0.0f, du = 0.0f;
                    qwen4_px_dot_q4_k_halfwarp_dual(
                        g_qs + gi * 8u, g_sc_dm + gi,
                        u_qs + gi * 8u, u_sc_dm + gi,
                        qwen4_smem_f32 + b * 256u, sub_lane, dg, du);
                    acc_g += dg;
                    acc_u += du;
                }
                g_val = warp_reduce_sum(acc_g);
                u_val = warp_reduce_sum(acc_u);
            }
        } else if constexpr (LDG256 && px) {
            if (nb == 8u) {
                qwen4_moe_gate_up_q4_k_nb8_ldg256(
                    g_qs, g_sc_dm, u_qs, u_sc_dm, row_blk, qwen4_smem_f32, lane, g_val, u_val);
            } else {
                float acc_g = 0.0f;
                float acc_u = 0.0f;
                for (uint32_t b = blk_lane; b < nb; b += 2u) {
                    const size_t gi = row_blk + b;
                    float dg = 0.0f, du = 0.0f;
                    qwen4_px_dot_q4_k_halfwarp_dual(
                        g_qs + gi * 8u, g_sc_dm + gi,
                        u_qs + gi * 8u, u_sc_dm + gi,
                        qwen4_smem_f32 + b * 256u, sub_lane, dg, du);
                    acc_g += dg;
                    acc_u += du;
                }
                g_val = warp_reduce_sum(acc_g);
                u_val = warp_reduce_sum(acc_u);
            }
        } else {
            float acc_g = 0.0f;
            float acc_u = 0.0f;
            for (uint32_t b = blk_lane; b < nb; b += 2u) {
                const size_t gi = row_blk + b;
                float dg = 0.0f, du = 0.0f;
                qwen4_px_dot_q4_k_halfwarp_dual(
                    g_qs + gi * 8u, g_sc_dm + gi,
                    u_qs + gi * 8u, u_sc_dm + gi,
                    qwen4_smem_f32 + b * 256u, sub_lane, dg, du);
                acc_g += dg;
                acc_u += du;
            }
            g_val = warp_reduce_sum(acc_g);
            u_val = warp_reduce_sum(acc_u);
        }
    } else if (px) {
        g_val = qwen4_moe_dot_row_warp_px(
            gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3, exp_row, d, qwen4_smem_f32, lane
        );
        u_val = qwen4_moe_dot_row_warp_px(
            up_qtype, up_p0, up_p1, up_p2, up_p3, exp_row, d, qwen4_smem_f32, lane
        );
    } else if (gate_qtype == LOOPY_QTYPE_Q4_K && up_qtype == LOOPY_QTYPE_Q4_K) {
        (void)gate_p2;
        (void)up_p2;
        const uint32_t nb = d / 256u;
        const size_t row_blk = exp_row * nb;
        const uint4* g_qs = reinterpret_cast<const uint4*>(gate_p0);
        const uint4* g_sc_dm = reinterpret_cast<const uint4*>(gate_p1);
        const uint4* u_qs = reinterpret_cast<const uint4*>(up_p0);
        const uint4* u_sc_dm = reinterpret_cast<const uint4*>(up_p1);

        const uint4* sm_u4 = reinterpret_cast<const uint4*>(qwen4_smem_f32);
        const uint32_t blk_lane = lane >> 4;
        const uint32_t sub_lane = lane & 15u;
        const uint32_t g_idx = sub_lane >> 2;
        const uint32_t c_idx = sub_lane & 3u;
        const uint32_t base_off = g_idx * 8u + c_idx;
        const uint32_t flip = (g_idx & 1u) << 2;

        float acc_g = 0.0f;
        float acc_u = 0.0f;
        for (uint32_t b = blk_lane; b < nb; b += 2u) {
            const size_t gi = row_blk + b;
            const uint4* xb = sm_u4 + b * 32u;
            const uint4 va = xb[base_off + flip];
            const uint4 vb = xb[base_off + (4u - flip)];
            const uint4 xlo = flip ? vb : va;
            const uint4 xhi = flip ? va : vb;
            const float lo_sum = qwen4_sum_h2x4_u4(xlo);
            const float hi_sum = qwen4_sum_h2x4_u4(xhi);

            __half2 wg[8];
            float gd1, gmin1, gd2, gmin2;
            qwen4_unpack_q4_k_halfwarp_h2(
                g_qs + gi * 8u, g_sc_dm + gi, sub_lane, wg, gd1, gmin1, gd2, gmin2
            );
            acc_g += fmaf(gd1, qwen4_dot_h2x4_u4(wg[0], wg[1], wg[2], wg[3], xlo),
                     fmaf(-gmin1, lo_sum,
                     fmaf(gd2, qwen4_dot_h2x4_u4(wg[4], wg[5], wg[6], wg[7], xhi), -gmin2 * hi_sum)));

            __half2 wu[8];
            float ud1, umin1, ud2, umin2;
            qwen4_unpack_q4_k_halfwarp_h2(
                u_qs + gi * 8u, u_sc_dm + gi, sub_lane, wu, ud1, umin1, ud2, umin2
            );
            acc_u += fmaf(ud1, qwen4_dot_h2x4_u4(wu[0], wu[1], wu[2], wu[3], xlo),
                     fmaf(-umin1, lo_sum,
                     fmaf(ud2, qwen4_dot_h2x4_u4(wu[4], wu[5], wu[6], wu[7], xhi), -umin2 * hi_sum)));
        }
        g_val = warp_reduce_sum(acc_g);
        u_val = warp_reduce_sum(acc_u);
    } else {
        g_val = qwen4_moe_dot_row_warp_h2(
            gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3, exp_row, d, sm2, lane
        );
        u_val = qwen4_moe_dot_row_warp_h2(
            up_qtype, up_p0, up_p1, up_p2, up_p3, exp_row, d, sm2, lane
        );
    }

    if (lane == 0u) {
        slot_inter[global_slot * moe_ff + r] = qwen4_silu_f32(g_val) * u_val;
    }
}

// Gate_up kernel for the PX mode, LOOPY_QWEN4_MOE_SH2, LOOPY_QWEN4_LDG256, LOOPY_QWEN4_MOE_Q4K_DIRECT, and T_FAST.
template <bool T_FAST>
static auto qwen4_moe_gate_up_kernel_for_t(int px, bool ldg256, bool direct_q4k) {
    const bool sh2 = qwen4_moe_sh2_enabled();
    if (direct_q4k && px) {
        return sh2 ? qwen4_moe_1tok_gate_up_swiglu_kernel<true, true, false, true, T_FAST>
                   : qwen4_moe_1tok_gate_up_swiglu_kernel<false, true, false, true, T_FAST>;
    }
    if (ldg256) {
        return px ? (sh2 ? qwen4_moe_1tok_gate_up_swiglu_kernel<true, true, true, false, T_FAST> : qwen4_moe_1tok_gate_up_swiglu_kernel<false, true, true, false, T_FAST>)
                  : (sh2 ? qwen4_moe_1tok_gate_up_swiglu_kernel<true, false, true, false, T_FAST> : qwen4_moe_1tok_gate_up_swiglu_kernel<false, false, true, false, T_FAST>);
    }
    return px ? (sh2 ? qwen4_moe_1tok_gate_up_swiglu_kernel<true, true, false, false, T_FAST> : qwen4_moe_1tok_gate_up_swiglu_kernel<false, true, false, false, T_FAST>)
              : (sh2 ? qwen4_moe_1tok_gate_up_swiglu_kernel<true, false, false, false, T_FAST> : qwen4_moe_1tok_gate_up_swiglu_kernel<false, false, false, false, T_FAST>);
}

static auto qwen4_moe_gate_up_kernel_for(int px, bool ldg256, bool direct_q4k) {
    return qwen4_moe_gate_up_kernel_for_t<false>(px, ldg256, direct_q4k);
}

// Direct 1..16-token MoE Down + Weighted Reduce across top_k experts (grid.y = n_tok, 8 KiB __half2 SMEM, zero-I2F!).
template <bool PX, bool PRE_SH = false, bool PIPE_Q4K = false, bool DIRECT_Q4K = false>
__global__ void qwen4_moe_1tok_down_reduce_kernel(
    const int32_t* __restrict__ topk_experts,
    const float* __restrict__ topk_weights,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* __restrict__ slot_inter,
    int down_qtype, const void* down_p0, const void* down_p1, const void* down_p2, const void* down_p3,
    float* __restrict__ moe_out,
    // Optional fused shared expert down (slot top_k), weighted by sh_gate[t]. nullptr disables it.
    int sh_qtype, const void* sh_d_p0, const void* sh_d_p1,
    const float* __restrict__ sh_gate
) {
    constexpr bool px = PX;
    const uint32_t rows_per_cta_pre = blockDim.x >> 6;
    const uint32_t r_pre = blockIdx.x * rows_per_cta_pre + (threadIdx.x >> 6);
    const uint32_t row_tid_pre = threadIdx.x & 63u;
    const uint32_t sh_nb_pre = moe_ff / 32u;
    const uint32_t sh_b_pre = row_tid_pre >> 2;
    const uint32_t sh_sub_pre = row_tid_pre & 3u;
    uint2 pre_sh_q = make_uint2(0u, 0u);
    __half pre_sh_d = __float2half(0.0f);
    if constexpr (PRE_SH && px) {
        if (sh_d_p0 != nullptr && sh_qtype == LOOPY_QTYPE_Q8_0 && r_pre < d && sh_b_pre < sh_nb_pre) {
            const size_t gi_pre = static_cast<size_t>(r_pre) * sh_nb_pre + sh_b_pre;
            const uint2* w_u2 = reinterpret_cast<const uint2*>(sh_d_p0);
            const __half* scales = reinterpret_cast<const __half*>(sh_d_p1);
            pre_sh_q = __ldg(&w_u2[gi_pre * 4u + sh_sub_pre]);
            pre_sh_d = __ldg(&scales[gi_pre]);
        }
    }
    LOOPY_PDL_ENTRY();
    extern __shared__ float qwen4_smem_f32[];
    __shared__ int32_t s_exp[16];
    __shared__ float s_w[16];
    __shared__ float s_part[16];

    const bool has_sh = (sh_d_p0 != nullptr);
    const uint32_t slots = top_k + (has_sh ? 1u : 0u);
    const uint32_t t = blockIdx.y;
    if (t >= n_tok) return;
    const int32_t* t_exp = topk_experts + static_cast<size_t>(t) * top_k;
    const float* t_w = topk_weights + static_cast<size_t>(t) * top_k;
    const uint32_t total_inter = slots * moe_ff;
    if (threadIdx.x < top_k && threadIdx.x < 16u) {
        s_exp[threadIdx.x] = loopy_ld_act(&t_exp[threadIdx.x]);
        s_w[threadIdx.x] = loopy_ld_act(&t_w[threadIdx.x]);
    }
    if (px) {
        qwen4_load_f32_smem_cta(
            slot_inter + static_cast<size_t>(t) * total_inter, total_inter, qwen4_smem_f32
        );
    } else {
        qwen4_load_f32_to_h2_smem_cta(
            slot_inter + static_cast<size_t>(t) * total_inter,
            total_inter,
            reinterpret_cast<uint2*>(qwen4_smem_f32)
        );
    }
    __syncthreads();
    const float* inter_f = qwen4_smem_f32;
    const float4* inter_f4 = reinterpret_cast<const float4*>(qwen4_smem_f32);

    const uint2* inter_u2 = reinterpret_cast<const uint2*>(qwen4_smem_f32);
    const uint4* inter_u4 = reinterpret_cast<const uint4*>(qwen4_smem_f32);
    const __half2* inter_h2 = reinterpret_cast<const __half2*>(qwen4_smem_f32);

    // 64 threads per output row; blockDim.x = 256 (4 rows) or 512 (8 rows), same per-row math.
    const uint32_t rows_per_cta = blockDim.x >> 6;
    const uint32_t row_in_cta = threadIdx.x >> 6;
    const uint32_t row_tid = threadIdx.x & 63u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t row_base = blockIdx.x * rows_per_cta;
    const uint32_t r = row_base + row_in_cta;

    float acc = 0.0f;
    if (r < d) {
        if (down_qtype == LOOPY_QTYPE_Q4_K) {
            (void)down_p2;
            const uint32_t nb = moe_ff / 256u;
            const uint32_t total_sb = top_k * nb;
            const uint32_t hw = row_tid >> 4;
            const uint32_t sub_lane = row_tid & 15u;
            const uint4* qs = reinterpret_cast<const uint4*>(down_p0);
            const uint2* w_u2 = reinterpret_cast<const uint2*>(down_p0);
            const uint4* sc_dm = reinterpret_cast<const uint4*>(down_p1);

            if constexpr (DIRECT_Q4K && px) {
                if (top_k == 8u && moe_ff == 512u) {
                    acc = qwen4_moe_down_q4_k_direct_ldg256(
                        r, row_tid, n_experts, d, s_exp, s_w, inter_f, down_p0, down_p1);
                } else {
                    for (uint32_t flat = hw; flat < total_sb; flat += 4u) {
                        const uint32_t slot = flat / nb;
                        const uint32_t b = flat - slot * nb;
                        const int32_t exp_id = (slot < 16u) ? s_exp[slot] : loopy_ld_act(&t_exp[slot]);
                        if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) continue;
                        const float w_s = (slot < 16u) ? s_w[slot] : loopy_ld_act(&t_w[slot]);
                        const size_t gi = (static_cast<size_t>(exp_id) * d + r) * nb + b;
                        acc = fmaf(w_s, qwen4_px_dot_q4_k_halfwarp(
                            qs + gi * 8u, sc_dm + gi,
                            inter_f + (static_cast<size_t>(slot) * nb + b) * 256u, sub_lane), acc);
                    }
                }
            } else if constexpr (PIPE_Q4K && px) {
                auto load_sb = [&](uint32_t flat, bool& ok, float& w_s_out, uint32_t& slot_out, uint32_t& b_out, uint4& scdm_out, uint2& qp_out) {
                    ok = false;
                    if (flat >= total_sb) return;
                    const uint32_t slot = flat / nb;
                    const uint32_t b = flat - slot * nb;
                    const int32_t exp_id = (slot < 16u) ? s_exp[slot] : loopy_ld_act(&t_exp[slot]);
                    if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) return;
                    w_s_out = (slot < 16u) ? s_w[slot] : loopy_ld_act(&t_w[slot]);
                    const size_t gi = (static_cast<size_t>(exp_id) * d + r) * nb + b;
                    scdm_out = __ldg(&sc_dm[gi]);
                    qp_out = __ldg(&w_u2[gi * 16u + sub_lane]);
                    slot_out = slot;
                    b_out = b;
                    ok = true;
                };
                bool cur_ok = false;
                float cur_ws = 0.0f;
                uint32_t cur_slot = 0u, cur_b = 0u;
                uint4 cur_scdm = make_uint4(0u, 0u, 0u, 0u);
                uint2 cur_qp = make_uint2(0u, 0u);
                load_sb(hw, cur_ok, cur_ws, cur_slot, cur_b, cur_scdm, cur_qp);
                for (uint32_t flat = hw; flat < total_sb; flat += 4u) {
                    bool nxt_ok = false;
                    float nxt_ws = 0.0f;
                    uint32_t nxt_slot = 0u, nxt_b = 0u;
                    uint4 nxt_scdm = make_uint4(0u, 0u, 0u, 0u);
                    uint2 nxt_qp = make_uint2(0u, 0u);
                    load_sb(flat + 4u, nxt_ok, nxt_ws, nxt_slot, nxt_b, nxt_scdm, nxt_qp);
                    if (cur_ok) {
                        const float v = qwen4_px_dot_q4_k_halfwarp_vals(
                            cur_scdm, cur_qp, inter_f + (static_cast<size_t>(cur_slot) * nb + cur_b) * 256u, sub_lane);
                        acc = fmaf(cur_ws, v, acc);
                    }
                    cur_ok = nxt_ok;
                    cur_ws = nxt_ws;
                    cur_slot = nxt_slot;
                    cur_b = nxt_b;
                    cur_scdm = nxt_scdm;
                    cur_qp = nxt_qp;
                }
            } else {
                for (uint32_t flat = hw; flat < total_sb; flat += 4u) {
                    const uint32_t slot = flat / nb;
                    const uint32_t b = flat - slot * nb;
                    const int32_t exp_id = (slot < 16u) ? s_exp[slot] : loopy_ld_act(&t_exp[slot]);
                    if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) continue;
                    const float w_s = (slot < 16u) ? s_w[slot] : loopy_ld_act(&t_w[slot]);
                    const size_t gi = (static_cast<size_t>(exp_id) * d + r) * nb + b;
                    const float v = px
                        ? qwen4_px_dot_q4_k_halfwarp(
                            qs + gi * 8u, sc_dm + gi,
                            inter_f + (static_cast<size_t>(slot) * nb + b) * 256u, sub_lane)
                        : qwen4_dot_q4_k_h2_halfwarp(
                            qs + gi * 8u, sc_dm + gi,
                            inter_u4 + (static_cast<size_t>(slot) * nb + b) * 32u, sub_lane);
                    acc = fmaf(w_s, v, acc);
                }
            }
        } else if (down_qtype == LOOPY_QTYPE_Q6_K) {
            const uint32_t nb = moe_ff / 256u;
            const uint32_t total_sb = top_k * nb;
            const uint32_t hw = row_tid >> 4;
            const uint32_t sub_lane = row_tid & 15u;
            const uint8_t* ql = reinterpret_cast<const uint8_t*>(down_p0);
            const uint8_t* qh = reinterpret_cast<const uint8_t*>(down_p1);
            const int8_t* sc = reinterpret_cast<const int8_t*>(down_p2);
            const __half* d_arr = reinterpret_cast<const __half*>(down_p3);

            for (uint32_t flat = hw; flat < total_sb; flat += 4u) {
                const uint32_t slot = flat / nb;
                const uint32_t b = flat - slot * nb;
                const int32_t exp_id = (slot < 16u) ? s_exp[slot] : loopy_ld_act(&t_exp[slot]);
                if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) continue;
                const float w_s = (slot < 16u) ? s_w[slot] : loopy_ld_act(&t_w[slot]);
                const size_t gi = (static_cast<size_t>(exp_id) * d + r) * nb + b;
                const float v = px
                    ? dot_q6_k_f32_halfwarp(
                        ql + gi * 128u, qh + gi * 64u, sc + gi * 16u, __ldg(&d_arr[gi]),
                        inter_f4 + (static_cast<size_t>(slot) * nb + b) * 64u, sub_lane)
                    : dot_q6_k_h2_halfwarp(
                        ql + gi * 128u, qh + gi * 64u, sc + gi * 16u, __ldg(&d_arr[gi]),
                        inter_u2 + (static_cast<size_t>(slot) * nb + b) * 64u, sub_lane);
                acc = fmaf(w_s, v, acc);
            }
        } else if (down_qtype == LOOPY_QTYPE_Q8_0) {
            const uint32_t nb = moe_ff / 32u;
            const uint32_t total_b = top_k * nb;
            const uint32_t blk_lane = row_tid >> 2;
            const uint32_t sub = row_tid & 3u;
            const uint2* w_u2 = reinterpret_cast<const uint2*>(down_p0);
            const __half* scales = reinterpret_cast<const __half*>(down_p1);

            for (uint32_t flat = blk_lane; flat < total_b; flat += 16u) {
                const uint32_t slot = flat / nb;
                const uint32_t b = flat - slot * nb;
                const int32_t exp_id = (slot < 16u) ? s_exp[slot] : loopy_ld_act(&t_exp[slot]);
                if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) continue;
                const float w_s = (slot < 16u) ? s_w[slot] : loopy_ld_act(&t_w[slot]);
                const size_t gi = (static_cast<size_t>(exp_id) * d + r) * nb + b;
                const size_t xi = (static_cast<size_t>(slot) * nb + b) * 4u + sub;
                const float v = px
                    ? __half2float(__ldg(&scales[gi])) * qwen4_px_dot8(
                        __ldg(&w_u2[gi * 4u + sub]), inter_f4[xi * 2u], inter_f4[xi * 2u + 1u])
                    : qwen4_dot_q8_x8_h2_u4(
                        __ldg(&w_u2[gi * 4u + sub]), __ldg(&scales[gi]), inter_u4[xi]);
                acc = fmaf(w_s, v, acc);
            }
        } else if (down_qtype == LOOPY_QTYPE_Q4_0) {
            const uint32_t nb = moe_ff / 32u;
            const uint32_t total_b = top_k * nb;
            const uint4* qs = reinterpret_cast<const uint4*>(down_p0);
            const __half* scales = reinterpret_cast<const __half*>(down_p1);

            for (uint32_t flat = row_tid; flat < total_b; flat += 64u) {
                const uint32_t slot = flat / nb;
                const uint32_t b = flat - slot * nb;
                const int32_t exp_id = (slot < 16u) ? s_exp[slot] : loopy_ld_act(&t_exp[slot]);
                if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) continue;
                const float w_s = (slot < 16u) ? s_w[slot] : loopy_ld_act(&t_w[slot]);
                const size_t gi = (static_cast<size_t>(exp_id) * d + r) * nb + b;
                const float v = px
                    ? dot_cuda_q4_block_smem_f32(
                        __ldg(&qs[gi]), __ldg(&scales[gi]),
                        inter_f + (static_cast<size_t>(slot) * nb + b) * 32u)
                    : dot_cuda_q4_block_smem_h2(
                        __ldg(&qs[gi]), __ldg(&scales[gi]),
                        inter_h2 + (static_cast<size_t>(slot) * nb + b) * 16u);
                acc = fmaf(w_s, v, acc);
            }
        }
    }

    if (has_sh && r < d) {
        const float w_sh = loopy_ld_act(&sh_gate[t]);
        if (sh_qtype == LOOPY_QTYPE_Q8_0) {
            const uint32_t nb = moe_ff / 32u;
            const uint32_t blk_lane = row_tid >> 2;
            const uint32_t sub = row_tid & 3u;
            const uint2* w_u2 = reinterpret_cast<const uint2*>(sh_d_p0);
            const __half* scales = reinterpret_cast<const __half*>(sh_d_p1);
            for (uint32_t b = blk_lane; b < nb; b += 16u) {
                const size_t gi = static_cast<size_t>(r) * nb + b;
                const size_t xi = (static_cast<size_t>(top_k) * nb + b) * 4u + sub;
                const bool use_pre = (PRE_SH && px && b == blk_lane);
                const uint2 wv = use_pre ? pre_sh_q : __ldg(&w_u2[gi * 4u + sub]);
                const __half sc_h = use_pre ? pre_sh_d : __ldg(&scales[gi]);
                const float v = px
                    ? __half2float(sc_h) * qwen4_px_dot8(wv, inter_f4[xi * 2u], inter_f4[xi * 2u + 1u])
                    : qwen4_dot_q8_x8_h2_u4(wv, sc_h, inter_u4[xi]);
                acc = fmaf(w_sh, v, acc);
            }
        } else if (sh_qtype == LOOPY_QTYPE_Q4_0) {
            const uint32_t nb = moe_ff / 32u;
            const uint4* qs = reinterpret_cast<const uint4*>(sh_d_p0);
            const __half* scales = reinterpret_cast<const __half*>(sh_d_p1);
            for (uint32_t b = row_tid; b < nb; b += 64u) {
                const size_t gi = static_cast<size_t>(r) * nb + b;
                const float v = px
                    ? dot_cuda_q4_block_smem_f32(
                        __ldg(&qs[gi]), __ldg(&scales[gi]),
                        inter_f + (static_cast<size_t>(top_k) * nb + b) * 32u)
                    : dot_cuda_q4_block_smem_h2(
                        __ldg(&qs[gi]), __ldg(&scales[gi]),
                        inter_h2 + (static_cast<size_t>(top_k) * nb + b) * 16u);
                acc = fmaf(w_sh, v, acc);
            }
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        s_part[warp] = acc;
    }
    __syncthreads();

    if (threadIdx.x < rows_per_cta) {
        const uint32_t out_r = row_base + threadIdx.x;
        if (out_r < d) {
            moe_out[static_cast<size_t>(t) * d + out_r] =
                s_part[threadIdx.x * 2u] + s_part[threadIdx.x * 2u + 1u];
        }
    }
}

// Multi-row PX MoE Down + Weighted Reduce (blockDim=256, 4 row-groups * R_GRP rows/CTA).
// Loads slot_inter once per block and keeps each superblock in registers across R_GRP output rows.
template <uint32_t R_GRP, bool PRE_SH = true>
__global__ void __launch_bounds__(256) qwen4_moe_1tok_down_reduce_mr_kernel(
    const int32_t* __restrict__ topk_experts,
    const float* __restrict__ topk_weights,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* __restrict__ slot_inter,
    int down_qtype, const void* down_p0, const void* down_p1, const void* down_p2, const void* down_p3,
    float* __restrict__ moe_out,
    int sh_qtype, const void* sh_d_p0, const void* sh_d_p1,
    const float* __restrict__ sh_gate
) {
    const uint32_t grp = threadIdx.x >> 6;
    const uint32_t row_tid = threadIdx.x & 63u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t row_base_cta = blockIdx.x * (4u * R_GRP);
    const uint32_t row_base_grp = row_base_cta + grp * R_GRP;

    const uint32_t sh_nb_pre = moe_ff / 32u;
    const uint32_t sh_b_pre = row_tid >> 2;
    const uint32_t sh_sub_pre = row_tid & 3u;
    uint2 pre_sh_q[R_GRP];
    __half pre_sh_d[R_GRP];
    if constexpr (PRE_SH) {
        if (sh_d_p0 != nullptr && sh_qtype == LOOPY_QTYPE_Q8_0 && sh_b_pre < sh_nb_pre) {
            const uint2* w_u2 = reinterpret_cast<const uint2*>(sh_d_p0);
            const __half* scales = reinterpret_cast<const __half*>(sh_d_p1);
#pragma unroll
            for (uint32_t k = 0u; k < R_GRP; ++k) {
                const uint32_t rk = row_base_grp + k;
                if (rk < d) {
                    const size_t gi_pre = static_cast<size_t>(rk) * sh_nb_pre + sh_b_pre;
                    pre_sh_q[k] = __ldg(&w_u2[gi_pre * 4u + sh_sub_pre]);
                    pre_sh_d[k] = __ldg(&scales[gi_pre]);
                } else {
                    pre_sh_q[k] = make_uint2(0u, 0u);
                    pre_sh_d[k] = __float2half(0.0f);
                }
            }
        }
    }
    LOOPY_PDL_ENTRY();
    extern __shared__ float qwen4_smem_f32[];
    __shared__ int32_t s_exp[16];
    __shared__ float s_w[16];
    __shared__ float s_part[8][R_GRP];

    const bool has_sh = (sh_d_p0 != nullptr);
    const uint32_t slots = top_k + (has_sh ? 1u : 0u);
    const uint32_t t = blockIdx.y;
    if (t >= n_tok) return;
    const int32_t* t_exp = topk_experts + static_cast<size_t>(t) * top_k;
    const float* t_w = topk_weights + static_cast<size_t>(t) * top_k;
    const uint32_t total_inter = slots * moe_ff;
    if (threadIdx.x < top_k && threadIdx.x < 16u) {
        s_exp[threadIdx.x] = loopy_ld_act(&t_exp[threadIdx.x]);
        s_w[threadIdx.x] = loopy_ld_act(&t_w[threadIdx.x]);
    }
    qwen4_load_f32_smem_cta(
        slot_inter + static_cast<size_t>(t) * total_inter, total_inter, qwen4_smem_f32
    );
    __syncthreads();
    const float* inter_f = qwen4_smem_f32;
    const float4* inter_f4 = reinterpret_cast<const float4*>(qwen4_smem_f32);

    float acc[R_GRP];
#pragma unroll
    for (uint32_t k = 0u; k < R_GRP; ++k) acc[k] = 0.0f;

    if (row_base_grp < d) {
        if (down_qtype == LOOPY_QTYPE_Q4_K) {
            (void)down_p2;
            (void)down_p3;
            const uint32_t nb = moe_ff / 256u;
            const uint32_t total_sb = top_k * nb;
            const uint32_t hw = row_tid >> 4;
            const uint32_t sub_lane = row_tid & 15u;
            const uint32_t g = sub_lane >> 2;
            const uint32_t c = sub_lane & 3u;
            const uint2* w_u2 = reinterpret_cast<const uint2*>(down_p0);
            const uint4* sc_dm = reinterpret_cast<const uint4*>(down_p1);

            for (uint32_t flat = hw; flat < total_sb; flat += 4u) {
                const uint32_t slot = flat / nb;
                const uint32_t b = flat - slot * nb;
                const int32_t exp_id = (slot < 16u) ? s_exp[slot] : loopy_ld_act(&t_exp[slot]);
                if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) continue;
                const float w_s = (slot < 16u) ? s_w[slot] : loopy_ld_act(&t_w[slot]);
                const float* x_blk = inter_f + (static_cast<size_t>(slot) * nb + b) * 256u;
                const float4* xl = reinterpret_cast<const float4*>(x_blk + g * 64u + c * 8u);
                const float4* xh = reinterpret_cast<const float4*>(x_blk + g * 64u + 32u + c * 8u);
                const float4 l0 = xl[0], l1 = xl[1], h0 = xh[0], h1 = xh[1];
                const float lsum = ((l0.x + l0.y) + (l0.z + l0.w)) + ((l1.x + l1.y) + (l1.z + l1.w));
                const float hsum = ((h0.x + h0.y) + (h0.z + h0.w)) + ((h1.x + h1.y) + (h1.z + h1.w));
                const size_t exp_row_base = static_cast<size_t>(exp_id) * d + row_base_grp;
#pragma unroll
                for (uint32_t k = 0u; k < R_GRP; ++k) {
                    if (row_base_grp + k < d) {
                        const size_t gi = (exp_row_base + k) * nb + b;
                        const uint4 scdm = __ldg(&sc_dm[gi]);
                        const uint2 qp = __ldg(&w_u2[gi * 16u + sub_lane]);
                        const float v = qwen4_px_dot_q4_k_from_xlh(scdm, qp, g, l0, l1, h0, h1, lsum, hsum);
                        acc[k] = fmaf(w_s, v, acc[k]);
                    }
                }
            }
        } else if (down_qtype == LOOPY_QTYPE_Q6_K) {
            const uint32_t nb = moe_ff / 256u;
            const uint32_t total_sb = top_k * nb;
            const uint32_t hw = row_tid >> 4;
            const uint32_t sub_lane = row_tid & 15u;
            const uint32_t half_idx = sub_lane >> 3;
            const uint32_t k_q6 = sub_lane & 7u;
            const uint8_t* ql = reinterpret_cast<const uint8_t*>(down_p0);
            const uint8_t* qh = reinterpret_cast<const uint8_t*>(down_p1);
            const int8_t* sc = reinterpret_cast<const int8_t*>(down_p2);
            const __half* d_arr = reinterpret_cast<const __half*>(down_p3);

            for (uint32_t flat = hw; flat < total_sb; flat += 4u) {
                const uint32_t slot = flat / nb;
                const uint32_t b = flat - slot * nb;
                const int32_t exp_id = (slot < 16u) ? s_exp[slot] : loopy_ld_act(&t_exp[slot]);
                if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) continue;
                const float w_s = (slot < 16u) ? s_w[slot] : loopy_ld_act(&t_w[slot]);
                const float4* xh4 = inter_f4 + (static_cast<size_t>(slot) * nb + b) * 64u + half_idx * 32u;
                const float4 x0 = xh4[k_q6];
                const float4 x1 = xh4[8u + k_q6];
                const float4 x2 = xh4[16u + k_q6];
                const float4 x3 = xh4[24u + k_q6];
                const size_t exp_row_base = static_cast<size_t>(exp_id) * d + row_base_grp;
#pragma unroll
                for (uint32_t k = 0u; k < R_GRP; ++k) {
                    if (row_base_grp + k < d) {
                        const size_t gi = (exp_row_base + k) * nb + b;
                        int32_t q1, q2, q3, q4, s0, s2, s4, s6;
                        unpack_q6_k_halfwarp(ql + gi * 128u, qh + gi * 64u, sc + gi * 16u, sub_lane, q1, q2, q3, q4, s0, s2, s4, s6);
                        const float sum = fmaf(static_cast<float>(s0), dot_s8x4_f4(q1, x0),
                                          fmaf(static_cast<float>(s2), dot_s8x4_f4(q2, x1),
                                          fmaf(static_cast<float>(s4), dot_s8x4_f4(q3, x2),
                                               static_cast<float>(s6) * dot_s8x4_f4(q4, x3))));
                        const float v = __half2float(__ldg(&d_arr[gi])) * sum;
                        acc[k] = fmaf(w_s, v, acc[k]);
                    }
                }
            }
        } else if (down_qtype == LOOPY_QTYPE_Q8_0) {
            const uint32_t nb = moe_ff / 32u;
            const uint32_t total_b = top_k * nb;
            const uint32_t blk_lane = row_tid >> 2;
            const uint32_t sub = row_tid & 3u;
            const uint2* w_u2 = reinterpret_cast<const uint2*>(down_p0);
            const __half* scales = reinterpret_cast<const __half*>(down_p1);

            for (uint32_t flat = blk_lane; flat < total_b; flat += 16u) {
                const uint32_t slot = flat / nb;
                const uint32_t b = flat - slot * nb;
                const int32_t exp_id = (slot < 16u) ? s_exp[slot] : loopy_ld_act(&t_exp[slot]);
                if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) continue;
                const float w_s = (slot < 16u) ? s_w[slot] : loopy_ld_act(&t_w[slot]);
                const size_t xi = (static_cast<size_t>(slot) * nb + b) * 4u + sub;
                const float4 x0 = inter_f4[xi * 2u];
                const float4 x1 = inter_f4[xi * 2u + 1u];
                const size_t exp_row_base = static_cast<size_t>(exp_id) * d + row_base_grp;
#pragma unroll
                for (uint32_t k = 0u; k < R_GRP; ++k) {
                    if (row_base_grp + k < d) {
                        const size_t gi = (exp_row_base + k) * nb + b;
                        const float v = __half2float(__ldg(&scales[gi])) * qwen4_px_dot8(__ldg(&w_u2[gi * 4u + sub]), x0, x1);
                        acc[k] = fmaf(w_s, v, acc[k]);
                    }
                }
            }
        }
    }

    if (has_sh && sh_qtype == LOOPY_QTYPE_Q8_0 && row_base_grp < d) {
        const float w_sh = loopy_ld_act(&sh_gate[t]);
        const uint32_t nb = moe_ff / 32u;
        const uint32_t blk_lane = row_tid >> 2;
        const uint32_t sub = row_tid & 3u;
        const uint2* w_u2 = reinterpret_cast<const uint2*>(sh_d_p0);
        const __half* scales = reinterpret_cast<const __half*>(sh_d_p1);
        for (uint32_t b = blk_lane; b < nb; b += 16u) {
            const size_t xi = (static_cast<size_t>(top_k) * nb + b) * 4u + sub;
            const float4 x0 = inter_f4[xi * 2u];
            const float4 x1 = inter_f4[xi * 2u + 1u];
            const bool use_pre = (PRE_SH && b == blk_lane);
#pragma unroll
            for (uint32_t k = 0u; k < R_GRP; ++k) {
                const uint32_t rk = row_base_grp + k;
                if (rk < d) {
                    const size_t gi = static_cast<size_t>(rk) * nb + b;
                    const uint2 wv = use_pre ? pre_sh_q[k] : __ldg(&w_u2[gi * 4u + sub]);
                    const __half sc_h = use_pre ? pre_sh_d[k] : __ldg(&scales[gi]);
                    const float v = __half2float(sc_h) * qwen4_px_dot8(wv, x0, x1);
                    acc[k] = fmaf(w_sh, v, acc[k]);
                }
            }
        }
    }

#pragma unroll
    for (uint32_t k = 0u; k < R_GRP; ++k) {
        const float rsum = warp_reduce_sum(acc[k]);
        if (lane == 0u) {
            s_part[warp][k] = rsum;
        }
    }
    __syncthreads();

    if (threadIdx.x < 4u * R_GRP) {
        const uint32_t g_idx = threadIdx.x / R_GRP;
        const uint32_t k = threadIdx.x % R_GRP;
        const uint32_t out_r = row_base_cta + threadIdx.x;
        if (out_r < d) {
            moe_out[static_cast<size_t>(t) * d + out_r] =
                s_part[g_idx * 2u][k] + s_part[g_idx * 2u + 1u][k];
        }
    }
}

// 2-token (MTP verify) PX MoE Gate+Up+SwiGLU:
// - CTAs 0..row_tiles-1: fused shared-expert (Q8_0) across t=0 and t=1 with split SMEM
//   (zero bank conflicts, reads sh_g/sh_u weights once for both tokens: -89.1 MB DRAM/step).
// - CTAs row_tiles..row_tiles+2*top_k*row_tiles-1: routed slots ordered ((slot*row_tiles+rt)*2 + t)
//   for L2 reuse when adjacent tokens hit shared experts, dual Q4_K dot.
template <bool LDG256 = false, bool DIRECT_Q4K = false>
__global__ void __launch_bounds__(128) qwen4_moe_t2_gate_up_swiglu_px_kernel(
    const int32_t* __restrict__ topk_experts,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* __restrict__ x,
    int gate_qtype, const void* gate_p0, const void* gate_p1, const void* gate_p2, const void* gate_p3,
    int up_qtype,   const void* up_p0,   const void* up_p1,   const void* up_p2,   const void* up_p3,
    float* __restrict__ slot_inter,
    const void* sh_g_p0, const void* sh_g_p1, const void* sh_u_p0, const void* sh_u_p1,
    const float* __restrict__ sh_gate_inp,
    float* __restrict__ sh_gate_out
) {
    LOOPY_PDL_ENTRY();
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_red0[8];
    __shared__ float s_red1[8];
    const uint32_t slots = top_k + 1u;
    const uint32_t row_tiles = (moe_ff + 3u) >> 2;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t bid = blockIdx.x;

    if (bid < row_tiles) {
        const uint32_t r = bid * 4u + warp;
        const uint32_t d4 = d >> 2;
        const uint32_t d8 = d >> 3;
        float4* sh_x0 = reinterpret_cast<float4*>(qwen4_smem_f32);
        float4* sh_x1 = sh_x0 + d4;
        const float4* gx0 = reinterpret_cast<const float4*>(x);
        const float4* gx1 = reinterpret_cast<const float4*>(x + d);
        for (uint32_t j = threadIdx.x; j < d4; j += 128u) {
            const uint32_t dst_j = (j & 1u) * d8 + (j >> 1);
            sh_x0[dst_j] = loopy_ld_act(&gx0[j]);
            sh_x1[dst_j] = loopy_ld_act(&gx1[j]);
        }
        if (bid == 0u) {
            if (sh_gate_inp != nullptr) {
                float gdot0 = 0.0f;
                float gdot1 = 0.0f;
                for (uint32_t i = threadIdx.x; i < d; i += 128u) {
                    const float w = __ldg(&sh_gate_inp[i]);
                    gdot0 = fmaf(w, loopy_ld_act(&x[i]), gdot0);
                    gdot1 = fmaf(w, loopy_ld_act(&x[d + i]), gdot1);
                }
                gdot0 = block_reduce_sum(gdot0, s_red0);
                gdot1 = block_reduce_sum(gdot1, s_red1);
                if (threadIdx.x == 0u) {
                    sh_gate_out[0] = qwen4_sigmoid_f32(gdot0);
                    sh_gate_out[1] = qwen4_sigmoid_f32(gdot1);
                }
            } else if (threadIdx.x == 0u) {
                sh_gate_out[0] = 1.0f;
                sh_gate_out[1] = 1.0f;
            }
        }
        __syncthreads();
        if (r >= moe_ff) return;

        const uint32_t nb = d / 32u;
        const size_t row_blk = static_cast<size_t>(r) * nb;
        const uint2* g_qs = reinterpret_cast<const uint2*>(sh_g_p0) + row_blk * 4u;
        const __half* g_sc = reinterpret_cast<const __half*>(sh_g_p1) + row_blk;
        const uint2* u_qs = reinterpret_cast<const uint2*>(sh_u_p0) + row_blk * 4u;
        const __half* u_sc = reinterpret_cast<const __half*>(sh_u_p1) + row_blk;
        const uint32_t blk_lane = lane >> 2;
        const uint32_t sub = lane & 3u;
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
#pragma unroll 4
        for (uint32_t b = blk_lane; b < nb; b += 8u) {
            const uint32_t idx8 = b * 4u + sub;
            float wg[8], wu[8];
            qwen4_px_w8(__ldg(&g_qs[idx8]), wg);
            const float dsg = __half2float(__ldg(&g_sc[b]));
            qwen4_px_w8(__ldg(&u_qs[idx8]), wu);
            const float dsu = __half2float(__ldg(&u_sc[b]));

            const float4 x0a = sh_x0[idx8], x0b = sh_x0[d8 + idx8];
            const float4 x1a = sh_x1[idx8], x1b = sh_x1[d8 + idx8];
            ag0 = fmaf(dsg, qwen4_px_dot8_w(wg, x0a, x0b), ag0);
            au0 = fmaf(dsu, qwen4_px_dot8_w(wu, x0a, x0b), au0);
            ag1 = fmaf(dsg, qwen4_px_dot8_w(wg, x1a, x1b), ag1);
            au1 = fmaf(dsu, qwen4_px_dot8_w(wu, x1a, x1b), au1);
        }
        ag0 = warp_reduce_sum(ag0);
        au0 = warp_reduce_sum(au0);
        ag1 = warp_reduce_sum(ag1);
        au1 = warp_reduce_sum(au1);
        if (lane == 0u) {
            slot_inter[static_cast<size_t>(top_k) * moe_ff + r] = qwen4_silu_f32(ag0) * au0;
            slot_inter[static_cast<size_t>(slots + top_k) * moe_ff + r] = qwen4_silu_f32(ag1) * au1;
        }
        return;
    }

    const uint32_t rem = bid - row_tiles;
    const uint32_t pair = rem >> 1;
    const uint32_t t = rem & 1u;
    const uint32_t local_slot = pair / row_tiles;
    const uint32_t rt = pair - local_slot * row_tiles;
    if (local_slot >= top_k) return;
    const uint32_t r = rt * 4u + warp;

    qwen4_load_f32_smem_cta(x + static_cast<size_t>(t) * d, d, qwen4_smem_f32);
    __syncthreads();
    if (r >= moe_ff) return;

    const size_t global_slot = static_cast<size_t>(t) * slots + local_slot;
    const int32_t exp_id = loopy_ld_act(&topk_experts[static_cast<size_t>(t) * top_k + local_slot]);
    if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) {
        if (lane == 0u) slot_inter[global_slot * moe_ff + r] = 0.0f;
        return;
    }
    const size_t exp_row = static_cast<size_t>(exp_id) * moe_ff + r;
    float g_val = 0.0f, u_val = 0.0f;
    if (gate_qtype == LOOPY_QTYPE_Q4_K && up_qtype == LOOPY_QTYPE_Q4_K) {
        (void)gate_p2;
        (void)up_p2;
        const uint32_t nb = d / 256u;
        const size_t row_blk = exp_row * nb;
        const uint4* g_qs = reinterpret_cast<const uint4*>(gate_p0);
        const uint4* g_sc_dm = reinterpret_cast<const uint4*>(gate_p1);
        const uint4* u_qs = reinterpret_cast<const uint4*>(up_p0);
        const uint4* u_sc_dm = reinterpret_cast<const uint4*>(up_p1);
        const uint32_t blk_lane = lane >> 4;
        const uint32_t sub_lane = lane & 15u;
        if constexpr (DIRECT_Q4K) {
            if (nb == 8u) {
                qwen4_moe_gate_up_q4_k_nb8_direct_ldg256(
                    g_qs, g_sc_dm, u_qs, u_sc_dm, row_blk, qwen4_smem_f32, lane, g_val, u_val);
            } else {
                float acc_g = 0.0f, acc_u = 0.0f;
                for (uint32_t b = blk_lane; b < nb; b += 2u) {
                    const size_t gi = row_blk + b;
                    float dg = 0.0f, du = 0.0f;
                    qwen4_px_dot_q4_k_halfwarp_dual(
                        g_qs + gi * 8u, g_sc_dm + gi,
                        u_qs + gi * 8u, u_sc_dm + gi,
                        qwen4_smem_f32 + b * 256u, sub_lane, dg, du);
                    acc_g += dg;
                    acc_u += du;
                }
                g_val = warp_reduce_sum(acc_g);
                u_val = warp_reduce_sum(acc_u);
            }
        } else if constexpr (LDG256) {
            if (nb == 8u) {
                qwen4_moe_gate_up_q4_k_nb8_ldg256(
                    g_qs, g_sc_dm, u_qs, u_sc_dm, row_blk, qwen4_smem_f32, lane, g_val, u_val);
            } else {
                float acc_g = 0.0f, acc_u = 0.0f;
                for (uint32_t b = blk_lane; b < nb; b += 2u) {
                    const size_t gi = row_blk + b;
                    float dg = 0.0f, du = 0.0f;
                    qwen4_px_dot_q4_k_halfwarp_dual(
                        g_qs + gi * 8u, g_sc_dm + gi,
                        u_qs + gi * 8u, u_sc_dm + gi,
                        qwen4_smem_f32 + b * 256u, sub_lane, dg, du);
                    acc_g += dg;
                    acc_u += du;
                }
                g_val = warp_reduce_sum(acc_g);
                u_val = warp_reduce_sum(acc_u);
            }
        } else {
            float acc_g = 0.0f, acc_u = 0.0f;
            for (uint32_t b = blk_lane; b < nb; b += 2u) {
                const size_t gi = row_blk + b;
                float dg = 0.0f, du = 0.0f;
                qwen4_px_dot_q4_k_halfwarp_dual(
                    g_qs + gi * 8u, g_sc_dm + gi,
                    u_qs + gi * 8u, u_sc_dm + gi,
                    qwen4_smem_f32 + b * 256u, sub_lane, dg, du);
                acc_g += dg;
                acc_u += du;
            }
            g_val = warp_reduce_sum(acc_g);
            u_val = warp_reduce_sum(acc_u);
        }
    } else {
        g_val = qwen4_moe_dot_row_warp_px(gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3, exp_row, d, qwen4_smem_f32, lane);
        u_val = qwen4_moe_dot_row_warp_px(up_qtype, up_p0, up_p1, up_p2, up_p3, exp_row, d, qwen4_smem_f32, lane);
    }
    if (lane == 0u) {
        slot_inter[global_slot * moe_ff + r] = qwen4_silu_f32(g_val) * u_val;
    }
}

// 3-token (MTP K=2 verify) PX MoE Gate+Up+SwiGLU kernel matching qwen4_moe_t2_gate_up_swiglu_px_kernel:
// loads Q8_0 shared expert weights once across all 3 tokens and uses LDG256 on Q4_K routed experts.
template <bool LDG256 = false, bool DIRECT_Q4K = false>
__global__ void __launch_bounds__(128) qwen4_moe_t3_gate_up_swiglu_px_kernel(
    const int32_t* __restrict__ topk_experts,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* __restrict__ x,
    int gate_qtype, const void* gate_p0, const void* gate_p1, const void* gate_p2, const void* gate_p3,
    int up_qtype,   const void* up_p0,   const void* up_p1,   const void* up_p2,   const void* up_p3,
    float* __restrict__ slot_inter,
    const void* sh_g_p0, const void* sh_g_p1, const void* sh_u_p0, const void* sh_u_p1,
    const float* __restrict__ sh_gate_inp,
    float* __restrict__ sh_gate_out
) {
    LOOPY_PDL_ENTRY();
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_red0[8];
    __shared__ float s_red1[8];
    __shared__ float s_red2[8];
    const uint32_t slots = top_k + 1u;
    const uint32_t row_tiles = (moe_ff + 3u) >> 2;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t bid = blockIdx.x;

    if (bid < row_tiles) {
        const uint32_t r = bid * 4u + warp;
        const uint32_t d4 = d >> 2;
        const uint32_t d8 = d >> 3;
        float4* sh_x0 = reinterpret_cast<float4*>(qwen4_smem_f32);
        float4* sh_x1 = sh_x0 + d4;
        float4* sh_x2 = sh_x1 + d4;
        const float4* gx0 = reinterpret_cast<const float4*>(x);
        const float4* gx1 = reinterpret_cast<const float4*>(x + d);
        const float4* gx2 = reinterpret_cast<const float4*>(x + 2u * d);
        for (uint32_t j = threadIdx.x; j < d4; j += 128u) {
            const uint32_t dst_j = (j & 1u) * d8 + (j >> 1);
            sh_x0[dst_j] = loopy_ld_act(&gx0[j]);
            sh_x1[dst_j] = loopy_ld_act(&gx1[j]);
            sh_x2[dst_j] = loopy_ld_act(&gx2[j]);
        }
        if (bid == 0u) {
            if (sh_gate_inp != nullptr) {
                float gdot0 = 0.0f, gdot1 = 0.0f, gdot2 = 0.0f;
                for (uint32_t i = threadIdx.x; i < d; i += 128u) {
                    const float w = __ldg(&sh_gate_inp[i]);
                    gdot0 = fmaf(w, loopy_ld_act(&x[i]), gdot0);
                    gdot1 = fmaf(w, loopy_ld_act(&x[d + i]), gdot1);
                    gdot2 = fmaf(w, loopy_ld_act(&x[2u * d + i]), gdot2);
                }
                gdot0 = block_reduce_sum(gdot0, s_red0);
                gdot1 = block_reduce_sum(gdot1, s_red1);
                gdot2 = block_reduce_sum(gdot2, s_red2);
                if (threadIdx.x == 0u) {
                    sh_gate_out[0] = qwen4_sigmoid_f32(gdot0);
                    sh_gate_out[1] = qwen4_sigmoid_f32(gdot1);
                    sh_gate_out[2] = qwen4_sigmoid_f32(gdot2);
                }
            } else if (threadIdx.x == 0u) {
                sh_gate_out[0] = 1.0f;
                sh_gate_out[1] = 1.0f;
                sh_gate_out[2] = 1.0f;
            }
        }
        __syncthreads();
        if (r >= moe_ff) return;

        const uint32_t nb = d / 32u;
        const size_t row_blk = static_cast<size_t>(r) * nb;
        const uint2* g_qs = reinterpret_cast<const uint2*>(sh_g_p0) + row_blk * 4u;
        const __half* g_sc = reinterpret_cast<const __half*>(sh_g_p1) + row_blk;
        const uint2* u_qs = reinterpret_cast<const uint2*>(sh_u_p0) + row_blk * 4u;
        const __half* u_sc = reinterpret_cast<const __half*>(sh_u_p1) + row_blk;
        const uint32_t blk_lane = lane >> 2;
        const uint32_t sub = lane & 3u;
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f, ag2 = 0.0f, au2 = 0.0f;
#pragma unroll 4
        for (uint32_t b = blk_lane; b < nb; b += 8u) {
            const uint32_t idx8 = b * 4u + sub;
            float wg[8], wu[8];
            qwen4_px_w8(__ldg(&g_qs[idx8]), wg);
            const float dsg = __half2float(__ldg(&g_sc[b]));
            qwen4_px_w8(__ldg(&u_qs[idx8]), wu);
            const float dsu = __half2float(__ldg(&u_sc[b]));

            const float4 x0a = sh_x0[idx8], x0b = sh_x0[d8 + idx8];
            const float4 x1a = sh_x1[idx8], x1b = sh_x1[d8 + idx8];
            const float4 x2a = sh_x2[idx8], x2b = sh_x2[d8 + idx8];
            ag0 = fmaf(dsg, qwen4_px_dot8_w(wg, x0a, x0b), ag0);
            au0 = fmaf(dsu, qwen4_px_dot8_w(wu, x0a, x0b), au0);
            ag1 = fmaf(dsg, qwen4_px_dot8_w(wg, x1a, x1b), ag1);
            au1 = fmaf(dsu, qwen4_px_dot8_w(wu, x1a, x1b), au1);
            ag2 = fmaf(dsg, qwen4_px_dot8_w(wg, x2a, x2b), ag2);
            au2 = fmaf(dsu, qwen4_px_dot8_w(wu, x2a, x2b), au2);
        }
        ag0 = warp_reduce_sum(ag0);
        au0 = warp_reduce_sum(au0);
        ag1 = warp_reduce_sum(ag1);
        au1 = warp_reduce_sum(au1);
        ag2 = warp_reduce_sum(ag2);
        au2 = warp_reduce_sum(au2);
        if (lane == 0u) {
            slot_inter[static_cast<size_t>(top_k) * moe_ff + r] = qwen4_silu_f32(ag0) * au0;
            slot_inter[static_cast<size_t>(slots + top_k) * moe_ff + r] = qwen4_silu_f32(ag1) * au1;
            slot_inter[static_cast<size_t>(2u * slots + top_k) * moe_ff + r] = qwen4_silu_f32(ag2) * au2;
        }
        return;
    }

    const uint32_t rem = bid - row_tiles;
    const uint32_t pair = rem / 3u;
    const uint32_t t = rem - pair * 3u;
    const uint32_t local_slot = pair / row_tiles;
    const uint32_t rt = pair - local_slot * row_tiles;
    if (local_slot >= top_k) return;
    const uint32_t r = rt * 4u + warp;

    qwen4_load_f32_smem_cta(x + static_cast<size_t>(t) * d, d, qwen4_smem_f32);
    __syncthreads();
    if (r >= moe_ff) return;

    const size_t global_slot = static_cast<size_t>(t) * slots + local_slot;
    const int32_t exp_id = loopy_ld_act(&topk_experts[static_cast<size_t>(t) * top_k + local_slot]);
    if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) {
        if (lane == 0u) slot_inter[global_slot * moe_ff + r] = 0.0f;
        return;
    }
    const size_t exp_row = static_cast<size_t>(exp_id) * moe_ff + r;
    float g_val = 0.0f, u_val = 0.0f;
    if (gate_qtype == LOOPY_QTYPE_Q4_K && up_qtype == LOOPY_QTYPE_Q4_K) {
        (void)gate_p2;
        (void)up_p2;
        const uint32_t nb = d / 256u;
        const size_t row_blk = exp_row * nb;
        const uint4* g_qs = reinterpret_cast<const uint4*>(gate_p0);
        const uint4* g_sc_dm = reinterpret_cast<const uint4*>(gate_p1);
        const uint4* u_qs = reinterpret_cast<const uint4*>(up_p0);
        const uint4* u_sc_dm = reinterpret_cast<const uint4*>(up_p1);
        const uint32_t blk_lane = lane >> 4;
        const uint32_t sub_lane = lane & 15u;
        if constexpr (DIRECT_Q4K) {
            if (nb == 8u) {
                qwen4_moe_gate_up_q4_k_nb8_direct_ldg256(
                    g_qs, g_sc_dm, u_qs, u_sc_dm, row_blk, qwen4_smem_f32, lane, g_val, u_val);
            } else {
                float acc_g = 0.0f, acc_u = 0.0f;
                for (uint32_t b = blk_lane; b < nb; b += 2u) {
                    const size_t gi = row_blk + b;
                    float dg = 0.0f, du = 0.0f;
                    qwen4_px_dot_q4_k_halfwarp_dual(
                        g_qs + gi * 8u, g_sc_dm + gi,
                        u_qs + gi * 8u, u_sc_dm + gi,
                        qwen4_smem_f32 + b * 256u, sub_lane, dg, du);
                    acc_g += dg;
                    acc_u += du;
                }
                g_val = warp_reduce_sum(acc_g);
                u_val = warp_reduce_sum(acc_u);
            }
        } else if constexpr (LDG256) {
            if (nb == 8u) {
                qwen4_moe_gate_up_q4_k_nb8_ldg256(
                    g_qs, g_sc_dm, u_qs, u_sc_dm, row_blk, qwen4_smem_f32, lane, g_val, u_val);
            } else {
                float acc_g = 0.0f, acc_u = 0.0f;
                for (uint32_t b = blk_lane; b < nb; b += 2u) {
                    const size_t gi = row_blk + b;
                    float dg = 0.0f, du = 0.0f;
                    qwen4_px_dot_q4_k_halfwarp_dual(
                        g_qs + gi * 8u, g_sc_dm + gi,
                        u_qs + gi * 8u, u_sc_dm + gi,
                        qwen4_smem_f32 + b * 256u, sub_lane, dg, du);
                    acc_g += dg;
                    acc_u += du;
                }
                g_val = warp_reduce_sum(acc_g);
                u_val = warp_reduce_sum(acc_u);
            }
        } else {
            float acc_g = 0.0f, acc_u = 0.0f;
            for (uint32_t b = blk_lane; b < nb; b += 2u) {
                const size_t gi = row_blk + b;
                float dg = 0.0f, du = 0.0f;
                qwen4_px_dot_q4_k_halfwarp_dual(
                    g_qs + gi * 8u, g_sc_dm + gi,
                    u_qs + gi * 8u, u_sc_dm + gi,
                    qwen4_smem_f32 + b * 256u, sub_lane, dg, du);
                acc_g += dg;
                acc_u += du;
            }
            g_val = warp_reduce_sum(acc_g);
            u_val = warp_reduce_sum(acc_u);
        }
    } else {
        g_val = qwen4_moe_dot_row_warp_px(gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3, exp_row, d, qwen4_smem_f32, lane);
        u_val = qwen4_moe_dot_row_warp_px(up_qtype, up_p0, up_p1, up_p2, up_p3, exp_row, d, qwen4_smem_f32, lane);
    }
    if (lane == 0u) {
        slot_inter[global_slot * moe_ff + r] = qwen4_silu_f32(g_val) * u_val;
    }
}

template <bool PIPE_Q4K = false, bool DIRECT_Q4K = false>
__device__ __forceinline__ float qwen4_moe_down_routed_px_acc(
    uint32_t r,
    uint32_t row_tid,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const int32_t s_exp[16],
    const float s_w[16],
    const int32_t* __restrict__ t_exp,
    const float* __restrict__ t_w,
    const float* __restrict__ rt_sm,
    int down_qtype,
    const void* down_p0,
    const void* down_p1,
    const void* down_p2,
    const void* down_p3
) {
    float acc = 0.0f;
    if (down_qtype == LOOPY_QTYPE_Q4_K) {
        (void)down_p2;
        const uint32_t nb = moe_ff / 256u;
        const uint32_t total_sb = top_k * nb;
        const uint32_t hw = row_tid >> 4;
        const uint32_t sub_lane = row_tid & 15u;
        const uint4* qs = reinterpret_cast<const uint4*>(down_p0);
        const uint2* w_u2 = reinterpret_cast<const uint2*>(down_p0);
        const uint4* sc_dm = reinterpret_cast<const uint4*>(down_p1);
        if constexpr (DIRECT_Q4K) {
            if (top_k == 8u && moe_ff == 512u) {
                return qwen4_moe_down_q4_k_direct_ldg256(
                    r, row_tid, n_experts, d, s_exp, s_w, rt_sm, down_p0, down_p1);
            }
        }
        if constexpr (PIPE_Q4K) {
            auto load_sb = [&](uint32_t flat, bool& ok, float& w_s_out, uint32_t& slot_out, uint32_t& b_out, uint4& scdm_out, uint2& qp_out) {
                ok = false;
                if (flat >= total_sb) return;
                const uint32_t slot = flat / nb;
                const uint32_t b = flat - slot * nb;
                const int32_t exp_id = (slot < 16u) ? s_exp[slot] : loopy_ld_act(&t_exp[slot]);
                if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) return;
                w_s_out = (slot < 16u) ? s_w[slot] : loopy_ld_act(&t_w[slot]);
                const size_t gi = (static_cast<size_t>(exp_id) * d + r) * nb + b;
                scdm_out = __ldg(&sc_dm[gi]);
                qp_out = __ldg(&w_u2[gi * 16u + sub_lane]);
                slot_out = slot;
                b_out = b;
                ok = true;
            };
            bool cur_ok = false;
            float cur_ws = 0.0f;
            uint32_t cur_slot = 0u, cur_b = 0u;
            uint4 cur_scdm = make_uint4(0u, 0u, 0u, 0u);
            uint2 cur_qp = make_uint2(0u, 0u);
            load_sb(hw, cur_ok, cur_ws, cur_slot, cur_b, cur_scdm, cur_qp);
            for (uint32_t flat = hw; flat < total_sb; flat += 4u) {
                bool nxt_ok = false;
                float nxt_ws = 0.0f;
                uint32_t nxt_slot = 0u, nxt_b = 0u;
                uint4 nxt_scdm = make_uint4(0u, 0u, 0u, 0u);
                uint2 nxt_qp = make_uint2(0u, 0u);
                load_sb(flat + 4u, nxt_ok, nxt_ws, nxt_slot, nxt_b, nxt_scdm, nxt_qp);
                if (cur_ok) {
                    acc = fmaf(cur_ws, qwen4_px_dot_q4_k_halfwarp_vals(
                        cur_scdm, cur_qp, rt_sm + (static_cast<size_t>(cur_slot) * nb + cur_b) * 256u, sub_lane), acc);
                }
                cur_ok = nxt_ok;
                cur_ws = nxt_ws;
                cur_slot = nxt_slot;
                cur_b = nxt_b;
                cur_scdm = nxt_scdm;
                cur_qp = nxt_qp;
            }
        } else {
            for (uint32_t flat = hw; flat < total_sb; flat += 4u) {
                const uint32_t slot = flat / nb;
                const uint32_t b = flat - slot * nb;
                const int32_t exp_id = (slot < 16u) ? s_exp[slot] : loopy_ld_act(&t_exp[slot]);
                if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) continue;
                const float w_s = (slot < 16u) ? s_w[slot] : loopy_ld_act(&t_w[slot]);
                const size_t gi = (static_cast<size_t>(exp_id) * d + r) * nb + b;
                acc = fmaf(w_s, qwen4_px_dot_q4_k_halfwarp(
                    qs + gi * 8u, sc_dm + gi,
                    rt_sm + (static_cast<size_t>(slot) * nb + b) * 256u, sub_lane), acc);
            }
        }
    } else if (down_qtype == LOOPY_QTYPE_Q6_K) {
        const uint32_t nb = moe_ff / 256u;
        const uint32_t total_sb = top_k * nb;
        const uint32_t hw = row_tid >> 4;
        const uint32_t sub_lane = row_tid & 15u;
        const uint8_t* ql = reinterpret_cast<const uint8_t*>(down_p0);
        const uint8_t* qh = reinterpret_cast<const uint8_t*>(down_p1);
        const int8_t* sc = reinterpret_cast<const int8_t*>(down_p2);
        const __half* d_arr = reinterpret_cast<const __half*>(down_p3);
        const float4* rt_f4 = reinterpret_cast<const float4*>(rt_sm);
        for (uint32_t flat = hw; flat < total_sb; flat += 4u) {
            const uint32_t slot = flat / nb;
            const uint32_t b = flat - slot * nb;
            const int32_t exp_id = (slot < 16u) ? s_exp[slot] : loopy_ld_act(&t_exp[slot]);
            if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) continue;
            const float w_s = (slot < 16u) ? s_w[slot] : loopy_ld_act(&t_w[slot]);
            const size_t gi = (static_cast<size_t>(exp_id) * d + r) * nb + b;
            acc = fmaf(w_s, dot_q6_k_f32_halfwarp(
                ql + gi * 128u, qh + gi * 64u, sc + gi * 16u, __ldg(&d_arr[gi]),
                rt_f4 + (static_cast<size_t>(slot) * nb + b) * 64u, sub_lane), acc);
        }
    } else if (down_qtype == LOOPY_QTYPE_Q8_0) {
        const uint32_t nb = moe_ff / 32u;
        const uint32_t total_b = top_k * nb;
        const uint32_t blk_lane = row_tid >> 2;
        const uint32_t sub = row_tid & 3u;
        const uint2* w_u2 = reinterpret_cast<const uint2*>(down_p0);
        const __half* scales = reinterpret_cast<const __half*>(down_p1);
        const float4* rt_f4 = reinterpret_cast<const float4*>(rt_sm);
        for (uint32_t flat = blk_lane; flat < total_b; flat += 16u) {
            const uint32_t slot = flat / nb;
            const uint32_t b = flat - slot * nb;
            const int32_t exp_id = (slot < 16u) ? s_exp[slot] : loopy_ld_act(&t_exp[slot]);
            if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) continue;
            const float w_s = (slot < 16u) ? s_w[slot] : loopy_ld_act(&t_w[slot]);
            const size_t gi = (static_cast<size_t>(exp_id) * d + r) * nb + b;
            const size_t xi = (static_cast<size_t>(slot) * nb + b) * 4u + sub;
            acc = fmaf(w_s, __half2float(__ldg(&scales[gi])) * qwen4_px_dot8(
                __ldg(&w_u2[gi * 4u + sub]), rt_f4[xi * 2u], rt_f4[xi * 2u + 1u]), acc);
        }
    } else if (down_qtype == LOOPY_QTYPE_Q4_0) {
        const uint32_t nb = moe_ff / 32u;
        const uint32_t total_b = top_k * nb;
        const uint4* qs = reinterpret_cast<const uint4*>(down_p0);
        const __half* scales = reinterpret_cast<const __half*>(down_p1);
        for (uint32_t flat = row_tid; flat < total_b; flat += 64u) {
            const uint32_t slot = flat / nb;
            const uint32_t b = flat - slot * nb;
            const int32_t exp_id = (slot < 16u) ? s_exp[slot] : loopy_ld_act(&t_exp[slot]);
            if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) continue;
            const float w_s = (slot < 16u) ? s_w[slot] : loopy_ld_act(&t_w[slot]);
            const size_t gi = (static_cast<size_t>(exp_id) * d + r) * nb + b;
            acc = fmaf(w_s, dot_cuda_q4_block_smem_f32(
                __ldg(&qs[gi]), __ldg(&scales[gi]),
                rt_sm + (static_cast<size_t>(slot) * nb + b) * 32u), acc);
        }
    }
    return acc;
}

// 2-token (MTP verify) 1-wave PX MoE Down+Reduce (512 CTAs x 256 thr, 20 KiB SMEM -> 850 slots -> 1 wave!).
// Stages sh_inter[0..1] once in split SMEM, loops t=0 then t=1 routed experts reusing 16 KiB SMEM,
// and loads Q8_0 sh_d weights ONCE across both tokens (-44.6 MB/step DRAM). Bit-identical!
template <bool PRE_SH = false, bool PIPE_Q4K = false, bool DIRECT_Q4K = false>
__global__ void __launch_bounds__(256) qwen4_moe_t2_down_reduce_px_kernel(
    const int32_t* __restrict__ topk_experts,
    const float* __restrict__ topk_weights,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* __restrict__ slot_inter,
    int down_qtype, const void* down_p0, const void* down_p1, const void* down_p2, const void* down_p3,
    float* __restrict__ moe_out,
    const void* sh_d_p0, const void* sh_d_p1,
    const float* __restrict__ sh_gate
) {
    const uint32_t row_base_pre = blockIdx.x * 4u;
    const uint32_t row_tid_pre = threadIdx.x & 63u;
    const uint32_t r_pre = row_base_pre + (threadIdx.x >> 6);
    const uint32_t sh_nb_pre = moe_ff / 32u;
    const uint32_t sh_b_pre = row_tid_pre >> 2;
    const uint32_t sh_sub_pre = row_tid_pre & 3u;
    uint2 pre_sh_q = make_uint2(0u, 0u);
    __half pre_sh_d = __float2half(0.0f);
    if constexpr (PRE_SH) {
        if (r_pre < d && sh_b_pre < sh_nb_pre) {
            const size_t gi_pre = static_cast<size_t>(r_pre) * sh_nb_pre + sh_b_pre;
            const uint2* w_u2 = reinterpret_cast<const uint2*>(sh_d_p0);
            const __half* scales = reinterpret_cast<const __half*>(sh_d_p1);
            pre_sh_q = __ldg(&w_u2[gi_pre * 4u + sh_sub_pre]);
            pre_sh_d = __ldg(&scales[gi_pre]);
        }
    }
    LOOPY_PDL_ENTRY();
    extern __shared__ float qwen4_smem_f32[];
    __shared__ int32_t s_exp0[16];
    __shared__ int32_t s_exp1[16];
    __shared__ float s_w0[16];
    __shared__ float s_w1[16];
    __shared__ float s_sh[2];
    __shared__ float s_part0[8];
    __shared__ float s_part1[8];

    const uint32_t slots = top_k + 1u;
    const size_t tok_inter_stride = static_cast<size_t>(slots) * moe_ff;
    const int32_t* t_exp0 = topk_experts;
    const int32_t* t_exp1 = topk_experts + top_k;
    const float* t_w0 = topk_weights;
    const float* t_w1 = topk_weights + top_k;
    if (threadIdx.x < top_k && threadIdx.x < 16u) {
        s_exp0[threadIdx.x] = loopy_ld_act(&t_exp0[threadIdx.x]);
        s_w0[threadIdx.x] = loopy_ld_act(&t_w0[threadIdx.x]);
        s_exp1[threadIdx.x] = loopy_ld_act(&t_exp1[threadIdx.x]);
        s_w1[threadIdx.x] = loopy_ld_act(&t_w1[threadIdx.x]);
    }
    if (threadIdx.x < 2u) {
        s_sh[threadIdx.x] = loopy_ld_act(&sh_gate[threadIdx.x]);
    }

    float4* sh_xf0 = reinterpret_cast<float4*>(qwen4_smem_f32);
    float4* sh_xf1 = sh_xf0 + (moe_ff >> 2);
    float* rt_sm = qwen4_smem_f32 + 2u * moe_ff;
    const uint32_t m4 = moe_ff >> 2;
    const uint32_t m8 = moe_ff >> 3;
    const float4* g_sh0 = reinterpret_cast<const float4*>(slot_inter + static_cast<size_t>(top_k) * moe_ff);
    const float4* g_sh1 = reinterpret_cast<const float4*>(slot_inter + tok_inter_stride + static_cast<size_t>(top_k) * moe_ff);
    for (uint32_t j = threadIdx.x; j < m4; j += 256u) {
        const uint32_t dst_j = (j & 1u) * m8 + (j >> 1);
        sh_xf0[dst_j] = loopy_ld_act(&g_sh0[j]);
        sh_xf1[dst_j] = loopy_ld_act(&g_sh1[j]);
    }
    qwen4_load_f32_smem_cta(slot_inter, top_k * moe_ff, rt_sm);
    __syncthreads();

    const uint32_t row_base = blockIdx.x * 4u;
    const uint32_t row_in_cta = threadIdx.x >> 6;
    const uint32_t row_tid = threadIdx.x & 63u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t r = row_base + row_in_cta;

    float acc0 = 0.0f;
    if (r < d) {
        acc0 = qwen4_moe_down_routed_px_acc<PIPE_Q4K, DIRECT_Q4K>(
            r, row_tid, top_k, n_experts, d, moe_ff, s_exp0, s_w0, t_exp0, t_w0,
            rt_sm, down_qtype, down_p0, down_p1, down_p2, down_p3);
    }
    __syncthreads();

    qwen4_load_f32_smem_cta(slot_inter + tok_inter_stride, top_k * moe_ff, rt_sm);
    __syncthreads();

    float acc1 = 0.0f;
    if (r < d) {
        acc1 = qwen4_moe_down_routed_px_acc<PIPE_Q4K, DIRECT_Q4K>(
            r, row_tid, top_k, n_experts, d, moe_ff, s_exp1, s_w1, t_exp1, t_w1,
            rt_sm, down_qtype, down_p0, down_p1, down_p2, down_p3);

        const float w_sh0 = s_sh[0];
        const float w_sh1 = s_sh[1];
        const uint32_t nb = moe_ff / 32u;
        const uint32_t blk_lane = row_tid >> 2;
        const uint32_t sub = row_tid & 3u;
        const uint2* w_u2 = reinterpret_cast<const uint2*>(sh_d_p0);
        const __half* scales = reinterpret_cast<const __half*>(sh_d_p1);
        for (uint32_t b = blk_lane; b < nb; b += 16u) {
            const size_t gi = static_cast<size_t>(r) * nb + b;
            const uint32_t idx8 = b * 4u + sub;
            const bool use_pre = (PRE_SH && b == blk_lane);
            float w[8];
            qwen4_px_w8(use_pre ? pre_sh_q : __ldg(&w_u2[gi * 4u + sub]), w);
            const float dsc = __half2float(use_pre ? pre_sh_d : __ldg(&scales[gi]));
            const float v0 = dsc * qwen4_px_dot8_w(w, sh_xf0[idx8], sh_xf0[m8 + idx8]);
            const float v1 = dsc * qwen4_px_dot8_w(w, sh_xf1[idx8], sh_xf1[m8 + idx8]);
            acc0 = fmaf(w_sh0, v0, acc0);
            acc1 = fmaf(w_sh1, v1, acc1);
        }
    }

    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0u) {
        s_part0[warp] = acc0;
        s_part1[warp] = acc1;
    }
    __syncthreads();

    if (threadIdx.x < 4u) {
        const uint32_t out_r = row_base + threadIdx.x;
        if (out_r < d) {
            moe_out[out_r] = s_part0[threadIdx.x * 2u] + s_part0[threadIdx.x * 2u + 1u];
            moe_out[d + out_r] = s_part1[threadIdx.x * 2u] + s_part1[threadIdx.x * 2u + 1u];
        }
    }
}

// 256-thread (8-warp) fused MoE Gate+Up+SwiGLU PX kernel for n_tok = 2..3 with cross-token
// routed-expert deduplication. Shared experts run once across all NT tokens; identical routed
// experts active across multiple tokens are loaded once from DRAM.
template <uint32_t NT>
__global__ void __launch_bounds__(256, 3) qwen4_moe_tn_gate_up_swiglu_px_kernel(
    const int32_t* __restrict__ topk_experts,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* __restrict__ x,
    int gate_qtype, const void* gate_p0, const void* gate_p1, const void* gate_p2, const void* gate_p3,
    int up_qtype,   const void* up_p0,   const void* up_p1,   const void* up_p2,   const void* up_p3,
    float* __restrict__ slot_inter,
    const void* sh_g_p0, const void* sh_g_p1,
    const void* sh_u_p0, const void* sh_u_p1,
    const float* __restrict__ sh_gate_inp,
    float* __restrict__ sh_gate_out
) {
    LOOPY_PDL_ENTRY();
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_red[NT][8];
    __shared__ int32_t s_exp[NT][16];

    const uint32_t slots = top_k + 1u;
    const uint32_t row_tiles = (moe_ff + 7u) >> 3;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t bid = blockIdx.x;

    if (bid < row_tiles) {
        const uint32_t r = bid * 8u + warp;
        const uint32_t d4 = d >> 2;
        const uint32_t d8 = d >> 3;
        float4* sh_x = reinterpret_cast<float4*>(qwen4_smem_f32);
        const float4* gx = reinterpret_cast<const float4*>(x);
        for (uint32_t j = threadIdx.x; j < d4; j += 256u) {
            const uint32_t dst_j = (j & 1u) * d8 + (j >> 1);
#pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) {
                sh_x[static_cast<size_t>(t) * d4 + dst_j] = loopy_ld_act(&gx[static_cast<size_t>(t) * d4 + j]);
            }
        }
        if (bid == 0u) {
            if (sh_gate_inp != nullptr) {
                float gdot[NT];
#pragma unroll
                for (uint32_t t = 0u; t < NT; ++t) gdot[t] = 0.0f;
                if (threadIdx.x < 128u) {
                    for (uint32_t i = threadIdx.x; i < d; i += 128u) {
                        const float w = __ldg(&sh_gate_inp[i]);
#pragma unroll
                        for (uint32_t t = 0u; t < NT; ++t) {
                            gdot[t] = fmaf(w, loopy_ld_act(&x[static_cast<size_t>(t) * d + i]), gdot[t]);
                        }
                    }
                }
#pragma unroll
                for (uint32_t t = 0u; t < NT; ++t) {
                    const float gsum = block_reduce_sum(gdot[t], s_red[t]);
                    if (threadIdx.x == 0u) sh_gate_out[t] = qwen4_sigmoid_f32(gsum);
                }
            } else if (threadIdx.x == 0u) {
#pragma unroll
                for (uint32_t t = 0u; t < NT; ++t) sh_gate_out[t] = 1.0f;
            }
        }
        __syncthreads();
        if (r >= moe_ff) return;

        const uint32_t nb = d / 32u;
        const size_t row_blk = static_cast<size_t>(r) * nb;
        const uint2* g_qs = reinterpret_cast<const uint2*>(sh_g_p0) + row_blk * 4u;
        const __half* g_sc = reinterpret_cast<const __half*>(sh_g_p1) + row_blk;
        const uint2* u_qs = reinterpret_cast<const uint2*>(sh_u_p0) + row_blk * 4u;
        const __half* u_sc = reinterpret_cast<const __half*>(sh_u_p1) + row_blk;
        const uint32_t blk_lane = lane >> 2;
        const uint32_t sub = lane & 3u;
        float ag[NT], au[NT];
#pragma unroll
        for (uint32_t t = 0u; t < NT; ++t) {
            ag[t] = 0.0f;
            au[t] = 0.0f;
        }
#pragma unroll 4
        for (uint32_t b = blk_lane; b < nb; b += 8u) {
            const uint32_t idx8 = b * 4u + sub;
            float wg[8], wu[8];
            qwen4_px_w8(__ldg(&g_qs[idx8]), wg);
            const float dsg = __half2float(__ldg(&g_sc[b]));
            qwen4_px_w8(__ldg(&u_qs[idx8]), wu);
            const float dsu = __half2float(__ldg(&u_sc[b]));
#pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) {
                const float4 xa = sh_x[static_cast<size_t>(t) * d4 + idx8];
                const float4 xb = sh_x[static_cast<size_t>(t) * d4 + d8 + idx8];
                ag[t] = fmaf(dsg, qwen4_px_dot8_w(wg, xa, xb), ag[t]);
                au[t] = fmaf(dsu, qwen4_px_dot8_w(wu, xa, xb), au[t]);
            }
        }
#pragma unroll
        for (uint32_t t = 0u; t < NT; ++t) {
            ag[t] = warp_reduce_sum(ag[t]);
            au[t] = warp_reduce_sum(au[t]);
        }
        if (lane == 0u) {
#pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) {
                slot_inter[(static_cast<size_t>(t) * slots + top_k) * moe_ff + r] = qwen4_silu_f32(ag[t]) * au[t];
            }
        }
        return;
    }

    const uint32_t rem = bid - row_tiles;
    const uint32_t slot_idx = rem / row_tiles;
    const uint32_t rt = rem - slot_idx * row_tiles;
    const uint32_t t_own = slot_idx / top_k;
    const uint32_t local_slot = slot_idx - t_own * top_k;
    if (t_own >= NT || local_slot >= top_k) return;
    const uint32_t r = rt * 8u + warp;

    if (threadIdx.x < NT * top_k) {
        const uint32_t tt = threadIdx.x / top_k;
        const uint32_t ss = threadIdx.x - tt * top_k;
        s_exp[tt][ss] = (ss < 16u) ? loopy_ld_act(&topk_experts[static_cast<size_t>(tt) * top_k + ss]) : -1;
    }
    __syncthreads();

    const int32_t exp_id = s_exp[t_own][local_slot];
    if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) {
        if (r < moe_ff && lane == 0u) {
            slot_inter[(static_cast<size_t>(t_own) * slots + local_slot) * moe_ff + r] = 0.0f;
        }
        return;
    }
    for (uint32_t tp = 0u; tp < t_own; ++tp) {
        for (uint32_t u = 0u; u < top_k; ++u) {
            if (s_exp[tp][u] == exp_id) return;
        }
    }

    uint32_t act_t[NT];
    uint32_t act_s[NT];
    act_t[0] = t_own;
    act_s[0] = local_slot;
    uint32_t n_act = 1u;
#pragma unroll
    for (uint32_t t = 1u; t < NT; ++t) {
        act_t[t] = 0u;
        act_s[t] = 0u;
        if (t > t_own) {
            for (uint32_t u = 0u; u < top_k; ++u) {
                if (s_exp[t][u] == exp_id) {
                    if (n_act == 1u) { act_t[1] = t; act_s[1] = u; }
                    else if (NT > 2u && n_act == 2u) { act_t[2] = t; act_s[2] = u; }
                    ++n_act;
                    break;
                }
            }
        }
    }

#pragma unroll
    for (uint32_t a = 0u; a < NT; ++a) {
        if (a < n_act) {
            qwen4_load_f32_smem_cta(
                x + static_cast<size_t>(act_t[a]) * d, d, qwen4_smem_f32 + static_cast<size_t>(a) * d);
        }
    }
    __syncthreads();
    if (r >= moe_ff) return;

    const size_t exp_row = static_cast<size_t>(exp_id) * moe_ff + r;
    float g_val[NT], u_val[NT];
#pragma unroll
    for (uint32_t a = 0u; a < NT; ++a) {
        g_val[a] = 0.0f;
        u_val[a] = 0.0f;
    }
    if (gate_qtype == LOOPY_QTYPE_Q4_K && up_qtype == LOOPY_QTYPE_Q4_K) {
        (void)gate_p2;
        (void)up_p2;
        const uint32_t nb = d / 256u;
        const size_t row_blk = exp_row * nb;
        const uint4* g_qs = reinterpret_cast<const uint4*>(gate_p0);
        const uint4* g_sc_dm = reinterpret_cast<const uint4*>(gate_p1);
        const uint4* u_qs = reinterpret_cast<const uint4*>(up_p0);
        const uint4* u_sc_dm = reinterpret_cast<const uint4*>(up_p1);
        const uint32_t blk_lane = lane >> 4;
        const uint32_t sub_lane = lane & 15u;
        float acc_g[NT], acc_u[NT];
#pragma unroll
        for (uint32_t a = 0u; a < NT; ++a) {
            acc_g[a] = 0.0f;
            acc_u[a] = 0.0f;
        }
        for (uint32_t b = blk_lane; b < nb; b += 2u) {
            const size_t gi = row_blk + b;
            const uint4 g_scdm = __ldg(&g_sc_dm[gi]);
            const uint2 gqp = __ldg(&reinterpret_cast<const uint2*>(g_qs + gi * 8u)[sub_lane]);
            const uint4 u_scdm = __ldg(&u_sc_dm[gi]);
            const uint2 uqp = __ldg(&reinterpret_cast<const uint2*>(u_qs + gi * 8u)[sub_lane]);
#pragma unroll
            for (uint32_t a = 0u; a < NT; ++a) {
                if (a < n_act) {
                    float dg = 0.0f, du = 0.0f;
                    qwen4_px_dot_q4_k_halfwarp_dual_vals(
                        g_scdm, gqp, u_scdm, uqp,
                        qwen4_smem_f32 + static_cast<size_t>(a) * d + b * 256u, sub_lane, dg, du);
                    acc_g[a] += dg;
                    acc_u[a] += du;
                }
            }
        }
#pragma unroll
        for (uint32_t a = 0u; a < NT; ++a) {
            if (a < n_act) {
                g_val[a] = warp_reduce_sum(acc_g[a]);
                u_val[a] = warp_reduce_sum(acc_u[a]);
            }
        }
    } else if (gate_qtype == LOOPY_QTYPE_Q4_K && up_qtype == LOOPY_QTYPE_Q6_K) {
        (void)gate_p2;
        const uint32_t nb = d / 256u;
        const size_t row_blk = exp_row * nb;
        const uint32_t blk_lane = lane >> 4;
        const uint32_t sub_lane = lane & 15u;
        {
            const uint4* g_qs = reinterpret_cast<const uint4*>(gate_p0);
            const uint4* g_sc_dm = reinterpret_cast<const uint4*>(gate_p1);
            const uint32_t g = sub_lane >> 2;
            const uint32_t c = sub_lane & 3u;
            float acc_g[NT];
#pragma unroll
            for (uint32_t a = 0u; a < NT; ++a) acc_g[a] = 0.0f;
            for (uint32_t b = blk_lane; b < nb; b += 2u) {
                const size_t gi = row_blk + b;
                const uint4 g_scdm = __ldg(&g_sc_dm[gi]);
                const uint2 gqp = __ldg(&reinterpret_cast<const uint2*>(g_qs + gi * 8u)[sub_lane]);
                Half2U32 dm;
                dm.u32 = g_scdm.w;
                float d1, min1, d2, min2;
                qwen4_unpack_q4_k_group_scales(g_scdm.x, g_scdm.y, g_scdm.z, g, dm.h2, d1, min1, d2, min2);
                float wl[4], wh[4];
                qwen4_px_nib8(gqp.x, wl, wh);
                float lo_a[NT], hi_a[NT], l0sum_a[NT], h0sum_a[NT];
#pragma unroll
                for (uint32_t a = 0u; a < NT; ++a) {
                    if (a < n_act) {
                        const float* xb = qwen4_smem_f32 + static_cast<size_t>(a) * d + b * 256u;
                        const float4 l0 = reinterpret_cast<const float4*>(xb + g * 64u + c * 8u)[0];
                        const float4 h0 = reinterpret_cast<const float4*>(xb + g * 64u + 32u + c * 8u)[0];
                        lo_a[a] = fmaf(wl[3], l0.w, fmaf(wl[2], l0.z, fmaf(wl[1], l0.y, wl[0] * l0.x)));
                        hi_a[a] = fmaf(wh[3], h0.w, fmaf(wh[2], h0.z, fmaf(wh[1], h0.y, wh[0] * h0.x)));
                        l0sum_a[a] = (l0.x + l0.y) + (l0.z + l0.w);
                        h0sum_a[a] = (h0.x + h0.y) + (h0.z + h0.w);
                    }
                }
                qwen4_px_nib8(gqp.y, wl, wh);
#pragma unroll
                for (uint32_t a = 0u; a < NT; ++a) {
                    if (a < n_act) {
                        const float* xb = qwen4_smem_f32 + static_cast<size_t>(a) * d + b * 256u;
                        const float4 l1 = reinterpret_cast<const float4*>(xb + g * 64u + c * 8u)[1];
                        const float4 h1 = reinterpret_cast<const float4*>(xb + g * 64u + 32u + c * 8u)[1];
                        const float lo = fmaf(wl[3], l1.w, fmaf(wl[2], l1.z, fmaf(wl[1], l1.y, fmaf(wl[0], l1.x, lo_a[a]))));
                        const float hi = fmaf(wh[3], h1.w, fmaf(wh[2], h1.z, fmaf(wh[1], h1.y, fmaf(wh[0], h1.x, hi_a[a]))));
                        const float lsum = l0sum_a[a] + ((l1.x + l1.y) + (l1.z + l1.w));
                        const float hsum = h0sum_a[a] + ((h1.x + h1.y) + (h1.z + h1.w));
                        acc_g[a] += fmaf(d1, lo, fmaf(-min1, lsum, fmaf(d2, hi, -min2 * hsum)));
                    }
                }
            }
#pragma unroll
            for (uint32_t a = 0u; a < NT; ++a) {
                if (a < n_act) g_val[a] = warp_reduce_sum(acc_g[a]);
            }
        }
        {
            const uint8_t* ql = reinterpret_cast<const uint8_t*>(up_p0);
            const uint8_t* qh = reinterpret_cast<const uint8_t*>(up_p1);
            const int8_t* sc = reinterpret_cast<const int8_t*>(up_p2);
            const __half* d_arr = reinterpret_cast<const __half*>(up_p3);
            const uint32_t half_idx = sub_lane >> 3;
            const uint32_t k_sub = sub_lane & 7u;
            float acc_u[NT];
#pragma unroll
            for (uint32_t a = 0u; a < NT; ++a) acc_u[a] = 0.0f;
            for (uint32_t b = blk_lane; b < nb; b += 2u) {
                const size_t gi = row_blk + b;
                int32_t q1, q2, q3, q4, s0, s2, s4, s6;
                unpack_q6_k_halfwarp(ql + gi * 128u, qh + gi * 64u, sc + gi * 16u, sub_lane, q1, q2, q3, q4, s0, s2, s4, s6);
                const float d_blk = __half2float(__ldg(&d_arr[gi]));
#pragma unroll
                for (uint32_t a = 0u; a < NT; ++a) {
                    if (a < n_act) {
                        const float4* xb4 = reinterpret_cast<const float4*>(
                            qwen4_smem_f32 + static_cast<size_t>(a) * d + b * 256u) + half_idx * 32u;
                        const float sum = dot_q6_k_unpacked_f32(q1, q2, q3, q4, s0, s2, s4, s6, xb4, k_sub);
                        acc_u[a] += d_blk * sum;
                    }
                }
            }
#pragma unroll
            for (uint32_t a = 0u; a < NT; ++a) {
                if (a < n_act) u_val[a] = warp_reduce_sum(acc_u[a]);
            }
        }
    } else {
#pragma unroll
        for (uint32_t a = 0u; a < NT; ++a) {
            if (a < n_act) {
                const float* xa = qwen4_smem_f32 + static_cast<size_t>(a) * d;
                g_val[a] = qwen4_moe_dot_row_warp_px(gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3, exp_row, d, xa, lane);
                u_val[a] = qwen4_moe_dot_row_warp_px(up_qtype, up_p0, up_p1, up_p2, up_p3, exp_row, d, xa, lane);
            }
        }
    }
    if (lane == 0u) {
#pragma unroll
        for (uint32_t a = 0u; a < NT; ++a) {
            if (a < n_act) {
                const size_t gslot = static_cast<size_t>(act_t[a]) * slots + act_s[a];
                slot_inter[gslot * moe_ff + r] = qwen4_silu_f32(g_val[a]) * u_val[a];
            }
        }
    }
}

// 3-token (MTP K=2 verify) PX MoE Down+Reduce kernel matching qwen4_moe_t2_down_reduce_px_kernel.
template <bool DIRECT_Q4K = false, bool PRE_SH = false>
__global__ void __launch_bounds__(256) qwen4_moe_t3_down_reduce_px_kernel(
    const int32_t* __restrict__ topk_experts,
    const float* __restrict__ topk_weights,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* __restrict__ slot_inter,
    int down_qtype, const void* down_p0, const void* down_p1, const void* down_p2, const void* down_p3,
    float* __restrict__ moe_out,
    const void* sh_d_p0, const void* sh_d_p1,
    const float* __restrict__ sh_gate
) {
    const uint32_t row_base_pre = blockIdx.x * 4u;
    const uint32_t row_tid_pre = threadIdx.x & 63u;
    const uint32_t r_pre = row_base_pre + (threadIdx.x >> 6);
    const uint32_t sh_nb_pre = moe_ff / 32u;
    const uint32_t sh_b_pre = row_tid_pre >> 2;
    const uint32_t sh_sub_pre = row_tid_pre & 3u;
    uint2 pre_sh_q = make_uint2(0u, 0u);
    __half pre_sh_d = __float2half(0.0f);
    if constexpr (PRE_SH) {
        if (r_pre < d && sh_b_pre < sh_nb_pre) {
            const size_t gi_pre = static_cast<size_t>(r_pre) * sh_nb_pre + sh_b_pre;
            const uint2* w_u2 = reinterpret_cast<const uint2*>(sh_d_p0);
            const __half* scales = reinterpret_cast<const __half*>(sh_d_p1);
            pre_sh_q = __ldg(&w_u2[gi_pre * 4u + sh_sub_pre]);
            pre_sh_d = __ldg(&scales[gi_pre]);
        }
    }
    LOOPY_PDL_ENTRY();
    extern __shared__ float qwen4_smem_f32[];
    __shared__ int32_t s_exp0[16];
    __shared__ int32_t s_exp1[16];
    __shared__ int32_t s_exp2[16];
    __shared__ float s_w0[16];
    __shared__ float s_w1[16];
    __shared__ float s_w2[16];
    __shared__ float s_sh[3];
    __shared__ float s_part0[8];
    __shared__ float s_part1[8];
    __shared__ float s_part2[8];

    const uint32_t slots = top_k + 1u;
    const size_t tok_inter_stride = static_cast<size_t>(slots) * moe_ff;
    const int32_t* t_exp0 = topk_experts;
    const int32_t* t_exp1 = topk_experts + top_k;
    const int32_t* t_exp2 = topk_experts + 2u * top_k;
    const float* t_w0 = topk_weights;
    const float* t_w1 = topk_weights + top_k;
    const float* t_w2 = topk_weights + 2u * top_k;
    if (threadIdx.x < top_k && threadIdx.x < 16u) {
        s_exp0[threadIdx.x] = loopy_ld_act(&t_exp0[threadIdx.x]);
        s_w0[threadIdx.x] = loopy_ld_act(&t_w0[threadIdx.x]);
        s_exp1[threadIdx.x] = loopy_ld_act(&t_exp1[threadIdx.x]);
        s_w1[threadIdx.x] = loopy_ld_act(&t_w1[threadIdx.x]);
        s_exp2[threadIdx.x] = loopy_ld_act(&t_exp2[threadIdx.x]);
        s_w2[threadIdx.x] = loopy_ld_act(&t_w2[threadIdx.x]);
    }
    if (threadIdx.x < 3u) {
        s_sh[threadIdx.x] = loopy_ld_act(&sh_gate[threadIdx.x]);
    }

    float4* sh_xf0 = reinterpret_cast<float4*>(qwen4_smem_f32);
    float4* sh_xf1 = sh_xf0 + (moe_ff >> 2);
    float4* sh_xf2 = sh_xf1 + (moe_ff >> 2);
    float* rt_sm = qwen4_smem_f32 + 3u * moe_ff;
    const uint32_t m4 = moe_ff >> 2;
    const uint32_t m8 = moe_ff >> 3;
    const float4* g_sh0 = reinterpret_cast<const float4*>(slot_inter + static_cast<size_t>(top_k) * moe_ff);
    const float4* g_sh1 = reinterpret_cast<const float4*>(slot_inter + tok_inter_stride + static_cast<size_t>(top_k) * moe_ff);
    const float4* g_sh2 = reinterpret_cast<const float4*>(slot_inter + 2u * tok_inter_stride + static_cast<size_t>(top_k) * moe_ff);
    for (uint32_t j = threadIdx.x; j < m4; j += 256u) {
        const uint32_t dst_j = (j & 1u) * m8 + (j >> 1);
        sh_xf0[dst_j] = loopy_ld_act(&g_sh0[j]);
        sh_xf1[dst_j] = loopy_ld_act(&g_sh1[j]);
        sh_xf2[dst_j] = loopy_ld_act(&g_sh2[j]);
    }
    qwen4_load_f32_smem_cta(slot_inter, top_k * moe_ff, rt_sm);
    __syncthreads();

    const uint32_t row_base = blockIdx.x * 4u;
    const uint32_t row_in_cta = threadIdx.x >> 6;
    const uint32_t row_tid = threadIdx.x & 63u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t r = row_base + row_in_cta;

    float acc0 = 0.0f;
    if (r < d) {
        acc0 = qwen4_moe_down_routed_px_acc<false, DIRECT_Q4K>(
            r, row_tid, top_k, n_experts, d, moe_ff, s_exp0, s_w0, t_exp0, t_w0,
            rt_sm, down_qtype, down_p0, down_p1, down_p2, down_p3);
    }
    __syncthreads();

    qwen4_load_f32_smem_cta(slot_inter + tok_inter_stride, top_k * moe_ff, rt_sm);
    __syncthreads();

    float acc1 = 0.0f;
    if (r < d) {
        acc1 = qwen4_moe_down_routed_px_acc<false, DIRECT_Q4K>(
            r, row_tid, top_k, n_experts, d, moe_ff, s_exp1, s_w1, t_exp1, t_w1,
            rt_sm, down_qtype, down_p0, down_p1, down_p2, down_p3);
    }
    __syncthreads();

    qwen4_load_f32_smem_cta(slot_inter + 2u * tok_inter_stride, top_k * moe_ff, rt_sm);
    __syncthreads();

    float acc2 = 0.0f;
    if (r < d) {
        acc2 = qwen4_moe_down_routed_px_acc<false, DIRECT_Q4K>(
            r, row_tid, top_k, n_experts, d, moe_ff, s_exp2, s_w2, t_exp2, t_w2,
            rt_sm, down_qtype, down_p0, down_p1, down_p2, down_p3);

        const float w_sh0 = s_sh[0];
        const float w_sh1 = s_sh[1];
        const float w_sh2 = s_sh[2];
        const uint32_t nb = moe_ff / 32u;
        const uint32_t blk_lane = row_tid >> 2;
        const uint32_t sub = row_tid & 3u;
        const uint2* w_u2 = reinterpret_cast<const uint2*>(sh_d_p0);
        const __half* scales = reinterpret_cast<const __half*>(sh_d_p1);
        for (uint32_t b = blk_lane; b < nb; b += 16u) {
            const size_t gi = static_cast<size_t>(r) * nb + b;
            const uint32_t idx8 = b * 4u + sub;
            const bool use_pre = (PRE_SH && b == blk_lane);
            float w[8];
            qwen4_px_w8(use_pre ? pre_sh_q : __ldg(&w_u2[gi * 4u + sub]), w);
            const float dsc = __half2float(use_pre ? pre_sh_d : __ldg(&scales[gi]));
            const float v0 = dsc * qwen4_px_dot8_w(w, sh_xf0[idx8], sh_xf0[m8 + idx8]);
            const float v1 = dsc * qwen4_px_dot8_w(w, sh_xf1[idx8], sh_xf1[m8 + idx8]);
            const float v2 = dsc * qwen4_px_dot8_w(w, sh_xf2[idx8], sh_xf2[m8 + idx8]);
            acc0 = fmaf(w_sh0, v0, acc0);
            acc1 = fmaf(w_sh1, v1, acc1);
            acc2 = fmaf(w_sh2, v2, acc2);
        }
    }

    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    acc2 = warp_reduce_sum(acc2);
    if (lane == 0u) {
        s_part0[warp] = acc0;
        s_part1[warp] = acc1;
        s_part2[warp] = acc2;
    }
    __syncthreads();

    if (threadIdx.x < 4u) {
        const uint32_t out_r = row_base + threadIdx.x;
        if (out_r < d) {
            moe_out[out_r] = s_part0[threadIdx.x * 2u] + s_part0[threadIdx.x * 2u + 1u];
            moe_out[d + out_r] = s_part1[threadIdx.x * 2u] + s_part1[threadIdx.x * 2u + 1u];
            moe_out[2u * d + out_r] = s_part2[threadIdx.x * 2u] + s_part2[threadIdx.x * 2u + 1u];
        }
    }
}

static inline int qwen4_moe_d2_mode() {
    static const int v = [] {
        const char* e = getenv("LOOPY_QWEN4_MOE_D2");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 0;
    }();
    return v;
}

// D2d (MOE_D2=2): 128-thread (2 rows/CTA -> 1024 CTAs = 6.02 CTAs/SM -> near-zero 170-SM wave tail)
// PX MoE Down+Reduce kernel for NT=2..3 with PRE_SH prefetch and bit-exact 0-ULP summation.
template <uint32_t NT>
__global__ void __launch_bounds__(128) qwen4_moe_tn_down_b128_px_kernel(
    const int32_t* __restrict__ topk_experts,
    const float* __restrict__ topk_weights,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* __restrict__ slot_inter,
    int down_qtype, const void* down_p0, const void* down_p1, const void* down_p2, const void* down_p3,
    float* __restrict__ moe_out,
    const void* sh_d_p0, const void* sh_d_p1,
    const float* __restrict__ sh_gate
) {
    const uint32_t row_base = blockIdx.x * 2u;
    const uint32_t row_tid = threadIdx.x & 63u;
    const uint32_t r = row_base + (threadIdx.x >> 6);
    const uint32_t sh_nb_pre = moe_ff / 32u;
    const uint32_t sh_b_pre = row_tid >> 2;
    const uint32_t sh_sub_pre = row_tid & 3u;
    uint2 pre_sh_q = make_uint2(0u, 0u);
    __half pre_sh_d = __float2half(0.0f);
    if (r < d && sh_b_pre < sh_nb_pre) {
        const size_t gi_pre = static_cast<size_t>(r) * sh_nb_pre + sh_b_pre;
        const uint2* w_u2 = reinterpret_cast<const uint2*>(sh_d_p0);
        const __half* scales = reinterpret_cast<const __half*>(sh_d_p1);
        pre_sh_q = __ldg(&w_u2[gi_pre * 4u + sh_sub_pre]);
        pre_sh_d = __ldg(&scales[gi_pre]);
    }
    LOOPY_PDL_ENTRY();
    extern __shared__ float qwen4_smem_f32[];
    __shared__ int32_t s_exp[NT][16];
    __shared__ float s_w[NT][16];
    __shared__ float s_sh[NT];
    __shared__ float s_part[NT][4];

    const uint32_t slots = top_k + 1u;
    const size_t tok_inter_stride = static_cast<size_t>(slots) * moe_ff;
    if (threadIdx.x < NT * top_k) {
        const uint32_t tt = threadIdx.x / top_k;
        const uint32_t kk = threadIdx.x - tt * top_k;
        if (kk < 16u) {
            s_exp[tt][kk] = loopy_ld_act(&topk_experts[static_cast<size_t>(tt) * top_k + kk]);
            s_w[tt][kk] = loopy_ld_act(&topk_weights[static_cast<size_t>(tt) * top_k + kk]);
        }
    }
    if (threadIdx.x < NT) {
        s_sh[threadIdx.x] = loopy_ld_act(&sh_gate[threadIdx.x]);
    }

    float4* sh_xf_base = reinterpret_cast<float4*>(qwen4_smem_f32);
    float* rt_sm = qwen4_smem_f32 + NT * moe_ff;
    const uint32_t m4 = moe_ff >> 2;
    const uint32_t m8 = moe_ff >> 3;
    for (uint32_t j = threadIdx.x; j < m4; j += 128u) {
        const uint32_t dst_j = (j & 1u) * m8 + (j >> 1);
#pragma unroll
        for (uint32_t t = 0u; t < NT; ++t) {
            const float4* g_sh = reinterpret_cast<const float4*>(
                slot_inter + t * tok_inter_stride + static_cast<size_t>(top_k) * moe_ff);
            sh_xf_base[static_cast<size_t>(t) * m4 + dst_j] = loopy_ld_act(&g_sh[j]);
        }
    }
    qwen4_load_f32_smem_cta(slot_inter, top_k * moe_ff, rt_sm);
    __syncthreads();

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    float acc[NT];
#pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) acc[t] = 0.0f;

    for (uint32_t t = 0u; t < NT; ++t) {
        if (t > 0u) {
            __syncthreads();
            qwen4_load_f32_smem_cta(slot_inter + t * tok_inter_stride, top_k * moe_ff, rt_sm);
            __syncthreads();
        }
        if (r < d) {
            acc[t] = qwen4_moe_down_routed_px_acc<false, false>(
                r, row_tid, top_k, n_experts, d, moe_ff,
                s_exp[t], s_w[t], topk_experts + static_cast<size_t>(t) * top_k,
                topk_weights + static_cast<size_t>(t) * top_k,
                rt_sm, down_qtype, down_p0, down_p1, down_p2, down_p3);
        }
    }

    if (r < d) {
        const uint32_t nb = moe_ff / 32u;
        const uint32_t blk_lane = row_tid >> 2;
        const uint32_t sub = row_tid & 3u;
        const uint2* w_u2 = reinterpret_cast<const uint2*>(sh_d_p0);
        const __half* scales = reinterpret_cast<const __half*>(sh_d_p1);
        for (uint32_t b = blk_lane; b < nb; b += 16u) {
            const size_t gi = static_cast<size_t>(r) * nb + b;
            const uint32_t idx8 = b * 4u + sub;
            const bool use_pre = (b == blk_lane);
            float w[8];
            qwen4_px_w8(use_pre ? pre_sh_q : __ldg(&w_u2[gi * 4u + sub]), w);
            const float dsc = __half2float(use_pre ? pre_sh_d : __ldg(&scales[gi]));
#pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) {
                const float4* xf_t = sh_xf_base + static_cast<size_t>(t) * m4;
                const float v = dsc * qwen4_px_dot8_w(w, xf_t[idx8], xf_t[m8 + idx8]);
                acc[t] = fmaf(s_sh[t], v, acc[t]);
            }
        }
    }

#pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
        if (lane == 0u) s_part[t][warp] = acc[t];
    }
    __syncthreads();

    if (threadIdx.x < 2u) {
        const uint32_t out_r = row_base + threadIdx.x;
        if (out_r < d) {
#pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) {
                moe_out[static_cast<size_t>(t) * d + out_r] =
                    s_part[t][threadIdx.x * 2u] + s_part[t][threadIdx.x * 2u + 1u];
            }
        }
    }
}

// D2d (MOE_D2=3): 0-ULP bit-exact cross-token deduplicating Q4_K + Q8_0 sh_d MoE Down+Reduce (T=2).
// Uses 1 warp per row (`BLK_ROWS` rows/CTA = `BLK_ROWS * 32` threads): reproduces identical even
// ({0,2,4,6} + sh_d[0..7]) and odd ({1,3,5,7} + sh_d[8..15]) reduction trees as t2_down_reduce
// while reading shared Q4_K expert weights ONCE across both tokens (36 KiB SMEM).
template <uint32_t BLK_ROWS = 2u>
__global__ void __launch_bounds__(BLK_ROWS * 32u) qwen4_moe_t2_down_dedup_exact_px_kernel(
    const int32_t* __restrict__ topk_experts,
    const float* __restrict__ topk_weights,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* __restrict__ slot_inter,
    int down_qtype, const void* down_p0, const void* down_p1, const void* down_p2, const void* down_p3,
    float* __restrict__ moe_out,
    const void* sh_d_p0, const void* sh_d_p1,
    const float* __restrict__ sh_gate
) {
    (void)down_p2;
    (void)down_p3;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t row_base0 = blockIdx.x * BLK_ROWS;
    const uint32_t r_pre = row_base0 + warp;
    const uint32_t sh_nb_pre = moe_ff / 32u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint2* sh_w2 = reinterpret_cast<const uint2*>(sh_d_p0);
    const __half* sh_sc = reinterpret_cast<const __half*>(sh_d_p1);
    uint2 pre_sh_q = make_uint2(0u, 0u);
    __half pre_sh_d = __float2half(0.0f);
    if (r_pre < d && blk_lane < sh_nb_pre) {
        const size_t gi_pre = static_cast<size_t>(r_pre) * sh_nb_pre + blk_lane;
        pre_sh_q = __ldg(&sh_w2[gi_pre * 4u + sub]);
        pre_sh_d = __ldg(&sh_sc[gi_pre]);
    }
    LOOPY_PDL_ENTRY();
    extern __shared__ float qwen4_smem_f32[];
    __shared__ int32_t s_exp0[16];
    __shared__ int32_t s_exp1[16];
    __shared__ float s_w0[16];
    __shared__ float s_w1[16];
    __shared__ int32_t s_match1[8];
    __shared__ float s_sh[2];

    const uint32_t slots = top_k + 1u;
    const size_t tok_inter_stride = static_cast<size_t>(slots) * moe_ff;
    const int32_t* t_exp0 = topk_experts;
    const int32_t* t_exp1 = topk_experts + top_k;
    const float* t_w0 = topk_weights;
    const float* t_w1 = topk_weights + top_k;
    if (threadIdx.x < top_k && threadIdx.x < 16u) {
        s_exp0[threadIdx.x] = loopy_ld_act(&t_exp0[threadIdx.x]);
        s_w0[threadIdx.x] = loopy_ld_act(&t_w0[threadIdx.x]);
        s_exp1[threadIdx.x] = loopy_ld_act(&t_exp1[threadIdx.x]);
        s_w1[threadIdx.x] = loopy_ld_act(&t_w1[threadIdx.x]);
    }
    if (threadIdx.x < 2u) {
        s_sh[threadIdx.x] = loopy_ld_act(&sh_gate[threadIdx.x]);
    }
    __syncthreads();
    if (threadIdx.x < 8u) {
        const int32_t e1 = s_exp1[threadIdx.x];
        int32_t m = -1;
        for (uint32_t s = 0u; s < 8u; ++s) {
            if (s_exp0[s] == e1) { m = static_cast<int32_t>(s); break; }
        }
        s_match1[threadIdx.x] = m;
    }

    float4* sh_xf0 = reinterpret_cast<float4*>(qwen4_smem_f32);
    float4* sh_xf1 = sh_xf0 + (moe_ff >> 2);
    float* rt_sm0 = qwen4_smem_f32 + 2u * moe_ff;
    float* rt_sm1 = rt_sm0 + top_k * moe_ff;
    const uint32_t m4 = moe_ff >> 2;
    const uint32_t m8 = moe_ff >> 3;
    const float4* g_sh0 = reinterpret_cast<const float4*>(slot_inter + static_cast<size_t>(top_k) * moe_ff);
    const float4* g_sh1 = reinterpret_cast<const float4*>(slot_inter + tok_inter_stride + static_cast<size_t>(top_k) * moe_ff);
    for (uint32_t j = threadIdx.x; j < m4; j += BLK_ROWS * 32u) {
        const uint32_t dst_j = (j & 1u) * m8 + (j >> 1);
        sh_xf0[dst_j] = loopy_ld_act(&g_sh0[j]);
        sh_xf1[dst_j] = loopy_ld_act(&g_sh1[j]);
    }
    qwen4_load_f32_smem_cta(slot_inter, top_k * moe_ff, rt_sm0);
    qwen4_load_f32_smem_cta(slot_inter + tok_inter_stride, top_k * moe_ff, rt_sm1);
    __syncthreads();

    const uint32_t hw = lane >> 4;
    const uint32_t sub_lane = lane & 15u;
    const uint2* w_u2 = reinterpret_cast<const uint2*>(down_p0);
    const uint4* sc_dm = reinterpret_cast<const uint4*>(down_p1);
    const int m0 = s_match1[0], m1 = s_match1[1], m2 = s_match1[2], m3 = s_match1[3];
    const int m4_i = s_match1[4], m5 = s_match1[5], m6 = s_match1[6], m7 = s_match1[7];

    for (uint32_t row_base = row_base0; row_base < d; row_base += gridDim.x * BLK_ROWS) {
        const uint32_t r = row_base + warp;
        if (r >= d) continue;

        float acc0_e = 0.0f, acc0_o = 0.0f;
        float acc1_e = 0.0f, acc1_o = 0.0f;
        if (down_qtype == LOOPY_QTYPE_Q4_K && top_k == 8u && moe_ff == 512u) {
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
#pragma unroll
            for (uint32_t s = 0u; s < 8u; ++s) {
                const int32_t exp_id = s_exp0[s];
                if (exp_id >= 0 && static_cast<uint32_t>(exp_id) < n_experts) {
                    const size_t gi = (static_cast<size_t>(exp_id) * d + r) * 2u + hw;
                    const uint4 scdm = __ldg(&sc_dm[gi]);
                    const uint2 qp = __ldg(&w_u2[gi * 16u + sub_lane]);
                    const float dot0 = qwen4_px_dot_q4_k_halfwarp_vals(
                        scdm, qp, rt_sm0 + (static_cast<size_t>(s) * 2u + hw) * 256u, sub_lane);
                    if ((s & 1u) == 0u) acc0_e = fmaf(s_w0[s], dot0, acc0_e);
                    else                acc0_o = fmaf(s_w0[s], dot0, acc0_o);
                    const int si = static_cast<int>(s);
                    if (m0 == si) c0 = qwen4_px_dot_q4_k_halfwarp_vals(scdm, qp, rt_sm1 + (0u * 2u + hw) * 256u, sub_lane);
                    if (m1 == si) c1 = qwen4_px_dot_q4_k_halfwarp_vals(scdm, qp, rt_sm1 + (1u * 2u + hw) * 256u, sub_lane);
                    if (m2 == si) c2 = qwen4_px_dot_q4_k_halfwarp_vals(scdm, qp, rt_sm1 + (2u * 2u + hw) * 256u, sub_lane);
                    if (m3 == si) c3 = qwen4_px_dot_q4_k_halfwarp_vals(scdm, qp, rt_sm1 + (3u * 2u + hw) * 256u, sub_lane);
                    if (m4_i == si) c4 = qwen4_px_dot_q4_k_halfwarp_vals(scdm, qp, rt_sm1 + (4u * 2u + hw) * 256u, sub_lane);
                    if (m5 == si) c5 = qwen4_px_dot_q4_k_halfwarp_vals(scdm, qp, rt_sm1 + (5u * 2u + hw) * 256u, sub_lane);
                    if (m6 == si) c6 = qwen4_px_dot_q4_k_halfwarp_vals(scdm, qp, rt_sm1 + (6u * 2u + hw) * 256u, sub_lane);
                    if (m7 == si) c7 = qwen4_px_dot_q4_k_halfwarp_vals(scdm, qp, rt_sm1 + (7u * 2u + hw) * 256u, sub_lane);
                }
            }
#pragma unroll
            for (uint32_t u = 0u; u < 8u; ++u) {
                const int32_t exp_id = s_exp1[u];
                if (exp_id >= 0 && static_cast<uint32_t>(exp_id) < n_experts) {
                    const int mu = (u == 0u) ? m0 : (u == 1u) ? m1 : (u == 2u) ? m2 : (u == 3u) ? m3
                                 : (u == 4u) ? m4_i : (u == 5u) ? m5 : (u == 6u) ? m6 : m7;
                    float dot1;
                    if (mu >= 0) {
                        dot1 = (u == 0u) ? c0 : (u == 1u) ? c1 : (u == 2u) ? c2 : (u == 3u) ? c3
                             : (u == 4u) ? c4 : (u == 5u) ? c5 : (u == 6u) ? c6 : c7;
                    } else {
                        const size_t gi = (static_cast<size_t>(exp_id) * d + r) * 2u + hw;
                        const uint4 scdm = __ldg(&sc_dm[gi]);
                        const uint2 qp = __ldg(&w_u2[gi * 16u + sub_lane]);
                        dot1 = qwen4_px_dot_q4_k_halfwarp_vals(
                            scdm, qp, rt_sm1 + (static_cast<size_t>(u) * 2u + hw) * 256u, sub_lane);
                    }
                    if ((u & 1u) == 0u) acc1_e = fmaf(s_w1[u], dot1, acc1_e);
                    else                acc1_o = fmaf(s_w1[u], dot1, acc1_o);
                }
            }
        }
        const float w_sh0 = s_sh[0];
        const float w_sh1 = s_sh[1];
        const uint32_t nb = moe_ff / 32u;
        for (uint32_t b = blk_lane; b < nb; b += 8u) {
            const size_t gi = static_cast<size_t>(r) * nb + b;
            const uint32_t idx8 = b * 4u + sub;
            const bool use_pre = (row_base == row_base0 && b == blk_lane);
            float w[8];
            qwen4_px_w8(use_pre ? pre_sh_q : __ldg(&sh_w2[gi * 4u + sub]), w);
            const float dsc = __half2float(use_pre ? pre_sh_d : __ldg(&sh_sc[gi]));
            const float v0 = dsc * qwen4_px_dot8_w(w, sh_xf0[idx8], sh_xf0[m8 + idx8]);
            const float v1 = dsc * qwen4_px_dot8_w(w, sh_xf1[idx8], sh_xf1[m8 + idx8]);
            if (b < 8u) {
                acc0_e = fmaf(w_sh0, v0, acc0_e);
                acc1_e = fmaf(w_sh1, v1, acc1_e);
            } else {
                acc0_o = fmaf(w_sh0, v0, acc0_o);
                acc1_o = fmaf(w_sh1, v1, acc1_o);
            }
        }
        const float s0_e = warp_reduce_sum(acc0_e);
        const float s0_o = warp_reduce_sum(acc0_o);
        const float s1_e = warp_reduce_sum(acc1_e);
        const float s1_o = warp_reduce_sum(acc1_o);
        if (lane == 0u) {
            moe_out[r] = s0_e + s0_o;
            moe_out[d + r] = s1_e + s1_o;
        }
    }
}

// Shared-expert-only Q8_0 Gate+Up+SwiGLU PX kernel for NT=2..4 with pre-PDL LDG256 prefetch.
// Reads Q8_0 sh_g / sh_u once across all NT tokens and writes sh_gate_out[0..NT-1] + slot_inter.
template <uint32_t NT, bool SH_LDG256 = true>
__global__ void __launch_bounds__(128) qwen4_moe_shexp_gate_up_px_kernel(
    uint32_t top_k,
    uint32_t d,
    uint32_t moe_ff,
    const float* __restrict__ x,
    float* __restrict__ slot_inter,
    const void* sh_g_p0, const void* sh_g_p1,
    const void* sh_u_p0, const void* sh_u_p1,
    const float* __restrict__ sh_gate_inp,
    float* __restrict__ sh_gate_out
) {
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_red[NT][8];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t bid = blockIdx.x;
    const uint32_t r = bid * 4u + warp;
    const uint32_t nb = d / 32u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t quad_base = lane & ~3u;
    const uint2* g_qs = reinterpret_cast<const uint2*>(sh_g_p0);
    const __half* g_sc = reinterpret_cast<const __half*>(sh_g_p1);
    const uint2* u_qs = reinterpret_cast<const uint2*>(sh_u_p0);
    const __half* u_sc = reinterpret_cast<const __half*>(sh_u_p1);

    Qwen4U32x8 pg0{}, pu0{};
    float dg0 = 0.0f, du0 = 0.0f;
    if constexpr (SH_LDG256) {
        if (r < moe_ff && nb >= 32u) {
            const size_t row_blk = static_cast<size_t>(r) * nb;
            const uint32_t b_ld = blk_lane + sub * 8u;
            pg0 = qwen4_ldg256_u2x4(&g_qs[row_blk * 4u + b_ld * 4u]);
            pu0 = qwen4_ldg256_u2x4(&u_qs[row_blk * 4u + b_ld * 4u]);
            dg0 = __half2float(__ldg(&g_sc[row_blk + b_ld]));
            du0 = __half2float(__ldg(&u_sc[row_blk + b_ld]));
        }
    }
    LOOPY_PDL_ENTRY();

    const uint32_t d4 = d >> 2;
    const uint32_t d8 = d >> 3;
    float4* sh_x = reinterpret_cast<float4*>(qwen4_smem_f32);
    const float4* gx = reinterpret_cast<const float4*>(x);
    for (uint32_t j = threadIdx.x; j < d4; j += 128u) {
        const uint32_t dst_j = (j & 1u) * d8 + (j >> 1);
#pragma unroll
        for (uint32_t t = 0u; t < NT; ++t) {
            sh_x[static_cast<size_t>(t) * d4 + dst_j] = loopy_ld_act(&gx[static_cast<size_t>(t) * d4 + j]);
        }
    }
    if (bid == 0u) {
        if (sh_gate_inp != nullptr) {
            float gdot[NT];
#pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) gdot[t] = 0.0f;
            for (uint32_t i = threadIdx.x; i < d; i += 128u) {
                const float w = __ldg(&sh_gate_inp[i]);
#pragma unroll
                for (uint32_t t = 0u; t < NT; ++t) {
                    gdot[t] = fmaf(w, loopy_ld_act(&x[static_cast<size_t>(t) * d + i]), gdot[t]);
                }
            }
#pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) {
                const float gsum = block_reduce_sum(gdot[t], s_red[t]);
                if (threadIdx.x == 0u) sh_gate_out[t] = qwen4_sigmoid_f32(gsum);
            }
        } else if (threadIdx.x == 0u) {
#pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) sh_gate_out[t] = 1.0f;
        }
    }
    __syncthreads();
    if (r >= moe_ff) return;

    const uint32_t slots = top_k + 1u;
    float ag[NT], au[NT];
#pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) {
        ag[t] = 0.0f;
        au[t] = 0.0f;
    }

    if constexpr (SH_LDG256) {
        const size_t row_blk = static_cast<size_t>(r) * nb;
        for (uint32_t b_base = 0u; b_base < nb; b_base += 32u) {
            Qwen4U32x8 pg_nxt{}, pu_nxt{};
            float dg_nxt = 0.0f, du_nxt = 0.0f;
            const uint32_t nxt = b_base + 32u;
            if (nxt < nb) {
                const uint32_t b_ld = nxt + blk_lane + sub * 8u;
                pg_nxt = qwen4_ldg256_u2x4(&g_qs[row_blk * 4u + b_ld * 4u]);
                pu_nxt = qwen4_ldg256_u2x4(&u_qs[row_blk * 4u + b_ld * 4u]);
                dg_nxt = __half2float(__ldg(&g_sc[row_blk + b_ld]));
                du_nxt = __half2float(__ldg(&u_sc[row_blk + b_ld]));
            }
            qwen4_xpose_quad_u2(pg0, sub);
            qwen4_xpose_quad_u2(pu0, sub);
#pragma unroll
            for (uint32_t kk = 0u; kk < 4u; ++kk) {
                const uint32_t bl = b_base + blk_lane + kk * 8u;
                const uint32_t idx8 = bl * 4u + sub;
                float wg[8], wu[8];
                qwen4_px_w8(pg0.u[kk], wg);
                qwen4_px_w8(pu0.u[kk], wu);
                const float dsg = __shfl_sync(0xffffffffu, dg0, quad_base + kk);
                const float dsu = __shfl_sync(0xffffffffu, du0, quad_base + kk);
#pragma unroll
                for (uint32_t t = 0u; t < NT; ++t) {
                    const float4 xa = sh_x[static_cast<size_t>(t) * d4 + idx8];
                    const float4 xb = sh_x[static_cast<size_t>(t) * d4 + d8 + idx8];
                    ag[t] = fmaf(dsg, qwen4_px_dot8_w(wg, xa, xb), ag[t]);
                    au[t] = fmaf(dsu, qwen4_px_dot8_w(wu, xa, xb), au[t]);
                }
            }
            if (nxt < nb) {
                pg0 = pg_nxt; pu0 = pu_nxt; dg0 = dg_nxt; du0 = du_nxt;
            }
        }
    } else {
        const size_t row_blk = static_cast<size_t>(r) * nb;
        for (uint32_t b = blk_lane; b < nb; b += 8u) {
            const uint32_t idx8 = b * 4u + sub;
            float wg[8], wu[8];
            qwen4_px_w8(__ldg(&g_qs[row_blk * 4u + idx8]), wg);
            const float dsg = __half2float(__ldg(&g_sc[row_blk + b]));
            qwen4_px_w8(__ldg(&u_qs[row_blk * 4u + idx8]), wu);
            const float dsu = __half2float(__ldg(&u_sc[row_blk + b]));
#pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) {
                const float4 xa = sh_x[static_cast<size_t>(t) * d4 + idx8];
                const float4 xb = sh_x[static_cast<size_t>(t) * d4 + d8 + idx8];
                ag[t] = fmaf(dsg, qwen4_px_dot8_w(wg, xa, xb), ag[t]);
                au[t] = fmaf(dsu, qwen4_px_dot8_w(wu, xa, xb), au[t]);
            }
        }
    }
#pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) {
        ag[t] = warp_reduce_sum(ag[t]);
        au[t] = warp_reduce_sum(au[t]);
    }
    if (lane == 0u) {
#pragma unroll
        for (uint32_t t = 0u; t < NT; ++t) {
            slot_inter[(static_cast<size_t>(t) * slots + top_k) * moe_ff + r] = qwen4_silu_f32(ag[t]) * au[t];
        }
    }
}

// Split routed-only MoE Gate+Up+SwiGLU PX kernel for NT=2..4 (uses only d*4 = 8 KiB SMEM -> max SM occupancy,
// and orders CTAs ((local_slot*row_tiles+rt)*NT + t) for adjacent L2 expert reuse).
template <uint32_t NT, bool LDG256>
__global__ void __launch_bounds__(128) qwen4_moe_routed_gate_up_px_kernel(
    const int32_t* __restrict__ topk_experts,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* __restrict__ x,
    int gate_qtype, const void* gate_p0, const void* gate_p1, const void* gate_p2, const void* gate_p3,
    int up_qtype,   const void* up_p0,   const void* up_p1,   const void* up_p2,   const void* up_p3,
    float* __restrict__ slot_inter
) {
    LOOPY_PDL_ENTRY();
    extern __shared__ float qwen4_smem_f32[];
    const uint32_t slots = top_k + 1u;
    const uint32_t row_tiles = (moe_ff + 3u) >> 2;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t bid = blockIdx.x;

    uint32_t pair, t;
    if constexpr (NT == 2u) {
        pair = bid >> 1;
        t = bid & 1u;
    } else {
        pair = bid / NT;
        t = bid - pair * NT;
    }
    const uint32_t local_slot = pair / row_tiles;
    const uint32_t rt = pair - local_slot * row_tiles;
    if (local_slot >= top_k) return;
    const uint32_t r = rt * 4u + warp;

    qwen4_load_f32_smem_cta(x + static_cast<size_t>(t) * d, d, qwen4_smem_f32);
    __syncthreads();
    if (r >= moe_ff) return;

    const size_t global_slot = static_cast<size_t>(t) * slots + local_slot;
    const int32_t exp_id = loopy_ld_act(&topk_experts[static_cast<size_t>(t) * top_k + local_slot]);
    if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) {
        if (lane == 0u) slot_inter[global_slot * moe_ff + r] = 0.0f;
        return;
    }
    float g_val = 0.0f, u_val = 0.0f;
    if constexpr (LDG256) {
        const uint4* g_qs = reinterpret_cast<const uint4*>(gate_p0);
        const uint4* g_sc_dm = reinterpret_cast<const uint4*>(gate_p1);
        const uint4* u_qs = reinterpret_cast<const uint4*>(up_p0);
        const uint4* u_sc_dm = reinterpret_cast<const uint4*>(up_p1);
        const size_t row_blk = (static_cast<size_t>(exp_id) * moe_ff + r) * 8u;
        const uint32_t blk_lane = lane >> 4;
        const uint32_t sub_lane = lane & 15u;
        const uint32_t g = sub_lane >> 2;
        const uint32_t c = sub_lane & 3u;
        const uint32_t src_b = lane >> 2;
        const uint32_t src_g = lane & 3u;
        const Qwen4U32x8 gq = qwen4_ldg256_u2x4(&g_qs[(row_blk + src_b) * 8u + src_g * 2u]);
        const Qwen4U32x8 uq = qwen4_ldg256_u2x4(&u_qs[(row_blk + src_b) * 8u + src_g * 2u]);
        const uint4 g_sc_row = (lane < 8u) ? __ldg(&g_sc_dm[row_blk + lane]) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 u_sc_row = (lane < 8u) ? __ldg(&u_sc_dm[row_blk + lane]) : make_uint4(0u, 0u, 0u, 0u);
        float acc_g = 0.0f;
        float acc_u = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t b = blk_lane + k * 2u;
            const uint32_t src_lane = b * 4u + g;
            const uint4 g_scdm = make_uint4(
                __shfl_sync(0xffffffffu, g_sc_row.x, b),
                __shfl_sync(0xffffffffu, g_sc_row.y, b),
                __shfl_sync(0xffffffffu, g_sc_row.z, b),
                __shfl_sync(0xffffffffu, g_sc_row.w, b));
            const uint4 u_scdm = make_uint4(
                __shfl_sync(0xffffffffu, u_sc_row.x, b),
                __shfl_sync(0xffffffffu, u_sc_row.y, b),
                __shfl_sync(0xffffffffu, u_sc_row.z, b),
                __shfl_sync(0xffffffffu, u_sc_row.w, b));
            const uint2 g0 = make_uint2(__shfl_sync(0xffffffffu, gq.u[0].x, src_lane), __shfl_sync(0xffffffffu, gq.u[0].y, src_lane));
            const uint2 g1 = make_uint2(__shfl_sync(0xffffffffu, gq.u[1].x, src_lane), __shfl_sync(0xffffffffu, gq.u[1].y, src_lane));
            const uint2 g2 = make_uint2(__shfl_sync(0xffffffffu, gq.u[2].x, src_lane), __shfl_sync(0xffffffffu, gq.u[2].y, src_lane));
            const uint2 g3 = make_uint2(__shfl_sync(0xffffffffu, gq.u[3].x, src_lane), __shfl_sync(0xffffffffu, gq.u[3].y, src_lane));
            const uint2 gqp = (c == 0u) ? g0 : ((c == 1u) ? g1 : ((c == 2u) ? g2 : g3));
            const uint2 u0 = make_uint2(__shfl_sync(0xffffffffu, uq.u[0].x, src_lane), __shfl_sync(0xffffffffu, uq.u[0].y, src_lane));
            const uint2 u1 = make_uint2(__shfl_sync(0xffffffffu, uq.u[1].x, src_lane), __shfl_sync(0xffffffffu, uq.u[1].y, src_lane));
            const uint2 u2 = make_uint2(__shfl_sync(0xffffffffu, uq.u[2].x, src_lane), __shfl_sync(0xffffffffu, uq.u[2].y, src_lane));
            const uint2 u3 = make_uint2(__shfl_sync(0xffffffffu, uq.u[3].x, src_lane), __shfl_sync(0xffffffffu, uq.u[3].y, src_lane));
            const uint2 uqp = (c == 0u) ? u0 : ((c == 1u) ? u1 : ((c == 2u) ? u2 : u3));
            float dg = 0.0f, du = 0.0f;
            qwen4_px_dot_q4_k_halfwarp_dual_vals(
                g_scdm, gqp, u_scdm, uqp, qwen4_smem_f32 + b * 256u, sub_lane, dg, du);
            acc_g += dg;
            acc_u += du;
        }
        g_val = warp_reduce_sum(acc_g);
        u_val = warp_reduce_sum(acc_u);
    } else if (gate_qtype == LOOPY_QTYPE_Q4_K && up_qtype == LOOPY_QTYPE_Q4_K) {
        const size_t exp_row = static_cast<size_t>(exp_id) * moe_ff + r;
        const uint32_t nb = d / 256u;
        const size_t row_blk = exp_row * nb;
        const uint4* g_qs = reinterpret_cast<const uint4*>(gate_p0);
        const uint4* g_sc_dm = reinterpret_cast<const uint4*>(gate_p1);
        const uint4* u_qs = reinterpret_cast<const uint4*>(up_p0);
        const uint4* u_sc_dm = reinterpret_cast<const uint4*>(up_p1);
        const uint32_t blk_lane = lane >> 4;
        const uint32_t sub_lane = lane & 15u;
        float acc_g = 0.0f, acc_u = 0.0f;
        for (uint32_t b = blk_lane; b < nb; b += 2u) {
            const size_t gi = row_blk + b;
            float dg = 0.0f, du = 0.0f;
            qwen4_px_dot_q4_k_halfwarp_dual(
                g_qs + gi * 8u, g_sc_dm + gi,
                u_qs + gi * 8u, u_sc_dm + gi,
                qwen4_smem_f32 + b * 256u, sub_lane, dg, du);
            acc_g += dg;
            acc_u += du;
        }
        g_val = warp_reduce_sum(acc_g);
        u_val = warp_reduce_sum(acc_u);
    } else {
        const size_t exp_row = static_cast<size_t>(exp_id) * moe_ff + r;
        g_val = qwen4_moe_dot_row_warp_px(gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3, exp_row, d, qwen4_smem_f32, lane);
        u_val = qwen4_moe_dot_row_warp_px(up_qtype, up_p0, up_p1, up_p2, up_p3, exp_row, d, qwen4_smem_f32, lane);
    }
    if (lane == 0u) {
        slot_inter[global_slot * moe_ff + r] = qwen4_silu_f32(g_val) * u_val;
    }
}

// Unified NT=2..4 pipelined 1-wave PX MoE Down+Reduce routed kernel (512 CTAs x 256 thr, 20-24 KiB SMEM):
// Pre-PDL prefetches Q8_0 sh_d weights, stages sh_xf[0..NT-1] once, reuses 16 KiB rt_sm per token,
// and uses PIPE_WAYS (4 or 2) directly inline to overlap all Q4_K HBM loads across tokens with zero loss.
template <uint32_t NT, uint32_t PIPE_WAYS = 4u>
__global__ void __launch_bounds__(256) qwen4_moe_tn_down_pipe_px_kernel(
    const int32_t* __restrict__ topk_experts,
    const float* __restrict__ topk_weights,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* __restrict__ slot_inter,
    int down_qtype, const void* down_p0, const void* down_p1, const void* down_p2, const void* down_p3,
    float* __restrict__ moe_out,
    const void* sh_d_p0, const void* sh_d_p1,
    const float* __restrict__ sh_gate
) {
    const uint32_t row_base_pre = blockIdx.x * 4u;
    const uint32_t row_tid_pre = threadIdx.x & 63u;
    const uint32_t r_pre = row_base_pre + (threadIdx.x >> 6);
    const uint32_t sh_nb_pre = moe_ff / 32u;
    const uint32_t sh_b_pre = row_tid_pre >> 2;
    const uint32_t sh_sub_pre = row_tid_pre & 3u;
    uint2 pre_sh_q = make_uint2(0u, 0u);
    __half pre_sh_d = __float2half(0.0f);
    if (r_pre < d && sh_b_pre < sh_nb_pre) {
        const size_t gi_pre = static_cast<size_t>(r_pre) * sh_nb_pre + sh_b_pre;
        const uint2* w_u2 = reinterpret_cast<const uint2*>(sh_d_p0);
        const __half* scales = reinterpret_cast<const __half*>(sh_d_p1);
        pre_sh_q = __ldg(&w_u2[gi_pre * 4u + sh_sub_pre]);
        pre_sh_d = __ldg(&scales[gi_pre]);
    }
    LOOPY_PDL_ENTRY();
    extern __shared__ float qwen4_smem_f32[];
    __shared__ int32_t s_exp[NT][16];
    __shared__ float s_w[NT][16];
    __shared__ float s_sh[NT];
    __shared__ float s_part[NT][8];

    const uint32_t slots = top_k + 1u;
    const size_t tok_inter_stride = static_cast<size_t>(slots) * moe_ff;
    if (threadIdx.x < NT * top_k) {
        const uint32_t tt = threadIdx.x / top_k;
        const uint32_t kk = threadIdx.x - tt * top_k;
        if (kk < 16u) {
            s_exp[tt][kk] = loopy_ld_act(&topk_experts[static_cast<size_t>(tt) * top_k + kk]);
            s_w[tt][kk] = loopy_ld_act(&topk_weights[static_cast<size_t>(tt) * top_k + kk]);
        }
    }
    if (threadIdx.x < NT) {
        s_sh[threadIdx.x] = loopy_ld_act(&sh_gate[threadIdx.x]);
    }

    float4* sh_xf_base = reinterpret_cast<float4*>(qwen4_smem_f32);
    float* rt_sm = qwen4_smem_f32 + NT * moe_ff;
    const uint32_t m4 = moe_ff >> 2;
    const uint32_t m8 = moe_ff >> 3;
    for (uint32_t j = threadIdx.x; j < m4; j += 256u) {
        const uint32_t dst_j = (j & 1u) * m8 + (j >> 1);
#pragma unroll
        for (uint32_t t = 0u; t < NT; ++t) {
            const float4* g_sh = reinterpret_cast<const float4*>(
                slot_inter + t * tok_inter_stride + static_cast<size_t>(top_k) * moe_ff);
            sh_xf_base[static_cast<size_t>(t) * m4 + dst_j] = loopy_ld_act(&g_sh[j]);
        }
    }
    qwen4_load_f32_smem_cta(slot_inter, top_k * moe_ff, rt_sm);
    __syncthreads();

    const uint32_t row_base = blockIdx.x * 4u;
    const uint32_t row_in_cta = threadIdx.x >> 6;
    const uint32_t row_tid = threadIdx.x & 63u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t r = row_base + row_in_cta;

    float acc[NT];
#pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) acc[t] = 0.0f;

    const bool use_pipe_q4k = (down_qtype == LOOPY_QTYPE_Q4_K && top_k == 8u && moe_ff == 512u);
    const uint32_t hw = row_tid >> 4;
    const uint32_t sub_lane = row_tid & 15u;
    const uint2* w_u2 = reinterpret_cast<const uint2*>(down_p0);
    const uint4* sc_dm = reinterpret_cast<const uint4*>(down_p1);
    for (uint32_t t = 0u; t < NT; ++t) {
        if (t > 0u) {
            __syncthreads();
            qwen4_load_f32_smem_cta(slot_inter + t * tok_inter_stride, top_k * moe_ff, rt_sm);
            __syncthreads();
        }
        if (r < d) {
            if (use_pipe_q4k) {
                float pipe_acc = 0.0f;
                if constexpr (PIPE_WAYS == 4u) {
                    bool ok4[4];
                    float ws4[4];
                    uint32_t slot4[4], b4[4];
                    uint4 scdm4[4];
                    uint2 qp4[4];
#pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const uint32_t flat = hw + k * 4u;
                        const uint32_t slot = flat >> 1;
                        const uint32_t b = flat & 1u;
                        const int32_t exp_id = s_exp[t][slot];
                        ok4[k] = (exp_id >= 0 && static_cast<uint32_t>(exp_id) < n_experts);
                        if (ok4[k]) {
                            ws4[k] = s_w[t][slot];
                            const size_t gi = (static_cast<size_t>(exp_id) * d + r) * 2u + b;
                            scdm4[k] = __ldg(&sc_dm[gi]);
                            qp4[k] = __ldg(&w_u2[gi * 16u + sub_lane]);
                            slot4[k] = slot;
                            b4[k] = b;
                        }
                    }
#pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        if (ok4[k]) {
                            pipe_acc = fmaf(ws4[k], qwen4_px_dot_q4_k_halfwarp_vals(
                                scdm4[k], qp4[k], rt_sm + (static_cast<size_t>(slot4[k]) * 2u + b4[k]) * 256u, sub_lane), pipe_acc);
                        }
                    }
                } else {
                    bool cur_ok = false;
                    float cur_ws = 0.0f;
                    uint32_t cur_slot = 0u, cur_b = 0u;
                    uint4 cur_scdm = make_uint4(0u, 0u, 0u, 0u);
                    uint2 cur_qp = make_uint2(0u, 0u);
                    {
                        const uint32_t slot = hw >> 1;
                        const uint32_t b = hw & 1u;
                        const int32_t exp_id = s_exp[t][slot];
                        if (exp_id >= 0 && static_cast<uint32_t>(exp_id) < n_experts) {
                            cur_ws = s_w[t][slot];
                            const size_t gi = (static_cast<size_t>(exp_id) * d + r) * 2u + b;
                            cur_scdm = __ldg(&sc_dm[gi]);
                            cur_qp = __ldg(&w_u2[gi * 16u + sub_lane]);
                            cur_slot = slot;
                            cur_b = b;
                            cur_ok = true;
                        }
                    }
#pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const uint32_t nxt_flat = hw + (k + 1u) * 4u;
                        bool nxt_ok = false;
                        float nxt_ws = 0.0f;
                        uint32_t nxt_slot = 0u, nxt_b = 0u;
                        uint4 nxt_scdm = make_uint4(0u, 0u, 0u, 0u);
                        uint2 nxt_qp = make_uint2(0u, 0u);
                        if (nxt_flat < 16u) {
                            const uint32_t slot = nxt_flat >> 1;
                            const uint32_t b = nxt_flat & 1u;
                            const int32_t exp_id = s_exp[t][slot];
                            if (exp_id >= 0 && static_cast<uint32_t>(exp_id) < n_experts) {
                                nxt_ws = s_w[t][slot];
                                const size_t gi = (static_cast<size_t>(exp_id) * d + r) * 2u + b;
                                nxt_scdm = __ldg(&sc_dm[gi]);
                                nxt_qp = __ldg(&w_u2[gi * 16u + sub_lane]);
                                nxt_slot = slot;
                                nxt_b = b;
                                nxt_ok = true;
                            }
                        }
                        if (cur_ok) {
                            pipe_acc = fmaf(cur_ws, qwen4_px_dot_q4_k_halfwarp_vals(
                                cur_scdm, cur_qp, rt_sm + (static_cast<size_t>(cur_slot) * 2u + cur_b) * 256u, sub_lane), pipe_acc);
                        }
                        cur_ok = nxt_ok;
                        cur_ws = nxt_ws;
                        cur_slot = nxt_slot;
                        cur_b = nxt_b;
                        cur_scdm = nxt_scdm;
                        cur_qp = nxt_qp;
                    }
                }
                acc[t] = pipe_acc;
            } else {
                acc[t] = qwen4_moe_down_routed_px_acc<false, false>(
                    r, row_tid, top_k, n_experts, d, moe_ff,
                    s_exp[t], s_w[t], topk_experts + static_cast<size_t>(t) * top_k,
                    topk_weights + static_cast<size_t>(t) * top_k,
                    rt_sm, down_qtype, down_p0, down_p1, down_p2, down_p3);
            }
        }
    }

    if (r < d) {
        const uint32_t nb = moe_ff / 32u;
        const uint32_t blk_lane = row_tid >> 2;
        const uint32_t sub = row_tid & 3u;
        const uint2* w_u2 = reinterpret_cast<const uint2*>(sh_d_p0);
        const __half* scales = reinterpret_cast<const __half*>(sh_d_p1);
        for (uint32_t b = blk_lane; b < nb; b += 16u) {
            const size_t gi = static_cast<size_t>(r) * nb + b;
            const uint32_t idx8 = b * 4u + sub;
            const bool use_pre = (b == blk_lane);
            float w[8];
            qwen4_px_w8(use_pre ? pre_sh_q : __ldg(&w_u2[gi * 4u + sub]), w);
            const float dsc = __half2float(use_pre ? pre_sh_d : __ldg(&scales[gi]));
#pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) {
                const float4* xf_t = sh_xf_base + static_cast<size_t>(t) * m4;
                const float v = dsc * qwen4_px_dot8_w(w, xf_t[idx8], xf_t[m8 + idx8]);
                acc[t] = fmaf(s_sh[t], v, acc[t]);
            }
        }
    }

#pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
        if (lane == 0u) s_part[t][warp] = acc[t];
    }
    __syncthreads();

    if (threadIdx.x < 4u) {
        const uint32_t out_r = row_base + threadIdx.x;
        if (out_r < d) {
#pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) {
                moe_out[static_cast<size_t>(t) * d + out_r] =
                    s_part[t][threadIdx.x * 2u] + s_part[t][threadIdx.x * 2u + 1u];
            }
        }
    }
}

// Stride-parameterized routed-MoE PX Down dot (STRIDE_TID=64 for 2-warp/row, STRIDE_TID=32 for 1-warp/row).
template <uint32_t STRIDE_TID>
__device__ __forceinline__ float qwen4_moe_down_routed_px_acc_stride(
    uint32_t r,
    uint32_t tid,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const int32_t s_exp[16],
    const float s_w[16],
    const int32_t* __restrict__ t_exp,
    const float* __restrict__ t_w,
    const float* __restrict__ rt_sm,
    int down_qtype,
    const void* down_p0,
    const void* down_p1,
    const void* down_p2,
    const void* down_p3
) {
    float acc = 0.0f;
    if (down_qtype == LOOPY_QTYPE_Q4_K) {
        (void)down_p2;
        const uint32_t nb = moe_ff / 256u;
        const uint32_t total_sb = top_k * nb;
        const uint32_t hw = tid >> 4;
        const uint32_t sub_lane = tid & 15u;
        const uint32_t step = STRIDE_TID >> 4;
        const uint4* qs = reinterpret_cast<const uint4*>(down_p0);
        const uint4* sc_dm = reinterpret_cast<const uint4*>(down_p1);
        for (uint32_t flat = hw; flat < total_sb; flat += step) {
            const uint32_t slot = flat / nb;
            const uint32_t b = flat - slot * nb;
            const int32_t exp_id = (slot < 16u) ? s_exp[slot] : loopy_ld_act(&t_exp[slot]);
            if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) continue;
            const float w_s = (slot < 16u) ? s_w[slot] : loopy_ld_act(&t_w[slot]);
            const size_t gi = (static_cast<size_t>(exp_id) * d + r) * nb + b;
            acc = fmaf(w_s, qwen4_px_dot_q4_k_halfwarp(
                qs + gi * 8u, sc_dm + gi,
                rt_sm + (static_cast<size_t>(slot) * nb + b) * 256u, sub_lane), acc);
        }
    } else if (down_qtype == LOOPY_QTYPE_Q6_K) {
        const uint32_t nb = moe_ff / 256u;
        const uint32_t total_sb = top_k * nb;
        const uint32_t hw = tid >> 4;
        const uint32_t sub_lane = tid & 15u;
        const uint32_t step = STRIDE_TID >> 4;
        const uint8_t* ql = reinterpret_cast<const uint8_t*>(down_p0);
        const uint8_t* qh = reinterpret_cast<const uint8_t*>(down_p1);
        const int8_t* sc = reinterpret_cast<const int8_t*>(down_p2);
        const __half* d_arr = reinterpret_cast<const __half*>(down_p3);
        const float4* rt_f4 = reinterpret_cast<const float4*>(rt_sm);
        for (uint32_t flat = hw; flat < total_sb; flat += step) {
            const uint32_t slot = flat / nb;
            const uint32_t b = flat - slot * nb;
            const int32_t exp_id = (slot < 16u) ? s_exp[slot] : loopy_ld_act(&t_exp[slot]);
            if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) continue;
            const float w_s = (slot < 16u) ? s_w[slot] : loopy_ld_act(&t_w[slot]);
            const size_t gi = (static_cast<size_t>(exp_id) * d + r) * nb + b;
            acc = fmaf(w_s, dot_q6_k_f32_halfwarp(
                ql + gi * 128u, qh + gi * 64u, sc + gi * 16u, __ldg(&d_arr[gi]),
                rt_f4 + (static_cast<size_t>(slot) * nb + b) * 64u, sub_lane), acc);
        }
    } else if (down_qtype == LOOPY_QTYPE_Q8_0) {
        const uint32_t nb = moe_ff / 32u;
        const uint32_t total_b = top_k * nb;
        const uint32_t blk_lane = tid >> 2;
        const uint32_t sub = tid & 3u;
        const uint32_t step = STRIDE_TID >> 2;
        const uint2* w_u2 = reinterpret_cast<const uint2*>(down_p0);
        const __half* scales = reinterpret_cast<const __half*>(down_p1);
        const float4* rt_f4 = reinterpret_cast<const float4*>(rt_sm);
        for (uint32_t flat = blk_lane; flat < total_b; flat += step) {
            const uint32_t slot = flat / nb;
            const uint32_t b = flat - slot * nb;
            const int32_t exp_id = (slot < 16u) ? s_exp[slot] : loopy_ld_act(&t_exp[slot]);
            if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) continue;
            const float w_s = (slot < 16u) ? s_w[slot] : loopy_ld_act(&t_w[slot]);
            const size_t gi = (static_cast<size_t>(exp_id) * d + r) * nb + b;
            const size_t xi = (static_cast<size_t>(slot) * nb + b) * 4u + sub;
            acc = fmaf(w_s, __half2float(__ldg(&scales[gi])) * qwen4_px_dot8(
                __ldg(&w_u2[gi * 4u + sub]), rt_f4[xi * 2u], rt_f4[xi * 2u + 1u]), acc);
        }
    } else if (down_qtype == LOOPY_QTYPE_Q4_0) {
        const uint32_t nb = moe_ff / 32u;
        const uint32_t total_b = top_k * nb;
        const uint4* qs = reinterpret_cast<const uint4*>(down_p0);
        const __half* scales = reinterpret_cast<const __half*>(down_p1);
        for (uint32_t flat = tid; flat < total_b; flat += STRIDE_TID) {
            const uint32_t slot = flat / nb;
            const uint32_t b = flat - slot * nb;
            const int32_t exp_id = (slot < 16u) ? s_exp[slot] : loopy_ld_act(&t_exp[slot]);
            if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) continue;
            const float w_s = (slot < 16u) ? s_w[slot] : loopy_ld_act(&t_w[slot]);
            const size_t gi = (static_cast<size_t>(exp_id) * d + r) * nb + b;
            acc = fmaf(w_s, dot_cuda_q4_block_smem_f32(
                __ldg(&qs[gi]), __ldg(&scales[gi]),
                rt_sm + (static_cast<size_t>(slot) * nb + b) * 32u), acc);
        }
    }
    return acc;
}

// Interleaved t=0 / t=1 routed-MoE PX Down dot with dual SMEM buffers for higher MLP.
template <uint32_t STRIDE_TID>
__device__ __forceinline__ void qwen4_moe_down_routed_t2_px_acc(
    uint32_t r,
    uint32_t tid,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const int32_t s_exp0[16], const float s_w0[16],
    const int32_t* __restrict__ t_exp0, const float* __restrict__ t_w0,
    const float* __restrict__ rt_sm0,
    const int32_t s_exp1[16], const float s_w1[16],
    const int32_t* __restrict__ t_exp1, const float* __restrict__ t_w1,
    const float* __restrict__ rt_sm1,
    int down_qtype,
    const void* down_p0, const void* down_p1, const void* down_p2, const void* down_p3,
    float& acc0,
    float& acc1
) {
    if (down_qtype == LOOPY_QTYPE_Q4_K) {
        (void)down_p2;
        const uint32_t nb = moe_ff / 256u;
        const uint32_t total_sb = top_k * nb;
        const uint32_t hw = tid >> 4;
        const uint32_t sub_lane = tid & 15u;
        const uint32_t step = STRIDE_TID >> 4;
        const uint4* qs = reinterpret_cast<const uint4*>(down_p0);
        const uint4* sc_dm = reinterpret_cast<const uint4*>(down_p1);
        for (uint32_t flat = hw; flat < total_sb; flat += step) {
            const uint32_t slot = flat / nb;
            const uint32_t b = flat - slot * nb;
            const size_t xi = (static_cast<size_t>(slot) * nb + b) * 256u;
            const int32_t exp0 = (slot < 16u) ? s_exp0[slot] : loopy_ld_act(&t_exp0[slot]);
            if (exp0 >= 0 && static_cast<uint32_t>(exp0) < n_experts) {
                const float w_s0 = (slot < 16u) ? s_w0[slot] : loopy_ld_act(&t_w0[slot]);
                const size_t gi0 = (static_cast<size_t>(exp0) * d + r) * nb + b;
                acc0 = fmaf(w_s0, qwen4_px_dot_q4_k_halfwarp(qs + gi0 * 8u, sc_dm + gi0, rt_sm0 + xi, sub_lane), acc0);
            }
            const int32_t exp1 = (slot < 16u) ? s_exp1[slot] : loopy_ld_act(&t_exp1[slot]);
            if (exp1 >= 0 && static_cast<uint32_t>(exp1) < n_experts) {
                const float w_s1 = (slot < 16u) ? s_w1[slot] : loopy_ld_act(&t_w1[slot]);
                const size_t gi1 = (static_cast<size_t>(exp1) * d + r) * nb + b;
                acc1 = fmaf(w_s1, qwen4_px_dot_q4_k_halfwarp(qs + gi1 * 8u, sc_dm + gi1, rt_sm1 + xi, sub_lane), acc1);
            }
        }
    } else if (down_qtype == LOOPY_QTYPE_Q6_K) {
        const uint32_t nb = moe_ff / 256u;
        const uint32_t total_sb = top_k * nb;
        const uint32_t hw = tid >> 4;
        const uint32_t sub_lane = tid & 15u;
        const uint32_t step = STRIDE_TID >> 4;
        const uint8_t* ql = reinterpret_cast<const uint8_t*>(down_p0);
        const uint8_t* qh = reinterpret_cast<const uint8_t*>(down_p1);
        const int8_t* sc = reinterpret_cast<const int8_t*>(down_p2);
        const __half* d_arr = reinterpret_cast<const __half*>(down_p3);
        const float4* rt0_f4 = reinterpret_cast<const float4*>(rt_sm0);
        const float4* rt1_f4 = reinterpret_cast<const float4*>(rt_sm1);
        for (uint32_t flat = hw; flat < total_sb; flat += step) {
            const uint32_t slot = flat / nb;
            const uint32_t b = flat - slot * nb;
            const size_t xi = (static_cast<size_t>(slot) * nb + b) * 64u;
            const int32_t exp0 = (slot < 16u) ? s_exp0[slot] : loopy_ld_act(&t_exp0[slot]);
            if (exp0 >= 0 && static_cast<uint32_t>(exp0) < n_experts) {
                const float w_s0 = (slot < 16u) ? s_w0[slot] : loopy_ld_act(&t_w0[slot]);
                const size_t gi0 = (static_cast<size_t>(exp0) * d + r) * nb + b;
                acc0 = fmaf(w_s0, dot_q6_k_f32_halfwarp(
                    ql + gi0 * 128u, qh + gi0 * 64u, sc + gi0 * 16u, __ldg(&d_arr[gi0]), rt0_f4 + xi, sub_lane), acc0);
            }
            const int32_t exp1 = (slot < 16u) ? s_exp1[slot] : loopy_ld_act(&t_exp1[slot]);
            if (exp1 >= 0 && static_cast<uint32_t>(exp1) < n_experts) {
                const float w_s1 = (slot < 16u) ? s_w1[slot] : loopy_ld_act(&t_w1[slot]);
                const size_t gi1 = (static_cast<size_t>(exp1) * d + r) * nb + b;
                acc1 = fmaf(w_s1, dot_q6_k_f32_halfwarp(
                    ql + gi1 * 128u, qh + gi1 * 64u, sc + gi1 * 16u, __ldg(&d_arr[gi1]), rt1_f4 + xi, sub_lane), acc1);
            }
        }
    } else if (down_qtype == LOOPY_QTYPE_Q8_0) {
        const uint32_t nb = moe_ff / 32u;
        const uint32_t total_b = top_k * nb;
        const uint32_t blk_lane = tid >> 2;
        const uint32_t sub = tid & 3u;
        const uint32_t step = STRIDE_TID >> 2;
        const uint2* w_u2 = reinterpret_cast<const uint2*>(down_p0);
        const __half* scales = reinterpret_cast<const __half*>(down_p1);
        const float4* rt0_f4 = reinterpret_cast<const float4*>(rt_sm0);
        const float4* rt1_f4 = reinterpret_cast<const float4*>(rt_sm1);
        for (uint32_t flat = blk_lane; flat < total_b; flat += step) {
            const uint32_t slot = flat / nb;
            const uint32_t b = flat - slot * nb;
            const size_t xi = (static_cast<size_t>(slot) * nb + b) * 4u + sub;
            const int32_t exp0 = (slot < 16u) ? s_exp0[slot] : loopy_ld_act(&t_exp0[slot]);
            if (exp0 >= 0 && static_cast<uint32_t>(exp0) < n_experts) {
                const float w_s0 = (slot < 16u) ? s_w0[slot] : loopy_ld_act(&t_w0[slot]);
                const size_t gi0 = (static_cast<size_t>(exp0) * d + r) * nb + b;
                acc0 = fmaf(w_s0, __half2float(__ldg(&scales[gi0])) * qwen4_px_dot8(
                    __ldg(&w_u2[gi0 * 4u + sub]), rt0_f4[xi * 2u], rt0_f4[xi * 2u + 1u]), acc0);
            }
            const int32_t exp1 = (slot < 16u) ? s_exp1[slot] : loopy_ld_act(&t_exp1[slot]);
            if (exp1 >= 0 && static_cast<uint32_t>(exp1) < n_experts) {
                const float w_s1 = (slot < 16u) ? s_w1[slot] : loopy_ld_act(&t_w1[slot]);
                const size_t gi1 = (static_cast<size_t>(exp1) * d + r) * nb + b;
                acc1 = fmaf(w_s1, __half2float(__ldg(&scales[gi1])) * qwen4_px_dot8(
                    __ldg(&w_u2[gi1 * 4u + sub]), rt1_f4[xi * 2u], rt1_f4[xi * 2u + 1u]), acc1);
            }
        }
    } else if (down_qtype == LOOPY_QTYPE_Q4_0) {
        const uint32_t nb = moe_ff / 32u;
        const uint32_t total_b = top_k * nb;
        const uint4* qs = reinterpret_cast<const uint4*>(down_p0);
        const __half* scales = reinterpret_cast<const __half*>(down_p1);
        for (uint32_t flat = tid; flat < total_b; flat += STRIDE_TID) {
            const uint32_t slot = flat / nb;
            const uint32_t b = flat - slot * nb;
            const size_t xi = (static_cast<size_t>(slot) * nb + b) * 32u;
            const int32_t exp0 = (slot < 16u) ? s_exp0[slot] : loopy_ld_act(&t_exp0[slot]);
            if (exp0 >= 0 && static_cast<uint32_t>(exp0) < n_experts) {
                const float w_s0 = (slot < 16u) ? s_w0[slot] : loopy_ld_act(&t_w0[slot]);
                const size_t gi0 = (static_cast<size_t>(exp0) * d + r) * nb + b;
                acc0 = fmaf(w_s0, dot_cuda_q4_block_smem_f32(__ldg(&qs[gi0]), __ldg(&scales[gi0]), rt_sm0 + xi), acc0);
            }
            const int32_t exp1 = (slot < 16u) ? s_exp1[slot] : loopy_ld_act(&t_exp1[slot]);
            if (exp1 >= 0 && static_cast<uint32_t>(exp1) < n_experts) {
                const float w_s1 = (slot < 16u) ? s_w1[slot] : loopy_ld_act(&t_w1[slot]);
                const size_t gi1 = (static_cast<size_t>(exp1) * d + r) * nb + b;
                acc1 = fmaf(w_s1, dot_cuda_q4_block_smem_f32(__ldg(&qs[gi1]), __ldg(&scales[gi1]), rt_sm1 + xi), acc1);
            }
        }
    }
}

// Dual-SMEM barrier-free T=2 PX MoE Down+Reduce (512 CTAs x 256 thr, 36 KiB SMEM holds both tokens).
__global__ void __launch_bounds__(256) qwen4_moe_t2_down_dual_px_kernel(
    const int32_t* __restrict__ topk_experts,
    const float* __restrict__ topk_weights,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* __restrict__ slot_inter,
    int down_qtype, const void* down_p0, const void* down_p1, const void* down_p2, const void* down_p3,
    float* __restrict__ moe_out,
    const void* sh_d_p0, const void* sh_d_p1,
    const float* __restrict__ sh_gate
) {
    LOOPY_PDL_ENTRY();
    extern __shared__ float qwen4_smem_f32[];
    __shared__ int32_t s_exp0[16];
    __shared__ int32_t s_exp1[16];
    __shared__ float s_w0[16];
    __shared__ float s_w1[16];
    __shared__ float s_sh[2];
    __shared__ float s_part0[8];
    __shared__ float s_part1[8];

    const uint32_t slots = top_k + 1u;
    const size_t tok_inter_stride = static_cast<size_t>(slots) * moe_ff;
    const int32_t* t_exp0 = topk_experts;
    const int32_t* t_exp1 = topk_experts + top_k;
    const float* t_w0 = topk_weights;
    const float* t_w1 = topk_weights + top_k;
    if (threadIdx.x < top_k && threadIdx.x < 16u) {
        s_exp0[threadIdx.x] = loopy_ld_act(&t_exp0[threadIdx.x]);
        s_w0[threadIdx.x] = loopy_ld_act(&t_w0[threadIdx.x]);
        s_exp1[threadIdx.x] = loopy_ld_act(&t_exp1[threadIdx.x]);
        s_w1[threadIdx.x] = loopy_ld_act(&t_w1[threadIdx.x]);
    }
    if (threadIdx.x < 2u) {
        s_sh[threadIdx.x] = loopy_ld_act(&sh_gate[threadIdx.x]);
    }

    float4* sh_xf0 = reinterpret_cast<float4*>(qwen4_smem_f32);
    float4* sh_xf1 = sh_xf0 + (moe_ff >> 2);
    float* rt_sm0 = qwen4_smem_f32 + 2u * moe_ff;
    float* rt_sm1 = rt_sm0 + top_k * moe_ff;
    const uint32_t m4 = moe_ff >> 2;
    const uint32_t m8 = moe_ff >> 3;
    const float4* g_sh0 = reinterpret_cast<const float4*>(slot_inter + static_cast<size_t>(top_k) * moe_ff);
    const float4* g_sh1 = reinterpret_cast<const float4*>(slot_inter + tok_inter_stride + static_cast<size_t>(top_k) * moe_ff);
    for (uint32_t j = threadIdx.x; j < m4; j += 256u) {
        const uint32_t dst_j = (j & 1u) * m8 + (j >> 1);
        sh_xf0[dst_j] = loopy_ld_act(&g_sh0[j]);
        sh_xf1[dst_j] = loopy_ld_act(&g_sh1[j]);
    }
    qwen4_load_f32_smem_cta(slot_inter, top_k * moe_ff, rt_sm0);
    qwen4_load_f32_smem_cta(slot_inter + tok_inter_stride, top_k * moe_ff, rt_sm1);
    __syncthreads();

    const uint32_t row_base = blockIdx.x * 4u;
    const uint32_t row_in_cta = threadIdx.x >> 6;
    const uint32_t row_tid = threadIdx.x & 63u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t r = row_base + row_in_cta;

    float acc0 = 0.0f, acc1 = 0.0f;
    if (r < d) {
        qwen4_moe_down_routed_t2_px_acc<64u>(
            r, row_tid, top_k, n_experts, d, moe_ff,
            s_exp0, s_w0, t_exp0, t_w0, rt_sm0,
            s_exp1, s_w1, t_exp1, t_w1, rt_sm1,
            down_qtype, down_p0, down_p1, down_p2, down_p3, acc0, acc1);

        const float w_sh0 = s_sh[0];
        const float w_sh1 = s_sh[1];
        const uint32_t nb = moe_ff / 32u;
        const uint32_t blk_lane = row_tid >> 2;
        const uint32_t sub = row_tid & 3u;
        const uint2* w_u2 = reinterpret_cast<const uint2*>(sh_d_p0);
        const __half* scales = reinterpret_cast<const __half*>(sh_d_p1);
        for (uint32_t b = blk_lane; b < nb; b += 16u) {
            const size_t gi = static_cast<size_t>(r) * nb + b;
            const uint32_t idx8 = b * 4u + sub;
            float w[8];
            qwen4_px_w8(__ldg(&w_u2[gi * 4u + sub]), w);
            const float dsc = __half2float(__ldg(&scales[gi]));
            const float v0 = dsc * qwen4_px_dot8_w(w, sh_xf0[idx8], sh_xf0[m8 + idx8]);
            const float v1 = dsc * qwen4_px_dot8_w(w, sh_xf1[idx8], sh_xf1[m8 + idx8]);
            acc0 = fmaf(w_sh0, v0, acc0);
            acc1 = fmaf(w_sh1, v1, acc1);
        }
    }

    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0u) {
        s_part0[warp] = acc0;
        s_part1[warp] = acc1;
    }
    __syncthreads();

    if (threadIdx.x < 4u) {
        const uint32_t out_r = row_base + threadIdx.x;
        if (out_r < d) {
            moe_out[out_r] = s_part0[threadIdx.x * 2u] + s_part0[threadIdx.x * 2u + 1u];
            moe_out[d + out_r] = s_part1[threadIdx.x * 2u] + s_part1[threadIdx.x * 2u + 1u];
        }
    }
}

// 1-warp-per-row (32 thr/row) PX MoE Down+Reduce kernel for NT=1/2/3 with zero inter-warp
// SMEM reduction and dual-SMEM barrier-free interleaving for NT=2.
template <uint32_t NT, uint32_t ROWS_CTA>
__global__ void __launch_bounds__(ROWS_CTA * 32u) qwen4_moe_tn_down_w32_px_kernel(
    const int32_t* __restrict__ topk_experts,
    const float* __restrict__ topk_weights,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* __restrict__ slot_inter,
    int down_qtype, const void* down_p0, const void* down_p1, const void* down_p2, const void* down_p3,
    float* __restrict__ moe_out,
    const void* sh_d_p0, const void* sh_d_p1,
    const float* __restrict__ sh_gate
) {
    LOOPY_PDL_ENTRY();
    extern __shared__ float qwen4_smem_f32[];
    __shared__ int32_t s_exp[NT][16];
    __shared__ float s_w[NT][16];
    __shared__ float s_sh[NT];

    const uint32_t slots = top_k + 1u;
    const size_t tok_inter_stride = static_cast<size_t>(slots) * moe_ff;
    if (threadIdx.x < top_k && threadIdx.x < 16u) {
#pragma unroll
        for (uint32_t t = 0u; t < NT; ++t) {
            s_exp[t][threadIdx.x] = loopy_ld_act(&topk_experts[static_cast<size_t>(t) * top_k + threadIdx.x]);
            s_w[t][threadIdx.x] = loopy_ld_act(&topk_weights[static_cast<size_t>(t) * top_k + threadIdx.x]);
        }
    }
    if (threadIdx.x < NT) {
        s_sh[threadIdx.x] = loopy_ld_act(&sh_gate[threadIdx.x]);
    }

    const uint32_t m4 = moe_ff >> 2;
    const uint32_t m8 = moe_ff >> 3;
    float4* sh_xf0 = reinterpret_cast<float4*>(qwen4_smem_f32);
    for (uint32_t j = threadIdx.x; j < m4; j += ROWS_CTA * 32u) {
        const uint32_t dst_j = (j & 1u) * m8 + (j >> 1);
#pragma unroll
        for (uint32_t t = 0u; t < NT; ++t) {
            const float4* g_sh = reinterpret_cast<const float4*>(
                slot_inter + static_cast<size_t>(t) * tok_inter_stride + static_cast<size_t>(top_k) * moe_ff);
            sh_xf0[t * m4 + dst_j] = loopy_ld_act(&g_sh[j]);
        }
    }
    float* rt_sm = qwen4_smem_f32 + NT * moe_ff;
    if constexpr (NT == 2u) {
        qwen4_load_f32_smem_cta(slot_inter, top_k * moe_ff, rt_sm);
        qwen4_load_f32_smem_cta(slot_inter + tok_inter_stride, top_k * moe_ff, rt_sm + top_k * moe_ff);
    } else {
        qwen4_load_f32_smem_cta(slot_inter, top_k * moe_ff, rt_sm);
    }
    __syncthreads();

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * ROWS_CTA + warp;
    float acc[NT];
#pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) acc[t] = 0.0f;

    if constexpr (NT == 2u) {
        if (r < d) {
            qwen4_moe_down_routed_t2_px_acc<32u>(
                r, lane, top_k, n_experts, d, moe_ff,
                s_exp[0], s_w[0], topk_experts, topk_weights, rt_sm,
                s_exp[1], s_w[1], topk_experts + top_k, topk_weights + top_k, rt_sm + top_k * moe_ff,
                down_qtype, down_p0, down_p1, down_p2, down_p3, acc[0], acc[1]);
        }
    } else {
        for (uint32_t t = 0u; t < NT; ++t) {
            if (t > 0u) {
                __syncthreads();
                qwen4_load_f32_smem_cta(
                    slot_inter + static_cast<size_t>(t) * tok_inter_stride, top_k * moe_ff, rt_sm);
                __syncthreads();
            }
            if (r < d) {
                acc[t] = qwen4_moe_down_routed_px_acc_stride<32u>(
                    r, lane, top_k, n_experts, d, moe_ff,
                    s_exp[t], s_w[t], topk_experts + static_cast<size_t>(t) * top_k,
                    topk_weights + static_cast<size_t>(t) * top_k, rt_sm,
                    down_qtype, down_p0, down_p1, down_p2, down_p3);
            }
        }
    }

    if (r < d) {
        const uint32_t nb = moe_ff / 32u;
        const uint32_t blk_lane = lane >> 2;
        const uint32_t sub = lane & 3u;
        const uint2* w_u2 = reinterpret_cast<const uint2*>(sh_d_p0);
        const __half* scales = reinterpret_cast<const __half*>(sh_d_p1);
        for (uint32_t b = blk_lane; b < nb; b += 8u) {
            const size_t gi = static_cast<size_t>(r) * nb + b;
            const uint32_t idx8 = b * 4u + sub;
            float w[8];
            qwen4_px_w8(__ldg(&w_u2[gi * 4u + sub]), w);
            const float dsc = __half2float(__ldg(&scales[gi]));
#pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) {
                const float4* xf = sh_xf0 + t * m4;
                const float v = dsc * qwen4_px_dot8_w(w, xf[idx8], xf[m8 + idx8]);
                acc[t] = fmaf(s_sh[t], v, acc[t]);
            }
        }
#pragma unroll
        for (uint32_t t = 0u; t < NT; ++t) {
            const float sum = warp_reduce_sum(acc[t]);
            if (lane == 0u) moe_out[static_cast<size_t>(t) * d + r] = sum;
        }
    }
}

// 1..3-token (Off, K=1, K=2) deduplicated PX MoE Down+Reduce (Q6_K routed + Q8_0 shexp, moe_ff=512).
// Tiles 256-col Q6_K superblocks b=0 and b=1 in 24 KiB dynamic SMEM (3-4 CTAs/SM for NT=3) and
// sums weighted experts in exact canonical slot order 0..top_k-1 for bit-exact T=1/2/3 parity.
template <uint32_t NT, uint32_t ROWS>
__global__ void __launch_bounds__(ROWS * 16u) qwen4_moe_tn_down_dedup_px_kernel(
    const int32_t* __restrict__ topk_experts,
    const float* __restrict__ topk_weights,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* __restrict__ slot_inter,
    const void* down_p0, const void* down_p1, const void* down_p2, const void* down_p3,
    float* __restrict__ moe_out,
    const void* sh_d_p0, const void* sh_d_p1,
    const float* __restrict__ sh_gate
) {
    LOOPY_PDL_ENTRY();
    extern __shared__ float qwen4_smem_f32[];
    __shared__ int32_t s_exp[NT][8];
    __shared__ float s_w[NT][8];
    __shared__ float s_sh[NT];
    __shared__ int32_t s_u_exp[NT * 8u];
    __shared__ int8_t s_u_slot[NT * 8u][NT];
    __shared__ uint32_t s_n_uniq;
    __shared__ float s_slot_dot[ROWS][NT][8];
    __shared__ float s_sh_dot[ROWS][NT];

    const uint32_t slots = top_k + 1u;
    const uint32_t total_pairs = NT * top_k;
    for (uint32_t idx = threadIdx.x; idx < total_pairs; idx += blockDim.x) {
        const uint32_t t = idx / top_k;
        const uint32_t s = idx - t * top_k;
        s_exp[t][s] = loopy_ld_act(&topk_experts[idx]);
        s_w[t][s] = loopy_ld_act(&topk_weights[idx]);
    }
    if (threadIdx.x < NT) {
        s_sh[threadIdx.x] = loopy_ld_act(&sh_gate[threadIdx.x]);
    }
    for (uint32_t idx = threadIdx.x; idx < ROWS * total_pairs; idx += blockDim.x) {
        const uint32_t hw = idx / total_pairs;
        const uint32_t rem = idx - hw * total_pairs;
        const uint32_t t = rem / top_k;
        const uint32_t s = rem - t * top_k;
        s_slot_dot[hw][t][s] = 0.0f;
    }

    // Stage b = 0 (256 floats = 64 float4s per routed pair) in dynamic SMEM.
    float4* sm4 = reinterpret_cast<float4*>(qwen4_smem_f32);
    const uint32_t slot_f4 = moe_ff >> 2;
    const uint32_t blk_f4 = 64u;
    const uint32_t total_b_f4 = total_pairs * blk_f4;
    for (uint32_t idx = threadIdx.x; idx < total_b_f4; idx += blockDim.x) {
        const uint32_t pair = idx >> 6;
        const uint32_t j = idx & 63u;
        const uint32_t t = pair / top_k;
        const uint32_t s = pair - t * top_k;
        const float4* src = reinterpret_cast<const float4*>(
            slot_inter + (static_cast<size_t>(t) * slots + s) * moe_ff);
        sm4[idx] = loopy_ld_act(&src[j]);
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
        uint32_t nu = 0u;
        for (uint32_t t = 0u; t < NT; ++t) {
            for (uint32_t s = 0u; s < top_k; ++s) {
                const int32_t e = s_exp[t][s];
                if (e < 0 || static_cast<uint32_t>(e) >= n_experts) continue;
                uint32_t found = nu;
                for (uint32_t u = 0u; u < nu; ++u) {
                    if (s_u_exp[u] == e && s_u_slot[u][t] < 0) {
                        found = u;
                        break;
                    }
                }
                if (found == nu) {
                    s_u_exp[nu] = e;
#pragma unroll
                    for (uint32_t tt = 0u; tt < NT; ++tt) s_u_slot[nu][tt] = -1;
                    ++nu;
                }
                s_u_slot[found][t] = static_cast<int8_t>(s);
            }
        }
        s_n_uniq = nu;
    }
    __syncthreads();

    const uint32_t hw = threadIdx.x >> 4;
    const uint32_t sub_lane = threadIdx.x & 15u;
    const uint32_t half_idx = sub_lane >> 3;
    const uint32_t k_sub = sub_lane & 7u;
    const uint32_t r = blockIdx.x * ROWS + hw;
    const uint32_t nu = s_n_uniq;

    const uint8_t* ql = reinterpret_cast<const uint8_t*>(down_p0);
    const uint8_t* qh = reinterpret_cast<const uint8_t*>(down_p1);
    const int8_t* sc = reinterpret_cast<const int8_t*>(down_p2);
    const __half* d_arr = reinterpret_cast<const __half*>(down_p3);
    const uint32_t nb_q6 = moe_ff / 256u;

    if (r < d) {
        for (uint32_t u = 0u; u < nu; ++u) {
            const size_t gi = (static_cast<size_t>(s_u_exp[u]) * d + r) * nb_q6;
            int32_t q1, q2, q3, q4, s0, s2, s4, s6;
            unpack_q6_k_halfwarp(ql + gi * 128u, qh + gi * 64u, sc + gi * 16u, sub_lane, q1, q2, q3, q4, s0, s2, s4, s6);
            const float d_blk = __half2float(__ldg(&d_arr[gi]));
#pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) {
                const int8_t sl = s_u_slot[u][t];
                if (sl >= 0) {
                    const uint32_t pair = t * top_k + static_cast<uint32_t>(sl);
                    const float4* xb4 = sm4 + pair * blk_f4 + half_idx * 32u;
                    float sdot = d_blk * dot_q6_k_unpacked_f32(q1, q2, q3, q4, s0, s2, s4, s6, xb4, k_sub);
                    sdot += __shfl_xor_sync(0xFFFFFFFFu, sdot, 8);
                    sdot += __shfl_xor_sync(0xFFFFFFFFu, sdot, 4);
                    sdot += __shfl_xor_sync(0xFFFFFFFFu, sdot, 2);
                    sdot += __shfl_xor_sync(0xFFFFFFFFu, sdot, 1);
                    if (sub_lane == 0u) {
                        s_slot_dot[hw][t][sl] = sdot;
                    }
                }
            }
        }
    }
    __syncthreads();

    // Stage b = 1 (cols 256..511) into the same SMEM.
    for (uint32_t idx = threadIdx.x; idx < total_b_f4; idx += blockDim.x) {
        const uint32_t pair = idx >> 6;
        const uint32_t j = idx & 63u;
        const uint32_t t = pair / top_k;
        const uint32_t s = pair - t * top_k;
        const float4* src = reinterpret_cast<const float4*>(
            slot_inter + (static_cast<size_t>(t) * slots + s) * moe_ff);
        sm4[idx] = loopy_ld_act(&src[64u + j]);
    }
    __syncthreads();

    if (r < d) {
        for (uint32_t u = 0u; u < nu; ++u) {
            const size_t gi = (static_cast<size_t>(s_u_exp[u]) * d + r) * nb_q6 + 1u;
            int32_t q1, q2, q3, q4, s0, s2, s4, s6;
            unpack_q6_k_halfwarp(ql + gi * 128u, qh + gi * 64u, sc + gi * 16u, sub_lane, q1, q2, q3, q4, s0, s2, s4, s6);
            const float d_blk = __half2float(__ldg(&d_arr[gi]));
#pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) {
                const int8_t sl = s_u_slot[u][t];
                if (sl >= 0) {
                    const uint32_t pair = t * top_k + static_cast<uint32_t>(sl);
                    const float4* xb4 = sm4 + pair * blk_f4 + half_idx * 32u;
                    float sdot = d_blk * dot_q6_k_unpacked_f32(q1, q2, q3, q4, s0, s2, s4, s6, xb4, k_sub);
                    sdot += __shfl_xor_sync(0xFFFFFFFFu, sdot, 8);
                    sdot += __shfl_xor_sync(0xFFFFFFFFu, sdot, 4);
                    sdot += __shfl_xor_sync(0xFFFFFFFFu, sdot, 2);
                    sdot += __shfl_xor_sync(0xFFFFFFFFu, sdot, 1);
                    if (sub_lane == 0u) {
                        s_slot_dot[hw][t][sl] += sdot;
                    }
                }
            }
        }
    }
    __syncthreads();

    // Reuse SMEM for Q8_0 shared expert (loaded once across NT tokens, moe_ff=512 -> 16 blocks -> 1 block/lane).
    const uint32_t total_sh_f4 = NT * slot_f4;
    for (uint32_t idx = threadIdx.x; idx < total_sh_f4; idx += blockDim.x) {
        const uint32_t t = idx / slot_f4;
        const uint32_t j = idx - t * slot_f4;
        const float4* src = reinterpret_cast<const float4*>(
            slot_inter + (static_cast<size_t>(t) * slots + top_k) * moe_ff);
        sm4[idx] = loopy_ld_act(&src[j]);
    }
    __syncthreads();

    if (r < d) {
        const uint32_t nb_sh = moe_ff / 32u;
        const uint2* sh_w2 = reinterpret_cast<const uint2*>(sh_d_p0);
        const __half* sh_sc = reinterpret_cast<const __half*>(sh_d_p1);
        const size_t gi = static_cast<size_t>(r) * nb_sh + sub_lane;
        const float ds = __half2float(__ldg(&sh_sc[gi]));
        uint2 wq[4];
#pragma unroll
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            wq[sub] = __ldg(&sh_w2[gi * 4u + sub]);
        }
#pragma unroll
        for (uint32_t t = 0u; t < NT; ++t) {
            const float4* xb4 = sm4 + static_cast<size_t>(t) * slot_f4 + sub_lane * 8u;
            float sdot = 0.0f;
#pragma unroll
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                sdot = fmaf(ds, qwen4_px_dot8(wq[sub], xb4[sub * 2u], xb4[sub * 2u + 1u]), sdot);
            }
            sdot += __shfl_xor_sync(0xFFFFFFFFu, sdot, 8);
            sdot += __shfl_xor_sync(0xFFFFFFFFu, sdot, 4);
            sdot += __shfl_xor_sync(0xFFFFFFFFu, sdot, 2);
            sdot += __shfl_xor_sync(0xFFFFFFFFu, sdot, 1);
            if (sub_lane == 0u) {
                s_sh_dot[hw][t] = sdot;
            }
        }
    }
    __syncthreads();

    for (uint32_t idx = threadIdx.x; idx < ROWS * NT; idx += blockDim.x) {
        const uint32_t rh = idx / NT;
        const uint32_t t = idx - rh * NT;
        const uint32_t out_r = blockIdx.x * ROWS + rh;
        if (out_r < d) {
            float total = 0.0f;
            for (uint32_t s = 0u; s < top_k; ++s) {
                total = fmaf(s_w[t][s], s_slot_dot[rh][t][s], total);
            }
            total = fmaf(s_sh[t], s_sh_dot[rh][t], total);
            moe_out[static_cast<size_t>(t) * d + out_r] = total;
        }
    }
}


// GPU-side plan builder for up to 256 experts x 16384 pairs (100% CUDA-Graph-safe).
__global__ void qwen4_moe_build_plan_kernel(
    const int32_t* __restrict__ topk_experts,
    const float* __restrict__ topk_weights,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t n_experts,
    Qwen4MoePlan* __restrict__ plan
) {
    __shared__ int32_t s_counts[QWEN4_MOE_MAX_EXPERTS];
    __shared__ int32_t s_cursor[QWEN4_MOE_MAX_EXPERTS];

    const uint32_t tid = threadIdx.x;
    const uint32_t total_slots = n_tok * top_k;
    if (tid < QWEN4_MOE_MAX_EXPERTS) {
        s_counts[tid] = 0;
        s_cursor[tid] = 0;
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < total_slots; idx += blockDim.x) {
        const int32_t e = topk_experts[idx];
        if (e >= 0 && static_cast<uint32_t>(e) < n_experts && e < QWEN4_MOE_MAX_EXPERTS) {
            atomicAdd(&s_counts[e], 1);
        }
    }
    __syncthreads();

    if (tid == 0u) {
        int32_t n_act = 0;
        int32_t off = 0;
        const uint32_t lim = (n_experts < QWEN4_MOE_MAX_EXPERTS) ? n_experts : QWEN4_MOE_MAX_EXPERTS;
        for (uint32_t e = 0; e < lim; ++e) {
            const int32_t cnt = s_counts[e];
            if (cnt > 0) {
                plan->active_expert_ids[n_act] = static_cast<int32_t>(e);
                plan->expert_offsets[n_act] = off;
                s_cursor[e] = off;
                off += cnt;
                n_act += 1;
            }
        }
        plan->expert_offsets[n_act] = off;
        plan->n_active_experts = n_act;
        plan->total_pairs = off;
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < total_slots; idx += blockDim.x) {
        const int32_t e = topk_experts[idx];
        if (e >= 0 && static_cast<uint32_t>(e) < n_experts && e < QWEN4_MOE_MAX_EXPERTS) {
            const int32_t pos = atomicAdd(&s_cursor[e], 1);
            if (pos < QWEN4_MOE_MAX_PAIRS) {
                plan->pair_token_idx[pos] = static_cast<int32_t>(idx / top_k);
                plan->pair_slot_idx[pos] = static_cast<int32_t>(idx);
                plan->pair_weights[pos] = topk_weights[idx];
            }
        }
    }
}

// Grouped multi-token MoE Gate + Up + SwiGLU (8-pair K-tiled, 4-8 KiB __half2 SMEM, zero-I2F, CUDA-Graph-safe).
__global__ void qwen4_moe_ntok_gate_up_swiglu_kernel(
    const Qwen4MoePlan* __restrict__ plan,
    uint32_t d,
    uint32_t moe_ff,
    const float* __restrict__ x,
    int gate_qtype, const void* gate_p0, const void* gate_p1, const void* gate_p2, const void* gate_p3,
    int up_qtype,   const void* up_p0,   const void* up_p1,   const void* up_p2,   const void* up_p3,
    float* __restrict__ slot_inter
) {
    extern __shared__ float qwen4_smem_f32[];
    const int32_t ae = static_cast<int32_t>(blockIdx.y);
    if (ae >= plan->n_active_experts) return;

    const int32_t exp_id = plan->active_expert_ids[ae];
    const int32_t p_start = plan->expert_offsets[ae];
    const int32_t p_end = plan->expert_offsets[ae + 1];
    if (p_start >= p_end) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t r = blockIdx.x * n_warps + warp;
    const size_t exp_row = static_cast<size_t>(exp_id) * moe_ff + r;
    const uint32_t d4 = d >> 2;
    const float4* x4_all = reinterpret_cast<const float4*>(x);
    uint2* sm2 = reinterpret_cast<uint2*>(qwen4_smem_f32);

    for (int32_t p = p_start; p < p_end; p += 8) {
        const uint32_t tc = static_cast<uint32_t>((p_end - p < 8) ? (p_end - p) : 8);
        int32_t toks[8];
        int32_t slots[8];
        for (uint32_t ti = 0u; ti < tc; ++ti) {
            toks[ti] = plan->pair_token_idx[p + static_cast<int32_t>(ti)];
            slots[ti] = plan->pair_slot_idx[p + static_cast<int32_t>(ti)];
        }

        float g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        for (uint32_t k_off = 0u; k_off < d; k_off += QWEN4_KTILE_FLOATS) {
            const uint32_t tile_cols = min(QWEN4_KTILE_FLOATS, d - k_off);
            const uint32_t tf4 = tile_cols >> 2;
            const uint32_t k_off4 = k_off >> 2;
            const uint32_t tot = tc * tf4;
            for (uint32_t idx = threadIdx.x; idx < tot; idx += blockDim.x) {
                const uint32_t ti = idx / tf4;
                const uint32_t col = idx - ti * tf4;
                const float4 v = loopy_ld_act(&x4_all[static_cast<size_t>(toks[ti]) * d4 + k_off4 + col]);
                Half2U32 a, b;
                a.h2 = __floats2half2_rn(v.x, v.y);
                b.h2 = __floats2half2_rn(v.z, v.w);
                sm2[idx] = make_uint2(a.u32, b.u32);
            }
            __syncthreads();

            if (r < moe_ff) {
                qwen4_moe_accum_row_ktile_warp_h2(
                    gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
                    exp_row, d, k_off, tile_cols, sm2, tc, lane, g
                );
                qwen4_moe_accum_row_ktile_warp_h2(
                    up_qtype, up_p0, up_p1, up_p2, up_p3,
                    exp_row, d, k_off, tile_cols, sm2, tc, lane, u
                );
            }
            __syncthreads();
        }

        if (r < moe_ff) {
            for (uint32_t ti = 0u; ti < tc; ++ti) {
                g[ti] = warp_reduce_sum(g[ti]);
                u[ti] = warp_reduce_sum(u[ti]);
            }
            if (lane == 0u) {
                for (uint32_t ti = 0u; ti < tc; ++ti) {
                    slot_inter[static_cast<size_t>(slots[ti]) * moe_ff + r] = qwen4_silu_f32(g[ti]) * u[ti];
                }
            }
        }
    }
}

// Grouped multi-token MoE Down projection -> slot_out [n_tok * top_k, d] (8 warps/CTA, 4-8 KiB __half2 SMEM, zero-I2F).
__global__ void qwen4_moe_ntok_down_kernel(
    const Qwen4MoePlan* __restrict__ plan,
    uint32_t d,
    uint32_t moe_ff,
    const float* __restrict__ slot_inter,
    int down_qtype, const void* down_p0, const void* down_p1, const void* down_p2, const void* down_p3,
    float* __restrict__ slot_out
) {
    extern __shared__ float qwen4_smem_f32[];
    const int32_t ae = static_cast<int32_t>(blockIdx.y);
    if (ae >= plan->n_active_experts) return;

    const int32_t exp_id = plan->active_expert_ids[ae];
    const int32_t p_start = plan->expert_offsets[ae];
    const int32_t p_end = plan->expert_offsets[ae + 1];
    if (p_start >= p_end) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t r = blockIdx.x * n_warps + warp;
    const size_t exp_row = static_cast<size_t>(exp_id) * d + r;
    const uint32_t ff4 = moe_ff >> 2;
    const float4* inter4_all = reinterpret_cast<const float4*>(slot_inter);
    uint2* sm2 = reinterpret_cast<uint2*>(qwen4_smem_f32);

    for (int32_t p = p_start; p < p_end; p += 8) {
        const uint32_t tc = static_cast<uint32_t>((p_end - p < 8) ? (p_end - p) : 8);
        int32_t slots[8];
        for (uint32_t ti = 0u; ti < tc; ++ti) {
            slots[ti] = plan->pair_slot_idx[p + static_cast<int32_t>(ti)];
        }

        float dn[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        for (uint32_t k_off = 0u; k_off < moe_ff; k_off += QWEN4_KTILE_FLOATS) {
            const uint32_t tile_cols = min(QWEN4_KTILE_FLOATS, moe_ff - k_off);
            const uint32_t tf4 = tile_cols >> 2;
            const uint32_t k_off4 = k_off >> 2;
            const uint32_t tot = tc * tf4;
            for (uint32_t idx = threadIdx.x; idx < tot; idx += blockDim.x) {
                const uint32_t ti = idx / tf4;
                const uint32_t col = idx - ti * tf4;
                const float4 v = loopy_ld_act(&inter4_all[static_cast<size_t>(slots[ti]) * ff4 + k_off4 + col]);
                Half2U32 a, b;
                a.h2 = __floats2half2_rn(v.x, v.y);
                b.h2 = __floats2half2_rn(v.z, v.w);
                sm2[idx] = make_uint2(a.u32, b.u32);
            }
            __syncthreads();

            if (r < d) {
                qwen4_moe_accum_row_ktile_warp_h2(
                    down_qtype, down_p0, down_p1, down_p2, down_p3,
                    exp_row, moe_ff, k_off, tile_cols, sm2, tc, lane, dn
                );
            }
            __syncthreads();
        }

        if (r < d) {
            for (uint32_t ti = 0u; ti < tc; ++ti) {
                dn[ti] = warp_reduce_sum(dn[ti]);
            }
            if (lane == 0u) {
                for (uint32_t ti = 0u; ti < tc; ++ti) {
                    slot_out[static_cast<size_t>(slots[ti]) * d + r] = dn[ti];
                }
            }
        }
    }
}

// Deterministic weighted reduction from slot_out [n_tok * top_k, d] -> moe_out [n_tok, d].
__global__ void qwen4_moe_scatter_reduce_kernel(
    const int32_t* __restrict__ topk_experts,
    const float* __restrict__ topk_weights,
    const float* __restrict__ slot_out,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    float* __restrict__ moe_out
) {
    const uint32_t t = blockIdx.y;
    if (t >= n_tok) return;

    if ((d & 3u) == 0u) {
        const uint32_t d4 = d >> 2;
        const uint32_t idx4 = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx4 >= d4) return;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t k = 0; k < top_k; ++k) {
            const size_t slot = static_cast<size_t>(t) * top_k + k;
            const int32_t e = topk_experts[slot];
            if (e < 0 || static_cast<uint32_t>(e) >= n_experts) continue;
            const float w = topk_weights[slot];
            const float4 v = loopy_ld_act(&reinterpret_cast<const float4*>(slot_out + slot * d)[idx4]);
            acc.x = fmaf(w, v.x, acc.x);
            acc.y = fmaf(w, v.y, acc.y);
            acc.z = fmaf(w, v.z, acc.z);
            acc.w = fmaf(w, v.w, acc.w);
        }
        reinterpret_cast<float4*>(moe_out + static_cast<size_t>(t) * d)[idx4] = acc;
        return;
    }

    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d) return;
    float acc = 0.0f;
    for (uint32_t k = 0; k < top_k; ++k) {
        const size_t slot = static_cast<size_t>(t) * top_k + k;
        const int32_t e = topk_experts[slot];
        if (e < 0 || static_cast<uint32_t>(e) >= n_experts) continue;
        acc = fmaf(topk_weights[slot], loopy_ld_act(&slot_out[slot * d + c]), acc);
    }
    moe_out[static_cast<size_t>(t) * d + c] = acc;
}

// --- L2-Resident Fused-Chunk cuBLAS MoE Helpers (Zero-I2F Dequant!) ---

__global__ void qwen4_moe_gather_x_to_f16_kernel(
    const Qwen4MoePlan* __restrict__ plan,
    const float* __restrict__ x,
    uint32_t d,
    __half* __restrict__ x_grp_f16
) {
    const int32_t p = static_cast<int32_t>(blockIdx.y);
    if (p >= plan->total_pairs) return;
    const int32_t tok = plan->pair_token_idx[p];
    const uint32_t d4 = d >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(tok) * d);
    uint2* dst2 = reinterpret_cast<uint2*>(x_grp_f16 + static_cast<size_t>(p) * d);
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < d4; i += gridDim.x * blockDim.x) {
        const float4 v = loopy_ld_act(&src4[i]);
        Half2U32 h0, h1;
        h0.h2 = __floats2half2_rn(v.x, v.y);
        h1.h2 = __floats2half2_rn(v.z, v.w);
        dst2[i] = make_uint2(h0.u32, h1.u32);
    }
}

__global__ void qwen4_moe_dequant_chunk_mat_to_f16_kernel(
    const Qwen4MoePlan* __restrict__ plan,
    uint32_t c_start,
    uint32_t c_len,
    int qtype,
    const void* p0,
    const void* p1,
    const void* p2,
    const void* p3,
    uint32_t rows,
    uint32_t cols,
    __half* __restrict__ dst_f16,
    size_t dst_expert_stride_elems,
    size_t dst_expert_offset_elems
) {
    const uint32_t c = blockIdx.y;
    if (c >= c_len) return;
    const size_t exp_id = static_cast<size_t>(plan->active_expert_ids[c_start + c]);
    __half* exp_dst = dst_f16 + static_cast<size_t>(c) * dst_expert_stride_elems + dst_expert_offset_elems;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (qtype == LOOPY_QTYPE_Q4_K) {
        (void)p2;
        const size_t blocks_per_mat = static_cast<size_t>(rows) * (cols / 256u);
        const size_t blk = tid >> 4;
        if (blk >= blocks_per_mat) return;
        const uint32_t sub_lane = static_cast<uint32_t>(tid & 15u);
        const uint32_t g = sub_lane >> 2;
        const uint32_t col_c = sub_lane & 3u;
        const size_t src_blk = exp_id * blocks_per_mat + blk;
        const uint4* qs = reinterpret_cast<const uint4*>(p0);
        const uint4 scdm = __ldg(reinterpret_cast<const uint4*>(p1) + src_blk);
        const uint2 qpair = __ldg(&reinterpret_cast<const uint2*>(qs + src_blk * 8u)[sub_lane]);
        Half2U32 dm_u;
        dm_u.u32 = scdm.w;
        float d1, min1, d2, min2;
        qwen4_unpack_q4_k_group_scales(
            scdm.x, scdm.y, scdm.z, g, dm_u.h2, d1, min1, d2, min2
        );
        const __half2 d1_h2 = __floats2half2_rn(d1, d1);
        const __half2 nm1_h2 = __floats2half2_rn(-min1, -min1);
        const __half2 d2_h2 = __floats2half2_rn(d2, d2);
        const __half2 nm2_h2 = __floats2half2_rn(-min2, -min2);

        const uint2 lo0 = qwen4_pack_u4x4_f16(qpair.x & 0x0F0F0F0Fu, d1_h2, nm1_h2);
        const uint2 lo1 = qwen4_pack_u4x4_f16(qpair.y & 0x0F0F0F0Fu, d1_h2, nm1_h2);
        const uint2 hi0 = qwen4_pack_u4x4_f16((qpair.x >> 4) & 0x0F0F0F0Fu, d2_h2, nm2_h2);
        const uint2 hi1 = qwen4_pack_u4x4_f16((qpair.y >> 4) & 0x0F0F0F0Fu, d2_h2, nm2_h2);

        uint4* dst_u4 = reinterpret_cast<uint4*>(exp_dst);
        const size_t base = blk * 32u + static_cast<size_t>(g) * 8u + col_c;
        dst_u4[base]      = make_uint4(lo0.x, lo0.y, lo1.x, lo1.y);
        dst_u4[base + 4u] = make_uint4(hi0.x, hi0.y, hi1.x, hi1.y);
    } else if (qtype == LOOPY_QTYPE_Q6_K) {
        const size_t blocks_per_mat = static_cast<size_t>(rows) * (cols / 256u);
        const size_t blk = tid >> 4;
        if (blk >= blocks_per_mat) return;
        const uint32_t sub_lane = static_cast<uint32_t>(tid & 15u);
        const uint32_t half_idx = sub_lane >> 3;
        const uint32_t k = sub_lane & 7u;
        const size_t src_blk = exp_id * blocks_per_mat + blk;
        const uint8_t* ql = reinterpret_cast<const uint8_t*>(p0);
        const uint8_t* qh = reinterpret_cast<const uint8_t*>(p1);
        const int8_t* sc = reinterpret_cast<const int8_t*>(p2);
        const __half* d_arr = reinterpret_cast<const __half*>(p3);

        __half2 w[8];
        float s0, s2, s4, s6;
        unpack_q6_k_halfwarp_h2(
            ql + src_blk * 128u, qh + src_blk * 64u, sc + src_blk * 16u,
            sub_lane, w, s0, s2, s4, s6
        );
        const float d = __half2float(__ldg(&d_arr[src_blk]));
        const __half2 ds0 = __floats2half2_rn(d * s0, d * s0);
        const __half2 ds2 = __floats2half2_rn(d * s2, d * s2);
        const __half2 ds4 = __floats2half2_rn(d * s4, d * s4);
        const __half2 ds6 = __floats2half2_rn(d * s6, d * s6);
        uint2* dst_u2 = reinterpret_cast<uint2*>(exp_dst);
        const size_t base = blk * 64u + static_cast<size_t>(half_idx) * 32u + k;
        Half2U32 a, b;
        a.h2 = __hmul2(w[0], ds0); b.h2 = __hmul2(w[1], ds0); dst_u2[base]       = make_uint2(a.u32, b.u32);
        a.h2 = __hmul2(w[2], ds2); b.h2 = __hmul2(w[3], ds2); dst_u2[base + 8u]  = make_uint2(a.u32, b.u32);
        a.h2 = __hmul2(w[4], ds4); b.h2 = __hmul2(w[5], ds4); dst_u2[base + 16u] = make_uint2(a.u32, b.u32);
        a.h2 = __hmul2(w[6], ds6); b.h2 = __hmul2(w[7], ds6); dst_u2[base + 24u] = make_uint2(a.u32, b.u32);
    } else if (qtype == LOOPY_QTYPE_Q8_0) {
        const size_t u4_per_mat = static_cast<size_t>(rows) * (cols / 16u);
        if (tid >= u4_per_mat) return;
        const size_t src_u4 = exp_id * u4_per_mat + tid;
        const size_t src_blk = src_u4 >> 1;
        const uint4* qs = reinterpret_cast<const uint4*>(p0);
        const __half* scales = reinterpret_cast<const __half*>(p1);
        const __half2 d2 = __half2half2(__ldg(&scales[src_blk]));
        const uint4 q = __ldg(&qs[src_u4]);
        const uint2 a = qwen4_s8x4_to_h2u2_scaled(q.x, d2);
        const uint2 b = qwen4_s8x4_to_h2u2_scaled(q.y, d2);
        const uint2 cv = qwen4_s8x4_to_h2u2_scaled(q.z, d2);
        const uint2 e = qwen4_s8x4_to_h2u2_scaled(q.w, d2);
        uint4* dst_u4 = reinterpret_cast<uint4*>(exp_dst);
        dst_u4[tid * 2u]      = make_uint4(a.x, a.y, b.x, b.y);
        dst_u4[tid * 2u + 1u] = make_uint4(cv.x, cv.y, e.x, e.y);
    } else if (qtype == LOOPY_QTYPE_Q4_0) {
        const size_t words_per_mat = static_cast<size_t>(rows) * (cols / 8u);
        if (tid >= words_per_mat) return;
        const size_t src_word = exp_id * words_per_mat + tid;
        const size_t src_blk = src_word >> 2;
        const uint32_t* qs_u32 = reinterpret_cast<const uint32_t*>(p0);
        const __half* scales = reinterpret_cast<const __half*>(p1);
        const uint32_t word = __ldg(&qs_u32[src_word]);
        const __half2 d2 = __half2half2(__ldg(&scales[src_blk]));
        Half2U32 h0, h1, h2, h3;
        h0.h2 = __hmul2(lop3_unpack_q4_pair_bias(word), d2);
        h1.h2 = __hmul2(lop3_unpack_q4_pair_bias(word >> 4), d2);
        h2.h2 = __hmul2(lop3_unpack_q4_pair_bias(word >> 8), d2);
        h3.h2 = __hmul2(lop3_unpack_q4_pair_bias(word >> 12), d2);
        reinterpret_cast<uint4*>(exp_dst)[tid] = make_uint4(h0.u32, h1.u32, h2.u32, h3.u32);
    }
}

__global__ void qwen4_moe_swiglu_f32_to_f16_kernel(
    const float* __restrict__ gu_f32,
    uint32_t n_pairs,
    uint32_t moe_ff,
    __half* __restrict__ inter_f16
) {
    const size_t total = static_cast<size_t>(n_pairs) * moe_ff;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t p = idx / moe_ff;
    const size_t col = idx - p * moe_ff;
    const float* row = gu_f32 + p * (static_cast<size_t>(moe_ff) * 2u);
    const float g = loopy_ld_act(&row[col]);
    const float u = loopy_ld_act(&row[moe_ff + col]);
    inter_f16[idx] = __float2half_rn(qwen4_silu_f32(g) * u);
}

__global__ void qwen4_moe_scatter_chunk_to_slot_out_kernel(
    const Qwen4MoePlan* __restrict__ plan,
    uint32_t p_base,
    uint32_t n_chunk_pairs,
    uint32_t d,
    const float* __restrict__ chunk_down_f32,
    float* __restrict__ slot_out
) {
    const uint32_t lp = blockIdx.y;
    if (lp >= n_chunk_pairs) return;
    const int32_t sl = plan->pair_slot_idx[p_base + lp];
    const uint32_t d4 = d >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(chunk_down_f32 + static_cast<size_t>(lp) * d);
    float4* dst4 = reinterpret_cast<float4*>(slot_out + static_cast<size_t>(sl) * d);
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < d4; i += gridDim.x * blockDim.x) {
        dst4[i] = loopy_ld_act(&src4[i]);
    }
}

// ---------------------------------------------------------------------------
// 6. Fused Shared Expert SwiGLU + Scalar Sigmoid Gate + Accumulate (Zero-I2F, 8-Token Tiled)
// ---------------------------------------------------------------------------

__global__ void qwen4_shexp_gate_up_swiglu_ntok_kernel(
    const float* __restrict__ x,
    int qtype,
    const void* g_p0, const void* g_p1,
    const void* u_p0, const void* u_p1,
    uint32_t d,
    uint32_t shexp_ff,
    uint32_t n_tok,
    float* __restrict__ shexp_inter
) {
    extern __shared__ float qwen4_smem_f32[];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t r = blockIdx.x * n_warps + warp;

    const uint32_t t_base = blockIdx.y * 8u;
    if (t_base >= n_tok) return;
    const uint32_t tc = min(8u, n_tok - t_base);

    const uint32_t d4 = d >> 2;
    const float4* x_base4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t_base) * d);
    uint2* sm2 = reinterpret_cast<uint2*>(qwen4_smem_f32);

    float g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t k_off = 0u; k_off < d; k_off += QWEN4_KTILE_FLOATS) {
        const uint32_t tile_cols = min(QWEN4_KTILE_FLOATS, d - k_off);
        const uint32_t tf4 = tile_cols >> 2;
        qwen4_load_ktile_h2_cta(x_base4, d4, k_off >> 2, tf4, tc, sm2);
        __syncthreads();

        if (r < shexp_ff) {
            qwen4_moe_accum_row_ktile_warp_h2(
                qtype, g_p0, g_p1, nullptr, nullptr, r, d, k_off, tile_cols, sm2, tc, lane, g
            );
            qwen4_moe_accum_row_ktile_warp_h2(
                qtype, u_p0, u_p1, nullptr, nullptr, r, d, k_off, tile_cols, sm2, tc, lane, u
            );
        }
        __syncthreads();
    }

    if (r < shexp_ff) {
        for (uint32_t ti = 0u; ti < tc; ++ti) {
            g[ti] = warp_reduce_sum(g[ti]);
            u[ti] = warp_reduce_sum(u[ti]);
        }
        if (lane == 0u) {
            for (uint32_t ti = 0u; ti < tc; ++ti) {
                shexp_inter[static_cast<size_t>(t_base + ti) * shexp_ff + r] = qwen4_silu_f32(g[ti]) * u[ti];
            }
        }
    }
}

__global__ void qwen4_shexp_down_sigmoid_add_ntok_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gate_inp_shexp,
    const float* __restrict__ shexp_inter,
    int qtype,
    const void* d_p0, const void* d_p1,
    uint32_t d,
    uint32_t shexp_ff,
    uint32_t n_tok,
    float* __restrict__ out_accum
) {
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_warp[8];
    __shared__ float s_gate[8];

    const uint32_t t_base = blockIdx.y * 8u;
    if (t_base >= n_tok) return;
    const uint32_t tc = min(8u, n_tok - t_base);

    for (uint32_t ti = 0u; ti < tc; ++ti) {
        float sh_gate = 1.0f;
        if (gate_inp_shexp != nullptr) {
            const float* xt = x + static_cast<size_t>(t_base + ti) * d;
            float gdot = 0.0f;
            if ((d & 3u) == 0u) {
                const uint32_t d4 = d >> 2;
                const float4* x4 = reinterpret_cast<const float4*>(xt);
                const float4* w4 = reinterpret_cast<const float4*>(gate_inp_shexp);
                for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
                    gdot += qwen4_dot_f4(__ldg(&w4[i]), loopy_ld_act(&x4[i]));
                }
            } else {
                for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
                    gdot = fmaf(__ldg(&gate_inp_shexp[i]), loopy_ld_act(&xt[i]), gdot);
                }
            }
            gdot = block_reduce_sum(gdot, s_warp);
            sh_gate = qwen4_sigmoid_f32(gdot);
        }
        if (threadIdx.x == 0u) {
            s_gate[ti] = sh_gate;
        }
    }
    __syncthreads();

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t r = blockIdx.x * n_warps + warp;
    const uint32_t ff4 = shexp_ff >> 2;
    const float4* inter_base4 = reinterpret_cast<const float4*>(shexp_inter + static_cast<size_t>(t_base) * shexp_ff);
    uint2* sm2 = reinterpret_cast<uint2*>(qwen4_smem_f32);

    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint32_t k_off = 0u; k_off < shexp_ff; k_off += QWEN4_KTILE_FLOATS) {
        const uint32_t tile_cols = min(QWEN4_KTILE_FLOATS, shexp_ff - k_off);
        const uint32_t tf4 = tile_cols >> 2;
        const uint32_t k_off4 = k_off >> 2;
        const uint32_t tot = tc * tf4;
        for (uint32_t idx = threadIdx.x; idx < tot; idx += blockDim.x) {
            const uint32_t ti = idx / tf4;
            const uint32_t col = idx - ti * tf4;
            const float g = s_gate[ti];
            const float4 v = loopy_ld_act(&inter_base4[static_cast<size_t>(ti) * ff4 + k_off4 + col]);
            Half2U32 h0, h1;
            h0.h2 = __floats2half2_rn(v.x * g, v.y * g);
            h1.h2 = __floats2half2_rn(v.z * g, v.w * g);
            sm2[idx] = make_uint2(h0.u32, h1.u32);
        }
        __syncthreads();

        if (r < d) {
            qwen4_moe_accum_row_ktile_warp_h2(
                qtype, d_p0, d_p1, nullptr, nullptr, r, shexp_ff, k_off, tile_cols, sm2, tc, lane, a
            );
        }
        __syncthreads();
    }

    if (r < d) {
        for (uint32_t ti = 0u; ti < tc; ++ti) {
            a[ti] = warp_reduce_sum(a[ti]);
        }
        if (lane == 0u) {
            for (uint32_t ti = 0u; ti < tc; ++ti) {
                out_accum[static_cast<size_t>(t_base + ti) * d + r] += a[ti];
            }
        }
    }
}

__global__ void qwen4_shexp_prefill_fused_swiglu_kernel(
    const float* __restrict__ gu_f32,
    uint32_t n_tok,
    uint32_t shexp_ff,
    float* __restrict__ inter_f32,
    __half* __restrict__ inter_f16
) {
    const size_t total = static_cast<size_t>(n_tok) * shexp_ff;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const size_t t = idx / shexp_ff;
    const size_t col = idx - t * shexp_ff;
    const float* row = gu_f32 + t * (static_cast<size_t>(shexp_ff) * 2u);
    const float v = qwen4_silu_f32(loopy_ld_act(&row[col])) * loopy_ld_act(&row[shexp_ff + col]);
    inter_f32[idx] = v;
    inter_f16[idx] = __float2half_rn(v);
}

__global__ void qwen4_shexp_prefill_sigmoid_add_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gate_inp_shexp,
    const float* __restrict__ sh_out,
    uint32_t d,
    uint32_t n_tok,
    float* __restrict__ out_accum
) {
    __shared__ float s_warp[8];
    const uint32_t t = blockIdx.x;
    if (t >= n_tok) return;

    float sh_gate = 1.0f;
    if (gate_inp_shexp != nullptr) {
        const float* xt = x + static_cast<size_t>(t) * d;
        float gdot = 0.0f;
        for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
            gdot = fmaf(__ldg(&gate_inp_shexp[i]), loopy_ld_act(&xt[i]), gdot);
        }
        gdot = block_reduce_sum(gdot, s_warp);
        sh_gate = qwen4_sigmoid_f32(gdot);
    }

    const size_t off = static_cast<size_t>(t) * d;
    if ((d & 3u) == 0u) {
        const uint32_t d4 = d >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(sh_out + off);
        float4* dst4 = reinterpret_cast<float4*>(out_accum + off);
        for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
            const float4 s = loopy_ld_act(&src4[i]);
            float4 a = dst4[i];
            a.x = fmaf(sh_gate, s.x, a.x);
            a.y = fmaf(sh_gate, s.y, a.y);
            a.z = fmaf(sh_gate, s.z, a.z);
            a.w = fmaf(sh_gate, s.w, a.w);
            dst4[i] = a;
        }
    } else {
        for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
            out_accum[off + i] = fmaf(sh_gate, loopy_ld_act(&sh_out[off + i]), out_accum[off + i]);
        }
    }
}

#include "qwen4_mmq.cuh"
#include "qwen4_mmq_i8.cuh"
#include "qwen4_mmq_x16.cuh"

static bool qwen4_try_batch_x16_dense(
    cudaStream_t stream, const void* w_qs, const void* w_scales,
    uint32_t n_rows, uint32_t n_cols, const float* x, uint32_t n_tok, float* out
) {
    if (!qwen4_mmq_x16::enabled()
        || !qwen4_mmq_x16::supported(LOOPY_QTYPE_Q8_0, n_cols)
        || (reinterpret_cast<uintptr_t>(x) & 15u) != 0u) {
        return false;
    }
    void* sc = qwen4_get_graph_scratch(stream, qwen4_mmq_x16::scratch_bytes(n_tok, n_cols, n_rows));
    return sc != nullptr && qwen4_mmq_x16::dense(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out, 0u, sc);
}

// ---------------------------------------------------------------------------
// 7. cuBLAS Prefill Dispatch Helpers (L2-Resident Chunked <= 64 MB)
// ---------------------------------------------------------------------------

namespace {

// Debug (LOOPY_QWEN4_DENSE_CHECK=N): for the first N Q8_0 dense prefill GEMMs, run every dense
// path on the same input and print its error against an exact reference (f32 within a block,
// f64 across blocks): rel_rms = ||y - ref|| / ||ref||, plus max |y - ref|.
void qwen4_dense_q8_0_check(
    cudaStream_t stream, const void* p0, const void* p1, uint32_t n_rows, uint32_t n_cols,
    const float* x, uint32_t n_tok
) {
    static int remaining = getenv("LOOPY_QWEN4_DENSE_CHECK") ? atoi(getenv("LOOPY_QWEN4_DENSE_CHECK")) : 0;
    if (remaining <= 0 || (n_cols % 64u) != 0u || qwen4_is_stream_capturing(stream)) return;
    --remaining;
    const size_t n_out = static_cast<size_t>(n_tok) * n_rows;
    const size_t M = n_tok, K = n_cols;
    float *ref = nullptr, *y = nullptr;
    __half* xh = nullptr;
    void* scratch = nullptr;
    cudaMalloc(&ref, n_out * sizeof(float));
    cudaMalloc(&y, n_out * sizeof(float));
    cudaMalloc(&xh, M * K * sizeof(__half));
    cudaMalloc(&scratch, qwen4_mmq_x16::scratch_bytes(n_tok, n_cols, n_rows));
    const int8_t* wq = reinterpret_cast<const int8_t*>(p0);
    const __half* wd = reinterpret_cast<const __half*>(p1);
    qwen4_mmq_x16::ref_kernel<<<dim3((n_rows + 127u) / 128u, n_tok), 128, 0, stream>>>(wq, wd, x, n_rows, n_cols, n_tok, ref);
    std::vector<float> r(n_out), a(n_out);
    cudaMemcpyAsync(r.data(), ref, n_out * 4, cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    double sr = 0.0;
    for (size_t i = 0; i < n_out; ++i) sr += static_cast<double>(r[i]) * r[i];
    auto report = [&](const char* name) {
        cudaMemcpyAsync(a.data(), y, n_out * 4, cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        double se = 0.0, md = 0.0;
        for (size_t i = 0; i < n_out; ++i) {
            const double d = static_cast<double>(a[i]) - r[i];
            se += d * d;
            md = fmax(md, fabs(d));
        }
        fprintf(stderr, "[dense-check] rows=%u K=%u tok=%u %-6s rel_rms=%.3e max|diff|=%.3e\n",
                n_rows, n_cols, n_tok, name, sr > 0 ? sqrt(se / sr) : 0.0, md);
    };
    qwen4_mmq_x16::dense(stream, p0, p1, n_rows, n_cols, x, n_tok, y, 0u, scratch);
    report("x16");
    qwen4_mmq_i8::dense(stream, p0, p1, n_rows, n_cols, x, n_tok, y, 0u, scratch);
    report("i8");
    const size_t xv4 = (M * K + 3u) / 4u;
    qwen4_cast_f32_to_f16_kernel<<<static_cast<uint32_t>((xv4 + 255u) / 256u), 256, 0, stream>>>(x, xh, M * K);
    const qwen4_mmq::WDesc wdesc{LOOPY_QTYPE_Q8_0, p0, p1, nullptr, nullptr};
    qwen4_mmq::dense(stream, wdesc, n_rows, n_cols, xh, n_tok, y);
    report("f16mmq");
    cudaFree(ref);
    cudaFree(y);
    cudaFree(xh);
    cudaFree(scratch);
}

bool qwen4_try_dense_cublas_prefill(
    cudaStream_t stream,
    int qtype,
    const void* p0,
    const void* p1,
    const void* p2,
    const void* p3,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* x,
    uint32_t n_tok,
    float* out
) {
    if (n_rows == 0u || n_cols == 0u || n_tok == 0u) return true;

    const size_t M = n_tok;
    const size_t K = n_cols;

    if (qtype == LOOPY_QTYPE_F32) {
        std::lock_guard<std::mutex> lock(g_qwen4_cublas_mu);
        Qwen4CublasState* st = qwen4_acquire_cublas_locked(0u, false);
        if (st == nullptr) return false;
        cublasSetStream(st->handle, stream);
        const float alpha = 1.0f;
        const float beta = 0.0f;
        return cublasGemmEx(
            st->handle, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(n_rows), static_cast<int>(M), static_cast<int>(K),
            &alpha,
            p0, CUDA_R_32F, static_cast<int>(K),
            x,  CUDA_R_32F, static_cast<int>(K),
            &beta,
            out, CUDA_R_32F, static_cast<int>(n_rows),
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
        ) == CUBLAS_STATUS_SUCCESS;
    }

    if (qtype == LOOPY_QTYPE_BF16) {
        const size_t x_bf16_bytes = qwen4_align256(M * K * sizeof(uint16_t));
        std::lock_guard<std::mutex> lock(g_qwen4_cublas_mu);
        Qwen4CublasState* st = qwen4_acquire_cublas_locked(x_bf16_bytes, false);
        if (st == nullptr) return false;
        uint16_t* x_bf16 = reinterpret_cast<uint16_t*>(st->scratch);
        const size_t x_elems = M * K;
        const size_t x_vec4 = (x_elems + 3u) / 4u;
        qwen4_cast_f32_to_bf16_kernel<<<static_cast<uint32_t>((x_vec4 + 255u) / 256u), 256, 0, stream>>>(
            x, x_bf16, x_elems
        );
        cublasSetStream(st->handle, stream);
        const float alpha = 1.0f;
        const float beta = 0.0f;
        return cublasGemmEx(
            st->handle, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(n_rows), static_cast<int>(M), static_cast<int>(K),
            &alpha,
            p0,     CUDA_R_16BF, static_cast<int>(K),
            x_bf16, CUDA_R_16BF, static_cast<int>(K),
            &beta,
            out, CUDA_R_32F, static_cast<int>(n_rows),
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        ) == CUBLAS_STATUS_SUCCESS;
    }

    if (qtype == LOOPY_QTYPE_Q8_0) qwen4_dense_q8_0_check(stream, p0, p1, n_rows, n_cols, x, n_tok);

    if (qwen4_mmq::enabled(1) && qwen4_mmq_x16::enabled() && qwen4_mmq_x16::supported(qtype, n_cols)
        && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u) {
        std::lock_guard<std::mutex> lock(g_qwen4_cublas_mu);
        Qwen4CublasState* st = qwen4_acquire_cublas_locked(qwen4_mmq_x16::scratch_bytes(n_tok, n_cols, n_rows), false);
        if (st != nullptr && qwen4_mmq_x16::dense(stream, p0, p1, n_rows, n_cols, x, n_tok, out, 0u, st->scratch)) {
            return true;
        }
    }

    if (qwen4_mmq::enabled(1) && qwen4_mmq_i8::enabled() && qwen4_mmq_i8::supported(qtype, n_cols)
        && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u) {
        std::lock_guard<std::mutex> lock(g_qwen4_cublas_mu);
        Qwen4CublasState* st = qwen4_acquire_cublas_locked(qwen4_mmq_i8::scratch_bytes(n_tok, n_cols), false);
        if (st != nullptr && qwen4_mmq_i8::dense(stream, p0, p1, n_rows, n_cols, x, n_tok, out, 0u, st->scratch)) {
            static const bool check = getenv("LOOPY_QWEN4_MMQ_I8_CHECK") != nullptr;
            if (check) {
                // Debug: compare against the fp16 dequant MMQ on the same inputs.
                const size_t n_out = static_cast<size_t>(n_tok) * n_rows;
                __half* xh = nullptr;
                float* ref = nullptr;
                cudaMalloc(&xh, M * K * sizeof(__half));
                cudaMalloc(&ref, n_out * sizeof(float));
                const size_t xv4 = (M * K + 3u) / 4u;
                qwen4_cast_f32_to_f16_kernel<<<static_cast<uint32_t>((xv4 + 255u) / 256u), 256, 0, stream>>>(x, xh, M * K);
                const qwen4_mmq::WDesc wd{qtype, p0, p1, p2, p3};
                qwen4_mmq::dense(stream, wd, n_rows, n_cols, xh, n_tok, ref);
                std::vector<float> a(n_out), b(n_out);
                cudaMemcpyAsync(a.data(), out, n_out * 4, cudaMemcpyDeviceToHost, stream);
                cudaMemcpyAsync(b.data(), ref, n_out * 4, cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);
                double max_ref = 0.0, max_diff = 0.0, se = 0.0, sr = 0.0;
                for (size_t i = 0; i < n_out; ++i) {
                    max_ref = fmax(max_ref, fabs(b[i]));
                    max_diff = fmax(max_diff, fabs(a[i] - b[i]));
                    se += (a[i] - b[i]) * (a[i] - b[i]);
                    sr += b[i] * b[i];
                }
                fprintf(stderr, "[i8-check] rows=%u K=%u tok=%u max|ref|=%.4g max|diff|=%.4g rel_rms=%.3e\n",
                        n_rows, n_cols, n_tok, max_ref, max_diff, sr > 0 ? sqrt(se / sr) : 0.0);
                cudaFree(xh);
                cudaFree(ref);
            }
            return true;
        }
    }

    constexpr size_t kMaxWBytes = 64u * 1024u * 1024u;
    size_t max_rows_chunk = kMaxWBytes / (K * sizeof(__half));
    if (max_rows_chunk == 0u) max_rows_chunk = 1u;
    const size_t chunk_rows_cap = (static_cast<size_t>(n_rows) < max_rows_chunk)
        ? static_cast<size_t>(n_rows) : max_rows_chunk;

    const size_t x_f16_bytes = qwen4_align256(M * K * sizeof(__half));
    const size_t w_f16_bytes = qwen4_align256(chunk_rows_cap * K * sizeof(__half));
    const size_t need_bytes = x_f16_bytes + w_f16_bytes;

    std::lock_guard<std::mutex> lock(g_qwen4_cublas_mu);
    Qwen4CublasState* st = qwen4_acquire_cublas_locked(need_bytes, false);
    if (st == nullptr) return false;

    uint8_t* base = reinterpret_cast<uint8_t*>(st->scratch);
    __half* x_f16 = reinterpret_cast<__half*>(base);
    __half* w_f16 = reinterpret_cast<__half*>(base + x_f16_bytes);

    const size_t x_elems = M * K;
    const size_t x_vec4 = (x_elems + 3u) / 4u;
    qwen4_cast_f32_to_f16_kernel<<<static_cast<uint32_t>((x_vec4 + 255u) / 256u), 256, 0, stream>>>(
        x, x_f16, x_elems
    );

    if (qwen4_mmq::enabled(1)) {
        const qwen4_mmq::WDesc wd{qtype, p0, p1, p2, p3};
        if (qwen4_mmq::dense(stream, wd, n_rows, n_cols, x_f16, n_tok, out)) {
            return true;
        }
    }

    cublasSetStream(st->handle, stream);
    const float alpha = 1.0f;
    const float beta = 0.0f;

    for (size_t r0 = 0; r0 < static_cast<size_t>(n_rows); r0 += chunk_rows_cap) {
        const size_t rc = (static_cast<size_t>(n_rows) - r0 < chunk_rows_cap)
            ? (static_cast<size_t>(n_rows) - r0) : chunk_rows_cap;

        if (qtype == LOOPY_QTYPE_Q8_0) {
            const size_t nb = K / 32u;
            const size_t total_u4 = rc * nb * 2u;
            qwen4_dequant_q8_0_to_f16_kernel<<<static_cast<uint32_t>((total_u4 + 255u) / 256u), 256, 0, stream>>>(
                reinterpret_cast<const uint4*>(p0) + r0 * nb * 2u,
                reinterpret_cast<const __half*>(p1) + r0 * nb,
                reinterpret_cast<uint4*>(w_f16),
                total_u4
            );
        } else if (qtype == LOOPY_QTYPE_Q4_K) {
            const size_t nb = K / 256u;
            const size_t total_blocks = rc * nb;
            const size_t total_threads = total_blocks * 16u;
            qwen4_dequant_q4_k_to_f16_kernel<<<static_cast<uint32_t>((total_threads + 255u) / 256u), 256, 0, stream>>>(
                reinterpret_cast<const uint4*>(p0) + r0 * nb * 8u,
                reinterpret_cast<const uint32_t*>(p1) + r0 * nb * 4u,
                reinterpret_cast<const __half2*>(p2) + r0 * nb,
                reinterpret_cast<uint4*>(w_f16),
                total_blocks
            );
        } else if (qtype == LOOPY_QTYPE_Q6_K) {
            const size_t nb = K / 256u;
            const size_t total_blocks = rc * nb;
            const size_t total_threads = total_blocks * 16u;
            qwen4_dequant_q6_k_to_f16_kernel<<<static_cast<uint32_t>((total_threads + 255u) / 256u), 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(p0) + r0 * nb * 128u,
                reinterpret_cast<const uint8_t*>(p1) + r0 * nb * 64u,
                reinterpret_cast<const int8_t*>(p2) + r0 * nb * 16u,
                reinterpret_cast<const __half*>(p3) + r0 * nb,
                reinterpret_cast<uint2*>(w_f16),
                total_blocks
            );
        } else if (qtype == LOOPY_QTYPE_Q4_0) {
            const size_t nb = K / 32u;
            const size_t total_words = rc * nb * 4u;
            qwen4_dequant_q4_0_to_f16_kernel<<<static_cast<uint32_t>((total_words + 255u) / 256u), 256, 0, stream>>>(
                reinterpret_cast<const uint32_t*>(p0) + r0 * nb * 4u,
                reinterpret_cast<const __half*>(p1) + r0 * nb,
                reinterpret_cast<uint4*>(w_f16),
                total_words
            );
        } else {
            return false;
        }

        if (cublasGemmEx(
                st->handle, CUBLAS_OP_T, CUBLAS_OP_N,
                static_cast<int>(rc), static_cast<int>(M), static_cast<int>(K),
                &alpha,
                w_f16, CUDA_R_16F, static_cast<int>(K),
                x_f16, CUDA_R_16F, static_cast<int>(K),
                &beta,
                out + r0, CUDA_R_32F, static_cast<int>(n_rows),
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
    }
    return true;
}

uint32_t qwen4_dequant_mat_grid_x(int qtype, uint32_t rows, uint32_t cols) {
    size_t work = 0;
    if (qtype == LOOPY_QTYPE_Q4_K || qtype == LOOPY_QTYPE_Q6_K) {
        work = static_cast<size_t>(rows) * (cols / 256u) * 16u;
    } else if (qtype == LOOPY_QTYPE_Q8_0) {
        work = static_cast<size_t>(rows) * (cols / 16u);
    } else if (qtype == LOOPY_QTYPE_Q4_0) {
        work = static_cast<size_t>(rows) * (cols / 8u);
    }
    return static_cast<uint32_t>((work + 255u) / 256u);
}

bool qwen4_try_moe_cublas_prefill(
    cudaStream_t stream,
    const int32_t* topk_experts,
    const float* topk_weights,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* x,
    int gate_qtype, const void* gate_p0, const void* gate_p1, const void* gate_p2, const void* gate_p3,
    int up_qtype,   const void* up_p0,   const void* up_p1,   const void* up_p2,   const void* up_p3,
    int down_qtype, const void* down_p0, const void* down_p1, const void* down_p2, const void* down_p3,
    Qwen4MoePlan* plan,
    float* slot_out,
    float* moe_out
) {
    if ((d & 3u) != 0u || n_tok * top_k > QWEN4_MOE_MAX_PAIRS) return false;

    std::lock_guard<std::mutex> lock(g_qwen4_cublas_mu);
    Qwen4CublasState* st = qwen4_acquire_cublas_locked(0u, true);
    if (st == nullptr) return false;

    qwen4_moe_build_plan_kernel<<<1, 256, 0, stream>>>(
        topk_experts, topk_weights, n_tok, top_k, n_experts, plan
    );
    if (cudaMemcpyAsync(
            st->h_plan_hdr, plan, sizeof(Qwen4MoePlanHeaderHost),
            cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        return false;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        return false;
    }

    const int32_t n_act = st->h_plan_hdr->n_active_experts;
    const int32_t total_pairs = st->h_plan_hdr->total_pairs;
    if (n_act <= 0 || total_pairs <= 0) {
        cudaMemsetAsync(moe_out, 0, static_cast<size_t>(n_tok) * d * sizeof(float), stream);
        return true;
    }

    if (total_pairs < n_act * 3) {
        return false;
    }

    // 8 experts x 4 MB FP16 = 32 MB -> stays 100% L2-resident inside RTX 5090 96 MB L2 alongside x_grp!
    constexpr uint32_t kChunk = 8u;
    size_t max_chunk_pairs = 0u;
    for (int32_t c_start = 0; c_start < n_act; c_start += static_cast<int32_t>(kChunk)) {
        const int32_t c_end = (c_start + static_cast<int32_t>(kChunk) < n_act)
            ? (c_start + static_cast<int32_t>(kChunk)) : n_act;
        const size_t cp = static_cast<size_t>(
            st->h_plan_hdr->expert_offsets[c_end] - st->h_plan_hdr->expert_offsets[c_start]
        );
        if (cp > max_chunk_pairs) max_chunk_pairs = cp;
    }

    const size_t w_gu_chunk_elems = static_cast<size_t>(kChunk) * 2u * moe_ff * d;
    const size_t w_dn_chunk_elems = static_cast<size_t>(kChunk) * d * moe_ff;
    const size_t w_buf_bytes = qwen4_align256(qwen4_max_sz(w_gu_chunk_elems, w_dn_chunk_elems) * sizeof(__half));
    const size_t x_grp_bytes = qwen4_align256(static_cast<size_t>(total_pairs) * d * sizeof(__half));
    const size_t gu_f32_bytes = qwen4_align256(max_chunk_pairs * 2u * moe_ff * sizeof(float));
    const size_t inter_f16_bytes = qwen4_align256(max_chunk_pairs * moe_ff * sizeof(__half));
    const size_t dn_f32_bytes = qwen4_align256(max_chunk_pairs * d * sizeof(float));
    const size_t ptrs_bytes = qwen4_align256(6u * kChunk * sizeof(void*));
    const size_t act_f32_bytes = qwen4_max_sz(gu_f32_bytes, dn_f32_bytes);
    const size_t need_bytes = x_grp_bytes + w_buf_bytes + act_f32_bytes + inter_f16_bytes + ptrs_bytes;

    st = qwen4_acquire_cublas_locked(need_bytes, true);
    if (st == nullptr) return false;

    uint8_t* base = reinterpret_cast<uint8_t*>(st->scratch);
    __half* x_grp_f16 = reinterpret_cast<__half*>(base);
    __half* w_buf_f16 = reinterpret_cast<__half*>(base + x_grp_bytes);
    float* act_f32 = reinterpret_cast<float*>(base + x_grp_bytes + w_buf_bytes);
    __half* inter_f16 = reinterpret_cast<__half*>(base + x_grp_bytes + w_buf_bytes + act_f32_bytes);
    void** d_ptrs = reinterpret_cast<void**>(base + x_grp_bytes + w_buf_bytes + act_f32_bytes + inter_f16_bytes);

    {
        const uint32_t gx = (d / 4u + 255u) / 256u;
        qwen4_moe_gather_x_to_f16_kernel<<<dim3(gx, static_cast<uint32_t>(total_pairs)), 256, 0, stream>>>(
            plan, x, d, x_grp_f16
        );
    }

    cublasSetStream(st->handle, stream);
    const uint32_t gx_gate = qwen4_dequant_mat_grid_x(gate_qtype, moe_ff, d);
    const uint32_t gx_up   = qwen4_dequant_mat_grid_x(up_qtype, moe_ff, d);
    const uint32_t gx_down = qwen4_dequant_mat_grid_x(down_qtype, d, moe_ff);
    const size_t gu_exp_stride = static_cast<size_t>(2u) * moe_ff * d;
    const size_t up_exp_offset = static_cast<size_t>(moe_ff) * d;
    const size_t dn_exp_stride = static_cast<size_t>(d) * moe_ff;

    for (int32_t c_start = 0; c_start < n_act; c_start += static_cast<int32_t>(kChunk)) {
        const uint32_t c_len = static_cast<uint32_t>(
            (c_start + static_cast<int32_t>(kChunk) < n_act)
                ? static_cast<int32_t>(kChunk)
                : (n_act - c_start)
        );
        const int32_t p_base = st->h_plan_hdr->expert_offsets[c_start];
        const int32_t p_end = st->h_plan_hdr->expert_offsets[c_start + static_cast<int32_t>(c_len)];
        const uint32_t chunk_pairs = static_cast<uint32_t>(p_end - p_base);
        if (chunk_pairs == 0u) continue;

        int m_arr[8];
        void** h_chunk = st->h_ptrs + static_cast<size_t>(c_start) * 6u;
        void** h_A_gu = h_chunk;
        void** h_B_gu = h_chunk + c_len;
        void** h_C_gu = h_chunk + 2u * c_len;
        void** h_A_dn = h_chunk + 3u * c_len;
        void** h_B_dn = h_chunk + 4u * c_len;
        void** h_C_dn = h_chunk + 5u * c_len;

        for (uint32_t i = 0; i < c_len; ++i) {
            const int32_t p0_i = st->h_plan_hdr->expert_offsets[c_start + static_cast<int32_t>(i)];
            const int32_t p1_i = st->h_plan_hdr->expert_offsets[c_start + static_cast<int32_t>(i) + 1];
            const int32_t lp = p0_i - p_base;
            m_arr[i] = p1_i - p0_i;
            h_A_gu[i] = w_buf_f16 + static_cast<size_t>(i) * gu_exp_stride;
            h_B_gu[i] = x_grp_f16 + static_cast<size_t>(p0_i) * d;
            h_C_gu[i] = act_f32 + static_cast<size_t>(lp) * (2u * moe_ff);
            h_A_dn[i] = w_buf_f16 + static_cast<size_t>(i) * dn_exp_stride;
            h_B_dn[i] = inter_f16 + static_cast<size_t>(lp) * moe_ff;
            h_C_dn[i] = act_f32 + static_cast<size_t>(lp) * d;
        }

        if (c_len > 1u) {
            cudaMemcpyAsync(d_ptrs, h_chunk, 6u * c_len * sizeof(void*), cudaMemcpyHostToDevice, stream);
        }

        qwen4_moe_dequant_chunk_mat_to_f16_kernel<<<dim3(gx_gate, c_len), 256, 0, stream>>>(
            plan, static_cast<uint32_t>(c_start), c_len,
            gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
            moe_ff, d, w_buf_f16, gu_exp_stride, 0u
        );
        qwen4_moe_dequant_chunk_mat_to_f16_kernel<<<dim3(gx_up, c_len), 256, 0, stream>>>(
            plan, static_cast<uint32_t>(c_start), c_len,
            up_qtype, up_p0, up_p1, up_p2, up_p3,
            moe_ff, d, w_buf_f16, gu_exp_stride, up_exp_offset
        );

        qwen4_run_grouped_gemm_chunk(
            st->handle, static_cast<int>(c_len), static_cast<int>(2u * moe_ff), static_cast<int>(d),
            m_arr,
            d_ptrs, d_ptrs + c_len, d_ptrs + 2u * c_len,
            h_A_gu, h_B_gu, h_C_gu
        );

        {
            const size_t n_inter = static_cast<size_t>(chunk_pairs) * moe_ff;
            qwen4_moe_swiglu_f32_to_f16_kernel<<<static_cast<uint32_t>((n_inter + 255u) / 256u), 256, 0, stream>>>(
                act_f32, chunk_pairs, moe_ff, inter_f16
            );
        }

        qwen4_moe_dequant_chunk_mat_to_f16_kernel<<<dim3(gx_down, c_len), 256, 0, stream>>>(
            plan, static_cast<uint32_t>(c_start), c_len,
            down_qtype, down_p0, down_p1, down_p2, down_p3,
            d, moe_ff, w_buf_f16, dn_exp_stride, 0u
        );

        qwen4_run_grouped_gemm_chunk(
            st->handle, static_cast<int>(c_len), static_cast<int>(d), static_cast<int>(moe_ff),
            m_arr,
            d_ptrs + 3u * c_len, d_ptrs + 4u * c_len, d_ptrs + 5u * c_len,
            h_A_dn, h_B_dn, h_C_dn
        );

        {
            const uint32_t gx = (d / 4u + 255u) / 256u;
            qwen4_moe_scatter_chunk_to_slot_out_kernel<<<dim3(gx, chunk_pairs), 256, 0, stream>>>(
                plan, static_cast<uint32_t>(p_base), chunk_pairs, d, act_f32, slot_out
            );
        }
    }

    {
        const uint32_t gx = (d / 4u + 255u) / 256u;
        qwen4_moe_scatter_reduce_kernel<<<dim3(gx, n_tok), 256, 0, stream>>>(
            topk_experts, topk_weights, slot_out, n_tok, top_k, n_experts, d, moe_out
        );
    }
    return true;
}

// Fused dequant + tensor-core grouped MoE (no host sync). Falls back to the cuBLAS path on false.
bool qwen4_try_moe_mmq_prefill(
    cudaStream_t stream,
    const int32_t* topk_experts,
    const float* topk_weights,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* x,
    int gate_qtype, const void* gate_p0, const void* gate_p1, const void* gate_p2, const void* gate_p3,
    int up_qtype,   const void* up_p0,   const void* up_p1,   const void* up_p2,   const void* up_p3,
    int down_qtype, const void* down_p0, const void* down_p1, const void* down_p2, const void* down_p3,
    Qwen4MoePlan* plan,
    float* slot_out,
    float* moe_out
) {
    if (!qwen4_mmq::enabled(2)) return false;
    if ((d & 3u) != 0u || n_tok * top_k > QWEN4_MOE_MAX_PAIRS) return false;
    const qwen4_mmq::WDesc wg{gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3};
    const qwen4_mmq::WDesc wu{up_qtype, up_p0, up_p1, up_p2, up_p3};
    const qwen4_mmq::WDesc wd{down_qtype, down_p0, down_p1, down_p2, down_p3};
    if (!qwen4_mmq::host_qtype_supported(wg.qtype) || !qwen4_mmq::host_qtype_supported(wu.qtype)
        || !qwen4_mmq::host_qtype_supported(wd.qtype)) {
        return false;
    }

    const uint32_t n_pairs = n_tok * top_k;
    const size_t x_f16_bytes = qwen4_align256(static_cast<size_t>(n_tok) * d * sizeof(__half));
    const size_t inter_bytes = qwen4_align256(static_cast<size_t>(n_pairs) * moe_ff * sizeof(__half));
    const size_t tiles_bytes = qwen4_mmq::moe_tiles_bytes(n_pairs, n_experts);

    {
    std::lock_guard<std::mutex> lock(g_qwen4_cublas_mu);
    Qwen4CublasState* st = qwen4_acquire_cublas_locked(x_f16_bytes + inter_bytes + tiles_bytes, false);
    if (st == nullptr) return false;
    uint8_t* base = reinterpret_cast<uint8_t*>(st->scratch);
    __half* x_f16 = reinterpret_cast<__half*>(base);
    __half* inter_f16 = reinterpret_cast<__half*>(base + x_f16_bytes);
    uint2* moe_tiles = reinterpret_cast<uint2*>(base + x_f16_bytes + inter_bytes);

    qwen4_moe_build_plan_kernel<<<1, 256, 0, stream>>>(
        topk_experts, topk_weights, n_tok, top_k, n_experts, plan
    );
    const size_t x_elems = static_cast<size_t>(n_tok) * d;
    const size_t x_vec4 = (x_elems + 3u) / 4u;
    qwen4_cast_f32_to_f16_kernel<<<static_cast<uint32_t>((x_vec4 + 255u) / 256u), 256, 0, stream>>>(
        x, x_f16, x_elems
    );
    if (!qwen4_mmq::moe(stream, plan, n_pairs, n_experts, d, moe_ff, x_f16, wg, wu, wd, inter_f16, slot_out, moe_tiles)) {
        return false;
    }
    const uint32_t gx = (d / 4u + 255u) / 256u;
    qwen4_moe_scatter_reduce_kernel<<<dim3(gx, n_tok), 256, 0, stream>>>(
        topk_experts, topk_weights, slot_out, n_tok, top_k, n_experts, d, moe_out
    );
    }

    static const bool check = getenv("LOOPY_QWEN4_MMQ_CHECK") != nullptr;
    if (check) {
        const size_t n = static_cast<size_t>(n_tok) * d;
        std::vector<float> a(n), b(n);
        cudaMemcpyAsync(a.data(), moe_out, n * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        const bool ok = qwen4_try_moe_cublas_prefill(
            stream, topk_experts, topk_weights, n_tok, top_k, n_experts, d, moe_ff, x,
            gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
            up_qtype, up_p0, up_p1, up_p2, up_p3,
            down_qtype, down_p0, down_p1, down_p2, down_p3,
            plan, slot_out, moe_out);
        if (ok) {
            cudaMemcpyAsync(b.data(), moe_out, n * sizeof(float), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            double max_diff = 0.0, max_ref = 0.0;
            size_t arg = 0;
            for (size_t i = 0; i < n; ++i) {
                const double df = fabs(static_cast<double>(a[i]) - b[i]);
                if (df > max_diff) { max_diff = df; arg = i; }
                if (fabs(b[i]) > max_ref) max_ref = fabs(b[i]);
            }
            fprintf(stderr, "[mmq-check] moe n_tok=%u qt=%d/%d/%d max_diff=%.5f at tok %zu col %zu (mmq=%.5f ref=%.5f) max_ref=%.3f\n",
                    n_tok, gate_qtype, up_qtype, down_qtype, max_diff, arg / d, arg % d, a[arg], b[arg], max_ref);
            // Restore the MMQ result so the forward pass stays on the path under test
            // (LOOPY_QWEN4_MMQ_CHECK=ref keeps the cuBLAS result instead).
            static const bool keep_ref = getenv("LOOPY_QWEN4_MMQ_CHECK")[0] == 'r';
            if (!keep_ref) {
                cudaMemcpyAsync(moe_out, a.data(), n * sizeof(float), cudaMemcpyHostToDevice, stream);
            }
            cudaStreamSynchronize(stream);
        }
    }
    return true;
}

bool qwen4_dequant_shexp_mat_to_f16(
    cudaStream_t stream,
    int qtype,
    const void* p0,
    const void* p1,
    uint32_t rows,
    uint32_t cols,
    __half* w_f16
) {
    if (qtype == LOOPY_QTYPE_Q8_0) {
        const size_t total_u4 = static_cast<size_t>(rows) * (cols / 16u);
        qwen4_dequant_q8_0_to_f16_kernel<<<static_cast<uint32_t>((total_u4 + 255u) / 256u), 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(p0), reinterpret_cast<const __half*>(p1),
            reinterpret_cast<uint4*>(w_f16), total_u4
        );
        return true;
    } else if (qtype == LOOPY_QTYPE_Q4_0) {
        const size_t total_words = static_cast<size_t>(rows) * (cols / 8u);
        qwen4_dequant_q4_0_to_f16_kernel<<<static_cast<uint32_t>((total_words + 255u) / 256u), 256, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(p0), reinterpret_cast<const __half*>(p1),
            reinterpret_cast<uint4*>(w_f16), total_words
        );
        return true;
    }
    return false;
}

bool qwen4_try_shexp_cublas_prefill(
    cudaStream_t stream,
    const float* x,
    const float* gate_inp_shexp,
    int qtype,
    const void* g_p0, const void* g_p1,
    const void* u_p0, const void* u_p1,
    const void* d_p0, const void* d_p1,
    uint32_t d,
    uint32_t shexp_ff,
    uint32_t n_tok,
    float* shexp_inter,
    float* out_accum
) {
    const size_t M = n_tok;
    // Q8_0 shared expert: 16-bit activation tensor-core path (same as the dense projections).
    if (qwen4_mmq::enabled(4) && qwen4_mmq_x16::enabled() && qwen4_mmq_x16::supported(qtype, d)
        && qwen4_mmq_x16::supported(qtype, shexp_ff)
        && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u && (reinterpret_cast<uintptr_t>(shexp_inter) & 15u) == 0u) {
        const size_t gu_bytes = qwen4_align256(M * 2u * shexp_ff * sizeof(float));
        const size_t o_bytes = qwen4_align256(M * d * sizeof(float));
        const size_t tmp_b = qwen4_max_sz(gu_bytes, o_bytes);
        const size_t inter_b = qwen4_align256(M * shexp_ff * sizeof(__half));
        const size_t act_b = qwen4_max_sz(qwen4_mmq_x16::act_bytes(n_tok, d), qwen4_mmq_x16::act_bytes(n_tok, shexp_ff));
        const size_t part_b = qwen4_max_sz(qwen4_mmq_x16::partial_bytes(shexp_ff, d, n_tok),
                                           qwen4_mmq_x16::partial_bytes(d, shexp_ff, n_tok));
        std::lock_guard<std::mutex> lock(g_qwen4_cublas_mu);
        Qwen4CublasState* st = qwen4_acquire_cublas_locked(tmp_b + inter_b + act_b + part_b, false);
        if (st == nullptr) return false;
        uint8_t* base = reinterpret_cast<uint8_t*>(st->scratch);
        float* tmp = reinterpret_cast<float*>(base);
        __half* inter_h = reinterpret_cast<__half*>(base + tmp_b);
        void* act_s = base + tmp_b + inter_b;
        float* part = (part_b > 0u) ? reinterpret_cast<float*>(base + tmp_b + inter_b + act_b) : nullptr;
        const qwen4_mmq_x16::Act a = qwen4_mmq_x16::quantize(stream, x, n_tok, d, act_s);
        if (!qwen4_mmq_x16::gemm(stream, g_p0, g_p1, shexp_ff, d, a, n_tok, tmp, 2u * shexp_ff, part)
            || !qwen4_mmq_x16::gemm(stream, u_p0, u_p1, shexp_ff, d, a, n_tok, tmp + shexp_ff, 2u * shexp_ff, part)) {
            return false;
        }
        const size_t n_inter = M * shexp_ff;
        qwen4_shexp_prefill_fused_swiglu_kernel<<<static_cast<uint32_t>((n_inter + 255u) / 256u), 256, 0, stream>>>(
            tmp, n_tok, shexp_ff, shexp_inter, inter_h
        );
        const qwen4_mmq_x16::Act a2 = qwen4_mmq_x16::quantize(stream, shexp_inter, n_tok, shexp_ff, act_s);
        if (!qwen4_mmq_x16::gemm(stream, d_p0, d_p1, d, shexp_ff, a2, n_tok, tmp, d, part)) return false;
        qwen4_shexp_prefill_sigmoid_add_kernel<<<n_tok, 256, 0, stream>>>(
            x, gate_inp_shexp, tmp, d, n_tok, out_accum
        );
        return true;
    }
    const size_t x_f16_bytes = qwen4_align256(M * d * sizeof(__half));
    const size_t w_f16_bytes = qwen4_align256(static_cast<size_t>(2u) * shexp_ff * d * sizeof(__half));
    const size_t gu_f32_bytes = qwen4_align256(M * 2u * shexp_ff * sizeof(float));
    const size_t inter_f16_bytes = qwen4_align256(M * shexp_ff * sizeof(__half));
    const size_t out_f32_bytes = qwen4_align256(M * d * sizeof(float));
    const size_t tmp_bytes = qwen4_max_sz(gu_f32_bytes, out_f32_bytes);
    const size_t need_bytes = x_f16_bytes + w_f16_bytes + inter_f16_bytes + tmp_bytes;

    std::lock_guard<std::mutex> lock(g_qwen4_cublas_mu);
    Qwen4CublasState* st = qwen4_acquire_cublas_locked(need_bytes, false);
    if (st == nullptr) return false;

    uint8_t* base = reinterpret_cast<uint8_t*>(st->scratch);
    __half* x_f16 = reinterpret_cast<__half*>(base);
    __half* w_f16 = reinterpret_cast<__half*>(base + x_f16_bytes);
    __half* inter_f16 = reinterpret_cast<__half*>(base + x_f16_bytes + w_f16_bytes);
    float* tmp_f32 = reinterpret_cast<float*>(base + x_f16_bytes + w_f16_bytes + inter_f16_bytes);

    const size_t x_elems = M * d;
    const size_t x_vec4 = (x_elems + 3u) / 4u;
    qwen4_cast_f32_to_f16_kernel<<<static_cast<uint32_t>((x_vec4 + 255u) / 256u), 256, 0, stream>>>(
        x, x_f16, x_elems
    );

    if (qwen4_mmq::enabled(4)) {
        const qwen4_mmq::WDesc wg{qtype, g_p0, g_p1, nullptr, nullptr};
        const qwen4_mmq::WDesc wu{qtype, u_p0, u_p1, nullptr, nullptr};
        const qwen4_mmq::WDesc wdn{qtype, d_p0, d_p1, nullptr, nullptr};
        if (qwen4_mmq::dense(stream, wg, shexp_ff, d, x_f16, n_tok, tmp_f32, 2u * shexp_ff)
            && qwen4_mmq::dense(stream, wu, shexp_ff, d, x_f16, n_tok, tmp_f32 + shexp_ff, 2u * shexp_ff)) {
            const size_t n_inter = M * shexp_ff;
            qwen4_shexp_prefill_fused_swiglu_kernel<<<static_cast<uint32_t>((n_inter + 255u) / 256u), 256, 0, stream>>>(
                tmp_f32, n_tok, shexp_ff, shexp_inter, inter_f16
            );
            if (qwen4_mmq::dense(stream, wdn, d, shexp_ff, inter_f16, n_tok, tmp_f32, d)) {
                qwen4_shexp_prefill_sigmoid_add_kernel<<<n_tok, 256, 0, stream>>>(
                    x, gate_inp_shexp, tmp_f32, d, n_tok, out_accum
                );
                return true;
            }
            return false;
        }
    }

    cublasSetStream(st->handle, stream);
    const float alpha = 1.0f;
    const float beta = 0.0f;

    if (!qwen4_dequant_shexp_mat_to_f16(stream, qtype, g_p0, g_p1, shexp_ff, d, w_f16)) return false;
    if (!qwen4_dequant_shexp_mat_to_f16(
            stream, qtype, u_p0, u_p1, shexp_ff, d, w_f16 + static_cast<size_t>(shexp_ff) * d)) {
        return false;
    }
    if (cublasGemmEx(
            st->handle, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(2u * shexp_ff), static_cast<int>(M), static_cast<int>(d),
            &alpha, w_f16, CUDA_R_16F, static_cast<int>(d),
            x_f16, CUDA_R_16F, static_cast<int>(d),
            &beta, tmp_f32, CUDA_R_32F, static_cast<int>(2u * shexp_ff),
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }

    {
        const size_t n_inter = M * shexp_ff;
        qwen4_shexp_prefill_fused_swiglu_kernel<<<static_cast<uint32_t>((n_inter + 255u) / 256u), 256, 0, stream>>>(
            tmp_f32, n_tok, shexp_ff, shexp_inter, inter_f16
        );
    }

    if (!qwen4_dequant_shexp_mat_to_f16(stream, qtype, d_p0, d_p1, d, shexp_ff, w_f16)) return false;
    if (cublasGemmEx(
            st->handle, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(d), static_cast<int>(M), static_cast<int>(shexp_ff),
            &alpha, w_f16, CUDA_R_16F, static_cast<int>(shexp_ff),
            inter_f16, CUDA_R_16F, static_cast<int>(shexp_ff),
            &beta, tmp_f32, CUDA_R_32F, static_cast<int>(d),
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }

    qwen4_shexp_prefill_sigmoid_add_kernel<<<n_tok, 256, 0, stream>>>(
        x, gate_inp_shexp, tmp_f32, d, n_tok, out_accum
    );
    return true;
}

} // namespace

static std::mutex g_qwen4_batch_smem_mu;

static void qwen4_batch_smem_init_attrs() {
    qwen4_lm_head_rows_init_attrs();
    if (g_qwen4_batch_smem_limit.load(std::memory_order_acquire) >= 0
        && g_qwen4_fullx_smem_limit.load(std::memory_order_acquire) >= 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_qwen4_batch_smem_mu);
    if (g_qwen4_batch_smem_limit.load(std::memory_order_acquire) >= 0
        && g_qwen4_fullx_smem_limit.load(std::memory_order_acquire) >= 0) {
        return;
    }
    int dev = 0, optin = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    if (optin <= 48 * 1024) {
        g_qwen4_batch_smem_limit.store(48 * 1024, std::memory_order_release);
        g_qwen4_fullx_smem_limit.store(48 * 1024, std::memory_order_release);
        return;
    }
    cudaFuncAttributes attr{};
    int best = optin - 5120;
    if (cudaFuncGetAttributes(&attr, qwen4_lm_head_q8_0_ntok_prune4_h2_stage1_kernel<16u>) == cudaSuccess) {
        const int max_dyn = optin - static_cast<int>(attr.sharedSizeBytes);
        if (max_dyn > 48 * 1024) {
            cudaFuncSetAttribute(qwen4_lm_head_q8_0_ntok_prune4_h2_stage1_kernel<16u>, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
            if (max_dyn < best) best = max_dyn;
        }
    }
    if (cudaFuncGetAttributes(&attr, qwen4_lm_head_q8_0_ntok_prune4_mma_stage1_kernel<16u, 16u>) == cudaSuccess) {
        const int max_dyn = optin - static_cast<int>(attr.sharedSizeBytes);
        if (max_dyn > 48 * 1024) {
            cudaFuncSetAttribute(qwen4_lm_head_q8_0_ntok_prune4_mma_stage1_kernel<16u, 16u>, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
            if (max_dyn < best) best = max_dyn;
        }
    }
    int best_fullx = optin - 4096;
    auto reg_fullx = [&](auto k) {
        if (cudaFuncGetAttributes(&attr, k) == cudaSuccess) {
            const int max_dyn = optin - static_cast<int>(attr.sharedSizeBytes) - 1024;
            if (max_dyn > 48 * 1024) {
                cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
                if (max_dyn < best_fullx) best_fullx = max_dyn;
            }
        }
    };
    reg_fullx(qwen4_gemm_q8_0_ntok_fullx_px_kernel<1u, 2u, false>);
    reg_fullx(qwen4_gemm_q8_0_ntok_fullx_px_kernel<1u, 2u, true>);
    reg_fullx(qwen4_gemm_q8_0_ntok_fullx_px_kernel<1u, 4u, false>);
    reg_fullx(qwen4_gemm_q8_0_ntok_fullx_px_kernel<1u, 4u, true>);
    reg_fullx(qwen4_gemm_q8_0_ntok_fullx_px_kernel<1u, 8u, false>);
    reg_fullx(qwen4_gemm_q8_0_ntok_fullx_px_kernel<2u, 8u, false>);
    reg_fullx(qwen4_gemm_q8_0_ntok_fullx_px_kernel<1u, 8u, true>);
    cudaGetLastError();
    g_qwen4_batch_smem_limit.store(best, std::memory_order_release);
    g_qwen4_fullx_smem_limit.store(best_fullx, std::memory_order_release);
}

// ---------------------------------------------------------------------------
// 8. Exported C Launchers (Locked ABI from Swarm Board #179)
// ---------------------------------------------------------------------------

extern "C" {

void launch_repack_q8_0_raw_to_cuda(
    cudaStream_t stream,
    const uint8_t* raw_src,
    uint4* dst_qs,
    __half* dst_scales,
    uint32_t n_rows,
    uint32_t n_blocks,
    uint32_t dst_row_offset
) {
    const size_t total = static_cast<size_t>(n_rows) * n_blocks;
    if (total == 0u) return;
    const uint32_t grid = static_cast<uint32_t>((total + 255u) / 256u);
    qwen4_repack_q8_0_raw_to_cuda_kernel<<<grid, 256, 0, stream>>>(
        raw_src, dst_qs, dst_scales, n_rows, n_blocks, dst_row_offset
    );
}

void launch_repack_q4_k_raw_to_cuda(
    cudaStream_t stream,
    const uint8_t* raw_src,
    uint4* dst_qs,
    uint32_t* dst_scales,
    __half2* dst_dm,
    uint32_t n_rows,
    uint32_t n_blocks,
    uint32_t dst_row_offset
) {
    const size_t total = static_cast<size_t>(n_rows) * n_blocks;
    if (total == 0u) return;
    const uint32_t grid = static_cast<uint32_t>((total + 255u) / 256u);
    qwen4_repack_q4_k_raw_to_cuda_kernel<<<grid, 256, 0, stream>>>(
        raw_src, dst_qs, dst_scales, dst_dm, n_rows, n_blocks, dst_row_offset
    );
}

void launch_qwen4_quant_warmup(cudaStream_t stream) {
    if (qwen4_is_stream_capturing(stream)) return;
    qwen4_batch_smem_init_attrs();
    std::lock_guard<std::mutex> lock(g_qwen4_cublas_mu);
    constexpr size_t kPreallocBytes = 64u * 1024u * 1024u;
    Qwen4CublasState* st = qwen4_acquire_cublas_locked(kPreallocBytes, true);
    if (st == nullptr || st->handle == nullptr || st->scratch == nullptr) return;
    cublasSetStream(st->handle, stream);
    __half* a = reinterpret_cast<__half*>(st->scratch);
    __half* b = a + 64u * 64u;
    float* c = reinterpret_cast<float*>(b + 64u * 64u);
    cudaMemsetAsync(a, 0, 2u * 64u * 64u * sizeof(__half), stream);
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasGemmEx(
        st->handle, CUBLAS_OP_T, CUBLAS_OP_N,
        64, 64, 64, &alpha,
        a, CUDA_R_16F, 64,
        b, CUDA_R_16F, 64,
        &beta,
        c, CUDA_R_32F, 64,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );

    // cuBLAS picks a different cutlass SGEMM per shape and CUDA lazy loading pays ~25 ms the
    // first time each one launches. Touch the F32 router (256 x 2048) and GDN beta/alpha
    // (64 x 2048) GEMMs across prefill sizes so the first real prompt doesn't pay it.
    {
        constexpr uint32_t K = 2048u;
        float* w = reinterpret_cast<float*>(st->scratch);
        float* xs = w + 256u * K;
        float* o = xs + 4096u * K;
        cudaMemsetAsync(st->scratch, 0, (256u * K + 4096u * K) * sizeof(float), stream);
        for (uint32_t rows : {64u, 256u}) {
            for (uint32_t m : {17u, 32u, 64u, 128u, 256u, 512u, 1024u, 2048u, 4096u}) {
                cublasGemmEx(
                    st->handle, CUBLAS_OP_T, CUBLAS_OP_N,
                    static_cast<int>(rows), static_cast<int>(m), static_cast<int>(K), &alpha,
                    w, CUDA_R_32F, static_cast<int>(K),
                    xs, CUDA_R_32F, static_cast<int>(K),
                    &beta,
                    o, CUDA_R_32F, static_cast<int>(rows),
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
                );
            }
        }
        // Load both int8 MMQ tile variants (zero Q8_0 weights, 64 rows x 64 cols).
        int8_t* wq = reinterpret_cast<int8_t*>(w);
        const __half* wd = reinterpret_cast<const __half*>(wq + 64u * 64u);
        const int8_t* xq = reinterpret_cast<const int8_t*>(xs);
        const float* xd = xs + 64u * 64u;
        qwen4_mmq_i8::launch<64>(stream, wq, wd, xq, xd, 64u, 64u, 64u, 64u, o);
        qwen4_mmq_i8::launch<32>(stream, wq, wd, xq, xd, 64u, 64u, 32u, 64u, o);
        qwen4_mmq_x16::launch<64, 64, 2, 2>(stream, wq, wd, xq, xq, xd, 64u, 64u, 64u, 64u, o);
        qwen4_mmq_x16::launch<64, 32, 2, 2>(stream, wq, wd, xq, xq, xd, 64u, 64u, 32u, 64u, o);
        qwen4_mmq_x16::launch<128, 64, 4, 2>(stream, wq, wd, xq, xq, xd, 64u, 64u, 64u, 64u, o);
        qwen4_mmq_x16::launch<128, 128, 4, 2>(stream, wq, wd, xq, xq, xd, 64u, 64u, 64u, 64u, o);
        qwen4_mmq_x16::launch<64, 16, 4, 1>(stream, wq, wd, xq, xq, xd, 64u, 64u, 16u, 64u, o);
        (void)qwen4_mmq_x16::choose_splits(2048u, 2048u, 16u);
    }
}

void launch_embed_lookup_q8_0(
    cudaStream_t stream,
    const uint4* embd_qs,
    const __half* embd_scales,
    uint32_t vocab_size,
    uint32_t d,
    const uint32_t* tok_ids,
    uint32_t n_tok,
    const DeviceStepState* state,
    uint32_t imm_tok_id,
    int indirect,
    float* out
) {
    if (n_tok == 0u || d == 0u) return;
    const uint32_t n_threads = (d / 32u) * 8u;
    const uint32_t gx = (n_threads + 255u) / 256u;
    loopy_launch_pdl(qwen4_embed_lookup_q8_0_kernel, dim3(gx, n_tok), 256, 0, stream,
        embd_qs, embd_scales, vocab_size, d, tok_ids, state, imm_tok_id, indirect, out, 0u, nullptr
    );
}

int32_t loopy_cuda_qwen4_embed_lookup_hc_init_q8_0(
    uint64_t stream,
    uint64_t embd_qs,
    uint64_t embd_scales,
    uint32_t vocab_size,
    uint32_t d,
    uint64_t tok_ids,
    uint32_t n_tok,
    uint64_t state_ptr,
    uint32_t imm_tok_id,
    int32_t indirect,
    uint64_t out,
    uint32_t hc_count,
    uint64_t res_hc
) {
    if (n_tok == 0u || d == 0u) return 0;
    const uint32_t n_threads = (d / 32u) * 8u;
    const uint32_t gx = (n_threads + 255u) / 256u;
    loopy_launch_pdl(qwen4_embed_lookup_q8_0_kernel, dim3(gx, n_tok), 256, 0,
        reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream)),
        reinterpret_cast<const uint4*>(static_cast<uintptr_t>(embd_qs)),
        reinterpret_cast<const __half*>(static_cast<uintptr_t>(embd_scales)),
        vocab_size, d,
        reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(tok_ids)),
        reinterpret_cast<const DeviceStepState*>(static_cast<uintptr_t>(state_ptr)),
        imm_tok_id, indirect,
        reinterpret_cast<float*>(static_cast<uintptr_t>(out)),
        hc_count,
        reinterpret_cast<float*>(static_cast<uintptr_t>(res_hc))
    );
    return static_cast<int32_t>(cudaGetLastError());
}

void launch_lm_head_q8_0_argmax_fused(
    cudaStream_t stream,
    const uint4* w_qs,
    const __half* w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* x,
    uint32_t n_tok,
    float* partial_vals,
    uint32_t* partial_idxs,
    uint32_t* out_tokens,
    DeviceStepState* state,
    int update_state,
    unsigned int* lmh_done
) {
    if (n_tok == 0u || n_rows == 0u) return;

    const int px = (qwen4_px_flags() & 4) ? 1 : 0;
    if (n_tok == 1u) {
        static const bool lmh1_rows = getenv("LOOPY_QWEN4_LMH1_ROWS") == nullptr || getenv("LOOPY_QWEN4_LMH1_ROWS")[0] != '0';
        static const uint32_t lmh1_mult = [] {
            const char* e = getenv("LOOPY_QWEN4_LMH1_MULT");
            const int v = e ? atoi(e) : 3;
            return static_cast<uint32_t>(v < 1 ? 1 : (v > 12 ? 12 : v));
        }();
        static const int lmh1_npf = [] {
            const char* e = getenv("LOOPY_QWEN4_LMH1_NPF");
            return (e != nullptr && e[0] != '\0') ? atoi(e) : 1;
        }();
        if (px && lmh1_rows && (n_cols % 32u) == 0u && n_cols <= QWEN4_SMEM_MAX_HALFS / 2u) {
            constexpr uint32_t R = 2u;
            const Qwen4LmhRowsDevAttrs& da = qwen4_lmh_rows_dev_attrs();
            uint32_t n_groups = static_cast<uint32_t>(da.n_sm) * lmh1_mult;
            if (n_groups > 2048u) n_groups = 2048u;
            if (qwen4_wave_tune_enabled()) {
                n_groups = qwen4_wave_tune_grid(n_groups, static_cast<uint32_t>(da.n_sm));
            }
            const size_t smem_bytes = static_cast<size_t>(n_cols) * sizeof(float);
            unsigned int* fused_done = (lmh_done != nullptr && qwen4_lmh_fuse_argmax_enabled()) ? lmh_done : nullptr;
            const bool use_ldg256 = qwen4_ldg256_enabled() && qwen4_ptr32_aligned(w_qs);
            auto k1 = use_ldg256
                ? ((lmh1_npf == 0) ? qwen4_lm_head_q8_0_1tok_argmax_rows_px_stage1_kernel<R, 0u, true>
                 : (lmh1_npf == 1) ? qwen4_lm_head_q8_0_1tok_argmax_rows_px_stage1_kernel<R, 1u, true>
                 : (lmh1_npf == 2) ? qwen4_lm_head_q8_0_1tok_argmax_rows_px_stage1_kernel<R, 2u, true>
                                   : qwen4_lm_head_q8_0_1tok_argmax_rows_px_stage1_kernel<R, 4u, true>)
                : ((lmh1_npf == 0) ? qwen4_lm_head_q8_0_1tok_argmax_rows_px_stage1_kernel<R, 0u, false>
                 : (lmh1_npf == 1) ? qwen4_lm_head_q8_0_1tok_argmax_rows_px_stage1_kernel<R, 1u, false>
                 : (lmh1_npf == 2) ? qwen4_lm_head_q8_0_1tok_argmax_rows_px_stage1_kernel<R, 2u, false>
                                   : qwen4_lm_head_q8_0_1tok_argmax_rows_px_stage1_kernel<R, 4u, false>);
            loopy_launch_pdl(k1,
                n_groups, 512, smem_bytes, stream,
                w_qs, w_scales, n_rows, n_cols, x, partial_vals, partial_idxs,
                fused_done, out_tokens, state, update_state
            );
            if (fused_done == nullptr) {
                loopy_launch_pdl(qwen4_lm_head_argmax_stage2_kernel, 1, 256, 0, stream,
                    partial_vals, partial_idxs, n_groups, 1u, out_tokens, state, update_state
                );
            }
            return;
        }
        constexpr uint32_t kWarps = 8u;
        uint32_t n_groups = (n_rows + kWarps - 1u) / kWarps;
        if (n_groups > 2048u) n_groups = 2048u;
        const size_t smem_bytes = px
            ? ((n_cols <= QWEN4_SMEM_MAX_HALFS / 2u) ? (static_cast<size_t>(n_cols) * sizeof(float)) : 0u)
            : ((n_cols <= QWEN4_SMEM_MAX_HALFS) ? (static_cast<size_t>(n_cols) * sizeof(__half)) : 0u);
        loopy_launch_pdl(px ? qwen4_lm_head_q8_0_1tok_argmax_stage1_kernel<true> : qwen4_lm_head_q8_0_1tok_argmax_stage1_kernel<false>,
            n_groups, 256, smem_bytes, stream,
            w_qs, w_scales, n_rows, n_cols, x, partial_vals, partial_idxs
        );
        loopy_launch_pdl(qwen4_lm_head_argmax_stage2_kernel, 1, 256, 0, stream,
            partial_vals, partial_idxs, n_groups, 1u, out_tokens, state, update_state
        );
        return;
    }

    {
        uint32_t n_groups = 0u;
        bool stage2_done = false;
        if (qwen4_lm_head_q8_0_ntok_rows(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok,
                                          partial_vals, partial_idxs, &n_groups,
                                          lmh_done, out_tokens, state, update_state, &stage2_done)) {
            if (!stage2_done) {
                loopy_launch_pdl_if(qwen4_ntok_pdl_enabled(n_tok), qwen4_lm_head_argmax_stage2_kernel, n_tok, 256, 0, stream,
                    partial_vals, partial_idxs, n_groups, n_tok, out_tokens, state, update_state
                );
            }
            return;
        }
    }
    // Decode-identical dot kernel (one weight pass per 4 tokens). Needs x for 4 tokens in smem.
    static const bool dot_ntok = getenv("LOOPY_QWEN4_LMHEAD_NTOK_DOT") == nullptr || getenv("LOOPY_QWEN4_LMHEAD_NTOK_DOT")[0] != '0';
    const size_t x_elem = px ? sizeof(float) : sizeof(__half);
    if (dot_ntok && n_tok <= 16u && (n_cols % 32u) == 0u && static_cast<size_t>(n_cols) * 4u * x_elem <= 48u * 1024u) {
        constexpr uint32_t kWarps = 8u;
        constexpr uint32_t kTc = 4u;
        uint32_t n_groups = (n_rows + kWarps - 1u) / kWarps;
        if (n_groups > 2048u) n_groups = 2048u;
        const size_t smem_bytes = static_cast<size_t>(kTc) * n_cols * x_elem;
        loopy_launch_pdl_if(qwen4_ntok_pdl_enabled(n_tok), qwen4_lm_head_q8_0_ntok_argmax_dot_stage1_kernel<kTc>, dim3(n_groups, (n_tok + kTc - 1u) / kTc), 256, smem_bytes, stream,
            w_qs, w_scales, n_rows, n_cols, x, n_tok, partial_vals, partial_idxs, px
        );
        loopy_launch_pdl(qwen4_lm_head_argmax_stage2_kernel, n_tok, 256, 0, stream,
            partial_vals, partial_idxs, n_groups, n_tok, out_tokens, state, update_state
        );
        return;
    }

    const size_t mma_smem_bytes = static_cast<size_t>(8u) * ((n_cols >> 1) + 4u) * sizeof(uint32_t);
    if (mma_smem_bytes <= 45056u) {
        constexpr uint32_t kWarps = 4u;
        uint32_t n_groups = (n_rows + kWarps * 16u - 1u) / (kWarps * 16u);
        if (n_groups > 2048u) n_groups = 2048u;
        qwen4_lm_head_q8_0_ntok_argmax_mma_stage1_kernel<<<n_groups, kWarps * 32u, mma_smem_bytes, stream>>>(
            w_qs, w_scales, n_rows, n_cols, x, n_tok, partial_vals, partial_idxs
        );
        loopy_launch_pdl(qwen4_lm_head_argmax_stage2_kernel, n_tok, 256, 0, stream,
            partial_vals, partial_idxs, n_groups, n_tok, out_tokens, state, update_state
        );
        return;
    }

    constexpr uint32_t kWarps = 8u;
    uint32_t n_groups = (n_rows + kWarps - 1u) / kWarps;
    if (n_groups > 2048u) n_groups = 2048u;
    qwen4_lm_head_q8_0_ntok_argmax_fallback_stage1_kernel<<<n_groups, 256, 0, stream>>>(
        w_qs, w_scales, n_rows, n_cols, x, n_tok, partial_vals, partial_idxs
    );
    loopy_launch_pdl(qwen4_lm_head_argmax_stage2_kernel, n_tok, 256, 0, stream,
        partial_vals, partial_idxs, n_groups, n_tok, out_tokens, state, update_state
    );
}

void launch_qwen4_split_q8_0_bitplane4(
    cudaStream_t stream,
    const uint4* w_qs,
    const __half* w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    uint32_t* w_hi_out,
    __half* r_norm_out
) {
    if (n_rows == 0u || n_cols == 0u || (n_cols % 32u) != 0u) return;
    const uint32_t grid = (n_rows + 7u) / 8u;
    qwen4_split_q8_0_bitplane4_kernel<<<grid, 256, 0, stream>>>(
        w_qs, w_scales, n_rows, n_cols, w_hi_out, r_norm_out
    );
}

void launch_lm_head_q8_0_argmax_prune4(
    cudaStream_t stream,
    const uint4* w_qs,
    const __half* w_scales,
    const uint32_t* w_hi,
    const __half* w_r_norm,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* x,
    uint32_t n_tok,
    const uint32_t* seed_tok_ids,
    float* x_norm_tmp,
    uint32_t* lb_u32_tmp,
    float* partial_vals,
    uint32_t* partial_idxs,
    uint32_t* out_tokens,
    DeviceStepState* state,
    int update_state,
    unsigned int* lmh_done
) {
    if (n_tok == 0u || n_rows == 0u) return;
    const int px = (qwen4_px_flags() & 4) ? 1 : 0;
    if (!px || w_hi == nullptr || w_r_norm == nullptr || x_norm_tmp == nullptr || lb_u32_tmp == nullptr
        || n_cols != 2048u || n_tok > 16u || !qwen4_ptr32_aligned(w_hi)) {
        launch_lm_head_q8_0_argmax_fused(
            stream, w_qs, w_scales, n_rows, n_cols, x, n_tok,
            partial_vals, partial_idxs, out_tokens, state, update_state, lmh_done
        );
        return;
    }
    if (n_tok >= 5u) {
        const size_t need_smem = static_cast<size_t>(n_tok) * 544u * sizeof(uint2);
        if (need_smem > 48u * 1024u) {
            if (g_qwen4_batch_smem_limit.load(std::memory_order_acquire) < 0) {
                if (qwen4_is_stream_capturing(stream)) {
                    launch_lm_head_q8_0_argmax_fused(
                        stream, w_qs, w_scales, n_rows, n_cols, x, n_tok,
                        partial_vals, partial_idxs, out_tokens, state, update_state, lmh_done
                    );
                    return;
                }
                qwen4_batch_smem_init_attrs();
            }
            if (g_qwen4_batch_smem_limit.load(std::memory_order_acquire) < static_cast<int>(need_smem)) {
                launch_lm_head_q8_0_argmax_fused(
                    stream, w_qs, w_scales, n_rows, n_cols, x, n_tok,
                    partial_vals, partial_idxs, out_tokens, state, update_state, lmh_done
                );
                return;
            }
        }
    }
    const bool pdl = qwen4_ntok_pdl_enabled(n_tok);
    loopy_launch_pdl_if(
        pdl, qwen4_lm_head_q8_0_prune4_seed_kernel,
        n_tok, 256, 0, stream,
        w_qs, w_scales, n_rows, n_cols, x, n_tok, seed_tok_ids, x_norm_tmp, lb_u32_tmp
    );

    static const int p4_mult_env = [] {
        const char* e = getenv("LOOPY_QWEN4_LMH_P4_MULT");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 0;
    }();
    static const int lmh_mma_env = [] {
        const char* e = getenv("LOOPY_QWEN4_LMH_MMA");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 1;
    }();
    const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
    const bool fuse_arg = (lmh_done != nullptr && qwen4_lmh_fuse_argmax_enabled());
    auto run_prune4_window = [&](uint32_t t_off, uint32_t tc, unsigned int* win_done,
                                 float* pvals, uint32_t* pidxs, DeviceStepState* win_state, int win_upd) -> uint32_t {
        const uint32_t def_mult = (tc == 1u) ? 3u : ((tc <= 8u) ? 2u : 1u);
        const uint32_t wave_mult = (p4_mult_env > 0)
            ? qwen4_min_u32(8u, static_cast<uint32_t>(p4_mult_env))
            : def_mult;
        uint32_t n_cta = 1u;
        const float* x_sub = x + static_cast<size_t>(t_off) * n_cols;
        if (lmh_mma_env > 0 && tc >= 5u && n_cols == 2048u) {
            n_cta = qwen4_min_u32(2048u, n_sm * wave_mult);
            const size_t smem_mma = static_cast<size_t>(tc) * 1028u * sizeof(uint32_t);
            if (tc <= 8u) {
                n_cta = qwen4_min_u32(n_cta, (n_rows + 127u) / 128u);
                if (n_cta == 0u) n_cta = 1u;
                qwen4_lm_head_q8_0_ntok_prune4_mma_stage1_kernel<8u, 8u><<<n_cta, 256, smem_mma, stream>>>(
                    w_qs, w_scales, w_hi, w_r_norm, n_rows, x_sub, x_norm_tmp + t_off, lb_u32_tmp + t_off,
                    pvals, pidxs, win_done, out_tokens + t_off, win_state, win_upd, tc
                );
            } else {
                n_cta = qwen4_min_u32(n_cta, (n_rows + 255u) / 256u);
                if (n_cta == 0u) n_cta = 1u;
                qwen4_lm_head_q8_0_ntok_prune4_mma_stage1_kernel<16u, 16u><<<n_cta, 512, smem_mma, stream>>>(
                    w_qs, w_scales, w_hi, w_r_norm, n_rows, x_sub, x_norm_tmp + t_off, lb_u32_tmp + t_off,
                    pvals, pidxs, win_done, out_tokens + t_off, win_state, win_upd, tc
                );
            }
        } else {
            n_cta = qwen4_min_u32(2048u, n_sm * wave_mult);
            n_cta = qwen4_min_u32(n_cta, (n_rows + 15u) / 16u);
            if (n_cta == 0u) n_cta = 1u;
            if (tc >= 5u) {
                const size_t h2_smem = static_cast<size_t>(tc) * 544u * sizeof(uint2);
                auto kern_h2 = (tc <= 8u) ? qwen4_lm_head_q8_0_ntok_prune4_h2_stage1_kernel<8u>
                                          : qwen4_lm_head_q8_0_ntok_prune4_h2_stage1_kernel<16u>;
                loopy_launch_pdl_if(
                    pdl, kern_h2,
                    n_cta, 512, h2_smem, stream,
                    w_qs, w_scales, w_hi, w_r_norm, n_rows, x_sub, x_norm_tmp + t_off, lb_u32_tmp + t_off,
                    pvals, pidxs, win_done, out_tokens + t_off, win_state, win_upd, tc
                );
            } else {
                const size_t smem_bytes = static_cast<size_t>(tc) * 32u * 68u * sizeof(float);
                auto kern = (tc == 1u) ? qwen4_lm_head_q8_0_ntok_prune4_stage1_kernel<1u>
                          : (tc == 2u) ? qwen4_lm_head_q8_0_ntok_prune4_stage1_kernel<2u>
                          : (tc == 3u) ? qwen4_lm_head_q8_0_ntok_prune4_stage1_kernel<3u>
                                       : qwen4_lm_head_q8_0_ntok_prune4_stage1_kernel<4u>;
                loopy_launch_pdl_if(
                    pdl, kern,
                    n_cta, 512, smem_bytes, stream,
                    w_qs, w_scales, w_hi, w_r_norm, n_rows, x_sub, x_norm_tmp + t_off, lb_u32_tmp + t_off,
                    pvals, pidxs, win_done, out_tokens + t_off, win_state, win_upd, tc
                );
            }
        }
        if (win_done == nullptr) {
            loopy_launch_pdl_if(
                pdl, qwen4_lm_head_argmax_stage2_kernel,
                tc, 256, 0, stream,
                pvals, pidxs, n_cta, tc, out_tokens + t_off, win_state, win_upd
            );
        }
        return n_cta;
    };

    run_prune4_window(0u, n_tok, fuse_arg ? lmh_done : nullptr, partial_vals, partial_idxs, state, update_state);
}

void launch_lm_head_q8_0_logits(
    cudaStream_t stream,
    const uint4* w_qs,
    const __half* w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* x,
    uint32_t n_tok,
    float* logits
) {
    if (n_tok == 0u || n_rows == 0u) return;
    if (n_tok > 16u && !qwen4_is_stream_capturing(stream)) {
        if (qwen4_try_dense_cublas_prefill(
                stream, LOOPY_QTYPE_Q8_0, w_qs, w_scales, nullptr, nullptr,
                n_rows, n_cols, x, n_tok, logits)) {
            return;
        }
    }
    dim3 grid((n_rows + 7u) / 8u, n_tok);
    const int px = (qwen4_px_flags() & 4) ? 1 : 0;
    const size_t smem_bytes = px
        ? ((n_cols <= QWEN4_SMEM_MAX_HALFS / 2u) ? (static_cast<size_t>(n_cols) * sizeof(float)) : 0u)
        : ((n_cols <= QWEN4_SMEM_MAX_HALFS) ? (static_cast<size_t>(n_cols) * sizeof(__half)) : 0u);
    qwen4_lm_head_q8_0_logits_kernel<<<grid, 256, smem_bytes, stream>>>(
        w_qs, w_scales, n_rows, n_cols, x, n_tok, logits, px
    );
}

void launch_q8_0_gemm_packed(
    cudaStream_t stream,
    const uint4* w_qs,
    const __half* w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* x,
    uint32_t n_tok,
    float* out
) {
    if (n_tok == 0u || n_rows == 0u || n_cols == 0u) return;
    if (n_tok > 16u && !qwen4_is_stream_capturing(stream)) {
        if (qwen4_try_dense_cublas_prefill(
                stream, LOOPY_QTYPE_Q8_0, w_qs, w_scales, nullptr, nullptr,
                n_rows, n_cols, x, n_tok, out)) {
            return;
        }
    }

    const uint32_t n_blocks = n_cols / 32u;
    if (n_tok == 1u) {
        const int px = (qwen4_px_flags() & 1) ? 1 : 0;
        const Qwen4Q8Gemv1Route route = qwen4_q8_0_gemv1_route(n_rows, n_cols, px);
        if (route == QWEN4_Q8_GEMV1_SMALL_M) {
            if (qwen4_hclo_splitk_enabled() && px && n_cols >= 4096u && (n_cols % 2048u) == 0u) {
                loopy_launch_pdl(qwen4_gemm_q8_0_ntok_splitk2_px_kernel<1u>, dim3(n_rows, 2u), 128, 0, stream,
                    w_qs, w_scales, n_rows, n_cols, x, 1u, out
                );
                return;
            }
            loopy_launch_pdl(qwen4_gemv_pf_enabled() ? qwen4_gemv_q8_0_1tok_small_m_kernel<true> : qwen4_gemv_q8_0_1tok_small_m_kernel<false>, n_rows, 256, 0, stream,
                w_qs, w_scales, n_rows, n_cols, x, out, px
            );
            return;
        }
        const size_t smem_bytes = px
            ? ((n_cols <= QWEN4_SMEM_MAX_HALFS / 2u) ? (static_cast<size_t>(n_cols) * sizeof(float)) : 0u)
            : ((n_cols <= QWEN4_SMEM_MAX_HALFS) ? (static_cast<size_t>(n_cols) * sizeof(__half)) : 0u);
        // The px choice is a template argument so the f16 path carries no PX branches.
        auto pick = [px](auto k0, auto k1) { return px ? k1 : k0; };
        if (route == QWEN4_Q8_GEMV1_LANE4) {
            constexpr uint32_t kThreads = 128u;
            const uint32_t rows_per_cta = kThreads / 4u;
            auto kern = qwen4_gemv_pf_enabled()
                ? pick(qwen4_gemv_q8_0_1tok_kernel<4u, QWEN4_GEMV_PF_ITERS, false>, qwen4_gemv_q8_0_1tok_kernel<4u, QWEN4_GEMV_PF_ITERS, true>)
                : pick(qwen4_gemv_q8_0_1tok_kernel<4u, 0u, false>, qwen4_gemv_q8_0_1tok_kernel<4u, 0u, true>);
            loopy_launch_pdl(kern, (n_rows + rows_per_cta - 1u) / rows_per_cta, kThreads, smem_bytes, stream,
                w_qs, w_scales, n_rows, n_cols, x, out
            );
        } else if (route == QWEN4_Q8_GEMV1_LANE16) {
            constexpr uint32_t kThreads = 128u;
            const uint32_t rows_per_cta = kThreads / 16u;
            auto kern = qwen4_gemv_pf_enabled()
                ? pick(qwen4_gemv_q8_0_1tok_kernel<16u, QWEN4_GEMV_PF_ITERS, false>, qwen4_gemv_q8_0_1tok_kernel<16u, QWEN4_GEMV_PF_ITERS, true>)
                : pick(qwen4_gemv_q8_0_1tok_kernel<16u, 0u, false>, qwen4_gemv_q8_0_1tok_kernel<16u, 0u, true>);
            loopy_launch_pdl(kern, (n_rows + rows_per_cta - 1u) / rows_per_cta, kThreads, smem_bytes, stream,
                w_qs, w_scales, n_rows, n_cols, x, out
            );
        } else {
            const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
            uint32_t threads = (n_rows <= 4096u) ? 128u : ((n_rows == 9216u) ? 192u : 256u);
            if (qwen4_wave_tune_enabled() && smem_bytes > 0u && n_rows == 4096u) {
                threads = 256u;
            }
            const uint32_t rows_per_cta = threads / 32u;
            uint32_t grid = (n_rows + rows_per_cta - 1u) / rows_per_cta;
            if (smem_bytes > 0u && n_rows > 4096u) {
                grid = qwen4_min_u32(grid, n_sm * 3u);
            }
            if (qwen4_wave_tune_enabled()) {
                grid = qwen4_wave_tune_grid(grid, n_sm);
            }
            const int pfm = qwen4_gemv_pf_mode();
            const bool use_ldg256 = qwen4_ldg256_enabled() && qwen4_ptr32_aligned(w_qs);
            auto kern = use_ldg256
                ? ((pfm == 2 || (pfm == 3 && n_blocks > 64u))
                    ? pick(qwen4_gemv_q8_0_1tok_kernel<32u, 16u, false, true>, qwen4_gemv_q8_0_1tok_kernel<32u, 16u, true, true>)
                    : (pfm != 0
                        ? pick(qwen4_gemv_q8_0_1tok_kernel<32u, QWEN4_GEMV_PF_ITERS, false, true>, qwen4_gemv_q8_0_1tok_kernel<32u, QWEN4_GEMV_PF_ITERS, true, true>)
                        : pick(qwen4_gemv_q8_0_1tok_kernel<32u, 0u, false, true>, qwen4_gemv_q8_0_1tok_kernel<32u, 0u, true, true>)))
                : ((pfm == 2 || (pfm == 3 && n_blocks > 64u))
                    ? pick(qwen4_gemv_q8_0_1tok_kernel<32u, 16u, false, false>, qwen4_gemv_q8_0_1tok_kernel<32u, 16u, true, false>)
                    : (pfm != 0
                        ? pick(qwen4_gemv_q8_0_1tok_kernel<32u, QWEN4_GEMV_PF_ITERS, false, false>, qwen4_gemv_q8_0_1tok_kernel<32u, QWEN4_GEMV_PF_ITERS, true, false>)
                        : pick(qwen4_gemv_q8_0_1tok_kernel<32u, 0u, false, false>, qwen4_gemv_q8_0_1tok_kernel<32u, 0u, true, false>)));
            loopy_launch_pdl(kern, grid, threads, smem_bytes, stream,
                w_qs, w_scales, n_rows, n_cols, x, out
            );
        }
        return;
    }

    // 2..16 tokens: bit-exact with the 1-token GEMV by default, so MTP verify matches Off.
    // The batched engine keeps it on too (LOOPY_QWEN4_BATCH_EXACT, default on, so every slot
    // matches single-stream Off); with LOOPY_QWEN4_BATCH_EXACT=0 it turns this off per thread
    // and uses the tensor-core kernel below.
    // LOOPY_QWEN4_NTOK_EXACT=0 turns it off everywhere.
    static const bool exact = getenv("LOOPY_QWEN4_NTOK_EXACT") == nullptr || getenv("LOOPY_QWEN4_NTOK_EXACT")[0] != '0';
    if (exact && g_qwen4_ntok_exact && n_tok <= 16u) {
        qwen4_launch_q8_0_ntok_exact(stream, w_qs, w_scales, n_rows, n_cols, x, n_tok, out);
        return;
    }

    // n_tok = 2..16 (or >16 during capture): Hardware Tensor Core mma.m16n8k16 (100% CUDA-Graph-safe!).
    const uint32_t grid_rows = (n_rows + 15u) / 16u;
    for (uint32_t t_off = 0u; t_off < n_tok; t_off += 16u) {
        const uint32_t tc = qwen4_min_u32(16u, n_tok - t_off);
        const float* xt = x + static_cast<size_t>(t_off) * n_cols;
        float* ot = out + static_cast<size_t>(t_off) * n_rows;
        static const bool v2 = getenv("LOOPY_QWEN4_NTOK_V2") == nullptr || getenv("LOOPY_QWEN4_NTOK_V2")[0] != '0';
        if (v2 && (n_cols % 64u) == 0u) {
            if (tc <= 8u) {
                qwen4_gemm_q8_0_ntok_v2_kernel<1><<<grid_rows, 128, 0, stream>>>(
                    w_qs, w_scales, n_rows, n_cols, xt, tc, ot
                );
            } else {
                qwen4_gemm_q8_0_ntok_v2_kernel<2><<<grid_rows, 128, 0, stream>>>(
                    w_qs, w_scales, n_rows, n_cols, xt, tc, ot
                );
            }
            static const bool check = getenv("LOOPY_QWEN4_NTOK_CHECK") != nullptr;
            if (check && !qwen4_is_stream_capturing(stream)) {
                // Debug: compare against the previous 2..16-token kernel.
                const size_t n_out = static_cast<size_t>(tc) * n_rows;
                float* ref = nullptr;
                cudaMalloc(&ref, n_out * sizeof(float));
                if (tc <= 8u) {
                    qwen4_gemm_q8_0_mma_kernel<1><<<grid_rows, 128, 0, stream>>>(w_qs, w_scales, n_rows, n_cols, xt, tc, ref);
                } else {
                    qwen4_gemm_q8_0_mma_kernel<2><<<grid_rows, 128, 0, stream>>>(w_qs, w_scales, n_rows, n_cols, xt, tc, ref);
                }
                std::vector<float> a(n_out), b(n_out);
                cudaMemcpyAsync(a.data(), ot, n_out * 4, cudaMemcpyDeviceToHost, stream);
                cudaMemcpyAsync(b.data(), ref, n_out * 4, cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);
                double se = 0.0, sr = 0.0, md = 0.0;
                for (size_t i = 0; i < n_out; ++i) {
                    se += (a[i] - b[i]) * (a[i] - b[i]);
                    sr += b[i] * b[i];
                    md = fmax(md, fabs(a[i] - b[i]));
                }
                fprintf(stderr, "[ntok-check] rows=%u K=%u tok=%u max|diff|=%.3g rel_rms=%.3e\n",
                        n_rows, n_cols, tc, md, sr > 0 ? sqrt(se / sr) : 0.0);
                cudaFree(ref);
            }
            continue;
        }
        if (tc <= 8u) {
            qwen4_gemm_q8_0_mma_kernel<1><<<grid_rows, 128, 0, stream>>>(
                w_qs, w_scales, n_rows, n_cols, xt, tc, ot
            );
        } else {
            qwen4_gemm_q8_0_mma_kernel<2><<<grid_rows, 128, 0, stream>>>(
                w_qs, w_scales, n_rows, n_cols, xt, tc, ot
            );
        }
    }
}

void launch_q4_k_gemm_packed(
    cudaStream_t stream,
    const uint4* w_qs,
    const uint32_t* w_scales,
    const __half2* w_dm,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* x,
    uint32_t n_tok,
    float* out
) {
    if (n_tok == 0u || n_rows == 0u || n_cols == 0u) return;
    if (n_tok > 16u && !qwen4_is_stream_capturing(stream)) {
        if (qwen4_try_dense_cublas_prefill(
                stream, LOOPY_QTYPE_Q4_K, w_qs, w_scales, w_dm, nullptr,
                n_rows, n_cols, x, n_tok, out)) {
            return;
        }
    }
    const uint32_t n_warps = (n_rows <= 4096u) ? 4u : 8u;
    const uint32_t n_tiles = (n_tok + 7u) / 8u;
    const uint32_t tc_max = qwen4_min_u32(8u, n_tok);
    const uint32_t tb_max = qwen4_min_u32(QWEN4_KTILE_QK_BLKS, n_cols / 256u);
    const size_t smem_bytes = static_cast<size_t>(tc_max) * tb_max * 256u * sizeof(__half);
    qwen4_gemm_q4_k_ntok_kernel<<<dim3((n_rows + n_warps - 1u) / n_warps, n_tiles), n_warps * 32u, smem_bytes, stream>>>(
        w_qs, w_scales, w_dm, n_rows, n_cols, x, n_tok, out
    );
}

void launch_q6_k_gemm_packed(
    cudaStream_t stream,
    CudaPackedQ6KViewD w,
    const float* x,
    uint32_t n_tok,
    float* out
) {
    if (n_tok == 0u || w.n_rows == 0u || w.n_cols == 0u) return;
    if (n_tok > 16u && !qwen4_is_stream_capturing(stream)) {
        if (qwen4_try_dense_cublas_prefill(
                stream, LOOPY_QTYPE_Q6_K, w.ql, w.qh, w.scales, w.d,
                w.n_rows, w.n_cols, x, n_tok, out)) {
            return;
        }
    }
    const uint32_t n_warps = (w.n_rows <= 4096u) ? 4u : 8u;
    const uint32_t n_tiles = (n_tok + 7u) / 8u;
    const uint32_t tc_max = qwen4_min_u32(8u, n_tok);
    const uint32_t tb_max = qwen4_min_u32(QWEN4_KTILE_QK_BLKS, w.n_cols / 256u);
    const size_t smem_bytes = static_cast<size_t>(tc_max) * tb_max * 256u * sizeof(__half);
    qwen4_gemm_q6_k_ntok_kernel<<<dim3((w.n_rows + n_warps - 1u) / n_warps, n_tiles), n_warps * 32u, smem_bytes, stream>>>(
        w, x, n_tok, out
    );
}

void launch_bf16_gemm(
    cudaStream_t stream,
    const uint16_t* w_bf16,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* x,
    uint32_t n_tok,
    float* out
) {
    if (n_tok == 0u || n_rows == 0u || n_cols == 0u) return;
    if (n_tok > 16u && !qwen4_is_stream_capturing(stream)) {
        if (qwen4_try_dense_cublas_prefill(
                stream, LOOPY_QTYPE_BF16, w_bf16, nullptr, nullptr, nullptr,
                n_rows, n_cols, x, n_tok, out)) {
            return;
        }
    }
    if ((n_cols & 7u) != 0u) {
        const uint32_t n_warps = (n_rows <= 128u) ? 1u : 4u;
        qwen4_gemm_bf16_scalar_kernel<<<dim3((n_rows + n_warps - 1u) / n_warps, n_tok), n_warps * 32u, 0, stream>>>(
            w_bf16, n_rows, n_cols, x, n_tok, out
        );
        return;
    }
    if (n_tok == 1u && n_rows <= 512u && n_cols >= 512u) {
        loopy_launch_pdl(qwen4_gemv_pf_enabled() ? qwen4_gemv_bf16_1tok_small_m_kernel<true> : qwen4_gemv_bf16_1tok_small_m_kernel<false>, n_rows, 256, 0, stream,
            w_bf16, n_rows, n_cols, x, out
        );
        return;
    }
    if (n_tok <= 16u && n_rows <= 512u && n_cols >= 512u) {
        if (n_tok <= 4u) {
            loopy_launch_pdl(qwen4_gemm_bf16_ntok_small_m_kernel<4u>, dim3(n_rows, 1u), 256, 0, stream,
                w_bf16, n_rows, n_cols, x, n_tok, out);
        } else {
            loopy_launch_pdl(qwen4_gemm_bf16_ntok_small_m_kernel<8u>, dim3(n_rows, (n_tok + 7u) / 8u), 256, 0, stream,
                w_bf16, n_rows, n_cols, x, n_tok, out);
        }
        return;
    }

    const uint32_t n_tiles = (n_tok + 7u) / 8u;
    const uint32_t tc_max = qwen4_min_u32(8u, n_tok);
    const uint32_t tile_cols = qwen4_min_u32(QWEN4_KTILE_FLOATS, n_cols);
    const size_t smem_bytes = static_cast<size_t>(tc_max) * tile_cols * sizeof(float);
    if (n_cols <= 256u) {
        constexpr uint32_t kThreads = 128u;
        const uint32_t rows_per_cta = kThreads / 8u;
        loopy_launch_pdl(qwen4_gemm_bf16_vec8_ntok_kernel<8u>, dim3((n_rows + rows_per_cta - 1u) / rows_per_cta, n_tiles), kThreads, smem_bytes, stream,
            w_bf16, n_rows, n_cols, x, n_tok, out
        );
    } else {
        const uint32_t threads = (n_rows <= 512u) ? 128u : 256u;
        const uint32_t rows_per_cta = threads / 32u;
        loopy_launch_pdl(qwen4_gemm_bf16_vec8_ntok_kernel<32u>, dim3((n_rows + rows_per_cta - 1u) / rows_per_cta, n_tiles), threads, smem_bytes, stream,
            w_bf16, n_rows, n_cols, x, n_tok, out
        );
    }
}

void launch_f32_gemm(
    cudaStream_t stream,
    const float* w_f32,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* x,
    uint32_t n_tok,
    float* out
) {
    if (n_tok == 0u || n_rows == 0u || n_cols == 0u) return;
    if (n_tok > 16u && !qwen4_is_stream_capturing(stream)) {
        if (qwen4_try_dense_cublas_prefill(
                stream, LOOPY_QTYPE_F32, w_f32, nullptr, nullptr, nullptr,
                n_rows, n_cols, x, n_tok, out)) {
            return;
        }
    }
    if (n_tok == 1u && qwen4_f32_gemv1_small_m(n_rows, n_cols)) {
        loopy_launch_pdl(qwen4_gemv_pf_enabled() ? qwen4_gemv_f32_1tok_small_m_kernel<true> : qwen4_gemv_f32_1tok_small_m_kernel<false>, n_rows, 256, 0, stream,
            w_f32, n_rows, n_cols, x, out
        );
        return;
    }
    if (n_tok <= 16u && n_rows <= 512u && n_cols >= 512u && (n_cols & 3u) == 0u) {
        loopy_launch_pdl(qwen4_gemm_f32_ntok_small_m_kernel<8>, dim3(n_rows, (n_tok + 7u) / 8u), 256, 0, stream,
            w_f32, n_rows, n_cols, x, n_tok, out
        );
        return;
    }
    const uint32_t n_warps = (n_rows <= 128u) ? 1u : ((n_rows <= 512u) ? 2u : 4u);
    const uint32_t n_tiles = (n_tok + 7u) / 8u;
    const uint32_t tc_max = qwen4_min_u32(8u, n_tok);
    const uint32_t tile_cols = qwen4_min_u32(QWEN4_KTILE_FLOATS, n_cols);
    const size_t smem_bytes = ((n_cols & 3u) == 0u)
        ? (static_cast<size_t>(tc_max) * tile_cols * sizeof(float))
        : 0u;
    qwen4_gemm_f32_ntok_kernel<<<dim3((n_rows + n_warps - 1u) / n_warps, n_tiles), n_warps * 32u, smem_bytes, stream>>>(
        w_f32, n_rows, n_cols, x, n_tok, out
    );
}

void launch_qwen4_moe_routed_forward(
    cudaStream_t stream,
    const int32_t* topk_experts,
    const float* topk_weights,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* x,
    int gate_qtype, const void* gate_p0, const void* gate_p1, const void* gate_p2, const void* gate_p3,
    int up_qtype,   const void* up_p0,   const void* up_p1,   const void* up_p2,   const void* up_p3,
    int down_qtype, const void* down_p0, const void* down_p1, const void* down_p2, const void* down_p3,
    void* plan_buf,
    float* slot_inter,
    float* slot_out,
    float* moe_out
) {
    if (n_tok == 0u || top_k == 0u || d == 0u || moe_ff == 0u) return;

    // Direct 1..16-token MoE path: bypasses Qwen4MoePlan, slot_out global roundtrip, and scatter_reduce!
    // Keeps Off (n_tok=1), MTP verify (n_tok=2..8), Suffix and Batch-2..16 bit-identical.
    if (n_tok <= 16u && d <= QWEN4_SMEM_MAX_HALFS && static_cast<size_t>(top_k) * moe_ff <= QWEN4_SMEM_MAX_HALFS) {
        const int px = ((qwen4_px_flags() & 2) && d <= QWEN4_SMEM_MAX_HALFS / 2u
                        && static_cast<size_t>(top_k) * moe_ff <= QWEN4_SMEM_MAX_HALFS / 2u) ? 1 : 0;
        const size_t x_elem = px ? sizeof(float) : sizeof(__half);
        const size_t gu_smem = static_cast<size_t>(d) * x_elem;
        const uint32_t rows = qwen4_moe_direct_rows(n_tok);
        const int q4k_dir = qwen4_moe_q4k_direct_mode();
        const bool ldg256 = px && qwen4_ldg256_enabled()
            && gate_qtype == LOOPY_QTYPE_Q4_K && up_qtype == LOOPY_QTYPE_Q4_K
            && d == 2048u && qwen4_ptr32_aligned(gate_p0) && qwen4_ptr32_aligned(up_p0);
        const bool direct_gu = px && ((q4k_dir & 1) != 0)
            && gate_qtype == LOOPY_QTYPE_Q4_K && up_qtype == LOOPY_QTYPE_Q4_K
            && d == 2048u && qwen4_ptr32_aligned(gate_p0) && qwen4_ptr32_aligned(up_p0);
        const bool direct_dn = px && ((q4k_dir & 2) != 0)
            && down_qtype == LOOPY_QTYPE_Q4_K && top_k == 8u && moe_ff == 512u
            && qwen4_ptr32_aligned(down_p0);
        loopy_launch_pdl(qwen4_moe_gate_up_kernel_for(px, ldg256, direct_gu), dim3((moe_ff + rows - 1u) / rows, top_k, n_tok), rows * 32u, gu_smem, stream,
            topk_experts, n_tok, top_k, n_experts, d, moe_ff, x,
            gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
            up_qtype, up_p0, up_p1, up_p2, up_p3,
            slot_inter,
            0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr
        );
        const size_t dn_smem = static_cast<size_t>(top_k) * moe_ff * x_elem;
        auto dn_routed_k = px
            ? (direct_dn ? qwen4_moe_1tok_down_reduce_kernel<true, false, false, true>
                         : qwen4_moe_1tok_down_reduce_kernel<true, false, false, false>)
            : qwen4_moe_1tok_down_reduce_kernel<false, false, false, false>;
        loopy_launch_pdl(dn_routed_k, dim3((d + rows - 1u) / rows, n_tok), rows * 64u, dn_smem, stream,
            topk_experts, topk_weights, n_tok, top_k, n_experts, d, moe_ff, slot_inter,
            down_qtype, down_p0, down_p1, down_p2, down_p3,
            moe_out,
            0, nullptr, nullptr, nullptr
        );
        return;
    }

    const uint32_t max_chunk_tok = (top_k > 0u) ? (QWEN4_MOE_MAX_PAIRS / top_k) : n_tok;
    const uint32_t chunk_cap = (max_chunk_tok > 0u) ? max_chunk_tok : 1u;
    Qwen4MoePlan* plan = reinterpret_cast<Qwen4MoePlan*>(plan_buf);
    const bool capturing = qwen4_is_stream_capturing(stream);

    for (uint32_t t_off = 0u; t_off < n_tok; t_off += chunk_cap) {
        const uint32_t tc_tok = qwen4_min_u32(chunk_cap, n_tok - t_off);
        const int32_t* t_exp = topk_experts + static_cast<size_t>(t_off) * top_k;
        const float* t_w = topk_weights + static_cast<size_t>(t_off) * top_k;
        const float* t_x = x + static_cast<size_t>(t_off) * d;
        float* t_out = moe_out + static_cast<size_t>(t_off) * d;

        if (tc_tok > 16u && !capturing) {
            if (qwen4_try_moe_mmq_prefill(
                    stream, t_exp, t_w, tc_tok, top_k, n_experts, d, moe_ff, t_x,
                    gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
                    up_qtype, up_p0, up_p1, up_p2, up_p3,
                    down_qtype, down_p0, down_p1, down_p2, down_p3,
                    plan, slot_out, t_out)) {
                continue;
            }
            if (qwen4_try_moe_cublas_prefill(
                    stream, t_exp, t_w, tc_tok, top_k, n_experts, d, moe_ff, t_x,
                    gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
                    up_qtype, up_p0, up_p1, up_p2, up_p3,
                    down_qtype, down_p0, down_p1, down_p2, down_p3,
                    plan, slot_out, t_out)) {
                continue;
            }
        }

        qwen4_moe_build_plan_kernel<<<1, 256, 0, stream>>>(
            t_exp, t_w, tc_tok, top_k, n_experts, plan
        );

        // Tight upper bound on active experts: at most min(n_experts, tc_tok * top_k, 256)!
        // Cuts empty CTA launches by 8x on MTP-4 and 4x on Batch-8!
        const uint32_t max_e = qwen4_min_u32(
            n_experts, qwen4_min_u32(tc_tok * top_k, QWEN4_MOE_MAX_EXPERTS)
        );
        const uint32_t max_pairs_per_tile = qwen4_min_u32(8u, tc_tok * top_k);

        const uint32_t gu_tile_cols = qwen4_min_u32(QWEN4_KTILE_FLOATS, d);
        const size_t gu_smem = static_cast<size_t>(max_pairs_per_tile) * gu_tile_cols * sizeof(__half);
        qwen4_moe_ntok_gate_up_swiglu_kernel<<<dim3((moe_ff + 3u) / 4u, max_e), 128, gu_smem, stream>>>(
            plan, d, moe_ff, t_x,
            gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
            up_qtype, up_p0, up_p1, up_p2, up_p3,
            slot_inter
        );

        const uint32_t dn_tile_cols = qwen4_min_u32(QWEN4_KTILE_FLOATS, moe_ff);
        const size_t dn_smem = static_cast<size_t>(max_pairs_per_tile) * dn_tile_cols * sizeof(__half);
        qwen4_moe_ntok_down_kernel<<<dim3((d + 7u) / 8u, max_e), 256, dn_smem, stream>>>(
            plan, d, moe_ff, slot_inter,
            down_qtype, down_p0, down_p1, down_p2, down_p3,
            slot_out
        );

        const uint32_t red_gx = ((d & 3u) == 0u) ? ((d / 4u + 255u) / 256u) : ((d + 255u) / 256u);
        qwen4_moe_scatter_reduce_kernel<<<dim3(red_gx, tc_tok), 256, 0, stream>>>(
            t_exp, t_w, slot_out, tc_tok, top_k, n_experts, d, t_out
        );
    }
}

} // extern "C"

struct alignas(16) Qwen4MoeDedupPlan {
    uint32_t n_unique;
    int32_t exp_id[32];
    uint8_t tok_mask[32];
    uint8_t tok_slot_mask[32][4];
};

__global__ void __launch_bounds__(32) qwen4_moe_d4_dedup_prep_kernel(
    const int32_t* __restrict__ topk_experts,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t n_experts,
    Qwen4MoeDedupPlan* __restrict__ plan
) {
    LOOPY_PDL_ENTRY();
    __shared__ int32_t s_e[32];
    __shared__ int32_t s_u_exp[32];
    __shared__ uint8_t s_u_tmask[32];
    __shared__ uint8_t s_u_smask[32][4];
    __shared__ uint32_t s_nu;
    const uint32_t total = n_tok * top_k;
    const uint32_t tid = threadIdx.x;
    int32_t e = -1;
    if (tid < total && tid < 32u) {
        e = loopy_ld_act(&topk_experts[tid]);
        if (e < 0 || static_cast<uint32_t>(e) >= n_experts) e = -1;
    }
    s_e[tid] = e;
    s_u_exp[tid] = -1;
    s_u_tmask[tid] = 0u;
    s_u_smask[tid][0] = 0u;
    s_u_smask[tid][1] = 0u;
    s_u_smask[tid][2] = 0u;
    s_u_smask[tid][3] = 0u;
    __syncwarp();
    if (tid == 0u) {
        uint32_t nu = 0u;
        for (uint32_t t = 0u; t < n_tok; ++t) {
            for (uint32_t s = 0u; s < top_k; ++s) {
                const int32_t val = s_e[t * top_k + s];
                if (val < 0) continue;
                uint32_t found = nu;
                for (uint32_t u = 0u; u < nu; ++u) {
                    if (s_u_exp[u] == val) {
                        found = u;
                        break;
                    }
                }
                if (found == nu) {
                    s_u_exp[nu] = val;
                    nu++;
                }
                s_u_tmask[found] |= static_cast<uint8_t>(1u << t);
                s_u_smask[found][t] |= static_cast<uint8_t>(1u << s);
            }
        }
        s_nu = nu;
        plan->n_unique = nu;
    }
    __syncwarp();
    if (tid < s_nu) {
        plan->exp_id[tid] = s_u_exp[tid];
        plan->tok_mask[tid] = s_u_tmask[tid];
        plan->tok_slot_mask[tid][0] = s_u_smask[tid][0];
        plan->tok_slot_mask[tid][1] = s_u_smask[tid][1];
        plan->tok_slot_mask[tid][2] = s_u_smask[tid][2];
        plan->tok_slot_mask[tid][3] = s_u_smask[tid][3];
    }
}

template <uint32_t T>
__global__ void __launch_bounds__(128, 8) qwen4_moe_d4_gate_up_swiglu_px_kernel(
    const Qwen4MoeDedupPlan* __restrict__ plan,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* __restrict__ x,
    int gate_qtype, const void* gate_p0, const void* gate_p1, const void* gate_p2, const void* gate_p3,
    int up_qtype,   const void* up_p0,   const void* up_p1,   const void* up_p2,   const void* up_p3,
    float* __restrict__ slot_inter,
    const void* sh_g_p0, const void* sh_g_p1, const void* sh_u_p0, const void* sh_u_p1,
    const float* __restrict__ sh_gate_inp,
    float* __restrict__ sh_gate_out
) {
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_red[8];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t r = blockIdx.x * 4u + warp;
    const uint32_t slots = top_k + 1u;

    uint2 pre_gq = make_uint2(0u, 0u), pre_uq = make_uint2(0u, 0u);
    __half pre_gs = __float2half(0.0f), pre_us = __float2half(0.0f);
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;
    const uint32_t nb_q8 = d >> 5;
    if (blockIdx.y == 0u && r < moe_ff && blk_lane < nb_q8) {
        const size_t row_blk = static_cast<size_t>(r) * nb_q8;
        const uint2* g_qs = reinterpret_cast<const uint2*>(sh_g_p0) + row_blk * 4u;
        const __half* g_sc = reinterpret_cast<const __half*>(sh_g_p1) + row_blk;
        const uint2* u_qs = reinterpret_cast<const uint2*>(sh_u_p0) + row_blk * 4u;
        const __half* u_sc = reinterpret_cast<const __half*>(sh_u_p1) + row_blk;
        pre_gq = __ldg(&g_qs[blk_lane * 4u + sub]);
        pre_gs = __ldg(&g_sc[blk_lane]);
        pre_uq = __ldg(&u_qs[blk_lane * 4u + sub]);
        pre_us = __ldg(&u_sc[blk_lane]);
    }
    LOOPY_PDL_ENTRY();

    const uint32_t d4 = d >> 2;
    if (blockIdx.y == 0u) {
#pragma unroll
        for (uint32_t t = 0u; t < T; ++t) {
            const float4* gx = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * d);
            float4* sx4 = reinterpret_cast<float4*>(qwen4_smem_f32 + static_cast<size_t>(t) * d);
            for (uint32_t i = threadIdx.x; i < d4; i += 128u) {
                sx4[i] = loopy_ld_act(&gx[i]);
            }
        }
        __syncthreads();
        if (blockIdx.x == 0u) {
            if (sh_gate_inp != nullptr) {
#pragma unroll
                for (uint32_t t = 0u; t < T; ++t) {
                    const float* xt = x + static_cast<size_t>(t) * d;
                    float gdot = 0.0f;
                    for (uint32_t i = threadIdx.x; i < d; i += 128u) {
                        gdot = fmaf(__ldg(&sh_gate_inp[i]), loopy_ld_act(&xt[i]), gdot);
                    }
                    gdot = block_reduce_sum(gdot, s_red);
                    if (threadIdx.x == 0u) {
                        sh_gate_out[t] = qwen4_sigmoid_f32(gdot);
                    }
                    if (t + 1u < T) __syncthreads();
                }
            } else if (threadIdx.x == 0u) {
#pragma unroll
                for (uint32_t t = 0u; t < T; ++t) {
                    sh_gate_out[t] = 1.0f;
                }
            }
        }
        if (r >= moe_ff) return;

        const size_t row_blk = static_cast<size_t>(r) * nb_q8;
        const uint2* g_qs = reinterpret_cast<const uint2*>(sh_g_p0) + row_blk * 4u;
        const __half* g_sc = reinterpret_cast<const __half*>(sh_g_p1) + row_blk;
        const uint2* u_qs = reinterpret_cast<const uint2*>(sh_u_p0) + row_blk * 4u;
        const __half* u_sc = reinterpret_cast<const __half*>(sh_u_p1) + row_blk;

        float ag[T], au[T];
#pragma unroll
        for (uint32_t t = 0u; t < T; ++t) {
            ag[t] = 0.0f;
            au[t] = 0.0f;
        }
        for (uint32_t b = blk_lane; b < nb_q8; b += 8u) {
            const uint32_t idx8 = b * 4u + sub;
            const bool first_b = (b == blk_lane);
            float wg[8], wu[8];
            qwen4_px_w8(first_b ? pre_gq : __ldg(&g_qs[idx8]), wg);
            const float dsg = __half2float(first_b ? pre_gs : __ldg(&g_sc[b]));
            qwen4_px_w8(first_b ? pre_uq : __ldg(&u_qs[idx8]), wu);
            const float dsu = __half2float(first_b ? pre_us : __ldg(&u_sc[b]));
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) {
                const float4* sx4 = reinterpret_cast<const float4*>(qwen4_smem_f32 + static_cast<size_t>(t) * d);
                const float4 x0 = sx4[idx8 * 2u];
                const float4 x1 = sx4[idx8 * 2u + 1u];
                ag[t] = fmaf(dsg, qwen4_px_dot8_w(wg, x0, x1), ag[t]);
                au[t] = fmaf(dsu, qwen4_px_dot8_w(wu, x0, x1), au[t]);
            }
        }
#pragma unroll
        for (uint32_t t = 0u; t < T; ++t) {
            const float gv = warp_reduce_sum(ag[t]);
            const float uv = warp_reduce_sum(au[t]);
            if (lane == 0u) {
                slot_inter[(static_cast<size_t>(t) * slots + top_k) * moe_ff + r] =
                    qwen4_silu_f32(gv) * uv;
            }
        }
        return;
    }

    const uint32_t u = blockIdx.y - 1u;
    const uint32_t nu = loopy_ld_act(&plan->n_unique);
    if (u >= nu) return;
    const int32_t exp_id = loopy_ld_act(&plan->exp_id[u]);
    if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) return;
    const uint8_t mask = loopy_ld_act(&plan->tok_mask[u]);
    if (mask == 0u) return;

#pragma unroll
    for (uint32_t t = 0u; t < T; ++t) {
        if ((mask >> t) & 1u) {
            const float4* gx = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * d);
            float4* sx4 = reinterpret_cast<float4*>(qwen4_smem_f32 + static_cast<size_t>(t) * d);
            for (uint32_t i = threadIdx.x; i < d4; i += 128u) {
                sx4[i] = loopy_ld_act(&gx[i]);
            }
        }
    }
    __syncthreads();
    if (r >= moe_ff) return;

    const size_t exp_row = static_cast<size_t>(exp_id) * moe_ff + r;
    float g_acc[T], u_acc[T];
#pragma unroll
    for (uint32_t t = 0u; t < T; ++t) {
        g_acc[t] = 0.0f;
        u_acc[t] = 0.0f;
    }

    if (gate_qtype == LOOPY_QTYPE_Q4_K && up_qtype == LOOPY_QTYPE_Q4_K
        && d == 2048u && qwen4_ptr32_aligned(gate_p0) && qwen4_ptr32_aligned(up_p0)) {
        const uint32_t src_b = lane >> 2;
        const uint32_t src_g = lane & 3u;
        const size_t row_blk = exp_row * 8u;
        float lsum[T], hsum[T];
#pragma unroll
        for (uint32_t t = 0u; t < T; ++t) {
            lsum[t] = 0.0f;
            hsum[t] = 0.0f;
        }
        {
            const uint4* g_qs = reinterpret_cast<const uint4*>(gate_p0);
            const uint4* g_sc_dm = reinterpret_cast<const uint4*>(gate_p1);
            const Qwen4U32x8 gq = qwen4_ldg256_u2x4(&g_qs[(row_blk + src_b) * 8u + src_g * 2u]);
            const uint4 g_sc_row = (lane < 8u) ? __ldg(&g_sc_dm[row_blk + lane]) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 g_scdm = make_uint4(
                __shfl_sync(0xffffffffu, g_sc_row.x, src_b),
                __shfl_sync(0xffffffffu, g_sc_row.y, src_b),
                __shfl_sync(0xffffffffu, g_sc_row.z, src_b),
                __shfl_sync(0xffffffffu, g_sc_row.w, src_b));
            Half2U32 gdm;
            gdm.u32 = g_scdm.w;
            float gd1, gmin1, gd2, gmin2;
            qwen4_unpack_q4_k_group_scales(g_scdm.x, g_scdm.y, g_scdm.z, src_g, gdm.h2, gd1, gmin1, gd2, gmin2);

            float ghi[T];
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) {
                ghi[t] = 0.0f;
            }
        #pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
                const uint2 gqp = gq.u[c];
                float w_lo[4], w_hi[4];
                qwen4_px_nib8(gqp.x, w_lo, w_hi);
#pragma unroll
                for (uint32_t t = 0u; t < T; ++t) {
                    if ((mask >> t) & 1u) {
                        const float* x_grp = qwen4_smem_f32 + static_cast<size_t>(t) * 2048u + src_b * 256u + src_g * 64u;
                        const float4 l0 = *reinterpret_cast<const float4*>(x_grp + c * 8u);
                        const float4 h0 = *reinterpret_cast<const float4*>(x_grp + 32u + c * 8u);
                        lsum[t] += (l0.x + l0.y) + (l0.z + l0.w);
                        hsum[t] += (h0.x + h0.y) + (h0.z + h0.w);
                        g_acc[t] = fmaf(w_lo[0], l0.x, fmaf(w_lo[1], l0.y, fmaf(w_lo[2], l0.z, fmaf(w_lo[3], l0.w, g_acc[t]))));
                        ghi[t] = fmaf(w_hi[0], h0.x, fmaf(w_hi[1], h0.y, fmaf(w_hi[2], h0.z, fmaf(w_hi[3], h0.w, ghi[t]))));
                    }
                }
                qwen4_px_nib8(gqp.y, w_lo, w_hi);
#pragma unroll
                for (uint32_t t = 0u; t < T; ++t) {
                    if ((mask >> t) & 1u) {
                        const float* x_grp = qwen4_smem_f32 + static_cast<size_t>(t) * 2048u + src_b * 256u + src_g * 64u;
                        const float4 l1 = *reinterpret_cast<const float4*>(x_grp + c * 8u + 4u);
                        const float4 h1 = *reinterpret_cast<const float4*>(x_grp + 32u + c * 8u + 4u);
                        lsum[t] += (l1.x + l1.y) + (l1.z + l1.w);
                        hsum[t] += (h1.x + h1.y) + (h1.z + h1.w);
                        g_acc[t] = fmaf(w_lo[0], l1.x, fmaf(w_lo[1], l1.y, fmaf(w_lo[2], l1.z, fmaf(w_lo[3], l1.w, g_acc[t]))));
                        ghi[t] = fmaf(w_hi[0], h1.x, fmaf(w_hi[1], h1.y, fmaf(w_hi[2], h1.z, fmaf(w_hi[3], h1.w, ghi[t]))));
                    }
                }
            }
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) {
                g_acc[t] = fmaf(gd1, g_acc[t], fmaf(-gmin1, lsum[t], fmaf(gd2, ghi[t], -gmin2 * hsum[t])));
            }
        }
        {
            const uint4* u_qs = reinterpret_cast<const uint4*>(up_p0);
            const uint4* u_sc_dm = reinterpret_cast<const uint4*>(up_p1);
            const Qwen4U32x8 uq = qwen4_ldg256_u2x4(&u_qs[(row_blk + src_b) * 8u + src_g * 2u]);
            const uint4 u_sc_row = (lane < 8u) ? __ldg(&u_sc_dm[row_blk + lane]) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 u_scdm = make_uint4(
                __shfl_sync(0xffffffffu, u_sc_row.x, src_b),
                __shfl_sync(0xffffffffu, u_sc_row.y, src_b),
                __shfl_sync(0xffffffffu, u_sc_row.z, src_b),
                __shfl_sync(0xffffffffu, u_sc_row.w, src_b));
            Half2U32 udm;
            udm.u32 = u_scdm.w;
            float ud1, umin1, ud2, umin2;
            qwen4_unpack_q4_k_group_scales(u_scdm.x, u_scdm.y, u_scdm.z, src_g, udm.h2, ud1, umin1, ud2, umin2);

            float uhi[T];
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) {
                uhi[t] = 0.0f;
            }
        #pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
                const uint2 uqp = uq.u[c];
                float w_lo[4], w_hi[4];
                qwen4_px_nib8(uqp.x, w_lo, w_hi);
#pragma unroll
                for (uint32_t t = 0u; t < T; ++t) {
                    if ((mask >> t) & 1u) {
                        const float* x_grp = qwen4_smem_f32 + static_cast<size_t>(t) * 2048u + src_b * 256u + src_g * 64u;
                        const float4 l0 = *reinterpret_cast<const float4*>(x_grp + c * 8u);
                        const float4 h0 = *reinterpret_cast<const float4*>(x_grp + 32u + c * 8u);
                        u_acc[t] = fmaf(w_lo[0], l0.x, fmaf(w_lo[1], l0.y, fmaf(w_lo[2], l0.z, fmaf(w_lo[3], l0.w, u_acc[t]))));
                        uhi[t] = fmaf(w_hi[0], h0.x, fmaf(w_hi[1], h0.y, fmaf(w_hi[2], h0.z, fmaf(w_hi[3], h0.w, uhi[t]))));
                    }
                }
                qwen4_px_nib8(uqp.y, w_lo, w_hi);
#pragma unroll
                for (uint32_t t = 0u; t < T; ++t) {
                    if ((mask >> t) & 1u) {
                        const float* x_grp = qwen4_smem_f32 + static_cast<size_t>(t) * 2048u + src_b * 256u + src_g * 64u;
                        const float4 l1 = *reinterpret_cast<const float4*>(x_grp + c * 8u + 4u);
                        const float4 h1 = *reinterpret_cast<const float4*>(x_grp + 32u + c * 8u + 4u);
                        u_acc[t] = fmaf(w_lo[0], l1.x, fmaf(w_lo[1], l1.y, fmaf(w_lo[2], l1.z, fmaf(w_lo[3], l1.w, u_acc[t]))));
                        uhi[t] = fmaf(w_hi[0], h1.x, fmaf(w_hi[1], h1.y, fmaf(w_hi[2], h1.z, fmaf(w_hi[3], h1.w, uhi[t]))));
                    }
                }
            }
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) {
                u_acc[t] = fmaf(ud1, u_acc[t], fmaf(-umin1, lsum[t], fmaf(ud2, uhi[t], -umin2 * hsum[t])));
            }
        }
#pragma unroll
        for (uint32_t t = 0u; t < T; ++t) {
            if ((mask >> t) & 1u) {
                g_acc[t] = warp_reduce_sum(g_acc[t]);
                u_acc[t] = warp_reduce_sum(u_acc[t]);
            }
        }
    } else {
#pragma unroll
        for (uint32_t t = 0u; t < T; ++t) {
            if ((mask >> t) & 1u) {
                const float* xt_sm = qwen4_smem_f32 + static_cast<size_t>(t) * d;
                g_acc[t] = qwen4_moe_dot_row_warp_px(
                    gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3, exp_row, d, xt_sm, lane);
                u_acc[t] = qwen4_moe_dot_row_warp_px(
                    up_qtype, up_p0, up_p1, up_p2, up_p3, exp_row, d, xt_sm, lane);
            }
        }
    }

#pragma unroll
    for (uint32_t t = 0u; t < T; ++t) {
        if ((mask >> t) & 1u) {
            if (lane == 0u) {
                const float sw = qwen4_silu_f32(g_acc[t]) * u_acc[t];
                uint8_t sm = loopy_ld_act(&plan->tok_slot_mask[u][t]);
                for (; sm != 0u; sm &= static_cast<uint8_t>(sm - 1u)) {
                    const uint32_t s = static_cast<uint32_t>(__ffs(static_cast<unsigned int>(sm)) - 1);
                    slot_inter[(static_cast<size_t>(t) * slots + s) * moe_ff + r] = sw;
                }
            }
        }
    }
}

template <uint32_t T>
__global__ void __launch_bounds__(256) qwen4_moe_d4_down_part_px_kernel(
    const Qwen4MoeDedupPlan* __restrict__ plan,
    const float* __restrict__ topk_weights,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* __restrict__ slot_inter,
    int down_qtype, const void* down_p0, const void* down_p1, const void* down_p2, const void* down_p3,
    float* __restrict__ down_part,
    const void* sh_d_p0, const void* sh_d_p1,
    const float* __restrict__ sh_gate
) {
    extern __shared__ float qwen4_smem_f32[];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t r = blockIdx.x * 8u + warp;
    const uint32_t slots = top_k + 1u;
    const uint32_t blk_lane = lane >> 2;
    const uint32_t sub = lane & 3u;

    uint2 pre_sh_q0 = make_uint2(0u, 0u), pre_sh_q1 = make_uint2(0u, 0u);
    __half pre_sh_d0 = __float2half(0.0f), pre_sh_d1 = __float2half(0.0f);
    if (blockIdx.y == 0u && r < d && moe_ff == 512u) {
        const size_t row_blk = static_cast<size_t>(r) * 16u;
        const uint2* sh_w2 = reinterpret_cast<const uint2*>(sh_d_p0);
        const __half* sh_sc = reinterpret_cast<const __half*>(sh_d_p1);
        pre_sh_q0 = __ldg(&sh_w2[(row_blk + blk_lane) * 4u + sub]);
        pre_sh_d0 = __ldg(&sh_sc[row_blk + blk_lane]);
        pre_sh_q1 = __ldg(&sh_w2[(row_blk + blk_lane + 8u) * 4u + sub]);
        pre_sh_d1 = __ldg(&sh_sc[row_blk + blk_lane + 8u]);
    }
    LOOPY_PDL_ENTRY();

    const uint32_t m4 = moe_ff >> 2;
    if (blockIdx.y == 0u) {
#pragma unroll
        for (uint32_t t = 0u; t < T; ++t) {
            const float4* src4 = reinterpret_cast<const float4*>(
                slot_inter + (static_cast<size_t>(t) * slots + top_k) * moe_ff);
            float4* dst4 = reinterpret_cast<float4*>(qwen4_smem_f32 + static_cast<size_t>(t) * moe_ff);
            for (uint32_t j = threadIdx.x; j < m4; j += 256u) {
                dst4[j] = loopy_ld_act(&src4[j]);
            }
        }
        __syncthreads();
        if (r >= d) return;

        float acc[T];
#pragma unroll
        for (uint32_t t = 0u; t < T; ++t) acc[t] = 0.0f;

        if (moe_ff == 512u) {
            float w0[8], w1[8];
            qwen4_px_w8(pre_sh_q0, w0);
            const float ds0 = __half2float(pre_sh_d0);
            qwen4_px_w8(pre_sh_q1, w1);
            const float ds1 = __half2float(pre_sh_d1);
            const uint32_t i0 = blk_lane * 4u + sub;
            const uint32_t i1 = (blk_lane + 8u) * 4u + sub;
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) {
                const float4* sm4 = reinterpret_cast<const float4*>(qwen4_smem_f32 + static_cast<size_t>(t) * moe_ff);
                acc[t] = fmaf(ds0, qwen4_px_dot8_w(w0, sm4[i0 * 2u], sm4[i0 * 2u + 1u]), acc[t]);
                acc[t] = fmaf(ds1, qwen4_px_dot8_w(w1, sm4[i1 * 2u], sm4[i1 * 2u + 1u]), acc[t]);
            }
        } else {
            const uint32_t nb = moe_ff / 32u;
            const size_t row_blk = static_cast<size_t>(r) * nb;
            const uint2* sh_w2 = reinterpret_cast<const uint2*>(sh_d_p0) + row_blk * 4u;
            const __half* sh_sc = reinterpret_cast<const __half*>(sh_d_p1) + row_blk;
            for (uint32_t b = blk_lane; b < nb; b += 8u) {
                const uint32_t idx8 = b * 4u + sub;
                float w[8];
                qwen4_px_w8(__ldg(&sh_w2[idx8]), w);
                const float ds = __half2float(__ldg(&sh_sc[b]));
#pragma unroll
                for (uint32_t t = 0u; t < T; ++t) {
                    const float4* sm4 = reinterpret_cast<const float4*>(qwen4_smem_f32 + static_cast<size_t>(t) * moe_ff);
                    acc[t] = fmaf(ds, qwen4_px_dot8_w(w, sm4[idx8 * 2u], sm4[idx8 * 2u + 1u]), acc[t]);
                }
            }
        }
#pragma unroll
        for (uint32_t t = 0u; t < T; ++t) {
            const float v = warp_reduce_sum(acc[t]);
            if (lane == 0u) {
                const float w_sh = loopy_ld_act(&sh_gate[t]);
                down_part[(static_cast<size_t>(t) * slots + top_k) * d + r] = w_sh * v;
            }
        }
        return;
    }

    const uint32_t u = blockIdx.y - 1u;
    const uint32_t nu = loopy_ld_act(&plan->n_unique);
    if (u >= nu) return;
    const int32_t exp_id = loopy_ld_act(&plan->exp_id[u]);
    if (exp_id < 0 || static_cast<uint32_t>(exp_id) >= n_experts) return;
    const uint8_t mask = loopy_ld_act(&plan->tok_mask[u]);
    if (mask == 0u) return;

#pragma unroll
    for (uint32_t t = 0u; t < T; ++t) {
        if ((mask >> t) & 1u) {
            const uint8_t sm0 = loopy_ld_act(&plan->tok_slot_mask[u][t]);
            const uint32_t s_first = static_cast<uint32_t>(__ffs(static_cast<unsigned int>(sm0)) - 1);
            const float4* src4 = reinterpret_cast<const float4*>(
                slot_inter + (static_cast<size_t>(t) * slots + s_first) * moe_ff);
            float4* dst4 = reinterpret_cast<float4*>(qwen4_smem_f32 + static_cast<size_t>(t) * moe_ff);
            for (uint32_t j = threadIdx.x; j < m4; j += 256u) {
                dst4[j] = loopy_ld_act(&src4[j]);
            }
        }
    }
    __syncthreads();
    if (r >= d) return;

    float acc[T];
#pragma unroll
    for (uint32_t t = 0u; t < T; ++t) acc[t] = 0.0f;

    if (down_qtype == LOOPY_QTYPE_Q4_K) {
        const uint32_t nb = moe_ff / 256u;
        const uint32_t b_hw = lane >> 4;
        const uint32_t sub_lane = lane & 15u;
        const uint32_t g = sub_lane >> 2;
        const uint32_t c = sub_lane & 3u;
        const uint2* w_u2 = reinterpret_cast<const uint2*>(down_p0);
        const uint4* sc_dm = reinterpret_cast<const uint4*>(down_p1);
        for (uint32_t b = b_hw; b < nb; b += 2u) {
            const size_t gi = (static_cast<size_t>(exp_id) * d + r) * nb + b;
            const uint4 scdm = __ldg(&sc_dm[gi]);
            const uint2 qp = __ldg(&w_u2[gi * 16u + sub_lane]);
            Half2U32 dm;
            dm.u32 = scdm.w;
            float d1, min1, d2, min2;
            qwen4_unpack_q4_k_group_scales(scdm.x, scdm.y, scdm.z, g, dm.h2, d1, min1, d2, min2);
            float wx_lo[4], wx_hi[4], wy_lo[4], wy_hi[4];
            qwen4_px_nib8(qp.x, wx_lo, wx_hi);
            qwen4_px_nib8(qp.y, wy_lo, wy_hi);
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) {
                if ((mask >> t) & 1u) {
                    const float* x_blk = qwen4_smem_f32 + static_cast<size_t>(t) * moe_ff + b * 256u;
                    const float4* xl = reinterpret_cast<const float4*>(x_blk + g * 64u + c * 8u);
                    const float4* xh = reinterpret_cast<const float4*>(x_blk + g * 64u + 32u + c * 8u);
                    const float4 l0 = xl[0], l1 = xl[1], h0 = xh[0], h1 = xh[1];
                    const float lsum = ((l0.x + l0.y) + (l0.z + l0.w)) + ((l1.x + l1.y) + (l1.z + l1.w));
                    const float hsum = ((h0.x + h0.y) + (h0.z + h0.w)) + ((h1.x + h1.y) + (h1.z + h1.w));
                    float lo = fmaf(wx_lo[0], l0.x, fmaf(wx_lo[1], l0.y, fmaf(wx_lo[2], l0.z, fmaf(wx_lo[3], l0.w,
                               fmaf(wy_lo[0], l1.x, fmaf(wy_lo[1], l1.y, fmaf(wy_lo[2], l1.z, wy_lo[3] * l1.w)))))));
                    float hi = fmaf(wx_hi[0], h0.x, fmaf(wx_hi[1], h0.y, fmaf(wx_hi[2], h0.z, fmaf(wx_hi[3], h0.w,
                               fmaf(wy_hi[0], h1.x, fmaf(wy_hi[1], h1.y, fmaf(wy_hi[2], h1.z, wy_hi[3] * h1.w)))))));
                    acc[t] += fmaf(d1, lo, fmaf(-min1, lsum, fmaf(d2, hi, -min2 * hsum)));
                }
            }
        }
    } else if (down_qtype == LOOPY_QTYPE_Q6_K) {
        const uint32_t nb = moe_ff / 256u;
        const uint32_t b_hw = lane >> 4;
        const uint32_t sub_lane = lane & 15u;
        const uint32_t half_idx = sub_lane >> 3;
        const uint32_t k_sub = sub_lane & 7u;
        const uint8_t* ql = reinterpret_cast<const uint8_t*>(down_p0);
        const uint8_t* qh = reinterpret_cast<const uint8_t*>(down_p1);
        const int8_t* sc = reinterpret_cast<const int8_t*>(down_p2);
        const __half* d_arr = reinterpret_cast<const __half*>(down_p3);
        for (uint32_t b = b_hw; b < nb; b += 2u) {
            const size_t gi = (static_cast<size_t>(exp_id) * d + r) * nb + b;
            int32_t q1, q2, q3, q4, s0, s2, s4, s6;
            unpack_q6_k_halfwarp(ql + gi * 128u, qh + gi * 64u, sc + gi * 16u, sub_lane,
                                 q1, q2, q3, q4, s0, s2, s4, s6);
            const float d_f = __half2float(__ldg(&d_arr[gi]));
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) {
                if ((mask >> t) & 1u) {
                    const float4* x4_blk = reinterpret_cast<const float4*>(
                        qwen4_smem_f32 + static_cast<size_t>(t) * moe_ff + b * 256u);
                    acc[t] = fmaf(d_f, dot_q6_k_unpacked_f32(
                        q1, q2, q3, q4, s0, s2, s4, s6, x4_blk + half_idx * 32u, k_sub), acc[t]);
                }
            }
        }
    } else if (down_qtype == LOOPY_QTYPE_Q8_0) {
        const uint32_t nb = moe_ff / 32u;
        const uint2* w_u2 = reinterpret_cast<const uint2*>(down_p0);
        const __half* scales = reinterpret_cast<const __half*>(down_p1);
        for (uint32_t b = blk_lane; b < nb; b += 8u) {
            const size_t gi = (static_cast<size_t>(exp_id) * d + r) * nb + b;
            float w[8];
            qwen4_px_w8(__ldg(&w_u2[gi * 4u + sub]), w);
            const float ds = __half2float(__ldg(&scales[gi]));
            const uint32_t xi = b * 4u + sub;
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) {
                if ((mask >> t) & 1u) {
                    const float4* sm4 = reinterpret_cast<const float4*>(qwen4_smem_f32 + static_cast<size_t>(t) * moe_ff);
                    acc[t] = fmaf(ds, qwen4_px_dot8_w(w, sm4[xi * 2u], sm4[xi * 2u + 1u]), acc[t]);
                }
            }
        }
    } else if (down_qtype == LOOPY_QTYPE_Q4_0) {
        const uint32_t nb = moe_ff / 32u;
        const uint4* w4 = reinterpret_cast<const uint4*>(down_p0);
        const __half* scales = reinterpret_cast<const __half*>(down_p1);
        for (uint32_t b = lane; b < nb; b += 32u) {
            const size_t gi = (static_cast<size_t>(exp_id) * d + r) * nb + b;
            const uint4 qv = __ldg(&w4[gi]);
            const __half d_h = __ldg(&scales[gi]);
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) {
                if ((mask >> t) & 1u) {
                    acc[t] += dot_cuda_q4_block_smem_f32(
                        qv, d_h, qwen4_smem_f32 + static_cast<size_t>(t) * moe_ff + b * 32u);
                }
            }
        }
    }

#pragma unroll
    for (uint32_t t = 0u; t < T; ++t) {
        if ((mask >> t) & 1u) {
            const float dot = warp_reduce_sum(acc[t]);
            if (lane == 0u) {
                uint8_t sm = loopy_ld_act(&plan->tok_slot_mask[u][t]);
                for (; sm != 0u; sm &= static_cast<uint8_t>(sm - 1u)) {
                    const uint32_t s = static_cast<uint32_t>(__ffs(static_cast<unsigned int>(sm)) - 1);
                    const float w_s = loopy_ld_act(&topk_weights[static_cast<size_t>(t) * top_k + s]);
                    down_part[(static_cast<size_t>(t) * slots + s) * d + r] = w_s * dot;
                }
            }
        }
    }
}

template <uint32_t T>
__global__ void __launch_bounds__(128) qwen4_moe_d4_reduce_kernel(
    const int32_t* __restrict__ topk_experts,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    const float* __restrict__ down_part,
    float* __restrict__ moe_out
) {
    LOOPY_PDL_ENTRY();
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (r >= d || t >= T) return;

    const uint32_t slots = top_k + 1u;
    const float* dp = down_part + static_cast<size_t>(t) * slots * d + r;
    const int32_t* te = topk_experts + static_cast<size_t>(t) * top_k;
    if (top_k == 8u) {
        auto rd = [&](uint32_t s) -> float {
            const int32_t e = loopy_ld_act(&te[s]);
            return (e >= 0 && static_cast<uint32_t>(e) < n_experts)
                ? loopy_ld_act(&dp[static_cast<size_t>(s) * d])
                : 0.0f;
        };
        const float p0 = rd(0u), p1 = rd(1u), p2 = rd(2u), p3 = rd(3u);
        const float p4 = rd(4u), p5 = rd(5u), p6 = rd(6u), p7 = rd(7u);
        const float p8 = loopy_ld_act(&dp[8u * d]);
        const float even = (p0 + p2) + (p4 + p6);
        const float odd = ((p1 + p3) + (p5 + p7)) + p8;
        moe_out[static_cast<size_t>(t) * d + r] = even + odd;
    } else {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < top_k; ++s) {
            const int32_t e = loopy_ld_act(&te[s]);
            if (e >= 0 && static_cast<uint32_t>(e) < n_experts) {
                acc += loopy_ld_act(&dp[static_cast<size_t>(s) * d]);
            }
        }
        acc += loopy_ld_act(&dp[static_cast<size_t>(top_k) * d]);
        moe_out[static_cast<size_t>(t) * d + r] = acc;
    }
}

extern "C" {

int launch_qwen4_moe_shexp_fused_d4(
    cudaStream_t stream,
    const int32_t* topk_experts,
    const float* topk_weights,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* x,
    int gate_qtype, const void* gate_p0, const void* gate_p1, const void* gate_p2, const void* gate_p3,
    int up_qtype,   const void* up_p0,   const void* up_p1,   const void* up_p2,   const void* up_p3,
    int down_qtype, const void* down_p0, const void* down_p1, const void* down_p2, const void* down_p3,
    const float* sh_gate_inp,
    int sh_qtype,
    const void* sh_g_p0, const void* sh_g_p1,
    const void* sh_u_p0, const void* sh_u_p1,
    const void* sh_d_p0, const void* sh_d_p1,
    uint32_t shexp_ff,
    float* slot_inter,
    float* moe_out,
    void* d4_scratch
) {
    if (d4_scratch == nullptr || n_tok < 2u || n_tok > 4u || top_k == 0u || top_k > 8u) return 0;
    if (shexp_ff != moe_ff || moe_ff != 512u || d == 0u || d > 2048u || (d % 32u) != 0u) return 0;
    if (sh_qtype != LOOPY_QTYPE_Q8_0) return 0;
    if (!(qwen4_px_flags() & 2)) return 0;
    if (gate_qtype != LOOPY_QTYPE_Q4_K && gate_qtype != LOOPY_QTYPE_Q6_K
        && gate_qtype != LOOPY_QTYPE_Q8_0 && gate_qtype != LOOPY_QTYPE_Q4_0) return 0;
    if (up_qtype != LOOPY_QTYPE_Q4_K && up_qtype != LOOPY_QTYPE_Q6_K
        && up_qtype != LOOPY_QTYPE_Q8_0 && up_qtype != LOOPY_QTYPE_Q4_0) return 0;
    if (down_qtype != LOOPY_QTYPE_Q4_K && down_qtype != LOOPY_QTYPE_Q6_K
        && down_qtype != LOOPY_QTYPE_Q8_0 && down_qtype != LOOPY_QTYPE_Q4_0) return 0;

    const uint32_t slots = top_k + 1u;
    float* sh_gate_scratch = slot_inter + static_cast<size_t>(n_tok) * slots * moe_ff;
    Qwen4MoeDedupPlan* plan = reinterpret_cast<Qwen4MoeDedupPlan*>(d4_scratch);
    float* down_part = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d4_scratch) + 512u);

    auto run_t = [&](auto k_gu, auto k_dn, auto k_rd) {
        const size_t gu_smem = static_cast<size_t>(n_tok) * d * sizeof(float);
        const size_t dn_smem = static_cast<size_t>(n_tok) * moe_ff * sizeof(float);
        const uint32_t y_ctas = 1u + 8u * n_tok;
        loopy_launch_pdl(qwen4_moe_d4_dedup_prep_kernel, 1, 32, 0, stream,
            topk_experts, n_tok, top_k, n_experts, plan);
        loopy_launch_pdl(k_gu, dim3((moe_ff + 3u) >> 2, y_ctas), 128, gu_smem, stream,
            plan, top_k, n_experts, d, moe_ff, x,
            gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
            up_qtype, up_p0, up_p1, up_p2, up_p3,
            slot_inter, sh_g_p0, sh_g_p1, sh_u_p0, sh_u_p1, sh_gate_inp, sh_gate_scratch);
        loopy_launch_pdl(k_dn, dim3((d + 7u) >> 3, y_ctas), 256, dn_smem, stream,
            plan, topk_weights, top_k, n_experts, d, moe_ff, slot_inter,
            down_qtype, down_p0, down_p1, down_p2, down_p3,
            down_part, sh_d_p0, sh_d_p1, sh_gate_scratch);
        loopy_launch_pdl(k_rd, dim3((d + 127u) >> 7, n_tok), 128, 0, stream,
            topk_experts, top_k, n_experts, d, down_part, moe_out);
    };

    if (n_tok == 2u) {
        run_t(qwen4_moe_d4_gate_up_swiglu_px_kernel<2u>,
              qwen4_moe_d4_down_part_px_kernel<2u>,
              qwen4_moe_d4_reduce_kernel<2u>);
    } else if (n_tok == 3u) {
        run_t(qwen4_moe_d4_gate_up_swiglu_px_kernel<3u>,
              qwen4_moe_d4_down_part_px_kernel<3u>,
              qwen4_moe_d4_reduce_kernel<3u>);
    } else {
        run_t(qwen4_moe_d4_gate_up_swiglu_px_kernel<4u>,
              qwen4_moe_d4_down_part_px_kernel<4u>,
              qwen4_moe_d4_reduce_kernel<4u>);
    }
    return 1;
}

// 1..16-token routed MoE with the shared expert fused in as slot `top_k`.
// Returns 1 if handled, 0 if this shape/qtype needs the separate MoE + shexp calls.
int launch_qwen4_moe_shexp_fused(
    cudaStream_t stream,
    const int32_t* topk_experts,
    const float* topk_weights,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* x,
    int gate_qtype, const void* gate_p0, const void* gate_p1, const void* gate_p2, const void* gate_p3,
    int up_qtype,   const void* up_p0,   const void* up_p1,   const void* up_p2,   const void* up_p3,
    int down_qtype, const void* down_p0, const void* down_p1, const void* down_p2, const void* down_p3,
    const float* sh_gate_inp,
    int sh_qtype,
    const void* sh_g_p0, const void* sh_g_p1,
    const void* sh_u_p0, const void* sh_u_p1,
    const void* sh_d_p0, const void* sh_d_p1,
    uint32_t shexp_ff,
    float* slot_inter,
    float* moe_out
) {
    static const bool disabled = getenv("LOOPY_QWEN4_NO_SHEXP_FUSE") != nullptr;
    if (disabled) return 0;
    if (n_tok == 0u || n_tok > 16u || top_k == 0u || top_k >= 16u || shexp_ff != moe_ff) return 0;
    if (sh_qtype != LOOPY_QTYPE_Q8_0 && sh_qtype != LOOPY_QTYPE_Q4_0) return 0;
    if (d > QWEN4_SMEM_MAX_HALFS || static_cast<size_t>(top_k + 1u) * moe_ff > QWEN4_SMEM_MAX_HALFS) return 0;
    if ((moe_ff % 32u) != 0u) return 0;
    const uint32_t slots = top_k + 1u;
    // slot_inter layout: [n_tok][slots][moe_ff] followed by n_tok shared-expert gate scalars.
    float* sh_gate_scratch = slot_inter + static_cast<size_t>(n_tok) * slots * moe_ff;
    const int px = ((qwen4_px_flags() & 2) && d <= QWEN4_SMEM_MAX_HALFS / 2u
                    && static_cast<size_t>(slots) * moe_ff <= QWEN4_SMEM_MAX_HALFS / 2u) ? 1 : 0;
    static const int moe_v3 = [] {
        const char* e = getenv("LOOPY_QWEN4_MOE_V3");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 0;
    }();
    static const int moe_bench_stage = [] {
        const char* e = getenv("LOOPY_QWEN4_MOE_BENCH_STAGE");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 0;
    }();
    if (moe_v3 > 0 && px != 0 && sh_qtype == LOOPY_QTYPE_Q8_0
        && d <= 2048u && (d % 32u) == 0u && top_k == 8u && moe_ff == 512u
        && (n_tok >= 2u && n_tok <= 4u)) {
        const uint32_t row_tiles = (moe_ff + 3u) >> 2;
        const bool ldg256_sh = qwen4_ldg256_enabled()
            && gate_qtype == LOOPY_QTYPE_Q4_K && up_qtype == LOOPY_QTYPE_Q4_K
            && d == 2048u && qwen4_ptr32_aligned(gate_p0) && qwen4_ptr32_aligned(up_p0);
        const bool sh_ldg256 = (d == 2048u) && qwen4_ptr32_aligned(sh_g_p0) && qwen4_ptr32_aligned(sh_u_p0);

        if (moe_bench_stage != 2) {
            if (n_tok == 2u && moe_v3 != 2) {
                const size_t gu_smem = static_cast<size_t>(d) * 2u * sizeof(float);
                auto gu2_k = ldg256_sh
                    ? qwen4_moe_t2_gate_up_swiglu_px_kernel<true, false>
                    : qwen4_moe_t2_gate_up_swiglu_px_kernel<false, false>;
                loopy_launch_pdl(gu2_k,
                    row_tiles + 2u * top_k * row_tiles, 128, gu_smem, stream,
                    topk_experts, top_k, n_experts, d, moe_ff, x,
                    gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
                    up_qtype, up_p0, up_p1, up_p2, up_p3,
                    slot_inter, sh_g_p0, sh_g_p1, sh_u_p0, sh_u_p1, sh_gate_inp, sh_gate_scratch);
            } else {
                const size_t sh_smem = static_cast<size_t>(n_tok) * d * sizeof(float);
                const size_t rt_smem = static_cast<size_t>(d) * sizeof(float);
                const uint32_t rt_grid = top_k * n_tok * row_tiles;
                auto run_split_gu = [&](auto sh_k256, auto sh_k0, auto rt_k256, auto rt_k0) {
                    loopy_launch_pdl(sh_ldg256 ? sh_k256 : sh_k0,
                        row_tiles, 128, sh_smem, stream,
                        top_k, d, moe_ff, x, slot_inter, sh_g_p0, sh_g_p1, sh_u_p0, sh_u_p1,
                        sh_gate_inp, sh_gate_scratch);
                    loopy_launch_pdl(ldg256_sh ? rt_k256 : rt_k0,
                        rt_grid, 128, rt_smem, stream,
                        topk_experts, top_k, n_experts, d, moe_ff, x,
                        gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
                        up_qtype, up_p0, up_p1, up_p2, up_p3, slot_inter);
                };
                if (n_tok == 2u) {
                    run_split_gu(
                        qwen4_moe_shexp_gate_up_px_kernel<2u, true>, qwen4_moe_shexp_gate_up_px_kernel<2u, false>,
                        qwen4_moe_routed_gate_up_px_kernel<2u, true>, qwen4_moe_routed_gate_up_px_kernel<2u, false>);
                } else if (n_tok == 3u) {
                    run_split_gu(
                        qwen4_moe_shexp_gate_up_px_kernel<3u, true>, qwen4_moe_shexp_gate_up_px_kernel<3u, false>,
                        qwen4_moe_routed_gate_up_px_kernel<3u, true>, qwen4_moe_routed_gate_up_px_kernel<3u, false>);
                } else {
                    run_split_gu(
                        qwen4_moe_shexp_gate_up_px_kernel<4u, true>, qwen4_moe_shexp_gate_up_px_kernel<4u, false>,
                        qwen4_moe_routed_gate_up_px_kernel<4u, true>, qwen4_moe_routed_gate_up_px_kernel<4u, false>);
                }
            }
        }
        if (moe_bench_stage != 1) {
            const size_t dn_smem = static_cast<size_t>(top_k + n_tok) * moe_ff * sizeof(float);
            const bool p2 = (moe_v3 == 4);
            if (n_tok == 2u) {
                loopy_launch_pdl(
                    p2 ? qwen4_moe_tn_down_pipe_px_kernel<2u, 2u> : qwen4_moe_tn_down_pipe_px_kernel<2u, 4u>,
                    (d + 3u) >> 2, 256, dn_smem, stream,
                    topk_experts, topk_weights, top_k, n_experts, d, moe_ff, slot_inter,
                    down_qtype, down_p0, down_p1, down_p2, down_p3, moe_out,
                    sh_d_p0, sh_d_p1, sh_gate_scratch);
            } else if (n_tok == 3u) {
                loopy_launch_pdl(
                    p2 ? qwen4_moe_tn_down_pipe_px_kernel<3u, 2u> : qwen4_moe_tn_down_pipe_px_kernel<3u, 4u>,
                    (d + 3u) >> 2, 256, dn_smem, stream,
                    topk_experts, topk_weights, top_k, n_experts, d, moe_ff, slot_inter,
                    down_qtype, down_p0, down_p1, down_p2, down_p3, moe_out,
                    sh_d_p0, sh_d_p1, sh_gate_scratch);
            } else {
                loopy_launch_pdl(
                    p2 ? qwen4_moe_tn_down_pipe_px_kernel<4u, 2u> : qwen4_moe_tn_down_pipe_px_kernel<4u, 4u>,
                    (d + 3u) >> 2, 256, dn_smem, stream,
                    topk_experts, topk_weights, top_k, n_experts, d, moe_ff, slot_inter,
                    down_qtype, down_p0, down_p1, down_p2, down_p3, moe_out,
                    sh_d_p0, sh_d_p1, sh_gate_scratch);
            }
        }
        return 1;
    }
    const int q4k_dir = qwen4_moe_q4k_direct_mode();
    const bool direct_gu = (px != 0) && ((q4k_dir & 1) != 0)
        && gate_qtype == LOOPY_QTYPE_Q4_K && up_qtype == LOOPY_QTYPE_Q4_K
        && d == 2048u && qwen4_ptr32_aligned(gate_p0) && qwen4_ptr32_aligned(up_p0);
    const bool direct_dn = (px != 0) && ((q4k_dir & 2) != 0)
        && down_qtype == LOOPY_QTYPE_Q4_K && top_k == 8u && moe_ff == 512u
        && qwen4_ptr32_aligned(down_p0);
    static const bool tn_v2 = qwen4_moe_tn_v2_enabled();
    static const int dedup = qwen4_moe_dedup_mode();
    if ((n_tok >= 1u && n_tok <= 3u) && (dedup & 2) != 0 && px
        && down_qtype == LOOPY_QTYPE_Q6_K && sh_qtype == LOOPY_QTYPE_Q8_0
        && d <= 2048u && (d & 7u) == 0u && top_k <= 8u && moe_ff == 512u) {
        const uint32_t rows = static_cast<uint32_t>(qwen4_moe_dedup_rows());
        const uint32_t row_tiles = (moe_ff + 7u) >> 3;
        const bool ldg256_sh = qwen4_ldg256_enabled()
            && gate_qtype == LOOPY_QTYPE_Q4_K && up_qtype == LOOPY_QTYPE_Q4_K
            && d == 2048u && qwen4_ptr32_aligned(gate_p0) && qwen4_ptr32_aligned(up_p0);
        if (n_tok == 1u) {
            const uint32_t g_rows = qwen4_moe_direct_rows(n_tok);
            loopy_launch_pdl(qwen4_moe_gate_up_kernel_for(1, ldg256_sh, direct_gu),
                dim3((moe_ff + g_rows - 1u) / g_rows, slots, 1u), g_rows * 32u,
                static_cast<size_t>(d) * sizeof(float), stream,
                topk_experts, n_tok, top_k, n_experts, d, moe_ff, x,
                gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
                up_qtype, up_p0, up_p1, up_p2, up_p3,
                slot_inter,
                sh_qtype, sh_g_p0, sh_g_p1, sh_u_p0, sh_u_p1, sh_gate_inp, sh_gate_scratch
            );
        } else if ((dedup & 1) != 0 || tn_v2) {
            const size_t gu_smem = static_cast<size_t>(d) * n_tok * sizeof(float);
            if (n_tok == 2u) {
                loopy_launch_pdl(qwen4_moe_tn_gate_up_swiglu_px_kernel<2u>,
                    row_tiles + 2u * top_k * row_tiles, 256, gu_smem, stream,
                    topk_experts, top_k, n_experts, d, moe_ff, x,
                    gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
                    up_qtype, up_p0, up_p1, up_p2, up_p3,
                    slot_inter, sh_g_p0, sh_g_p1, sh_u_p0, sh_u_p1, sh_gate_inp, sh_gate_scratch
                );
            } else {
                loopy_launch_pdl(qwen4_moe_tn_gate_up_swiglu_px_kernel<3u>,
                    row_tiles + 3u * top_k * row_tiles, 256, gu_smem, stream,
                    topk_experts, top_k, n_experts, d, moe_ff, x,
                    gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
                    up_qtype, up_p0, up_p1, up_p2, up_p3,
                    slot_inter, sh_g_p0, sh_g_p1, sh_u_p0, sh_u_p1, sh_gate_inp, sh_gate_scratch
                );
            }
        } else {
            const uint32_t g_rows = qwen4_moe_direct_rows(n_tok);
            loopy_launch_pdl(qwen4_moe_gate_up_kernel_for(1, ldg256_sh, direct_gu),
                dim3((moe_ff + g_rows - 1u) / g_rows, slots, n_tok), g_rows * 32u,
                static_cast<size_t>(d) * sizeof(float), stream,
                topk_experts, n_tok, top_k, n_experts, d, moe_ff, x,
                gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
                up_qtype, up_p0, up_p1, up_p2, up_p3,
                slot_inter,
                sh_qtype, sh_g_p0, sh_g_p1, sh_u_p0, sh_u_p1, sh_gate_inp, sh_gate_scratch
            );
        }
        const size_t dn_per_tok = (static_cast<size_t>(top_k) * 256u > static_cast<size_t>(moe_ff))
            ? static_cast<size_t>(top_k) * 256u
            : static_cast<size_t>(moe_ff);
        const size_t dn_smem = static_cast<size_t>(n_tok) * dn_per_tok * sizeof(float);
        auto launch_dn = [&](auto k4, auto k8) {
            if (rows == 8u) {
                loopy_launch_pdl(k8, (d + 7u) >> 3, 128u, dn_smem, stream,
                    topk_experts, topk_weights, top_k, n_experts, d, moe_ff, slot_inter,
                    down_p0, down_p1, down_p2, down_p3,
                    moe_out, sh_d_p0, sh_d_p1, sh_gate_scratch);
            } else {
                loopy_launch_pdl(k4, (d + 3u) >> 2, 64u, dn_smem, stream,
                    topk_experts, topk_weights, top_k, n_experts, d, moe_ff, slot_inter,
                    down_p0, down_p1, down_p2, down_p3,
                    moe_out, sh_d_p0, sh_d_p1, sh_gate_scratch);
            }
        };
        if (n_tok == 1u) {
            launch_dn(qwen4_moe_tn_down_dedup_px_kernel<1u, 4u>, qwen4_moe_tn_down_dedup_px_kernel<1u, 8u>);
        } else if (n_tok == 2u) {
            launch_dn(qwen4_moe_tn_down_dedup_px_kernel<2u, 4u>, qwen4_moe_tn_down_dedup_px_kernel<2u, 8u>);
        } else {
            launch_dn(qwen4_moe_tn_down_dedup_px_kernel<3u, 4u>, qwen4_moe_tn_down_dedup_px_kernel<3u, 8u>);
        }
        return 1;
    }
    if ((tn_v2 || (dedup & 1) != 0) && (n_tok == 2u || n_tok == 3u) && px && sh_qtype == LOOPY_QTYPE_Q8_0
        && d <= 2048u && (d & 7u) == 0u && top_k <= 16u && moe_ff == 512u) {
        const uint32_t row_tiles = (moe_ff + 7u) >> 3;
        const size_t gu_smem = static_cast<size_t>(d) * n_tok * sizeof(float);
        const size_t dn_smem = static_cast<size_t>(top_k + n_tok) * moe_ff * sizeof(float);
        if (n_tok == 2u) {
            loopy_launch_pdl(qwen4_moe_tn_gate_up_swiglu_px_kernel<2u>,
                row_tiles + 2u * top_k * row_tiles, 256, gu_smem, stream,
                topk_experts, top_k, n_experts, d, moe_ff, x,
                gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
                up_qtype, up_p0, up_p1, up_p2, up_p3,
                slot_inter, sh_g_p0, sh_g_p1, sh_u_p0, sh_u_p1, sh_gate_inp, sh_gate_scratch
            );
            loopy_launch_pdl(direct_dn ? qwen4_moe_t2_down_reduce_px_kernel<false, false, true>
                                       : qwen4_moe_t2_down_reduce_px_kernel<false, false, false>,
                (d + 3u) >> 2, 256, dn_smem, stream,
                topk_experts, topk_weights, top_k, n_experts, d, moe_ff, slot_inter,
                down_qtype, down_p0, down_p1, down_p2, down_p3,
                moe_out, sh_d_p0, sh_d_p1, sh_gate_scratch
            );
        } else {
            loopy_launch_pdl(qwen4_moe_tn_gate_up_swiglu_px_kernel<3u>,
                row_tiles + 3u * top_k * row_tiles, 256, gu_smem, stream,
                topk_experts, top_k, n_experts, d, moe_ff, x,
                gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
                up_qtype, up_p0, up_p1, up_p2, up_p3,
                slot_inter, sh_g_p0, sh_g_p1, sh_u_p0, sh_u_p1, sh_gate_inp, sh_gate_scratch
            );
            loopy_launch_pdl(direct_dn ? qwen4_moe_t3_down_reduce_px_kernel<true> : qwen4_moe_t3_down_reduce_px_kernel<false>,
                (d + 3u) >> 2, 256, dn_smem, stream,
                topk_experts, topk_weights, top_k, n_experts, d, moe_ff, slot_inter,
                down_qtype, down_p0, down_p1, down_p2, down_p3,
                moe_out, sh_d_p0, sh_d_p1, sh_gate_scratch
            );
        }
        return 1;
    }
    static const int moe_fast = [] {
        const char* e = getenv("LOOPY_QWEN4_MOE_FAST");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 0;
    }();
    if (moe_fast > 0 && px && sh_qtype == LOOPY_QTYPE_Q8_0
        && d <= 2048u && (d & 7u) == 0u && top_k <= 16u && moe_ff == 512u
        && (n_tok == 1u || n_tok == 2u || n_tok == 3u)
        && static_cast<size_t>(2u * top_k + 2u) * moe_ff * sizeof(float) <= 48u * 1024u) {
        if (n_tok == 3u) {
            const uint32_t row_tiles = (moe_ff + 3u) >> 2;
            const size_t gu_smem = static_cast<size_t>(d) * 3u * sizeof(float);
            const bool ldg256_t3 = gate_qtype == LOOPY_QTYPE_Q4_K && up_qtype == LOOPY_QTYPE_Q4_K
                && d == 2048u && qwen4_ptr32_aligned(gate_p0) && qwen4_ptr32_aligned(up_p0);
            auto gu3_k = direct_gu
                ? qwen4_moe_t3_gate_up_swiglu_px_kernel<false, true>
                : (ldg256_t3 ? qwen4_moe_t3_gate_up_swiglu_px_kernel<true, false>
                             : qwen4_moe_t3_gate_up_swiglu_px_kernel<false, false>);
            loopy_launch_pdl(gu3_k,
                row_tiles + 3u * top_k * row_tiles, 128, gu_smem, stream,
                topk_experts, top_k, n_experts, d, moe_ff, x,
                gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
                up_qtype, up_p0, up_p1, up_p2, up_p3,
                slot_inter, sh_g_p0, sh_g_p1, sh_u_p0, sh_u_p1, sh_gate_inp, sh_gate_scratch
            );
            const size_t dn_smem = static_cast<size_t>(top_k + 3u) * moe_ff * sizeof(float);
            if (moe_fast >= 4) {
                loopy_launch_pdl(qwen4_moe_tn_down_w32_px_kernel<3u, 8u>, (d + 7u) >> 3, 256, dn_smem, stream,
                    topk_experts, topk_weights, top_k, n_experts, d, moe_ff, slot_inter,
                    down_qtype, down_p0, down_p1, down_p2, down_p3, moe_out, sh_d_p0, sh_d_p1, sh_gate_scratch);
            } else if (moe_fast == 3) {
                loopy_launch_pdl(qwen4_moe_tn_down_w32_px_kernel<3u, 4u>, (d + 3u) >> 2, 128, dn_smem, stream,
                    topk_experts, topk_weights, top_k, n_experts, d, moe_ff, slot_inter,
                    down_qtype, down_p0, down_p1, down_p2, down_p3, moe_out, sh_d_p0, sh_d_p1, sh_gate_scratch);
            } else {
                loopy_launch_pdl(direct_dn ? qwen4_moe_t3_down_reduce_px_kernel<true> : qwen4_moe_t3_down_reduce_px_kernel<false>,
                    (d + 3u) >> 2, 256, dn_smem, stream,
                    topk_experts, topk_weights, top_k, n_experts, d, moe_ff, slot_inter,
                    down_qtype, down_p0, down_p1, down_p2, down_p3, moe_out, sh_d_p0, sh_d_p1, sh_gate_scratch);
            }
            return 1;
        }
        if (n_tok == 2u) {
            const uint32_t row_tiles = (moe_ff + 3u) >> 2;
            const size_t gu_smem = static_cast<size_t>(d) * 2u * sizeof(float);
            const bool ldg256_t2 = qwen4_ldg256_enabled()
                && gate_qtype == LOOPY_QTYPE_Q4_K && up_qtype == LOOPY_QTYPE_Q4_K
                && d == 2048u && qwen4_ptr32_aligned(gate_p0) && qwen4_ptr32_aligned(up_p0);
            auto gu2_k = direct_gu
                ? qwen4_moe_t2_gate_up_swiglu_px_kernel<false, true>
                : (ldg256_t2 ? qwen4_moe_t2_gate_up_swiglu_px_kernel<true, false>
                             : qwen4_moe_t2_gate_up_swiglu_px_kernel<false, false>);
            loopy_launch_pdl(gu2_k,
                row_tiles + 2u * top_k * row_tiles, 128, gu_smem, stream,
                topk_experts, top_k, n_experts, d, moe_ff, x,
                gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
                up_qtype, up_p0, up_p1, up_p2, up_p3,
                slot_inter, sh_g_p0, sh_g_p1, sh_u_p0, sh_u_p1, sh_gate_inp, sh_gate_scratch
            );
            const size_t dn_dual = static_cast<size_t>(2u * top_k + 2u) * moe_ff * sizeof(float);
            if (moe_fast >= 4) {
                loopy_launch_pdl(qwen4_moe_tn_down_w32_px_kernel<2u, 8u>, (d + 7u) >> 3, 256, dn_dual, stream,
                    topk_experts, topk_weights, top_k, n_experts, d, moe_ff, slot_inter,
                    down_qtype, down_p0, down_p1, down_p2, down_p3, moe_out, sh_d_p0, sh_d_p1, sh_gate_scratch);
            } else if (moe_fast == 3) {
                loopy_launch_pdl(qwen4_moe_tn_down_w32_px_kernel<2u, 4u>, (d + 3u) >> 2, 128, dn_dual, stream,
                    topk_experts, topk_weights, top_k, n_experts, d, moe_ff, slot_inter,
                    down_qtype, down_p0, down_p1, down_p2, down_p3, moe_out, sh_d_p0, sh_d_p1, sh_gate_scratch);
            } else if (moe_fast == 2) {
                loopy_launch_pdl(qwen4_moe_t2_down_dual_px_kernel, (d + 3u) >> 2, 256, dn_dual, stream,
                    topk_experts, topk_weights, top_k, n_experts, d, moe_ff, slot_inter,
                    down_qtype, down_p0, down_p1, down_p2, down_p3, moe_out, sh_d_p0, sh_d_p1, sh_gate_scratch);
            } else {
                const size_t dn_smem = static_cast<size_t>(top_k + 2u) * moe_ff * sizeof(float);
                loopy_launch_pdl(direct_dn ? qwen4_moe_t2_down_reduce_px_kernel<false, false, true>
                                           : qwen4_moe_t2_down_reduce_px_kernel<false, false, false>,
                    (d + 3u) >> 2, 256, dn_smem, stream,
                    topk_experts, topk_weights, top_k, n_experts, d, moe_ff, slot_inter,
                    down_qtype, down_p0, down_p1, down_p2, down_p3, moe_out, sh_d_p0, sh_d_p1, sh_gate_scratch);
            }
            return 1;
        }
        if (n_tok == 1u && moe_fast >= 3) {
            const size_t gu_smem = static_cast<size_t>(d) * sizeof(float);
            const uint32_t rows = qwen4_moe_direct_rows(1u);
            const bool ldg256_sh = qwen4_ldg256_enabled()
                && gate_qtype == LOOPY_QTYPE_Q4_K && up_qtype == LOOPY_QTYPE_Q4_K
                && d == 2048u && qwen4_ptr32_aligned(gate_p0) && qwen4_ptr32_aligned(up_p0);
            loopy_launch_pdl(qwen4_moe_gate_up_kernel_for(1, ldg256_sh, direct_gu), dim3((moe_ff + rows - 1u) / rows, slots, 1u), rows * 32u, gu_smem, stream,
                topk_experts, 1u, top_k, n_experts, d, moe_ff, x,
                gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
                up_qtype, up_p0, up_p1, up_p2, up_p3,
                slot_inter, sh_qtype, sh_g_p0, sh_g_p1, sh_u_p0, sh_u_p1, sh_gate_inp, sh_gate_scratch);
            const size_t dn_smem = static_cast<size_t>(slots) * moe_ff * sizeof(float);
            if (moe_fast >= 4) {
                loopy_launch_pdl(qwen4_moe_tn_down_w32_px_kernel<1u, 8u>, (d + 7u) >> 3, 256, dn_smem, stream,
                    topk_experts, topk_weights, top_k, n_experts, d, moe_ff, slot_inter,
                    down_qtype, down_p0, down_p1, down_p2, down_p3, moe_out, sh_d_p0, sh_d_p1, sh_gate_scratch);
            } else {
                loopy_launch_pdl(qwen4_moe_tn_down_w32_px_kernel<1u, 4u>, (d + 3u) >> 2, 128, dn_smem, stream,
                    topk_experts, topk_weights, top_k, n_experts, d, moe_ff, slot_inter,
                    down_qtype, down_p0, down_p1, down_p2, down_p3, moe_out, sh_d_p0, sh_d_p1, sh_gate_scratch);
            }
            return 1;
        }
    }
    const int moe_d2 = qwen4_moe_d2_mode();
    if (moe_d2 > 0 && px && sh_qtype == LOOPY_QTYPE_Q8_0
        && d <= 2048u && (d & 7u) == 0u && top_k <= 16u && moe_ff == 512u
        && (n_tok == 2u || n_tok == 3u)) {
        const uint32_t row_tiles = (moe_ff + 3u) >> 2;
        const size_t gu_smem = static_cast<size_t>(d) * n_tok * sizeof(float);
        const bool ldg256_tn = qwen4_ldg256_enabled()
            && gate_qtype == LOOPY_QTYPE_Q4_K && up_qtype == LOOPY_QTYPE_Q4_K
            && d == 2048u && qwen4_ptr32_aligned(gate_p0) && qwen4_ptr32_aligned(up_p0);
        if (moe_bench_stage != 2) {
            if (n_tok == 2u) {
                auto gu2_k = direct_gu
                    ? qwen4_moe_t2_gate_up_swiglu_px_kernel<false, true>
                    : (ldg256_tn ? qwen4_moe_t2_gate_up_swiglu_px_kernel<true, false>
                                 : qwen4_moe_t2_gate_up_swiglu_px_kernel<false, false>);
                loopy_launch_pdl(gu2_k, row_tiles + 2u * top_k * row_tiles, 128, gu_smem, stream,
                    topk_experts, top_k, n_experts, d, moe_ff, x,
                    gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
                    up_qtype, up_p0, up_p1, up_p2, up_p3,
                    slot_inter, sh_g_p0, sh_g_p1, sh_u_p0, sh_u_p1, sh_gate_inp, sh_gate_scratch);
            } else {
                auto gu3_k = direct_gu
                    ? qwen4_moe_t3_gate_up_swiglu_px_kernel<false, true>
                    : (ldg256_tn ? qwen4_moe_t3_gate_up_swiglu_px_kernel<true, false>
                                 : qwen4_moe_t3_gate_up_swiglu_px_kernel<false, false>);
                loopy_launch_pdl(gu3_k, row_tiles + 3u * top_k * row_tiles, 128, gu_smem, stream,
                    topk_experts, top_k, n_experts, d, moe_ff, x,
                    gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
                    up_qtype, up_p0, up_p1, up_p2, up_p3,
                    slot_inter, sh_g_p0, sh_g_p1, sh_u_p0, sh_u_p1, sh_gate_inp, sh_gate_scratch);
            }
        }
        if (moe_bench_stage != 1) {
            if (moe_d2 == 3 && n_tok == 2u && down_qtype == LOOPY_QTYPE_Q4_K && top_k == 8u) {
                const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
                const size_t dedup_smem = static_cast<size_t>(2u * top_k + 2u) * moe_ff * sizeof(float);
                const uint32_t grid = qwen4_min_u32((d + 3u) >> 2, n_sm * 2u);
                loopy_launch_pdl(qwen4_moe_t2_down_dedup_exact_px_kernel<4u>,
                    grid, 128, dedup_smem, stream,
                    topk_experts, topk_weights, top_k, n_experts, d, moe_ff, slot_inter,
                    down_qtype, down_p0, down_p1, down_p2, down_p3, moe_out, sh_d_p0, sh_d_p1, sh_gate_scratch);
            } else if (moe_d2 == 2) {
                const size_t dn_smem = static_cast<size_t>(top_k + n_tok) * moe_ff * sizeof(float);
                if (n_tok == 2u) {
                    loopy_launch_pdl(qwen4_moe_tn_down_b128_px_kernel<2u>, (d + 1u) >> 1, 128, dn_smem, stream,
                        topk_experts, topk_weights, top_k, n_experts, d, moe_ff, slot_inter,
                        down_qtype, down_p0, down_p1, down_p2, down_p3, moe_out, sh_d_p0, sh_d_p1, sh_gate_scratch);
                } else {
                    loopy_launch_pdl(qwen4_moe_tn_down_b128_px_kernel<3u>, (d + 1u) >> 1, 128, dn_smem, stream,
                        topk_experts, topk_weights, top_k, n_experts, d, moe_ff, slot_inter,
                        down_qtype, down_p0, down_p1, down_p2, down_p3, moe_out, sh_d_p0, sh_d_p1, sh_gate_scratch);
                }
            } else {
                const size_t dn_smem = static_cast<size_t>(top_k + n_tok) * moe_ff * sizeof(float);
                if (n_tok == 2u) {
                    loopy_launch_pdl(qwen4_moe_t2_down_reduce_px_kernel<true, false, false>,
                        (d + 3u) >> 2, 256, dn_smem, stream,
                        topk_experts, topk_weights, top_k, n_experts, d, moe_ff, slot_inter,
                        down_qtype, down_p0, down_p1, down_p2, down_p3, moe_out, sh_d_p0, sh_d_p1, sh_gate_scratch);
                } else {
                    loopy_launch_pdl(qwen4_moe_t3_down_reduce_px_kernel<false, true>,
                        (d + 3u) >> 2, 256, dn_smem, stream,
                        topk_experts, topk_weights, top_k, n_experts, d, moe_ff, slot_inter,
                        down_qtype, down_p0, down_p1, down_p2, down_p3, moe_out, sh_d_p0, sh_d_p1, sh_gate_scratch);
                }
            }
        }
        return 1;
    }
    static const bool t2_fuse = getenv("LOOPY_QWEN4_MOE_T2_FUSE") != nullptr
        && getenv("LOOPY_QWEN4_MOE_T2_FUSE")[0] == '1';
    if (t2_fuse && n_tok == 2u && px && sh_qtype == LOOPY_QTYPE_Q8_0
        && d <= 2048u && (d & 7u) == 0u && top_k <= 16u && moe_ff == 512u) {
        const uint32_t row_tiles = (moe_ff + 3u) >> 2;
        const size_t gu_smem = static_cast<size_t>(d) * 2u * sizeof(float);
        const bool ldg256_t2 = qwen4_ldg256_enabled()
            && gate_qtype == LOOPY_QTYPE_Q4_K && up_qtype == LOOPY_QTYPE_Q4_K
            && d == 2048u && qwen4_ptr32_aligned(gate_p0) && qwen4_ptr32_aligned(up_p0);
        auto gu2_def = direct_gu
            ? qwen4_moe_t2_gate_up_swiglu_px_kernel<false, true>
            : (ldg256_t2 ? qwen4_moe_t2_gate_up_swiglu_px_kernel<true, false>
                         : qwen4_moe_t2_gate_up_swiglu_px_kernel<false, false>);
        if (moe_bench_stage != 2) {
            loopy_launch_pdl(gu2_def,
                row_tiles + 2u * top_k * row_tiles, 128, gu_smem, stream,
                topk_experts, top_k, n_experts, d, moe_ff, x,
                gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
                up_qtype, up_p0, up_p1, up_p2, up_p3,
                slot_inter, sh_g_p0, sh_g_p1, sh_u_p0, sh_u_p1, sh_gate_inp, sh_gate_scratch
            );
        }
        const size_t dn_smem = static_cast<size_t>(top_k + 2u) * moe_ff * sizeof(float);
        static const int down_pipe = [] {
            const char* e = getenv("LOOPY_QWEN4_MOE_DOWN_PIPE");
            return (e != nullptr && e[0] != '\0') ? atoi(e) : 1;
        }();
        auto dn_k = direct_dn
            ? qwen4_moe_t2_down_reduce_px_kernel<false, false, true>
            : ((down_pipe == 2)
                ? qwen4_moe_t2_down_reduce_px_kernel<true, true, false>
                : ((down_pipe == 1)
                    ? qwen4_moe_t2_down_reduce_px_kernel<true, false, false>
                    : qwen4_moe_t2_down_reduce_px_kernel<false, false, false>));
        if (moe_bench_stage != 1) {
            loopy_launch_pdl(dn_k,
                (d + 3u) >> 2, 256, dn_smem, stream,
                topk_experts, topk_weights, top_k, n_experts, d, moe_ff, slot_inter,
                down_qtype, down_p0, down_p1, down_p2, down_p3,
                moe_out, sh_d_p0, sh_d_p1, sh_gate_scratch
            );
        }
        return 1;
    }
    const size_t x_elem = px ? sizeof(float) : sizeof(__half);
    const size_t gu_smem = static_cast<size_t>(d) * x_elem;
    const uint32_t rows = qwen4_moe_direct_rows(n_tok);
    const bool ldg256_sh = px && qwen4_ldg256_enabled()
        && gate_qtype == LOOPY_QTYPE_Q4_K && up_qtype == LOOPY_QTYPE_Q4_K
        && d == 2048u && qwen4_ptr32_aligned(gate_p0) && qwen4_ptr32_aligned(up_p0);
    static const int moe_tfast = [] {
        const char* e = getenv("LOOPY_QWEN4_MOE_TFAST");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 2;
    }();
    static const int dn_rgrp_mode = [] {
        const char* e = getenv("LOOPY_QWEN4_MOE_DN_RGRP");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 2;
    }();
    const bool gu_tfast = (moe_tfast == 1 || moe_tfast == 2) && (n_tok >= 2u);
    if (moe_bench_stage != 2) {
        const uint32_t row_tiles = (moe_ff + rows - 1u) / rows;
        const dim3 gu_grid = gu_tfast ? dim3(n_tok, slots, row_tiles) : dim3(row_tiles, slots, n_tok);
        auto gu_k = gu_tfast
            ? qwen4_moe_gate_up_kernel_for_t<true>(px, ldg256_sh, direct_gu)
            : qwen4_moe_gate_up_kernel_for_t<false>(px, ldg256_sh, direct_gu);
        loopy_launch_pdl(gu_k,
            gu_grid, rows * 32u, gu_smem, stream,
            topk_experts, n_tok, top_k, n_experts, d, moe_ff, x,
            gate_qtype, gate_p0, gate_p1, gate_p2, gate_p3,
            up_qtype, up_p0, up_p1, up_p2, up_p3,
            slot_inter,
            sh_qtype, sh_g_p0, sh_g_p1, sh_u_p0, sh_u_p1, sh_gate_inp, sh_gate_scratch
        );
    }
    const size_t dn_smem = static_cast<size_t>(slots) * moe_ff * x_elem;
    static const int down_pipe = [] {
        const char* e = getenv("LOOPY_QWEN4_MOE_DOWN_PIPE");
        return (e != nullptr && e[0] != '\0') ? atoi(e) : 1;
    }();
    if (moe_bench_stage != 1) {
        const bool dn_mr_qtype = (down_qtype == LOOPY_QTYPE_Q4_K
            || down_qtype == LOOPY_QTYPE_Q6_K || down_qtype == LOOPY_QTYPE_Q8_0);
        if (dn_rgrp_mode != 0 && px != 0 && n_tok >= 2u && !direct_dn && dn_mr_qtype
            && sh_qtype == LOOPY_QTYPE_Q8_0 && (moe_ff % 256u) == 0u) {
            const bool pre_sh = (down_pipe != 0);
            auto dn_mr_k = pre_sh
                ? qwen4_moe_1tok_down_reduce_mr_kernel<2u, true>
                : qwen4_moe_1tok_down_reduce_mr_kernel<2u, false>;
            loopy_launch_pdl(dn_mr_k, dim3((d + 7u) >> 3, n_tok), 256u, dn_smem, stream,
                topk_experts, topk_weights, n_tok, top_k, n_experts, d, moe_ff, slot_inter,
                down_qtype, down_p0, down_p1, down_p2, down_p3,
                moe_out,
                sh_qtype, sh_d_p0, sh_d_p1, sh_gate_scratch
            );
        } else {
            auto dn1_k = px
                ? (direct_dn
                    ? qwen4_moe_1tok_down_reduce_kernel<true, false, false, true>
                    : ((down_pipe == 2)
                        ? qwen4_moe_1tok_down_reduce_kernel<true, true, true, false>
                        : ((down_pipe == 1)
                            ? qwen4_moe_1tok_down_reduce_kernel<true, true, false, false>
                            : qwen4_moe_1tok_down_reduce_kernel<true, false, false, false>)))
                : qwen4_moe_1tok_down_reduce_kernel<false, false, false, false>;
            loopy_launch_pdl(dn1_k, dim3((d + rows - 1u) / rows, n_tok), rows * 64u, dn_smem, stream,
                topk_experts, topk_weights, n_tok, top_k, n_experts, d, moe_ff, slot_inter,
                down_qtype, down_p0, down_p1, down_p2, down_p3,
                moe_out,
                sh_qtype, sh_d_p0, sh_d_p1, sh_gate_scratch
            );
        }
    }
    return 1;
}

} // extern "C"

struct alignas(16) Qwen4MoeBatch16Plan {
    uint32_t n_chunks;
    int32_t chunk_exp[192];
    uint8_t chunk_cnt[192];
    uint8_t chunk_tok[192][4];
    uint8_t chunk_smask[192][4];
    uint8_t chunk_bslot[192][4];
};
static_assert(sizeof(Qwen4MoeBatch16Plan) <= 200704u, "Qwen4MoeBatch16Plan exceeds plan_buf");

__global__ void __launch_bounds__(256) qwen4_moe_b16_dedup_prep_kernel(
    const int32_t* __restrict__ topk_experts,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    const float* __restrict__ x,
    const float* __restrict__ sh_gate_inp,
    float* __restrict__ sh_gate_out,
    Qwen4MoeBatch16Plan* __restrict__ plan
) {
    __shared__ uint32_t s_tmask[256];
    __shared__ uint32_t s_smask[256][4];
    __shared__ uint32_t s_warp_cnt[8];
    __shared__ float s_red[8];
    LOOPY_PDL_ENTRY();
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;

    if (blockIdx.x >= 1u) {
        const uint32_t t = blockIdx.x - 1u;
        if (t < n_tok) {
            if (sh_gate_inp != nullptr) {
                const float* xt = x + static_cast<size_t>(t) * d;
                float gdot = 0.0f;
                if (tid < 128u) {
                    for (uint32_t i = tid; i < d; i += 128u) {
                        gdot = fmaf(__ldg(&sh_gate_inp[i]), loopy_ld_act(&xt[i]), gdot);
                    }
                }
                gdot = block_reduce_sum(gdot, s_red);
                if (tid == 0u) sh_gate_out[t] = qwen4_sigmoid_f32(gdot);
            } else if (tid == 0u) {
                sh_gate_out[t] = 1.0f;
            }
        }
        return;
    }

    const uint32_t total = n_tok * top_k;
    s_tmask[tid] = 0u;
    s_smask[tid][0] = 0u;
    s_smask[tid][1] = 0u;
    s_smask[tid][2] = 0u;
    s_smask[tid][3] = 0u;
    __syncthreads();

    if (tid < total) {
        const int32_t e = loopy_ld_act(&topk_experts[tid]);
        if (e >= 0 && static_cast<uint32_t>(e) < n_experts) {
            const uint32_t t = tid / top_k;
            const uint32_t s = tid - t * top_k;
            atomicOr(&s_tmask[e], 1u << t);
            atomicOr(&s_smask[e][t >> 2], 1u << ((t & 3u) * 8u + s));
        }
    }
    __syncthreads();

    uint32_t m = (tid < n_experts) ? s_tmask[tid] : 0u;
    const bool active = (m != 0u);
    const uint32_t c = active ? static_cast<uint32_t>(__popc(m)) : 0u;
    const uint32_t my_nc = (c + 3u) >> 2;
    uint32_t w_inc = my_nc;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t o = __shfl_up_sync(0xFFFFFFFFu, w_inc, off);
        if (lane >= static_cast<uint32_t>(off)) w_inc += o;
    }
    if (lane == 31u) s_warp_cnt[warp] = w_inc;
    __syncthreads();

    const uint32_t shexp_chunks = (n_tok + 3u) >> 2;
    if (tid == 0u) {
        uint32_t run = shexp_chunks;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            const uint32_t wc = s_warp_cnt[w];
            s_warp_cnt[w] = run;
            run += wc;
        }
        plan->n_chunks = (run <= 192u) ? run : 192u;
        for (uint32_t sc = 0u; sc < shexp_chunks; ++sc) {
            const uint32_t c_base = sc * 4u;
            const uint32_t tc = min(4u, n_tok - c_base);
            plan->chunk_exp[sc] = -1;
            plan->chunk_cnt[sc] = static_cast<uint8_t>(tc);
            for (uint32_t k = 0u; k < tc; ++k) {
                plan->chunk_tok[sc][k] = static_cast<uint8_t>(c_base + k);
                plan->chunk_smask[sc][k] = 0u;
                plan->chunk_bslot[sc][k] = static_cast<uint8_t>(top_k);
            }
        }
    }
    __syncthreads();

    if (active) {
        const uint32_t base_c = s_warp_cnt[warp] + (w_inc - my_nc);
        uint32_t mm = m;
        for (uint32_t ch = 0u; ch < my_nc; ++ch) {
            const uint32_t ci = base_c + ch;
            if (ci >= 192u) break;
            plan->chunk_exp[ci] = static_cast<int32_t>(tid);
            uint32_t kc = 0u;
            while (mm != 0u && kc < 4u) {
                const uint32_t t = static_cast<uint32_t>(__ffs(static_cast<int>(mm)) - 1);
                mm &= (mm - 1u);
                const uint32_t sm = (s_smask[tid][t >> 2] >> ((t & 3u) * 8u)) & 0xFFu;
                plan->chunk_tok[ci][kc] = static_cast<uint8_t>(t);
                plan->chunk_smask[ci][kc] = static_cast<uint8_t>(sm);
                plan->chunk_bslot[ci][kc] = static_cast<uint8_t>((sm != 0u) ? (__ffs(static_cast<int>(sm)) - 1) : 0);
                ++kc;
            }
            plan->chunk_cnt[ci] = static_cast<uint8_t>(kc);
        }
    }
}

template <int UP_QT>
__global__ void __launch_bounds__(256, 3) qwen4_moe_dedup_b16_gate_up_v5_kernel(
    const Qwen4MoeBatch16Plan* __restrict__ plan,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* __restrict__ x,
    const void* gate_p0, const void* gate_p1,
    const void* up_p0, const void* up_p1, const void* up_p2, const void* up_p3,
    float* __restrict__ slot_inter,
    const void* sh_g_p0, const void* sh_g_p1, const void* sh_u_p0, const void* sh_u_p1
) {
    (void)n_tok;
    extern __shared__ float4 qwen4_gu_v5_sx[];
    __shared__ uint8_t s_ti[4];
    __shared__ uint8_t s_smi[4];
    LOOPY_PDL_ENTRY();

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t slots = top_k + 1u;
    const uint32_t n_r_tiles = (moe_ff + 15u) >> 4;
    const uint32_t nc = loopy_ld_act(&plan->n_chunks);
    const uint32_t total_tiles = nc * n_r_tiles;

    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint32_t d4 = d >> 2;
    const uint32_t nb_d = d >> 8;
    const uint2* g_qs_u2 = reinterpret_cast<const uint2*>(gate_p0);
    const uint4* g_sc_dm = reinterpret_cast<const uint4*>(gate_p1);
    const uint2* u_qs_u2 = reinterpret_cast<const uint2*>(up_p0);
    const uint4* u_sc_dm = reinterpret_cast<const uint4*>(up_p1);
    const uint8_t* u_ql = reinterpret_cast<const uint8_t*>(up_p0);
    const uint8_t* u_qh = reinterpret_cast<const uint8_t*>(up_p1);
    const int8_t* u_sc = reinterpret_cast<const int8_t*>(up_p2);
    const __half* u_d_arr = reinterpret_cast<const __half*>(up_p3);
    const uint2* sh_g_qs = reinterpret_cast<const uint2*>(sh_g_p0);
    const __half* sh_g_sc = reinterpret_cast<const __half*>(sh_g_p1);
    const uint2* sh_u_qs = reinterpret_cast<const uint2*>(sh_u_p0);
    const __half* sh_u_sc = reinterpret_cast<const __half*>(sh_u_p1);

    for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const uint32_t r_tile = tile / nc;
        const uint32_t c_idx = tile - r_tile * nc;
        const int32_t exp_id = loopy_ld_act(&plan->chunk_exp[c_idx]);
        const bool is_shexp = (exp_id < 0);
        uint32_t tc = static_cast<uint32_t>(loopy_ld_act(&plan->chunk_cnt[c_idx]));
        if (tc == 0u || (!is_shexp && static_cast<uint32_t>(exp_id) >= n_experts)) continue;
        if (tc > 4u) tc = 4u;

        if (tid < tc) {
            s_ti[tid] = loopy_ld_act(&plan->chunk_tok[c_idx][tid]);
            s_smi[tid] = loopy_ld_act(&plan->chunk_smask[c_idx][tid]);
        }
        __syncthreads();

        const uint32_t tot4 = tc * d4;
        for (uint32_t idx = tid; idx < tot4; idx += 256u) {
            const uint32_t k = idx >> 9;
            const uint32_t j = idx & 511u;
            const uint32_t ti = static_cast<uint32_t>(s_ti[k]);
            qwen4_gu_v5_sx[k * 512u + qwen4_swz_f4(j)] = loopy_ld_act(&x4[static_cast<size_t>(ti) * d4 + j]);
        }
        __syncthreads();

        for (uint32_t rr = 0u; rr < 2u; ++rr) {
            const uint32_t r = r_tile * 16u + warp * 2u + rr;
            if (r >= moe_ff) continue;

            float ga[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float ua[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (!is_shexp) {
                const size_t row_blk = (static_cast<size_t>(exp_id) * moe_ff + r) * nb_d;
                const uint32_t blk_lane = lane >> 4;
                const uint32_t sub_lane = lane & 15u;
                if constexpr (UP_QT == LOOPY_QTYPE_Q4_K) {
                    const uint32_t g = sub_lane >> 2;
                    const uint32_t c = sub_lane & 3u;
                    const uint32_t gc_off = g * 16u + c * 2u;
                    for (uint32_t b = blk_lane; b < nb_d; b += 2u) {
                        const size_t gi = row_blk + b;
                        const uint4 g_scdm = __ldg(&g_sc_dm[gi]);
                        const uint2 g_qp = __ldg(&g_qs_u2[gi * 16u + sub_lane]);
                        const uint4 u_scdm = __ldg(&u_sc_dm[gi]);
                        const uint2 u_qp = __ldg(&u_qs_u2[gi * 16u + sub_lane]);
                        Qwen4Q4KUnpacked gu, uu;
                        qwen4_px_unpack_q4_k_halfwarp(g_scdm, g_qp, sub_lane, gu);
                        qwen4_px_unpack_q4_k_halfwarp(u_scdm, u_qp, sub_lane, uu);
                        const uint32_t base = (b << 6) + gc_off;
                        const uint32_t s_l0 = qwen4_swz_f4(base);
                        const uint32_t s_l1 = qwen4_swz_f4(base + 1u);
                        const uint32_t s_h0 = qwen4_swz_f4(base + 8u);
                        const uint32_t s_h1 = qwen4_swz_f4(base + 9u);
#pragma unroll
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            if (k < tc) {
                                const float4* sxk = &qwen4_gu_v5_sx[k * 512u];
                                const float4 l0 = sxk[s_l0];
                                const float4 l1 = sxk[s_l1];
                                const float4 h0 = sxk[s_h0];
                                const float4 h1 = sxk[s_h1];
                                ga[k] += qwen4_px_dot_q4_k_from_regs(gu, l0, l1, h0, h1);
                                ua[k] += qwen4_px_dot_q4_k_from_regs(uu, l0, l1, h0, h1);
                            }
                        }
                    }
                } else {
                    for (uint32_t b = blk_lane; b < nb_d; b += 2u) {
                        const size_t gi = row_blk + b;
                        const uint4 g_scdm = __ldg(&g_sc_dm[gi]);
                        const uint2 g_qp = __ldg(&g_qs_u2[gi * 16u + sub_lane]);
                        Qwen4Q4KUnpacked gu;
                        qwen4_px_unpack_q4_k_halfwarp(g_scdm, g_qp, sub_lane, gu);
#pragma unroll
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            if (k < tc) {
                                ga[k] += qwen4_px_dot_q4_k_unpacked_swz(
                                    gu, &qwen4_gu_v5_sx[k * 512u], b << 6, sub_lane);
                            }
                        }
                    }
                    for (uint32_t b = blk_lane; b < nb_d; b += 2u) {
                        const size_t gi = row_blk + b;
                        int32_t q1, q2, q3, q4, s0, s2, s4, s6;
                        unpack_q6_k_halfwarp(
                            u_ql + gi * 128u, u_qh + gi * 64u, u_sc + gi * 16u,
                            sub_lane, q1, q2, q3, q4, s0, s2, s4, s6);
                        const float df = __half2float(__ldg(&u_d_arr[gi]));
#pragma unroll
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            if (k < tc) {
                                ua[k] += df * qwen4_dot_q6_k_unpacked_f32_swz(
                                    q1, q2, q3, q4, s0, s2, s4, s6,
                                    &qwen4_gu_v5_sx[k * 512u], b << 6, sub_lane);
                            }
                        }
                    }
                }
            } else {
                const uint32_t nb_q8 = d >> 5;
                const uint32_t blk_lane = lane >> 2;
                const uint32_t sub = lane & 3u;
                const size_t row_blk = static_cast<size_t>(r) * nb_q8;
                for (uint32_t b = blk_lane; b < nb_q8; b += 8u) {
                    const uint32_t x_off = (b * 4u + sub) * 2u;
                    float wg[8], wu[8];
                    qwen4_px_w8(__ldg(&sh_g_qs[(row_blk + b) * 4u + sub]), wg);
                    const float dsg = __half2float(__ldg(&sh_g_sc[row_blk + b]));
                    qwen4_px_w8(__ldg(&sh_u_qs[(row_blk + b) * 4u + sub]), wu);
                    const float dsu = __half2float(__ldg(&sh_u_sc[row_blk + b]));
#pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        if (k < tc) {
                            const float4* sxk = &qwen4_gu_v5_sx[k * 512u];
                            const float4 x0 = sxk[qwen4_swz_f4(x_off)];
                            const float4 x1 = sxk[qwen4_swz_f4(x_off + 1u)];
                            ga[k] = fmaf(dsg, qwen4_px_dot8_w(wg, x0, x1), ga[k]);
                            ua[k] = fmaf(dsu, qwen4_px_dot8_w(wu, x0, x1), ua[k]);
                        }
                    }
                }
            }
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                if (k < tc) {
                    const float gv = warp_reduce_sum(ga[k]);
                    const float uv = warp_reduce_sum(ua[k]);
                    if (lane == 0u) {
                        const float sw = qwen4_silu_f32(gv) * uv;
                        const uint32_t ti = static_cast<uint32_t>(s_ti[k]);
                        if (is_shexp) {
                            slot_inter[(static_cast<size_t>(ti) * slots + top_k) * moe_ff + r] = sw;
                        } else {
                            uint32_t sm = static_cast<uint32_t>(s_smi[k]);
                            for (; sm != 0u; sm &= (sm - 1u)) {
                                const uint32_t s = static_cast<uint32_t>(__ffs(static_cast<int>(sm)) - 1);
                                slot_inter[(static_cast<size_t>(ti) * slots + s) * moe_ff + r] = sw;
                            }
                        }
                    }
                }
            }
        }
        if (tile + gridDim.x < total_tiles) __syncthreads();
    }
}

template <int DN_QT>
__global__ void __launch_bounds__(256, 4) qwen4_moe_dedup_b16_down_proj_v5_kernel(
    const Qwen4MoeBatch16Plan* __restrict__ plan,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    uint32_t moe_ff,
    const float* __restrict__ slot_inter,
    const void* down_p0, const void* down_p1, const void* down_p2, const void* down_p3,
    float* __restrict__ slot_out,
    const void* sh_d_p0, const void* sh_d_p1
) {
    (void)n_tok;
    extern __shared__ float4 qwen4_dn_sx[];
    __shared__ uint8_t s_ti[4];
    __shared__ uint8_t s_smi[4];
    __shared__ uint8_t s_bslot[4];
    LOOPY_PDL_ENTRY();

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t slots = top_k + 1u;
    const uint32_t nc = loopy_ld_act(&plan->n_chunks);
    const uint32_t n_r_tiles = (d + 31u) >> 5;
    const uint32_t total_tiles = nc * n_r_tiles;
    const uint32_t ff4 = moe_ff >> 2;
    const uint32_t nb_ff = moe_ff >> 8;
    const float4* si4 = reinterpret_cast<const float4*>(slot_inter);
    const uint2* d_w_u2 = reinterpret_cast<const uint2*>(down_p0);
    const uint4* d_sc_dm = reinterpret_cast<const uint4*>(down_p1);
    const uint8_t* d_ql = reinterpret_cast<const uint8_t*>(down_p0);
    const uint8_t* d_qh = reinterpret_cast<const uint8_t*>(down_p1);
    const int8_t* d_sc = reinterpret_cast<const int8_t*>(down_p2);
    const __half* d_arr = reinterpret_cast<const __half*>(down_p3);
    const uint2* r_qs = reinterpret_cast<const uint2*>(sh_d_p0);
    const __half* sh_sc = reinterpret_cast<const __half*>(sh_d_p1);

    for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const uint32_t r_tile = tile / nc;
        const uint32_t c_idx = tile - r_tile * nc;
        const int32_t exp_id = loopy_ld_act(&plan->chunk_exp[c_idx]);
        const bool is_shexp = (exp_id < 0);
        uint32_t tc = static_cast<uint32_t>(loopy_ld_act(&plan->chunk_cnt[c_idx]));
        if (tc == 0u || (!is_shexp && static_cast<uint32_t>(exp_id) >= n_experts)) continue;
        if (tc > 4u) tc = 4u;

        if (tid < tc) {
            s_ti[tid] = loopy_ld_act(&plan->chunk_tok[c_idx][tid]);
            s_smi[tid] = loopy_ld_act(&plan->chunk_smask[c_idx][tid]);
            s_bslot[tid] = loopy_ld_act(&plan->chunk_bslot[c_idx][tid]);
        }
        __syncthreads();

        const uint32_t tot4 = tc * ff4;
        for (uint32_t i = tid; i < tot4; i += 256u) {
            const uint32_t c = i >> 7;
            const uint32_t j = i & 127u;
            const uint32_t ti = static_cast<uint32_t>(s_ti[c]);
            const uint32_t bs = static_cast<uint32_t>(s_bslot[c]);
            qwen4_dn_sx[(c << 7) + qwen4_swz_f4(j)] = loopy_ld_act(&si4[(static_cast<size_t>(ti) * slots + bs) * ff4 + j]);
        }
        __syncthreads();

        for (uint32_t rr = 0u; rr < 4u; ++rr) {
            const uint32_t r = r_tile * 32u + warp * 4u + rr;
            if (r >= d) continue;

            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (!is_shexp) {
                const uint32_t b = lane >> 4;
                const uint32_t sub_lane = lane & 15u;
                const size_t gi = (static_cast<size_t>(exp_id) * d + r) * nb_ff + b;
                if constexpr (DN_QT == LOOPY_QTYPE_Q4_K) {
                    const uint4 scdm = __ldg(&d_sc_dm[gi]);
                    const uint2 qp = __ldg(&d_w_u2[gi * 16u + sub_lane]);
                    Qwen4Q4KUnpacked wu;
                    qwen4_px_unpack_q4_k_halfwarp(scdm, qp, sub_lane, wu);
#pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        if (k < tc) {
                            acc[k] = qwen4_px_dot_q4_k_unpacked_swz(
                                wu, &qwen4_dn_sx[k << 7], b << 6, sub_lane);
                        }
                    }
                } else {
                    int32_t q1, q2, q3, q4, s0, s2, s4, s6;
                    unpack_q6_k_halfwarp(
                        d_ql + gi * 128u, d_qh + gi * 64u, d_sc + gi * 16u,
                        sub_lane, q1, q2, q3, q4, s0, s2, s4, s6);
                    const float df = __half2float(__ldg(&d_arr[gi]));
#pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        if (k < tc) {
                            acc[k] = df * qwen4_dot_q6_k_unpacked_f32_swz(
                                q1, q2, q3, q4, s0, s2, s4, s6,
                                &qwen4_dn_sx[k << 7], b << 6, sub_lane);
                        }
                    }
                }
            } else {
                const uint32_t blk_lane = lane >> 2;
                const uint32_t sub = lane & 3u;
                const size_t row_blk = static_cast<size_t>(r) * 16u;
                const uint32_t b0 = blk_lane;
                const uint32_t b1 = blk_lane + 8u;
                const uint32_t idx0 = (b0 * 4u + sub) * 2u;
                const uint32_t idx1 = (b1 * 4u + sub) * 2u;
                float w0[8], w1[8];
                qwen4_px_w8(__ldg(&r_qs[(row_blk + b0) * 4u + sub]), w0);
                const float ds0 = __half2float(__ldg(&sh_sc[row_blk + b0]));
                qwen4_px_w8(__ldg(&r_qs[(row_blk + b1) * 4u + sub]), w1);
                const float ds1 = __half2float(__ldg(&sh_sc[row_blk + b1]));
#pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    if (k < tc) {
                        const float4* sxk = &qwen4_dn_sx[k << 7];
                        const float4 x0a = sxk[qwen4_swz_f4(idx0)];
                        const float4 x0b = sxk[qwen4_swz_f4(idx0 + 1u)];
                        const float4 x1a = sxk[qwen4_swz_f4(idx1)];
                        const float4 x1b = sxk[qwen4_swz_f4(idx1 + 1u)];
                        acc[k] = fmaf(ds1, qwen4_px_dot8_w(w1, x1a, x1b),
                                 fmaf(ds0, qwen4_px_dot8_w(w0, x0a, x0b), 0.0f));
                    }
                }
            }
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                if (k < tc) {
                    const float dot = warp_reduce_sum(acc[k]);
                    if (lane == 0u) {
                        const uint32_t ti = static_cast<uint32_t>(s_ti[k]);
                        if (is_shexp) {
                            slot_out[(static_cast<size_t>(ti) * slots + top_k) * d + r] = dot;
                        } else {
                            uint32_t sm = static_cast<uint32_t>(s_smi[k]);
                            for (; sm != 0u; sm &= (sm - 1u)) {
                                const uint32_t s = static_cast<uint32_t>(__ffs(static_cast<int>(sm)) - 1);
                                slot_out[(static_cast<size_t>(ti) * slots + s) * d + r] = dot;
                            }
                        }
                    }
                }
            }
        }
        if (tile + gridDim.x < total_tiles) __syncthreads();
    }
}

__global__ void __launch_bounds__(64) qwen4_moe_dedup_b16_reduce_kernel(
    const int32_t* __restrict__ topk_experts,
    const float* __restrict__ topk_weights,
    const float* __restrict__ sh_gate,
    uint32_t n_tok,
    uint32_t top_k,
    uint32_t n_experts,
    uint32_t d,
    const float* __restrict__ slot_out,
    float* __restrict__ moe_out
) {
    __shared__ int32_t s_exp[8];
    __shared__ float s_w[8];
    __shared__ float s_shg;
    LOOPY_PDL_ENTRY();

    const uint32_t t = blockIdx.y;
    const uint32_t r4 = blockIdx.x * 64u + threadIdx.x;
    const uint32_t d4 = d >> 2;
    if (t >= n_tok) return;

    if (threadIdx.x < top_k) {
        s_exp[threadIdx.x] = loopy_ld_act(&topk_experts[static_cast<size_t>(t) * top_k + threadIdx.x]);
        s_w[threadIdx.x] = loopy_ld_act(&topk_weights[static_cast<size_t>(t) * top_k + threadIdx.x]);
    }
    if (threadIdx.x == 0u) {
        s_shg = loopy_ld_act(&sh_gate[t]);
    }
    __syncthreads();
    if (r4 >= d4) return;

    const uint32_t slots = top_k + 1u;
    const float4* sp4 = reinterpret_cast<const float4*>(slot_out + static_cast<size_t>(t) * slots * d) + r4;
    float4 s[8];
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const int32_t e = s_exp[i];
        if (e >= 0 && static_cast<uint32_t>(e) < n_experts) {
            const float4 v = loopy_ld_act(&sp4[static_cast<size_t>(i) * d4]);
            const float w = s_w[i];
            s[i] = make_float4(w * v.x, w * v.y, w * v.z, w * v.w);
        } else {
            s[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    const float4 shv = loopy_ld_act(&sp4[static_cast<size_t>(top_k) * d4]);
    const float wsh = s_shg;
    const float ax = ((s[0].x + s[2].x) + (s[1].x + s[3].x)) + fmaf(wsh, shv.x, (s[4].x + s[6].x) + (s[5].x + s[7].x));
    const float ay = ((s[0].y + s[2].y) + (s[1].y + s[3].y)) + fmaf(wsh, shv.y, (s[4].y + s[6].y) + (s[5].y + s[7].y));
    const float az = ((s[0].z + s[2].z) + (s[1].z + s[3].z)) + fmaf(wsh, shv.z, (s[4].z + s[6].z) + (s[5].z + s[7].z));
    const float aw = ((s[0].w + s[2].w) + (s[1].w + s[3].w)) + fmaf(wsh, shv.w, (s[4].w + s[6].w) + (s[5].w + s[7].w));
    reinterpret_cast<float4*>(moe_out + static_cast<size_t>(t) * d)[r4] = make_float4(ax, ay, az, aw);
}

extern "C" int32_t loopy_cuda_qwen4_moe_shexp_fused_batched(
    uint64_t stream, uint64_t topk_experts, uint64_t topk_weights,
    uint32_t n_tok, uint32_t top_k, uint32_t n_experts, uint32_t d, uint32_t moe_ff,
    uint64_t x,
    int32_t gate_qtype, uint64_t gate_p0, uint64_t gate_p1, uint64_t gate_p2, uint64_t gate_p3,
    int32_t up_qtype,   uint64_t up_p0,   uint64_t up_p1,   uint64_t up_p2,   uint64_t up_p3,
    int32_t down_qtype, uint64_t down_p0, uint64_t down_p1, uint64_t down_p2, uint64_t down_p3,
    uint64_t sh_gate_inp, int32_t sh_qtype,
    uint64_t sh_g_p0, uint64_t sh_g_p1, uint64_t sh_u_p0, uint64_t sh_u_p1, uint64_t sh_d_p0, uint64_t sh_d_p1,
    uint32_t shexp_ff, uint64_t slot_inter, uint64_t slot_out, uint64_t moe_out, uint64_t plan_buf
) {
    (void)gate_p2;
    (void)gate_p3;
    static const bool enabled = getenv("LOOPY_QWEN4_BATCH_MOE_DEDUP") == nullptr
        || getenv("LOOPY_QWEN4_BATCH_MOE_DEDUP")[0] != '0';
    static const bool no_fuse = getenv("LOOPY_QWEN4_NO_SHEXP_FUSE") != nullptr;
    if (!enabled || no_fuse || plan_buf == 0ULL || slot_out == 0ULL) return -1;
    const bool px = (qwen4_px_flags() & 2) != 0;
    const bool up_q4 = (up_qtype == LOOPY_QTYPE_Q4_K);
    const bool up_ok = up_q4 || (up_qtype == LOOPY_QTYPE_Q6_K);
    const bool dn_q4 = (down_qtype == LOOPY_QTYPE_Q4_K);
    const bool dn_ok = dn_q4 || (down_qtype == LOOPY_QTYPE_Q6_K);
    if (!px || n_tok < 5u || n_tok > 16u || top_k != 8u || n_experts == 0u || n_experts > 256u
        || moe_ff != 512u || shexp_ff != 512u
        || sh_qtype != LOOPY_QTYPE_Q8_0 || d != 2048u
        || gate_qtype != LOOPY_QTYPE_Q4_K || !up_ok || !dn_ok
        || !qwen4_ptr32_aligned(reinterpret_cast<const void*>(static_cast<uintptr_t>(gate_p0)))
        || (up_q4 && !qwen4_ptr32_aligned(reinterpret_cast<const void*>(static_cast<uintptr_t>(up_p0))))
        || (dn_q4 && !qwen4_ptr32_aligned(reinterpret_cast<const void*>(static_cast<uintptr_t>(down_p0))))) {
        return -1;
    }

    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    const int32_t* t_exp = reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(topk_experts));
    const float* t_w = reinterpret_cast<const float*>(static_cast<uintptr_t>(topk_weights));
    const float* x_f = reinterpret_cast<const float*>(static_cast<uintptr_t>(x));
    float* si_f = reinterpret_cast<float*>(static_cast<uintptr_t>(slot_inter));
    float* so_f = reinterpret_cast<float*>(static_cast<uintptr_t>(slot_out));
    float* out_f = reinterpret_cast<float*>(static_cast<uintptr_t>(moe_out));
    Qwen4MoeBatch16Plan* plan = reinterpret_cast<Qwen4MoeBatch16Plan*>(static_cast<uintptr_t>(plan_buf));
    const uint32_t slots = top_k + 1u;
    float* sh_gate_scratch = si_f + static_cast<size_t>(n_tok) * slots * moe_ff;
    const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
    const uint32_t gu_grid = qwen4_min_u32(2048u, n_sm * 3u);
    const uint32_t dn_grid = qwen4_min_u32(2048u, n_sm * 4u);

    cudaError_t err = loopy_launch_pdl(
        qwen4_moe_b16_dedup_prep_kernel,
        dim3(1u + n_tok), dim3(256u), 0, st,
        t_exp, n_tok, top_k, n_experts, d,
        x_f,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(sh_gate_inp)),
        sh_gate_scratch,
        plan
    );
    if (err != cudaSuccess) return static_cast<int32_t>(err);
    const size_t gu_smem = 4u * 512u * sizeof(float4);
    auto gu_kern = up_q4
        ? qwen4_moe_dedup_b16_gate_up_v5_kernel<LOOPY_QTYPE_Q4_K>
        : qwen4_moe_dedup_b16_gate_up_v5_kernel<LOOPY_QTYPE_Q6_K>;
    err = loopy_launch_pdl(
        gu_kern,
        dim3(gu_grid), dim3(256u), gu_smem, st,
        plan, n_tok, top_k, n_experts, d, moe_ff, x_f,
        reinterpret_cast<const void*>(static_cast<uintptr_t>(gate_p0)),
        reinterpret_cast<const void*>(static_cast<uintptr_t>(gate_p1)),
        reinterpret_cast<const void*>(static_cast<uintptr_t>(up_p0)),
        reinterpret_cast<const void*>(static_cast<uintptr_t>(up_p1)),
        reinterpret_cast<const void*>(static_cast<uintptr_t>(up_p2)),
        reinterpret_cast<const void*>(static_cast<uintptr_t>(up_p3)),
        si_f,
        reinterpret_cast<const void*>(static_cast<uintptr_t>(sh_g_p0)),
        reinterpret_cast<const void*>(static_cast<uintptr_t>(sh_g_p1)),
        reinterpret_cast<const void*>(static_cast<uintptr_t>(sh_u_p0)),
        reinterpret_cast<const void*>(static_cast<uintptr_t>(sh_u_p1))
    );
    if (err != cudaSuccess) return static_cast<int32_t>(err);
    const size_t dn_smem = 4u * (moe_ff >> 2) * sizeof(float4);
    auto dn_kern = dn_q4
        ? qwen4_moe_dedup_b16_down_proj_v5_kernel<LOOPY_QTYPE_Q4_K>
        : qwen4_moe_dedup_b16_down_proj_v5_kernel<LOOPY_QTYPE_Q6_K>;
    err = loopy_launch_pdl(
        dn_kern,
        dim3(dn_grid), dim3(256u), dn_smem, st,
        plan, n_tok, top_k, n_experts, d, moe_ff, si_f,
        reinterpret_cast<const void*>(static_cast<uintptr_t>(down_p0)),
        reinterpret_cast<const void*>(static_cast<uintptr_t>(down_p1)),
        reinterpret_cast<const void*>(static_cast<uintptr_t>(down_p2)),
        reinterpret_cast<const void*>(static_cast<uintptr_t>(down_p3)),
        so_f,
        reinterpret_cast<const void*>(static_cast<uintptr_t>(sh_d_p0)),
        reinterpret_cast<const void*>(static_cast<uintptr_t>(sh_d_p1))
    );
    if (err != cudaSuccess) return static_cast<int32_t>(err);
    const dim3 red_grid(((d >> 2) + 63u) >> 6, n_tok);
    err = loopy_launch_pdl(
        qwen4_moe_dedup_b16_reduce_kernel,
        red_grid, dim3(64u), 0, st,
        t_exp, t_w, sh_gate_scratch, n_tok, top_k, n_experts, d, so_f, out_f
    );
    if (err != cudaSuccess) return static_cast<int32_t>(err);
    return static_cast<int32_t>(cudaGetLastError());
}

extern "C" {

void launch_qwen4_shexp_swiglu_add(
    cudaStream_t stream,
    const float* x,
    const float* gate_inp_shexp,
    int qtype,
    const void* g_p0, const void* g_p1,
    const void* u_p0, const void* u_p1,
    const void* d_p0, const void* d_p1,
    uint32_t d,
    uint32_t shexp_ff,
    uint32_t n_tok,
    float* shexp_inter,
    float* out_accum
) {
    if (n_tok == 0u || d == 0u || shexp_ff == 0u) return;

    if (n_tok > 16u && !qwen4_is_stream_capturing(stream)) {
        if (qwen4_try_shexp_cublas_prefill(
                stream, x, gate_inp_shexp, qtype,
                g_p0, g_p1, u_p0, u_p1, d_p0, d_p1,
                d, shexp_ff, n_tok, shexp_inter, out_accum)) {
            return;
        }
    }

    const uint32_t n_tiles = (n_tok + 7u) / 8u;
    const uint32_t tc_max = qwen4_min_u32(8u, n_tok);

    {
        const uint32_t tile_cols = qwen4_min_u32(QWEN4_KTILE_FLOATS, d);
        const size_t smem_bytes = static_cast<size_t>(tc_max) * tile_cols * sizeof(__half);
        qwen4_shexp_gate_up_swiglu_ntok_kernel<<<dim3((shexp_ff + 3u) / 4u, n_tiles), 128, smem_bytes, stream>>>(
            x, qtype, g_p0, g_p1, u_p0, u_p1, d, shexp_ff, n_tok, shexp_inter
        );
    }

    {
        const uint32_t tile_cols = qwen4_min_u32(QWEN4_KTILE_FLOATS, shexp_ff);
        const size_t smem_bytes = static_cast<size_t>(tc_max) * tile_cols * sizeof(__half);
        qwen4_shexp_down_sigmoid_add_ntok_kernel<<<dim3((d + 3u) / 4u, n_tiles), 128, smem_bytes, stream>>>(
            x, gate_inp_shexp, shexp_inter, qtype, d_p0, d_p1, d, shexp_ff, n_tok, out_accum
        );
    }
}

void launch_lm_head_q8_0_argmax(
    cudaStream_t stream,
    const uint4* w_qs,
    const __half* w_scales,
    uint32_t n_rows,
    uint32_t n_cols,
    const float* x,
    uint32_t n_tok,
    float* partial_vals,
    uint32_t* partial_idxs,
    uint32_t* out_tokens,
    DeviceStepState* state,
    int update_state
) {
    launch_lm_head_q8_0_argmax_fused(
        stream, w_qs, w_scales, n_rows, n_cols, x, n_tok,
        partial_vals, partial_idxs, out_tokens, state, update_state, nullptr
    );
}

} // extern "C"

template <uint32_t NPF, bool PX>
__global__ void qwen4_gdn_qkvg_ba_q8_0_f32_kernel(
    const uint4* __restrict__ qkvg_qs,
    const __half* __restrict__ qkvg_scales,
    uint32_t n_qkvg_rows,
    const float* __restrict__ ba_w_f32,
    uint32_t n_ba_rows,
    uint32_t n_cols,
    const float* __restrict__ x,
    float* __restrict__ qkvg_out,
    float* __restrict__ ba_out
) {
    extern __shared__ float qwen4_smem_f32[];
    __shared__ float s_warp[8];
    const uint32_t bid = blockIdx.x;
    if (bid < n_ba_rows) {
        const uint32_t c4 = n_cols >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(ba_w_f32 + static_cast<size_t>(bid) * n_cols);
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
            if (i < c4) acc += qwen4_dot_f4(pw[k], loopy_ld_act(&x4[i]));
        }
        for (uint32_t i = threadIdx.x + 2u * blockDim.x; i < c4; i += blockDim.x) {
            acc += qwen4_dot_f4(__ldg(&w4[i]), loopy_ld_act(&x4[i]));
        }
        const float total = block_reduce_sum(acc, s_warp);
        if (threadIdx.x == 0u) {
            ba_out[bid] = total;
        }
        return;
    }

    constexpr bool px = PX;
    const uint32_t n_blocks = n_cols / 32u;
    const bool use_smem = px ? (n_cols <= QWEN4_SMEM_MAX_HALFS / 2u) : (n_cols <= QWEN4_SMEM_MAX_HALFS);
    const uint32_t rows_per_cta = blockDim.x / 32u;
    const uint32_t local_row = threadIdx.x / 32u;
    const uint32_t group_lane = threadIdx.x & 31u;
    const uint32_t blk_lane = group_lane >> 2;
    const uint32_t sub = group_lane & 3u;
    const uint32_t blk_step = 8u;
    const uint32_t q_cta = bid - n_ba_rows;
    const uint32_t q_grid = gridDim.x - n_ba_rows;
    const uint32_t r0 = q_cta * rows_per_cta + local_row;
    const uint32_t r_stride = q_grid * rows_per_cta;

    constexpr bool PF = NPF > 0u;
    constexpr uint32_t NP = PF ? NPF : 1u;
    uint2 pq[NP];
    __half pd[NP];
    if (PF && use_smem && r0 < n_qkvg_rows) {
        const size_t row_blk0 = static_cast<size_t>(r0) * n_blocks;
        const uint2* r_qs0 = reinterpret_cast<const uint2*>(qkvg_qs) + row_blk0 * 4u;
        const __half* r_sc0 = qkvg_scales + row_blk0;
#pragma unroll
        for (uint32_t i = 0; i < NP; ++i) {
            const uint32_t b = blk_lane + i * blk_step;
            if (b < n_blocks) {
                pq[i] = __ldg(&r_qs0[b * 4u + sub]);
                pd[i] = __ldg(&r_sc0[b]);
            }
        }
    }
    LOOPY_PDL_ENTRY();
    if (use_smem) {
        if (px) {
            qwen4_load_f32_split_smem_cta(x, n_cols, reinterpret_cast<float4*>(qwen4_smem_f32));
        } else {
            qwen4_load_f32_to_h2_smem_cta(x, n_cols, reinterpret_cast<uint2*>(qwen4_smem_f32));
        }
        __syncthreads();
    }

    const uint4* sm_u4 = reinterpret_cast<const uint4*>(qwen4_smem_f32);
    const float4* gx4 = reinterpret_cast<const float4*>(x);
    for (uint32_t r = r0; r < n_qkvg_rows; r += r_stride) {
        const size_t row_blk = static_cast<size_t>(r) * n_blocks;
        const uint2* r_qs = reinterpret_cast<const uint2*>(qkvg_qs) + row_blk * 4u;
        const __half* r_sc = qkvg_scales + row_blk;
        const bool pf_row = PF && use_smem && (r == r0);
        float acc = 0.0f;
        if (px) {
            const float4* xs4 = use_smem ? reinterpret_cast<const float4*>(qwen4_smem_f32) : gx4;
            const uint32_t xm = use_smem ? 1u : 2u;
            const uint32_t xo = use_smem ? (n_cols >> 3) : 1u;
            uint32_t b0 = blk_lane;
            if (pf_row) {
#pragma unroll
                for (uint32_t i = 0; i < NP; ++i) {
                    const uint32_t b = blk_lane + i * blk_step;
                    if (b < n_blocks) {
                        const uint32_t idx8 = b * 4u + sub;
                        acc = fmaf(__half2float(pd[i]), qwen4_px_dot8(pq[i], xs4[idx8 * xm], xs4[idx8 * xm + xo]), acc);
                    }
                }
                b0 = blk_lane + NP * blk_step;
            }
            if (use_smem) {
#pragma unroll 4
                for (uint32_t b = b0; b < n_blocks; b += blk_step) {
                    const uint32_t idx8 = b * 4u + sub;
                    acc = fmaf(__half2float(__ldg(&r_sc[b])),
                               qwen4_px_dot8(__ldg(&r_qs[idx8]), xs4[idx8 * xm], xs4[idx8 * xm + xo]), acc);
                }
            } else {
#pragma unroll 4
                for (uint32_t b = b0; b < n_blocks; b += blk_step) {
                    const uint32_t idx8 = b * 4u + sub;
                    acc = fmaf(__half2float(__ldg(&r_sc[b])),
                               qwen4_px_dot8(__ldg(&r_qs[idx8]), loopy_ld_act(&gx4[idx8 * xm]),
                                             loopy_ld_act(&gx4[idx8 * xm + xo])), acc);
                }
            }
        } else if (use_smem) {
            uint32_t b0 = blk_lane;
            if (pf_row) {
#pragma unroll
                for (uint32_t i = 0; i < NP; ++i) {
                    const uint32_t b = blk_lane + i * blk_step;
                    if (b < n_blocks) {
                        acc += qwen4_dot_q8_x8_h2_u4(pq[i], pd[i], sm_u4[b * 4u + sub]);
                    }
                }
                b0 = blk_lane + NP * blk_step;
            }
#pragma unroll 4
            for (uint32_t b = b0; b < n_blocks; b += blk_step) {
                const uint32_t idx8 = b * 4u + sub;
                acc += qwen4_dot_q8_x8_h2_u4(__ldg(&r_qs[idx8]), __ldg(&r_sc[b]), sm_u4[idx8]);
            }
        } else {
            for (uint32_t b = blk_lane; b < n_blocks; b += blk_step) {
                const uint32_t idx8 = b * 4u + sub;
                const uint2 q = __ldg(&r_qs[idx8]);
                const float d = __half2float(__ldg(&r_sc[b]));
                acc = fmaf(d, dot_s8x4_f4(static_cast<int32_t>(q.x), loopy_ld_act(&gx4[idx8 * 2u]))
                            + dot_s8x4_f4(static_cast<int32_t>(q.y), loopy_ld_act(&gx4[idx8 * 2u + 1u])), acc);
            }
        }
        acc = qwen4_warp_reduce_sum_width(acc, 32u);
        if (group_lane == 0u) {
            qkvg_out[r] = acc;
        }
    }
}

extern "C" int32_t loopy_cuda_qwen4_gdn_qkvg_ba_q8_0_f32(
    uint64_t stream,
    uint64_t qkvg_qs,
    uint64_t qkvg_scales,
    uint32_t n_qkvg_rows,
    uint64_t ba_w_f32,
    uint32_t n_ba_rows,
    uint32_t n_cols,
    uint64_t x,
    uint64_t qkvg_out,
    uint64_t ba_out
) {
    if (n_qkvg_rows == 0u || n_ba_rows == 0u || n_ba_rows > 512u || n_cols < 512u || (n_cols & 31u) != 0u) {
        return -1;
    }
    const bool px = (qwen4_px_flags() & 1) != 0;
    const size_t smem_bytes = px
        ? ((n_cols <= QWEN4_SMEM_MAX_HALFS / 2u) ? (static_cast<size_t>(n_cols) * sizeof(float)) : 0u)
        : ((n_cols <= QWEN4_SMEM_MAX_HALFS) ? (static_cast<size_t>(n_cols) * sizeof(__half)) : 0u);
    const uint32_t n_sm = static_cast<uint32_t>(qwen4_lmh_rows_dev_attrs().n_sm);
    const uint32_t n_blocks = n_cols / 32u;
    uint32_t q_grid = (n_qkvg_rows + 7u) / 8u;
    if (smem_bytes > 0u && n_qkvg_rows > 4096u) {
        const uint32_t cap = (n_sm * 3u > n_ba_rows) ? (n_sm * 3u - n_ba_rows) : 1u;
        q_grid = qwen4_min_u32(q_grid, cap);
    }
    const uint32_t grid = n_ba_rows + q_grid;
    const int pfm = qwen4_gemv_pf_mode();
    auto pick = [px](auto k0, auto k1) { return px ? k1 : k0; };
    auto kern = (pfm == 2 || (pfm == 3 && n_blocks > 64u))
        ? pick(qwen4_gdn_qkvg_ba_q8_0_f32_kernel<16u, false>, qwen4_gdn_qkvg_ba_q8_0_f32_kernel<16u, true>)
        : (pfm != 0
            ? pick(qwen4_gdn_qkvg_ba_q8_0_f32_kernel<QWEN4_GEMV_PF_ITERS, false>, qwen4_gdn_qkvg_ba_q8_0_f32_kernel<QWEN4_GEMV_PF_ITERS, true>)
            : pick(qwen4_gdn_qkvg_ba_q8_0_f32_kernel<0u, false>, qwen4_gdn_qkvg_ba_q8_0_f32_kernel<0u, true>));
    loopy_launch_pdl(
        kern, grid, 256, smem_bytes, reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream)),
        reinterpret_cast<const uint4*>(static_cast<uintptr_t>(qkvg_qs)),
        reinterpret_cast<const __half*>(static_cast<uintptr_t>(qkvg_scales)),
        n_qkvg_rows,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(ba_w_f32)),
        n_ba_rows, n_cols,
        reinterpret_cast<const float*>(static_cast<uintptr_t>(x)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(qkvg_out)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(ba_out))
    );
    return static_cast<int32_t>(cudaGetLastError());
}

template <uint32_t T, bool WITH_ROUTER>
__global__ void __launch_bounds__(256, 2) qwen4_hc_mega_q8_0_kernel(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ in_inject,
    const float* __restrict__ norm_w,
    const uint4* __restrict__ down_qs,
    const __half* __restrict__ down_scales,
    uint32_t down_rows,
    uint32_t lo_stride,
    const uint4* __restrict__ up_qs,
    const __half* __restrict__ up_scales,
    float* __restrict__ lo_inject,
    float* __restrict__ out_inject,
    float* __restrict__ xn,
    float* __restrict__ cur_out,
    uint32_t hc,
    uint32_t d,
    uint32_t hc_lr,
    float eps,
    uint32_t fuse_post,
    const float* __restrict__ router_w,
    float* __restrict__ router_logits,
    int32_t* __restrict__ topk_experts,
    float* __restrict__ topk_weights
) {
    (void)hc;
    (void)d;
    (void)hc_lr;
    constexpr uint32_t T_ACC = (T == 1u) ? 1u : ((T == 2u) ? 2u : 4u);
    __shared__ float4 s_xf[T * 64u];
    __shared__ float s_red[8][T_ACC];
    __shared__ float s_gate[2][4][T];
    __shared__ float s_warp[8];
    __shared__ float smem_wtop_v[WITH_ROUTER ? 64u : 1u];
    __shared__ uint32_t smem_wtop_i[WITH_ROUTER ? 64u : 1u];
    __shared__ float smem_sel_w[WITH_ROUTER ? 8u : 1u];

    cg::grid_group grid = cg::this_grid();
    const uint32_t tid = threadIdx.x;
    const uint32_t blk_tid = tid >> 2;
    const uint32_t sub = tid & 3u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t quad_base = lane & ~3u;
    const uint2* down_wq = reinterpret_cast<const uint2*>(down_qs);
    const uint32_t b_ld = sub * 64u + blk_tid;

    if (blockIdx.x < T * 4u) {
        const uint32_t t = blockIdx.x >> 2;
        const uint32_t s = blockIdx.x & 3u;
        const size_t base = (static_cast<size_t>(t) * 4u + s) * 2048u;
        float4* r4 = reinterpret_cast<float4*>(res_hc + base);
        float4* o4 = reinterpret_cast<float4*>(xn + base);
        const float4* w4 = (norm_w != nullptr)
            ? reinterpret_cast<const float4*>(norm_w + static_cast<size_t>(s) * 2048u)
            : nullptr;
        float4 v0, v1;
        float sq = 0.0f;
        const uint32_t i0 = tid;
        const uint32_t i1 = tid + 256u;
        if (fuse_post != 0u) {
            const float wgt = 2.0f * qwen4_sigmoid_f32(loopy_ld_act(&in_inject[static_cast<size_t>(t) * 4u + s]));
            const float4* b4 = reinterpret_cast<const float4*>(block_out + static_cast<size_t>(t) * 2048u);
            const float4 bv0 = loopy_ld_act(&b4[i0]);
            const float4 bv1 = loopy_ld_act(&b4[i1]);
            float4 rv0 = loopy_ld_act(&r4[i0]);
            float4 rv1 = loopy_ld_act(&r4[i1]);
            rv0.x = fmaf(wgt, bv0.x, rv0.x); rv0.y = fmaf(wgt, bv0.y, rv0.y);
            rv0.z = fmaf(wgt, bv0.z, rv0.z); rv0.w = fmaf(wgt, bv0.w, rv0.w);
            rv1.x = fmaf(wgt, bv1.x, rv1.x); rv1.y = fmaf(wgt, bv1.y, rv1.y);
            rv1.z = fmaf(wgt, bv1.z, rv1.z); rv1.w = fmaf(wgt, bv1.w, rv1.w);
            r4[i0] = rv0; r4[i1] = rv1;
            v0 = rv0; v1 = rv1;
        } else {
            v0 = loopy_ld_act(&r4[i0]);
            v1 = loopy_ld_act(&r4[i1]);
        }
        sq = fmaf(v0.x, v0.x, sq); sq = fmaf(v0.y, v0.y, sq);
        sq = fmaf(v0.z, v0.z, sq); sq = fmaf(v0.w, v0.w, sq);
        sq = fmaf(v1.x, v1.x, sq); sq = fmaf(v1.y, v1.y, sq);
        sq = fmaf(v1.z, v1.z, sq); sq = fmaf(v1.w, v1.w, sq);
        sq = block_reduce_sum(sq, s_warp);
        const float inv = rsqrtf((sq / 2048.0f) + eps);
        if (w4 != nullptr) {
            const float4 g0 = __ldg(&w4[i0]);
            const float4 g1 = __ldg(&w4[i1]);
            o4[i0] = make_float4(v0.x * inv * g0.x, v0.y * inv * g0.y, v0.z * inv * g0.z, v0.w * inv * g0.w);
            o4[i1] = make_float4(v1.x * inv * g1.x, v1.y * inv * g1.y, v1.z * inv * g1.z, v1.w * inv * g1.w);
        } else {
            o4[i0] = make_float4(v0.x * inv, v0.y * inv, v0.z * inv, v0.w * inv);
            o4[i1] = make_float4(v1.x * inv, v1.y * inv, v1.z * inv, v1.w * inv);
        }
    }
    grid.sync();

    const float4* xn4 = reinterpret_cast<const float4*>(xn);
    for (uint32_t r = blockIdx.x; r < down_rows; r += gridDim.x) {
        const size_t row_blk = static_cast<size_t>(r) * 256u;
        Qwen4U32x8 pq4 = qwen4_ldg256_u2x4(&down_wq[row_blk * 4u + b_ld * 4u]);
        qwen4_xpose_quad_u2(pq4, sub);
        const float pd4 = __half2float(__ldg(&down_scales[row_blk + b_ld]));
        float acc[T_ACC];
#pragma unroll
        for (uint32_t t = 0u; t < T_ACC; ++t) acc[t] = 0.0f;
#pragma unroll
        for (uint32_t kk = 0u; kk < 4u; ++kk) {
            const uint32_t b = blk_tid + kk * 64u;
            const uint32_t idx8 = b * 4u + sub;
            float w[8];
            qwen4_px_w8(pq4.u[kk], w);
            const float dsc = __shfl_sync(0xffffffffu, pd4, quad_base + kk);
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) {
                const float4 xf0 = loopy_ld_act(&xn4[static_cast<size_t>(t) * 2048u + idx8 * 2u]);
                const float4 xf1 = loopy_ld_act(&xn4[static_cast<size_t>(t) * 2048u + idx8 * 2u + 1u]);
                acc[t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0, xf1), acc[t]);
            }
        }
        if constexpr (T == 1u) {
            const float v = warp_reduce_sum(acc[0]);
            if (lane == 0u) s_red[warp][0] = v;
            __syncthreads();
            if (warp == 0u) {
                float tot = (lane < 8u) ? s_red[lane][0] : 0.0f;
                tot = warp_reduce_sum(tot);
                if (lane == 0u) {
                    lo_inject[r] = tot;
                    if (out_inject != nullptr && r >= 256u && r < 260u) {
                        out_inject[r - 256u] = tot * 0.25f;
                    }
                }
            }
        } else {
            qwen4_warp_xpose_reduce<T_ACC>(acc, lane);
            if (qwen4_xpose_writer<T_ACC>(lane)) {
                const uint32_t off = qwen4_xpose_offset<T_ACC>(lane);
#pragma unroll
                for (uint32_t i = 0u; i < qwen4_xpose_count<T_ACC>(); ++i) s_red[warp][off + i] = acc[i];
            }
            __syncthreads();
            if (warp == 0u) {
                float v[T_ACC];
#pragma unroll
                for (uint32_t i = 0u; i < T_ACC; ++i) v[i] = (lane < 8u) ? s_red[lane][i] : 0.0f;
                qwen4_warp_xpose_reduce<T_ACC>(v, lane);
                if (qwen4_xpose_writer<T_ACC>(lane)) {
                    const uint32_t off = qwen4_xpose_offset<T_ACC>(lane);
#pragma unroll
                    for (uint32_t i = 0u; i < qwen4_xpose_count<T_ACC>(); ++i) {
                        const uint32_t t = off + i;
                        if (t < T) {
                            lo_inject[static_cast<size_t>(t) * lo_stride + r] = v[i];
                            if (out_inject != nullptr && r >= 256u && r < 260u) {
                                out_inject[static_cast<size_t>(t) * 4u + (r - 256u)] = v[i] * 0.25f;
                            }
                        }
                    }
                }
            }
        }
        if (r + gridDim.x < down_rows) __syncthreads();
    }
    grid.sync();

    for (uint32_t idx = tid; idx < T * 64u; idx += 256u) {
        const uint32_t t = idx >> 6;
        const uint32_t j = idx & 63u;
        const float4* lo4 = reinterpret_cast<const float4*>(lo_inject + static_cast<size_t>(t) * lo_stride);
        const float4 v = loopy_ld_act(&lo4[j]);
        s_xf[t * 64u + (j & 1u) * 32u + (j >> 1)] = make_float4(
            qwen4_silu_f32(v.x * 0.25f), qwen4_silu_f32(v.y * 0.25f),
            qwen4_silu_f32(v.z * 0.25f), qwen4_silu_f32(v.w * 0.25f));
    }
    __syncthreads();

    const uint2* up_wq = reinterpret_cast<const uint2*>(up_qs);
    const uint32_t cg_id = tid >> 7;
    const uint32_t s = (tid >> 5) & 3u;
    const uint32_t blk_lane = lane >> 2;
    for (uint32_t col_base = blockIdx.x * 2u; col_base < 2048u; col_base += gridDim.x * 2u) {
        const uint32_t col = col_base + cg_id;
        const size_t row_blk = (static_cast<size_t>(s) * 2048u + col) * 8u;
        float w[8];
        qwen4_px_w8(__ldg(&up_wq[row_blk * 4u + lane]), w);
        const float dsc = __half2float(__ldg(&up_scales[row_blk + blk_lane]));
#pragma unroll
        for (uint32_t t = 0u; t < T; ++t) {
            const float4 xf0 = s_xf[t * 64u + lane];
            const float4 xf1 = s_xf[t * 64u + 32u + lane];
            const float v = qwen4_warp_reduce_sum_width(fmaf(dsc, qwen4_px_dot8_w(w, xf0, xf1), 0.0f), 32u);
            if (lane == 0u) s_gate[cg_id][s][t] = v;
        }
        __syncthreads();
        if (tid < T * 2u) {
            const uint32_t t = tid >> 1;
            const uint32_t c = tid & 1u;
            const uint32_t out_col = col_base + c;
            float a = 0.0f;
#pragma unroll
            for (uint32_t ss = 0u; ss < 4u; ++ss) {
                a = fmaf(loopy_ld_act(&xn[(static_cast<size_t>(t) * 4u + ss) * 2048u + out_col]),
                         qwen4_sigmoid_f32(s_gate[c][ss][t]), a);
            }
            cur_out[static_cast<size_t>(t) * 2048u + out_col] = a * 0.25f;
        }
        if (col_base + gridDim.x * 2u < 2048u) __syncthreads();
    }

    if constexpr (WITH_ROUTER) {
        grid.sync();
        const float4* cur4 = reinterpret_cast<const float4*>(cur_out);
        for (uint32_t r = blockIdx.x; r < 256u; r += gridDim.x) {
            const float4* rw4 = reinterpret_cast<const float4*>(router_w + static_cast<size_t>(r) * 2048u);
            const float4 pw0 = __ldg(&rw4[tid]);
            const float4 pw1 = __ldg(&rw4[tid + 256u]);
#pragma unroll
            for (uint32_t t = 0u; t < T; ++t) {
                const float4 x0 = loopy_ld_act(&cur4[static_cast<size_t>(t) * 512u + tid]);
                const float4 x1 = loopy_ld_act(&cur4[static_cast<size_t>(t) * 512u + tid + 256u]);
                float acc = 0.0f;
                acc += qwen4_dot_f4(pw0, x0);
                acc += qwen4_dot_f4(pw1, x1);
                const float tot = block_reduce_sum(acc, s_warp);
                if (tid == 0u) router_logits[static_cast<size_t>(t) * 256u + r] = tot;
            }
        }
        grid.sync();
        for (uint32_t t = blockIdx.x; t < T; t += gridDim.x) {
            const float lv = loopy_ld_act(&router_logits[static_cast<size_t>(t) * 256u + tid]);
            const float max_v = block_reduce_max(lv, s_warp);
            const float ev = expf(lv - max_v);
            const float sum_e = block_reduce_sum(ev, s_warp);
            const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
            float my_v = ev * inv_sum;
            const uint32_t my_i = tid;
            for (uint32_t k = 0u; k < 8u; ++k) {
                float bv = my_v;
                uint32_t bi = my_i;
                warp_argmax(bv, bi);
                if (lane == 0u) {
                    smem_wtop_v[warp * 8u + k] = bv;
                    smem_wtop_i[warp * 8u + k] = bi;
                }
                bi = __shfl_sync(0xFFFFFFFFu, bi, 0);
                if (my_i == bi) my_v = -INFINITY;
            }
            __syncthreads();
            if (warp == 0u) {
                float v0 = smem_wtop_v[lane];
                uint32_t i0 = smem_wtop_i[lane];
                float v1 = smem_wtop_v[32u + lane];
                uint32_t i1 = smem_wtop_i[32u + lane];
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const bool use1 = (v1 > v0) || (v1 == v0 && i1 < i0);
                    float bv = use1 ? v1 : v0;
                    uint32_t bi = use1 ? i1 : i0;
                    warp_argmax(bv, bi);
                    if (lane == 0u) {
                        topk_experts[static_cast<size_t>(t) * 8u + k] = static_cast<int32_t>(bi);
                        smem_sel_w[k] = bv;
                    }
                    bi = __shfl_sync(0xFFFFFFFFu, bi, 0);
                    if (i0 == bi) v0 = -INFINITY;
                    if (i1 == bi) v1 = -INFINITY;
                }
                if (lane == 0u) {
                    float w_sum = 0.0f;
                    for (uint32_t k = 0u; k < 8u; ++k) w_sum += smem_sel_w[k];
                    const float denom = fmaxf(w_sum, LOOPY_MOE_RENORM_EPS);
                    const float inv_d = 1.0f / denom;
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        topk_weights[static_cast<size_t>(t) * 8u + k] = smem_sel_w[k] * inv_d;
                    }
                }
            }
        }
    }
}

extern "C" int32_t loopy_cuda_qwen4_hc_mega_q8_0(
    uint64_t stream,
    uint64_t res_hc,
    uint64_t block_out,
    uint64_t in_inject,
    uint64_t norm_w,
    uint64_t down_qs,
    uint64_t down_scales,
    uint32_t down_rows,
    uint32_t lo_stride,
    uint64_t up_qs,
    uint64_t up_scales,
    uint64_t lo_inject,
    uint64_t out_inject,
    uint64_t xn,
    uint64_t cur_out,
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    uint32_t hc_lr,
    float eps,
    uint32_t fuse_post,
    uint64_t router_w,
    uint32_t n_experts,
    uint32_t top_k,
    uint64_t router_logits,
    uint64_t topk_experts,
    uint64_t topk_weights,
    uint32_t grid_mult
) {
    const bool with_router = (router_w != 0u);
    if (n_tok < 1u || n_tok > 3u || hc != 4u || d != 2048u || hc_lr != 256u
        || (down_rows != 256u && down_rows != 260u) || lo_stride != down_rows
        || (qwen4_px_flags() & 1) == 0
        || !qwen4_ptr32_aligned(reinterpret_cast<const void*>(static_cast<uintptr_t>(down_qs)))
        || (lo_inject & 15ULL) != 0ULL) {
        return -1;
    }
    if (with_router && (n_experts != 256u || top_k != 8u || router_logits == 0u || topk_experts == 0u || topk_weights == 0u)) {
        return -1;
    }

    int n_sm = qwen4_lmh_rows_dev_attrs().n_sm;
    if (n_sm <= 0) return -1;

    static int max_blks_cache[6] = {-2, -2, -2, -2, -2, -2};
    const int slot = static_cast<int>((n_tok - 1u) * 2u + (with_router ? 1u : 0u));

    const void* kptr = nullptr;
    if (!with_router) {
        if (n_tok == 1u) kptr = reinterpret_cast<const void*>(qwen4_hc_mega_q8_0_kernel<1u, false>);
        else if (n_tok == 2u) kptr = reinterpret_cast<const void*>(qwen4_hc_mega_q8_0_kernel<2u, false>);
        else kptr = reinterpret_cast<const void*>(qwen4_hc_mega_q8_0_kernel<3u, false>);
    } else {
        if (n_tok == 1u) kptr = reinterpret_cast<const void*>(qwen4_hc_mega_q8_0_kernel<1u, true>);
        else if (n_tok == 2u) kptr = reinterpret_cast<const void*>(qwen4_hc_mega_q8_0_kernel<2u, true>);
        else kptr = reinterpret_cast<const void*>(qwen4_hc_mega_q8_0_kernel<3u, true>);
    }

    int mb = max_blks_cache[slot];
    if (mb == -2) {
        int queried = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&queried, kptr, 256, 0) != cudaSuccess) {
            queried = 0;
        }
        mb = queried;
        max_blks_cache[slot] = mb;
    }
    if (mb < 1) return -1;

    const uint32_t grid = (grid_mult >= 2u && mb >= 2) ? (2u * static_cast<uint32_t>(n_sm)) : static_cast<uint32_t>(n_sm);
    float* p_res_hc = reinterpret_cast<float*>(static_cast<uintptr_t>(res_hc));
    const float* p_block_out = reinterpret_cast<const float*>(static_cast<uintptr_t>(block_out));
    const float* p_in_inject = reinterpret_cast<const float*>(static_cast<uintptr_t>(in_inject));
    const float* p_norm_w = reinterpret_cast<const float*>(static_cast<uintptr_t>(norm_w));
    const uint4* p_down_qs = reinterpret_cast<const uint4*>(static_cast<uintptr_t>(down_qs));
    const __half* p_down_scales = reinterpret_cast<const __half*>(static_cast<uintptr_t>(down_scales));
    const uint4* p_up_qs = reinterpret_cast<const uint4*>(static_cast<uintptr_t>(up_qs));
    const __half* p_up_scales = reinterpret_cast<const __half*>(static_cast<uintptr_t>(up_scales));
    float* p_lo_inject = reinterpret_cast<float*>(static_cast<uintptr_t>(lo_inject));
    float* p_out_inject = reinterpret_cast<float*>(static_cast<uintptr_t>(out_inject));
    float* p_xn = reinterpret_cast<float*>(static_cast<uintptr_t>(xn));
    float* p_cur_out = reinterpret_cast<float*>(static_cast<uintptr_t>(cur_out));
    const float* p_router_w = reinterpret_cast<const float*>(static_cast<uintptr_t>(router_w));
    float* p_router_logits = reinterpret_cast<float*>(static_cast<uintptr_t>(router_logits));
    int32_t* p_topk_experts = reinterpret_cast<int32_t*>(static_cast<uintptr_t>(topk_experts));
    float* p_topk_weights = reinterpret_cast<float*>(static_cast<uintptr_t>(topk_weights));

    void* args[] = {
        &p_res_hc, &p_block_out, &p_in_inject, &p_norm_w,
        &p_down_qs, &p_down_scales, &down_rows, &lo_stride,
        &p_up_qs, &p_up_scales,
        &p_lo_inject, &p_out_inject, &p_xn, &p_cur_out,
        &hc, &d, &hc_lr, &eps, &fuse_post,
        &p_router_w, &p_router_logits, &p_topk_experts, &p_topk_weights
    };
    cudaError_t err = cudaLaunchCooperativeKernel(
        kptr, dim3(grid), dim3(256), args, 0, reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream))
    );
    return static_cast<int32_t>(err);
}

namespace {

template <uint32_t R, uint32_t T_ACC, uint32_t T_SMEM, bool FUSE_POST, uint32_t MIN_BLK>
__global__ void __launch_bounds__(256, MIN_BLK) qwen4_hc_postnorm_down_q8_0_ntok_kernel(
    const float* __restrict__ res_hc_in,
    float* __restrict__ res_hc_out,
    const float* __restrict__ block_out,
    const float* __restrict__ in_inject,
    const float* __restrict__ norm_w,
    const uint4* __restrict__ w_qs,
    const __half* __restrict__ w_scales,
    uint32_t n_rows,
    uint32_t n_tok,
    float eps,
    float* __restrict__ hc_xn,
    float* __restrict__ out
) {
    constexpr uint32_t N = R * T_ACC;
    constexpr uint32_t N_WARPS = 8u;
    static_assert((N & (N - 1u)) == 0u && N > 0u, "R * T_ACC must be a power of 2");
    __shared__ float s_red[N_WARPS][N];
    __shared__ float s_sq[2][N_WARPS];

    const uint32_t r0 = blockIdx.x * R;
    if (r0 >= n_rows) {
        LOOPY_PDL_ENTRY();
        return;
    }
    const uint32_t n_blocks = 256u;
    const uint32_t blk_tid = threadIdx.x >> 2;
    const uint32_t sub = threadIdx.x & 3u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint2* wq = reinterpret_cast<const uint2*>(w_qs);
    const uint32_t b_ld = sub * 64u + blk_tid;

    Qwen4U32x8 pq4[R];
    float pd4[R];
#pragma unroll
    for (uint32_t rr = 0u; rr < R; ++rr) {
        const uint32_t r = r0 + rr;
        if (r < n_rows) {
            const size_t row_blk = static_cast<size_t>(r) * n_blocks;
            pq4[rr] = qwen4_ldg256_u2x4(&wq[row_blk * 4u + b_ld * 4u]);
            qwen4_xpose_quad_u2(pq4[rr], sub);
            pd4[rr] = __half2float(__ldg(&w_scales[row_blk + b_ld]));
        }
    }
    LOOPY_PDL_ENTRY();

    const float4* res_in4 = reinterpret_cast<const float4*>(res_hc_in);
    float4* res_out4 = reinterpret_cast<float4*>(res_hc_out);
    const float4* bo4 = reinterpret_cast<const float4*>(block_out);
    float4* xn4 = reinterpret_cast<float4*>(hc_xn);
    const uint32_t idx8_local = blk_tid * 4u + sub;
    const uint32_t f4_0 = idx8_local * 2u;
    const uint32_t f4_1 = f4_0 + 1u;
    const uint32_t quad_base = lane & ~3u;

    float acc[N];
#pragma unroll
    for (uint32_t i = 0u; i < N; ++i) acc[i] = 0.0f;

#pragma unroll
    for (uint32_t kk = 0u; kk < 4u; ++kk) {
        const float4* w4 = (norm_w != nullptr)
            ? reinterpret_cast<const float4*>(norm_w + static_cast<size_t>(kk) * 2048u)
            : nullptr;
        const float4 g0 = (w4 != nullptr) ? __ldg(&w4[f4_0]) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const float4 g1 = (w4 != nullptr) ? __ldg(&w4[f4_1]) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);

#pragma unroll
        for (uint32_t t = 0u; t < T_SMEM; ++t) {
            if (t < n_tok) {
                const size_t lane_f4 = (static_cast<size_t>(t) * 4u + kk) * 512u;
                float4 rv0 = loopy_ld_act(&res_in4[lane_f4 + f4_0]);
                float4 rv1 = loopy_ld_act(&res_in4[lane_f4 + f4_1]);
                if constexpr (FUSE_POST) {
                    const float wgt = 2.0f * qwen4_sigmoid_f32(loopy_ld_act(&in_inject[static_cast<size_t>(t) * 4u + kk]));
                    const float4 bv0 = loopy_ld_act(&bo4[static_cast<size_t>(t) * 512u + f4_0]);
                    const float4 bv1 = loopy_ld_act(&bo4[static_cast<size_t>(t) * 512u + f4_1]);
                    rv0.x = fmaf(wgt, bv0.x, rv0.x);
                    rv0.y = fmaf(wgt, bv0.y, rv0.y);
                    rv0.z = fmaf(wgt, bv0.z, rv0.z);
                    rv0.w = fmaf(wgt, bv0.w, rv0.w);
                    rv1.x = fmaf(wgt, bv1.x, rv1.x);
                    rv1.y = fmaf(wgt, bv1.y, rv1.y);
                    rv1.z = fmaf(wgt, bv1.z, rv1.z);
                    rv1.w = fmaf(wgt, bv1.w, rv1.w);
                    if (blockIdx.x == kk) {
                        res_out4[lane_f4 + f4_0] = rv0;
                        res_out4[lane_f4 + f4_1] = rv1;
                    }
                }
                float sq = fmaf(rv0.x, rv0.x, 0.0f);
                sq = fmaf(rv0.y, rv0.y, sq);
                sq = fmaf(rv0.z, rv0.z, sq);
                sq = fmaf(rv0.w, rv0.w, sq);
                sq = fmaf(rv1.x, rv1.x, sq);
                sq = fmaf(rv1.y, rv1.y, sq);
                sq = fmaf(rv1.z, rv1.z, sq);
                sq = fmaf(rv1.w, rv1.w, sq);
                sq = warp_reduce_sum(sq);
                const uint32_t buf = (kk * T_SMEM + t) & 1u;
                if (lane == 0u) s_sq[buf][warp] = sq;
                __syncthreads();
                const float total_sq =
                    ((s_sq[buf][0] + s_sq[buf][1]) + (s_sq[buf][2] + s_sq[buf][3])) +
                    ((s_sq[buf][4] + s_sq[buf][5]) + (s_sq[buf][6] + s_sq[buf][7]));
                const float inv = rsqrtf(total_sq * (1.0f / 2048.0f) + eps);
                const float4 xf0 = make_float4(rv0.x * inv * g0.x, rv0.y * inv * g0.y, rv0.z * inv * g0.z, rv0.w * inv * g0.w);
                const float4 xf1 = make_float4(rv1.x * inv * g1.x, rv1.y * inv * g1.y, rv1.z * inv * g1.z, rv1.w * inv * g1.w);
                if (blockIdx.x == kk) {
                    xn4[lane_f4 + f4_0] = xf0;
                    xn4[lane_f4 + f4_1] = xf1;
                }
#pragma unroll
                for (uint32_t rr = 0u; rr < R; ++rr) {
                    const uint32_t r = r0 + rr;
                    if (r < n_rows) {
                        float w[8];
                        qwen4_px_w8(pq4[rr].u[kk], w);
                        const float dsc = __shfl_sync(0xffffffffu, pd4[rr], quad_base + kk);
                        acc[rr * T_ACC + t] = fmaf(dsc, qwen4_px_dot8_w(w, xf0, xf1), acc[rr * T_ACC + t]);
                    }
                }
            }
        }
    }

    qwen4_warp_xpose_reduce<N>(acc, lane);
    if (qwen4_xpose_writer<N>(lane)) {
        const uint32_t off = qwen4_xpose_offset<N>(lane);
#pragma unroll
        for (uint32_t i = 0u; i < qwen4_xpose_count<N>(); ++i) s_red[warp][off + i] = acc[i];
    }
    __syncthreads();
    if (warp == 0u) {
        float v[N];
#pragma unroll
        for (uint32_t i = 0u; i < N; ++i) v[i] = (lane < N_WARPS) ? s_red[lane][i] : 0.0f;
        qwen4_warp_xpose_reduce<N>(v, lane);
        if (qwen4_xpose_writer<N>(lane)) {
            const uint32_t off = qwen4_xpose_offset<N>(lane);
#pragma unroll
            for (uint32_t i = 0u; i < qwen4_xpose_count<N>(); ++i) {
                const uint32_t o = off + i;
                const uint32_t rr = o / T_ACC;
                const uint32_t t = o % T_ACC;
                const uint32_t r = r0 + rr;
                if (r < n_rows && t < n_tok) out[static_cast<size_t>(t) * n_rows + r] = v[i];
            }
        }
    }
}

}  // namespace

extern "C" int32_t loopy_cuda_qwen4_hc_postnorm_down_q8_0(
    uint64_t stream,
    uint64_t res_hc_in,
    uint64_t res_hc_out,
    uint64_t block_out,
    uint64_t in_inject,
    uint64_t norm_w,
    uint64_t w_qs,
    uint64_t w_scales,
    uint32_t n_rows,
    uint32_t n_tok,
    uint32_t hc,
    uint32_t d,
    float eps,
    uint32_t fuse_post,
    uint64_t hc_xn,
    uint64_t out,
    uint32_t mode
) {
    if (n_tok < 1u || n_tok > 8u || hc != 4u || d != 2048u || n_rows < 8u || (qwen4_px_flags() & 1) == 0
        || !qwen4_ptr32_aligned(reinterpret_cast<const void*>(static_cast<uintptr_t>(w_qs)))
        || (res_hc_in & 15ULL) != 0ULL || (hc_xn & 15ULL) != 0ULL
        || (fuse_post != 0u && (res_hc_out == 0u || res_hc_out == res_hc_in || block_out == 0u
            || in_inject == 0u || (res_hc_out & 15ULL) != 0ULL || (block_out & 15ULL) != 0ULL))) {
        return -1;
    }
    const uint32_t r = (n_tok >= 5u || mode == 2u) ? 1u : 2u;
    const uint32_t grid = (n_rows + r - 1u) / r;
    if (grid < 4u) return -1;

    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    const bool pdl = qwen4_ntok_pdl_enabled(n_tok);
    const float* p_res_in = reinterpret_cast<const float*>(static_cast<uintptr_t>(res_hc_in));
    float* p_res_out = reinterpret_cast<float*>(static_cast<uintptr_t>(res_hc_out));
    const float* p_block_out = reinterpret_cast<const float*>(static_cast<uintptr_t>(block_out));
    const float* p_in_inject = reinterpret_cast<const float*>(static_cast<uintptr_t>(in_inject));
    const float* p_norm_w = reinterpret_cast<const float*>(static_cast<uintptr_t>(norm_w));
    const uint4* p_w_qs = reinterpret_cast<const uint4*>(static_cast<uintptr_t>(w_qs));
    const __half* p_w_scales = reinterpret_cast<const __half*>(static_cast<uintptr_t>(w_scales));
    float* p_hc_xn = reinterpret_cast<float*>(static_cast<uintptr_t>(hc_xn));
    float* p_out = reinterpret_cast<float*>(static_cast<uintptr_t>(out));

    auto launch = [&](auto r_tag, auto ta_tag, auto ts_tag, auto fp_tag, auto mb_tag) {
        constexpr uint32_t RR = decltype(r_tag)::value;
        constexpr uint32_t TA = decltype(ta_tag)::value;
        constexpr uint32_t TS = decltype(ts_tag)::value;
        constexpr bool FP = decltype(fp_tag)::value;
        constexpr uint32_t MB = decltype(mb_tag)::value;
        loopy_launch_pdl_if(
            pdl, qwen4_hc_postnorm_down_q8_0_ntok_kernel<RR, TA, TS, FP, MB>,
            grid, 256, 0, st,
            p_res_in, p_res_out, p_block_out, p_in_inject, p_norm_w,
            p_w_qs, p_w_scales, n_rows, n_tok, eps, p_hc_xn, p_out
        );
    };

    auto dispatch_r = [&](auto ta_tag, auto ts_tag, auto fp_tag) {
        if (r == 1u) {
            launch(std::integral_constant<uint32_t, 1u>{}, ta_tag, ts_tag, fp_tag, std::integral_constant<uint32_t, 4u>{});
        } else {
            launch(std::integral_constant<uint32_t, 2u>{}, ta_tag, ts_tag, fp_tag, std::integral_constant<uint32_t, 3u>{});
        }
    };

    auto dispatch_fp = [&](auto ta_tag, auto ts_tag) {
        if (fuse_post != 0u) {
            dispatch_r(ta_tag, ts_tag, std::true_type{});
        } else {
            dispatch_r(ta_tag, ts_tag, std::false_type{});
        }
    };

    if (n_tok == 1u) {
        dispatch_fp(std::integral_constant<uint32_t, 1u>{}, std::integral_constant<uint32_t, 1u>{});
    } else if (n_tok == 2u) {
        dispatch_fp(std::integral_constant<uint32_t, 2u>{}, std::integral_constant<uint32_t, 2u>{});
    } else if (n_tok == 3u) {
        dispatch_fp(std::integral_constant<uint32_t, 4u>{}, std::integral_constant<uint32_t, 3u>{});
    } else if (n_tok == 4u) {
        dispatch_fp(std::integral_constant<uint32_t, 4u>{}, std::integral_constant<uint32_t, 4u>{});
    } else if (fuse_post != 0u) {
        loopy_launch_pdl(
            qwen4_hc_postnorm_down_q8_0_ntok_kernel<1u, 8u, 8u, true, 3u>,
            grid, 256, 0, st,
            p_res_in, p_res_out, p_block_out, p_in_inject, p_norm_w,
            p_w_qs, p_w_scales, n_rows, n_tok, eps, p_hc_xn, p_out
        );
    } else {
        loopy_launch_pdl(
            qwen4_hc_postnorm_down_q8_0_ntok_kernel<1u, 8u, 8u, false, 3u>,
            grid, 256, 0, st,
            p_res_in, p_res_out, p_block_out, p_in_inject, p_norm_w,
            p_w_qs, p_w_scales, n_rows, n_tok, eps, p_hc_xn, p_out
        );
    }
    return static_cast<int32_t>(cudaGetLastError());
}
