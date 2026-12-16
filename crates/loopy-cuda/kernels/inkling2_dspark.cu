// DSpark drafter kernels for Inkling 2 Mini. The math follows loopy_core::CpuDSparkDrafter,
// which follows llama.cpp src/models/dflash.cpp and src/models/dspark.cpp.
//
// Rules, the same as inkling2.cu:
//   * Activations stay f32. Q8_0 int8 and BF16 weights convert to f32 without rounding, and the
//     Q8_0 block scale is applied with one fmaf per 8 element weight unit.
//   * Built with --fmad=false. Every fused multiply-add is an explicit fmaf, every other product
//     or sum is __fmul_rn / __fadd_rn.
//   * PDL: every kernel starts with LOOPY_PDL_ENTRY() and loads nothing before it. After it,
//     weights go through ds_ldw (ld.global.nc) and everything an earlier kernel may have written
//     goes through loopy_ld_act.
//   * Positions and tokens come from DsStep on the device, so a captured draft graph stays valid
//     for every step. Context K/V rows are indexed by absolute position, so rolling the drafter
//     back only moves n_ctx.
//
// The drafter only proposes tokens. The target verifies every draft, so the shortlist head and
// the arithmetic here never change the generated text, only the acceptance rate.
//
// Nothing here has run on a GPU yet.
#include "inkling2_dspark_api.h"
#include "common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mutex>
#include <stdint.h>
#include <stdlib.h>
#include <utility>

#define DS_THREADS 256u
#define DS_WARPS (DS_THREADS / 32u)
#define DS_NEG_INF (-3.402823466e+38f)
#define DS_BAD static_cast<int32_t>(cudaErrorInvalidValue)

template <typename T>
__host__ __device__ __forceinline__ T* ds_p(uint64_t v) {
    return reinterpret_cast<T*>(static_cast<uintptr_t>(v));
}

// Weight load. The identifier w_qs marks weight loads for scripts/pdl_sass_scan.py.
template <typename T>
__device__ __forceinline__ T ds_ldw(const T* w_qs) {
    return __ldg(w_qs);
}

__device__ __forceinline__ float ds_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

template <uint32_t LPR>
__device__ __forceinline__ float ds_subwarp_sum(float v) {
#pragma unroll
    for (int o = static_cast<int>(LPR >> 1); o > 0; o >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

__device__ __forceinline__ float ds_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

// Sum over the CTA: warp tree, then warps in index order. Every thread gets the result.
__device__ __forceinline__ float ds_cta_sum(float part, float* s_w) {
    part = ds_warp_sum(part);
    if ((threadIdx.x & 31u) == 0u) s_w[threadIdx.x >> 5] = part;
    __syncthreads();
    float tot = s_w[0];
    for (uint32_t w = 1u; w < (blockDim.x >> 5); ++w) tot = __fadd_rn(tot, s_w[w]);
    __syncthreads();
    return tot;
}

__device__ __forceinline__ float ds_cta_max(float part, float* s_w) {
    part = ds_warp_max(part);
    if ((threadIdx.x & 31u) == 0u) s_w[threadIdx.x >> 5] = part;
    __syncthreads();
    float tot = s_w[0];
    for (uint32_t w = 1u; w < (blockDim.x >> 5); ++w) tot = fmaxf(tot, s_w[w]);
    __syncthreads();
    return tot;
}

__device__ __forceinline__ float ds_rms_inv(float ss, uint32_t n, float eps) {
    return __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(ss, static_cast<float>(n)), eps)));
}

__device__ __forceinline__ float ds_sigmoid(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

__device__ __forceinline__ float ds_silu(float x) {
    return __fdiv_rn(x, __fadd_rn(1.0f, expf(-x)));
}

// Dot of 8 weights with 8 activations: two interleaved chains, then one add.
__device__ __forceinline__ float ds_dot8(const float* w, float4 x0, float4 x1) {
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

// Exact int8 to f32 for byte `sel & 3` of u = q ^ 0x80808080.
#define DS_S8(u, sel) (__uint_as_float(__byte_perm((u), 0x4B000000u, (sel))) - 8388736.0f)

__device__ __forceinline__ float ds_ue4m3(uint32_t x) {
    const uint32_t c = x & 0x7Fu;
    if (c == 0u || c == 0x7Fu) return 0.0f;
    const uint32_t e = (c >> 3) & 0xFu;
    const uint32_t m = c & 7u;
    const float sub = __fmul_rn(static_cast<float>(m), 1.953125e-3f);
    const float nrm = __uint_as_float(((e + 120u) << 23) | (m << 20));
    return e == 0u ? sub : nrm;
}

__device__ __forceinline__ float ds_ue4m3_rcp(uint32_t x) {
    const uint32_t c = x & 0x7Fu;
    if (c == 0u || c == 0x7Fu) return 0.0f;
    const uint32_t e = (c >> 3) & 0xFu;
    const uint32_t m = c & 7u;
    if (e == 0u) {
        return (m < 4u)
            ? ((m < 2u) ? (m == 0u ? 0.0f : 512.0f) : (m == 2u ? 256.0f : 512.0f / 3.0f))
            : ((m < 6u) ? (m == 4u ? 128.0f : 512.0f / 5.0f) : (m == 6u ? 512.0f / 6.0f : 512.0f / 7.0f));
    }
    const float mr = (m < 4u)
        ? ((m < 2u) ? (m == 0u ? 1.0f : 8.0f / 9.0f) : (m == 2u ? 8.0f / 10.0f : 8.0f / 11.0f))
        : ((m < 6u) ? (m == 4u ? 8.0f / 12.0f : 8.0f / 13.0f) : (m == 6u ? 8.0f / 14.0f : 8.0f / 15.0f));
    return __fmul_rn(__uint_as_float((134u - e) << 23), mr);
}

__device__ __forceinline__ uint32_t ds_ue4m3_up(float s) {
    if (!(s > 0.0f)) return 0u;
    if (s >= 448.0f) return 0x7Eu;
    if (s < 0.015625f) return static_cast<uint32_t>(ceilf(s * 512.0f));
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

__device__ __forceinline__ uint32_t ds_e2m1_code(float v) {
    const float a = fabsf(v);
    const uint32_t c = static_cast<uint32_t>(a > 0.25f) + static_cast<uint32_t>(a >= 0.75f)
        + static_cast<uint32_t>(a > 1.25f) + static_cast<uint32_t>(a >= 1.75f)
        + static_cast<uint32_t>(a > 2.5f) + static_cast<uint32_t>(a >= 3.5f)
        + static_cast<uint32_t>(a > 5.0f);
    return (c != 0u && v < 0.0f) ? (c | 8u) : c;
}

__device__ __forceinline__ uint32_t ds_e2m1x2_code(float v0, float v1) {
#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
    unsigned short r;
    asm("{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, %2, %1; mov.b16 %0, {p, 0}; }"
        : "=h"(r)
        : "f"(v0), "f"(v1));
    uint32_t out = static_cast<uint32_t>(r) & 0xFFu;
    out &= 0x77u | (((out & 0x77u) + 0x77u) & 0x88u);
    return out;
#else
    return ds_e2m1_code(v0) | (ds_e2m1_code(v1) << 4);
#endif
}

__device__ __forceinline__ float2 ds_h2_to_f2(uint32_t h) {
    __half2 v;
    memcpy(&v, &h, 4u);
    return __half22float2(v);
}

__device__ __forceinline__ void ds_ldg256_u4x2(const void* w_qs, uint4& q0, uint4& q1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    ((__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9))
    asm("ld.global.nc.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(q0.x), "=r"(q0.y), "=r"(q0.z), "=r"(q0.w),
          "=r"(q1.x), "=r"(q1.y), "=r"(q1.z), "=r"(q1.w)
        : "l"(w_qs));
#else
    const uint4* p4 = reinterpret_cast<const uint4*>(w_qs);
    q0 = __ldg(p4);
    q1 = __ldg(p4 + 1);
#endif
}

#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
#define DS_HAS_FP4_MMA 1
#else
#define DS_HAS_FP4_MMA 0
#endif

__device__ __forceinline__ float ds_exp2f(float x) {
#if defined(__CUDA_ARCH__)
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ uint32_t ds_smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ds_ldsm2(uint32_t& r0, uint32_t& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(ds_smem_u32(p)));
}

__device__ __forceinline__ void ds_ldsm4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(ds_smem_u32(p)));
}

__device__ __forceinline__ uint32_t ds_scale_e2m1x2_f16x2(uint32_t byte8, __half2 d_h2) {
#if DS_HAS_FP4_MMA
    uint32_t h;
    asm("{\n\t.reg .b8 b;\n\tcvt.u8.u32 b, %1;\n\tcvt.rn.f16x2.e2m1x2 %0, b;\n\t}" : "=r"(h) : "r"(byte8));
    __half2 hv;
    memcpy(&hv, &h, 4u);
    hv = __hmul2(hv, d_h2);
    uint32_t out;
    memcpy(&out, &hv, 4u);
    return out;
#else
    (void)byte8; (void)d_h2;
    return 0u;
#endif
}

__device__ __forceinline__ float ds_e2m1_val(uint32_t c) {
    const uint32_t m = c & 7u;
    const float mag = m < 4u ? 0.5f * static_cast<float>(m)
                             : static_cast<float>(2u << ((m - 4u) >> 1)) * ((m & 1u) != 0u ? 1.5f : 1.0f);
    return (c & 8u) != 0u ? -mag : mag;
}

__device__ __forceinline__ void ds_omma(
    float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb
) {
#if DS_HAS_FP4_MMA
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
    (void)c; (void)a; (void)b0; (void)b1; (void)sfa; (void)sfb;
    __trap();
#endif
}

__device__ __forceinline__ void ds_hmma_f16(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)c; (void)a; (void)b0; (void)b1;
    __trap();
#endif
}

__device__ __forceinline__ void ds_e2m1x8(uint32_t q, float* w) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        uint32_t h;
        asm("{\n\t.reg .b8 b;\n\tcvt.u8.u32 b, %1;\n\tcvt.rn.f16x2.e2m1x2 %0, b;\n\t}" : "=r"(h) : "r"(q >> (8u * k)));
        const float2 f = ds_h2_to_f2(h);
        w[2u * k] = f.x;
        w[2u * k + 1u] = f.y;
    }
#else
    const uint32_t lo = q & 0x07070707u;
    const uint32_t hi = (q >> 4) & 0x07070707u;
    const uint32_t ylo = lo | (lo >> 4);
    const uint32_t yhi = hi | (hi >> 4);
    const uint32_t sel_lo = (ylo & 0xFFu) | ((ylo >> 8) & 0xFF00u);
    const uint32_t sel_hi = (yhi & 0xFFu) | ((yhi >> 8) & 0xFF00u);
    const uint32_t m_lo = __byte_perm(0x3E3C3800u, 0x46444240u, sel_lo) | ((q << 4) & 0x80808080u);
    const uint32_t m_hi = __byte_perm(0x3E3C3800u, 0x46444240u, sel_hi) | (q & 0x80808080u);
    const float2 f0 = ds_h2_to_f2(__byte_perm(m_lo, m_hi, 0x4000u) & 0xFF00FF00u);
    const float2 f1 = ds_h2_to_f2(__byte_perm(m_lo, m_hi, 0x5010u) & 0xFF00FF00u);
    const float2 f2 = ds_h2_to_f2(__byte_perm(m_lo, m_hi, 0x6020u) & 0xFF00FF00u);
    const float2 f3 = ds_h2_to_f2(__byte_perm(m_lo, m_hi, 0x7030u) & 0xFF00FF00u);
    w[0] = f0.x;
    w[1] = f0.y;
    w[2] = f1.x;
    w[3] = f1.y;
    w[4] = f2.x;
    w[5] = f2.y;
    w[6] = f3.x;
    w[7] = f3.y;
#endif
}

// Loads weight unit u (elements 8u .. 8u + 7) of a row. d receives the Q8_0 block scale.
__device__ __forceinline__ void ds_unit_load(const DsMat& m, size_t row, uint32_t u, float* w, float& d) {
    if (m.fmt == DS_FMT_Q8_0) {
        const uint8_t* rq = ds_p<const uint8_t>(m.qs) + row * m.n_cols;
        const unsigned short* rs = ds_p<const unsigned short>(m.scales) + row * (m.n_cols / 32u);
        const uint2 q = ds_ldw(reinterpret_cast<const uint2*>(rq) + u);
        d = __half2float(__ushort_as_half(ds_ldw(rs + (u >> 2))));
        const uint32_t u0 = q.x ^ 0x80808080u;
        const uint32_t u1 = q.y ^ 0x80808080u;
        w[0] = DS_S8(u0, 0x7540u);
        w[1] = DS_S8(u0, 0x7541u);
        w[2] = DS_S8(u0, 0x7542u);
        w[3] = DS_S8(u0, 0x7543u);
        w[4] = DS_S8(u1, 0x7540u);
        w[5] = DS_S8(u1, 0x7541u);
        w[6] = DS_S8(u1, 0x7542u);
        w[7] = DS_S8(u1, 0x7543u);
    } else if (m.fmt == DS_FMT_NVFP4) {
        const uint8_t* rq = ds_p<const uint8_t>(m.qs) + row * (m.n_cols / 2u);
        const uint8_t* rs = ds_p<const uint8_t>(m.scales) + row * (m.n_cols / 16u);
        const uint32_t q = ds_ldw(reinterpret_cast<const uint32_t*>(rq) + u);
        d = ds_ue4m3(ds_ldw(rs + (u >> 1)));
        ds_e2m1x8(q, w);
    } else if (m.fmt == DS_FMT_BF16) {
        const uint8_t* rq = ds_p<const uint8_t>(m.qs) + row * m.n_cols * 2u;
        const uint4 q = ds_ldw(reinterpret_cast<const uint4*>(rq) + u);
        w[0] = __uint_as_float(q.x << 16);
        w[1] = __uint_as_float(q.x & 0xFFFF0000u);
        w[2] = __uint_as_float(q.y << 16);
        w[3] = __uint_as_float(q.y & 0xFFFF0000u);
        w[4] = __uint_as_float(q.z << 16);
        w[5] = __uint_as_float(q.z & 0xFFFF0000u);
        w[6] = __uint_as_float(q.w << 16);
        w[7] = __uint_as_float(q.w & 0xFFFF0000u);
        d = 1.0f;
    } else {
        const float4* rq = reinterpret_cast<const float4*>(ds_p<const float>(m.qs) + row * m.n_cols);
        const float4 a = ds_ldw(rq + 2u * u);
        const float4 b = ds_ldw(rq + 2u * u + 1u);
        w[0] = a.x;
        w[1] = a.y;
        w[2] = a.z;
        w[3] = a.w;
        w[4] = b.x;
        w[5] = b.y;
        w[6] = b.z;
        w[7] = b.w;
        d = 1.0f;
    }
}

__device__ __forceinline__ float ds_unit_apply(uint32_t fmt, const float* w, float d, float4 x0, float4 x1, float acc) {
    const float p = ds_dot8(w, x0, x1);
    return (fmt == DS_FMT_Q8_0 || fmt == DS_FMT_NVFP4) ? fmaf(d, p, acc) : __fadd_rn(acc, p);
}

// One weight element as f32 (scaled for Q8_0 and NVFP4). For row gathers and embeddings.
__device__ __forceinline__ float ds_elem(const DsMat& m, size_t row, uint32_t i) {
    if (m.fmt == DS_FMT_Q8_0) {
        const signed char* q = ds_p<const signed char>(m.qs);
        const unsigned short* sc = ds_p<const unsigned short>(m.scales);
        const float d = __half2float(__ushort_as_half(ds_ldw(sc + row * (m.n_cols / 32u) + (i >> 5))));
        return __fmul_rn(d, static_cast<float>(ds_ldw(q + row * m.n_cols + i)));
    }
    if (m.fmt == DS_FMT_NVFP4) {
        const uint8_t* q = ds_p<const uint8_t>(m.qs) + row * (m.n_cols / 2u);
        const uint8_t* sc = ds_p<const uint8_t>(m.scales) + row * (m.n_cols / 16u);
        const uint32_t b = ds_ldw(q + (i >> 1));
        const uint32_t nib = (i & 1u) != 0u ? (b >> 4) : (b & 0xFu);
        const uint32_t cm = nib & 7u;
        const float mag = cm < 4u ? 0.5f * static_cast<float>(cm)
                                  : static_cast<float>(2u << ((cm - 4u) >> 1)) * ((cm & 1u) != 0u ? 1.5f : 1.0f);
        const float v = (nib & 8u) != 0u ? -mag : mag;
        const float d = ds_ue4m3(ds_ldw(sc + (i >> 4)));
        return __fmul_rn(d, v);
    }
    if (m.fmt == DS_FMT_BF16) {
        const unsigned short* q = ds_p<const unsigned short>(m.qs);
        return __uint_as_float(static_cast<uint32_t>(ds_ldw(q + row * m.n_cols + i)) << 16);
    }
    return ds_ldw(ds_p<const float>(m.qs) + row * m.n_cols + i);
}

template <uint32_t STRIDE, uint32_t NT>
__device__ __forceinline__ void ds_accum_slice(
    const DsMat& mat, size_t row, uint32_t k0, uint32_t kc, const float* s_x,
    uint32_t x_tok_stride, uint32_t n_tok, uint32_t sub, float* out_acc
) {
    if (mat.fmt == DS_FMT_Q8_0 && (kc & 15u) == 0u && (mat.n_cols & 15u) == 0u) {
        const uint8_t* rq = ds_p<const uint8_t>(mat.qs) + row * mat.n_cols + k0;
        const unsigned short* rs = ds_p<const unsigned short>(mat.scales) + row * (mat.n_cols >> 5) + (k0 >> 5);
        auto q8_accum_u4 = [&](const uint4& q, float sc, uint32_t elem_off) {
            const uint32_t u0 = q.x ^ 0x80808080u;
            const uint32_t u1 = q.y ^ 0x80808080u;
            const uint32_t u2 = q.z ^ 0x80808080u;
            const uint32_t u3 = q.w ^ 0x80808080u;
            float w0[8] = {
                DS_S8(u0, 0x7540u), DS_S8(u0, 0x7541u), DS_S8(u0, 0x7542u), DS_S8(u0, 0x7543u),
                DS_S8(u1, 0x7540u), DS_S8(u1, 0x7541u), DS_S8(u1, 0x7542u), DS_S8(u1, 0x7543u),
            };
            float w1[8] = {
                DS_S8(u2, 0x7540u), DS_S8(u2, 0x7541u), DS_S8(u2, 0x7542u), DS_S8(u2, 0x7543u),
                DS_S8(u3, 0x7540u), DS_S8(u3, 0x7541u), DS_S8(u3, 0x7542u), DS_S8(u3, 0x7543u),
            };
#pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) {
                if (t < n_tok) {
                    const float4* sx4 = reinterpret_cast<const float4*>(s_x + static_cast<size_t>(t) * x_tok_stride + elem_off);
                    const float d0 = ds_dot8(w0, sx4[0], sx4[1]);
                    const float d1 = ds_dot8(w1, sx4[2], sx4[3]);
                    out_acc[t] = fmaf(sc, __fadd_rn(d0, d1), out_acc[t]);
                }
            }
        };
        if ((kc & 31u) == 0u && (mat.n_cols & 31u) == 0u && (reinterpret_cast<uintptr_t>(rq) & 31u) == 0u) {
            const uint32_t n32 = kc >> 5;
            for (uint32_t p = sub; p < n32; p += STRIDE) {
                uint4 q0, q1;
                ds_ldg256_u4x2(rq + static_cast<size_t>(p) * 32u, q0, q1);
                const float sc = __half2float(__ushort_as_half(ds_ldw(rs + p)));
                const uint32_t elem = p << 5;
                q8_accum_u4(q0, sc, elem);
                q8_accum_u4(q1, sc, elem + 16u);
            }
            return;
        }
        if ((reinterpret_cast<uintptr_t>(rq) & 15u) == 0u) {
            const uint4* rq4 = reinterpret_cast<const uint4*>(rq);
            const uint32_t n16 = kc >> 4;
            for (uint32_t p = sub; p < n16; p += STRIDE) {
                const uint4 q = ds_ldw(rq4 + p);
                const float sc = __half2float(__ushort_as_half(ds_ldw(rs + (p >> 1))));
                q8_accum_u4(q, sc, p << 4);
            }
            return;
        }
    }
    if (mat.fmt == DS_FMT_NVFP4 && (kc & 31u) == 0u && (mat.n_cols & 31u) == 0u) {
        const uint8_t* rq = ds_p<const uint8_t>(mat.qs) + row * (mat.n_cols >> 1) + (k0 >> 1);
        const uint8_t* rs = ds_p<const uint8_t>(mat.scales) + row * (mat.n_cols >> 4) + (k0 >> 4);
        auto nvfp4_accum_u4 = [&](const uint4& q, uint32_t sc16, uint32_t elem_off) {
            const float d0 = ds_ue4m3(sc16 & 0xFFu);
            const float d1 = ds_ue4m3((sc16 >> 8) & 0xFFu);
            float w[8];
            float p0[NT];
            ds_e2m1x8(q.x, w);
#pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) {
                if (t < n_tok) {
                    const float4* sx4 = reinterpret_cast<const float4*>(s_x + static_cast<size_t>(t) * x_tok_stride + elem_off);
                    p0[t] = ds_dot8(w, sx4[0], sx4[1]);
                }
            }
            ds_e2m1x8(q.y, w);
#pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) {
                if (t < n_tok) {
                    const float4* sx4 = reinterpret_cast<const float4*>(s_x + static_cast<size_t>(t) * x_tok_stride + elem_off);
                    const float s = __fadd_rn(p0[t], ds_dot8(w, sx4[2], sx4[3]));
                    out_acc[t] = fmaf(d0, s, out_acc[t]);
                }
            }
            ds_e2m1x8(q.z, w);
#pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) {
                if (t < n_tok) {
                    const float4* sx4 = reinterpret_cast<const float4*>(s_x + static_cast<size_t>(t) * x_tok_stride + elem_off);
                    p0[t] = ds_dot8(w, sx4[4], sx4[5]);
                }
            }
            ds_e2m1x8(q.w, w);
#pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) {
                if (t < n_tok) {
                    const float4* sx4 = reinterpret_cast<const float4*>(s_x + static_cast<size_t>(t) * x_tok_stride + elem_off);
                    const float s = __fadd_rn(p0[t], ds_dot8(w, sx4[6], sx4[7]));
                    out_acc[t] = fmaf(d1, s, out_acc[t]);
                }
            }
        };
        if ((kc & 63u) == 0u && (mat.n_cols & 63u) == 0u
            && (reinterpret_cast<uintptr_t>(rq) & 31u) == 0u
            && (reinterpret_cast<uintptr_t>(rs) & 3u) == 0u) {
            const uint32_t* rs32 = reinterpret_cast<const uint32_t*>(rs);
            const uint32_t n64 = kc >> 6;
            for (uint32_t p = sub; p < n64; p += STRIDE) {
                uint4 q0, q1;
                ds_ldg256_u4x2(rq + static_cast<size_t>(p) * 32u, q0, q1);
                const uint32_t sc = ds_ldw(rs32 + p);
                const uint32_t elem = p << 6;
                nvfp4_accum_u4(q0, sc & 0xFFFFu, elem);
                nvfp4_accum_u4(q1, sc >> 16, elem + 32u);
            }
            return;
        }
        if ((reinterpret_cast<uintptr_t>(rq) & 15u) == 0u) {
            const uint4* rq4 = reinterpret_cast<const uint4*>(rq);
            const uint16_t* rs16 = reinterpret_cast<const uint16_t*>(rs);
            const uint32_t n32 = kc >> 5;
            for (uint32_t p = sub; p < n32; p += STRIDE) {
                const uint4 q = ds_ldw(rq4 + p);
                const uint32_t sc = ds_ldw(rs16 + p);
                nvfp4_accum_u4(q, sc, p << 5);
            }
            return;
        }
    }
    if (mat.fmt == DS_FMT_BF16 && (kc & 15u) == 0u) {
        const uint8_t* rq = ds_p<const uint8_t>(mat.qs) + (row * static_cast<size_t>(mat.n_cols) + k0) * 2u;
        if ((reinterpret_cast<uintptr_t>(rq) & 31u) == 0u) {
            auto bf16_accum_u4 = [&](const uint4& q, uint32_t elem_off) {
                const float w[8] = {
                    __uint_as_float(q.x << 16), __uint_as_float(q.x & 0xFFFF0000u),
                    __uint_as_float(q.y << 16), __uint_as_float(q.y & 0xFFFF0000u),
                    __uint_as_float(q.z << 16), __uint_as_float(q.z & 0xFFFF0000u),
                    __uint_as_float(q.w << 16), __uint_as_float(q.w & 0xFFFF0000u),
                };
#pragma unroll
                for (uint32_t t = 0u; t < NT; ++t) {
                    if (t < n_tok) {
                        const float4* sx4 = reinterpret_cast<const float4*>(s_x + static_cast<size_t>(t) * x_tok_stride + elem_off);
                        out_acc[t] = __fadd_rn(out_acc[t], ds_dot8(w, sx4[0], sx4[1]));
                    }
                }
            };
            const uint32_t n16 = kc >> 4;
            for (uint32_t p = sub; p < n16; p += STRIDE) {
                uint4 q0, q1;
                ds_ldg256_u4x2(rq + static_cast<size_t>(p) * 32u, q0, q1);
                const uint32_t elem = p << 4;
                bf16_accum_u4(q0, elem);
                bf16_accum_u4(q1, elem + 8u);
            }
            return;
        }
    }
    const uint32_t u0 = k0 >> 3;
    const uint32_t nu = kc >> 3;
    float w[8];
    float d;
    for (uint32_t u = sub; u < nu; u += STRIDE) {
        ds_unit_load(mat, row, u0 + u, w, d);
#pragma unroll
        for (uint32_t t = 0u; t < NT; ++t) {
            if (t < n_tok) {
                const float4* sx4 = reinterpret_cast<const float4*>(s_x + static_cast<size_t>(t) * x_tok_stride) + 2u * u;
                out_acc[t] = ds_unit_apply(mat.fmt, w, d, sx4[0], sx4[1], out_acc[t]);
            }
        }
    }
}

// Row dot for NT tokens using CTA shared-memory staging for activations. Sub-warp of LPR
// threads walks chunks of 64/32 elements via LDG.E.256 (or 16/8-element fallback), reusing s_x
// across all (DS_THREADS / LPR) rows of the CTA (and across both gate & up in GLU).
template <uint32_t LPR, uint32_t NT>
__device__ __forceinline__ void ds_row_dot_smem(
    const DsMat& m, size_t row, bool valid_row, const float* x, uint32_t x_stride, uint32_t n_tok,
    const DsMat* m2, float* s_x, uint32_t kchunk, uint32_t sub, float* acc, float* acc2
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t n_cols = m.n_cols;
#pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) {
        acc[t] = 0.0f;
        if (m2 != nullptr) acc2[t] = 0.0f;
    }

    for (uint32_t k0 = 0u; k0 < n_cols; k0 += kchunk) {
        const uint32_t kc = min(kchunk, n_cols - k0);
        const uint32_t kc4 = kc >> 2;
        for (uint32_t t = 0u; t < NT; ++t) {
            if (t < n_tok) {
                const float4* src4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * x_stride + k0);
                float4* dst4 = reinterpret_cast<float4*>(s_x + static_cast<size_t>(t) * kchunk);
                for (uint32_t i = tid; i < kc4; i += blockDim.x) {
                    dst4[i] = loopy_ld_act(src4 + i);
                }
            }
        }
        __syncthreads();
        if (valid_row) {
            ds_accum_slice<LPR, NT>(m, row, k0, kc, s_x, kchunk, n_tok, sub, acc);
            if (m2 != nullptr) ds_accum_slice<LPR, NT>(*m2, row, k0, kc, s_x, kchunk, n_tok, sub, acc2);
        }
        if (k0 + kchunk < n_cols) __syncthreads();
    }
#pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) {
        acc[t] = ds_subwarp_sum<LPR>(acc[t]);
        if (m2 != nullptr) acc2[t] = ds_subwarp_sum<LPR>(acc2[t]);
    }
}

// NEOX rotation of one head held in shared memory. Pairs (i, i + rope_dim / 2).
__device__ __forceinline__ void ds_rope_pair(float* h, uint32_t i, uint32_t rope_dim, uint32_t pos, float theta) {
    const uint32_t half = rope_dim / 2u;
    const float inv_freq = __fdiv_rn(1.0f, powf(theta, __fdiv_rn(2.0f * static_cast<float>(i), static_cast<float>(rope_dim))));
    const float ang = __fmul_rn(static_cast<float>(pos), inv_freq);
    float s, c;
    sincosf(ang, &s, &c);
    const float x0 = h[i];
    const float x1 = h[i + half];
    h[i] = __fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s));
    h[i + half] = __fadd_rn(__fmul_rn(x0, s), __fmul_rn(x1, c));
}

// ---------------------------------------------------------------------------
// Block input
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) ds_embed_kernel(DsEmbedArgs a) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_w[DS_WARPS];
    const uint32_t j = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    DsStep* st = ds_p<DsStep>(a.st);
    float* out = ds_p<float>(a.out) + static_cast<size_t>(j) * a.d;
    const float* gamma = ds_p<const float>(a.gamma);
    if (j == 0u) {
        uint32_t tok = loopy_ld_act(&st->anchor);
        if (tok >= a.embd.n_rows) tok = a.embd.n_rows - 1u;
        float part = 0.0f;
        for (uint32_t i = tid; i < a.d; i += blockDim.x) {
            const float v = ds_elem(a.embd, tok, i);
            part = fmaf(v, v, part);
        }
        const float inv = ds_rms_inv(ds_cta_sum(part, s_w), a.d, a.eps);
        for (uint32_t i = tid; i < a.d; i += blockDim.x) {
            float v = __fmul_rn(__fmul_rn(ds_elem(a.embd, tok, i), inv), ds_ldw(gamma + i));
            if (a.emb_scale != 0.0f) v = __fmul_rn(v, a.emb_scale);
            out[i] = v;
        }
        float* state = ds_p<float>(a.state);
        for (uint32_t i = tid; i < a.rank; i += blockDim.x) state[i] = 0.0f;
        if (tid == 0u) st->prev = tok;
    } else {
        const float* mask = ds_p<const float>(a.mask) + static_cast<size_t>(j - 1u) * a.d;
        for (uint32_t i = tid; i < a.d; i += blockDim.x) {
            float v = ds_ldw(mask + i);
            if (a.emb_scale != 0.0f) v = __fmul_rn(v, a.emb_scale);
            out[i] = v;
        }
    }
}

// ---------------------------------------------------------------------------
// Residual add and RMS norm
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) ds_norm_kernel(DsNormArgs a) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_w[DS_WARPS];
    const uint32_t t = blockIdx.x;
    const size_t off = static_cast<size_t>(t) * a.d;
    const float* pa = ds_p<const float>(a.a) + off;
    const float* pb = a.b ? ds_p<const float>(a.b) + off : nullptr;
    float* sum_out = a.sum_out ? ds_p<float>(a.sum_out) + off : nullptr;
    float part = 0.0f;
    for (uint32_t i = threadIdx.x; i < a.d; i += blockDim.x) {
        float v = loopy_ld_act(pa + i);
        if (pb) v = __fadd_rn(v, loopy_ld_act(pb + i));
        if (sum_out) sum_out[i] = v;
        part = fmaf(v, v, part);
    }
    const float inv = ds_rms_inv(ds_cta_sum(part, s_w), a.d, a.eps);
    const float* gamma = ds_p<const float>(a.gamma);
    float* out = ds_p<float>(a.out) + off;
    for (uint32_t i = threadIdx.x; i < a.d; i += blockDim.x) {
        // The same thread wrote sum_out[i] above, so reading it back is ordered.
        float v;
        if (sum_out) {
            v = sum_out[i];
        } else {
            v = loopy_ld_act(pa + i);
            if (pb) v = __fadd_rn(v, loopy_ld_act(pb + i));
        }
        out[i] = __fmul_rn(__fmul_rn(v, inv), ds_ldw(gamma + i));
    }
}

// ---------------------------------------------------------------------------
// Dense GEMV for 1..16 tokens. One row per LPR-lane sub-warp, (256 / LPR) rows per CTA.
// ---------------------------------------------------------------------------

template <uint32_t N_COLS>
__device__ __forceinline__ void ds_f16mma_load_x(
    const float* x, uint32_t x_stride, uint32_t n_tok, uint32_t k0, uint32_t kc, __half* sm_b
) {
    // sm_b layout: [k16][N_COLS][24] halfs (48B per column, zero ldmatrix bank conflicts).
    const uint32_t kc4 = kc >> 2;
    const uint32_t total = N_COLS * kc4;
    for (uint32_t idx = threadIdx.x; idx < total; idx += blockDim.x) {
        const uint32_t t = idx / kc4;
        const uint32_t q = idx - t * kc4;
        const uint32_t k16 = q >> 2;
        const uint32_t in16 = (q & 3u) << 2;
        uint2 out = make_uint2(0u, 0u);
        if (t < n_tok) {
            const float4 v = loopy_ld_act(reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * x_stride + k0) + q);
            const __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
            const __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
            memcpy(&out.x, &h0, 4u);
            memcpy(&out.y, &h1, 4u);
        }
        *reinterpret_cast<uint2*>(&sm_b[(k16 * N_COLS + t) * 24u + in16]) = out;
    }
}

template <uint32_t NT_TILES>
__device__ __forceinline__ void ds_f16mma_accum_warp(
    const uint8_t* w_qs, const uint8_t* w_sc, uint32_t n_cols, uint32_t wr, bool valid_w,
    uint32_t col0, const __half* sm_b, uint32_t k16_base, float acc[NT_TILES][4]
) {
    constexpr uint32_t N_COLS = NT_TILES * 8u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t h = lane & 1u;
    const uint4 qv = valid_w
        ? ds_ldw(reinterpret_cast<const uint4*>(w_qs + static_cast<size_t>(wr) * (n_cols >> 1) + (col0 >> 1)) + h)
        : make_uint4(0u, 0u, 0u, 0u);
    const uint32_t sc32 = valid_w
        ? static_cast<uint32_t>(ds_ldw(reinterpret_cast<const uint16_t*>(w_sc + static_cast<size_t>(wr) * (n_cols >> 4) + (col0 >> 4)) + h))
        : 0u;

#pragma unroll
    for (uint32_t hk = 0u; hk < 2u; ++hk) {
        const uint32_t src0 = 2u * g + hk;
        const uint32_t src1 = 2u * (g + 8u) + hk;
        const uint32_t w0_x = __shfl_sync(0xffffffffu, qv.x, src0);
        const uint32_t w0_y = __shfl_sync(0xffffffffu, qv.y, src0);
        const uint32_t w0_z = __shfl_sync(0xffffffffu, qv.z, src0);
        const uint32_t w0_w = __shfl_sync(0xffffffffu, qv.w, src0);
        const uint32_t s0 = __shfl_sync(0xffffffffu, sc32, src0);
        const uint32_t w1_x = __shfl_sync(0xffffffffu, qv.x, src1);
        const uint32_t w1_y = __shfl_sync(0xffffffffu, qv.y, src1);
        const uint32_t w1_z = __shfl_sync(0xffffffffu, qv.z, src1);
        const uint32_t w1_w = __shfl_sync(0xffffffffu, qv.w, src1);
        const uint32_t s1 = __shfl_sync(0xffffffffu, sc32, src1);

#pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const __half2 d0 = __half2half2(__float2half_rn(ds_ue4m3((s0 >> (8u * s)) & 0xFFu)));
            const __half2 d1 = __half2half2(__float2half_rn(ds_ue4m3((s1 >> (8u * s)) & 0xFFu)));
            const uint32_t wl0 = (s == 0u) ? w0_x : w0_z;
            const uint32_t wh0 = (s == 0u) ? w0_y : w0_w;
            const uint32_t wl1 = (s == 0u) ? w1_x : w1_z;
            const uint32_t wh1 = (s == 0u) ? w1_y : w1_w;
            uint32_t a[4];
            a[0] = ds_scale_e2m1x2_f16x2((wl0 >> (8u * tig)) & 0xFFu, d0);
            a[1] = ds_scale_e2m1x2_f16x2((wl1 >> (8u * tig)) & 0xFFu, d1);
            a[2] = ds_scale_e2m1x2_f16x2((wh0 >> (8u * tig)) & 0xFFu, d0);
            a[3] = ds_scale_e2m1x2_f16x2((wh1 >> (8u * tig)) & 0xFFu, d1);
            const uint32_t k16 = k16_base + hk * 2u + s;
            if constexpr (NT_TILES == 1u) {
                uint32_t b0, b1;
                ds_ldsm2(b0, b1, sm_b + (k16 * N_COLS + (lane & 7u)) * 24u + ((lane >> 3) & 1u) * 8u);
                ds_hmma_f16(acc[0], a, b0, b1);
            } else {
                uint32_t b00, b01, b10, b11;
                const uint32_t col = (lane >> 4) * 8u + (lane & 7u);
                ds_ldsm4(b00, b01, b10, b11, sm_b + (k16 * N_COLS + col) * 24u + ((lane >> 3) & 1u) * 8u);
                ds_hmma_f16(acc[0], a, b00, b01);
                ds_hmma_f16(acc[1], a, b10, b11);
            }
        }
    }
}

template <uint32_t NT_TILES>
__global__ void __launch_bounds__(128) ds_gemv_mma_kernel(DsGemvArgs a, uint32_t kchunk) {
    LOOPY_PDL_ENTRY();
    constexpr uint32_t N_COLS = NT_TILES * 8u;
    constexpr uint32_t WARPS = 4u;
    extern __shared__ __align__(16) __half ds_gemv_mma_smem[];

    uint32_t si = 0u;
    while (si + 1u < a.n_seg && blockIdx.x >= a.seg[si + 1u].cta0) ++si;
    const DsSeg& s = a.seg[si];
    const uint32_t row_base = (blockIdx.x - s.cta0) * 16u;
    if (row_base >= s.w.n_rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t g = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t r = lane >> 1;
    const uint32_t wr = row_base + r;
    const bool valid_w = wr < s.w.n_rows;

    const uint32_t n_cols = s.w.n_cols;
    const float* x = ds_p<const float>(s.x);
    const uint8_t* w_qs = ds_p<const uint8_t>(s.w.qs);
    const uint8_t* w_sc = ds_p<const uint8_t>(s.w.scales);
    const uint8_t* w2_qs = s.glu ? ds_p<const uint8_t>(s.w2.qs) : nullptr;
    const uint8_t* w2_sc = s.glu ? ds_p<const uint8_t>(s.w2.scales) : nullptr;

    float acc[NT_TILES][4] = {};
    float acc2[NT_TILES][4] = {};

    for (uint32_t k0 = 0u; k0 < n_cols; k0 += kchunk) {
        const uint32_t kc = min(kchunk, n_cols - k0);
        const uint32_t k64_n = kc >> 6;
        ds_f16mma_load_x<N_COLS>(x, a.x_stride, a.n_tok, k0, kc, ds_gemv_mma_smem);
        __syncthreads();

        for (uint32_t k64 = warp; k64 < k64_n; k64 += WARPS) {
            const uint32_t col0 = k0 + (k64 << 6);
            ds_f16mma_accum_warp<NT_TILES>(w_qs, w_sc, n_cols, wr, valid_w, col0, ds_gemv_mma_smem, k64 << 2, acc);
            if (s.glu) {
                ds_f16mma_accum_warp<NT_TILES>(w2_qs, w2_sc, n_cols, wr, valid_w, col0, ds_gemv_mma_smem, k64 << 2, acc2);
            }
        }
        if (k0 + kchunk < n_cols) __syncthreads();
    }

    __syncthreads();
    float* s_red = reinterpret_cast<float*>(ds_gemv_mma_smem);
#pragma unroll
    for (uint32_t jt = 0u; jt < NT_TILES; ++jt) {
        const size_t woff = (static_cast<size_t>(warp) * 16u) * N_COLS + jt * 8u + 2u * tig;
        s_red[woff + g * N_COLS] = acc[jt][0];
        s_red[woff + g * N_COLS + 1u] = acc[jt][1];
        s_red[woff + (g + 8u) * N_COLS] = acc[jt][2];
        s_red[woff + (g + 8u) * N_COLS + 1u] = acc[jt][3];
    }
    if (s.glu) {
        float* s_red2 = s_red + WARPS * 16u * N_COLS;
#pragma unroll
        for (uint32_t jt = 0u; jt < NT_TILES; ++jt) {
            const size_t woff = (static_cast<size_t>(warp) * 16u) * N_COLS + jt * 8u + 2u * tig;
            s_red2[woff + g * N_COLS] = acc2[jt][0];
            s_red2[woff + g * N_COLS + 1u] = acc2[jt][1];
            s_red2[woff + (g + 8u) * N_COLS] = acc2[jt][2];
            s_red2[woff + (g + 8u) * N_COLS + 1u] = acc2[jt][3];
        }
    }
    __syncthreads();

    float* s_red2 = s_red + WARPS * 16u * N_COLS;
    const float* bias = s.bias ? ds_p<const float>(s.bias) : nullptr;
    float* out = ds_p<float>(s.out);
    for (uint32_t idx = tid; idx < 16u * a.n_tok; idx += blockDim.x) {
        const uint32_t lr = idx / a.n_tok;
        const uint32_t t = idx - lr * a.n_tok;
        const uint32_t row = row_base + lr;
        if (row >= s.w.n_rows) continue;
        float y = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < WARPS; ++w) y = __fadd_rn(y, s_red[(w * 16u + lr) * N_COLS + t]);
        if (s.glu) {
            float u = 0.0f;
#pragma unroll
            for (uint32_t w = 0u; w < WARPS; ++w) u = __fadd_rn(u, s_red2[(w * 16u + lr) * N_COLS + t]);
            y = __fmul_rn(ds_silu(y), u);
        }
        if (bias != nullptr) y = __fadd_rn(y, ds_ldw(bias + row));
        out[static_cast<size_t>(t) * s.out_stride + row] = y;
    }
}

template <uint32_t NT_TILES>
__global__ void __launch_bounds__(128) ds_gemv_mma_splitk_kernel(
    DsGemvArgs a, uint32_t kchunk, uint64_t scratch, uint32_t split_k
) {
    LOOPY_PDL_ENTRY();
    constexpr uint32_t N_COLS = NT_TILES * 8u;
    constexpr uint32_t WARPS = 4u;
    extern __shared__ __align__(16) __half ds_gemv_mma_smem[];

    const DsSeg& s = a.seg[0];
    const uint32_t row_base = blockIdx.x * 16u;
    const uint32_t sk = blockIdx.y;
    if (row_base >= s.w.n_rows || sk >= split_k) return;

    const uint32_t n_cols = s.w.n_cols;
    const uint32_t n_k64 = n_cols >> 6;
    const uint32_t k_lo = ((sk * n_k64) / split_k) << 6;
    const uint32_t k_hi = (((sk + 1u) * n_k64) / split_k) << 6;
    if (k_lo >= k_hi) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t g = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t r = lane >> 1;
    const uint32_t wr = row_base + r;
    const bool valid_w = wr < s.w.n_rows;

    const float* x = ds_p<const float>(s.x);
    const uint8_t* w_qs = ds_p<const uint8_t>(s.w.qs);
    const uint8_t* w_sc = ds_p<const uint8_t>(s.w.scales);

    float acc[NT_TILES][4] = {};
    for (uint32_t k0 = k_lo; k0 < k_hi; k0 += kchunk) {
        const uint32_t kc = min(kchunk, k_hi - k0);
        const uint32_t k64_n = kc >> 6;
        ds_f16mma_load_x<N_COLS>(x, a.x_stride, a.n_tok, k0, kc, ds_gemv_mma_smem);
        __syncthreads();

        for (uint32_t k64 = warp; k64 < k64_n; k64 += WARPS) {
            const uint32_t col0 = k0 + (k64 << 6);
            ds_f16mma_accum_warp<NT_TILES>(w_qs, w_sc, n_cols, wr, valid_w, col0, ds_gemv_mma_smem, k64 << 2, acc);
        }
        if (k0 + kchunk < k_hi) __syncthreads();
    }

    __syncthreads();
    float* s_red = reinterpret_cast<float*>(ds_gemv_mma_smem);
#pragma unroll
    for (uint32_t jt = 0u; jt < NT_TILES; ++jt) {
        const size_t woff = (static_cast<size_t>(warp) * 16u) * N_COLS + jt * 8u + 2u * tig;
        s_red[woff + g * N_COLS] = acc[jt][0];
        s_red[woff + g * N_COLS + 1u] = acc[jt][1];
        s_red[woff + (g + 8u) * N_COLS] = acc[jt][2];
        s_red[woff + (g + 8u) * N_COLS + 1u] = acc[jt][3];
    }
    __syncthreads();

    float* dst = ds_p<float>(scratch) + static_cast<size_t>(sk) * a.n_tok * s.out_stride;
    for (uint32_t idx = tid; idx < 16u * a.n_tok; idx += blockDim.x) {
        const uint32_t lr = idx / a.n_tok;
        const uint32_t t = idx - lr * a.n_tok;
        const uint32_t row = row_base + lr;
        if (row >= s.w.n_rows) continue;
        float y = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < WARPS; ++w) y = __fadd_rn(y, s_red[(w * 16u + lr) * N_COLS + t]);
        dst[static_cast<size_t>(t) * s.out_stride + row] = y;
    }
}

__global__ void __launch_bounds__(256) ds_splitk_reduce_kernel(
    uint32_t n_rows, uint32_t n_tok, uint32_t out_stride, uint32_t split_k,
    uint64_t scratch, uint64_t bias_ptr, uint64_t out_ptr
) {
    LOOPY_PDL_ENTRY();
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (row >= n_rows || t >= n_tok) return;
    const float* scr = ds_p<const float>(scratch);
    const float* bias = bias_ptr ? ds_p<const float>(bias_ptr) : nullptr;
    float y = 0.0f;
    for (uint32_t sk = 0u; sk < split_k; ++sk) {
        y = __fadd_rn(y, loopy_ld_act(&scr[(static_cast<size_t>(sk) * n_tok + t) * out_stride + row]));
    }
    if (bias != nullptr) y = __fadd_rn(y, ds_ldw(bias + row));
    ds_p<float>(out_ptr)[static_cast<size_t>(t) * out_stride + row] = y;
}

template <uint32_t NT, uint32_t LPR>
__global__ void __launch_bounds__(256) ds_gemv_kernel(DsGemvArgs a, uint32_t kchunk) {
    LOOPY_PDL_ENTRY();
    extern __shared__ float ds_gemv_smem[];
    constexpr uint32_t RPC = DS_THREADS / LPR;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t sub = lane & (LPR - 1u);
    const uint32_t r_in_cta = (tid >> 5) * (32u / LPR) + (lane / LPR);
    uint32_t si = 0u;
    while (si + 1u < a.n_seg && blockIdx.x >= a.seg[si + 1u].cta0) ++si;
    const DsSeg& s = a.seg[si];
    const uint32_t row = (blockIdx.x - s.cta0) * RPC + r_in_cta;
    const bool valid_row = row < s.w.n_rows;
    const float* x = ds_p<const float>(s.x);
    float acc[NT];
    float acc2[NT];
    ds_row_dot_smem<LPR, NT>(
        s.w, row, valid_row, x, a.x_stride, a.n_tok, s.glu ? &s.w2 : nullptr, ds_gemv_smem, kchunk, sub, acc, acc2
    );
    if (!valid_row || sub != 0u) return;
    float b = 0.0f;
    if (s.bias) b = ds_ldw(ds_p<const float>(s.bias) + row);
    float* out = ds_p<float>(s.out);
#pragma unroll
    for (uint32_t t = 0u; t < NT; ++t) {
        if (t < a.n_tok) {
            float y = acc[t];
            if (s.glu) y = __fmul_rn(ds_silu(y), acc2[t]);
            if (s.bias) y = __fadd_rn(y, b);
            out[static_cast<size_t>(t) * s.out_stride + row] = y;
        }
    }
}

// ---------------------------------------------------------------------------
// Block attention (2-pass Split-K online softmax over f16 context KV).
// Split kernel grid: (n_splits * n_kv_heads, len), 256 threads.
// Reduce kernel grid: (n_heads, len), head_dim threads.
// ---------------------------------------------------------------------------

#define DS_ATTN_MAX_SPLITS 64u
#define DS_ATTN_DEFAULT_SPLITS 32u
#define DS_ATTN_MAX_GQA 16u

template <uint32_t GQ = 0u, uint32_t PER = 0u>
__global__ void __launch_bounds__(256) ds_attn_split_kernel(DsAttnArgs a, uint32_t n_splits) {
    LOOPY_PDL_ENTRY();
    extern __shared__ float ds_attn_smem[];
    const uint32_t s_id = blockIdx.x / a.n_kv_heads;
    const uint32_t kvh = blockIdx.x % a.n_kv_heads;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t hd = PER != 0u ? (PER << 5) : a.head_dim;
    const uint32_t per = PER != 0u ? PER : (hd >> 5);
    const uint32_t G = GQ != 0u ? GQ : (a.n_heads / a.n_kv_heads);
    const uint32_t L = a.len;
    const uint32_t q_dim = a.n_heads * hd;
    const uint32_t kv_dim = a.n_kv_heads * hd;
    const DsStep* st = ds_p<const DsStep>(a.st);
    const uint32_t n = loopy_ld_act(&st->n_ctx);

    const uint32_t p_lo = (a.window > 0u && n + 1u > a.window) ? n + 1u - a.window : 0u;
    const uint32_t n_c = n - p_lo;
    const uint32_t n_keys = n_c + L;
    const uint32_t per_s = (n_keys + n_splits - 1u) / n_splits;
    const uint32_t k0 = min(n_keys, s_id * per_s);
    const uint32_t k1 = min(n_keys, k0 + per_s);

    float* scratch = ds_p<float>(a.scratch);
    const uint32_t pstride = hd + 2u;
    if (k0 >= k1) {
        if (tid < G) {
            const uint32_t h = kvh * G + tid;
            const size_t pb = ((static_cast<size_t>(t) * a.n_heads + h) * n_splits + s_id) * pstride;
            scratch[pb + hd] = DS_NEG_INF;
            scratch[pb + hd + 1u] = 0.0f;
        }
        return;
    }

    float* s_q = ds_attn_smem;                 // [G][hd]
    float* s_k = s_q + G * hd;                 // [L][hd]
    float* s_v = s_k + L * hd;                 // [L][hd]

    const float* q_raw = ds_p<const float>(a.q);
    const float* k_raw = ds_p<const float>(a.k);
    const float* v_raw = ds_p<const float>(a.v);
    const float* qn_w = ds_p<const float>(a.q_norm);
    const float* kn_w = ds_p<const float>(a.k_norm);
    for (uint32_t vi = warp; vi < G + L; vi += DS_WARPS) {
        const float* src;
        const float* gw;
        float* dst;
        if (vi < G) {
            src = q_raw + static_cast<size_t>(t) * q_dim + (kvh * G + vi) * hd;
            gw = qn_w;
            dst = s_q + vi * hd;
        } else {
            src = k_raw + static_cast<size_t>(vi - G) * kv_dim + kvh * hd;
            gw = kn_w;
            dst = s_k + (vi - G) * hd;
        }
        float ss = 0.0f;
        for (uint32_t i = lane; i < hd; i += 32u) {
            const float v = loopy_ld_act(src + i);
            ss = fmaf(v, v, ss);
        }
        const float inv = ds_rms_inv(ds_warp_sum(ss), hd, a.eps);
        for (uint32_t i = lane; i < hd; i += 32u) {
            dst[i] = __fmul_rn(__fmul_rn(loopy_ld_act(src + i), inv), ds_ldw(gw + i));
        }
    }
    for (uint32_t e = tid; e < L * hd; e += blockDim.x) {
        const uint32_t j = e / hd;
        const uint32_t i = e % hd;
        s_v[e] = loopy_ld_act(v_raw + static_cast<size_t>(j) * kv_dim + kvh * hd + i);
    }
    __syncthreads();
    const uint32_t half = a.rope_dim / 2u;
    for (uint32_t e = tid; e < (G + L) * half; e += blockDim.x) {
        const uint32_t vi = e / half;
        const uint32_t i = e % half;
        if (vi < G) {
            ds_rope_pair(s_q + vi * hd, i, a.rope_dim, n + t, a.theta);
        } else {
            ds_rope_pair(s_k + (vi - G) * hd, i, a.rope_dim, n + (vi - G), a.theta);
        }
    }
    __syncthreads();

    const __half* ctx_k = ds_p<const __half>(a.ctx_k);
    const __half* ctx_v = ds_p<const __half>(a.ctx_v);
    const bool kv_vec4 = (per == 4u) && (((a.ctx_k | a.ctx_v) & 7u) == 0u) && ((kv_dim & 3u) == 0u);
    const uint32_t c0 = lane * per;

    if constexpr (GQ != 0u && PER != 0u) {
        float m_w[GQ];
        float l_w[GQ];
        float acc[GQ][PER];
        float q_reg[GQ][PER];
#pragma unroll
        for (uint32_t g = 0u; g < GQ; ++g) {
            m_w[g] = DS_NEG_INF;
            l_w[g] = 0.0f;
#pragma unroll
            for (uint32_t m = 0u; m < PER; ++m) {
                acc[g][m] = 0.0f;
                q_reg[g][m] = s_q[g * hd + c0 + m];
            }
        }
        for (uint32_t kk = k0 + warp; kk < k1; kk += DS_WARPS) {
            float key[PER];
            if (kk < n_c) {
                const __half* gkey = ctx_k + static_cast<size_t>(p_lo + kk) * kv_dim + kvh * hd;
                if constexpr (PER == 4u) {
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
#pragma unroll
                    for (uint32_t m = 0u; m < PER; ++m) key[m] = __half2float(loopy_ld_act(gkey + c0 + m));
                }
            } else {
                const float* sk = s_k + (kk - n_c) * hd + c0;
#pragma unroll
                for (uint32_t m = 0u; m < PER; ++m) key[m] = sk[m];
            }

            float wt[GQ];
#pragma unroll
            for (uint32_t g = 0u; g < GQ; ++g) {
                float dot = 0.0f;
#pragma unroll
                for (uint32_t m = 0u; m < PER; ++m) dot = fmaf(q_reg[g][m], key[m], dot);
                const float score = __fmul_rn(ds_warp_sum(dot), a.scale);
                constexpr float M_LOG2E_F = 1.4426950408889634f;
                if (score > m_w[g]) {
                    const float alpha = ds_exp2f(__fmul_rn(__fsub_rn(m_w[g], score), M_LOG2E_F));
                    l_w[g] = __fadd_rn(__fmul_rn(l_w[g], alpha), 1.0f);
#pragma unroll
                    for (uint32_t m = 0u; m < PER; ++m) acc[g][m] = __fmul_rn(acc[g][m], alpha);
                    m_w[g] = score;
                    wt[g] = 1.0f;
                } else {
                    const float w = ds_exp2f(__fmul_rn(__fsub_rn(score, m_w[g]), M_LOG2E_F));
                    l_w[g] = __fadd_rn(l_w[g], w);
                    wt[g] = w;
                }
            }

            float val[PER];
            if (kk < n_c) {
                const __half* gval = ctx_v + static_cast<size_t>(p_lo + kk) * kv_dim + kvh * hd;
                if constexpr (PER == 4u) {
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
        float* s_o = ds_attn_smem;                 // [DS_WARPS][hd]
        float* s_m = s_o + DS_WARPS * hd;          // [DS_WARPS]
        float* s_l = s_m + DS_WARPS;               // [DS_WARPS]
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
            float m_sp = DS_NEG_INF;
#pragma unroll
            for (uint32_t w = 0u; w < DS_WARPS; ++w) m_sp = fmaxf(m_sp, s_m[w]);
            float alpha[DS_WARPS];
            float l_sp = 0.0f;
            constexpr float M_LOG2E_F = 1.4426950408889634f;
#pragma unroll
            for (uint32_t w = 0u; w < DS_WARPS; ++w) {
                const float aw = (s_l[w] > 0.0f) ? ds_exp2f(__fmul_rn(__fsub_rn(s_m[w], m_sp), M_LOG2E_F)) : 0.0f;
                alpha[w] = aw;
                l_sp = __fadd_rn(l_sp, __fmul_rn(s_l[w], aw));
            }
            for (uint32_t c = tid; c < hd; c += blockDim.x) {
                float o = 0.0f;
#pragma unroll
                for (uint32_t w = 0u; w < DS_WARPS; ++w) o = fmaf(alpha[w], s_o[w * hd + c], o);
                scratch[pb + c] = o;
            }
            if (tid == 0u) {
                scratch[pb + hd] = l_sp > 0.0f ? m_sp : DS_NEG_INF;
                scratch[pb + hd + 1u] = l_sp;
            }
            if (g + 1u < GQ) __syncthreads();
        }
        return;
    }

    float m_w[DS_ATTN_MAX_GQA];
    float l_w[DS_ATTN_MAX_GQA];
    float acc[4u * (DS_MAX_HEAD_DIM / 32u)];
    for (uint32_t g = 0u; g < G; ++g) {
        m_w[g] = DS_NEG_INF;
        l_w[g] = 0.0f;
    }
    for (uint32_t e = 0u; e < G * per; ++e) acc[e] = 0.0f;

    float q_reg[4u * (DS_MAX_HEAD_DIM / 32u)];
    for (uint32_t g = 0u; g < G; ++g) {
        for (uint32_t m = 0u; m < per; ++m) {
            q_reg[g * per + m] = s_q[g * hd + c0 + m];
        }
    }

    for (uint32_t kk = k0 + warp; kk < k1; kk += DS_WARPS) {
        float key[4];
        if (kk < n_c) {
            const __half* gkey = ctx_k + static_cast<size_t>(p_lo + kk) * kv_dim + kvh * hd;
            if (kv_vec4) {
                const uint2 u = loopy_ld_act(reinterpret_cast<const uint2*>(gkey) + lane);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
                key[0] = f0.x; key[1] = f0.y; key[2] = f1.x; key[3] = f1.y;
            } else {
                for (uint32_t m = 0u; m < per; ++m) key[m] = __half2float(loopy_ld_act(gkey + c0 + m));
            }
        } else {
            const float* sk = s_k + (kk - n_c) * hd + c0;
            for (uint32_t m = 0u; m < per; ++m) key[m] = sk[m];
        }

        float wt[DS_ATTN_MAX_GQA];
        for (uint32_t g = 0u; g < G; ++g) {
            float dot = 0.0f;
            for (uint32_t m = 0u; m < per; ++m) dot = fmaf(q_reg[g * per + m], key[m], dot);
            const float score = __fmul_rn(ds_warp_sum(dot), a.scale);
            if (score > m_w[g]) {
                const float alpha = expf(__fsub_rn(m_w[g], score));
                l_w[g] = __fadd_rn(__fmul_rn(l_w[g], alpha), 1.0f);
                for (uint32_t m = 0u; m < per; ++m) acc[g * per + m] = __fmul_rn(acc[g * per + m], alpha);
                m_w[g] = score;
                wt[g] = 1.0f;
            } else {
                const float w = expf(__fsub_rn(score, m_w[g]));
                l_w[g] = __fadd_rn(l_w[g], w);
                wt[g] = w;
            }
        }

        float val[4];
        if (kk < n_c) {
            const __half* gval = ctx_v + static_cast<size_t>(p_lo + kk) * kv_dim + kvh * hd;
            if (kv_vec4) {
                const uint2 u = loopy_ld_act(reinterpret_cast<const uint2*>(gval) + lane);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
                val[0] = f0.x; val[1] = f0.y; val[2] = f1.x; val[3] = f1.y;
            } else {
                for (uint32_t m = 0u; m < per; ++m) val[m] = __half2float(loopy_ld_act(gval + c0 + m));
            }
        } else {
            const float* sv = s_v + (kk - n_c) * hd + c0;
            for (uint32_t m = 0u; m < per; ++m) val[m] = sv[m];
        }
        for (uint32_t g = 0u; g < G; ++g) {
            for (uint32_t m = 0u; m < per; ++m) {
                acc[g * per + m] = fmaf(wt[g], val[m], acc[g * per + m]);
            }
        }
    }

    __syncthreads();
    float* s_o = ds_attn_smem;                 // [DS_WARPS][hd]
    float* s_m = s_o + DS_WARPS * hd;          // [DS_WARPS]
    float* s_l = s_m + DS_WARPS;               // [DS_WARPS]
    for (uint32_t g = 0u; g < G; ++g) {
        if (lane == 0u) {
            s_m[warp] = m_w[g];
            s_l[warp] = l_w[g];
        }
        for (uint32_t m = 0u; m < per; ++m) {
            s_o[warp * hd + c0 + m] = acc[g * per + m];
        }
        __syncthreads();
        const uint32_t h = kvh * G + g;
        const size_t pb = ((static_cast<size_t>(t) * a.n_heads + h) * n_splits + s_id) * pstride;
        float m_sp = DS_NEG_INF;
        for (uint32_t w = 0u; w < DS_WARPS; ++w) m_sp = fmaxf(m_sp, s_m[w]);
        float alpha[DS_WARPS];
        float l_sp = 0.0f;
        for (uint32_t w = 0u; w < DS_WARPS; ++w) {
            const float aw = (s_l[w] > 0.0f) ? expf(__fsub_rn(s_m[w], m_sp)) : 0.0f;
            alpha[w] = aw;
            l_sp = __fadd_rn(l_sp, __fmul_rn(s_l[w], aw));
        }
        for (uint32_t c = tid; c < hd; c += blockDim.x) {
            float o = 0.0f;
            for (uint32_t w = 0u; w < DS_WARPS; ++w) o = fmaf(alpha[w], s_o[w * hd + c], o);
            scratch[pb + c] = o;
        }
        if (tid == 0u) {
            scratch[pb + hd] = l_sp > 0.0f ? m_sp : DS_NEG_INF;
            scratch[pb + hd + 1u] = l_sp;
        }
        if (g + 1u < G) __syncthreads();
    }
}

__global__ void __launch_bounds__(256) ds_attn_reduce_kernel(DsAttnArgs a, uint32_t n_splits) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_w[DS_ATTN_MAX_SPLITS];
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t hd = a.head_dim;
    const uint32_t pstride = hd + 2u;
    const float* scratch = ds_p<const float>(a.scratch);
    const size_t hbase = (static_cast<size_t>(t) * a.n_heads + h) * n_splits * pstride;

    if (tid < 32u) {
        float m_loc = DS_NEG_INF;
        float l_loc = 0.0f;
        for (uint32_t s = tid; s < n_splits; s += 32u) {
            const float ms = scratch[hbase + static_cast<size_t>(s) * pstride + hd];
            const float ls = scratch[hbase + static_cast<size_t>(s) * pstride + hd + 1u];
            if (ls > 0.0f) {
                if (ms > m_loc) {
                    l_loc = __fadd_rn(__fmul_rn(l_loc, expf(__fsub_rn(m_loc, ms))), ls);
                    m_loc = ms;
                } else {
                    l_loc = __fadd_rn(l_loc, __fmul_rn(ls, expf(__fsub_rn(ms, m_loc))));
                }
            }
        }
        const float m_all = ds_warp_max(m_loc);
        const float l_contrib = (l_loc > 0.0f) ? __fmul_rn(l_loc, expf(__fsub_rn(m_loc, m_all))) : 0.0f;
        const float l_all = ds_warp_sum(l_contrib);
        const float inv_l = l_all > 0.0f ? __fdiv_rn(1.0f, l_all) : 0.0f;
        if (tid == 0u) s_w[0] = m_all;
        __syncwarp();
        const float mg = s_w[0];
        __syncwarp();
        for (uint32_t s = tid; s < n_splits; s += 32u) {
            const float ms = scratch[hbase + static_cast<size_t>(s) * pstride + hd];
            const float ls = scratch[hbase + static_cast<size_t>(s) * pstride + hd + 1u];
            s_w[s] = (ls > 0.0f) ? __fmul_rn(expf(__fsub_rn(ms, mg)), inv_l) : 0.0f;
        }
    }
    __syncthreads();

    if (tid >= hd) return;
    float acc = 0.0f;
    for (uint32_t s = 0u; s < n_splits; ++s) {
        const float w = s_w[s];
        if (w != 0.0f) acc = fmaf(w, scratch[hbase + static_cast<size_t>(s) * pstride + tid], acc);
    }
    ds_p<float>(a.out)[(static_cast<size_t>(t) * a.n_heads + h) * hd + tid] = acc;
}

// ---------------------------------------------------------------------------
// Context injection
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256) ds_ctx_mix_kernel(DsMixArgs a) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_w[DS_WARPS];
    __shared__ float s_mix[DS_MAX_FEATS];
    const uint32_t o = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (threadIdx.x < a.n_feats) s_mix[threadIdx.x] = ds_ldw(ds_p<const float>(a.mix[o]) + threadIdx.x);
    __syncthreads();
    float* out = ds_p<float>(a.out[o]) + static_cast<size_t>(t) * a.d;
    float part = 0.0f;
    for (uint32_t i = threadIdx.x; i < a.d; i += blockDim.x) {
        float v = 0.0f;
        for (uint32_t f = 0u; f < a.n_feats; ++f) {
            v = fmaf(s_mix[f], loopy_ld_act(ds_p<const float>(a.feats[f]) + static_cast<size_t>(t) * a.d + i), v);
        }
        out[i] = v;
        part = fmaf(v, v, part);
    }
    const float inv = ds_rms_inv(ds_cta_sum(part, s_w), a.d, a.eps);
    const float* gamma = ds_p<const float>(a.gamma[o]);
    for (uint32_t i = threadIdx.x; i < a.d; i += blockDim.x) {
        out[i] = __fmul_rn(__fmul_rn(out[i], inv), ds_ldw(gamma + i));
    }
}

__global__ void __launch_bounds__(128) ds_ctx_store_kernel(DsStoreArgs a) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_h[DS_MAX_HEAD_DIM];
    __shared__ float s_w[4];
    const uint32_t l = blockIdx.x / a.n_kv_heads;
    const uint32_t kvh = blockIdx.x % a.n_kv_heads;
    const uint32_t t = blockIdx.y;
    const uint32_t hd = a.head_dim;
    const uint32_t kv_dim = a.n_kv_heads * hd;
    const DsStep* st = ds_p<const DsStep>(a.st);
    const uint32_t pos = loopy_ld_act(&st->inj_pos0) + t;
    if (pos >= a.cap) return;

    const float* kr = ds_p<const float>(a.k_raw[l]) + static_cast<size_t>(t) * kv_dim + kvh * hd;
    const float* vr = ds_p<const float>(a.v_raw[l]) + static_cast<size_t>(t) * kv_dim + kvh * hd;
    float part = 0.0f;
    for (uint32_t i = threadIdx.x; i < hd; i += blockDim.x) {
        const float v = loopy_ld_act(kr + i);
        part = fmaf(v, v, part);
    }
    const float inv = ds_rms_inv(ds_cta_sum(part, s_w), hd, a.eps);
    const float* gw = ds_p<const float>(a.k_norm[l]);
    for (uint32_t i = threadIdx.x; i < hd; i += blockDim.x) {
        s_h[i] = __fmul_rn(__fmul_rn(loopy_ld_act(kr + i), inv), ds_ldw(gw + i));
    }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < a.rope_dim / 2u; i += blockDim.x) {
        ds_rope_pair(s_h, i, a.rope_dim, pos, a.theta);
    }
    __syncthreads();
    __half* ck = ds_p<__half>(a.ctx_k[l]) + static_cast<size_t>(pos) * kv_dim + kvh * hd;
    __half* cv = ds_p<__half>(a.ctx_v[l]) + static_cast<size_t>(pos) * kv_dim + kvh * hd;
    for (uint32_t i = threadIdx.x; i < hd; i += blockDim.x) {
        ck[i] = __float2half_rn(s_h[i]);
        cv[i] = __float2half_rn(loopy_ld_act(vr + i));
    }
    if (blockIdx.x == 0u) {
        const float* fi = ds_p<const float>(a.f_rnn_in) + static_cast<size_t>(t) * a.d;
        float* fo = ds_p<float>(a.f_rnn) + static_cast<size_t>(pos % DS_F_RNN_ROWS) * a.d;
        for (uint32_t i = threadIdx.x; i < a.d; i += blockDim.x) fo[i] = loopy_ld_act(fi + i);
    }
}

// ---------------------------------------------------------------------------
// Shortlist head
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t ds_short_id(const uint32_t* ids, uint32_t n_base, uint32_t r) {
    return r < n_base ? r : loopy_ld_act(ids + (r - n_base));
}

__device__ __forceinline__ uint32_t ds_live_rows(const DsStep* st, uint32_t cap) {
    return min(cap, loopy_ld_act(&st->n_short));
}

__device__ __forceinline__ void ds_f4mma_quant_chunk(
    const float* x, uint32_t d, uint32_t n_tok, uint32_t k0, uint32_t kc,
    uint32_t* s_b, uint32_t* s_bs, float* s_G
) {
    constexpr uint32_t N_COLS = 8u;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t k64_n = kc >> 6;
    const uint32_t plane_b_u32 = k64_n * N_COLS * 12u;
    const uint32_t plane_bs_u32 = k64_n * N_COLS;

    for (uint32_t t = warp; t < N_COLS; t += n_warps) {
        if (t < n_tok) {
            const float4* xt4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * d + k0);
            float rmax = 0.0f;
            for (uint32_t i = lane; i < (kc >> 2); i += 32u) {
                const float4 v = loopy_ld_act(xt4 + i);
                rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
            rmax = ds_warp_max(rmax);
            if (lane == 0u) s_G[t] = rmax > 0.0f ? __fdiv_rn(rmax, 2688.0f) : 1.0f;
        } else if (lane == 0u) {
            s_G[t] = 0.0f;
        }
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < k64_n * N_COLS; idx += blockDim.x) {
        const uint32_t col = idx % N_COLS;
        if (col >= n_tok) {
            const uint32_t k64 = idx / N_COLS;
            const uint32_t bs_off = k64 * N_COLS + col;
            s_bs[bs_off] = 0u;
            s_bs[plane_bs_u32 + bs_off] = 0u;
            const uint32_t b_off = bs_off * 12u;
#pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                s_b[b_off + w] = 0u;
                s_b[plane_b_u32 + b_off + w] = 0u;
            }
        }
    }

    const uint32_t n_bp = kc >> 5;
    const uint32_t total_bp = n_tok * n_bp;
    const uint32_t l = lane & 15u;
    const uint32_t half_b = lane >> 4;
    for (uint32_t idx = warp; idx < total_bp; idx += n_warps) {
        const uint32_t t = idx / n_bp;
        const uint32_t bp = idx - t * n_bp;
        const uint32_t b = 2u * bp + half_b;
        const uint32_t k64 = b >> 2;
        const uint32_t sub = b & 3u;
        const float G = s_G[t];
        const float g6 = __fmul_rn(G, 6.0f);
        float v = loopy_ld_act(x + static_cast<size_t>(t) * d + k0 + b * 16u + l);
#pragma unroll
        for (uint32_t term = 0u; term < 2u; ++term) {
            float amax = fabsf(v);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const uint32_t sc = ds_ue4m3_up(__fdiv_rn(amax, g6));
            const float S = __fmul_rn(ds_ue4m3(sc), G);
            const float inv_S = S > 0.0f ? __fdiv_rn(1.0f, S) : 0.0f;
            const float vs = __fmul_rn(v, inv_S);
            const float vs_hi = __shfl_xor_sync(0xffffffffu, vs, 1);
            uint32_t b8 = 0u;
            if ((l & 1u) == 0u) b8 = S > 0.0f ? ds_e2m1x2_code(vs, vs_hi) : 0u;
            b8 = __shfl_sync(0xffffffffu, b8, lane & ~1u);
            const uint32_t c = (b8 >> (4u * (l & 1u))) & 0xFu;
            if ((l & 1u) == 0u) {
                uint8_t* dst = reinterpret_cast<uint8_t*>(s_b + term * plane_b_u32 + (k64 * N_COLS + t) * 12u);
                dst[sub * 8u + (l >> 1)] = static_cast<uint8_t>(b8);
            }
            if (l == 0u) {
                uint8_t* sp = reinterpret_cast<uint8_t*>(s_bs + term * plane_bs_u32 + k64 * N_COLS + t);
                sp[sub] = static_cast<uint8_t>(sc);
            }
            if (term == 0u) v = __fsub_rn(v, __fmul_rn(ds_e2m1_val(c), S));
        }
    }
}

__global__ void __launch_bounds__(256) ds_base_mma_kernel(DsBaseArgs a, uint32_t kchunk, uint32_t fp4_swap) {
    LOOPY_PDL_ENTRY();
    constexpr uint32_t N_COLS = 8u;
    constexpr uint32_t WARPS = 8u;
    constexpr uint32_t RPC = WARPS * 16u;
    extern __shared__ __align__(16) uint32_t ds_base_mma_smem[];

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t g = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t live = ds_live_rows(ds_p<const DsStep>(a.st), a.n_short);
    const uint32_t total_tiles = (live + RPC - 1u) / RPC;
    const uint32_t n_tok = a.n_tok;
    const uint32_t d = a.d;
    const float* x = ds_p<const float>(a.x) + d;
    float* base = ds_p<float>(a.base);
    const uint32_t* ids = ds_p<const uint32_t>(a.ids);
    const uint8_t* w_qs = ds_p<const uint8_t>(a.out_w.qs);
    const uint8_t* w_sc = ds_p<const uint8_t>(a.out_w.scales);

    const uint32_t k64_cap = kchunk >> 6;
    uint32_t* sm_b = ds_base_mma_smem;                                            // [2][k64_cap][8][12]
    uint32_t* sm_bs = sm_b + 2u * k64_cap * N_COLS * 12u;                         // [2][k64_cap][8]
    float* s_G = reinterpret_cast<float*>(sm_bs + 2u * k64_cap * N_COLS);         // [8]
    uint32_t* s_ids = reinterpret_cast<uint32_t*>(s_G + N_COLS);                  // [8][16]

    auto run_kchunk_direct = [&](uint32_t k0, uint32_t k64_n, uint32_t plane_b_u32, uint32_t plane_bs_u32,
                                 uint32_t id0, uint32_t id1, uint32_t sf_id, float acc[4]) {
        const bool ok0 = id0 != 0xFFFFFFFFu;
        const bool ok1 = id1 != 0xFFFFFFFFu;
        const bool sf_ok = sf_id != 0xFFFFFFFFu;
        const size_t w_stride = d >> 1;
        const size_t sc_stride = d >> 4;
        for (uint32_t k64 = 0u; k64 < k64_n; ++k64) {
            const uint32_t col0 = k0 + (k64 << 6);
            const uint32_t* qp0 = ok0 ? reinterpret_cast<const uint32_t*>(w_qs + static_cast<size_t>(id0) * w_stride + (col0 >> 1)) : nullptr;
            const uint32_t* qp1 = ok1 ? reinterpret_cast<const uint32_t*>(w_qs + static_cast<size_t>(id1) * w_stride + (col0 >> 1)) : nullptr;
            uint32_t af[4];
            af[0] = ok0 ? ds_ldw(qp0 + tig) : 0u;
            af[1] = ok1 ? ds_ldw(qp1 + tig) : 0u;
            af[2] = ok0 ? ds_ldw(qp0 + 4u + tig) : 0u;
            af[3] = ok1 ? ds_ldw(qp1 + 4u + tig) : 0u;
            const uint32_t sfa = sf_ok
                ? ds_ldw(reinterpret_cast<const uint32_t*>(w_sc + static_cast<size_t>(sf_id) * sc_stride + (col0 >> 4)))
                : 0u;
#pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint32_t* bp = sm_b + p * plane_b_u32 + k64 * N_COLS * 12u;
                const uint32_t* bsp = sm_bs + p * plane_bs_u32 + k64 * N_COLS;
                uint32_t b0, b1;
                ds_ldsm2(b0, b1, bp + (lane & 7u) * 12u + ((lane >> 3) & 1u) * 4u);
                ds_omma(acc, af, b0, b1, sfa, bsp[g]);
            }
        }
    };

    if (kchunk >= d) {
        const uint32_t k64_n = d >> 6;
        const uint32_t plane_b_u32 = k64_n * N_COLS * 12u;
        const uint32_t plane_bs_u32 = k64_n * N_COLS;
        ds_f4mma_quant_chunk(x, d, n_tok, 0u, d, sm_b, sm_bs, s_G);
        __syncthreads();
        const float g0 = s_G[2u * tig];
        const float g1 = s_G[2u * tig + 1u];

        for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
            if (lane < 16u) {
                const uint32_t rr = tile * RPC + warp * 16u + lane;
                s_ids[warp * 16u + lane] = (rr < live) ? ds_short_id(ids, a.n_base, rr) : 0xFFFFFFFFu;
            }
            __syncwarp();
            const uint32_t id0 = s_ids[warp * 16u + g];
            const uint32_t id1 = s_ids[warp * 16u + g + 8u];
            const uint32_t sf_id = ((lane ^ fp4_swap) & 1u) != 0u ? id1 : id0;
            float acc[4] = {};
            run_kchunk_direct(0u, k64_n, plane_b_u32, plane_bs_u32, id0, id1, sf_id, acc);
            const uint32_t r0_w = tile * RPC + warp * 16u + g;
            const uint32_t r1_w = r0_w + 8u;
            const uint32_t t0 = 2u * tig;
            const uint32_t t1 = t0 + 1u;
            if (r0_w < live) {
                if (t0 < n_tok) base[static_cast<size_t>(t0) * a.n_short + r0_w] = __fmul_rn(acc[0], g0);
                if (t1 < n_tok) base[static_cast<size_t>(t1) * a.n_short + r0_w] = __fmul_rn(acc[1], g1);
            }
            if (r1_w < live) {
                if (t0 < n_tok) base[static_cast<size_t>(t0) * a.n_short + r1_w] = __fmul_rn(acc[2], g0);
                if (t1 < n_tok) base[static_cast<size_t>(t1) * a.n_short + r1_w] = __fmul_rn(acc[3], g1);
            }
        }
        return;
    }

    for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        if (lane < 16u) {
            const uint32_t rr = tile * RPC + warp * 16u + lane;
            s_ids[warp * 16u + lane] = (rr < live) ? ds_short_id(ids, a.n_base, rr) : 0xFFFFFFFFu;
        }
        __syncwarp();
        const uint32_t id0 = s_ids[warp * 16u + g];
        const uint32_t id1 = s_ids[warp * 16u + g + 8u];
        const uint32_t sf_id = ((lane ^ fp4_swap) & 1u) != 0u ? id1 : id0;
        float tot[4] = {};
        for (uint32_t k0 = 0u; k0 < d; k0 += kchunk) {
            const uint32_t kc = min(kchunk, d - k0);
            const uint32_t k64_n = kc >> 6;
            const uint32_t plane_b_u32 = k64_n * N_COLS * 12u;
            const uint32_t plane_bs_u32 = k64_n * N_COLS;
            ds_f4mma_quant_chunk(x, d, n_tok, k0, kc, sm_b, sm_bs, s_G);
            __syncthreads();
            float acc[4] = {};
            run_kchunk_direct(k0, k64_n, plane_b_u32, plane_bs_u32, id0, id1, sf_id, acc);
            const float g0 = s_G[2u * tig];
            const float g1 = s_G[2u * tig + 1u];
            tot[0] = fmaf(acc[0], g0, tot[0]);
            tot[1] = fmaf(acc[1], g1, tot[1]);
            tot[2] = fmaf(acc[2], g0, tot[2]);
            tot[3] = fmaf(acc[3], g1, tot[3]);
            __syncthreads();
        }
        const uint32_t r0_w = tile * RPC + warp * 16u + g;
        const uint32_t r1_w = r0_w + 8u;
        const uint32_t t0 = 2u * tig;
        const uint32_t t1 = t0 + 1u;
        if (r0_w < live) {
            if (t0 < n_tok) base[static_cast<size_t>(t0) * a.n_short + r0_w] = tot[0];
            if (t1 < n_tok) base[static_cast<size_t>(t1) * a.n_short + r0_w] = tot[1];
        }
        if (r1_w < live) {
            if (t0 < n_tok) base[static_cast<size_t>(t0) * a.n_short + r1_w] = tot[2];
            if (t1 < n_tok) base[static_cast<size_t>(t1) * a.n_short + r1_w] = tot[3];
        }
    }
}

template <uint32_t NT, uint32_t LPR>
__global__ void __launch_bounds__(256) ds_base_kernel(DsBaseArgs a, uint32_t kchunk) {
    LOOPY_PDL_ENTRY();
    extern __shared__ float ds_base_smem[];
    constexpr uint32_t RPC = DS_THREADS / LPR;
    const uint32_t tid = threadIdx.x;
    const uint32_t sub = (tid & 31u) & (LPR - 1u);
    const uint32_t r_in_cta = (tid >> 5) * (32u / LPR) + ((tid & 31u) / LPR);
    const uint32_t live = ds_live_rows(ds_p<const DsStep>(a.st), a.n_short);
    const uint32_t total_tiles = (live + RPC - 1u) / RPC;
    const uint32_t n_tok = a.n_tok;
    const float* x = ds_p<const float>(a.x) + a.d;
    float* base = ds_p<float>(a.base);

    if (kchunk >= a.d) {
        const uint32_t d4 = a.d >> 2;
        for (uint32_t t = 0u; t < NT; ++t) {
            if (t < n_tok) {
                const float4* src4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * a.d);
                float4* dst4 = reinterpret_cast<float4*>(ds_base_smem + static_cast<size_t>(t) * a.d);
                for (uint32_t i = tid; i < d4; i += DS_THREADS) {
                    dst4[i] = loopy_ld_act(src4 + i);
                }
            }
        }
        __syncthreads();
        for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
            const uint32_t r = tile * RPC + r_in_cta;
            const bool valid_row = r < live;
            const uint32_t id = valid_row ? ds_short_id(ds_p<const uint32_t>(a.ids), a.n_base, r) : 0u;
            float acc[NT];
#pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) acc[t] = 0.0f;
            if (valid_row) {
                ds_accum_slice<LPR, NT>(a.out_w, id, 0u, a.d, ds_base_smem, a.d, n_tok, sub, acc);
            }
#pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) {
                acc[t] = ds_subwarp_sum<LPR>(acc[t]);
            }
            if (valid_row && sub == 0u) {
#pragma unroll
                for (uint32_t t = 0u; t < NT; ++t) {
                    if (t < n_tok) base[static_cast<size_t>(t) * a.n_short + r] = acc[t];
                }
            }
        }
        return;
    }

    for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const uint32_t r = tile * RPC + r_in_cta;
        const bool valid_row = r < live;
        const uint32_t id = valid_row ? ds_short_id(ds_p<const uint32_t>(a.ids), a.n_base, r) : 0u;
        float acc[NT];
        ds_row_dot_smem<LPR, NT>(
            a.out_w, id, valid_row, x, a.d, n_tok, nullptr, ds_base_smem, kchunk, sub, acc, nullptr
        );
        if (valid_row && sub == 0u) {
#pragma unroll
            for (uint32_t t = 0u; t < NT; ++t) {
                if (t < n_tok) base[static_cast<size_t>(t) * a.n_short + r] = acc[t];
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) ds_joint_kernel(DsJointArgs a) {
    LOOPY_PDL_ENTRY();
    extern __shared__ float ds_joint_smem[];
    const uint32_t R = a.rank;
    const uint32_t d = a.d;
    const DsStep* st = ds_p<const DsStep>(a.st);
    const uint32_t prev = loopy_ld_act(&st->prev);
    const uint32_t n = loopy_ld_act(&st->n_ctx);
    const float* state = ds_p<const float>(a.state);
    const float* h = ds_p<const float>(a.h) + static_cast<size_t>(a.slot) * d;
    const float* fr = ds_p<const float>(a.f_rnn) + static_cast<size_t>((n + DS_F_RNN_ROWS - 1u) % DS_F_RNN_ROWS) * d;
    float* x = ds_joint_smem;
    for (uint32_t i = threadIdx.x; i < R; i += blockDim.x) {
        x[i] = loopy_ld_act(state + i);
        x[R + i] = ds_elem(a.w1, prev, i);
    }
    for (uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
        x[2u * R + i] = loopy_ld_act(h + i);
        x[2u * R + d + i] = loopy_ld_act(fr + i);
    }
    __syncthreads();
    const uint32_t row = blockIdx.x * DS_WARPS + (threadIdx.x >> 5);
    if (row >= a.w.n_rows) return;
    const uint32_t lane = threadIdx.x & 31u;
    float acc = 0.0f;
    ds_accum_slice<32u, 1u>(a.w, row, 0u, a.w.n_cols, x, 0u, 1u, lane, &acc);
    acc = ds_warp_sum(acc);
    if (lane == 0u) {
        ds_p<float>(a.out)[row] = __fadd_rn(acc, ds_ldw(ds_p<const float>(a.bias) + row));
    }
}

// Online (max, token, sum) merge. Ties keep the lower token id.
__device__ __forceinline__ void ds_lse_merge(float& m, uint32_t& id, float& s, float m2, uint32_t id2, float s2) {
    if (s2 == 0.0f) return;
    if (s == 0.0f) {
        m = m2;
        id = id2;
        s = s2;
        return;
    }
    constexpr float M_LOG2E_F = 1.4426950408889634f;
    if (m2 > m) {
        s = fmaf(s, ds_exp2f(__fmul_rn(__fsub_rn(m, m2), M_LOG2E_F)), s2);
        m = m2;
        id = id2;
    } else {
        s = fmaf(s2, ds_exp2f(__fmul_rn(__fsub_rn(m2, m), M_LOG2E_F)), s);
        if (m2 == m && id2 < id) id = id2;
    }
}

template <uint32_t LPR>
__global__ void __launch_bounds__(256) ds_markov_kernel(DsMarkovArgs a) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_m[DS_MAX_RANK];
    __shared__ float s_pm[DS_WARPS];
    __shared__ float s_ps[DS_WARPS];
    __shared__ uint32_t s_pi[DS_WARPS];
    const uint32_t R = a.rank;
    const float* j = ds_p<const float>(a.j);
    for (uint32_t i = threadIdx.x; i < R; i += blockDim.x) s_m[i] = tanhf(loopy_ld_act(j + 2u * R + i));
    if (blockIdx.x == 0u) {
        // Nothing in this launch reads the state, and the next joint launch runs after it.
        float* state = ds_p<float>(a.state);
        for (uint32_t i = threadIdx.x; i < R; i += blockDim.x) {
            const float g = ds_sigmoid(loopy_ld_act(j + i));
            const float c = tanhf(loopy_ld_act(j + R + i));
            // cand + gate * (state - cand), rounded like the CPU reference.
            state[i] = __fadd_rn(c, __fmul_rn(g, __fsub_rn(loopy_ld_act(state + i), c)));
        }
    }
    __syncthreads();

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t sub = lane & (LPR - 1u);
    constexpr uint32_t RPG = 32u / LPR;
    const uint32_t wslot = lane / LPR;
    constexpr uint32_t R_CTA = DS_WARPS * RPG;
    const uint32_t live = ds_live_rows(ds_p<const DsStep>(a.st), a.n_short);
    const uint32_t total_tiles = (live + DS_MARKOV_RPC - 1u) / DS_MARKOV_RPC;
    const uint32_t* ids = ds_p<const uint32_t>(a.ids);
    const float* base = ds_p<const float>(a.base) + static_cast<size_t>(a.slot - 1u) * a.n_short;
    const float* b2 = a.b2 ? ds_p<const float>(a.b2) : nullptr;
    float* cols = a.cols ? ds_p<float>(a.cols) + static_cast<size_t>(a.slot - 1u) * a.n_short : nullptr;
    const float inv_cap = a.softcap > 0.0f ? __fdiv_rn(1.0f, a.softcap) : 0.0f;

    float m = DS_NEG_INF;
    float s = 0.0f;
    uint32_t best = 0xFFFFFFFFu;
    for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const uint32_t row0 = tile * DS_MARKOV_RPC;
        const uint32_t row1 = min(row0 + DS_MARKOV_RPC, live);
        for (uint32_t r0_step = row0 + warp * RPG; r0_step < row1; r0_step += R_CTA) {
            const uint32_t r = r0_step + wslot;
            const bool row_ok = r < row1;
            const uint32_t id = row_ok ? ds_short_id(ids, a.n_base, r) : 0u;
            float acc = 0.0f;
            if (row_ok) {
                ds_accum_slice<LPR, 1u>(a.w2, id, 0u, R, s_m, 0u, 1u, sub, &acc);
            }
#pragma unroll
            for (uint32_t o = LPR >> 1; o > 0u; o >>= 1) {
                acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, o));
            }
            if (row_ok && sub == 0u) {
                if (b2) acc = __fadd_rn(acc, ds_ldw(b2 + id));
                float col = __fadd_rn(loopy_ld_act(base + r), acc);
                if (a.softcap > 0.0f) col = __fmul_rn(tanhf(__fmul_rn(col, inv_cap)), a.softcap);
                if (cols) cols[r] = col;
                ds_lse_merge(m, best, s, col, id, 1.0f);
            }
        }
    }
    for (uint32_t o = LPR; o < 32u; o <<= 1) {
        const float m2 = __shfl_xor_sync(0xffffffffu, m, o);
        const uint32_t i2 = __shfl_xor_sync(0xffffffffu, best, o);
        const float s2 = __shfl_xor_sync(0xffffffffu, s, o);
        ds_lse_merge(m, best, s, m2, i2, s2);
    }
    if (lane == 0u) {
        s_pm[warp] = m;
        s_pi[warp] = best;
        s_ps[warp] = s;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float bm = s_pm[0];
        uint32_t bi = s_pi[0];
        float bs = s_ps[0];
        for (uint32_t w = 1u; w < DS_WARPS; ++w) ds_lse_merge(bm, bi, bs, s_pm[w], s_pi[w], s_ps[w]);
        ds_p<float>(a.part_val)[blockIdx.x] = bm;
        ds_p<uint32_t>(a.part_idx)[blockIdx.x] = bi;
        ds_p<float>(a.part_sum)[blockIdx.x] = bs;
    }
}

__global__ void __launch_bounds__(256) ds_mat_to_nvfp4_kernel(
    DsMat src, uint8_t* dst_qs, uint8_t* dst_scales, uint64_t n_blocks
) {
    const uint64_t blk = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blk >= n_blocks) return;
    const uint64_t bpr = src.n_cols / 64u;
    const size_t row = static_cast<size_t>(blk / bpr);
    const uint32_t c0 = static_cast<uint32_t>(blk % bpr) * 64u;
    uint32_t out_w[8];
    uint8_t sc[4];
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t col0 = c0 + s * 16u;
        float w[16];
        float amax = 0.0f;
        for (uint32_t i = 0u; i < 16u; ++i) {
            const float v = ds_elem(src, row, col0 + i);
            w[i] = v;
            amax = fmaxf(amax, fabsf(v));
        }
        const uint32_t code = ds_ue4m3_up(__fdiv_rn(amax, 6.0f));
        const float inv = code != 0u ? __fdiv_rn(1.0f, ds_ue4m3(code)) : 0.0f;
        sc[s] = static_cast<uint8_t>(code);
        uint32_t qw0 = 0u;
        uint32_t qw1 = 0u;
        for (uint32_t k = 0u; k < 4u; ++k) {
            qw0 |= ds_e2m1x2_code(w[2u * k] * inv, w[2u * k + 1u] * inv) << (8u * k);
            qw1 |= ds_e2m1x2_code(w[8u + 2u * k] * inv, w[8u + 2u * k + 1u] * inv) << (8u * k);
        }
        out_w[2u * s] = qw0;
        out_w[2u * s + 1u] = qw1;
    }
    memcpy(dst_qs + blk * 32u, out_w, 32u);
    memcpy(dst_scales + blk * 4u, sc, 4u);
}

__global__ void __launch_bounds__(256) ds_mat_to_q8_0_kernel(
    DsMat src, uint8_t* dst_qs, uint16_t* dst_scales, uint64_t n_blocks
) {
    const uint64_t blk = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (blk >= n_blocks) return;
    const uint64_t bpr = src.n_cols / 32u;
    const size_t row = static_cast<size_t>(blk / bpr);
    const uint32_t c0 = static_cast<uint32_t>(blk % bpr) * 32u;
    float w[32];
    float amax = 0.0f;
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float v = ds_elem(src, row, c0 + i);
        w[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    const __half dh = __float2half_rn(__fdiv_rn(amax, 127.0f));
    const float ds = __half2float(dh);
    const float inv = ds > 0.0f ? __fdiv_rn(1.0f, ds) : 0.0f;
    int8_t out_q[32];
    for (uint32_t i = 0u; i < 32u; ++i) {
        const int qi = __float2int_rn(__fmul_rn(w[i], inv));
        out_q[i] = static_cast<int8_t>(qi > 127 ? 127 : (qi < -127 ? -127 : qi));
    }
    memcpy(dst_qs + blk * 32u, out_q, 32u);
    dst_scales[blk] = __half_as_ushort(dh);
}

__global__ void __launch_bounds__(256) ds_argmax_kernel(DsArgmaxArgs a) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_pm[DS_WARPS];
    __shared__ uint32_t s_pi[DS_WARPS];
    __shared__ float s_ps[DS_WARPS];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const float* pv = ds_p<const float>(a.part_val);
    const uint32_t* pi = ds_p<const uint32_t>(a.part_idx);
    const float* ps = ds_p<const float>(a.part_sum);
    float m = DS_NEG_INF;
    float s = 0.0f;
    uint32_t id = 0xFFFFFFFFu;
    for (uint32_t c = tid; c < a.n_part; c += blockDim.x) {
        ds_lse_merge(m, id, s, loopy_ld_act(pv + c), loopy_ld_act(pi + c), loopy_ld_act(ps + c));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float m2 = __shfl_xor_sync(0xffffffffu, m, o);
        const uint32_t i2 = __shfl_xor_sync(0xffffffffu, id, o);
        const float s2 = __shfl_xor_sync(0xffffffffu, s, o);
        ds_lse_merge(m, id, s, m2, i2, s2);
    }
    if (lane == 0u) {
        s_pm[warp] = m;
        s_pi[warp] = id;
        s_ps[warp] = s;
    }
    __syncthreads();
    if (tid == 0u) {
        float bm = s_pm[0];
        uint32_t bi = s_pi[0];
        float bs = s_ps[0];
        for (uint32_t w = 1u; w < DS_WARPS; ++w) ds_lse_merge(bm, bi, bs, s_pm[w], s_pi[w], s_ps[w]);
        DsStep* st = ds_p<DsStep>(a.st);
        st->tok[a.slot - 1u] = bi;
        st->conf[a.slot - 1u] = bs > 0.0f ? __fdiv_rn(1.0f, bs) : 0.0f;
        st->prev = bi;
    }
}

// ---------------------------------------------------------------------------
// Launchers
// ---------------------------------------------------------------------------

static inline bool ds_pdl_enabled() {
    static int enabled = -1;
    if (enabled < 0) {
        const char* v = getenv("LOOPY_DSPARK_PDL");
        enabled = (v == nullptr || v[0] == '\0' || v[0] != '0') ? 1 : 0;
    }
    return enabled != 0;
}

static inline uint32_t ds_sm_count() {
    static int sms = 0;
    if (sms <= 0) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            sms <= 0) {
            sms = 170;
        }
    }
    return static_cast<uint32_t>(sms);
}

static inline uint32_t ds_pick_lpr(uint64_t total_rows) {
    if (total_rows >= 20480u) return 4u;
    if (total_rows >= 10240u) return 8u;
    if (total_rows >= 5120u) return 16u;
    return 32u;
}

static inline uint32_t ds_pick_kchunk(uint32_t nt, uint32_t max_k) {
    const uint32_t limit = 12288u / nt;
    if (max_k <= limit) return max_k;
    const uint32_t aligned = limit & ~63u;
    return aligned >= 64u ? aligned : 64u;
}

template <typename... KArgs, typename... Args>
static int32_t ds_launch(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, uint64_t stream, Args&&... args) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    return static_cast<int32_t>(loopy_launch_pdl_if(ds_pdl_enabled(), kernel, grid, block, smem, s, std::forward<Args>(args)...));
}

static bool ds_mat_ok(const DsMat& m) {
    if (m.qs == 0u || m.n_rows == 0u || m.n_cols == 0u || m.n_cols % 8u != 0u) return false;
    if (m.fmt == DS_FMT_Q8_0) return m.scales != 0u && m.n_cols % 32u == 0u;
    if (m.fmt == DS_FMT_NVFP4) return m.scales != 0u && m.n_cols % 64u == 0u;
    return m.fmt == DS_FMT_F32 || m.fmt == DS_FMT_BF16;
}

extern "C" int32_t loopy_cuda_ds_embed(uint64_t stream, const DsEmbedArgs* args) {
    const DsEmbedArgs a = *args;
    if (a.len == 0u || a.len > DS_MAX_TOK || a.embd.n_cols != a.d || !ds_mat_ok(a.embd)) return DS_BAD;
    return ds_launch(ds_embed_kernel, dim3(a.len), dim3(256), 0, stream, a);
}

extern "C" int32_t loopy_cuda_ds_norm(uint64_t stream, const DsNormArgs* args) {
    const DsNormArgs a = *args;
    if (a.n_tok == 0u || a.n_tok > DS_MAX_TOK || a.d == 0u) return DS_BAD;
    return ds_launch(ds_norm_kernel, dim3(a.n_tok), dim3(256), 0, stream, a);
}

template <uint32_t NT, uint32_t LPR>
static int32_t ds_gemv_lpr(uint64_t stream, const DsGemvArgs& a, uint32_t grid, uint32_t kchunk, size_t smem) {
    return ds_launch(ds_gemv_kernel<NT, LPR>, dim3(grid), dim3(DS_THREADS), smem, stream, a, kchunk);
}

template <uint32_t NT>
static int32_t ds_gemv_nt(uint64_t stream, const DsGemvArgs& a, uint32_t lpr, uint32_t grid, uint32_t kchunk) {
    const size_t smem = static_cast<size_t>(NT) * kchunk * sizeof(float);
    switch (lpr) {
        case 4u: return ds_gemv_lpr<NT, 4u>(stream, a, grid, kchunk, smem);
        case 8u: return ds_gemv_lpr<NT, 8u>(stream, a, grid, kchunk, smem);
        case 16u: return ds_gemv_lpr<NT, 16u>(stream, a, grid, kchunk, smem);
        default: return ds_gemv_lpr<NT, 32u>(stream, a, grid, kchunk, smem);
    }
}

static inline bool ds_mma_enabled() {
    static int enabled = -1;
    if (enabled < 0) {
        const char* v = getenv("LOOPY_DSPARK_MMA");
        if (v != nullptr && v[0] == '0') {
            enabled = 0;
        } else {
            int dev = 0;
            int major = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
            enabled = major >= 12 ? 1 : 0;
        }
    }
    return enabled != 0;
}

static inline bool ds_base_mma_enabled(uint32_t n_tok) {
    static int mode = -1;
    if (mode < 0) {
        const char* v = getenv("LOOPY_DSPARK_BASE_MMA");
        if (v != nullptr && v[0] == '0') mode = 0;
        else if (v != nullptr && v[0] == '1') mode = 1;
        else mode = 2;
    }
    return ds_mma_enabled() && (mode == 1 || (mode == 2 && n_tok >= 4u));
}

static inline uint32_t ds_markov_waves() {
    static int waves = -1;
    if (waves < 0) {
        const char* v = getenv("LOOPY_DSPARK_MARKOV_WAVES");
        waves = (v != nullptr && v[0] != '\0') ? atoi(v) : 6;
        if (waves < 0) waves = 0;
    }
    return static_cast<uint32_t>(waves);
}

static inline size_t ds_f16mma_smem_bytes(uint32_t warps, uint32_t n_cols, uint32_t kchunk, bool glu) {
    const size_t b_bytes = static_cast<size_t>(kchunk >> 4) * n_cols * 24u * sizeof(__half);
    const size_t red_bytes = static_cast<size_t>(warps) * 16u * n_cols * (glu ? 2u : 1u) * sizeof(float);
    return b_bytes > red_bytes ? b_bytes : red_bytes;
}

static inline uint32_t ds_fp4_swap() {
    static int swap = -1;
    if (swap < 0) {
        const char* v = getenv("LOOPY_DSPARK_FP4_SF_SWAP");
        swap = (v != nullptr && v[0] == '1') ? 1 : 0;
    }
    return static_cast<uint32_t>(swap);
}

#define DS_F4_PREQ_MAX_K 12288u
#define DS_F4_PREQ_MAX_K64 (DS_F4_PREQ_MAX_K >> 6)
#define DS_F4_PREQ_SCRATCH_BYTES (static_cast<size_t>(2u * DS_F4_PREQ_MAX_K64) * (32u * sizeof(uint2) + 8u * sizeof(uint32_t)) + 256u)

struct DsF4Scratch {
    void* ptr = nullptr;
    size_t bytes = 0;
};
static std::mutex g_ds_f4_mu;
static DsF4Scratch g_ds_f4_scratch[8];

static void* ds_get_f4_scratch(cudaStream_t st, size_t need_bytes) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 8) return nullptr;
    DsF4Scratch& s = g_ds_f4_scratch[dev];
    if (s.ptr != nullptr && s.bytes >= need_bytes) return s.ptr;
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_ds_f4_mu);
    if (s.ptr != nullptr && s.bytes >= need_bytes) return s.ptr;
    if (s.ptr != nullptr) {
        cudaFree(s.ptr);
        s.ptr = nullptr;
        s.bytes = 0;
    }
    const size_t alloc_bytes = ((need_bytes > DS_F4_PREQ_SCRATCH_BYTES ? need_bytes : DS_F4_PREQ_SCRATCH_BYTES) + 255u) & ~static_cast<size_t>(255u);
    if (cudaMalloc(&s.ptr, alloc_bytes) != cudaSuccess) {
        s.ptr = nullptr;
        s.bytes = 0;
        return nullptr;
    }
    s.bytes = alloc_bytes;
    return s.ptr;
}

static inline bool ds_f4mma_preq_enabled() {
    static int enabled = -1;
    if (enabled < 0) {
        const char* v = getenv("LOOPY_DS_GEMV_F4MMA_PREQ");
        enabled = (v != nullptr && v[0] == '0') ? 0 : 1;
    }
    return ds_mma_enabled() && enabled != 0;
}

static inline bool ds_quant_fast_enabled() {
    static int enabled = -1;
    if (enabled < 0) {
        const char* v = getenv("LOOPY_DS_QUANT_FAST");
        enabled = (v != nullptr && v[0] == '0') ? 0 : 1;
    }
    return enabled != 0;
}

static inline bool ds_norm_quant_enabled() {
    static int enabled = -1;
    if (enabled < 0) {
        const char* v = getenv("LOOPY_DS_NORM_QUANT");
        enabled = (v != nullptr && v[0] == '0') ? 0 : 1;
    }
    return ds_f4mma_preq_enabled() && enabled != 0;
}

static inline bool ds_base_preq_enabled() {
    static int enabled = -1;
    if (enabled < 0) {
        const char* v = getenv("LOOPY_DS_BASE_PREQ");
        enabled = (v != nullptr && v[0] == '0') ? 0 : 1;
    }
    return ds_norm_quant_enabled() && enabled != 0;
}

static bool ds_preq_ptrs(
    cudaStream_t st, uint32_t n_cols, uint2*& out_b, uint32_t*& out_bs, float*& out_g
) {
    if ((n_cols & 63u) != 0u || n_cols > DS_F4_PREQ_MAX_K) return false;
    const uint32_t n_k64 = n_cols >> 6;
    const size_t b_bytes = static_cast<size_t>(2u * n_k64) * 32u * sizeof(uint2);
    const size_t bs_bytes = static_cast<size_t>(2u * n_k64) * 8u * sizeof(uint32_t);
    const size_t need = b_bytes + bs_bytes + 8u * sizeof(float);
    uint8_t* base = reinterpret_cast<uint8_t*>(ds_get_f4_scratch(st, need));
    if (base == nullptr) return false;
    out_b = reinterpret_cast<uint2*>(base);
    out_bs = reinterpret_cast<uint32_t*>(base + b_bytes);
    out_g = reinterpret_cast<float*>(base + b_bytes + bs_bytes);
    return true;
}

template <uint32_t BLOCK_WARPS>
static __device__ __forceinline__ void ds_quant_f4_zero_slot(
    uint32_t qt, uint32_t n_k64,
    float* __restrict__ preq_g, uint2* __restrict__ preq_b, uint32_t* __restrict__ preq_bs
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (tid == 0u) preq_g[qt] = 0.0f;
    for (uint32_t k64 = warp; k64 < n_k64; k64 += BLOCK_WARPS) {
        if (lane == 0u) {
            preq_bs[k64 * 8u + qt] = 0u;
            preq_bs[(static_cast<size_t>(n_k64) + k64) * 8u + qt] = 0u;
        }
        if (lane < 8u) {
            const uint32_t term = lane >> 2;
            const uint32_t tig = lane & 3u;
            preq_b[(static_cast<size_t>(term) * n_k64 + k64) * 32u + qt * 4u + tig] = make_uint2(0u, 0u);
        }
    }
}

template <uint32_t BLOCK_WARPS, bool ACT_LD, bool FAST_DIV>
static __device__ __forceinline__ void ds_quant_f4_write_slot(
    uint32_t qt, uint32_t n_k64, const float* __restrict__ src,
    float G, float inv_G, float inv_g6,
    uint32_t (&s_pk)[BLOCK_WARPS][2][8],
    float* __restrict__ preq_g, uint2* __restrict__ preq_b, uint32_t* __restrict__ preq_bs
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t half_b = lane >> 4;
    const uint32_t l = lane & 15u;
    if (tid == 0u) preq_g[qt] = G;
    const float g6 = __fmul_rn(G, 6.0f);
    for (uint32_t k64 = warp; k64 < n_k64; k64 += BLOCK_WARPS) {
        uint32_t bs_word[2] = {0u, 0u};
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t sub = 2u * pass + half_b;
            const uint32_t idx = (k64 << 6) + sub * 16u + l;
            float v = ACT_LD ? loopy_ld_act(src + idx) : src[idx];
#pragma unroll
            for (uint32_t term = 0u; term < 2u; ++term) {
                float amax = fabsf(v);
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                const uint32_t sc = FAST_DIV
                    ? ds_ue4m3_up(__fmul_rn(amax, inv_g6))
                    : ds_ue4m3_up(__fdiv_rn(amax, g6));
                const float S = __fmul_rn(ds_ue4m3(sc), G);
                const float inv_S = (S > 0.0f)
                    ? (FAST_DIV ? __fmul_rn(ds_ue4m3_rcp(sc), inv_G) : __fdiv_rn(1.0f, S))
                    : 0.0f;
                const float vs = __fmul_rn(v, inv_S);
                const float vs_hi = __shfl_xor_sync(0xffffffffu, vs, 1);
                uint32_t b8 = 0u;
                if ((l & 1u) == 0u) b8 = S > 0.0f ? ds_e2m1x2_code(vs, vs_hi) : 0u;
                b8 = __shfl_sync(0xffffffffu, b8, lane & ~1u);
                const uint32_t c = (b8 >> (4u * (l & 1u))) & 0xFu;
                if ((l & 1u) == 0u) {
                    uint8_t* dst = reinterpret_cast<uint8_t*>(&s_pk[warp][term][sub * 2u]);
                    dst[l >> 1] = static_cast<uint8_t>(b8);
                }
                if (l == 0u) {
                    bs_word[term] |= (sc & 0xFFu) << (8u * sub);
                }
                if (term == 0u) v = __fsub_rn(v, __fmul_rn(ds_e2m1_val(c), S));
            }
        }
        __syncwarp();
#pragma unroll
        for (uint32_t term = 0u; term < 2u; ++term) {
            const uint32_t sc_all = bs_word[term] | __shfl_xor_sync(0xffffffffu, bs_word[term], 16);
            if (lane == 0u) preq_bs[(static_cast<size_t>(term) * n_k64 + k64) * 8u + qt] = sc_all;
        }
        if (lane < 8u) {
            const uint32_t term = lane >> 2;
            const uint32_t tig = lane & 3u;
            preq_b[(static_cast<size_t>(term) * n_k64 + k64) * 32u + qt * 4u + tig] =
                make_uint2(s_pk[warp][term][tig], s_pk[warp][term][4u + tig]);
        }
        __syncwarp();
    }
}

template <uint32_t BLOCK_T, bool CACHE_X, bool FAST_DIV>
__global__ void __launch_bounds__(BLOCK_T) ds_quant_x_f4_1pass_kernel(
    const float* __restrict__ x, uint32_t x_stride, uint32_t n_cols, uint32_t n_tok,
    float* __restrict__ preq_g, uint2* __restrict__ preq_b, uint32_t* __restrict__ preq_bs
) {
    constexpr uint32_t BLOCK_WARPS = BLOCK_T >> 5;
    LOOPY_PDL_ENTRY();
    __shared__ float s_w[BLOCK_WARPS];
    __shared__ float s_G;
    __shared__ float s_invG;
    __shared__ float s_invG6;
    __shared__ uint32_t s_pk[BLOCK_WARPS][2][8];
    __shared__ __align__(16) float s_x[CACHE_X ? 2048u : 4u];
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_k64 = n_cols >> 6;

    if (t >= n_tok) {
        ds_quant_f4_zero_slot<BLOCK_WARPS>(t, n_k64, preq_g, preq_b, preq_bs);
        return;
    }

    const float* xt = x + static_cast<size_t>(t) * x_stride;
    const float4* xt4 = reinterpret_cast<const float4*>(xt);
    float4* sx4 = reinterpret_cast<float4*>(s_x);
    float rmax = 0.0f;
    for (uint32_t i = tid; i < (n_cols >> 2); i += BLOCK_T) {
        const float4 v = loopy_ld_act(xt4 + i);
        if constexpr (CACHE_X) sx4[i] = v;
        rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    rmax = ds_warp_max(rmax);
    if (lane == 0u) s_w[warp] = rmax;
    __syncthreads();
    if (tid == 0u) {
        float gmax = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < BLOCK_WARPS; ++w) gmax = fmaxf(gmax, s_w[w]);
        const float G = gmax > 0.0f ? __fdiv_rn(gmax, 2688.0f) : 1.0f;
        s_G = G;
        if constexpr (FAST_DIV) {
            s_invG = __fdiv_rn(1.0f, G);
            s_invG6 = __fdiv_rn(1.0f, __fmul_rn(G, 6.0f));
        }
    }
    __syncthreads();

    ds_quant_f4_write_slot<BLOCK_WARPS, !CACHE_X, FAST_DIV>(
        t, n_k64, CACHE_X ? s_x : xt,
        s_G, FAST_DIV ? s_invG : 0.0f, FAST_DIV ? s_invG6 : 0.0f,
        s_pk, preq_g, preq_b, preq_bs
    );
}

__global__ void __launch_bounds__(512) ds_norm_quant_f4_kernel(
    DsNormArgs a, float* __restrict__ preq_g, uint2* __restrict__ preq_b, uint32_t* __restrict__ preq_bs
) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_w[16];
    __shared__ float s_G;
    __shared__ float s_invG;
    __shared__ float s_invG6;
    __shared__ uint32_t s_pk[16][2][8];
    __shared__ float s_x[2048];
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_k64 = 2048u >> 6;
    const uint32_t row_off = a.pad;

    if (t >= a.n_tok) {
        ds_quant_f4_zero_slot<16u>(t, n_k64, preq_g, preq_b, preq_bs);
        return;
    }

    const size_t off = static_cast<size_t>(t) * 2048u;
    const float* pa = ds_p<const float>(a.a) + off;
    const float* pb = a.b ? ds_p<const float>(a.b) + off : nullptr;
    float* sum_out = a.sum_out ? ds_p<float>(a.sum_out) + off : nullptr;
    float reg_v[4];
    float part = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t i = tid + k * 512u;
        float v = loopy_ld_act(pa + i);
        if (pb) v = __fadd_rn(v, loopy_ld_act(pb + i));
        if (sum_out) sum_out[i] = v;
        reg_v[k] = v;
        part = fmaf(v, v, part);
    }
    const float inv = ds_rms_inv(ds_cta_sum(part, s_w), 2048u, a.eps);
    const float* gamma = ds_p<const float>(a.gamma);
    float* out = ds_p<float>(a.out) + off;
    float rmax = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t i = tid + k * 512u;
        const float y = __fmul_rn(__fmul_rn(reg_v[k], inv), ds_ldw(gamma + i));
        out[i] = y;
        s_x[i] = y;
        rmax = fmaxf(rmax, fabsf(y));
    }

    if (t < row_off) {
        ds_quant_f4_zero_slot<16u>(a.n_tok - 1u, n_k64, preq_g, preq_b, preq_bs);
        return;
    }

    const uint32_t qt = t - row_off;
    rmax = ds_warp_max(rmax);
    if (lane == 0u) s_w[warp] = rmax;
    __syncthreads();
    if (tid == 0u) {
        float gmax = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < 16u; ++w) gmax = fmaxf(gmax, s_w[w]);
        const float G = gmax > 0.0f ? __fdiv_rn(gmax, 2688.0f) : 1.0f;
        s_G = G;
        s_invG = __fdiv_rn(1.0f, G);
        s_invG6 = __fdiv_rn(1.0f, __fmul_rn(G, 6.0f));
    }
    __syncthreads();

    ds_quant_f4_write_slot<16u, false, true>(
        qt, n_k64, s_x, s_G, s_invG, s_invG6, s_pk, preq_g, preq_b, preq_bs
    );
}

__global__ void __launch_bounds__(256) ds_base_mma_preq_kernel(
    DsBaseArgs a, const uint2* __restrict__ preq_b, const uint32_t* __restrict__ preq_bs,
    const float* __restrict__ preq_g, uint32_t fp4_swap
) {
    LOOPY_PDL_ENTRY();
    constexpr uint32_t WARPS = 8u;
    constexpr uint32_t RPC = WARPS * 16u;
    __shared__ uint32_t s_ids[WARPS * 16u];

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t g = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t live = ds_live_rows(ds_p<const DsStep>(a.st), a.n_short);
    const uint32_t total_tiles = (live + RPC - 1u) / RPC;
    const uint32_t n_tok = a.n_tok;
    const uint32_t k64_n = a.d >> 6;
    const size_t w_stride = a.d >> 1;
    const size_t sc_stride = a.d >> 4;
    float* base = ds_p<float>(a.base);
    const uint32_t* ids = ds_p<const uint32_t>(a.ids);
    const uint8_t* w_qs = ds_p<const uint8_t>(a.out_w.qs);
    const uint8_t* w_sc = ds_p<const uint8_t>(a.out_w.scales);

    const float g0 = loopy_ld_act(&preq_g[2u * tig]);
    const float g1 = loopy_ld_act(&preq_g[2u * tig + 1u]);

    for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        if (lane < 16u) {
            const uint32_t rr = tile * RPC + warp * 16u + lane;
            s_ids[warp * 16u + lane] = (rr < live) ? ds_short_id(ids, a.n_base, rr) : 0xFFFFFFFFu;
        }
        __syncwarp();
        const uint32_t id0 = s_ids[warp * 16u + g];
        const uint32_t id1 = s_ids[warp * 16u + g + 8u];
        const uint32_t sf_id = ((lane ^ fp4_swap) & 1u) != 0u ? id1 : id0;
        const bool ok0 = id0 != 0xFFFFFFFFu;
        const bool ok1 = id1 != 0xFFFFFFFFu;
        const bool sf_ok = sf_id != 0xFFFFFFFFu;
        float acc[4] = {};
        for (uint32_t k64 = 0u; k64 < k64_n; ++k64) {
            const uint32_t col0 = k64 << 6;
            const uint32_t* qp0 = ok0 ? reinterpret_cast<const uint32_t*>(w_qs + static_cast<size_t>(id0) * w_stride + (col0 >> 1)) : nullptr;
            const uint32_t* qp1 = ok1 ? reinterpret_cast<const uint32_t*>(w_qs + static_cast<size_t>(id1) * w_stride + (col0 >> 1)) : nullptr;
            uint32_t af[4];
            af[0] = ok0 ? ds_ldw(qp0 + tig) : 0u;
            af[1] = ok1 ? ds_ldw(qp1 + tig) : 0u;
            af[2] = ok0 ? ds_ldw(qp0 + 4u + tig) : 0u;
            af[3] = ok1 ? ds_ldw(qp1 + 4u + tig) : 0u;
            const uint32_t sfa = sf_ok
                ? ds_ldw(reinterpret_cast<const uint32_t*>(w_sc + static_cast<size_t>(sf_id) * sc_stride + (col0 >> 4)))
                : 0u;
            const uint2 bp0 = loopy_ld_act(&preq_b[k64 * 32u + lane]);
            const uint32_t bs0 = loopy_ld_act(&preq_bs[k64 * 8u + g]);
            const uint2 bp1 = loopy_ld_act(&preq_b[(k64_n + k64) * 32u + lane]);
            const uint32_t bs1 = loopy_ld_act(&preq_bs[(k64_n + k64) * 8u + g]);
            ds_omma(acc, af, bp0.x, bp0.y, sfa, bs0);
            ds_omma(acc, af, bp1.x, bp1.y, sfa, bs1);
        }
        const uint32_t r0_w = tile * RPC + warp * 16u + g;
        const uint32_t r1_w = r0_w + 8u;
        const uint32_t t0 = 2u * tig;
        const uint32_t t1 = t0 + 1u;
        if (r0_w < live) {
            if (t0 < n_tok) base[static_cast<size_t>(t0) * a.n_short + r0_w] = __fmul_rn(acc[0], g0);
            if (t1 < n_tok) base[static_cast<size_t>(t1) * a.n_short + r0_w] = __fmul_rn(acc[1], g1);
        }
        if (r1_w < live) {
            if (t0 < n_tok) base[static_cast<size_t>(t0) * a.n_short + r1_w] = __fmul_rn(acc[2], g0);
            if (t1 < n_tok) base[static_cast<size_t>(t1) * a.n_short + r1_w] = __fmul_rn(acc[3], g1);
        }
    }
}

__global__ void __launch_bounds__(128) ds_gemv_f4mma_preq_kernel(
    DsGemvArgs a, const uint2* __restrict__ preq_b, const uint32_t* __restrict__ preq_bs,
    const float* __restrict__ preq_g, uint32_t fp4_swap
) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_red[4u * 16u * 8u * 2u];
    uint32_t si = 0u;
    while (si + 1u < a.n_seg && blockIdx.x >= a.seg[si + 1u].cta0) ++si;
    const DsSeg& s = a.seg[si];
    const uint32_t row_base = (blockIdx.x - s.cta0) * 16u;
    if (row_base >= s.w.n_rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t g = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t r0_w = row_base + g;
    const uint32_t r1_w = r0_w + 8u;
    const bool ok0 = r0_w < s.w.n_rows;
    const bool ok1 = r1_w < s.w.n_rows;
    const uint32_t sf_row = (((lane ^ fp4_swap) & 1u) != 0u) ? r1_w : r0_w;
    const bool sf_ok = sf_row < s.w.n_rows;

    const uint32_t n_cols = s.w.n_cols;
    const uint32_t k64_n = n_cols >> 6;
    const size_t w_stride = n_cols >> 1;
    const size_t sc_stride = n_cols >> 4;
    const uint8_t* w_qs = ds_p<const uint8_t>(s.w.qs);
    const uint8_t* w_sc = ds_p<const uint8_t>(s.w.scales);
    const uint8_t* w2_qs = s.glu ? ds_p<const uint8_t>(s.w2.qs) : nullptr;
    const uint8_t* w2_sc = s.glu ? ds_p<const uint8_t>(s.w2.scales) : nullptr;

    float acc[4] = {};
    float acc2[4] = {};
    for (uint32_t k64 = warp; k64 < k64_n; k64 += 4u) {
        const uint32_t col0 = k64 << 6;
        const uint32_t* qp0 = ok0 ? reinterpret_cast<const uint32_t*>(w_qs + static_cast<size_t>(r0_w) * w_stride + (col0 >> 1)) : nullptr;
        const uint32_t* qp1 = ok1 ? reinterpret_cast<const uint32_t*>(w_qs + static_cast<size_t>(r1_w) * w_stride + (col0 >> 1)) : nullptr;
        uint32_t af[4];
        af[0] = ok0 ? ds_ldw(qp0 + tig) : 0u;
        af[1] = ok1 ? ds_ldw(qp1 + tig) : 0u;
        af[2] = ok0 ? ds_ldw(qp0 + 4u + tig) : 0u;
        af[3] = ok1 ? ds_ldw(qp1 + 4u + tig) : 0u;
        const uint32_t sfa = sf_ok ? ds_ldw(reinterpret_cast<const uint32_t*>(w_sc + static_cast<size_t>(sf_row) * sc_stride + (col0 >> 4))) : 0u;
        const uint2 bp0 = loopy_ld_act(&preq_b[k64 * 32u + lane]);
        const uint32_t bs0 = loopy_ld_act(&preq_bs[k64 * 8u + g]);
        const uint2 bp1 = loopy_ld_act(&preq_b[(k64_n + k64) * 32u + lane]);
        const uint32_t bs1 = loopy_ld_act(&preq_bs[(k64_n + k64) * 8u + g]);
        ds_omma(acc, af, bp0.x, bp0.y, sfa, bs0);
        ds_omma(acc, af, bp1.x, bp1.y, sfa, bs1);
        if (s.glu) {
            const uint32_t* qp20 = ok0 ? reinterpret_cast<const uint32_t*>(w2_qs + static_cast<size_t>(r0_w) * w_stride + (col0 >> 1)) : nullptr;
            const uint32_t* qp21 = ok1 ? reinterpret_cast<const uint32_t*>(w2_qs + static_cast<size_t>(r1_w) * w_stride + (col0 >> 1)) : nullptr;
            uint32_t af2[4];
            af2[0] = ok0 ? ds_ldw(qp20 + tig) : 0u;
            af2[1] = ok1 ? ds_ldw(qp21 + tig) : 0u;
            af2[2] = ok0 ? ds_ldw(qp20 + 4u + tig) : 0u;
            af2[3] = ok1 ? ds_ldw(qp21 + 4u + tig) : 0u;
            const uint32_t sfa2 = sf_ok ? ds_ldw(reinterpret_cast<const uint32_t*>(w2_sc + static_cast<size_t>(sf_row) * sc_stride + (col0 >> 4))) : 0u;
            ds_omma(acc2, af2, bp0.x, bp0.y, sfa2, bs0);
            ds_omma(acc2, af2, bp1.x, bp1.y, sfa2, bs1);
        }
    }

    const float g0 = loopy_ld_act(&preq_g[2u * tig]);
    const float g1 = loopy_ld_act(&preq_g[2u * tig + 1u]);
    const size_t woff = (static_cast<size_t>(warp) * 16u) * 8u + 2u * tig;
    s_red[woff + g * 8u] = __fmul_rn(acc[0], g0);
    s_red[woff + g * 8u + 1u] = __fmul_rn(acc[1], g1);
    s_red[woff + (g + 8u) * 8u] = __fmul_rn(acc[2], g0);
    s_red[woff + (g + 8u) * 8u + 1u] = __fmul_rn(acc[3], g1);
    if (s.glu) {
        float* s_red2 = s_red + 4u * 16u * 8u;
        s_red2[woff + g * 8u] = __fmul_rn(acc2[0], g0);
        s_red2[woff + g * 8u + 1u] = __fmul_rn(acc2[1], g1);
        s_red2[woff + (g + 8u) * 8u] = __fmul_rn(acc2[2], g0);
        s_red2[woff + (g + 8u) * 8u + 1u] = __fmul_rn(acc2[3], g1);
    }
    __syncthreads();

    const float* s_red2 = s_red + 4u * 16u * 8u;
    const float* bias = s.bias ? ds_p<const float>(s.bias) : nullptr;
    float* out = ds_p<float>(s.out);
    for (uint32_t idx = tid; idx < 16u * a.n_tok; idx += 128u) {
        const uint32_t lr = idx / a.n_tok;
        const uint32_t t = idx - lr * a.n_tok;
        const uint32_t row = row_base + lr;
        if (row >= s.w.n_rows) continue;
        float y = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < 4u; ++w) y = __fadd_rn(y, s_red[(w * 16u + lr) * 8u + t]);
        if (s.glu) {
            float u = 0.0f;
#pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) u = __fadd_rn(u, s_red2[(w * 16u + lr) * 8u + t]);
            y = __fmul_rn(ds_silu(y), u);
        }
        if (bias != nullptr) y = __fadd_rn(y, ds_ldw(bias + row));
        out[static_cast<size_t>(t) * s.out_stride + row] = y;
    }
}

__global__ void __launch_bounds__(128) ds_gemv_f4mma_splitk_preq_kernel(
    DsGemvArgs a, const uint2* __restrict__ preq_b, const uint32_t* __restrict__ preq_bs,
    const float* __restrict__ preq_g, uint64_t scratch, uint32_t split_k, uint32_t fp4_swap
) {
    LOOPY_PDL_ENTRY();
    __shared__ float s_red[4u * 16u * 8u];
    const DsSeg& s = a.seg[0];
    const uint32_t row_base = blockIdx.x * 16u;
    const uint32_t sk = blockIdx.y;
    if (row_base >= s.w.n_rows || sk >= split_k) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t g = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t r0_w = row_base + g;
    const uint32_t r1_w = r0_w + 8u;
    const bool ok0 = r0_w < s.w.n_rows;
    const bool ok1 = r1_w < s.w.n_rows;
    const uint32_t sf_row = (((lane ^ fp4_swap) & 1u) != 0u) ? r1_w : r0_w;
    const bool sf_ok = sf_row < s.w.n_rows;

    const uint32_t n_cols = s.w.n_cols;
    const uint32_t k64_n = n_cols >> 6;
    const uint32_t per_s = (k64_n + split_k - 1u) / split_k;
    const uint32_t k64_0 = min(k64_n, sk * per_s);
    const uint32_t k64_1 = min(k64_n, k64_0 + per_s);
    const size_t w_stride = n_cols >> 1;
    const size_t sc_stride = n_cols >> 4;
    const uint8_t* w_qs = ds_p<const uint8_t>(s.w.qs);
    const uint8_t* w_sc = ds_p<const uint8_t>(s.w.scales);

    float acc[4] = {};
    for (uint32_t k64 = k64_0 + warp; k64 < k64_1; k64 += 4u) {
        const uint32_t col0 = k64 << 6;
        const uint32_t* qp0 = ok0 ? reinterpret_cast<const uint32_t*>(w_qs + static_cast<size_t>(r0_w) * w_stride + (col0 >> 1)) : nullptr;
        const uint32_t* qp1 = ok1 ? reinterpret_cast<const uint32_t*>(w_qs + static_cast<size_t>(r1_w) * w_stride + (col0 >> 1)) : nullptr;
        uint32_t af[4];
        af[0] = ok0 ? ds_ldw(qp0 + tig) : 0u;
        af[1] = ok1 ? ds_ldw(qp1 + tig) : 0u;
        af[2] = ok0 ? ds_ldw(qp0 + 4u + tig) : 0u;
        af[3] = ok1 ? ds_ldw(qp1 + 4u + tig) : 0u;
        const uint32_t sfa = sf_ok ? ds_ldw(reinterpret_cast<const uint32_t*>(w_sc + static_cast<size_t>(sf_row) * sc_stride + (col0 >> 4))) : 0u;
        const uint2 bp0 = loopy_ld_act(&preq_b[k64 * 32u + lane]);
        const uint32_t bs0 = loopy_ld_act(&preq_bs[k64 * 8u + g]);
        const uint2 bp1 = loopy_ld_act(&preq_b[(k64_n + k64) * 32u + lane]);
        const uint32_t bs1 = loopy_ld_act(&preq_bs[(k64_n + k64) * 8u + g]);
        ds_omma(acc, af, bp0.x, bp0.y, sfa, bs0);
        ds_omma(acc, af, bp1.x, bp1.y, sfa, bs1);
    }

    const float g0 = loopy_ld_act(&preq_g[2u * tig]);
    const float g1 = loopy_ld_act(&preq_g[2u * tig + 1u]);
    const size_t woff = (static_cast<size_t>(warp) * 16u) * 8u + 2u * tig;
    s_red[woff + g * 8u] = __fmul_rn(acc[0], g0);
    s_red[woff + g * 8u + 1u] = __fmul_rn(acc[1], g1);
    s_red[woff + (g + 8u) * 8u] = __fmul_rn(acc[2], g0);
    s_red[woff + (g + 8u) * 8u + 1u] = __fmul_rn(acc[3], g1);
    __syncthreads();

    float* dst = ds_p<float>(scratch) + static_cast<size_t>(sk) * a.n_tok * s.out_stride;
    for (uint32_t idx = tid; idx < 16u * a.n_tok; idx += 128u) {
        const uint32_t lr = idx / a.n_tok;
        const uint32_t t = idx - lr * a.n_tok;
        const uint32_t row = row_base + lr;
        if (row >= s.w.n_rows) continue;
        float y = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < 4u; ++w) y = __fadd_rn(y, s_red[(w * 16u + lr) * 8u + t]);
        dst[static_cast<size_t>(t) * s.out_stride + row] = y;
    }
}

static bool ds_launch_quant_f4(
    uint64_t stream, uint64_t x_ptr, uint32_t x_stride, uint32_t n_cols, uint32_t n_tok,
    uint2*& out_b, uint32_t*& out_bs, float*& out_g
) {
    if (!ds_f4mma_preq_enabled() || n_tok == 0u || n_tok > 8u) {
        return false;
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    if (!ds_preq_ptrs(st, n_cols, out_b, out_bs, out_g)) return false;
    const float* x = ds_p<const float>(x_ptr);
    if (ds_quant_fast_enabled()) {
        if (n_cols <= 2048u) {
            return ds_launch(
                ds_quant_x_f4_1pass_kernel<512u, true, true>, dim3(8u), dim3(512), 0, stream,
                x, x_stride, n_cols, n_tok, out_g, out_b, out_bs
            ) == 0;
        }
        return ds_launch(
            ds_quant_x_f4_1pass_kernel<512u, false, true>, dim3(8u), dim3(512), 0, stream,
            x, x_stride, n_cols, n_tok, out_g, out_b, out_bs
        ) == 0;
    }
    return ds_launch(
        ds_quant_x_f4_1pass_kernel<256u, false, false>, dim3(8u), dim3(256), 0, stream,
        x, x_stride, n_cols, n_tok, out_g, out_b, out_bs
    ) == 0;
}

extern "C" int32_t loopy_cuda_ds_norm_quant_f4(uint64_t stream, const DsNormArgs* args) {
    const DsNormArgs a = *args;
    if (a.n_tok == 0u || a.n_tok > DS_MAX_TOK || a.d == 0u) return DS_BAD;
    if (!ds_norm_quant_enabled() || a.d != 2048u || a.n_tok > 8u || a.pad > 1u) {
        return ds_launch(ds_norm_kernel, dim3(a.n_tok), dim3(256), 0, stream, a);
    }
    uint2* preq_b = nullptr;
    uint32_t* preq_bs = nullptr;
    float* preq_g = nullptr;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    if (!ds_preq_ptrs(st, a.d, preq_b, preq_bs, preq_g)) {
        return ds_launch(ds_norm_kernel, dim3(a.n_tok), dim3(256), 0, stream, a);
    }
    return ds_launch(
        ds_norm_quant_f4_kernel, dim3(8u), dim3(512), 0, stream,
        a, preq_g, preq_b, preq_bs
    );
}

static int32_t ds_gemv_impl(uint64_t stream, const DsGemvArgs* args, bool reuse_preq) {
    DsGemvArgs a = *args;
    if (a.n_seg == 0u || a.n_seg > DS_MAX_SEGS || a.n_tok == 0u || a.n_tok > DS_MAX_TOK) return DS_BAD;
    if (a.x_stride % 4u != 0u) return DS_BAD;
    uint64_t total_rows = 0u;
    uint32_t max_k = 0u;
    bool all_nvfp4_mma = ds_mma_enabled() && (a.n_tok <= 16u);
    bool any_glu = false;
    for (uint32_t i = 0u; i < a.n_seg; ++i) {
        DsSeg& s = a.seg[i];
        if (!ds_mat_ok(s.w) || s.w.n_cols > a.x_stride || s.out == 0u || s.x == 0u) return DS_BAD;
        if (s.glu && (!ds_mat_ok(s.w2) || s.w2.n_rows != s.w.n_rows || s.w2.n_cols != s.w.n_cols)) return DS_BAD;
        if (s.x % 16u != 0u) return DS_BAD;
        if (s.glu) any_glu = true;
        if (s.w.fmt != DS_FMT_NVFP4 || (s.w.n_cols % 64u) != 0u || (s.w.qs & 15u) != 0u || (s.w.scales & 3u) != 0u) {
            all_nvfp4_mma = false;
        }
        if (s.glu && (s.w2.fmt != DS_FMT_NVFP4 || (s.w2.qs & 15u) != 0u || (s.w2.scales & 3u) != 0u)) {
            all_nvfp4_mma = false;
        }
        total_rows += s.w.n_rows;
        if (s.w.n_cols > max_k) max_k = s.w.n_cols;
    }
    if (all_nvfp4_mma && a.n_tok > 0u) {
        bool same_x = (a.n_tok <= 8u);
        for (uint32_t i = 1u; i < a.n_seg; ++i) {
            if (a.seg[i].x != a.seg[0].x || a.seg[i].w.n_cols != a.seg[0].w.n_cols) same_x = false;
        }
        uint2* preq_b = nullptr;
        uint32_t* preq_bs = nullptr;
        float* preq_g = nullptr;
        if (same_x) {
            uint32_t grid = 0u;
            for (uint32_t i = 0u; i < a.n_seg; ++i) {
                DsSeg& s = a.seg[i];
                s.cta0 = grid;
                s.n_cta = (s.w.n_rows + 15u) / 16u;
                grid += s.n_cta;
            }
            cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
            const bool have_preq = (reuse_preq && ds_norm_quant_enabled() && max_k == 2048u)
                ? ds_preq_ptrs(st, max_k, preq_b, preq_bs, preq_g)
                : ds_launch_quant_f4(stream, a.seg[0].x, a.x_stride, max_k, a.n_tok, preq_b, preq_bs, preq_g);
            if (have_preq) {
                return ds_launch(
                    ds_gemv_f4mma_preq_kernel, dim3(grid), dim3(128), 0, stream,
                    a, preq_b, preq_bs, preq_g, ds_fp4_swap()
                );
            }
        }
        uint32_t grid = 0u;
        for (uint32_t i = 0u; i < a.n_seg; ++i) {
            DsSeg& s = a.seg[i];
            s.cta0 = grid;
            s.n_cta = (s.w.n_rows + 15u) / 16u;
            grid += s.n_cta;
        }
        const uint32_t nt_tiles = a.n_tok <= 8u ? 1u : 2u;
        const uint32_t n_cols = nt_tiles * 8u;
        const uint32_t k_cap = nt_tiles == 1u ? 1152u : 512u;
        const uint32_t kchunk = max_k <= k_cap ? max_k : k_cap;
        const size_t smem = ds_f16mma_smem_bytes(4u, n_cols, kchunk, any_glu);
        if (smem <= 48u * 1024u) {
            if (nt_tiles == 1u) {
                return ds_launch(ds_gemv_mma_kernel<1u>, dim3(grid), dim3(128), smem, stream, a, kchunk);
            }
            return ds_launch(ds_gemv_mma_kernel<2u>, dim3(grid), dim3(128), smem, stream, a, kchunk);
        }
    }
    const uint32_t lpr = ds_pick_lpr(total_rows);
    const uint32_t rpc = DS_THREADS / lpr;
    uint32_t grid = 0u;
    for (uint32_t i = 0u; i < a.n_seg; ++i) {
        DsSeg& s = a.seg[i];
        s.cta0 = grid;
        s.n_cta = (s.w.n_rows + rpc - 1u) / rpc;
        grid += s.n_cta;
    }
    const uint32_t nt = a.n_tok <= 5u ? a.n_tok : (a.n_tok <= 8u ? 8u : 16u);
    const uint32_t kchunk = ds_pick_kchunk(nt, max_k);
    switch (nt) {
        case 1u: return ds_gemv_nt<1u>(stream, a, lpr, grid, kchunk);
        case 2u: return ds_gemv_nt<2u>(stream, a, lpr, grid, kchunk);
        case 3u: return ds_gemv_nt<3u>(stream, a, lpr, grid, kchunk);
        case 4u: return ds_gemv_nt<4u>(stream, a, lpr, grid, kchunk);
        case 5u: return ds_gemv_nt<5u>(stream, a, lpr, grid, kchunk);
        case 8u: return ds_gemv_nt<8u>(stream, a, lpr, grid, kchunk);
        default: return ds_gemv_nt<16u>(stream, a, lpr, grid, kchunk);
    }
}

extern "C" int32_t loopy_cuda_ds_gemv(uint64_t stream, const DsGemvArgs* args) {
    return ds_gemv_impl(stream, args, false);
}

extern "C" int32_t loopy_cuda_ds_gemv_preq(uint64_t stream, const DsGemvArgs* args) {
    return ds_gemv_impl(stream, args, true);
}

static int32_t ds_gemv_splitk_impl(
    uint64_t stream, const DsGemvArgs* args, uint64_t scratch, uint32_t split_k, bool reuse_preq
) {
    const DsGemvArgs a = *args;
    const DsSeg& s = a.seg[0];
    if (split_k <= 1u || scratch == 0u || a.n_seg != 1u || s.glu || a.n_tok == 0u || a.n_tok > 8u
        || !ds_mma_enabled() || s.w.fmt != DS_FMT_NVFP4 || (s.w.n_cols % 64u) != 0u
        || (s.w.qs & 15u) != 0u || (s.w.scales & 3u) != 0u || (s.x & 15u) != 0u
        || s.out_stride < s.w.n_rows || split_k > (s.w.n_cols >> 6)) {
        return ds_gemv_impl(stream, args, reuse_preq);
    }
    if (!ds_mat_ok(s.w) || s.w.n_cols > a.x_stride || s.out == 0u || s.x == 0u || (a.x_stride & 3u) != 0u) {
        return DS_BAD;
    }
    const uint32_t grid_rows = (s.w.n_rows + 15u) / 16u;
    uint2* preq_b = nullptr;
    uint32_t* preq_bs = nullptr;
    float* preq_g = nullptr;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    const bool have_preq = (reuse_preq && ds_norm_quant_enabled() && s.w.n_cols == 2048u)
        ? ds_preq_ptrs(st, s.w.n_cols, preq_b, preq_bs, preq_g)
        : ds_launch_quant_f4(stream, s.x, a.x_stride, s.w.n_cols, a.n_tok, preq_b, preq_bs, preq_g);
    if (have_preq) {
        const int32_t err = ds_launch(
            ds_gemv_f4mma_splitk_preq_kernel, dim3(grid_rows, split_k), dim3(128), 0, stream,
            a, preq_b, preq_bs, preq_g, scratch, split_k, ds_fp4_swap()
        );
        if (err != 0) return err;
        return ds_launch(
            ds_splitk_reduce_kernel, dim3((s.w.n_rows + 255u) / 256u, a.n_tok), dim3(256), 0, stream,
            s.w.n_rows, a.n_tok, s.out_stride, split_k, scratch, s.bias, s.out
        );
    }
    const uint32_t n_k64 = s.w.n_cols >> 6;
    const uint32_t max_slice = ((n_k64 + split_k - 1u) / split_k) << 6;
    const uint32_t kchunk = max_slice <= 1152u ? max_slice : 1152u;
    const size_t smem = ds_f16mma_smem_bytes(4u, 8u, kchunk, false);
    if (smem > 48u * 1024u) {
        return ds_gemv_impl(stream, args, reuse_preq);
    }
    const int32_t err = ds_launch(
        ds_gemv_mma_splitk_kernel<1u>, dim3(grid_rows, split_k), dim3(128), smem, stream,
        a, kchunk, scratch, split_k
    );
    if (err != 0) return err;
    return ds_launch(
        ds_splitk_reduce_kernel, dim3((s.w.n_rows + 255u) / 256u, a.n_tok), dim3(256), 0, stream,
        s.w.n_rows, a.n_tok, s.out_stride, split_k, scratch, s.bias, s.out
    );
}

extern "C" int32_t loopy_cuda_ds_gemv_splitk(
    uint64_t stream, const DsGemvArgs* args, uint64_t scratch, uint32_t split_k
) {
    return ds_gemv_splitk_impl(stream, args, scratch, split_k, false);
}

extern "C" int32_t loopy_cuda_ds_gemv_splitk_preq(
    uint64_t stream, const DsGemvArgs* args, uint64_t scratch, uint32_t split_k
) {
    return ds_gemv_splitk_impl(stream, args, scratch, split_k, true);
}

extern "C" int32_t loopy_cuda_ds_attn(uint64_t stream, const DsAttnArgs* args) {
    const DsAttnArgs a = *args;
    if (a.len == 0u || a.len > DS_MAX_TOK || a.n_kv_heads == 0u || a.n_heads % a.n_kv_heads != 0u) return DS_BAD;
    if (a.head_dim == 0u || a.head_dim % 32u != 0u || a.head_dim > DS_MAX_HEAD_DIM) return DS_BAD;
    if (a.rope_dim > a.head_dim || a.rope_dim % 2u != 0u) return DS_BAD;
    const uint32_t G = a.n_heads / a.n_kv_heads;
    if (G > DS_ATTN_MAX_GQA || G * (a.head_dim / 32u) > 4u * (DS_MAX_HEAD_DIM / 32u)) return DS_BAD;
    const uint32_t n_splits = (a.scratch_keys > 0u && a.scratch_keys <= DS_ATTN_MAX_SPLITS)
        ? a.scratch_keys
        : DS_ATTN_DEFAULT_SPLITS;
    const size_t smem_p1 = static_cast<size_t>(G + 2u * a.len) * a.head_dim;
    const size_t smem_p2 = static_cast<size_t>(DS_WARPS) * (a.head_dim + 2u);
    const size_t smem = (smem_p1 > smem_p2 ? smem_p1 : smem_p2) * sizeof(float);
    if (smem > 48u * 1024u) return DS_BAD;
    const dim3 grid_split(n_splits * a.n_kv_heads, a.len);
    const uint32_t per = a.head_dim >> 5;
    int32_t err;
    if (per == 4u && G == 1u) {
        err = ds_launch(ds_attn_split_kernel<1u, 4u>, grid_split, dim3(256), smem, stream, a, n_splits);
    } else if (per == 4u && G == 2u) {
        err = ds_launch(ds_attn_split_kernel<2u, 4u>, grid_split, dim3(256), smem, stream, a, n_splits);
    } else if (per == 4u && G == 3u) {
        err = ds_launch(ds_attn_split_kernel<3u, 4u>, grid_split, dim3(256), smem, stream, a, n_splits);
    } else if (per == 4u && G == 4u) {
        err = ds_launch(ds_attn_split_kernel<4u, 4u>, grid_split, dim3(256), smem, stream, a, n_splits);
    } else if (per == 4u && G == 6u) {
        err = ds_launch(ds_attn_split_kernel<6u, 4u>, grid_split, dim3(256), smem, stream, a, n_splits);
    } else if (per == 4u && G == 8u) {
        err = ds_launch(ds_attn_split_kernel<8u, 4u>, grid_split, dim3(256), smem, stream, a, n_splits);
    } else if (per == 1u && G == 1u) {
        err = ds_launch(ds_attn_split_kernel<1u, 1u>, grid_split, dim3(256), smem, stream, a, n_splits);
    } else if (per == 1u && G == 2u) {
        err = ds_launch(ds_attn_split_kernel<2u, 1u>, grid_split, dim3(256), smem, stream, a, n_splits);
    } else if (per == 1u && G == 3u) {
        err = ds_launch(ds_attn_split_kernel<3u, 1u>, grid_split, dim3(256), smem, stream, a, n_splits);
    } else if (per == 1u && G == 4u) {
        err = ds_launch(ds_attn_split_kernel<4u, 1u>, grid_split, dim3(256), smem, stream, a, n_splits);
    } else {
        err = ds_launch(ds_attn_split_kernel<0u, 0u>, grid_split, dim3(256), smem, stream, a, n_splits);
    }
    if (err != 0) return err;
    return ds_launch(ds_attn_reduce_kernel, dim3(a.n_heads, a.len), dim3(a.head_dim), 0, stream, a, n_splits);
}

extern "C" int32_t loopy_cuda_ds_ctx_mix(uint64_t stream, const DsMixArgs* args) {
    const DsMixArgs a = *args;
    if (a.n_feats == 0u || a.n_feats > DS_MAX_FEATS || a.n_out == 0u || a.n_out > DS_MAX_SEGS) return DS_BAD;
    if (a.n_tok == 0u || a.n_tok > DS_MAX_TOK || a.d == 0u) return DS_BAD;
    return ds_launch(ds_ctx_mix_kernel, dim3(a.n_out, a.n_tok), dim3(256), 0, stream, a);
}

extern "C" int32_t loopy_cuda_ds_ctx_store(uint64_t stream, const DsStoreArgs* args) {
    const DsStoreArgs a = *args;
    if (a.n_layers == 0u || a.n_layers > DS_MAX_LAYERS || a.n_tok == 0u || a.n_tok > DS_MAX_TOK) return DS_BAD;
    if (a.head_dim == 0u || a.head_dim > DS_MAX_HEAD_DIM || a.rope_dim > a.head_dim || a.rope_dim % 2u != 0u) return DS_BAD;
    return ds_launch(ds_ctx_store_kernel, dim3(a.n_layers * a.n_kv_heads, a.n_tok), dim3(128), 0, stream, a);
}

template <uint32_t NT, uint32_t LPR>
static int32_t ds_base_lpr(uint64_t stream, const DsBaseArgs& a, uint32_t grid, uint32_t kchunk, size_t smem) {
    return ds_launch(ds_base_kernel<NT, LPR>, dim3(grid), dim3(DS_THREADS), smem, stream, a, kchunk);
}

template <uint32_t NT>
static int32_t ds_base_nt(uint64_t stream, const DsBaseArgs& a, uint32_t lpr, uint32_t grid, uint32_t kchunk, size_t smem) {
    switch (lpr) {
        case 4u: return ds_base_lpr<NT, 4u>(stream, a, grid, kchunk, smem);
        case 8u: return ds_base_lpr<NT, 8u>(stream, a, grid, kchunk, smem);
        case 16u: return ds_base_lpr<NT, 16u>(stream, a, grid, kchunk, smem);
        default: return ds_base_lpr<NT, 32u>(stream, a, grid, kchunk, smem);
    }
}

extern "C" int32_t loopy_cuda_ds_base(uint64_t stream, const DsBaseArgs* args) {
    const DsBaseArgs a = *args;
    if (a.n_tok == 0u || a.n_tok >= DS_MAX_TOK || a.n_short == 0u || a.n_base > a.n_short) return DS_BAD;
    if (!ds_mat_ok(a.out_w) || a.out_w.n_cols != a.d || a.d % 4u != 0u) return DS_BAD;
    if (a.n_base > a.out_w.n_rows || (a.n_short > a.n_base && a.ids == 0u)) return DS_BAD;
    if (ds_base_mma_enabled(a.n_tok) && a.n_tok <= 8u && a.out_w.fmt == DS_FMT_NVFP4 && (a.d % 64u) == 0u
        && (a.out_w.qs & 3u) == 0u && (a.out_w.scales & 3u) == 0u && (a.x % 16u) == 0u) {
        const uint32_t rpc = 8u * 16u;
        const uint32_t total_tiles = (a.n_short + rpc - 1u) / rpc;
        const uint32_t max_ctas = ds_sm_count() * 3u;
        const uint32_t grid = total_tiles < max_ctas ? total_tiles : max_ctas;
        const uint32_t kchunk = a.d <= 2304u ? a.d : 2304u;
        const size_t smem = (2u * static_cast<size_t>(kchunk >> 6) * 8u * 13u + 8u + 128u) * sizeof(uint32_t);
        if (smem <= 48u * 1024u) {
            return ds_launch(ds_base_mma_kernel, dim3(grid), dim3(256), smem, stream, a, kchunk, ds_fp4_swap());
        }
    }
    const uint32_t lpr = ds_pick_lpr(a.n_short);
    const uint32_t rpc = DS_THREADS / lpr;
    const uint32_t total_tiles = (a.n_short + rpc - 1u) / rpc;
    const uint32_t nt = a.n_tok <= 5u ? a.n_tok : (a.n_tok <= 8u ? 8u : 16u);
    const uint32_t kchunk = ds_pick_kchunk(nt, a.d);
    const size_t smem = static_cast<size_t>(nt) * kchunk * sizeof(float);
    const uint32_t max_ctas = (smem > 24u * 1024u) ? ds_sm_count() * 3u : ds_sm_count() * 4u;
    const uint32_t grid = total_tiles < max_ctas ? total_tiles : max_ctas;
    switch (nt) {
        case 1u: return ds_base_nt<1u>(stream, a, lpr, grid, kchunk, smem);
        case 2u: return ds_base_nt<2u>(stream, a, lpr, grid, kchunk, smem);
        case 3u: return ds_base_nt<3u>(stream, a, lpr, grid, kchunk, smem);
        case 4u: return ds_base_nt<4u>(stream, a, lpr, grid, kchunk, smem);
        case 5u: return ds_base_nt<5u>(stream, a, lpr, grid, kchunk, smem);
        case 8u: return ds_base_nt<8u>(stream, a, lpr, grid, kchunk, smem);
        default: return ds_base_nt<16u>(stream, a, lpr, grid, kchunk, smem);
    }
}

extern "C" int32_t loopy_cuda_ds_base_preq(uint64_t stream, const DsBaseArgs* args) {
    const DsBaseArgs a = *args;
    if (a.n_tok == 0u || a.n_tok >= DS_MAX_TOK || a.n_short == 0u || a.n_base > a.n_short) return DS_BAD;
    if (!ds_mat_ok(a.out_w) || a.out_w.n_cols != a.d || a.d % 4u != 0u) return DS_BAD;
    if (a.n_base > a.out_w.n_rows || (a.n_short > a.n_base && a.ids == 0u)) return DS_BAD;
    if (ds_base_preq_enabled() && ds_base_mma_enabled(a.n_tok) && a.n_tok <= 8u
        && a.d == 2048u && a.out_w.fmt == DS_FMT_NVFP4 && (a.d % 64u) == 0u
        && (a.out_w.qs & 3u) == 0u && (a.out_w.scales & 3u) == 0u) {
        uint2* preq_b = nullptr;
        uint32_t* preq_bs = nullptr;
        float* preq_g = nullptr;
        cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
        if (ds_preq_ptrs(st, a.d, preq_b, preq_bs, preq_g)) {
            const uint32_t rpc = 8u * 16u;
            const uint32_t total_tiles = (a.n_short + rpc - 1u) / rpc;
            const uint32_t max_ctas = ds_sm_count() * 6u;
            const uint32_t grid = total_tiles < max_ctas ? total_tiles : max_ctas;
            return ds_launch(
                ds_base_mma_preq_kernel, dim3(grid), dim3(256), 0, stream,
                a, preq_b, preq_bs, preq_g, ds_fp4_swap()
            );
        }
    }
    return loopy_cuda_ds_base(stream, args);
}

extern "C" int32_t loopy_cuda_ds_joint(uint64_t stream, const DsJointArgs* args) {
    const DsJointArgs a = *args;
    if (a.slot == 0u || a.slot >= DS_MAX_TOK || a.rank == 0u || a.rank > DS_MAX_RANK) return DS_BAD;
    if (!ds_mat_ok(a.w) || !ds_mat_ok(a.w1) || a.w1.n_cols != a.rank) return DS_BAD;
    if (a.w.n_cols != 2u * a.rank + 2u * a.d || a.w.n_rows != 3u * a.rank || a.bias == 0u) return DS_BAD;
    const size_t smem = static_cast<size_t>(a.w.n_cols) * sizeof(float);
    if (smem > 48u * 1024u) return DS_BAD;
    const uint32_t grid = (a.w.n_rows + DS_WARPS - 1u) / DS_WARPS;
    return ds_launch(ds_joint_kernel, dim3(grid), dim3(256), smem, stream, a);
}

extern "C" int32_t loopy_cuda_ds_markov(uint64_t stream, const DsMarkovArgs* args, uint32_t* out_n_cta) {
    const DsMarkovArgs a = *args;
    if (a.slot == 0u || a.slot >= DS_MAX_TOK || a.rank == 0u || a.rank > DS_MAX_RANK || a.rank % 8u != 0u) return DS_BAD;
    if (!ds_mat_ok(a.w2) || a.w2.n_cols != a.rank || a.n_short == 0u || a.n_base > a.n_short) return DS_BAD;
    if (a.n_short > a.n_base && a.ids == 0u) return DS_BAD;
    const uint32_t total_tiles = (a.n_short + DS_MARKOV_RPC - 1u) / DS_MARKOV_RPC;
    const uint32_t waves = ds_markov_waves();
    const uint32_t cap = waves > 0u ? ds_sm_count() * waves : total_tiles;
    const uint32_t grid = total_tiles < cap ? total_tiles : cap;
    if (out_n_cta) *out_n_cta = grid;
    if (a.w2.fmt == DS_FMT_NVFP4 && (a.rank % 256u) == 0u) {
        return ds_launch(ds_markov_kernel<4u>, dim3(grid), dim3(256), 0, stream, a);
    }
    if ((a.rank % 64u) == 0u) {
        return ds_launch(ds_markov_kernel<8u>, dim3(grid), dim3(256), 0, stream, a);
    }
    return ds_launch(ds_markov_kernel<32u>, dim3(grid), dim3(256), 0, stream, a);
}

extern "C" int32_t loopy_cuda_ds_argmax(uint64_t stream, const DsArgmaxArgs* args) {
    const DsArgmaxArgs a = *args;
    if (a.slot == 0u || a.slot >= DS_MAX_TOK || a.n_part == 0u) return DS_BAD;
    return ds_launch(ds_argmax_kernel, dim3(1), dim3(256), 0, stream, a);
}

extern "C" int32_t loopy_cuda_ds_mat_to_nvfp4(
    uint64_t stream, const DsMat* src, uint64_t dst_qs, uint64_t dst_scales
) {
    if (src == nullptr || dst_qs == 0u || dst_scales == 0u) return DS_BAD;
    const DsMat s = *src;
    if (!ds_mat_ok(s) || (s.n_cols % 64u) != 0u) return DS_BAD;
    const uint64_t n_blocks = static_cast<uint64_t>(s.n_rows) * (s.n_cols / 64u);
    if (n_blocks == 0u) return 0;
    const uint64_t grid = (n_blocks + 255u) / 256u;
    return static_cast<int32_t>(loopy_launch_pdl_if(
        false, ds_mat_to_nvfp4_kernel, dim3(static_cast<uint32_t>(grid)), dim3(256), 0u,
        reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream)),
        s, ds_p<uint8_t>(dst_qs), ds_p<uint8_t>(dst_scales), n_blocks
    ));
}

extern "C" int32_t loopy_cuda_ds_mat_to_q8_0(
    uint64_t stream, const DsMat* src, uint64_t dst_qs, uint64_t dst_scales
) {
    if (src == nullptr || dst_qs == 0u || dst_scales == 0u) return DS_BAD;
    const DsMat s = *src;
    if (!ds_mat_ok(s) || (s.n_cols % 32u) != 0u) return DS_BAD;
    const uint64_t n_blocks = static_cast<uint64_t>(s.n_rows) * (s.n_cols / 32u);
    if (n_blocks == 0u) return 0;
    const uint64_t grid = (n_blocks + 255u) / 256u;
    return static_cast<int32_t>(loopy_launch_pdl_if(
        false, ds_mat_to_q8_0_kernel, dim3(static_cast<uint32_t>(grid)), dim3(256), 0u,
        reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream)),
        s, ds_p<uint8_t>(dst_qs), ds_p<uint16_t>(dst_scales), n_blocks
    ));
}
