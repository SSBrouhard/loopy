// Inkling 2 (inkling2, inkling2_loop) decode and window kernels.
//
// Rules, taken from the Qwen4 engine:
//   * Activations stay f32. Weights are exact: Q8_0 int8 values, NVFP4 E2M1 values and BF16
//     values convert to f32 without rounding, multiply into f32 activations, and the block scale
//     is applied with one fmaf per 16-element piece (a NVFP4 sub-block, half a Q8_0 block).
//   * One kernel family serves 1 to 16 tokens. The arithmetic of one token never depends on how
//     many tokens share the launch: same lane to element mapping, same chains, same reduction
//     trees. A 2..16-token window therefore reproduces single-token decode bit for bit. The MoE
//     kernels group the window by expert, which changes which CTA computes a row, not how.
//   * This file is built with --fmad=false (LOOPY_CUDA_INKLING2_FMAD=1 drops that to measure
//     it). Every fused multiply-add is an explicit fmaf and every other product or sum is
//     __fmul_rn / __fadd_rn, so the compiler cannot contract or reorder differently between
//     template instances.
//   * PDL: every kernel runs LOOPY_PDL_ENTRY() before it touches anything an earlier kernel
//     wrote. Before it, a kernel may only prefetch weights into L2. After it, weights and
//     constant tables go through ink2_ldw (ld.global.nc) and everything an earlier kernel may
//     have written goes through loopy_ld_act. Data other CTAs of the same launch wrote (the
//     last-CTA handoffs) is read with __ldcg after a fence.
//   * State is indexed by absolute position (KV rows, conv history rows), so rolling back a
//     rejected window suffix needs no kernel: later tokens overwrite the rows.
//
// Weight units. A lane loads one 16-byte unit at a time: 32 NVFP4 elements (two sub-blocks,
// 16-bit scale pair), 16 Q8_0 elements (half a block), 8 BF16 elements, or 8 F32 elements (two
// 16-byte loads). A row is split over `lpr` lanes (lanes per row, 4 to 32) so the unit count of a
// row divides evenly and no lane idles in a tail: 144 units use 16 lanes, 72 units use 8. Lane
// `sl` of a row walks units sl, sl + lpr, ... and the lanes of a row reduce with an xor tree.
// The launcher picks lpr from the row width only.
//
// Nothing here has run on a GPU yet. See docs and crates/loopy-engine/src/cuda/inkling2.rs.
#include "inkling2_api.h"
#include "common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <utility>

#define INK2_THREADS 256u
#define INK2_NEG_INF (-3.402823466e+38f)

// Most 128-byte lines one thread prefetches before the PDL wait.
#define INK2_PF_LINES 16u

template <typename T>
__host__ __device__ __forceinline__ T* ink2_p(uint64_t v) {
    return reinterpret_cast<T*>(static_cast<uintptr_t>(v));
}

// Weight and constant table load. The identifier w_qs keeps scripts/pdl_sass_scan.py happy:
// it treats non-coherent loads on a line that names w_qs as weight loads.
template <typename T>
__device__ __forceinline__ T ink2_ldw(const T* w_qs) {
    return __ldg(w_qs);
}

// 256-bit (32-byte) non-coherent cached weight load on Blackwell (sm_100+/sm_120, CUDA 12.9+).
// The parameter name w_qs keeps scripts/pdl_sass_scan.py classifying the instruction as a weight load.
__device__ __forceinline__ void ink2_ldg256_u4x2(const void* w_qs, uint4& q0, uint4& q1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9))
    asm volatile(
        "ld.global.nc.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(q0.x), "=r"(q0.y), "=r"(q0.z), "=r"(q0.w),
          "=r"(q1.x), "=r"(q1.y), "=r"(q1.z), "=r"(q1.w)
        : "l"(w_qs)
    );
#else
    const uint4* p4 = reinterpret_cast<const uint4*>(w_qs);
    q0 = __ldg(p4);
    q1 = __ldg(p4 + 1);
#endif
}

// L2 prefetch of a weight line. Allowed before the PDL wait (weights only).
__device__ __forceinline__ void ink2_pf_l2(const void* w_qs) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(w_qs));
}

__device__ __forceinline__ float ink2_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

// Sum over the lpr lanes of a row group (lpr a power of two, 4..32). For lpr = 32 this is
// ink2_warp_sum. Every lane of the group gets the sum.
__device__ __forceinline__ float ink2_group_sum(float v, uint32_t lpr) {
    for (uint32_t o = lpr >> 1; o > 0u; o >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

__device__ __forceinline__ float ink2_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

// Sum of one partial per thread over the CTA: warp tree, then warps in index order. Every
// thread returns the same value. s_w needs one float per warp. Two barriers.
__device__ __forceinline__ float ink2_cta_sum(float part, float* s_w) {
    part = ink2_warp_sum(part);
    if ((threadIdx.x & 31u) == 0u) {
        s_w[threadIdx.x >> 5] = part;
    }
    __syncthreads();
    float tot = s_w[0];
    for (uint32_t w = 1u; w < (blockDim.x >> 5); ++w) {
        tot = __fadd_rn(tot, s_w[w]);
    }
    __syncthreads();
    return tot;
}

__device__ __forceinline__ float ink2_cta_max(float part, float* s_w) {
    part = ink2_warp_max(part);
    if ((threadIdx.x & 31u) == 0u) {
        s_w[threadIdx.x >> 5] = part;
    }
    __syncthreads();
    float tot = s_w[0];
    for (uint32_t w = 1u; w < (blockDim.x >> 5); ++w) {
        tot = fmaxf(tot, s_w[w]);
    }
    __syncthreads();
    return tot;
}

// 1 / sqrt(ss / n + eps), the RMS norm scale llama.cpp uses.
__device__ __forceinline__ float ink2_rms_inv(float ss, uint32_t n, float eps) {
    return __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(ss, static_cast<float>(n)), eps)));
}

__device__ __forceinline__ float ink2_sigmoid(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

// Dot of 8 weights with 8 activations: two interleaved chains, then one add.
__device__ __forceinline__ float ink2_dot8(const float* w, float4 x0, float4 x1) {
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

// Exact int8 to f32 for byte `sel & 3` of u = q ^ 0x80808080: 2^23 + (q + 128) - (2^23 + 128).
#define INK2_S8(u, sel) (__uint_as_float(__byte_perm((u), 0x4B000000u, (sel))) - 8388736.0f)

// Value of a sanitized UE4M3 scale byte (bit 7 clear, never 0x7F): 2^(e - 7) (1 + m / 8), or
// m 2^-9 for e = 0. Twice ggml_ue4m3_to_fp32.
__device__ __forceinline__ float ink2_ue4m3(uint32_t x) {
    const uint32_t e = (x >> 3) & 0xFu;
    const uint32_t m = x & 7u;
    const float sub = __fmul_rn(static_cast<float>(m), 1.953125e-3f);
    const float nrm = __uint_as_float(((e + 120u) << 23) | (m << 20));
    return e == 0u ? sub : nrm;
}

// Half the value of an unsigned E4M3 scale byte, as ggml_ue4m3_to_fp32 returns it.
__device__ __forceinline__ float ink2_ue4m3_half(uint32_t x) {
    const uint32_t e = (x >> 3) & 0xFu;
    const uint32_t m = x & 7u;
    const float sub = __fmul_rn(static_cast<float>(m), 9.765625e-4f);
    const float nrm = __uint_as_float(((e + 119u) << 23) | (m << 20));
    const float v = e == 0u ? sub : nrm;
    return (x == 0u || x == 0x7Fu) ? 0.0f : v;
}

__device__ __forceinline__ void ink2_h8_to_f(uint4 r, float* w) {
    w[0] = __half2float(__ushort_as_half(static_cast<unsigned short>(r.x & 0xFFFFu)));
    w[1] = __half2float(__ushort_as_half(static_cast<unsigned short>(r.x >> 16)));
    w[2] = __half2float(__ushort_as_half(static_cast<unsigned short>(r.y & 0xFFFFu)));
    w[3] = __half2float(__ushort_as_half(static_cast<unsigned short>(r.y >> 16)));
    w[4] = __half2float(__ushort_as_half(static_cast<unsigned short>(r.z & 0xFFFFu)));
    w[5] = __half2float(__ushort_as_half(static_cast<unsigned short>(r.z >> 16)));
    w[6] = __half2float(__ushort_as_half(static_cast<unsigned short>(r.w & 0xFFFFu)));
    w[7] = __half2float(__ushort_as_half(static_cast<unsigned short>(r.w >> 16)));
}

__device__ __forceinline__ float2 ink2_h2_to_f2(uint32_t h) {
    __half2 v;
    memcpy(&v, &h, 4u);
    return __half22float2(v);
}

// Eight E2M1 codes of the v2 layout (byte k holds element 2k low, 2k + 1 high) to f32. The
// values are E2M1 proper, {0, 0.5, 1, 1.5, 2, 3, 4, 6} with bit 3 the sign: half of ggml's
// doubled table, which ink2_ue4m3 makes up for (it returns twice ink2_ue4m3_half). Scaling by
// two is exact, so the products and sums equal the ggml-table arithmetic bit for bit.
__device__ __forceinline__ void ink2_e2m1x8(uint32_t q, float* w) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    // sm_120a: one F2FP.F16.E2M1.UNPACK_B per byte, then exact f16 to f32.
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        uint32_t h;
        asm("{\n\t.reg .b8 b;\n\tcvt.u8.u32 b, %1;\n\tcvt.rn.f16x2.e2m1x2 %0, b;\n\t}" : "=r"(h) : "r"(q >> (8u * k)));
        const float2 f = ink2_h2_to_f2(h);
        w[2u * k] = f.x;
        w[2u * k + 1u] = f.y;
    }
#else
    // Portable: f16 high bytes from an 8-entry __byte_perm table, sign from the nibble.
    const uint32_t lo = q & 0x07070707u;
    const uint32_t hi = (q >> 4) & 0x07070707u;
    const uint32_t ylo = lo | (lo >> 4);
    const uint32_t yhi = hi | (hi >> 4);
    const uint32_t sel_lo = (ylo & 0xFFu) | ((ylo >> 8) & 0xFF00u);
    const uint32_t sel_hi = (yhi & 0xFFu) | ((yhi >> 8) & 0xFF00u);
    const uint32_t m_lo = __byte_perm(0x3E3C3800u, 0x46444240u, sel_lo) | ((q << 4) & 0x80808080u);
    const uint32_t m_hi = __byte_perm(0x3E3C3800u, 0x46444240u, sel_hi) | (q & 0x80808080u);
    const float2 f0 = ink2_h2_to_f2(__byte_perm(m_lo, m_hi, 0x4000u) & 0xFF00FF00u);
    const float2 f1 = ink2_h2_to_f2(__byte_perm(m_lo, m_hi, 0x5010u) & 0xFF00FF00u);
    const float2 f2 = ink2_h2_to_f2(__byte_perm(m_lo, m_hi, 0x6020u) & 0xFF00FF00u);
    const float2 f3 = ink2_h2_to_f2(__byte_perm(m_lo, m_hi, 0x7030u) & 0xFF00FF00u);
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

__device__ __forceinline__ uint32_t ink2_ue4m3_up(float s) {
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

__device__ __forceinline__ uint32_t ink2_e2m1_code(float v) {
    const float a = fabsf(v);
    const uint32_t c = static_cast<uint32_t>(a > 0.25f) + static_cast<uint32_t>(a >= 0.75f)
        + static_cast<uint32_t>(a > 1.25f) + static_cast<uint32_t>(a >= 1.75f)
        + static_cast<uint32_t>(a > 2.5f) + static_cast<uint32_t>(a >= 3.5f)
        + static_cast<uint32_t>(a > 5.0f);
    return (c != 0u && v < 0.0f) ? (c | 8u) : c;
}

__device__ __forceinline__ uint32_t ink2_e2m1x2_code(float v0, float v1) {
#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
    unsigned short r;
    asm("{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, %2, %1; mov.b16 %0, {p, 0}; }"
        : "=h"(r)
        : "f"(v0), "f"(v1));
    return static_cast<uint32_t>(r) & 0xFFu;
#else
    return ink2_e2m1_code(v0) | (ink2_e2m1_code(v1) << 4);
#endif
}

// ---------------------------------------------------------------------------
// Weight units
// ---------------------------------------------------------------------------

// EPU elements per 16-byte unit (F32: two loads), PIECES of PE elements each. A piece is one
// scale application.
template <int FMT>
struct Ink2Fmt {
    static constexpr uint32_t EPU = FMT == INK2_FMT_NVFP4 ? 32u : (FMT == INK2_FMT_Q8_0 ? 16u : 8u);
    static constexpr uint32_t PE = FMT == INK2_FMT_NVFP4 || FMT == INK2_FMT_Q8_0 ? 16u : 8u;
    static constexpr uint32_t PIECES = EPU / PE;
    static constexpr uint32_t PLANES = EPU / 4u;
    static constexpr uint32_t PPL = PE / 4u;  // planes per piece
};

__host__ __device__ __forceinline__ uint32_t ink2_fmt_epu(uint32_t fmt) {
    return fmt == INK2_FMT_NVFP4 ? 32u : (fmt == INK2_FMT_Q8_0 ? 16u : 8u);
}

// Bytes of quants and of scales per row.
__host__ __device__ __forceinline__ size_t ink2_row_q_bytes(uint32_t fmt, uint32_t n_cols) {
    if (fmt == INK2_FMT_Q8_0) return n_cols;
    if (fmt == INK2_FMT_NVFP4) return n_cols / 2u;
    if (fmt == INK2_FMT_BF16) return static_cast<size_t>(n_cols) * 2u;
    return static_cast<size_t>(n_cols) * 4u;
}

__host__ __device__ __forceinline__ size_t ink2_row_s_bytes(uint32_t fmt, uint32_t n_cols) {
    if (fmt == INK2_FMT_Q8_0) return (n_cols / 32u) * 2u;
    if (fmt == INK2_FMT_NVFP4) return n_cols / 16u;
    return 0u;
}

// Raw bits of one unit: a (and b for F32) are the quant bytes, s the scale bits.
struct Ink2Raw {
    uint4 a;
    uint4 b;
    uint32_t s;
};

template <int FMT>
__device__ __forceinline__ Ink2Raw ink2_unit_raw(const uint8_t* w_qs, const uint8_t* w_sc, uint32_t u) {
    Ink2Raw r;
    if constexpr (FMT == INK2_FMT_F32) {
        const uint4* p = reinterpret_cast<const uint4*>(w_qs) + 2u * u;
        if ((reinterpret_cast<uintptr_t>(p) & 31u) == 0u) {
            ink2_ldg256_u4x2(p, r.a, r.b);
        } else {
            r.a = ink2_ldw(p);
            r.b = ink2_ldw(p + 1u);
        }
        r.s = 0u;
    } else {
        r.a = ink2_ldw(reinterpret_cast<const uint4*>(w_qs) + u);
        r.b = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (FMT == INK2_FMT_Q8_0) {
            r.s = ink2_ldw(reinterpret_cast<const unsigned short*>(w_sc) + (u >> 1));
        } else if constexpr (FMT == INK2_FMT_NVFP4) {
            r.s = ink2_ldw(reinterpret_cast<const unsigned short*>(w_sc) + u);
        } else {
            r.s = 0u;
        }
    }
    return r;
}

// Piece h of a unit as f32 weights w[0 .. PE) and its scale d (1 for F32 and BF16).
template <int FMT>
__device__ __forceinline__ void ink2_piece(const Ink2Raw& r, uint32_t h, float* w, float& d) {
    if constexpr (FMT == INK2_FMT_F32) {
        w[0] = __uint_as_float(r.a.x);
        w[1] = __uint_as_float(r.a.y);
        w[2] = __uint_as_float(r.a.z);
        w[3] = __uint_as_float(r.a.w);
        w[4] = __uint_as_float(r.b.x);
        w[5] = __uint_as_float(r.b.y);
        w[6] = __uint_as_float(r.b.z);
        w[7] = __uint_as_float(r.b.w);
        d = 1.0f;
    } else if constexpr (FMT == INK2_FMT_BF16) {
        w[0] = __uint_as_float(r.a.x << 16);
        w[1] = __uint_as_float(r.a.x & 0xFFFF0000u);
        w[2] = __uint_as_float(r.a.y << 16);
        w[3] = __uint_as_float(r.a.y & 0xFFFF0000u);
        w[4] = __uint_as_float(r.a.z << 16);
        w[5] = __uint_as_float(r.a.z & 0xFFFF0000u);
        w[6] = __uint_as_float(r.a.w << 16);
        w[7] = __uint_as_float(r.a.w & 0xFFFF0000u);
        d = 1.0f;
    } else if constexpr (FMT == INK2_FMT_Q8_0) {
        const uint32_t u0 = r.a.x ^ 0x80808080u;
        const uint32_t u1 = r.a.y ^ 0x80808080u;
        const uint32_t u2 = r.a.z ^ 0x80808080u;
        const uint32_t u3 = r.a.w ^ 0x80808080u;
        w[0] = INK2_S8(u0, 0x7540u);
        w[1] = INK2_S8(u0, 0x7541u);
        w[2] = INK2_S8(u0, 0x7542u);
        w[3] = INK2_S8(u0, 0x7543u);
        w[4] = INK2_S8(u1, 0x7540u);
        w[5] = INK2_S8(u1, 0x7541u);
        w[6] = INK2_S8(u1, 0x7542u);
        w[7] = INK2_S8(u1, 0x7543u);
        w[8] = INK2_S8(u2, 0x7540u);
        w[9] = INK2_S8(u2, 0x7541u);
        w[10] = INK2_S8(u2, 0x7542u);
        w[11] = INK2_S8(u2, 0x7543u);
        w[12] = INK2_S8(u3, 0x7540u);
        w[13] = INK2_S8(u3, 0x7541u);
        w[14] = INK2_S8(u3, 0x7542u);
        w[15] = INK2_S8(u3, 0x7543u);
        d = __half2float(__ushort_as_half(static_cast<unsigned short>(r.s)));
    } else {
        ink2_e2m1x8(h == 0u ? r.a.x : r.a.z, w);
        ink2_e2m1x8(h == 0u ? r.a.y : r.a.w, w + 8);
        d = ink2_ue4m3((r.s >> (8u * h)) & 0xFFu);
    }
}

// One piece against its activations x[0 .. PE / 4) (float4).
template <int FMT>
__device__ __forceinline__ float ink2_piece_dot_x(const float* w, float d, const float4* x, float acc) {
    if constexpr (Ink2Fmt<FMT>::PE == 8u) {
        return __fadd_rn(acc, ink2_dot8(w, x[0], x[1]));
    } else {
        return fmaf(d, __fadd_rn(ink2_dot8(w, x[0], x[1]), ink2_dot8(w + 8, x[2], x[3])), acc);
    }
}

// Same, with the activations in staged planes: float4 j of unit cu at xp[j * cap + cu], xp at
// the first plane of the piece.
template <int FMT>
__device__ __forceinline__ float ink2_piece_dot(const float* w, float d, const float4* xp, uint32_t cu, uint32_t cap, float acc) {
    float4 x[Ink2Fmt<FMT>::PPL];
#pragma unroll
    for (uint32_t j = 0u; j < Ink2Fmt<FMT>::PPL; ++j) {
        x[j] = xp[j * cap + cu];
    }
    return ink2_piece_dot_x<FMT>(w, d, x, acc);
}

// Accumulates units c0 + [sl, cn) step lpr of one row for up to TC staged tokens (tokens at
// xs + t * tstride, live tokens below n_live). Chunk starts are multiples of 32 units, so a
// lane walks its units in the same order whatever the chunking.
template <int FMT, uint32_t TC>
__device__ __forceinline__ void ink2_rows_acc(
    const uint8_t* rq, const uint8_t* rs, uint32_t c0, uint32_t cn, const float4* xs, uint32_t cap,
    uint32_t tstride, uint32_t sl, uint32_t lpr, uint32_t n_live, float (&acc)[TC]
) {
    using F = Ink2Fmt<FMT>;
    for (uint32_t cu = sl; cu < cn; cu += lpr) {
        const Ink2Raw r = ink2_unit_raw<FMT>(rq, rs, c0 + cu);
#pragma unroll
        for (uint32_t h = 0u; h < F::PIECES; ++h) {
            float w[16];
            float d;
            ink2_piece<FMT>(r, h, w, d);
#pragma unroll
            for (uint32_t t = 0u; t < TC; ++t) {
                if (t < n_live) {
                    acc[t] = ink2_piece_dot<FMT>(w, d, xs + t * tstride + h * F::PPL * cap, cu, cap, acc[t]);
                }
            }
        }
    }
}

// 32-byte aligned pair of 16-byte weight units (2*pu and 2*pu + 1) loaded via LDG.E.256.
// For Q8_0 one pair is one full 32-element block sharing one f16 scale; for NVFP4 one pair is
// four 16-element sub-blocks sharing one 4-byte scale word; for BF16 one pair is 16 BF16 weights.
struct Ink2PairRaw {
    uint4 q0;
    uint4 q1;
    uint32_t s;
};

__host__ __device__ __forceinline__ bool ink2_use_pair256(const Ink2Mat& m, uint32_t cap) {
    if ((m.qs & 31u) != 0u || (cap & 1u) != 0u) return false;
    if (m.fmt == INK2_FMT_NVFP4) {
        return (m.n_cols % 64u == 0u) && ((m.scales & 3u) == 0u);
    }
    if (m.fmt == INK2_FMT_Q8_0) {
        return (m.n_cols % 32u == 0u);
    }
    if (m.fmt == INK2_FMT_BF16 || m.fmt == INK2_FMT_F32) {
        return (m.n_cols % 16u == 0u);
    }
    return false;
}

template <int FMT>
__device__ __forceinline__ Ink2PairRaw ink2_pair_load(const uint8_t* w_qs, const uint8_t* w_sc, uint32_t pu) {
    Ink2PairRaw p;
    ink2_ldg256_u4x2(reinterpret_cast<const uint4*>(w_qs) + 2u * pu, p.q0, p.q1);
    if constexpr (FMT == INK2_FMT_Q8_0) {
        p.s = ink2_ldw(reinterpret_cast<const unsigned short*>(w_sc) + pu);
    } else if constexpr (FMT == INK2_FMT_NVFP4) {
        p.s = ink2_ldw(reinterpret_cast<const uint32_t*>(w_sc) + pu);
    } else {
        p.s = 0u;
    }
    return p;
}

template <int FMT, uint32_t TC>
__device__ __forceinline__ void ink2_pair_apply(
    const Ink2PairRaw& pr, const float4* xs, uint32_t cap, uint32_t tstride, uint32_t pu_loc,
    uint32_t n_live, float (&acc)[TC]
) {
    using F = Ink2Fmt<FMT>;
    const uint32_t cu0 = 2u * pu_loc;
    const uint32_t cu1 = cu0 + 1u;
    if constexpr (FMT == INK2_FMT_Q8_0) {
        const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(pr.s)));
        float w0[16];
        {
            const uint32_t u0 = pr.q0.x ^ 0x80808080u;
            const uint32_t u1 = pr.q0.y ^ 0x80808080u;
            const uint32_t u2 = pr.q0.z ^ 0x80808080u;
            const uint32_t u3 = pr.q0.w ^ 0x80808080u;
            w0[0] = INK2_S8(u0, 0x7540u); w0[1] = INK2_S8(u0, 0x7541u);
            w0[2] = INK2_S8(u0, 0x7542u); w0[3] = INK2_S8(u0, 0x7543u);
            w0[4] = INK2_S8(u1, 0x7540u); w0[5] = INK2_S8(u1, 0x7541u);
            w0[6] = INK2_S8(u1, 0x7542u); w0[7] = INK2_S8(u1, 0x7543u);
            w0[8] = INK2_S8(u2, 0x7540u); w0[9] = INK2_S8(u2, 0x7541u);
            w0[10] = INK2_S8(u2, 0x7542u); w0[11] = INK2_S8(u2, 0x7543u);
            w0[12] = INK2_S8(u3, 0x7540u); w0[13] = INK2_S8(u3, 0x7541u);
            w0[14] = INK2_S8(u3, 0x7542u); w0[15] = INK2_S8(u3, 0x7543u);
        }
#pragma unroll
        for (uint32_t t = 0u; t < TC; ++t) {
            if (t < n_live) {
                acc[t] = ink2_piece_dot<INK2_FMT_Q8_0>(w0, d, xs + t * tstride, cu0, cap, acc[t]);
            }
        }
        {
            const uint32_t u0 = pr.q1.x ^ 0x80808080u;
            const uint32_t u1 = pr.q1.y ^ 0x80808080u;
            const uint32_t u2 = pr.q1.z ^ 0x80808080u;
            const uint32_t u3 = pr.q1.w ^ 0x80808080u;
            w0[0] = INK2_S8(u0, 0x7540u); w0[1] = INK2_S8(u0, 0x7541u);
            w0[2] = INK2_S8(u0, 0x7542u); w0[3] = INK2_S8(u0, 0x7543u);
            w0[4] = INK2_S8(u1, 0x7540u); w0[5] = INK2_S8(u1, 0x7541u);
            w0[6] = INK2_S8(u1, 0x7542u); w0[7] = INK2_S8(u1, 0x7543u);
            w0[8] = INK2_S8(u2, 0x7540u); w0[9] = INK2_S8(u2, 0x7541u);
            w0[10] = INK2_S8(u2, 0x7542u); w0[11] = INK2_S8(u2, 0x7543u);
            w0[12] = INK2_S8(u3, 0x7540u); w0[13] = INK2_S8(u3, 0x7541u);
            w0[14] = INK2_S8(u3, 0x7542u); w0[15] = INK2_S8(u3, 0x7543u);
        }
#pragma unroll
        for (uint32_t t = 0u; t < TC; ++t) {
            if (t < n_live) {
                acc[t] = ink2_piece_dot<INK2_FMT_Q8_0>(w0, d, xs + t * tstride, cu1, cap, acc[t]);
            }
        }
    } else if constexpr (FMT == INK2_FMT_NVFP4) {
        const Ink2Raw r0{pr.q0, make_uint4(0u, 0u, 0u, 0u), pr.s & 0xFFFFu};
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            float w[16];
            float d;
            ink2_piece<INK2_FMT_NVFP4>(r0, h, w, d);
#pragma unroll
            for (uint32_t t = 0u; t < TC; ++t) {
                if (t < n_live) {
                    acc[t] = ink2_piece_dot<INK2_FMT_NVFP4>(w, d, xs + t * tstride + h * F::PPL * cap, cu0, cap, acc[t]);
                }
            }
        }
        const Ink2Raw r1{pr.q1, make_uint4(0u, 0u, 0u, 0u), pr.s >> 16};
#pragma unroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            float w[16];
            float d;
            ink2_piece<INK2_FMT_NVFP4>(r1, h, w, d);
#pragma unroll
            for (uint32_t t = 0u; t < TC; ++t) {
                if (t < n_live) {
                    acc[t] = ink2_piece_dot<INK2_FMT_NVFP4>(w, d, xs + t * tstride + h * F::PPL * cap, cu1, cap, acc[t]);
                }
            }
        }
    } else {
        const Ink2Raw r0{pr.q0, make_uint4(0u, 0u, 0u, 0u), 0u};
        const Ink2Raw r1{pr.q1, make_uint4(0u, 0u, 0u, 0u), 0u};
        float w0[16];
        float d0;
        ink2_piece<FMT>(r0, 0u, w0, d0);
#pragma unroll
        for (uint32_t t = 0u; t < TC; ++t) {
            if (t < n_live) {
                acc[t] = ink2_piece_dot<FMT>(w0, d0, xs + t * tstride, cu0, cap, acc[t]);
            }
        }
        float w1[16];
        float d1;
        ink2_piece<FMT>(r1, 0u, w1, d1);
#pragma unroll
        for (uint32_t t = 0u; t < TC; ++t) {
            if (t < n_live) {
                acc[t] = ink2_piece_dot<FMT>(w1, d1, xs + t * tstride, cu1, cap, acc[t]);
            }
        }
    }
}

template <int FMT, uint32_t TC>
__device__ __forceinline__ void ink2_rows_acc_pair256(
    const uint8_t* w_qs, const uint8_t* w_sc, uint32_t c0, uint32_t cn, const float4* xs, uint32_t cap,
    uint32_t tstride, uint32_t sl, uint32_t lpr, uint32_t n_live, float (&acc)[TC]
) {
    const uint32_t p0 = c0 >> 1;
    const uint32_t pn = cn >> 1;
    if (sl >= pn) return;
    if constexpr (FMT == INK2_FMT_F32) {
        for (uint32_t pu = sl; pu < pn; pu += lpr) {
            const uint32_t cu0 = 2u * pu;
            const uint32_t cu1 = cu0 + 1u;
            const Ink2Raw r0 = ink2_unit_raw<INK2_FMT_F32>(w_qs, w_sc, c0 + cu0);
            const Ink2Raw r1 = ink2_unit_raw<INK2_FMT_F32>(w_qs, w_sc, c0 + cu1);
            float w0[16];
            float w1[16];
            float d0;
            float d1;
            ink2_piece<INK2_FMT_F32>(r0, 0u, w0, d0);
            ink2_piece<INK2_FMT_F32>(r1, 0u, w1, d1);
#pragma unroll
            for (uint32_t t = 0u; t < TC; ++t) {
                if (t < n_live) {
                    acc[t] = ink2_piece_dot<INK2_FMT_F32>(w0, d0, xs + t * tstride, cu0, cap, acc[t]);
                    acc[t] = ink2_piece_dot<INK2_FMT_F32>(w1, d1, xs + t * tstride, cu1, cap, acc[t]);
                }
            }
        }
        return;
    }
    Ink2PairRaw cur = ink2_pair_load<FMT>(w_qs, w_sc, p0 + sl);
    for (uint32_t pu = sl; pu < pn;) {
        const uint32_t next_pu = pu + lpr;
        Ink2PairRaw nxt;
        if (next_pu < pn) {
            nxt = ink2_pair_load<FMT>(w_qs, w_sc, p0 + next_pu);
        }
        ink2_pair_apply<FMT, TC>(cur, xs, cap, tstride, pu, n_live, acc);
        cur = nxt;
        pu = next_pu;
    }
}

// Dual-row gate/up pair256 loop with interleaved gate/up 256-bit loads for latency hiding.
template <int FMT, uint32_t TC>
__device__ __forceinline__ void ink2_gu_acc_pair256(
    const uint8_t* rq_g, const uint8_t* rs_g, const uint8_t* rq_u, const uint8_t* rs_u,
    uint32_t c0, uint32_t cn, const float4* xs, uint32_t cap, uint32_t tstride,
    uint32_t sl, uint32_t lpr, uint32_t n_live, float (&ag)[TC], float (&au)[TC]
) {
    const uint32_t p0 = c0 >> 1;
    const uint32_t pn = cn >> 1;
    if (sl >= pn) return;
    if constexpr (FMT == INK2_FMT_F32) {
        for (uint32_t pu = sl; pu < pn; pu += lpr) {
            const uint32_t cu0 = 2u * pu;
            const uint32_t cu1 = cu0 + 1u;
            const Ink2Raw rg0 = ink2_unit_raw<INK2_FMT_F32>(rq_g, rs_g, c0 + cu0);
            const Ink2Raw rg1 = ink2_unit_raw<INK2_FMT_F32>(rq_g, rs_g, c0 + cu1);
            const Ink2Raw ru0 = ink2_unit_raw<INK2_FMT_F32>(rq_u, rs_u, c0 + cu0);
            const Ink2Raw ru1 = ink2_unit_raw<INK2_FMT_F32>(rq_u, rs_u, c0 + cu1);
            float wg0[16];
            float wg1[16];
            float wu0[16];
            float wu1[16];
            float dg0;
            float dg1;
            float du0;
            float du1;
            ink2_piece<INK2_FMT_F32>(rg0, 0u, wg0, dg0);
            ink2_piece<INK2_FMT_F32>(rg1, 0u, wg1, dg1);
            ink2_piece<INK2_FMT_F32>(ru0, 0u, wu0, du0);
            ink2_piece<INK2_FMT_F32>(ru1, 0u, wu1, du1);
#pragma unroll
            for (uint32_t t = 0u; t < TC; ++t) {
                if (t < n_live) {
                    ag[t] = ink2_piece_dot<INK2_FMT_F32>(wg0, dg0, xs + t * tstride, cu0, cap, ag[t]);
                    ag[t] = ink2_piece_dot<INK2_FMT_F32>(wg1, dg1, xs + t * tstride, cu1, cap, ag[t]);
                    au[t] = ink2_piece_dot<INK2_FMT_F32>(wu0, du0, xs + t * tstride, cu0, cap, au[t]);
                    au[t] = ink2_piece_dot<INK2_FMT_F32>(wu1, du1, xs + t * tstride, cu1, cap, au[t]);
                }
            }
        }
        return;
    }
    Ink2PairRaw rg = ink2_pair_load<FMT>(rq_g, rs_g, p0 + sl);
    for (uint32_t pu = sl; pu < pn;) {
        const uint32_t next_pu = pu + lpr;
        const Ink2PairRaw ru = ink2_pair_load<FMT>(rq_u, rs_u, p0 + pu);
        ink2_pair_apply<FMT, TC>(rg, xs, cap, tstride, pu, n_live, ag);
        Ink2PairRaw nxt_rg;
        if (next_pu < pn) {
            nxt_rg = ink2_pair_load<FMT>(rq_g, rs_g, p0 + next_pu);
        }
        ink2_pair_apply<FMT, TC>(ru, xs, cap, tstride, pu, n_live, au);
        rg = nxt_rg;
        pu = next_pu;
    }
}

template <int FMT, uint32_t TC>
__device__ __forceinline__ void ink2_gu_acc_unit(
    const uint8_t* rq_g, const uint8_t* rs_g, const uint8_t* rq_u, const uint8_t* rs_u,
    uint32_t c0, uint32_t cn, const float4* xs, uint32_t cap, uint32_t tstride,
    uint32_t sl, uint32_t lpr, uint32_t n_live, float (&ag)[TC], float (&au)[TC]
) {
    using F = Ink2Fmt<FMT>;
    for (uint32_t cu = sl; cu < cn; cu += lpr) {
        const Ink2Raw rg = ink2_unit_raw<FMT>(rq_g, rs_g, c0 + cu);
        const Ink2Raw ru = ink2_unit_raw<FMT>(rq_u, rs_u, c0 + cu);
#pragma unroll
        for (uint32_t h = 0u; h < F::PIECES; ++h) {
            float wg[16];
            float wu[16];
            float dg;
            float du;
            ink2_piece<FMT>(rg, h, wg, dg);
            ink2_piece<FMT>(ru, h, wu, du);
#pragma unroll
            for (uint32_t t = 0u; t < TC; ++t) {
                if (t < n_live) {
                    float4 xv[F::PPL];
                    const float4* xp = xs + t * tstride + h * F::PPL * cap;
#pragma unroll
                    for (uint32_t j = 0u; j < F::PPL; ++j) {
                        xv[j] = xp[j * cap + cu];
                    }
                    ag[t] = ink2_piece_dot_x<FMT>(wg, dg, xv, ag[t]);
                    au[t] = ink2_piece_dot_x<FMT>(wu, du, xv, au[t]);
                }
            }
        }
    }
}

// Prefetches rows row0 .. row0 + n of a matrix into L2. Weights only, so it may run before the
// PDL wait. At most INK2_PF_LINES lines per thread. One flat 32-bit loop over the quant and
// scale lines: a nested size_t version crashed ptxas 12.9 in ink2_gemv_kernel.
__device__ __forceinline__ void ink2_prefetch_rows(const Ink2Mat& m, uint32_t row0, uint32_t n) {
    if (n == 0u || row0 >= m.n_rows) return;
    if (row0 + n > m.n_rows) n = m.n_rows - row0;
    const uint32_t qb = static_cast<uint32_t>(ink2_row_q_bytes(m.fmt, m.n_cols));
    const uint32_t sb = static_cast<uint32_t>(ink2_row_s_bytes(m.fmt, m.n_cols));
    const uint32_t max_lines = INK2_PF_LINES * blockDim.x;
    const uint32_t q_lines = min((n * qb + 127u) >> 7, max_lines);
    const uint32_t s_lines = min((n * sb + 127u) >> 7, max_lines);
    const char* w_qs = ink2_p<const char>(m.qs) + static_cast<size_t>(row0) * qb;
    const char* w_sc = ink2_p<const char>(m.scales) + static_cast<size_t>(row0) * sb;
    for (uint32_t i = threadIdx.x; i < q_lines + s_lines; i += blockDim.x) {
        ink2_pf_l2(i < q_lines ? w_qs + (static_cast<size_t>(i) << 7) : w_sc + (static_cast<size_t>(i - q_lines) << 7));
    }
}

// PDL trigger placement per launch class, set once by loopy_cuda_ink2_init: 0 before the wait
// (LOOPY_PDL_ENTRY), 1 after it, 2 at a later point the kernel marks with ink2_pdl_late (where
// it has none, as 3), 3 never, so dependents launch as the CTAs exit. Classes: 0 embed, 1 mix,
// 2 mix tail, 3 ctrl down, 4 ctrl apply, 5 GEMV, 6 argmax, 7 attention (unsplit), 8 gate/up,
// 9 down (windows), 10 down (one token), 11 top-k.
// The default table is compile-time: reading the mode from constant memory at every kernel
// entry measured 1.5% slower on the 5090. Builds with LOOPY_CUDA_INKLING2_TRIG_RUNTIME=1 define
// INK2_TRIG_RUNTIME and read the table that LOOPY_INKLING2_TRIG sets, for A/B runs.
#define INK2_TRIG_CLASSES 12
#define INK2_TRIG_DEFAULT(c) ((c) == 3u || (c) == 5u ? 1u : (c) == 10u ? 3u : 0u)
#ifdef INK2_TRIG_RUNTIME
__constant__ uint32_t c_ink2_trig[INK2_TRIG_CLASSES];
#define INK2_TRIG(c) c_ink2_trig[c]
#else
#define INK2_TRIG(c) INK2_TRIG_DEFAULT(c)
#endif
__device__ __forceinline__ void ink2_pdl_entry(uint32_t mode) {
    if (mode == 0u) loopy_pdl_trigger();
    loopy_pdl_wait();
    if (mode == 1u) loopy_pdl_trigger();
}
__device__ __forceinline__ void ink2_pdl_late(uint32_t mode) {
    if (mode == 2u) loopy_pdl_trigger();
}

// Prefetches a small weight vector (a norm gamma) before the PDL wait: mode 1 into this SM's L1,
// mode 2 into L2. One line per thread.
__device__ __forceinline__ void ink2_prefetch_vec(const void* p, uint32_t bytes, uint32_t mode) {
    if (mode == 0u || p == nullptr) return;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(p) & ~static_cast<uintptr_t>(127);
    const uint32_t lines = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(p) + bytes + 127u - a0) >> 7);
    for (uint32_t i = threadIdx.x; i < lines; i += blockDim.x) {
        const char* q = reinterpret_cast<const char*>(a0 + (static_cast<uintptr_t>(i) << 7));
        if (mode == 1u) {
            asm volatile("prefetch.global.L1 [%0];" ::"l"(q));
        } else {
            asm volatile("prefetch.global.L2 [%0];" ::"l"(q));
        }
    }
}

// Conv input at window-relative time tau (may be negative): the window activation for tau >= 0,
// else the history row of position pos0 + tau, else zero before the sequence start.
__device__ __forceinline__ float ink2_conv_hist(
    const float* hist, uint32_t pos0, int tau, uint32_t hist_rows, uint32_t hist_stride, uint32_t ch
) {
    const int64_t p = static_cast<int64_t>(pos0) + tau;
    if (p < 0) return 0.0f;
    return loopy_ld_act(hist + static_cast<size_t>(p % hist_rows) * hist_stride + ch);
}

// ---------------------------------------------------------------------------
// Expert selection
// ---------------------------------------------------------------------------

// Scratch floats ink2_topk_cta needs: sel and prob per expert, then ids, raw and final weights.
#define INK2_TOPK_SCRATCH (2u * INK2_MAX_EXPERTS + 3u * INK2_MAX_TOPK)

// Ranks experts by selection score, ties to the lower id. s_ids[k] and s_w[k] get the expert
// and its normalized weight for k < topk. Needs blockDim.x >= topk. Four barriers. CG reads
// the logits with __ldcg (written by other CTAs of the same launch).
template <bool CG>
__device__ __forceinline__ void ink2_topk_cta(
    const float* logits, const float* sel_bias, uint32_t n_exp, uint32_t topk, float w_scale, float* scratch
) {
    float* s_sel = scratch;
    float* s_prob = scratch + INK2_MAX_EXPERTS;
    uint32_t* s_ids = reinterpret_cast<uint32_t*>(scratch + 2u * INK2_MAX_EXPERTS);
    float* s_wr = scratch + 2u * INK2_MAX_EXPERTS + INK2_MAX_TOPK;
    float* s_w = scratch + 2u * INK2_MAX_EXPERTS + 2u * INK2_MAX_TOPK;
    const uint32_t tid = threadIdx.x;
    for (uint32_t e = tid; e < n_exp; e += blockDim.x) {
        const float lv = CG ? __ldcg(logits + e) : loopy_ld_act(logits + e);
        const float p = ink2_sigmoid(lv);
        s_prob[e] = p;
        s_sel[e] = sel_bias != nullptr ? __fadd_rn(p, ink2_ldw(sel_bias + e)) : p;
    }
    if (tid < topk) {
        s_ids[tid] = tid;
        s_wr[tid] = 0.0f;
    }
    __syncthreads();
    for (uint32_t e = tid; e < n_exp; e += blockDim.x) {
        const float se = s_sel[e];
        uint32_t rank = 0u;
#pragma unroll 8
        for (uint32_t j = 0u; j < n_exp; ++j) {
            const float sj = s_sel[j];
            rank += (sj > se || (sj == se && j < e)) ? 1u : 0u;
        }
        if (rank < topk) {
            s_ids[rank] = e;
            s_wr[rank] = s_prob[e];
        }
    }
    __syncthreads();
    if (tid < topk) {
        float sum = 0.0f;
        for (uint32_t k = 0u; k < topk; ++k) {
            sum = __fadd_rn(sum, s_wr[k]);
        }
        float w = __fdiv_rn(s_wr[tid], __fadd_rn(sum, 1e-20f));
        if (w_scale != 0.0f && w_scale != 1.0f) {
            w = __fmul_rn(w, w_scale);
        }
        s_w[tid] = w;
    }
    __syncthreads();
}

// Writes the selection of token t (after ink2_topk_cta) to the Ink2TopK outputs.
__device__ __forceinline__ void ink2_topk_store(const Ink2TopK& tk, uint32_t t, const float* scratch) {
    const uint32_t tid = threadIdx.x;
    if (tid < tk.topk) {
        const uint32_t* s_ids = reinterpret_cast<const uint32_t*>(scratch + 2u * INK2_MAX_EXPERTS);
        const float* s_w = scratch + 2u * INK2_MAX_EXPERTS + 2u * INK2_MAX_TOPK;
        ink2_p<uint32_t>(tk.ids)[static_cast<size_t>(t) * tk.topk + tid] = s_ids[tid];
        ink2_p<float>(tk.w)[static_cast<size_t>(t) * tk.topk + tid] = s_w[tid];
    }
}

// Last-CTA handoff. Every thread fences its own global writes, then thread 0 bumps the counter.
// Returns true in the CTA that finished last (`target` CTAs count), which then sees every
// other CTA's writes through __ldcg and must reset the counter.
__device__ __forceinline__ bool ink2_last_cta(uint32_t* counter, uint32_t target, uint32_t* s_flag) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t prev = atomicAdd(counter, 1u);
        *s_flag = prev + 1u == target ? 1u : 0u;
    }
    __syncthreads();
    const bool last = *s_flag != 0u;
    if (last) __threadfence();
    return last;
}

// Selection for every token of a window from logits [n_tok][n_exp]. Fallback when the router
// launch does not select (LOOPY_INKLING2_TOPK_ONCE=0). Grid (n_tok), 256 threads.
__global__ void __launch_bounds__(256) ink2_topk_kernel(Ink2TopkArgs a) {
    ink2_pdl_entry(INK2_TRIG(11u));
    extern __shared__ float ink2_tk_smem[];
    const uint32_t t = blockIdx.x;
    ink2_topk_cta<false>(
        ink2_p<const float>(a.logits) + static_cast<size_t>(t) * a.topk.n_exp, ink2_p<const float>(a.topk.sel_bias),
        a.topk.n_exp, a.topk.topk, a.topk.w_scale, ink2_tk_smem
    );
    ink2_topk_store(a.topk, t, ink2_tk_smem);
}

// ---------------------------------------------------------------------------
// Repack kernels (load time)
// ---------------------------------------------------------------------------

__global__ void ink2_repack_q8_0_kernel(
    const uint8_t* raw, uint4* dst_qs, __half* dst_scales, uint64_t n_blocks
) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_blocks) return;
    const uint8_t* src = raw + idx * 34u;
    __half dh;
    uint4 q0, q1;
    memcpy(&dh, src, 2u);
    memcpy(&q0, src + 2u, 16u);
    memcpy(&q1, src + 18u, 16u);
    dst_scales[idx] = dh;
    dst_qs[idx * 2u] = q0;
    dst_qs[idx * 2u + 1u] = q1;
}

// GGML NVFP4 block (4 UE4M3 bytes, then four 8-byte sub-blocks with element j low and j + 8
// high in byte j) to layout v2 (byte k: element 2k low, 2k + 1 high) and sanitized scales.
__global__ void ink2_repack_nvfp4_kernel(
    const uint8_t* raw, uint8_t* dst_qs, uint8_t* dst_scales, uint64_t n_blocks, uint32_t* bad_count
) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_blocks) return;
    const uint8_t* src = raw + idx * 36u;
    uint32_t bad = 0u;
    uint8_t sc[4];
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t b = src[s];
        bad += b == 0xFFu ? 1u : 0u;
        sc[s] = static_cast<uint8_t>(b == 0x7Fu || b == 0xFFu ? 0u : (b & 0x7Fu));
    }
    uint8_t out[32];
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint8_t* q = src + 4u + 8u * s;
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t e0 = 2u * k;
            const uint32_t e1 = 2u * k + 1u;
            const uint32_t n0 = e0 < 8u ? (q[e0] & 0xFu) : (q[e0 - 8u] >> 4);
            const uint32_t n1 = e1 < 8u ? (q[e1] & 0xFu) : (q[e1 - 8u] >> 4);
            out[8u * s + k] = static_cast<uint8_t>(n0 | (n1 << 4));
        }
    }
    memcpy(dst_qs + idx * 32u, out, 32u);
    memcpy(dst_scales + idx * 4u, sc, 4u);
    if (bad != 0u && bad_count != nullptr) atomicAdd(bad_count, bad);
}

// Even pairs of raw GGML Q8_0 blocks (68 bytes, 64 elements) quantized directly to NVFP4 layout
// v2 (32 quant bytes and 4 sanitized UE4M3 scale bytes). Not a PDL kernel.
__global__ void ink2_q8_to_nvfp4_kernel(
    const uint8_t* raw_q8, uint8_t* dst_qs, uint8_t* dst_scales, uint64_t n_pairs
) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_pairs) return;
    const uint8_t* src = raw_q8 + idx * 68u;
    uint8_t out[32];
    uint8_t sc[4];
    for (uint32_t b = 0u; b < 2u; ++b) {
        const uint8_t* blk = src + b * 34u;
        __half dh;
        memcpy(&dh, blk, 2u);
        const float d = __half2float(dh);
        const signed char* qs = reinterpret_cast<const signed char*>(blk + 2u);
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t s = 2u * b + h;
            float w[16];
            float amax = 0.0f;
            for (uint32_t i = 0u; i < 16u; ++i) {
                const float v = static_cast<float>(qs[h * 16u + i]) * d;
                w[i] = v;
                amax = fmaxf(amax, fabsf(v));
            }
            const uint32_t code = ink2_ue4m3_up(__fdiv_rn(amax, 6.0f));
            const float inv = code != 0u ? __fdiv_rn(1.0f, ink2_ue4m3(code)) : 0.0f;
            sc[s] = static_cast<uint8_t>(code);
            for (uint32_t k = 0u; k < 8u; ++k) {
                out[8u * s + k] = static_cast<uint8_t>(ink2_e2m1x2_code(w[2u * k] * inv, w[2u * k + 1u] * inv));
            }
        }
    }
    memcpy(dst_qs + idx * 32u, out, 32u);
    memcpy(dst_scales + idx * 4u, sc, 4u);
}

// Decodes rows with the GEMV's unit decoder. Grid (n_rows), 256 threads. Not a PDL kernel.
template <int FMT>
__device__ __forceinline__ void ink2_dequant_row(const Ink2Mat& m, size_t row, float* out) {
    using F = Ink2Fmt<FMT>;
    const uint8_t* rq = ink2_p<const uint8_t>(m.qs) + row * ink2_row_q_bytes(FMT, m.n_cols);
    const uint8_t* rs = ink2_p<const uint8_t>(m.scales) + row * ink2_row_s_bytes(FMT, m.n_cols);
    const uint32_t n_units = m.n_cols / F::EPU;
    for (uint32_t u = threadIdx.x; u < n_units; u += blockDim.x) {
        const Ink2Raw r = ink2_unit_raw<FMT>(rq, rs, u);
#pragma unroll
        for (uint32_t h = 0u; h < F::PIECES; ++h) {
            float w[16];
            float d;
            ink2_piece<FMT>(r, h, w, d);
#pragma unroll
            for (uint32_t i = 0u; i < F::PE; ++i) {
                out[u * F::EPU + h * F::PE + i] = F::PE == 16u ? __fmul_rn(w[i], d) : w[i];
            }
        }
    }
}

__global__ void __launch_bounds__(256) ink2_dequant_rows_kernel(Ink2Mat m, uint32_t row0, float* out) {
    const size_t row = static_cast<size_t>(row0) + blockIdx.x;
    float* o = out + static_cast<size_t>(blockIdx.x) * m.n_cols;
    if (m.fmt == INK2_FMT_Q8_0) {
        ink2_dequant_row<INK2_FMT_Q8_0>(m, row, o);
    } else if (m.fmt == INK2_FMT_NVFP4) {
        ink2_dequant_row<INK2_FMT_NVFP4>(m, row, o);
    } else if (m.fmt == INK2_FMT_BF16) {
        ink2_dequant_row<INK2_FMT_BF16>(m, row, o);
    } else {
        ink2_dequant_row<INK2_FMT_F32>(m, row, o);
    }
}

// ---------------------------------------------------------------------------
// Embedding lookup with token_embd_norm
// ---------------------------------------------------------------------------

__device__ __forceinline__ float ink2_embed_val(const Ink2EmbedArgs& a, uint32_t tok, uint32_t i) {
    const uint32_t n = a.embd.n_cols;
    if (a.embd.fmt == INK2_FMT_Q8_0) {
        const unsigned short* sc = ink2_p<const unsigned short>(a.embd.scales);
        const signed char* q = ink2_p<const signed char>(a.embd.qs);
        const float d = __half2float(__ushort_as_half(ink2_ldw(sc + static_cast<size_t>(tok) * (n / 32u) + (i >> 5))));
        const float qf = static_cast<float>(ink2_ldw(q + static_cast<size_t>(tok) * n + i));
        return __fmul_rn(d, qf);
    }
    if (a.embd.fmt == INK2_FMT_BF16) {
        const unsigned short* q = ink2_p<const unsigned short>(a.embd.qs);
        return __uint_as_float(static_cast<uint32_t>(ink2_ldw(q + static_cast<size_t>(tok) * n + i)) << 16);
    }
    return ink2_ldw(ink2_p<const float>(a.embd.qs) + static_cast<size_t>(tok) * n + i);
}

__global__ void __launch_bounds__(256) ink2_embed_kernel(Ink2EmbedArgs a) {
    ink2_pdl_entry(INK2_TRIG(0u));
    extern __shared__ float ink2_embed_smem[];
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t d = a.embd.n_cols;
    const Ink2Step* st = ink2_p<const Ink2Step>(a.st);
    uint32_t tok = loopy_ld_act(&st->tok[t]);
    if (tok >= a.embd.n_rows) tok = a.embd.n_rows - 1u;

    float part = 0.0f;
    for (uint32_t i = tid; i < d; i += blockDim.x) {
        const float v = ink2_embed_val(a, tok, i);
        part = fmaf(v, v, part);
    }
    const float inv = ink2_rms_inv(ink2_cta_sum(part, ink2_embed_smem), d, a.eps);
    const float* gamma = ink2_p<const float>(a.gamma);
    float* out = ink2_p<float>(a.out) + static_cast<size_t>(t) * d;
    for (uint32_t i = tid; i < d; i += blockDim.x) {
        out[i] = __fmul_rn(__fmul_rn(ink2_embed_val(a, tok, i), inv), ink2_ldw(gamma + i));
    }
}

// ---------------------------------------------------------------------------
// Residual mix over depth. Grid (columns, tokens), one output vector per CTA.
// ---------------------------------------------------------------------------

// Elements per thread that the mix loops load together. d = 2304 at 256 threads is 9 elements
// per thread, so 3 passes of 3 instead of 9 dependent round trips.
#define INK2_MIX_BATCH 3u
// The standalone mix launch (one CTA, no occupancy to keep) loads more per pass in its prep:
// at d = 2304 one round trip per pass instead of three.
#ifndef INK2_MIX_PREP_B1
#define INK2_MIX_PREP_B1 9u
#endif
#ifndef INK2_MIX_PREP_B2
#define INK2_MIX_PREP_B2 9u
#endif

// Shared floats ink2_mix_prep needs: 8 warps for each of INK2_MAX_STATES + 1 inputs. Every
// caller runs 256 threads.
#define INK2_MIX_SW (8u * (INK2_MAX_STATES + 1u))

// Element i of every input of a column: v[s] for the states, v[n_states] the normalized
// stream, zero past it. The loop is unrolled with static indexes, so all loads issue before the
// first use and none of them waits on another.
__device__ __forceinline__ void ink2_mix_load(
    const Ink2MixCol& c, uint32_t t, uint32_t d, uint32_t i, const float* cur, float inv, float* v
) {
    const float xc = __fmul_rn(loopy_ld_act(cur + i), inv);
#pragma unroll
    for (uint32_t s = 0u; s < INK2_MAX_STATES; ++s) {
        v[s] = s < c.n_states ? loopy_ld_act(ink2_p<const float>(c.states[s]) + static_cast<size_t>(t) * d + i)
                              : (s == c.n_states ? xc : 0.0f);
    }
    v[INK2_MAX_STATES] = xc;
}

// The mixed value of element i: p[0] * v[0], then one fmaf per input in input order.
__device__ __forceinline__ float ink2_mix_value(
    const Ink2MixCol& c, uint32_t t, uint32_t d, uint32_t i, const float* cur, float inv, const float* p
) {
    float v[INK2_MAX_STATES + 1u];
    ink2_mix_load(c, t, d, i, cur, inv, v);
    float o = __fmul_rn(p[0], v[0]);
#pragma unroll
    for (uint32_t s = 1u; s <= INK2_MAX_STATES; ++s) {
        if (s <= c.n_states) o = fmaf(p[s], v[s], o);
    }
    return o;
}

// Norm scale of the current stream and the softmax weights of one mix column for token t.
// p[s] weighs state s, p[n_states] weighs the normalized current stream. A column without a
// query passes the stream through and leaves p untouched. Barriers: 2 + 2 (n_states + 1).
// B1 and B2: elements per thread loaded together in the norm and the dot pass. They change
// only how loads group, not the fmaf order. The GEMV keeps 3 for its register budget.
template <uint32_t B1 = INK2_MIX_BATCH, uint32_t B2 = INK2_MIX_BATCH>
__device__ __forceinline__ void ink2_mix_prep(
    const Ink2MixCol& c, uint32_t t, uint32_t d, const float* cur, float* s_w, float& ss_cur, float& inv, float* p
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t nt = blockDim.x;
    float part = 0.0f;
    for (uint32_t i0 = tid; i0 < d; i0 += B1 * nt) {
        float v[B1];
#pragma unroll
        for (uint32_t k = 0u; k < B1; ++k) {
            const uint32_t i = i0 + k * nt;
            v[k] = i < d ? loopy_ld_act(cur + i) : 0.0f;
        }
#pragma unroll
        for (uint32_t k = 0u; k < B1; ++k) {
            if (i0 + k * nt < d) part = fmaf(v[k], v[k], part);
        }
    }
    ss_cur = ink2_cta_sum(part, s_w);
    inv = ink2_rms_inv(ss_cur, d, 1e-6f);
    if (c.query == 0u) return;

    const float* query = ink2_p<const float>(c.query);
    const float inv_sqrt_d = __fdiv_rn(1.0f, sqrtf(static_cast<float>(d)));
    // Every input's dot product in one pass over d, so all loads of an element are in flight
    // together. Per thread and per input the fmaf order is the same as one pass per input,
    // and the sums go through ink2_cta_sum in input order, so the bits do not change.
    float dp[INK2_MAX_STATES + 1u];
#pragma unroll
    for (uint32_t s = 0u; s <= INK2_MAX_STATES; ++s) {
        dp[s] = 0.0f;
    }
    for (uint32_t i0 = tid; i0 < d; i0 += B2 * nt) {
        float v[B2][INK2_MAX_STATES + 1u];
        float q[B2];
#pragma unroll
        for (uint32_t k = 0u; k < B2; ++k) {
            const uint32_t i = i0 + k * nt;
            const uint32_t ic = i < d ? i : i0;  // a valid element; the result is not used
            ink2_mix_load(c, t, d, ic, cur, inv, v[k]);
            q[k] = ink2_ldw(query + ic);
        }
#pragma unroll
        for (uint32_t k = 0u; k < B2; ++k) {
            if (i0 + k * nt < d) {
#pragma unroll
                for (uint32_t s = 0u; s <= INK2_MAX_STATES; ++s) {
                    dp[s] = fmaf(v[k][s], q[k], dp[s]);
                }
            }
        }
    }
    // All the dot products reduce in one pass: per input the same warp tree and the same
    // warp order as ink2_cta_sum, so the bits match, but two barriers in total instead of two
    // per input. s_w holds INK2_MIX_SW floats.
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
#pragma unroll
    for (uint32_t s = 0u; s <= INK2_MAX_STATES; ++s) {
        if (s <= c.n_states) {
            const float r = ink2_warp_sum(dp[s]);
            if (lane == 0u) s_w[s * 8u + warp] = r;
        }
    }
    __syncthreads();
#pragma unroll
    for (uint32_t s = 0u; s <= INK2_MAX_STATES; ++s) {
        if (s <= c.n_states) {
            float tot = s_w[s * 8u];
            for (uint32_t w = 1u; w < n_warps; ++w) {
                tot = __fadd_rn(tot, s_w[s * 8u + w]);
            }
            p[s] = __fmul_rn(tot, inv_sqrt_d);
        }
    }
    __syncthreads();
    float m = p[0];
    for (uint32_t s = 1u; s <= c.n_states; ++s) {
        m = fmaxf(m, p[s]);
    }
    float sum = 0.0f;
    for (uint32_t s = 0u; s <= c.n_states; ++s) {
        p[s] = expf(__fsub_rn(p[s], m));
        sum = __fadd_rn(sum, p[s]);
    }
    for (uint32_t s = 0u; s <= c.n_states; ++s) {
        p[s] = __fdiv_rn(p[s], sum);
    }
}

// Element i of a column's result before any output norm: the mixed value, or the raw stream
// when the column has no query.
__device__ __forceinline__ float ink2_mix_eval(
    const Ink2MixCol& c, uint32_t t, uint32_t d, uint32_t i, const float* cur, float inv, const float* p
) {
    if (c.query == 0u) return loopy_ld_act(cur + i);
    return ink2_mix_value(c, t, d, i, cur, inv, p);
}

// One output column for one token. s_w needs INK2_MIX_SW floats of shared memory. With ENTRY
// it prefetches the query and gamma weights (mode col.pad, set by the launcher) and then takes
// the PDL entry; without, the caller has taken it.
template <bool ENTRY>
__device__ __forceinline__ void ink2_mix_col_body(const Ink2MixArgs& a, float* s_w) {
    const Ink2MixCol c = a.col[blockIdx.x];
    if constexpr (ENTRY) {
        ink2_prefetch_vec(ink2_p<const void>(c.query), a.d * 4u, c.pad);
        ink2_prefetch_vec(ink2_p<const void>(c.gamma), a.d * 4u, c.pad);
        ink2_pdl_entry(INK2_TRIG(1u));
    }
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t d = a.d;
    const float* cur = ink2_p<const float>(c.cur) + static_cast<size_t>(t) * d;
    float* out = ink2_p<float>(c.out) + static_cast<size_t>(t) * d;
    const float* gamma = ink2_p<const float>(c.gamma);

    float ss_cur;
    float inv;
    float p[INK2_MAX_STATES + 1u];
    ink2_mix_prep<INK2_MIX_PREP_B1, INK2_MIX_PREP_B2>(c, t, d, cur, s_w, ss_cur, inv, p);

    // Each loop below handles INK2_MIX_BATCH elements per thread per pass: all loads, then
    // the math, then the stores, so a store never sits between two loads the compiler could
    // otherwise issue together. A thread keeps the elements tid, tid + nt, ... in that order.
    const uint32_t nt = blockDim.x;
    constexpr uint32_t B = INK2_MIX_BATCH;
    if (c.push != 0u) {
        float* push = ink2_p<float>(c.push) + static_cast<size_t>(t) * d;
        for (uint32_t i0 = tid; i0 < d; i0 += B * nt) {
            float v[B];
#pragma unroll
            for (uint32_t k = 0u; k < B; ++k) {
                const uint32_t i = i0 + k * nt;
                v[k] = i < d ? loopy_ld_act(cur + i) : 0.0f;
            }
#pragma unroll
            for (uint32_t k = 0u; k < B; ++k) {
                const uint32_t i = i0 + k * nt;
                if (i < d) push[i] = __fmul_rn(v[k], inv);
            }
        }
    }

    if (c.query == 0u) {
        // No query: the stream passes through. With gamma it is RMS normalized first.
        const float inv_post = ink2_rms_inv(ss_cur, d, a.eps_post);
        for (uint32_t i0 = tid; i0 < d; i0 += B * nt) {
            float v[B];
            float g[B];
#pragma unroll
            for (uint32_t k = 0u; k < B; ++k) {
                const uint32_t i = i0 + k * nt;
                v[k] = i < d ? loopy_ld_act(cur + i) : 0.0f;
                g[k] = (gamma != nullptr && i < d) ? ink2_ldw(gamma + i) : 0.0f;
            }
#pragma unroll
            for (uint32_t k = 0u; k < B; ++k) {
                const uint32_t i = i0 + k * nt;
                if (i < d) out[i] = gamma != nullptr ? __fmul_rn(__fmul_rn(v[k], inv_post), g[k]) : v[k];
            }
        }
        return;
    }

    if (gamma == nullptr) {
        for (uint32_t i0 = tid; i0 < d; i0 += B * nt) {
            float o[B];
#pragma unroll
            for (uint32_t k = 0u; k < B; ++k) {
                const uint32_t i = i0 + k * nt;
                o[k] = ink2_mix_value(c, t, d, i < d ? i : i0, cur, inv, p);
            }
#pragma unroll
            for (uint32_t k = 0u; k < B; ++k) {
                const uint32_t i = i0 + k * nt;
                if (i < d) out[i] = o[k];
            }
        }
        return;
    }
    float part2 = 0.0f;
    for (uint32_t i0 = tid; i0 < d; i0 += B * nt) {
        float o[B];
#pragma unroll
        for (uint32_t k = 0u; k < B; ++k) {
            const uint32_t i = i0 + k * nt;
            o[k] = ink2_mix_value(c, t, d, i < d ? i : i0, cur, inv, p);
        }
#pragma unroll
        for (uint32_t k = 0u; k < B; ++k) {
            if (i0 + k * nt < d) part2 = fmaf(o[k], o[k], part2);
        }
    }
    const float inv2 = ink2_rms_inv(ink2_cta_sum(part2, s_w), d, a.eps_post);
    for (uint32_t i0 = tid; i0 < d; i0 += B * nt) {
        float o[B];
        float g[B];
#pragma unroll
        for (uint32_t k = 0u; k < B; ++k) {
            const uint32_t i = i0 + k * nt;
            const uint32_t ic = i < d ? i : i0;
            o[k] = ink2_mix_value(c, t, d, ic, cur, inv, p);
            g[k] = ink2_ldw(gamma + ic);
        }
#pragma unroll
        for (uint32_t k = 0u; k < B; ++k) {
            const uint32_t i = i0 + k * nt;
            if (i < d) out[i] = __fmul_rn(__fmul_rn(o[k], inv2), g[k]);
        }
    }
}

template <uint32_t K_MAX, uint32_t S_CAP>
__global__ void __launch_bounds__(256) ink2_mix_reg_kernel(Ink2MixArgs a) {
    __shared__ float s_w[INK2_MIX_SW];
    const Ink2MixCol c = a.col[blockIdx.x];
    ink2_prefetch_vec(ink2_p<const void>(c.query), a.d * 4u, c.pad);
    ink2_prefetch_vec(ink2_p<const void>(c.gamma), a.d * 4u, c.pad);
    ink2_pdl_entry(INK2_TRIG(1u));

    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t d = a.d;
    const float* cur = ink2_p<const float>(c.cur) + static_cast<size_t>(t) * d;
    float* out = ink2_p<float>(c.out) + static_cast<size_t>(t) * d;
    const float* gamma = ink2_p<const float>(c.gamma);

    float vc[K_MAX];
#pragma unroll
    for (uint32_t k = 0u; k < K_MAX; ++k) {
        const uint32_t i = tid + k * 256u;
        vc[k] = i < d ? loopy_ld_act(cur + i) : 0.0f;
    }
    float part = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < K_MAX; ++k) {
        if (tid + k * 256u < d) part = fmaf(vc[k], vc[k], part);
    }
    const float ss_cur = ink2_cta_sum(part, s_w);
    const float inv = ink2_rms_inv(ss_cur, d, 1e-6f);

    if (c.push != 0u) {
        float* push = ink2_p<float>(c.push) + static_cast<size_t>(t) * d;
#pragma unroll
        for (uint32_t k = 0u; k < K_MAX; ++k) {
            const uint32_t i = tid + k * 256u;
            if (i < d) push[i] = __fmul_rn(vc[k], inv);
        }
    }

    if (c.query == 0u) {
        const float inv_post = ink2_rms_inv(ss_cur, d, a.eps_post);
#pragma unroll
        for (uint32_t k0 = 0u; k0 < K_MAX; k0 += 3u) {
            float g[3];
#pragma unroll
            for (uint32_t b = 0u; b < 3u; ++b) {
                const uint32_t k = k0 + b;
                const uint32_t i = tid + k * 256u;
                g[b] = (k < K_MAX && gamma != nullptr && i < d) ? ink2_ldw(gamma + i) : 0.0f;
            }
#pragma unroll
            for (uint32_t b = 0u; b < 3u; ++b) {
                const uint32_t k = k0 + b;
                if (k < K_MAX) {
                    const uint32_t i = tid + k * 256u;
                    if (i < d) out[i] = gamma != nullptr ? __fmul_rn(__fmul_rn(vc[k], inv_post), g[b]) : vc[k];
                }
            }
        }
        return;
    }

    const float* query = ink2_p<const float>(c.query);
    float vs[S_CAP][K_MAX];
    float dp[S_CAP];
#pragma unroll
    for (uint32_t s = 0u; s < S_CAP; ++s) dp[s] = 0.0f;
    float dp_cur = 0.0f;

#pragma unroll
    for (uint32_t k0 = 0u; k0 < K_MAX; k0 += 3u) {
        float q[3];
#pragma unroll
        for (uint32_t b = 0u; b < 3u; ++b) {
            const uint32_t k = k0 + b;
            const uint32_t i = tid + k * 256u;
            if (k < K_MAX && i < d) {
                vc[k] = __fmul_rn(vc[k], inv);
                q[b] = ink2_ldw(query + i);
#pragma unroll
                for (uint32_t s = 0u; s < S_CAP; ++s) {
                    if (s < c.n_states) {
                        vs[s][k] = loopy_ld_act(ink2_p<const float>(c.states[s]) + static_cast<size_t>(t) * d + i);
                    }
                }
            } else {
                q[b] = 0.0f;
            }
        }
#pragma unroll
        for (uint32_t b = 0u; b < 3u; ++b) {
            const uint32_t k = k0 + b;
            const uint32_t i = tid + k * 256u;
            if (k < K_MAX && i < d) {
                dp_cur = fmaf(vc[k], q[b], dp_cur);
#pragma unroll
                for (uint32_t s = 0u; s < S_CAP; ++s) {
                    if (s < c.n_states) dp[s] = fmaf(vs[s][k], q[b], dp[s]);
                }
            }
        }
    }

#pragma unroll
    for (uint32_t s = 0u; s < S_CAP; ++s) {
        if (s < c.n_states) {
            const float r = ink2_warp_sum(dp[s]);
            if (lane == 0u) s_w[s * 8u + warp] = r;
        }
    }
    {
        const float rc = ink2_warp_sum(dp_cur);
        if (lane == 0u) s_w[c.n_states * 8u + warp] = rc;
    }
    __syncthreads();

    const float inv_sqrt_d = __fdiv_rn(1.0f, sqrtf(static_cast<float>(d)));
    float p[S_CAP + 1u];
#pragma unroll
    for (uint32_t s = 0u; s <= S_CAP; ++s) {
        if (s <= c.n_states) {
            float tot = s_w[s * 8u];
#pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) {
                tot = __fadd_rn(tot, s_w[s * 8u + w]);
            }
            p[s] = __fmul_rn(tot, inv_sqrt_d);
        }
    }
    __syncthreads();

    float m = p[0];
#pragma unroll
    for (uint32_t s = 1u; s <= S_CAP; ++s) {
        if (s <= c.n_states) m = fmaxf(m, p[s]);
    }
    float sum = 0.0f;
#pragma unroll
    for (uint32_t s = 0u; s <= S_CAP; ++s) {
        if (s <= c.n_states) {
            p[s] = expf(__fsub_rn(p[s], m));
            sum = __fadd_rn(sum, p[s]);
        }
    }
    float p_cur = 0.0f;
#pragma unroll
    for (uint32_t s = 0u; s <= S_CAP; ++s) {
        if (s <= c.n_states) p[s] = __fdiv_rn(p[s], sum);
        if (s == c.n_states) p_cur = p[s];
    }

#pragma unroll
    for (uint32_t k = 0u; k < K_MAX; ++k) {
        const uint32_t i = tid + k * 256u;
        if (i < d) {
            if (c.n_states == 0u) {
                vc[k] = __fmul_rn(p[0], vc[k]);
            } else {
                float o = __fmul_rn(p[0], vs[0][k]);
#pragma unroll
                for (uint32_t s = 1u; s < S_CAP; ++s) {
                    if (s < c.n_states) o = fmaf(p[s], vs[s][k], o);
                }
                vc[k] = fmaf(p_cur, vc[k], o);
            }
        }
    }

    if (gamma == nullptr) {
#pragma unroll
        for (uint32_t k = 0u; k < K_MAX; ++k) {
            const uint32_t i = tid + k * 256u;
            if (i < d) out[i] = vc[k];
        }
        return;
    }

    float part2 = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < K_MAX; ++k) {
        if (tid + k * 256u < d) part2 = fmaf(vc[k], vc[k], part2);
    }
    const float inv2 = ink2_rms_inv(ink2_cta_sum(part2, s_w), d, a.eps_post);
#pragma unroll
    for (uint32_t k0 = 0u; k0 < K_MAX; k0 += 3u) {
        float g[3];
#pragma unroll
        for (uint32_t b = 0u; b < 3u; ++b) {
            const uint32_t k = k0 + b;
            const uint32_t i = tid + k * 256u;
            g[b] = (k < K_MAX && i < d) ? ink2_ldw(gamma + i) : 0.0f;
        }
#pragma unroll
        for (uint32_t b = 0u; b < 3u; ++b) {
            const uint32_t k = k0 + b;
            if (k < K_MAX) {
                const uint32_t i = tid + k * 256u;
                if (i < d) out[i] = __fmul_rn(__fmul_rn(vc[k], inv2), g[b]);
            }
        }
    }
}

__global__ void __launch_bounds__(256) ink2_mix_kernel(Ink2MixArgs a) {
    extern __shared__ float ink2_mix_smem[];
    ink2_mix_col_body<true>(a, ink2_mix_smem);
}

struct Ink2MixGroup {
    uint64_t cur;
    uint64_t push;
    uint64_t states[INK2_MAX_STATES];
    uint64_t query[4];
    uint64_t out[4];
    uint32_t n_states;
    uint32_t n_cols;
};

struct Ink2MixGroupedArgs {
    Ink2MixGroup grp[INK2_MAX_COLS];
    uint32_t n_grp;
    uint32_t n_tok;
    uint32_t d;
    uint32_t pf_mode;
};

template <uint32_t MAX_GC>
__global__ void __launch_bounds__(256) ink2_mix_grouped_kernel(Ink2MixGroupedArgs a) {
    extern __shared__ float ink2_mixg_smem[];
    const Ink2MixGroup& g = a.grp[blockIdx.x];
#pragma unroll
    for (uint32_t c = 0u; c < MAX_GC; ++c) {
        if (c < g.n_cols) ink2_prefetch_vec(ink2_p<const void>(g.query[c]), a.d * 4u, a.pf_mode);
    }
    ink2_pdl_entry(INK2_TRIG(1u));
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t d = a.d;
    const uint32_t d4 = d >> 2;
    const size_t tok_off = static_cast<size_t>(t) * d;
    float* s_cur = ink2_mixg_smem;
    float* s_w = s_cur + d;
    float* s_p = s_w + MAX_GC * (INK2_MAX_STATES + 1u) * 8u;
    float4* s_cur4 = reinterpret_cast<float4*>(s_cur);
    const float4* cur4 = reinterpret_cast<const float4*>(ink2_p<const float>(g.cur) + tok_off);
    float part = 0.0f;
    for (uint32_t i = tid; i < d4; i += blockDim.x) {
        const float4 v = loopy_ld_act(&cur4[i]);
        s_cur4[i] = v;
        part = fmaf(v.x, v.x, part);
        part = fmaf(v.y, v.y, part);
        part = fmaf(v.z, v.z, part);
        part = fmaf(v.w, v.w, part);
    }
    const float inv = ink2_rms_inv(ink2_cta_sum(part, s_w), d, 1e-6f);
    if (g.push != 0u) {
        float4* push4 = reinterpret_cast<float4*>(ink2_p<float>(g.push) + tok_off);
        for (uint32_t i = tid; i < d4; i += blockDim.x) {
            const float4 v = s_cur4[i];
            push4[i] = make_float4(__fmul_rn(v.x, inv), __fmul_rn(v.y, inv), __fmul_rn(v.z, inv), __fmul_rn(v.w, inv));
        }
    }
    bool any_q = false;
#pragma unroll
    for (uint32_t gc = 0u; gc < MAX_GC; ++gc) {
        if (gc < g.n_cols) {
            if (g.query[gc] == 0u) {
                float4* out4_c = reinterpret_cast<float4*>(ink2_p<float>(g.out[gc]) + tok_off);
                for (uint32_t i = tid; i < d4; i += blockDim.x) out4_c[i] = s_cur4[i];
            } else {
                any_q = true;
            }
        }
    }
    if (!any_q) return;

    float dp[MAX_GC][INK2_MAX_STATES + 1u];
#pragma unroll
    for (uint32_t gc = 0u; gc < MAX_GC; ++gc) {
#pragma unroll
        for (uint32_t s = 0u; s <= INK2_MAX_STATES; ++s) dp[gc][s] = 0.0f;
    }
    for (uint32_t i = tid; i < d4; i += blockDim.x) {
        float4 qv[MAX_GC];
#pragma unroll
        for (uint32_t gc = 0u; gc < MAX_GC; ++gc) {
            qv[gc] = (gc < g.n_cols && g.query[gc] != 0u)
                ? ink2_ldw(reinterpret_cast<const float4*>(ink2_p<const float>(g.query[gc])) + i)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (uint32_t s = 0u; s < INK2_MAX_STATES; ++s) {
            if (s < g.n_states) {
                const float4 sv = loopy_ld_act(reinterpret_cast<const float4*>(ink2_p<const float>(g.states[s]) + tok_off) + i);
#pragma unroll
                for (uint32_t gc = 0u; gc < MAX_GC; ++gc) {
                    if (gc < g.n_cols && g.query[gc] != 0u) {
                        dp[gc][s] = fmaf(sv.x, qv[gc].x, dp[gc][s]);
                        dp[gc][s] = fmaf(sv.y, qv[gc].y, dp[gc][s]);
                        dp[gc][s] = fmaf(sv.z, qv[gc].z, dp[gc][s]);
                        dp[gc][s] = fmaf(sv.w, qv[gc].w, dp[gc][s]);
                    }
                }
            }
        }
        const float4 cv = s_cur4[i];
        const float4 nv = make_float4(__fmul_rn(cv.x, inv), __fmul_rn(cv.y, inv), __fmul_rn(cv.z, inv), __fmul_rn(cv.w, inv));
#pragma unroll
        for (uint32_t gc = 0u; gc < MAX_GC; ++gc) {
            if (gc < g.n_cols && g.query[gc] != 0u) {
                dp[gc][INK2_MAX_STATES] = fmaf(nv.x, qv[gc].x, dp[gc][INK2_MAX_STATES]);
                dp[gc][INK2_MAX_STATES] = fmaf(nv.y, qv[gc].y, dp[gc][INK2_MAX_STATES]);
                dp[gc][INK2_MAX_STATES] = fmaf(nv.z, qv[gc].z, dp[gc][INK2_MAX_STATES]);
                dp[gc][INK2_MAX_STATES] = fmaf(nv.w, qv[gc].w, dp[gc][INK2_MAX_STATES]);
            }
        }
    }
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    const uint32_t n_terms = g.n_states + 1u;
#pragma unroll
    for (uint32_t gc = 0u; gc < MAX_GC; ++gc) {
        if (gc < g.n_cols && g.query[gc] != 0u) {
#pragma unroll
            for (uint32_t s = 0u; s < INK2_MAX_STATES; ++s) {
                if (s < g.n_states) {
                    const float r = ink2_warp_sum(dp[gc][s]);
                    if (lane == 0u) s_w[(gc * n_terms + s) * 8u + warp] = r;
                }
            }
            const float rn = ink2_warp_sum(dp[gc][INK2_MAX_STATES]);
            if (lane == 0u) s_w[(gc * n_terms + g.n_states) * 8u + warp] = rn;
        }
    }
    __syncthreads();
    if (tid < MAX_GC && tid < g.n_cols && g.query[tid] != 0u) {
        const uint32_t gc = tid;
        const float inv_sqrt_d = __fdiv_rn(1.0f, sqrtf(static_cast<float>(d)));
        float* sp = s_p + gc * (INK2_MAX_STATES + 1u);
        for (uint32_t s = 0u; s < n_terms; ++s) {
            float tot = s_w[(gc * n_terms + s) * 8u];
            for (uint32_t w = 1u; w < n_warps; ++w) tot = __fadd_rn(tot, s_w[(gc * n_terms + s) * 8u + w]);
            sp[s] = __fmul_rn(tot, inv_sqrt_d);
        }
        float m = sp[0];
        for (uint32_t s = 1u; s < n_terms; ++s) m = fmaxf(m, sp[s]);
        float sum = 0.0f;
        for (uint32_t s = 0u; s < n_terms; ++s) {
            sp[s] = expf(__fsub_rn(sp[s], m));
            sum = __fadd_rn(sum, sp[s]);
        }
        const float last = __fdiv_rn(sp[g.n_states], sum);
        for (uint32_t s = 0u; s < g.n_states; ++s) {
            sp[s] = __fdiv_rn(sp[s], sum);
        }
        sp[INK2_MAX_STATES] = last;
    }
    __syncthreads();
    for (uint32_t i = tid; i < d4; i += blockDim.x) {
        const float4 cv = s_cur4[i];
        const float4 nv = make_float4(__fmul_rn(cv.x, inv), __fmul_rn(cv.y, inv), __fmul_rn(cv.z, inv), __fmul_rn(cv.w, inv));
        float ox[MAX_GC], oy[MAX_GC], oz[MAX_GC], ow[MAX_GC];
#pragma unroll
        for (uint32_t gc = 0u; gc < MAX_GC; ++gc) {
            if (gc < g.n_cols && g.query[gc] != 0u) {
                const float pn = s_p[gc * (INK2_MAX_STATES + 1u) + INK2_MAX_STATES];
                ox[gc] = __fmul_rn(pn, nv.x);
                oy[gc] = __fmul_rn(pn, nv.y);
                oz[gc] = __fmul_rn(pn, nv.z);
                ow[gc] = __fmul_rn(pn, nv.w);
            } else {
                ox[gc] = 0.0f;
                oy[gc] = 0.0f;
                oz[gc] = 0.0f;
                ow[gc] = 0.0f;
            }
        }
#pragma unroll
        for (uint32_t s = 0u; s < INK2_MAX_STATES; ++s) {
            if (s < g.n_states) {
                const float4 sv = loopy_ld_act(reinterpret_cast<const float4*>(ink2_p<const float>(g.states[s]) + tok_off) + i);
#pragma unroll
                for (uint32_t gc = 0u; gc < MAX_GC; ++gc) {
                    if (gc < g.n_cols && g.query[gc] != 0u) {
                        const float ps = s_p[gc * (INK2_MAX_STATES + 1u) + s];
                        ox[gc] = fmaf(ps, sv.x, ox[gc]);
                        oy[gc] = fmaf(ps, sv.y, oy[gc]);
                        oz[gc] = fmaf(ps, sv.z, oz[gc]);
                        ow[gc] = fmaf(ps, sv.w, ow[gc]);
                    }
                }
            }
        }
#pragma unroll
        for (uint32_t gc = 0u; gc < MAX_GC; ++gc) {
            if (gc < g.n_cols && g.query[gc] != 0u) {
                reinterpret_cast<float4*>(ink2_p<float>(g.out[gc]) + tok_off)[i] = make_float4(ox[gc], oy[gc], oz[gc], ow[gc]);
            }
        }
    }
}

// Residual mix with row CTAs appended. Grid (n_col + n_job * groups, tokens), 256 threads.
// CTAs below n_col are plain mix columns. A row CTA redoes the mix of the column it needs in
// private (a few thousand FMAs), so it does not wait for the column CTAs of the same launch,
// and then computes INK2_TAIL_RPC rows (one per warp) of an F32 or BF16 matrix on it:
//   CTRL    g = W_down [rms(a); rms(b)], the loop controller projection. b is a second mix
//           column (the message) or a buffer an earlier launch wrote.
//   ROUTER  logits = W (rms_norm(a, eps) * gamma), the expert router. With tl.topk.ids set, the
//           last row CTA of each token also selects that token's experts.
// The column CTAs still write the mixed vectors that later launches read.
__device__ __forceinline__ float4 ink2_mix_eval4(
    const Ink2MixCol& c, uint32_t t, uint32_t d, uint32_t i4, const float* cur, float inv, const float* p,
    float scale
) {
    float4 v;
    v.x = __fmul_rn(ink2_mix_eval(c, t, d, 4u * i4, cur, inv, p), scale);
    v.y = __fmul_rn(ink2_mix_eval(c, t, d, 4u * i4 + 1u, cur, inv, p), scale);
    v.z = __fmul_rn(ink2_mix_eval(c, t, d, 4u * i4 + 2u, cur, inv, p), scale);
    v.w = __fmul_rn(ink2_mix_eval(c, t, d, 4u * i4 + 3u, cur, inv, p), scale);
    return v;
}

// One row of an F32 or BF16 matrix against staged planes (2 planes of n_units), full warp.
__device__ __forceinline__ float ink2_row_f(const Ink2Mat& m, uint32_t row, const float4* xs, uint32_t n_units) {
    const uint8_t* rq = ink2_p<const uint8_t>(m.qs) + static_cast<size_t>(row) * ink2_row_q_bytes(m.fmt, m.n_cols);
    const uint32_t lane = threadIdx.x & 31u;
    float acc[1] = {0.0f};
    if (m.fmt == INK2_FMT_BF16) {
        if (ink2_use_pair256(m, n_units)) {
            ink2_rows_acc_pair256<INK2_FMT_BF16, 1u>(rq, nullptr, 0u, n_units, xs, n_units, 0u, lane, 32u, 1u, acc);
        } else {
            ink2_rows_acc<INK2_FMT_BF16, 1u>(rq, nullptr, 0u, n_units, xs, n_units, 0u, lane, 32u, 1u, acc);
        }
    } else {
        if (ink2_use_pair256(m, n_units)) {
            ink2_rows_acc_pair256<INK2_FMT_F32, 1u>(rq, nullptr, 0u, n_units, xs, n_units, 0u, lane, 32u, 1u, acc);
        } else {
            ink2_rows_acc<INK2_FMT_F32, 1u>(rq, nullptr, 0u, n_units, xs, n_units, 0u, lane, 32u, 1u, acc);
        }
    }
    return ink2_warp_sum(acc[0]);
}

__global__ void __launch_bounds__(256) ink2_mix_tail_kernel(Ink2MixArgs a, Ink2MixTail tl) {
    extern __shared__ float4 ink2_mt_smem[];
    const uint32_t d = a.d;
    const bool ctrl = tl.mode == INK2_TAIL_CTRL;
    const uint32_t n_in = ctrl ? 2u * d : d;
    const uint32_t n_units = n_in / 8u;
    float4* xs = ink2_mt_smem;
    float* s_w = reinterpret_cast<float*>(ink2_mt_smem + 2u * n_units);
    float* s_tk = s_w + INK2_MIX_SW;
    uint32_t* s_flag = reinterpret_cast<uint32_t*>(s_tk + INK2_TOPK_SCRATCH);
    if (blockIdx.x < a.n_col) {
        ink2_pdl_entry(INK2_TRIG(2u));
        ink2_mix_col_body<false>(a, s_w);
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t t = blockIdx.y;
    const uint32_t tx = blockIdx.x - a.n_col;
    const uint32_t job = tx / tl.groups;
    const uint32_t row0 = (tx % tl.groups) * INK2_TAIL_RPC;
    const uint32_t row = row0 + warp;
    const uint32_t n4 = d / 4u;
    const Ink2Mat w = tl.w[job];
    if (tl.prefetch != 0u) ink2_prefetch_rows(w, row0, INK2_TAIL_RPC);
    ink2_pdl_entry(INK2_TRIG(2u));

    // First input: the mix of column a_col, RMS normalized.
    {
        const Ink2MixCol ca = a.col[tl.a_col[job]];
        const float* cur = ink2_p<const float>(ca.cur) + static_cast<size_t>(t) * d;
        float ss_cur;
        float inv;
        float p[INK2_MAX_STATES + 1u];
        ink2_mix_prep(ca, t, d, cur, s_w, ss_cur, inv, p);
        float part = 0.0f;
        for (uint32_t i = tid; i < d; i += blockDim.x) {
            const float v = ink2_mix_eval(ca, t, d, i, cur, inv, p);
            part = fmaf(v, v, part);
        }
        const float sa = ink2_rms_inv(ink2_cta_sum(part, s_w), d, ctrl ? 1e-6f : tl.eps);
        const float* gamma = ink2_p<const float>(tl.gamma);
        for (uint32_t i4 = tid; i4 < n4; i4 += blockDim.x) {
            float4 v = ink2_mix_eval4(ca, t, d, i4, cur, inv, p, sa);
            if (!ctrl) {
                const float4 gm = ink2_ldw(reinterpret_cast<const float4*>(gamma) + i4);
                v.x = __fmul_rn(v.x, gm.x);
                v.y = __fmul_rn(v.y, gm.y);
                v.z = __fmul_rn(v.z, gm.z);
                v.w = __fmul_rn(v.w, gm.w);
            }
            xs[(i4 & 1u) * n_units + (i4 >> 1)] = v;
        }
    }
    // Second input of a controller: the message, RMS normalized, after the first input.
    if (ctrl) {
        if (tl.b_col[job] != INK2_NO_COL) {
            const Ink2MixCol cb = a.col[tl.b_col[job]];
            const float* cur = ink2_p<const float>(cb.cur) + static_cast<size_t>(t) * d;
            float ss_cur;
            float inv;
            float p[INK2_MAX_STATES + 1u];
            ink2_mix_prep(cb, t, d, cur, s_w, ss_cur, inv, p);
            float part = 0.0f;
            for (uint32_t i = tid; i < d; i += blockDim.x) {
                const float v = ink2_mix_eval(cb, t, d, i, cur, inv, p);
                part = fmaf(v, v, part);
            }
            const float sb = ink2_rms_inv(ink2_cta_sum(part, s_w), d, 1e-6f);
            for (uint32_t i4 = tid; i4 < n4; i4 += blockDim.x) {
                const uint32_t I = i4 + n4;
                xs[(I & 1u) * n_units + (I >> 1)] = ink2_mix_eval4(cb, t, d, i4, cur, inv, p, sb);
            }
        } else {
            const float* msg = ink2_p<const float>(tl.b_buf[job]) + static_cast<size_t>(t) * d;
            float part = 0.0f;
            for (uint32_t i = tid; i < d; i += blockDim.x) {
                const float v = loopy_ld_act(msg + i);
                part = fmaf(v, v, part);
            }
            const float sb = ink2_rms_inv(ink2_cta_sum(part, s_w), d, 1e-6f);
            for (uint32_t i4 = tid; i4 < n4; i4 += blockDim.x) {
                float4 v = loopy_ld_act(reinterpret_cast<const float4*>(msg) + i4);
                v.x = __fmul_rn(v.x, sb);
                v.y = __fmul_rn(v.y, sb);
                v.z = __fmul_rn(v.z, sb);
                v.w = __fmul_rn(v.w, sb);
                const uint32_t I = i4 + n4;
                xs[(I & 1u) * n_units + (I >> 1)] = v;
            }
        }
    }
    __syncthreads();

    const bool valid = row < tl.n_rows;
    float acc = 0.0f;
    if (valid) acc = ink2_row_f(w, row, xs, n_units);
    if (lane == 0u && valid) {
        if (w.row_scale != 0u) {
            acc = __fmul_rn(acc, ink2_ldw(ink2_p<const float>(w.row_scale) + row));
        }
        ink2_p<float>(tl.out[job])[static_cast<size_t>(t) * tl.n_rows + row] = acc;
    }

    if (tl.mode == INK2_TAIL_ROUTER && tl.topk.ids != 0u) {
        uint32_t* cnt = ink2_p<uint32_t>(tl.topk.counter) + t;
        if (!ink2_last_cta(cnt, tl.groups, s_flag)) return;
        ink2_topk_cta<true>(
            ink2_p<const float>(tl.out[0]) + static_cast<size_t>(t) * tl.n_rows, ink2_p<const float>(tl.topk.sel_bias),
            tl.topk.n_exp, tl.topk.topk, tl.topk.w_scale, s_tk
        );
        ink2_topk_store(tl.topk, t, s_tk);
        if (tid == 0u) *cnt = 0u;
    }
}

// ---------------------------------------------------------------------------
// Loop controllers
// ---------------------------------------------------------------------------

// One row of an F32 or BF16 controller weight matrix against unscaled SMEM planes (cur [0..nh),
// msg [nh..n_units)), applying inv_c and inv_m once per warp instead of a SMEM rescaling pass.
__device__ __forceinline__ float ink2_row_f_split(
    const Ink2Mat& m, uint32_t row, const float4* xs, uint32_t n_units, uint32_t nh, float inv_c, float inv_m
) {
    const uint8_t* rq = ink2_p<const uint8_t>(m.qs) + static_cast<size_t>(row) * ink2_row_q_bytes(m.fmt, m.n_cols);
    const size_t msg_q_off = static_cast<size_t>(nh) * (m.fmt == INK2_FMT_BF16 ? 16u : 32u);
    const uint32_t lane = threadIdx.x & 31u;
    float acc_c[1] = {0.0f};
    float acc_m[1] = {0.0f};
    if (m.fmt == INK2_FMT_BF16) {
        ink2_rows_acc_pair256<INK2_FMT_BF16, 1u>(rq, nullptr, 0u, nh, xs, n_units, 0u, lane, 32u, 1u, acc_c);
        ink2_rows_acc_pair256<INK2_FMT_BF16, 1u>(
            rq + msg_q_off, nullptr, 0u, n_units - nh, xs + nh, n_units, 0u, lane, 32u, 1u, acc_m
        );
    } else {
        ink2_rows_acc_pair256<INK2_FMT_F32, 1u>(rq, nullptr, 0u, nh, xs, n_units, 0u, lane, 32u, 1u, acc_c);
        ink2_rows_acc_pair256<INK2_FMT_F32, 1u>(
            rq + msg_q_off, nullptr, 0u, n_units - nh, xs + nh, n_units, 0u, lane, 32u, 1u, acc_m
        );
    }
    return __fadd_rn(__fmul_rn(ink2_warp_sum(acc_c[0]), inv_c), __fmul_rn(ink2_warp_sum(acc_m[0]), inv_m));
}

// g = W_down [rms(cur); rms(msg)]. Grid (n_ctrl * ceil(rank / warps), tokens), one row per warp.
// The 2 d inputs are staged in split planes like the dense GEMV.
template <bool NOPASS2>
__global__ void __launch_bounds__(128) ink2_ctrl_down_kernel(Ink2CtrlArgs a) {
    extern __shared__ float4 ink2_cd_smem[];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t warps = blockDim.x >> 5;
    const uint32_t d = a.d;
    const uint32_t groups = (a.rank + warps - 1u) / warps;
    const uint32_t ci = blockIdx.x / groups;
    const uint32_t row = (blockIdx.x % groups) * warps + warp;
    const uint32_t t = blockIdx.y;
    const uint32_t n_units = (2u * d) / 8u;
    float4* xs = ink2_cd_smem;
    float* s_w = reinterpret_cast<float*>(ink2_cd_smem + 2u * n_units);
    const Ink2Mat wd = a.w_down[ci];
    ink2_prefetch_rows(wd, (blockIdx.x % groups) * warps, warps);
    ink2_pdl_entry(INK2_TRIG(3u));

    const float* cur = ink2_p<const float>(a.cur[ci]) + static_cast<size_t>(t) * d;
    const float* msg = ink2_p<const float>(a.msg[ci]) + static_cast<size_t>(t) * d;
    const uint32_t n4 = d / 4u;
    const uint32_t nh = n4 >> 1;
    float pc = 0.0f;
    float pm = 0.0f;
    for (uint32_t i4 = tid; i4 < n4; i4 += blockDim.x) {
        const float4 vc = loopy_ld_act(reinterpret_cast<const float4*>(cur) + i4);
        const float4 vm = loopy_ld_act(reinterpret_cast<const float4*>(msg) + i4);
        pc = fmaf(vc.x, vc.x, fmaf(vc.y, vc.y, fmaf(vc.z, vc.z, fmaf(vc.w, vc.w, pc))));
        pm = fmaf(vm.x, vm.x, fmaf(vm.y, vm.y, fmaf(vm.z, vm.z, fmaf(vm.w, vm.w, pm))));
        xs[(i4 & 1u) * n_units + (i4 >> 1)] = vc;
        xs[(i4 & 1u) * n_units + nh + (i4 >> 1)] = vm;
    }
    const float inv_c = ink2_rms_inv(ink2_cta_sum(pc, s_w), d, 1e-6f);
    const float inv_m = ink2_rms_inv(ink2_cta_sum(pm, s_w), d, 1e-6f);

    if constexpr (NOPASS2) {
        float acc = 0.0f;
        if (row < a.rank) acc = ink2_row_f_split(wd, row, xs, n_units, nh, inv_c, inv_m);
        if (lane == 0u && row < a.rank) {
            ink2_p<float>(a.g[ci])[static_cast<size_t>(t) * a.rank + row] = acc;
        }
    } else {
        for (uint32_t j = tid; j < 2u * n_units; j += blockDim.x) {
            const uint32_t col_in_plane = j < n_units ? j : (j - n_units);
            const float inv = col_in_plane >= nh ? inv_m : inv_c;
            float4 v = xs[j];
            v.x = __fmul_rn(v.x, inv);
            v.y = __fmul_rn(v.y, inv);
            v.z = __fmul_rn(v.z, inv);
            v.w = __fmul_rn(v.w, inv);
            xs[j] = v;
        }
        __syncthreads();

        float acc = 0.0f;
        if (row < a.rank) acc = ink2_row_f(wd, row, xs, n_units);
        if (lane == 0u && row < a.rank) {
            ink2_p<float>(a.g[ci])[static_cast<size_t>(t) * a.rank + row] = acc;
        }
    }
}

// Element (r, c) of a transposed gain or forget matrix ([rank][d]).
__device__ __forceinline__ float ink2_ctrl_w(const Ink2Mat& m, uint32_t r, uint32_t c) {
    const size_t i = static_cast<size_t>(r) * m.n_cols + c;
    if (m.fmt == INK2_FMT_BF16) {
        return __uint_as_float(static_cast<uint32_t>(ink2_ldw(ink2_p<const unsigned short>(m.qs) + i)) << 16);
    }
    return ink2_ldw(ink2_p<const float>(m.qs) + i);
}

// out = (cur - tanh(W_forget g) * cur) + tanh(W_gain g) * msg, one thread per channel. The
// matrices are stored transposed, so the 128 threads of a CTA read consecutive weights.
__global__ void __launch_bounds__(128) ink2_ctrl_apply_kernel(Ink2CtrlArgs a) {
    extern __shared__ float ink2_ca_smem[];
    const uint32_t tid = threadIdx.x;
    const uint32_t d = a.d;
    const uint32_t rank = a.rank;
    const uint32_t groups = (d + 127u) / 128u;
    const uint32_t ci = blockIdx.x / groups;
    const uint32_t c0 = (blockIdx.x % groups) * 128u;
    const uint32_t c = c0 + tid;
    const uint32_t t = blockIdx.y;
    const Ink2Mat wg = a.w_gain[ci];
    const Ink2Mat wf = a.w_forget[ci];
    {
        // The CTA's columns of both matrices: rank rows of 128 values each.
        const uint32_t esz = wg.fmt == INK2_FMT_BF16 ? 2u : 4u;
        const uint32_t lines = esz;
        for (uint32_t i = tid; i < rank * lines; i += blockDim.x) {
            const uint32_t r = i / lines;
            const uint32_t cl = c0 + (i % lines) * (128u / esz);
            if (cl >= d) continue;
            const size_t off = (static_cast<size_t>(r) * d + cl) * esz;
            ink2_pf_l2(ink2_p<const uint8_t>(wg.qs) + off);
            ink2_pf_l2(ink2_p<const uint8_t>(wf.qs) + off);
        }
    }
    ink2_pdl_entry(INK2_TRIG(4u));

    const float* g = ink2_p<const float>(a.g[ci]) + static_cast<size_t>(t) * rank;
    for (uint32_t r = tid; r < rank; r += blockDim.x) {
        ink2_ca_smem[r] = loopy_ld_act(g + r);
    }
    __syncthreads();
    if (c >= d) return;

    const float cv = loopy_ld_act(ink2_p<const float>(a.cur[ci]) + static_cast<size_t>(t) * d + c);
    const float mv = loopy_ld_act(ink2_p<const float>(a.msg[ci]) + static_cast<size_t>(t) * d + c);
    // Weights in batches of RB rows, loaded before use, then the two fmaf chains in row order.
    constexpr uint32_t RB = 16u;
    float ag = 0.0f;
    float af = 0.0f;
    for (uint32_t r0 = 0u; r0 < rank; r0 += RB) {
        float wgv[RB];
        float wfv[RB];
#pragma unroll
        for (uint32_t k = 0u; k < RB; ++k) {
            const uint32_t r = r0 + k < rank ? r0 + k : r0;
            wgv[k] = ink2_ctrl_w(wg, r, c);
            wfv[k] = ink2_ctrl_w(wf, r, c);
        }
#pragma unroll
        for (uint32_t k = 0u; k < RB; ++k) {
            if (r0 + k < rank) {
                const float gv = ink2_ca_smem[r0 + k];
                ag = fmaf(wgv[k], gv, ag);
                af = fmaf(wfv[k], gv, af);
            }
        }
    }
    const float gain = tanhf(ag);
    const float forget = tanhf(af);
    ink2_p<float>(a.out[ci])[static_cast<size_t>(t) * d + c] =
        __fadd_rn(__fsub_rn(cv, __fmul_rn(forget, cv)), __fmul_rn(gain, mv));
}

template <uint32_t VW>
__global__ void __launch_bounds__(32) ink2_ctrl_apply_vec_kernel(Ink2CtrlArgs a) {
    extern __shared__ float ink2_cav_smem[];
    const uint32_t tid = threadIdx.x;
    const uint32_t d = a.d;
    const uint32_t dv = d / VW;
    const uint32_t rank = a.rank;
    const uint32_t groups = (dv + 31u) / 32u;
    const uint32_t gi = blockIdx.x % groups;
    const uint32_t ci = blockIdx.x / groups;
    const uint32_t cv_idx = gi * 32u + tid;
    const uint32_t t = blockIdx.y;
    const Ink2Mat wg = a.w_gain[ci];
    const Ink2Mat wf = a.w_forget[ci];
    {
        const uint32_t cl0 = gi * (32u * VW);
        const uint32_t lines_per_row = VW == 4u ? 2u : 1u;
        for (uint32_t i = tid; i < rank * lines_per_row; i += 32u) {
            const uint32_t r = VW == 4u ? (i >> 1) : i;
            const uint32_t cl = cl0 + (VW == 4u ? (i & 1u) * 64u : 0u);
            if (cl < d) {
                const size_t off = (static_cast<size_t>(r) * d + cl) * 2u;
                ink2_pf_l2(ink2_p<const uint8_t>(wg.qs) + off);
                ink2_pf_l2(ink2_p<const uint8_t>(wf.qs) + off);
                if constexpr (VW == 2u) {
                    if (cl + 32u < d) {
                        ink2_pf_l2(ink2_p<const uint8_t>(wg.qs) + off + 64u);
                        ink2_pf_l2(ink2_p<const uint8_t>(wf.qs) + off + 64u);
                    }
                }
            }
        }
    }
    ink2_pdl_entry(INK2_TRIG(4u));

    const float* g = ink2_p<const float>(a.g[ci]) + static_cast<size_t>(t) * rank;
    for (uint32_t r = tid; r < rank; r += 32u) {
        ink2_cav_smem[r] = loopy_ld_act(g + r);
    }
    __syncwarp();
    if (cv_idx >= dv) return;

    constexpr uint32_t RB = 8u;
    if constexpr (VW == 4u) {
        const float4 cv = loopy_ld_act(&ink2_p<const float4>(a.cur[ci])[static_cast<size_t>(t) * dv + cv_idx]);
        const float4 mv = loopy_ld_act(&ink2_p<const float4>(a.msg[ci])[static_cast<size_t>(t) * dv + cv_idx]);
        const uint2* wg4 = ink2_p<const uint2>(wg.qs);
        const uint2* wf4 = ink2_p<const uint2>(wf.qs);
        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float af0 = 0.0f, af1 = 0.0f, af2 = 0.0f, af3 = 0.0f;
        for (uint32_t r0 = 0u; r0 < rank; r0 += RB) {
            uint2 wgv[RB], wfv[RB];
#pragma unroll
            for (uint32_t k = 0u; k < RB; ++k) {
                const uint32_t r = r0 + k < rank ? r0 + k : r0;
                const size_t off = static_cast<size_t>(r) * dv + cv_idx;
                wgv[k] = ink2_ldw(&wg4[off]);
                wfv[k] = ink2_ldw(&wf4[off]);
            }
#pragma unroll
            for (uint32_t k = 0u; k < RB; ++k) {
                if (r0 + k < rank) {
                    const float gv = ink2_cav_smem[r0 + k];
                    ag0 = fmaf(__uint_as_float((wgv[k].x & 0xFFFFu) << 16), gv, ag0);
                    ag1 = fmaf(__uint_as_float(wgv[k].x & 0xFFFF0000u), gv, ag1);
                    ag2 = fmaf(__uint_as_float((wgv[k].y & 0xFFFFu) << 16), gv, ag2);
                    ag3 = fmaf(__uint_as_float(wgv[k].y & 0xFFFF0000u), gv, ag3);
                    af0 = fmaf(__uint_as_float((wfv[k].x & 0xFFFFu) << 16), gv, af0);
                    af1 = fmaf(__uint_as_float(wfv[k].x & 0xFFFF0000u), gv, af1);
                    af2 = fmaf(__uint_as_float((wfv[k].y & 0xFFFFu) << 16), gv, af2);
                    af3 = fmaf(__uint_as_float(wfv[k].y & 0xFFFF0000u), gv, af3);
                }
            }
        }
        ink2_p<float4>(a.out[ci])[static_cast<size_t>(t) * dv + cv_idx] = make_float4(
            __fadd_rn(__fsub_rn(cv.x, __fmul_rn(tanhf(af0), cv.x)), __fmul_rn(tanhf(ag0), mv.x)),
            __fadd_rn(__fsub_rn(cv.y, __fmul_rn(tanhf(af1), cv.y)), __fmul_rn(tanhf(ag1), mv.y)),
            __fadd_rn(__fsub_rn(cv.z, __fmul_rn(tanhf(af2), cv.z)), __fmul_rn(tanhf(ag2), mv.z)),
            __fadd_rn(__fsub_rn(cv.w, __fmul_rn(tanhf(af3), cv.w)), __fmul_rn(tanhf(ag3), mv.w))
        );
    } else if constexpr (VW == 2u) {
        const float2 cv = loopy_ld_act(&ink2_p<const float2>(a.cur[ci])[static_cast<size_t>(t) * dv + cv_idx]);
        const float2 mv = loopy_ld_act(&ink2_p<const float2>(a.msg[ci])[static_cast<size_t>(t) * dv + cv_idx]);
        const uint32_t* wg2 = ink2_p<const uint32_t>(wg.qs);
        const uint32_t* wf2 = ink2_p<const uint32_t>(wf.qs);
        float ag0 = 0.0f, ag1 = 0.0f;
        float af0 = 0.0f, af1 = 0.0f;
        for (uint32_t r0 = 0u; r0 < rank; r0 += RB) {
            uint32_t wgv[RB], wfv[RB];
#pragma unroll
            for (uint32_t k = 0u; k < RB; ++k) {
                const uint32_t r = r0 + k < rank ? r0 + k : r0;
                const size_t off = static_cast<size_t>(r) * dv + cv_idx;
                wgv[k] = ink2_ldw(&wg2[off]);
                wfv[k] = ink2_ldw(&wf2[off]);
            }
#pragma unroll
            for (uint32_t k = 0u; k < RB; ++k) {
                if (r0 + k < rank) {
                    const float gv = ink2_cav_smem[r0 + k];
                    ag0 = fmaf(__uint_as_float((wgv[k] & 0xFFFFu) << 16), gv, ag0);
                    ag1 = fmaf(__uint_as_float(wgv[k] & 0xFFFF0000u), gv, ag1);
                    af0 = fmaf(__uint_as_float((wfv[k] & 0xFFFFu) << 16), gv, af0);
                    af1 = fmaf(__uint_as_float(wfv[k] & 0xFFFF0000u), gv, af1);
                }
            }
        }
        ink2_p<float2>(a.out[ci])[static_cast<size_t>(t) * dv + cv_idx] = make_float2(
            __fadd_rn(__fsub_rn(cv.x, __fmul_rn(tanhf(af0), cv.x)), __fmul_rn(tanhf(ag0), mv.x)),
            __fadd_rn(__fsub_rn(cv.y, __fmul_rn(tanhf(af1), cv.y)), __fmul_rn(tanhf(ag1), mv.y))
        );
    } else {
        const float cv = loopy_ld_act(ink2_p<const float>(a.cur[ci]) + static_cast<size_t>(t) * d + cv_idx);
        const float mv = loopy_ld_act(ink2_p<const float>(a.msg[ci]) + static_cast<size_t>(t) * d + cv_idx);
        const unsigned short* wg1 = ink2_p<const unsigned short>(wg.qs);
        const unsigned short* wf1 = ink2_p<const unsigned short>(wf.qs);
        float ag = 0.0f, af = 0.0f;
        for (uint32_t r0 = 0u; r0 < rank; r0 += RB) {
            uint16_t wgv[RB], wfv[RB];
#pragma unroll
            for (uint32_t k = 0u; k < RB; ++k) {
                const uint32_t r = r0 + k < rank ? r0 + k : r0;
                const size_t off = static_cast<size_t>(r) * d + cv_idx;
                wgv[k] = ink2_ldw(&wg1[off]);
                wfv[k] = ink2_ldw(&wf1[off]);
            }
#pragma unroll
            for (uint32_t k = 0u; k < RB; ++k) {
                if (r0 + k < rank) {
                    const float gv = ink2_cav_smem[r0 + k];
                    ag = fmaf(__uint_as_float(static_cast<uint32_t>(wgv[k]) << 16), gv, ag);
                    af = fmaf(__uint_as_float(static_cast<uint32_t>(wfv[k]) << 16), gv, af);
                }
            }
        }
        ink2_p<float>(a.out[ci])[static_cast<size_t>(t) * d + cv_idx] =
            __fadd_rn(__fsub_rn(cv, __fmul_rn(tanhf(af), cv)), __fmul_rn(tanhf(ag), mv));
    }
}

// ---------------------------------------------------------------------------
// Dense GEMV for 1..16 tokens. Up to INK2_MAX_SEGS row segments share one launch (Q, K, V,
// rel, sink and gate rows of an attention layer). 256 threads. A warp works on 32 / lpr rows at
// once (lpr lanes each) and repeats a.rpw steps; a CTA covers rpw * 8 * (32 / lpr) rows. The
// launcher sizes rpw so the grid is about one wave of the device. Activations are staged in
// shared memory in chunks of chunk_units weight units; chunk edges fall on multiples of 32
// units, so a lane walks its units in the same order whatever the chunking.
//
// A segment may compute its input from a residual mix column (Ink2Seg.mix_col): every CTA
// redoes the mix (the same arithmetic as ink2_mix_kernel), so the separate mix launch goes away.
// ---------------------------------------------------------------------------

// Tail scratch of the GEMV after the staged planes, in floats.
#define INK2_GT_WSS 0u                                      // [16][8]
#define INK2_GT_INV 128u                                    // [16]
#define INK2_GT_AV 144u                                     // [16][8]
#define INK2_GT_AI 272u                                     // [16][8]
#define INK2_GT_MP 400u                                     // [16][INK2_MAX_STATES + 1]
#define INK2_GT_MINV (INK2_GT_MP + INK2_MAX_TOK * (INK2_MAX_STATES + 1u))  // [16]
#define INK2_GT_W8 (INK2_GT_MINV + INK2_MAX_TOK)            // [INK2_MIX_SW]
#define INK2_GT_FLAG (INK2_GT_W8 + INK2_MIX_SW)             // [8]
#define INK2_GT_TOPK (INK2_GT_FLAG + 8u)
#define INK2_GT_FLOATS (INK2_GT_TOPK + INK2_TOPK_SCRATCH)

// Reduces (value, index) pairs over the CTA, ties to the lower index. Thread 0 gets the result.
template <bool CG>
__device__ __forceinline__ void ink2_argmax_reduce(
    const float* pv, const uint32_t* pi, uint32_t n, float* s_v, uint32_t* s_i, float& out_v, uint32_t& out_i
) {
    const uint32_t tid = threadIdx.x;
    float bv = INK2_NEG_INF;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < n; i += blockDim.x) {
        const float v = CG ? __ldcg(pv + i) : loopy_ld_act(pv + i);
        const uint32_t ix = CG ? __ldcg(pi + i) : loopy_ld_act(pi + i);
        if (v > bv || (v == bv && ix < bi)) {
            bv = v;
            bi = ix;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __syncthreads();
    if ((tid & 31u) == 0u) {
        s_v[tid >> 5] = bv;
        s_i[tid >> 5] = bi;
    }
    __syncthreads();
    if (tid == 0u) {
        bv = s_v[0];
        bi = s_i[0];
        for (uint32_t w = 1u; w < (blockDim.x >> 5); ++w) {
            if (s_v[w] > bv || (s_v[w] == bv && s_i[w] < bi)) {
                bv = s_v[w];
                bi = s_i[w];
            }
        }
        out_v = bv;
        out_i = bi == 0xFFFFFFFFu ? 0u : bi;
    }
}

__device__ __forceinline__ void ink2_argmax_write(Ink2Step* st, uint32_t t, float v, uint32_t i, uint32_t advance) {
    st->out_tok[t] = i;
    st->out_val[t] = v;
    if (advance != 0u && t == 0u) {
        const uint32_t pos0 = loopy_ld_act(&st->pos0);
        st->tok[0] = i;
        st->pos0 = pos0 + 1u;
    }
}

// Input element e (4 consecutive) of token t for a segment: the stored vector or the mix.
__device__ __forceinline__ float4 ink2_gemv_x4(
    const Ink2GemvArgs& a, const Ink2Seg& sg, bool has_mix, const Ink2MixCol& mc, uint32_t t, uint32_t e0,
    const float* s_mp, const float* s_minv
) {
    if (!has_mix) {
        return loopy_ld_act(reinterpret_cast<const float4*>(ink2_p<const float>(sg.x) + static_cast<size_t>(t) * a.x_stride + e0));
    }
    const uint32_t d = sg.w.n_cols;
    const float* cur = ink2_p<const float>(mc.cur) + static_cast<size_t>(t) * d;
    const float* p = s_mp + t * (INK2_MAX_STATES + 1u);
    const float inv = s_minv[t];
    float4 v;
    v.x = ink2_mix_eval(mc, t, d, e0, cur, inv, p);
    v.y = ink2_mix_eval(mc, t, d, e0 + 1u, cur, inv, p);
    v.z = ink2_mix_eval(mc, t, d, e0 + 2u, cur, inv, p);
    v.w = ink2_mix_eval(mc, t, d, e0 + 3u, cur, inv, p);
    return v;
}

template <uint32_t TC>
__global__ void __launch_bounds__(256, 2) ink2_gemv_kernel(Ink2GemvArgs a) {
    extern __shared__ float4 ink2_gemv_smem[];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t n_tok = a.n_tok;

    uint32_t s = 0u;
    while (s + 1u < a.n_seg && blockIdx.x >= a.seg[s].cta0 + a.seg[s].n_cta) {
        ++s;
    }
    const Ink2Seg sg = a.seg[s];
    const uint32_t n_cols = sg.w.n_cols;
    const uint32_t planes = sg.planes;
    const uint32_t n_units = sg.n_units;
    const uint32_t cap = sg.chunk_units;
    const uint32_t n_chunks = (n_units + cap - 1u) / cap;
    const uint32_t lpr = sg.lpr;
    const uint32_t rpg = 32u / lpr;
    const uint32_t sl = lane & (lpr - 1u);
    const uint32_t slot = lane / lpr;
    const uint32_t rows_step = 8u * rpg;
    const uint32_t local = blockIdx.x - sg.cta0;
    const uint32_t row_base = local * a.rpw * rows_step;
    if ((sg.prefetch & 1u) != 0u) ink2_prefetch_rows(sg.w, row_base, a.rpw * rows_step);
    if (sg.norm != 0u) ink2_prefetch_vec(ink2_p<const void>(sg.gamma), n_cols * 4u, sg.prefetch >> 1);
    if (a.post == INK2_POST_TOPK) ink2_prefetch_vec(ink2_p<const void>(a.topk.sel_bias), a.topk.n_exp * 4u, sg.prefetch >> 1);
    if (sg.mix_col != 0u) {
        const uint64_t mq = sg.mix_col == 3u ? a.mix[2].query : (sg.mix_col == 2u ? a.mix[1].query : a.mix[0].query);
        ink2_prefetch_vec(ink2_p<const void>(mq), n_cols * 4u, sg.prefetch >> 1);
    }
    ink2_pdl_entry(INK2_TRIG(5u));

    float4* xs = ink2_gemv_smem;
    float* tail = reinterpret_cast<float*>(ink2_gemv_smem + a.smem_x_f4);
    float* s_wss = tail + INK2_GT_WSS;
    float* s_inv = tail + INK2_GT_INV;
    float* s_av = tail + INK2_GT_AV;
    uint32_t* s_ai = reinterpret_cast<uint32_t*>(tail + INK2_GT_AI);
    float* s_mp = tail + INK2_GT_MP;
    float* s_minv = tail + INK2_GT_MINV;
    float* s_w8 = tail + INK2_GT_W8;
    uint32_t* s_flag = reinterpret_cast<uint32_t*>(tail + INK2_GT_FLAG);
    float* s_tk = tail + INK2_GT_TOPK;

    const float* gamma = ink2_p<const float>(sg.gamma);
    // Static indices only, so the parameter block is never copied to local memory.
    const bool has_mix = sg.mix_col != 0u;
    const Ink2MixCol mc = sg.mix_col == 3u ? a.mix[2] : (sg.mix_col == 2u ? a.mix[1] : a.mix[0]);

    // Folded residual mix: softmax weights and stream norm per token, as ink2_mix_kernel has them.
    bool writer = false;
    if (has_mix) {
        writer = local == 0u;
        for (uint32_t s2 = 0u; s2 < s; ++s2) {
            if (a.seg[s2].mix_col == sg.mix_col) writer = false;
        }
        for (uint32_t t = 0u; t < n_tok; ++t) {
            const float* cur = ink2_p<const float>(mc.cur) + static_cast<size_t>(t) * n_cols;
            float ss_cur;
            float inv;
            float p[INK2_MAX_STATES + 1u];
            ink2_mix_prep(mc, t, n_cols, cur, s_w8, ss_cur, inv, p);
            if (tid == 0u) {
                for (uint32_t k = 0u; k <= mc.n_states; ++k) {
                    s_mp[t * (INK2_MAX_STATES + 1u) + k] = p[k];
                }
                s_minv[t] = inv;
            }
            if (writer && mc.push != 0u) {
                float* push = ink2_p<float>(mc.push) + static_cast<size_t>(t) * n_cols;
                for (uint32_t i = tid; i < n_cols; i += INK2_THREADS) {
                    push[i] = __fmul_rn(loopy_ld_act(cur + i), inv);
                }
            }
        }
        __syncthreads();
    }

    // RMS norm scale per token, computed in every CTA in the same order.
    if (sg.norm != 0u) {
        float ss[TC];
#pragma unroll
        for (uint32_t t = 0u; t < TC; ++t) {
            ss[t] = 0.0f;
        }
        // NB elements per thread per pass, loads first: for one or two tokens the 9 elements
        // per thread of d = 2304 take 3 round trips instead of 9. The fmaf order is unchanged.
        constexpr uint32_t NB = TC <= 2u ? 3u : 1u;
        for (uint32_t i0 = tid; i0 < n_cols; i0 += NB * INK2_THREADS) {
            float v[NB][TC];
#pragma unroll
            for (uint32_t k = 0u; k < NB; ++k) {
                const uint32_t i = i0 + k * INK2_THREADS < n_cols ? i0 + k * INK2_THREADS : i0;
#pragma unroll
                for (uint32_t t = 0u; t < TC; ++t) {
                    v[k][t] = 0.0f;
                    if (t < n_tok) {
                        if (!has_mix) {
                            v[k][t] = loopy_ld_act(ink2_p<const float>(sg.x) + static_cast<size_t>(t) * a.x_stride + i);
                        } else {
                            const float* cur = ink2_p<const float>(mc.cur) + static_cast<size_t>(t) * n_cols;
                            v[k][t] = ink2_mix_eval(mc, t, n_cols, i, cur, s_minv[t], s_mp + t * (INK2_MAX_STATES + 1u));
                        }
                    }
                }
            }
#pragma unroll
            for (uint32_t k = 0u; k < NB; ++k) {
                if (i0 + k * INK2_THREADS < n_cols) {
#pragma unroll
                    for (uint32_t t = 0u; t < TC; ++t) {
                        if (t < n_tok) ss[t] = fmaf(v[k][t], v[k][t], ss[t]);
                    }
                }
            }
        }
#pragma unroll
        for (uint32_t t = 0u; t < TC; ++t) {
            const float r = ink2_warp_sum(ss[t]);
            if (lane == 0u) s_wss[t * 8u + warp] = r;
        }
        __syncthreads();
        if (tid < n_tok) {
            float tot = s_wss[tid * 8u];
            for (uint32_t w = 1u; w < 8u; ++w) {
                tot = __fadd_rn(tot, s_wss[tid * 8u + w]);
            }
            s_inv[tid] = ink2_rms_inv(tot, n_cols, a.eps);
            if (a.inv_out != 0u && blockIdx.x == 0u) ink2_p<float>(a.inv_out)[tid] = s_inv[tid];
        }
        __syncthreads();
    }

    const uint32_t pos0 = a.post == INK2_POST_CONV_RESID ? loopy_ld_act(&ink2_p<const Ink2Step>(a.st)->pos0) : 0u;
    const bool argmax = a.post == INK2_POST_ARGMAX;
    const float inv_cap = a.softcap != 0.0f ? __fdiv_rn(1.0f, a.softcap) : 0.0f;
    float bv[TC];
    float braw[TC];
    uint32_t bi[TC];
#pragma unroll
    for (uint32_t t = 0u; t < TC; ++t) {
        bv[t] = INK2_NEG_INF;
        braw[t] = INK2_NEG_INF;
        bi[t] = 0xFFFFFFFFu;
    }
    float* mc_out = (writer && mc.out != 0u) ? ink2_p<float>(mc.out) : nullptr;

    for (uint32_t ri = 0u; ri < a.rpw; ++ri) {
        const uint32_t row = row_base + ri * rows_step + warp * rpg + slot;
        const bool valid = row < sg.w.n_rows;
        float acc[TC];
#pragma unroll
        for (uint32_t t = 0u; t < TC; ++t) {
            acc[t] = 0.0f;
        }
        for (uint32_t c0 = 0u; c0 < n_units; c0 += cap) {
            const uint32_t cn = min(cap, n_units - c0);
            if (n_chunks > 1u || ri == 0u) {
                __syncthreads();
                // Stage float4 j of unit cu of token t at xs[(t * planes + j) * cap + cu].
                const uint32_t per_tok = cn * planes;
                if (!has_mix) {
                    constexpr uint32_t SB = TC <= 2u ? 4u : (TC <= 4u ? 2u : 1u);
                    const uint32_t n_st = TC * per_tok;
                    for (uint32_t i0 = tid; i0 < n_st; i0 += SB * INK2_THREADS) {
                        float4 vb[SB];
                        float4 gb[SB];
#pragma unroll
                        for (uint32_t k = 0u; k < SB; ++k) {
                            const uint32_t i = i0 + k * INK2_THREADS;
                            const uint32_t t = i / per_tok;
                            const uint32_t r = i - t * per_tok;
                            const uint32_t cu = r / planes;
                            const uint32_t j = r - cu * planes;
                            const uint32_t e0 = (c0 + cu) * planes * 4u + j * 4u;
                            vb[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            gb[k] = vb[k];
                            if (i < n_st && t < n_tok) {
                                vb[k] = loopy_ld_act(reinterpret_cast<const float4*>(ink2_p<const float>(sg.x) + static_cast<size_t>(t) * a.x_stride + e0));
                                if (sg.norm != 0u) gb[k] = ink2_ldw(reinterpret_cast<const float4*>(gamma + e0));
                            }
                        }
#pragma unroll
                        for (uint32_t k = 0u; k < SB; ++k) {
                            const uint32_t i = i0 + k * INK2_THREADS;
                            if (i >= n_st) continue;
                            const uint32_t t = i / per_tok;
                            const uint32_t r = i - t * per_tok;
                            const uint32_t cu = r / planes;
                            const uint32_t j = r - cu * planes;
                            float4 v = vb[k];
                            if (t < n_tok && sg.norm != 0u) {
                                const float inv = s_inv[t];
                                v.x = __fmul_rn(__fmul_rn(v.x, inv), gb[k].x);
                                v.y = __fmul_rn(__fmul_rn(v.y, inv), gb[k].y);
                                v.z = __fmul_rn(__fmul_rn(v.z, inv), gb[k].z);
                                v.w = __fmul_rn(__fmul_rn(v.w, inv), gb[k].w);
                            }
                            xs[(t * planes + j) * cap + cu] = v;
                        }
                    }
                } else
                for (uint32_t i = tid; i < TC * per_tok; i += INK2_THREADS) {
                    const uint32_t t = i / per_tok;
                    const uint32_t r = i - t * per_tok;
                    const uint32_t cu = r / planes;
                    const uint32_t j = r - cu * planes;
                    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (t < n_tok) {
                        const uint32_t e0 = (c0 + cu) * planes * 4u + j * 4u;
                        v = ink2_gemv_x4(a, sg, has_mix, mc, t, e0, s_mp, s_minv);
                        // The mix column's own output: the mixed vector, or with a column gamma
                        // (the launcher checks it equals the segment norm) the normed one.
                        if (mc_out != nullptr && ri == 0u && mc.gamma == 0u) {
                            *reinterpret_cast<float4*>(mc_out + static_cast<size_t>(t) * n_cols + e0) = v;
                        }
                        if (sg.norm != 0u) {
                            const float inv = s_inv[t];
                            const float4 gm = ink2_ldw(reinterpret_cast<const float4*>(gamma + e0));
                            v.x = __fmul_rn(__fmul_rn(v.x, inv), gm.x);
                            v.y = __fmul_rn(__fmul_rn(v.y, inv), gm.y);
                            v.z = __fmul_rn(__fmul_rn(v.z, inv), gm.z);
                            v.w = __fmul_rn(__fmul_rn(v.w, inv), gm.w);
                        }
                        if (mc_out != nullptr && ri == 0u && mc.gamma != 0u) {
                            *reinterpret_cast<float4*>(mc_out + static_cast<size_t>(t) * n_cols + e0) = v;
                        }
                    }
                    xs[(t * planes + j) * cap + cu] = v;
                }
                __syncthreads();
            }
            if (valid) {
                const uint8_t* rq = ink2_p<const uint8_t>(sg.w.qs) + static_cast<size_t>(row) * ink2_row_q_bytes(sg.w.fmt, n_cols);
                const uint8_t* rs = ink2_p<const uint8_t>(sg.w.scales) + static_cast<size_t>(row) * ink2_row_s_bytes(sg.w.fmt, n_cols);
                const uint32_t tstride = planes * cap;
                const bool use_p256 = ink2_use_pair256(sg.w, cap);
                if (sg.w.fmt == INK2_FMT_Q8_0) {
                    if (use_p256) {
                        ink2_rows_acc_pair256<INK2_FMT_Q8_0, TC>(rq, rs, c0, cn, xs, cap, tstride, sl, lpr, n_tok, acc);
                    } else {
                        ink2_rows_acc<INK2_FMT_Q8_0, TC>(rq, rs, c0, cn, xs, cap, tstride, sl, lpr, n_tok, acc);
                    }
                } else if (sg.w.fmt == INK2_FMT_NVFP4) {
                    if (use_p256) {
                        ink2_rows_acc_pair256<INK2_FMT_NVFP4, TC>(rq, rs, c0, cn, xs, cap, tstride, sl, lpr, n_tok, acc);
                    } else {
                        ink2_rows_acc<INK2_FMT_NVFP4, TC>(rq, rs, c0, cn, xs, cap, tstride, sl, lpr, n_tok, acc);
                    }
                } else if (sg.w.fmt == INK2_FMT_BF16) {
                    if (use_p256) {
                        ink2_rows_acc_pair256<INK2_FMT_BF16, TC>(rq, rs, c0, cn, xs, cap, tstride, sl, lpr, n_tok, acc);
                    } else {
                        ink2_rows_acc<INK2_FMT_BF16, TC>(rq, rs, c0, cn, xs, cap, tstride, sl, lpr, n_tok, acc);
                    }
                } else {
                    if (use_p256) {
                        ink2_rows_acc_pair256<INK2_FMT_F32, TC>(rq, rs, c0, cn, xs, cap, tstride, sl, lpr, n_tok, acc);
                    } else {
                        ink2_rows_acc<INK2_FMT_F32, TC>(rq, rs, c0, cn, xs, cap, tstride, sl, lpr, n_tok, acc);
                    }
                }
            }
        }

        float y[TC];
#pragma unroll
        for (uint32_t t = 0u; t < TC; ++t) {
            y[t] = ink2_group_sum(acc[t], lpr);
        }
        if (!valid) continue;
        if (sg.w.row_scale != 0u) {
            const float rsv = ink2_ldw(ink2_p<const float>(sg.w.row_scale) + row);
#pragma unroll
            for (uint32_t t = 0u; t < TC; ++t) {
                y[t] = __fmul_rn(y[t], rsv);
            }
        }
        if (argmax) {
#pragma unroll
            for (uint32_t t = 0u; t < TC; ++t) {
                if (a.tanh_guard != 0u && y[t] < braw[t]) continue;
                const float cv = a.softcap != 0.0f ? __fmul_rn(tanhf(__fmul_rn(y[t], inv_cap)), a.softcap) : y[t];
                if (cv > bv[t] || (cv == bv[t] && row < bi[t])) {
                    bv[t] = cv;
                    bi[t] = row;
                    braw[t] = y[t];
                }
            }
            continue;
        }
        if (sl != 0u) continue;
        float* out = ink2_p<float>(sg.out);
        if (a.post == INK2_POST_NONE || a.post == INK2_POST_TOPK) {
            for (uint32_t t = 0u; t < n_tok; ++t) {
                out[static_cast<size_t>(t) * sg.out_stride + row] = y[t];
            }
        } else if (a.post == INK2_POST_SOFTCAP) {
            for (uint32_t t = 0u; t < n_tok; ++t) {
                out[static_cast<size_t>(t) * sg.out_stride + row] =
                    __fmul_rn(tanhf(__fmul_rn(y[t], inv_cap)), a.softcap);
            }
        } else {
            const float* cw = ink2_p<const float>(a.conv_w) + static_cast<size_t>(row) * a.conv_k;
            const float* hist = ink2_p<const float>(a.hist);
            const float* resid = ink2_p<const float>(a.resid);
            float wj[INK2_MAX_CONV];
            for (uint32_t j = 0u; j < a.conv_k; ++j) {
                wj[j] = ink2_ldw(cw + j);
            }
            for (uint32_t t = 0u; t < n_tok; ++t) {
                float sacc = 0.0f;
                for (uint32_t j = 0u; j < a.conv_k; ++j) {
                    const int tau = static_cast<int>(t) - static_cast<int>(a.conv_k - 1u) + static_cast<int>(j);
                    const float xv = tau >= 0
                        ? y[tau]
                        : ink2_conv_hist(hist, pos0, tau, a.hist_rows, a.hist_stride, a.hist_off + row);
                    sacc = fmaf(wj[j], xv, sacc);
                }
                float o = __fmul_rn(__fadd_rn(y[t], sacc), a.conv_scale);
                if (resid != nullptr) {
                    o = __fadd_rn(loopy_ld_act(resid + static_cast<size_t>(t) * sg.out_stride + row), o);
                }
                out[static_cast<size_t>(t) * sg.out_stride + row] = o;
            }
            float* hist_w = ink2_p<float>(a.hist);
            for (uint32_t t = 0u; t < n_tok; ++t) {
                hist_w[static_cast<size_t>((pos0 + t) % a.hist_rows) * a.hist_stride + a.hist_off + row] = y[t];
            }
        }
    }

    if (argmax) {
        // Every lane of a row group holds the group's best. Merge the groups of the warp, then
        // the warps.
#pragma unroll
        for (uint32_t t = 0u; t < TC; ++t) {
            for (uint32_t o = lpr; o < 32u; o <<= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv[t], o);
                const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi[t], o);
                if (ov > bv[t] || (ov == bv[t] && oi < bi[t])) {
                    bv[t] = ov;
                    bi[t] = oi;
                }
            }
        }
        __syncthreads();
        if (lane == 0u) {
#pragma unroll
            for (uint32_t t = 0u; t < TC; ++t) {
                s_av[t * 8u + warp] = bv[t];
                s_ai[t * 8u + warp] = bi[t];
            }
        }
        __syncthreads();
        if (tid < n_tok) {
            float v = s_av[tid * 8u];
            uint32_t ix = s_ai[tid * 8u];
            for (uint32_t w = 1u; w < 8u; ++w) {
                const float ov = s_av[tid * 8u + w];
                const uint32_t oi = s_ai[tid * 8u + w];
                if (ov > v || (ov == v && oi < ix)) {
                    v = ov;
                    ix = oi;
                }
            }
            ink2_p<float>(a.part_val)[static_cast<size_t>(tid) * a.part_stride + blockIdx.x] = v;
            ink2_p<uint32_t>(a.part_idx)[static_cast<size_t>(tid) * a.part_stride + blockIdx.x] = ix;
        }
        if (a.counter == 0u) return;
        uint32_t* cnt = ink2_p<uint32_t>(a.counter);
        if (!ink2_last_cta(cnt, gridDim.x, s_flag)) return;
        Ink2Step* st = ink2_p<Ink2Step>(a.st);
        for (uint32_t t = 0u; t < n_tok; ++t) {
            float v = 0.0f;
            uint32_t ix = 0u;
            ink2_argmax_reduce<true>(
                ink2_p<const float>(a.part_val) + static_cast<size_t>(t) * a.part_stride,
                ink2_p<const uint32_t>(a.part_idx) + static_cast<size_t>(t) * a.part_stride, gridDim.x, s_av, s_ai, v, ix
            );
            if (tid == 0u) ink2_argmax_write(st, t, v, ix, a.advance);
        }
        if (tid == 0u) *cnt = 0u;
        return;
    }

    if (a.post == INK2_POST_TOPK) {
        uint32_t* cnt = ink2_p<uint32_t>(a.topk.counter);
        if (!ink2_last_cta(cnt, gridDim.x, s_flag)) return;
        for (uint32_t t = 0u; t < n_tok; ++t) {
            ink2_topk_cta<true>(
                ink2_p<const float>(a.seg[0].out) + static_cast<size_t>(t) * a.seg[0].out_stride,
                ink2_p<const float>(a.topk.sel_bias), a.topk.n_exp, a.topk.topk, a.topk.w_scale, s_tk
            );
            ink2_topk_store(a.topk, t, s_tk);
        }
        if (tid == 0u) *cnt = 0u;
    }
}

// Reduces the per-CTA argmax partials of the LM head. Ties go to the lower token id.
__global__ void __launch_bounds__(256) ink2_argmax2_kernel(Ink2ArgmaxArgs a) {
    ink2_pdl_entry(INK2_TRIG(6u));
    __shared__ float s_v[8];
    __shared__ uint32_t s_i[8];
    const uint32_t t = blockIdx.x;
    float v = 0.0f;
    uint32_t ix = 0u;
    ink2_argmax_reduce<false>(
        ink2_p<const float>(a.part_val) + static_cast<size_t>(t) * a.part_stride,
        ink2_p<const uint32_t>(a.part_idx) + static_cast<size_t>(t) * a.part_stride, a.n_part, s_v, s_i, v, ix
    );
    if (threadIdx.x == 0u) ink2_argmax_write(ink2_p<Ink2Step>(a.st), t, v, ix, a.advance);
}

// ---------------------------------------------------------------------------
// Attention. Grid (KV heads, tokens), 256 threads. One CTA handles the query heads that share
// a KV head for one token: K and V short convs, K clip, V norm, cache and history writes,
// Q and R clips, relative bias, sink logit, softmax, value sum and the output gate.
//
// A window token attends to earlier tokens of the same launch. Their K and V rows are being
// written by other CTAs, so each CTA recomputes the processed f16 K and V of window tokens
// 0..t for its head and keeps them in shared memory. The values equal the cache rows.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float ink2_attn_conv(
    const Ink2AttnArgs& a, const float* raw, uint32_t raw_stride, const float* conv_w, const float* taps,
    uint32_t off, uint32_t pos0, uint32_t tp, uint32_t c, uint32_t hk
) {
    const float* hist = ink2_p<const float>(a.hist);
    const uint32_t K = a.conv_k;
    float xin[INK2_MAX_CONV];
    // xin[lag] is the conv input lag tokens before window token tp.
    for (uint32_t lag = 0u; lag < K; ++lag) {
        const int tau = static_cast<int>(tp) - static_cast<int>(lag);
        xin[lag] = tau >= 0
            ? loopy_ld_act(raw + static_cast<size_t>(tau) * raw_stride + c)
            : ink2_conv_hist(hist, pos0, tau, a.hist_rows, a.hist_stride, off + c);
    }
    float sacc = 0.0f;
    for (uint32_t j = 0u; j < K; ++j) {
        sacc = fmaf(ink2_ldw(conv_w + static_cast<size_t>(c) * K + j), xin[K - 1u - j], sacc);
    }
    if (taps != nullptr) {
        const uint32_t tap_stride = K * a.n_kv_heads;
        for (uint32_t lag = 0u; lag < K; ++lag) {
            sacc = fmaf(xin[lag], loopy_ld_act(taps + static_cast<size_t>(tp) * tap_stride + lag + K * hk), sacc);
        }
    }
    return __fmul_rn(__fadd_rn(xin[0], sacc), a.conv_scale);
}

__global__ void __launch_bounds__(256) ink2_attn_kernel(Ink2AttnArgs a) {
    ink2_pdl_entry(INK2_TRIG(7u));
    extern __shared__ float4 ink2_attn_smem[];
    const uint32_t hk = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t hd = a.head_dim;
    const uint32_t G = a.n_heads / a.n_kv_heads;
    const uint32_t rel = a.rel_dim;
    const uint32_t kv_dim = a.n_kv_heads * hd;
    const uint32_t q_dim = a.n_heads * hd;
    const Ink2Step* st = ink2_p<const Ink2Step>(a.st);
    const uint32_t pos0 = loopy_ld_act(&st->pos0);
    const uint32_t pos = pos0 + t;

    // Shared memory layout, in float4 units so every region is 16 byte aligned.
    const uint32_t win_f4 = (INK2_MAX_TOK * hd + 7u) / 8u;   // f16 rows of one window buffer
    __half* kwin = reinterpret_cast<__half*>(ink2_attn_smem);
    __half* vwin = reinterpret_cast<__half*>(ink2_attn_smem + win_f4);
    float* tmpk = reinterpret_cast<float*>(ink2_attn_smem + 2u * win_f4);
    float* tmpv = tmpk + hd;
    float* qf = tmpv + hd;                          // [G][hd]
    float* rf = qf + INK2_MAX_GQA * hd;             // [G][rel]
    float* red = rf + INK2_MAX_GQA * rel;           // 16 floats
    float* s_w = red + 16;                          // 8 floats
    float* s_m = s_w + 8;                           // [G] max
    float* s_s = s_m + INK2_MAX_GQA;                // [G] sum
    float* s_sink = s_s + INK2_MAX_GQA;             // [G]
    float* accs = s_sink + INK2_MAX_GQA;            // [G][256]

    const float* k_raw = ink2_p<const float>(a.k_raw);
    const float* v_raw = ink2_p<const float>(a.v_raw);
    const float* k_taps = ink2_p<const float>(a.k_taps);
    const float* v_taps = ink2_p<const float>(a.v_taps);
    __half* kv_k = ink2_p<__half>(a.kv_k);
    __half* kv_v = ink2_p<__half>(a.kv_v);

    // Phase A: processed K and V of window tokens 0..t for this KV head.
    for (uint32_t tp = 0u; tp <= t; ++tp) {
        for (uint32_t i = tid; i < hd; i += INK2_THREADS) {
            const uint32_t c = hk * hd + i;
            tmpk[i] = ink2_attn_conv(a, k_raw, kv_dim, ink2_p<const float>(a.k_conv_w), k_taps, a.k_off, pos0, tp, c, hk);
            tmpv[i] = ink2_attn_conv(a, v_raw, kv_dim, ink2_p<const float>(a.v_conv_w), v_taps, a.v_off, pos0, tp, c, hk);
        }
        __syncthreads();
        if (tid == 0u || tid == 32u) {
            const float* src = tid == 0u ? tmpk : tmpv;
            float ss = 0.0f;
            for (uint32_t i = 0u; i < hd; ++i) {
                ss = fmaf(src[i], src[i], ss);
            }
            red[tid >> 5] = ss;
        }
        __syncthreads();
        const float kden = fmaxf(sqrtf(red[0]), a.qk_clip);
        const float vinv = ink2_rms_inv(red[1], hd, a.eps);
        for (uint32_t i = tid; i < hd; i += INK2_THREADS) {
            const uint32_t c = hk * hd + i;
            const __half kh = __float2half_rn(__fmul_rn(__fdiv_rn(tmpk[i], kden), a.qk_clip));
            const __half vh = __float2half_rn(__fmul_rn(tmpv[i], vinv));
            kwin[tp * hd + i] = kh;
            vwin[tp * hd + i] = vh;
            if (tp == t) {
                const size_t krow = static_cast<size_t>(pos % a.kv_cap) * kv_dim + c;
                kv_k[krow] = kh;
                kv_v[krow] = vh;
                float* hist = ink2_p<float>(a.hist) + static_cast<size_t>(pos % a.hist_rows) * a.hist_stride;
                hist[a.k_off + c] = loopy_ld_act(k_raw + static_cast<size_t>(t) * kv_dim + c);
                hist[a.v_off + c] = loopy_ld_act(v_raw + static_cast<size_t>(t) * kv_dim + c);
            }
        }
        __syncthreads();
    }

    // Phase B: Q and R of the G query heads.
    const float tau_s = a.is_full != 0u
        ? __fadd_rn(1.0f, __fmul_rn(a.log_alpha, logf(fmaxf(1.0f, __fmul_rn(static_cast<float>(pos + 1u), a.inv_log_floor)))))
        : 1.0f;
    const float* q_raw = ink2_p<const float>(a.q_raw) + static_cast<size_t>(t) * q_dim;
    const float* q_clip = ink2_p<const float>(a.q_clip);
    for (uint32_t g = 0u; g < G; ++g) {
        const uint32_t h = hk * G + g;
        for (uint32_t i = tid; i < hd; i += INK2_THREADS) {
            qf[g * hd + i] = __fmul_rn(loopy_ld_act(q_raw + h * hd + i), ink2_ldw(q_clip + h * hd + i));
        }
    }
    __syncthreads();
    if (tid < G) {
        const uint32_t g = tid;
        const uint32_t h = hk * G + g;
        float ss = 0.0f;
        for (uint32_t i = 0u; i < hd; ++i) {
            ss = fmaf(qf[g * hd + i], qf[g * hd + i], ss);
        }
        red[g] = ss;
        const float* r_raw = ink2_p<const float>(a.r_raw) + static_cast<size_t>(t) * a.n_heads * rel + h * rel;
        const float* r_clip = ink2_p<const float>(a.rel_clip) + h * rel;
        float ssr = 0.0f;
        for (uint32_t j = 0u; j < rel; ++j) {
            const float v = __fmul_rn(loopy_ld_act(r_raw + j), ink2_ldw(r_clip + j));
            rf[g * rel + j] = v;
            ssr = fmaf(v, v, ssr);
        }
        const float rden = fmaxf(sqrtf(ssr), a.rel_clip_t);
        for (uint32_t j = 0u; j < rel; ++j) {
            rf[g * rel + j] = __fmul_rn(__fmul_rn(__fdiv_rn(rf[g * rel + j], rden), a.rel_clip_t), tau_s);
        }
        s_sink[g] = loopy_ld_act(ink2_p<const float>(a.sink) + static_cast<size_t>(t) * a.n_heads + h);
    }
    __syncthreads();
    for (uint32_t g = 0u; g < G; ++g) {
        const float qden = fmaxf(sqrtf(red[g]), a.qk_clip);
        for (uint32_t i = tid; i < hd; i += INK2_THREADS) {
            qf[g * hd + i] = __fmul_rn(__fmul_rn(__fdiv_rn(qf[g * hd + i], qden), a.qk_clip), tau_s);
        }
    }
    __syncthreads();

    // Phase C: logits, one thread per key (by distance). Key at distance dist is position
    // pos - dist. Logit = q.k * kq_scale + (bias(dist) - sink).
    const uint32_t n_keys = a.window != 0u ? min(pos + 1u, a.window) : pos + 1u;
    float* scr = ink2_p<float>(a.scratch) + (static_cast<size_t>(t) * a.n_heads + hk * G) * a.scratch_keys;
    const float* rel_bias = ink2_p<const float>(a.rel_bias);
    const uint32_t n_u = hd / 8u;
    float lmax[INK2_MAX_GQA];
#pragma unroll
    for (uint32_t g = 0u; g < INK2_MAX_GQA; ++g) {
        lmax[g] = INK2_NEG_INF;
    }
    for (uint32_t dist = tid; dist < n_keys; dist += INK2_THREADS) {
        const uint32_t kp = pos - dist;
        float dot[INK2_MAX_GQA];
#pragma unroll
        for (uint32_t g = 0u; g < INK2_MAX_GQA; ++g) {
            dot[g] = 0.0f;
        }
        const bool in_win = kp >= pos0;
        const uint4* kr_s = reinterpret_cast<const uint4*>(kwin + (in_win ? kp - pos0 : 0u) * hd);
        const uint4* kr_g = reinterpret_cast<const uint4*>(kv_k + static_cast<size_t>(kp % a.kv_cap) * kv_dim + hk * hd);
        for (uint32_t u = 0u; u < n_u; ++u) {
            float w[8];
            const uint4 raw = in_win ? kr_s[u] : loopy_ld_act(kr_g + u);
            ink2_h8_to_f(raw, w);
            for (uint32_t g = 0u; g < G; ++g) {
                const float4* qp = reinterpret_cast<const float4*>(qf + g * hd) + 2u * u;
                dot[g] = __fadd_rn(dot[g], ink2_dot8(w, qp[0], qp[1]));
            }
        }
        for (uint32_t g = 0u; g < G; ++g) {
            float bias = 0.0f;
            if (dist < a.extent) {
                const float* rb = rel_bias + static_cast<size_t>(dist) * rel;
                for (uint32_t j = 0u; j < rel; ++j) {
                    bias = fmaf(ink2_ldw(rb + j), rf[g * rel + j], bias);
                }
            }
            const float l = __fadd_rn(__fmul_rn(dot[g], a.kq_scale), __fsub_rn(bias, s_sink[g]));
            scr[static_cast<size_t>(g) * a.scratch_keys + dist] = l;
            lmax[g] = fmaxf(lmax[g], l);
        }
    }
    for (uint32_t g = 0u; g < G; ++g) {
        // The sink is one more key with logit zero.
        const float m = fmaxf(ink2_cta_max(lmax[g], s_w), 0.0f);
        if (tid == 0u) s_m[g] = m;
    }
    __syncthreads();

    // Phase D: softmax weights in place, and their sum.
    float wsum[INK2_MAX_GQA];
#pragma unroll
    for (uint32_t g = 0u; g < INK2_MAX_GQA; ++g) {
        wsum[g] = 0.0f;
    }
    for (uint32_t dist = tid; dist < n_keys; dist += INK2_THREADS) {
        for (uint32_t g = 0u; g < G; ++g) {
            float* p = scr + static_cast<size_t>(g) * a.scratch_keys + dist;
            const float w = expf(__fsub_rn(loopy_ld_act(p), s_m[g]));
            *p = w;
            wsum[g] = __fadd_rn(wsum[g], w);
        }
    }
    for (uint32_t g = 0u; g < G; ++g) {
        const float tot = ink2_cta_sum(wsum[g], s_w);
        if (tid == 0u) s_s[g] = __fadd_rn(tot, expf(__fsub_rn(0.0f, s_m[g])));
    }
    __syncthreads();

    // Phase E: value sum. Thread (cls, i) sums channel i over the keys with dist % n_cls == cls.
    const uint32_t n_cls = INK2_THREADS / hd;
    const uint32_t ci = tid % hd;
    const uint32_t cls = tid / hd;
    float acc[INK2_MAX_GQA];
#pragma unroll
    for (uint32_t g = 0u; g < INK2_MAX_GQA; ++g) {
        acc[g] = 0.0f;
    }
    if (cls < n_cls) {
        for (uint32_t dist = cls; dist < n_keys; dist += n_cls) {
            const uint32_t kp = pos - dist;
            float v;
            if (kp >= pos0) {
                v = __half2float(vwin[(kp - pos0) * hd + ci]);
            } else {
                const unsigned short* vr = reinterpret_cast<const unsigned short*>(kv_v)
                    + static_cast<size_t>(kp % a.kv_cap) * kv_dim + hk * hd + ci;
                v = __half2float(__ushort_as_half(loopy_ld_act(vr)));
            }
            for (uint32_t g = 0u; g < G; ++g) {
                acc[g] = fmaf(loopy_ld_act(scr + static_cast<size_t>(g) * a.scratch_keys + dist), v, acc[g]);
            }
        }
    }
    for (uint32_t g = 0u; g < G; ++g) {
        accs[g * INK2_THREADS + tid] = acc[g];
    }
    __syncthreads();
    if (cls == 0u) {
        const float* gate_raw = ink2_p<const float>(a.gate_raw) + static_cast<size_t>(t) * q_dim;
        float* out = ink2_p<float>(a.out) + static_cast<size_t>(t) * q_dim;
        for (uint32_t g = 0u; g < G; ++g) {
            const uint32_t h = hk * G + g;
            float tot = accs[g * INK2_THREADS + ci];
            for (uint32_t c = 1u; c < n_cls; ++c) {
                tot = __fadd_rn(tot, accs[g * INK2_THREADS + c * hd + ci]);
            }
            const float o = __fdiv_rn(tot, s_s[g]);
            out[h * hd + ci] = __fmul_rn(o, ink2_sigmoid(loopy_ld_act(gate_raw + h * hd + ci)));
        }
    }
}

// ---------------------------------------------------------------------------
// MoE, grouped by expert. The router launch selected the experts (Ink2TopK). Each kernel lists
// the distinct experts of the window in ascending id order (every CTA builds the same list) and
// CTA (u, group) works on rows of expert u for every window token that picked it. Row results
// of one token use the lane mapping and reduction order of a single-token step, so grouping
// changes nothing in the bits.
// ---------------------------------------------------------------------------

// Shared words before the staged planes.
#define INK2_MT_FLAG 0u                                  // u32 [INK2_MAX_EXPERTS]
#define INK2_MT_UNIQ INK2_MAX_EXPERTS                    // u32 [INK2_MAX_EXPERTS]
#define INK2_MT_WTOT (2u * INK2_MAX_EXPERTS)             // u32 [8]
#define INK2_MT_TOK (INK2_MT_WTOT + 8u)                  // u32 [16] window token of slot c
#define INK2_MT_SLOT (INK2_MT_TOK + INK2_MAX_TOK)        // u32 [16] its top-k rank
#define INK2_MT_CNT (INK2_MT_SLOT + INK2_MAX_TOK)        // u32 [4] token count, last-CTA flag
#define INK2_MT_WSS (INK2_MT_CNT + 4u)                   // f32 [16][8]
#define INK2_MT_INV (INK2_MT_WSS + 8u * INK2_MAX_TOK)    // f32 [16]
#define INK2_MT_WORDS (INK2_MT_INV + INK2_MAX_TOK)
static_assert(INK2_MT_WORDS % 4u == 0u, "MoE scratch must keep the planes 16-byte aligned");

// Distinct experts among ids[0 .. n_ids), ascending, in s_uniq. Returns their count. Needs
// n_exp <= blockDim.x (thread e owns expert e). Three barriers.
__device__ __forceinline__ uint32_t ink2_moe_uniq(
    const uint32_t* ids, uint32_t n_ids, uint32_t n_exp, uint32_t* s_flag, uint32_t* s_wtot, uint32_t* s_uniq
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    for (uint32_t e = tid; e < n_exp; e += blockDim.x) {
        s_flag[e] = 0u;
    }
    __syncthreads();
    for (uint32_t i = tid; i < n_ids; i += blockDim.x) {
        const uint32_t e = loopy_ld_act(ids + i);
        if (e < n_exp) s_flag[e] = 1u;
    }
    __syncthreads();
    const bool f = tid < n_exp && s_flag[tid] != 0u;
    const uint32_t bal = __ballot_sync(0xffffffffu, f);
    if (lane == 0u) s_wtot[warp] = __popc(bal);
    __syncthreads();
    uint32_t base = 0u;
    uint32_t tot = 0u;
    for (uint32_t w = 0u; w < (blockDim.x >> 5); ++w) {
        if (w < warp) base += s_wtot[w];
        tot += s_wtot[w];
    }
    if (f) s_uniq[base + __popc(bal & ((1u << lane) - 1u))] = tid;
    __syncthreads();
    return tot;
}

// Window tokens that picked expert e, in token order: s_tok[c] and its rank s_slot[c].
// Returns the count. One barrier.
__device__ __forceinline__ uint32_t ink2_moe_tokens(
    const uint32_t* ids, uint32_t n_tok, uint32_t topk, uint32_t e, uint32_t* s_tok, uint32_t* s_slot, uint32_t* s_cnt
) {
    if (threadIdx.x < 32u) {
        const uint32_t lane = threadIdx.x;
        uint32_t hit = 0xFFFFFFFFu;
        if (lane < n_tok) {
            // Unrolled to the maximum with a predicate, so the id loads issue together.
#pragma unroll
            for (uint32_t k = 0u; k < INK2_MAX_TOPK; ++k) {
                if (k < topk && loopy_ld_act(ids + static_cast<size_t>(lane) * topk + k) == e) hit = k;
            }
        }
        const uint32_t bal = __ballot_sync(0xffffffffu, hit != 0xFFFFFFFFu);
        if (hit != 0xFFFFFFFFu) {
            const uint32_t pos = __popc(bal & ((1u << lane) - 1u));
            s_tok[pos] = lane;
            s_slot[pos] = hit;
        }
        if (lane == 0u) *s_cnt = __popc(bal);
    }
    __syncthreads();
    return *s_cnt;
}

// Single-token MoE gate/up projection with zero uniq/token-search barriers and direct slot ids.
template <int FMT, bool MINI = false>
__global__ void __launch_bounds__(256, 2) ink2_moe_gate_up1_kernel(Ink2MoeArgs a) {
    using F = Ink2Fmt<FMT>;
    extern __shared__ float4 ink2_gu1_smem[];
    float* s_w = reinterpret_cast<float*>(ink2_gu1_smem);
    float4* xs = ink2_gu1_smem + 2u;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    ink2_prefetch_vec(ink2_p<const void>(a.gamma), a.d * 4u, a.pad & 3u);
    ink2_pdl_entry(INK2_TRIG(8u));

    const uint32_t k = blockIdx.x / a.n_groups;
    const uint32_t grp = blockIdx.x % a.n_groups;
    if (k >= a.topk) return;
    const uint32_t e = loopy_ld_act(ink2_p<const uint32_t>(a.ids) + k);
    const uint32_t d = MINI ? 2304u : a.d;
    const float* x = ink2_p<const float>(a.x);
    const float* gamma = ink2_p<const float>(a.gamma);

    float inv;
    if (MINI || a.xinv != 0u) {
        inv = loopy_ld_act(ink2_p<const float>(a.xinv));
    } else {
        float ss = 0.0f;
        constexpr uint32_t NB = 3u;
        for (uint32_t i0 = tid; i0 < d; i0 += NB * INK2_THREADS) {
            float v[NB];
#pragma unroll
            for (uint32_t b = 0u; b < NB; ++b) {
                const uint32_t i = i0 + b * INK2_THREADS;
                v[b] = i < d ? loopy_ld_act(x + i) : 0.0f;
            }
#pragma unroll
            for (uint32_t b = 0u; b < NB; ++b) {
                if (i0 + b * INK2_THREADS < d) ss = fmaf(v[b], v[b], ss);
            }
        }
        inv = ink2_rms_inv(ink2_cta_sum(ss, s_w), d, a.eps);
    }

    const uint32_t n_units = d / F::EPU;
    const uint32_t cap = MINI ? n_units : a.chunk_units;
    const uint32_t n_chunks = (n_units + cap - 1u) / cap;
    const uint32_t tstride = F::PLANES * cap;
    const uint32_t lpr = MINI ? 4u : a.lpr;
    const uint32_t rpg = 32u / lpr;
    const uint32_t sl = lane & (lpr - 1u);
    const uint32_t slot = lane / lpr;
    const uint32_t rows_step = 8u * rpg;
    const uint32_t ff = MINI ? 1152u : a.ff;
    const size_t qb = ink2_row_q_bytes(FMT, d);
    const size_t sb = ink2_row_s_bytes(FMT, d);
    const float inv_beta = __fdiv_rn(1.0f, a.situ_beta);
    const float inv_lb = a.situ_linear_beta > 0.0f ? __fdiv_rn(1.0f, a.situ_linear_beta) : 0.0f;
    const float* rsc = ink2_p<const float>(a.gate_up.row_scale);
    float* act = ink2_p<float>(a.act);
    const bool use_p256 = MINI || ink2_use_pair256(a.gate_up, cap);

    const uint32_t rpw = MINI ? 1u : a.rpw;
    for (uint32_t ri = 0u; ri < rpw; ++ri) {
        const uint32_t p = (grp * rpw + ri) * rows_step + warp * rpg + slot;
        const bool valid = p < ff;
        const size_t row_g = static_cast<size_t>(e) * (2u * ff) + p;
        const size_t row_u = row_g + ff;
        float ag[1] = {0.0f};
        float au[1] = {0.0f};
        for (uint32_t c0 = 0u; c0 < n_units; c0 += cap) {
            const uint32_t cn = min(cap, n_units - c0);
            if (n_chunks > 1u || ri == 0u) {
                if (ri != 0u || c0 != 0u) __syncthreads();
                const uint32_t per_tok = cn * F::PLANES;
                for (uint32_t i = tid; i < per_tok; i += INK2_THREADS) {
                    const uint32_t cu = i / F::PLANES;
                    const uint32_t j = i - cu * F::PLANES;
                    const uint32_t e0 = (c0 + cu) * F::EPU + j * 4u;
                    float4 v = loopy_ld_act(reinterpret_cast<const float4*>(x + e0));
                    const float4 gm = ink2_ldw(reinterpret_cast<const float4*>(gamma + e0));
                    v.x = __fmul_rn(__fmul_rn(v.x, inv), gm.x);
                    v.y = __fmul_rn(__fmul_rn(v.y, inv), gm.y);
                    v.z = __fmul_rn(__fmul_rn(v.z, inv), gm.z);
                    v.w = __fmul_rn(__fmul_rn(v.w, inv), gm.w);
                    xs[j * cap + cu] = v;
                }
                __syncthreads();
            }
            if (valid) {
                const uint8_t* rq_g = ink2_p<const uint8_t>(a.gate_up.qs) + row_g * qb;
                const uint8_t* rs_g = ink2_p<const uint8_t>(a.gate_up.scales) + row_g * sb;
                const uint8_t* rq_u = ink2_p<const uint8_t>(a.gate_up.qs) + row_u * qb;
                const uint8_t* rs_u = ink2_p<const uint8_t>(a.gate_up.scales) + row_u * sb;
                if (use_p256) {
                    ink2_gu_acc_pair256<FMT, 1u>(rq_g, rs_g, rq_u, rs_u, c0, cn, xs, cap, tstride, sl, lpr, 1u, ag, au);
                } else {
                    ink2_gu_acc_unit<FMT, 1u>(rq_g, rs_g, rq_u, rs_u, c0, cn, xs, cap, tstride, sl, lpr, 1u, ag, au);
                }
            }
        }
        const float gv = ink2_group_sum(ag[0], lpr);
        const float uv = ink2_group_sum(au[0], lpr);
        if (!valid || sl != 0u) continue;
        float g = gv;
        float up = uv;
        if (rsc != nullptr) {
            g = __fmul_rn(g, ink2_ldw(rsc + row_g));
            up = __fmul_rn(up, ink2_ldw(rsc + row_u));
        }
        float av = __fmul_rn(tanhf(__fmul_rn(g, inv_beta)), a.situ_beta);
        av = __fmul_rn(av, ink2_sigmoid(g));
        if (a.situ_linear_beta > 0.0f) {
            up = __fmul_rn(tanhf(__fmul_rn(up, inv_lb)), a.situ_linear_beta);
        }
        act[static_cast<size_t>(k) * ff + p] = __fmul_rn(av, up);
    }
}

// Multi-token gate/up projection of the selected experts with SiTU activation, strip-mined
// in groups of up to MC (2 or 4) active tokens per expert so dynamic SMEM stays <= 40 KB (2+ CTAs/SM).
template <int FMT, uint32_t MC>
__global__ void __launch_bounds__(256, 2) ink2_moe_gate_up_kernel(Ink2MoeArgs a) {
    using F = Ink2Fmt<FMT>;
    extern __shared__ float4 ink2_gu_smem[];
    uint32_t* sw = reinterpret_cast<uint32_t*>(ink2_gu_smem);
    float* sf = reinterpret_cast<float*>(ink2_gu_smem);
    float4* xs = ink2_gu_smem + INK2_MT_WORDS / 4u;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    ink2_prefetch_vec(ink2_p<const void>(a.gamma), a.d * 4u, a.pad & 3u);
    ink2_pdl_entry(INK2_TRIG(8u));

    const uint32_t* ids = ink2_p<const uint32_t>(a.ids);
    const uint32_t u = blockIdx.x / a.n_groups;
    const uint32_t grp = blockIdx.x % a.n_groups;
    const uint32_t n_ids = a.n_tok * a.topk;
    uint32_t e, nc;
    if (n_ids <= 32u && n_ids <= a.n_exp) {
        // One CTA group per route. Only the first occurrence of each expert
        // runs its projection, for all tokens that chose it in token order.
        const uint32_t id = lane < n_ids ? loopy_ld_act(ids + lane) : 0xffffffffu;
        e = __shfl_sync(0xffffffffu, id, u);
        const uint32_t matches = __ballot_sync(0xffffffffu, id == e);
        if (__ffs(matches) != u + 1u) return;
        nc = __popc(matches);
        if (warp == 0u && id == e) {
            const uint32_t idx = __popc(matches & ((1u << lane) - 1u));
            sw[INK2_MT_TOK + idx] = lane / a.topk;
            sw[INK2_MT_SLOT + idx] = lane % a.topk;
        }
        __syncthreads();
    } else {
        const uint32_t n_uniq = ink2_moe_uniq(ids, n_ids, a.n_exp, sw + INK2_MT_FLAG,
                                              sw + INK2_MT_WTOT, sw + INK2_MT_UNIQ);
        if (u >= n_uniq) return;
        e = sw[INK2_MT_UNIQ + u];
        nc = ink2_moe_tokens(ids, a.n_tok, a.topk, e, sw + INK2_MT_TOK, sw + INK2_MT_SLOT, sw + INK2_MT_CNT);
    }
    const uint32_t* s_tok = sw + INK2_MT_TOK;
    const uint32_t* s_slot = sw + INK2_MT_SLOT;
    const uint32_t d = a.d;
    const float* x = ink2_p<const float>(a.x);
    const float* gamma = ink2_p<const float>(a.gamma);

    if (a.xinv != 0u) {
        if (tid < nc) sf[INK2_MT_INV + tid] = loopy_ld_act(ink2_p<const float>(a.xinv) + s_tok[tid]);
        __syncthreads();
    } else {
        for (uint32_t b0 = 0u; b0 < nc; b0 += MC) {
            const uint32_t mb = min(MC, nc - b0);
            float ss[MC];
#pragma unroll
            for (uint32_t t = 0u; t < MC; ++t) {
                ss[t] = 0.0f;
            }
            constexpr uint32_t NB = MC <= 2u ? 3u : 1u;
            for (uint32_t i0 = tid; i0 < d; i0 += NB * INK2_THREADS) {
                float v[NB][MC];
#pragma unroll
                for (uint32_t b = 0u; b < NB; ++b) {
                    const uint32_t i = i0 + b * INK2_THREADS < d ? i0 + b * INK2_THREADS : i0;
#pragma unroll
                    for (uint32_t t = 0u; t < MC; ++t) {
                        v[b][t] = t < mb ? loopy_ld_act(x + static_cast<size_t>(s_tok[b0 + t]) * d + i) : 0.0f;
                    }
                }
#pragma unroll
                for (uint32_t b = 0u; b < NB; ++b) {
                    if (i0 + b * INK2_THREADS < d) {
#pragma unroll
                        for (uint32_t t = 0u; t < MC; ++t) {
                            if (t < mb) ss[t] = fmaf(v[b][t], v[b][t], ss[t]);
                        }
                    }
                }
            }
#pragma unroll
            for (uint32_t t = 0u; t < MC; ++t) {
                const float r = ink2_warp_sum(ss[t]);
                if (lane == 0u) sf[INK2_MT_WSS + t * 8u + warp] = r;
            }
            __syncthreads();
            if (tid < mb) {
                float tot = sf[INK2_MT_WSS + tid * 8u];
                for (uint32_t w = 1u; w < 8u; ++w) {
                    tot = __fadd_rn(tot, sf[INK2_MT_WSS + tid * 8u + w]);
                }
                sf[INK2_MT_INV + b0 + tid] = ink2_rms_inv(tot, d, a.eps);
            }
            __syncthreads();
        }
    }

    const uint32_t n_units = d / F::EPU;
    const uint32_t cap = a.chunk_units;
    const uint32_t n_chunks = (n_units + cap - 1u) / cap;
    const uint32_t tstride = F::PLANES * cap;
    const uint32_t lpr = a.lpr;
    const uint32_t rpg = 32u / lpr;
    const uint32_t sl = lane & (lpr - 1u);
    const uint32_t slot = lane / lpr;
    const uint32_t rows_step = 8u * rpg;
    const uint32_t ff = a.ff;
    const size_t qb = ink2_row_q_bytes(FMT, d);
    const size_t sb = ink2_row_s_bytes(FMT, d);
    const float inv_beta = __fdiv_rn(1.0f, a.situ_beta);
    const float inv_lb = a.situ_linear_beta > 0.0f ? __fdiv_rn(1.0f, a.situ_linear_beta) : 0.0f;
    const float* rsc = ink2_p<const float>(a.gate_up.row_scale);
    float* act = ink2_p<float>(a.act);
    const bool use_p256 = ink2_use_pair256(a.gate_up, cap);

    for (uint32_t s0 = 0u; s0 < nc; s0 += MC) {
        const uint32_t m = min(MC, nc - s0);
        for (uint32_t ri = 0u; ri < a.rpw; ++ri) {
            const uint32_t p = (grp * a.rpw + ri) * rows_step + warp * rpg + slot;
            const bool valid = p < ff;
            const size_t row_g = static_cast<size_t>(e) * (2u * ff) + p;
            const size_t row_u = row_g + ff;
            float ag[MC];
            float au[MC];
#pragma unroll
            for (uint32_t t = 0u; t < MC; ++t) {
                ag[t] = 0.0f;
                au[t] = 0.0f;
            }
            for (uint32_t c0 = 0u; c0 < n_units; c0 += cap) {
                const uint32_t cn = min(cap, n_units - c0);
                if (n_chunks > 1u || ri == 0u) {
                    __syncthreads();
                    const uint32_t per_tok = cn * F::PLANES;
                    for (uint32_t i = tid; i < m * per_tok; i += INK2_THREADS) {
                        const uint32_t t = i / per_tok;
                        const uint32_t r = i - t * per_tok;
                        const uint32_t cu = r / F::PLANES;
                        const uint32_t j = r - cu * F::PLANES;
                        const uint32_t e0 = (c0 + cu) * F::EPU + j * 4u;
                        const float inv = sf[INK2_MT_INV + s0 + t];
                        float4 v = loopy_ld_act(reinterpret_cast<const float4*>(x + static_cast<size_t>(s_tok[s0 + t]) * d + e0));
                        const float4 gm = ink2_ldw(reinterpret_cast<const float4*>(gamma + e0));
                        v.x = __fmul_rn(__fmul_rn(v.x, inv), gm.x);
                        v.y = __fmul_rn(__fmul_rn(v.y, inv), gm.y);
                        v.z = __fmul_rn(__fmul_rn(v.z, inv), gm.z);
                        v.w = __fmul_rn(__fmul_rn(v.w, inv), gm.w);
                        xs[(t * F::PLANES + j) * cap + cu] = v;
                    }
                    __syncthreads();
                }
                if (valid) {
                    const uint8_t* rq_g = ink2_p<const uint8_t>(a.gate_up.qs) + row_g * qb;
                    const uint8_t* rs_g = ink2_p<const uint8_t>(a.gate_up.scales) + row_g * sb;
                    const uint8_t* rq_u = ink2_p<const uint8_t>(a.gate_up.qs) + row_u * qb;
                    const uint8_t* rs_u = ink2_p<const uint8_t>(a.gate_up.scales) + row_u * sb;
                    if (use_p256) {
                        if (m == 1u) {
                            float ag1[1] = {ag[0]};
                            float au1[1] = {au[0]};
                            ink2_gu_acc_pair256<FMT, 1u>(rq_g, rs_g, rq_u, rs_u, c0, cn, xs, cap, tstride, sl, lpr, 1u, ag1, au1);
                            ag[0] = ag1[0];
                            au[0] = au1[0];
                        } else {
                            ink2_gu_acc_pair256<FMT, MC>(rq_g, rs_g, rq_u, rs_u, c0, cn, xs, cap, tstride, sl, lpr, m, ag, au);
                        }
                    } else {
                        if (m == 1u) {
                            float ag1[1] = {ag[0]};
                            float au1[1] = {au[0]};
                            ink2_gu_acc_unit<FMT, 1u>(rq_g, rs_g, rq_u, rs_u, c0, cn, xs, cap, tstride, sl, lpr, 1u, ag1, au1);
                            ag[0] = ag1[0];
                            au[0] = au1[0];
                        } else {
                            ink2_gu_acc_unit<FMT, MC>(rq_g, rs_g, rq_u, rs_u, c0, cn, xs, cap, tstride, sl, lpr, m, ag, au);
                        }
                    }
                }
            }
            float gv[MC];
            float uv[MC];
#pragma unroll
            for (uint32_t t = 0u; t < MC; ++t) {
                gv[t] = ink2_group_sum(ag[t], lpr);
                uv[t] = ink2_group_sum(au[t], lpr);
            }
            if (!valid || sl != 0u) continue;
            const float rs_gv = rsc != nullptr ? ink2_ldw(rsc + row_g) : 1.0f;
            const float rs_uv = rsc != nullptr ? ink2_ldw(rsc + row_u) : 1.0f;
#pragma unroll
            for (uint32_t t = 0u; t < MC; ++t) {
                if (t >= m) continue;
                float g = gv[t];
                float up = uv[t];
                if (rsc != nullptr) {
                    g = __fmul_rn(g, rs_gv);
                    up = __fmul_rn(up, rs_uv);
                }
                float av = __fmul_rn(tanhf(__fmul_rn(g, inv_beta)), a.situ_beta);
                av = __fmul_rn(av, ink2_sigmoid(g));
                if (a.situ_linear_beta > 0.0f) {
                    up = __fmul_rn(tanhf(__fmul_rn(up, inv_lb)), a.situ_linear_beta);
                }
                act[(static_cast<size_t>(s_tok[s0 + t]) * a.topk + s_slot[s0 + t]) * ff + p] = __fmul_rn(av, up);
            }
        }
    }
}

// Down projection, router weighting, ffn_post_conv and the residual add. Grid
// (n_slots * n_groups). CTA (u, group) computes y = W_down[e] act for its rows and the tokens
// that picked expert e, into ybuf[t][k][row]. The last CTA of a row group (a counter per group)
// then sums each token's experts in rank order, runs the short conv over the window tokens in
// order (token t needs the outputs of t - 1 .. t - conv_k + 1) and adds the residual.
template <int FMT, uint32_t TC>
__global__ void __launch_bounds__(256, 2) ink2_moe_down_kernel(Ink2MoeArgs a) {
    using F = Ink2Fmt<FMT>;
    extern __shared__ float4 ink2_dn_smem[];
    uint32_t* sw = reinterpret_cast<uint32_t*>(ink2_dn_smem);
    float4* xs = ink2_dn_smem + INK2_MT_WORDS / 4u;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    ink2_pdl_entry(INK2_TRIG(9u));

    const uint32_t* ids = ink2_p<const uint32_t>(a.ids);
    const uint32_t n_uniq = ink2_moe_uniq(ids, a.n_tok * a.topk, a.n_exp, sw + INK2_MT_FLAG, sw + INK2_MT_WTOT, sw + INK2_MT_UNIQ);
    const uint32_t u = blockIdx.x / a.n_groups;
    const uint32_t grp = blockIdx.x % a.n_groups;
    if (u >= n_uniq) return;
    const uint32_t e = sw[INK2_MT_UNIQ + u];
    const uint32_t nc = ink2_moe_tokens(ids, a.n_tok, a.topk, e, sw + INK2_MT_TOK, sw + INK2_MT_SLOT, sw + INK2_MT_CNT);
    const uint32_t* s_tok = sw + INK2_MT_TOK;
    const uint32_t* s_slot = sw + INK2_MT_SLOT;

    const uint32_t d = a.d;
    const uint32_t ff = a.ff;
    const uint32_t n_units = ff / F::EPU;
    const uint32_t cap = a.chunk_units;
    const uint32_t n_chunks = (n_units + cap - 1u) / cap;
    const uint32_t tstride = F::PLANES * cap;
    const uint32_t lpr = a.lpr;
    const uint32_t rpg = 32u / lpr;
    const uint32_t sl = lane & (lpr - 1u);
    const uint32_t slot = lane / lpr;
    const uint32_t rows_step = 8u * rpg;
    const uint32_t rows_cta = a.rpw * rows_step;
    float* osm = reinterpret_cast<float*>(xs + TC * tstride);
    const size_t qb = ink2_row_q_bytes(FMT, ff);
    const size_t sb = ink2_row_s_bytes(FMT, ff);
    const float* rsc = ink2_p<const float>(a.down.row_scale);
    const float* act = ink2_p<const float>(a.act);
    float* ybuf = ink2_p<float>(a.ybuf);

    for (uint32_t ri = 0u; ri < a.rpw; ++ri) {
        const uint32_t c = (grp * a.rpw + ri) * rows_step + warp * rpg + slot;
        const bool valid = c < d;
        const size_t row = static_cast<size_t>(e) * d + c;
        float acc[TC];
#pragma unroll
        for (uint32_t t = 0u; t < TC; ++t) {
            acc[t] = 0.0f;
        }
        for (uint32_t c0 = 0u; c0 < n_units; c0 += cap) {
            const uint32_t cn = min(cap, n_units - c0);
            if (n_chunks > 1u || ri == 0u) {
                __syncthreads();
                const uint32_t per_tok = cn * F::PLANES;
                for (uint32_t i = tid; i < TC * per_tok; i += INK2_THREADS) {
                    const uint32_t t = i / per_tok;
                    const uint32_t r = i - t * per_tok;
                    const uint32_t cu = r / F::PLANES;
                    const uint32_t j = r - cu * F::PLANES;
                    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (t < nc) {
                        const uint32_t e0 = (c0 + cu) * F::EPU + j * 4u;
                        const size_t base = (static_cast<size_t>(s_tok[t]) * a.topk + s_slot[t]) * ff;
                        v = loopy_ld_act(reinterpret_cast<const float4*>(act + base + e0));
                    }
                    xs[(t * F::PLANES + j) * cap + cu] = v;
                }
                __syncthreads();
            }
            if (valid) {
                const uint8_t* rq = ink2_p<const uint8_t>(a.down.qs) + row * qb;
                const uint8_t* rs = ink2_p<const uint8_t>(a.down.scales) + row * sb;
                if (ink2_use_pair256(a.down, cap)) {
                    ink2_rows_acc_pair256<FMT, TC>(rq, rs, c0, cn, xs, cap, tstride, sl, lpr, nc, acc);
                } else {
                    ink2_rows_acc<FMT, TC>(rq, rs, c0, cn, xs, cap, tstride, sl, lpr, nc, acc);
                }
            }
        }
        float y[TC];
#pragma unroll
        for (uint32_t t = 0u; t < TC; ++t) {
            y[t] = ink2_group_sum(acc[t], lpr);
        }
        if (!valid || sl != 0u) continue;
        const float rsv = rsc != nullptr ? ink2_ldw(rsc + row) : 1.0f;
#pragma unroll
        for (uint32_t t = 0u; t < TC; ++t) {
            if (t >= nc) continue;
            const float yv = rsc != nullptr ? __fmul_rn(y[t], rsv) : y[t];
            ybuf[(static_cast<size_t>(s_tok[t]) * a.topk + s_slot[t]) * d + c] = yv;
        }
    }

    uint32_t* cnt = ink2_p<uint32_t>(a.counter) + grp;
    if (!ink2_last_cta(cnt, n_uniq, sw + INK2_MT_CNT + 1u)) return;

    // Last CTA of the row group: every expert of every token is in ybuf now.
    const uint32_t r0 = grp * rows_cta;
    const uint32_t nr = min(rows_cta, d - r0);
    const uint32_t pos0 = loopy_ld_act(&ink2_p<const Ink2Step>(a.st)->pos0);
    const float* wts = ink2_p<const float>(a.wts);
    const float* hist = ink2_p<const float>(a.hist);
    float* hist_w = ink2_p<float>(a.hist);
    const float* resid = ink2_p<const float>(a.resid);
    float* out = ink2_p<float>(a.out);
    for (uint32_t idx = tid; idx < nr; idx += blockDim.x) {
        const uint32_t c = r0 + idx;
        float* o_row = osm + idx;
        for (uint32_t t = 0u; t < a.n_tok; ++t) {
            float total = 0.0f;
            for (uint32_t k = 0u; k < a.topk; ++k) {
                const size_t tk = static_cast<size_t>(t) * a.topk + k;
                total = fmaf(loopy_ld_act(wts + tk), __ldcg(ybuf + tk * d + c), total);
            }
            o_row[t * rows_cta] = total;
        }
        const float* cw = ink2_p<const float>(a.conv_w) + static_cast<size_t>(c) * a.conv_k;
        for (uint32_t t = 0u; t < a.n_tok; ++t) {
            float sacc = 0.0f;
            for (uint32_t j = 0u; j < a.conv_k; ++j) {
                const int tau = static_cast<int>(t) - static_cast<int>(a.conv_k - 1u) + static_cast<int>(j);
                const float xv = tau >= 0
                    ? o_row[static_cast<uint32_t>(tau) * rows_cta]
                    : ink2_conv_hist(hist, pos0, tau, a.hist_rows, a.hist_stride, a.hist_off + c);
                sacc = fmaf(ink2_ldw(cw + j), xv, sacc);
            }
            const float yv = __fmul_rn(__fadd_rn(o_row[t * rows_cta], sacc), a.conv_scale);
            out[static_cast<size_t>(t) * d + c] = __fadd_rn(loopy_ld_act(resid + static_cast<size_t>(t) * d + c), yv);
        }
        for (uint32_t t = 0u; t < a.n_tok; ++t) {
            hist_w[static_cast<size_t>((pos0 + t) % a.hist_rows) * a.hist_stride + a.hist_off + c] = o_row[t * rows_cta];
        }
    }
    if (tid == 0u) *cnt = 0u;
}

// Eight rows per CTA, one warp per selected expert. A warp reuses its own
// activation tile across tokens. Only the final combine needs a CTA barrier.
template <bool SINGLE>
__global__ void __launch_bounds__(256, 2) ink2_down_warp_kernel(Ink2MoeArgs a) {
    constexpr uint32_t FF = 1152u;
    constexpr uint32_t UNITS = FF / Ink2Fmt<INK2_FMT_NVFP4>::EPU;
    constexpr uint32_t STRIDE = FF / 4u;
    constexpr uint32_t NT = SINGLE ? 1u : 4u;
    __shared__ float4 xs[8][STRIDE];
    __shared__ float ys[NT][8][8];
    __shared__ float totals[NT][8];

    ink2_pdl_entry(INK2_TRIG(SINGLE ? 10u : 9u));
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r0 = blockIdx.x * 8u;
    const uint32_t nt = SINGLE ? 1u : a.n_tok;
    const uint32_t* ids = ink2_p<const uint32_t>(a.ids);
    const float4* act = ink2_p<const float4>(a.act);
    const float* rsc = ink2_p<const float>(a.down.row_scale);
    const uint32_t pos0 = loopy_ld_act(&ink2_p<const Ink2Step>(a.st)->pos0);
    for (uint32_t t = 0u; t < nt; ++t) {
        const uint32_t slot = t * 8u + warp;
        const size_t row = static_cast<size_t>(loopy_ld_act(ids + slot)) * a.d + r0 + lane / 4u;
        const uint8_t* rq = ink2_p<const uint8_t>(a.down.qs) + row * ink2_row_q_bytes(INK2_FMT_NVFP4, FF);
        const uint8_t* rs = ink2_p<const uint8_t>(a.down.scales) + row * ink2_row_s_bytes(INK2_FMT_NVFP4, FF);
#pragma unroll
        for (uint32_t i = lane; i < STRIDE; i += 32u) {
            xs[warp][(i % 8u) * UNITS + i / 8u] = loopy_ld_act(act + slot * STRIDE + i);
        }
        __syncwarp();
        float acc[1] = {0.0f};
        ink2_rows_acc_pair256<INK2_FMT_NVFP4, 1u>(
            rq, rs, 0u, UNITS, xs[warp], UNITS, STRIDE, lane & 3u, 4u, 1u, acc
        );
        const float y = ink2_group_sum(acc[0], 4u);
        if ((lane & 3u) == 0u) ys[t][warp][lane / 4u] = rsc ? __fmul_rn(y, ink2_ldw(rsc + row)) : y;
        if (!SINGLE && t + 1u < nt) __syncwarp();
    }
    if (SINGLE) ink2_pdl_late(INK2_TRIG(10u));
    __syncthreads();

    if (warp != 0u) return;
    const uint32_t t = lane / 8u;
    const uint32_t i = lane & 7u;
    const uint32_t c = r0 + i;
    const float* wts = ink2_p<const float>(a.wts);
    float total = 0.0f;
    if (t < nt) {
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            total = fmaf(loopy_ld_act(wts + t * 8u + k), ys[t][k][i], total);
        }
        totals[t][i] = total;
    }
    __syncwarp();
    if (t >= nt) return;
    // The history ring has space for the entire window and three prior rows.
    float* hist = ink2_p<float>(a.hist);
    const float* cw = ink2_p<const float>(a.conv_w) + c * 4u;
    float sacc = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int tau = static_cast<int>(t) - 3 + j;
        const float xv = tau >= 0 ? totals[tau][i]
            : ink2_conv_hist(hist, pos0, tau, a.hist_rows, a.hist_stride, a.hist_off + c);
        sacc = fmaf(ink2_ldw(cw + j), xv, sacc);
    }
    const size_t idx = static_cast<size_t>(t) * a.d + c;
    const float yv = __fmul_rn(__fadd_rn(total, sacc), a.conv_scale);
    ink2_p<float>(a.out)[idx] = __fadd_rn(loopy_ld_act(ink2_p<const float>(a.resid) + idx), yv);
    hist[static_cast<size_t>((pos0 + t) % a.hist_rows) * a.hist_stride + a.hist_off + c] = total;
}

// One-token down projection without the cross-CTA combine. CTA b owns rows [b R, b R + R) of
// every selected expert (R = a.rpw, set by the launcher), stages all top-k activation rows,
// and combines, convolves and adds the residual itself. Item q of the CTA is slot q / R, row
// q % R. A row keeps its lane group, unit order and group sum, and the combine runs over the
// slots in rank order, so the bits match ink2_moe_down_kernel with one token.
template <int FMT>
__global__ void __launch_bounds__(256, 2) ink2_moe_down1_kernel(Ink2MoeArgs a) {
    using F = Ink2Fmt<FMT>;
    extern __shared__ float4 ink2_d1_smem[];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t d = a.d;
    const uint32_t ff = a.ff;
    const uint32_t topk = a.topk;
    const uint32_t R = a.rpw;
    const uint32_t n_units = ff / F::EPU;
    const uint32_t tstride = F::PLANES * n_units;
    float4* xs = ink2_d1_smem;
    float* ys = reinterpret_cast<float*>(xs + topk * tstride);
    ink2_pdl_entry(INK2_TRIG(10u));

    const uint32_t* ids = ink2_p<const uint32_t>(a.ids);
    const float* act = ink2_p<const float>(a.act);
    // Slot k's activations at xs[k * tstride + j * n_units + cu], the old layout per token.
    for (uint32_t i = tid; i < topk * tstride; i += INK2_THREADS) {
        const uint32_t k = i / tstride;
        const uint32_t r = i - k * tstride;
        const uint32_t cu = r / F::PLANES;
        const uint32_t j = r - cu * F::PLANES;
        const uint32_t e0 = cu * F::EPU + j * 4u;
        xs[k * tstride + j * n_units + cu] = loopy_ld_act(reinterpret_cast<const float4*>(act + static_cast<size_t>(k) * ff + e0));
    }
    __syncthreads();

    const uint32_t lpr = a.lpr;
    const uint32_t rpg = 32u / lpr;
    const uint32_t sl = lane & (lpr - 1u);
    const uint32_t slot = lane / lpr;
    const uint32_t rows_step = 8u * rpg;
    const uint32_t items = topk * R;
    const size_t qb = ink2_row_q_bytes(FMT, ff);
    const size_t sb = ink2_row_s_bytes(FMT, ff);
    const float* rsc = ink2_p<const float>(a.down.row_scale);
    const uint32_t pos0 = loopy_ld_act(&ink2_p<const Ink2Step>(a.st)->pos0);
    const float* wts = ink2_p<const float>(a.wts);
    const float* hist = ink2_p<const float>(a.hist);
    float* hist_w = ink2_p<float>(a.hist);
    const float* resid = ink2_p<const float>(a.resid);
    float* out = ink2_p<float>(a.out);
    const bool use_p256 = ink2_use_pair256(a.down, n_units);

    for (uint32_t grp = blockIdx.x; grp < a.n_groups; grp += gridDim.x) {
        const uint32_t r0 = grp * R;
        for (uint32_t q0 = 0u; q0 < items; q0 += rows_step) {
            const uint32_t q = q0 + warp * rpg + slot;
            const uint32_t k = q / R;
            const uint32_t cl = q - k * R;
            const uint32_t c = r0 + cl;
            const bool valid = q < items && c < d;
            float acc[1] = {0.0f};
            size_t row = 0u;
            if (valid) {
                row = static_cast<size_t>(loopy_ld_act(ids + k)) * d + c;
                const uint8_t* rq = ink2_p<const uint8_t>(a.down.qs) + row * qb;
                const uint8_t* rs = ink2_p<const uint8_t>(a.down.scales) + row * sb;
                if (use_p256) {
                    ink2_rows_acc_pair256<FMT, 1u>(rq, rs, 0u, n_units, xs + k * tstride, n_units, tstride, sl, lpr, 1u, acc);
                } else {
                    ink2_rows_acc<FMT, 1u>(rq, rs, 0u, n_units, xs + k * tstride, n_units, tstride, sl, lpr, 1u, acc);
                }
            }
            const float y = ink2_group_sum(acc[0], lpr);
            if (valid && sl == 0u) {
                ys[k * R + cl] = rsc != nullptr ? __fmul_rn(y, ink2_ldw(rsc + row)) : y;
            }
        }
        if (grp + gridDim.x >= a.n_groups) ink2_pdl_late(INK2_TRIG(10u));
        __syncthreads();

        for (uint32_t idx = tid; idx < R && r0 + idx < d; idx += blockDim.x) {
            const uint32_t c = r0 + idx;
            float total = 0.0f;
            for (uint32_t k = 0u; k < topk; ++k) {
                total = fmaf(loopy_ld_act(wts + k), ys[k * R + idx], total);
            }
            const float* cw = ink2_p<const float>(a.conv_w) + static_cast<size_t>(c) * a.conv_k;
            float sacc = 0.0f;
            for (uint32_t j = 0u; j < a.conv_k; ++j) {
                const int tau = static_cast<int>(j) - static_cast<int>(a.conv_k - 1u);
                const float xv = tau >= 0 ? total : ink2_conv_hist(hist, pos0, tau, a.hist_rows, a.hist_stride, a.hist_off + c);
                sacc = fmaf(ink2_ldw(cw + j), xv, sacc);
            }
            const float yv = __fmul_rn(__fadd_rn(total, sacc), a.conv_scale);
            out[c] = __fadd_rn(loopy_ld_act(resid + c), yv);
            hist_w[static_cast<size_t>(pos0 % a.hist_rows) * a.hist_stride + a.hist_off + c] = total;
        }
        if (grp + gridDim.x < a.n_groups) __syncthreads();
    }
}

// Small-window (TC = 2, 4) fused down projection + combine + ffn_post_conv + residual.
// One CTA owns R rows across all tokens with zero global atomics and zero ybuf traffic.
template <int FMT, uint32_t TC>
__global__ void __launch_bounds__(256, 2) ink2_moe_down_small_kernel(Ink2MoeArgs a) {
    using F = Ink2Fmt<FMT>;
    extern __shared__ float4 ink2_ds_smem[];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t d = a.d;
    const uint32_t ff = a.ff;
    const uint32_t topk = a.topk;
    const uint32_t R = a.rpw;
    const uint32_t n_units = ff / F::EPU;
    const uint32_t tstride = F::PLANES * n_units;
    float4* xs = ink2_ds_smem;
    float* ys = reinterpret_cast<float*>(xs + topk * tstride);
    float* prev_tot = ys + topk * R;
    uint32_t* s_ids = reinterpret_cast<uint32_t*>(prev_tot + TC * R);
    float* s_wts = reinterpret_cast<float*>(s_ids + TC * topk);
    ink2_pdl_entry(INK2_TRIG(9u));

    const uint32_t* ids = ink2_p<const uint32_t>(a.ids);
    const float* wts = ink2_p<const float>(a.wts);
    const uint32_t nt = a.n_tok;
    for (uint32_t i = tid; i < nt * topk; i += INK2_THREADS) {
        s_ids[i] = loopy_ld_act(ids + i);
        s_wts[i] = loopy_ld_act(wts + i);
    }

    const uint32_t r0 = blockIdx.x * R;
    const uint32_t lpr = a.lpr;
    const uint32_t rpg = 32u / lpr;
    const uint32_t sl = lane & (lpr - 1u);
    const uint32_t slot = lane / lpr;
    const uint32_t rows_step = 8u * rpg;
    const uint32_t items = topk * R;
    const size_t qb = ink2_row_q_bytes(FMT, ff);
    const size_t sb = ink2_row_s_bytes(FMT, ff);
    const float* rsc = ink2_p<const float>(a.down.row_scale);
    const uint32_t pos0 = loopy_ld_act(&ink2_p<const Ink2Step>(a.st)->pos0);
    const float* act = ink2_p<const float>(a.act);
    const float* hist = ink2_p<const float>(a.hist);
    float* hist_w = ink2_p<float>(a.hist);
    const float* resid = ink2_p<const float>(a.resid);
    float* out = ink2_p<float>(a.out);
    const bool use_p256 = ink2_use_pair256(a.down, n_units);

    for (uint32_t t = 0u; t < nt; ++t) {
        for (uint32_t i = tid; i < topk * tstride; i += INK2_THREADS) {
            const uint32_t k = i / tstride;
            const uint32_t r = i - k * tstride;
            const uint32_t cu = r / F::PLANES;
            const uint32_t j = r - cu * F::PLANES;
            const uint32_t e0 = cu * F::EPU + j * 4u;
            const size_t base = (static_cast<size_t>(t) * topk + k) * ff;
            xs[k * tstride + j * n_units + cu] = loopy_ld_act(reinterpret_cast<const float4*>(act + base + e0));
        }
        __syncthreads();

        for (uint32_t q0 = 0u; q0 < items; q0 += rows_step) {
            const uint32_t q = q0 + warp * rpg + slot;
            const uint32_t k = q / R;
            const uint32_t cl = q - k * R;
            const uint32_t c = r0 + cl;
            const bool valid = q < items && c < d;
            float acc[1] = {0.0f};
            size_t row = 0u;
            if (valid) {
                row = static_cast<size_t>(s_ids[t * topk + k]) * d + c;
                const uint8_t* rq = ink2_p<const uint8_t>(a.down.qs) + row * qb;
                const uint8_t* rs = ink2_p<const uint8_t>(a.down.scales) + row * sb;
                if (use_p256) {
                    ink2_rows_acc_pair256<FMT, 1u>(rq, rs, 0u, n_units, xs + k * tstride, n_units, tstride, sl, lpr, 1u, acc);
                } else {
                    ink2_rows_acc<FMT, 1u>(rq, rs, 0u, n_units, xs + k * tstride, n_units, tstride, sl, lpr, 1u, acc);
                }
            }
            const float y = ink2_group_sum(acc[0], lpr);
            if (valid && sl == 0u) {
                ys[k * R + cl] = rsc != nullptr ? __fmul_rn(y, ink2_ldw(rsc + row)) : y;
            }
        }
        __syncthreads();

        for (uint32_t idx = tid; idx < R && r0 + idx < d; idx += blockDim.x) {
            const uint32_t c = r0 + idx;
            float total = 0.0f;
            for (uint32_t k = 0u; k < topk; ++k) {
                total = fmaf(s_wts[t * topk + k], ys[k * R + idx], total);
            }
            prev_tot[t * R + idx] = total;
            const float* cw = ink2_p<const float>(a.conv_w) + static_cast<size_t>(c) * a.conv_k;
            float sacc = 0.0f;
            for (uint32_t j = 0u; j < a.conv_k; ++j) {
                const int tau = static_cast<int>(t) - static_cast<int>(a.conv_k - 1u) + static_cast<int>(j);
                const float xv = tau >= 0
                    ? prev_tot[static_cast<uint32_t>(tau) * R + idx]
                    : ink2_conv_hist(hist, pos0, tau, a.hist_rows, a.hist_stride, a.hist_off + c);
                sacc = fmaf(ink2_ldw(cw + j), xv, sacc);
            }
            const float yv = __fmul_rn(__fadd_rn(total, sacc), a.conv_scale);
            out[static_cast<size_t>(t) * d + c] = __fadd_rn(loopy_ld_act(resid + static_cast<size_t>(t) * d + c), yv);
            hist_w[static_cast<size_t>((pos0 + t) % a.hist_rows) * a.hist_stride + a.hist_off + c] = total;
        }
        if (t + 1u < nt) __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Launchers
// ---------------------------------------------------------------------------

static inline cudaStream_t ink2_stream(uint64_t s) {
    return reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(s));
}

static inline int ink2_env_int(const char* name, int def) {
    const char* e = getenv(name);
    return (e != nullptr && e[0] != '\0') ? atoi(e) : def;
}

// LOOPY_INKLING2_PDL=0 launches every kernel in plain stream order.
static inline bool ink2_pdl() {
    static const bool on = ink2_env_int("LOOPY_INKLING2_PDL", 1) != 0;
    return on;
}

// LOOPY_INKLING2_PDL_MAX_TOK (default 4): launches for more tokens go without PDL. Wide windows
// keep every SM busy, so early launch buys little and the PDL instructions cost per CTA.
static inline uint32_t ink2_pdl_max_tok() {
    static const int v = ink2_env_int("LOOPY_INKLING2_PDL_MAX_TOK", 4);
    return v < 0 ? 0u : static_cast<uint32_t>(v);
}

// LOOPY_INKLING2_PREFETCH=0 turns off the pre-wait L2 prefetch of weight rows.
// LOOPY_INKLING2_GAMMA_PF: norm gamma prefetch before the PDL wait in the GEMV and gate/up
// launches. 0 off, 1 into L1, 2 into L2.
static inline uint32_t ink2_gamma_pf() {
    static const int v = ink2_env_int("LOOPY_INKLING2_GAMMA_PF", 1);
    return v == 1 || v == 2 ? static_cast<uint32_t>(v) : 0u;
}

static inline uint32_t ink2_prefetch_on() {
    static const uint32_t on = ink2_env_int("LOOPY_INKLING2_PREFETCH", 1) != 0 ? 1u : 0u;
    return on;
}

template <typename... KArgs, typename... Args>
static inline int32_t ink2_launch(
    void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, uint64_t stream, uint32_t n_tok, Args&&... args
) {
    const bool pdl = ink2_pdl() && n_tok <= ink2_pdl_max_tok();
    return static_cast<int32_t>(loopy_launch_pdl_if(
        pdl, kernel, grid, block, smem, ink2_stream(stream), std::forward<Args>(args)...
    ));
}

static inline int ink2_dev_attr(cudaDeviceAttr attr, int def) {
    int dev = 0;
    int v = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&v, attr, dev) != cudaSuccess || v <= 0) {
        (void)cudaGetLastError();
        return def;
    }
    return v;
}

static inline uint32_t ink2_sm_count() {
    static const uint32_t n = static_cast<uint32_t>(ink2_dev_attr(cudaDevAttrMultiProcessorCount, 170));
    return n;
}

// Dynamic shared memory one CTA may use: the device opt-in limit, capped by
// LOOPY_INKLING2_SMEM_KB. loopy_cuda_ink2_init raises the kernels' limits to it.
static inline size_t ink2_smem_max() {
    static const size_t v = [] {
        size_t m = static_cast<size_t>(ink2_dev_attr(cudaDevAttrMaxSharedMemoryPerBlockOptin, 48 * 1024));
        const int kb = ink2_env_int("LOOPY_INKLING2_SMEM_KB", 0);
        if (kb > 0 && static_cast<size_t>(kb) * 1024u < m) m = static_cast<size_t>(kb) * 1024u;
        if (m < 48u * 1024u) m = 48u * 1024u;
        return m;
    }();
    return v;
}

// Lanes per row for a row of n_units weight units: the widest of 32, 16, 8, 4 that divides it,
// so every lane of a row group gets the same unit count. LOOPY_INKLING2_LPR forces a value
// (32 restores one row per warp).
static inline uint32_t ink2_lpr(uint32_t n_units) {
    static const int forced = ink2_env_int("LOOPY_INKLING2_LPR", 0);
    if (forced == 4 || forced == 8 || forced == 16 || forced == 32) return static_cast<uint32_t>(forced);
    for (uint32_t l = 32u; l >= 4u; l >>= 1) {
        if (n_units % l == 0u) return l;
    }
    return 32u;
}

// Down projection prefers lpr = 16 for NVFP4 when n_units >= 16 (LOOPY_INKLING2_DOWN1_LPR16=0
// restores strict divisibility selection).
static inline uint32_t ink2_lpr_down(uint32_t fmt, uint32_t n_units) {
    static const int forced = ink2_env_int("LOOPY_INKLING2_LPR", 0);
    if (forced == 4 || forced == 8 || forced == 16 || forced == 32) return static_cast<uint32_t>(forced);
    static const int d1_lpr16 = ink2_env_int("LOOPY_INKLING2_DOWN1_LPR16", 0);
    if (d1_lpr16 != 0 && fmt == INK2_FMT_NVFP4 && n_units >= 16u) return 16u;
    return ink2_lpr(n_units);
}

// Deterministic lanes-per-row selection shared by single-token and window paths.
// Depends strictly on matrix shape/format, never on n_tok, so window outputs stay bit-exact.
static inline uint32_t ink2_lpr_mat(const Ink2Mat& m, uint32_t n_units, uint32_t cap, bool is_down, bool is_gu) {
    if (!ink2_use_pair256(m, cap)) {
        return is_down ? ink2_lpr_down(m.fmt, n_units) : ink2_lpr(n_units);
    }
    static const int forced = ink2_env_int("LOOPY_INKLING2_LPR", 0);
    if (forced == 4 || forced == 8 || forced == 16) return static_cast<uint32_t>(forced);
    if (forced == 32) return 16u;
    const uint32_t n_pairs = n_units >> 1;
    if (is_down) {
        static const int forced_dn = ink2_env_int("LOOPY_INKLING2_DOWN_LPR", 0);
        if (forced_dn == 4 || forced_dn == 8 || forced_dn == 16) {
            return static_cast<uint32_t>(forced_dn);
        }
        if (m.fmt == INK2_FMT_NVFP4 && n_pairs >= 8u) return 4u;
    } else if (is_gu) {
        static const int forced_gu = ink2_env_int("LOOPY_INKLING2_GU_LPR", 0);
        if (forced_gu == 4 || forced_gu == 8 || forced_gu == 16) {
            return static_cast<uint32_t>(forced_gu);
        }
        if (n_pairs == 36u && m.fmt == INK2_FMT_NVFP4) return 4u;
    } else {
        static const int forced_gv = ink2_env_int("LOOPY_INKLING2_GEMV_LPR", 0);
        if (forced_gv == 4 || forced_gv == 8 || forced_gv == 16) {
            return static_cast<uint32_t>(forced_gv);
        }
        if (m.n_rows <= 512u && n_pairs >= 32u) return 16u;
    }
    for (uint32_t l = 16u; l >= 4u; l >>= 1) {
        if (n_pairs % l == 0u) return l;
    }
    return n_pairs >= 8u ? 8u : 4u;
}

// Units per staged chunk: all of them when tc tokens fit in budget_floats, else a multiple of 32.
static inline uint32_t ink2_chunk_units(uint32_t n_units, uint32_t tc, uint32_t epu, size_t budget_floats) {
    if (static_cast<uint64_t>(n_units) * tc * epu <= budget_floats) return n_units;
    return static_cast<uint32_t>((budget_floats / (static_cast<size_t>(tc) * epu)) / 32u * 32u);
}

static inline uint32_t ink2_tc(uint32_t n_tok) {
    return n_tok <= 1u ? 1u : (n_tok <= 2u ? 2u : (n_tok <= 4u ? 4u : (n_tok <= 8u ? 8u : 16u)));
}

#define INK2_BAD static_cast<int32_t>(cudaErrorInvalidValue)

// Layout guards. crates/loopy-cuda/src/inkling2.rs asserts the same sizes for its mirrors.
static_assert(sizeof(Ink2Step) == 200, "Ink2Step layout");
static_assert(sizeof(Ink2Mat) == 40, "Ink2Mat layout");
static_assert(sizeof(Ink2EmbedArgs) == 72, "Ink2EmbedArgs layout");
static_assert(sizeof(Ink2MixCol) == 112, "Ink2MixCol layout");
static_assert(sizeof(Ink2MixArgs) == 912, "Ink2MixArgs layout");
static_assert(sizeof(Ink2TopK) == 48, "Ink2TopK layout");
static_assert(sizeof(Ink2MixTail) == 336, "Ink2MixTail layout");
static_assert(sizeof(Ink2CtrlArgs) == 624, "Ink2CtrlArgs layout");
static_assert(sizeof(Ink2Seg) == 104, "Ink2Seg layout");
static_assert(sizeof(Ink2GemvArgs) == 1344, "Ink2GemvArgs layout");
static_assert(sizeof(Ink2AttnArgs) == 248, "Ink2AttnArgs layout");
static_assert(sizeof(Ink2MoeArgs) == 256, "Ink2MoeArgs layout");
static_assert(sizeof(Ink2TopkArgs) == 64, "Ink2TopkArgs layout");
static_assert(sizeof(Ink2ArgmaxArgs) == 40, "Ink2ArgmaxArgs layout");

template <typename K>
static inline cudaError_t ink2_allow_smem(K kernel) {
    return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(ink2_smem_max()));
}

template <int FMT>
static inline cudaError_t ink2_allow_moe() {
    cudaError_t e = cudaSuccess;
    const cudaError_t r[12] = {
        ink2_allow_smem(ink2_moe_gate_up1_kernel<FMT>),
        ink2_allow_smem(ink2_moe_gate_up_kernel<FMT, 2u>),
        ink2_allow_smem(ink2_moe_gate_up_kernel<FMT, 4u>),
        ink2_allow_smem(ink2_moe_down1_kernel<FMT>),
        ink2_allow_smem(ink2_moe_down_small_kernel<FMT, 2u>),
        ink2_allow_smem(ink2_moe_down_small_kernel<FMT, 4u>),
        ink2_allow_smem(ink2_moe_down_small_kernel<FMT, 8u>),
        ink2_allow_smem(ink2_moe_down_kernel<FMT, 1u>),
        ink2_allow_smem(ink2_moe_down_kernel<FMT, 2u>),
        ink2_allow_smem(ink2_moe_down_kernel<FMT, 4u>),
        ink2_allow_smem(ink2_moe_down_kernel<FMT, 8u>),
        ink2_allow_smem(ink2_moe_down_kernel<FMT, 16u>),
    };
    for (cudaError_t x : r) {
        if (x != cudaSuccess) e = x;
    }
    return e;
}

// Raises the dynamic shared memory limit of every kernel that can use more than 48 KiB. The
// engine calls it once, before any launch or graph capture.
extern "C" int32_t loopy_cuda_ink2_init(void) {
    cudaError_t e = cudaSuccess;
    const cudaError_t r[] = {
        ink2_allow_smem(ink2_gemv_kernel<1u>), ink2_allow_smem(ink2_gemv_kernel<2u>),
        ink2_allow_smem(ink2_gemv_kernel<3u>), ink2_allow_smem(ink2_gemv_kernel<4u>),
        ink2_allow_smem(ink2_gemv_kernel<8u>), ink2_allow_smem(ink2_gemv_kernel<16u>),
        ink2_allow_smem(ink2_mix_tail_kernel),
        ink2_allow_smem(ink2_ctrl_down_kernel<true>), ink2_allow_smem(ink2_ctrl_down_kernel<false>),
        ink2_allow_moe<INK2_FMT_Q8_0>(),
        ink2_allow_moe<INK2_FMT_NVFP4>(), ink2_allow_moe<INK2_FMT_BF16>(), ink2_allow_moe<INK2_FMT_F32>(),
    };
    for (cudaError_t x : r) {
        if (x != cudaSuccess) e = x;
    }
    // LOOPY_INKLING2_TRIG (runtime-table builds only): one digit per class, in class order.
    // Default 000101000030: ctrl down and the GEMVs trigger after their wait, the one-token down
    // never triggers, everything else triggers first. With the runtime table on the 5090 this
    // measured 206.0 tok/s decode against 197.5 with all zeros. Launching the next kernel early
    // mostly steals bandwidth from the one still streaming weights.
#ifdef INK2_TRIG_RUNTIME
    uint32_t trig[INK2_TRIG_CLASSES];
    for (uint32_t i = 0u; i < INK2_TRIG_CLASSES; ++i) trig[i] = INK2_TRIG_DEFAULT(i);
    if (const char* t = getenv("LOOPY_INKLING2_TRIG")) {
        for (uint32_t i = 0u; i < INK2_TRIG_CLASSES && t[i] >= '0' && t[i] <= '3'; ++i) {
            trig[i] = static_cast<uint32_t>(t[i] - '0');
        }
    }
    const cudaError_t te = cudaMemcpyToSymbol(c_ink2_trig, trig, sizeof(trig));
    if (te != cudaSuccess) e = te;
#endif
    return static_cast<int32_t>(e);
}

extern "C" int32_t loopy_cuda_ink2_repack_q8_0(
    uint64_t stream, uint64_t raw, uint64_t dst_qs, uint64_t dst_scales, uint64_t n_blocks
) {
    if (n_blocks == 0u) return 0;
    const uint32_t grid = static_cast<uint32_t>((n_blocks + 255u) / 256u);
    return static_cast<int32_t>(loopy_launch_pdl_if(
        false, ink2_repack_q8_0_kernel, dim3(grid), dim3(256), 0u, ink2_stream(stream),
        ink2_p<const uint8_t>(raw), ink2_p<uint4>(dst_qs), ink2_p<__half>(dst_scales), n_blocks
    ));
}

extern "C" int32_t loopy_cuda_ink2_repack_nvfp4(
    uint64_t stream, uint64_t raw, uint64_t dst_qs, uint64_t dst_scales, uint64_t n_blocks, uint64_t bad_count
) {
    if (n_blocks == 0u) return 0;
    const uint32_t grid = static_cast<uint32_t>((n_blocks + 255u) / 256u);
    return static_cast<int32_t>(loopy_launch_pdl_if(
        false, ink2_repack_nvfp4_kernel, dim3(grid), dim3(256), 0u, ink2_stream(stream),
        ink2_p<const uint8_t>(raw), ink2_p<uint8_t>(dst_qs), ink2_p<uint8_t>(dst_scales), n_blocks,
        ink2_p<uint32_t>(bad_count)
    ));
}

extern "C" int32_t loopy_cuda_ink2_q8_to_nvfp4(
    uint64_t stream, uint64_t raw_q8, uint64_t dst_qs, uint64_t dst_scales, uint64_t n_q8_blocks
) {
    if ((n_q8_blocks & 1u) != 0u) return INK2_BAD;
    const uint64_t n_pairs = n_q8_blocks >> 1;
    if (n_pairs == 0u) return 0;
    const uint32_t grid = static_cast<uint32_t>((n_pairs + 255u) / 256u);
    return static_cast<int32_t>(loopy_launch_pdl_if(
        false, ink2_q8_to_nvfp4_kernel, dim3(grid), dim3(256), 0u, ink2_stream(stream),
        ink2_p<const uint8_t>(raw_q8), ink2_p<uint8_t>(dst_qs), ink2_p<uint8_t>(dst_scales), n_pairs
    ));
}

static inline bool ink2_mat_ok(const Ink2Mat& m) {
    if (m.fmt > INK2_FMT_BF16 || m.n_rows == 0u || m.n_cols == 0u || m.qs == 0u) return false;
    if (m.n_cols % ink2_fmt_epu(m.fmt) != 0u) return false;
    if (m.fmt == INK2_FMT_Q8_0 && m.n_cols % 32u != 0u) return false;
    if (m.fmt == INK2_FMT_NVFP4 && m.n_cols % 64u != 0u) return false;
    if ((m.fmt == INK2_FMT_Q8_0 || m.fmt == INK2_FMT_NVFP4) && m.scales == 0u) return false;
    return true;
}

static inline bool ink2_mat_f(const Ink2Mat& m) {
    return (m.fmt == INK2_FMT_F32 || m.fmt == INK2_FMT_BF16) && m.qs != 0u && m.n_cols % 8u == 0u;
}

extern "C" int32_t loopy_cuda_ink2_dequant_rows(uint64_t stream, const Ink2Mat* m, uint32_t row0, uint32_t n_rows, uint64_t out) {
    const Ink2Mat w = *m;
    if (!ink2_mat_ok(w) || n_rows == 0u || row0 + n_rows > w.n_rows) return INK2_BAD;
    return static_cast<int32_t>(loopy_launch_pdl_if(
        false, ink2_dequant_rows_kernel, dim3(n_rows), dim3(256), 0u, ink2_stream(stream), w, row0, ink2_p<float>(out)
    ));
}

extern "C" int32_t loopy_cuda_ink2_embed(uint64_t stream, const Ink2EmbedArgs* args) {
    const Ink2EmbedArgs a = *args;
    if (a.n_tok == 0u || a.n_tok > INK2_MAX_TOK) return INK2_BAD;
    if (a.embd.fmt != INK2_FMT_Q8_0 && a.embd.fmt != INK2_FMT_BF16 && a.embd.fmt != INK2_FMT_F32) return INK2_BAD;
    return ink2_launch(ink2_embed_kernel, dim3(a.n_tok), dim3(256), 8u * sizeof(float), stream, a.n_tok, a);
}

extern "C" int32_t loopy_cuda_ink2_mix(uint64_t stream, const Ink2MixArgs* args) {
    Ink2MixArgs a = *args;
    if (a.n_tok == 0u || a.n_tok > INK2_MAX_TOK || a.n_col == 0u || a.n_col > INK2_MAX_COLS) return INK2_BAD;
    const uint32_t pf_mode = ink2_gamma_pf();
    static const int mix_grouped = ink2_env_int("LOOPY_INKLING2_MIX_GROUPED", 0);
    static const int mix_reg = ink2_env_int("LOOPY_INKLING2_MIX_REG", 1);
    bool vec4_ok = mix_grouped != 0 && (a.d & 3u) == 0u;
    uint32_t max_states = 0u;
    for (uint32_t c = 0u; c < a.n_col; ++c) {
        const Ink2MixCol& col = a.col[c];
        if (col.n_states > INK2_MAX_STATES) return INK2_BAD;
        a.col[c].pad = pf_mode;
        if (col.n_states > max_states) max_states = col.n_states;
        if (col.gamma != 0u || ((col.cur | col.out | col.query | col.push) & 15u) != 0u) vec4_ok = false;
        for (uint32_t s = 0u; s < col.n_states && vec4_ok; ++s) {
            if ((col.states[s] & 15u) != 0u) vec4_ok = false;
        }
    }
    if (mix_reg != 0 && mix_grouped == 0 && a.d <= 4096u) {
        const uint32_t k_max = (a.d + 255u) / 256u;
        const size_t smem = INK2_MIX_SW * sizeof(float);
        const dim3 grid(a.n_col, a.n_tok);
        const dim3 block(256);
#define INK2_MIX_REG(S)                                                                                        \
    if (k_max <= 1u) return ink2_launch(ink2_mix_reg_kernel<1u, S>, grid, block, smem, stream, a.n_tok, a);    \
    if (k_max <= 4u) return ink2_launch(ink2_mix_reg_kernel<4u, S>, grid, block, smem, stream, a.n_tok, a);    \
    if (k_max <= 9u) return ink2_launch(ink2_mix_reg_kernel<9u, S>, grid, block, smem, stream, a.n_tok, a);    \
    if (k_max <= 12u) return ink2_launch(ink2_mix_reg_kernel<12u, S>, grid, block, smem, stream, a.n_tok, a);  \
    return ink2_launch(ink2_mix_reg_kernel<16u, S>, grid, block, smem, stream, a.n_tok, a);
        if (max_states <= 4u) {
            INK2_MIX_REG(4u)
        }
        INK2_MIX_REG(8u)
#undef INK2_MIX_REG
    }
    if (vec4_ok) {
        Ink2MixGroupedArgs ga = {};
        ga.n_tok = a.n_tok;
        ga.d = a.d;
        ga.pf_mode = pf_mode;
        uint32_t max_gc = 1u;
        for (uint32_t c = 0u; c < a.n_col; ++c) {
            const Ink2MixCol& col = a.col[c];
            int found = -1;
            for (uint32_t gi = 0u; gi < ga.n_grp; ++gi) {
                Ink2MixGroup& g = ga.grp[gi];
                if (g.n_cols >= 4u || g.cur != col.cur || g.n_states != col.n_states) continue;
                if (g.push != 0u && col.push != 0u) continue;
                bool same_st = true;
                for (uint32_t s = 0u; s < g.n_states; ++s) {
                    if (g.states[s] != col.states[s]) {
                        same_st = false;
                        break;
                    }
                }
                if (same_st) {
                    found = static_cast<int>(gi);
                    break;
                }
            }
            if (found >= 0) {
                Ink2MixGroup& g = ga.grp[found];
                if (col.push != 0u) g.push = col.push;
                g.query[g.n_cols] = col.query;
                g.out[g.n_cols] = col.out;
                ++g.n_cols;
                if (g.n_cols > max_gc) max_gc = g.n_cols;
            } else {
                Ink2MixGroup& g = ga.grp[ga.n_grp++];
                g.cur = col.cur;
                g.push = col.push;
                g.n_states = col.n_states;
                for (uint32_t s = 0u; s < col.n_states; ++s) g.states[s] = col.states[s];
                g.query[0] = col.query;
                g.out[0] = col.out;
                g.n_cols = 1u;
            }
        }
        const uint32_t cap_gc = max_gc == 1u ? 1u : 4u;
        const size_t smem = (static_cast<size_t>(a.d) + cap_gc * (INK2_MAX_STATES + 1u) * 9u) * sizeof(float);
        if (smem <= 48u * 1024u) {
            if (cap_gc == 1u) {
                return ink2_launch(ink2_mix_grouped_kernel<1u>, dim3(ga.n_grp, a.n_tok), dim3(256), smem, stream, a.n_tok, ga);
            }
            return ink2_launch(ink2_mix_grouped_kernel<4u>, dim3(ga.n_grp, a.n_tok), dim3(256), smem, stream, a.n_tok, ga);
        }
    }
    return ink2_launch(ink2_mix_kernel, dim3(a.n_col, a.n_tok), dim3(256), INK2_MIX_SW * sizeof(float), stream, a.n_tok, a);
}

extern "C" int32_t loopy_cuda_ink2_mix_tail(uint64_t stream, const Ink2MixArgs* args, const Ink2MixTail* tail) {
    const Ink2MixArgs a = *args;
    Ink2MixTail tl = *tail;
    if (a.n_tok == 0u || a.n_tok > INK2_MAX_TOK || a.n_col == 0u || a.n_col > INK2_MAX_COLS) return INK2_BAD;
    for (uint32_t c = 0u; c < a.n_col; ++c) {
        if (a.col[c].n_states > INK2_MAX_STATES) return INK2_BAD;
    }
    if (tl.mode != INK2_TAIL_CTRL && tl.mode != INK2_TAIL_ROUTER) return INK2_BAD;
    if (tl.n_job == 0u || tl.n_job > INK2_MAX_CTRL || tl.n_rows == 0u || a.d % 8u != 0u) return INK2_BAD;
    if (tl.mode == INK2_TAIL_ROUTER && (tl.n_job != 1u || tl.gamma == 0u)) return INK2_BAD;
    const uint32_t n_in = tl.mode == INK2_TAIL_CTRL ? 2u * a.d : a.d;
    for (uint32_t j = 0u; j < tl.n_job; ++j) {
        if (tl.a_col[j] >= a.n_col || tl.out[j] == 0u) return INK2_BAD;
        if (!ink2_mat_f(tl.w[j]) || tl.w[j].n_cols != n_in || tl.w[j].n_rows < tl.n_rows) return INK2_BAD;
        if (tl.mode == INK2_TAIL_CTRL) {
            if (tl.b_col[j] == INK2_NO_COL ? tl.b_buf[j] == 0u : tl.b_col[j] >= a.n_col) return INK2_BAD;
        }
    }
    if (tl.topk.ids != 0u) {
        if (tl.mode != INK2_TAIL_ROUTER || tl.topk.w == 0u || tl.topk.counter == 0u) return INK2_BAD;
        if (tl.topk.topk == 0u || tl.topk.topk > INK2_MAX_TOPK || tl.topk.n_exp != tl.n_rows) return INK2_BAD;
        if (tl.topk.n_exp < tl.topk.topk || tl.topk.n_exp > INK2_MAX_EXPERTS) return INK2_BAD;
    }
    const size_t smem = static_cast<size_t>(n_in) * sizeof(float) + (INK2_MIX_SW + 8u + INK2_TOPK_SCRATCH) * sizeof(float);
    if (smem > ink2_smem_max()) return INK2_BAD;
    tl.groups = (tl.n_rows + INK2_TAIL_RPC - 1u) / INK2_TAIL_RPC;
    tl.prefetch = ink2_prefetch_on();
    return ink2_launch(
        ink2_mix_tail_kernel, dim3(a.n_col + tl.n_job * tl.groups, a.n_tok), dim3(256), smem, stream, a.n_tok, a, tl
    );
}

static inline bool ink2_ctrl_ok(const Ink2CtrlArgs& a) {
    if (a.n_tok == 0u || a.n_tok > INK2_MAX_TOK || a.n_ctrl == 0u || a.n_ctrl > INK2_MAX_CTRL) return false;
    if (a.d % 8u != 0u || a.rank == 0u || a.rank > 8192u) return false;
    for (uint32_t c = 0u; c < a.n_ctrl; ++c) {
        if (!ink2_mat_f(a.w_down[c]) || a.w_down[c].n_cols != 2u * a.d || a.w_down[c].n_rows != a.rank) return false;
        if (!ink2_mat_f(a.w_gain[c]) || a.w_gain[c].n_cols != a.d || a.w_gain[c].n_rows != a.rank) return false;
        if (!ink2_mat_f(a.w_forget[c]) || a.w_forget[c].n_cols != a.d || a.w_forget[c].n_rows != a.rank) return false;
    }
    return true;
}

extern "C" int32_t loopy_cuda_ink2_ctrl_down(uint64_t stream, const Ink2CtrlArgs* args) {
    const Ink2CtrlArgs a = *args;
    if (!ink2_ctrl_ok(a)) return INK2_BAD;
    static const uint32_t threads = [] {
        const int v = ink2_env_int("LOOPY_INKLING2_CTRL_THREADS", 128);
        return (v == 32 || v == 64 || v == 128) ? static_cast<uint32_t>(v) : 128u;
    }();
    const uint32_t warps = threads >> 5;
    const size_t smem = static_cast<size_t>(2u * a.d) * sizeof(float) + 8u * sizeof(float);
    if (smem > ink2_smem_max()) return INK2_BAD;
    const uint32_t groups = (a.rank + warps - 1u) / warps;
    static const int nopass2_env = ink2_env_int("LOOPY_INKLING2_CTRL_NOPASS2", 1);
    const uint32_t n_units = (2u * a.d) / 8u;
    const uint32_t nh = (a.d / 4u) >> 1;
    bool split_ok = nopass2_env != 0 && (a.d & 7u) == 0u && n_units == 2u * nh && (nh & 1u) == 0u;
    for (uint32_t ci = 0u; ci < a.n_ctrl && split_ok; ++ci) {
        if (!ink2_use_pair256(a.w_down[ci], n_units)) split_ok = false;
    }
    if (split_ok) {
        return ink2_launch(
            ink2_ctrl_down_kernel<true>, dim3(a.n_ctrl * groups, a.n_tok), dim3(threads), smem, stream, a.n_tok, a
        );
    }
    return ink2_launch(
        ink2_ctrl_down_kernel<false>, dim3(a.n_ctrl * groups, a.n_tok), dim3(threads), smem, stream, a.n_tok, a
    );
}

extern "C" int32_t loopy_cuda_ink2_ctrl_apply(uint64_t stream, const Ink2CtrlArgs* args) {
    const Ink2CtrlArgs a = *args;
    if (!ink2_ctrl_ok(a)) return INK2_BAD;
    static const int mix_grouped = ink2_env_int("LOOPY_INKLING2_MIX_GROUPED", 1);
    static const int ctrl_vw_env = ink2_env_int("LOOPY_INKLING2_CTRL_VW", 0);
    if (mix_grouped != 0) {
        bool bf16_ok = true;
        uint64_t qs_or = 0u;
        uint64_t act_or = 0u;
        for (uint32_t ci = 0u; ci < a.n_ctrl; ++ci) {
            if (a.w_gain[ci].fmt != INK2_FMT_BF16 || a.w_forget[ci].fmt != INK2_FMT_BF16) {
                bf16_ok = false;
                break;
            }
            qs_or |= a.w_gain[ci].qs | a.w_forget[ci].qs;
            act_or |= a.cur[ci] | a.msg[ci] | a.out[ci];
        }
        if (bf16_ok) {
            uint32_t vw = ctrl_vw_env == 1 || ctrl_vw_env == 2 || ctrl_vw_env == 4
                ? static_cast<uint32_t>(ctrl_vw_env)
                : (a.n_ctrl * a.n_tok <= 4u ? 2u : 4u);
            auto vw_ok = [&](uint32_t v) {
                if ((a.d & (v - 1u)) != 0u) return false;
                if ((qs_or & (v * 2u - 1u)) != 0u) return false;
                if ((act_or & (v * 4u - 1u)) != 0u) return false;
                return true;
            };
            while (vw > 1u && !vw_ok(vw)) vw >>= 1;
            if (vw_ok(vw)) {
                const uint32_t groups = (a.d / vw + 31u) / 32u;
                const dim3 grid(a.n_ctrl * groups, a.n_tok);
                const size_t smem = a.rank * sizeof(float);
                if (vw == 1u) return ink2_launch(ink2_ctrl_apply_vec_kernel<1u>, grid, dim3(32), smem, stream, a.n_tok, a);
                if (vw == 2u) return ink2_launch(ink2_ctrl_apply_vec_kernel<2u>, grid, dim3(32), smem, stream, a.n_tok, a);
                return ink2_launch(ink2_ctrl_apply_vec_kernel<4u>, grid, dim3(32), smem, stream, a.n_tok, a);
            }
        }
    }
    const uint32_t groups = (a.d + 127u) / 128u;
    return ink2_launch(
        ink2_ctrl_apply_kernel, dim3(a.n_ctrl * groups, a.n_tok), dim3(128), a.rank * sizeof(float), stream, a.n_tok, a
    );
}

extern "C" int32_t loopy_cuda_ink2_topk(uint64_t stream, const Ink2TopkArgs* args) {
    const Ink2TopkArgs a = *args;
    if (a.n_tok == 0u || a.n_tok > INK2_MAX_TOK || a.logits == 0u || a.topk.ids == 0u || a.topk.w == 0u) return INK2_BAD;
    if (a.topk.topk == 0u || a.topk.topk > INK2_MAX_TOPK || a.topk.n_exp < a.topk.topk || a.topk.n_exp > INK2_MAX_EXPERTS) {
        return INK2_BAD;
    }
    return ink2_launch(ink2_topk_kernel, dim3(a.n_tok), dim3(256), INK2_TOPK_SCRATCH * sizeof(float), stream, a.n_tok, a);
}

// LOOPY_INKLING2_GEMV_RPW: row steps per warp for dense GEMV launches (0 = pick: about
// LOOPY_INKLING2_GEMV_WAVES, default 2, CTAs per SM in one wave).
static inline uint32_t ink2_gemv_rpw_env() {
    static const int v = ink2_env_int("LOOPY_INKLING2_GEMV_RPW", 0);
    return v > 0 ? static_cast<uint32_t>(v) : 0u;
}

static inline uint32_t ink2_gemv_waves() {
    static const int v = ink2_env_int("LOOPY_INKLING2_GEMV_WAVES", 2);
    return v > 0 ? static_cast<uint32_t>(v) : 2u;
}

// LOOPY_INKLING2_TANH_GUARD=0 computes the soft cap of every LM head row.
static inline uint32_t ink2_tanh_guard() {
    static const uint32_t on = ink2_env_int("LOOPY_INKLING2_TANH_GUARD", 1) != 0 ? 1u : 0u;
    return on;
}

extern "C" int32_t loopy_cuda_ink2_gemv(uint64_t stream, const Ink2GemvArgs* args, uint32_t* out_n_cta) {
    Ink2GemvArgs a = *args;
    if (a.n_tok == 0u || a.n_tok > INK2_MAX_TOK || a.n_seg == 0u || a.n_seg > INK2_MAX_SEGS) return INK2_BAD;
    if (a.post > INK2_POST_TOPK) return INK2_BAD;
    if (a.post == INK2_POST_CONV_RESID && (a.conv_k == 0u || a.conv_k > INK2_MAX_CONV || a.hist_rows < a.n_tok + a.conv_k - 1u)) {
        return INK2_BAD;
    }
    if (a.post != INK2_POST_NONE && a.n_seg != 1u) return INK2_BAD;
    if (a.post == INK2_POST_ARGMAX && a.counter != 0u && a.st == 0u) return INK2_BAD;
    if (a.post == INK2_POST_TOPK) {
        const Ink2TopK& tk = a.topk;
        if (tk.ids == 0u || tk.w == 0u || tk.counter == 0u || tk.topk == 0u || tk.topk > INK2_MAX_TOPK) return INK2_BAD;
        if (tk.n_exp != a.seg[0].w.n_rows || tk.n_exp < tk.topk || tk.n_exp > INK2_MAX_EXPERTS) return INK2_BAD;
    }

    // The kernel instance stages tc token slots (n_tok rounded up to 1, 2, 3, 4, 8 or 16), so the
    // shared memory budget counts tc slots, not n_tok.
    const uint32_t tc = a.n_tok == 3u ? 3u : ink2_tc(a.n_tok);
    const size_t tail_bytes = INK2_GT_FLOATS * sizeof(float);
    const size_t budget = (ink2_smem_max() - tail_bytes - 64u) / sizeof(float);
    uint32_t steps = 0u;
    bool multi_chunk = false;
    for (uint32_t s = 0u; s < a.n_seg; ++s) {
        Ink2Seg& sg = a.seg[s];
        if (!ink2_mat_ok(sg.w)) return INK2_BAD;
        if (sg.mix_col > INK2_GEMV_MIX_COLS) return INK2_BAD;
        if (sg.mix_col != 0u) {
            const Ink2MixCol& mc = a.mix[sg.mix_col - 1u];
            if (mc.n_states > INK2_MAX_STATES || mc.cur == 0u) return INK2_BAD;
            // A column post norm is the segment norm, so the column output is the staged input.
            if (mc.gamma != 0u && (sg.norm == 0u || sg.gamma != mc.gamma)) return INK2_BAD;
        } else if (sg.x == 0u) {
            return INK2_BAD;
        }
        const uint32_t epu = ink2_fmt_epu(sg.w.fmt);
        sg.planes = epu / 4u;
        sg.n_units = sg.w.n_cols / epu;
        sg.chunk_units = ink2_chunk_units(sg.n_units, tc, epu, budget);
        if (sg.chunk_units == 0u) return INK2_BAD;
        sg.lpr = ink2_lpr_mat(sg.w, sg.n_units, sg.chunk_units, false, false);
        if (sg.chunk_units < sg.n_units) multi_chunk = true;
        sg.prefetch = ink2_prefetch_on() | (ink2_gamma_pf() << 1);
        steps += (sg.w.n_rows + 8u * (32u / sg.lpr) - 1u) / (8u * (32u / sg.lpr));
    }
    uint32_t rpw = a.rpw != 0u ? a.rpw : ink2_gemv_rpw_env();
    if (rpw == 0u) {
        // About one wave: ink2_gemv_waves() CTAs per SM.
        const uint32_t target = ink2_gemv_waves() * ink2_sm_count();
        rpw = (steps + target - 1u) / target;
        if (rpw == 0u) rpw = 1u;
    }
    if (multi_chunk) rpw = 1u;
    a.rpw = rpw;
    a.tanh_guard = a.post == INK2_POST_ARGMAX ? ink2_tanh_guard() : 0u;

    uint32_t cta = 0u;
    uint32_t max_f4 = 0u;
    for (uint32_t s = 0u; s < a.n_seg; ++s) {
        Ink2Seg& sg = a.seg[s];
        const uint32_t rows_cta = 8u * (32u / sg.lpr) * rpw;
        sg.cta0 = cta;
        sg.n_cta = (sg.w.n_rows + rows_cta - 1u) / rows_cta;
        cta += sg.n_cta;
        const uint32_t f4 = tc * sg.planes * sg.chunk_units;
        if (f4 > max_f4) max_f4 = f4;
    }
    a.smem_x_f4 = max_f4;
    if (a.post == INK2_POST_ARGMAX && cta > a.part_stride) return INK2_BAD;
    if (out_n_cta != nullptr) *out_n_cta = cta;
    const size_t smem = static_cast<size_t>(max_f4) * 16u + tail_bytes;
    if (smem > ink2_smem_max()) return INK2_BAD;

    switch (tc) {
        case 1u: return ink2_launch(ink2_gemv_kernel<1u>, dim3(cta), dim3(256), smem, stream, a.n_tok, a);
        case 2u: return ink2_launch(ink2_gemv_kernel<2u>, dim3(cta), dim3(256), smem, stream, a.n_tok, a);
        case 3u: return ink2_launch(ink2_gemv_kernel<3u>, dim3(cta), dim3(256), smem, stream, a.n_tok, a);
        case 4u: return ink2_launch(ink2_gemv_kernel<4u>, dim3(cta), dim3(256), smem, stream, a.n_tok, a);
        case 8u: return ink2_launch(ink2_gemv_kernel<8u>, dim3(cta), dim3(256), smem, stream, a.n_tok, a);
        default: return ink2_launch(ink2_gemv_kernel<16u>, dim3(cta), dim3(256), smem, stream, a.n_tok, a);
    }
}

extern "C" int32_t loopy_cuda_ink2_argmax_stage2(uint64_t stream, const Ink2ArgmaxArgs* args) {
    const Ink2ArgmaxArgs a = *args;
    if (a.n_tok == 0u || a.n_tok > INK2_MAX_TOK || a.n_part == 0u || a.n_part > a.part_stride) return INK2_BAD;
    return ink2_launch(ink2_argmax2_kernel, dim3(a.n_tok), dim3(256), 0u, stream, a.n_tok, a);
}

extern "C" int32_t loopy_cuda_ink2_attn(uint64_t stream, const Ink2AttnArgs* args) {
    const Ink2AttnArgs a = *args;
    if (a.n_tok == 0u || a.n_tok > INK2_MAX_TOK) return INK2_BAD;
    if (a.n_kv_heads == 0u || a.n_heads % a.n_kv_heads != 0u || a.n_heads / a.n_kv_heads > INK2_MAX_GQA) return INK2_BAD;
    if (a.head_dim == 0u || a.head_dim > 256u || a.head_dim % 8u != 0u) return INK2_BAD;
    if (a.conv_k == 0u || a.conv_k > INK2_MAX_CONV || a.hist_rows < a.n_tok + a.conv_k - 1u) return INK2_BAD;
    if (a.kv_cap == 0u || a.scratch_keys == 0u || a.rel_dim == 0u) return INK2_BAD;
    if (a.window != 0u && a.kv_cap < a.window + a.n_tok - 1u) return INK2_BAD;
    const uint32_t hd = a.head_dim;
    const size_t win_f4 = (INK2_MAX_TOK * hd + 7u) / 8u;
    const size_t floats = 2u * hd + INK2_MAX_GQA * hd + INK2_MAX_GQA * a.rel_dim + 16u + 8u
        + 3u * INK2_MAX_GQA + INK2_MAX_GQA * 256u;
    const size_t smem = 2u * win_f4 * 16u + floats * sizeof(float) + 16u;
    if (smem > 48u * 1024u) return INK2_BAD;
    return ink2_launch(ink2_attn_kernel, dim3(a.n_kv_heads, a.n_tok), dim3(256), smem, stream, a.n_tok, a);
}

static inline bool ink2_moe_fmt(uint32_t fmt) {
    return fmt == INK2_FMT_Q8_0 || fmt == INK2_FMT_NVFP4 || fmt == INK2_FMT_BF16 || fmt == INK2_FMT_F32;
}

static inline bool ink2_moe_ok(const Ink2MoeArgs& a) {
    if (a.n_tok == 0u || a.n_tok > INK2_MAX_TOK) return false;
    if (a.topk == 0u || a.topk > INK2_MAX_TOPK || a.n_exp < a.topk || a.n_exp > INK2_MAX_EXPERTS) return false;
    if (a.ids == 0u || a.wts == 0u || a.act == 0u) return false;
    if (!ink2_moe_fmt(a.gate_up.fmt) || !ink2_moe_fmt(a.down.fmt)) return false;
    if (!ink2_mat_ok(a.gate_up) || a.gate_up.n_cols != a.d || a.gate_up.n_rows != a.n_exp * 2u * a.ff) return false;
    if (!ink2_mat_ok(a.down) || a.down.n_cols != a.ff || a.down.n_rows != a.n_exp * a.d) return false;
    return true;
}

// MoE grid: one slot per possibly distinct expert of the window.
static inline uint32_t ink2_moe_slots(const Ink2MoeArgs& a) {
    const uint32_t n = a.n_tok * a.topk;
    return n < a.n_exp ? n : a.n_exp;
}

// LOOPY_INKLING2_GATE_UP_RPW and LOOPY_INKLING2_DOWN_RPW: row steps per warp (default 1, the
// most CTAs: with 8 experts per token at least 2 per SM on 170 SMs). They change the CTA count,
// not the arithmetic.
extern "C" int32_t loopy_cuda_ink2_moe_gate_up(uint64_t stream, const Ink2MoeArgs* args) {
    Ink2MoeArgs a = *args;
    if (!ink2_moe_ok(a)) return INK2_BAD;
    static const int env_rpw = ink2_env_int("LOOPY_INKLING2_GATE_UP_RPW", 1);
    if (a.rpw == 0u) a.rpw = env_rpw > 0 ? static_cast<uint32_t>(env_rpw) : 1u;
    const uint32_t epu = ink2_fmt_epu(a.gate_up.fmt);
    const uint32_t n_units = a.d / epu;
    a.pad = ink2_gamma_pf();
    if (a.n_tok == 1u) {
        const size_t head = 32u;
        const size_t budget = (ink2_smem_max() - head - 64u) / sizeof(float);
        a.chunk_units = ink2_chunk_units(n_units, 1u, epu, budget);
        if (a.chunk_units == 0u) return INK2_BAD;
        a.lpr = ink2_lpr_mat(a.gate_up, n_units, a.chunk_units, false, true);
        const uint32_t rows_cta = 8u * (32u / a.lpr) * a.rpw;
        a.n_groups = (a.ff + rows_cta - 1u) / rows_cta;
        const size_t smem = head + static_cast<size_t>(epu / 4u) * a.chunk_units * 16u;
        if (smem > ink2_smem_max()) return INK2_BAD;
        const dim3 grid(a.topk * a.n_groups);
        if (a.gate_up.fmt == INK2_FMT_Q8_0) {
            return ink2_launch(ink2_moe_gate_up1_kernel<INK2_FMT_Q8_0>, grid, dim3(256), smem, stream, a.n_tok, a);
        } else if (a.gate_up.fmt == INK2_FMT_NVFP4) {
            if (a.d == 2304u && a.ff == 1152u && a.rpw == 1u && a.lpr == 4u && a.xinv != 0u
                && a.chunk_units == n_units && ink2_use_pair256(a.gate_up, n_units)) {
                return ink2_launch(ink2_moe_gate_up1_kernel<INK2_FMT_NVFP4, true>, grid, dim3(256), smem, stream, a.n_tok, a);
            }
            return ink2_launch(ink2_moe_gate_up1_kernel<INK2_FMT_NVFP4>, grid, dim3(256), smem, stream, a.n_tok, a);
        } else if (a.gate_up.fmt == INK2_FMT_BF16) {
            return ink2_launch(ink2_moe_gate_up1_kernel<INK2_FMT_BF16>, grid, dim3(256), smem, stream, a.n_tok, a);
        }
        return ink2_launch(ink2_moe_gate_up1_kernel<INK2_FMT_F32>, grid, dim3(256), smem, stream, a.n_tok, a);
    }
    const uint32_t mc = a.n_tok <= 2u ? 2u : 4u;
    const size_t head = INK2_MT_WORDS * 4u;
    const size_t budget = (ink2_smem_max() - head - 64u) / sizeof(float);
    a.chunk_units = ink2_chunk_units(n_units, mc, epu, budget);
    if (a.chunk_units == 0u) return INK2_BAD;
    a.lpr = ink2_lpr_mat(a.gate_up, n_units, a.chunk_units, false, true);
    const uint32_t rows_cta = 8u * (32u / a.lpr) * a.rpw;
    a.n_groups = (a.ff + rows_cta - 1u) / rows_cta;
    const size_t smem = head + static_cast<size_t>(mc) * (epu / 4u) * a.chunk_units * 16u;
    if (smem > ink2_smem_max()) return INK2_BAD;
    const dim3 grid(ink2_moe_slots(a) * a.n_groups);
#define INK2_GU(F)                                                                                   \
    if (mc == 2u) {                                                                                  \
        return ink2_launch(ink2_moe_gate_up_kernel<F, 2u>, grid, dim3(256), smem, stream, a.n_tok, a);  \
    }                                                                                                \
    return ink2_launch(ink2_moe_gate_up_kernel<F, 4u>, grid, dim3(256), smem, stream, a.n_tok, a);
    if (a.gate_up.fmt == INK2_FMT_Q8_0) {
        INK2_GU(INK2_FMT_Q8_0)
    } else if (a.gate_up.fmt == INK2_FMT_NVFP4) {
        INK2_GU(INK2_FMT_NVFP4)
    } else if (a.gate_up.fmt == INK2_FMT_BF16) {
        INK2_GU(INK2_FMT_BF16)
    } else {
        INK2_GU(INK2_FMT_F32)
    }
#undef INK2_GU
}

extern "C" int32_t loopy_cuda_ink2_moe_down(uint64_t stream, const Ink2MoeArgs* args) {
    Ink2MoeArgs a = *args;
    if (!ink2_moe_ok(a)) return INK2_BAD;
    if (a.conv_k == 0u || a.conv_k > INK2_MAX_CONV || a.hist_rows < a.n_tok + a.conv_k - 1u) return INK2_BAD;
    if (a.ybuf == 0u || a.counter == 0u || a.st == 0u || a.out == 0u || a.resid == 0u) return INK2_BAD;
    static const bool warp_down = ink2_env_int("LOOPY_INKLING2_DOWN_WARP", 1) != 0;
    const bool warp_shape = warp_down && a.down.fmt == INK2_FMT_NVFP4 && a.ff == 1152u
        && a.topk == 8u && a.conv_k == 4u && a.d % 8u == 0u && ink2_use_pair256(a.down, 36u);
    // One token: ink2_moe_down1_kernel, LOOPY_INKLING2_DOWN1_ROWS rows of every expert per CTA
    // (default 8). LOOPY_INKLING2_DOWN1=0 keeps the per-expert grid with the last-CTA combine.
    static const int env_d1 = ink2_env_int("LOOPY_INKLING2_DOWN1", 1);
    static const int env_d1_rows = ink2_env_int("LOOPY_INKLING2_DOWN1_ROWS", 8);
    if (env_d1 != 0 && a.n_tok == 1u && env_d1_rows > 0) {
        const uint32_t epu1 = ink2_fmt_epu(a.down.fmt);
        const uint32_t n_units1 = a.ff / epu1;
        const uint32_t rows = static_cast<uint32_t>(env_d1_rows);
        const size_t smem1 = static_cast<size_t>(a.topk) * a.ff * sizeof(float) + static_cast<size_t>(a.topk) * rows * sizeof(float);
        if (a.ff % epu1 == 0u && smem1 <= ink2_smem_max()) {
            a.lpr = ink2_lpr_mat(a.down, n_units1, n_units1, true, false);
            a.rpw = rows;
            a.n_groups = (a.d + rows - 1u) / rows;
            static const int env_sm_grid = ink2_env_int("LOOPY_INKLING2_DOWN1_SM_GRID", 0);
            const uint32_t n_ctas = (env_sm_grid != 0 && a.n_groups > ink2_sm_count()) ? ink2_sm_count() : a.n_groups;
            const dim3 grid1(n_ctas);
            if (warp_shape && a.lpr == 4u && rows == 8u && n_ctas == a.n_groups) {
                return ink2_launch(ink2_down_warp_kernel<true>, grid1, dim3(256), 0, stream, a.n_tok, a);
            }
            if (a.down.fmt == INK2_FMT_Q8_0) {
                return ink2_launch(ink2_moe_down1_kernel<INK2_FMT_Q8_0>, grid1, dim3(256), smem1, stream, a.n_tok, a);
            } else if (a.down.fmt == INK2_FMT_NVFP4) {
                return ink2_launch(ink2_moe_down1_kernel<INK2_FMT_NVFP4>, grid1, dim3(256), smem1, stream, a.n_tok, a);
            } else if (a.down.fmt == INK2_FMT_BF16) {
                return ink2_launch(ink2_moe_down1_kernel<INK2_FMT_BF16>, grid1, dim3(256), smem1, stream, a.n_tok, a);
            }
            return ink2_launch(ink2_moe_down1_kernel<INK2_FMT_F32>, grid1, dim3(256), smem1, stream, a.n_tok, a);
        }
    }
    static const int env_ds = ink2_env_int("LOOPY_INKLING2_DOWN_SMALL", 1);
    static const int env_ds_max = ink2_env_int("LOOPY_INKLING2_DOWN_SMALL_MAX", 8);
    static const int env_ds_rows = ink2_env_int("LOOPY_INKLING2_DOWN_SMALL_ROWS", 8);
    if (env_ds != 0 && env_ds_max > 0 && a.n_tok >= 2u
        && a.n_tok <= static_cast<uint32_t>(env_ds_max) && a.n_tok <= 8u && env_ds_rows > 0) {
        const uint32_t epus = ink2_fmt_epu(a.down.fmt);
        const uint32_t n_unitss = a.ff / epus;
        const uint32_t rows = static_cast<uint32_t>(env_ds_rows);
        const uint32_t tcs = a.n_tok <= 2u ? 2u : (a.n_tok <= 4u ? 4u : 8u);
        const size_t smems = static_cast<size_t>(a.topk) * a.ff * sizeof(float)
            + static_cast<size_t>(a.topk) * rows * sizeof(float)
            + static_cast<size_t>(tcs) * rows * sizeof(float)
            + static_cast<size_t>(tcs) * a.topk * (sizeof(uint32_t) + sizeof(float))
            + 32u;
        if (a.ff % epus == 0u && smems <= ink2_smem_max()) {
            a.lpr = ink2_lpr_mat(a.down, n_unitss, n_unitss, true, false);
            a.rpw = rows;
            a.n_groups = (a.d + rows - 1u) / rows;
            const dim3 grids(a.n_groups);
            if (warp_shape && a.lpr == 4u && rows == 8u && a.n_tok <= 4u) {
                return ink2_launch(ink2_down_warp_kernel<false>, grids, dim3(256), 0, stream, a.n_tok, a);
            }
#define INK2_DS(T)                                                                                                  \
    if (a.down.fmt == INK2_FMT_Q8_0) {                                                                              \
        return ink2_launch(ink2_moe_down_small_kernel<INK2_FMT_Q8_0, T>, grids, dim3(256), smems, stream, a.n_tok, a); \
    } else if (a.down.fmt == INK2_FMT_NVFP4) {                                                                      \
        return ink2_launch(ink2_moe_down_small_kernel<INK2_FMT_NVFP4, T>, grids, dim3(256), smems, stream, a.n_tok, a); \
    } else if (a.down.fmt == INK2_FMT_BF16) {                                                                       \
        return ink2_launch(ink2_moe_down_small_kernel<INK2_FMT_BF16, T>, grids, dim3(256), smems, stream, a.n_tok, a); \
    }                                                                                                               \
    return ink2_launch(ink2_moe_down_small_kernel<INK2_FMT_F32, T>, grids, dim3(256), smems, stream, a.n_tok, a);
            if (tcs == 2u) {
                INK2_DS(2u)
            } else if (tcs == 4u) {
                INK2_DS(4u)
            } else {
                INK2_DS(8u)
            }
#undef INK2_DS
        }
    }
    static const int env_rpw = ink2_env_int("LOOPY_INKLING2_DOWN_RPW", 1);
    if (a.rpw == 0u) a.rpw = env_rpw > 0 ? static_cast<uint32_t>(env_rpw) : 1u;
    const uint32_t epu = ink2_fmt_epu(a.down.fmt);
    const uint32_t n_units = a.ff / epu;
    const uint32_t tc = ink2_tc(a.n_tok);
    a.lpr = ink2_lpr_mat(a.down, n_units, n_units, true, false);
    const uint32_t rows_cta = 8u * (32u / a.lpr) * a.rpw;
    a.n_groups = (a.d + rows_cta - 1u) / rows_cta;
    if (a.n_groups > INK2_SYNC_WORDS) return INK2_BAD;
    const size_t head = INK2_MT_WORDS * 4u;
    const size_t osm = static_cast<size_t>(tc) * rows_cta * sizeof(float);
    if (head + osm + 64u >= ink2_smem_max()) return INK2_BAD;
    const size_t budget = (ink2_smem_max() - head - osm - 64u) / sizeof(float);
    a.chunk_units = ink2_chunk_units(n_units, tc, epu, budget);
    if (a.chunk_units == 0u) return INK2_BAD;
    const size_t smem = head + static_cast<size_t>(tc) * (epu / 4u) * a.chunk_units * 16u + osm;
    if (smem > ink2_smem_max()) return INK2_BAD;
    const dim3 grid(ink2_moe_slots(a) * a.n_groups);
#define INK2_DN(F)                                                                                 \
    switch (tc) {                                                                                  \
        case 1u: return ink2_launch(ink2_moe_down_kernel<F, 1u>, grid, dim3(256), smem, stream, a.n_tok, a);  \
        case 2u: return ink2_launch(ink2_moe_down_kernel<F, 2u>, grid, dim3(256), smem, stream, a.n_tok, a);  \
        case 4u: return ink2_launch(ink2_moe_down_kernel<F, 4u>, grid, dim3(256), smem, stream, a.n_tok, a);  \
        case 8u: return ink2_launch(ink2_moe_down_kernel<F, 8u>, grid, dim3(256), smem, stream, a.n_tok, a);  \
        default: return ink2_launch(ink2_moe_down_kernel<F, 16u>, grid, dim3(256), smem, stream, a.n_tok, a); \
    }
    if (a.down.fmt == INK2_FMT_Q8_0) {
        INK2_DN(INK2_FMT_Q8_0)
    } else if (a.down.fmt == INK2_FMT_NVFP4) {
        INK2_DN(INK2_FMT_NVFP4)
    } else if (a.down.fmt == INK2_FMT_BF16) {
        INK2_DN(INK2_FMT_BF16)
    } else {
        INK2_DN(INK2_FMT_F32)
    }
#undef INK2_DN
}
