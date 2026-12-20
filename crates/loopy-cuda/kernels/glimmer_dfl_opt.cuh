#pragma once
// Optimized DFlash-2 drafter kernels (Tier 1 exact/INT8 + Tier 2 head column pruning).
// Included inside the anonymous namespace of glimmer.cu right before struct DflLayer.

// Fast warp-shuffle block sum for drafter RMSNorm (target stays 100% lossless exact).
__device__ __forceinline__ float dfl_block_sum(float v, float* red, uint32_t nw) {
    v = warp_sum(v);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    if (lane == 0u) {
        red[warp] = v;
    }
    __syncthreads();
    if (warp == 0u) {
        float s = lane < nw ? red[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0u) {
            red[0] = s;
        }
    }
    __syncthreads();
    return red[0];
}

// Fast 0-wide register-only quantization of target->taps for record_inject (100% bit-exact with
// glm_vec_kernel, eliminates f->wide DRAM round-trip when fc_in > kVecSmemMax).
struct DflQuantTapsArgs {
    const float* src;      // [n_tok][k]
    int8_t* codes;         // [n_tok][code_stride]
    float* scale;          // [n_tok]
    int32_t* gsum;         // [n_tok][gsum_stride]
    uint32_t k;            // fc_in (multiple of 256)
    uint32_t code_stride;
    uint32_t gsum_stride;
};

__global__ void __launch_bounds__(512) glm_dfl_quant_taps_kernel(DflQuantTapsArgs a) {
    __shared__ float red[16];
    LOOPY_PDL_ENTRY();
    const uint32_t t = blockIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_groups = a.k / 256u;
    const float* row = a.src + static_cast<uint64_t>(t) * a.k;

    float amax = 0.0f;
    for (uint32_t g = warp; g < n_groups; g += 16u) {
        const uint32_t e0 = g * 256u + lane * 8u;
        const float4 p0 = loopy_ld_act(reinterpret_cast<const float4*>(row + e0));
        const float4 p1 = loopy_ld_act(reinterpret_cast<const float4*>(row + e0 + 4u));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p0.z), fabsf(p0.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(p1.x), fabsf(p1.y)), fmaxf(fabsf(p1.z), fabsf(p1.w))));
    }
    amax = block_max(amax, red, 16u);
    float scale = fmaxf(amax / 127.0f, 5.9604645e-8f);
    scale = __half2float(__float2half_rn(scale));
    if (isinf(scale)) scale = 65504.0f;
    if (threadIdx.x == 0u) {
        a.scale[t] = scale;
    }

    const uint32_t q = lane & 3u;
    for (uint32_t g = warp; g < n_groups; g += 16u) {
        const uint32_t e0 = g * 256u + lane * 8u;
        float v[8];
        ld8_act(row + e0, v);
        unsigned long long lo = 0ull;
        int32_t gs = 0;
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            int32_t c = __float2int_rn(v[j] / scale);
            c = max(-127, min(127, c));
            gs += c;
            const int32_t l = static_cast<int32_t>(static_cast<int8_t>(c & 0xFF));
            lo |= static_cast<unsigned long long>(static_cast<uint8_t>(l)) << (8u * j);
        }
        const uint64_t at = static_cast<uint64_t>(t) * a.code_stride + g * 256u
            + (q & 1u) * 128u + (lane >> 2) * 8u + (q >> 1) * 4u;
        *reinterpret_cast<uint32_t*>(a.codes + at) = static_cast<uint32_t>(lo);
        *reinterpret_cast<uint32_t*>(a.codes + at + 64u) = static_cast<uint32_t>(lo >> 32);
        gs = warp_sum_i(gs);
        if (lane == 0u) {
            a.gsum[static_cast<uint64_t>(t) * a.gsum_stride + g] = gs;
        }
    }
}

// Hardware FP8 E4M3 helpers (sm_89+ / RTX 5090 sm_120a native PTX; clean fallback for host/old arch).
__device__ __forceinline__ uint32_t dfl_f32x2_to_e4m3x2(float lo_f, float hi_f) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t res;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(res) : "f"(lo_f), "f"(hi_f));
    return static_cast<uint32_t>(res);
#else
    const auto q1 = [](float x) -> uint8_t {
        const uint8_t sign = x < 0.0f ? 0x80u : 0x00u;
        const float ax = fabsf(x);
        if (ax < 0.001953125f) return 0u;
        if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
        if (ax < 0.015625f) {
            const uint32_t m = static_cast<uint32_t>(min(7, max(0, __float2int_rn(ax * 512.0f))));
            return m == 0u ? 0u : static_cast<uint8_t>(sign | m);
        }
        const uint32_t u = __float_as_uint(ax);
        uint32_t e = (u >> 23) & 0xFFu;
        uint32_t m3 = (u & 0x7FFFFFu) >> 20;
        const uint32_t rem = u & 0xFFFFFu;
        if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
            if (++m3 == 8u) { m3 = 0u; ++e; }
        }
        if (e <= 120u) return 0u;
        const uint32_t e4 = e - 120u;
        if (e4 > 15u || (e4 == 15u && m3 > 6u)) return static_cast<uint8_t>(sign | 0x7Eu);
        return static_cast<uint8_t>(sign | (e4 << 3) | m3);
    };
    return static_cast<uint32_t>(q1(lo_f)) | (static_cast<uint32_t>(q1(hi_f)) << 8);
#endif
}

__device__ __forceinline__ void dfl_mma_e4m3(
    float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)c; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// Store 8 floats as FP8 E4M3 in exact mma.m16n8k32 B-fragment order (same layout as INT8 codes).
__device__ __forceinline__ void dfl_store_fp8_frag8(
    uint8_t* dst, uint32_t t, uint32_t g, uint32_t lane, uint32_t stride, const float v[8], float inv_sc
) {
    const uint32_t lo32 = dfl_f32x2_to_e4m3x2(v[0] * inv_sc, v[1] * inv_sc)
                        | (dfl_f32x2_to_e4m3x2(v[2] * inv_sc, v[3] * inv_sc) << 16);
    const uint32_t hi32 = dfl_f32x2_to_e4m3x2(v[4] * inv_sc, v[5] * inv_sc)
                        | (dfl_f32x2_to_e4m3x2(v[6] * inv_sc, v[7] * inv_sc) << 16);
    const uint32_t q = lane & 3u;
    const uint64_t at = static_cast<uint64_t>(t) * stride + g * 256u
        + (q & 1u) * 128u + (lane >> 2) * 8u + (q >> 1) * 4u;
    *reinterpret_cast<uint32_t*>(dst + at) = lo32;
    *reinterpret_cast<uint32_t*>(dst + at + 64u) = hi32;
}

// ---------------------------------------------------------------------------------------------
// 1A. Fused drafter embedding + layer-0 attn_norm (+ optional FP8/BF16/INT8 conv_proj inputs)
// ---------------------------------------------------------------------------------------------

struct DflEmbedNormArgs {
    const GlmStep* st;
    const uint8_t* embd;
    const float* gamma;     // layers[0].attn_norm [d]
    float* x_out;           // [nb][d] raw embedding
    float* h_out;           // [nb][d] normalized embedding
    uint16_t* h_bf16;       // optional [nb][d] pre-cast bf16 of h_out (for packed bf16 gemv)
    uint8_t* h_fp8;         // optional [nb][code_stride] E4M3 fragment-order h_out (for native FP8 gemv)
    float* h_fp8_sc;        // optional [nb] per-token E4M3 scale (amax / 448)
    int8_t* codes;          // optional [nb][code_stride] INT8 codes of h_out (when conv_i8)
    float* scale;           // optional [nb]
    int32_t* gsum;          // optional [nb][gsum_stride]
    uint64_t row_bytes;
    uint32_t d;
    uint32_t code_stride;
    uint32_t gsum_stride;
    float eps;
};

__device__ __forceinline__ void dfl_st8_bf16(uint16_t* dst, const float v[8]) {
    uint32_t w[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        w[k] = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(v[2 * k])))
             | (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(v[2 * k + 1]))) << 16);
    }
    *reinterpret_cast<uint4*>(dst) = make_uint4(w[0], w[1], w[2], w[3]);
}

__global__ void __launch_bounds__(1024) glm_dfl_embed_norm_kernel(DflEmbedNormArgs a) {
    __shared__ float red[32];
    LOOPY_PDL_ENTRY();
    const uint32_t t = blockIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t nw = blockDim.x >> 5;
    const uint32_t e0 = warp * 256u + lane * 8u;
    const uint32_t n_groups = a.d / 256u;
    const uint32_t tok = loopy_ld_act(&a.st->tok[t]);
    const uint8_t* row = a.embd + static_cast<uint64_t>(tok) * a.row_bytes;
    const float* table = reinterpret_cast<const float*>(row);
    const uint8_t* nib = row + n_groups * 8u;

    const float sc = __ldg(table + 2u * warp);
    const float off = __ldg(table + 2u * warp + 1u);
    const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(nib + e0 / 2u));
    float v[8];
    float ss = 0.0f;
    #pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        const float q = static_cast<float>((w >> (4u * j)) & 15u);
        v[j] = sc * q - off;
        ss = fmaf(v[j], v[j], ss);
    }
    st8(a.x_out + static_cast<uint64_t>(t) * a.d + e0, v);

    ss = dfl_block_sum(ss, red, nw);
    const float inv = 1.0f / sqrtf(ss / static_cast<float>(a.d) + a.eps);
    float gm[8];
    ld8_w(a.gamma + e0, gm);
    float amax = 0.0f;
    #pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        v[j] = v[j] * inv * gm[j];
        amax = fmaxf(amax, fabsf(v[j]));
    }
    st8(a.h_out + static_cast<uint64_t>(t) * a.d + e0, v);
    if (a.h_bf16 != nullptr) {
        dfl_st8_bf16(a.h_bf16 + static_cast<uint64_t>(t) * a.d + e0, v);
    }
    if (a.h_fp8 == nullptr && a.codes == nullptr) {
        return;
    }
    amax = block_max(amax, red, nw);
    if (a.h_fp8 != nullptr) {
        const float fp8_sc = fmaxf(amax / 448.0f, 1e-12f);
        if (threadIdx.x == 0u) {
            a.h_fp8_sc[t] = fp8_sc;
        }
        dfl_store_fp8_frag8(a.h_fp8, t, warp, lane, a.code_stride, v, 1.0f / fp8_sc);
    }
    if (a.codes == nullptr) {
        return;
    }
    float scale = fmaxf(amax / 127.0f, 5.9604645e-8f);
    scale = __half2float(__float2half_rn(scale));
    if (isinf(scale)) {
        scale = 65504.0f;
    }
    if (threadIdx.x == 0u) {
        a.scale[t] = scale;
    }
    unsigned long long lo = 0ull;
    int32_t gs = 0;
    #pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        int32_t c = __float2int_rn(v[j] / scale);
        c = max(-127, min(127, c));
        gs += c;
        const int32_t l = static_cast<int32_t>(static_cast<int8_t>(c & 0xFF));
        lo |= static_cast<unsigned long long>(static_cast<uint8_t>(l)) << (8u * j);
    }
    const uint32_t q = lane & 3u;
    const uint64_t at = static_cast<uint64_t>(t) * a.code_stride + warp * 256u
        + (q & 1u) * 128u + (lane >> 2) * 8u + (q >> 1) * 4u;
    *reinterpret_cast<uint32_t*>(a.codes + at) = static_cast<uint32_t>(lo);
    *reinterpret_cast<uint32_t*>(a.codes + at + 64u) = static_cast<uint32_t>(lo >> 32);
    gs = warp_sum_i(gs);
    if (lane == 0u && a.gsum != nullptr) {
        a.gsum[static_cast<uint64_t>(t) * a.gsum_stride + warp] = gs;
    }
}

// ---------------------------------------------------------------------------------------------
// 1B. Zero-spill vectorized block-conv + residual + RMSNorm + FP8/BF16/INT8/INT16 quantize
//     (1-CTA exact zero-spill kernel default + opt-in multi-CTA 2-pass split kernel)
// ---------------------------------------------------------------------------------------------
struct DflVecConvArgs {
    VecArgs v;
    uint16_t* h_bf16;       // optional [nb][k] pre-cast bf16 of h_out
    uint8_t* h_fp8;         // optional [nb][code_stride] E4M3 fragment-order h_out
    float* h_fp8_sc;        // optional [nb] per-token E4M3 scale
};

template <int RAW_SEG = 0>
__device__ __forceinline__ float4 dfl_ld4_parts_n(
    const float* base, uint64_t seg_stride, uint32_t n_seg, uint64_t idx
) {
    if constexpr (RAW_SEG == 1) {
        return loopy_ld_act(reinterpret_cast<const float4*>(base + idx));
    } else if constexpr (RAW_SEG == 2) {
        const float4 a = loopy_ld_act(reinterpret_cast<const float4*>(base + idx));
        const float4 b = loopy_ld_act(reinterpret_cast<const float4*>(base + seg_stride + idx));
        return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    } else if constexpr (RAW_SEG == 3) {
        const float4 a = loopy_ld_act(reinterpret_cast<const float4*>(base + idx));
        const float4 b = loopy_ld_act(reinterpret_cast<const float4*>(base + seg_stride + idx));
        const float4 c = loopy_ld_act(reinterpret_cast<const float4*>(base + 2ull * seg_stride + idx));
        return make_float4((a.x + b.x) + c.x, (a.y + b.y) + c.y, (a.z + b.z) + c.z, (a.w + b.w) + c.w);
    } else {
        float4 a = loopy_ld_act(reinterpret_cast<const float4*>(base + idx));
        for (uint32_t s = 1u; s < n_seg; ++s) {
            const float4 b = loopy_ld_act(reinterpret_cast<const float4*>(base + s * seg_stride + idx));
            a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
        }
        return a;
    }
}

__device__ __forceinline__ float4 dfl_ld4_parts(
    const float* base, uint64_t seg_stride, uint32_t n_seg, uint64_t idx
) {
    return dfl_ld4_parts_n<0>(base, seg_stride, n_seg, idx);
}

template <int RAW_SEG = 0>
__device__ __forceinline__ void dfl_conv_accum8(
    const VecArgs& a, uint32_t t, uint32_t e0, float r[8]
) {
    const uint32_t proj = 2u * a.conv_kernel * a.conv_groups;
    const uint32_t dseg = a.conv_dyn_seg > 0u ? a.conv_dyn_seg : 1u;
    const bool aligned_gs = (a.conv_gs >= 8u) && ((a.conv_gs & 7u) == 0u);
    const bool gs64 = (a.conv_gs == 64u);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t cg0 = aligned_gs ? (e0 / a.conv_gs) : 0u;

    #pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) r[j] = 0.0f;

    const uint32_t max_tap = (t + 1u < a.conv_kernel) ? (t + 1u) : a.conv_kernel;
    for (uint32_t tap = 0u; tap < max_tap; ++tap) {
        const uint32_t slot = a.conv_side * a.conv_kernel + tap;
        const uint64_t b_off = static_cast<uint64_t>(slot) * a.k + e0;
        const uint64_t x_off = static_cast<uint64_t>(t - tap) * a.raw_stride + e0;
        // Load in two float4 halves to keep live registers low (0 spills at 1024 threads!).
        if (aligned_gs) {
            float dyn;
            if (gs64) {
                // 8 consecutive lanes share the exact same conv_gs=64 group -> 8x fewer dyn loads!
                dyn = (lane & 7u) == 0u
                    ? ld_parts(a.conv_dyn, a.conv_dyn_seg_stride, dseg,
                               static_cast<uint64_t>(t) * proj + slot * a.conv_groups + cg0)
                    : 0.0f;
                dyn = __shfl_sync(0xFFFFFFFFu, dyn, lane & ~7u);
            } else {
                dyn = ld_parts(
                    a.conv_dyn, a.conv_dyn_seg_stride, dseg,
                    static_cast<uint64_t>(t) * proj + slot * a.conv_groups + cg0);
            }
            const float4 b0 = __ldg(reinterpret_cast<const float4*>(a.conv_base + b_off));
            const float4 x0 = dfl_ld4_parts_n<RAW_SEG>(a.raw, a.raw_seg_stride, a.raw_seg, x_off);
            r[0] = fmaf(dyn + b0.x, x0.x, r[0]);
            r[1] = fmaf(dyn + b0.y, x0.y, r[1]);
            r[2] = fmaf(dyn + b0.z, x0.z, r[2]);
            r[3] = fmaf(dyn + b0.w, x0.w, r[3]);
            const float4 b1 = __ldg(reinterpret_cast<const float4*>(a.conv_base + b_off + 4u));
            const float4 x1 = dfl_ld4_parts_n<RAW_SEG>(a.raw, a.raw_seg_stride, a.raw_seg, x_off + 4u);
            r[4] = fmaf(dyn + b1.x, x1.x, r[4]);
            r[5] = fmaf(dyn + b1.y, x1.y, r[5]);
            r[6] = fmaf(dyn + b1.z, x1.z, r[6]);
            r[7] = fmaf(dyn + b1.w, x1.w, r[7]);
        } else {
            const float4 b0 = __ldg(reinterpret_cast<const float4*>(a.conv_base + b_off));
            const float4 x0 = dfl_ld4_parts_n<RAW_SEG>(a.raw, a.raw_seg_stride, a.raw_seg, x_off);
            const uint64_t d_base = static_cast<uint64_t>(t) * proj + slot * a.conv_groups;
            r[0] = fmaf(ld_parts(a.conv_dyn, a.conv_dyn_seg_stride, dseg, d_base + (e0 + 0u) / a.conv_gs) + b0.x, x0.x, r[0]);
            r[1] = fmaf(ld_parts(a.conv_dyn, a.conv_dyn_seg_stride, dseg, d_base + (e0 + 1u) / a.conv_gs) + b0.y, x0.y, r[1]);
            r[2] = fmaf(ld_parts(a.conv_dyn, a.conv_dyn_seg_stride, dseg, d_base + (e0 + 2u) / a.conv_gs) + b0.z, x0.z, r[2]);
            r[3] = fmaf(ld_parts(a.conv_dyn, a.conv_dyn_seg_stride, dseg, d_base + (e0 + 3u) / a.conv_gs) + b0.w, x0.w, r[3]);
            const float4 b1 = __ldg(reinterpret_cast<const float4*>(a.conv_base + b_off + 4u));
            const float4 x1 = dfl_ld4_parts_n<RAW_SEG>(a.raw, a.raw_seg_stride, a.raw_seg, x_off + 4u);
            r[4] = fmaf(ld_parts(a.conv_dyn, a.conv_dyn_seg_stride, dseg, d_base + (e0 + 4u) / a.conv_gs) + b1.x, x1.x, r[4]);
            r[5] = fmaf(ld_parts(a.conv_dyn, a.conv_dyn_seg_stride, dseg, d_base + (e0 + 5u) / a.conv_gs) + b1.y, x1.y, r[5]);
            r[6] = fmaf(ld_parts(a.conv_dyn, a.conv_dyn_seg_stride, dseg, d_base + (e0 + 6u) / a.conv_gs) + b1.z, x1.z, r[6]);
            r[7] = fmaf(ld_parts(a.conv_dyn, a.conv_dyn_seg_stride, dseg, d_base + (e0 + 7u) / a.conv_gs) + b1.w, x1.w, r[7]);
        }
    }
    if (a.res != nullptr) {
        const float4 p0 = loopy_ld_act(reinterpret_cast<const float4*>(a.res + static_cast<uint64_t>(t) * a.k + e0));
        r[0] += p0.x; r[1] += p0.y; r[2] += p0.z; r[3] += p0.w;
        const float4 p1 = loopy_ld_act(reinterpret_cast<const float4*>(a.res + static_cast<uint64_t>(t) * a.k + e0 + 4u));
        r[4] += p1.x; r[5] += p1.y; r[6] += p1.z; r[7] += p1.w;
    }
}

__device__ __forceinline__ void dfl_store_quant8(
    const VecArgs& a, uint32_t t, uint32_t g, uint32_t lane, const float r[8], float scale
) {
    const int32_t ilim = a.act16 != 0u ? 32639 : 127;
    unsigned long long lo = 0ull;
    unsigned long long hi = 0ull;
    int32_t gs = 0;
    #pragma unroll
    for (uint32_t j = 0; j < 8u; ++j) {
        int32_t c = __float2int_rn(r[j] / scale);
        c = max(-ilim, min(ilim, c));
        gs += c;
        const int32_t l = static_cast<int32_t>(static_cast<int8_t>(c & 0xFF));
        lo |= static_cast<unsigned long long>(static_cast<uint8_t>(l)) << (8u * j);
        if (a.act16 != 0u) {
            hi |= static_cast<unsigned long long>(static_cast<uint8_t>((c - l) >> 8)) << (8u * j);
        }
    }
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
    if (lane == 0u) {
        a.gsum[static_cast<uint64_t>(t) * a.gsum_stride + g] = gs;
    }
}

// 1-CTA zero-spill vectorized conv kernel (STACK:0, templated on HAS_GAMMA / HAS_CODES / RAW_SEG).
template <bool HAS_GAMMA, bool HAS_CODES, int RAW_SEG = 0>
__global__ void __launch_bounds__(1024) glm_dfl_vec_conv_reg_kernel(DflVecConvArgs ca) {
    const VecArgs& a = ca.v;
    __shared__ float red[32];
    LOOPY_PDL_ENTRY();
    const uint32_t t = blockIdx.x;
    if (threadIdx.x == 0u && a.amax_reset != nullptr) {
        a.amax_reset[t] = 0u;
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t nw = blockDim.x >> 5;
    const uint32_t e0 = warp * 256u + lane * 8u;

    float r[8];
    dfl_conv_accum8<RAW_SEG>(a, t, e0, r);

    if (a.x_out != nullptr) {
        st8(a.x_out + static_cast<uint64_t>(t) * a.k + e0, r);
    }
    if constexpr (HAS_GAMMA) {
        float ss = 0.0f;
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) ss = fmaf(r[j], r[j], ss);
        ss = dfl_block_sum(ss, red, nw);
        const float inv_v = 1.0f / sqrtf(ss / static_cast<float>(a.k) + a.eps);
        const float4 g0 = __ldg(reinterpret_cast<const float4*>(a.gamma + e0));
        r[0] *= inv_v * g0.x; r[1] *= inv_v * g0.y; r[2] *= inv_v * g0.z; r[3] *= inv_v * g0.w;
        const float4 g1 = __ldg(reinterpret_cast<const float4*>(a.gamma + e0 + 4u));
        r[4] *= inv_v * g1.x; r[5] *= inv_v * g1.y; r[6] *= inv_v * g1.z; r[7] *= inv_v * g1.w;
    }
    if (a.h_out != nullptr) {
        st8(a.h_out + static_cast<uint64_t>(t) * a.k + e0, r);
    }
    if (ca.h_bf16 != nullptr) {
        dfl_st8_bf16(ca.h_bf16 + static_cast<uint64_t>(t) * a.k + e0, r);
    }
    if (HAS_CODES || ca.h_fp8 != nullptr) {
        float amax = 0.0f;
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) amax = fmaxf(amax, fabsf(r[j]));
        amax = block_max(amax, red, nw);
        if (ca.h_fp8 != nullptr) {
            const float fp8_sc = fmaxf(amax / 448.0f, 1e-12f);
            if (threadIdx.x == 0u) {
                ca.h_fp8_sc[t] = fp8_sc;
            }
            dfl_store_fp8_frag8(ca.h_fp8, t, warp, lane, a.code_stride, r, 1.0f / fp8_sc);
        }
        if constexpr (HAS_CODES) {
            const float lim = a.act16 != 0u ? 32639.0f : 127.0f;
            float scale = fmaxf(amax / lim, 5.9604645e-8f);
            if (a.act16 == 0u) {
                scale = __half2float(__float2half_rn(scale));
                if (isinf(scale)) scale = 65504.0f;
            }
            if (threadIdx.x == 0u) {
                a.scale[t] = scale;
            }
            dfl_store_quant8(a, t, warp, lane, r, scale);
        }
    }
}

// Multi-CTA 2-pass split conv vec: distributes 16 tokens across n_cta * 16 = 64..128 CTAs on 170 SMs.
// Zero atomics, zero spills, zero __syncthreads() in pass 2.
struct DflVecSplitArgs {
    VecArgs v;
    float* tmp;             // [nb][k] working buffer when v.x_out == nullptr
    float* part;            // [nb][n_cta] per-CTA partial sum-of-squares or amax
    uint16_t* h_bf16;       // optional [nb][k] pre-cast bf16 of h_out
    uint32_t n_cta;         // CTAs per token (2, 4, or 8)
};

// Pass 1: Grid dim3(n_cta, nb), Block dim3(256). Computes conv (+ res), writes x_out/tmp + part[t][bx].
template <bool COMPUTE_SS>
__global__ void __launch_bounds__(256) glm_dfl_vec_conv_p1_kernel(DflVecSplitArgs sa) {
    const VecArgs& a = sa.v;
    __shared__ float red[8];
    LOOPY_PDL_ENTRY();
    const uint32_t bx = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_groups = a.k / 256u;
    const uint32_t g0 = static_cast<uint32_t>(static_cast<uint64_t>(bx) * n_groups / sa.n_cta);
    const uint32_t g1 = static_cast<uint32_t>(static_cast<uint64_t>(bx + 1u) * n_groups / sa.n_cta);
    float* dst = a.x_out != nullptr ? a.x_out : sa.tmp;

    float acc = 0.0f;
    for (uint32_t g = g0 + warp; g < g1; g += 8u) {
        const uint32_t e0 = g * 256u + lane * 8u;
        float r[8];
        dfl_conv_accum8(a, t, e0, r);
        st8(dst + static_cast<uint64_t>(t) * a.k + e0, r);
        if constexpr (COMPUTE_SS) {
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) acc = fmaf(r[j], r[j], acc);
        } else {
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) acc = fmaxf(acc, fabsf(r[j]));
        }
    }
    if constexpr (COMPUTE_SS) {
        acc = warp_sum(acc);
        if (lane == 0u) red[warp] = acc;
        __syncthreads();
        if (threadIdx.x == 0u) {
            float s = red[0];
            #pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) s += red[w];
            sa.part[t * sa.n_cta + bx] = s;
        }
    } else {
        acc = warp_max(acc);
        if (lane == 0u) red[warp] = acc;
        __syncthreads();
        if (threadIdx.x == 0u) {
            float m = red[0];
            #pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) m = fmaxf(m, red[w]);
            sa.part[t * sa.n_cta + bx] = m;
        }
    }
}

// Pass 2: Grid dim3(n_cta, nb), Block dim3(256). ZERO __syncthreads()!
// HAS_GAMMA=true:  RMSNorm x_out -> h_out (+ h_bf16) (co & L0..L3 fo).
// HAS_GAMMA=false: INT8 quantize tmp -> codes + scale + gsum (+ amax_reset) (ci & fi).
template <bool HAS_GAMMA>
__global__ void __launch_bounds__(256) glm_dfl_vec_conv_p2_kernel(DflVecSplitArgs sa) {
    const VecArgs& a = sa.v;
    LOOPY_PDL_ENTRY();
    const uint32_t bx = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    if (bx == 0u && threadIdx.x == 0u && a.amax_reset != nullptr) {
        a.amax_reset[t] = 0u;
    }
    const uint32_t n_groups = a.k / 256u;
    const uint32_t g0 = static_cast<uint32_t>(static_cast<uint64_t>(bx) * n_groups / sa.n_cta);
    const uint32_t g1 = static_cast<uint32_t>(static_cast<uint64_t>(bx + 1u) * n_groups / sa.n_cta);
    const float* src = a.x_out != nullptr ? a.x_out : sa.tmp;

    if constexpr (HAS_GAMMA) {
        float ss = 0.0f;
        for (uint32_t c = 0u; c < sa.n_cta; ++c) {
            ss += loopy_ld_act(sa.part + t * sa.n_cta + c);
        }
        const float inv_v = 1.0f / sqrtf(ss / static_cast<float>(a.k) + a.eps);
        for (uint32_t g = g0 + warp; g < g1; g += 8u) {
            const uint32_t e0 = g * 256u + lane * 8u;
            float r[8];
            ld8_act(src + static_cast<uint64_t>(t) * a.k + e0, r);
            const float4 g0v = __ldg(reinterpret_cast<const float4*>(a.gamma + e0));
            r[0] *= inv_v * g0v.x; r[1] *= inv_v * g0v.y; r[2] *= inv_v * g0v.z; r[3] *= inv_v * g0v.w;
            const float4 g1v = __ldg(reinterpret_cast<const float4*>(a.gamma + e0 + 4u));
            r[4] *= inv_v * g1v.x; r[5] *= inv_v * g1v.y; r[6] *= inv_v * g1v.z; r[7] *= inv_v * g1v.w;
            if (a.h_out != nullptr) {
                st8(a.h_out + static_cast<uint64_t>(t) * a.k + e0, r);
            }
            if (sa.h_bf16 != nullptr) {
                dfl_st8_bf16(sa.h_bf16 + static_cast<uint64_t>(t) * a.k + e0, r);
            }
        }
    } else {
        float amax = 0.0f;
        for (uint32_t c = 0u; c < sa.n_cta; ++c) {
            amax = fmaxf(amax, loopy_ld_act(sa.part + t * sa.n_cta + c));
        }
        float scale = fmaxf(amax / 127.0f, 5.9604645e-8f);
        scale = __half2float(__float2half_rn(scale));
        if (isinf(scale)) scale = 65504.0f;
        if (bx == 0u && threadIdx.x == 0u) {
            a.scale[t] = scale;
        }
        for (uint32_t g = g0 + warp; g < g1; g += 8u) {
            const uint32_t e0 = g * 256u + lane * 8u;
            float r[8];
            ld8_act(src + static_cast<uint64_t>(t) * a.k + e0, r);
            dfl_store_quant8(a, t, g, lane, r, scale);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 2. Fast conv_proj / sel_hidden GEMV:
//    - Exact BF16 packed mma_bf16 (1-wave 156 CTAs x 8 warps, pre-PDL 2-deep prefetch, uint2 x)
//    - Opt-in FP8 E4M3 W8A16 (half DRAM bytes, exact bitwise E4M3->BF16 -> mma_bf16)
//    - Opt-in INT8 W8A8 MMA + templated BF16 fallback
// ---------------------------------------------------------------------------------------------

// Coalesced uint2 load + 2-shuffle transpose for mma_bf16 B-fragment (16 BF16 cols x 8 tokens).
// Halves ld.global count vs 2x uint32 and hits 1 contiguous 32-byte L2 sector per token.
__device__ __forceinline__ void dfl_ld_x_bf16_mma(
    const uint16_t* row_ptr, bool live, uint32_t col, uint32_t lane, uint32_t& b0, uint32_t& b1
) {
    const uint32_t tig = lane & 3u;
    const uint2 q = live
        ? loopy_ld_act(reinterpret_cast<const uint2*>(row_ptr + col + tig * 4u))
        : make_uint2(0u, 0u);
    const uint32_t base = lane & ~3u;
    const uint32_t s0 = base + (tig >> 1);
    const uint32_t s1 = base + 2u + (tig >> 1);
    const uint32_t x0 = __shfl_sync(0xFFFFFFFFu, q.x, s0);
    const uint32_t y0 = __shfl_sync(0xFFFFFFFFu, q.y, s0);
    const uint32_t x1 = __shfl_sync(0xFFFFFFFFu, q.x, s1);
    const uint32_t y1 = __shfl_sync(0xFFFFFFFFu, q.y, s1);
    b0 = (tig & 1u) ? y0 : x0;
    b1 = (tig & 1u) ? y1 : x1;
}

// Exact BF16 pre-packed mma.m16n8k16 weight matrix: [n_rt][k/16][32 lanes] uint4.
// Zero quantization error (100% bit-exact with DFL_BF16=1), 1 coalesced 128-bit load per step.
struct DflBf16Mat {
    uint4* w_mma = nullptr;
    uint32_t n_rows = 0;
    uint32_t n_rt = 0;
    uint32_t n_step = 0;     // k / 16
};

// One-shot load-time packer: BF16 [n_rows][k] -> mma_bf16 A-fragment order.
// Grid: dim3(n_rt), Block: dim3(32).
__global__ void __launch_bounds__(32) glm_dfl_pack_bf16_mma_kernel(
    const uint16_t* src, uint4* dst, uint32_t n_rows, uint32_t k
) {
    const uint32_t rt = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t r0 = rt * 16u + grp;
    const uint32_t r1 = r0 + 8u;
    const uint32_t n_step = k / 16u;
    const uint16_t* p0 = src + static_cast<uint64_t>(r0) * k + tig * 2u;
    const uint16_t* p1 = src + static_cast<uint64_t>(r1) * k + tig * 2u;
    for (uint32_t s = 0; s < n_step; ++s) {
        const uint32_t c = s * 16u;
        const uint32_t a0 = r0 < n_rows ? *reinterpret_cast<const uint32_t*>(p0 + c) : 0u;
        const uint32_t a1 = r1 < n_rows ? *reinterpret_cast<const uint32_t*>(p1 + c) : 0u;
        const uint32_t a2 = r0 < n_rows ? *reinterpret_cast<const uint32_t*>(p0 + c + 8u) : 0u;
        const uint32_t a3 = r1 < n_rows ? *reinterpret_cast<const uint32_t*>(p1 + c + 8u) : 0u;
        dst[(static_cast<uint64_t>(rt) * n_step + s) * 32u + lane] = make_uint4(a0, a1, a2, a3);
    }
}

struct DflGemvBf16PackedArgs {
    const uint4* w_mma;     // [n_rt][n_step][32]
    const uint16_t* x_bf16; // [n_tok][k] pre-cast bf16 (213 KB L2-resident!)
    float* out;             // [k_split][n_tok][n_rows]
    uint64_t out_seg_stride;
    uint32_t k_split;
    uint32_t n_rows;
    uint32_t n_rt;
    uint32_t n_step;        // k / 16
    uint32_t k;
    uint32_t n_tok;         // <= 16
};

// High-occupancy exact BF16 GEMV: default WARPS=8 x k_split=3 -> 156 CTAs (1 exact wave on 170 SMs,
// 1,248 warps), pre-PDL 2-deep uint4 weight prefetch, coalesced uint2 x_bf16 loads.
template <int NTG, int WARPS = 8>
__global__ void __launch_bounds__(WARPS * 32) glm_dfl_gemv_bf16_packed_kernel(DflGemvBf16PackedArgs a) {
    __shared__ float part[WARPS][16][NTG * 8];
    const uint32_t rt = blockIdx.x;
    const uint32_t seg = blockIdx.y;
    if (rt >= a.n_rt) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t total_warps = a.k_split * WARPS;
    const uint32_t g_warp = seg * WARPS + warp;
    const uint32_t s0 = static_cast<uint32_t>(static_cast<uint64_t>(g_warp) * a.n_step / total_warps);
    const uint32_t s1 = static_cast<uint32_t>(static_cast<uint64_t>(g_warp + 1u) * a.n_step / total_warps);

    // Pre-PDL weight prefetch (weights never change!).
    const uint4* wp = a.w_mma + (static_cast<uint64_t>(rt) * a.n_step + s0) * 32u + lane;
    uint4 w0 = s0 < s1 ? __ldg(wp) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w1 = (s0 + 1u) < s1 ? __ldg(wp + 32u) : make_uint4(0u, 0u, 0u, 0u);
    LOOPY_PDL_ENTRY();

    const uint16_t* xa = a.x_bf16 + static_cast<uint64_t>(grp) * a.k;
    const uint16_t* xb = xa + static_cast<uint64_t>(8u) * a.k;
    const bool tok_a = grp < a.n_tok;
    const bool tok_b = (NTG > 1) && (grp + 8u < a.n_tok);
    float c[NTG][4];
    #pragma unroll
    for (int oc = 0; oc < NTG; ++oc) {
        c[oc][0] = 0.0f; c[oc][1] = 0.0f; c[oc][2] = 0.0f; c[oc][3] = 0.0f;
    }

    for (uint32_t s = s0; s < s1; ++s) {
        const uint4 w2 = (s + 2u) < s1
            ? __ldg(wp + static_cast<uint64_t>(s - s0 + 2u) * 32u)
            : w1;
        const uint32_t col = s * 16u;
        uint32_t b0a, b1a;
        dfl_ld_x_bf16_mma(xa, tok_a, col, lane, b0a, b1a);
        mma_bf16(c[0], w0.x, w0.y, w0.z, w0.w, b0a, b1a);
        if constexpr (NTG > 1) {
            uint32_t b0b, b1b;
            dfl_ld_x_bf16_mma(xb, tok_b, col, lane, b0b, b1b);
            mma_bf16(c[1], w0.x, w0.y, w0.z, w0.w, b0b, b1b);
        }
        w0 = w1;
        w1 = w2;
    }

    #pragma unroll
    for (int oc = 0; oc < NTG; ++oc) {
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            part[warp][grp + (i >> 1) * 8u][oc * 8u + 2u * tig + (i & 1u)] = c[oc][i];
        }
    }
    __syncthreads();
    const uint32_t r0 = rt * 16u;
    constexpr uint32_t n_out = 16u * NTG * 8u;
    for (uint32_t idx = threadIdx.x; idx < n_out; idx += WARPS * 32u) {
        const uint32_t row = idx / (NTG * 8u);
        const uint32_t tok = idx - row * (NTG * 8u);
        if (r0 + row < a.n_rows && tok < a.n_tok) {
            float sum = part[0][row][tok];
            #pragma unroll
            for (uint32_t ww = 1; ww < WARPS; ++ww) {
                sum += part[ww][row][tok];
            }
            a.out[static_cast<uint64_t>(seg) * a.out_seg_stride + static_cast<uint64_t>(tok) * a.n_rows + r0 + row] = sum;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 2B. Native Hardware FP8 E4M3 conv_proj / sel_hidden GEMV (LOOPY_GLIMMER_DFL_CONV_FP8=1)
//     5.54 MB per conv_proj (HALF of BF16!), hardware mma.m16n8k32.f32.e4m3.e4m3.f32 on sm_89+,
//     zero bit-unpacking, zero shuffles, pre-PDL 2-deep weight prefetch.
// ---------------------------------------------------------------------------------------------
struct DflFp8Mat {
    uint4* w_fp8 = nullptr;  // [n_rt][n_groups * 8][32] pre-packed mma.m16n8k32 E4M3 A-fragments
    float* w_sc = nullptr;   // [n_rt * 16] per-row scale = amax / 448.0f
    uint32_t n_rows = 0;
    uint32_t n_rt = 0;
    uint32_t n_groups = 0;   // k / 256
};

// One-shot load-time packer: BF16 [n_rows][k] -> per-row scaled E4M3 in mma.m16n8k32 A-fragment order.
// Grid: dim3(n_rt), Block: dim3(32). Requires k % 256 == 0.
__global__ void __launch_bounds__(32) glm_dfl_pack_bf16_to_fp8_kernel(
    const uint16_t* src, uint4* dst_w, float* dst_sc, uint32_t n_rows, uint32_t k
) {
    const uint32_t rt = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    const uint32_t n_groups = k / 256u;
    __shared__ float row_sc[16];
    if (lane < 16u) {
        const uint32_t r = rt * 16u + lane;
        float amax = 0.0f;
        if (r < n_rows) {
            const uint16_t* rp = src + static_cast<uint64_t>(r) * k;
            for (uint32_t c = 0; c < k; ++c) {
                amax = fmaxf(amax, fabsf(bf16_to_f32(__ldg(rp + c))));
            }
        }
        const float sc = fmaxf(amax / 448.0f, 1e-12f);
        row_sc[lane] = sc;
        dst_sc[rt * 16u + lane] = sc;
    }
    __syncwarp();

    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t r0 = rt * 16u + grp;
    const uint32_t r1 = r0 + 8u;
    const float inv0 = 1.0f / row_sc[grp];
    const float inv1 = 1.0f / row_sc[grp + 8u];
    const auto q4_e4m3 = [&](uint32_t r, uint32_t c0, float inv) -> uint32_t {
        if (r >= n_rows) return 0u;
        const uint16_t* rp = src + static_cast<uint64_t>(r) * k + c0;
        const float f0 = bf16_to_f32(__ldg(rp + 0u)) * inv;
        const float f1 = bf16_to_f32(__ldg(rp + 1u)) * inv;
        const float f2 = bf16_to_f32(__ldg(rp + 2u)) * inv;
        const float f3 = bf16_to_f32(__ldg(rp + 3u)) * inv;
        return dfl_f32x2_to_e4m3x2(f0, f1) | (dfl_f32x2_to_e4m3x2(f2, f3) << 16);
    };
    for (uint32_t g = 0; g < n_groups; ++g) {
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t base_c = g * 256u + s * 32u + tig * 4u;
            const uint32_t a0 = q4_e4m3(r0, base_c, inv0);
            const uint32_t a1 = q4_e4m3(r1, base_c, inv1);
            const uint32_t a2 = q4_e4m3(r0, base_c + 16u, inv0);
            const uint32_t a3 = q4_e4m3(r1, base_c + 16u, inv1);
            dst_w[(static_cast<uint64_t>(rt) * n_groups * 8u + g * 8u + s) * 32u + lane] = make_uint4(a0, a1, a2, a3);
        }
    }
}

struct DflGemvFp8Args {
    const uint4* w_fp8;     // [n_rt][n_groups * 8][32]
    const float* w_sc;      // [n_rt * 16]
    const uint8_t* x_fp8;   // [n_tok][code_stride] E4M3 in exact mma.m16n8k32 B-fragment order
    const float* x_sc;      // [n_tok] per-token E4M3 scale
    float* out;             // [k_split][n_tok][n_rows]
    uint64_t out_seg_stride;
    uint32_t k_split;
    uint32_t n_rows;
    uint32_t n_rt;
    uint32_t n_groups;
    uint32_t n_tok;         // <= 16
    uint32_t code_stride;
};

// Native FP8 E4M3 Tensor Core GEMV (exact W4.5 uint4 half-group kernel, default):
// - WARPS == 1: zero SMEM, zero __syncthreads(), 1 warp per (rt, seg).
// - WARPS == 4 or 8: 1-wave 156 CTAs x 4..8 warps on 170 SMs, partitioned across 52 half-groups.
template <int NTG, int WARPS = 4>
__global__ void __launch_bounds__(WARPS * 32) glm_dfl_gemv_fp8_kernel(DflGemvFp8Args a) {
    const uint32_t rt = blockIdx.x;
    const uint32_t seg = blockIdx.y;
    if (rt >= a.n_rt) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t n_hb = a.n_groups * 2u;
    const uint32_t total_warps = a.k_split * WARPS;
    const uint32_t g_warp = seg * WARPS + warp;
    const uint32_t hb0 = static_cast<uint32_t>(static_cast<uint64_t>(g_warp) * n_hb / total_warps);
    const uint32_t hb1 = static_cast<uint32_t>(static_cast<uint64_t>(g_warp + 1u) * n_hb / total_warps);

    const uint4* wp = a.w_fp8 + (static_cast<uint64_t>(rt) * a.n_groups * 8u + hb0 * 4u) * 32u + lane;
    uint4 w_cur = hb0 < hb1 ? __ldg(wp) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w_nxt = (hb0 < hb1) ? __ldg(wp + 32u) : w_cur;
    LOOPY_PDL_ENTRY();

    float c[NTG][4];
    #pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
        c[tg][0] = 0.0f; c[tg][1] = 0.0f; c[tg][2] = 0.0f; c[tg][3] = 0.0f;
    }

    for (uint32_t hb = hb0; hb < hb1; ++hb) {
        const uint32_t g = hb >> 1;
        const uint32_t half = hb & 1u;
        uint4 bq[NTG][2];
        #pragma unroll
        for (int tg = 0; tg < NTG; ++tg) {
            const uint32_t tok = static_cast<uint32_t>(tg) * 8u + grp;
            if (tok < a.n_tok) {
                const uint64_t at = static_cast<uint64_t>(tok) * a.code_stride + g * 256u + tig * 64u + half * 32u;
                bq[tg][0] = loopy_ld_act(reinterpret_cast<const uint4*>(a.x_fp8 + at));
                bq[tg][1] = loopy_ld_act(reinterpret_cast<const uint4*>(a.x_fp8 + at + 16u));
            } else {
                bq[tg][0] = make_uint4(0u, 0u, 0u, 0u);
                bq[tg][1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (uint32_t s4 = 0; s4 < 4u; ++s4) {
            const bool has_next2 = (s4 + 2u < 4u) || (hb + 1u < hb1);
            const uint4 w2 = has_next2 ? __ldg(wp + 64u) : w_nxt;
            wp += 32u;
            #pragma unroll
            for (int tg = 0; tg < NTG; ++tg) {
                const uint4 bv = bq[tg][s4 >> 1];
                dfl_mma_e4m3(c[tg], w_cur.x, w_cur.y, w_cur.z, w_cur.w,
                             (s4 & 1u) ? bv.z : bv.x, (s4 & 1u) ? bv.w : bv.y);
            }
            w_cur = w_nxt;
            w_nxt = w2;
        }
    }

    if constexpr (WARPS == 1) {
        const uint32_t r0 = rt * 16u + grp;
        const uint32_t r1 = r0 + 8u;
        const float ws0 = __ldg(a.w_sc + r0);
        const float ws1 = __ldg(a.w_sc + r1);
        float* out = a.out + static_cast<uint64_t>(seg) * a.out_seg_stride;
        #pragma unroll
        for (int tg = 0; tg < NTG; ++tg) {
            const uint32_t ta = static_cast<uint32_t>(tg) * 8u + 2u * tig;
            const uint32_t tb = ta + 1u;
            const float sa = ta < a.n_tok ? loopy_ld_act(a.x_sc + ta) : 0.0f;
            const float sb = tb < a.n_tok ? loopy_ld_act(a.x_sc + tb) : 0.0f;
            if (r0 < a.n_rows) {
                if (ta < a.n_tok) out[static_cast<uint64_t>(ta) * a.n_rows + r0] = c[tg][0] * (ws0 * sa);
                if (tb < a.n_tok) out[static_cast<uint64_t>(tb) * a.n_rows + r0] = c[tg][1] * (ws0 * sb);
            }
            if (r1 < a.n_rows) {
                if (ta < a.n_tok) out[static_cast<uint64_t>(ta) * a.n_rows + r1] = c[tg][2] * (ws1 * sa);
                if (tb < a.n_tok) out[static_cast<uint64_t>(tb) * a.n_rows + r1] = c[tg][3] * (ws1 * sb);
            }
        }
    } else {
        __shared__ float part[WARPS][16][NTG * 8 + 1];
        #pragma unroll
        for (int oc = 0; oc < NTG; ++oc) {
            #pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                part[warp][grp + (i >> 1) * 8u][oc * 8u + 2u * tig + (i & 1u)] = c[oc][i];
            }
        }
        __syncthreads();
        const uint32_t r0 = rt * 16u;
        constexpr uint32_t n_out = 16u * NTG * 8u;
        for (uint32_t idx = threadIdx.x; idx < n_out; idx += WARPS * 32u) {
            const uint32_t row = idx / (NTG * 8u);
            const uint32_t tok = idx - row * (NTG * 8u);
            if (r0 + row < a.n_rows && tok < a.n_tok) {
                float sum = part[0][row][tok];
                #pragma unroll
                for (uint32_t ww = 1; ww < WARPS; ++ww) {
                    sum += part[ww][row][tok];
                }
                const float sc = __ldg(a.w_sc + r0 + row) * loopy_ld_act(a.x_sc + tok);
                a.out[static_cast<uint64_t>(seg) * a.out_seg_stride + static_cast<uint64_t>(tok) * a.n_rows + r0 + row] = sum * sc;
            }
        }
    }
}

// Opt-in 100%-uint4 pair-partitioned FP8 E4M3 GEMV (LOOPY_GLIMMER_DFL_FP8_PAIR=1):
// 104 2-step pairs (each = 1 coalesced 16-byte uint4 x_fp8 load), 2x better warp balance,
// half bq registers, bank-conflict-free SMEM reduction.
template <int NTG, int WARPS = 8>
__global__ void __launch_bounds__(WARPS * 32) glm_dfl_gemv_fp8_pair_kernel(DflGemvFp8Args a) {
    const uint32_t rt = blockIdx.x;
    const uint32_t seg = blockIdx.y;
    if (rt >= a.n_rt) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t n_pairs = a.n_groups * 4u;
    const uint32_t total_warps = a.k_split * WARPS;
    const uint32_t g_warp = seg * WARPS + warp;
    const uint32_t p0 = static_cast<uint32_t>(static_cast<uint64_t>(g_warp) * n_pairs / total_warps);
    const uint32_t p1 = static_cast<uint32_t>(static_cast<uint64_t>(g_warp + 1u) * n_pairs / total_warps);

    const uint4* wp = a.w_fp8 + (static_cast<uint64_t>(rt) * a.n_groups * 8u + p0 * 2u) * 32u + lane;
    uint4 w_cur = p0 < p1 ? __ldg(wp) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w_nxt = p0 < p1 ? __ldg(wp + 32u) : w_cur;
    LOOPY_PDL_ENTRY();

    float c[NTG][4];
    #pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
        c[tg][0] = 0.0f; c[tg][1] = 0.0f; c[tg][2] = 0.0f; c[tg][3] = 0.0f;
    }

    for (uint32_t p = p0; p < p1; ++p) {
        const uint32_t g = p >> 2;
        const uint32_t q = p & 3u;
        const uint32_t x_off = g * 256u + tig * 64u + q * 16u;
        uint4 bq[NTG];
        #pragma unroll
        for (int tg = 0; tg < NTG; ++tg) {
            const uint32_t tok = static_cast<uint32_t>(tg) * 8u + grp;
            bq[tg] = tok < a.n_tok
                ? loopy_ld_act(reinterpret_cast<const uint4*>(a.x_fp8 + static_cast<uint64_t>(tok) * a.code_stride + x_off))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        const bool has_next_p = (p + 1u) < p1;
        const uint4 w2 = has_next_p ? __ldg(wp + 64u) : w_nxt;
        #pragma unroll
        for (int tg = 0; tg < NTG; ++tg) {
            dfl_mma_e4m3(c[tg], w_cur.x, w_cur.y, w_cur.z, w_cur.w, bq[tg].x, bq[tg].y);
        }
        wp += 32u;
        w_cur = w_nxt;
        w_nxt = w2;
        const uint4 w3 = has_next_p ? __ldg(wp + 64u) : w_nxt;
        #pragma unroll
        for (int tg = 0; tg < NTG; ++tg) {
            dfl_mma_e4m3(c[tg], w_cur.x, w_cur.y, w_cur.z, w_cur.w, bq[tg].z, bq[tg].w);
        }
        wp += 32u;
        w_cur = w_nxt;
        w_nxt = w3;
    }

    __shared__ float part[WARPS][16][NTG * 8 + 1];
    #pragma unroll
    for (int oc = 0; oc < NTG; ++oc) {
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            part[warp][grp + (i >> 1) * 8u][oc * 8u + 2u * tig + (i & 1u)] = c[oc][i];
        }
    }
    __syncthreads();
    const uint32_t r0 = rt * 16u;
    constexpr uint32_t n_out = 16u * NTG * 8u;
    for (uint32_t idx = threadIdx.x; idx < n_out; idx += WARPS * 32u) {
        const uint32_t row = idx / (NTG * 8u);
        const uint32_t tok = idx - row * (NTG * 8u);
        if (r0 + row < a.n_rows && tok < a.n_tok) {
            float sum = part[0][row][tok];
            #pragma unroll
            for (uint32_t ww = 1; ww < WARPS; ++ww) {
                sum += part[ww][row][tok];
            }
            const float sc = __ldg(a.w_sc + r0 + row) * loopy_ld_act(a.x_sc + tok);
            a.out[static_cast<uint64_t>(seg) * a.out_seg_stride + static_cast<uint64_t>(tok) * a.n_rows + r0 + row] = sum * sc;
        }
    }
}

struct DflI8Mat {
    uint4* w_i8 = nullptr;   // [n_rt][n_groups * 8][32] pre-packed mma.m16n8k32 A-fragments
    float* w_sc = nullptr;   // [n_rt * 16] per-row symmetric scale (amax / 127)
    uint32_t n_rows = 0;
    uint32_t n_rt = 0;
    uint32_t n_groups = 0;
};

// One-shot load-time packer: BF16 [n_rows][k] -> per-row symmetric INT8 in mma_s8 fragment order.
// Grid: dim3(n_rt), Block: dim3(32).
__global__ void __launch_bounds__(32) glm_dfl_pack_bf16_to_i8_kernel(
    const uint16_t* src, uint4* dst_w, float* dst_sc, uint32_t n_rows, uint32_t k
) {
    const uint32_t rt = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    const uint32_t n_groups = k / 256u;
    // Compute per-row amax for the 16 rows in this tile (lanes 0..15 each scan 1 row).
    __shared__ float row_sc[16];
    if (lane < 16u) {
        const uint32_t r = rt * 16u + lane;
        float mx = 0.0f;
        if (r < n_rows) {
            const uint16_t* rp = src + static_cast<uint64_t>(r) * k;
            for (uint32_t c = 0; c < k; ++c) {
                mx = fmaxf(mx, fabsf(bf16_to_f32(rp[c])));
            }
        }
        const float sc = fmaxf(mx / 127.0f, 1e-8f);
        row_sc[lane] = sc;
        dst_sc[rt * 16u + lane] = sc;
    }
    __syncwarp();

    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t r0 = rt * 16u + grp;
    const uint32_t r1 = r0 + 8u;
    const float inv0 = 1.0f / row_sc[grp];
    const float inv1 = 1.0f / row_sc[grp + 8u];
    const auto q4 = [&](uint32_t r, uint32_t c0, float inv) -> uint32_t {
        if (r >= n_rows) return 0u;
        const uint16_t* rp = src + static_cast<uint64_t>(r) * k + c0;
        uint32_t pack = 0u;
        #pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            int32_t q = __float2int_rn(bf16_to_f32(rp[j]) * inv);
            q = max(-127, min(127, q));
            pack |= static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (8u * j);
        }
        return pack;
    };
    for (uint32_t g = 0; g < n_groups; ++g) {
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t base_c = g * 256u + s * 32u + tig * 4u;
            const uint32_t a0 = q4(r0, base_c, inv0);
            const uint32_t a1 = q4(r1, base_c, inv1);
            const uint32_t a2 = q4(r0, base_c + 16u, inv0);
            const uint32_t a3 = q4(r1, base_c + 16u, inv1);
            dst_w[(static_cast<uint64_t>(rt) * n_groups * 8u + g * 8u + s) * 32u + lane] = make_uint4(a0, a1, a2, a3);
        }
    }
}

struct DflGemvI8Args {
    const uint4* w_i8;
    const float* w_sc;
    const int8_t* codes;    // [n_tok][code_stride] in glm_gemm fragment order
    const float* scale;     // [n_tok]
    float* out;             // [k_split][n_tok][n_rows]
    uint64_t out_seg_stride;
    uint32_t k_split;
    uint32_t n_rows;
    uint32_t n_rt;
    uint32_t n_groups;
    uint32_t n_tok;         // <= 16
    uint32_t code_stride;
};

// 1 warp per (row_tile, k_split): zero smem, zero barriers, zero weight unpack ALU.
template <int NTG>
__global__ void __launch_bounds__(32) glm_dfl_gemv_i8_kernel(DflGemvI8Args a) {
    const uint32_t rt = blockIdx.x;
    const uint32_t seg = blockIdx.y;
    if (rt >= a.n_rt) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t g0 = static_cast<uint32_t>(static_cast<uint64_t>(seg) * a.n_groups / a.k_split);
    const uint32_t g1 = static_cast<uint32_t>(static_cast<uint64_t>(seg + 1u) * a.n_groups / a.k_split);
    if (g0 >= g1) return;

    const uint4* wp = a.w_i8 + (static_cast<uint64_t>(rt) * a.n_groups + g0) * 8u * 32u + lane;
    uint4 w_cur = __ldg(wp);
    LOOPY_PDL_ENTRY();

    int32_t c[NTG][4];
    #pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
        c[tg][0] = 0; c[tg][1] = 0; c[tg][2] = 0; c[tg][3] = 0;
    }

    for (uint32_t g = g0; g < g1; ++g) {
        #pragma unroll
        for (uint32_t hb = 0; hb < 2u; ++hb) {
            uint4 bq[NTG][2];
            #pragma unroll
            for (int tg = 0; tg < NTG; ++tg) {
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
            #pragma unroll
            for (uint32_t s4 = 0; s4 < 4u; ++s4) {
                const uint32_t s = hb * 4u + s4;
                const bool has_next = (s + 1u < 8u) || (g + 1u < g1);
                const uint4 w_nxt = has_next ? __ldg(wp + 32u) : w_cur;
                wp += 32u;
                const uint32_t av[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
                #pragma unroll
                for (int tg = 0; tg < NTG; ++tg) {
                    const uint4 bv = bq[tg][s4 >> 1];
                    mma_s8(c[tg], av, (s4 & 1u) ? bv.z : bv.x, (s4 & 1u) ? bv.w : bv.y);
                }
                w_cur = w_nxt;
            }
        }
    }

    const uint32_t r0 = rt * 16u + grp;
    const uint32_t r1 = r0 + 8u;
    const float ws0 = __ldg(a.w_sc + r0);
    const float ws1 = __ldg(a.w_sc + r1);
    float* out = a.out + static_cast<uint64_t>(seg) * a.out_seg_stride;
    #pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
        const uint32_t ta = static_cast<uint32_t>(tg) * 8u + 2u * tig;
        const uint32_t tb = ta + 1u;
        const float sa = ta < a.n_tok ? loopy_ld_act(a.scale + ta) : 0.0f;
        const float sb = tb < a.n_tok ? loopy_ld_act(a.scale + tb) : 0.0f;
        if (r0 < a.n_rows) {
            if (ta < a.n_tok) out[static_cast<uint64_t>(ta) * a.n_rows + r0] = static_cast<float>(c[tg][0]) * (ws0 * sa);
            if (tb < a.n_tok) out[static_cast<uint64_t>(tb) * a.n_rows + r0] = static_cast<float>(c[tg][1]) * (ws0 * sb);
        }
        if (r1 < a.n_rows) {
            if (ta < a.n_tok) out[static_cast<uint64_t>(ta) * a.n_rows + r1] = static_cast<float>(c[tg][2]) * (ws1 * sa);
            if (tb < a.n_tok) out[static_cast<uint64_t>(tb) * a.n_rows + r1] = static_cast<float>(c[tg][3]) * (ws1 * sb);
        }
    }
}

// Templated fast BF16 fallback (used when LOOPY_GLIMMER_DFL_CONV_INT8=0 or act16=1).
// Eliminates runtime native branch & dead f16 registers when NATIVE=true, and uses 2 warps/CTA.
template <bool NATIVE, int WARPS = 2>
__global__ void __launch_bounds__(WARPS * 32) glm_dfl_gemv_bf16_kernel(GemvArgs a) {
    __shared__ float part[WARPS][16][GLM_MAX_BLOCK];
    LOOPY_PDL_ENTRY();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t r0 = blockIdx.x * 16u;
    const uint32_t seg = blockIdx.y;
    const uint32_t n_seg = a.k_split > 0u ? a.k_split : 1u;
    const uint32_t n_step = a.k / 16u;
    const uint32_t total_warps = n_seg * WARPS;
    const uint32_t g_warp = seg * WARPS + warp;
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
    float c[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    const auto h2 = [](uint32_t v) {
        return pack_h2(bf16_to_f32(static_cast<uint16_t>(v)), bf16_to_f32(static_cast<uint16_t>(v >> 16)));
    };
    const auto bf2 = [](float2 v) {
        return uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(v.x)))
             | (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(v.y))) << 16);
    };
    for (uint32_t sb = s0; sb < s1; sb += kGemvBatch) {
        uint32_t w[kGemvBatch][4];
        float2 x[kGemvBatch][2][2];
        #pragma unroll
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
        #pragma unroll
        for (uint32_t j = 0; j < kGemvBatch; ++j) {
            if constexpr (NATIVE) {
                mma_bf16(c[0], w[j][0], w[j][1], w[j][2], w[j][3], bf2(x[j][0][0]), bf2(x[j][0][1]));
                if (a.n_tok > 8u) {
                    mma_bf16(c[1], w[j][0], w[j][1], w[j][2], w[j][3], bf2(x[j][1][0]), bf2(x[j][1][1]));
                }
            } else {
                const uint32_t a0 = h2(w[j][0]);
                const uint32_t a1 = h2(w[j][1]);
                const uint32_t a2 = h2(w[j][2]);
                const uint32_t a3 = h2(w[j][3]);
                for (uint32_t oc = 0; oc < 2u; ++oc) {
                    float h[4], l[4];
                    split_h(x[j][oc][0].x, h[0], l[0]);
                    split_h(x[j][oc][0].y, h[1], l[1]);
                    split_h(x[j][oc][1].x, h[2], l[2]);
                    split_h(x[j][oc][1].y, h[3], l[3]);
                    mma_f16(c[oc], a0, a1, a2, a3, pack_h2(h[0], h[1]), pack_h2(h[2], h[3]));
                    mma_f16(c[oc], a0, a1, a2, a3, pack_h2(l[0], l[1]), pack_h2(l[2], l[3]));
                }
            }
        }
    }
    for (uint32_t oc = 0; oc < 2u; ++oc) {
        for (uint32_t i = 0; i < 4u; ++i) {
            part[warp][grp + (i >> 1) * 8u][oc * 8u + 2u * tig + (i & 1u)] = c[oc][i];
        }
    }
    __syncthreads();
    for (uint32_t idx = threadIdx.x; idx < 256u; idx += WARPS * 32u) {
        const uint32_t row = idx >> 4;
        const uint32_t tok = idx & 15u;
        if (r0 + row < a.n_rows && tok < a.n_tok) {
            float sum = part[0][row][tok];
            for (uint32_t ww = 1; ww < WARPS; ++ww) {
                sum += part[ww][row][tok];
            }
            a.out[static_cast<uint64_t>(seg) * a.out_seg_stride + static_cast<uint64_t>(tok) * a.n_rows + r0 + row] = sum;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 3. Fused multi-layer KV writer for record_inject (replaces 5 separate glm_kv_kernel launches)
// ---------------------------------------------------------------------------------------------

constexpr uint32_t kDflMaxLayers = 16u;

struct DflKvAllArgs {
    const GlmStep* st;
    const float* y;
    const float* freq;
    const float* k_norm[kDflMaxLayers];
    __half* ctx_k[kDflMaxLayers];
    __half* ctx_v[kDflMaxLayers];
    uint64_t y_seg_stride;
    uint32_t y_seg;
    uint32_t y_stride;
    uint32_t kv_dim;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    float eps;
};

// Grid: dim3(n_kv_heads, n_tok, n_layers_in_batch), Block: dim3(32).
__global__ void __launch_bounds__(32) glm_dfl_kv_all_kernel(DflKvAllArgs a) {
    LOOPY_PDL_ENTRY();
    const uint32_t li = blockIdx.z;
    KvArgs kv = {};
    kv.st = a.st;
    kv.y = a.y;
    kv.k_norm = a.k_norm[li];
    kv.freq = a.freq;
    kv.kv_k = a.ctx_k[li];
    kv.kv_v = a.ctx_v[li];
    kv.y_seg_stride = a.y_seg_stride;
    kv.y_seg = a.y_seg;
    kv.y_stride = a.y_stride;
    kv.k_off = li * 2u * a.kv_dim;
    kv.v_off = li * 2u * a.kv_dim + a.kv_dim;
    kv.n_kv_heads = a.n_kv_heads;
    kv.head_dim = a.head_dim;
    kv.neox = 1u;
    kv.mma = 1u;
    kv.eps = a.eps;
    write_kv(kv, blockIdx.x, blockIdx.y);
}

// ---------------------------------------------------------------------------------------------
// 4 & 8. Two-stage LM head: optional pruned 1-bit coarse, multi-CTA top-M, fast warp top-K + LSE
// ---------------------------------------------------------------------------------------------

// Computes per-group importance: sum_{e in g} out_norm[e]^2 * mean_r(head_row_sc[r][g].x^2).
__global__ void __launch_bounds__(256) glm_dfl_group_importance_kernel(
    const float* out_norm, const float2* head_row_sc, float* imp_out, uint32_t vocab, uint32_t n_groups
) {
    __shared__ float red[8];
    const uint32_t g = blockIdx.x;
    if (g >= n_groups) return;
    const float gn = out_norm[g * 256u + threadIdx.x];
    float norm_sq = block_sum(gn * gn, red, 8u);
    float w_sq = 0.0f;
    for (uint32_t r = threadIdx.x; r < vocab; r += 256u) {
        const float sc = head_row_sc[static_cast<uint64_t>(r) * n_groups + g].x;
        w_sq += sc * sc;
    }
    w_sq = block_sum(w_sq, red, 8u);
    if (threadIdx.x == 0u) {
        imp_out[g] = norm_sq * (w_sq / static_cast<float>(vocab));
    }
}

// Compacts head_1b[n_rt][n_groups][32] -> dst[n_rt][keep_grps][32] using grp_map[keep_grps].
__global__ void __launch_bounds__(32) glm_dfl_compact_head_1b_kernel(
    const uint4* src, uint4* dst, const uint32_t* grp_map, uint32_t n_groups, uint32_t keep_grps
) {
    const uint32_t rt = blockIdx.x;
    const uint32_t kg = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t sg = grp_map[kg];
    dst[(static_cast<uint64_t>(rt) * keep_grps + kg) * 32u + lane] =
        src[(static_cast<uint64_t>(rt) * n_groups + sg) * 32u + lane];
}

struct DflHead1bPrunedArgs {
    const uint4* head_1b;   // [n_rt][n_groups_used][32]
    const uint32_t* grp_map;// [n_groups_used] source group indices
    const int8_t* codes;    // [n_tok][code_stride], offset to slot 1
    int16_t* out;           // [n_tok][vocab]
    uint32_t n_rt;
    uint32_t vocab;
    uint32_t n_groups;      // keep_grps (< full ng)
    uint32_t n_tok;         // <= 16
    uint32_t code_stride;
};

// Pruned-column 1-bit coarse head (only used when LOOPY_GLIMMER_DFL_HEAD_KEEP_GRPS < ng;
// unpruned default calls untouched v3 glm_head_1b_kernel<WARPS> directly for 0 overhead).
template <int WARPS>
__global__ void __launch_bounds__(WARPS * 32) glm_dfl_head_1b_pruned_kernel(DflHead1bPrunedArgs a) {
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
        const uint32_t cg = __ldg(a.grp_map + g);
        #pragma unroll
        for (uint32_t hb = 0; hb < 2u; ++hb) {
            uint4 bq[2][2];
            #pragma unroll
            for (int tg = 0; tg < 2; ++tg) {
                const uint32_t tok = static_cast<uint32_t>(tg) * 8u + grp;
                if (tok < a.n_tok) {
                    const uint64_t at = static_cast<uint64_t>(tok) * a.code_stride + cg * 256u + tig * 64u + hb * 32u;
                    bq[tg][0] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + at));
                    bq[tg][1] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + at + 16u));
                } else {
                    bq[tg][0] = make_uint4(0u, 0u, 0u, 0u);
                    bq[tg][1] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            #pragma unroll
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
    #pragma unroll
    for (int tg = 0; tg < 2; ++tg) {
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

// Optimized 1-bit coarse LM head for DFlash-2 (100% bit-exact vs glm_head_1b_kernel):
// - Pre-PDL 2-deep weight prefetch (LOOPY_PDL_ENTRY) overlaps DRAM startup with vec_out
// - Bank-conflict-free double-buffered SMEM activation staging (8x less L2 read traffic at WARPS=8)
// - Shared-memory transpose epilogue for 100% coalesced int16 output stores (0 write amplification)
// - Compile-time NTG = 1|2 eliminates runtime n_tok > 8 branch.
template <int NTG, int WARPS>
__global__ void __launch_bounds__(WARPS * 32) glm_dfl_head_1b_kernel(Head1bArgs a) {
    if (a.n_groups == 0u) return;
    union Smem {
        uint4 b[2][16][20];               // 10,240 B: 0 bank conflicts on lds.128 across quarter-warps
        int16_t out[16][WARPS * 16];      // <= 4,096 B: coalesced output transpose
    };
    __shared__ Smem sm;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t rt = blockIdx.x * static_cast<uint32_t>(WARPS) + warp;
    const bool live = rt < a.n_rt;
    const uint4* wp = a.head_1b + static_cast<uint64_t>(rt) * a.n_groups * 32u + lane;

    uint4 w0 = live ? __ldg(wp) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w1 = (live && 1u < a.n_groups) ? __ldg(wp + 32u) : w0;
    LOOPY_PDL_ENTRY();

    const auto load_b = [&](uint32_t buf, uint32_t g) {
        constexpr uint32_t kLoadElems = NTG * 128u; // 128 uint4 for NTG=1 (<=8 tok), 256 for NTG=2 (<=16 tok)
        #pragma unroll
        for (uint32_t i = threadIdx.x; i < kLoadElems; i += WARPS * 32u) {
            const uint32_t tok_ld = i >> 4;
            const uint32_t u4_ld = i & 15u;
            const uint32_t p = ((u4_ld & 3u) << 2) | (u4_ld >> 2);
            sm.b[buf][tok_ld][p] = tok_ld < a.n_tok
                ? loopy_ld_act(reinterpret_cast<const uint4*>(
                      a.codes + static_cast<uint64_t>(tok_ld) * a.code_stride + g * 256u + u4_ld * 16u))
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    load_b(0u, 0u);
    __syncthreads();

    int32_t c[NTG][4];
    #pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
        c[tg][0] = 0; c[tg][1] = 0; c[tg][2] = 0; c[tg][3] = 0;
    }

    for (uint32_t g = 0u; g < a.n_groups; ++g) {
        const uint32_t cur = g & 1u;
        const uint32_t nxt = cur ^ 1u;
        const uint4 w2 = (live && g + 2u < a.n_groups) ? __ldg(wp + (g + 2u) * 32u) : w1;
        if (g + 1u < a.n_groups) {
            load_b(nxt, g + 1u);
        }
        if (live) {
            const uint32_t ww[4] = {w0.x, w0.y, w0.z, w0.w};
            #pragma unroll
            for (uint32_t hb = 0u; hb < 2u; ++hb) {
                uint4 bq[NTG][2];
                #pragma unroll
                for (int tg = 0; tg < NTG; ++tg) {
                    const uint32_t tok = static_cast<uint32_t>(tg) * 8u + grp;
                    bq[tg][0] = sm.b[cur][tok][((hb * 2u) << 2) | tig];
                    bq[tg][1] = sm.b[cur][tok][((hb * 2u + 1u) << 2) | tig];
                }
                #pragma unroll
                for (uint32_t s4 = 0u; s4 < 4u; ++s4) {
                    const uint32_t s = hb * 4u + s4;
                    const uint32_t wpair = ww[s >> 1];
                    const uint32_t ms = (s & 1u) ? (wpair >> 16) : wpair;
                    const uint32_t av[4] = {
                        spread1_pm1(ms), spread1_pm1(ms >> 4), spread1_pm1(ms >> 8), spread1_pm1(ms >> 12)
                    };
                    #pragma unroll
                    for (int tg = 0; tg < NTG; ++tg) {
                        const uint4 bv = bq[tg][s4 >> 1];
                        mma_s8(c[tg], av, (s4 & 1u) ? bv.z : bv.x, (s4 & 1u) ? bv.w : bv.y);
                    }
                }
            }
        }
        w0 = w1;
        w1 = w2;
        if (g + 1u < a.n_groups) {
            __syncthreads();
        }
    }

    __syncthreads();
    if (live) {
        #pragma unroll
        for (int tg = 0; tg < NTG; ++tg) {
            const uint32_t ta = static_cast<uint32_t>(tg) * 8u + 2u * tig;
            const uint32_t tb = ta + 1u;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t tok = (i & 1) ? tb : ta;
                const uint32_t rr = warp * 16u + grp + (i >= 2 ? 8u : 0u);
                const int32_t q = max(-32768, min(32767, c[tg][i] >> 5));
                sm.out[tok][rr] = static_cast<int16_t>(q);
            }
        }
    }
    __syncthreads();

    const uint32_t row0 = blockIdx.x * static_cast<uint32_t>(WARPS) * 16u;
    constexpr uint32_t kPairs = static_cast<uint32_t>(WARPS) * 8u;
    const uint32_t total_pairs = a.n_tok * kPairs;
    const bool even_vocab = (a.vocab & 1u) == 0u;
    for (uint32_t idx = threadIdx.x; idx < total_pairs; idx += WARPS * 32u) {
        const uint32_t tok = idx / kPairs;
        const uint32_t p = idx - tok * kPairs;
        const uint32_t r = row0 + p * 2u;
        if (r + 1u < a.vocab && even_vocab) {
            const uint32_t v32 = *reinterpret_cast<const uint32_t*>(&sm.out[tok][p * 2u]);
            *reinterpret_cast<uint32_t*>(a.out + static_cast<uint64_t>(tok) * a.vocab + r) = v32;
        } else {
            if (r < a.vocab) a.out[static_cast<uint64_t>(tok) * a.vocab + r] = sm.out[tok][p * 2u];
            if (r + 1u < a.vocab) a.out[static_cast<uint64_t>(tok) * a.vocab + r + 1u] = sm.out[tok][p * 2u + 1u];
        }
    }
}

// 1-Kernel Full-Range 1-Unit Exact Top-M (4096-bin u>>4 + 16-bin SMEM refinement)
// + 1920-CTA Prefetched Refine + 1 KB SMEM Top-K:
// - Covers ALL 65,536 int16 values [-32768, +32767] with ZERO coarse-bucket blind spots
//   (4096 bins = 16-wide coarse histogram -> 4x less SMEM atomic contention than 1024-bin,
//   then reuses the same 16 KB SMEM to refine the single boundary bin to 1-unit exactness!).
// - 1 single kernel launch, 16.3 KB SMEM, zero extra global buffers, LOOPY_PDL_ENTRY().
constexpr uint32_t kDflTopmExactBins = 4096u;
constexpr uint32_t kDflTopmEqCap = 4096u;

// Single-kernel full-range 1-unit exact Top-M. Grid: dim3(ns), Block: dim3(1024).
__global__ void __launch_bounds__(1024) glm_dfl_topm_exact_kernel(CoarseTopmArgs a) {
    __shared__ union {
        uint32_t hist[kDflTopmExactBins];
        uint32_t eq_pack[kDflTopmEqCap];  // (tok_id << 4) | (u & 15)
    } sm;
    __shared__ uint32_t warp_tot[32];
    __shared__ uint32_t sub_hist[16];
    __shared__ uint32_t s_tb, s_cum, s_rem, s_above, s_eq_cnt;
    __shared__ uint32_t s_sub_tb, s_sub_cum, s_sub_rem, s_sub_above, s_sub_eq;
    LOOPY_PDL_ENTRY();
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    uint32_t* out = a.cands + static_cast<uint64_t>(t) * a.m;
    if (a.vocab <= a.m) {
        for (uint32_t i = tid; i < a.vocab; i += 1024u) out[i] = i;
        return;
    }

    sm.hist[tid] = 0u;
    sm.hist[tid + 1024u] = 0u;
    sm.hist[tid + 2048u] = 0u;
    sm.hist[tid + 3072u] = 0u;
    if (tid < 16u) sub_hist[tid] = 0u;
    __syncthreads();

    const int16_t* row_s = a.scores + static_cast<uint64_t>(t) * a.vocab;
    const uint32_t n8 = a.vocab >> 3;
    const uint4* v8 = reinterpret_cast<const uint4*>(row_s);

    // Pass 1: Full-range 4096-bin (16-wide) histogram over u = (uint16_t)x ^ 0x8000u.
    for (uint32_t i = tid; i < n8; i += 1024u) {
        const uint4 p = __ldg(v8 + i);
        const uint32_t words[4] = {p.x, p.y, p.z, p.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t b0 = ((words[k] & 0xFFFFu) ^ 0x8000u) >> 4;
            const uint32_t b1 = ((words[k] >> 16) ^ 0x8000u) >> 4;
            atomicAdd(&sm.hist[b0], 1u);
            atomicAdd(&sm.hist[b1], 1u);
        }
    }
    for (uint32_t i = (n8 << 3) + tid; i < a.vocab; i += 1024u) {
        const uint32_t b = (static_cast<uint32_t>(static_cast<uint16_t>(__ldg(row_s + i))) ^ 0x8000u) >> 4;
        atomicAdd(&sm.hist[b], 1u);
    }
    __syncthreads();

    // Parallel 1024-thread descending prefix scan over 4096 bins (tid=0 owns bins [4092..4095]).
    const uint32_t r = 1023u - tid;
    const uint32_t h0 = sm.hist[4u * r + 0u];
    const uint32_t h1 = sm.hist[4u * r + 1u];
    const uint32_t h2 = sm.hist[4u * r + 2u];
    const uint32_t h3 = sm.hist[4u * r + 3u];
    const uint32_t my_sum = h0 + h1 + h2 + h3;
    uint32_t ws = my_sum;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, ws, o);
        if (lane >= static_cast<uint32_t>(o)) ws += v;
    }
    if (lane == 31u) warp_tot[warp] = ws;
    __syncthreads();
    if (warp == 0u) {
        uint32_t wt = warp_tot[lane];
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, wt, o);
            if (lane >= static_cast<uint32_t>(o)) wt += v;
        }
        warp_tot[lane] = wt;
    }
    __syncthreads();
    const uint32_t incl = (warp > 0u ? warp_tot[warp - 1u] : 0u) + ws;
    const uint32_t excl = incl - my_sum;
    if (excl < a.m && incl >= a.m) {
        uint32_t c = excl;
        if (c + h3 >= a.m) {
            s_tb = 4u * r + 3u;
        } else if ((c += h3) + h2 >= a.m) {
            s_tb = 4u * r + 2u;
        } else if ((c += h2) + h1 >= a.m) {
            s_tb = 4u * r + 1u;
        } else {
            c += h1;
            s_tb = 4u * r + 0u;
        }
        s_cum = c;
        s_rem = a.m - c;
        s_above = 0u;
        s_eq_cnt = 0u;
    }
    __syncthreads();

    const uint32_t tb = s_tb;
    const uint32_t ca = s_cum;
    const uint32_t rm = s_rem;

    // Pass 2: Emit all b > tb directly; stash b == tb into reused SMEM sm.eq_pack + 16-bin sub_hist.
    for (uint32_t i = tid; i < n8; i += 1024u) {
        const uint4 p = __ldg(v8 + i);
        const uint32_t words[4] = {p.x, p.y, p.z, p.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t base = (i << 3) + static_cast<uint32_t>(k << 1);
            const uint32_t u0 = (words[k] & 0xFFFFu) ^ 0x8000u;
            const uint32_t b0 = u0 >> 4;
            if (b0 > tb) {
                out[atomicAdd(&s_above, 1u)] = base;
            } else if (b0 == tb) {
                const uint32_t lo0 = u0 & 15u;
                atomicAdd(&sub_hist[lo0], 1u);
                const uint32_t sl = atomicAdd(&s_eq_cnt, 1u);
                if (sl < kDflTopmEqCap) sm.eq_pack[sl] = (base << 4) | lo0;
            }
            const uint32_t u1 = (words[k] >> 16) ^ 0x8000u;
            const uint32_t b1 = u1 >> 4;
            if (b1 > tb) {
                out[atomicAdd(&s_above, 1u)] = base + 1u;
            } else if (b1 == tb) {
                const uint32_t lo1 = u1 & 15u;
                atomicAdd(&sub_hist[lo1], 1u);
                const uint32_t sl = atomicAdd(&s_eq_cnt, 1u);
                if (sl < kDflTopmEqCap) sm.eq_pack[sl] = ((base + 1u) << 4) | lo1;
            }
        }
    }
    for (uint32_t i = (n8 << 3) + tid; i < a.vocab; i += 1024u) {
        const uint32_t u = static_cast<uint32_t>(static_cast<uint16_t>(__ldg(row_s + i))) ^ 0x8000u;
        const uint32_t b = u >> 4;
        if (b > tb) {
            out[atomicAdd(&s_above, 1u)] = i;
        } else if (b == tb) {
            const uint32_t lo = u & 15u;
            atomicAdd(&sub_hist[lo], 1u);
            const uint32_t sl = atomicAdd(&s_eq_cnt, 1u);
            if (sl < kDflTopmEqCap) sm.eq_pack[sl] = (i << 4) | lo;
        }
    }
    __syncthreads();

    // Pass 3: Exact 1-unit sub-bin selection for the boundary bin (0.1 us in SMEM).
    if (tid == 0u) {
        uint32_t sc = 0u;
        uint32_t stb = 0u;
        for (int s = 15; s >= 0; --s) {
            const uint32_t cnt = sub_hist[s];
            if (sc + cnt >= rm) {
                stb = static_cast<uint32_t>(s);
                break;
            }
            sc += cnt;
        }
        s_sub_tb = stb;
        s_sub_cum = sc;
        s_sub_rem = rm - sc;
        s_sub_above = 0u;
        s_sub_eq = 0u;
    }
    __syncthreads();

    const uint32_t eq_cnt = s_eq_cnt;
    const uint32_t stb = s_sub_tb;
    const uint32_t sca = s_sub_cum;
    const uint32_t srm = s_sub_rem;
    if (eq_cnt <= kDflTopmEqCap) {
        for (uint32_t i = tid; i < eq_cnt; i += 1024u) {
            const uint32_t pk = sm.eq_pack[i];
            const uint32_t lo = pk & 15u;
            const uint32_t id = pk >> 4;
            if (lo > stb) {
                out[ca + atomicAdd(&s_sub_above, 1u)] = id;
            } else if (lo == stb) {
                const uint32_t pos = atomicAdd(&s_sub_eq, 1u);
                if (pos < srm) out[ca + sca + pos] = id;
            }
        }
    } else {
        // Ultra-rare fallback (>4096 tokens in a single 16-wide boundary bin, e.g. all-equal scores).
        for (uint32_t i = tid; i < n8; i += 1024u) {
            const uint4 p = __ldg(v8 + i);
            const uint32_t words[4] = {p.x, p.y, p.z, p.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t base = (i << 3) + static_cast<uint32_t>(k << 1);
                const uint32_t u0 = (words[k] & 0xFFFFu) ^ 0x8000u;
                if ((u0 >> 4) == tb) {
                    const uint32_t lo0 = u0 & 15u;
                    if (lo0 > stb) out[ca + atomicAdd(&s_sub_above, 1u)] = base;
                    else if (lo0 == stb) {
                        const uint32_t pos = atomicAdd(&s_sub_eq, 1u);
                        if (pos < srm) out[ca + sca + pos] = base;
                    }
                }
                const uint32_t u1 = (words[k] >> 16) ^ 0x8000u;
                if ((u1 >> 4) == tb) {
                    const uint32_t lo1 = u1 & 15u;
                    if (lo1 > stb) out[ca + atomicAdd(&s_sub_above, 1u)] = base + 1u;
                    else if (lo1 == stb) {
                        const uint32_t pos = atomicAdd(&s_sub_eq, 1u);
                        if (pos < srm) out[ca + sca + pos] = base + 1u;
                    }
                }
            }
        }
        for (uint32_t i = (n8 << 3) + tid; i < a.vocab; i += 1024u) {
            const uint32_t u = static_cast<uint32_t>(static_cast<uint16_t>(__ldg(row_s + i))) ^ 0x8000u;
            if ((u >> 4) == tb) {
                const uint32_t lo = u & 15u;
                if (lo > stb) out[ca + atomicAdd(&s_sub_above, 1u)] = i;
                else if (lo == stb) {
                    const uint32_t pos = atomicAdd(&s_sub_eq, 1u);
                    if (pos < srm) out[ca + sca + pos] = i;
                }
            }
        }
    }
}

// High-parallelism (1920-CTA) exact G256 head refine with PDL + 2-deep weight prefetch.
// Grid: dim3((m + 3) / 4, ns), Block: dim3(128).
__global__ void __launch_bounds__(128) glm_dfl_head_refine_fast_kernel(HeadRefineArgs a) {
    LOOPY_PDL_ENTRY();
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
    uint32_t packed = a.n_groups > 0u ? __ldg(reinterpret_cast<const uint32_t*>(wrow)) : 0u;
    uint2 act8 = a.n_groups > 0u ? __ldg(reinterpret_cast<const uint2*>(arow)) : make_uint2(0u, 0u);
    float acc = 0.0f;
    for (uint32_t g = 0; g < a.n_groups; ++g) {
        const uint32_t next_p = (g + 1u < a.n_groups)
            ? __ldg(reinterpret_cast<const uint32_t*>(wrow + (g + 1u) * 128u)) : packed;
        const uint2 next_a = (g + 1u < a.n_groups)
            ? __ldg(reinterpret_cast<const uint2*>(arow + (g + 1u) * 256u)) : act8;
        const int32_t q_lo = static_cast<int32_t>(packed & 0x0F0F0F0Fu);
        const int32_t q_hi = static_cast<int32_t>((packed >> 4) & 0x0F0F0F0Fu);
        int32_t dot = __dp4a(q_lo, static_cast<int32_t>(act8.x), __dp4a(q_hi, static_cast<int32_t>(act8.y), 0));
        dot = warp_sum_i(dot);
        if (lane == 0u) {
            const float2 sc = __ldg(srow + g);
            const int32_t gs = loopy_ld_act(grow + g);
            acc = fmaf(sc.x, static_cast<float>(dot - 8 * gs), fmaf(sc.y, static_cast<float>(gs), acc));
        }
        packed = next_p;
        act8 = next_a;
    }
    if (lane == 0u) {
        a.out[static_cast<uint64_t>(t) * a.m + m_idx] = acc * loopy_ld_act(a.scale + t);
    }
}

__device__ __forceinline__ bool dfl_better_vk(float va, uint32_t ka, float vb, uint32_t kb) {
    return ka != kNone && (kb == kNone || va > vb || (va == vb && ka < kb));
}

// Fast 2-stage warp-shuffle Top-K (256 threads = 8 warps, 2 barriers total) + exact lse_topM[t].
struct DflTopkIndexedArgs {
    const float* val;    // [n_tok][m]
    const uint32_t* key; // [n_tok][m]
    uint32_t* cand;      // [n_tok][GLM_MAX_TOPK]
    float* unary;        // [n_tok][GLM_MAX_TOPK]
    float* lse_out;      // [n_tok] log-sum-exp over all m scaled/softcapped logits
    uint32_t m;
    uint32_t top_k;
    float logit_scale;
    float softcap;       // applied to unary (0 when softcap_post != 0)
    float lse_softcap;   // always d.softcap so lse_topM is in final logit space
};

// Lightweight 1 KB SMEM variant for M <= 512 (drops unused 32 KB static cval/ckey SMEM!).
__global__ void __launch_bounds__(256) glm_dfl_topk_small_kernel(DflTopkIndexedArgs a) {
    __shared__ float wval[8 * GLM_MAX_TOPK];
    __shared__ uint32_t wkey[8 * GLM_MAX_TOPK];
    __shared__ float red[8];
    LOOPY_PDL_ENTRY();
    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const float* v_in = a.val + static_cast<uint64_t>(t) * a.m;
    const uint32_t* k_in = a.key + static_cast<uint64_t>(t) * a.m;

    const auto final_logit = [&](float x) -> float {
        if (a.logit_scale != 0.0f) x *= a.logit_scale;
        if (a.lse_softcap > 0.0f) x = a.lse_softcap * tanhf(x / a.lse_softcap);
        return x;
    };

    const uint32_t i0 = tid;
    const uint32_t i1 = tid + 256u;
    float v0 = i0 < a.m ? loopy_ld_act(v_in + i0) : -INFINITY;
    uint32_t k0 = i0 < a.m ? loopy_ld_act(k_in + i0) : kNone;
    float v1 = i1 < a.m ? loopy_ld_act(v_in + i1) : -INFINITY;
    uint32_t k1 = i1 < a.m ? loopy_ld_act(k_in + i1) : kNone;

    const float lv0 = k0 != kNone ? final_logit(v0) : -INFINITY;
    const float lv1 = k1 != kNone ? final_logit(v1) : -INFINITY;
    const float lmax = block_max(fmaxf(lv0, lv1), red, 8u);
    float lsum = (k0 != kNone ? __expf(lv0 - lmax) : 0.0f)
               + (k1 != kNone ? __expf(lv1 - lmax) : 0.0f);
    lsum = dfl_block_sum(lsum, red, 8u);
    if (tid == 0u && a.lse_out != nullptr) {
        a.lse_out[t] = lmax + logf(fmaxf(lsum, 1e-38f));
    }

    for (uint32_t r = 0u; r < a.top_k; ++r) {
        const bool pick1 = dfl_better_vk(v1, k1, v0, k0);
        float bv = pick1 ? v1 : v0;
        uint32_t bk = pick1 ? k1 : k0;
        uint32_t bl = lane;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            const uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, bk, o);
            const uint32_t ol = __shfl_xor_sync(0xFFFFFFFFu, bl, o);
            if (dfl_better_vk(ov, ok, bv, bk)) {
                bv = ov; bk = ok; bl = ol;
            }
        }
        if (lane == 0u) {
            wval[warp * GLM_MAX_TOPK + r] = bv;
            wkey[warp * GLM_MAX_TOPK + r] = bk;
        }
        if (lane == bl && bk != kNone) {
            if (pick1) { v1 = -INFINITY; k1 = kNone; }
            else { v0 = -INFINITY; k0 = kNone; }
        }
    }
    __syncthreads();

    if (warp == 0u) {
        float lv[4];
        uint32_t lk[4];
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint32_t idx = lane + c * 32u;
            const uint32_t w_idx = idx / GLM_MAX_TOPK;
            const uint32_t r_idx = idx % GLM_MAX_TOPK;
            if (r_idx < a.top_k) {
                lv[c] = wval[w_idx * GLM_MAX_TOPK + r_idx];
                lk[c] = wkey[w_idx * GLM_MAX_TOPK + r_idx];
            } else {
                lv[c] = -INFINITY;
                lk[c] = kNone;
            }
        }
        for (uint32_t r = 0u; r < a.top_k; ++r) {
            float bv = lv[0];
            uint32_t bk = lk[0];
            uint32_t bc = 0u;
            #pragma unroll
            for (uint32_t c = 1u; c < 4u; ++c) {
                if (dfl_better_vk(lv[c], lk[c], bv, bk)) {
                    bv = lv[c]; bk = lk[c]; bc = c;
                }
            }
            uint32_t bl = lane;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                const uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, bk, o);
                const uint32_t ol = __shfl_xor_sync(0xFFFFFFFFu, bl, o);
                if (dfl_better_vk(ov, ok, bv, bk)) {
                    bv = ov; bk = ok; bl = ol;
                }
            }
            if (lane == 0u) {
                float x = bv;
                if (a.logit_scale != 0.0f) x *= a.logit_scale;
                if (a.softcap > 0.0f) x = a.softcap * tanhf(x / a.softcap);
                a.cand[t * GLM_MAX_TOPK + r] = bk;
                a.unary[t * GLM_MAX_TOPK + r] = x;
            }
            if (lane == bl && bk != kNone) {
                lv[bc] = -INFINITY;
                lk[bc] = kNone;
            }
        }
    }
}

__global__ void __launch_bounds__(256) glm_dfl_topk_indexed_kernel(DflTopkIndexedArgs a) {
    __shared__ float wval[8 * GLM_MAX_TOPK];
    __shared__ uint32_t wkey[8 * GLM_MAX_TOPK];
    __shared__ float red[8];
    __shared__ float cval[4096];
    __shared__ uint32_t ckey[4096];

    const uint32_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const float* v_in = a.val + static_cast<uint64_t>(t) * a.m;
    const uint32_t* k_in = a.key + static_cast<uint64_t>(t) * a.m;

    const auto final_logit = [&](float x) -> float {
        if (a.logit_scale != 0.0f) x *= a.logit_scale;
        if (a.lse_softcap > 0.0f) x = a.lse_softcap * tanhf(x / a.lse_softcap);
        return x;
    };

    if (a.m <= 512u) {
        // Ultra-fast register-resident path for M <= 512 (2 elements per thread, zero smem cval/ckey!).
        const uint32_t i0 = tid;
        const uint32_t i1 = tid + 256u;
        float v0 = i0 < a.m ? loopy_ld_act(v_in + i0) : -INFINITY;
        uint32_t k0 = i0 < a.m ? loopy_ld_act(k_in + i0) : kNone;
        float v1 = i1 < a.m ? loopy_ld_act(v_in + i1) : -INFINITY;
        uint32_t k1 = i1 < a.m ? loopy_ld_act(k_in + i1) : kNone;

        // Compute lse_topM across all m candidates in final logit space.
        const float lv0 = k0 != kNone ? final_logit(v0) : -INFINITY;
        const float lv1 = k1 != kNone ? final_logit(v1) : -INFINITY;
        float lmax = block_max(fmaxf(lv0, lv1), red, 8u);
        float lsum = (k0 != kNone ? __expf(lv0 - lmax) : 0.0f)
                   + (k1 != kNone ? __expf(lv1 - lmax) : 0.0f);
        lsum = dfl_block_sum(lsum, red, 8u);
        if (tid == 0u && a.lse_out != nullptr) {
            a.lse_out[t] = lmax + logf(fmaxf(lsum, 1e-38f));
        }

        // Stage 1: Each warp extracts its exact top_k using pure warp shuffles (0 barriers!).
        for (uint32_t r = 0u; r < a.top_k; ++r) {
            const bool pick1 = dfl_better_vk(v1, k1, v0, k0);
            float bv = pick1 ? v1 : v0;
            uint32_t bk = pick1 ? k1 : k0;
            uint32_t bl = lane;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                const uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, bk, o);
                const uint32_t ol = __shfl_xor_sync(0xFFFFFFFFu, bl, o);
                if (dfl_better_vk(ov, ok, bv, bk)) {
                    bv = ov; bk = ok; bl = ol;
                }
            }
            if (lane == 0u) {
                wval[warp * GLM_MAX_TOPK + r] = bv;
                wkey[warp * GLM_MAX_TOPK + r] = bk;
            }
            if (lane == bl && bk != kNone) {
                if (pick1) { v1 = -INFINITY; k1 = kNone; }
                else { v0 = -INFINITY; k0 = kNone; }
            }
        }
    } else {
        // General path for 512 < M <= 4096 (e.g. M=1024 or M=4096 in unit tests).
        float lmax = -INFINITY;
        for (uint32_t s = tid; s < a.m; s += 256u) {
            const float v = loopy_ld_act(v_in + s);
            const uint32_t k = loopy_ld_act(k_in + s);
            cval[s] = v;
            ckey[s] = k;
            lmax = fmaxf(lmax, final_logit(v));
        }
        lmax = block_max(lmax, red, 8u);
        float lsum = 0.0f;
        for (uint32_t s = tid; s < a.m; s += 256u) {
            lsum += __expf(final_logit(cval[s]) - lmax);
        }
        lsum = dfl_block_sum(lsum, red, 8u);
        if (tid == 0u && a.lse_out != nullptr) {
            a.lse_out[t] = lmax + logf(fmaxf(lsum, 1e-38f));
        }

        // Stage 1: Each warp scans its strided slice [warp*32 + lane, stride 256] (0 barriers inside loop!).
        for (uint32_t r = 0u; r < a.top_k; ++r) {
            float bv = -INFINITY;
            uint32_t bk = kNone;
            uint32_t bs = kNone;
            for (uint32_t s = tid; s < a.m; s += 256u) {
                const float v = cval[s];
                const uint32_t k = ckey[s];
                if (dfl_better_vk(v, k, bv, bk)) {
                    bv = v; bk = k; bs = s;
                }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                const uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, bk, o);
                const uint32_t os = __shfl_xor_sync(0xFFFFFFFFu, bs, o);
                if (dfl_better_vk(ov, ok, bv, bk)) {
                    bv = ov; bk = ok; bs = os;
                }
            }
            if (lane == 0u) {
                wval[warp * GLM_MAX_TOPK + r] = bv;
                wkey[warp * GLM_MAX_TOPK + r] = bk;
                if (bs != kNone) {
                    cval[bs] = -INFINITY;
                    ckey[bs] = kNone;
                }
            }
            __syncwarp();
        }
    }
    __syncthreads();

    // Stage 2: Warp 0 merges 8 * top_k <= 128 candidates in registers (0 barriers!).
    if (warp == 0u) {
        float lv[4];
        uint32_t lk[4];
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint32_t idx = lane + c * 32u;
            const uint32_t w_idx = idx / GLM_MAX_TOPK;
            const uint32_t r_idx = idx % GLM_MAX_TOPK;
            if (r_idx < a.top_k) {
                lv[c] = wval[w_idx * GLM_MAX_TOPK + r_idx];
                lk[c] = wkey[w_idx * GLM_MAX_TOPK + r_idx];
            } else {
                lv[c] = -INFINITY;
                lk[c] = kNone;
            }
        }
        for (uint32_t r = 0u; r < a.top_k; ++r) {
            float bv = lv[0];
            uint32_t bk = lk[0];
            uint32_t bc = 0u;
            #pragma unroll
            for (uint32_t c = 1u; c < 4u; ++c) {
                if (dfl_better_vk(lv[c], lk[c], bv, bk)) {
                    bv = lv[c]; bk = lk[c]; bc = c;
                }
            }
            uint32_t bl = lane;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                const uint32_t ok = __shfl_xor_sync(0xFFFFFFFFu, bk, o);
                const uint32_t ol = __shfl_xor_sync(0xFFFFFFFFu, bl, o);
                if (dfl_better_vk(ov, ok, bv, bk)) {
                    bv = ov; bk = ok; bl = ol;
                }
            }
            if (lane == 0u) {
                float x = bv;
                if (a.logit_scale != 0.0f) x *= a.logit_scale;
                if (a.softcap > 0.0f) x = a.softcap * tanhf(x / a.softcap);
                a.cand[t * GLM_MAX_TOPK + r] = bk;
                a.unary[t * GLM_MAX_TOPK + r] = x;
            }
            if (lane == bl && bk != kNone) {
                lv[bc] = -INFINITY;
                lk[bc] = kNone;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 5. Coalesced SMEM + BF16 MMA selector kernel (supports arbitrary known prefix tokens!)
// ---------------------------------------------------------------------------------------------
struct DflSelectorArgs {
    SelectorArgs s;
    uint32_t mask_token;
};

// Grid: dim3(ns), Block: dim3(256). Requires rank <= 512 && rank % 16 == 0.
template <bool USE_MMA>
__global__ void __launch_bounds__(256) glm_dfl_selector_kernel(DflSelectorArgs da) {
    const SelectorArgs& a = da.s;
    extern __shared__ __align__(16) uint8_t sm_raw[];
    LOOPY_PDL_ENTRY();
    const uint32_t s = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t rank = a.rank;
    const uint32_t top_k = a.top_k;
    const uint32_t gseg = a.gate_seg > 0u ? a.gate_seg : 1u;

    float* sm_gate = reinterpret_cast<float*>(sm_raw);
    uint16_t* sm_nx = reinterpret_cast<uint16_t*>(sm_gate + rank);
    uint16_t* sm_pv_bf = sm_nx + 16u * rank;
    float* sm_pv_f32 = reinterpret_cast<float*>(sm_nx + 16u * rank);

    // 1. Coalesced load of gate[s][0..rank) once.
    for (uint32_t r = tid; r < rank; r += 256u) {
        sm_gate[r] = ld_parts(a.gate, a.gate_seg_stride, gseg, static_cast<uint64_t>(s) * rank + r);
    }

    // 2. Coalesced uint4 load of next[cand[s][0..top_k-1]][0..rank) (16 threads per row).
    const uint32_t row_id = tid >> 4;
    const uint32_t col_t = tid & 15u;
    const uint32_t n_u4 = rank >> 3;  // 8 bf16 per uint4
    if (row_id < top_k) {
        const uint32_t tok = loopy_ld_act(a.cand + s * GLM_MAX_TOPK + row_id);
        const uint4* src = reinterpret_cast<const uint4*>(a.next + static_cast<uint64_t>(tok) * rank);
        uint4* dst = reinterpret_cast<uint4*>(sm_nx + row_id * rank);
        for (uint32_t c = col_t; c < n_u4; c += 16u) {
            dst[c] = __ldg(src + c);
        }
    } else if constexpr (USE_MMA) {
        uint4* dst = reinterpret_cast<uint4*>(sm_nx + row_id * rank);
        for (uint32_t c = col_t; c < n_u4; c += 16u) {
            dst[c] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    // 3. Fast path for s == 0 OR any slot whose block predecessor st->tok[s] is a known prefix token
    //    (not mask_token, e.g. s == 1 when drafting with prefix [anchor, alt_tok_1]).
    const uint32_t known_pred = loopy_ld_act(&a.st->tok[s]);
    if (s == 0u || known_pred != da.mask_token) {
        const uint16_t* pv = a.prev + static_cast<uint64_t>(known_pred) * rank;
        // Load known predecessor prev * gate once into sm_gate[r].
        for (uint32_t r = tid; r < rank; r += 256u) {
            sm_gate[r] = bf16_to_f32(__ldg(pv + r)) * sm_gate[r];
        }
        __syncthreads();
        float acc = 0.0f;
        if (row_id < top_k) {
            const uint16_t* nx_row = sm_nx + row_id * rank;
            for (uint32_t r = col_t; r < rank; r += 16u) {
                acc = fmaf(bf16_to_f32(nx_row[r]), sm_gate[r], acc);
            }
        }
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
        }
        if (row_id < top_k && col_t < top_k) {
            float v = loopy_ld_act(a.unary + s * GLM_MAX_TOPK + row_id) + acc;
            if (a.softcap > 0.0f) {
                v = a.softcap * tanhf(v / a.softcap);
            }
            a.scores[static_cast<uint64_t>(s) * GLM_MAX_TOPK * GLM_MAX_TOPK + row_id + top_k * col_t] = v;
        }
        return;
    }

    // 4. Coalesced uint4 load of prev[cand[s-1][0..top_k-1]] * gate into smem.
    if (row_id < top_k) {
        const uint32_t pred = loopy_ld_act(a.cand + (s - 1u) * GLM_MAX_TOPK + row_id);
        const uint4* src = reinterpret_cast<const uint4*>(a.prev + static_cast<uint64_t>(pred) * rank);
        for (uint32_t c = col_t; c < n_u4; c += 16u) {
            const uint4 w = __ldg(src + c);
            const uint32_t words[4] = {w.x, w.y, w.z, w.w};
            const uint32_t r0 = c * 8u;
            if constexpr (USE_MMA) {
                uint32_t out_w[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float p0 = bf16_to_f32(static_cast<uint16_t>(words[k])) * sm_gate[r0 + 2 * k];
                    const float p1 = bf16_to_f32(static_cast<uint16_t>(words[k] >> 16)) * sm_gate[r0 + 2 * k + 1];
                    out_w[k] = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(p0)))
                             | (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(p1))) << 16);
                }
                reinterpret_cast<uint4*>(sm_pv_bf + row_id * rank)[c] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
            } else {
                float* dst = sm_pv_f32 + row_id * rank + r0;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    dst[2 * k] = bf16_to_f32(static_cast<uint16_t>(words[k])) * sm_gate[r0 + 2 * k];
                    dst[2 * k + 1] = bf16_to_f32(static_cast<uint16_t>(words[k] >> 16)) * sm_gate[r0 + 2 * k + 1];
                }
            }
        }
    } else if constexpr (USE_MMA) {
        uint4* dst = reinterpret_cast<uint4*>(sm_pv_bf + row_id * rank);
        for (uint32_t c = col_t; c < n_u4; c += 16u) {
            dst[c] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    if constexpr (USE_MMA) {
        // Warp 0 computes cols j=0..7, Warp 1 computes cols j=8..15 using mma_bf16 (16x8x16).
        const uint32_t warp = tid >> 5;
        if (warp >= 2u) return;
        const uint32_t oc = warp;
        if (oc * 8u >= top_k) return;
        const uint32_t lane = tid & 31u;
        const uint32_t grp = lane >> 2;
        const uint32_t tig = lane & 3u;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t r = 0u; r < rank; r += 16u) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sm_nx + grp * rank + r + tig * 2u);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sm_nx + (grp + 8u) * rank + r + tig * 2u);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sm_nx + grp * rank + r + 8u + tig * 2u);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sm_nx + (grp + 8u) * rank + r + 8u + tig * 2u);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sm_pv_bf + (oc * 8u + grp) * rank + r + tig * 2u);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sm_pv_bf + (oc * 8u + grp) * rank + r + 8u + tig * 2u);
            mma_bf16(acc, a0, a1, a2, a3, b0, b1);
        }
        #pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) {
            const uint32_t i = grp + (k >> 1) * 8u;
            const uint32_t j = oc * 8u + 2u * tig + (k & 1u);
            if (i < top_k && j < top_k) {
                float v = loopy_ld_act(a.unary + s * GLM_MAX_TOPK + i) + acc[k];
                if (a.softcap > 0.0f) {
                    v = a.softcap * tanhf(v / a.softcap);
                }
                a.scores[static_cast<uint64_t>(s) * GLM_MAX_TOPK * GLM_MAX_TOPK + i + top_k * j] = v;
            }
        }
    } else {
        const uint32_t i = tid % GLM_MAX_TOPK;
        const uint32_t j = tid / GLM_MAX_TOPK;
        if (i >= top_k || j >= top_k) return;
        const uint16_t* nx_row = sm_nx + i * rank;
        const float* pv_row = sm_pv_f32 + j * rank;
        float acc = 0.0f;
        for (uint32_t r = 0u; r < rank; ++r) {
            acc = fmaf(bf16_to_f32(nx_row[r]), pv_row[r], acc);
        }
        float v = loopy_ld_act(a.unary + s * GLM_MAX_TOPK + i) + acc;
        if (a.softcap > 0.0f) {
            v = a.softcap * tanhf(v / a.softcap);
        }
        a.scores[static_cast<uint64_t>(s) * GLM_MAX_TOPK * GLM_MAX_TOPK + i + top_k * j] = v;
    }
}

// ---------------------------------------------------------------------------------------------
// 6. Dedicated fast drafter attention: fused block KV + pre-built tail tiles + branchless STAGE
//    prefix loop + bank-conflict-free warp reduce + fused q_amax + 2-slice
// ---------------------------------------------------------------------------------------------

struct DflAttnArgs {
    const GlmStep* st;
    const float* y;         // y_qkv [y_seg][nb][y_stride]
    const float* q_norm;    // [HD]
    const float* k_norm;    // [HD]
    const float* freq;      // [HD / 2]
    __half* kv_k;           // [cap][n_kv_heads][HD]
    __half* kv_v;           // [cap/16][n_kv_heads][HD][16]
    float* out;             // single_out [nb][q_dim] (when N_SLICE == 1)
    float* part;            // [n_tg][n_kv_heads][N_SLICE][16 * HD + 32] (when N_SLICE > 1)
    uint32_t* q_amax;       // optional [nb] atomicMax target for fused quant_attn (N_SLICE == 1)
    uint64_t y_seg_stride;
    uint32_t y_seg;
    uint32_t y_stride;
    uint32_t k_off;
    uint32_t v_off;
    uint32_t n_tok;         // <= 16
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t window;
    uint32_t tpc;
    float eps;
    float kq_scale;
};

template <int HD, int N_SLICE>
__global__ void __launch_bounds__(256, 1) glm_dfl_attn_kernel(DflAttnArgs a) {
    // Union of attention-phase smem (20 KB for HD=128) and bank-conflict-free warp-reduction smem (33 KB).
    __shared__ union {
        struct {
            uint32_t qf[kAttnQf];
            __half sk_tail[2][16][HD];
            __half sv_tail[2][HD][16];
        } attn;
        float w_red[kAttnWarps][8][HD + 4];
    } sm;
    __shared__ float mrow[kAttnWarps * 16u];
    __shared__ float lrow[kAttnWarps * 16u];

    LOOPY_PDL_ENTRY();
    const uint32_t c = blockIdx.x;
    const uint32_t tg = blockIdx.y;
    const uint32_t sl = blockIdx.z;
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
    const uint32_t p_end = pos0 + a.n_tok - 1u;
    const uint32_t tile_blk = pos0 / 16u;
    const uint32_t tile_last = p_end / 16u;
    const uint32_t n_bt = tile_last - tile_blk + 1u;  // 1 or 2 since n_tok <= 16

    // 1. Zero qf and pre-build the 1-2 tail tiles ONLY on slices whose tile range reaches tile_blk
    //    (and write global kv_k/kv_v once on tg==0, sl==N_SLICE-1). Slices 0..N_SLICE-2 skip all
    //    block-KV norm/RoPE/SMEM build completely when sl_run1 <= tile_blk!
    const uint32_t p_lo = pos0 + t0;
    const uint32_t kmin = a.window != 0u && p_lo + 1u > a.window ? p_lo + 1u - a.window : 0u;
    const uint32_t t_first = kmin / 16u;
    const uint32_t n_tiles = tile_last - t_first + 1u;
    constexpr uint32_t n_runs = N_SLICE * kAttnWarps;
    const uint32_t sl_run0 = t_first + static_cast<uint32_t>(static_cast<uint64_t>(sl * kAttnWarps) * n_tiles / n_runs);
    const uint32_t sl_run1 = t_first + static_cast<uint32_t>(static_cast<uint64_t>((sl + 1u) * kAttnWarps) * n_tiles / n_runs);
    const bool write_global_kv = (tg == 0u && sl + 1u == static_cast<uint32_t>(N_SLICE));
    if constexpr (N_SLICE > 1) {
        if (sl_run0 >= sl_run1 && !write_global_kv) {
            float* part_dst = a.part + ((static_cast<uint64_t>(tg) * a.n_kv_heads + c) * N_SLICE + sl) * attn_part_stride(hd);
            if (threadIdx.x < 16u) {
                part_dst[16u * hd + threadIdx.x] = -INFINITY;
                part_dst[16u * hd + 16u + threadIdx.x] = 0.0f;
            }
            return;
        }
    }
    const bool need_tail = write_global_kv || (sl_run1 > tile_blk);

    for (uint32_t i = threadIdx.x; i < kAttnQf; i += 256u) {
        sm.attn.qf[i] = 0u;
    }
    const __half h_zero = __float2half_rn(0.0f);
    if (need_tail) {
        for (uint32_t bi = warp; bi < n_bt * 16u; bi += kAttnWarps) {
            const uint32_t ti = bi >> 4;
            const uint32_t r16 = bi & 15u;
            const uint32_t pos = tile_blk * 16u + bi;
            const uint32_t vslot = frag16(r16);
            if (pos < pos0) {
                // Prior context row already in kv_k/kv_v (only happens in ti == 0).
                const uint64_t krow = (static_cast<uint64_t>(pos) * a.n_kv_heads + c) * hd;
                const uint64_t vtile = (static_cast<uint64_t>(tile_blk) * a.n_kv_heads + c) * hd * 16u;
                #pragma unroll
                for (uint32_t j = 0; j < epl; ++j) {
                    const uint32_t e = lane * epl + j;
                    sm.attn.sk_tail[0][r16][e] = loopy_ld_act(a.kv_k + krow + e);
                    sm.attn.sv_tail[0][e][vslot] = loopy_ld_act(a.kv_v + vtile + e * 16u + vslot);
                }
            } else if (pos <= p_end) {
                const uint32_t bt = pos - pos0;
                const uint64_t at = static_cast<uint64_t>(bt) * a.y_stride + c * hd + lane * epl;
                float k[4], v[4];
                head_load(a.y, a.y_seg_stride, a.y_seg, at + a.k_off, epl, k);
                head_norm_rope(k, epl, lane, hd, a.k_norm, a.eps, a.freq, pos, 1u);
                head_load(a.y, a.y_seg_stride, a.y_seg, at + a.v_off, epl, v);
                const uint64_t krow = (static_cast<uint64_t>(pos) * a.n_kv_heads + c) * hd;
                const uint64_t vtile = (static_cast<uint64_t>(tile_blk + ti) * a.n_kv_heads + c) * hd * 16u;
                #pragma unroll
                for (uint32_t j = 0; j < epl; ++j) {
                    const uint32_t e = lane * epl + j;
                    const __half kh = __float2half_rn(k[j]);
                    const __half vh = __float2half_rn(v[j]);
                    const uint32_t kf = (e & ~15u) + frag16(e & 15u);
                    sm.attn.sk_tail[ti][r16][kf] = kh;
                    sm.attn.sv_tail[ti][e][vslot] = vh;
                    if (write_global_kv) {
                        a.kv_k[krow + kf] = kh;
                        a.kv_v[vtile + e * 16u + vslot] = vh;
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t j = 0; j < epl; ++j) {
                    const uint32_t e = lane * epl + j;
                    sm.attn.sk_tail[ti][r16][e] = h_zero;
                    sm.attn.sv_tail[ti][e][vslot] = h_zero;
                }
            }
        }
    }
    __syncthreads();

    // 2. Load Q fragments (single-pass FP16).
    for (uint32_t r = warp; r < rows; r += kAttnWarps) {
        const uint32_t t = t0 + r / group;
        if (t >= a.n_tok) continue;
        float qv[4];
        head_load(a.y, a.y_seg_stride, a.y_seg,
                  static_cast<uint64_t>(t) * a.y_stride + (c * group + r % group) * hd + lane * epl, epl, qv);
        head_norm_rope(qv, epl, lane, hd, a.q_norm, a.eps, a.freq, pos0 + t, 1u);
        #pragma unroll
        for (uint32_t jj = 0; jj < epl; jj += 2u) {
            const uint32_t e = lane * epl + jj;
            const uint32_t er = e & 15u;
            const uint32_t slot = (((e >> 4) * 8u + (r & 7u)) * 4u + ((er & 7u) >> 1)) * 4u + (r >> 3) + 2u * (er >> 3);
            sm.attn.qf[slot] = pack_h2(qv[jj], qv[jj + 1u]);
        }
    }
    __syncthreads();

    // 3. Key ranges and tile slice bounds.
    const auto range = [&](uint32_t r, uint32_t& first, uint32_t& last) {
        const uint32_t t = t0 + r / group;
        if (r >= rows || t >= a.n_tok) {
            first = 1u; last = 0u; return;
        }
        const uint32_t p = pos0 + t;
        first = a.window != 0u && p + 1u > a.window ? p + 1u - a.window : 0u;
        last = p_end;
    };
    uint32_t fa, la, fb, lb;
    range(grp, fa, la);
    range(grp + 8u, fb, lb);

    const uint32_t ri = sl * kAttnWarps + warp;
    const uint32_t run0 = t_first + static_cast<uint32_t>(static_cast<uint64_t>(ri) * n_tiles / n_runs);
    const uint32_t run1 = t_first + static_cast<uint32_t>(static_cast<uint64_t>(ri + 1u) * n_tiles / n_runs);

    typedef unsigned long long u64;
    const uint64_t k_oct = static_cast<uint64_t>(8u) * a.n_kv_heads * hd;

    float o[HD / 8][4];
    #pragma unroll
    for (uint32_t i = 0; i < n_oct; ++i) {
        o[i][0] = 0.0f; o[i][1] = 0.0f; o[i][2] = 0.0f; o[i][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;

    const auto accum_tile = [&](uint32_t tile, const u64 k_cur[HD / 16][2], const u64 v_cur[HD / 8]) {
        float sc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        #pragma unroll
        for (uint32_t st = 0; st < n_step; ++st) {
            const uint4 ah = *reinterpret_cast<const uint4*>(sm.attn.qf + (st * 32u + lane) * 4u);
            const u64 b0 = k_cur[st][0];
            const u64 b1 = k_cur[st][1];
            mma_f16(sc[0], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b0), static_cast<uint32_t>(b0 >> 32));
            mma_f16(sc[1], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b1), static_cast<uint32_t>(b1 >> 32));
        }
        float t0m = -INFINITY, t1m = -INFINITY;
        #pragma unroll
        for (uint32_t oc = 0; oc < 2u; ++oc) {
            #pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                const uint32_t key = tile * 16u + oc * 8u + 2u * tig + (i & 1u);
                const bool in = i < 2u ? (key >= fa && key <= la) : (key >= fb && key <= lb);
                const float v = in ? sc[oc][i] * a.kq_scale : -INFINITY;
                sc[oc][i] = v;
                if (i < 2u) t0m = fmaxf(t0m, v);
                else t1m = fmaxf(t1m, v);
            }
        }
        t0m = fmaxf(t0m, __shfl_xor_sync(0xFFFFFFFFu, t0m, 1));
        t0m = fmaxf(t0m, __shfl_xor_sync(0xFFFFFFFFu, t0m, 2));
        t1m = fmaxf(t1m, __shfl_xor_sync(0xFFFFFFFFu, t1m, 1));
        t1m = fmaxf(t1m, __shfl_xor_sync(0xFFFFFFFFu, t1m, 2));
        const float n0 = fmaxf(m0, t0m);
        const float n1 = fmaxf(m1, t1m);
        if (n0 != m0 || n1 != m1) {
            const float f0 = (m0 == -INFINITY || n0 == m0) ? (n0 != m0 ? 0.0f : 1.0f) : __expf(m0 - n0);
            const float f1 = (m1 == -INFINITY || n1 == m1) ? (n1 != m1 ? 0.0f : 1.0f) : __expf(m1 - n1);
            #pragma unroll
            for (uint32_t oc = 0; oc < n_oct; ++oc) {
                o[oc][0] *= f0; o[oc][1] *= f0; o[oc][2] *= f1; o[oc][3] *= f1;
            }
            l0 *= f0;
            l1 *= f1;
            m0 = n0;
            m1 = n1;
        }
        uint32_t ph[4];
        #pragma unroll
        for (uint32_t oc = 0; oc < 2u; ++oc) {
            float pr[4];
            #pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                const float mx = i < 2u ? m0 : m1;
                pr[i] = sc[oc][i] == -INFINITY ? 0.0f : __expf(sc[oc][i] - mx);
            }
            l0 += pr[0] + pr[1];
            l1 += pr[2] + pr[3];
            ph[oc * 2u] = pack_h2(pr[0], pr[1]);
            ph[oc * 2u + 1u] = pack_h2(pr[2], pr[3]);
        }
        #pragma unroll
        for (uint32_t oc = 0; oc < n_oct; ++oc) {
            const u64 b = v_cur[oc];
            mma_f16(o[oc], ph[0], ph[1], ph[2], ph[3], static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32));
        }
    };

    // 3A. Fast branchless global-KV prefix loop (tile < tile_blk) with half-V in-place K staging
    //     (-48 peak regs vs kc/kn/vv -> STACK == 0 while hiding full-tile K and V DRAM latency!).
    const uint32_t pre_end = run1 < tile_blk ? run1 : tile_blk;
    if (run0 < pre_end) {
        const auto k_glob = [&](uint32_t tile, uint32_t st, uint32_t h) -> u64 {
            const __half* k0 = a.kv_k + (static_cast<uint64_t>(tile * 16u + grp) * a.n_kv_heads + c) * hd + tig * 4u;
            return loopy_ld_act(reinterpret_cast<const u64*>(k0 + h * k_oct + st * 16u));
        };
        const auto v_glob = [&](uint32_t tile, uint32_t oc) -> u64 {
            const __half* vt = a.kv_v + (static_cast<uint64_t>(tile) * a.n_kv_heads + c) * hd * 16u + grp * 16u + tig * 4u;
            return loopy_ld_act(reinterpret_cast<const u64*>(vt + oc * 128u));
        };
        constexpr uint32_t kHalfOct = n_oct / 2u;
        constexpr uint32_t kHalfStep = n_step / 2u;
        u64 kc[HD / 16][2];
        #pragma unroll
        for (uint32_t st = 0; st < n_step; ++st) {
            kc[st][0] = k_glob(run0, st, 0u);
            kc[st][1] = k_glob(run0, st, 1u);
        }
        for (uint32_t tile = run0; tile < pre_end; ++tile) {
            // Issue first half of V loads BEFORE QK (overlapped with QK MMAs + softmax).
            u64 vv_lo[HD / 16];
            #pragma unroll
            for (uint32_t oc = 0; oc < kHalfOct; ++oc) {
                vv_lo[oc] = v_glob(tile, oc);
            }
            float sc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            #pragma unroll
            for (uint32_t st = 0; st < kHalfStep; ++st) {
                const uint4 ah = *reinterpret_cast<const uint4*>(sm.attn.qf + (st * 32u + lane) * 4u);
                const u64 b0 = kc[st][0];
                const u64 b1 = kc[st][1];
                mma_f16(sc[0], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b0), static_cast<uint32_t>(b0 >> 32));
                mma_f16(sc[1], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b1), static_cast<uint32_t>(b1 >> 32));
            }
            asm volatile("" ::: "memory");
            #pragma unroll
            for (uint32_t st = kHalfStep; st < n_step; ++st) {
                const uint4 ah = *reinterpret_cast<const uint4*>(sm.attn.qf + (st * 32u + lane) * 4u);
                const u64 b0 = kc[st][0];
                const u64 b1 = kc[st][1];
                mma_f16(sc[0], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b0), static_cast<uint32_t>(b0 >> 32));
                mma_f16(sc[1], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b1), static_cast<uint32_t>(b1 >> 32));
            }
            // kc is now dead -> issue second half of V loads BEFORE softmax/PV!
            u64 vv_hi[HD / 16];
            #pragma unroll
            for (uint32_t oc = 0; oc < kHalfOct; ++oc) {
                vv_hi[oc] = v_glob(tile, kHalfOct + oc);
            }
            float t0m = -INFINITY, t1m = -INFINITY;
            #pragma unroll
            for (uint32_t oc = 0; oc < 2u; ++oc) {
                #pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) {
                    const uint32_t key = tile * 16u + oc * 8u + 2u * tig + (i & 1u);
                    const bool in = i < 2u ? (key >= fa && key <= la) : (key >= fb && key <= lb);
                    const float v = in ? sc[oc][i] * a.kq_scale : -INFINITY;
                    sc[oc][i] = v;
                    if (i < 2u) t0m = fmaxf(t0m, v);
                    else t1m = fmaxf(t1m, v);
                }
            }
            t0m = fmaxf(t0m, __shfl_xor_sync(0xFFFFFFFFu, t0m, 1));
            t0m = fmaxf(t0m, __shfl_xor_sync(0xFFFFFFFFu, t0m, 2));
            t1m = fmaxf(t1m, __shfl_xor_sync(0xFFFFFFFFu, t1m, 1));
            t1m = fmaxf(t1m, __shfl_xor_sync(0xFFFFFFFFu, t1m, 2));
            const float n0 = fmaxf(m0, t0m);
            const float n1 = fmaxf(m1, t1m);
            if (n0 != m0 || n1 != m1) {
                const float f0 = (m0 == -INFINITY || n0 == m0) ? (n0 != m0 ? 0.0f : 1.0f) : __expf(m0 - n0);
                const float f1 = (m1 == -INFINITY || n1 == m1) ? (n1 != m1 ? 0.0f : 1.0f) : __expf(m1 - n1);
                #pragma unroll
                for (uint32_t oc = 0; oc < n_oct; ++oc) {
                    o[oc][0] *= f0; o[oc][1] *= f0; o[oc][2] *= f1; o[oc][3] *= f1;
                }
                l0 *= f0;
                l1 *= f1;
                m0 = n0;
                m1 = n1;
            }
            uint32_t ph[4];
            #pragma unroll
            for (uint32_t oc = 0; oc < 2u; ++oc) {
                float pr[4];
                #pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) {
                    const float mx = i < 2u ? m0 : m1;
                    pr[i] = sc[oc][i] == -INFINITY ? 0.0f : __expf(sc[oc][i] - mx);
                }
                l0 += pr[0] + pr[1];
                l1 += pr[2] + pr[3];
                ph[oc * 2u] = pack_h2(pr[0], pr[1]);
                ph[oc * 2u + 1u] = pack_h2(pr[2], pr[3]);
            }
            #pragma unroll
            for (uint32_t oc = 0; oc < kHalfOct; ++oc) {
                const u64 b = vv_lo[oc];
                mma_f16(o[oc], ph[0], ph[1], ph[2], ph[3], static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32));
            }
            // Overwrite kc in-place with tile+1 K loads BEFORE second half of PV!
            if (tile + 1u < pre_end) {
                #pragma unroll
                for (uint32_t st = 0; st < n_step; ++st) {
                    kc[st][0] = k_glob(tile + 1u, st, 0u);
                    kc[st][1] = k_glob(tile + 1u, st, 1u);
                }
            }
            asm volatile("" ::: "memory");
            #pragma unroll
            for (uint32_t oc = 0; oc < kHalfOct; ++oc) {
                const u64 b = vv_hi[oc];
                mma_f16(o[kHalfOct + oc], ph[0], ph[1], ph[2], ph[3], static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32));
            }
        }
    }

    // 3B. Branchless SMEM tail-tile loop (tile >= tile_blk, 1-2 tiles on last warp only).
    const uint32_t tail_start = run0 > tile_blk ? run0 : tile_blk;
    for (uint32_t tile = tail_start; tile < run1; ++tile) {
        const uint32_t ti = tile - tile_blk;
        u64 kt[HD / 16][2];
        u64 vt[HD / 8];
        #pragma unroll
        for (uint32_t st = 0; st < n_step; ++st) {
            kt[st][0] = *reinterpret_cast<const u64*>(&sm.attn.sk_tail[ti][grp][tig * 4u + st * 16u]);
            kt[st][1] = *reinterpret_cast<const u64*>(&sm.attn.sk_tail[ti][grp + 8u][tig * 4u + st * 16u]);
        }
        #pragma unroll
        for (uint32_t oc = 0; oc < n_oct; ++oc) {
            vt[oc] = *reinterpret_cast<const u64*>(&sm.attn.sv_tail[ti][grp + oc * 8u][tig * 4u]);
        }
        accum_tile(tile, kt, vt);
    }

    // 4. Bank-conflict-free parallel warp-order reduction (2 half-row passes).
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 1);
    l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, 2);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 1);
    l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, 2);
    if (tig == 0u) {
        mrow[warp * 16u + grp] = m0;
        mrow[warp * 16u + grp + 8u] = m1;
        lrow[warp * 16u + grp] = l0;
        lrow[warp * 16u + grp + 8u] = l1;
    }
    __syncthreads();

    float g0 = -INFINITY, g1 = -INFINITY;
    #pragma unroll
    for (uint32_t w = 0; w < kAttnWarps; ++w) {
        g0 = fmaxf(g0, mrow[w * 16u + grp]);
        g1 = fmaxf(g1, mrow[w * 16u + grp + 8u]);
    }
    const float f0 = (m0 == -INFINITY || g0 == -INFINITY) ? 0.0f : (m0 == g0 ? 1.0f : __expf(m0 - g0));
    const float f1 = (m1 == -INFINITY || g1 == -INFINITY) ? 0.0f : (m1 == g1 ? 1.0f : __expf(m1 - g1));

    __shared__ uint32_t sm_tmx[GLM_MAX_BLOCK];
    if constexpr (N_SLICE == 1) {
        if (a.q_amax != nullptr && threadIdx.x < a.tpc) {
            sm_tmx[threadIdx.x] = 0u;
        }
    }
    float* part_dst = N_SLICE > 1
        ? a.part + ((static_cast<uint64_t>(tg) * a.n_kv_heads + c) * N_SLICE + sl) * attn_part_stride(hd)
        : nullptr;

    float cta_mx = 0.0f;
    #pragma unroll
    for (uint32_t half = 0u; half < 2u; ++half) {
        const float ff = half == 0u ? f0 : f1;
        #pragma unroll
        for (uint32_t oc = 0; oc < n_oct; ++oc) {
            const uint32_t d_base = oc * 8u + 2u * tig;
            sm.w_red[warp][grp][d_base] = o[oc][half * 2u] * ff;
            sm.w_red[warp][grp][d_base + 1u] = o[oc][half * 2u + 1u] * ff;
        }
        __syncthreads();
        for (uint32_t idx = threadIdx.x; idx < 8u * (hd / 4u); idx += 256u) {
            const uint32_t lr = idx / (hd / 4u);
            const uint32_t d0 = (idx - lr * (hd / 4u)) * 4u;
            const uint32_t row = half * 8u + lr;
            float acc4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint32_t w = 0; w < kAttnWarps; ++w) {
                const float4 v = *reinterpret_cast<const float4*>(&sm.w_red[w][lr][d0]);
                acc4[0] += v.x; acc4[1] += v.y; acc4[2] += v.z; acc4[3] += v.w;
            }
            if constexpr (N_SLICE == 1) {
                const uint32_t lt = row / group;
                const uint32_t t = t0 + lt;
                if (row < rows && t < a.n_tok) {
                    float gm = -INFINITY, sum = 0.0f;
                    #pragma unroll
                    for (uint32_t w = 0; w < kAttnWarps; ++w) gm = fmaxf(gm, mrow[w * 16u + row]);
                    #pragma unroll
                    for (uint32_t w = 0; w < kAttnWarps; ++w) {
                        const float mw = mrow[w * 16u + row];
                        sum += (mw == -INFINITY || gm == -INFINITY) ? 0.0f
                             : lrow[w * 16u + row] * (mw == gm ? 1.0f : __expf(mw - gm));
                    }
                    const float inv_s = sum > 0.0f ? (1.0f / sum) : 0.0f;
                    const float4 y4 = make_float4(acc4[0] * inv_s, acc4[1] * inv_s, acc4[2] * inv_s, acc4[3] * inv_s);
                    const uint32_t off = (c * group + row % group) * hd + d0;
                    *reinterpret_cast<float4*>(a.out + static_cast<uint64_t>(t) * a.n_heads * hd + off) = y4;
                    if (a.q_amax != nullptr) {
                        const float mx = fmaxf(fmaxf(fabsf(y4.x), fabsf(y4.y)), fmaxf(fabsf(y4.z), fabsf(y4.w)));
                        if (a.tpc == 1u) {
                            cta_mx = fmaxf(cta_mx, mx);
                        } else if constexpr (HD == 128) {
                            const float rmx = warp_max(mx);
                            if (lane == 0u) atomicMax(sm_tmx + lt, __float_as_uint(rmx));
                        } else {
                            const uint32_t hmask = (lane < 16u) ? 0x0000FFFFu : 0xFFFF0000u;
                            float rmx = mx;
                            #pragma unroll
                            for (int o = 8; o > 0; o >>= 1) {
                                rmx = fmaxf(rmx, __shfl_xor_sync(hmask, rmx, o));
                            }
                            if ((lane & 15u) == 0u) atomicMax(sm_tmx + lt, __float_as_uint(rmx));
                        }
                    }
                }
            } else {
                *reinterpret_cast<float4*>(part_dst + row * hd + d0) =
                    make_float4(acc4[0], acc4[1], acc4[2], acc4[3]);
            }
        }
        if (half == 0u) __syncthreads();
    }

    if constexpr (N_SLICE == 1) {
        if (a.q_amax != nullptr) {
            if (a.tpc == 1u && t0 < a.n_tok) {
                cta_mx = warp_max(cta_mx);
                if (lane == 0u) {
                    atomicMax(a.q_amax + t0, __float_as_uint(cta_mx));
                }
            } else if (a.tpc > 1u) {
                __syncthreads();
                if (threadIdx.x < a.tpc && t0 + threadIdx.x < a.n_tok) {
                    atomicMax(a.q_amax + t0 + threadIdx.x, sm_tmx[threadIdx.x]);
                }
            }
        }
    } else {
        if (threadIdx.x < 16u) {
            const uint32_t row = threadIdx.x;
            float gm = -INFINITY, lsum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0; w < kAttnWarps; ++w) gm = fmaxf(gm, mrow[w * 16u + row]);
            #pragma unroll
            for (uint32_t w = 0; w < kAttnWarps; ++w) {
                const float mw = mrow[w * 16u + row];
                lsum += (mw == -INFINITY || gm == -INFINITY) ? 0.0f
                      : lrow[w * 16u + row] * (mw == gm ? 1.0f : __expf(mw - gm));
            }
            part_dst[16u * hd + row] = gm;
            part_dst[16u * hd + 16u + row] = lsum;
        }
    }
}

struct DflAttnMergeArgs {
    const float* part;
    float* out;
    uint32_t* q_amax;       // optional [nb] atomicMax target for fused quant_attn
    uint32_t n_tok;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t tpc;
    uint32_t n_slice;
};

// Merges N_SLICE drafter attention slices into out [n_tok][q_dim]. Grid: dim3(n_kv_heads, n_tg), Block: dim3(256).
// Specialized NS=2 (overlapped dual-slice MLP) and NS=4 unrolled fast paths + general NS=0 fallback.
template <uint32_t NS = 0>
__global__ void __launch_bounds__(256) glm_dfl_attn_merge_kernel(DflAttnMergeArgs a) {
    __shared__ uint32_t sm_tmx[GLM_MAX_BLOCK];
    LOOPY_PDL_ENTRY();
    const uint32_t c = blockIdx.x;
    const uint32_t tg = blockIdx.y;
    const uint32_t hd = a.head_dim;
    const uint32_t group = a.n_heads / a.n_kv_heads;
    const uint32_t rows = group * a.tpc;
    const uint32_t t0 = tg * a.tpc;
    const uint32_t stride = attn_part_stride(hd);
    const uint32_t n_slice = (NS > 0u) ? NS : a.n_slice;
    const float* base = a.part + (static_cast<uint64_t>(tg) * a.n_kv_heads + c) * n_slice * stride;
    if (a.q_amax != nullptr && a.tpc > 1u && threadIdx.x < a.tpc) {
        sm_tmx[threadIdx.x] = 0u;
    }
    if (a.q_amax != nullptr && a.tpc > 1u) {
        __syncthreads();
    }

    const uint32_t n_oct = hd / 8u;
    float cta_mx = 0.0f;
    for (uint32_t idx = threadIdx.x; idx < rows * n_oct; idx += 256u) {
        const uint32_t row = idx / n_oct;
        const uint32_t d0 = (idx - row * n_oct) * 8u;
        const uint32_t lt = row / group;
        const uint32_t t = t0 + lt;
        if (t >= a.n_tok) continue;
        float acc[8];
        if constexpr (NS == 2u) {
            const float* sp0 = base;
            const float* sp1 = base + stride;
            const float m0 = loopy_ld_act(sp0 + 16u * hd + row);
            const float m1 = loopy_ld_act(sp1 + 16u * hd + row);
            const float l0 = loopy_ld_act(sp0 + 16u * hd + 16u + row);
            const float l1 = loopy_ld_act(sp1 + 16u * hd + 16u + row);
            const float gm = fmaxf(m0, m1);
            const float w0 = (m0 == -INFINITY || gm == -INFINITY) ? 0.0f : (m0 == gm ? 1.0f : __expf(m0 - gm));
            const float w1 = (m1 == -INFINITY || gm == -INFINITY) ? 0.0f : (m1 == gm ? 1.0f : __expf(m1 - gm));
            const float lsum = l0 * w0 + l1 * w1;
            const float inv_l = lsum > 0.0f ? (1.0f / lsum) : 0.0f;
            float p0[8], p1[8];
            if (w0 != 0.0f) {
                ld8_act(sp0 + row * hd + d0, p0);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) p0[j] = 0.0f;
            }
            if (w1 != 0.0f) {
                ld8_act(sp1 + row * hd + d0, p1);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) p1[j] = 0.0f;
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = (p0[j] * w0 + p1[j] * w1) * inv_l;
        } else {
            float gm = -INFINITY;
            #pragma unroll
            for (uint32_t sl = 0; sl < (NS > 0u ? NS : 1u); ++sl) {
                if constexpr (NS > 0u) gm = fmaxf(gm, loopy_ld_act(base + sl * stride + 16u * hd + row));
            }
            if constexpr (NS == 0u) {
                for (uint32_t sl = 0; sl < n_slice; ++sl) {
                    gm = fmaxf(gm, loopy_ld_act(base + sl * stride + 16u * hd + row));
                }
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = 0.0f;
            float lsum = 0.0f;
            const auto add_slice = [&](uint32_t sl) {
                const float* sp = base + sl * stride;
                const float ms = loopy_ld_act(sp + 16u * hd + row);
                const float ls = loopy_ld_act(sp + 16u * hd + 16u + row);
                const float w = (ms == -INFINITY || gm == -INFINITY) ? 0.0f : (ms == gm ? 1.0f : __expf(ms - gm));
                if (w != 0.0f) {
                    lsum += ls * w;
                    float p[8];
                    ld8_act(sp + row * hd + d0, p);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) acc[j] = fmaf(p[j], w, acc[j]);
                }
            };
            if constexpr (NS > 0u) {
                #pragma unroll
                for (uint32_t sl = 0; sl < NS; ++sl) add_slice(sl);
            } else {
                for (uint32_t sl = 0; sl < n_slice; ++sl) add_slice(sl);
            }
            const float inv_l = lsum > 0.0f ? (1.0f / lsum) : 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] *= inv_l;
        }
        float mx = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(acc[j]));
        const uint32_t off = (c * group + row % group) * hd + d0;
        st8(a.out + static_cast<uint64_t>(t) * a.n_heads * hd + off, acc);
        if (a.q_amax != nullptr) {
            if (a.tpc == 1u) cta_mx = fmaxf(cta_mx, mx);
            else atomicMax(sm_tmx + lt, __float_as_uint(mx));
        }
    }
    if (a.q_amax != nullptr) {
        if (a.tpc == 1u && t0 < a.n_tok) {
            cta_mx = warp_max(cta_mx);
            if ((threadIdx.x & 31u) == 0u) {
                atomicMax(a.q_amax + t0, __float_as_uint(cta_mx));
            }
        } else if (a.tpc > 1u) {
            __syncthreads();
            if (threadIdx.x < a.tpc && t0 + threadIdx.x < a.n_tok) {
                atomicMax(a.q_amax + t0 + threadIdx.x, sm_tmx[threadIdx.x]);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 7. Opt-in Load-Time 3-Bit FFN (gu + down) Quantization (LOOPY_GLIMMER_DFL_3BIT=1)
//    Q3_G64 signed per-group-64 (1,664 B/tile vs 2,176/2,112 B, -250 MB across 5L FFN,
//    4 f16 scales/row = 1 per 64 weights, ~1.56x lower MSE than Q3_G256) with sign-flip
//    MSE-optimal clipping, ZERO gsum loads, and 1-op *63u sign extension (0 spills).
// ---------------------------------------------------------------------------------------------

constexpr uint32_t kDflQ3Tile = 1664u;  // 512 B lo0 + 512 B lo1 + 512 B hi + 128 B 4x half2[8]

struct DflQ3Mat {
    uint8_t* tiles = nullptr;
    uint32_t rows = 0;
    uint32_t n_rt = 0;
    uint32_t n_groups = 0;
    uint32_t split = 1;
};

// Compile-time SFINAE detector for target-dev's interleaved G256 nibble layout (present whenever
// VecArgs::head_best_reset exists; falls back cleanly to spread4 on baseline 385a000).
template <typename T, typename = void>
struct dfl_has_interleaved_g256 : std::false_type {};
template <typename T>
struct dfl_has_interleaved_g256<T, std::void_t<decltype(std::declval<T>().head_best_reset)>> : std::true_type {};

__device__ __forceinline__ uint32_t dfl_spread4(uint32_t n16) {
    uint32_t v = n16 & 0xFFFFu;
    v = (v | (v << 8)) & 0x00FF00FFu;
    v = (v | (v << 4)) & 0x0F0F0F0Fu;
    return v;
}

// One-shot load-time G256 (4-bit) -> Q3_G256 (3-bit MSE-optimal affine) repacker.
// Grid: dim3(n_rt, n_groups), Block: dim3(32).
__global__ void __launch_bounds__(32) glm_dfl_pack_g256_to_q3_kernel(
    const uint8_t* src_tiles, uint8_t* dst_tiles, uint32_t n_groups, bool f16_scales
) {
    const uint32_t rt = blockIdx.x;
    const uint32_t g = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint64_t tile_idx = static_cast<uint64_t>(rt) * n_groups + g;
    const uint64_t kT_src = f16_scales ? 2112ull : static_cast<uint64_t>(kTile);
    const uint8_t* sp = src_tiles + tile_idx * kT_src;
    uint8_t* dp = dst_tiles + tile_idx * kDflQ3Tile;

    float4 gt;
    if (f16_scales) {
        const uint2 gh = __ldg(reinterpret_cast<const uint2*>(sp + 2048u + grp * 8u));
        const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&gh.x));
        const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&gh.y));
        gt = make_float4(fa.x, fa.y, fb.x, fb.y);
    } else {
        gt = __ldg(reinterpret_cast<const float4*>(sp + 2048u + grp * 16u));
    }

    // 1. Unpack all 8 steps of this lane's 4-bit nibbles into standard av_all[8][4] bytes (0..15).
    const uint4* wp = reinterpret_cast<const uint4*>(sp + lane * 64u);
    uint32_t av_all[8][4];
    #pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint4 wv = __ldg(wp + i);
        if constexpr (dfl_has_interleaved_g256<VecArgs>::value) {
            av_all[2u * i][0] = wv.x & 0x0F0F0F0Fu;
            av_all[2u * i][1] = wv.y & 0x0F0F0F0Fu;
            av_all[2u * i][2] = (wv.x >> 4) & 0x0F0F0F0Fu;
            av_all[2u * i][3] = (wv.y >> 4) & 0x0F0F0F0Fu;
            av_all[2u * i + 1u][0] = wv.z & 0x0F0F0F0Fu;
            av_all[2u * i + 1u][1] = wv.w & 0x0F0F0F0Fu;
            av_all[2u * i + 1u][2] = (wv.z >> 4) & 0x0F0F0F0Fu;
            av_all[2u * i + 1u][3] = (wv.w >> 4) & 0x0F0F0F0Fu;
        } else {
            av_all[2u * i][0] = dfl_spread4(wv.x);
            av_all[2u * i][1] = dfl_spread4(wv.x >> 16);
            av_all[2u * i][2] = dfl_spread4(wv.y);
            av_all[2u * i][3] = dfl_spread4(wv.y >> 16);
            av_all[2u * i + 1u][0] = dfl_spread4(wv.z);
            av_all[2u * i + 1u][1] = dfl_spread4(wv.z >> 16);
            av_all[2u * i + 1u][2] = dfl_spread4(wv.w);
            av_all[2u * i + 1u][3] = dfl_spread4(wv.w >> 16);
        }
    }

    // 2. Fit MSE-optimal signed 3-bit Q3_G64 scales for each of the 4 sub-groups of 64 weights
    //    (steps 2*sg, 2*sg+1) per row. Negative scale flips the extra -4 level onto the positive tail!
    const auto fit_sg64 = [&](int half, uint32_t sg, float sc4, float cc4) -> float {
        const uint32_t k0 = half == 0 ? 0u : 1u;
        const uint32_t k1 = half == 0 ? 2u : 3u;
        const uint32_t s_base = sg * 2u;
        float wmin = INFINITY, wmax = -INFINITY;
        #pragma unroll
        for (uint32_t ds = 0; ds < 2u; ++ds) {
            const uint32_t u0 = av_all[s_base + ds][k0];
            const uint32_t u1 = av_all[s_base + ds][k1];
            #pragma unroll
            for (uint32_t b = 0; b < 4u; ++b) {
                const float v0 = fmaf(sc4, static_cast<float>(static_cast<int>((u0 >> (8u * b)) & 15u) - 8), cc4);
                const float v1 = fmaf(sc4, static_cast<float>(static_cast<int>((u1 >> (8u * b)) & 15u) - 8), cc4);
                wmin = fminf(wmin, fminf(v0, v1));
                wmax = fmaxf(wmax, fmaxf(v0, v1));
            }
        }
        wmin = fminf(wmin, __shfl_xor_sync(0xFFFFFFFFu, wmin, 1));
        wmin = fminf(wmin, __shfl_xor_sync(0xFFFFFFFFu, wmin, 2));
        wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, 1));
        wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, 2));

        const float amax = fmaxf(fabsf(wmin), fabsf(wmax));
        if (amax <= 1e-12f) return 0.0f;
        const float sgn = fabsf(wmax) > fabsf(wmin) ? -1.0f : 1.0f;
        const float divs[4] = {4.0f, 3.5f, 3.1f, 2.7f};
        float best_err = INFINITY;
        float best_sc = sgn * (amax / 3.5f);
        for (int di = 0; di < 4; ++di) {
            const float sc_raw = sgn * (amax / divs[di]);
            const float sc = __half2float(__float2half_rn(sc_raw));
            if (fabsf(sc) <= 1e-12f) continue;
            const float inv = 1.0f / sc;
            float err = 0.0f;
            #pragma unroll
            for (uint32_t ds = 0; ds < 2u; ++ds) {
                const uint32_t u0 = av_all[s_base + ds][k0];
                const uint32_t u1 = av_all[s_base + ds][k1];
                #pragma unroll
                for (uint32_t b = 0; b < 4u; ++b) {
                    const float v0 = fmaf(sc4, static_cast<float>(static_cast<int>((u0 >> (8u * b)) & 15u) - 8), cc4);
                    const float v1 = fmaf(sc4, static_cast<float>(static_cast<int>((u1 >> (8u * b)) & 15u) - 8), cc4);
                    const int q0 = max(-4, min(3, __float2int_rn(v0 * inv)));
                    const int q1 = max(-4, min(3, __float2int_rn(v1 * inv)));
                    const float d0 = v0 - sc * static_cast<float>(q0);
                    const float d1 = v1 - sc * static_cast<float>(q1);
                    err = fmaf(d0, d0, fmaf(d1, d1, err));
                }
            }
            err += __shfl_xor_sync(0xFFFFFFFFu, err, 1);
            err += __shfl_xor_sync(0xFFFFFFFFu, err, 2);
            if (err < best_err) {
                best_err = err;
                best_sc = sc;
            }
        }
        return best_sc;
    };

    float sc0_sg[4], sc1_sg[4];
    #pragma unroll
    for (uint32_t sg = 0; sg < 4u; ++sg) {
        sc0_sg[sg] = fit_sg64(0, sg, gt.x, gt.y);
        sc1_sg[sg] = fit_sg64(1, sg, gt.z, gt.w);
    }

    // 3. Quantize to signed two's-complement 3-bit (-4..+3 -> & 7u) and pack into lo0, lo1, hi planes.
    uint32_t lo_w[8];
    uint32_t hi_w[4] = {0u, 0u, 0u, 0u};
    const uint32_t odd_pos[4] = {0u, 1u, 6u, 7u};
    for (uint32_t s = 0; s < 8u; ++s) {
        const uint32_t sg = s >> 1;
        const float inv0 = fabsf(sc0_sg[sg]) > 1e-12f ? (1.0f / sc0_sg[sg]) : 0.0f;
        const float inv1 = fabsf(sc1_sg[sg]) > 1e-12f ? (1.0f / sc1_sg[sg]) : 0.0f;
        uint32_t l32 = 0u;
        uint32_t h_acc = 0u;
        for (uint32_t k = 0; k < 4u; ++k) {
            const bool is_r1 = (k & 1u) != 0u;
            const float sc4 = is_r1 ? gt.z : gt.x;
            const float cc4 = is_r1 ? gt.w : gt.y;
            const float inv_r = is_r1 ? inv1 : inv0;
            const uint32_t u = av_all[s][k];
            const uint32_t hbit_pos = (s & 1u) ? odd_pos[k] : (2u + k);
            #pragma unroll
            for (uint32_t b = 0; b < 4u; ++b) {
                const float v = fmaf(sc4, static_cast<float>(static_cast<int>((u >> (8u * b)) & 15u) - 8), cc4);
                const int qs = max(-4, min(3, __float2int_rn(v * inv_r)));
                const uint32_t q3 = static_cast<uint32_t>(qs) & 7u;
                l32 |= (q3 & 3u) << (8u * b + 2u * k);
                h_acc |= ((q3 >> 2) & 1u) << (8u * b + hbit_pos);
            }
        }
        lo_w[s] = l32;
        hi_w[s >> 1] |= h_acc;
    }

    *reinterpret_cast<uint4*>(dp + lane * 16u) = make_uint4(lo_w[0], lo_w[1], lo_w[2], lo_w[3]);
    *reinterpret_cast<uint4*>(dp + 512u + lane * 16u) = make_uint4(lo_w[4], lo_w[5], lo_w[6], lo_w[7]);
    *reinterpret_cast<uint4*>(dp + 1024u + lane * 16u) = make_uint4(hi_w[0], hi_w[1], hi_w[2], hi_w[3]);
    if (tig == 0u) {
        const uint32_t s0a = pack_h2(sc0_sg[0], sc0_sg[1]);
        const uint32_t s0b = pack_h2(sc0_sg[2], sc0_sg[3]);
        const uint32_t s1a = pack_h2(sc1_sg[0], sc1_sg[1]);
        const uint32_t s1b = pack_h2(sc1_sg[2], sc1_sg[3]);
        *reinterpret_cast<uint4*>(dp + 1536u + grp * 16u) = make_uint4(s0a, s0b, s1a, s1b);
    }
}

// 3-bit Q3_G64 signed W3A8 MMA GEMM for DFlash-2 FFN (gu fused SwiGLU + down) and opt-in attn.
// 1,664 B/tile (4 f16 scales/row = 1 per 64 weights), ZERO gsum loads, 1-op *63u sign extension,
// AHEAD2 double-buffering, 0 register spills (STACK == 0).
template <int NTG, int WARPS = 2, bool GU = false>
__global__ void __launch_bounds__(WARPS * 32) glm_dfl_gemm_q3_kernel(GemmArgs a) {
    constexpr uint32_t kT = kDflQ3Tile;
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

    const auto ld_tile = [&](const uint8_t* p, uint4 out_w[3], uint4& out_sc) {
        out_w[0] = __ldg(reinterpret_cast<const uint4*>(p + lane * 16u));
        out_w[1] = __ldg(reinterpret_cast<const uint4*>(p + 512u + lane * 16u));
        out_w[2] = __ldg(reinterpret_cast<const uint4*>(p + 1024u + lane * 16u));
        out_sc = __ldg(reinterpret_cast<const uint4*>(p + 1536u + grp * 16u));
    };

    // Pre-PDL AHEAD2 weight prefetch.
    uint4 w[3], w1[3];
    uint4 sc_h = make_uint4(0u, 0u, 0u, 0u);
    uint4 sc_h1 = sc_h;
    if (live) {
        ld_tile(tp, w, sc_h);
        if (g0 + 1u < g1) {
            ld_tile(tp + kT, w1, sc_h1);
        }
    }
    LOOPY_PDL_ENTRY();

    float acc[NTG][4];
    #pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
        acc[tg][0] = 0.0f; acc[tg][1] = 0.0f; acc[tg][2] = 0.0f; acc[tg][3] = 0.0f;
    }

    if (live) {
        for (uint32_t g = g0; g < g1; ++g) {
            uint4 w2[3] = {w1[0], w1[1], w1[2]};
            uint4 sc_h2 = sc_h1;
            if (g + 2u < g1) {
                ld_tile(tp + 2u * kT, w2, sc_h2);
            }
            const float2 r0_ab = __half22float2(*reinterpret_cast<const __half2*>(&sc_h.x));
            const float2 r0_cd = __half22float2(*reinterpret_cast<const __half2*>(&sc_h.y));
            const float2 r1_ab = __half22float2(*reinterpret_cast<const __half2*>(&sc_h.z));
            const float2 r1_cd = __half22float2(*reinterpret_cast<const __half2*>(&sc_h.w));
            const float sc0[4] = {r0_ab.x, r0_ab.y, r0_cd.x, r0_cd.y};
            const float sc1[4] = {r1_ab.x, r1_ab.y, r1_cd.x, r1_cd.y};

            const uint32_t lo_arr[8] = {w[0].x, w[0].y, w[0].z, w[0].w, w[1].x, w[1].y, w[1].z, w[1].w};
            const uint32_t hi_arr[4] = {w[2].x, w[2].y, w[2].z, w[2].w};
            #pragma unroll
            for (uint32_t hb = 0; hb < 2u; ++hb) {
                uint4 bq[NTG][2];
                #pragma unroll
                for (int tg = 0; tg < NTG; ++tg) {
                    const uint32_t tok = tok0 + static_cast<uint32_t>(tg) * 8u + grp;
                    const uint64_t at = static_cast<uint64_t>(tok) * a.code_stride + g * 256u + tig * 64u + hb * 32u;
                    if (tok < a.n_tok) {
                        bq[tg][0] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + at));
                        bq[tg][1] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + at + 16u));
                    } else {
                        bq[tg][0] = make_uint4(0u, 0u, 0u, 0u);
                        bq[tg][1] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                // Two 64-weight sub-groups per half-group (each sg = 2 consecutive steps s = 2*sg, 2*sg+1).
                #pragma unroll
                for (uint32_t ds = 0; ds < 2u; ++ds) {
                    const uint32_t sg = hb * 2u + ds;
                    int32_t c[NTG][4];
                    #pragma unroll
                    for (int tg = 0; tg < NTG; ++tg) {
                        c[tg][0] = 0; c[tg][1] = 0; c[tg][2] = 0; c[tg][3] = 0;
                    }
                    const uint32_t h32 = hi_arr[sg];
                    // Even step (2*sg)
                    {
                        const uint32_t l32 = lo_arr[sg * 2u];
                        const uint32_t av[4] = {
                            (l32 & 0x03030303u) | ((h32 & 0x04040404u) * 63u),
                            ((l32 >> 2) & 0x03030303u) | (((h32 >> 1) & 0x04040404u) * 63u),
                            ((l32 >> 4) & 0x03030303u) | (((h32 >> 2) & 0x04040404u) * 63u),
                            ((l32 >> 6) & 0x03030303u) | (((h32 >> 3) & 0x04040404u) * 63u),
                        };
                        #pragma unroll
                        for (int tg = 0; tg < NTG; ++tg) {
                            const uint4 bv = bq[tg][ds];
                            mma_s8(c[tg], av, bv.x, bv.y);
                        }
                    }
                    // Odd step (2*sg + 1)
                    {
                        const uint32_t l32 = lo_arr[sg * 2u + 1u];
                        const uint32_t av[4] = {
                            (l32 & 0x03030303u) | (((h32 << 2) & 0x04040404u) * 63u),
                            ((l32 >> 2) & 0x03030303u) | (((h32 << 1) & 0x04040404u) * 63u),
                            ((l32 >> 4) & 0x03030303u) | (((h32 >> 4) & 0x04040404u) * 63u),
                            ((l32 >> 6) & 0x03030303u) | (((h32 >> 5) & 0x04040404u) * 63u),
                        };
                        #pragma unroll
                        for (int tg = 0; tg < NTG; ++tg) {
                            const uint4 bv = bq[tg][ds];
                            mma_s8(c[tg], av, bv.z, bv.w);
                        }
                    }
                    const float s0v = sc0[sg];
                    const float s1v = sc1[sg];
                    #pragma unroll
                    for (int tg = 0; tg < NTG; ++tg) {
                        acc[tg][0] = fmaf(s0v, static_cast<float>(c[tg][0]), acc[tg][0]);
                        acc[tg][1] = fmaf(s0v, static_cast<float>(c[tg][1]), acc[tg][1]);
                        acc[tg][2] = fmaf(s1v, static_cast<float>(c[tg][2]), acc[tg][2]);
                        acc[tg][3] = fmaf(s1v, static_cast<float>(c[tg][3]), acc[tg][3]);
                    }
                }
            }
            w[0] = w1[0]; w[1] = w1[1]; w[2] = w1[2];
            w1[0] = w2[0]; w1[1] = w2[1]; w1[2] = w2[2];
            sc_h = sc_h1;
            sc_h1 = sc_h2;
            tp += kT;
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
                float ma = 0.0f, mb = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t tok = (i & 1) ? tb : ta;
                    if (tok < a.n_tok) {
                        const uint32_t tc = static_cast<uint32_t>(tg) * 8u + 2u * tig + (i & 1);
                        const uint32_t rr = grp + (i >= 2 ? 8u : 0u);
                        const float gate = gate_sm[warp >> 1][rr][tc];
                        const float v = gate * sigmoidf(gate) * (acc[tg][i] * ((i & 1) ? sc1 : sc0));
                        a.out[static_cast<uint64_t>(tok) * out_cols + rt_base * 16u + rr] = v;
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

    if (!live) return;
    float* out = a.out + static_cast<uint64_t>(seg) * a.out_seg_stride;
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

// High-BW cp.async.cg Pipelined SMEM-Shared Q3_G64 GEMM (LOOPY_GLIMMER_DFL_Q3_PIPE=1):
// - 0-ULP bit-identical to glm_dfl_gemm_q3_kernel (identical per-sg integer MMA + fmaf order).
// - Shares activation codes in SMEM across WARPS=4/6/8/12 row tiles (4-12x less L2 code traffic).
// - Full 1,664-B contiguous cp.async.cg tile staging (weights + f16 scales in 1 batch -> zero __ldg
//   scale stalls in inner loop!) + pre-PDL stage-0 weight fetch.
// - Supports 2-CTA/SM barrier-hiding configs: gu WARPS=6 (336 CTAs = 2.00 CTAs/SM, 41 KB SMEM),
//   down WARPS=4 (312 CTAs = 2 CTAs/SM, 31.5 KB SMEM), plus 1-wave WARPS=12/8/6!
// - 0-barrier direct epilogue on down/qkv/o; bank-conflict-free float4 SMEM + filtered atomicMax on gu.
__host__ __device__ constexpr uint32_t dfl_q3_pipe_slab(uint32_t ntg, uint32_t warps) {
    return ntg * 2048u + warps * kDflQ3Tile;
}

template <int NTG, int WARPS, bool GU, int STAGES = 3>
__global__ void __launch_bounds__(WARPS * 32, WARPS <= 4 ? 3 : (WARPS <= 8 ? 2 : 1)) glm_dfl_gemm_q3_pipe_kernel(GemmArgs a) {
    extern __shared__ __align__(16) uint8_t gsm[];
    constexpr uint32_t kT = kDflQ3Tile;
    constexpr uint32_t kActBytes = static_cast<uint32_t>(NTG) * 2048u;
    constexpr uint32_t kSlab = dfl_q3_pipe_slab(static_cast<uint32_t>(NTG), static_cast<uint32_t>(WARPS));
    constexpr uint32_t kActChunks = static_cast<uint32_t>(NTG) * 128u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t tig = lane & 3u;
    const uint32_t grp = lane >> 2;

    const uint32_t half_rt = a.n_rt >> 1;
    const uint32_t pair_idx = GU ? (blockIdx.x * static_cast<uint32_t>(WARPS / 2) + (warp >> 1)) : 0u;
    const uint32_t rb = GU ? 0u : (blockIdx.x / a.k_split);
    const uint32_t seg = GU ? 0u : (blockIdx.x - rb * a.k_split);
    const uint32_t rt = GU ? (pair_idx + (warp & 1u) * half_rt) : (rb * static_cast<uint32_t>(WARPS) + warp);
    const uint32_t g0 = GU ? 0u : static_cast<uint32_t>(static_cast<uint64_t>(seg) * a.n_groups / a.k_split);
    const uint32_t g1 = GU ? a.n_groups : static_cast<uint32_t>(static_cast<uint64_t>(seg + 1u) * a.n_groups / a.k_split);
    if (g0 >= g1) {
        return;
    }
    const bool live = GU ? (pair_idx < half_rt) : (rt < a.n_rt);
    const uint8_t* const tp0 = a.tiles + (static_cast<uint64_t>(rt) * a.n_groups + g0) * kT;

    const auto wbuf = [&](uint32_t b) -> uint8_t* {
        return gsm + b * kSlab + kActBytes + warp * kT;
    };
    const auto fetch_w = [&](uint32_t g, uint32_t b) {
        if (live) {
            const uint8_t* src = tp0 + static_cast<uint64_t>(g - g0) * kT;
            uint8_t* dst = wbuf(b);
            #pragma unroll
            for (uint32_t j = 0; j < 3u; ++j) {
                const uint32_t off = j * 512u + lane * 16u;
                cp_async16(dst + off, src + off);
            }
            if (lane < 8u) {
                const uint32_t soff = 1536u + lane * 16u;
                cp_async16(dst + soff, src + soff);
            }
        }
    };
    const auto fetch_a = [&](uint32_t g, uint32_t b) {
        uint8_t* abase = gsm + b * kSlab;
        #pragma unroll
        for (uint32_t i = threadIdx.x; i < kActChunks; i += static_cast<uint32_t>(WARPS) * 32u) {
            const uint32_t tl = i >> 4;
            if (tl < a.n_tok) {
                const uint32_t ch = i & 15u;
                const uint32_t dst_off = (tl >> 3) * 2048u + (tl & 7u) * 64u + ((ch & 3u) * 32u + (ch >> 2)) * 16u;
                cp_async16(
                    abase + dst_off,
                    a.codes + static_cast<uint64_t>(tl) * a.code_stride + g * 256u + ch * 16u);
            }
        }
    };

    // Pre-PDL stage-0 full tile (weights + scales) async fetch (immutable weights).
    fetch_w(g0, 0u);
    LOOPY_PDL_ENTRY();

    // Zero out-of-range token slots in all activation stages once.
    for (uint32_t b = 0; b < static_cast<uint32_t>(STAGES); ++b) {
        uint8_t* abase = gsm + b * kSlab;
        #pragma unroll
        for (uint32_t i = threadIdx.x; i < kActChunks; i += static_cast<uint32_t>(WARPS) * 32u) {
            const uint32_t tl = i >> 4;
            if (tl >= a.n_tok) {
                const uint32_t ch = i & 15u;
                const uint32_t dst_off = (tl >> 3) * 2048u + (tl & 7u) * 64u + ((ch & 3u) * 32u + (ch >> 2)) * 16u;
                *reinterpret_cast<uint4*>(abase + dst_off) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }

    if constexpr (STAGES == 3) {
        fetch_a(g0, 0u);
        cp_async_commit();
        if (g0 + 1u < g1) {
            fetch_w(g0 + 1u, 1u);
            fetch_a(g0 + 1u, 1u);
        }
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();
    } else {
        fetch_a(g0, 0u);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
    }

    float acc[NTG][4];
    #pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
        acc[tg][0] = 0.0f; acc[tg][1] = 0.0f; acc[tg][2] = 0.0f; acc[tg][3] = 0.0f;
    }

    uint32_t b = 0u;
    for (uint32_t g = g0; g < g1; ++g) {
        const bool more = (g + 1u) < g1;
        if constexpr (STAGES == 3) {
            const uint32_t b_fetch = b == 0u ? 2u : (b == 1u ? 0u : 1u);
            if (g + 2u < g1) {
                fetch_w(g + 2u, b_fetch);
                fetch_a(g + 2u, b_fetch);
            }
            cp_async_commit();
        } else {
            if (more) {
                fetch_w(g + 1u, b ^ 1u);
                fetch_a(g + 1u, b ^ 1u);
            }
            cp_async_commit();
        }

        if (live) {
            const uint8_t* wp = wbuf(b);
            const uint4 w0 = *reinterpret_cast<const uint4*>(wp + lane * 16u);
            const uint4 w1 = *reinterpret_cast<const uint4*>(wp + 512u + lane * 16u);
            const uint4 w2 = *reinterpret_cast<const uint4*>(wp + 1024u + lane * 16u);
            const uint4 sc_h = *reinterpret_cast<const uint4*>(wp + 1536u + grp * 16u);
            const uint32_t lo_arr[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            const uint32_t hi_arr[4] = {w2.x, w2.y, w2.z, w2.w};
            const float2 r0_ab = __half22float2(*reinterpret_cast<const __half2*>(&sc_h.x));
            const float2 r0_cd = __half22float2(*reinterpret_cast<const __half2*>(&sc_h.y));
            const float2 r1_ab = __half22float2(*reinterpret_cast<const __half2*>(&sc_h.z));
            const float2 r1_cd = __half22float2(*reinterpret_cast<const __half2*>(&sc_h.w));
            const float sc0[4] = {r0_ab.x, r0_ab.y, r0_cd.x, r0_cd.y};
            const float sc1[4] = {r1_ab.x, r1_ab.y, r1_cd.x, r1_cd.y};
            const uint4* cb = reinterpret_cast<const uint4*>(gsm + b * kSlab);

            #pragma unroll
            for (uint32_t sg = 0u; sg < 4u; ++sg) {
                int32_t c[NTG][4];
                #pragma unroll
                for (int tg = 0; tg < NTG; ++tg) {
                    c[tg][0] = 0; c[tg][1] = 0; c[tg][2] = 0; c[tg][3] = 0;
                }
                const uint4 x0 = cb[sg * 32u + lane];
                const uint4 x1 = (NTG > 1) ? cb[(4u + sg) * 32u + lane] : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t h32 = hi_arr[sg];
                {
                    const uint32_t l32 = lo_arr[sg * 2u];
                    const uint32_t av[4] = {
                        (l32 & 0x03030303u) | ((h32 & 0x04040404u) * 63u),
                        ((l32 >> 2) & 0x03030303u) | (((h32 >> 1) & 0x04040404u) * 63u),
                        ((l32 >> 4) & 0x03030303u) | (((h32 >> 2) & 0x04040404u) * 63u),
                        ((l32 >> 6) & 0x03030303u) | (((h32 >> 3) & 0x04040404u) * 63u),
                    };
                    mma_s8(c[0], av, x0.x, x0.y);
                    if constexpr (NTG > 1) mma_s8(c[1], av, x1.x, x1.y);
                }
                {
                    const uint32_t l32 = lo_arr[sg * 2u + 1u];
                    const uint32_t av[4] = {
                        (l32 & 0x03030303u) | (((h32 << 2) & 0x04040404u) * 63u),
                        ((l32 >> 2) & 0x03030303u) | (((h32 << 1) & 0x04040404u) * 63u),
                        ((l32 >> 4) & 0x03030303u) | (((h32 >> 4) & 0x04040404u) * 63u),
                        ((l32 >> 6) & 0x03030303u) | (((h32 >> 5) & 0x04040404u) * 63u),
                    };
                    mma_s8(c[0], av, x0.z, x0.w);
                    if constexpr (NTG > 1) mma_s8(c[1], av, x1.z, x1.w);
                }
                const float s0v = sc0[sg];
                const float s1v = sc1[sg];
                #pragma unroll
                for (int tg = 0; tg < NTG; ++tg) {
                    acc[tg][0] = fmaf(s0v, static_cast<float>(c[tg][0]), acc[tg][0]);
                    acc[tg][1] = fmaf(s0v, static_cast<float>(c[tg][1]), acc[tg][1]);
                    acc[tg][2] = fmaf(s1v, static_cast<float>(c[tg][2]), acc[tg][2]);
                    acc[tg][3] = fmaf(s1v, static_cast<float>(c[tg][3]), acc[tg][3]);
                }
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

    if constexpr (STAGES == 3 || GU) {
        cp_async_wait<0>();
    }

    if constexpr (GU) {
        __syncthreads();
        // Reuse gsm with bank-conflict-free float4 layout: gate warp 2p and up warp 2p+1 share exact lane mapping.
        float* gates = reinterpret_cast<float*>(gsm) + (warp >> 1) * static_cast<uint32_t>(NTG) * 128u + lane * 4u;
        if (live && !(warp & 1u)) {
            #pragma unroll
            for (int tg = 0; tg < NTG; ++tg) {
                const uint32_t ta = static_cast<uint32_t>(tg) * 8u + 2u * tig;
                const uint32_t tb = ta + 1u;
                const float sc0 = ta < a.n_tok ? loopy_ld_act(a.scale + ta) : 0.0f;
                const float sc1 = tb < a.n_tok ? loopy_ld_act(a.scale + tb) : 0.0f;
                *reinterpret_cast<float4*>(gates + tg * 128u) = make_float4(
                    acc[tg][0] * sc0, acc[tg][1] * sc1, acc[tg][2] * sc0, acc[tg][3] * sc1);
            }
        }
        __syncthreads();
        if (live && (warp & 1u)) {
            const uint32_t out_cols = a.out_stride >> 1;
            #pragma unroll
            for (int tg = 0; tg < NTG; ++tg) {
                const uint32_t ta = static_cast<uint32_t>(tg) * 8u + 2u * tig;
                const uint32_t tb = ta + 1u;
                const float sc0 = ta < a.n_tok ? loopy_ld_act(a.scale + ta) : 0.0f;
                const float sc1 = tb < a.n_tok ? loopy_ld_act(a.scale + tb) : 0.0f;
                const float4 gv = *reinterpret_cast<const float4*>(gates + tg * 128u);
                const float g_arr[4] = {gv.x, gv.y, gv.z, gv.w};
                float ma = 0.0f, mb = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t tok = (i & 1) ? tb : ta;
                    if (tok < a.n_tok) {
                        const uint32_t rr = grp + (i >= 2 ? 8u : 0u);
                        const float gate = g_arr[i];
                        const float v = gate * sigmoidf(gate) * (acc[tg][i] * ((i & 1) ? sc1 : sc0));
                        a.out[static_cast<uint64_t>(tok) * out_cols + pair_idx * 16u + rr] = v;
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
                    if (ta < a.n_tok) {
                        const uint32_t uma = __float_as_uint(ma);
                        if (uma > *reinterpret_cast<const volatile uint32_t*>(a.amax + ta)) {
                            atomicMax(a.amax + ta, uma);
                        }
                    }
                    if (tb < a.n_tok) {
                        const uint32_t umb = __float_as_uint(mb);
                        if (umb > *reinterpret_cast<const volatile uint32_t*>(a.amax + tb)) {
                            atomicMax(a.amax + tb, umb);
                        }
                    }
                }
            }
        }
        return;
    }

    // 0-barrier direct epilogue for down / qkv / o.
    if (!live) return;
    float* out = a.out + static_cast<uint64_t>(seg) * a.out_seg_stride;
    #pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
        const uint32_t ta = static_cast<uint32_t>(tg) * 8u + 2u * tig;
        const uint32_t tb = ta + 1u;
        const float sa = ta < a.n_tok ? loopy_ld_act(a.scale + ta) : 0.0f;
        const float sb = tb < a.n_tok ? loopy_ld_act(a.scale + tb) : 0.0f;
        const uint32_t r0 = rt * 16u + grp;
        const uint32_t r1 = r0 + 8u;
        if (ta < a.n_tok) {
            out[static_cast<uint64_t>(ta) * a.out_stride + r0] = acc[tg][0] * sa;
            out[static_cast<uint64_t>(ta) * a.out_stride + r1] = acc[tg][2] * sa;
        }
        if (tb < a.n_tok) {
            out[static_cast<uint64_t>(tb) * a.out_stride + r0] = acc[tg][1] * sb;
            out[static_cast<uint64_t>(tb) * a.out_stride + r1] = acc[tg][3] * sb;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 8. Opt-in Load-Time 2.56-Bit Affine Q2_G32 FFN Quantization (LOOPY_GLIMMER_DFL_2BIT=1)
//    1,312 B/tile (512 B lo0 + 512 B lo1 + 256 B 8x(u8 qsc, s8 qzp)/row + 32 B f16 super-scale).
//    21.2% smaller than Q3_G64 (37.9% smaller than 4-bit G256 -> ~516 MB across 5L FFN).
//    Load-time 3-iter Lloyd-Max MSE-optimal 2-bit affine solver per 32 weights, pure int32 inner
//    group accumulation with zero gsum loads, fused SwiGLU for gu & intra-CTA split-K for down.
// ---------------------------------------------------------------------------------------------

constexpr uint32_t kDflQ2Tile = 1312u;  // 512 B lo0 + 512 B lo1 + 256 B sz + 32 B super_sc

struct DflQ2Mat {
    uint8_t* tiles = nullptr;
    uint32_t rows = 0;
    uint32_t n_rt = 0;
    uint32_t n_groups = 0;
    uint32_t split = 1;
};

// One-shot load-time G256 (4-bit) -> Q2_G32 (2.56-bit MSE-optimal affine per 32 weights) repacker.
// Grid: dim3(n_rt, n_groups), Block: dim3(32).
__global__ void __launch_bounds__(32) glm_dfl_pack_g256_to_q2_kernel(
    const uint8_t* src_tiles, uint8_t* dst_tiles, uint32_t n_groups, bool f16_scales
) {
    const uint32_t rt = blockIdx.x;
    const uint32_t g = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint64_t tile_idx = static_cast<uint64_t>(rt) * n_groups + g;
    const uint64_t kT_src = f16_scales ? 2112ull : static_cast<uint64_t>(kTile);
    const uint8_t* sp = src_tiles + tile_idx * kT_src;
    uint8_t* dp = dst_tiles + tile_idx * kDflQ2Tile;

    float4 gt;
    if (f16_scales) {
        const uint2 gh = __ldg(reinterpret_cast<const uint2*>(sp + 2048u + grp * 8u));
        const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&gh.x));
        const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&gh.y));
        gt = make_float4(fa.x, fa.y, fb.x, fb.y);
    } else {
        gt = __ldg(reinterpret_cast<const float4*>(sp + 2048u + grp * 16u));
    }

    // 1. Unpack all 8 steps of 4-bit nibbles into av_all[8][4] bytes (0..15).
    const uint4* wp = reinterpret_cast<const uint4*>(sp + lane * 64u);
    uint32_t av_all[8][4];
    #pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint4 wv = __ldg(wp + i);
        if constexpr (dfl_has_interleaved_g256<VecArgs>::value) {
            av_all[2u * i][0] = wv.x & 0x0F0F0F0Fu;
            av_all[2u * i][1] = wv.y & 0x0F0F0F0Fu;
            av_all[2u * i][2] = (wv.x >> 4) & 0x0F0F0F0Fu;
            av_all[2u * i][3] = (wv.y >> 4) & 0x0F0F0F0Fu;
            av_all[2u * i + 1u][0] = wv.z & 0x0F0F0F0Fu;
            av_all[2u * i + 1u][1] = wv.w & 0x0F0F0F0Fu;
            av_all[2u * i + 1u][2] = (wv.z >> 4) & 0x0F0F0F0Fu;
            av_all[2u * i + 1u][3] = (wv.w >> 4) & 0x0F0F0F0Fu;
        } else {
            av_all[2u * i][0] = dfl_spread4(wv.x);
            av_all[2u * i][1] = dfl_spread4(wv.x >> 16);
            av_all[2u * i][2] = dfl_spread4(wv.y);
            av_all[2u * i][3] = dfl_spread4(wv.y >> 16);
            av_all[2u * i + 1u][0] = dfl_spread4(wv.z);
            av_all[2u * i + 1u][1] = dfl_spread4(wv.z >> 16);
            av_all[2u * i + 1u][2] = dfl_spread4(wv.w);
            av_all[2u * i + 1u][3] = dfl_spread4(wv.w >> 16);
        }
    }

    // 2. Fit MSE-optimal 2-bit affine (sc, zp) for each 32-weight step s in 0..7 per row
    //    via 3-clip initialization + 3 iterations of closed-form Lloyd-Max least squares.
    const auto fit_step32 = [&](int half, uint32_t s, float sc4, float cc4, float& out_sc, float& out_zp) {
        const uint32_t k0 = half == 0 ? 0u : 1u;
        const uint32_t k1 = half == 0 ? 2u : 3u;
        const uint32_t u0 = av_all[s][k0];
        const uint32_t u1 = av_all[s][k1];
        float vals[8];
        float wmin = INFINITY, wmax = -INFINITY;
        #pragma unroll
        for (uint32_t b = 0; b < 4u; ++b) {
            vals[b] = fmaf(sc4, static_cast<float>(static_cast<int>((u0 >> (8u * b)) & 15u) - 8), cc4);
            vals[b + 4u] = fmaf(sc4, static_cast<float>(static_cast<int>((u1 >> (8u * b)) & 15u) - 8), cc4);
            wmin = fminf(wmin, fminf(vals[b], vals[b + 4u]));
            wmax = fmaxf(wmax, fmaxf(vals[b], vals[b + 4u]));
        }
        wmin = fminf(wmin, __shfl_xor_sync(0xFFFFFFFFu, wmin, 1));
        wmin = fminf(wmin, __shfl_xor_sync(0xFFFFFFFFu, wmin, 2));
        wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, 1));
        wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, 2));

        const float span = wmax - wmin;
        if (span <= 1e-12f) {
            out_sc = 0.0f;
            out_zp = wmin;
            return;
        }
        const float mid = 0.5f * (wmin + wmax);
        const float half_span = 0.5f * span;
        const float shrinks[3] = {1.0f, 0.86f, 0.74f};
        float best_err = INFINITY;
        float best_sc = span / 3.0f;
        float best_zp = wmin;
        for (int si = 0; si < 3; ++si) {
            const float hs = half_span * shrinks[si];
            const float sc = (2.0f * hs) / 3.0f;
            const float zp = mid - hs;
            const float inv = sc > 1e-12f ? (1.0f / sc) : 0.0f;
            float err = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int q = max(0, min(3, __float2int_rn((vals[j] - zp) * inv)));
                const float d = vals[j] - (sc * static_cast<float>(q) + zp);
                err = fmaf(d, d, err);
            }
            err += __shfl_xor_sync(0xFFFFFFFFu, err, 1);
            err += __shfl_xor_sync(0xFFFFFFFFu, err, 2);
            if (err < best_err) {
                best_err = err;
                best_sc = sc;
                best_zp = zp;
            }
        }
        // 3 iterations of closed-form Lloyd-Max 2x2 least squares on (sc, zp).
        float sc = best_sc;
        float zp = best_zp;
        for (int it = 0; it < 3; ++it) {
            const float inv = sc > 1e-12f ? (1.0f / sc) : 0.0f;
            float sq = 0.0f, sqq = 0.0f, sw = 0.0f, sqw = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float qf = static_cast<float>(max(0, min(3, __float2int_rn((vals[j] - zp) * inv))));
                sq += qf;
                sqq += qf * qf;
                sw += vals[j];
                sqw = fmaf(qf, vals[j], sqw);
            }
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1); sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
            sqq += __shfl_xor_sync(0xFFFFFFFFu, sqq, 1); sqq += __shfl_xor_sync(0xFFFFFFFFu, sqq, 2);
            sw += __shfl_xor_sync(0xFFFFFFFFu, sw, 1); sw += __shfl_xor_sync(0xFFFFFFFFu, sw, 2);
            sqw += __shfl_xor_sync(0xFFFFFFFFu, sqw, 1); sqw += __shfl_xor_sync(0xFFFFFFFFu, sqw, 2);
            const float det = 32.0f * sqq - sq * sq;
            if (det > 1e-6f) {
                const float nsc = fmaxf(0.0f, (32.0f * sqw - sq * sw) / det);
                const float nzp = (sw - nsc * sq) * (1.0f / 32.0f);
                sc = nsc;
                zp = nzp;
            } else {
                sc = 0.0f;
                zp = sw * (1.0f / 32.0f);
                break;
            }
        }
        out_sc = sc;
        out_zp = zp;
    };

    float sc0_s[8], zp0_s[8], sc1_s[8], zp1_s[8];
    float sup0_raw = 0.0f, sup1_raw = 0.0f;
    #pragma unroll
    for (uint32_t s = 0; s < 8u; ++s) {
        fit_step32(0, s, gt.x, gt.y, sc0_s[s], zp0_s[s]);
        fit_step32(1, s, gt.z, gt.w, sc1_s[s], zp1_s[s]);
        sup0_raw = fmaxf(sup0_raw, fmaxf(sc0_s[s] / 255.0f, fabsf(zp0_s[s]) / 127.0f));
        sup1_raw = fmaxf(sup1_raw, fmaxf(sc1_s[s] / 255.0f, fabsf(zp1_s[s]) / 127.0f));
    }
    const float sup0 = sup0_raw > 1e-12f ? __half2float(__float2half_rn(sup0_raw * 1.002f)) : 0.0f;
    const float sup1 = sup1_raw > 1e-12f ? __half2float(__float2half_rn(sup1_raw * 1.002f)) : 0.0f;
    const float inv_sup0 = sup0 > 1e-12f ? (1.0f / sup0) : 0.0f;
    const float inv_sup1 = sup1 > 1e-12f ? (1.0f / sup1) : 0.0f;

    uint16_t sz0_h[8], sz1_h[8];
    uint32_t lo_w[8];
    for (uint32_t s = 0; s < 8u; ++s) {
        const int32_t qsc0 = max(0, min(255, __float2int_rn(sc0_s[s] * inv_sup0)));
        const int32_t qzp0 = max(-127, min(127, __float2int_rn(zp0_s[s] * inv_sup0)));
        const int32_t qsc1 = max(0, min(255, __float2int_rn(sc1_s[s] * inv_sup1)));
        const int32_t qzp1 = max(-127, min(127, __float2int_rn(zp1_s[s] * inv_sup1)));
        sz0_h[s] = static_cast<uint16_t>(static_cast<uint8_t>(qsc0) | (static_cast<uint16_t>(static_cast<uint8_t>(static_cast<int8_t>(qzp0))) << 8));
        sz1_h[s] = static_cast<uint16_t>(static_cast<uint8_t>(qsc1) | (static_cast<uint16_t>(static_cast<uint8_t>(static_cast<int8_t>(qzp1))) << 8));

        // Re-quantize 2-bit codes using exact reconstructed (sup * qsc, sup * qzp).
        const float rsc0 = sup0 * static_cast<float>(qsc0);
        const float rzp0 = sup0 * static_cast<float>(qzp0);
        const float rsc1 = sup1 * static_cast<float>(qsc1);
        const float rzp1 = sup1 * static_cast<float>(qzp1);
        const float inv0 = rsc0 > 1e-12f ? (1.0f / rsc0) : 0.0f;
        const float inv1 = rsc1 > 1e-12f ? (1.0f / rsc1) : 0.0f;
        uint32_t l32 = 0u;
        for (uint32_t k = 0; k < 4u; ++k) {
            const bool is_r1 = (k & 1u) != 0u;
            const float sc4 = is_r1 ? gt.z : gt.x;
            const float cc4 = is_r1 ? gt.w : gt.y;
            const float rzp = is_r1 ? rzp1 : rzp0;
            const float inv_r = is_r1 ? inv1 : inv0;
            const uint32_t u = av_all[s][k];
            #pragma unroll
            for (uint32_t b = 0; b < 4u; ++b) {
                const float v = fmaf(sc4, static_cast<float>(static_cast<int>((u >> (8u * b)) & 15u) - 8), cc4);
                const uint32_t q2 = static_cast<uint32_t>(max(0, min(3, __float2int_rn((v - rzp) * inv_r))));
                l32 |= q2 << (8u * b + 2u * k);
            }
        }
        lo_w[s] = l32;
    }

    *reinterpret_cast<uint4*>(dp + lane * 16u) = make_uint4(lo_w[0], lo_w[1], lo_w[2], lo_w[3]);
    *reinterpret_cast<uint4*>(dp + 512u + lane * 16u) = make_uint4(lo_w[4], lo_w[5], lo_w[6], lo_w[7]);
    if (tig == 0u) {
        *reinterpret_cast<uint4*>(dp + 1024u + grp * 32u) = make_uint4(
            static_cast<uint32_t>(sz0_h[0]) | (static_cast<uint32_t>(sz0_h[1]) << 16),
            static_cast<uint32_t>(sz0_h[2]) | (static_cast<uint32_t>(sz0_h[3]) << 16),
            static_cast<uint32_t>(sz0_h[4]) | (static_cast<uint32_t>(sz0_h[5]) << 16),
            static_cast<uint32_t>(sz0_h[6]) | (static_cast<uint32_t>(sz0_h[7]) << 16));
        *reinterpret_cast<uint4*>(dp + 1024u + grp * 32u + 16u) = make_uint4(
            static_cast<uint32_t>(sz1_h[0]) | (static_cast<uint32_t>(sz1_h[1]) << 16),
            static_cast<uint32_t>(sz1_h[2]) | (static_cast<uint32_t>(sz1_h[3]) << 16),
            static_cast<uint32_t>(sz1_h[4]) | (static_cast<uint32_t>(sz1_h[5]) << 16),
            static_cast<uint32_t>(sz1_h[6]) | (static_cast<uint32_t>(sz1_h[7]) << 16));
        *reinterpret_cast<uint32_t*>(dp + 1280u + grp * 4u) = pack_h2(sup0, sup1);
    }
}

// 2.56-bit Q2_G32 affine W2A8 MMA GEMM for DFlash-2 FFN (gu fused SwiGLU + down).
// 1,312 B/tile, pure int32 inner group loop, zero gsum loads, AHEAD2 double-buffering, STACK == 0.
template <int NTG, int WARPS = 2, bool GU = false>
__global__ void __launch_bounds__(WARPS * 32) glm_dfl_gemm_q2_kernel(GemmArgs a) {
    constexpr uint32_t kT = kDflQ2Tile;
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

    const auto ld_tile = [&](const uint8_t* p, uint4 out_w[2], uint4 out_sz[2], uint32_t& out_sup) {
        out_w[0] = __ldg(reinterpret_cast<const uint4*>(p + lane * 16u));
        out_w[1] = __ldg(reinterpret_cast<const uint4*>(p + 512u + lane * 16u));
        out_sz[0] = __ldg(reinterpret_cast<const uint4*>(p + 1024u + grp * 32u));
        out_sz[1] = __ldg(reinterpret_cast<const uint4*>(p + 1024u + grp * 32u + 16u));
        out_sup = __ldg(reinterpret_cast<const uint32_t*>(p + 1280u + grp * 4u));
    };

    uint4 w[2], w1[2], sz[2], sz1[2];
    uint32_t sup = 0u, sup1 = 0u;
    if (live) {
        ld_tile(tp, w, sz, sup);
        if (g0 + 1u < g1) {
            ld_tile(tp + kT, w1, sz1, sup1);
        }
    }
    LOOPY_PDL_ENTRY();

    float acc[NTG][4];
    #pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
        acc[tg][0] = 0.0f; acc[tg][1] = 0.0f; acc[tg][2] = 0.0f; acc[tg][3] = 0.0f;
    }

    if (live) {
        for (uint32_t g = g0; g < g1; ++g) {
            uint4 w2[2] = {w1[0], w1[1]};
            uint4 sz2[2] = {sz1[0], sz1[1]};
            uint32_t sup2 = sup1;
            if (g + 2u < g1) {
                ld_tile(tp + 2u * kT, w2, sz2, sup2);
            }

            const uint32_t lo_arr[8] = {w[0].x, w[0].y, w[0].z, w[0].w, w[1].x, w[1].y, w[1].z, w[1].w};
            const uint32_t sz0_arr[4] = {sz[0].x, sz[0].y, sz[0].z, sz[0].w};
            const uint32_t sz1_arr[4] = {sz[1].x, sz[1].y, sz[1].z, sz[1].w};

            int32_t gacc[NTG][4];
            #pragma unroll
            for (int tg = 0; tg < NTG; ++tg) {
                gacc[tg][0] = 0; gacc[tg][1] = 0; gacc[tg][2] = 0; gacc[tg][3] = 0;
            }

            #pragma unroll
            for (uint32_t hb = 0; hb < 2u; ++hb) {
                uint4 bq[NTG][2];
                #pragma unroll
                for (int tg = 0; tg < NTG; ++tg) {
                    const uint32_t tok = tok0 + static_cast<uint32_t>(tg) * 8u + grp;
                    const uint64_t at = static_cast<uint64_t>(tok) * a.code_stride + g * 256u + tig * 64u + hb * 32u;
                    if (tok < a.n_tok) {
                        bq[tg][0] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + at));
                        bq[tg][1] = loopy_ld_act(reinterpret_cast<const uint4*>(a.codes + at + 16u));
                    } else {
                        bq[tg][0] = make_uint4(0u, 0u, 0u, 0u);
                        bq[tg][1] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                #pragma unroll
                for (uint32_t s4 = 0; s4 < 4u; ++s4) {
                    const uint32_t s = hb * 4u + s4;
                    const uint32_t l32 = lo_arr[s];
                    const uint32_t av[4] = {
                        l32 & 0x03030303u,
                        (l32 >> 2) & 0x03030303u,
                        (l32 >> 4) & 0x03030303u,
                        (l32 >> 6) & 0x03030303u,
                    };
                    const uint32_t p0 = (s & 1u) ? (sz0_arr[s >> 1] >> 16) : sz0_arr[s >> 1];
                    const uint32_t p1 = (s & 1u) ? (sz1_arr[s >> 1] >> 16) : sz1_arr[s >> 1];
                    const int32_t qsc0 = static_cast<int32_t>(p0 & 0xFFu);
                    const int32_t qzp0 = static_cast<int32_t>(static_cast<int8_t>((p0 >> 8) & 0xFFu));
                    const int32_t qsc1 = static_cast<int32_t>(p1 & 0xFFu);
                    const int32_t qzp1 = static_cast<int32_t>(static_cast<int8_t>((p1 >> 8) & 0xFFu));
                    #pragma unroll
                    for (int tg = 0; tg < NTG; ++tg) {
                        const uint4 bv = bq[tg][s4 >> 1];
                        const uint32_t b0 = (s4 & 1u) ? bv.z : bv.x;
                        const uint32_t b1 = (s4 & 1u) ? bv.w : bv.y;
                        int32_t c[4] = {0, 0, 0, 0};
                        mma_s8(c, av, b0, b1);
                        int32_t asum = __dp4a(static_cast<int32_t>(b0), 0x01010101,
                                       __dp4a(static_cast<int32_t>(b1), 0x01010101, 0));
                        asum += __shfl_xor_sync(0xFFFFFFFFu, asum, 1);
                        asum += __shfl_xor_sync(0xFFFFFFFFu, asum, 2);
                        const int32_t sa = __shfl_sync(0xFFFFFFFFu, asum, 8u * tig);
                        const int32_t sb = __shfl_sync(0xFFFFFFFFu, asum, 8u * tig + 4u);
                        gacc[tg][0] += qsc0 * c[0] + qzp0 * sa;
                        gacc[tg][1] += qsc0 * c[1] + qzp0 * sb;
                        gacc[tg][2] += qsc1 * c[2] + qzp1 * sa;
                        gacc[tg][3] += qsc1 * c[3] + qzp1 * sb;
                    }
                }
            }
            const float2 ss = __half22float2(*reinterpret_cast<const __half2*>(&sup));
            #pragma unroll
            for (int tg = 0; tg < NTG; ++tg) {
                acc[tg][0] = fmaf(ss.x, static_cast<float>(gacc[tg][0]), acc[tg][0]);
                acc[tg][1] = fmaf(ss.x, static_cast<float>(gacc[tg][1]), acc[tg][1]);
                acc[tg][2] = fmaf(ss.y, static_cast<float>(gacc[tg][2]), acc[tg][2]);
                acc[tg][3] = fmaf(ss.y, static_cast<float>(gacc[tg][3]), acc[tg][3]);
            }

            w[0] = w1[0]; w[1] = w1[1];
            w1[0] = w2[0]; w1[1] = w2[1];
            sz[0] = sz1[0]; sz[1] = sz1[1];
            sz1[0] = sz2[0]; sz1[1] = sz2[1];
            sup = sup1;
            sup1 = sup2;
            tp += kT;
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
                float ma = 0.0f, mb = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t tok = (i & 1) ? tb : ta;
                    if (tok < a.n_tok) {
                        const uint32_t tc = static_cast<uint32_t>(tg) * 8u + 2u * tig + (i & 1);
                        const uint32_t rr = grp + (i >= 2 ? 8u : 0u);
                        const float gate = gate_sm[warp >> 1][rr][tc];
                        const float v = gate * sigmoidf(gate) * (acc[tg][i] * ((i & 1) ? sc1 : sc0));
                        a.out[static_cast<uint64_t>(tok) * out_cols + rt_base * 16u + rr] = v;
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

    if (!live) return;
    float* out = a.out + static_cast<uint64_t>(seg) * a.out_seg_stride;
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
