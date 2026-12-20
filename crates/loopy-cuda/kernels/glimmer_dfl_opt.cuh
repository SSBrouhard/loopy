#pragma once
// Optimized DFlash-2 drafter kernels (Tier 1 exact/INT8 + Tier 2 head column pruning).
// Included inside the anonymous namespace of glimmer.cu right before struct DflLayer.

// Warp-order block sum using warp shuffle for the final warp (100% bit-exact with block_sum).
__device__ __forceinline__ float dfl_block_sum(float v, float* red, uint32_t nw) {
    v = warp_sum(v);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    if (lane == 0u) {
        red[warp] = v;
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

// ---------------------------------------------------------------------------------------------
// 1A. Fused drafter embedding + layer-0 attn_norm (+ optional INT8 quantization for conv_proj)
// ---------------------------------------------------------------------------------------------

struct DflEmbedNormArgs {
    const GlmStep* st;
    const uint8_t* embd;
    const float* gamma;     // layers[0].attn_norm [d]
    float* x_out;           // [nb][d] raw embedding
    float* h_out;           // [nb][d] normalized embedding
    int8_t* codes;          // optional [nb][code_stride] INT8 codes of h_out (when conv_i8)
    float* scale;           // optional [nb]
    int32_t* gsum;          // optional [nb][gsum_stride]
    uint64_t row_bytes;
    uint32_t d;
    uint32_t code_stride;
    uint32_t gsum_stride;
    float eps;
};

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
        ss += v[j] * v[j];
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

    if (a.codes == nullptr) {
        return;
    }
    amax = block_max(amax, red, nw);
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
// 1B. Register-resident vectorized block-conv + residual + RMSNorm + INT8/INT16 quantize
// ---------------------------------------------------------------------------------------------
// Replaces slow 26 KB-smem scalar glm_vec_kernel for all 20 conv vec launches per draft pass.
// 1 warp per 256-col group (k <= 8192, k % 256 == 0, mode == 0, post_gamma == null, wide == null).
__global__ void __launch_bounds__(1024) glm_dfl_vec_conv_reg_kernel(VecArgs a) {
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
    const float kf = static_cast<float>(a.k);
    const uint32_t proj = 2u * a.conv_kernel * a.conv_groups;
    const uint32_t dseg = a.conv_dyn_seg > 0u ? a.conv_dyn_seg : 1u;
    const bool aligned_gs = (a.conv_gs >= 8u) && ((a.conv_gs & 7u) == 0u);
    const uint32_t cg0 = aligned_gs ? (e0 / a.conv_gs) : 0u;

    float r[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t max_tap = (t + 1u < a.conv_kernel) ? (t + 1u) : a.conv_kernel;
    for (uint32_t tap = 0u; tap < max_tap; ++tap) {
        const uint32_t slot = a.conv_side * a.conv_kernel + tap;
        float base[8];
        float x[8];
        ld8_w(a.conv_base + static_cast<uint64_t>(slot) * a.k + e0, base);
        ld8_parts(a.raw, a.raw_seg_stride, a.raw_seg, static_cast<uint64_t>(t - tap) * a.raw_stride + e0, x);
        if (aligned_gs) {
            const float dyn = ld_parts(
                a.conv_dyn, a.conv_dyn_seg_stride, dseg,
                static_cast<uint64_t>(t) * proj + slot * a.conv_groups + cg0);
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                r[j] += (dyn + base[j]) * x[j];
            }
        } else {
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                const float dyn = ld_parts(
                    a.conv_dyn, a.conv_dyn_seg_stride, dseg,
                    static_cast<uint64_t>(t) * proj + slot * a.conv_groups + (e0 + j) / a.conv_gs);
                r[j] += (dyn + base[j]) * x[j];
            }
        }
    }

    float v[8];
    if (a.res != nullptr) {
        ld8_act(a.res + static_cast<uint64_t>(t) * a.k + e0, v);
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            v[j] = v[j] + r[j];
        }
    } else {
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            v[j] = r[j];
        }
    }
    if (a.x_out != nullptr) {
        st8(a.x_out + static_cast<uint64_t>(t) * a.k + e0, v);
    }
    if (a.gamma != nullptr) {
        float ss = 0.0f;
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            ss += v[j] * v[j];
        }
        ss = dfl_block_sum(ss, red, nw);
        const float inv_v = 1.0f / sqrtf(ss / kf + a.eps);
        float gm[8];
        ld8_w(a.gamma + e0, gm);
        #pragma unroll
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

    float amax = 0.0f;
    #pragma unroll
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
    #pragma unroll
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

// ---------------------------------------------------------------------------------------------
// 2. Fast conv_proj / sel_hidden GEMV: load-time INT8 W8A8 MMA + templated BF16 fallback
// ---------------------------------------------------------------------------------------------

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

struct DflHead1bArgs {
    const uint4* head_1b;   // [n_rt][n_groups_used][32]
    const uint32_t* grp_map;// null if unpruned, else [n_groups_used] source group indices
    const int8_t* codes;    // [n_tok][code_stride], offset to slot 1
    int16_t* out;           // [n_tok][vocab]
    uint32_t* hist_clear;   // [n_tok][1024] zeroed in parallel by first n_tok CTAs
    uint32_t* cnt_clear;    // [n_tok][2] zeroed in parallel
    uint32_t n_rt;
    uint32_t vocab;
    uint32_t n_groups;      // groups used (either full ng or keep_grps)
    uint32_t n_tok;         // <= 16
    uint32_t code_stride;
};

template <int WARPS, bool PRUNED>
__global__ void __launch_bounds__(WARPS * 32) glm_dfl_head_1b_kernel(DflHead1bArgs a) {
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    // Zero coarse_topm scratch histograms/counters for free during head_1b.
    if (a.hist_clear != nullptr && blockIdx.x < a.n_tok) {
        for (uint32_t t = blockIdx.x; t < a.n_tok; t += gridDim.x) {
            uint32_t* h = a.hist_clear + static_cast<uint64_t>(t) * 1024u;
            for (uint32_t i = threadIdx.x; i < 1024u; i += WARPS * 32u) {
                h[i] = 0u;
            }
            if (threadIdx.x < 2u) {
                a.cnt_clear[t * 2u + threadIdx.x] = 0u;
            }
        }
    }
    const uint32_t rt = blockIdx.x * static_cast<uint32_t>(WARPS) + warp;
    if (rt >= a.n_rt) return;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint4* wp = a.head_1b + static_cast<uint64_t>(rt) * a.n_groups * 32u + lane;
    uint4 w = __ldg(wp);
    int32_t c[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    for (uint32_t g = 0; g < a.n_groups; ++g) {
        const uint4 wn = (g + 1u < a.n_groups) ? __ldg(wp + (g + 1u) * 32u) : w;
        const uint32_t cg = PRUNED ? __ldg(a.grp_map + g) : g;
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

// Multi-CTA 2-pass coarse top-M (4 CTAs/token = 60 CTAs saturating GDDR7 + warp-coalesced smem atomics).
constexpr uint32_t kCoarseTopmCtas = 4u;

struct DflCoarseTopmArgs {
    const int16_t* scores;  // [n_tok][vocab]
    uint32_t* hist;         // [n_tok][1024] pre-zeroed by head_1b
    uint32_t* cnt;          // [n_tok][2] pre-zeroed by head_1b (0: above, 1: eq)
    uint32_t* cands;        // [n_tok][m]
    uint32_t vocab;
    uint32_t m;
};

__device__ __forceinline__ void dfl_hist_inc(uint32_t* hist, uint32_t b, uint32_t active_mask) {
    const uint32_t same = __match_any_sync(active_mask, b);
    const uint32_t leader = __ffs(same) - 1u;
    if ((threadIdx.x & 31u) == leader) {
        atomicAdd(hist + b, static_cast<uint32_t>(__popc(same)));
    }
}

// Pass 1: dim3(kCoarseTopmCtas, ns), dim3(256).
__global__ void __launch_bounds__(256) glm_dfl_coarse_hist_kernel(DflCoarseTopmArgs a) {
    if (a.vocab <= a.m) return;
    __shared__ uint32_t sh[2][1024];
    const uint32_t tid = threadIdx.x;
    const uint32_t bank = (tid >> 5) & 1u;
    for (uint32_t i = tid; i < 1024u; i += 256u) {
        sh[0][i] = 0u;
        sh[1][i] = 0u;
    }
    __syncthreads();

    const uint32_t t = blockIdx.y;
    const int16_t* row_s = a.scores + static_cast<uint64_t>(t) * a.vocab;
    const uint32_t n8 = a.vocab >> 3;
    const uint32_t chunk0 = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx.x) * n8 / kCoarseTopmCtas);
    const uint32_t chunk1 = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx.x + 1u) * n8 / kCoarseTopmCtas);
    const uint4* v8 = reinterpret_cast<const uint4*>(row_s);
    const uint32_t full_end = chunk0 + ((chunk1 - chunk0) & ~255u);
    uint32_t i = chunk0 + tid;
    for (; i < full_end; i += 256u) {
        const uint4 p = __ldg(v8 + i);
        const uint32_t words[4] = {p.x, p.y, p.z, p.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            dfl_hist_inc(sh[bank], ((words[k] & 0xFFFFu) ^ 0x8000u) >> 6, 0xFFFFFFFFu);
            dfl_hist_inc(sh[bank], ((words[k] >> 16) ^ 0x8000u) >> 6, 0xFFFFFFFFu);
        }
    }
    if (i < chunk1) {
        const uint4 p = __ldg(v8 + i);
        const uint32_t words[4] = {p.x, p.y, p.z, p.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            atomicAdd(&sh[bank][((words[k] & 0xFFFFu) ^ 0x8000u) >> 6], 1u);
            atomicAdd(&sh[bank][((words[k] >> 16) ^ 0x8000u) >> 6], 1u);
        }
    }
    if (blockIdx.x == 0u) {
        for (uint32_t r = (n8 << 3) + tid; r < a.vocab; r += 256u) {
            const uint32_t b = (static_cast<uint32_t>(static_cast<uint16_t>(__ldg(row_s + r))) ^ 0x8000u) >> 6;
            atomicAdd(&sh[bank][b], 1u);
        }
    }
    __syncthreads();

    uint32_t* gh = a.hist + static_cast<uint64_t>(t) * 1024u;
    for (uint32_t b = tid; b < 1024u; b += 256u) {
        const uint32_t c = sh[0][b] + sh[1][b];
        if (c != 0u) {
            atomicAdd(gh + b, c);
        }
    }
}

// Pass 2: dim3(kCoarseTopmCtas, ns), dim3(256).
__global__ void __launch_bounds__(256) glm_dfl_coarse_gather_kernel(DflCoarseTopmArgs a) {
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    uint32_t* out = a.cands + static_cast<uint64_t>(t) * a.m;
    if (a.vocab <= a.m) {
        if (blockIdx.x == 0u) {
            for (uint32_t i = tid; i < a.vocab; i += 256u) out[i] = i;
        }
        return;
    }

    // Parallel descending prefix sum on the 1024-bin histogram (256 threads x 4 bins each).
    __shared__ uint32_t sh[1024];
    __shared__ uint32_t wsum[8];
    __shared__ uint32_t s_tb, s_cum, s_rem;
    const uint32_t* gh = a.hist + static_cast<uint64_t>(t) * 1024u;
    #pragma unroll
    for (uint32_t k = 0; k < 4u; ++k) {
        const uint32_t idx = tid + k * 256u;
        sh[idx] = __ldg(gh + (1023u - idx));
    }
    __syncthreads();

    // Thread tid owns 4 contiguous reversed bins [4*tid .. 4*tid+3].
    uint32_t v0 = sh[tid * 4u];
    uint32_t v1 = sh[tid * 4u + 1u];
    uint32_t v2 = sh[tid * 4u + 2u];
    uint32_t v3 = sh[tid * 4u + 3u];
    uint32_t sum4 = v0 + v1 + v2 + v3;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    uint32_t p = sum4;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, p, o);
        if (lane >= static_cast<uint32_t>(o)) p += n;
    }
    if (lane == 31u) wsum[warp] = p;
    __syncthreads();
    if (warp == 0u) {
        uint32_t wp = lane < 8u ? wsum[lane] : 0u;
        #pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wp, o);
            if (lane >= static_cast<uint32_t>(o)) wp += n;
        }
        if (lane < 8u) wsum[lane] = wp;
    }
    __syncthreads();
    const uint32_t base_excl = (warp > 0u ? wsum[warp - 1u] : 0u) + (p - sum4);
    const uint32_t end_incl = base_excl + sum4;
    if (base_excl < a.m && end_incl >= a.m) {
        uint32_t cum = base_excl;
        uint32_t vals[4] = {v0, v1, v2, v3};
        #pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) {
            if (cum + vals[k] >= a.m) {
                s_tb = 1023u - (tid * 4u + k);
                s_cum = cum;
                s_rem = a.m - cum;
                break;
            }
            cum += vals[k];
        }
    }
    __syncthreads();

    const uint32_t tb = s_tb;
    const uint32_t ca = s_cum;
    const uint32_t rm = s_rem;
    uint32_t* cnt_above = a.cnt + t * 2u;
    uint32_t* cnt_eq = a.cnt + t * 2u + 1u;
    const int16_t* row_s = a.scores + static_cast<uint64_t>(t) * a.vocab;
    const uint32_t n8 = a.vocab >> 3;
    const uint32_t chunk0 = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx.x) * n8 / kCoarseTopmCtas);
    const uint32_t chunk1 = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx.x + 1u) * n8 / kCoarseTopmCtas);
    const uint4* v8 = reinterpret_cast<const uint4*>(row_s);

    const auto emit_item = [&](uint32_t b, uint32_t id) {
        if (b > tb) {
            out[atomicAdd(cnt_above, 1u)] = id;
        } else if (b == tb) {
            const uint32_t pos = atomicAdd(cnt_eq, 1u);
            if (pos < rm) out[ca + pos] = id;
        }
    };
    const auto emit_warp = [&](bool valid, uint32_t b, uint32_t id) {
        const uint32_t m_above = __ballot_sync(0xFFFFFFFFu, valid && b > tb);
        if (m_above != 0u) {
            uint32_t base_pos = 0u;
            const uint32_t leader = __ffs(m_above) - 1u;
            if (lane == leader) base_pos = atomicAdd(cnt_above, static_cast<uint32_t>(__popc(m_above)));
            base_pos = __shfl_sync(0xFFFFFFFFu, base_pos, leader);
            if (valid && b > tb) {
                const uint32_t rank = __popc(m_above & ((1u << lane) - 1u));
                out[base_pos + rank] = id;
            }
        }
        const uint32_t m_eq = __ballot_sync(0xFFFFFFFFu, valid && b == tb);
        if (m_eq != 0u) {
            uint32_t base_pos = 0u;
            const uint32_t leader = __ffs(m_eq) - 1u;
            if (lane == leader) base_pos = atomicAdd(cnt_eq, static_cast<uint32_t>(__popc(m_eq)));
            base_pos = __shfl_sync(0xFFFFFFFFu, base_pos, leader);
            if (valid && b == tb) {
                const uint32_t pos = base_pos + static_cast<uint32_t>(__popc(m_eq & ((1u << lane) - 1u)));
                if (pos < rm) out[ca + pos] = id;
            }
        }
    };

    const uint32_t n_iters = (chunk1 - chunk0 + 255u) >> 8;
    for (uint32_t it = 0u; it < n_iters; ++it) {
        const uint32_t i = chunk0 + it * 256u + tid;
        const bool ok = i < chunk1;
        const uint4 p = ok ? __ldg(v8 + i) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t words[4] = {p.x, p.y, p.z, p.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t base = (i << 3) + static_cast<uint32_t>(k << 1);
            emit_warp(ok, ((words[k] & 0xFFFFu) ^ 0x8000u) >> 6, base);
            emit_warp(ok, ((words[k] >> 16) ^ 0x8000u) >> 6, base + 1u);
        }
    }
    if (blockIdx.x == 0u) {
        for (uint32_t r = (n8 << 3) + tid; r < a.vocab; r += 256u) {
            const uint32_t b = (static_cast<uint32_t>(static_cast<uint16_t>(__ldg(row_s + r))) ^ 0x8000u) >> 6;
            emit_item(b, r);
        }
    }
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

__device__ __forceinline__ bool dfl_better_vk(float va, uint32_t ka, float vb, uint32_t kb) {
    return ka != kNone && (kb == kNone || va > vb || (va == vb && ka < kb));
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
// 5. Coalesced SMEM + BF16 MMA selector kernel (skips redundant s==0 work)
// ---------------------------------------------------------------------------------------------
// Grid: dim3(ns), Block: dim3(256). Requires rank <= 512 && rank % 16 == 0.
template <bool USE_MMA>
__global__ void __launch_bounds__(256) glm_dfl_selector_kernel(SelectorArgs a) {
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

    // 3. Fast path for s == 0: predecessor is the single anchor token for all j.
    if (s == 0u) {
        const uint32_t anchor = loopy_ld_act(&a.st->tok[0]);
        const uint16_t* pv = a.prev + static_cast<uint64_t>(anchor) * rank;
        // Load anchor prev * gate once into sm_gate[r].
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
            float v = loopy_ld_act(a.unary + row_id) + acc;
            if (a.softcap > 0.0f) {
                v = a.softcap * tanhf(v / a.softcap);
            }
            a.scores[row_id + top_k * col_t] = v;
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
// 6. Dedicated fast drafter attention: fused block KV + __expf + parallel warp reduce + 2-slice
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
__global__ void __launch_bounds__(256, 2) glm_dfl_attn_kernel(DflAttnArgs a) {
    // Union of attention-phase smem (20 KB) and parallel warp-reduction smem (32 KB for HD=128).
    __shared__ union {
        struct {
            uint32_t qf[kAttnQf];
            __half sk_blk[GLM_MAX_BLOCK * HD];
            __half sv_blk[GLM_MAX_BLOCK * HD];
        } attn;
        float w_red[kAttnWarps][8][HD];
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

    // 1. Zero qf and prepare block K/V in shared memory (and write ctx_k/v once on tg==0, sl==0).
    for (uint32_t i = threadIdx.x; i < kAttnQf; i += 256u) {
        sm.attn.qf[i] = 0u;
    }
    const bool write_global_kv = (tg == 0u && sl == 0u);
    for (uint32_t bt = warp; bt < a.n_tok; bt += kAttnWarps) {
        const uint32_t pos = pos0 + bt;
        const uint64_t at = static_cast<uint64_t>(bt) * a.y_stride + c * hd + lane * epl;
        float k[4], v[4];
        head_load(a.y, a.y_seg_stride, a.y_seg, at + a.k_off, epl, k);
        head_norm_rope(k, epl, lane, hd, a.k_norm, a.eps, a.freq, pos, 1u);
        head_load(a.y, a.y_seg_stride, a.y_seg, at + a.v_off, epl, v);
        const uint64_t krow = (static_cast<uint64_t>(pos) * a.n_kv_heads + c) * hd;
        const uint64_t vtile = (static_cast<uint64_t>(pos / 16u) * a.n_kv_heads + c) * hd * 16u;
        const uint32_t vslot = frag16(pos & 15u);
        #pragma unroll
        for (uint32_t j = 0; j < epl; ++j) {
            const uint32_t e = lane * epl + j;
            const __half kh = __float2half_rn(k[j]);
            const __half vh = __float2half_rn(v[j]);
            const uint32_t kf = (e & ~15u) + frag16(e & 15u);
            sm.attn.sk_blk[bt * hd + kf] = kh;
            sm.attn.sv_blk[bt * hd + e] = vh;
            if (write_global_kv) {
                a.kv_k[krow + kf] = kh;
                a.kv_v[vtile + e * 16u + vslot] = vh;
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

    const uint32_t p_lo = pos0 + t0;
    const uint32_t kmin = a.window != 0u && p_lo + 1u > a.window ? p_lo + 1u - a.window : 0u;
    const uint32_t t_first = kmin / 16u;
    const uint32_t n_tiles = p_end / 16u - t_first + 1u;
    constexpr uint32_t n_runs = N_SLICE * kAttnWarps;
    const uint32_t ri = sl * kAttnWarps + warp;
    const uint32_t run0 = t_first + static_cast<uint32_t>(static_cast<uint64_t>(ri) * n_tiles / n_runs);
    const uint32_t run1 = t_first + static_cast<uint32_t>(static_cast<uint64_t>(ri + 1u) * n_tiles / n_runs);

    typedef unsigned long long u64;
    const uint64_t k_oct = static_cast<uint64_t>(8u) * a.n_kv_heads * hd;
    const auto k_at = [&](uint32_t tile, uint32_t st, uint32_t h) -> u64 {
        if (tile >= tile_blk) {
            const uint32_t pos = tile * 16u + grp + h * 8u;
            if (pos > p_end) return 0ull;
            if (pos >= pos0) {
                return *reinterpret_cast<const u64*>(sm.attn.sk_blk + (pos - pos0) * hd + tig * 4u + st * 16u);
            }
        }
        const __half* k0 = a.kv_k + (static_cast<uint64_t>(tile * 16u + grp) * a.n_kv_heads + c) * hd + tig * 4u;
        return loopy_ld_act(reinterpret_cast<const u64*>(k0 + h * k_oct + st * 16u));
    };
    const auto load_v = [&](uint32_t tile, uint32_t oc) -> u64 {
        if (tile >= tile_blk) {
            u64 word = 0ull;
            const uint32_t e = grp + oc * 8u;
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint32_t slot = tig * 4u + j;
                const uint32_t pos = tile * 16u + frag16_inv(slot);
                if (pos > p_end) continue;
                uint16_t h16;
                if (pos >= pos0) {
                    h16 = __half_as_ushort(sm.attn.sv_blk[(pos - pos0) * hd + e]);
                } else {
                    h16 = __half_as_ushort(loopy_ld_act(
                        a.kv_v + ((static_cast<uint64_t>(tile) * a.n_kv_heads + c) * hd + e) * 16u + slot));
                }
                word |= static_cast<u64>(h16) << (16u * j);
            }
            return word;
        }
        const __half* vt = a.kv_v + (static_cast<uint64_t>(tile) * a.n_kv_heads + c) * hd * 16u + grp * 16u + tig * 4u;
        return loopy_ld_act(reinterpret_cast<const u64*>(vt + oc * 128u));
    };

    float o[HD / 8][4];
    #pragma unroll
    for (uint32_t i = 0; i < n_oct; ++i) {
        o[i][0] = 0.0f; o[i][1] = 0.0f; o[i][2] = 0.0f; o[i][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;

    for (uint32_t tile = run0; tile < run1; ++tile) {
        float sc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        #pragma unroll
        for (uint32_t st = 0; st < n_step; ++st) {
            const uint4 ah = *reinterpret_cast<const uint4*>(sm.attn.qf + (st * 32u + lane) * 4u);
            const u64 b0 = k_at(tile, st, 0u);
            const u64 b1 = k_at(tile, st, 1u);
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
            const u64 b = load_v(tile, oc);
            mma_f16(o[oc], ph[0], ph[1], ph[2], ph[3], static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32));
        }
    }

    // 4. Parallel warp-order reduction (2 half-row passes, zero serial 8-barrier loop!).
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

    float* part_dst = N_SLICE > 1
        ? a.part + ((static_cast<uint64_t>(tg) * a.n_kv_heads + c) * N_SLICE + sl) * attn_part_stride(hd)
        : nullptr;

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
        // 256 threads cover 8 rows x (HD/4) = 256 floats (for HD=128) or 128 floats (for HD=64).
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
                const uint32_t t = t0 + row / group;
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
                    const uint32_t off = (c * group + row % group) * hd + d0;
                    *reinterpret_cast<float4*>(a.out + static_cast<uint64_t>(t) * a.n_heads * hd + off) =
                        make_float4(acc4[0] * inv_s, acc4[1] * inv_s, acc4[2] * inv_s, acc4[3] * inv_s);
                }
            } else {
                *reinterpret_cast<float4*>(part_dst + row * hd + d0) =
                    make_float4(acc4[0], acc4[1], acc4[2], acc4[3]);
            }
        }
        if (half == 0u) __syncthreads();
    }

    if constexpr (N_SLICE > 1) {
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
    uint32_t n_tok;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t tpc;
    uint32_t n_slice;
};

// Merges N_SLICE=2 drafter attention slices into out [n_tok][q_dim]. Grid: dim3(n_kv_heads, n_tg), Block: dim3(256).
__global__ void __launch_bounds__(256) glm_dfl_attn_merge_kernel(DflAttnMergeArgs a) {
    LOOPY_PDL_ENTRY();
    const uint32_t c = blockIdx.x;
    const uint32_t tg = blockIdx.y;
    const uint32_t hd = a.head_dim;
    const uint32_t group = a.n_heads / a.n_kv_heads;
    const uint32_t rows = group * a.tpc;
    const uint32_t t0 = tg * a.tpc;
    const uint32_t stride = attn_part_stride(hd);
    const float* base = a.part + (static_cast<uint64_t>(tg) * a.n_kv_heads + c) * a.n_slice * stride;

    const uint32_t n_oct = hd / 8u;
    for (uint32_t idx = threadIdx.x; idx < rows * n_oct; idx += 256u) {
        const uint32_t row = idx / n_oct;
        const uint32_t d0 = (idx - row * n_oct) * 8u;
        const uint32_t t = t0 + row / group;
        if (t >= a.n_tok) continue;
        float gm = -INFINITY;
        for (uint32_t sl = 0; sl < a.n_slice; ++sl) {
            gm = fmaxf(gm, loopy_ld_act(base + sl * stride + 16u * hd + row));
        }
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float lsum = 0.0f;
        for (uint32_t sl = 0; sl < a.n_slice; ++sl) {
            const float* sp = base + sl * stride;
            const float ms = loopy_ld_act(sp + 16u * hd + row);
            const float ls = loopy_ld_act(sp + 16u * hd + 16u + row);
            const float w = (ms == -INFINITY || gm == -INFINITY) ? 0.0f : (ms == gm ? 1.0f : __expf(ms - gm));
            lsum += ls * w;
            float p[8];
            ld8_act(sp + row * hd + d0, p);
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] += p[j] * w;
        }
        const float inv_l = lsum > 0.0f ? (1.0f / lsum) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] *= inv_l;
        const uint32_t off = (c * group + row % group) * hd + d0;
        st8(a.out + static_cast<uint64_t>(t) * a.n_heads * hd + off, acc);
    }
}
