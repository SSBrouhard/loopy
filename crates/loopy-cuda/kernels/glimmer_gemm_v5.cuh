#pragma once

// Wave 5.5 target W4A8 GEMM + parallel-MLP split-K vec_reg optimizations for Muse Glimmer 1.5 30B
// (RTX 5090 / sm_120, 170 SMs, 99 KB = 101,376 B opt-in SMEM):
//   1. glm_gemm_v5_w16_kernel<NOCT, GU, F16S, PDL, COALESCE_EPI>:
//      - Contiguous 2-stage cp.async weight+act double-buffering (WARPS=16; 73.9/82.2/90.5/98.8 KB
//        <= 99 KB on RTX 5090), 170-SM wave-balanced grid (58x8 + 112x7 = 1248 pairs on gu).
//      - Full-NOCT single-pass weight unpack for NOCT=2|4|6 (and two 4-octet passes for NOCT=8
//        to keep STACK == 0), 1-group-ahead __ldg scale prefetch (gt_next), wide 2/4-barrier
//        coalesced float4 SMEM-transposed GU epilogue + CTA-reduced filtered atomicMax.
//      - 0-ULP bit-exact across T001..R064..T300, WikiText-2 PPL = 9.0016535.
//   2. glm_gemm4_v5_kernel<NOCT, F16S, PDL> & glm_gemm_intra_v5_kernel<NOCT, WARPS_K, F16S, PDL>:
//      - Zero-extra-SMEM 3/4-octet single-pass upgrade to glm_gemm_kernel<4> (n=17..24 -> NOCT=3,
//        n=25..32 -> NOCT=4) for qkvg/o/down on R024/R032 (highest-frequency verify passes!):
//        * Unpacks each weight uint4 ONCE per group across all NOCT octets (-50% INT4 unpack ALU)
//          and feeds NOCT=3|4 independent MMA accumulators per step (eliminates TC RAW stalls).
//        * Rolling 1-group-ahead weight prefetch (overwrites w[i] right after unpack) + post-FMA
//          gt prefetch (-20 regs vs double-buffered w2/gt2 -> ~94 regs, STACK == 0, 1-wave 16+ w/SM).
//        * Async gsum loads + zero-init c[NOCT][4] (exact integer -8*s applied post-MMA).
//        * seg-major 2D grid dim3(n_rt, k_split) for 4-6x L1 act sharing & contiguous output writes,
//          plus zero-SMEM warp-shuffle coalesced float4 (STG.E.128) epilogue (4x fewer stores/scales).
//        * Matching intra-CTA Split-K variant (WARPS_K=4|6) activated when INTRA_MAX_N=32.
//   3. glm_vec_reg_v5_kernel<PDL, NSEG> (NSEG=1|4|6, STACK == 0, 0-ULP bit-exact).
//   4. glm_quant_direct_v5_kernel<4, PDL> (opt-in WARPS=4 quant_gu, STACK == 0).

template <int NOCT, bool GU, bool F16S = false, bool PDL = false, bool COALESCE_EPI = true>
__global__ void __launch_bounds__(512, 1) glm_gemm_v5_w16_kernel(GemmArgs a) {
    static_assert(NOCT == 2 || NOCT == 4 || NOCT == 6 || NOCT == 8, "NOCT must be 2, 4, 6, or 8");
    constexpr uint32_t kWarps = 16u;
    constexpr uint32_t kHalf = (NOCT == 2) ? 2u : ((NOCT == 6) ? 3u : 4u);
    constexpr uint32_t kHalves = static_cast<uint32_t>(NOCT) / kHalf;  // 1 for NOCT=2,4; 2 for NOCT=6,8
    constexpr uint32_t kEpiOct = kHalf;                                // 2 for NOCT=2, 4 for 4/8, 3 for 6
    constexpr uint32_t kEpiTok = kEpiOct * 8u;
    constexpr uint32_t kT = F16S ? 2112u : kTile;
    constexpr uint32_t kSlab = GLM_TILED_PIPE_SLAB(NOCT, kWarps);
    constexpr uint32_t kTokPerLoad = kWarps * 2u;  // 32 tokens per load
    constexpr uint32_t kCopies = (8u * static_cast<uint32_t>(NOCT) + kTokPerLoad - 1u) / kTokPerLoad;
    constexpr uint32_t kSums = static_cast<uint32_t>(NOCT) * 2048u;

    static_assert(
        !GU || !COALESCE_EPI
            || (8u * static_cast<uint32_t>(NOCT) * 512u + kEpiTok * 512u + 8u * kEpiTok * 4u <= 2u * kSlab),
        "GU coalesced epilogue must fit inside 2-stage piped SMEM");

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

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t tig = lane & 3u;
    const uint32_t grp = lane >> 2;

    uint32_t rt_base = 0u;
    uint32_t n_local = 0u;
    uint32_t rt = 0u;
    uint32_t seg = 0u;
    uint32_t g0 = 0u;
    uint32_t g1 = 0u;
    bool live = false;

    if constexpr (GU) {
        const uint32_t half_rt = a.n_rt >> 1;
        const uint32_t p0 = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx.x) * half_rt / gridDim.x);
        const uint32_t p1 = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx.x + 1u) * half_rt / gridDim.x);
        rt_base = p0;
        n_local = p1 - p0;
        const uint32_t pair = p0 + (warp >> 1);
        rt = pair + (warp & 1u) * half_rt;
        g0 = 0u;
        g1 = a.n_groups;
        live = (pair < p1) && (g0 < g1);
    } else {
        const uint32_t rb = blockIdx.x;
        seg = blockIdx.y;
        const uint32_t r0 = static_cast<uint32_t>(static_cast<uint64_t>(rb) * a.n_rt / gridDim.x);
        const uint32_t r1 = static_cast<uint32_t>(static_cast<uint64_t>(rb + 1u) * a.n_rt / gridDim.x);
        rt_base = r0;
        n_local = r1 - r0;
        rt = r0 + warp;
        g0 = static_cast<uint32_t>(static_cast<uint64_t>(seg) * a.n_groups / a.k_split);
        g1 = static_cast<uint32_t>(static_cast<uint64_t>(seg + 1u) * a.n_groups / a.k_split);
        live = (rt < r1) && (g0 < g1);
    }

    const uint8_t* const tp0 = a.tiles + (static_cast<uint64_t>(rt) * a.n_groups + g0) * kT;

    // Prefetch group 0's immutable scale/offset before PDL entry.
    float4 gt = live ? load_gt(tp0, grp) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    LOOPY_PDL_ENTRY_IF(PDL);
    if (g0 >= g1) {
        return;
    }

    const uint32_t ch = threadIdx.x & 15u;
    const uint32_t tl0 = threadIdx.x >> 4;  // 0..31
    const uint32_t dst0 = (tl0 >> 3) * 2048u + (tl0 & 7u) * 64u + ((ch & 3u) * 32u + (ch >> 2)) * 16u;
    const int8_t* src0 = a.codes + static_cast<uint64_t>(tl0) * a.code_stride + ch * 16u;
    const uint64_t src_step = static_cast<uint64_t>(a.code_stride) * kTokPerLoad;
    const bool sum_live = threadIdx.x < 8u * static_cast<uint32_t>(NOCT) && threadIdx.x < a.n_tok;

    #pragma unroll
    for (uint32_t b_i = 0u; b_i < 2u; ++b_i) {
        #pragma unroll
        for (uint32_t j = 0u; j < kCopies; ++j) {
            const uint32_t tok = tl0 + j * kTokPerLoad;
            if (tok < 8u * static_cast<uint32_t>(NOCT) && tok >= a.n_tok) {
                *reinterpret_cast<uint4*>(gsm + b_i * kSlab + dst0 + j * kTokPerLoad * 256u) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (threadIdx.x < 8u * static_cast<uint32_t>(NOCT) && !sum_live) {
            *reinterpret_cast<int32_t*>(gsm + b_i * kSlab + kSums + threadIdx.x * 4u) = 0;
        }
    }

    const auto wbuf = [&](uint32_t b) {
        return gsm + b * kSlab + GLM_TILED_SLAB(NOCT) + warp * 2048u;
    };

    const auto fetch = [&](uint32_t g, uint32_t b) {
        uint8_t* const base_b = gsm + b * kSlab;
        #pragma unroll
        for (uint32_t j = 0u; j < kCopies; ++j) {
            const uint32_t tok = tl0 + j * kTokPerLoad;
            if (tok < 8u * static_cast<uint32_t>(NOCT) && tok < a.n_tok) {
                cp_async16(base_b + dst0 + j * kTokPerLoad * 256u, src0 + j * src_step + g * 256u);
            }
        }
        if (live) {
            // Contiguous 512B cp.async weight staging.
            const uint8_t* src = tp0 + static_cast<uint64_t>(g - g0) * kT;
            uint8_t* dst = wbuf(b);
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t off = j * 512u + lane * 16u;
                cp_async16(dst + off, src + off);
            }
        }
        if (sum_live) {
            cp_async4(
                base_b + kSums + threadIdx.x * 4u,
                a.gsum + static_cast<uint64_t>(threadIdx.x) * a.gsum_stride + g);
        }
    };

    fetch(g0, 0u);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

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
        const bool more = (g + 1u) < g1;
        if (more) {
            fetch(g + 1u, b ^ 1u);
            cp_async_commit();
        }
        // Overlap next group's 17th-cache-line scale load across all NOCT*8 MMAs of group g.
        const float4 gt_next = (live && more)
            ? load_gt(tp0 + static_cast<uint64_t>(g + 1u - g0) * kT, grp)
            : gt;
        if (live) {
            const uint4* cb = reinterpret_cast<const uint4*>(gsm + b * kSlab);
            const int32_t* sums = reinterpret_cast<const int32_t*>(gsm + b * kSlab + kSums);
            const uint4* wp_smem = reinterpret_cast<const uint4*>(wbuf(b) + lane * 64u);
            if constexpr (NOCT == 8) {
                // Two 4-octet passes keep c[4][4] (16 regs vs 32) -> STACK == 0 at WARPS=16 NOCT=8.
                #pragma unroll
                for (uint32_t ob = 0u; ob < 8u; ob += 4u) {
                    if (ob * 8u < a.n_tok) {
                        int32_t c[4][4];
                        #pragma unroll
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            const uint32_t oo = ob + k;
                            const bool live_k = (oo * 8u) < a.n_tok;
                            const int32_t sa = live_k ? sums[oo * 8u + 2u * tig] : 0;
                            const int32_t sb = live_k ? sums[oo * 8u + 2u * tig + 1u] : 0;
                            c[k][0] = -8 * sa;
                            c[k][1] = -8 * sb;
                            c[k][2] = -8 * sa;
                            c[k][3] = -8 * sb;
                        }
                        #pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            const uint4 wv = wp_smem[i];
                            const uint32_t av0[4] = {
                                wv.x & 0x0F0F0F0Fu,
                                wv.y & 0x0F0F0F0Fu,
                                (wv.x >> 4) & 0x0F0F0F0Fu,
                                (wv.y >> 4) & 0x0F0F0F0Fu,
                            };
                            uint2 xhi[4];
                            #pragma unroll
                            for (uint32_t k = 0u; k < 4u; ++k) {
                                const uint32_t oo = ob + k;
                                if (oo * 8u < a.n_tok) {
                                    const uint4 x = cb[(oo * 4u + i) * 32u + lane];
                                    xhi[k] = make_uint2(x.z, x.w);
                                    mma_s8(c[k], av0, x.x, x.y);
                                }
                            }
                            const uint32_t av1[4] = {
                                wv.z & 0x0F0F0F0Fu,
                                wv.w & 0x0F0F0F0Fu,
                                (wv.z >> 4) & 0x0F0F0F0Fu,
                                (wv.w >> 4) & 0x0F0F0F0Fu,
                            };
                            #pragma unroll
                            for (uint32_t k = 0u; k < 4u; ++k) {
                                const uint32_t oo = ob + k;
                                if (oo * 8u < a.n_tok) {
                                    mma_s8(c[k], av1, xhi[k].x, xhi[k].y);
                                }
                            }
                        }
                        #pragma unroll
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            const uint32_t oo = ob + k;
                            if (oo * 8u < a.n_tok) {
                                const float fa = static_cast<float>(sums[oo * 8u + 2u * tig]);
                                const float fb = static_cast<float>(sums[oo * 8u + 2u * tig + 1u]);
                                acc[oo][0] = fmaf(gt.x, static_cast<float>(c[k][0]), fmaf(gt.y, fa, acc[oo][0]));
                                acc[oo][1] = fmaf(gt.x, static_cast<float>(c[k][1]), fmaf(gt.y, fb, acc[oo][1]));
                                acc[oo][2] = fmaf(gt.z, static_cast<float>(c[k][2]), fmaf(gt.w, fa, acc[oo][2]));
                                acc[oo][3] = fmaf(gt.z, static_cast<float>(c[k][3]), fmaf(gt.w, fb, acc[oo][3]));
                            }
                        }
                    }
                }
            } else {
                int32_t c[NOCT][4];
                #pragma unroll
                for (uint32_t o = 0u; o < static_cast<uint32_t>(NOCT); ++o) {
                    const bool live_o = (o * 8u) < a.n_tok;
                    const int32_t sa = live_o ? sums[o * 8u + 2u * tig] : 0;
                    const int32_t sb = live_o ? sums[o * 8u + 2u * tig + 1u] : 0;
                    c[o][0] = -8 * sa;
                    c[o][1] = -8 * sb;
                    c[o][2] = -8 * sa;
                    c[o][3] = -8 * sb;
                }
                // Read each weight uint4 and unpack av0/av1 ONCE across ALL NOCT octets (NOCT=2,4,6: STACK == 0!).
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint4 wv = wp_smem[i];
                    const uint32_t av0[4] = {
                        wv.x & 0x0F0F0F0Fu,
                        wv.y & 0x0F0F0F0Fu,
                        (wv.x >> 4) & 0x0F0F0F0Fu,
                        (wv.y >> 4) & 0x0F0F0F0Fu,
                    };
                    const uint32_t av1[4] = {
                        wv.z & 0x0F0F0F0Fu,
                        wv.w & 0x0F0F0F0Fu,
                        (wv.z >> 4) & 0x0F0F0F0Fu,
                        (wv.w >> 4) & 0x0F0F0F0Fu,
                    };
                    #pragma unroll
                    for (uint32_t h = 0u; h < kHalves; ++h) {
                        const uint32_t ob = h * kHalf;
                        if (ob * 8u < a.n_tok) {
                            uint2 xhi[kHalf];
                            #pragma unroll
                            for (uint32_t k = 0u; k < kHalf; ++k) {
                                const uint32_t oo = ob + k;
                                if (oo * 8u < a.n_tok) {
                                    const uint4 x = cb[(oo * 4u + i) * 32u + lane];
                                    xhi[k] = make_uint2(x.z, x.w);
                                    mma_s8(c[oo], av0, x.x, x.y);
                                }
                            }
                            #pragma unroll
                            for (uint32_t k = 0u; k < kHalf; ++k) {
                                const uint32_t oo = ob + k;
                                if (oo * 8u < a.n_tok) {
                                    mma_s8(c[oo], av1, xhi[k].x, xhi[k].y);
                                }
                            }
                        }
                    }
                }
                #pragma unroll
                for (uint32_t o = 0u; o < static_cast<uint32_t>(NOCT); ++o) {
                    if (o * 8u < a.n_tok) {
                        const float fa = static_cast<float>(sums[o * 8u + 2u * tig]);
                        const float fb = static_cast<float>(sums[o * 8u + 2u * tig + 1u]);
                        acc[o][0] = fmaf(gt.x, static_cast<float>(c[o][0]), fmaf(gt.y, fa, acc[o][0]));
                        acc[o][1] = fmaf(gt.x, static_cast<float>(c[o][1]), fmaf(gt.y, fb, acc[o][1]));
                        acc[o][2] = fmaf(gt.z, static_cast<float>(c[o][2]), fmaf(gt.w, fa, acc[o][2]));
                        acc[o][3] = fmaf(gt.z, static_cast<float>(c[o][3]), fmaf(gt.w, fb, acc[o][3]));
                    }
                }
            }
        }
        gt = gt_next;
        if (more) {
            cp_async_wait<0>();
            __syncthreads();
        }
        b ^= 1u;
    }

    if constexpr (GU) {
        __syncthreads();
        float* const gates_base = reinterpret_cast<float*>(gsm);
        const uint32_t lp = warp >> 1;
        if (live && !(warp & 1u)) {
            float* gdst = gates_base + lp * static_cast<uint32_t>(NOCT) * 128u + lane * 4u;
            #pragma unroll
            for (int o = 0; o < NOCT; ++o) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    gdst[o * 128 + i] = acc[o][i];
                }
            }
        }
        const uint32_t out_cols = a.out_stride >> 1;
        if constexpr (!COALESCE_EPI) {
            __syncthreads();
            if (live && (warp & 1u)) {
                const float* gsrc_base = gates_base + lp * static_cast<uint32_t>(NOCT) * 128u + lane * 4u;
                const uint32_t pair = rt_base + lp;
                #pragma unroll
                for (uint32_t o = 0u; o < static_cast<uint32_t>(NOCT); ++o) {
                    if (o * 8u < a.n_tok) {
                        const uint32_t ta = o * 8u + 2u * tig;
                        const uint32_t tb = ta + 1u;
                        const float sa = ta < a.n_tok ? loopy_ld_act(a.scale + ta) : 0.0f;
                        const float sb = tb < a.n_tok ? loopy_ld_act(a.scale + tb) : 0.0f;
                        float ma = 0.0f;
                        float mb = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const uint32_t tok = (i & 1) ? tb : ta;
                            if (tok < a.n_tok) {
                                const uint32_t row = pair * 16u + grp + (i >= 2 ? 8u : 0u);
                                const float sc = (i & 1) ? sb : sa;
                                const float gate = gsrc_base[o * 128u + i] * sc;
                                float v = gate * sigmoidf(gate) * (acc[o][i] * sc);
                                if (a.ygu_bf16 != 0u) {
                                    const __nv_bfloat16 bv = __float2bfloat16_rn(v);
                                    reinterpret_cast<__nv_bfloat16*>(a.out)[static_cast<uint64_t>(tok) * out_cols + row] = bv;
                                    v = __bfloat162float(bv);
                                } else {
                                    a.out[static_cast<uint64_t>(tok) * out_cols + row] = v;
                                }
                                const float av = fabsf(v);
                                if (i & 1) mb = fmaxf(mb, av);
                                else ma = fmaxf(ma, av);
                            }
                        }
                        if (a.amax != nullptr) {
                            ma = fmaxf(ma, __shfl_xor_sync(0xFFFFFFFFu, ma, 4));
                            ma = fmaxf(ma, __shfl_xor_sync(0xFFFFFFFFu, ma, 8));
                            ma = fmaxf(ma, __shfl_xor_sync(0xFFFFFFFFu, ma, 16));
                            mb = fmaxf(mb, __shfl_xor_sync(0xFFFFFFFFu, mb, 4));
                            mb = fmaxf(mb, __shfl_xor_sync(0xFFFFFFFFu, mb, 8));
                            mb = fmaxf(mb, __shfl_xor_sync(0xFFFFFFFFu, mb, 16));
                            if (grp == 0u) {
                                if (ta < a.n_tok) {
                                    const uint32_t ua = __float_as_uint(ma);
                                    if (ua > *reinterpret_cast<const volatile uint32_t*>(a.amax + ta)) {
                                        atomicMax(a.amax + ta, ua);
                                    }
                                }
                                if (tb < a.n_tok) {
                                    const uint32_t ub = __float_as_uint(mb);
                                    if (ub > *reinterpret_cast<const volatile uint32_t*>(a.amax + tb)) {
                                        atomicMax(a.amax + tb, ub);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            return;
        }
        // Wide kEpiOct-batched coalesced float4 SMEM-transposed SwiGLU + CTA-reduced filtered atomicMax:
        // NOCT=2,4 -> 1 batch (only 2 __syncthreads() total!); NOCT=6,8 -> 2 batches (4 __syncthreads() total!).
        float* const sm_out = gates_base + 8u * static_cast<uint32_t>(NOCT) * 128u;
        float* const sm_amax = sm_out + kEpiTok * 128u;
        #pragma unroll
        for (uint32_t o0 = 0u; o0 < static_cast<uint32_t>(NOCT); o0 += kEpiOct) {
            if (o0 * 8u < a.n_tok) {
                __syncthreads();
                if (live && (warp & 1u)) {
                    #pragma unroll
                    for (uint32_t d = 0u; d < kEpiOct; ++d) {
                        const uint32_t o = o0 + d;
                        if (o * 8u < a.n_tok) {
                            const float* gsrc = gates_base + lp * static_cast<uint32_t>(NOCT) * 128u + o * 128u + lane * 4u;
                            const uint32_t ta = o * 8u + 2u * tig;
                            const uint32_t tb = ta + 1u;
                            const float sa = ta < a.n_tok ? loopy_ld_act(a.scale + ta) : 0.0f;
                            const float sb = tb < a.n_tok ? loopy_ld_act(a.scale + tb) : 0.0f;
                            float ma = 0.0f;
                            float mb = 0.0f;
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const uint32_t t8 = 2u * tig + (i & 1);
                                const uint32_t tok = o * 8u + t8;
                                if (tok < a.n_tok) {
                                    const float sc = (i & 1) ? sb : sa;
                                    const float gate = gsrc[i] * sc;
                                    float v = gate * sigmoidf(gate) * (acc[o][i] * sc);
                                    if (a.ygu_bf16 != 0u) {
                                        v = __bfloat162float(__float2bfloat16_rn(v));
                                    }
                                    const uint32_t r_loc = lp * 16u + grp + (i >= 2 ? 8u : 0u);
                                    sm_out[(d * 8u + t8) * 128u + r_loc] = v;
                                    const float av = fabsf(v);
                                    if (i & 1) mb = fmaxf(mb, av);
                                    else ma = fmaxf(ma, av);
                                }
                            }
                            if (a.amax != nullptr) {
                                ma = fmaxf(ma, __shfl_xor_sync(0xFFFFFFFFu, ma, 4));
                                ma = fmaxf(ma, __shfl_xor_sync(0xFFFFFFFFu, ma, 8));
                                ma = fmaxf(ma, __shfl_xor_sync(0xFFFFFFFFu, ma, 16));
                                mb = fmaxf(mb, __shfl_xor_sync(0xFFFFFFFFu, mb, 4));
                                mb = fmaxf(mb, __shfl_xor_sync(0xFFFFFFFFu, mb, 8));
                                mb = fmaxf(mb, __shfl_xor_sync(0xFFFFFFFFu, mb, 16));
                                if (grp == 0u) {
                                    sm_amax[lp * kEpiTok + d * 8u + 2u * tig] = ma;
                                    sm_amax[lp * kEpiTok + d * 8u + 2u * tig + 1u] = mb;
                                }
                            }
                        }
                    }
                }
                __syncthreads();
                const uint32_t f4_i = threadIdx.x & 31u;
                const uint32_t t_base = threadIdx.x >> 5;
                if (f4_i < n_local * 4u) {
                    #pragma unroll
                    for (uint32_t tk = t_base; tk < kEpiTok; tk += 16u) {
                        const uint32_t tok = o0 * 8u + tk;
                        if (tok < a.n_tok) {
                            const float4 v4 = reinterpret_cast<const float4*>(sm_out + tk * 128u)[f4_i];
                            if (a.ygu_bf16 != 0u) {
                                const __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(v4.x, v4.y));
                                const __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(v4.z, v4.w));
                                uint2 p;
                                p.x = *reinterpret_cast<const uint32_t*>(&b0);
                                p.y = *reinterpret_cast<const uint32_t*>(&b1);
                                reinterpret_cast<uint2*>(
                                    reinterpret_cast<__nv_bfloat16*>(a.out) + static_cast<uint64_t>(tok) * out_cols + rt_base * 16u)[f4_i] = p;
                            } else {
                                reinterpret_cast<float4*>(a.out + static_cast<uint64_t>(tok) * out_cols + rt_base * 16u)[f4_i] = v4;
                            }
                        }
                    }
                }
                if (a.amax != nullptr && threadIdx.x < kEpiTok && n_local > 0u) {
                    const uint32_t t_am = o0 * 8u + threadIdx.x;
                    if (t_am < a.n_tok) {
                        float mx = sm_amax[threadIdx.x];
                        for (uint32_t p_i = 1u; p_i < n_local; ++p_i) {
                            mx = fmaxf(mx, sm_amax[p_i * kEpiTok + threadIdx.x]);
                        }
                        const uint32_t u = __float_as_uint(mx);
                        if (u > *reinterpret_cast<const volatile uint32_t*>(a.amax + t_am)) {
                            atomicMax(a.amax + t_am, u);
                        }
                    }
                }
            }
        }
        return;
    }

    // 0-barrier direct epilogue for qkvg / o / down.
    if (!live) {
        return;
    }
    float* const out_seg = a.out + seg * a.out_seg_stride;
    #pragma unroll
    for (uint32_t o = 0u; o < static_cast<uint32_t>(NOCT); ++o) {
        if (o * 8u < a.n_tok) {
            const uint32_t ta = o * 8u + 2u * tig;
            const uint32_t tb = ta + 1u;
            const float sa = ta < a.n_tok ? loopy_ld_act(a.scale + ta) : 0.0f;
            const float sb = tb < a.n_tok ? loopy_ld_act(a.scale + tb) : 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t tok = (i & 1) ? tb : ta;
                if (tok < a.n_tok) {
                    const uint32_t row = rt * 16u + grp + (i >= 2 ? 8u : 0u);
                    const float sc = (i & 1) ? sb : sa;
                    out_seg[static_cast<uint64_t>(tok) * a.out_stride + row] = acc[o][i] * sc;
                }
            }
        }
    }
}

// Parallel-MLP two-half float4 split-K reduction for NSEG = 1, 4, 6 (0-ULP bit-exact left-to-right
// summation order, issuing all NSEG float4 loads in flight simultaneously per 4-element half).
template <int NSEG>
__device__ __forceinline__ void ld8_parts_mlp(const float* base, uint64_t seg_stride, uint64_t idx, float o[8]) {
    float4 lo[NSEG];
    #pragma unroll
    for (int s = 0; s < NSEG; ++s) {
        lo[s] = loopy_ld_act(reinterpret_cast<const float4*>(base + static_cast<uint64_t>(s) * seg_stride + idx));
    }
    float4 s_lo = lo[0];
    #pragma unroll
    for (int s = 1; s < NSEG; ++s) {
        s_lo.x += lo[s].x;
        s_lo.y += lo[s].y;
        s_lo.z += lo[s].z;
        s_lo.w += lo[s].w;
    }
    o[0] = s_lo.x; o[1] = s_lo.y; o[2] = s_lo.z; o[3] = s_lo.w;

    float4 hi[NSEG];
    #pragma unroll
    for (int s = 0; s < NSEG; ++s) {
        hi[s] = loopy_ld_act(reinterpret_cast<const float4*>(base + static_cast<uint64_t>(s) * seg_stride + idx) + 1);
    }
    float4 s_hi = hi[0];
    #pragma unroll
    for (int s = 1; s < NSEG; ++s) {
        s_hi.x += hi[s].x;
        s_hi.y += hi[s].y;
        s_hi.z += hi[s].z;
        s_hi.w += hi[s].w;
    }
    o[4] = s_hi.x; o[5] = s_hi.y; o[6] = s_hi.z; o[7] = s_hi.w;
}

// Opt-in parallel-MLP split-K register-resident vec_reg kernel (NSEG = 1, 4, 6; STACK == 0,
// 0-ULP bit-exact with glm_vec_reg_kernel).
template <bool PDL = false, int NSEG = 1>
__global__ void __launch_bounds__(1024) glm_vec_reg_v5_kernel(VecArgs a) {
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
        const uint64_t ridx = static_cast<uint64_t>(t) * a.raw_stride + e0;
        if constexpr (NSEG == 1) {
            ld8_act(a.raw + ridx, r);
        } else {
            ld8_parts_mlp<NSEG>(a.raw, a.raw_seg_stride, ridx, r);
        }
        float ss = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            ss += r[j] * r[j];
        }
        ss = block_sum(ss, red, nw);
        inv_raw = 1.0f / sqrtf(ss / kf + a.post_eps);
    }
    float v[8];
    if (a.res != nullptr) {
        ld8_act(a.res + static_cast<uint64_t>(t) * a.k + e0, v);
    } else {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) v[j] = 0.0f;
    }
    if (post) {
        float pg[8];
        ld8_w(a.post_gamma + e0, pg);
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            v[j] = v[j] + r[j] * inv_raw * pg[j];
        }
    } else if (a.raw != nullptr) {
        const uint64_t ridx = static_cast<uint64_t>(t) * a.raw_stride + e0;
        if constexpr (NSEG == 1) {
            ld8_act(a.raw + ridx, r);
        } else {
            ld8_parts_mlp<NSEG>(a.raw, a.raw_seg_stride, ridx, r);
        }
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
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
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        ss += v[j] * v[j];
    }
    float inv_v = 1.0f;
    if (a.gamma != nullptr) {
        ss = block_sum(ss, red, nw);
        inv_v = 1.0f / sqrtf(ss / kf + a.eps);
    }
    if (a.gamma != nullptr) {
        float gm[8];
        ld8_w(a.gamma + e0, gm);
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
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
    for (uint32_t j = 0u; j < 8u; ++j) {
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
    for (uint32_t j = 0u; j < 8u; ++j) {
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

// Opt-in WARPS=4 (128 threads) quant_direct variant for smoother 170-SM waves on quant_gu.
template <uint32_t WARPS, bool PDL>
__global__ void __launch_bounds__(WARPS * 32, 4) glm_quant_direct_v5_kernel(QuantDirectArgs a) {
    LOOPY_PDL_ENTRY_IF(PDL);
    const uint32_t t = blockIdx.y;
    const uint32_t g = blockIdx.x * WARPS + (threadIdx.x >> 5);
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
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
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

template <int NOCT>
struct GlmGemm4Acc {
    float v[NOCT][4];
};

// Shared zero-SMEM 3/4-octet single-pass W4A8 K-loop for n_tok = 17..32 (NOCT = 3 for 17..24,
// NOCT = 4 for 25..32). Every weight uint4 is unpacked ONCE across all NOCT octets (-50% unpack
// ALU) and fed to NOCT independent MMA accumulators (eliminating 2-octet TC RAW stalls).
// Rolling weight prefetch + uint2 xhi[NOCT] + post-MMA gsum loads cut peak live registers to
// ~84 regs (STACK == 0 on both glm_gemm4_v5 and glm_gemm_intra_v5, 1-wave 16+ warps/SM!).
template <int NOCT, bool F16S, bool PDL>
__device__ __forceinline__ GlmGemm4Acc<NOCT> glm_gemm4_v5_kloop(
    const GemmArgs& a,
    uint32_t rt,
    uint32_t g0,
    uint32_t g1,
    uint32_t lane,
    bool live
) {
    static_assert(NOCT == 3 || NOCT == 4, "NOCT must be 3 or 4");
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

    const uint32_t tig = lane & 3u;
    const uint32_t grp = lane >> 2;
    const uint8_t* tp = a.tiles + (static_cast<uint64_t>(rt) * a.n_groups + g0) * kT;

    // Prefetch group g0 weights + scales BEFORE PDL entry (weights are immutable).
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

    GlmGemm4Acc<NOCT> acc;
    #pragma unroll
    for (int o = 0; o < NOCT; ++o) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc.v[o][i] = 0.0f;
        }
    }

    if (live) {
        const uint32_t oct_code_stride = 8u * a.code_stride;
        const uint32_t oct_gsum_stride = 8u * a.gsum_stride;
        const int8_t* codes_g = a.codes + (static_cast<uint64_t>(grp) * a.code_stride + g0 * 256u + tig * 64u);
        const int32_t* gsum_g = a.gsum + (static_cast<uint64_t>(2u * tig) * a.gsum_stride + g0);
        const bool all_inner_live = (a.n_tok >= static_cast<uint32_t>((NOCT - 1) * 8));

        #pragma unroll 1
        for (uint32_t g = g0; g < g1; ++g) {
            const bool more = (g + 1u) < g1;

            int32_t c[NOCT][4];
            #pragma unroll
            for (int o = 0; o < NOCT; ++o) {
                c[o][0] = 0;
                c[o][1] = 0;
                c[o][2] = 0;
                c[o][3] = 0;
            }

            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint4 wv = w[i];
                const uint32_t av0[4] = {
                    wv.x & 0x0F0F0F0Fu,
                    wv.y & 0x0F0F0F0Fu,
                    (wv.x >> 4) & 0x0F0F0F0Fu,
                    (wv.y >> 4) & 0x0F0F0F0Fu,
                };
                uint2 xhi[NOCT];
                #pragma unroll
                for (uint32_t o = 0u; o < static_cast<uint32_t>(NOCT); ++o) {
                    const bool fast_o = (o + 1u < static_cast<uint32_t>(NOCT)) && all_inner_live;
                    const uint4 x = (fast_o || (o * 8u + grp < a.n_tok))
                        ? loopy_ld_act(reinterpret_cast<const uint4*>(codes_g + o * oct_code_stride + i * 16u))
                        : make_uint4(0u, 0u, 0u, 0u);
                    xhi[o] = make_uint2(x.z, x.w);
                    mma_s8(c[o], av0, x.x, x.y);
                }
                const uint32_t av1[4] = {
                    wv.z & 0x0F0F0F0Fu,
                    wv.w & 0x0F0F0F0Fu,
                    (wv.z >> 4) & 0x0F0F0F0Fu,
                    (wv.w >> 4) & 0x0F0F0F0Fu,
                };
                // Rolling 1-group-ahead weight prefetch: w[i] is now dead and overwritten in place.
                if (more) {
                    w[i] = __ldg(reinterpret_cast<const uint4*>(tp + kT + lane * 64u) + i);
                }
                #pragma unroll
                for (uint32_t o = 0u; o < static_cast<uint32_t>(NOCT); ++o) {
                    mma_s8(c[o], av1, xhi[o].x, xhi[o].y);
                }
            }

            // Load gsum after MMAs (0 register overlap with xhi/av) and apply exact (-8*s) offset.
            int32_t sa[NOCT];
            int32_t sb[NOCT];
            #pragma unroll
            for (uint32_t o = 0u; o < static_cast<uint32_t>(NOCT); ++o) {
                const bool fast_o = (o + 1u < static_cast<uint32_t>(NOCT)) && all_inner_live;
                const uint32_t ta = o * 8u + 2u * tig;
                const int32_t* gp = gsum_g + o * oct_gsum_stride;
                sa[o] = (fast_o || ta < a.n_tok) ? loopy_ld_act(gp) : 0;
                sb[o] = (fast_o || ta + 1u < a.n_tok) ? loopy_ld_act(gp + a.gsum_stride) : 0;
            }
            #pragma unroll
            for (int o = 0; o < NOCT; ++o) {
                const int32_t s8a = 8 * sa[o];
                const int32_t s8b = 8 * sb[o];
                const float fa = static_cast<float>(sa[o]);
                const float fb = static_cast<float>(sb[o]);
                acc.v[o][0] = fmaf(gt.x, static_cast<float>(c[o][0] - s8a), fmaf(gt.y, fa, acc.v[o][0]));
                acc.v[o][1] = fmaf(gt.x, static_cast<float>(c[o][1] - s8b), fmaf(gt.y, fb, acc.v[o][1]));
                acc.v[o][2] = fmaf(gt.z, static_cast<float>(c[o][2] - s8a), fmaf(gt.w, fa, acc.v[o][2]));
                acc.v[o][3] = fmaf(gt.z, static_cast<float>(c[o][3] - s8b), fmaf(gt.w, fb, acc.v[o][3]));
            }

            tp += kT;
            codes_g += 256u;
            gsum_g += 1u;
            if (more) {
                gt = load_gt(tp, grp);
            }
        }
    }
    return acc;
}

// Zero-SMEM 3/4-octet single-pass external Split-K GEMM for qkvg/o/down at n_tok = 17..32.
// Grid: dim3(n_rt, k_split) (seg-major for L1 act reuse & contiguous writes), Block: 32 threads.
// Coalesced float4 warp-shuffle epilogue (STG.E.128, 64B aligned per token, 4x fewer stores/scales).
template <int NOCT, bool F16S = false, bool PDL = false>
__global__ void __launch_bounds__(32, 16) glm_gemm4_v5_kernel(GemmArgs a) {
    const uint32_t lane = threadIdx.x;
    const uint32_t rt = blockIdx.x;
    const uint32_t seg = blockIdx.y;
    const uint32_t g0 = static_cast<uint32_t>(static_cast<uint64_t>(seg) * a.n_groups / a.k_split);
    const uint32_t g1 = static_cast<uint32_t>(static_cast<uint64_t>(seg + 1u) * a.n_groups / a.k_split);
    const bool live = (rt < a.n_rt) && (g0 < g1);

    const GlmGemm4Acc<NOCT> acc = glm_gemm4_v5_kloop<NOCT, F16S, PDL>(a, rt, g0, g1, lane, live);
    if (!live) {
        return;
    }

    float* const out = a.out + seg * a.out_seg_stride;
    const uint32_t t_in_oct = lane >> 2;
    const uint32_t r4 = lane & 3u;
    const uint32_t base_src = ((r4 & 1u) << 4) + (t_in_oct >> 1);
    const bool is_hi = (r4 & 2u) != 0u;
    const bool is_odd = (t_in_oct & 1u) != 0u;
    #pragma unroll
    for (uint32_t o = 0u; o < static_cast<uint32_t>(NOCT); ++o) {
        const uint32_t tok = o * 8u + t_in_oct;
        const float sc = (tok < a.n_tok) ? loopy_ld_act(a.scale + tok) : 0.0f;
        float v[4];
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t src = base_src + j * 4u;
            const float s0 = __shfl_sync(0xFFFFFFFFu, acc.v[o][0], src);
            const float s1 = __shfl_sync(0xFFFFFFFFu, acc.v[o][1], src);
            const float s2 = __shfl_sync(0xFFFFFFFFu, acc.v[o][2], src);
            const float s3 = __shfl_sync(0xFFFFFFFFu, acc.v[o][3], src);
            const float slo = is_odd ? s1 : s0;
            const float shi = is_odd ? s3 : s2;
            v[j] = (is_hi ? shi : slo) * sc;
        }
        if (tok < a.n_tok) {
            *reinterpret_cast<float4*>(out + static_cast<uint64_t>(tok) * a.out_stride + rt * 16u + r4 * 4u) =
                make_float4(v[0], v[1], v[2], v[3]);
        }
    }
}

// Matching 3/4-octet single-pass Intra-CTA Split-K GEMM (WARPS_K = 4 | 6, y_seg = 1 externally)
// for n_tok = 17..32 when LOOPY_GLIMMER_INTRA_MAX_N=32. Uses the identical rolling-prefetch
// single-pass K-loop (~84 regs, STACK == 0) + exact 0..WARPS_K-1 SMEM epilogue reduction.
template <int NOCT, int WARPS_K, bool F16S = false, bool PDL = false>
__global__ void __launch_bounds__(WARPS_K * 32, WARPS_K == 4 ? 4 : 2) glm_gemm_intra_v5_kernel(GemmArgs a) {
    static_assert(WARPS_K == 4 || WARPS_K == 6, "WARPS_K must be 4 or 6");
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t tig = lane & 3u;
    const uint32_t grp = lane >> 2;
    const uint32_t rt = blockIdx.x;
    const uint32_t g0 = static_cast<uint32_t>(static_cast<uint64_t>(warp) * a.n_groups / static_cast<uint32_t>(WARPS_K));
    const uint32_t g1 = static_cast<uint32_t>(static_cast<uint64_t>(warp + 1u) * a.n_groups / static_cast<uint32_t>(WARPS_K));
    const bool live = (rt < a.n_rt) && (g0 < g1);

    const GlmGemm4Acc<NOCT> acc = glm_gemm4_v5_kloop<NOCT, F16S, PDL>(a, rt, g0, g1, lane, live);
    if (rt >= a.n_rt) {
        return;
    }

    __shared__ float sm[WARPS_K][NOCT * 8][16];
    #pragma unroll
    for (int o = 0; o < NOCT; ++o) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t tc = static_cast<uint32_t>(o) * 8u + 2u * tig + (i & 1);
            const uint32_t rr = grp + (i >= 2 ? 8u : 0u);
            sm[warp][tc][rr] = acc.v[o][i];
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

// 168/170-SM balanced unpiped (SMEM activations ONLY, <= 33 KB SMEM, rolling __ldg weight
// prefetch, 0-barrier direct epilogue) WARPS=16 GEMM for qkvg/o/down at n=17..64 (NOCT=4|6|8).
// Eliminates the 66/34/14 idle-SM quantization of legacy glm_gemm_tiled_kernel (104/136/156 CTAs)
// WITHOUT weight-SMEM cp.async staging overhead on short 4-13 group K-loops. STACK == 0.
template <int NOCT, bool F16S = false, bool PDL = false>
__global__ void __launch_bounds__(512, 1) glm_gemm_v5_other_unpiped_kernel(GemmArgs a) {
    static_assert(NOCT == 4 || NOCT == 6 || NOCT == 8, "NOCT must be 4, 6, or 8");
    constexpr uint32_t kWarps = 16u;
    constexpr uint32_t kHalf = (NOCT == 6) ? 3u : 4u;
    constexpr uint32_t kHalves = static_cast<uint32_t>(NOCT) / kHalf;
    constexpr uint32_t kT = F16S ? 2112u : kTile;
    constexpr uint32_t kSlab = GLM_TILED_SLAB(NOCT);
    constexpr uint32_t kTokPerLoad = kWarps * 2u;
    constexpr uint32_t kCopies = (8u * static_cast<uint32_t>(NOCT) + kTokPerLoad - 1u) / kTokPerLoad;
    constexpr uint32_t kSums = static_cast<uint32_t>(NOCT) * 2048u;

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

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t tig = lane & 3u;
    const uint32_t grp = lane >> 2;

    const uint32_t rb = blockIdx.x;
    const uint32_t seg = blockIdx.y;
    const uint32_t r0 = static_cast<uint32_t>(static_cast<uint64_t>(rb) * a.n_rt / gridDim.x);
    const uint32_t r1 = static_cast<uint32_t>(static_cast<uint64_t>(rb + 1u) * a.n_rt / gridDim.x);
    const uint32_t rt = r0 + warp;
    const uint32_t g0 = static_cast<uint32_t>(static_cast<uint64_t>(seg) * a.n_groups / a.k_split);
    const uint32_t g1 = static_cast<uint32_t>(static_cast<uint64_t>(seg + 1u) * a.n_groups / a.k_split);
    const bool live = (rt < r1) && (g0 < g1);

    const uint8_t* tp = a.tiles + (static_cast<uint64_t>(rt) * a.n_groups + g0) * kT;

    // Prefetch group g0 weights + scales BEFORE PDL entry (weights are immutable).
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
    if (g0 >= g1) {
        return;
    }

    const uint32_t ch = threadIdx.x & 15u;
    const uint32_t tl0 = threadIdx.x >> 4;
    const uint32_t dst0 = (tl0 >> 3) * 2048u + (tl0 & 7u) * 64u + ((ch & 3u) * 32u + (ch >> 2)) * 16u;
    const int8_t* src0 = a.codes + static_cast<uint64_t>(tl0) * a.code_stride + ch * 16u;
    const uint64_t src_step = static_cast<uint64_t>(a.code_stride) * kTokPerLoad;
    const bool sum_live = threadIdx.x < 8u * static_cast<uint32_t>(NOCT) && threadIdx.x < a.n_tok;

    #pragma unroll
    for (uint32_t b_i = 0u; b_i < 2u; ++b_i) {
        #pragma unroll
        for (uint32_t j = 0u; j < kCopies; ++j) {
            const uint32_t tok = tl0 + j * kTokPerLoad;
            if (tok < 8u * static_cast<uint32_t>(NOCT) && tok >= a.n_tok) {
                *reinterpret_cast<uint4*>(gsm + b_i * kSlab + dst0 + j * kTokPerLoad * 256u) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (threadIdx.x < 8u * static_cast<uint32_t>(NOCT) && !sum_live) {
            *reinterpret_cast<int32_t*>(gsm + b_i * kSlab + kSums + threadIdx.x * 4u) = 0;
        }
    }

    const auto fetch_act = [&](uint32_t g, uint32_t b) {
        uint8_t* const base_b = gsm + b * kSlab;
        #pragma unroll
        for (uint32_t j = 0u; j < kCopies; ++j) {
            const uint32_t tok = tl0 + j * kTokPerLoad;
            if (tok < 8u * static_cast<uint32_t>(NOCT) && tok < a.n_tok) {
                cp_async16(base_b + dst0 + j * kTokPerLoad * 256u, src0 + j * src_step + g * 256u);
            }
        }
        if (sum_live) {
            cp_async4(
                base_b + kSums + threadIdx.x * 4u,
                a.gsum + static_cast<uint64_t>(threadIdx.x) * a.gsum_stride + g);
        }
    };

    fetch_act(g0, 0u);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float acc[NOCT][4];
    #pragma unroll
    for (int o = 0; o < NOCT; ++o) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[o][i] = 0.0f;
        }
    }

    uint32_t b = 0u;
    #pragma unroll 1
    for (uint32_t g = g0; g < g1; ++g) {
        const bool more = (g + 1u) < g1;
        if (more) {
            fetch_act(g + 1u, b ^ 1u);
            cp_async_commit();
        }
        if (live) {
            const uint4* cb = reinterpret_cast<const uint4*>(gsm + b * kSlab);
            const int32_t* sums = reinterpret_cast<const int32_t*>(gsm + b * kSlab + kSums);
            if constexpr (NOCT == 8) {
                #pragma unroll
                for (uint32_t ob = 0u; ob < 8u; ob += 4u) {
                    if (ob * 8u < a.n_tok) {
                        const bool last_pass = (ob == 4u) || ((ob + 4u) * 8u >= a.n_tok);
                        int32_t c[4][4];
                        #pragma unroll
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            c[k][0] = 0;
                            c[k][1] = 0;
                            c[k][2] = 0;
                            c[k][3] = 0;
                        }
                        #pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            const uint4 wv = w[i];
                            const uint32_t av0[4] = {
                                wv.x & 0x0F0F0F0Fu,
                                wv.y & 0x0F0F0F0Fu,
                                (wv.x >> 4) & 0x0F0F0F0Fu,
                                (wv.y >> 4) & 0x0F0F0F0Fu,
                            };
                            uint2 xhi[4];
                            #pragma unroll
                            for (uint32_t k = 0u; k < 4u; ++k) {
                                const uint32_t oo = ob + k;
                                if (oo * 8u < a.n_tok) {
                                    const uint4 x = cb[(oo * 4u + i) * 32u + lane];
                                    xhi[k] = make_uint2(x.z, x.w);
                                    mma_s8(c[k], av0, x.x, x.y);
                                }
                            }
                            const uint32_t av1[4] = {
                                wv.z & 0x0F0F0F0Fu,
                                wv.w & 0x0F0F0F0Fu,
                                (wv.z >> 4) & 0x0F0F0F0Fu,
                                (wv.w >> 4) & 0x0F0F0F0Fu,
                            };
                            if (more && last_pass) {
                                w[i] = __ldg(reinterpret_cast<const uint4*>(tp + kT + lane * 64u) + i);
                            }
                            #pragma unroll
                            for (uint32_t k = 0u; k < 4u; ++k) {
                                const uint32_t oo = ob + k;
                                if (oo * 8u < a.n_tok) {
                                    mma_s8(c[k], av1, xhi[k].x, xhi[k].y);
                                }
                            }
                        }
                        #pragma unroll
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            const uint32_t oo = ob + k;
                            if (oo * 8u < a.n_tok) {
                                const int32_t sa = sums[oo * 8u + 2u * tig];
                                const int32_t sb = sums[oo * 8u + 2u * tig + 1u];
                                const int32_t s8a = 8 * sa;
                                const int32_t s8b = 8 * sb;
                                const float fa = static_cast<float>(sa);
                                const float fb = static_cast<float>(sb);
                                acc[oo][0] = fmaf(gt.x, static_cast<float>(c[k][0] - s8a), fmaf(gt.y, fa, acc[oo][0]));
                                acc[oo][1] = fmaf(gt.x, static_cast<float>(c[k][1] - s8b), fmaf(gt.y, fb, acc[oo][1]));
                                acc[oo][2] = fmaf(gt.z, static_cast<float>(c[k][2] - s8a), fmaf(gt.w, fa, acc[oo][2]));
                                acc[oo][3] = fmaf(gt.z, static_cast<float>(c[k][3] - s8b), fmaf(gt.w, fb, acc[oo][3]));
                            }
                        }
                    }
                }
            } else {
                const uint4* const wp_next = reinterpret_cast<const uint4*>(tp + kT + lane * 64u);
                int32_t c[NOCT][4];
                #pragma unroll
                for (uint32_t o = 0u; o < static_cast<uint32_t>(NOCT); ++o) {
                    const bool live_o = (o * 8u) < a.n_tok;
                    const int32_t sa = live_o ? sums[o * 8u + 2u * tig] : 0;
                    const int32_t sb = live_o ? sums[o * 8u + 2u * tig + 1u] : 0;
                    c[o][0] = -8 * sa;
                    c[o][1] = -8 * sb;
                    c[o][2] = -8 * sa;
                    c[o][3] = -8 * sb;
                }
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint4 wv = w[i];
                    const uint32_t av0[4] = {
                        wv.x & 0x0F0F0F0Fu,
                        wv.y & 0x0F0F0F0Fu,
                        (wv.x >> 4) & 0x0F0F0F0Fu,
                        (wv.y >> 4) & 0x0F0F0F0Fu,
                    };
                    const uint32_t av1[4] = {
                        wv.z & 0x0F0F0F0Fu,
                        wv.w & 0x0F0F0F0Fu,
                        (wv.z >> 4) & 0x0F0F0F0Fu,
                        (wv.w >> 4) & 0x0F0F0F0Fu,
                    };
                    if (more) {
                        w[i] = __ldg(wp_next + i);
                    }
                    #pragma unroll
                    for (uint32_t h = 0u; h < kHalves; ++h) {
                        const uint32_t ob = h * kHalf;
                        if (ob * 8u < a.n_tok) {
                            uint2 xhi[kHalf];
                            #pragma unroll
                            for (uint32_t k = 0u; k < kHalf; ++k) {
                                const uint32_t oo = ob + k;
                                if (oo * 8u < a.n_tok) {
                                    const uint4 x = cb[(oo * 4u + i) * 32u + lane];
                                    xhi[k] = make_uint2(x.z, x.w);
                                    mma_s8(c[oo], av0, x.x, x.y);
                                }
                            }
                            #pragma unroll
                            for (uint32_t k = 0u; k < kHalf; ++k) {
                                const uint32_t oo = ob + k;
                                if (oo * 8u < a.n_tok) {
                                    mma_s8(c[oo], av1, xhi[k].x, xhi[k].y);
                                }
                            }
                        }
                    }
                }
                #pragma unroll
                for (uint32_t o = 0u; o < static_cast<uint32_t>(NOCT); ++o) {
                    if (o * 8u < a.n_tok) {
                        const float fa = static_cast<float>(sums[o * 8u + 2u * tig]);
                        const float fb = static_cast<float>(sums[o * 8u + 2u * tig + 1u]);
                        acc[o][0] = fmaf(gt.x, static_cast<float>(c[o][0]), fmaf(gt.y, fa, acc[o][0]));
                        acc[o][1] = fmaf(gt.x, static_cast<float>(c[o][1]), fmaf(gt.y, fb, acc[o][1]));
                        acc[o][2] = fmaf(gt.z, static_cast<float>(c[o][2]), fmaf(gt.w, fa, acc[o][2]));
                        acc[o][3] = fmaf(gt.z, static_cast<float>(c[o][3]), fmaf(gt.w, fb, acc[o][3]));
                    }
                }
            }
            tp += kT;
            if (more) {
                gt = load_gt(tp, grp);
            }
        }
        if (more) {
            cp_async_wait<0>();
            __syncthreads();
        }
        b ^= 1u;
    }

    if (!live) {
        return;
    }
    float* const out_seg = a.out + seg * a.out_seg_stride;
    #pragma unroll
    for (uint32_t o = 0u; o < static_cast<uint32_t>(NOCT); ++o) {
        if (o * 8u < a.n_tok) {
            const uint32_t ta = o * 8u + 2u * tig;
            const uint32_t tb = ta + 1u;
            const float sa = ta < a.n_tok ? loopy_ld_act(a.scale + ta) : 0.0f;
            const float sb = tb < a.n_tok ? loopy_ld_act(a.scale + tb) : 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t tok = (i & 1) ? tb : ta;
                if (tok < a.n_tok) {
                    const uint32_t row = rt * 16u + grp + (i >= 2 ? 8u : 0u);
                    out_seg[static_cast<uint64_t>(tok) * a.out_stride + row] = acc[o][i] * ((i & 1) ? sb : sa);
                }
            }
        }
    }
}
