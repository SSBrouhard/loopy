#pragma once

// Wave 5 target W4A8 GEMM + vec_reg + quant_direct optimizations for Muse Glimmer 1.5 30B
// (RTX 5090 / sm_120, 170 SMs):
//   1. glm_gemm_smem_intra_kernel: SMEM-staged intra-CTA Split-K GEMM for n = 17..64
//      (qkvg, o, down) with external k_split = 1, 2-octet (16-token) double-buffered cp.async
//      activation staging per K-partition, in-place rolling weight prefetch (0 extra regs,
//      STACK == 0), and exact deterministic 0..WARPS_K-1 SMEM epilogue reduction (0-ULP
//      bit-exact across T001..R064..T300 and WikiText-2 PPL 9.00165).
//   2. glm_gemm_gu_v5_kernel: 170-SM wave-balanced fused Gate+Up SwiGLU GEMM for n = 17..64
//      with native NOCT = 4/6/8, WARPS = 4 (624 CTAs) or WARPS = 8 (312 CTAs, 2 CTAs/SM),
//      supporting both 2-stage cp.async weight+act pipelining (PIPE=true) and rolling
//      zero-register weight prefetch (PIPE=false, STACK == 0).
//   3. glm_vec_reg_v5_kernel: overlapped weight/res/raw loads, SEG1 fast path (no split loop),
//      and 3-barrier (vs 6-barrier) 0-ULP bit-exact reductions.
//   4. glm_quant_direct_v5_kernel: configurable WARPS (4 or 8) for wave-balanced quant_gu.

__device__ __forceinline__ void cp_async16_z(void* dst, const void* src, uint32_t src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr(dst)), "l"(src), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void cp_async4_z(void* dst, const void* src, uint32_t src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
        :: "r"(smem_addr(dst)), "l"(src), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void cp_async_commit_mem() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait0_mem() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

// Per K-partition ping-pong sub-slab size: 2 stages x (2 octets * 2048 B codes + 16 * 4 B gsums).
#define GLM_SMEM_INTRA_SUBSLAB 4160u
#define GLM_SMEM_INTRA_BYTES(wk) (static_cast<uint32_t>(wk) * 2u * GLM_SMEM_INTRA_SUBSLAB)

// SMEM-staged Intra-CTA Split-K G256 GEMM for n_tok <= 64 (NOCT = 4, 6, 8) with external split=1.
// Each CTA owns WARPS_N row-tiles (1 or 2) across WARPS_K contiguous K-partitions.
// Each K-partition owns a private 2-stage 2-octet (4160 B x 2 = 8320 B) SMEM ping-pong slab
// shared across its WARPS_N row-tile warps via __syncwarp() (WN=1) or named bar.sync (WN=2),
// so different K-partitions never block each other inside the K-loop. On the last octet-pair
// of each group, wn_reg[0..3] are overwritten in-place via __ldg for g+1 (0 extra weight regs).
template <int NOCT, int WARPS_N, int WARPS_K, bool F16S = false, bool PDL = false>
__global__ void __launch_bounds__(WARPS_N * WARPS_K * 32, (WARPS_N * WARPS_K <= 8) ? 2 : 1)
glm_gemm_smem_intra_kernel(GemmArgs a) {
    static_assert(NOCT == 4 || NOCT == 6 || NOCT == 8, "NOCT must be 4, 6, or 8");
    static_assert(WARPS_N == 1 || WARPS_N == 2, "WARPS_N must be 1 or 2");
    static_assert(
        static_cast<uint32_t>(WARPS_N) * static_cast<uint32_t>(WARPS_K) * static_cast<uint32_t>(NOCT) * 8u * 16u * 4u
            <= GLM_SMEM_INTRA_BYTES(WARPS_K),
        "epilogue reduction buffer must fit inside ping-pong SMEM");

    constexpr uint32_t kT = F16S ? 2112u : kTile;
    constexpr uint32_t kSubSlab = GLM_SMEM_INTRA_SUBSLAB;
    constexpr uint32_t kTokPerLoad = static_cast<uint32_t>(WARPS_N) * 2u;
    constexpr uint32_t kCopies = 16u / kTokPerLoad;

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
    const uint32_t kw = warp / static_cast<uint32_t>(WARPS_N);
    const uint32_t wn = warp - kw * static_cast<uint32_t>(WARPS_N);
    const uint32_t rt = blockIdx.x * static_cast<uint32_t>(WARPS_N) + wn;
    const uint32_t g0 = static_cast<uint32_t>(static_cast<uint64_t>(kw) * a.n_groups / static_cast<uint32_t>(WARPS_K));
    const uint32_t g1 = static_cast<uint32_t>(static_cast<uint64_t>(kw + 1u) * a.n_groups / static_cast<uint32_t>(WARPS_K));
    const bool k_live = g0 < g1;
    const bool live = (rt < a.n_rt) && k_live;
    const uint8_t* tp = a.tiles + (static_cast<uint64_t>(rt) * a.n_groups + g0) * kT;

    // First weight tile prefetched before PDL entry (weights are immutable).
    uint4 wn_reg[4];
    float4 gt = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        wn_reg[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (live) {
        const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            wn_reg[i] = __ldg(wp + i);
        }
        gt = load_gt(tp, grp);
    }
    LOOPY_PDL_ENTRY_IF(PDL);

    float acc[NOCT][4];
    #pragma unroll
    for (int o = 0; o < NOCT; ++o) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[o][i] = 0.0f;
        }
    }

    uint8_t* const part_smem = gsm + kw * (2u * kSubSlab);
    const uint32_t part_tid = wn * 32u + lane;
    const uint32_t ch = part_tid & 15u;
    const uint32_t tl0 = part_tid >> 4;

    const auto fetch_sub = [&](uint32_t g, uint32_t tok_base, uint32_t sb) {
        uint8_t* const dst_base = part_smem + sb * kSubSlab;
        #pragma unroll
        for (uint32_t j = 0u; j < kCopies; ++j) {
            const uint32_t tl = tl0 + j * kTokPerLoad;
            const uint32_t tok = tok_base + tl;
            const uint32_t dst = (tl >> 3) * 2048u + (tl & 7u) * 64u + ((ch & 3u) * 32u + (ch >> 2)) * 16u;
            const bool ok = tok < a.n_tok;
            const int8_t* src = ok
                ? (a.codes + static_cast<uint64_t>(tok) * a.code_stride + g * 256u + ch * 16u)
                : a.codes;
            cp_async16_z(dst_base + dst, src, ok ? 16u : 0u);
        }
        if (part_tid < 16u) {
            const uint32_t tok = tok_base + part_tid;
            const bool ok = tok < a.n_tok;
            const int32_t* ssrc = ok
                ? (a.gsum + static_cast<uint64_t>(tok) * a.gsum_stride + g)
                : a.gsum;
            cp_async4_z(dst_base + 4096u + part_tid * 4u, ssrc, ok ? 4u : 0u);
        }
    };

    const auto sync_part = [&]() {
        if constexpr (WARPS_N == 1) {
            __syncwarp();
        } else {
            asm volatile("bar.sync %0, %1;\n" :: "r"(kw + 1u), "n"(WARPS_N * 32) : "memory");
        }
    };

    if (k_live) {
        fetch_sub(g0, 0u, 0u);
        cp_async_commit_mem();
        cp_async_wait0_mem();
        sync_part();

        uint32_t sb = 0u;
        for (uint32_t g = g0; g < g1; ++g) {
            const bool more_g = (g + 1u) < g1;
            const uint8_t* const np = tp + kT;
            const uint4* const wp_next = reinterpret_cast<const uint4*>(np + lane * 64u);
            #pragma unroll
            for (uint32_t p = 0u; p < static_cast<uint32_t>(NOCT / 2); ++p) {
                const uint32_t tg0 = p * 2u;
                const bool is_last_p = (p + 1u == static_cast<uint32_t>(NOCT / 2));
                const bool has_next = !is_last_p || more_g;
                if (has_next) {
                    const uint32_t g_next = is_last_p ? (g + 1u) : g;
                    const uint32_t tok_next = is_last_p ? 0u : ((p + 1u) * 16u);
                    fetch_sub(g_next, tok_next, sb ^ 1u);
                    cp_async_commit_mem();
                }
                if (live) {
                    const bool live_pair = (tg0 * 8u) < a.n_tok;
                    const bool reload_w = is_last_p && more_g;
                    if (live_pair) {
                        const uint4* cb = reinterpret_cast<const uint4*>(part_smem + sb * kSubSlab);
                        const int32_t* sums = reinterpret_cast<const int32_t*>(part_smem + sb * kSubSlab + 4096u);
                        const bool has1 = (tg0 + 1u) * 8u < a.n_tok;
                        const int32_t sa0 = sums[2u * tig];
                        const int32_t sb0 = sums[2u * tig + 1u];
                        const int32_t sa1 = has1 ? sums[8u + 2u * tig] : 0;
                        const int32_t sb1 = has1 ? sums[8u + 2u * tig + 1u] : 0;
                        int32_t c0[4] = {-8 * sa0, -8 * sb0, -8 * sa0, -8 * sb0};
                        int32_t c1[4] = {-8 * sa1, -8 * sb1, -8 * sa1, -8 * sb1};
                        #pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            const uint4 wv = wn_reg[i];
                            const uint4 x0 = cb[i * 32u + lane];
                            const uint4 x1 = has1 ? cb[(4u + i) * 32u + lane] : make_uint4(0u, 0u, 0u, 0u);
                            if (reload_w) {
                                wn_reg[i] = __ldg(wp_next + i);
                            }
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
                    } else if (reload_w) {
                        #pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            wn_reg[i] = __ldg(wp_next + i);
                        }
                    }
                    if (reload_w) {
                        gt = load_gt(np, grp);
                    }
                }
                if (has_next) {
                    cp_async_wait0_mem();
                    sync_part();
                    sb ^= 1u;
                }
            }
            tp = np;
        }
    }

    // Reuse ping-pong SMEM for deterministic 0..WARPS_K-1 epilogue reduction.
    __syncthreads();
    float* sm = reinterpret_cast<float*>(gsm);
    constexpr uint32_t kMaxT = static_cast<uint32_t>(NOCT) * 8u;
    if (rt < a.n_rt) {
        const uint32_t slot_w = wn * static_cast<uint32_t>(WARPS_K) + kw;
        #pragma unroll
        for (int o = 0; o < NOCT; ++o) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t tc = static_cast<uint32_t>(o) * 8u + 2u * tig + (i & 1);
                const uint32_t rr = grp + (i >= 2 ? 8u : 0u);
                sm[(slot_w * kMaxT + tc) * 16u + rr] = acc[o][i];
            }
        }
    }
    __syncthreads();

    const uint32_t total = a.n_tok * 16u;
    constexpr uint32_t kThreads = static_cast<uint32_t>(WARPS_N * WARPS_K) * 32u;
    #pragma unroll
    for (uint32_t wni = 0u; wni < static_cast<uint32_t>(WARPS_N); ++wni) {
        const uint32_t rt_out = blockIdx.x * static_cast<uint32_t>(WARPS_N) + wni;
        if (rt_out < a.n_rt) {
            const uint32_t base_w = wni * static_cast<uint32_t>(WARPS_K);
            for (uint32_t idx = threadIdx.x; idx < total; idx += kThreads) {
                const uint32_t tc = idx >> 4;
                const uint32_t rr = idx & 15u;
                const float sc = loopy_ld_act(a.scale + tc);
                // Disable FMA contraction so each partition rounds identically to external split-K + ld_parts.
                float sum = __fmul_rn(sm[(base_w * kMaxT + tc) * 16u + rr], sc);
                #pragma unroll
                for (int w_i = 1; w_i < WARPS_K; ++w_i) {
                    sum = __fadd_rn(sum, __fmul_rn(sm[((base_w + static_cast<uint32_t>(w_i)) * kMaxT + tc) * 16u + rr], sc));
                }
                a.out[static_cast<uint64_t>(tc) * a.out_stride + rt_out * 16u + rr] = sum;
            }
        }
    }
}

// Wave-balanced fused Gate+Up SwiGLU G256 GEMM for n_tok = 17..64 (NOCT = 4, 6, 8; k_split = 1).
// Eliminates the 156/170 idle-SM gap at R032 and the 312/170 1-CTA/SM 2-wave cliff at R048/R064:
//   - WARPS = 4 (2 pair-tiles/CTA -> 624 CTAs) with PIPE = true: 2-stage cp.async weight+act
//     double-buffering (32/40/48.5 KB SMEM -> 3/2/2 CTAs/SM, 0 extra weight regs, STACK == 0).
//   - WARPS = 4/8 with PIPE = false: 2-stage cp.async activation slab (16/24/32.5 KB SMEM) +
//     in-place rolling __ldg weight prefetch on the last octet-pair (0 extra weight regs, 2-4 CTAs/SM).
template <int NOCT, int WARPS, bool PIPE, bool F16S = false, bool PDL = false>
__global__ void __launch_bounds__(
    WARPS * 32,
    WARPS <= 4 ? ((PIPE && NOCT >= 6) ? 2 : 3) : ((!PIPE || NOCT == 4) ? 2 : 1))
glm_gemm_gu_v5_kernel(GemmArgs a) {
    static_assert(NOCT == 4 || NOCT == 6 || NOCT == 8, "NOCT must be 4, 6, or 8");
    static_assert(WARPS == 4 || WARPS == 8, "WARPS must be 4 or 8");
    static_assert(
        static_cast<uint32_t>(WARPS / 2) * static_cast<uint32_t>(NOCT) * 512u <= 2u * GLM_TILED_SLAB(NOCT),
        "SwiGLU gate staging buffer must fit inside activation SMEM");

    constexpr uint32_t kT = F16S ? 2112u : kTile;
    constexpr uint32_t kSlab = PIPE ? GLM_TILED_PIPE_SLAB(NOCT, WARPS) : GLM_TILED_SLAB(NOCT);
    constexpr uint32_t kTokPerLoad = static_cast<uint32_t>(WARPS) * 2u;
    constexpr uint32_t kCopies = (8u * static_cast<uint32_t>(NOCT)) / kTokPerLoad;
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
    const uint32_t half_rt = a.n_rt >> 1;
    constexpr uint32_t kPairsPerCta = static_cast<uint32_t>(WARPS / 2);
    const uint32_t n_pair_blocks = (half_rt + kPairsPerCta - 1u) / kPairsPerCta;

    // Pre-PDL weight prefetch for first persistent tile (immutable weights only).
    uint4 wn[4];
    float4 gn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        wn[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    if constexpr (!PIPE) {
        const uint32_t pair0 = blockIdx.x * kPairsPerCta + (warp >> 1);
        if (pair0 < half_rt && a.n_groups > 0u) {
            const uint32_t rt0 = pair0 + (warp & 1u) * half_rt;
            const uint8_t* tp_init = a.tiles + static_cast<uint64_t>(rt0) * a.n_groups * kT;
            const uint4* wp = reinterpret_cast<const uint4*>(tp_init + lane * 64u);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                wn[i] = __ldg(wp + i);
            }
            gn = load_gt(tp_init, grp);
        }
    }
    LOOPY_PDL_ENTRY_IF(PDL);
    if (a.n_groups == 0u) {
        return;
    }

    const uint32_t ch = threadIdx.x & 15u;
    const uint32_t tl0 = threadIdx.x >> 4;
    const uint32_t dst0 = (tl0 >> 3) * 2048u + (tl0 & 7u) * 64u + ((ch & 3u) * 32u + (ch >> 2)) * 16u;
    const bool sum_slot = threadIdx.x < 8u * static_cast<uint32_t>(NOCT);
    const bool sum_live = sum_slot && (threadIdx.x < a.n_tok);

    const auto wbuf = [&](uint32_t b) {
        return gsm + b * kSlab + GLM_TILED_SLAB(NOCT) + warp * 2048u;
    };

    for (uint32_t blk = blockIdx.x; blk < n_pair_blocks; blk += gridDim.x) {
        const uint32_t pair = blk * kPairsPerCta + (warp >> 1);
        const uint32_t rt = pair + (warp & 1u) * half_rt;
        const bool live = pair < half_rt;
        const uint8_t* const tp0 = a.tiles + static_cast<uint64_t>(rt) * a.n_groups * kT;
        const uint8_t* tp = tp0;

        if (blk != blockIdx.x) {
            // Ensure previous persistent tile's SwiGLU gate reads from gsm have finished.
            __syncthreads();
            if constexpr (!PIPE) {
                if (live) {
                    const uint4* wp = reinterpret_cast<const uint4*>(tp0 + lane * 64u);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        wn[i] = __ldg(wp + i);
                    }
                    gn = load_gt(tp0, grp);
                }
            }
        }

        const auto fetch = [&](uint32_t g, uint32_t b) {
            uint8_t* const base_b = gsm + b * kSlab;
            #pragma unroll
            for (uint32_t j = 0u; j < kCopies; ++j) {
                const uint32_t tok = tl0 + j * kTokPerLoad;
                const bool ok = tok < a.n_tok;
                const int8_t* src = ok
                    ? (a.codes + static_cast<uint64_t>(tok) * a.code_stride + g * 256u + ch * 16u)
                    : a.codes;
                cp_async16_z(base_b + dst0 + j * kTokPerLoad * 256u, src, ok ? 16u : 0u);
            }
            if constexpr (PIPE) {
                if (live) {
                    const uint8_t* src = tp0 + static_cast<uint64_t>(g) * kT;
                    uint8_t* dst = wbuf(b);
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const uint32_t off = j * 512u + lane * 16u;
                        cp_async16(dst + off, src + off);
                    }
                }
            }
            if (sum_slot) {
                const int32_t* ssrc = sum_live
                    ? (a.gsum + static_cast<uint64_t>(threadIdx.x) * a.gsum_stride + g)
                    : a.gsum;
                cp_async4_z(base_b + kSums + threadIdx.x * 4u, ssrc, sum_live ? 4u : 0u);
            }
        };

        fetch(0u, 0u);
        cp_async_commit_mem();
        cp_async_wait0_mem();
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
        for (uint32_t g = 0u; g < a.n_groups; ++g) {
            const bool more = (g + 1u) < a.n_groups;
            float4 gt;
            if constexpr (PIPE) {
                if (live) {
                    const uint4* wp = reinterpret_cast<const uint4*>(wbuf(b) + lane * 64u);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        wn[i] = wp[i];
                    }
                    gt = load_gt(tp0 + static_cast<uint64_t>(g) * kT, grp);
                } else {
                    gt = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            } else {
                gt = gn;
            }
            if (more) {
                fetch(g + 1u, b ^ 1u);
                cp_async_commit_mem();
            }
            if (live) {
                const uint4* cb = reinterpret_cast<const uint4*>(gsm + b * kSlab);
                const int32_t* sums = reinterpret_cast<const int32_t*>(gsm + b * kSlab + kSums);
                const uint8_t* const np = tp + kT;
                const uint4* const wp_next = reinterpret_cast<const uint4*>(np + lane * 64u);
                #pragma unroll
                for (uint32_t o = 0u; o < static_cast<uint32_t>(NOCT); o += 2u) {
                    const bool is_last_o = (o + 2u == static_cast<uint32_t>(NOCT));
                    const bool reload_w = (!PIPE) && is_last_o && more;
                    const bool live_pair = (o * 8u) < a.n_tok;
                    if (live_pair) {
                        const bool has1 = ((o + 1u) * 8u) < a.n_tok;
                        const int32_t sa0 = sums[o * 8u + 2u * tig];
                        const int32_t sb0 = sums[o * 8u + 2u * tig + 1u];
                        const int32_t sa1 = has1 ? sums[o * 8u + 8u + 2u * tig] : 0;
                        const int32_t sb1 = has1 ? sums[o * 8u + 8u + 2u * tig + 1u] : 0;
                        int32_t c0[4] = {-8 * sa0, -8 * sb0, -8 * sa0, -8 * sb0};
                        int32_t c1[4] = {-8 * sa1, -8 * sb1, -8 * sa1, -8 * sb1};
                        #pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            const uint4 wv = wn[i];
                            const uint4 x0 = cb[(o * 4u + i) * 32u + lane];
                            const uint4 x1 = has1 ? cb[(o * 4u + 4u + i) * 32u + lane] : make_uint4(0u, 0u, 0u, 0u);
                            if constexpr (!PIPE) {
                                if (reload_w) {
                                    wn[i] = __ldg(wp_next + i);
                                }
                            }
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
                    } else if constexpr (!PIPE) {
                        if (reload_w) {
                            #pragma unroll
                            for (uint32_t i = 0u; i < 4u; ++i) {
                                wn[i] = __ldg(wp_next + i);
                            }
                        }
                    }
                    if constexpr (!PIPE) {
                        if (reload_w) {
                            gn = load_gt(np, grp);
                        }
                    }
                }
                if constexpr (!PIPE) {
                    tp = np;
                }
            }
            if (more) {
                cp_async_wait0_mem();
                __syncthreads();
            }
            b ^= 1u;
        }

        // Fused SwiGLU + half-warp amax epilogue (0-ULP bit-exact with glm_gemm_tiled_kernel).
        __syncthreads();
        float* gates = reinterpret_cast<float*>(gsm) + (warp >> 1) * static_cast<uint32_t>(NOCT) * 128u + lane * 4u;
        if (live && !(warp & 1u)) {
            #pragma unroll
            for (int o = 0; o < NOCT; ++o) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    gates[o * 128 + i] = acc[o][i];
                }
            }
        }
        __syncthreads();
        if (live && (warp & 1u)) {
            const uint32_t out_cols = a.out_stride >> 1;
            #pragma unroll
            for (int o = 0; o < NOCT; ++o) {
                const uint32_t ta = static_cast<uint32_t>(o) * 8u + 2u * tig;
                const uint32_t tb = ta + 1u;
                const float sa = ta < a.n_tok ? loopy_ld_act(a.scale + ta) : 0.0f;
                const float sb = tb < a.n_tok ? loopy_ld_act(a.scale + tb) : 0.0f;
                float ma = 0.0f;
                float mb = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t tok = (i & 1) ? tb : ta;
                    if (tok >= a.n_tok) continue;
                    const uint32_t row = pair * 16u + grp + (i >= 2 ? 8u : 0u);
                    const float sc = (i & 1) ? sb : sa;
                    const float gate = gates[o * 128 + i] * sc;
                    const float v = gate * sigmoidf(gate) * (acc[o][i] * sc);
                    a.out[static_cast<uint64_t>(tok) * out_cols + row] = v;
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
    }
}

// Single-barrier deterministic block sum (0-ULP identical sequential warp order to block_sum).
__device__ __forceinline__ float block_sum_1bar(float v, float* red, uint32_t nw) {
    v = warp_sum(v);
    if ((threadIdx.x & 31u) == 0u) {
        red[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    float s = red[0];
    for (uint32_t w = 1u; w < nw; ++w) {
        s += red[w];
    }
    return s;
}

// Single-barrier block max (0-ULP identical to block_max for non-negative finite inputs).
__device__ __forceinline__ float block_max_1bar(float v, float* red, uint32_t nw) {
    v = warp_max(v);
    const uint32_t lane = threadIdx.x & 31u;
    if (lane == 0u) {
        red[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    const float m = lane < nw ? red[lane] : -INFINITY;
    return warp_max(m);
}

// Overlapped, 3-barrier (vs 6-barrier) register-resident vec_reg kernel for k <= 8192.
// Prefetches immutable norm weights before PDL entry, issues raw + res loads together before
// the first reduction, specializes SEG1 (raw_seg == 1), and uses separate red0/red1/red2 arrays
// to eliminate half of all __syncthreads() barriers while preserving 0-ULP bit-exactness.
template <bool PDL = false, bool SEG1 = true>
__global__ void __launch_bounds__(1024) glm_vec_reg_v5_kernel(VecArgs a) {
    __shared__ float red0[32];
    __shared__ float red1[32];
    __shared__ float red2[32];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t nw = blockDim.x >> 5;
    const uint32_t e0 = warp * 256u + lane * 8u;
    const bool post = a.raw != nullptr && a.post_gamma != nullptr;

    // Immutable weights prefetched before PDL entry.
    float pg[8];
    float gm[8];
    if (post) {
        ld8_w(a.post_gamma + e0, pg);
    }
    if (a.gamma != nullptr) {
        ld8_w(a.gamma + e0, gm);
    }

    LOOPY_PDL_ENTRY_IF(PDL);
    const uint32_t t = blockIdx.x;
    if (threadIdx.x == 0u && a.amax_reset != nullptr) {
        a.amax_reset[t] = 0u;
    }
    if (threadIdx.x == 0u && a.head_best_reset != nullptr) {
        a.head_best_reset[t] = 0ull;
    }

    // Issue both raw and res global loads up front so they overlap in flight.
    float r[8];
    if (a.raw != nullptr) {
        const uint64_t ridx = static_cast<uint64_t>(t) * a.raw_stride + e0;
        if constexpr (SEG1) {
            ld8_act(a.raw + ridx, r);
        } else {
            ld8_parts(a.raw, a.raw_seg_stride, a.raw_seg, ridx, r);
        }
    }
    float v[8];
    if (a.res != nullptr) {
        ld8_act(a.res + static_cast<uint64_t>(t) * a.k + e0, v);
    } else {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) v[j] = 0.0f;
    }

    const float kf = static_cast<float>(a.k);
    if (post) {
        float ss = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            ss += r[j] * r[j];
        }
        ss = block_sum_1bar(ss, red0, nw);
        const float inv_raw = 1.0f / sqrtf(ss / kf + a.post_eps);
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            v[j] = v[j] + r[j] * inv_raw * pg[j];
        }
    } else if (a.raw != nullptr) {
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

    if (a.gamma != nullptr) {
        float ss = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            ss += v[j] * v[j];
        }
        ss = block_sum_1bar(ss, red1, nw);
        const float inv_v = 1.0f / sqrtf(ss / kf + a.eps);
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
    amax = block_max_1bar(amax, red2, nw);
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

// Configurable-WARPS (4 warps = 128 threads) quant_direct variant for smoother 170-SM waves on quant_gu.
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
    ld8_act(a.x + static_cast<uint64_t>(t) * a.k + g * 256u + lane * 8u, v);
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
