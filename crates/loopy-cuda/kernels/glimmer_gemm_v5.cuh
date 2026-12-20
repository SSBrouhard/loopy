#pragma once

// Wave 5.1 target W4A8 GEMM + vec_reg + quant_direct optimizations for Muse Glimmer 1.5 30B
// (RTX 5090 / sm_120, 170 SMs, 99 KB = 101,376 B opt-in SMEM):
//   1. glm_gemm_v5_w16_kernel<NOCT, GU, PIPE, F16S, PDL>:
//      - Keeps WARPS = 16 (up to 16 row-tiles sharing ONE double-buffered cp.async SMEM
//        activation slab — optimal L2 reuse proven on RTX 5090).
//      - 170-SM wave-balanced grid: distributes row-tiles / gate-up pairs evenly across
//        170 CTAs (gu: 58x8 + 112x7 = 1248 pairs) and 168 CTAs (down: 28x6, qkvg: 42x4, o: 42x4),
//        eliminating the 14/34/66 idle-SM gaps and the 312/170 2-wave cliff in one single wave.
//      - Native NOCT = 4 (n=17..32), 6 (n=33..48), 8 (n=49..64).
//      - PIPE = true (2-stage cp.async weight+act double-buffering, 82/90.5/98.8 KB <= 99 KB):
//        swizzled zero-bank-conflict weight SMEM layout (i*512 + (lane^(i<<1))*16) read 1 uint4
//        at a time directly from SMEM -> frees 12+ regs so WARPS=16 NOCT=8 compiles STACK == 0!
//      - PIPE = false: 2-stage activation SMEM + in-place rolling __ldg weight prefetch on the
//        last octet-pair (0 extra wn_next regs, STACK == 0).
//      - Coalesced float4 SMEM-transposed epilogue (replaces 80 KB-strided scalar 4-byte stores)
//        + CTA-level SMEM amax reduction + filtered atomicMax (cuts 1,248 -> ~5 atomics/token).
//      - 0-ULP bit-exact across T001..R064..T300, Int8/Int16, F16S=0/1, PDL=0/1, MiniGlimmerSpec.
//   2. glm_vec_reg_v5_kernel (opt-in, zero-spill fixed by loading gamma after post-norm).
//   3. glm_quant_direct_v5_kernel (opt-in WARPS=4 wave-balanced quant_gu).

#define GLM_V5_GU_EPILOGUE_SMEM(noct) (8u * static_cast<uint32_t>(noct) * 512u + 4096u + 256u)

template <int NOCT, bool GU, bool PIPE, bool F16S = false, bool PDL = false>
__global__ void __launch_bounds__(512, 1) glm_gemm_v5_w16_kernel(GemmArgs a) {
    static_assert(NOCT == 4 || NOCT == 6 || NOCT == 8, "NOCT must be 4, 6, or 8");
    constexpr uint32_t kWarps = 16u;
    constexpr uint32_t kT = F16S ? 2112u : kTile;
    constexpr uint32_t kSlab = PIPE ? GLM_TILED_PIPE_SLAB(NOCT, kWarps) : GLM_TILED_SLAB(NOCT);
    constexpr uint32_t kTokPerLoad = kWarps * 2u;  // 32 tokens per load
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
    const uint8_t* tp = tp0;

    uint4 wn[4];
    float4 gn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (!PIPE) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            wn[i] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (live) {
            const uint4* wp = reinterpret_cast<const uint4*>(tp + lane * 64u);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                wn[i] = __ldg(wp + i);
            }
            gn = load_gt(tp, grp);
        }
    }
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

    // Zero-fill padding token slots past a.n_tok once per stage (identical to glm_gemm_tiled_kernel).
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

    // Swizzled zero-bank-conflict weight staging:
    // Global offset j*512 + lane*16 belongs to consumer (cons_lane = j*8 + (lane>>2), i = lane&3).
    // Storing at i*512 + (cons_lane ^ (i<<1))*16 gives 0 bank conflicts on BOTH cp.async write
    // and consumer lds.128 read at i*512 + (lane ^ (i<<1))*16, with 0 extra SMEM!
    const uint32_t w_i = lane & 3u;
    const uint32_t w_cbase = lane >> 2;
    const auto fetch = [&](uint32_t g, uint32_t b) {
        uint8_t* const base_b = gsm + b * kSlab;
        #pragma unroll
        for (uint32_t j = 0u; j < kCopies; ++j) {
            const uint32_t tok = tl0 + j * kTokPerLoad;
            if (tok < 8u * static_cast<uint32_t>(NOCT) && tok < a.n_tok) {
                cp_async16(base_b + dst0 + j * kTokPerLoad * 256u, src0 + j * src_step + g * 256u);
            }
        }
        if constexpr (PIPE) {
            if (live) {
                const uint8_t* src = tp0 + static_cast<uint64_t>(g - g0) * kT;
                uint8_t* dst = wbuf(b);
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t cons_lane = j * 8u + w_cbase;
                    const uint32_t dst_off = w_i * 512u + (cons_lane ^ (w_i << 1)) * 16u;
                    cp_async16(dst + dst_off, src + j * 512u + lane * 16u);
                }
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
        if (live) {
            const float4 gt = PIPE ? load_gt(tp0 + static_cast<uint64_t>(g - g0) * kT, grp) : gn;
            const uint4* cb = reinterpret_cast<const uint4*>(gsm + b * kSlab);
            const int32_t* sums = reinterpret_cast<const int32_t*>(gsm + b * kSlab + kSums);
            const uint8_t* const wb = PIPE ? wbuf(b) : nullptr;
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
                        const uint4 wv = PIPE
                            ? *reinterpret_cast<const uint4*>(wb + i * 512u + (lane ^ (i << 1)) * 16u)
                            : wn[i];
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
            cp_async_wait<0>();
            __syncthreads();
        }
        b ^= 1u;
    }

    if constexpr (GU) {
        // Coalesced float4 SMEM-transposed SwiGLU + CTA-reduced filtered atomicMax epilogue.
        __syncthreads();
        float* const gates_base = reinterpret_cast<float*>(gsm);
        float* const sm_out = gates_base + 8u * static_cast<uint32_t>(NOCT) * 128u;
        float* const sm_amax = sm_out + 1024u;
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
        #pragma unroll
        for (uint32_t o = 0u; o < static_cast<uint32_t>(NOCT); ++o) {
            if (o * 8u < a.n_tok) {
                __syncthreads();
                if (live && (warp & 1u)) {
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
                            const float v = gate * sigmoidf(gate) * (acc[o][i] * sc);
                            const uint32_t r_loc = lp * 16u + grp + (i >= 2 ? 8u : 0u);
                            sm_out[t8 * 128u + r_loc] = v;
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
                            sm_amax[lp * 8u + 2u * tig] = ma;
                            sm_amax[lp * 8u + 2u * tig + 1u] = mb;
                        }
                    }
                }
                __syncthreads();
                if (threadIdx.x < 256u) {
                    const uint32_t t8 = threadIdx.x >> 5;
                    const uint32_t f4_i = threadIdx.x & 31u;
                    const uint32_t tok = o * 8u + t8;
                    if (tok < a.n_tok && f4_i < n_local * 4u) {
                        const float4 v4 = reinterpret_cast<const float4*>(sm_out + t8 * 128u)[f4_i];
                        reinterpret_cast<float4*>(a.out + static_cast<uint64_t>(tok) * out_cols + rt_base * 16u)[f4_i] = v4;
                    }
                } else if (a.amax != nullptr && threadIdx.x < 264u && n_local > 0u) {
                    const uint32_t t8 = threadIdx.x - 256u;
                    const uint32_t tok = o * 8u + t8;
                    if (tok < a.n_tok) {
                        float mx = sm_amax[t8];
                        for (uint32_t p_i = 1u; p_i < n_local; ++p_i) {
                            mx = fmaxf(mx, sm_amax[p_i * 8u + t8]);
                        }
                        const uint32_t u = __float_as_uint(mx);
                        if (u > *reinterpret_cast<const volatile uint32_t*>(a.amax + tok)) {
                            atomicMax(a.amax + tok, u);
                        }
                    }
                }
            }
        }
        return;
    }

    // Coalesced float4 SMEM-transposed epilogue for qkvg / o / down (1 octet = 8 KB <= gsm).
    float* const sm_out = reinterpret_cast<float*>(gsm);
    float* const out_seg = a.out + seg * a.out_seg_stride;
    #pragma unroll
    for (uint32_t o = 0u; o < static_cast<uint32_t>(NOCT); ++o) {
        if (o * 8u < a.n_tok) {
            __syncthreads();
            if (live) {
                const uint32_t ta = o * 8u + 2u * tig;
                const uint32_t tb = ta + 1u;
                const float sa = ta < a.n_tok ? loopy_ld_act(a.scale + ta) : 0.0f;
                const float sb = tb < a.n_tok ? loopy_ld_act(a.scale + tb) : 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t t8 = 2u * tig + (i & 1);
                    const uint32_t tok = o * 8u + t8;
                    if (tok < a.n_tok) {
                        const float sc = (i & 1) ? sb : sa;
                        const uint32_t r_loc = warp * 16u + grp + (i >= 2 ? 8u : 0u);
                        sm_out[t8 * 256u + r_loc] = acc[o][i] * sc;
                    }
                }
            }
            __syncthreads();
            const uint32_t t8 = threadIdx.x >> 6;
            const uint32_t f4_i = threadIdx.x & 63u;
            const uint32_t tok = o * 8u + t8;
            if (tok < a.n_tok && f4_i < n_local * 4u) {
                const float4 v4 = reinterpret_cast<const float4*>(sm_out + t8 * 256u)[f4_i];
                reinterpret_cast<float4*>(out_seg + static_cast<uint64_t>(tok) * a.out_stride + rt_base * 16u)[f4_i] = v4;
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

// Opt-in 3-barrier register-resident vec_reg kernel (STACK == 0: loads gamma after post-norm
// so peak live vector regs stay <= 24).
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

    float pg[8];
    if (post) {
        ld8_w(a.post_gamma + e0, pg);
    }

    LOOPY_PDL_ENTRY_IF(PDL);
    const uint32_t t = blockIdx.x;
    if (threadIdx.x == 0u && a.amax_reset != nullptr) {
        a.amax_reset[t] = 0u;
    }
    if (threadIdx.x == 0u && a.head_best_reset != nullptr) {
        a.head_best_reset[t] = 0ull;
    }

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
        float gm[8];
        ld8_w(a.gamma + e0, gm);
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
