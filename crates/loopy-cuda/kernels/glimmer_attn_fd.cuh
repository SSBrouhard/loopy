#pragma once
// Wave 5.5 Zero-Spill High-Occupancy Target Attention + Vectorized KV + Fast 1-Pass Merge
// - 0-ULP bit-exact with W4.5 at default SWA=2, GLOBAL=2 (PPL=9.0016535, 120/120 parity)
// - Opt-in device-side graph-safe n_ctx-adaptive KV slicing (LOOPY_GLIMMER_ATTN_ADAPTIVE_SLICE=0|1|2)
// - STACK == 0 across all STAGE=true & STAGE=false instantiations + specialized NS=2/NS=4 merge
// Included inside the anonymous namespace of glimmer.cu right before attn_slices().

uint32_t target_attn_fd_enabled_u32() {
    return env_u32("LOOPY_GLIMMER_ATTN_FD", 1u);
}

bool target_attn_fd_enabled() {
    return target_attn_fd_enabled_u32() != 0u;
}

uint32_t target_attn_adaptive_mode() {
    return env_u32("LOOPY_GLIMMER_ATTN_ADAPTIVE_SLICE", 0u);
}

// Vectorized per-lane head load matching head_load's exact 0..n_seg-1 summation order.
template <uint32_t EPL>
__device__ __forceinline__ void fd_head_load(
    const float* y, uint64_t seg_stride, uint32_t n_seg, uint64_t at, float v[4]
) {
    if constexpr (EPL == 4u) {
        float4 acc = loopy_ld_act(reinterpret_cast<const float4*>(y + at));
        for (uint32_t s = 1u; s < n_seg; ++s) {
            const float4 p = loopy_ld_act(reinterpret_cast<const float4*>(y + static_cast<uint64_t>(s) * seg_stride + at));
            acc.x += p.x;
            acc.y += p.y;
            acc.z += p.z;
            acc.w += p.w;
        }
        v[0] = acc.x;
        v[1] = acc.y;
        v[2] = acc.z;
        v[3] = acc.w;
    } else if constexpr (EPL == 2u) {
        float2 acc = loopy_ld_act(reinterpret_cast<const float2*>(y + at));
        for (uint32_t s = 1u; s < n_seg; ++s) {
            const float2 p = loopy_ld_act(reinterpret_cast<const float2*>(y + static_cast<uint64_t>(s) * seg_stride + at));
            acc.x += p.x;
            acc.y += p.y;
        }
        v[0] = acc.x;
        v[1] = acc.y;
        v[2] = 0.0f;
        v[3] = 0.0f;
    } else {
        head_load(y, seg_stride, n_seg, at, EPL, v);
    }
}

// Per-head RMS norm + RoPE using pre-fetched norm weights and pre-computed (sin, cos)
// (0-ULP bit-identical to head_norm_rope).
template <int HD>
__device__ __forceinline__ void fd_apply_norm_rope(
    float v[4], uint32_t lane, const float gamma[4], float eps,
    bool has_freq, uint32_t neox, const float rope_sn[4], const float rope_cs[4]
) {
    constexpr uint32_t hd = static_cast<uint32_t>(HD);
    constexpr uint32_t epl = hd / 32u;
    float ss = 0.0f;
    #pragma unroll
    for (uint32_t j = 0u; j < epl; ++j) {
        ss += v[j] * v[j];
    }
    ss = warp_sum(ss);
    const float inv = 1.0f / sqrtf(ss / static_cast<float>(hd) + eps);
    #pragma unroll
    for (uint32_t j = 0u; j < epl; ++j) {
        v[j] = v[j] * inv * gamma[j];
    }
    if (!has_freq) {
        return;
    }
    if (neox == 0u) {
        #pragma unroll
        for (uint32_t jj = 0u; jj < epl / 2u; ++jj) {
            const float x0 = v[2u * jj];
            const float x1 = v[2u * jj + 1u];
            v[2u * jj] = x0 * rope_cs[jj] - x1 * rope_sn[jj];
            v[2u * jj + 1u] = x0 * rope_sn[jj] + x1 * rope_cs[jj];
        }
    } else {
        #pragma unroll
        for (uint32_t j = 0u; j < epl; ++j) {
            const float other = __shfl_xor_sync(0xFFFFFFFFu, v[j], 16);
            v[j] = lane < 16u
                ? v[j] * rope_cs[j] - other * rope_sn[j]
                : other * rope_sn[j] + v[j] * rope_cs[j];
        }
    }
}

template <int HD>
__device__ __forceinline__ void fd_compute_rope_sc(
    uint32_t pos, bool has_freq, uint32_t neox, const float freq_w[4], float rope_sn[4], float rope_cs[4]
) {
    if (!has_freq) {
        return;
    }
    constexpr uint32_t epl = static_cast<uint32_t>(HD) / 32u;
    const float pf = static_cast<float>(pos);
    if (neox == 0u) {
        #pragma unroll
        for (uint32_t jj = 0u; jj < epl / 2u; ++jj) {
            sincosf(pf * freq_w[jj], &rope_sn[jj], &rope_cs[jj]);
        }
    } else {
        #pragma unroll
        for (uint32_t j = 0u; j < epl; ++j) {
            sincosf(pf * freq_w[j], &rope_sn[j], &rope_cs[j]);
        }
    }
}

// Fast coalesced KV norm + RoPE + fragment-order write (0-ULP bit-identical to write_kv).
template <int HD>
__device__ __forceinline__ void fd_write_kv_pre(
    const KvArgs& a, uint32_t c, uint32_t t, uint32_t lane,
    const float kn_w[4], const float freq_w[4]
) {
    constexpr uint32_t hd = static_cast<uint32_t>(HD);
    constexpr uint32_t epl = hd / 32u;
    const uint32_t slot = a.batch != nullptr ? loopy_ld_act(&a.batch->slot[t]) : loopy_ld_act(&a.st->slot0);
    const uint32_t pos = a.batch != nullptr
        ? loopy_ld_act(&a.batch->pos[t])
        : (loopy_ld_act(&a.st->pos0) + (a.tree != nullptr ? loopy_ld_act(&a.tree->depth[t]) : t));
    __half* const kv_k = a.kv_k + static_cast<uint64_t>(slot) * a.kv_slot_stride;
    __half* const kv_v = a.kv_v + static_cast<uint64_t>(slot) * a.kv_slot_stride;
    const uint64_t at = static_cast<uint64_t>(t) * a.y_stride + static_cast<uint64_t>(c) * hd + lane * epl;
    float k[4];
    float v[4];
    fd_head_load<epl>(a.y, a.y_seg_stride, a.y_seg, at + a.k_off, k);
    fd_head_load<epl>(a.y, a.y_seg_stride, a.y_seg, at + a.v_off, v);
    float rope_sn[4];
    float rope_cs[4];
    fd_compute_rope_sc<HD>(pos, a.freq != nullptr, a.neox, freq_w, rope_sn, rope_cs);
    fd_apply_norm_rope<HD>(k, lane, kn_w, a.eps, a.freq != nullptr, a.neox, rope_sn, rope_cs);

    const auto store_k_frag = [&](__half* dst_row) {
        if constexpr (epl == 4u) {
            const uint32_t h01 = pack_h2(k[0], k[1]);
            const uint32_t h23 = pack_h2(k[2], k[3]);
            const uint32_t g4 = lane & 3u;
            const uint32_t send = (g4 & 2u) ? h01 : h23;
            const uint32_t recv = __shfl_xor_sync(0xFFFFFFFFu, send, 2);
            const uint32_t out_lo = (g4 & 2u) ? recv : h01;
            const uint32_t out_hi = (g4 & 2u) ? h23 : recv;
            const uint32_t blk = (lane >> 2) * 16u;
            const uint32_t off = blk + ((g4 & 1u) * 8u) + (((g4 >> 1) & 1u) * 4u);
            *reinterpret_cast<uint2*>(dst_row + off) = make_uint2(out_lo, out_hi);
        } else {
            const uint32_t h01 = pack_h2(k[0], k[1]);
            const uint32_t e0 = lane * 2u;
            const uint32_t off = (e0 & ~15u) + frag16(e0 & 15u);
            *reinterpret_cast<uint32_t*>(dst_row + off) = h01;
        }
    };

    if (a.tree != nullptr) {
        const uint64_t nrow = (static_cast<uint64_t>(t) * a.n_kv_heads + c) * hd;
        store_k_frag(a.node_k + nrow);
        if constexpr (epl == 4u) {
            *reinterpret_cast<uint2*>(a.node_v + nrow + lane * 4u) =
                make_uint2(pack_h2(v[0], v[1]), pack_h2(v[2], v[3]));
        } else {
            *reinterpret_cast<uint32_t*>(a.node_v + nrow + lane * 2u) = pack_h2(v[0], v[1]);
        }
        return;
    }
    if (a.mma != 0u) {
        const uint64_t krow = (static_cast<uint64_t>(pos) * a.n_kv_heads + c) * hd;
        store_k_frag(kv_k + krow);
        const uint64_t vtile = (static_cast<uint64_t>(pos / 16u) * a.n_kv_heads + c) * hd * 16u;
        const uint32_t vslot = frag16(pos & 15u);
        #pragma unroll
        for (uint32_t j = 0u; j < epl; ++j) {
            const uint32_t e = lane * epl + j;
            kv_v[vtile + e * 16u + vslot] = __float2half_rn(v[j]);
        }
        return;
    }
    const uint64_t row = (static_cast<uint64_t>(pos) * a.n_kv_heads + c) * hd + lane * epl;
    if constexpr (epl == 4u) {
        *reinterpret_cast<uint2*>(kv_k + row) = make_uint2(pack_h2(k[0], k[1]), pack_h2(k[2], k[3]));
        *reinterpret_cast<uint2*>(kv_v + row) = make_uint2(pack_h2(v[0], v[1]), pack_h2(v[2], v[3]));
    } else {
        *reinterpret_cast<uint32_t*>(kv_k + row) = pack_h2(k[0], k[1]);
        *reinterpret_cast<uint32_t*>(kv_v + row) = pack_h2(v[0], v[1]);
    }
}

template <int HD>
__device__ __forceinline__ void fd_write_kv(const KvArgs& a, uint32_t c, uint32_t t, uint32_t lane) {
    constexpr uint32_t epl = static_cast<uint32_t>(HD) / 32u;
    float kn_w[4];
    #pragma unroll
    for (uint32_t j = 0u; j < epl; ++j) {
        kn_w[j] = __ldg(&a.k_norm[lane * epl + j]);
    }
    float freq_w[4];
    if (a.freq != nullptr) {
        if (a.neox == 0u) {
            #pragma unroll
            for (uint32_t jj = 0u; jj < epl / 2u; ++jj) {
                freq_w[jj] = __ldg(&a.freq[lane * (epl / 2u) + jj]);
            }
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < epl; ++j) {
                freq_w[j] = __ldg(&a.freq[(lane & 15u) * epl + j]);
            }
        }
    }
    fd_write_kv_pre<HD>(a, c, t, lane, kn_w, freq_w);
}

template <int HD, bool PDL = false>
__global__ void __launch_bounds__(32, 8) glm_kv_v5_kernel(KvArgs a) {
    // Prefetch immutable per-layer k_norm weights & RoPE freq table before PDL wait.
    constexpr uint32_t epl = static_cast<uint32_t>(HD) / 32u;
    const uint32_t lane = threadIdx.x & 31u;
    float kn_w[4];
    #pragma unroll
    for (uint32_t j = 0u; j < epl; ++j) {
        kn_w[j] = __ldg(&a.k_norm[lane * epl + j]);
    }
    float freq_w[4];
    if (a.freq != nullptr) {
        if (a.neox == 0u) {
            #pragma unroll
            for (uint32_t jj = 0u; jj < epl / 2u; ++jj) {
                freq_w[jj] = __ldg(&a.freq[lane * (epl / 2u) + jj]);
            }
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < epl; ++j) {
                freq_w[j] = __ldg(&a.freq[(lane & 15u) * epl + j]);
            }
        }
    }
    LOOPY_PDL_ENTRY_IF(PDL);
    fd_write_kv_pre<HD>(a, blockIdx.x, blockIdx.y, lane, kn_w, freq_w);
}

// ---------------------------------------------------------------------------------------------
// 1. Wave 5.5 Zero-Spill Target Attention (8 warps/CTA, 0-ULP exact with W4.5):
//    - STAGE=true (__launch_bounds__(256, 1)): pointer-stepped half-V + full-K pipeline with
//      strict phase scheduling barriers -> ~160 regs, STACK == 0, 100% K & V latency hiding.
//    - STAGE=false (__launch_bounds__(256, 2)): pointer-stepped 4-quarter PV with schedule
//      barriers -> <= 120 regs, STACK == 0, 2 CTAs/SM (16 warps/SM).
//    - Device-side graph-safe n_ctx-adaptive KV slicing (adapt_tiles): pure function of n_tiles
//      (0-ULP bit-identical across T001/R016..R064/tree; inactive slices early-exit in ~10 ns).
//    - Pre-PDL q_norm + freq prefetch; hoisted single-pass RoPE sincosf overlapped with Q loads.
//    - Interior-tile fast softmax (eliminates 32 mask ALU ops/tile on 99% of tiles, 0-ULP exact).
//    - XOR-swizzled 64-dim 2-chunk warp merge (STS.64 + LDS.128 + STG.128, 0 bank conflicts,
//      cuts 8 barriers -> 4 for HD=128 and 4 -> 2 for HD=64).
// ---------------------------------------------------------------------------------------------

struct AttnV5Args {
    AttnMmaArgs a;
    uint32_t adapt_tiles; // 0 = disabled; else use min(n_slice, 2) when n_tiles < adapt_tiles
};

constexpr uint32_t kFdV5MergeChunk = 64u;                                   // 2 chunks for HD=128, 1 for HD=64
constexpr uint32_t kFdV5MergeFloats = kAttnWarps * 16u * kFdV5MergeChunk;   // 8192 floats (32,768 B)
constexpr uint32_t kFdV5MetaBytes = 2u * kAttnWarps * 16u * sizeof(float);  // 1024 B (16B-aligned)

__host__ __forceinline__ size_t attn_v5_smem(uint32_t head_dim, bool tree, bool direct, uint32_t spc) {
    const size_t qf_bytes = 2u * kAttnQf * sizeof(uint32_t);       // 8,192 B
    const size_t merge_bytes = kFdV5MergeFloats * sizeof(float);   // 32,768 B
    const size_t tree_bytes = (tree && !direct) ? attn_tree_smem(head_dim) : 0u;
    if (spc == 1u) {
        const size_t phase1 = qf_bytes + tree_bytes;
        const size_t body = phase1 > merge_bytes ? phase1 : merge_bytes;
        return kFdV5MetaBytes + body;
    }
    return kFdV5MetaBytes + qf_bytes + merge_bytes + tree_bytes;
}

template <int HD, int PREC>
__device__ __forceinline__ void fd_store_qf_row(uint32_t* qf, const float qv[4], uint32_t r, uint32_t lane) {
    constexpr uint32_t epl = static_cast<uint32_t>(HD) / 32u;
    #pragma unroll
    for (uint32_t jj = 0u; jj < epl; jj += 2u) {
        const uint32_t e = lane * epl + jj;
        const uint32_t er = e & 15u;
        const uint32_t slot = (((e >> 4) * 8u + (r & 7u)) * 4u + ((er & 7u) >> 1)) * 4u
            + (r >> 3) + 2u * (er >> 3);
        if constexpr (PREC == 1) {
            qf[slot] = pack_h2(qv[jj], qv[jj + 1u]);
        } else if constexpr (PREC == 2) {
            qf[slot] = f32_to_tf32(qv[jj]);
            qf[kAttnQf + slot] = f32_to_tf32(qv[jj + 1u]);
        } else if constexpr (PREC == 3) {
            qf[slot] = pack_bf2(qv[jj], qv[jj + 1u]);
        } else {
            float h0, l0, h1, l1;
            split_h(qv[jj], h0, l0);
            split_h(qv[jj + 1u], h1, l1);
            qf[slot] = pack_h2(h0, h1);
            qf[kAttnQf + slot] = pack_h2(l0, l1);
        }
    }
}

// QK MMA body for one step `st` using precomputed `qf_lane = qf + lane * 4`.
template <int PREC>
__device__ __forceinline__ void attn_v5_qk_mma(
    float sc[2][4], const uint32_t* qf_lane, uint32_t st,
    unsigned long long b0, unsigned long long b1
) {
    const uint4 ah = *reinterpret_cast<const uint4*>(qf_lane + st * 128u);
    if constexpr (PREC == 2) {
        const uint4 ao = *reinterpret_cast<const uint4*>(qf_lane + kAttnQf + st * 128u);
        const uint32_t b0_lo_u = static_cast<uint32_t>(b0);
        const uint32_t b0_hi_u = static_cast<uint32_t>(b0 >> 32);
        const float2 k0_lo = __half22float2(*reinterpret_cast<const __half2*>(&b0_lo_u));
        const float2 k0_hi = __half22float2(*reinterpret_cast<const __half2*>(&b0_hi_u));
        mma_tf32(sc[0], ah.x, ah.y, ah.z, ah.w, __float_as_uint(k0_lo.x), __float_as_uint(k0_hi.x));
        mma_tf32(sc[0], ao.x, ao.y, ao.z, ao.w, __float_as_uint(k0_lo.y), __float_as_uint(k0_hi.y));
        const uint32_t b1_lo_u = static_cast<uint32_t>(b1);
        const uint32_t b1_hi_u = static_cast<uint32_t>(b1 >> 32);
        const float2 k1_lo = __half22float2(*reinterpret_cast<const __half2*>(&b1_lo_u));
        const float2 k1_hi = __half22float2(*reinterpret_cast<const __half2*>(&b1_hi_u));
        mma_tf32(sc[1], ah.x, ah.y, ah.z, ah.w, __float_as_uint(k1_lo.x), __float_as_uint(k1_hi.x));
        mma_tf32(sc[1], ao.x, ao.y, ao.z, ao.w, __float_as_uint(k1_lo.y), __float_as_uint(k1_hi.y));
    } else if constexpr (PREC == 3) {
        mma_bf16(sc[0], ah.x, ah.y, ah.z, ah.w, h2_to_bf2(static_cast<uint32_t>(b0)), h2_to_bf2(static_cast<uint32_t>(b0 >> 32)));
        mma_bf16(sc[1], ah.x, ah.y, ah.z, ah.w, h2_to_bf2(static_cast<uint32_t>(b1)), h2_to_bf2(static_cast<uint32_t>(b1 >> 32)));
    } else {
        mma_f16(sc[0], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b0), static_cast<uint32_t>(b0 >> 32));
        mma_f16(sc[1], ah.x, ah.y, ah.z, ah.w, static_cast<uint32_t>(b1), static_cast<uint32_t>(b1 >> 32));
        if constexpr (PREC == 0 || PREC == 4) {
            const uint4 al = *reinterpret_cast<const uint4*>(qf_lane + kAttnQf + st * 128u);
            mma_f16(sc[0], al.x, al.y, al.z, al.w, static_cast<uint32_t>(b0), static_cast<uint32_t>(b0 >> 32));
            mma_f16(sc[1], al.x, al.y, al.z, al.w, static_cast<uint32_t>(b1), static_cast<uint32_t>(b1 >> 32));
        }
    }
}

// Softmax mask + rescale + P-fragment pack (0-ULP identical to glm_attn_mma_kernel).
template <int HD, int PREC>
__device__ __forceinline__ void attn_v5_softmax_pack(
    uint32_t tile, uint32_t tig, uint32_t kmin, uint32_t p,
    bool all_rows_ok, bool row0_ok, bool row1_ok,
    float kq_scale, float sc[2][4], float o[HD / 8][4],
    float& m0, float& m1, float& l0, float& l1, uint32_t ph[4], uint32_t pl[4]
) {
    constexpr uint32_t n_oct = static_cast<uint32_t>(HD) / 8u;
    const bool full_tile = all_rows_ok && (tile * 16u >= kmin) && (tile * 16u + 15u <= p);
    float t0m = -INFINITY;
    float t1m = -INFINITY;
    if (full_tile) {
        #pragma unroll
        for (uint32_t oc = 0u; oc < 2u; ++oc) {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const float v = sc[oc][i] * kq_scale;
                sc[oc][i] = v;
                if (i < 2u) t0m = fmaxf(t0m, v);
                else t1m = fmaxf(t1m, v);
            }
        }
    } else {
        #pragma unroll
        for (uint32_t oc = 0u; oc < 2u; ++oc) {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t key = tile * 16u + oc * 8u + 2u * tig + (i & 1u);
                const bool ok = (i < 2u ? row0_ok : row1_ok) && (key >= kmin && key <= p);
                const float v = ok ? sc[oc][i] * kq_scale : -INFINITY;
                sc[oc][i] = v;
                if (i < 2u) t0m = fmaxf(t0m, v);
                else t1m = fmaxf(t1m, v);
            }
        }
    }
    t0m = fmaxf(t0m, __shfl_xor_sync(0xFFFFFFFFu, t0m, 1));
    t0m = fmaxf(t0m, __shfl_xor_sync(0xFFFFFFFFu, t0m, 2));
    t1m = fmaxf(t1m, __shfl_xor_sync(0xFFFFFFFFu, t1m, 1));
    t1m = fmaxf(t1m, __shfl_xor_sync(0xFFFFFFFFu, t1m, 2));
    const float n0 = fmaxf(m0, t0m);
    const float n1 = fmaxf(m1, t1m);
    if (n0 != m0 || n1 != m1) {
        const float f0 = n0 != m0 ? expf(m0 - n0) : 1.0f;
        const float f1 = n1 != m1 ? expf(m1 - n1) : 1.0f;
        #pragma unroll
        for (uint32_t oc = 0u; oc < n_oct; ++oc) {
            o[oc][0] *= f0;
            o[oc][1] *= f0;
            o[oc][2] *= f1;
            o[oc][3] *= f1;
        }
        l0 *= f0;
        l1 *= f1;
        m0 = n0;
        m1 = n1;
    }
    #pragma unroll
    for (uint32_t oc = 0u; oc < 2u; ++oc) {
        const float pr0 = sc[oc][0] == -INFINITY ? 0.0f : expf(sc[oc][0] - m0);
        const float pr1 = sc[oc][1] == -INFINITY ? 0.0f : expf(sc[oc][1] - m0);
        const float pr2 = sc[oc][2] == -INFINITY ? 0.0f : expf(sc[oc][2] - m1);
        const float pr3 = sc[oc][3] == -INFINITY ? 0.0f : expf(sc[oc][3] - m1);
        l0 += pr0;
        l0 += pr1;
        l1 += pr2;
        l1 += pr3;
        if constexpr (PREC == 1) {
            ph[oc * 2u] = pack_h2(pr0, pr1);
            ph[oc * 2u + 1u] = pack_h2(pr2, pr3);
        } else if constexpr (PREC == 2) {
            ph[oc * 2u] = f32_to_tf32(pr0);
            ph[oc * 2u + 1u] = f32_to_tf32(pr2);
            pl[oc * 2u] = f32_to_tf32(pr1);
            pl[oc * 2u + 1u] = f32_to_tf32(pr3);
        } else if constexpr (PREC == 3 || PREC == 4) {
            ph[oc * 2u] = pack_bf2(pr0, pr1);
            ph[oc * 2u + 1u] = pack_bf2(pr2, pr3);
        } else {
            float h0, lw0, h1, lw1, h2, lw2, h3, lw3;
            split_h(pr0, h0, lw0);
            split_h(pr1, h1, lw1);
            split_h(pr2, h2, lw2);
            split_h(pr3, h3, lw3);
            ph[oc * 2u] = pack_h2(h0, h1);
            ph[oc * 2u + 1u] = pack_h2(h2, h3);
            pl[oc * 2u] = pack_h2(lw0, lw1);
            pl[oc * 2u + 1u] = pack_h2(lw2, lw3);
        }
    }
}

// PV MMA body for one octet `oc`.
template <int PREC>
__device__ __forceinline__ void attn_v5_pv_mma(
    float o_oc[4], const uint32_t ph[4], const uint32_t pl[4], unsigned long long b
) {
    if constexpr (PREC == 2) {
        const uint32_t b_lo_u = static_cast<uint32_t>(b);
        const uint32_t b_hi_u = static_cast<uint32_t>(b >> 32);
        const float2 v_lo = __half22float2(*reinterpret_cast<const __half2*>(&b_lo_u));
        const float2 v_hi = __half22float2(*reinterpret_cast<const __half2*>(&b_hi_u));
        mma_tf32(o_oc, ph[0], ph[1], ph[2], ph[3], __float_as_uint(v_lo.x), __float_as_uint(v_hi.x));
        mma_tf32(o_oc, pl[0], pl[1], pl[2], pl[3], __float_as_uint(v_lo.y), __float_as_uint(v_hi.y));
    } else if constexpr (PREC == 3 || PREC == 4) {
        mma_bf16(o_oc, ph[0], ph[1], ph[2], ph[3], h2_to_bf2(static_cast<uint32_t>(b)), h2_to_bf2(static_cast<uint32_t>(b >> 32)));
    } else {
        mma_f16(o_oc, ph[0], ph[1], ph[2], ph[3], static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32));
        if constexpr (PREC == 0) {
            mma_f16(o_oc, pl[0], pl[1], pl[2], pl[3], static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32));
        }
    }
}

// Zero-cost compiler scheduling barrier to prevent nvcc from hoisting 32-64 regs of loads at once.
__device__ __forceinline__ void attn_v5_sched_barrier() {
#if defined(__CUDA_ARCH__)
    asm volatile("" ::: "memory");
#endif
}

// Direct (zero staging) tile step used for STAGE=false (<=120 regs, 2 CTAs/SM, STACK==0) and tree tail tiles.
template <int HD, int PREC, typename GetK, typename GetV>
__device__ __forceinline__ void attn_v5_tile_direct(
    uint32_t tile, uint32_t tig,
    uint32_t kmin, uint32_t p, bool all_rows_ok, bool row0_ok, bool row1_ok,
    float kq_scale, const uint32_t* qf_lane,
    GetK&& get_k, GetV&& get_v,
    float o[HD / 8][4], float& m0, float& m1, float& l0, float& l1
) {
    using u64 = unsigned long long;
    constexpr uint32_t n_step = static_cast<uint32_t>(HD) / 16u;
    constexpr uint32_t n_oct = static_cast<uint32_t>(HD) / 8u;
    constexpr uint32_t q_oct = n_oct / 4u; // 4 for HD=128 (8 regs), 2 for HD=64 (4 regs)
    float sc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    #pragma unroll 1
    for (uint32_t st = 0u; st < n_step; ++st) {
        attn_v5_qk_mma<PREC>(sc, qf_lane, st, get_k(st, 0u), get_k(st, 1u));
    }
    uint32_t ph[4];
    uint32_t pl[4];
    attn_v5_softmax_pack<HD, PREC>(tile, tig, kmin, p, all_rows_ok, row0_ok, row1_ok, kq_scale, sc, o, m0, m1, l0, l1, ph, pl);
    // Kill sc & softmax temporaries before issuing V loads.
    attn_v5_sched_barrier();
    // 4-quarter PV: overlap 4 V loads (8 regs) at a time with 8 PV MMAs -> <= 120 regs, STACK == 0.
    #pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) {
        u64 vq[q_oct];
        #pragma unroll
        for (uint32_t j = 0u; j < q_oct; ++j) {
            vq[j] = get_v(q * q_oct + j);
        }
        #pragma unroll
        for (uint32_t j = 0u; j < q_oct; ++j) {
            attn_v5_pv_mma<PREC>(o[q * q_oct + j], ph, pl, vq[j]);
        }
        attn_v5_sched_barrier();
    }
}

template <int HD, bool STAGE, int PREC, bool DIRECT, bool APPEND, bool PDL = false>
__global__ void __launch_bounds__(256, STAGE ? 1 : 2) glm_attn_mma_v5_kernel(AttnV5Args args) {
    const AttnMmaArgs& a = args.a;
    extern __shared__ __align__(16) uint32_t smu[];
    float* mrow = reinterpret_cast<float*>(smu);                     // [8][16] (512 B)
    float* lrow = mrow + kAttnWarps * 16u;                           // [8][16] (512 B)
    uint32_t* qf = smu + (kFdV5MetaBytes / sizeof(uint32_t));        // [hi, lo][step][lane][4] (8 KB)

    constexpr uint32_t hd = static_cast<uint32_t>(HD);
    constexpr uint32_t epl = hd / 32u;
    constexpr uint32_t n_step = hd / 16u;
    constexpr uint32_t n_oct = hd / 8u;
    const uint32_t lane = threadIdx.x & 31u;

    // Prefetch immutable q_norm weights & RoPE freq table before PDL wait.
    float qn_w[4];
    #pragma unroll
    for (uint32_t j = 0u; j < epl; ++j) {
        qn_w[j] = __ldg(&a.q_norm[lane * epl + j]);
    }
    float freq_w[4];
    if (a.freq != nullptr) {
        if (a.neox == 0u) {
            #pragma unroll
            for (uint32_t jj = 0u; jj < epl / 2u; ++jj) {
                freq_w[jj] = __ldg(&a.freq[lane * (epl / 2u) + jj]);
            }
        } else {
            #pragma unroll
            for (uint32_t j = 0u; j < epl; ++j) {
                freq_w[j] = __ldg(&a.freq[(lane & 15u) * epl + j]);
            }
        }
    }

    LOOPY_PDL_ENTRY_IF(PDL);
    using u64 = unsigned long long;
    const uint32_t stride = attn_part_stride(hd);

    const uint32_t c = blockIdx.x;
    const uint32_t tg = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t group = a.n_heads / a.n_kv_heads;
    const uint32_t slot = a.batch != nullptr ? loopy_ld_act(&a.batch->slot[tg]) : loopy_ld_act(&a.st->slot0);
    const __half* const kv_k = a.kv_k + static_cast<uint64_t>(slot) * a.kv_slot_stride;
    const __half* const kv_v = a.kv_v + static_cast<uint64_t>(slot) * a.kv_slot_stride;
    const uint32_t pos0 = loopy_ld_act(&a.st->pos0);
    const bool tree = !APPEND && a.tree != nullptr;
    const uint32_t dep = tree ? loopy_ld_act(&a.tree->depth[tg]) : 0u;

    const uint32_t p = a.batch != nullptr
        ? loopy_ld_act(&a.batch->pos[tg])
        : (tree ? (pos0 + dep) : (pos0 + tg));
    const uint32_t kmin = (a.window != 0u && p + 1u > a.window) ? (p + 1u - a.window) : 0u;
    const uint32_t t_first = kmin / 16u;
    const uint32_t n_tiles = p / 16u - t_first + 1u;

    // Device-side graph-safe n_ctx-adaptive slice count (pure function of n_tiles -> bit-exact
    // across T001 / R016..R064 / tree; inactive slices write -INF/0 and exit immediately).
    const uint32_t eff_slices = (args.adapt_tiles != 0u && n_tiles < args.adapt_tiles)
        ? min(a.n_slice, 2u)
        : a.n_slice;
    const uint32_t eff_runs = eff_slices * kAttnWarps;
    const uint32_t sl_first = blockIdx.z * a.spc;
    const uint32_t sl_end = min(a.n_slice, sl_first + a.spc);
    const uint32_t sl_active_end = min(eff_slices, sl_end);

    if (sl_active_end < sl_end) {
        const uint32_t sl_dead0 = max(sl_first, eff_slices);
        for (uint32_t sl = sl_dead0; sl < sl_end; ++sl) {
            float* part = a.part + ((static_cast<uint64_t>(tg) * a.n_kv_heads + c) * a.n_slice + sl) * stride;
            if (threadIdx.x < 16u) {
                part[16u * hd + threadIdx.x] = -INFINITY;
                part[16u * hd + 16u + threadIdx.x] = 0.0f;
            }
        }
        if (sl_first >= sl_active_end) {
            return;
        }
    }

    // Fast early exit if every active slice owned by this CTA has zero tiles (e.g. short context).
    const uint32_t cta_run0 = t_first + static_cast<uint32_t>(static_cast<uint64_t>(sl_first * kAttnWarps) * n_tiles / eff_runs);
    const uint32_t cta_run1 = t_first + static_cast<uint32_t>(static_cast<uint64_t>(sl_active_end * kAttnWarps) * n_tiles / eff_runs);
    if (cta_run0 >= cta_run1) {
        for (uint32_t sl = sl_first; sl < sl_active_end; ++sl) {
            float* part = a.part + ((static_cast<uint64_t>(tg) * a.n_kv_heads + c) * a.n_slice + sl) * stride;
            if (threadIdx.x < 16u) {
                part[16u * hd + threadIdx.x] = -INFINITY;
                part[16u * hd + 16u + threadIdx.x] = 0.0f;
            }
        }
        return;
    }

    // Fused T001 KV append runs on the CTA owning the final active slice (last_sl = eff_slices - 1),
    // which is the unique CTA reading tile p/16 after the Q-prep __syncthreads() barrier.
    if constexpr (APPEND) {
        const uint32_t last_sl = eff_slices - 1u;
        if (sl_first <= last_sl && last_sl < sl_active_end && warp == 0u) {
            fd_write_kv<HD>(a.append, c, 0u, lane);
        }
    }

    const uint32_t tile_sm = tree ? (pos0 / 16u) : 0xFFFFFFFFu;
    const uint32_t n_old = pos0 & 15u;
    const uint32_t n_tree_tiles = tree ? ((n_old + dep) / 16u + 1u) : 0u;
    const bool need_sm = tree && !DIRECT && (cta_run1 > tile_sm);

    // Query fragments: skip zeroing when group == 16 (all slots written by r = 0..15).
    constexpr uint32_t kQfWords = (PREC == 1 || PREC == 3) ? kAttnQf : (2u * kAttnQf);
    if (group < 16u) {
        for (uint32_t i = threadIdx.x; i < kQfWords; i += 256u) {
            qf[i] = 0u;
        }
    }

    // Vectorized 128-bit uint4 tree SMEM build (only when this CTA touches >= tile_sm).
    if (need_sm) {
        __half* sk = reinterpret_cast<__half*>(qf + 2u * kAttnQf);
        __half* sv = sk + (kTreeTiles * 16u) * HD;
        constexpr uint32_t kRowVec = hd / 8u;
        const uint32_t sm_vec = n_tree_tiles * 16u * kRowVec;
        for (uint32_t i = threadIdx.x; i < sm_vec; i += 256u) {
            const uint32_t lk = i / kRowVec;
            const uint32_t col8 = (i - lk * kRowVec) * 8u;
            *reinterpret_cast<uint4*>(sk + lk * hd + col8) = lk < n_old
                ? loopy_ld_act(reinterpret_cast<const uint4*>(
                    kv_k + (static_cast<uint64_t>(tile_sm * 16u + lk) * a.n_kv_heads + c) * hd + col8))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        const uint32_t tile0_vec = 16u * kRowVec;
        for (uint32_t i = threadIdx.x; i < sm_vec; i += 256u) {
            if (i < tile0_vec && n_old > 0u) {
                const uint4 raw = loopy_ld_act(reinterpret_cast<const uint4*>(
                    kv_v + (static_cast<uint64_t>(tile_sm) * a.n_kv_heads + c) * hd * 16u + i * 8u));
                const uint32_t s0 = (i & 1u) * 8u;
                const uint32_t m0 = (frag16_inv(s0 + 0u) < n_old ? 0x0000FFFFu : 0u)
                                  | (frag16_inv(s0 + 1u) < n_old ? 0xFFFF0000u : 0u);
                const uint32_t m1 = (frag16_inv(s0 + 2u) < n_old ? 0x0000FFFFu : 0u)
                                  | (frag16_inv(s0 + 3u) < n_old ? 0xFFFF0000u : 0u);
                const uint32_t m2 = (frag16_inv(s0 + 4u) < n_old ? 0x0000FFFFu : 0u)
                                  | (frag16_inv(s0 + 5u) < n_old ? 0xFFFF0000u : 0u);
                const uint32_t m3 = (frag16_inv(s0 + 6u) < n_old ? 0x0000FFFFu : 0u)
                                  | (frag16_inv(s0 + 7u) < n_old ? 0xFFFF0000u : 0u);
                *reinterpret_cast<uint4*>(sv + i * 8u) = make_uint4(raw.x & m0, raw.y & m1, raw.z & m2, raw.w & m3);
            } else {
                *reinterpret_cast<uint4*>(sv + i * 8u) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    if (group < 16u || need_sm) {
        __syncthreads();
    }
    if (need_sm) {
        __half* sk = reinterpret_cast<__half*>(qf + 2u * kAttnQf);
        __half* sv = sk + (kTreeTiles * 16u) * HD;
        constexpr uint32_t kRowVec = hd / 8u;
        const uint32_t anc_vec = (dep + 1u) * kRowVec;
        for (uint32_t i = threadIdx.x; i < anc_vec; i += 256u) {
            const uint32_t j = i / kRowVec;
            const uint32_t e0 = (i - j * kRowVec) * 8u;
            const uint32_t node = loopy_ld_act(&a.tree->anc[tg][j]);
            const uint64_t nrow = (static_cast<uint64_t>(node) * a.n_kv_heads + c) * hd;
            const uint32_t lk = n_old + j;
            *reinterpret_cast<uint4*>(sk + lk * hd + e0) =
                loopy_ld_act(reinterpret_cast<const uint4*>(a.node_k + nrow + e0));
            const uint4 nv = loopy_ld_act(reinterpret_cast<const uint4*>(a.node_v + nrow + e0));
            const __half* nvh = reinterpret_cast<const __half*>(&nv);
            __half* sv_base = sv + (lk / 16u) * 16u * hd + e0 * 16u + frag16(lk & 15u);
            #pragma unroll
            for (uint32_t d = 0u; d < 8u; ++d) {
                sv_base[d * 16u] = nvh[d];
            }
        }
    }

    // Vectorized Q load + hoisted single-pass RoPE -> qf SMEM.
    // When group == 16, overlap both heads' global loads with the single sincosf computation.
    const bool has_freq = (a.freq != nullptr);
    const uint64_t q_base = static_cast<uint64_t>(tg) * a.y_stride + a.q_off + c * group * hd + lane * epl;
    if (group == 16u) {
        float qv0[4];
        float qv1[4];
        fd_head_load<epl>(a.y, a.y_seg_stride, a.y_seg, q_base + static_cast<uint64_t>(warp) * hd, qv0);
        fd_head_load<epl>(a.y, a.y_seg_stride, a.y_seg, q_base + static_cast<uint64_t>(warp + 8u) * hd, qv1);
        float rope_sn[4];
        float rope_cs[4];
        fd_compute_rope_sc<HD>(p, has_freq, a.neox, freq_w, rope_sn, rope_cs);
        fd_apply_norm_rope<HD>(qv0, lane, qn_w, a.eps, has_freq, a.neox, rope_sn, rope_cs);
        fd_store_qf_row<HD, PREC>(qf, qv0, warp, lane);
        fd_apply_norm_rope<HD>(qv1, lane, qn_w, a.eps, has_freq, a.neox, rope_sn, rope_cs);
        fd_store_qf_row<HD, PREC>(qf, qv1, warp + 8u, lane);
    } else {
        float rope_sn[4];
        float rope_cs[4];
        fd_compute_rope_sc<HD>(p, has_freq, a.neox, freq_w, rope_sn, rope_cs);
        for (uint32_t r = warp; r < group; r += kAttnWarps) {
            float qv[4];
            fd_head_load<epl>(a.y, a.y_seg_stride, a.y_seg, q_base + static_cast<uint64_t>(r) * hd, qv);
            fd_apply_norm_rope<HD>(qv, lane, qn_w, a.eps, has_freq, a.neox, rope_sn, rope_cs);
            fd_store_qf_row<HD, PREC>(qf, qv, r, lane);
        }
    }
    __syncthreads();

    const bool all_rows_ok = (group >= 16u);
    const bool row0_ok = grp < group;
    const bool row1_ok = (grp + 8u) < group;
    const uint32_t tile_stride = 16u * a.n_kv_heads * hd;
    const uint32_t k_oct = tile_stride >> 1;
    const uint32_t* qf_lane = qf + lane * 4u;

    for (uint32_t sl = sl_first; sl < sl_active_end; ++sl) {
        const uint32_t ri = sl * kAttnWarps + warp;
        const uint32_t run0 = t_first + static_cast<uint32_t>(static_cast<uint64_t>(ri) * n_tiles / eff_runs);
        const uint32_t run1 = t_first + static_cast<uint32_t>(static_cast<uint64_t>(ri + 1u) * n_tiles / eff_runs);

        float o[n_oct][4];
        #pragma unroll
        for (uint32_t i = 0u; i < n_oct; ++i) {
            o[i][0] = 0.0f; o[i][1] = 0.0f; o[i][2] = 0.0f; o[i][3] = 0.0f;
        }
        float m0 = -INFINITY;
        float m1 = -INFINITY;
        float l0 = 0.0f;
        float l1 = 0.0f;

        // 1. Branch-free committed KV cache loop (98%+ of tiles) with pointer stepping.
        const uint32_t fast_end = min(run1, tile_sm);
        if (run0 < fast_end) {
            const __half* k_ptr = kv_k + (static_cast<uint64_t>(run0 * 16u + grp) * a.n_kv_heads + c) * hd + tig * 4u;
            const __half* v_ptr = kv_v + (static_cast<uint64_t>(run0) * a.n_kv_heads + c) * hd * 16u + grp * 16u + tig * 4u;
            if constexpr (STAGE) {
                // Pointer-stepped half-V + full-K pipeline with strict phase barriers:
                // peak ~160 regs << 255 -> STACK == 0 with 100% K & V latency hiding!
                constexpr uint32_t h_step = n_step / 2u;
                constexpr uint32_t h_oct = n_oct / 2u;
                u64 kc[n_step][2];
                #pragma unroll
                for (uint32_t st = 0u; st < n_step; ++st) {
                    kc[st][0] = loopy_ld_act(reinterpret_cast<const u64*>(k_ptr + st * 16u));
                    kc[st][1] = loopy_ld_act(reinterpret_cast<const u64*>(k_ptr + k_oct + st * 16u));
                }
                for (uint32_t tile = run0; tile < fast_end; ++tile) {
                    // Phase A: preload vv_lo (16 regs) -> overlaps all 32 QK MMAs + softmax.
                    u64 vv_lo[h_oct];
                    #pragma unroll
                    for (uint32_t oc = 0u; oc < h_oct; ++oc) {
                        vv_lo[oc] = loopy_ld_act(reinterpret_cast<const u64*>(v_ptr + oc * 128u));
                    }
                    float sc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
                    #pragma unroll
                    for (uint32_t st = 0u; st < h_step; ++st) {
                        attn_v5_qk_mma<PREC>(sc, qf_lane, st, kc[st][0], kc[st][1]);
                    }
                    attn_v5_sched_barrier();
                    #pragma unroll
                    for (uint32_t st = h_step; st < n_step; ++st) {
                        attn_v5_qk_mma<PREC>(sc, qf_lane, st, kc[st][0], kc[st][1]);
                    }
                    uint32_t ph[4];
                    uint32_t pl[4];
                    attn_v5_softmax_pack<HD, PREC>(tile, tig, kmin, p, all_rows_ok, row0_ok, row1_ok, a.kq_scale, sc, o, m0, m1, l0, l1, ph, pl);
                    // Force kc (32 regs) & sc (8 regs) dead before vv_hi (16 regs) starts.
                    attn_v5_sched_barrier();

                    // Phase B: preload vv_hi (16 regs) -> overlaps first 16 PV MMAs (consuming vv_lo).
                    u64 vv_hi[h_oct];
                    #pragma unroll
                    for (uint32_t oc = 0u; oc < h_oct; ++oc) {
                        vv_hi[oc] = loopy_ld_act(reinterpret_cast<const u64*>(v_ptr + (h_oct + oc) * 128u));
                    }
                    #pragma unroll
                    for (uint32_t oc = 0u; oc < h_oct; ++oc) {
                        attn_v5_pv_mma<PREC>(o[oc], ph, pl, vv_lo[oc]);
                    }
                    // Force vv_lo (16 regs) dead before next tile's kc (32 regs) starts.
                    attn_v5_sched_barrier();

                    // Phase C: preload next tile's kc (32 regs) -> overlaps last 16 PV MMAs (consuming vv_hi).
                    k_ptr += tile_stride;
                    v_ptr += tile_stride;
                    if (tile + 1u < fast_end) {
                        #pragma unroll
                        for (uint32_t st = 0u; st < n_step; ++st) {
                            kc[st][0] = loopy_ld_act(reinterpret_cast<const u64*>(k_ptr + st * 16u));
                            kc[st][1] = loopy_ld_act(reinterpret_cast<const u64*>(k_ptr + k_oct + st * 16u));
                        }
                    }
                    #pragma unroll
                    for (uint32_t oc = 0u; oc < h_oct; ++oc) {
                        attn_v5_pv_mma<PREC>(o[h_oct + oc], ph, pl, vv_hi[oc]);
                    }
                    // Force vv_hi & ph/pl dead before next iteration's vv_lo starts.
                    attn_v5_sched_barrier();
                }
            } else {
                for (uint32_t tile = run0; tile < fast_end; ++tile) {
                    const auto get_k = [&](uint32_t st, uint32_t h) -> u64 {
                        return loopy_ld_act(reinterpret_cast<const u64*>(k_ptr + h * k_oct + st * 16u));
                    };
                    const auto get_v = [&](uint32_t oc) -> u64 {
                        return loopy_ld_act(reinterpret_cast<const u64*>(v_ptr + oc * 128u));
                    };
                    attn_v5_tile_direct<HD, PREC>(tile, tig, kmin, p, all_rows_ok, row0_ok, row1_ok, a.kq_scale, qf_lane, get_k, get_v, o, m0, m1, l0, l1);
                    k_ptr += tile_stride;
                    v_ptr += tile_stride;
                }
            }
        }

        // 2. Tree tail loop (only 1..3 tiles >= tile_sm on the final slice).
        if (tree && run1 > tile_sm) {
            const uint32_t t_tail0 = max(run0, tile_sm);
            for (uint32_t tile = t_tail0; tile < run1; ++tile) {
                if constexpr (DIRECT) {
                    const auto get_k = [&](uint32_t st, uint32_t h) -> u64 {
                        const uint32_t pos = tile * 16u + grp + h * 8u;
                        if (pos > p) return 0ull;
                        if (pos >= pos0) {
                            const uint32_t node = loopy_ld_act(&a.tree->anc[tg][pos - pos0]);
                            return loopy_ld_act(reinterpret_cast<const u64*>(
                                a.node_k + (static_cast<uint64_t>(node) * a.n_kv_heads + c) * hd + tig * 4u + st * 16u));
                        }
                        return loopy_ld_act(reinterpret_cast<const u64*>(
                            kv_k + (static_cast<uint64_t>(pos) * a.n_kv_heads + c) * hd + tig * 4u + st * 16u));
                    };
                    const auto get_v = [&](uint32_t oc) -> u64 {
                        u64 word = 0ull;
                        const uint32_t e = grp + oc * 8u;
                        #pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            const uint32_t slot = tig * 4u + j;
                            const uint32_t pos = tile * 16u + frag16_inv(slot);
                            if (pos > p) continue;
                            const __half* src;
                            if (pos < pos0) {
                                src = kv_v + ((static_cast<uint64_t>(tile) * a.n_kv_heads + c) * hd + e) * 16u + slot;
                            } else {
                                const uint32_t node = loopy_ld_act(&a.tree->anc[tg][pos - pos0]);
                                src = a.node_v + (static_cast<uint64_t>(node) * a.n_kv_heads + c) * hd + e;
                            }
                            word |= static_cast<u64>(loopy_ld_act(reinterpret_cast<const uint16_t*>(src))) << (16u * j);
                        }
                        return word;
                    };
                    attn_v5_tile_direct<HD, PREC>(tile, tig, kmin, p, all_rows_ok, row0_ok, row1_ok, a.kq_scale, qf_lane, get_k, get_v, o, m0, m1, l0, l1);
                } else {
                    const __half* sk = reinterpret_cast<const __half*>(qf + 2u * kAttnQf);
                    const __half* sv = sk + (kTreeTiles * 16u) * HD;
                    const __half* sk_t = sk + (tile - tile_sm) * 16u * hd;
                    const __half* sv_t = sv + (tile - tile_sm) * 16u * hd;
                    const auto get_k = [&](uint32_t st, uint32_t h) -> u64 {
                        return *reinterpret_cast<const u64*>(sk_t + (grp + h * 8u) * hd + tig * 4u + st * 16u);
                    };
                    const auto get_v = [&](uint32_t oc) -> u64 {
                        return *reinterpret_cast<const u64*>(sv_t + grp * 16u + tig * 4u + oc * 128u);
                    };
                    attn_v5_tile_direct<HD, PREC>(tile, tig, kmin, p, all_rows_ok, row0_ok, row1_ok, a.kq_scale, qf_lane, get_k, get_v, o, m0, m1, l0, l1);
                }
            }
        }

        // Row sums of this warp's run.
        l0 = l0 + __shfl_xor_sync(0xFFFFFFFFu, l0, 1);
        l0 = l0 + __shfl_xor_sync(0xFFFFFFFFu, l0, 2);
        l1 = l1 + __shfl_xor_sync(0xFFFFFFFFu, l1, 1);
        l1 = l1 + __shfl_xor_sync(0xFFFFFFFFu, l1, 2);
        if (tig == 0u) {
            mrow[warp * 16u + grp] = m0;
            mrow[warp * 16u + grp + 8u] = m1;
            lrow[warp * 16u + grp] = l0;
            lrow[warp * 16u + grp + 8u] = l1;
        }
        __syncthreads();

        // Exact warp-order rescaling weights.
        float g0 = -INFINITY;
        float g1 = -INFINITY;
        #pragma unroll
        for (uint32_t w = 0u; w < kAttnWarps; ++w) {
            g0 = fmaxf(g0, mrow[w * 16u + grp]);
            g1 = fmaxf(g1, mrow[w * 16u + grp + 8u]);
        }
        const float f0 = m0 == g0 ? 1.0f : expf(m0 - g0);
        const float f1 = m1 == g1 ? 1.0f : expf(m1 - g1);

        float* part = a.part + ((static_cast<uint64_t>(tg) * a.n_kv_heads + c) * a.n_slice + sl) * stride;
        float* sm_merge = (a.spc == 1u)
            ? reinterpret_cast<float*>(qf)
            : reinterpret_cast<float*>(qf + 2u * kAttnQf);

        // XOR-swizzled 64-dim exact 0..7 warp merge directly to `part` (STS.64 + LDS.128 + STG.128).
        // 0 bank conflicts on both writes & reads; 2 chunks (4 barriers) for HD=128, 1 chunk (2) for HD=64.
        constexpr uint32_t kChunks = n_oct / 8u; // 2 for HD=128, 1 for HD=64
        const uint32_t out_row = threadIdx.x >> 4;
        const uint32_t out_col4 = (threadIdx.x & 15u) * 4u;
        const uint32_t sm_read_off = out_row * kFdV5MergeChunk + (out_col4 ^ ((out_row & 7u) << 3));
        #pragma unroll
        for (uint32_t ch = 0u; ch < kChunks; ++ch) {
            if (ch > 0u) {
                __syncthreads();
            }
            float* wbase = sm_merge + warp * (16u * kFdV5MergeChunk);
            #pragma unroll
            for (uint32_t loc = 0u; loc < 8u; ++loc) {
                const uint32_t oc = ch * 8u + loc;
                const uint32_t sw_off = ((loc ^ grp) << 3) + 2u * tig;
                *reinterpret_cast<float2*>(wbase + grp * kFdV5MergeChunk + sw_off) =
                    make_float2(o[oc][0] * f0, o[oc][1] * f0);
                *reinterpret_cast<float2*>(wbase + (grp + 8u) * kFdV5MergeChunk + sw_off) =
                    make_float2(o[oc][2] * f1, o[oc][3] * f1);
            }
            __syncthreads();
            float4 acc = *reinterpret_cast<const float4*>(sm_merge + sm_read_off);
            #pragma unroll
            for (uint32_t w = 1u; w < kAttnWarps; ++w) {
                const float4 v = *reinterpret_cast<const float4*>(sm_merge + w * (16u * kFdV5MergeChunk) + sm_read_off);
                acc.x += v.x;
                acc.y += v.y;
                acc.z += v.z;
                acc.w += v.w;
            }
            *reinterpret_cast<float4*>(part + out_row * hd + ch * 64u + out_col4) = acc;
        }

        if (threadIdx.x < 16u) {
            const uint32_t row = threadIdx.x;
            float gm = -INFINITY;
            #pragma unroll
            for (uint32_t w = 0u; w < kAttnWarps; ++w) {
                gm = fmaxf(gm, mrow[w * 16u + row]);
            }
            float lsum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < kAttnWarps; ++w) {
                const float mw = mrow[w * 16u + row];
                lsum += lrow[w * 16u + row] * (mw == gm ? 1.0f : expf(mw - gm));
            }
            part[16u * hd + row] = gm;
            part[16u * hd + 16u + row] = lsum;
        }
        if (sl + 1u < sl_active_end) {
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 2. Fast 1-pass deterministic merge + fused gate + INT8/INT16 quantization (0-ULP exact):
//    - Specialized NS=2 fast path (0 loops, overlapped part[0]+part[1]+gate loads)
//    - Specialized NS=4 fast path (zero DRAM reads on inactive slices 2..3 at short ctx;
//      overlapped part[0..1]+gate then part[2..3] at long ctx; exact 0->1->2->3 order; STACK==0)
//    - General NS=0 path for n_slice = 2..32 with sub-warp metadata sharing + empty-slice skip
//    - Fast warp-shuffle 16-warp block_max (replaces serial loop in glm_attn_merge_kernel)
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ float fd_block_max_16w(float v, float* red) {
    v = warp_max(v);
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    if (lane == 0u) {
        red[warp] = v;
    }
    __syncthreads();
    if (warp == 0u) {
        float m = lane < 16u ? red[lane] : 0.0f;
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 8));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
        if (lane == 0u) {
            red[0] = m;
        }
    }
    __syncthreads();
    return red[0];
}

template <int HD, int NS, bool FUSED, bool PDL = false>
__global__ void __launch_bounds__(FUSED ? 512 : 256) glm_attn_merge_v5_kernel(AttnMergeArgs a) {
    LOOPY_PDL_ENTRY_IF(PDL);
    __shared__ float red[16];
    constexpr uint32_t hd = static_cast<uint32_t>(HD);
    constexpr uint32_t kSub = hd / 8u;       // 16 for HD=128, 8 for HD=64
    constexpr uint32_t kChunks = 32u / kSub; // supports up to 32 slices in registers
    const uint32_t stride = attn_part_stride(hd);

    const uint32_t tg = blockIdx.y;
    const uint32_t group = a.n_heads / a.n_kv_heads;
    const uint32_t width = group * kSub;
    const uint32_t total = FUSED ? (width * a.n_kv_heads) : width;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t sub_base = lane & ~(kSub - 1u);

    const auto merge_row = [&](bool active, const float* part, uint32_t row, uint32_t oct, uint32_t d0,
                               uint32_t h, float r_out[8]) {
        float lsum = 0.0f;
        float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (NS == 2) {
            float m_my = -INFINITY;
            float l_my = 0.0f;
            if (active && oct < 2u) {
                const float* ps = part + static_cast<uint64_t>(oct) * stride;
                m_my = loopy_ld_act(ps + 16u * hd + row);
                l_my = loopy_ld_act(ps + 16u * hd + 16u + row);
            }
            const float m0 = __shfl_sync(0xFFFFFFFFu, m_my, sub_base);
            const float m1 = __shfl_sync(0xFFFFFFFFu, m_my, sub_base + 1u);
            const float l0 = __shfl_sync(0xFFFFFFFFu, l_my, sub_base);
            const float l1 = __shfl_sync(0xFFFFFFFFu, l_my, sub_base + 1u);
            if (active) {
                const float gm = fmaxf(m0, m1);
                const float f0 = (m0 == -INFINITY) ? 0.0f : (m0 == gm ? 1.0f : expf(m0 - gm));
                const float f1 = (m1 == -INFINITY) ? 0.0f : (m1 == gm ? 1.0f : expf(m1 - gm));
                if (m0 != -INFINITY) lsum += l0 * f0;
                if (m1 != -INFINITY) lsum += l1 * f1;
                float x0[8], x1[8], gate[8];
                if (m0 != -INFINITY) ld8_act(part + row * hd + d0, x0);
                if (m1 != -INFINITY) ld8_act(part + stride + row * hd + d0, x1);
                if (a.gate_off != kNone) {
                    ld8_parts(a.y, a.y_seg_stride, a.y_seg, static_cast<uint64_t>(tg) * a.y_stride + a.gate_off + h * hd + d0, gate);
                }
                if (m0 != -INFINITY) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) v[j] += x0[j] * f0;
                }
                if (m1 != -INFINITY) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) v[j] += x1[j] * f1;
                }
                if (a.gate_off != kNone) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) r_out[j] = v[j] / lsum * sigmoidf(gate[j]);
                } else {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) r_out[j] = v[j] / lsum;
                }
            }
        } else if constexpr (NS == 4) {
            float m_my = -INFINITY;
            float l_my = 0.0f;
            if (active && oct < 4u) {
                const float* ps = part + static_cast<uint64_t>(oct) * stride;
                m_my = loopy_ld_act(ps + 16u * hd + row);
                l_my = loopy_ld_act(ps + 16u * hd + 16u + row);
            }
            const float m0 = __shfl_sync(0xFFFFFFFFu, m_my, sub_base);
            const float m1 = __shfl_sync(0xFFFFFFFFu, m_my, sub_base + 1u);
            const float m2 = __shfl_sync(0xFFFFFFFFu, m_my, sub_base + 2u);
            const float m3 = __shfl_sync(0xFFFFFFFFu, m_my, sub_base + 3u);
            const float l0 = __shfl_sync(0xFFFFFFFFu, l_my, sub_base);
            const float l1 = __shfl_sync(0xFFFFFFFFu, l_my, sub_base + 1u);
            const float l2 = __shfl_sync(0xFFFFFFFFu, l_my, sub_base + 2u);
            const float l3 = __shfl_sync(0xFFFFFFFFu, l_my, sub_base + 3u);
            if (active) {
                const float gm = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
                const float f0 = (m0 == -INFINITY) ? 0.0f : (m0 == gm ? 1.0f : expf(m0 - gm));
                const float f1 = (m1 == -INFINITY) ? 0.0f : (m1 == gm ? 1.0f : expf(m1 - gm));
                const float f2 = (m2 == -INFINITY) ? 0.0f : (m2 == gm ? 1.0f : expf(m2 - gm));
                const float f3 = (m3 == -INFINITY) ? 0.0f : (m3 == gm ? 1.0f : expf(m3 - gm));
                if (m0 != -INFINITY) lsum += l0 * f0;
                if (m1 != -INFINITY) lsum += l1 * f1;
                if (m2 != -INFINITY) lsum += l2 * f2;
                if (m3 != -INFINITY) lsum += l3 * f3;

                float x0[8], x1[8], gate[8];
                if (m0 != -INFINITY) ld8_act(part + row * hd + d0, x0);
                if (m1 != -INFINITY) ld8_act(part + stride + row * hd + d0, x1);
                if (a.gate_off != kNone) {
                    ld8_parts(a.y, a.y_seg_stride, a.y_seg, static_cast<uint64_t>(tg) * a.y_stride + a.gate_off + h * hd + d0, gate);
                }
                if (m0 != -INFINITY) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) v[j] += x0[j] * f0;
                }
                if (m1 != -INFINITY) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) v[j] += x1[j] * f1;
                }
                if (m2 != -INFINITY || m3 != -INFINITY) {
                    if (m2 != -INFINITY) ld8_act(part + 2u * stride + row * hd + d0, x0);
                    if (m3 != -INFINITY) ld8_act(part + 3u * stride + row * hd + d0, x1);
                    if (m2 != -INFINITY) {
                        #pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) v[j] += x0[j] * f2;
                    }
                    if (m3 != -INFINITY) {
                        #pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) v[j] += x1[j] * f3;
                    }
                }
                if (a.gate_off != kNone) {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) r_out[j] = v[j] / lsum * sigmoidf(gate[j]);
                } else {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) r_out[j] = v[j] / lsum;
                }
            }
        } else {
            float m_reg[kChunks];
            float l_reg[kChunks];
            float gm = -INFINITY;
            #pragma unroll
            for (uint32_t ch = 0u; ch < kChunks; ++ch) {
                const uint32_t s = ch * kSub + oct;
                if (active && s < a.n_slice) {
                    const float* ps = part + static_cast<uint64_t>(s) * stride;
                    m_reg[ch] = loopy_ld_act(ps + 16u * hd + row);
                    l_reg[ch] = loopy_ld_act(ps + 16u * hd + 16u + row);
                    gm = fmaxf(gm, m_reg[ch]);
                } else {
                    m_reg[ch] = -INFINITY;
                    l_reg[ch] = 0.0f;
                }
            }
            #pragma unroll
            for (int off = static_cast<int>(kSub) / 2; off >= 1; off >>= 1) {
                gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, off));
            }
            float f_reg[kChunks];
            float lf_reg[kChunks];
            #pragma unroll
            for (uint32_t ch = 0u; ch < kChunks; ++ch) {
                const float mw = m_reg[ch];
                const float f = (mw == -INFINITY) ? 0.0f : (mw == gm ? 1.0f : expf(mw - gm));
                f_reg[ch] = f;
                lf_reg[ch] = l_reg[ch] * f;
            }
            for (uint32_t s = 0u; s < a.n_slice; ++s) {
                const uint32_t ch = s / kSub;
                const uint32_t src_lane = sub_base + (s & (kSub - 1u));
                const float mw = __shfl_sync(0xFFFFFFFFu, m_reg[ch], src_lane);
                const float fs = __shfl_sync(0xFFFFFFFFu, f_reg[ch], src_lane);
                const float lfs = __shfl_sync(0xFFFFFFFFu, lf_reg[ch], src_lane);
                if (active && mw != -INFINITY) {
                    lsum += lfs;
                    float x[8];
                    ld8_act(part + static_cast<uint64_t>(s) * stride + row * hd + d0, x);
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) v[j] += x[j] * fs;
                }
            }
            if (active) {
                if (a.gate_off != kNone) {
                    float gate[8];
                    ld8_parts(a.y, a.y_seg_stride, a.y_seg, static_cast<uint64_t>(tg) * a.y_stride + a.gate_off + h * hd + d0, gate);
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) r_out[j] = v[j] / lsum * sigmoidf(gate[j]);
                } else {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) r_out[j] = v[j] / lsum;
                }
            }
        }
    };

    float amax = 0.0f;
    float r[8];

    if constexpr (FUSED) {
        const uint32_t col = threadIdx.x;
        if ((threadIdx.x & ~31u) < total) {
            const bool active = col < total;
            const uint32_t c = active ? (col / width) : 0u;
            const uint32_t i = active ? (col - c * width) : 0u;
            const uint32_t row = i / kSub;
            const uint32_t oct = i - row * kSub;
            const float* part = a.part + (static_cast<uint64_t>(tg) * a.n_kv_heads + c) * a.n_slice * stride;
            merge_row(active, part, row, oct, oct * 8u, c * group + row, r);
            if (active) {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    amax = fmaxf(amax, fabsf(r[j]));
                }
            }
        }
        amax = fd_block_max_16w(amax, red);
        const float lim = a.quant.act16 != 0u ? 32639.0f : 127.0f;
        float scale = fmaxf(amax / lim, 5.9604645e-8f);
        if (a.quant.act16 == 0u) {
            scale = __half2float(__float2half_rn(scale));
            if (isinf(scale)) {
                scale = 65504.0f;
            }
        }
        if (threadIdx.x == 0u) {
            a.quant.scale[tg] = scale;
        }
        if (col < total) {
            const int32_t ilim = static_cast<int32_t>(lim);
            unsigned long long lo = 0ull;
            unsigned long long hi = 0ull;
            int32_t gs = 0;
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                int32_t code = __float2int_rn(r[j] / scale);
                code = max(-ilim, min(ilim, code));
                gs += code;
                const int32_t l = static_cast<int32_t>(static_cast<int8_t>(code & 0xFF));
                lo |= static_cast<unsigned long long>(static_cast<uint8_t>(l)) << (8u * j);
                hi |= static_cast<unsigned long long>(static_cast<uint8_t>((code - l) >> 8)) << (8u * j);
            }
            const uint32_t q = lane & 3u;
            const uint64_t at = static_cast<uint64_t>(tg) * a.quant.code_stride + warp * 256u
                + (q & 1u) * 128u + (lane >> 2) * 8u + (q >> 1) * 4u;
            *reinterpret_cast<uint32_t*>(a.quant.codes + at) = static_cast<uint32_t>(lo);
            *reinterpret_cast<uint32_t*>(a.quant.codes + at + 64u) = static_cast<uint32_t>(lo >> 32);
            if (a.quant.act16 != 0u) {
                *reinterpret_cast<uint32_t*>(a.quant.codes_hi + at) = static_cast<uint32_t>(hi);
                *reinterpret_cast<uint32_t*>(a.quant.codes_hi + at + 64u) = static_cast<uint32_t>(hi >> 32);
            }
            gs = warp_sum_i(gs);
            if (lane == 0u) {
                a.quant.gsum[static_cast<uint64_t>(tg) * a.quant.gsum_stride + warp] = gs;
            }
        }
        return;
    }

    const uint32_t c = blockIdx.x;
    const float* part = a.part + (static_cast<uint64_t>(tg) * a.n_kv_heads + c) * a.n_slice * stride;
    for (uint32_t base = 0u; base < total; base += blockDim.x) {
        if (base + (threadIdx.x & ~31u) >= total) {
            break;
        }
        const uint32_t col = base + threadIdx.x;
        const bool active = col < total;
        const uint32_t row = active ? (col / kSub) : 0u;
        const uint32_t oct = active ? (col - row * kSub) : (lane & (kSub - 1u));
        const uint32_t h = c * group + row;
        merge_row(active, part, row, oct, oct * 8u, h, r);
        if (active) {
            st8(a.out + static_cast<uint64_t>(tg) * a.n_heads * hd + h * hd + oct * 8u, r);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 3. Host launch helpers for Wave 5.5 target KV, zero-spill attention, and fast merge.
// ---------------------------------------------------------------------------------------------

cudaError_t launch_kv_v5(const Launcher& ln, const KvArgs& kv, uint32_t n_tok) {
    ln.tag = "kv";
    const dim3 grid(kv.n_kv_heads, n_tok);
    if (kv.head_dim == 64u) {
        return ln.pdl
            ? ln.run(glm_kv_v5_kernel<64, true>, grid, dim3(32), 0, kv)
            : ln.run(glm_kv_v5_kernel<64, false>, grid, dim3(32), 0, kv);
    }
    return ln.pdl
        ? ln.run(glm_kv_v5_kernel<128, true>, grid, dim3(32), 0, kv)
        : ln.run(glm_kv_v5_kernel<128, false>, grid, dim3(32), 0, kv);
}

cudaError_t launch_attn_v5(
    const Launcher& ln, const char* tag, AttnMmaArgs at, float* out, uint32_t gate_off, VecArgs* quant
) {
    at.tpc = 1u;
    at.direct = at.tree != nullptr && env_u32("LOOPY_GLIMMER_TREE_DIRECT", 0u) != 0u;
    at.single_out = out;
    at.gate = gate_off;

    // Keep spc == 1 for SMEM-tree passes so dynamic SMEM stays <= 41 KB (< 48 KB default limit).
    const uint32_t max_cta_per_sm = env_u32("LOOPY_GLIMMER_ATTN_MAX_CTA_PER_SM", 3u);
    at.spc = 1u;
    if (!(at.tree != nullptr && !at.direct)) {
        while (at.spc < at.n_slice && at.n_kv_heads * at.n_tok * ((at.n_slice + at.spc - 1u) / at.spc) > ln.n_sm * max_cta_per_sm) {
            at.spc *= 2u;
        }
    }
    const uint32_t nz = (at.n_slice + at.spc - 1u) / at.spc;
    const uint32_t adapt_mode = target_attn_adaptive_mode();
    const bool layer_adapt = (at.n_slice > 2u)
        && ((at.window == 0u && adapt_mode >= 1u) || (at.window != 0u && adapt_mode >= 2u));
    const uint32_t adapt_tiles = layer_adapt ? env_u32("LOOPY_GLIMMER_ATTN_ADAPT_TILES", 64u) : 0u;

    const uint32_t stage_mode = env_u32("LOOPY_GLIMMER_ATTN_V5_STAGE", 0u);
    const bool stage = (stage_mode == 1u) ? true
                     : (stage_mode == 2u) ? false
                     : (stage_mode == 3u) ? (at.n_kv_heads * at.n_tok * (nz < 2u ? nz : 2u) <= ln.n_sm)
                     : (at.n_kv_heads * at.n_tok * nz <= ln.n_sm);
    const dim3 grid(at.n_kv_heads, at.n_tok, nz);
    const size_t smem = attn_v5_smem(at.head_dim, at.tree != nullptr, at.direct, at.spc);
    const AttnV5Args v5_args{at, adapt_tiles};
    ln.tag = tag;

    const auto dispatch_prec = [&](auto dim, auto pdl_c, auto prec_c) {
        constexpr int HD = decltype(dim)::value;
        constexpr bool P = decltype(pdl_c)::value;
        constexpr int PR = decltype(prec_c)::value;
        if (at.append.st != nullptr) {
            return ln.run(glm_attn_mma_v5_kernel<HD, true, PR, false, true, P>, grid, dim3(256), smem, v5_args);
        }
        if (at.direct) {
            return ln.run(glm_attn_mma_v5_kernel<HD, true, PR, true, false, P>, grid, dim3(256), smem, v5_args);
        }
        return stage
            ? ln.run(glm_attn_mma_v5_kernel<HD, true, PR, false, false, P>, grid, dim3(256), smem, v5_args)
            : ln.run(glm_attn_mma_v5_kernel<HD, false, PR, false, false, P>, grid, dim3(256), smem, v5_args);
    };
    const auto dispatch = [&](auto dim, auto pdl_c) {
        constexpr int HD = decltype(dim)::value;
        if (at.prec == 1u) return dispatch_prec(dim, pdl_c, std::integral_constant<int, 1>{});
        if constexpr (HD == 128) {
            if (at.prec == 2u) return dispatch_prec(dim, pdl_c, std::integral_constant<int, 2>{});
            if (at.prec == 3u) return dispatch_prec(dim, pdl_c, std::integral_constant<int, 3>{});
            if (at.prec == 4u) return dispatch_prec(dim, pdl_c, std::integral_constant<int, 4>{});
        }
        return dispatch_prec(dim, pdl_c, std::integral_constant<int, 0>{});
    };
    const auto dispatch_pdl = [&](auto dim) {
        return ln.pdl ? dispatch(dim, std::true_type{}) : dispatch(dim, std::false_type{});
    };
    GLM_TRY((at.head_dim == 64u
        ? dispatch_pdl(std::integral_constant<int, 64>{})
        : dispatch_pdl(std::integral_constant<int, 128>{})));

    AttnMergeArgs mg = {};
    mg.part = at.part;
    mg.y = at.y;
    mg.out = out;
    mg.y_seg_stride = at.y_seg_stride;
    mg.y_seg = at.y_seg;
    mg.y_stride = at.y_stride;
    mg.gate_off = gate_off;
    mg.n_tok = at.n_tok;
    mg.n_heads = at.n_heads;
    mg.n_kv_heads = at.n_kv_heads;
    mg.head_dim = at.head_dim;
    mg.tpc = 1u;
    mg.n_slice = at.n_slice;
    ln.tag = "attn_merge";

    const auto dispatch_merge = [&](auto dim, auto ns_c, auto fused_c) {
        constexpr int HD = decltype(dim)::value;
        constexpr int NS = decltype(ns_c)::value;
        constexpr bool F = decltype(fused_c)::value;
        const dim3 mgrid = F ? dim3(1u, at.n_tok) : dim3(at.n_kv_heads, at.n_tok);
        const dim3 mblk = F ? dim3(512u) : dim3(256u);
        return ln.pdl
            ? ln.run(glm_attn_merge_v5_kernel<HD, NS, F, true>, mgrid, mblk, 0, mg)
            : ln.run(glm_attn_merge_v5_kernel<HD, NS, F, false>, mgrid, mblk, 0, mg);
    };
    const auto dispatch_ns = [&](auto dim, auto fused_c) {
        if (at.n_slice == 2u) {
            return dispatch_merge(dim, std::integral_constant<int, 2>{}, fused_c);
        }
        if (at.n_slice == 4u) {
            return dispatch_merge(dim, std::integral_constant<int, 4>{}, fused_c);
        }
        return dispatch_merge(dim, std::integral_constant<int, 0>{}, fused_c);
    };
    if (quant && quant->k <= 4096u && env_u32("LOOPY_GLIMMER_FUSE_ATTN", 1u)) {
        mg.quant = *quant;
        quant->codes = nullptr;
        return at.head_dim == 64u
            ? dispatch_ns(std::integral_constant<int, 64>{}, std::true_type{})
            : dispatch_ns(std::integral_constant<int, 128>{}, std::true_type{});
    }
    return at.head_dim == 64u
        ? dispatch_ns(std::integral_constant<int, 64>{}, std::false_type{})
        : dispatch_ns(std::integral_constant<int, 128>{}, std::false_type{});
}
