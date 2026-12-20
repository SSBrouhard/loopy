#pragma once
// High-occupancy zero-spill FlashDecoding + QKV-prep + deterministic 1-pass merge kernels
// for Muse Glimmer target attention (100% bit-exact across T001 and R016..R064).
// Included inside the anonymous namespace of glimmer.cu right before attn_slices().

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

// Fast coalesced KV norm + RoPE + fragment-order write (bit-identical to write_kv).
template <int HD>
__device__ __forceinline__ void fd_write_kv(const KvArgs& a, uint32_t c, uint32_t t, uint32_t pos, uint32_t lane) {
    constexpr uint32_t hd = static_cast<uint32_t>(HD);
    constexpr uint32_t epl = hd / 32u;
    const uint64_t at = static_cast<uint64_t>(t) * a.y_stride + static_cast<uint64_t>(c) * hd + lane * epl;
    float k[4];
    float v[4];
    fd_head_load<epl>(a.y, a.y_seg_stride, a.y_seg, at + a.k_off, k);
    head_norm_rope(k, epl, lane, hd, a.k_norm, a.eps, a.freq, pos, a.neox);
    fd_head_load<epl>(a.y, a.y_seg_stride, a.y_seg, at + a.v_off, v);

    // Pack K in frag16 order with coalesced 64-bit (HD=128) or 32-bit (HD=64) stores.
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
        store_k_frag(a.kv_k + krow);
        const uint64_t vtile = (static_cast<uint64_t>(pos / 16u) * a.n_kv_heads + c) * hd * 16u;
        const uint32_t vslot = frag16(pos & 15u);
        #pragma unroll
        for (uint32_t j = 0u; j < epl; ++j) {
            const uint32_t e = lane * epl + j;
            a.kv_v[vtile + e * 16u + vslot] = __float2half_rn(v[j]);
        }
        return;
    }
    const uint64_t row = (static_cast<uint64_t>(pos) * a.n_kv_heads + c) * hd + lane * epl;
    if constexpr (epl == 4u) {
        *reinterpret_cast<uint2*>(a.kv_k + row) = make_uint2(pack_h2(k[0], k[1]), pack_h2(k[2], k[3]));
        *reinterpret_cast<uint2*>(a.kv_v + row) = make_uint2(pack_h2(v[0], v[1]), pack_h2(v[2], v[3]));
    } else {
        *reinterpret_cast<uint32_t*>(a.kv_k + row) = pack_h2(k[0], k[1]);
        *reinterpret_cast<uint32_t*>(a.kv_v + row) = pack_h2(v[0], v[1]);
    }
}

// ---------------------------------------------------------------------------------------------
// 1. Fused QKV prep: replaces glm_kv_kernel at 0 extra launches, computing Q norm+RoPE+hi/lo
//    fragments ONCE per (token, kv_head) instead of redundantly across every FlashDecoding slice.
// ---------------------------------------------------------------------------------------------

template <int HD, int PREC>
__device__ __host__ __forceinline__ constexpr uint32_t fd_qf_plane() {
    return (static_cast<uint32_t>(HD) / 16u) * 32u * 4u;
}

template <int HD, int PREC>
__device__ __host__ __forceinline__ constexpr uint32_t fd_qf_words() {
    return (PREC == 1 || PREC == 3) ? fd_qf_plane<HD, PREC>() : (2u * fd_qf_plane<HD, PREC>());
}

struct QkvPrepArgs {
    KvArgs kv;
    const float* q_norm;    // [head_dim]
    uint32_t* q_frag;       // [n_tok][n_kv_heads][fd_qf_words]
    uint32_t q_off;
    uint32_t n_tok;
    uint32_t n_heads;
};

template <int HD, int PREC, bool PDL = false>
__global__ void __launch_bounds__(256, 2) glm_qkv_prep_kernel(QkvPrepArgs a) {
    constexpr uint32_t kPlane = fd_qf_plane<HD, PREC>();
    constexpr uint32_t kWords = fd_qf_words<HD, PREC>();
    constexpr uint32_t hd = static_cast<uint32_t>(HD);
    constexpr uint32_t epl = hd / 32u;
    __shared__ __align__(16) uint32_t sm_qf[kWords];
    LOOPY_PDL_ENTRY_IF(PDL);

    const uint32_t c = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t group = a.n_heads / a.kv.n_kv_heads;
    const uint32_t pos = loopy_ld_act(&a.kv.st->pos0)
        + (a.kv.tree != nullptr ? loopy_ld_act(&a.kv.tree->depth[t]) : t);

    // When group == 16, all kWords slots are overwritten by r = 0..15.
    if (group < 16u) {
        for (uint32_t i = threadIdx.x; i < kWords; i += 256u) {
            sm_qf[i] = 0u;
        }
        __syncthreads();
    }

    // Warps 0..7 process Q heads r = warp, warp + 8, ...
    for (uint32_t r = warp; r < group; r += 8u) {
        float qv[4];
        fd_head_load<epl>(
            a.kv.y, a.kv.y_seg_stride, a.kv.y_seg,
            static_cast<uint64_t>(t) * a.kv.y_stride + a.q_off + (c * group + r) * hd + lane * epl,
            qv
        );
        head_norm_rope(qv, epl, lane, hd, a.q_norm, a.kv.eps, a.kv.freq, pos, a.kv.neox);
        #pragma unroll
        for (uint32_t jj = 0u; jj < epl; jj += 2u) {
            const uint32_t e = lane * epl + jj;
            const uint32_t er = e & 15u;
            const uint32_t slot = (((e >> 4) * 8u + (r & 7u)) * 4u + ((er & 7u) >> 1)) * 4u
                + (r >> 3) + 2u * (er >> 3);
            if constexpr (PREC == 1) {
                sm_qf[slot] = pack_h2(qv[jj], qv[jj + 1u]);
            } else if constexpr (PREC == 2) {
                sm_qf[slot] = f32_to_tf32(qv[jj]);
                sm_qf[kPlane + slot] = f32_to_tf32(qv[jj + 1u]);
            } else if constexpr (PREC == 3) {
                sm_qf[slot] = pack_bf2(qv[jj], qv[jj + 1u]);
            } else {
                float h0, l0, h1, l1;
                split_h(qv[jj], h0, l0);
                split_h(qv[jj + 1u], h1, l1);
                sm_qf[slot] = pack_h2(h0, h1);
                sm_qf[kPlane + slot] = pack_h2(l0, l1);
            }
        }
    }

    // Run K/V prep on an idle warp if group < 8, else on warp 0.
    const uint32_t kv_warp = group < 8u ? group : 0u;
    if (warp == kv_warp) {
        fd_write_kv<HD>(a.kv, c, t, pos, lane);
    }

    __syncthreads();

    // Coalesced 128-bit flush of Q fragments to L2-resident q_frag buffer.
    uint4* dst4 = reinterpret_cast<uint4*>(
        a.q_frag + (static_cast<uint64_t>(t) * a.kv.n_kv_heads + c) * kWords
    );
    const uint4* src4 = reinterpret_cast<const uint4*>(sm_qf);
    constexpr uint32_t kVec4 = kWords / 4u;
    for (uint32_t i = threadIdx.x; i < kVec4; i += 256u) {
        dst4[i] = src4[i];
    }
}

// ---------------------------------------------------------------------------------------------
// 2. Shared tile-step math & direct slice output write (100% bit-exact across all pass shapes).
// ---------------------------------------------------------------------------------------------

struct AttnFdArgs {
    const GlmStep* st;
    const uint32_t* q_frag; // [n_tok][n_kv_heads][fd_qf_words]
    const __half* kv_k;
    const __half* kv_v;
    float* part;            // [n_tok][n_kv_heads][n_slice][16 * HD + 32]
    const GlmTree* tree;
    const __half* node_k;
    const __half* node_v;
    uint32_t n_tok;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t window;
    uint32_t n_slice;
    uint32_t spc;
    float kq_scale;
};

template <int HD, int PREC, typename GetK, typename GetV>
__device__ __forceinline__ void fd_tile_step(
    uint32_t tile, uint32_t lane, uint32_t tig,
    uint32_t fa, uint32_t la, uint32_t fb, uint32_t lb,
    float kq_scale, const uint32_t* q_ptr,
    GetK&& get_k, GetV&& get_v,
    float o[HD / 8][4], float& m0, float& m1, float& l0, float& l1
) {
    using u64 = unsigned long long;
    constexpr uint32_t n_step = static_cast<uint32_t>(HD) / 16u;
    constexpr uint32_t n_oct = static_cast<uint32_t>(HD) / 8u;
    constexpr uint32_t kPlane = fd_qf_plane<HD, PREC>();

    float sc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    #pragma unroll 2
    for (uint32_t st = 0u; st < n_step; ++st) {
        const uint4 ah = loopy_ld_act(reinterpret_cast<const uint4*>(q_ptr + (st * 32u + lane) * 4u));
        const u64 b0 = get_k(st, 0u);
        const u64 b1 = get_k(st, 1u);
        if constexpr (PREC == 2) {
            const uint4 ao = loopy_ld_act(reinterpret_cast<const uint4*>(q_ptr + kPlane + (st * 32u + lane) * 4u));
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
                const uint4 al = loopy_ld_act(reinterpret_cast<const uint4*>(q_ptr + kPlane + (st * 32u + lane) * 4u));
                mma_f16(sc[0], al.x, al.y, al.z, al.w, static_cast<uint32_t>(b0), static_cast<uint32_t>(b0 >> 32));
                mma_f16(sc[1], al.x, al.y, al.z, al.w, static_cast<uint32_t>(b1), static_cast<uint32_t>(b1 >> 32));
            }
        }
    }

    float t0m = -INFINITY;
    float t1m = -INFINITY;
    #pragma unroll
    for (uint32_t oc = 0u; oc < 2u; ++oc) {
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t key = tile * 16u + oc * 8u + 2u * tig + (i & 1u);
            const bool in = i < 2u ? (key >= fa && key <= la) : (key >= fb && key <= lb);
            const float v = in ? sc[oc][i] * kq_scale : -INFINITY;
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

    uint32_t ph[4];
    uint32_t pl[4];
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

    #pragma unroll
    for (uint32_t oc = 0u; oc < n_oct; ++oc) {
        const u64 b = get_v(oc);
        if constexpr (PREC == 2) {
            const uint32_t b_lo_u = static_cast<uint32_t>(b);
            const uint32_t b_hi_u = static_cast<uint32_t>(b >> 32);
            const float2 v_lo = __half22float2(*reinterpret_cast<const __half2*>(&b_lo_u));
            const float2 v_hi = __half22float2(*reinterpret_cast<const __half2*>(&b_hi_u));
            mma_tf32(o[oc], ph[0], ph[1], ph[2], ph[3], __float_as_uint(v_lo.x), __float_as_uint(v_hi.x));
            mma_tf32(o[oc], pl[0], pl[1], pl[2], pl[3], __float_as_uint(v_lo.y), __float_as_uint(v_hi.y));
        } else if constexpr (PREC == 3 || PREC == 4) {
            mma_bf16(o[oc], ph[0], ph[1], ph[2], ph[3], h2_to_bf2(static_cast<uint32_t>(b)), h2_to_bf2(static_cast<uint32_t>(b >> 32)));
        } else {
            mma_f16(o[oc], ph[0], ph[1], ph[2], ph[3], static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32));
            if constexpr (PREC == 0) {
                mma_f16(o[oc], pl[0], pl[1], pl[2], pl[3], static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32));
            }
        }
    }
}

template <int HD>
__device__ __forceinline__ void fd_write_slice_part(
    float* part, uint32_t grp, uint32_t tig,
    const float o[HD / 8][4], float m0, float m1, float l0, float l1
) {
    constexpr uint32_t hd = static_cast<uint32_t>(HD);
    constexpr uint32_t n_oct = hd / 8u;
    l0 = l0 + __shfl_xor_sync(0xFFFFFFFFu, l0, 1);
    l0 = l0 + __shfl_xor_sync(0xFFFFFFFFu, l0, 2);
    l1 = l1 + __shfl_xor_sync(0xFFFFFFFFu, l1, 1);
    l1 = l1 + __shfl_xor_sync(0xFFFFFFFFu, l1, 2);
    #pragma unroll
    for (uint32_t oc = 0u; oc < n_oct; ++oc) {
        *reinterpret_cast<float2*>(part + grp * hd + oc * 8u + 2u * tig) = make_float2(o[oc][0], o[oc][1]);
        *reinterpret_cast<float2*>(part + (grp + 8u) * hd + oc * 8u + 2u * tig) = make_float2(o[oc][2], o[oc][3]);
    }
    if (tig == 0u) {
        part[16u * hd + grp] = m0;
        part[16u * hd + grp + 8u] = m1;
        part[16u * hd + 16u + grp] = l0;
        part[16u * hd + 16u + grp + 8u] = l1;
    }
}

template <int HD>
__device__ __forceinline__ void fd_write_empty_slice(float* part, uint32_t lane) {
    constexpr uint32_t hd = static_cast<uint32_t>(HD);
    if (lane < 16u) {
        part[16u * hd + lane] = -INFINITY;
        part[16u * hd + 16u + lane] = 0.0f;
    }
}

// Direct tail-tile step for tree passes (runs ONLY on the 1..3 tiles >= pos0 / 16 of the final slice).
template <int HD, int PREC>
__device__ __forceinline__ void fd_tree_tail_loop(
    const AttnFdArgs& a, uint32_t c, uint32_t t, uint32_t pos0, uint32_t p,
    uint32_t tile0, uint32_t tile1, uint32_t lane, uint32_t grp, uint32_t tig,
    uint32_t fa, uint32_t la, uint32_t fb, uint32_t lb, const uint32_t* q_ptr,
    float o[HD / 8][4], float& m0, float& m1, float& l0, float& l1
) {
    using u64 = unsigned long long;
    constexpr uint32_t hd = static_cast<uint32_t>(HD);
    for (uint32_t tile = tile0; tile < tile1; ++tile) {
        const auto get_k = [&](uint32_t st, uint32_t h) -> u64 {
            const uint32_t pos = tile * 16u + grp + h * 8u;
            if (pos > p) return 0ull;
            if (pos >= pos0) {
                const uint32_t node = loopy_ld_act(&a.tree->anc[t][pos - pos0]);
                return loopy_ld_act(reinterpret_cast<const u64*>(
                    a.node_k + (static_cast<uint64_t>(node) * a.n_kv_heads + c) * hd + tig * 4u + st * 16u));
            }
            return loopy_ld_act(reinterpret_cast<const u64*>(
                a.kv_k + (static_cast<uint64_t>(pos) * a.n_kv_heads + c) * hd + tig * 4u + st * 16u));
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
                    src = a.kv_v + ((static_cast<uint64_t>(tile) * a.n_kv_heads + c) * hd + e) * 16u + slot;
                } else {
                    const uint32_t node = loopy_ld_act(&a.tree->anc[t][pos - pos0]);
                    src = a.node_v + (static_cast<uint64_t>(node) * a.n_kv_heads + c) * hd + e;
                }
                word |= static_cast<u64>(loopy_ld_act(reinterpret_cast<const uint16_t*>(src))) << (16u * j);
            }
            return word;
        };
        fd_tile_step<HD, PREC>(tile, lane, tig, fa, la, fb, lb, a.kq_scale, q_ptr, get_k, get_v, o, m0, m1, l0, l1);
    }
}

// ---------------------------------------------------------------------------------------------
// 3. Single-warp-per-CTA FlashDecoding (WT=1): 0 SMEM, 0 __syncthreads(), STACK=0.
//    Saturates 16..64 SMs even on T001 (n=1), and used for small n when WT=1 gives best occupancy.
// ---------------------------------------------------------------------------------------------

template <int HD, int PREC, bool PDL = false>
__global__ void __launch_bounds__(32, 8) glm_attn_fd_single_kernel(AttnFdArgs a) {
    LOOPY_PDL_ENTRY_IF(PDL);
    using u64 = unsigned long long;
    constexpr uint32_t hd = static_cast<uint32_t>(HD);
    constexpr uint32_t n_oct = hd / 8u;
    constexpr uint32_t kWords = fd_qf_words<HD, PREC>();
    const uint32_t stride = attn_part_stride(hd);

    const uint32_t c = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t group = a.n_heads / a.n_kv_heads;
    const uint32_t pos0 = loopy_ld_act(&a.st->pos0);
    const bool tree = a.tree != nullptr;
    const uint32_t p = tree ? (pos0 + loopy_ld_act(&a.tree->depth[t])) : (pos0 + t);
    const uint32_t kmin = (a.window != 0u && p + 1u > a.window) ? (p + 1u - a.window) : 0u;
    const uint32_t t_first = kmin / 16u;
    const uint32_t n_tiles = p / 16u - t_first + 1u;
    const uint32_t tile_sm = tree ? (pos0 / 16u) : 0xFFFFFFFFu;

    const uint32_t fa = grp < group ? kmin : 1u;
    const uint32_t la = grp < group ? p : 0u;
    const uint32_t fb = (grp + 8u) < group ? kmin : 1u;
    const uint32_t lb = (grp + 8u) < group ? p : 0u;

    const uint32_t sl_first = blockIdx.z * a.spc;
    const uint32_t sl_end = min(a.n_slice, sl_first + a.spc);
    const uint32_t* q_ptr = a.q_frag + (static_cast<uint64_t>(t) * a.n_kv_heads + c) * kWords;
    const uint64_t k_oct = static_cast<uint64_t>(8u) * a.n_kv_heads * hd;

    for (uint32_t sl = sl_first; sl < sl_end; ++sl) {
        const uint32_t run0 = t_first + static_cast<uint32_t>(static_cast<uint64_t>(sl) * n_tiles / a.n_slice);
        const uint32_t run1 = t_first + static_cast<uint32_t>(static_cast<uint64_t>(sl + 1u) * n_tiles / a.n_slice);
        float* part = a.part + ((static_cast<uint64_t>(t) * a.n_kv_heads + c) * a.n_slice + sl) * stride;
        if (run0 >= run1) {
            fd_write_empty_slice<HD>(part, lane);
            continue;
        }

        float o[n_oct][4];
        #pragma unroll
        for (uint32_t i = 0u; i < n_oct; ++i) {
            o[i][0] = 0.0f; o[i][1] = 0.0f; o[i][2] = 0.0f; o[i][3] = 0.0f;
        }
        float m0 = -INFINITY;
        float m1 = -INFINITY;
        float l0 = 0.0f;
        float l1 = 0.0f;

        const uint32_t fast_end = min(run1, tile_sm);
        for (uint32_t tile = run0; tile < fast_end; ++tile) {
            const __half* k0 = a.kv_k + (static_cast<uint64_t>(tile * 16u + grp) * a.n_kv_heads + c) * hd + tig * 4u;
            const __half* vt = a.kv_v + (static_cast<uint64_t>(tile) * a.n_kv_heads + c) * hd * 16u + grp * 16u + tig * 4u;
            const auto get_k = [&](uint32_t st, uint32_t h) -> u64 {
                return loopy_ld_act(reinterpret_cast<const u64*>(k0 + h * k_oct + st * 16u));
            };
            const auto get_v = [&](uint32_t oc) -> u64 {
                return loopy_ld_act(reinterpret_cast<const u64*>(vt + oc * 128u));
            };
            fd_tile_step<HD, PREC>(tile, lane, tig, fa, la, fb, lb, a.kq_scale, q_ptr, get_k, get_v, o, m0, m1, l0, l1);
        }
        if (tree && run1 > tile_sm) {
            fd_tree_tail_loop<HD, PREC>(
                a, c, t, pos0, p, max(run0, tile_sm), run1, lane, grp, tig, fa, la, fb, lb, q_ptr, o, m0, m1, l0, l1
            );
        }
        fd_write_slice_part<HD>(part, grp, tig, o, m0, m1, l0, l1);
    }
}

// ---------------------------------------------------------------------------------------------
// 4. Shared-KV Multi-Token FlashDecoding (WT=2 or 4 tokens/CTA):
//    WT warps share bank-conflict-free double-buffered cp.async.cg K/V tiles in SMEM (~17 KB),
//    cutting KV L2/DRAM traffic by WT x while keeping 100% bit-exact parity with WT=1 (T001)!
// ---------------------------------------------------------------------------------------------

template <int HD, int PREC, int WT, bool PDL = false>
__global__ void __launch_bounds__(WT * 32, WT == 4 ? 3 : 4) glm_attn_fd_shared_kernel(AttnFdArgs a) {
    using u64 = unsigned long long;
    constexpr uint32_t hd = static_cast<uint32_t>(HD);
    constexpr uint32_t n_oct = hd / 8u;
    constexpr uint32_t kWords = fd_qf_words<HD, PREC>();
    const uint32_t stride = attn_part_stride(hd);
    constexpr uint32_t kKStride = hd + 16u;       // +32B row padding -> 0 bank conflicts on LDS.64
    constexpr uint32_t kKStage = 16u * kKStride;
    constexpr uint32_t kVStage = hd * 16u;
    constexpr uint32_t kChunks16 = (16u * hd) / 8u; // 16-byte chunks per K or V tile (256 for HD=128, 128 for HD=64)
    constexpr uint32_t kThreads = static_cast<uint32_t>(WT) * 32u;

    __shared__ __align__(16) __half s_k[2][kKStage];
    __shared__ __align__(16) __half s_v[2][kVStage];
    __shared__ uint32_t s_lo[WT];
    __shared__ uint32_t s_hi[WT];
    LOOPY_PDL_ENTRY_IF(PDL);

    const uint32_t c = blockIdx.x;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t tig = lane & 3u;
    const uint32_t t = blockIdx.y * static_cast<uint32_t>(WT) + warp;
    const bool valid = t < a.n_tok;
    const uint32_t group = a.n_heads / a.n_kv_heads;
    const uint32_t pos0 = loopy_ld_act(&a.st->pos0);
    const bool tree = a.tree != nullptr;
    const uint32_t tile_sm = tree ? (pos0 / 16u) : 0xFFFFFFFFu;

    uint32_t p = 0u;
    uint32_t kmin = 0u;
    uint32_t t_first = 0u;
    uint32_t n_tiles = 0u;
    uint32_t fa = 1u, la = 0u, fb = 1u, lb = 0u;
    const uint32_t* q_ptr = nullptr;
    if (valid) {
        p = tree ? (pos0 + loopy_ld_act(&a.tree->depth[t])) : (pos0 + t);
        kmin = (a.window != 0u && p + 1u > a.window) ? (p + 1u - a.window) : 0u;
        t_first = kmin / 16u;
        n_tiles = p / 16u - t_first + 1u;
        fa = grp < group ? kmin : 1u;
        la = grp < group ? p : 0u;
        fb = (grp + 8u) < group ? kmin : 1u;
        lb = (grp + 8u) < group ? p : 0u;
        q_ptr = a.q_frag + (static_cast<uint64_t>(t) * a.n_kv_heads + c) * kWords;
    }

    const auto fetch_tile = [&](uint32_t tile, uint32_t stg) {
        const __half* kv_v_tile = a.kv_v + (static_cast<uint64_t>(tile) * a.n_kv_heads + c) * kVStage;
        constexpr uint32_t kRowChunks = hd / 8u; // 16 for HD=128, 8 for HD=64
        #pragma unroll
        for (uint32_t idx = threadIdx.x; idx < kChunks16; idx += kThreads) {
            const uint32_t lk = idx / kRowChunks;
            const uint32_t col8 = (idx - lk * kRowChunks) * 8u;
            const __half* src_k = a.kv_k + (static_cast<uint64_t>(tile * 16u + lk) * a.n_kv_heads + c) * hd + col8;
            __half* dst_k = &s_k[stg][lk * kKStride + col8];
            const __half* src_v = kv_v_tile + idx * 8u;
            __half* dst_v = &s_v[stg][idx * 8u];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            cp_async16(dst_k, src_k);
            cp_async16(dst_v, src_v);
#else
            *reinterpret_cast<uint4*>(dst_k) = loopy_ld_act(reinterpret_cast<const uint4*>(src_k));
            *reinterpret_cast<uint4*>(dst_v) = loopy_ld_act(reinterpret_cast<const uint4*>(src_v));
#endif
        }
    };

    const uint32_t sl_first = blockIdx.z * a.spc;
    const uint32_t sl_end = min(a.n_slice, sl_first + a.spc);

    for (uint32_t sl = sl_first; sl < sl_end; ++sl) {
        if (sl > sl_first) {
            __syncthreads();
        }
        uint32_t run0 = 0u;
        uint32_t run1 = 0u;
        uint32_t fast_end = 0u;
        if (valid) {
            run0 = t_first + static_cast<uint32_t>(static_cast<uint64_t>(sl) * n_tiles / a.n_slice);
            run1 = t_first + static_cast<uint32_t>(static_cast<uint64_t>(sl + 1u) * n_tiles / a.n_slice);
            fast_end = min(run1, tile_sm);
        }
        if (lane == 0u) {
            s_lo[warp] = (valid && run0 < fast_end) ? run0 : 0xFFFFFFFFu;
            s_hi[warp] = (valid && run0 < fast_end) ? fast_end : 0u;
        }
        __syncthreads();

        uint32_t cta_lo = s_lo[0];
        uint32_t cta_hi = s_hi[0];
        #pragma unroll
        for (int w = 1; w < WT; ++w) {
            cta_lo = min(cta_lo, s_lo[w]);
            cta_hi = max(cta_hi, s_hi[w]);
        }

        float o[n_oct][4];
        #pragma unroll
        for (uint32_t i = 0u; i < n_oct; ++i) {
            o[i][0] = 0.0f; o[i][1] = 0.0f; o[i][2] = 0.0f; o[i][3] = 0.0f;
        }
        float m0 = -INFINITY;
        float m1 = -INFINITY;
        float l0 = 0.0f;
        float l1 = 0.0f;

        if (cta_lo < cta_hi) {
            fetch_tile(cta_lo, 0u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            cp_async_commit();
            cp_async_wait<0>();
#endif
            __syncthreads();

            uint32_t stg = 0u;
            for (uint32_t tile = cta_lo; tile < cta_hi; ++tile) {
                const bool more = (tile + 1u) < cta_hi;
                if (more) {
                    fetch_tile(tile + 1u, stg ^ 1u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    cp_async_commit();
#endif
                }
                if (valid && tile >= run0 && tile < fast_end) {
                    const __half* sk_cur = &s_k[stg][0];
                    const __half* sv_cur = &s_v[stg][0];
                    const auto get_k = [&](uint32_t st, uint32_t h) -> u64 {
                        return *reinterpret_cast<const u64*>(sk_cur + (grp + h * 8u) * kKStride + tig * 4u + st * 16u);
                    };
                    const auto get_v = [&](uint32_t oc) -> u64 {
                        return *reinterpret_cast<const u64*>(sv_cur + oc * 128u + grp * 16u + tig * 4u);
                    };
                    fd_tile_step<HD, PREC>(
                        tile, lane, tig, fa, la, fb, lb, a.kq_scale, q_ptr, get_k, get_v, o, m0, m1, l0, l1
                    );
                }
                if (more) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    cp_async_wait<0>();
#endif
                    __syncthreads();
                }
                stg ^= 1u;
            }
        }

        if (valid) {
            float* part = a.part + ((static_cast<uint64_t>(t) * a.n_kv_heads + c) * a.n_slice + sl) * stride;
            if (run0 >= run1) {
                fd_write_empty_slice<HD>(part, lane);
            } else {
                if (tree && run1 > tile_sm) {
                    fd_tree_tail_loop<HD, PREC>(
                        a, c, t, pos0, p, max(run0, tile_sm), run1, lane, grp, tig, fa, la, fb, lb, q_ptr, o, m0, m1, l0, l1
                    );
                }
                fd_write_slice_part<HD>(part, grp, tig, o, m0, m1, l0, l1);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 5. Fast 1-pass deterministic FlashDecoding merge + fused gate + INT8/INT16 quantization:
//    - Sub-warp metadata sharing (16x fewer m/l loads and parallel expf across kSub lanes)
//    - Deadlock-free empty-slice skip (0 DRAM reads for empty slices)
//    - Exact 0..n_slice-1 reduction order + fast warp-shuffle block_max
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

template <int HD, bool FUSED, bool PDL = false>
__global__ void __launch_bounds__(FUSED ? 512 : 256) glm_attn_merge_fd_kernel(AttnMergeArgs a) {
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
            const uint32_t d0 = oct * 8u;
            const float* part = a.part + (static_cast<uint64_t>(tg) * a.n_kv_heads + c) * a.n_slice * stride;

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

            float lsum = 0.0f;
            float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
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
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        v[j] += x[j] * fs;
                    }
                }
            }

            if (active) {
                const uint32_t h = c * group + row;
                if (a.gate_off != kNone) {
                    float gate[8];
                    ld8_parts(a.y, a.y_seg_stride, a.y_seg, static_cast<uint64_t>(tg) * a.y_stride + a.gate_off + h * hd + d0, gate);
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        r[j] = v[j] / lsum * sigmoidf(gate[j]);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        r[j] = v[j] / lsum;
                    }
                }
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
        const uint32_t col = base + threadIdx.x;
        if (base + (threadIdx.x & ~31u) >= total) {
            break;
        }
        const bool active = col < total;
        const uint32_t row = active ? (col / kSub) : 0u;
        const uint32_t oct = active ? (col - row * kSub) : (lane & (kSub - 1u));
        const uint32_t d0 = oct * 8u;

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

        float lsum = 0.0f;
        float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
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
                for (uint32_t j = 0u; j < 8u; ++j) {
                    v[j] += x[j] * fs;
                }
            }
        }
        if (active) {
            const uint32_t h = c * group + row;
            if (a.gate_off != kNone) {
                float gate[8];
                ld8_parts(a.y, a.y_seg_stride, a.y_seg, static_cast<uint64_t>(tg) * a.y_stride + a.gate_off + h * hd + d0, gate);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    r[j] = v[j] / lsum * sigmoidf(gate[j]);
                }
            } else {
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    r[j] = v[j] / lsum;
                }
            }
            st8(a.out + static_cast<uint64_t>(tg) * a.n_heads * hd + h * hd + d0, r);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 6. Host launch helpers for the FlashDecoding target attention path.
// ---------------------------------------------------------------------------------------------

bool target_attn_fd_enabled() {
    return env_u32("LOOPY_GLIMMER_ATTN_FD", 1u) != 0u;
}

cudaError_t launch_qkv_prep(
    const Launcher& ln, const KvArgs& kv, const float* q_norm, uint32_t* q_frag,
    uint32_t n_tok, uint32_t n_heads, uint32_t prec
) {
    QkvPrepArgs a = {};
    a.kv = kv;
    a.q_norm = q_norm;
    a.q_frag = q_frag;
    a.q_off = 0u;
    a.n_tok = n_tok;
    a.n_heads = n_heads;
    const dim3 grid(kv.n_kv_heads, n_tok);
    ln.tag = "qkv_prep";
    const auto dispatch_prec = [&](auto dim, auto pdl_c, auto prec_c) {
        constexpr int HD = decltype(dim)::value;
        constexpr int PR = decltype(prec_c)::value;
        constexpr bool P = decltype(pdl_c)::value;
        return ln.run(glm_qkv_prep_kernel<HD, PR, P>, grid, dim3(256), 0, a);
    };
    const auto dispatch = [&](auto dim, auto pdl_c) {
        constexpr int HD = decltype(dim)::value;
        if (prec == 1u) return dispatch_prec(dim, pdl_c, std::integral_constant<int, 1>{});
        if constexpr (HD == 128) {
            if (prec == 2u) return dispatch_prec(dim, pdl_c, std::integral_constant<int, 2>{});
            if (prec == 3u) return dispatch_prec(dim, pdl_c, std::integral_constant<int, 3>{});
            if (prec == 4u) return dispatch_prec(dim, pdl_c, std::integral_constant<int, 4>{});
        }
        return dispatch_prec(dim, pdl_c, std::integral_constant<int, 0>{});
    };
    const auto dispatch_pdl = [&](auto dim) {
        return ln.pdl ? dispatch(dim, std::true_type{}) : dispatch(dim, std::false_type{});
    };
    return kv.head_dim == 64u
        ? dispatch_pdl(std::integral_constant<int, 64>{})
        : dispatch_pdl(std::integral_constant<int, 128>{});
}

cudaError_t launch_attn_fd(
    const Launcher& ln, const char* tag, const AttnMmaArgs& at, const uint32_t* q_frag,
    float* out, uint32_t gate_off, VecArgs* quant
) {
    const uint32_t fd_wt_env = env_u32("LOOPY_GLIMMER_ATTN_FD_WT", 0u);
    const bool fd_shared = env_u32("LOOPY_GLIMMER_ATTN_FD_SHARED", 1u) != 0u;
    uint32_t wt = 1u;
    if (fd_shared && at.n_tok >= 2u) {
        if (fd_wt_env == 1u || fd_wt_env == 2u || fd_wt_env == 4u) {
            wt = fd_wt_env;
        } else {
            const uint32_t ctas4 = at.n_kv_heads * ((at.n_tok + 3u) / 4u) * at.n_slice;
            const uint32_t ctas2 = at.n_kv_heads * ((at.n_tok + 1u) / 2u) * at.n_slice;
            if (at.n_tok >= 4u && ctas4 >= ln.n_sm) {
                wt = 4u;
            } else if (ctas2 >= ln.n_sm) {
                wt = 2u;
            } else {
                wt = 1u;
            }
        }
    }

    const uint32_t n_tb = (at.n_tok + wt - 1u) / wt;
    const uint32_t max_cta_per_sm = env_u32("LOOPY_GLIMMER_ATTN_FD_MAX_CTA_PER_SM", 4u);
    uint32_t spc = 1u;
    while (spc < at.n_slice && at.n_kv_heads * n_tb * ((at.n_slice + spc - 1u) / spc) > ln.n_sm * max_cta_per_sm) {
        spc *= 2u;
    }
    const uint32_t nz = (at.n_slice + spc - 1u) / spc;

    AttnFdArgs fd = {};
    fd.st = at.st;
    fd.q_frag = q_frag;
    fd.kv_k = at.kv_k;
    fd.kv_v = at.kv_v;
    fd.part = at.part;
    fd.tree = at.tree;
    fd.node_k = at.node_k;
    fd.node_v = at.node_v;
    fd.n_tok = at.n_tok;
    fd.n_heads = at.n_heads;
    fd.n_kv_heads = at.n_kv_heads;
    fd.window = at.window;
    fd.n_slice = at.n_slice;
    fd.spc = spc;
    fd.kq_scale = at.kq_scale;

    const dim3 grid(at.n_kv_heads, n_tb, nz);
    ln.tag = tag;

    const auto dispatch_wt = [&](auto dim, auto pdl_c, auto prec_c) {
        constexpr int HD = decltype(dim)::value;
        constexpr int PR = decltype(prec_c)::value;
        constexpr bool P = decltype(pdl_c)::value;
        if (wt == 4u) {
            return ln.run(glm_attn_fd_shared_kernel<HD, PR, 4, P>, grid, dim3(128), 0, fd);
        }
        if (wt == 2u) {
            return ln.run(glm_attn_fd_shared_kernel<HD, PR, 2, P>, grid, dim3(64), 0, fd);
        }
        return ln.run(glm_attn_fd_single_kernel<HD, PR, P>, grid, dim3(32), 0, fd);
    };
    const auto dispatch = [&](auto dim, auto pdl_c) {
        constexpr int HD = decltype(dim)::value;
        if (at.prec == 1u) return dispatch_wt(dim, pdl_c, std::integral_constant<int, 1>{});
        if constexpr (HD == 128) {
            if (at.prec == 2u) return dispatch_wt(dim, pdl_c, std::integral_constant<int, 2>{});
            if (at.prec == 3u) return dispatch_wt(dim, pdl_c, std::integral_constant<int, 3>{});
            if (at.prec == 4u) return dispatch_wt(dim, pdl_c, std::integral_constant<int, 4>{});
        }
        return dispatch_wt(dim, pdl_c, std::integral_constant<int, 0>{});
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

    const auto dispatch_merge = [&](auto dim, auto fused_c) {
        constexpr int HD = decltype(dim)::value;
        constexpr bool F = decltype(fused_c)::value;
        const dim3 mgrid = F ? dim3(1u, at.n_tok) : dim3(at.n_kv_heads, at.n_tok);
        const dim3 mblk = F ? dim3(512u) : dim3(256u);
        return ln.pdl
            ? ln.run(glm_attn_merge_fd_kernel<HD, F, true>, mgrid, mblk, 0, mg)
            : ln.run(glm_attn_merge_fd_kernel<HD, F, false>, mgrid, mblk, 0, mg);
    };
    if (quant && quant->k <= 4096u && env_u32("LOOPY_GLIMMER_FUSE_ATTN", 1u)) {
        mg.quant = *quant;
        quant->codes = nullptr;
        return at.head_dim == 64u
            ? dispatch_merge(std::integral_constant<int, 64>{}, std::true_type{})
            : dispatch_merge(std::integral_constant<int, 128>{}, std::true_type{});
    }
    return at.head_dim == 64u
        ? dispatch_merge(std::integral_constant<int, 64>{}, std::false_type{})
        : dispatch_merge(std::integral_constant<int, 128>{}, std::false_type{});
}
