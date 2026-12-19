// Inkling 2 non-weight kernels (`ShaderSuite::Inkling2Ops`), compiled as COMMON + this file.
// Includes: RMSNorm, residual depth attention (`ink2_mix`), loop controllers (`ink2_ctrl_inv_rms`,
// `ink2_loop_ctrl_down`, `ink2_loop_ctrl_apply_norm`, `ink2_ctrl_concat_rms`), short convs +
// residual/block push (`ink2_short_conv_resid`, `ink2_hist_update`), attention prep + split-K
// decode + prefill attention (`ink2_attn_prep`, `ink2_attn_decode_split`, `ink2_attn_decode_merge`,
// `ink2_attn_prefill`).

#define INK2_QT_F32   0u
#define INK2_QT_BF16 30u

#define INK2_MIX_MAX_STATES 16u
#define INK2_MIX_MAX_Q       4u
#define INK2_MAX_CONV        8u
#define INK2_MAX_GQA         8u

inline float ink2o_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float ink2o_red32(float v) {
    return simd_sum(v);
}

inline float ink2o_tg_sum_256(float val, uint sgid, uint lane, threadgroup float* sg_sums) {
    float out = tg_sum_256(val, sgid, lane, sg_sums);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

// ============================================================================
// 1. RMSNorm (`ink2_rms_norm`)
// ============================================================================

struct Ink2NormParams {
    uint dim;
    uint n_rows;
    uint x_stride;
    uint out_stride;
    uint has_w;
    float eps;
    uint _pad[2];
};

kernel void ink2_rms_norm(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant Ink2NormParams& p [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_sums[8];
    if (r >= p.n_rows) return;
    device const float* xr = x + size_t(r) * p.x_stride;
    device float* yr = out + size_t(r) * p.out_stride;
    bool aligned4 = ((p.dim | p.x_stride | p.out_stride) & 3u) == 0u;

    float ss = 0.0f;
    if (aligned4) {
        uint d4 = p.dim >> 2;
        device const float4* xr4 = (device const float4*)xr;
        for (uint i = tid; i < d4; i += 256u) {
            float4 v = xr4[i];
            ss = fma(v.w, v.w, fma(v.z, v.z, fma(v.y, v.y, fma(v.x, v.x, ss))));
        }
        ss = tg_sum_256(ss, sgid, lane, sg_sums);
        float inv = rsqrt(ss / float(p.dim) + p.eps);
        device float4* yr4 = (device float4*)yr;
        device const float4* w4 = (device const float4*)w;
        for (uint i = tid; i < d4; i += 256u) {
            float4 y = xr4[i] * inv;
            if (p.has_w != 0u) y *= w4[i];
            yr4[i] = y;
        }
    } else {
        for (uint i = tid; i < p.dim; i += 256u) {
            float v = xr[i];
            ss = fma(v, v, ss);
        }
        ss = tg_sum_256(ss, sgid, lane, sg_sums);
        float inv = rsqrt(ss / float(p.dim) + p.eps);
        for (uint i = tid; i < p.dim; i += 256u) {
            float y = xr[i] * inv;
            if (p.has_w != 0u) y *= w[i];
            yr[i] = y;
        }
    }
}

// ============================================================================
// 2. Depth residual mix (`ink2_mix`)
//    States 0..n_blocks-1 live in `blocks_arena` at byte offsets `state_offs` (already
//    weightless-RMSNorm'd, newest first). State `n_blocks` is `cur` (RMSNorm'd on the fly
//    with `mix_eps`). Computes `n_queries <= 4` weighted averages at once.
// ============================================================================

struct Ink2MixParams {
    uint n_tok;
    uint d;
    uint n_blocks;
    uint n_queries;
    uint block_t_stride;
    uint cur_stride;
    uint out_t_stride;
    uint out_q_stride;
    float mix_eps;
    float scale;
    uint _pad[2];
    uint state_offs[INK2_MIX_MAX_STATES];
};

kernel void ink2_mix(
    device const float* blocks_arena [[buffer(0)]],
    device const float* cur [[buffer(1)]],
    device const float* queries [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Ink2MixParams& p [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_sums[8];
    threadgroup float sg_sums_q[INK2_MIX_MAX_Q * 8];
    threadgroup float weights[INK2_MIX_MAX_Q * INK2_MIX_MAX_STATES];
    threadgroup float sg_sums_all[INK2_MIX_MAX_STATES * INK2_MIX_MAX_Q * 8];
    if (t >= p.n_tok) return;

    bool aligned4 = ((p.d | p.cur_stride | p.block_t_stride | p.out_t_stride | p.out_q_stride) & 3u) == 0u;
    for (uint k = 0u; k < p.n_blocks; ++k) {
        if ((p.state_offs[k] & 15u) != 0u) aligned4 = false;
    }

    device const float* curt = cur + size_t(t) * p.cur_stride;
    float ss = 0.0f;
    if (aligned4) {
        uint d4 = p.d >> 2;
        device const float4* curt4 = (device const float4*)curt;
        for (uint i = tid; i < d4; i += 256u) {
            float4 v = curt4[i];
            ss = fma(v.w, v.w, fma(v.z, v.z, fma(v.y, v.y, fma(v.x, v.x, ss))));
        }
    } else {
        for (uint i = tid; i < p.d; i += 256u) {
            float v = curt[i];
            ss = fma(v, v, ss);
        }
    }
    ss = ink2o_tg_sum_256(ss, sgid, lane, sg_sums);
    float inv_cur = rsqrt(ss / float(p.d) + p.mix_eps);

    uint n_states = p.n_blocks + 1u;
    if (aligned4) {
    {
        // All states' query dots in one pass (no barrier per state). Each (state, query)
        // reduction runs the same lane order, simd_sum and cross-simdgroup sum as the serial loop.
        device const float4* qbase4 = (device const float4*)queries;
        uint d4b = p.d >> 2;
        for (uint k0 = 0u; k0 < n_states; k0 += 4u) {
            float qdot[4][INK2_MIX_MAX_Q];
            for (uint kk = 0u; kk < 4u; ++kk)
                for (uint q = 0u; q < INK2_MIX_MAX_Q; ++q) qdot[kk][q] = 0.0f;
            device const float4* st4[4];
            float ksc[4];
            for (uint kk = 0u; kk < 4u; ++kk) {
                uint k = min(k0 + kk, n_states - 1u);
                device const float* st = (k < p.n_blocks)
                    ? ((device const float*)((device const uchar*)blocks_arena + p.state_offs[k]) + size_t(t) * p.block_t_stride)
                    : curt;
                st4[kk] = (device const float4*)st;
                ksc[kk] = (k < p.n_blocks) ? 1.0f : inv_cur;
            }
            for (uint i = tid; i < d4b; i += 256u) {
                float4 sv[4];
                for (uint kk = 0u; kk < 4u; ++kk) sv[kk] = st4[kk][i] * ksc[kk];
                for (uint q = 0u; q < p.n_queries; ++q) {
                    float4 qv = qbase4[size_t(q) * d4b + i];
                    for (uint kk = 0u; kk < 4u; ++kk)
                        qdot[kk][q] = fma(sv[kk].w, qv.w, fma(sv[kk].z, qv.z, fma(sv[kk].y, qv.y, fma(sv[kk].x, qv.x, qdot[kk][q]))));
                }
            }
            for (uint kk = 0u; kk < 4u; ++kk) {
                uint k = k0 + kk;
                if (k >= n_states) break;
                for (uint q = 0u; q < p.n_queries; ++q) {
                    float sg_tot = simd_sum(qdot[kk][q]);
                    if (lane == 0u) sg_sums_all[(k * INK2_MIX_MAX_Q + q) * 8u + sgid] = sg_tot;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0u) {
            for (uint k = 0u; k < n_states; ++k) {
                for (uint q = 0u; q < p.n_queries; ++q) {
                    float total = simd_sum((lane < 8u) ? sg_sums_all[(k * INK2_MIX_MAX_Q + q) * 8u + lane] : 0.0f);
                    if (lane == 0u) weights[q * INK2_MIX_MAX_STATES + k] = total * p.scale;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    } else {
    for (uint k = 0u; k < n_states; ++k) {
        device const float* st = (k < p.n_blocks)
            ? ((device const float*)((device const uchar*)blocks_arena + p.state_offs[k]) + size_t(t) * p.block_t_stride)
            : curt;
        float kscale = (k < p.n_blocks) ? 1.0f : inv_cur;
        float qdot[INK2_MIX_MAX_Q];
        for (uint q = 0u; q < INK2_MIX_MAX_Q; ++q) qdot[q] = 0.0f;
        if (aligned4) {
            uint d4 = p.d >> 2;
            device const float4* st4 = (device const float4*)st;
            device const float4* qbase4 = (device const float4*)queries;
            for (uint i = tid; i < d4; i += 256u) {
                float4 sv = st4[i] * kscale;
                for (uint q = 0u; q < p.n_queries; ++q) {
                    float4 qv = qbase4[size_t(q) * d4 + i];
                    qdot[q] = fma(sv.w, qv.w, fma(sv.z, qv.z, fma(sv.y, qv.y, fma(sv.x, qv.x, qdot[q]))));
                }
            }
        } else {
            for (uint i = tid; i < p.d; i += 256u) {
                float sv = st[i] * kscale;
                for (uint q = 0u; q < p.n_queries; ++q) {
                    qdot[q] = fma(sv, queries[size_t(q) * p.d + i], qdot[q]);
                }
            }
        }
        for (uint q = 0u; q < p.n_queries; ++q) {
            float sg_tot = simd_sum(qdot[q]);
            if (lane == 0u) sg_sums_q[q * 8u + sgid] = sg_tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0u) {
            for (uint q = 0u; q < p.n_queries; ++q) {
                float total = simd_sum((lane < 8u) ? sg_sums_q[q * 8u + lane] : 0.0f);
                if (lane == 0u) weights[q * INK2_MIX_MAX_STATES + k] = total * p.scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    }

    if (tid == 0u) {
        for (uint q = 0u; q < p.n_queries; ++q) {
            uint base = q * INK2_MIX_MAX_STATES;
            float mx = -INFINITY;
            for (uint k = 0u; k < n_states; ++k) mx = max(mx, weights[base + k]);
            float sum = 0.0f;
            for (uint k = 0u; k < n_states; ++k) {
                float e = exp(weights[base + k] - mx);
                weights[base + k] = e;
                sum += e;
            }
            float inv = 1.0f / sum;
            for (uint k = 0u; k < n_states; ++k) weights[base + k] *= inv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (aligned4) {
        uint d4 = p.d >> 2;
        for (uint i = tid; i < d4; i += 256u) {
            float4 acc[INK2_MIX_MAX_Q];
            for (uint q = 0u; q < INK2_MIX_MAX_Q; ++q) acc[q] = float4(0.0f);
            for (uint k = 0u; k < n_states; ++k) {
                device const float* st = (k < p.n_blocks)
                    ? ((device const float*)((device const uchar*)blocks_arena + p.state_offs[k]) + size_t(t) * p.block_t_stride)
                    : curt;
                float4 sv = ((device const float4*)st)[i];
                if (k == p.n_blocks) sv *= inv_cur;
                for (uint q = 0u; q < p.n_queries; ++q) {
                    acc[q] = fma(weights[q * INK2_MIX_MAX_STATES + k], sv, acc[q]);
                }
            }
            for (uint q = 0u; q < p.n_queries; ++q) {
                ((device float4*)(out + size_t(q) * p.out_q_stride + size_t(t) * p.out_t_stride))[i] = acc[q];
            }
        }
    } else {
        for (uint i = tid; i < p.d; i += 256u) {
            float acc[INK2_MIX_MAX_Q];
            for (uint q = 0u; q < p.n_queries; ++q) acc[q] = 0.0f;
            for (uint k = 0u; k < n_states; ++k) {
                device const float* st = (k < p.n_blocks)
                    ? ((device const float*)((device const uchar*)blocks_arena + p.state_offs[k]) + size_t(t) * p.block_t_stride)
                    : curt;
                float sv = (k < p.n_blocks) ? st[i] : (st[i] * inv_cur);
                for (uint q = 0u; q < p.n_queries; ++q) {
                    acc[q] = fma(weights[q * INK2_MIX_MAX_STATES + k], sv, acc[q]);
                }
            }
            for (uint q = 0u; q < p.n_queries; ++q) {
                out[size_t(q) * p.out_q_stride + size_t(t) * p.out_t_stride + i] = acc[q];
            }
        }
    }
}

// ============================================================================
// 3. Loop Controllers (`ink2_ctrl_inv_rms`, `ink2_loop_ctrl_down`,
//    `ink2_loop_ctrl_apply_norm`, `ink2_ctrl_apply_val`, `ink2_ctrl_rms_norm`,
//    `ink2_ctrl_concat_rms`)
// ============================================================================

struct Ink2CtrlDownParams {
    uint n_tok;
    uint d;
    uint rank;
    uint n_ctrls;
    uint cur_c_stride;
    uint cur_t_stride;
    uint msg_c_stride;
    uint msg_t_stride;
    uint g_c_stride;
    uint g_t_stride;
    uint w_row_bytes;
    uint ks;
    float mix_eps;
    uint _pad[3];
};

kernel void ink2_ctrl_inv_rms(
    device const float* cur [[buffer(0)]],
    device const float* msg [[buffer(1)]],
    device float* inv_out [[buffer(2)]],
    constant Ink2CtrlDownParams& p [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_sums[8];
    uint c = tgpig.x;
    uint t = tgpig.y;
    if (c >= p.n_ctrls || t >= p.n_tok) return;

    device const float* xc = cur + size_t(c) * p.cur_c_stride + size_t(t) * p.cur_t_stride;
    device const float* xm = msg + size_t(c) * p.msg_c_stride + size_t(t) * p.msg_t_stride;
    bool aligned4 = ((p.d | p.cur_c_stride | p.cur_t_stride | p.msg_c_stride | p.msg_t_stride) & 3u) == 0u;
    float sc = 0.0f, sm = 0.0f;
    if (aligned4) {
        uint d4 = p.d >> 2;
        device const float4* xc4 = (device const float4*)xc;
        device const float4* xm4 = (device const float4*)xm;
        for (uint i = tid; i < d4; i += 256u) {
            float4 vc = xc4[i], vm = xm4[i];
            sc = fma(vc.w, vc.w, fma(vc.z, vc.z, fma(vc.y, vc.y, fma(vc.x, vc.x, sc))));
            sm = fma(vm.w, vm.w, fma(vm.z, vm.z, fma(vm.y, vm.y, fma(vm.x, vm.x, sm))));
        }
    } else {
        for (uint i = tid; i < p.d; i += 256u) {
            float vc = xc[i], vm = xm[i];
            sc = fma(vc, vc, sc);
            sm = fma(vm, vm, sm);
        }
    }
    sc = ink2o_tg_sum_256(sc, sgid, lane, sg_sums);
    sm = ink2o_tg_sum_256(sm, sgid, lane, sg_sums);
    if (tid == 0u) {
        uint o = (c * p.n_tok + t) * 2u;
        inv_out[o] = rsqrt(sc / float(p.d) + p.mix_eps);
        inv_out[o + 1u] = rsqrt(sm / float(p.d) + p.mix_eps);
    }
}

inline float ink2o_red16(float v) {
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

template <uint NT>
inline void ink2o_ctrl_down_body(
    device const uchar* w0, device const uchar* w1, device const uchar* w2,
    device const float* cur, device const float* msg, device const float* inv_ctrl,
    device float* g_out, constant Ink2CtrlDownParams& p,
    uint2 tgpig, uint sgid, uint lane, threadgroup float* part)
{
    uint c = tgpig.y;
    if (c >= p.n_ctrls) return;
    device const uchar* w = (c == 0u ? w0 : (c == 1u ? w1 : w2));

    uint hid = sgid * 2u + (lane >> 4);
    uint sub = lane & 15u;
    uint ks = p.ks;
    uint kidx = hid % ks;
    uint rg = hid / ks;
    uint rows_per_tg = 2u * (8u / ks);
    uint row0 = tgpig.x * rows_per_tg + rg * 2u;
    if (row0 >= p.rank) return;

    device const uchar* rp[2];
    rp[0] = w + size_t(row0) * p.w_row_bytes;
    rp[1] = w + size_t(min(row0 + 1u, p.rank - 1u)) * p.w_row_bytes;

    device const float* c_base = cur + size_t(c) * p.cur_c_stride;
    device const float* m_base = msg + size_t(c) * p.msg_c_stride;
    uint cols = 2u * p.d;
    bool aligned64 = (cols & 63u) == 0u;

    for (uint t0 = 0u; t0 < p.n_tok; t0 += NT) {
        uint nt = min(NT, p.n_tok - t0);
        float invc[NT], invm[NT];
        for (uint t = 0u; t < NT; ++t) {
            if (t < nt) {
                uint o = (c * p.n_tok + t0 + t) * 2u;
                invc[t] = inv_ctrl[o];
                invm[t] = inv_ctrl[o + 1u];
            } else {
                invc[t] = 1.0f;
                invm[t] = 1.0f;
            }
        }
        float acc[2u * NT];
        for (uint i = 0u; i < 2u * NT; ++i) acc[i] = 0.0f;

        if (aligned64) {
            uint nstep = cols >> 6;
            for (uint st = kidx; st < nstep; st += ks) {
                uint k = st * 64u + sub * 4u;
                bool is_msg = k >= p.d;
                uint lk = is_msg ? (k - p.d) : k;
                float4 wv[2];
                for (uint r = 0u; r < 2u; ++r) {
                    if (FC_QUANT_TYPE == INK2_QT_BF16) {
                        ushort4 uv = *(device const ushort4*)(rp[r] + k * 2u);
                        wv[r] = float4(bf16_to_float(uv.x), bf16_to_float(uv.y), bf16_to_float(uv.z), bf16_to_float(uv.w));
                    } else {
                        wv[r] = *(device const float4*)(rp[r] + k * 4u);
                    }
                }
                for (uint t = 0u; t < NT; ++t) {
                    if (t < nt) {
                        device const float* xb = (is_msg ? (m_base + size_t(t0 + t) * p.msg_t_stride) : (c_base + size_t(t0 + t) * p.cur_t_stride));
                        float4 xv = *(device const float4*)(xb + lk) * (is_msg ? invm[t] : invc[t]);
                        for (uint r = 0u; r < 2u; ++r) {
                            acc[r * NT + t] = fma(wv[r].w, xv.w, fma(wv[r].z, xv.z, fma(wv[r].y, xv.y, fma(wv[r].x, xv.x, acc[r * NT + t]))));
                        }
                    }
                }
            }
        } else {
            uint nstep = (cols + 15u) >> 4;
            for (uint st = kidx; st < nstep; st += ks) {
                uint k = st * 16u + sub;
                bool valid = k < cols;
                bool is_msg = k >= p.d;
                uint lk = is_msg ? (k - p.d) : k;
                float wv[2];
                for (uint r = 0u; r < 2u; ++r) {
                    if (!valid) { wv[r] = 0.0f; continue; }
                    wv[r] = (FC_QUANT_TYPE == INK2_QT_BF16)
                        ? bf16_to_float(*((device const ushort*)rp[r] + k))
                        : *((device const float*)rp[r] + k);
                }
                for (uint t = 0u; t < NT; ++t) {
                    if (t < nt && valid) {
                        float xv = (is_msg
                            ? m_base[size_t(t0 + t) * p.msg_t_stride + lk] * invm[t]
                            : c_base[size_t(t0 + t) * p.cur_t_stride + lk] * invc[t]);
                        for (uint r = 0u; r < 2u; ++r) acc[r * NT + t] = fma(wv[r], xv, acc[r * NT + t]);
                    }
                }
            }
        }

        for (uint i = 0u; i < 2u * NT; ++i) acc[i] = ink2o_red16(acc[i]);
        if (ks == 2u) {
            uint k0 = hid & 1u;
            for (uint i = 0u; i < 2u * NT; ++i) {
                float other = simd_shuffle_xor(acc[i], 16u);
                if (k0 == 0u) acc[i] += other;
            }
        } else if (ks > 2u) {
            if (sub == 0u) {
                for (uint i = 0u; i < 2u * NT; ++i) part[hid * (2u * NT) + i] = acc[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (kidx == 0u && sub == 0u) {
                for (uint i = 0u; i < 2u * NT; ++i) {
                    float v = part[hid * (2u * NT) + i];
                    for (uint k = 1u; k < ks; ++k) v += part[(hid + k) * (2u * NT) + i];
                    acc[i] = v;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (kidx == 0u && sub == 0u) {
            for (uint r = 0u; r < 2u; ++r) {
                uint row = row0 + r;
                if (row >= p.rank) break;
                for (uint t = 0u; t < nt; ++t) {
                    g_out[size_t(c) * p.g_c_stride + size_t(t0 + t) * p.g_t_stride + row] = acc[r * NT + t];
                }
            }
        }
        if (ks > 2u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void ink2_loop_ctrl_down(
    device const uchar* w0 [[buffer(0)]],
    device const uchar* w1 [[buffer(1)]],
    device const uchar* w2 [[buffer(2)]],
    device const float* cur [[buffer(3)]],
    device const float* msg [[buffer(4)]],
    device const float* inv_ctrl [[buffer(5)]],
    device float* g_out [[buffer(6)]],
    constant Ink2CtrlDownParams& p [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[8u * 2u * 8u];
    if (FC_N_TOK == 1u) ink2o_ctrl_down_body<1u>(w0, w1, w2, cur, msg, inv_ctrl, g_out, p, tgpig, sgid, lane, part);
    else if (FC_N_TOK == 2u) ink2o_ctrl_down_body<2u>(w0, w1, w2, cur, msg, inv_ctrl, g_out, p, tgpig, sgid, lane, part);
    else if (FC_N_TOK == 4u) ink2o_ctrl_down_body<4u>(w0, w1, w2, cur, msg, inv_ctrl, g_out, p, tgpig, sgid, lane, part);
    else ink2o_ctrl_down_body<8u>(w0, w1, w2, cur, msg, inv_ctrl, g_out, p, tgpig, sgid, lane, part);
}

struct Ink2CtrlApplyParams {
    uint n_tok;
    uint d;
    uint rank;
    uint n_ctrls;
    uint transposed;
    uint has_norm_w;
    uint cur_c_stride;
    uint cur_t_stride;
    uint msg_c_stride;
    uint msg_t_stride;
    uint g_c_stride;
    uint g_t_stride;
    uint out_c_stride;
    uint out_t_stride;
    uint norm_w_c_stride;
    float norm_eps;
};

template <uint NT>
inline void ink2o_ctrl_apply_val_body(
    device const uchar* g0, device const uchar* g1, device const uchar* g2,
    device const uchar* f0, device const uchar* f1, device const uchar* f2,
    device const float* cur, device const float* msg, device const float* g_in,
    device float* out, constant Ink2CtrlApplyParams& p,
    threadgroup float* g_tg,
    uint3 tgpig, uint tid)
{
    uint c = tgpig.y;
    uint t0 = tgpig.z * NT;
    if (c >= p.n_ctrls || t0 >= p.n_tok) return;
    uint nt = min(NT, p.n_tok - t0);
    uint i = tgpig.x * 64u + tid;

    for (uint pt = 0u; pt < NT; ++pt) {
        if (pt < nt) {
            device const float* gt = g_in + size_t(c) * p.g_c_stride + size_t(t0 + pt) * p.g_t_stride;
            for (uint r = tid; r < p.rank; r += 64u) {
                g_tg[pt * p.rank + r] = gt[r];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i >= p.d) return;

    device const uchar* wg = (c == 0u ? g0 : (c == 1u ? g1 : g2));
    device const uchar* wf = (c == 0u ? f0 : (c == 1u ? f1 : f2));
    float gain[NT], forget[NT];
    for (uint pt = 0u; pt < NT; ++pt) {
        gain[pt] = 0.0f;
        forget[pt] = 0.0f;
    }

    if (p.transposed != 0u) {
        for (uint r = 0u; r < p.rank; ++r) {
            size_t idx = size_t(r) * p.d + i;
            float gwt = (FC_QUANT_TYPE == INK2_QT_BF16)
                ? bf16_to_float(((device const ushort*)wg)[idx])
                : ((device const float*)wg)[idx];
            float fwt = (FC_QUANT_TYPE == INK2_QT_BF16)
                ? bf16_to_float(((device const ushort*)wf)[idx])
                : ((device const float*)wf)[idx];
            for (uint pt = 0u; pt < NT; ++pt) {
                if (pt < nt) {
                    float gr = g_tg[pt * p.rank + r];
                    gain[pt] = fma(gwt, gr, gain[pt]);
                    forget[pt] = fma(fwt, gr, forget[pt]);
                }
            }
        }
    } else if ((p.rank & 3u) == 0u) {
        size_t row = size_t(i) * p.rank;
        for (uint r = 0u; r < p.rank; r += 4u) {
            float4 gw, fw;
            if (FC_QUANT_TYPE == INK2_QT_BF16) {
                ushort4 gu = *(device const ushort4*)((device const ushort*)wg + row + r);
                ushort4 fu = *(device const ushort4*)((device const ushort*)wf + row + r);
                gw = float4(bf16_to_float(gu.x), bf16_to_float(gu.y), bf16_to_float(gu.z), bf16_to_float(gu.w));
                fw = float4(bf16_to_float(fu.x), bf16_to_float(fu.y), bf16_to_float(fu.z), bf16_to_float(fu.w));
            } else {
                gw = *(device const float4*)((device const float*)wg + row + r);
                fw = *(device const float4*)((device const float*)wf + row + r);
            }
            for (uint pt = 0u; pt < NT; ++pt) {
                if (pt < nt) {
                    threadgroup const float* gp = g_tg + pt * p.rank + r;
                    float4 gr = float4(gp[0], gp[1], gp[2], gp[3]);
                    gain[pt] = fma(gw.w, gr.w, fma(gw.z, gr.z, fma(gw.y, gr.y, fma(gw.x, gr.x, gain[pt]))));
                    forget[pt] = fma(fw.w, gr.w, fma(fw.z, gr.z, fma(fw.y, gr.y, fma(fw.x, gr.x, forget[pt]))));
                }
            }
        }
    } else {
        size_t row = size_t(i) * p.rank;
        for (uint r = 0u; r < p.rank; ++r) {
            size_t idx = row + r;
            float gwt = (FC_QUANT_TYPE == INK2_QT_BF16)
                ? bf16_to_float(((device const ushort*)wg)[idx])
                : ((device const float*)wg)[idx];
            float fwt = (FC_QUANT_TYPE == INK2_QT_BF16)
                ? bf16_to_float(((device const ushort*)wf)[idx])
                : ((device const float*)wf)[idx];
            for (uint pt = 0u; pt < NT; ++pt) {
                if (pt < nt) {
                    float gr = g_tg[pt * p.rank + r];
                    gain[pt] = fma(gwt, gr, gain[pt]);
                    forget[pt] = fma(fwt, gr, forget[pt]);
                }
            }
        }
    }

    device const float* xc_base = cur + size_t(c) * p.cur_c_stride + size_t(t0) * p.cur_t_stride + i;
    device const float* xm_base = msg + size_t(c) * p.msg_c_stride + size_t(t0) * p.msg_t_stride + i;
    device float* yr_base = out + size_t(c) * p.out_c_stride + size_t(t0) * p.out_t_stride + i;
    for (uint pt = 0u; pt < NT; ++pt) {
        if (pt < nt) {
            float cv = xc_base[size_t(pt) * p.cur_t_stride];
            float mv = xm_base[size_t(pt) * p.msg_t_stride];
            float fg_t = tanh(clamp(forget[pt], -40.0f, 40.0f));
            float gn_t = tanh(clamp(gain[pt], -40.0f, 40.0f));
            yr_base[size_t(pt) * p.out_t_stride] = (cv - fg_t * cv) + gn_t * mv;
        }
    }
}

kernel void ink2_ctrl_apply_val(
    device const uchar* g0 [[buffer(0)]], device const uchar* g1 [[buffer(1)]], device const uchar* g2 [[buffer(2)]],
    device const uchar* f0 [[buffer(3)]], device const uchar* f1 [[buffer(4)]], device const uchar* f2 [[buffer(5)]],
    device const float* cur [[buffer(6)]],
    device const float* msg [[buffer(7)]],
    device const float* g_in [[buffer(8)]],
    device float* out [[buffer(9)]],
    constant Ink2CtrlApplyParams& p [[buffer(10)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float g_tg[8u * 256u];
    if (FC_N_TOK == 1u) {
        ink2o_ctrl_apply_val_body<1u>(g0, g1, g2, f0, f1, f2, cur, msg, g_in, out, p, g_tg, tgpig, tid);
    } else if (FC_N_TOK == 2u) {
        ink2o_ctrl_apply_val_body<2u>(g0, g1, g2, f0, f1, f2, cur, msg, g_in, out, p, g_tg, tgpig, tid);
    } else if (FC_N_TOK == 4u) {
        ink2o_ctrl_apply_val_body<4u>(g0, g1, g2, f0, f1, f2, cur, msg, g_in, out, p, g_tg, tgpig, tid);
    } else {
        ink2o_ctrl_apply_val_body<8u>(g0, g1, g2, f0, f1, f2, cur, msg, g_in, out, p, g_tg, tgpig, tid);
    }
}

kernel void ink2_ctrl_rms_norm(
    device const float* norm_w [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant Ink2CtrlApplyParams& p [[buffer(2)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_sums[8];
    uint c = tgpig.x;
    uint t = tgpig.y;
    if (c >= p.n_ctrls || t >= p.n_tok) return;

    device float* yr = out + size_t(c) * p.out_c_stride + size_t(t) * p.out_t_stride;
    device const float* nw = norm_w + size_t(c) * p.norm_w_c_stride;
    bool aligned4 = ((p.d | p.out_c_stride | p.out_t_stride | p.norm_w_c_stride) & 3u) == 0u;
    float ss = 0.0f;
    if (aligned4) {
        uint d4 = p.d >> 2;
        device const float4* yr4 = (device const float4*)yr;
        for (uint i = tid; i < d4; i += 256u) {
            float4 v = yr4[i];
            ss = fma(v.w, v.w, fma(v.z, v.z, fma(v.y, v.y, fma(v.x, v.x, ss))));
        }
        ss = tg_sum_256(ss, sgid, lane, sg_sums);
        float inv = rsqrt(ss / float(p.d) + p.norm_eps);
        device float4* yo4 = (device float4*)yr;
        device const float4* nw4 = (device const float4*)nw;
        for (uint i = tid; i < d4; i += 256u) {
            float4 y = yo4[i] * inv;
            if (p.has_norm_w != 0u) y *= nw4[i];
            yo4[i] = y;
        }
    } else {
        for (uint i = tid; i < p.d; i += 256u) {
            float v = yr[i];
            ss = fma(v, v, ss);
        }
        ss = tg_sum_256(ss, sgid, lane, sg_sums);
        float inv = rsqrt(ss / float(p.d) + p.norm_eps);
        for (uint i = tid; i < p.d; i += 256u) {
            float y = yr[i] * inv;
            if (p.has_norm_w != 0u) y *= nw[i];
            yr[i] = y;
        }
    }
}

kernel void ink2_loop_ctrl_apply_norm(
    device const uchar* g0 [[buffer(0)]], device const uchar* g1 [[buffer(1)]], device const uchar* g2 [[buffer(2)]],
    device const uchar* f0 [[buffer(3)]], device const uchar* f1 [[buffer(4)]], device const uchar* f2 [[buffer(5)]],
    device const float* cur [[buffer(6)]],
    device const float* msg [[buffer(7)]],
    device const float* g_in [[buffer(8)]],
    device const float* norm_w [[buffer(9)]],
    device float* out [[buffer(10)]],
    constant Ink2CtrlApplyParams& p [[buffer(11)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float g_tg[256];
    threadgroup float sg_sums[8];

    uint c = tgpig.x;
    uint t = tgpig.y;
    if (c >= p.n_ctrls || t >= p.n_tok) return;

    device const float* gt = g_in + size_t(c) * p.g_c_stride + size_t(t) * p.g_t_stride;
    for (uint r = tid; r < p.rank; r += 256u) g_tg[r] = gt[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar* wg = (c == 0u ? g0 : (c == 1u ? g1 : g2));
    device const uchar* wf = (c == 0u ? f0 : (c == 1u ? f1 : f2));
    device const float* xc = cur + size_t(c) * p.cur_c_stride + size_t(t) * p.cur_t_stride;
    device const float* xm = msg + size_t(c) * p.msg_c_stride + size_t(t) * p.msg_t_stride;
    device float* yr = out + size_t(c) * p.out_c_stride + size_t(t) * p.out_t_stride;

    float ss = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        float gain = 0.0f, forget = 0.0f;
        if (p.transposed != 0u) {
            for (uint r = 0u; r < p.rank; ++r) {
                float gr = g_tg[r];
                size_t idx = size_t(r) * p.d + i;
                float gwt = (FC_QUANT_TYPE == INK2_QT_BF16) ? bf16_to_float(((device const ushort*)wg)[idx]) : ((device const float*)wg)[idx];
                float fwt = (FC_QUANT_TYPE == INK2_QT_BF16) ? bf16_to_float(((device const ushort*)wf)[idx]) : ((device const float*)wf)[idx];
                gain = fma(gwt, gr, gain);
                forget = fma(fwt, gr, forget);
            }
        } else {
            size_t row = size_t(i) * p.rank;
            for (uint r = 0u; r < p.rank; ++r) {
                float gr = g_tg[r];
                size_t idx = row + r;
                float gwt = (FC_QUANT_TYPE == INK2_QT_BF16) ? bf16_to_float(((device const ushort*)wg)[idx]) : ((device const float*)wg)[idx];
                float fwt = (FC_QUANT_TYPE == INK2_QT_BF16) ? bf16_to_float(((device const ushort*)wf)[idx]) : ((device const float*)wf)[idx];
                gain = fma(gwt, gr, gain);
                forget = fma(fwt, gr, forget);
            }
        }
        float cv = xc[i], mv = xm[i];
        float fg_t = tanh(clamp(forget, -40.0f, 40.0f));
        float gn_t = tanh(clamp(gain, -40.0f, 40.0f));
        float val = (cv - fg_t * cv) + gn_t * mv;
        yr[i] = val;
        ss = fma(val, val, ss);
    }
    ss = tg_sum_256(ss, sgid, lane, sg_sums);
    float inv = rsqrt(ss / float(p.d) + p.norm_eps);
    device const float* nw = norm_w + size_t(c) * p.norm_w_c_stride;
    for (uint i = tid; i < p.d; i += 256u) {
        float y = yr[i] * inv;
        if (p.has_norm_w != 0u) y *= nw[i];
        yr[i] = y;
    }
}

struct Ink2ConcatRmsParams {
    uint n_tok;
    uint d;
    uint cur_stride;
    uint msg_stride;
    uint out_stride;
    float mix_eps;
    uint _pad[2];
};

kernel void ink2_ctrl_concat_rms(
    device const float* cur [[buffer(0)]],
    device const float* msg [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant Ink2ConcatRmsParams& p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_sums[8];
    if (t >= p.n_tok) return;
    device const float* xc = cur + size_t(t) * p.cur_stride;
    device const float* xm = msg + size_t(t) * p.msg_stride;
    bool aligned4 = ((p.d | p.cur_stride | p.msg_stride | p.out_stride) & 3u) == 0u;
    float sc = 0.0f, sm = 0.0f;
    if (aligned4) {
        uint d4 = p.d >> 2;
        device const float4* xc4 = (device const float4*)xc;
        device const float4* xm4 = (device const float4*)xm;
        for (uint i = tid; i < d4; i += 256u) {
            float4 vc = xc4[i], vm = xm4[i];
            sc = fma(vc.w, vc.w, fma(vc.z, vc.z, fma(vc.y, vc.y, fma(vc.x, vc.x, sc))));
            sm = fma(vm.w, vm.w, fma(vm.z, vm.z, fma(vm.y, vm.y, fma(vm.x, vm.x, sm))));
        }
        sc = ink2o_tg_sum_256(sc, sgid, lane, sg_sums);
        sm = ink2o_tg_sum_256(sm, sgid, lane, sg_sums);
        float invc = rsqrt(sc / float(p.d) + p.mix_eps);
        float invm = rsqrt(sm / float(p.d) + p.mix_eps);
        device float4* dst4 = (device float4*)(out + size_t(t) * p.out_stride);
        for (uint i = tid; i < d4; i += 256u) {
            dst4[i] = xc4[i] * invc;
            dst4[d4 + i] = xm4[i] * invm;
        }
    } else {
        for (uint i = tid; i < p.d; i += 256u) {
            float vc = xc[i], vm = xm[i];
            sc = fma(vc, vc, sc);
            sm = fma(vm, vm, sm);
        }
        sc = ink2o_tg_sum_256(sc, sgid, lane, sg_sums);
        sm = ink2o_tg_sum_256(sm, sgid, lane, sg_sums);
        float invc = rsqrt(sc / float(p.d) + p.mix_eps);
        float invm = rsqrt(sm / float(p.d) + p.mix_eps);
        device float* dst = out + size_t(t) * p.out_stride;
        for (uint i = tid; i < p.d; i += 256u) {
            dst[i] = xc[i] * invc;
            dst[p.d + i] = xm[i] * invm;
        }
    }
}

// ============================================================================
// 4. Causal Short Convolution + Residual / Block Push
// ============================================================================

struct Ink2ConvParams {
    uint n_tok;
    uint dim;
    uint conv_k;
    uint hist_rows;
    uint hist_stride;
    uint hist_off;
    uint pos0;
    uint x_stride;
    uint resid_stride;
    uint out_stride;
    uint block_stride;
    float scale;
    float mix_eps;
    uint mode;        // 0: conv only, 1: resid + conv, 2: conv + push_block(resid)
    uint write_hist;  // 1 when n_tok <= hist_rows - (conv_k - 1)
    uint use_pos_arr; // 1 when pos_arr/hist_base_arr supply per-token pos/hist
};

kernel void ink2_short_conv_resid(
    device const float* x [[buffer(0)]],
    device const float* conv_w [[buffer(1)]],
    device const float* resid [[buffer(2)]],
    device float* hist [[buffer(3)]],
    device float* out [[buffer(4)]],
    device float* block_out [[buffer(5)]],
    device const uint* pos_arr [[buffer(6)]],
    constant Ink2ConvParams& p [[buffer(7)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_sums[8];
    if (t >= p.n_tok) return;

    // For batch (`use_pos_arr == 1`), `pos_arr[2*t]` is token pos and `pos_arr[2*t+1]` is slot hist row base.
    uint pos = p.use_pos_arr != 0u ? pos_arr[2u * t] : (p.pos0 + t);
    uint hbase = p.use_pos_arr != 0u ? pos_arr[2u * t + 1u] : 0u;
    device float* my_hist = hist + size_t(hbase) * p.hist_stride;

    device const float* xt = x + size_t(t) * p.x_stride;
    device const float* rt = resid + size_t(t) * p.resid_stride;
    device float* yt = out + size_t(t) * p.out_stride;

    float ss = 0.0f;
    for (uint c = tid; c < p.dim; c += 256u) {
        device const float* wc = conv_w + size_t(c) * p.conv_k;
        float x0 = xt[c];
        float sum = x0 * wc[p.conv_k - 1u];
        for (uint lag = 1u; lag < p.conv_k; ++lag) {
            float xv = 0.0f;
            if (p.use_pos_arr == 0u && t >= lag) {
                xv = x[size_t(t - lag) * p.x_stride + c];
            } else if (pos >= lag) {
                uint hp = (pos - lag) % p.hist_rows;
                xv = my_hist[size_t(hp) * p.hist_stride + p.hist_off + c];
            }
            sum = fma(xv, wc[p.conv_k - 1u - lag], sum);
        }
        float cv = (x0 + sum) * p.scale;
        if (p.mode == 1u) {
            yt[c] = rt[c] + cv;
        } else {
            yt[c] = cv;
        }
        if (p.mode == 2u) {
            float rv = rt[c];
            ss = fma(rv, rv, ss);
        }
    }

    if (p.write_hist != 0u) {
        uint wh = pos % p.hist_rows;
        device float* hdst = my_hist + size_t(wh) * p.hist_stride + p.hist_off;
        for (uint c = tid; c < p.dim; c += 256u) hdst[c] = xt[c];
    }

    if (p.mode == 2u) {
        ss = tg_sum_256(ss, sgid, lane, sg_sums);
        float inv = rsqrt(ss / float(p.dim) + p.mix_eps);
        device float* bt = block_out + size_t(t) * p.block_stride;
        for (uint c = tid; c < p.dim; c += 256u) bt[c] = rt[c] * inv;
    }
}

struct Ink2HistUpdParams {
    uint n_tok;
    uint copy_start; // max(0, n_tok - hist_rows)
    uint dim;
    uint hist_rows;
    uint hist_stride;
    uint hist_off;
    uint pos0;
    uint x_stride;
};

kernel void ink2_hist_update(
    device const float* x [[buffer(0)]],
    device float* hist [[buffer(1)]],
    constant Ink2HistUpdParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint lt = gid.y;
    uint t = p.copy_start + lt;
    if (c >= p.dim || t >= p.n_tok) return;
    uint hp = (p.pos0 + t) % p.hist_rows;
    hist[size_t(hp) * p.hist_stride + p.hist_off + c] = x[size_t(t) * p.x_stride + c];
}

// ============================================================================
// 5. Attention Prep + Split-K Decode + Prefill FlashAttention
// ============================================================================

struct Ink2AttnPrepParams {
    uint n_tok;
    uint n_heads;
    uint n_kv_heads;
    uint hd;
    uint rel_dim;
    uint conv_k;
    uint hist_rows;
    uint hist_stride;
    uint off_k;
    uint off_v;
    uint kv_cap;
    uint kv_dim;
    uint q_stride;
    uint r_stride;
    uint k_stride;
    uint v_stride;
    uint dyn_stride;
    uint pos0;
    uint has_dyn;
    uint is_swa;
    uint write_hist;
    uint use_pos_arr;
    float qk_clip;
    float rel_clip;
    float rms_eps;
    float conv_scale;
    float inv_log_scale_floor;
    float log_scale_alpha;
};

kernel void ink2_attn_prep(
    device float* q [[buffer(0)]],
    device float* r [[buffer(1)]],
    device const float* k_raw [[buffer(2)]],
    device const float* v_raw [[buffer(3)]],
    device const float* k_conv [[buffer(4)]],
    device const float* v_conv [[buffer(5)]],
    device const float* k_dyn [[buffer(6)]],
    device const float* v_dyn [[buffer(7)]],
    device const float* q_clip [[buffer(8)]],
    device const float* rel_clip [[buffer(9)]],
    device float* hist [[buffer(10)]],
    device half* kv_k [[buffer(11)]],
    device half* kv_v [[buffer(12)]],
    device const uint* pos_arr [[buffer(13)]],
    constant Ink2AttnPrepParams& p [[buffer(14)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_sums[4];
    threadgroup float scratch[256];
    uint h = tgpig.x;
    uint t = tgpig.y;
    if (t >= p.n_tok) return;

    // For batch (`use_pos_arr == 1`), `pos_arr[3*t]` = pos, `pos_arr[3*t+1]` = hist row base, `pos_arr[3*t+2]` = kv row base
    uint pos = p.use_pos_arr != 0u ? pos_arr[3u * t] : (p.pos0 + t);
    uint hbase = p.use_pos_arr != 0u ? pos_arr[3u * t + 1u] : 0u;
    uint kv_base = p.use_pos_arr != 0u ? pos_arr[3u * t + 2u] : 0u;

    float tau = 1.0f;
    if (p.is_swa == 0u) {
        float n = (float(pos) + 1.0f) * p.inv_log_scale_floor;
        tau = p.log_scale_alpha * log(max(1.0f, n)) + 1.0f;
    }

    // Q + R per query head (128 threads/TG)
    if (h < p.n_heads) {
        device float* qh = q + size_t(t) * p.q_stride + size_t(h) * p.hd;
        device const float* qch = q_clip + size_t(h) * p.hd;
        float ss_q = 0.0f;
        for (uint c = tid; c < p.hd; c += 128u) {
            float v = qh[c] * qch[c];
            scratch[c] = v;
            ss_q = fma(v, v, ss_q);
        }
        ss_q = simd_sum(ss_q);
        if (lane == 0u) sg_sums[sgid] = ss_q;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0u) {
            float s = simd_sum((lane < 4u) ? sg_sums[lane] : 0.0f);
            if (lane == 0u) sg_sums[0] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sq = (1.0f / max(sqrt(sg_sums[0]), p.qk_clip)) * p.qk_clip;
        for (uint c = tid; c < p.hd; c += 128u) {
            float v = scratch[c] * sq;
            if (p.is_swa == 0u) v *= tau;
            qh[c] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device float* rh = r + size_t(t) * p.r_stride + size_t(h) * p.rel_dim;
        device const float* rch = rel_clip + size_t(h) * p.rel_dim;
        float ss_r = 0.0f;
        for (uint c = tid; c < p.rel_dim; c += 128u) {
            float v = rh[c] * rch[c];
            scratch[c] = v;
            ss_r = fma(v, v, ss_r);
        }
        ss_r = simd_sum(ss_r);
        if (lane == 0u) sg_sums[sgid] = ss_r;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0u) {
            float s = simd_sum((lane < 4u) ? sg_sums[lane] : 0.0f);
            if (lane == 0u) sg_sums[0] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sr = (1.0f / max(sqrt(sg_sums[0]), p.rel_clip)) * p.rel_clip;
        for (uint c = tid; c < p.rel_dim; c += 128u) {
            float v = scratch[c] * sr;
            if (p.is_swa == 0u) v *= tau;
            rh[c] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // K + V conv, clip/norm, and f16 cache append per KV head
    if (h < p.n_kv_heads) {
        device float* my_hist = hist + size_t(hbase) * p.hist_stride;
        uint c_off = h * p.hd;
        uint kv_row = kv_base + (pos % p.kv_cap);
        device half* k_dst = kv_k + size_t(kv_row) * p.kv_dim + c_off;
        device half* v_dst = kv_v + size_t(kv_row) * p.kv_dim + c_off;
        device const float* kt_raw = k_raw + size_t(t) * p.k_stride + c_off;
        device const float* vt_raw = v_raw + size_t(t) * p.v_stride + c_off;
        device const float* kd = p.has_dyn != 0u ? (k_dyn + size_t(t) * p.dyn_stride + h * p.conv_k) : nullptr;
        device const float* vd = p.has_dyn != 0u ? (v_dyn + size_t(t) * p.dyn_stride + h * p.conv_k) : nullptr;

        // K conv + clip
        float ss_k = 0.0f;
        for (uint c = tid; c < p.hd; c += 128u) {
            uint ch = c_off + c;
            device const float* wc = k_conv + size_t(ch) * p.conv_k;
            float xin[INK2_MAX_CONV];
            xin[0] = kt_raw[c];
            for (uint lag = 1u; lag < p.conv_k; ++lag) {
                float xv = 0.0f;
                if (p.use_pos_arr == 0u && t >= lag) {
                    xv = k_raw[size_t(t - lag) * p.k_stride + ch];
                } else if (pos >= lag) {
                    uint hp = (pos - lag) % p.hist_rows;
                    xv = my_hist[size_t(hp) * p.hist_stride + p.off_k + ch];
                }
                xin[lag] = xv;
            }
            float sum = 0.0f;
            for (uint j = 0u; j < p.conv_k; ++j) sum = fma(wc[j], xin[p.conv_k - 1u - j], sum);
            if (p.has_dyn != 0u) {
                for (uint lag = 0u; lag < p.conv_k; ++lag) sum = fma(xin[lag], kd[lag], sum);
            }
            float kv = (xin[0] + sum) * p.conv_scale;
            scratch[c] = kv;
            ss_k = fma(kv, kv, ss_k);
        }
        ss_k = simd_sum(ss_k);
        if (lane == 0u) sg_sums[sgid] = ss_k;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0u) {
            float s = simd_sum((lane < 4u) ? sg_sums[lane] : 0.0f);
            if (lane == 0u) sg_sums[0] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sk = (1.0f / max(sqrt(sg_sums[0]), p.qk_clip)) * p.qk_clip;
        for (uint c = tid; c < p.hd; c += 128u) k_dst[c] = half(scratch[c] * sk);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // V conv + rms_norm
        float ss_v = 0.0f;
        for (uint c = tid; c < p.hd; c += 128u) {
            uint ch = c_off + c;
            device const float* wc = v_conv + size_t(ch) * p.conv_k;
            float xin[INK2_MAX_CONV];
            xin[0] = vt_raw[c];
            for (uint lag = 1u; lag < p.conv_k; ++lag) {
                float xv = 0.0f;
                if (p.use_pos_arr == 0u && t >= lag) {
                    xv = v_raw[size_t(t - lag) * p.v_stride + ch];
                } else if (pos >= lag) {
                    uint hp = (pos - lag) % p.hist_rows;
                    xv = my_hist[size_t(hp) * p.hist_stride + p.off_v + ch];
                }
                xin[lag] = xv;
            }
            float sum = 0.0f;
            for (uint j = 0u; j < p.conv_k; ++j) sum = fma(wc[j], xin[p.conv_k - 1u - j], sum);
            if (p.has_dyn != 0u) {
                for (uint lag = 0u; lag < p.conv_k; ++lag) sum = fma(xin[lag], vd[lag], sum);
            }
            float vv = (xin[0] + sum) * p.conv_scale;
            scratch[c] = vv;
            ss_v = fma(vv, vv, ss_v);
        }
        ss_v = simd_sum(ss_v);
        if (lane == 0u) sg_sums[sgid] = ss_v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0u) {
            float s = simd_sum((lane < 4u) ? sg_sums[lane] : 0.0f);
            if (lane == 0u) sg_sums[0] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_v = rsqrt(sg_sums[0] / float(p.hd) + p.rms_eps);
        for (uint c = tid; c < p.hd; c += 128u) v_dst[c] = half(scratch[c] * inv_v);

        if (p.write_hist != 0u) {
            uint wh = pos % p.hist_rows;
            device float* hpk = my_hist + size_t(wh) * p.hist_stride + p.off_k + c_off;
            device float* hpv = my_hist + size_t(wh) * p.hist_stride + p.off_v + c_off;
            for (uint c = tid; c < p.hd; c += 128u) {
                hpk[c] = kt_raw[c];
                hpv[c] = vt_raw[c];
            }
        }
    }
}

struct Ink2AttnParams {
    uint n_tok;
    uint n_heads;
    uint n_kv_heads;
    uint hd;
    uint rel_dim;
    uint rel_extent;
    uint sliding_window;
    uint kv_cap;
    uint q_stride;
    uint r_stride;
    uint sinks_stride;
    uint gate_stride;
    uint out_stride;
    uint part_stride; // hd + 2
    uint pos0;
    uint split_keys;
    uint max_splits;
    uint is_swa;
    uint use_pos_arr;
    float kq_scale;
    uint lpk_min_keys; // full-attention tokens with at least this many keys use the lpk kernel (0 = off)
};

// Decode / Verify Split-K Flash Attention (`ink2_attn_decode_split`).
// Grid: (max_splits, n_kv_heads, n_tok), 256 threads (8 simdgroups).
// Supports GQA group <= INK2_MAX_GQA and head_dim <= 128 (4 channels/lane).
kernel void ink2_attn_decode_split(
    device const float* q [[buffer(0)]],
    device const float* r [[buffer(1)]],
    device const float* sinks [[buffer(2)]],
    device const float* gate [[buffer(3)]],
    device const float* rel_bias [[buffer(4)]],
    device const half* kv_k [[buffer(5)]],
    device const half* kv_v [[buffer(6)]],
    device float* part [[buffer(7)]],
    device float* out [[buffer(8)]],
    device const uint* pos_arr [[buffer(9)]],
    constant Ink2AttnParams& p [[buffer(10)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint sp = tgpig.x;
    uint hk = tgpig.y;
    uint t = tgpig.z;
    if (t >= p.n_tok || hk >= p.n_kv_heads) return;

    // For batch (`use_pos_arr == 1`), reuse `pos_arr[3*t]` = pos and `pos_arr[3*t+2]` = kv row base
    uint pos = p.use_pos_arr != 0u ? pos_arr[3u * t] : (p.pos0 + t);
    uint kv_base = p.use_pos_arr != 0u ? pos_arr[3u * t + 2u] : 0u;

    uint first = (p.is_swa != 0u && pos + 1u > p.sliding_window) ? (pos + 1u - p.sliding_window) : 0u;
    uint n_keys = pos + 1u - first;
    uint n_splits_t = (n_keys + p.split_keys - 1u) / p.split_keys;
    if (sp >= n_splits_t) return;
    // Long full-attention scans belong to ink2_attn_decode_split_lpk.
    if (p.is_swa == 0u && p.lpk_min_keys != 0u && n_keys >= p.lpk_min_keys) return;

    uint j0 = first + sp * p.split_keys;
    uint j1 = min(pos + 1u, j0 + p.split_keys);
    uint group = p.n_heads / p.n_kv_heads;
    uint h0 = hk * group;
    uint kv_dim = p.n_kv_heads * p.hd;

    // Channels per lane = 4 (`lane * 4 + c < hd`).
    float q_reg[INK2_MAX_GQA][4];
    float r_reg[INK2_MAX_GQA];
    float sink_reg[INK2_MAX_GQA];
    float m_sg[INK2_MAX_GQA];
    float l_sg[INK2_MAX_GQA];
    float acc[INK2_MAX_GQA][4];

    for (uint g = 0u; g < group; ++g) {
        uint h = h0 + g;
        device const float* qh = q + size_t(t) * p.q_stride + size_t(h) * p.hd;
        for (uint c = 0u; c < 4u; ++c) {
            uint ch = lane * 4u + c;
            q_reg[g][c] = (ch < p.hd) ? qh[ch] : 0.0f;
            acc[g][c] = 0.0f;
        }
        r_reg[g] = (lane < p.rel_dim) ? r[size_t(t) * p.r_stride + size_t(h) * p.rel_dim + lane] : 0.0f;
        sink_reg[g] = sinks[size_t(t) * p.sinks_stride + h];
        m_sg[g] = -INFINITY;
        l_sg[g] = 0.0f;
    }

    for (uint j = j0 + sgid; j < j1; j += 8u) {
        uint kv_row = kv_base + (j % p.kv_cap);
        device const half* kh = kv_k + size_t(kv_row) * kv_dim + size_t(hk) * p.hd;
        device const half* vh = kv_v + size_t(kv_row) * kv_dim + size_t(hk) * p.hd;

        float k_val[4], v_val[4];
        if ((p.hd & 3u) == 0u && lane * 4u < p.hd) {
            float4 hk = float4(*(device const half4*)(kh + lane * 4u));
            float4 hv = float4(*(device const half4*)(vh + lane * 4u));
            k_val[0] = hk.x; k_val[1] = hk.y; k_val[2] = hk.z; k_val[3] = hk.w;
            v_val[0] = hv.x; v_val[1] = hv.y; v_val[2] = hv.z; v_val[3] = hv.w;
        } else {
            for (uint c = 0u; c < 4u; ++c) {
                uint ch = lane * 4u + c;
                k_val[c] = (ch < p.hd) ? float(kh[ch]) : 0.0f;
                v_val[c] = (ch < p.hd) ? float(vh[ch]) : 0.0f;
            }
        }

        uint dist = pos - j;
        float rb_lane = (dist < p.rel_extent && lane < p.rel_dim)
            ? rel_bias[size_t(dist) * p.rel_dim + lane]
            : 0.0f;

        for (uint g = 0u; g < group; ++g) {
            float kd = 0.0f;
            for (uint c = 0u; c < 4u; ++c) kd = fma(k_val[c], q_reg[g][c], kd);
            kd = simd_sum(kd);
            float b_dot = simd_sum(rb_lane * r_reg[g]);
            float lgt = kd * p.kq_scale + (b_dot - sink_reg[g]);

            float m_new = max(m_sg[g], lgt);
            float alpha = (m_sg[g] == -INFINITY) ? 0.0f : exp(m_sg[g] - m_new);
            float beta = exp(lgt - m_new);
            l_sg[g] = l_sg[g] * alpha + beta;
            for (uint c = 0u; c < 4u; ++c) acc[g][c] = acc[g][c] * alpha + beta * v_val[c];
            m_sg[g] = m_new;
        }
    }

    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float tg_acc[8 * 128];

    for (uint g = 0u; g < group; ++g) {
        if (lane == 0u) {
            tg_m[sgid] = m_sg[g];
            tg_l[sgid] = l_sg[g];
        }
        for (uint c = 0u; c < 4u; ++c) {
            uint ch = lane * 4u + c;
            if (ch < p.hd) tg_acc[sgid * 128u + ch] = acc[g][c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgid == 0u) {
            uint h = h0 + g;
            float mk = -INFINITY, lk = 0.0f;
            float ok[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint s = 0u; s < 8u; ++s) {
                float ms = tg_m[s];
                if (ms == -INFINITY) continue;
                float ls = tg_l[s];
                float m_new = max(mk, ms);
                float fa = (mk == -INFINITY) ? 0.0f : exp(mk - m_new);
                float fb = exp(ms - m_new);
                lk = lk * fa + ls * fb;
                for (uint c = 0u; c < 4u; ++c) {
                    uint ch = lane * 4u + c;
                    if (ch < p.hd) ok[c] = ok[c] * fa + fb * tg_acc[s * 128u + ch];
                }
                mk = m_new;
            }
            if (n_splits_t == 1u) {
                float m_tot = max(mk, 0.0f);
                float sc = (mk == -INFINITY) ? 0.0f : exp(mk - m_tot);
                float denom = lk * sc + exp(-m_tot);
                float inv = sc / denom;
                device const float* gh = gate + size_t(t) * p.gate_stride + size_t(h) * p.hd;
                device float* oh = out + size_t(t) * p.out_stride + size_t(h) * p.hd;
                for (uint c = 0u; c < 4u; ++c) {
                    uint ch = lane * 4u + c;
                    if (ch < p.hd) oh[ch] = (ok[c] * inv) * ink2o_sigmoid(gh[ch]);
                }
            } else {
                device float* dst = part + (size_t(t * p.n_heads + h) * p.max_splits + sp) * p.part_stride;
                if (lane == 0u) {
                    dst[0] = mk;
                    dst[1] = lk;
                }
                for (uint c = 0u; c < 4u; ++c) {
                    uint ch = lane * 4u + c;
                    if (ch < p.hd) dst[2u + ch] = ok[c];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint G, uint HD>
inline void ink2_attn_split_fixed_body(
    device const float* q, device const float* r, device const float* sinks,
    device const float* gate, device const float* rel_bias, device const half* kv_k,
    device const half* kv_v, device float* part, device float* out, device const uint* pos_arr,
    constant Ink2AttnParams& p, threadgroup float* tg_m, threadgroup float* tg_l,
    threadgroup float* tg_acc, uint3 tgpig, uint tid, uint sgid, uint lane)
{
    uint sp = tgpig.x;
    uint hk = tgpig.y;
    uint t = tgpig.z;
    if (t >= p.n_tok || hk >= p.n_kv_heads) return;

    // For batch (`use_pos_arr == 1`), reuse `pos_arr[3*t]` = pos and `pos_arr[3*t+2]` = kv row base
    uint pos = p.use_pos_arr != 0u ? pos_arr[3u * t] : (p.pos0 + t);
    uint kv_base = p.use_pos_arr != 0u ? pos_arr[3u * t + 2u] : 0u;

    uint first = (p.is_swa != 0u && pos + 1u > p.sliding_window) ? (pos + 1u - p.sliding_window) : 0u;
    uint n_keys = pos + 1u - first;
    uint n_splits_t = (n_keys + p.split_keys - 1u) / p.split_keys;
    if (sp >= n_splits_t) return;
    // Long full-attention scans belong to ink2_attn_decode_split_lpk.
    if (p.is_swa == 0u && p.lpk_min_keys != 0u && n_keys >= p.lpk_min_keys) return;

    uint j0 = first + sp * p.split_keys;
    uint j1 = min(pos + 1u, j0 + p.split_keys);
    const uint group = G;
    uint h0 = hk * group;
    uint kv_dim = p.n_kv_heads * HD;

    // Channels per lane = 4 (`lane * 4 + c < hd`).
    float q_reg[G][4];
    float r_reg[G];
    float sink_reg[G];
    float m_sg[G];
    float l_sg[G];
    float acc[G][4];

    for (uint g = 0u; g < group; ++g) {
        uint h = h0 + g;
        device const float* qh = q + size_t(t) * p.q_stride + size_t(h) * HD;
        for (uint c = 0u; c < 4u; ++c) {
            uint ch = lane * 4u + c;
            q_reg[g][c] = (ch < HD) ? qh[ch] : 0.0f;
            acc[g][c] = 0.0f;
        }
        r_reg[g] = (lane < p.rel_dim) ? r[size_t(t) * p.r_stride + size_t(h) * p.rel_dim + lane] : 0.0f;
        sink_reg[g] = sinks[size_t(t) * p.sinks_stride + h];
        m_sg[g] = -INFINITY;
        l_sg[g] = 0.0f;
    }

    for (uint j = j0 + sgid; j < j1; j += 8u) {
        uint kv_row = kv_base + (j % p.kv_cap);
        device const half* kh = kv_k + size_t(kv_row) * kv_dim + size_t(hk) * HD;
        device const half* vh = kv_v + size_t(kv_row) * kv_dim + size_t(hk) * HD;

        float k_val[4], v_val[4];
        if ((HD & 3u) == 0u && lane * 4u < HD) {
            float4 hk = float4(*(device const half4*)(kh + lane * 4u));
            float4 hv = float4(*(device const half4*)(vh + lane * 4u));
            k_val[0] = hk.x; k_val[1] = hk.y; k_val[2] = hk.z; k_val[3] = hk.w;
            v_val[0] = hv.x; v_val[1] = hv.y; v_val[2] = hv.z; v_val[3] = hv.w;
        } else {
            for (uint c = 0u; c < 4u; ++c) {
                uint ch = lane * 4u + c;
                k_val[c] = (ch < HD) ? float(kh[ch]) : 0.0f;
                v_val[c] = (ch < HD) ? float(vh[ch]) : 0.0f;
            }
        }

        uint dist = pos - j;
        float rb_lane = (dist < p.rel_extent && lane < p.rel_dim)
            ? rel_bias[size_t(dist) * p.rel_dim + lane]
            : 0.0f;

        for (uint g = 0u; g < group; ++g) {
            float kd = 0.0f;
            for (uint c = 0u; c < 4u; ++c) kd = fma(k_val[c], q_reg[g][c], kd);
            kd = simd_sum(kd);
            float b_dot = simd_sum(rb_lane * r_reg[g]);
            float lgt = kd * p.kq_scale + (b_dot - sink_reg[g]);

            float m_new = max(m_sg[g], lgt);
            float alpha = (m_sg[g] == -INFINITY) ? 0.0f : exp(m_sg[g] - m_new);
            float beta = exp(lgt - m_new);
            l_sg[g] = l_sg[g] * alpha + beta;
            for (uint c = 0u; c < 4u; ++c) acc[g][c] = acc[g][c] * alpha + beta * v_val[c];
            m_sg[g] = m_new;
        }
    }


    for (uint g = 0u; g < group; ++g) {
        if (lane == 0u) {
            tg_m[sgid] = m_sg[g];
            tg_l[sgid] = l_sg[g];
        }
        for (uint c = 0u; c < 4u; ++c) {
            uint ch = lane * 4u + c;
            if (ch < HD) tg_acc[sgid * 128u + ch] = acc[g][c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgid == 0u) {
            uint h = h0 + g;
            float mk = -INFINITY, lk = 0.0f;
            float ok[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint s = 0u; s < 8u; ++s) {
                float ms = tg_m[s];
                if (ms == -INFINITY) continue;
                float ls = tg_l[s];
                float m_new = max(mk, ms);
                float fa = (mk == -INFINITY) ? 0.0f : exp(mk - m_new);
                float fb = exp(ms - m_new);
                lk = lk * fa + ls * fb;
                for (uint c = 0u; c < 4u; ++c) {
                    uint ch = lane * 4u + c;
                    if (ch < HD) ok[c] = ok[c] * fa + fb * tg_acc[s * 128u + ch];
                }
                mk = m_new;
            }
            if (n_splits_t == 1u) {
                float m_tot = max(mk, 0.0f);
                float sc = (mk == -INFINITY) ? 0.0f : exp(mk - m_tot);
                float denom = lk * sc + exp(-m_tot);
                float inv = sc / denom;
                device const float* gh = gate + size_t(t) * p.gate_stride + size_t(h) * HD;
                device float* oh = out + size_t(t) * p.out_stride + size_t(h) * HD;
                for (uint c = 0u; c < 4u; ++c) {
                    uint ch = lane * 4u + c;
                    if (ch < HD) oh[ch] = (ok[c] * inv) * ink2o_sigmoid(gh[ch]);
                }
            } else {
                device float* dst = part + (size_t(t * p.n_heads + h) * p.max_splits + sp) * p.part_stride;
                if (lane == 0u) {
                    dst[0] = mk;
                    dst[1] = lk;
                }
                for (uint c = 0u; c < 4u; ++c) {
                    uint ch = lane * 4u + c;
                    if (ch < HD) dst[2u + ch] = ok[c];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// The G = 3, hd = 128 instance of ink2_attn_decode_split (Inkling 2 Mini). The arithmetic and
// its order are those of the generic kernel; G and hd are compile-time so the per-head state
// stays in registers.
kernel void ink2_attn_decode_split_g3(
    device const float* q [[buffer(0)]],
    device const float* r [[buffer(1)]],
    device const float* sinks [[buffer(2)]],
    device const float* gate [[buffer(3)]],
    device const float* rel_bias [[buffer(4)]],
    device const half* kv_k [[buffer(5)]],
    device const half* kv_v [[buffer(6)]],
    device float* part [[buffer(7)]],
    device float* out [[buffer(8)]],
    device const uint* pos_arr [[buffer(9)]],
    constant Ink2AttnParams& p [[buffer(10)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float tg_acc[8 * 128];
    ink2_attn_split_fixed_body<3u, 128u>(q, r, sinks, gate, rel_bias, kv_k, kv_v, part, out, pos_arr, p,
                                         tg_m, tg_l, tg_acc, tgpig, tid, sgid, lane);
}

// Lane-per-key split for long full-attention scans (`ink2_attn_decode_split_lpk`).
// Grid: (max_splits, n_kv_heads, n_tok), 128 threads (4 simdgroups), split_keys == 128.
// Handles only full-attention tokens with n_keys >= lpk_min_keys; ink2_attn_decode_split returns
// early for those. The scan is bound by memory latency, not arithmetic: a simdgroup waits for
// each load step, so this kernel keeps many rows in flight per step.
//   A. Thread i scores key j0 + i against the `group` query heads of its KV head. Its K row is
//      read as 4 interleaved quarters, so the row's cache lines are all requested in step one.
//   B/C. The split's max per head, then w = exp(logit - max) once per key and head.
//   D. Simdgroup s sums w * V over keys s, s + 4, ... (lane l holds channels [4l, 4l + 4)),
//      INK2_LPK_U rows per step, then the 4 simdgroup sums are added as (s0 + s1) + (s2 + s3).
// It writes the same (m, l, acc) partial per split as ink2_attn_decode_split, relative to the
// split's own max, so ink2_attn_decode_merge finishes both. The rounding differs from
// ink2_attn_decode_split; a verify token still matches the decode of the same position because
// the choice of kernel depends only on the token's own key count.
// Needs hd % 16 == 0, hd <= 128 and G = n_heads / n_kv_heads query heads per KV head.
#define INK2_LPK_U 8u
template <uint G, uint HD>
inline void ink2_attn_split_lpk_body(
    device const float* q, device const float* r, device const float* sinks,
    device const float* rel_bias, device const half* kv_k, device const half* kv_v,
    device float* part, device const uint* pos_arr, constant Ink2AttnParams& p,
    threadgroup float* tg_w, threadgroup float* tg_m, threadgroup float* tg_l,
    threadgroup float* tg_acc, uint3 tgpig, uint tid, uint sgid, uint lane)
{
    uint sp = tgpig.x;
    uint hk = tgpig.y;
    uint t = tgpig.z;
    if (t >= p.n_tok || hk >= p.n_kv_heads) return;

    uint pos = p.use_pos_arr != 0u ? pos_arr[3u * t] : (p.pos0 + t);
    uint kv_base = p.use_pos_arr != 0u ? pos_arr[3u * t + 2u] : 0u;
    if (p.is_swa != 0u || p.lpk_min_keys == 0u) return;
    uint n_keys = pos + 1u;
    if (n_keys < p.lpk_min_keys) return;
    uint n_splits_t = (n_keys + p.split_keys - 1u) / p.split_keys;
    if (sp >= n_splits_t) return;

    uint j0 = sp * p.split_keys;
    uint j1 = min(pos + 1u, j0 + p.split_keys);
    uint n_live = j1 - j0;
    const uint group = G;
    uint h0 = hk * group;
    uint kv_dim = p.n_kv_heads * HD;

    // Phase A: one key per thread, `group` logits.
    float lgt[G];
    bool live = tid < n_live;
    if (live) {
        uint j = j0 + tid;
        uint kv_row = kv_base + (j % p.kv_cap);
        device const half* kh = kv_k + size_t(kv_row) * kv_dim + size_t(hk) * HD;
        float4 d[G];
        for (uint g = 0u; g < group; ++g) d[g] = float4(0.0f);
        device const float* qh0 = q + size_t(t) * p.q_stride + size_t(h0) * HD;
        const uint seg = HD / 4u;
        for (uint i = 0u; i < seg; i += 4u) {
            float4 k4[4];
            for (uint u = 0u; u < 4u; ++u) k4[u] = float4(*(device const half4*)(kh + u * seg + i));
            for (uint u = 0u; u < 4u; ++u) {
                for (uint g = 0u; g < group; ++g) {
                    float4 q4 = *(device const float4*)(qh0 + size_t(g) * HD + u * seg + i);
                    d[g] = fma(k4[u], q4, d[g]);
                }
            }
        }
        uint dist = pos - j;
        for (uint g = 0u; g < group; ++g) {
            uint h = h0 + g;
            float kd = (d[g].x + d[g].y) + (d[g].z + d[g].w);
            float b_dot = 0.0f;
            if (dist < p.rel_extent) {
                device const float* rb = rel_bias + size_t(dist) * p.rel_dim;
                device const float* rh = r + size_t(t) * p.r_stride + size_t(h) * p.rel_dim;
                for (uint i = 0u; i < p.rel_dim; ++i) b_dot = fma(rb[i], rh[i], b_dot);
            }
            lgt[g] = kd * p.kq_scale + (b_dot - sinks[size_t(t) * p.sinks_stride + h]);
        }
    } else {
        for (uint g = 0u; g < group; ++g) lgt[g] = -INFINITY;
    }

    // Phase B: the split's max per head.
    for (uint g = 0u; g < group; ++g) {
        float mx = simd_max(lgt[g]);
        if (lane == 0u) tg_m[g * 4u + sgid] = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase C: weights relative to that max, and their sum.
    float m_g[G];
    for (uint g = 0u; g < group; ++g) {
        m_g[g] = max(max(tg_m[g * 4u], tg_m[g * 4u + 1u]), max(tg_m[g * 4u + 2u], tg_m[g * 4u + 3u]));
        float w = live ? exp(lgt[g] - m_g[g]) : 0.0f;
        tg_w[g * 128u + tid] = w;
        float ws = simd_sum(w);
        if (lane == 0u) tg_l[g * 4u + sgid] = ws;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase D: simdgroup s sums w * V over keys s, s + 4, ... in key order, U rows per step.
    uint ch0 = lane * 4u;
    if (ch0 >= HD) return;
    {
        float4 acc[G];
        for (uint g = 0u; g < group; ++g) acc[g] = float4(0.0f);
        device const half* vbase = kv_v + size_t(hk) * HD + ch0;
        for (uint i = sgid; i < n_live; i += 4u * INK2_LPK_U) {
            float4 v4[INK2_LPK_U];
            for (uint u = 0u; u < INK2_LPK_U; ++u) {
                uint ii = i + 4u * u;
                uint kv_row = kv_base + ((j0 + min(ii, n_live - 1u)) % p.kv_cap);
                v4[u] = float4(*(device const half4*)(vbase + size_t(kv_row) * kv_dim));
            }
            for (uint u = 0u; u < INK2_LPK_U; ++u) {
                uint ii = i + 4u * u;
                if (ii >= n_live) break;
                for (uint g = 0u; g < group; ++g) acc[g] = fma(float4(tg_w[g * 128u + ii]), v4[u], acc[g]);
            }
        }
        for (uint g = 0u; g < group; ++g) {
            uint o = (g * 4u + sgid) * 128u + ch0;
            tg_acc[o] = acc[g].x;
            tg_acc[o + 1u] = acc[g].y;
            tg_acc[o + 2u] = acc[g].z;
            tg_acc[o + 3u] = acc[g].w;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Simdgroup s finishes heads s, s + 4, ...
    for (uint g = sgid; g < group; g += 4u) {
        uint h = h0 + g;
        device float* dst = part + (size_t(t * p.n_heads + h) * p.max_splits + sp) * p.part_stride;
        if (lane == 0u) {
            dst[0] = m_g[g];
            dst[1] = (tg_l[g * 4u] + tg_l[g * 4u + 1u]) + (tg_l[g * 4u + 2u] + tg_l[g * 4u + 3u]);
        }
        for (uint c = 0u; c < 4u; ++c) {
            uint o = g * 4u * 128u + ch0 + c;
            dst[2u + ch0 + c] = (tg_acc[o] + tg_acc[o + 128u]) + (tg_acc[o + 256u] + tg_acc[o + 384u]);
        }
    }
}

// The G = 3, hd = 128 instance (Inkling 2 Mini). G and hd are compile-time so the per-head
// state stays in registers and the loops unroll.
kernel void ink2_attn_decode_split_lpk(
    device const float* q [[buffer(0)]],
    device const float* r [[buffer(1)]],
    device const float* sinks [[buffer(2)]],
    device const float* gate [[buffer(3)]],
    device const float* rel_bias [[buffer(4)]],
    device const half* kv_k [[buffer(5)]],
    device const half* kv_v [[buffer(6)]],
    device float* part [[buffer(7)]],
    device float* out [[buffer(8)]],
    device const uint* pos_arr [[buffer(9)]],
    constant Ink2AttnParams& p [[buffer(10)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_w[3 * 128];
    threadgroup float tg_m[3 * 4];
    threadgroup float tg_l[3 * 4];
    threadgroup float tg_acc[3 * 4 * 128];
    ink2_attn_split_lpk_body<3u, 128u>(q, r, sinks, rel_bias, kv_k, kv_v, part, pos_arr, p,
                                       tg_w, tg_m, tg_l, tg_acc, tgpig, tid, sgid, lane);
}

kernel void ink2_attn_decode_merge(
    device const float* part [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* out [[buffer(2)]],
    device const uint* pos_arr [[buffer(3)]],
    constant Ink2AttnParams& p [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint h = tgpig.x;
    uint t = tgpig.y;
    if (h >= p.n_heads || t >= p.n_tok) return;

    uint pos = p.use_pos_arr != 0u ? pos_arr[3u * t] : (p.pos0 + t);
    uint first = (p.is_swa != 0u && pos + 1u > p.sliding_window) ? (pos + 1u - p.sliding_window) : 0u;
    uint n_keys = pos + 1u - first;
    uint n_splits_t = (n_keys + p.split_keys - 1u) / p.split_keys;
    if (n_splits_t <= 1u) return;

    device const float* pbase = part + size_t(t * p.n_heads + h) * p.max_splits * p.part_stride;
    for (uint ch = tid; ch < p.hd; ch += 128u) {
        float mk = -INFINITY, lk = 0.0f, ov = 0.0f;
        for (uint s = 0u; s < n_splits_t; ++s) {
            device const float* sp = pbase + size_t(s) * p.part_stride;
            float ms = sp[0];
            if (ms == -INFINITY) continue;
            float ls = sp[1];
            float m_new = max(mk, ms);
            float fa = (mk == -INFINITY) ? 0.0f : exp(mk - m_new);
            float fb = exp(ms - m_new);
            lk = lk * fa + ls * fb;
            ov = ov * fa + sp[2u + ch] * fb;
            mk = m_new;
        }
        float m_tot = max(mk, 0.0f);
        float sc = (mk == -INFINITY) ? 0.0f : exp(mk - m_tot);
        float denom = lk * sc + exp(-m_tot);
        float g = gate[size_t(t) * p.gate_stride + size_t(h) * p.hd + ch];
        out[size_t(t) * p.out_stride + size_t(h) * p.hd + ch] = (ov * (sc / denom)) * ink2o_sigmoid(g);
    }
}

// Prefill FlashAttention (`ink2_attn_prefill`, T > 16, single sequence).
// Grid: (n_tok.div_ceil(4), n_heads, 1), 128 threads (4 simdgroups, 1 token per simdgroup).
kernel void ink2_attn_prefill(
    device const float* q [[buffer(0)]],
    device const float* r [[buffer(1)]],
    device const float* sinks [[buffer(2)]],
    device const float* gate [[buffer(3)]],
    device const float* rel_bias [[buffer(4)]],
    device const half* kv_k [[buffer(5)]],
    device const half* kv_v [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant Ink2AttnParams& p [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half Kt[32 * 128];
    threadgroup half Vt[32 * 128];

    uint t0 = tgpig.x * 4u;
    uint h = tgpig.y;
    if (h >= p.n_heads || t0 >= p.n_tok) return;

    uint group = p.n_heads / p.n_kv_heads;
    uint hk = h / group;
    uint kv_dim = p.n_kv_heads * p.hd;
    uint t = t0 + sgid;
    bool t_valid = t < p.n_tok;

    float q_reg[4], acc[4];
    float r_reg = 0.0f;
    float sink_val = 0.0f;
    float m = -INFINITY, l = 0.0f;
    if (t_valid) {
        device const float* qh = q + size_t(t) * p.q_stride + size_t(h) * p.hd;
        for (uint c = 0u; c < 4u; ++c) {
            uint ch = lane * 4u + c;
            q_reg[c] = (ch < p.hd) ? qh[ch] : 0.0f;
            acc[c] = 0.0f;
        }
        r_reg = (lane < p.rel_dim) ? r[size_t(t) * p.r_stride + size_t(h) * p.rel_dim + lane] : 0.0f;
        sink_val = sinks[size_t(t) * p.sinks_stride + h];
    }

    uint k_lo = (p.is_swa != 0u && p.pos0 + t0 + 1u > p.sliding_window)
        ? (p.pos0 + t0 + 1u - p.sliding_window)
        : 0u;
    uint k_hi = p.pos0 + min(t0 + 4u, p.n_tok);
    uint my_pos = p.pos0 + t;
    uint my_first = (p.is_swa != 0u && my_pos + 1u > p.sliding_window) ? (my_pos + 1u - p.sliding_window) : 0u;

    for (uint kb = k_lo; kb < k_hi; kb += 32u) {
        uint k_cnt = min(32u, k_hi - kb);
        // 128 threads load k_cnt * p.hd elements cooperatively (4 threads/row * 32 elems or generic loop).
        for (uint idx = tid; idx < k_cnt * p.hd; idx += 128u) {
            uint kk = idx / p.hd;
            uint ch = idx - kk * p.hd;
            uint kv_row = (kb + kk) % p.kv_cap;
            Kt[kk * 128u + ch] = kv_k[size_t(kv_row) * kv_dim + size_t(hk) * p.hd + ch];
            Vt[kk * 128u + ch] = kv_v[size_t(kv_row) * kv_dim + size_t(hk) * p.hd + ch];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (t_valid) {
            for (uint kk = 0u; kk < k_cnt; ++kk) {
                uint j = kb + kk;
                if (j < my_first || j > my_pos) continue;
                float k_val[4], v_val[4];
                for (uint c = 0u; c < 4u; ++c) {
                    uint ch = lane * 4u + c;
                    k_val[c] = (ch < p.hd) ? float(Kt[kk * 128u + ch]) : 0.0f;
                    v_val[c] = (ch < p.hd) ? float(Vt[kk * 128u + ch]) : 0.0f;
                }
                float kd = 0.0f;
                for (uint c = 0u; c < 4u; ++c) kd = fma(k_val[c], q_reg[c], kd);
                kd = simd_sum(kd);

                uint dist = my_pos - j;
                float rb_lane = (dist < p.rel_extent && lane < p.rel_dim)
                    ? rel_bias[size_t(dist) * p.rel_dim + lane]
                    : 0.0f;
                float b_dot = simd_sum(rb_lane * r_reg);
                float lgt = kd * p.kq_scale + (b_dot - sink_val);

                float m_new = max(m, lgt);
                float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
                float beta = exp(lgt - m_new);
                l = l * alpha + beta;
                for (uint c = 0u; c < 4u; ++c) acc[c] = acc[c] * alpha + beta * v_val[c];
                m = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (t_valid) {
        float m_tot = max(m, 0.0f);
        float sc = (m == -INFINITY) ? 0.0f : exp(m - m_tot);
        float denom = l * sc + exp(-m_tot);
        float inv = sc / denom;
        device const float* gh = gate + size_t(t) * p.gate_stride + size_t(h) * p.hd;
        device float* oh = out + size_t(t) * p.out_stride + size_t(h) * p.hd;
        for (uint c = 0u; c < 4u; ++c) {
            uint ch = lane * 4u + c;
            if (ch < p.hd) oh[ch] = (acc[c] * inv) * ink2o_sigmoid(gh[ch]);
        }
    }
}

// Prefill FlashAttention with simdgroup_float8x8 (`ink2_attn_prefill_mma`).
// Handles hd == 128, rel_dim == 16, BQ=32, BK=32, 256 threads (8 simdgroups).
// Grid: (n_tok.div_ceil(32), n_heads, 1).
kernel void ink2_attn_prefill_mma(
    device const float* q [[buffer(0)]],
    device const float* r [[buffer(1)]],
    device const float* sinks [[buffer(2)]],
    device const float* gate [[buffer(3)]],
    device const float* rel_bias [[buffer(4)]],
    device const half* kv_k [[buffer(5)]],
    device const half* kv_v [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant Ink2AttnParams& p [[buffer(8)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    // 6976 floats = 27,904 bytes:
    // sKV[4096] (aliases sS_part[2048] and sOut_sg[2048]) + sR[512] + sP[1024] + sDiag[256] +
    // sAlpha[32] + sInvL[32] + sRB[1024].
    threadgroup float tg_buf[6976];
    threadgroup float* sKV = tg_buf;
    threadgroup float* sS_part = tg_buf;
    threadgroup float* sR = tg_buf + 4096u;
    threadgroup float* sP = tg_buf + 4608u;
    threadgroup float* sDiag = tg_buf + 5632u;
    threadgroup float* sAlpha = tg_buf + 5888u;
    threadgroup float* sInvL = tg_buf + 5920u;
    threadgroup float* sRB = tg_buf + 5952u;

    uint t0 = tgpig.x * 32u;
    uint h = tgpig.y;
    if (h >= p.n_heads || t0 >= p.n_tok) return;

    uint group = p.n_heads / p.n_kv_heads;
    uint hk = h / group;
    uint kv_dim = p.n_kv_heads * 128u;
    uint sg_m = sgid >> 1; // 0..3 -> 8 Q rows each
    uint sg_d = sgid & 1u; // 0..1 -> 64 D cols each (8 tiles)

    simdgroup_float8x8 Q_reg[8], O_reg[8];
    for (uint d = 0u; d < 8u; ++d) O_reg[d] = simdgroup_float8x8(0.0f);

    for (uint idx4 = tid; idx4 < 1024u; idx4 += 256u) {
        uint qr = idx4 >> 5;
        uint c4 = (idx4 & 31u) * 4u;
        uint t = t0 + qr;
        float4 fq = (t < p.n_tok)
            ? *(device const float4*)(q + size_t(t) * p.q_stride + size_t(h) * 128u + c4)
            : float4(0.0f);
        *(threadgroup float4*)(sKV + qr * 128u + c4) = fq;
    }
    if (tid < 128u) {
        uint qr = tid >> 2;
        uint c4 = (tid & 3u) * 4u;
        uint t = t0 + qr;
        float4 fr = (t < p.n_tok)
            ? *(device const float4*)(r + size_t(t) * p.r_stride + size_t(h) * 16u + c4)
            : float4(0.0f);
        *(threadgroup float4*)(sR + qr * 16u + c4) = fr;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint d = 0u; d < 8u; ++d) {
        simdgroup_load(Q_reg[d], sKV + (sg_m * 8u) * 128u + sg_d * 64u + d * 8u, 128u);
    }

    float m_row[4], l_row[4], sink_row[4];
    for (uint r_i = 0u; r_i < 4u; ++r_i) {
        uint qr = sgid * 4u + r_i;
        uint t = t0 + qr;
        m_row[r_i] = -INFINITY;
        l_row[r_i] = 0.0f;
        sink_row[r_i] = (t < p.n_tok) ? sinks[size_t(t) * p.sinks_stride + h] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint k_lo = (p.is_swa != 0u && p.pos0 + t0 + 1u > p.sliding_window)
        ? (p.pos0 + t0 + 1u - p.sliding_window)
        : 0u;
    uint k_hi = p.pos0 + min(t0 + 32u, p.n_tok);

    for (uint kb = k_lo; kb < k_hi; kb += 32u) {
        uint k_cnt = min(32u, k_hi - kb);
        for (uint idx4 = tid; idx4 < 1024u; idx4 += 256u) {
            uint kk = idx4 >> 5;
            uint c4 = (idx4 & 31u) * 4u;
            float4 fk = float4(0.0f);
            if (kk < k_cnt) {
                uint kv_row = (kb + kk) % p.kv_cap;
                fk = float4(*(device const half4*)(kv_k + size_t(kv_row) * kv_dim + size_t(hk) * 128u + c4));
            }
            *(threadgroup float4*)(sKV + kk * 128u + c4) = fk;
        }
        uint d_min = (p.pos0 + t0 > kb + 31u) ? (p.pos0 + t0 - (kb + 31u)) : 0u;
        bool has_rb = d_min < p.rel_extent;
        if (has_rb) {
            uint row = tid >> 2;
            uint c4 = (tid & 3u) * 4u;
            uint dist = d_min + row;
            float4 rb4 = (dist < p.rel_extent)
                ? *(device const float4*)(rel_bias + size_t(dist) * 16u + c4)
                : float4(0.0f);
            *(threadgroup float4*)(sRB + row * 16u + c4) = rb4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 S_acc[4];
        for (uint j = 0u; j < 4u; ++j) S_acc[j] = simdgroup_float8x8(0.0f);
        for (uint d = 0u; d < 8u; ++d) {
            uint d_off = sg_d * 64u + d * 8u;
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_float8x8 K_tile;
                simdgroup_load(K_tile, sKV + (j * 8u) * 128u + d_off, 128u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(S_acc[j], Q_reg[d], K_tile, S_acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_store(S_acc[j], sS_part + sg_d * 1024u + (sg_m * 8u) * 32u + j * 8u, 32u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool active_k = lane < k_cnt;
        const uint k_pos = kb + lane;
        for (uint r_i = 0u; r_i < 4u; ++r_i) {
            uint qr = sgid * 4u + r_i;
            uint q_pos = p.pos0 + t0 + qr;
            uint my_first = (p.is_swa != 0u && q_pos + 1u > p.sliding_window)
                ? (q_pos + 1u - p.sliding_window)
                : 0u;
            float score = -INFINITY;
            if ((t0 + qr < p.n_tok) && active_k && (k_pos >= my_first) && (k_pos <= q_pos)) {
                float kd = sS_part[qr * 32u + lane] + sS_part[1024u + qr * 32u + lane];
                uint dist = q_pos - k_pos;
                float b_dot = 0.0f;
                if (has_rb && dist < p.rel_extent) {
                    threadgroup const float4* r4 = (threadgroup const float4*)(sR + qr * 16u);
                    threadgroup const float4* b4 = (threadgroup const float4*)(sRB + (dist - d_min) * 16u);
                    b_dot = dot(r4[0], b4[0]) + dot(r4[1], b4[1]) + dot(r4[2], b4[2]) + dot(r4[3], b4[3]);
                }
                score = kd * p.kq_scale + (b_dot - sink_row[r_i]);
            }

            float m_blk = simd_max(score);
            float m_old = m_row[r_i];
            float l_old = l_row[r_i];
            float alpha_o = 1.0f;
            float w = 0.0f;
            if (isfinite(m_blk)) {
                float m_new = max(m_old, m_blk);
                float alpha_l = (l_old > 0.0f) ? exp(m_old - m_new) : 0.0f;
                alpha_o = (l_old > 0.0f) ? alpha_l : 1.0f;
                w = isfinite(score) ? exp(score - m_new) : 0.0f;
                float row_sum = simd_sum(w);
                m_row[r_i] = m_new;
                l_row[r_i] = l_old * alpha_l + row_sum;
            }
            sP[qr * 32u + lane] = w;
            if (lane == 0u) sAlpha[qr] = alpha_o;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            uint m = tid >> 6;
            uint cell = tid & 63u;
            sDiag[tid] = ((cell >> 3) == (cell & 7u)) ? sAlpha[m * 8u + (cell >> 3)] : 0.0f;
        }
        for (uint idx4 = tid; idx4 < 1024u; idx4 += 256u) {
            uint kk = idx4 >> 5;
            uint c4 = (idx4 & 31u) * 4u;
            float4 hv = float4(0.0f);
            if (kk < k_cnt) {
                uint kv_row = (kb + kk) % p.kv_cap;
                hv = float4(*(device const half4*)(kv_v + size_t(kv_row) * kv_dim + size_t(hk) * 128u + c4));
            }
            *(threadgroup float4*)(sKV + kk * 128u + c4) = hv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float row_alpha = sAlpha[sg_m * 8u + (lane & 7u)];
        if (simd_any(row_alpha != 1.0f)) {
            simdgroup_float8x8 D_a;
            simdgroup_load(D_a, sDiag + sg_m * 64u, 8u);
            for (uint d = 0u; d < 8u; ++d) {
                simdgroup_float8x8 tmp;
                simdgroup_multiply(tmp, D_a, O_reg[d]);
                O_reg[d] = tmp;
            }
        }

        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_float8x8 P_tile;
            simdgroup_load(P_tile, sP + (sg_m * 8u) * 32u + j * 8u, 32u);
            for (uint d = 0u; d < 8u; ++d) {
                simdgroup_float8x8 V_tile;
                simdgroup_load(V_tile, sKV + (j * 8u) * 128u + sg_d * 64u + d * 8u, 128u);
                simdgroup_multiply_accumulate(O_reg[d], P_tile, V_tile, O_reg[d]);
            }
        }
        if (kb + 32u < k_hi) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint r_i = 0u; r_i < 4u; ++r_i) {
        if (lane == 0u) {
            float mr = m_row[r_i];
            float m_tot = max(mr, 0.0f);
            float sc = (mr == -INFINITY) ? 0.0f : exp(mr - m_tot);
            float denom = l_row[r_i] * sc + exp(-m_tot);
            sInvL[sgid * 4u + r_i] = sc / denom;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* sOut_sg = sKV + sgid * 256u;
    for (uint half_d = 0u; half_d < 2u; ++half_d) {
        for (uint sub = 0u; sub < 4u; ++sub) {
            simdgroup_store(O_reg[half_d * 4u + sub], sOut_sg + sub * 8u, 32u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step4 = lane; step4 < 64u; step4 += 32u) {
            uint r_in_8 = step4 >> 3;
            uint c4 = (step4 & 7u) * 4u;
            uint qr = sg_m * 8u + r_in_8;
            uint t = t0 + qr;
            if (t < p.n_tok) {
                uint col = sg_d * 64u + half_d * 32u + c4;
                float4 ov = *(threadgroup float4*)(sOut_sg + r_in_8 * 32u + c4);
                float inv_l = sInvL[qr];
                float4 g4 = *(device const float4*)(gate + size_t(t) * p.gate_stride + size_t(h) * 128u + col);
                float4 gated = float4(
                    (ov.x * inv_l) * ink2o_sigmoid(g4.x),
                    (ov.y * inv_l) * ink2o_sigmoid(g4.y),
                    (ov.z * inv_l) * ink2o_sigmoid(g4.z),
                    (ov.w * inv_l) * ink2o_sigmoid(g4.w));
                *(device float4*)(out + size_t(t) * p.out_stride + size_t(h) * 128u + col) = gated;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 9. Fused decode row tail (`ink2_row_fused`): one threadgroup per token runs
//    [MoE combine] -> short conv + residual / block push -> [depth mix] -> [RMSNorm]
//    back to back, separated by device-memory threadgroup barriers instead of
//    dispatch boundaries. Every phase repeats the arithmetic of the standalone kernel
//    (`ink2_moe_combine`, `ink2_short_conv_resid`, `ink2_mix`, `ink2_rms_norm`) in the
//    same order, so outputs match the unfused path bit for bit.
// ============================================================================

struct Ink2RowFusedParams {
    uint n_tok;
    uint dim;
    // combine: x(t, c) = sum_k partial[(t * top_k + k) * dim + c] * wts[t * top_k + k]
    uint has_combine;
    uint top_k;
    // conv
    uint conv_k;
    uint hist_rows;
    uint hist_stride;
    uint hist_off;
    uint pos0;
    uint x_stride;
    uint resid_stride;
    uint out_stride;
    uint block_stride;
    float conv_scale;
    uint mode;
    uint write_hist;
    // mix over [blocks..., conv out]
    uint n_queries;      // 0: no mix
    uint n_blocks;
    uint block_t_stride;
    uint mix_out_t_stride;
    uint mix_out_q_stride;
    float mix_scale;
    float mix_eps;
    // norm of mix query 0 (with weight)
    uint has_norm;
    uint norm_out_stride;
    float norm_eps;
    uint _pad[2];
    uint state_offs[INK2_MIX_MAX_STATES];
};

inline float ink2_row_x(
    device const float* x, device const float* wts, constant Ink2RowFusedParams& p, uint t, uint c)
{
    if (p.has_combine == 0u) return x[size_t(t) * p.x_stride + c];
    uint w_base = t * p.top_k;
    uint p_base = w_base * p.dim + c;
    float sum = x[p_base] * wts[w_base];
    for (uint k = 1u; k < p.top_k; ++k) {
        sum = fma(x[p_base + k * p.dim], wts[w_base + k], sum);
    }
    return sum;
}

// Maximum simdgroups per threadgroup of `ink2_row_fused` (host clamps to pipeline limit <= 1024).
#define RF_MAX_NSG 32u

inline float ink2_rf_tg_sum(float val, uint sgid, uint lane, uint nsg, threadgroup float* sg_sums) {
    val = simd_sum(val);
    if (lane == 0u) sg_sums[sgid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = simd_sum((lane < nsg) ? sg_sums[lane] : 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

kernel void ink2_row_fused(
    device const float* x [[buffer(0)]],
    device const float* wts [[buffer(1)]],
    device const float* conv_w [[buffer(2)]],
    device const float* resid [[buffer(3)]],
    device float* hist [[buffer(4)]],
    device float* out [[buffer(5)]],
    device float* blocks_arena [[buffer(6)]],
    device const float* queries [[buffer(7)]],
    device float* mix_out [[buffer(8)]],
    device const float* norm_w [[buffer(9)]],
    device float* norm_out [[buffer(10)]],
    constant Ink2RowFusedParams& p [[buffer(11)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    uint nsg = tpg >> 5;
    threadgroup float sg_sums[RF_MAX_NSG];
    threadgroup float weights[INK2_MIX_MAX_Q * INK2_MIX_MAX_STATES];
    threadgroup float sg_sums_all[INK2_MIX_MAX_STATES * INK2_MIX_MAX_Q * RF_MAX_NSG];
    if (t >= p.n_tok) return;

    // ---- phase 1: (combine) + short conv + residual / block push (ink2_short_conv_resid) ----
    uint pos = p.pos0 + t;
    device float* my_hist = hist;
    device const float* rt = resid + size_t(t) * p.resid_stride;
    device float* yt = out + size_t(t) * p.out_stride;
    // Block push target: state_offs[0] when mode == 2 (the newest block, written here).
    device float* bt = (device float*)((device uchar*)blocks_arena + p.state_offs[0]) + size_t(t) * p.block_t_stride;

    float ss = 0.0f;
    for (uint c = tid; c < p.dim; c += tpg) {
        device const float* wc = conv_w + size_t(c) * p.conv_k;
        float x0 = ink2_row_x(x, wts, p, t, c);
        float sum = x0 * wc[p.conv_k - 1u];
        for (uint lag = 1u; lag < p.conv_k; ++lag) {
            float xv = 0.0f;
            if (t >= lag) {
                xv = ink2_row_x(x, wts, p, t - lag, c);
            } else if (pos >= lag) {
                uint hp = (pos - lag) % p.hist_rows;
                xv = my_hist[size_t(hp) * p.hist_stride + p.hist_off + c];
            }
            sum = fma(xv, wc[p.conv_k - 1u - lag], sum);
        }
        float cv = (x0 + sum) * p.conv_scale;
        if (p.mode == 1u) {
            yt[c] = rt[c] + cv;
        } else {
            yt[c] = cv;
        }
        if (p.mode == 2u) {
            float rv = rt[c];
            ss = fma(rv, rv, ss);
        }
    }

    if (p.write_hist != 0u) {
        uint wh = pos % p.hist_rows;
        device float* hdst = my_hist + size_t(wh) * p.hist_stride + p.hist_off;
        for (uint c = tid; c < p.dim; c += tpg) hdst[c] = ink2_row_x(x, wts, p, t, c);
    }

    if (p.mode == 2u) {
        ss = ink2_rf_tg_sum(ss, sgid, lane, nsg, sg_sums);
        float inv = rsqrt(ss / float(p.dim) + 1e-6f);
        for (uint c = tid; c < p.dim; c += tpg) bt[c] = rt[c] * inv;
    }

    if (p.n_queries == 0u) return;
    threadgroup_barrier(mem_flags::mem_device);

    // ---- phase 2: depth mix over [blocks..., yt] (ink2_mix, aligned4 path) ----
    uint d4 = p.dim >> 2;
    device const float* curt = yt;
    ss = 0.0f;
    {
        device const float4* curt4 = (device const float4*)curt;
        for (uint i = tid; i < d4; i += tpg) {
            float4 v = curt4[i];
            ss = fma(v.w, v.w, fma(v.z, v.z, fma(v.y, v.y, fma(v.x, v.x, ss))));
        }
    }
    ss = ink2_rf_tg_sum(ss, sgid, lane, nsg, sg_sums);
    float inv_cur = rsqrt(ss / float(p.dim) + p.mix_eps);

    uint n_states = p.n_blocks + 1u;
    {
        // All states' query dots in one pass (no barrier per state). Each (state, query)
        // reduction runs the same lane order, simd_sum and cross-simdgroup sum as the serial loop.
        device const float4* qbase4 = (device const float4*)queries;
        uint d4b = p.dim >> 2;
        for (uint k0 = 0u; k0 < n_states; k0 += 4u) {
            float qdot[4][INK2_MIX_MAX_Q];
            for (uint kk = 0u; kk < 4u; ++kk)
                for (uint q = 0u; q < INK2_MIX_MAX_Q; ++q) qdot[kk][q] = 0.0f;
            device const float4* st4[4];
            float ksc[4];
            for (uint kk = 0u; kk < 4u; ++kk) {
                uint k = min(k0 + kk, n_states - 1u);
                device const float* st = (k < p.n_blocks)
                    ? ((device const float*)((device const uchar*)blocks_arena + p.state_offs[k]) + size_t(t) * p.block_t_stride)
                    : curt;
                st4[kk] = (device const float4*)st;
                ksc[kk] = (k < p.n_blocks) ? 1.0f : inv_cur;
            }
            for (uint i = tid; i < d4b; i += tpg) {
                float4 sv[4];
                for (uint kk = 0u; kk < 4u; ++kk) sv[kk] = st4[kk][i] * ksc[kk];
                for (uint q = 0u; q < p.n_queries; ++q) {
                    float4 qv = qbase4[size_t(q) * d4b + i];
                    for (uint kk = 0u; kk < 4u; ++kk)
                        qdot[kk][q] = fma(sv[kk].w, qv.w, fma(sv[kk].z, qv.z, fma(sv[kk].y, qv.y, fma(sv[kk].x, qv.x, qdot[kk][q]))));
                }
            }
            for (uint kk = 0u; kk < 4u; ++kk) {
                uint k = k0 + kk;
                if (k >= n_states) break;
                for (uint q = 0u; q < p.n_queries; ++q) {
                    float sg_tot = simd_sum(qdot[kk][q]);
                    if (lane == 0u) sg_sums_all[(k * INK2_MIX_MAX_Q + q) * RF_MAX_NSG + sgid] = sg_tot;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0u) {
            for (uint k = 0u; k < n_states; ++k) {
                for (uint q = 0u; q < p.n_queries; ++q) {
                    float total = simd_sum((lane < nsg) ? sg_sums_all[(k * INK2_MIX_MAX_Q + q) * RF_MAX_NSG + lane] : 0.0f);
                    if (lane == 0u) weights[q * INK2_MIX_MAX_STATES + k] = total * p.mix_scale;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        for (uint q = 0u; q < p.n_queries; ++q) {
            uint base = q * INK2_MIX_MAX_STATES;
            float mx = -INFINITY;
            for (uint k = 0u; k < n_states; ++k) mx = max(mx, weights[base + k]);
            float sum = 0.0f;
            for (uint k = 0u; k < n_states; ++k) {
                float e = exp(weights[base + k] - mx);
                weights[base + k] = e;
                sum += e;
            }
            float inv = 1.0f / sum;
            for (uint k = 0u; k < n_states; ++k) weights[base + k] *= inv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < d4; i += tpg) {
        float4 acc[INK2_MIX_MAX_Q];
        for (uint q = 0u; q < INK2_MIX_MAX_Q; ++q) acc[q] = float4(0.0f);
        for (uint k = 0u; k < n_states; ++k) {
            device const float* st = (k < p.n_blocks)
                ? ((device const float*)((device const uchar*)blocks_arena + p.state_offs[k]) + size_t(t) * p.block_t_stride)
                : curt;
            float4 sv = ((device const float4*)st)[i];
            if (k == p.n_blocks) sv *= inv_cur;
            for (uint q = 0u; q < p.n_queries; ++q) {
                acc[q] = fma(weights[q * INK2_MIX_MAX_STATES + k], sv, acc[q]);
            }
        }
        for (uint q = 0u; q < p.n_queries; ++q) {
            ((device float4*)(mix_out + size_t(q) * p.mix_out_q_stride + size_t(t) * p.mix_out_t_stride))[i] = acc[q];
        }
    }

    if (p.has_norm == 0u) return;
    threadgroup_barrier(mem_flags::mem_device);

    // ---- phase 3: RMSNorm of mix query 0 with weight (ink2_rms_norm, aligned4 path) ----
    device const float* xr = mix_out + size_t(t) * p.mix_out_t_stride;
    device float* yr = norm_out + size_t(t) * p.norm_out_stride;
    float nss = 0.0f;
    device const float4* xr4 = (device const float4*)xr;
    for (uint i = tid; i < d4; i += tpg) {
        float4 v = xr4[i];
        nss = fma(v.w, v.w, fma(v.z, v.z, fma(v.y, v.y, fma(v.x, v.x, nss))));
    }
    nss = ink2_rf_tg_sum(nss, sgid, lane, nsg, sg_sums);
    float ninv = rsqrt(nss / float(p.dim) + p.norm_eps);
    device float4* yr4 = (device float4*)yr;
    device const float4* w4 = (device const float4*)norm_w;
    for (uint i = tid; i < d4; i += tpg) {
        float4 y = xr4[i] * ninv;
        y *= w4[i];
        yr4[i] = y;
    }
}
