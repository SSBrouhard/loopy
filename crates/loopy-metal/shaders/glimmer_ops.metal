// Muse Glimmer 1.5 target non-weight Metal kernels (`ShaderSuite::GlimmerOps`).
// All kernels target standard Metal 2.4 (`simd_sum` / `simd_max`, no Metal 3/4 features)
// so they run identically on bare-metal Apple Silicon and virtualized M6 (Apple Paravirtual).

#define GLM_TREE_DEPTH 32u
#define GLM_SPLIT_KEYS 128u
#define GLM_MAX_HD 256u

struct GlmRmsParams {
    uint n_tok;
    uint d;
    uint x_stride;
    uint out_stride;
    uint act_quant;   // 0 = None, 1 = Int8, 2 = Int16
    float eps;
    uint _pad0;
    uint _pad1;
};

struct GlmPostNormResParams {
    uint n_tok;
    uint d;
    uint x_stride;
    uint y_stride;
    float eps;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct GlmSwigluParams {
    uint n_tok;
    uint ff;
    uint gate_stride;
    uint up_stride;
    uint out_stride;
    uint act_quant;   // 0 = None, 1 = Int8, 2 = Int16
    uint _pad0;
    uint _pad1;
};

struct GlmQkRopeKvParams {
    uint n_tok;
    uint n_heads;
    uint n_kv_heads;
    uint hd;
    uint rope_dim;
    uint q_stride;
    uint k_stride;
    uint v_stride;
    uint kv_dim;
    uint kv_slot_stride; // elements per slot (kv_cap * kv_dim)
    uint pos0;
    uint slot0;
    uint mode;           // 0 = contiguous, 1 = batch, 2 = tree
    uint is_swa;         // 1 = interleaved RoPE, 0 = NoPE (global layer)
    float eps;
    uint _pad0;
};

struct GlmAttnParams {
    uint n_tok;
    uint n_heads;
    uint n_kv_heads;
    uint hd;
    uint q_stride;
    uint gate_stride;
    uint out_stride;
    uint kv_dim;
    uint kv_slot_stride;
    uint pos0;
    uint slot0;
    uint sliding_window;
    uint is_swa;
    uint mode;           // 0 = contiguous, 1 = batch, 2 = tree
    uint n_splits;
    float scale;
};

struct GlmTreeCommitParams {
    uint n_keep;
    uint kv_dim;
    uint pos0;
    uint _pad0;
};

struct GlmArgmaxParams {
    uint n_tok;
    uint vocab;
    uint stride;
    uint n_tg;
    float logit_scale;
    float softcap;
    uint _pad0;
    uint _pad1;
};

struct GlmCopyTapParams {
    uint n_tok;
    uint d;
    uint src_stride;
    uint tap_idx;
    uint n_taps;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

inline float glm_tg_sum(float val, uint lid, uint nthr, threadgroup float* smem) {
    float s = simd_sum(val);
    if ((lid & 31u) == 0u) smem[lid >> 5] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (nthr + 31u) >> 5;
    float total = 0.0f;
    if (lid < 32u) {
        total = (lid < n_sg) ? smem[lid] : 0.0f;
        total = simd_sum(total);
        if (lid == 0u) smem[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

inline float glm_tg_max(float val, uint lid, uint nthr, threadgroup float* smem) {
    float m = simd_max(val);
    if ((lid & 31u) == 0u) smem[lid >> 5] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (nthr + 31u) >> 5;
    float total = -INFINITY;
    if (lid < 32u) {
        total = (lid < n_sg) ? smem[lid] : -INFINITY;
        total = simd_max(total);
        if (lid == 0u) smem[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

inline float glm_act_scale(float amax, uint act_quant) {
    if (act_quant == 1u) {
        float raw = max(amax / 127.0f, 5.9604645e-8f);
        float s = float(half(raw));
        return isfinite(s) ? s : 65504.0f;
    }
    return max(amax / 32639.0f, 5.9604645e-8f);
}

inline float glm_quant_val(float v, float scale, uint act_quant) {
    float lim = (act_quant == 1u) ? 127.0f : 32639.0f;
    return clamp(rint(v / scale), -lim, lim) * scale;
}

// 1 threadgroup (256 threads) per token.
kernel void glm_rms_norm(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GlmRmsParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint nthr [[threads_per_threadgroup]]
) {
    if (tgid >= p.n_tok) return;
    threadgroup float smem[32];
    device const float* xr = x + ulong(tgid) * p.x_stride;
    device float* yr = out + ulong(tgid) * p.out_stride;

    float ss = 0.0f;
    for (uint i = lid; i < p.d; i += nthr) {
        float v = xr[i];
        ss += v * v;
    }
    float mean_sq = glm_tg_sum(ss, lid, nthr, smem) / float(p.d);
    float inv = rsqrt(mean_sq + p.eps);

    if (p.act_quant == 0u) {
        for (uint i = lid; i < p.d; i += nthr) {
            yr[i] = xr[i] * inv * w[i];
        }
        return;
    }

    float amax = 0.0f;
    for (uint i = lid; i < p.d; i += nthr) {
        float v = xr[i] * inv * w[i];
        yr[i] = v;
        amax = max(amax, fabs(v));
    }
    amax = glm_tg_max(amax, lid, nthr, smem);
    float scale = glm_act_scale(amax, p.act_quant);
    for (uint i = lid; i < p.d; i += nthr) {
        yr[i] = glm_quant_val(yr[i], scale, p.act_quant);
    }
}

// Standalone in-place activation fake-quantization over [n_tok][d].
kernel void glm_fake_quant(
    device float* x [[buffer(0)]],
    constant GlmRmsParams& p [[buffer(1)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint nthr [[threads_per_threadgroup]]
) {
    if (tgid >= p.n_tok || p.act_quant == 0u) return;
    threadgroup float smem[32];
    device float* xr = x + ulong(tgid) * p.x_stride;
    float amax = 0.0f;
    for (uint i = lid; i < p.d; i += nthr) {
        amax = max(amax, fabs(xr[i]));
    }
    amax = glm_tg_max(amax, lid, nthr, smem);
    float scale = glm_act_scale(amax, p.act_quant);
    for (uint i = lid; i < p.d; i += nthr) {
        xr[i] = glm_quant_val(xr[i], scale, p.act_quant);
    }
}

// Fused post-norm + residual add: x[t] += rms_norm(y[t], eps) * post_w.
kernel void glm_post_norm_res(
    device float* x [[buffer(0)]],
    device const float* y [[buffer(1)]],
    device const float* w [[buffer(2)]],
    constant GlmPostNormResParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint nthr [[threads_per_threadgroup]]
) {
    if (tgid >= p.n_tok) return;
    threadgroup float smem[32];
    device float* xr = x + ulong(tgid) * p.x_stride;
    device const float* yr = y + ulong(tgid) * p.y_stride;

    float ss = 0.0f;
    for (uint i = lid; i < p.d; i += nthr) {
        float v = yr[i];
        ss += v * v;
    }
    float inv = rsqrt(glm_tg_sum(ss, lid, nthr, smem) / float(p.d) + p.eps);
    for (uint i = lid; i < p.d; i += nthr) {
        xr[i] += yr[i] * inv * w[i];
    }
}

// Fused SwiGLU: out = silu(gate) * up, with optional per-token activation quantization.
kernel void glm_swiglu(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GlmSwigluParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint nthr [[threads_per_threadgroup]]
) {
    if (tgid >= p.n_tok) return;
    threadgroup float smem[32];
    device const float* gr = gate + ulong(tgid) * p.gate_stride;
    device const float* ur = up + ulong(tgid) * p.up_stride;
    device float* yr = out + ulong(tgid) * p.out_stride;

    if (p.act_quant == 0u) {
        for (uint i = lid; i < p.ff; i += nthr) {
            float g = gr[i];
            float s = g / (1.0f + exp(-g));
            yr[i] = s * ur[i];
        }
        return;
    }

    float amax = 0.0f;
    for (uint i = lid; i < p.ff; i += nthr) {
        float g = gr[i];
        float v = (g / (1.0f + exp(-g))) * ur[i];
        yr[i] = v;
        amax = max(amax, fabs(v));
    }
    amax = glm_tg_max(amax, lid, nthr, smem);
    float scale = glm_act_scale(amax, p.act_quant);
    for (uint i = lid; i < p.ff; i += nthr) {
        yr[i] = glm_quant_val(yr[i], scale, p.act_quant);
    }
}

// Per-head Q & K RMSNorm + interleaved RoPE (sliding layers only) + KV cache write.
// Grid: [n_heads + n_kv_heads, n_tok, 1], TPG: [32, 1, 1] (one simdgroup per head).
kernel void glm_qk_norm_rope_kv(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* q_norm [[buffer(3)]],
    device const float* k_norm [[buffer(4)]],
    device const float* rope_freq [[buffer(5)]],
    device half* kv_k [[buffer(6)]],
    device half* kv_v [[buffer(7)]],
    device half* node_k [[buffer(8)]],
    device half* node_v [[buffer(9)]],
    device const uint* meta [[buffer(10)]], // batch: [slots(64), pos(64)]; tree: [depth(64), anc(64*32)]
    constant GlmQkRopeKvParams& p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h_idx = tgid.x;
    uint t = tgid.y;
    if (t >= p.n_tok) return;

    uint pos = p.pos0 + t;
    uint slot = p.slot0;
    if (p.mode == 1u) {
        slot = meta[t];
        pos = meta[64u + t];
    } else if (p.mode == 2u) {
        pos = p.pos0 + meta[t];
    }

    bool is_q = (h_idx < p.n_heads);
    uint h = is_q ? h_idx : (h_idx - p.n_heads);
    device float* vec = is_q
        ? (q + ulong(t) * p.q_stride + h * p.hd)
        : (k + ulong(t) * p.k_stride + h * p.hd);
    device const float* nw = is_q ? q_norm : k_norm;

    float ss = 0.0f;
    for (uint i = lane; i < p.hd; i += 32u) {
        float x = vec[i];
        ss += x * x;
    }
    float inv = rsqrt(simd_sum(ss) / float(p.hd) + p.eps);

    // Load normalized values into registers (up to 8 per lane for hd <= 256).
    float vals[8];
    for (uint r = 0u; r < 8u; ++r) {
        uint i = lane + r * 32u;
        if (i < p.hd) vals[r] = vec[i] * inv * nw[i];
    }

    // Interleaved RoPE on pairs (2j, 2j+1) when sliding-window layer.
    if (p.is_swa != 0u && p.rope_dim > 0u) {
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < p.rope_dim) {
                uint pair = i >> 1;
                float ang = float(pos) * rope_freq[pair];
                float s = sin(ang);
                float c = cos(ang);
                float partner = simd_shuffle_xor(vals[r], 1u);
                if ((i & 1u) == 0u) {
                    vals[r] = vals[r] * c - partner * s;
                } else {
                    vals[r] = partner * s + vals[r] * c;
                }
            }
        }
    }

    if (is_q) {
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < p.hd) vec[i] = vals[r];
        }
    } else {
        device const float* vr = v + ulong(t) * p.v_stride + h * p.hd;
        device half* dst_k;
        device half* dst_v;
        if (p.mode == 2u) {
            ulong off = ulong(t) * p.kv_dim + h * p.hd;
            dst_k = node_k + off;
            dst_v = node_v + off;
        } else {
            ulong off = ulong(slot) * p.kv_slot_stride + ulong(pos) * p.kv_dim + h * p.hd;
            dst_k = kv_k + off;
            dst_v = kv_v + off;
        }
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < p.hd) {
                dst_k[i] = half(vals[r]);
                dst_v[i] = half(vr[i]);
            }
        }
    }
}

// Split-K causal GQA attention (contiguous, batch, or ancestor-masked tree).
// Grid: [n_heads, n_tok, n_splits], TPG: [32, 1, 1] (one simdgroup per (head, token, split)).
// Partials layout: [t][h][split][hd + 2] where last 2 floats are (m, l).
kernel void glm_attn_split(
    device const float* q [[buffer(0)]],
    device const half* kv_k [[buffer(1)]],
    device const half* kv_v [[buffer(2)]],
    device const half* node_k [[buffer(3)]],
    device const half* node_v [[buffer(4)]],
    device const uint* meta [[buffer(5)]],
    device float* partials [[buffer(6)]],
    constant GlmAttnParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    uint sp = tgid.z;
    if (h >= p.n_heads || t >= p.n_tok || sp >= p.n_splits) return;

    uint pos = p.pos0 + t;
    uint slot = p.slot0;
    uint tree_d = 0u;
    if (p.mode == 1u) {
        slot = meta[t];
        pos = meta[64u + t];
    } else if (p.mode == 2u) {
        tree_d = meta[t];
        pos = p.pos0 + tree_d;
    }

    uint first = (p.is_swa != 0u && p.sliding_window > 0u && pos >= p.sliding_window)
        ? (pos + 1u - p.sliding_window) : 0u;

    uint n_committed = 0u;
    uint total_keys = 0u;
    if (p.mode == 2u) {
        n_committed = (p.pos0 > first) ? (p.pos0 - first) : 0u;
        total_keys = n_committed + (tree_d + 1u);
    } else {
        total_keys = pos + 1u - first;
        n_committed = total_keys;
    }

    uint chunk = (total_keys + p.n_splits - 1u) / p.n_splits;
    uint k_beg = sp * chunk;
    uint k_end = min(k_beg + chunk, total_keys);

    ulong part_stride = ulong(p.hd + 2u);
    device float* pout = partials + ((ulong(t) * p.n_heads + h) * p.n_splits + sp) * part_stride;

    if (k_beg >= k_end) {
        if (lane == 0u) {
            pout[p.hd] = -INFINITY;
            pout[p.hd + 1u] = 0.0f;
        }
        return;
    }

    uint gqa = p.n_heads / p.n_kv_heads;
    uint kvh = h / gqa;
    device const float* qv = q + ulong(t) * p.q_stride + h * p.hd;
    float qreg[8];
    float acc[8];
    for (uint r = 0u; r < 8u; ++r) {
        uint i = lane + r * 32u;
        qreg[r] = (i < p.hd) ? qv[i] : 0.0f;
        acc[r] = 0.0f;
    }

    ulong slot_off = ulong(slot) * p.kv_slot_stride + kvh * p.hd;
    float m = -INFINITY;
    float l = 0.0f;

    for (uint ki = k_beg; ki < k_end; ++ki) {
        device const half* kp;
        device const half* vp;
        if (ki < n_committed) {
            ulong off = slot_off + ulong(first + ki) * p.kv_dim;
            kp = kv_k + off;
            vp = kv_v + off;
        } else {
            uint anc_idx = ki - n_committed;
            uint node = meta[64u + t * GLM_TREE_DEPTH + anc_idx];
            ulong off = ulong(node) * p.kv_dim + kvh * p.hd;
            kp = node_k + off;
            vp = node_v + off;
        }

        float dot = 0.0f;
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < p.hd) dot += qreg[r] * float(kp[i]);
        }
        float score = simd_sum(dot) * p.scale;

        float m_new = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
        float w = exp(score - m_new);
        l = l * alpha + w;
        m = m_new;
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < p.hd) acc[r] = acc[r] * alpha + w * float(vp[i]);
        }
    }

    for (uint r = 0u; r < 8u; ++r) {
        uint i = lane + r * 32u;
        if (i < p.hd) pout[i] = acc[r];
    }
    if (lane == 0u) {
        pout[p.hd] = m;
        pout[p.hd + 1u] = l;
    }
}

// Merge split-K partials + fused output gate: out = (attn) * sigmoid(gate).
// Grid: [n_heads, n_tok, 1], TPG: [32, 1, 1].
kernel void glm_attn_merge(
    device const float* partials [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GlmAttnParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.n_tok) return;

    ulong part_stride = ulong(p.hd + 2u);
    device const float* base = partials + (ulong(t) * p.n_heads + h) * p.n_splits * part_stride;

    float m_max = -INFINITY;
    for (uint sp = 0u; sp < p.n_splits; ++sp) {
        m_max = max(m_max, base[sp * part_stride + p.hd]);
    }

    float l_sum = 0.0f;
    float acc[8];
    for (uint r = 0u; r < 8u; ++r) acc[r] = 0.0f;

    for (uint sp = 0u; sp < p.n_splits; ++sp) {
        device const float* pr = base + sp * part_stride;
        float lsp = pr[p.hd + 1u];
        if (lsp == 0.0f) continue;
        float w = exp(pr[p.hd] - m_max);
        l_sum += lsp * w;
        for (uint r = 0u; r < 8u; ++r) {
            uint i = lane + r * 32u;
            if (i < p.hd) acc[r] += pr[i] * w;
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device const float* gr = gate + ulong(t) * p.gate_stride + h * p.hd;
    device float* yr = out + ulong(t) * p.out_stride + h * p.hd;
    for (uint r = 0u; r < 8u; ++r) {
        uint i = lane + r * 32u;
        if (i < p.hd) {
            float gv = gr[i];
            float sig = 1.0f / (1.0f + exp(-gv));
            yr[i] = (acc[r] * inv_l) * sig;
        }
    }
}

// Copy accepted tree nodes from node_k/node_v into committed slot-0 kv_k/kv_v.
// Grid: [ceil(kv_dim / 256), n_keep, 1], TPG: [256, 1, 1].
kernel void glm_tree_commit(
    device const half* node_k [[buffer(0)]],
    device const half* node_v [[buffer(1)]],
    device half* kv_k [[buffer(2)]],
    device half* kv_v [[buffer(3)]],
    device const uint* keep [[buffer(4)]],
    constant GlmTreeCommitParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint j = gid.y;
    if (c >= p.kv_dim || j >= p.n_keep) return;
    uint node = keep[j];
    ulong src = ulong(node) * p.kv_dim + c;
    ulong dst = ulong(p.pos0 + j) * p.kv_dim + c;
    kv_k[dst] = node_k[src];
    kv_v[dst] = node_v[src];
}

// Stage 1 argmax over logits with optional logit_scale + softcap.
// Grid: [n_tg, n_tok, 1], TPG: [256, 1, 1].
kernel void glm_argmax_s1(
    device const float* logits [[buffer(0)]],
    device uint* part_tok [[buffer(1)]],
    device float* part_val [[buffer(2)]],
    constant GlmArgmaxParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint2 tpg [[threads_per_threadgroup]]
) {
    uint tg = tgid.x;
    uint t = tgid.y;
    uint nthr = tpg.x;
    if (tg >= p.n_tg || t >= p.n_tok) return;

    device const float* row = logits + ulong(t) * p.stride;
    uint chunk = (p.vocab + p.n_tg - 1u) / p.n_tg;
    uint beg = tg * chunk;
    uint end = min(beg + chunk, p.vocab);

    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = beg + lid; i < end; i += nthr) {
        float v = row[i];
        if (p.logit_scale != 0.0f) v *= p.logit_scale;
        if (p.softcap > 0.0f) v = p.softcap * tanh(v / p.softcap);
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    threadgroup float sm_v[32];
    threadgroup uint sm_i[32];
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if ((lid & 31u) == 0u) {
        sm_v[lid >> 5] = best_v;
        sm_i[lid >> 5] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < 32u) {
        uint n_sg = (nthr + 31u) >> 5;
        best_v = (lid < n_sg) ? sm_v[lid] : -INFINITY;
        best_i = (lid < n_sg) ? sm_i[lid] : 0u;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            uint oi = simd_shuffle_down(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lid == 0u) {
            part_tok[ulong(t) * p.n_tg + tg] = best_i;
            part_val[ulong(t) * p.n_tg + tg] = best_v;
        }
    }
}

// Stage 2 argmax reduction across n_tg partials -> out_tok[n_tok], out_val[n_tok].
// Grid: [n_tok, 1, 1], TPG: [256, 1, 1].
kernel void glm_argmax_s2(
    device const uint* part_tok [[buffer(0)]],
    device const float* part_val [[buffer(1)]],
    device uint* out_tok [[buffer(2)]],
    device float* out_val [[buffer(3)]],
    constant GlmArgmaxParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint nthr [[threads_per_threadgroup]]
) {
    uint t = tgid;
    if (t >= p.n_tok) return;
    float best_v = -INFINITY;
    uint best_i = 0u;
    ulong base = ulong(t) * p.n_tg;
    for (uint i = lid; i < p.n_tg; i += nthr) {
        float v = part_val[base + i];
        uint tok = part_tok[base + i];
        if (v > best_v || (v == best_v && tok < best_i)) {
            best_v = v;
            best_i = tok;
        }
    }
    threadgroup float sm_v[32];
    threadgroup uint sm_i[32];
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if ((lid & 31u) == 0u) {
        sm_v[lid >> 5] = best_v;
        sm_i[lid >> 5] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < 32u) {
        uint n_sg = (nthr + 31u) >> 5;
        best_v = (lid < n_sg) ? sm_v[lid] : -INFINITY;
        best_i = (lid < n_sg) ? sm_i[lid] : 0u;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            uint oi = simd_shuffle_down(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lid == 0u) {
            out_tok[t] = best_i;
            out_val[t] = best_v;
        }
    }
}

// Copy residual stream [n_tok][d] into taps[t][tap_idx * d .. (tap_idx + 1) * d].
kernel void glm_copy_tap(
    device const float* src [[buffer(0)]],
    device float* taps [[buffer(1)]],
    constant GlmCopyTapParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= p.d || t >= p.n_tok) return;
    taps[(ulong(t) * p.n_taps + p.tap_idx) * p.d + c] = src[ulong(t) * p.src_stride + c];
}
