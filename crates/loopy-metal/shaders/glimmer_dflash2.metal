// Muse Glimmer DFlash-2 speculative drafter non-weight Metal kernels (`ShaderSuite::GlimmerDFlash2`).

#define DFL_MAX_TOPK 16u

struct DflConvParams {
    uint n_block;
    uint d;
    uint kernel_sz;
    uint groups;
    uint group_size;
    uint side;       // 0 = input conv, 1 = output conv
    uint add_res;    // 1 = out += res
    uint _pad0;
};

struct DflQkRopeParams {
    uint n_tok;
    uint n_heads;
    uint n_kv_heads;
    uint hd;
    uint rope_dim;
    uint pos0;
    uint kv_dim;
    uint inject_mode; // 1 = K-only norm+RoPE + write F16 ctx_k/ctx_v; 0 = in-place Q&K norm+RoPE
    float eps;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct DflBlockAttnParams {
    uint n_ctx;
    uint n_block;
    uint n_heads;
    uint n_kv_heads;
    uint hd;
    uint kv_dim;
    uint sliding_window;
    uint is_swa;
    uint n_splits;
    float scale;
    uint _pad0;
    uint _pad1;
};

struct DflTopkParams {
    uint n_slots;    // n_block - 1 (slots 1..n_block)
    uint vocab;
    uint top_k;
    uint n_tg;
    float logit_scale;
    float softcap;   // >0 only when !softcap_after_correction
    uint _pad0;
    uint _pad1;
};

struct DflSelectorParams {
    uint n_slots;    // n_block - 1
    uint top_k;
    uint rank;
    float softcap;   // >0 only when softcap_after_correction
};

// Dynamic grouped depthwise conv over [n_block][d].
// Grid: [ceil(d / 256), n_block, 1], TPG: [256, 1, 1].
kernel void dfl_conv_side(
    device const float* x [[buffer(0)]],
    device const float* dyn [[buffer(1)]],
    device const float* base [[buffer(2)]],
    device const float* res [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant DflConvParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= p.d || t >= p.n_block) return;

    uint g = c / p.group_size;
    uint n_taps = min(p.kernel_sz, t + 1u);
    uint dyn_stride = 2u * p.kernel_sz * p.groups;
    float acc = (p.add_res != 0u) ? res[ulong(t) * p.d + c] : 0.0f;

    for (uint tap = 0u; tap < n_taps; ++tap) {
        uint st = p.side * p.kernel_sz + tap;
        float coeff = dyn[ulong(t) * dyn_stride + st * p.groups + g] + base[ulong(st) * p.d + c];
        acc += coeff * x[ulong(t - tap) * p.d + c];
    }
    out[ulong(t) * p.d + c] = acc;
}

// Per-head Q/K RMSNorm + NeoX (rotate-half) RoPE.
// inject_mode == 1: Grid [n_kv_heads, n_tok, 1], TPG [32, 1, 1] -> writes F16 ctx_k/ctx_v.
// inject_mode == 0: Grid [n_heads + n_kv_heads, n_tok, 1], TPG [32, 1, 1] -> in-place F32 Q/K.
kernel void dfl_qk_norm_rope_neox(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* q_norm [[buffer(3)]],
    device const float* k_norm [[buffer(4)]],
    device const float* rope_freq [[buffer(5)]],
    device half* ctx_k [[buffer(6)]],
    device half* ctx_v [[buffer(7)]],
    constant DflQkRopeParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h_idx = tgid.x;
    uint t = tgid.y;
    if (t >= p.n_tok) return;

    bool is_q = (p.inject_mode == 0u) && (h_idx < p.n_heads);
    uint h = is_q ? h_idx : (p.inject_mode == 1u ? h_idx : (h_idx - p.n_heads));
    uint stride = is_q ? (p.n_heads * p.hd) : p.kv_dim;
    device float* vec = (is_q ? q : k) + ulong(t) * stride + h * p.hd;
    device const float* nw = is_q ? q_norm : k_norm;

    float ss = 0.0f;
    for (uint i = lane; i < p.hd; i += 32u) {
        float x = vec[i];
        ss += x * x;
    }
    float inv = rsqrt(simd_sum(ss) / float(p.hd) + p.eps);

    // Write normalized values to threadgroup memory for clean NeoX rotate-half indexing.
    threadgroup float buf[256];
    for (uint i = lane; i < p.hd; i += 32u) {
        buf[i] = vec[i] * inv * nw[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint half_rot = p.rope_dim >> 1;
    uint pos = p.pos0 + t;
    for (uint i = lane; i < half_rot; i += 32u) {
        float ang = float(pos) * rope_freq[i];
        float s = sin(ang);
        float c = cos(ang);
        float x0 = buf[i];
        float x1 = buf[i + half_rot];
        buf[i] = x0 * c - x1 * s;
        buf[i + half_rot] = x0 * s + x1 * c;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (p.inject_mode != 0u) {
        ulong dst = ulong(pos) * p.kv_dim + h * p.hd;
        device const float* vr = v + ulong(t) * p.kv_dim + h * p.hd;
        for (uint i = lane; i < p.hd; i += 32u) {
            ctx_k[dst + i] = half(buf[i]);
            ctx_v[dst + i] = half(vr[i]);
        }
    } else {
        for (uint i = lane; i < p.hd; i += 32u) {
            vec[i] = buf[i];
        }
    }
}

// Non-causal block attention split-K over [ctx_k/v (F16) || block_k/v (F32)].
// Grid: [n_heads, n_block, n_splits], TPG: [32, 1, 1].
kernel void dfl_block_attn_split(
    device const float* q [[buffer(0)]],
    device const half* ctx_k [[buffer(1)]],
    device const half* ctx_v [[buffer(2)]],
    device const float* blk_k [[buffer(3)]],
    device const float* blk_v [[buffer(4)]],
    device float* partials [[buffer(5)]],
    constant DflBlockAttnParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    uint sp = tgid.z;
    if (h >= p.n_heads || t >= p.n_block || sp >= p.n_splits) return;

    uint pos = p.n_ctx + t;
    uint first = (p.is_swa != 0u && p.sliding_window > 0u && pos >= p.sliding_window)
        ? min(pos + 1u - p.sliding_window, p.n_ctx) : 0u;
    uint n_c = p.n_ctx - first;
    uint total = n_c + p.n_block;

    uint chunk = (total + p.n_splits - 1u) / p.n_splits;
    uint k_beg = sp * chunk;
    uint k_end = min(k_beg + chunk, total);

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
    device const float* qv = q + ulong(t) * (p.n_heads * p.hd) + h * p.hd;
    float qreg[8];
    float acc[8];
    for (uint r = 0u; r < 8u; ++r) {
        uint i = lane + r * 32u;
        qreg[r] = (i < p.hd) ? qv[i] : 0.0f;
        acc[r] = 0.0f;
    }

    float m = -INFINITY;
    float l = 0.0f;

    for (uint ki = k_beg; ki < k_end; ++ki) {
        float dot = 0.0f;
        if (ki < n_c) {
            ulong off = ulong(first + ki) * p.kv_dim + kvh * p.hd;
            device const half* kp = ctx_k + off;
            device const half* vp = ctx_v + off;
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
        } else {
            uint b = ki - n_c;
            if (p.is_swa != 0u && p.sliding_window > 0u && t >= b && (t - b) >= p.sliding_window) {
                continue;
            }
            ulong off = ulong(b) * p.kv_dim + kvh * p.hd;
            device const float* kp = blk_k + off;
            device const float* vp = blk_v + off;
            for (uint r = 0u; r < 8u; ++r) {
                uint i = lane + r * 32u;
                if (i < p.hd) dot += qreg[r] * kp[i];
            }
            float score = simd_sum(dot) * p.scale;
            float m_new = max(m, score);
            float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
            float w = exp(score - m_new);
            l = l * alpha + w;
            m = m_new;
            for (uint r = 0u; r < 8u; ++r) {
                uint i = lane + r * 32u;
                if (i < p.hd) acc[r] = acc[r] * alpha + w * vp[i];
            }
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

// Merge DFlash-2 block attention partials (no output gate).
// Grid: [n_heads, n_block, 1], TPG: [32, 1, 1].
kernel void dfl_block_attn_merge(
    device const float* partials [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant DflBlockAttnParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.n_block) return;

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
    device float* yr = out + ulong(t) * (p.n_heads * p.hd) + h * p.hd;
    for (uint r = 0u; r < 8u; ++r) {
        uint i = lane + r * 32u;
        if (i < p.hd) yr[i] = acc[r] * inv_l;
    }
}

// Helper: insert (v, i) into descending top-K array of size k (<= 16).
inline void dfl_insert_topk(thread float* vals, thread uint* idxs, uint k, float v, uint idx) {
    if (v < vals[k - 1u] || (v == vals[k - 1u] && idx >= idxs[k - 1u])) return;
    uint pos = k - 1u;
    while (pos > 0u && (v > vals[pos - 1u] || (v == vals[pos - 1u] && idx < idxs[pos - 1u]))) {
        vals[pos] = vals[pos - 1u];
        idxs[pos] = idxs[pos - 1u];
        pos--;
    }
    vals[pos] = v;
    idxs[pos] = idx;
}

// Exact GPU Top-K Stage 1: each TG scans a slice of vocab for one slot, emits top_k candidates.
// Grid: [n_tg, n_slots, 1], TPG: [128, 1, 1].
kernel void dfl_topk_s1(
    device const float* logits [[buffer(0)]],
    device uint* part_tok [[buffer(1)]],
    device float* part_val [[buffer(2)]],
    constant DflTopkParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint2 tpg [[threads_per_threadgroup]]
) {
    uint tg = tgid.x;
    uint slot = tgid.y;
    uint nthr = tpg.x;
    if (tg >= p.n_tg || slot >= p.n_slots) return;

    uint k = p.top_k;
    device const float* row = logits + ulong(slot) * p.vocab;
    uint chunk = (p.vocab + p.n_tg - 1u) / p.n_tg;
    uint beg = tg * chunk;
    uint end = min(beg + chunk, p.vocab);

    float lv[DFL_MAX_TOPK];
    uint li[DFL_MAX_TOPK];
    for (uint j = 0u; j < k; ++j) {
        lv[j] = -INFINITY;
        li[j] = 0xFFFFFFFFu;
    }
    for (uint i = beg + lid; i < end; i += nthr) {
        float v = row[i];
        if (p.logit_scale != 0.0f) v *= p.logit_scale;
        if (p.softcap > 0.0f) v = p.softcap * tanh(v / p.softcap);
        dfl_insert_topk(lv, li, k, v, i);
    }

    // Reduce across 128 threads via threadgroup staging (128 * 16 * 8B = 16 KB).
    threadgroup float sm_v[128 * DFL_MAX_TOPK];
    threadgroup uint sm_i[128 * DFL_MAX_TOPK];
    for (uint j = 0u; j < k; ++j) {
        sm_v[lid * DFL_MAX_TOPK + j] = lv[j];
        sm_i[lid * DFL_MAX_TOPK + j] = li[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = nthr >> 1; stride > 0u; stride >>= 1) {
        if (lid < stride) {
            uint other = (lid + stride) * DFL_MAX_TOPK;
            for (uint j = 0u; j < k; ++j) {
                float ov = sm_v[other + j];
                uint oi = sm_i[other + j];
                if (oi != 0xFFFFFFFFu) dfl_insert_topk(lv, li, k, ov, oi);
            }
            for (uint j = 0u; j < k; ++j) {
                sm_v[lid * DFL_MAX_TOPK + j] = lv[j];
                sm_i[lid * DFL_MAX_TOPK + j] = li[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lid < k) {
        ulong dst = (ulong(slot) * p.n_tg + tg) * k + lid;
        part_tok[dst] = sm_i[lid];
        part_val[dst] = sm_v[lid];
    }
}

// Exact GPU Top-K Stage 2: merge n_tg * top_k partials -> cand[slot][top_k], unary[slot][top_k].
// Grid: [n_slots, 1, 1], TPG: [128, 1, 1].
kernel void dfl_topk_s2(
    device const uint* part_tok [[buffer(0)]],
    device const float* part_val [[buffer(1)]],
    device uint* out_cand [[buffer(2)]],
    device float* out_unary [[buffer(3)]],
    constant DflTopkParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint nthr [[threads_per_threadgroup]]
) {
    uint slot = tgid;
    if (slot >= p.n_slots) return;
    uint k = p.top_k;
    uint total = p.n_tg * k;
    ulong base = ulong(slot) * total;

    float lv[DFL_MAX_TOPK];
    uint li[DFL_MAX_TOPK];
    for (uint j = 0u; j < k; ++j) {
        lv[j] = -INFINITY;
        li[j] = 0xFFFFFFFFu;
    }
    for (uint i = lid; i < total; i += nthr) {
        uint tok = part_tok[base + i];
        if (tok != 0xFFFFFFFFu) {
            dfl_insert_topk(lv, li, k, part_val[base + i], tok);
        }
    }

    threadgroup float sm_v[128 * DFL_MAX_TOPK];
    threadgroup uint sm_i[128 * DFL_MAX_TOPK];
    for (uint j = 0u; j < k; ++j) {
        sm_v[lid * DFL_MAX_TOPK + j] = lv[j];
        sm_i[lid * DFL_MAX_TOPK + j] = li[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = nthr >> 1; stride > 0u; stride >>= 1) {
        if (lid < stride) {
            uint other = (lid + stride) * DFL_MAX_TOPK;
            for (uint j = 0u; j < k; ++j) {
                float ov = sm_v[other + j];
                uint oi = sm_i[other + j];
                if (oi != 0xFFFFFFFFu) dfl_insert_topk(lv, li, k, ov, oi);
            }
            for (uint j = 0u; j < k; ++j) {
                sm_v[lid * DFL_MAX_TOPK + j] = lv[j];
                sm_i[lid * DFL_MAX_TOPK + j] = li[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lid < k) {
        ulong dst = ulong(slot) * k + lid;
        out_cand[dst] = sm_i[lid];
        out_unary[dst] = sm_v[lid];
    }
}

// Compute pairwise selector scores[slot][ci + top_k * j] from pre-dequantized prev/succ rows.
// prev_rows layout: slot 0 uses row 0 (anchor), slot s > 0 uses rows [1 + (s-1)*k .. 1 + s*k).
// succ_rows layout: slot s uses rows [s*k .. (s+1)*k).
// Grid: [top_k, top_k, n_slots], TPG: [32, 1, 1].
kernel void dfl_selector_scores(
    device const float* gate [[buffer(0)]],       // [n_slots][rank]
    device const float* unary [[buffer(1)]],      // [n_slots][top_k]
    device const float* prev_rows [[buffer(2)]],  // [1 + (n_slots - 1) * top_k][rank]
    device const float* succ_rows [[buffer(3)]],  // [n_slots * top_k][rank]
    device float* scores [[buffer(4)]],           // [n_slots][top_k * top_k]
    constant DflSelectorParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint ci = tgid.x;
    uint j = tgid.y;
    uint slot = tgid.z;
    if (ci >= p.top_k || j >= p.top_k || slot >= p.n_slots) return;

    uint prev_row_idx = (slot == 0u) ? 0u : (1u + (slot - 1u) * p.top_k + j);
    uint succ_row_idx = slot * p.top_k + ci;
    device const float* gr = gate + ulong(slot) * p.rank;
    device const float* pr = prev_rows + ulong(prev_row_idx) * p.rank;
    device const float* sr = succ_rows + ulong(succ_row_idx) * p.rank;

    float dot = 0.0f;
    for (uint r = lane; r < p.rank; r += 32u) {
        dot += sr[r] * (gr[r] * pr[r]);
    }
    float total = simd_sum(dot);
    if (lane == 0u) {
        float s = unary[ulong(slot) * p.top_k + ci] + total;
        if (p.softcap > 0.0f) {
            s = p.softcap * tanh(s / p.softcap);
        }
        scores[ulong(slot) * p.top_k * p.top_k + ci + p.top_k * j] = s;
    }
}
