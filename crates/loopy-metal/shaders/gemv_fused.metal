// Fused decode/verify GEMV, normalization, RoPE, KV-write, and MLP kernels.
// Expects common.metal and quant.metal prepended at compile time.

struct EmbedParams {
    uint hidden_size;
    uint n_tok;
    float scale;
    uint _pad;
};

struct EmbedIndirectParams {
    uint hidden_size;
    uint pos_sub;
    uint use_pos_index;
    float scale;
};

inline void embed_lookup_row(
    device const uchar* token_embd,
    uint tok,
    device float* out,
    uint hidden_size,
    float scale,
    uint tid)
{
    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, hidden_size);
    dequant_row_thread(
        FC_QUANT_TYPE,
        token_embd + (size_t)tok * (size_t)row_stride,
        out,
        hidden_size,
        scale,
        tid,
        128u);
}

kernel void embed_lookup_scale(
    device const uchar* token_embd [[buffer(0)]],
    device const uint* token_ids   [[buffer(1)]],
    device float* out              [[buffer(2)]],
    constant EmbedParams& p        [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]])
{
    uint t = tgid;
    if (t >= p.n_tok) return;
    embed_lookup_row(token_embd, token_ids[t], out + t * p.hidden_size, p.hidden_size, p.scale, tid);
}

// Reads next token from GPU buffer (token_ids[0] when use_pos_index==0, else token_ids[step_pos_buf[0] - pos_sub]).
kernel void embed_lookup_indirect(
    device const uchar* token_embd  [[buffer(0)]],
    device const uint* token_ids    [[buffer(1)]],
    device const uint* step_pos_buf [[buffer(2)]],
    device float* out               [[buffer(3)]],
    constant EmbedIndirectParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint idx = (p.use_pos_index != 0u) ? (step_pos_buf[0] - p.pos_sub) : 0u;
    embed_lookup_row(token_embd, token_ids[idx], out, p.hidden_size, p.scale, tid);
}

struct RmsNormParams {
    uint hidden_size;
    uint n_tok;
    float eps;
    uint has_weight;
};

kernel void rmsnorm_simple(
    device const float* x      [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out          [[buffer(2)]],
    constant RmsNormParams& p  [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint t = tgid;
    if (t >= p.n_tok) return;
    device const float* xt = x + t * p.hidden_size;
    device float* ot = out + t * p.hidden_size;
    threadgroup float sg_sums[8];

    if (p.hidden_size <= 4096u && (p.hidden_size & 3u) == 0u) {
        uint i0 = tid * 4u;
        uint i1 = i0 + 1024u;
        uint i2 = i0 + 2048u;
        uint i3 = i0 + 3072u;
        float4 v0 = (i0 < p.hidden_size) ? *(device const float4*)(xt + i0) : float4(0.0f);
        float4 v1 = (i1 < p.hidden_size) ? *(device const float4*)(xt + i1) : float4(0.0f);
        float4 v2 = (i2 < p.hidden_size) ? *(device const float4*)(xt + i2) : float4(0.0f);
        float4 v3 = (i3 < p.hidden_size) ? *(device const float4*)(xt + i3) : float4(0.0f);
        float sq = metal::dot(v0, v0) + metal::dot(v1, v1) + metal::dot(v2, v2) + metal::dot(v3, v3);
        float inv_rms = rsqrt(tg_sum_256(sq, sgid, lane, sg_sums) / float(p.hidden_size) + p.eps);
        if (p.has_weight != 0u) {
            if (i0 < p.hidden_size) *(device float4*)(ot + i0) = v0 * inv_rms * *(device const float4*)(weight + i0);
            if (i1 < p.hidden_size) *(device float4*)(ot + i1) = v1 * inv_rms * *(device const float4*)(weight + i1);
            if (i2 < p.hidden_size) *(device float4*)(ot + i2) = v2 * inv_rms * *(device const float4*)(weight + i2);
            if (i3 < p.hidden_size) *(device float4*)(ot + i3) = v3 * inv_rms * *(device const float4*)(weight + i3);
        } else {
            if (i0 < p.hidden_size) *(device float4*)(ot + i0) = v0 * inv_rms;
            if (i1 < p.hidden_size) *(device float4*)(ot + i1) = v1 * inv_rms;
            if (i2 < p.hidden_size) *(device float4*)(ot + i2) = v2 * inv_rms;
            if (i3 < p.hidden_size) *(device float4*)(ot + i3) = v3 * inv_rms;
        }
        return;
    }

    float sq = 0.0f;
    uint vec_n = p.hidden_size & ~3u;
    for (uint i = tid * 4u; i < vec_n; i += 1024u) {
        float4 v = *(device const float4*)(xt + i);
        sq += metal::dot(v, v);
    }
    for (uint i = vec_n + tid; i < p.hidden_size; i += 256u) {
        float v = xt[i];
        sq += v * v;
    }
    float inv_rms = rsqrt(tg_sum_256(sq, sgid, lane, sg_sums) / float(p.hidden_size) + p.eps);

    if (p.has_weight != 0u) {
        for (uint i = tid * 4u; i < vec_n; i += 1024u) {
            float4 v = *(device const float4*)(xt + i);
            float4 w = *(device const float4*)(weight + i);
            *(device float4*)(ot + i) = v * inv_rms * w;
        }
        for (uint i = vec_n + tid; i < p.hidden_size; i += 256u) {
            ot[i] = xt[i] * inv_rms * weight[i];
        }
    } else {
        for (uint i = tid * 4u; i < vec_n; i += 1024u) {
            float4 v = *(device const float4*)(xt + i);
            *(device float4*)(ot + i) = v * inv_rms;
        }
        for (uint i = vec_n + tid; i < p.hidden_size; i += 256u) {
            ot[i] = xt[i] * inv_rms;
        }
    }
}

struct RmsNormAddResScaleParams {
    uint hidden_size;
    uint n_tok;
    float eps;
    float output_scale;
};

// Computes: out[t] = (rms_norm(a[t] + b[t], norm_w) + res[t]) * output_scale
// Used for combine_ffn_residual_scale (a = h_mlp, b = h_moe, res = attn_out).
kernel void combine_ffn_residual_scale(
    device const float* h_mlp       [[buffer(0)]],
    device const float* h_moe       [[buffer(1)]],
    device const float* post_norm_w [[buffer(2)]],
    device const float* attn_out    [[buffer(3)]],
    device float* out               [[buffer(4)]],
    constant RmsNormAddResScaleParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint t = tgid;
    if (t >= p.n_tok) return;
    uint off = t * p.hidden_size;
    device const float* ap = h_mlp + off;
    device const float* bp = h_moe + off;
    device const float* rp = attn_out + off;
    device float* op = out + off;
    threadgroup float sg_sums[8];

    if (p.hidden_size <= 4096u && (p.hidden_size & 3u) == 0u) {
        uint i0 = tid * 4u;
        uint i1 = i0 + 1024u;
        uint i2 = i0 + 2048u;
        uint i3 = i0 + 3072u;
        float4 v0 = (i0 < p.hidden_size) ? (*(device const float4*)(ap + i0) + *(device const float4*)(bp + i0)) : float4(0.0f);
        float4 v1 = (i1 < p.hidden_size) ? (*(device const float4*)(ap + i1) + *(device const float4*)(bp + i1)) : float4(0.0f);
        float4 v2 = (i2 < p.hidden_size) ? (*(device const float4*)(ap + i2) + *(device const float4*)(bp + i2)) : float4(0.0f);
        float4 v3 = (i3 < p.hidden_size) ? (*(device const float4*)(ap + i3) + *(device const float4*)(bp + i3)) : float4(0.0f);
        float sq = metal::dot(v0, v0) + metal::dot(v1, v1) + metal::dot(v2, v2) + metal::dot(v3, v3);
        float inv_rms = rsqrt(tg_sum_256(sq, sgid, lane, sg_sums) / float(p.hidden_size) + p.eps);
        if (i0 < p.hidden_size) *(device float4*)(op + i0) = (v0 * inv_rms * *(device const float4*)(post_norm_w + i0) + *(device const float4*)(rp + i0)) * p.output_scale;
        if (i1 < p.hidden_size) *(device float4*)(op + i1) = (v1 * inv_rms * *(device const float4*)(post_norm_w + i1) + *(device const float4*)(rp + i1)) * p.output_scale;
        if (i2 < p.hidden_size) *(device float4*)(op + i2) = (v2 * inv_rms * *(device const float4*)(post_norm_w + i2) + *(device const float4*)(rp + i2)) * p.output_scale;
        if (i3 < p.hidden_size) *(device float4*)(op + i3) = (v3 * inv_rms * *(device const float4*)(post_norm_w + i3) + *(device const float4*)(rp + i3)) * p.output_scale;
        return;
    }

    float sq = 0.0f;
    uint vec_n = p.hidden_size & ~3u;
    for (uint i = tid * 4u; i < vec_n; i += 1024u) {
        float4 v = *(device const float4*)(ap + i) + *(device const float4*)(bp + i);
        sq += metal::dot(v, v);
    }
    for (uint i = vec_n + tid; i < p.hidden_size; i += 256u) {
        float v = ap[i] + bp[i];
        sq += v * v;
    }
    float inv_rms = rsqrt(tg_sum_256(sq, sgid, lane, sg_sums) / float(p.hidden_size) + p.eps);

    for (uint i = tid * 4u; i < vec_n; i += 1024u) {
        float4 s = *(device const float4*)(ap + i) + *(device const float4*)(bp + i);
        float4 w = *(device const float4*)(post_norm_w + i);
        float4 r = *(device const float4*)(rp + i);
        *(device float4*)(op + i) = (s * inv_rms * w + r) * p.output_scale;
    }
    for (uint i = vec_n + tid; i < p.hidden_size; i += 256u) {
        float s = ap[i] + bp[i];
        op[i] = (s * inv_rms * post_norm_w[i] + rp[i]) * p.output_scale;
    }
}

// Computes: out[t] = rms_norm(x[t], norm_w) + res[t]
kernel void rmsnorm_add_residual(
    device const float* x       [[buffer(0)]],
    device const float* norm_w  [[buffer(1)]],
    device const float* res     [[buffer(2)]],
    device float* out           [[buffer(3)]],
    constant RmsNormParams& p   [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint t = tgid;
    if (t >= p.n_tok) return;
    uint off = t * p.hidden_size;
    device const float* xp = x + off;
    device const float* rp = res + off;
    device float* op = out + off;
    threadgroup float sg_sums[8];

    if (p.hidden_size <= 4096u && (p.hidden_size & 3u) == 0u) {
        uint i0 = tid * 4u;
        uint i1 = i0 + 1024u;
        uint i2 = i0 + 2048u;
        uint i3 = i0 + 3072u;
        float4 v0 = (i0 < p.hidden_size) ? *(device const float4*)(xp + i0) : float4(0.0f);
        float4 v1 = (i1 < p.hidden_size) ? *(device const float4*)(xp + i1) : float4(0.0f);
        float4 v2 = (i2 < p.hidden_size) ? *(device const float4*)(xp + i2) : float4(0.0f);
        float4 v3 = (i3 < p.hidden_size) ? *(device const float4*)(xp + i3) : float4(0.0f);
        float sq = metal::dot(v0, v0) + metal::dot(v1, v1) + metal::dot(v2, v2) + metal::dot(v3, v3);
        float inv_rms = rsqrt(tg_sum_256(sq, sgid, lane, sg_sums) / float(p.hidden_size) + p.eps);
        if (i0 < p.hidden_size) *(device float4*)(op + i0) = v0 * inv_rms * *(device const float4*)(norm_w + i0) + *(device const float4*)(rp + i0);
        if (i1 < p.hidden_size) *(device float4*)(op + i1) = v1 * inv_rms * *(device const float4*)(norm_w + i1) + *(device const float4*)(rp + i1);
        if (i2 < p.hidden_size) *(device float4*)(op + i2) = v2 * inv_rms * *(device const float4*)(norm_w + i2) + *(device const float4*)(rp + i2);
        if (i3 < p.hidden_size) *(device float4*)(op + i3) = v3 * inv_rms * *(device const float4*)(norm_w + i3) + *(device const float4*)(rp + i3);
        return;
    }

    float sq = 0.0f;
    uint vec_n = p.hidden_size & ~3u;
    for (uint i = tid * 4u; i < vec_n; i += 1024u) {
        float4 v = *(device const float4*)(xp + i);
        sq += metal::dot(v, v);
    }
    for (uint i = vec_n + tid; i < p.hidden_size; i += 256u) {
        float v = xp[i];
        sq += v * v;
    }
    float inv_rms = rsqrt(tg_sum_256(sq, sgid, lane, sg_sums) / float(p.hidden_size) + p.eps);

    for (uint i = tid * 4u; i < vec_n; i += 1024u) {
        float4 v = *(device const float4*)(xp + i);
        float4 w = *(device const float4*)(norm_w + i);
        float4 r = *(device const float4*)(rp + i);
        *(device float4*)(op + i) = v * inv_rms * w + r;
    }
    for (uint i = vec_n + tid; i < p.hidden_size; i += 256u) {
        op[i] = xp[i] * inv_rms * norm_w[i] + rp[i];
    }
}

// Single-dispatch post-attention prep:
//   attn_out[t]   = rms_norm(tmp_o[t], post_attn_norm, eps) + inpL[t]
//   x_mlp[t]      = rms_norm(attn_out[t], ffn_norm, eps)
//   x_moe[t]      = rms_norm(attn_out[t], pre_ffw_norm_2, eps)
//   router_tmp[t] = rms_norm_no_w(attn_out[t], eps) * rsqrt(hidden_size) * gate_inp_scale
// Register-cached float4 path (hidden_size <= 4096, 4-aligned) avoids all attn_out re-reads!
// Grid: (n_tok, 1, 1), Threads/TG: (256, 1, 1).
kernel void post_attn_prep_all(
    device const float* tmp_o          [[buffer(0)]],
    device const float* post_attn_norm [[buffer(1)]],
    device const float* inpL           [[buffer(2)]],
    device const float* ffn_norm       [[buffer(3)]],
    device const float* pre_ffw_norm_2 [[buffer(4)]],
    device const float* gate_inp_scale [[buffer(5)]],
    device float* attn_out             [[buffer(6)]],
    device float* x_mlp                [[buffer(7)]],
    device float* x_moe                [[buffer(8)]],
    device float* router_tmp           [[buffer(9)]],
    constant RmsNormParams& p          [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint t = tgid;
    if (t >= p.n_tok) return;
    uint off = t * p.hidden_size;
    device const float* op_in  = tmp_o + off;
    device const float* res_in = inpL + off;
    device float* ao_out       = attn_out + off;
    device float* mlp_out      = x_mlp + off;
    device float* moe_out      = x_moe + off;
    device float* rt_out       = router_tmp + off;
    threadgroup float sg_sums[8];
    float inv_sqrt_d = rsqrt(float(p.hidden_size));

    if (p.hidden_size <= 4096u && (p.hidden_size & 3u) == 0u) {
        uint i0 = tid * 4u;
        uint i1 = i0 + 1024u;
        uint i2 = i0 + 2048u;
        uint i3 = i0 + 3072u;
        float4 v0 = (i0 < p.hidden_size) ? *(device const float4*)(op_in + i0) : float4(0.0f);
        float4 v1 = (i1 < p.hidden_size) ? *(device const float4*)(op_in + i1) : float4(0.0f);
        float4 v2 = (i2 < p.hidden_size) ? *(device const float4*)(op_in + i2) : float4(0.0f);
        float4 v3 = (i3 < p.hidden_size) ? *(device const float4*)(op_in + i3) : float4(0.0f);
        float sq_o = metal::dot(v0, v0) + metal::dot(v1, v1) + metal::dot(v2, v2) + metal::dot(v3, v3);
        float inv_rms_o = rsqrt(tg_sum_256(sq_o, sgid, lane, sg_sums) / float(p.hidden_size) + p.eps);

        float4 ao0 = float4(0.0f), ao1 = float4(0.0f), ao2 = float4(0.0f), ao3 = float4(0.0f);
        if (i0 < p.hidden_size) { ao0 = v0 * inv_rms_o * *(device const float4*)(post_attn_norm + i0) + *(device const float4*)(res_in + i0); *(device float4*)(ao_out + i0) = ao0; }
        if (i1 < p.hidden_size) { ao1 = v1 * inv_rms_o * *(device const float4*)(post_attn_norm + i1) + *(device const float4*)(res_in + i1); *(device float4*)(ao_out + i1) = ao1; }
        if (i2 < p.hidden_size) { ao2 = v2 * inv_rms_o * *(device const float4*)(post_attn_norm + i2) + *(device const float4*)(res_in + i2); *(device float4*)(ao_out + i2) = ao2; }
        if (i3 < p.hidden_size) { ao3 = v3 * inv_rms_o * *(device const float4*)(post_attn_norm + i3) + *(device const float4*)(res_in + i3); *(device float4*)(ao_out + i3) = ao3; }

        float sq_a = metal::dot(ao0, ao0) + metal::dot(ao1, ao1) + metal::dot(ao2, ao2) + metal::dot(ao3, ao3);
        float inv_rms_a = rsqrt(tg_sum_256(sq_a, sgid, lane, sg_sums) / float(p.hidden_size) + p.eps);
        float scale_rt = inv_rms_a * inv_sqrt_d;

        if (i0 < p.hidden_size) {
            *(device float4*)(mlp_out + i0) = ao0 * inv_rms_a * *(device const float4*)(ffn_norm + i0);
            *(device float4*)(moe_out + i0) = ao0 * inv_rms_a * *(device const float4*)(pre_ffw_norm_2 + i0);
            if (p.has_weight != 0u) *(device float4*)(rt_out + i0) = ao0 * scale_rt * *(device const float4*)(gate_inp_scale + i0);
        }
        if (i1 < p.hidden_size) {
            *(device float4*)(mlp_out + i1) = ao1 * inv_rms_a * *(device const float4*)(ffn_norm + i1);
            *(device float4*)(moe_out + i1) = ao1 * inv_rms_a * *(device const float4*)(pre_ffw_norm_2 + i1);
            if (p.has_weight != 0u) *(device float4*)(rt_out + i1) = ao1 * scale_rt * *(device const float4*)(gate_inp_scale + i1);
        }
        if (i2 < p.hidden_size) {
            *(device float4*)(mlp_out + i2) = ao2 * inv_rms_a * *(device const float4*)(ffn_norm + i2);
            *(device float4*)(moe_out + i2) = ao2 * inv_rms_a * *(device const float4*)(pre_ffw_norm_2 + i2);
            if (p.has_weight != 0u) *(device float4*)(rt_out + i2) = ao2 * scale_rt * *(device const float4*)(gate_inp_scale + i2);
        }
        if (i3 < p.hidden_size) {
            *(device float4*)(mlp_out + i3) = ao3 * inv_rms_a * *(device const float4*)(ffn_norm + i3);
            *(device float4*)(moe_out + i3) = ao3 * inv_rms_a * *(device const float4*)(pre_ffw_norm_2 + i3);
            if (p.has_weight != 0u) *(device float4*)(rt_out + i3) = ao3 * scale_rt * *(device const float4*)(gate_inp_scale + i3);
        }
        return;
    }

    float sq_o = 0.0f;
    for (uint i = tid; i < p.hidden_size; i += 256u) {
        float v = op_in[i];
        sq_o += v * v;
    }
    float inv_rms_o = rsqrt(tg_sum_256(sq_o, sgid, lane, sg_sums) / float(p.hidden_size) + p.eps);

    float sq_a = 0.0f;
    for (uint i = tid; i < p.hidden_size; i += 256u) {
        float ao = op_in[i] * inv_rms_o * post_attn_norm[i] + res_in[i];
        ao_out[i] = ao;
        sq_a += ao * ao;
    }
    float inv_rms_a = rsqrt(tg_sum_256(sq_a, sgid, lane, sg_sums) / float(p.hidden_size) + p.eps);
    float scale_rt = inv_rms_a * inv_sqrt_d;

    for (uint i = tid; i < p.hidden_size; i += 256u) {
        float ao = ao_out[i];
        mlp_out[i] = ao * inv_rms_a * ffn_norm[i];
        moe_out[i] = ao * inv_rms_a * pre_ffw_norm_2[i];
        if (p.has_weight != 0u) rt_out[i] = ao * scale_rt * gate_inp_scale[i];
    }
}

struct QkvProjParams {
    uint hidden_size;
    uint q_dim;
    uint k_dim;
    uint v_dim;
    uint n_tok;
    float eps;
    uint _pad0;
    uint _pad1;
};

// High-speed fused Q+K+V projection from pre-normalized x_norm[n_tok, hidden_size].
// Uses FC_QUANT_TYPE and FC_K_EQ_V.
kernel void qkv_proj_fused(
    device const float* x_norm [[buffer(0)]],
    device const uchar* w_q    [[buffer(1)]],
    device const uchar* w_k    [[buffer(2)]],
    device const uchar* w_v    [[buffer(3)]],
    device float* q_out        [[buffer(4)]],
    device float* k_out        [[buffer(5)]],
    device float* v_out        [[buffer(6)]],
    constant QkvProjParams& p  [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint total_rows = p.q_dim + p.k_dim + (FC_K_EQ_V ? 0u : p.v_dim);
    uint r0 = tgid * 4u + sgid * 2u;
    if (r0 >= total_rows) return;

    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.hidden_size);
    // Map row r0 (and r0+1) to (Q | K | V) buffer and local row index.
    device const uchar* ptr0;
    device float* out0;
    uint lr0;
    uint out_stride0;
    if (r0 < p.q_dim) {
        lr0 = r0;
        ptr0 = w_q + lr0 * row_stride;
        out0 = q_out;
        out_stride0 = p.q_dim;
    } else if (r0 < p.q_dim + p.k_dim) {
        lr0 = r0 - p.q_dim;
        ptr0 = w_k + lr0 * row_stride;
        out0 = k_out;
        out_stride0 = p.k_dim;
    } else {
        lr0 = r0 - p.q_dim - p.k_dim;
        ptr0 = w_v + lr0 * row_stride;
        out0 = v_out;
        out_stride0 = p.v_dim;
    }

    bool has_r1 = (r0 + 1u < total_rows);
    device const uchar* ptr1 = ptr0;
    device float* out1 = out0;
    uint lr1 = lr0;
    uint out_stride1 = out_stride0;
    if (has_r1) {
        uint r1 = r0 + 1u;
        if (r1 < p.q_dim) {
            lr1 = r1;
            ptr1 = w_q + lr1 * row_stride;
            out1 = q_out;
            out_stride1 = p.q_dim;
        } else if (r1 < p.q_dim + p.k_dim) {
            lr1 = r1 - p.q_dim;
            ptr1 = w_k + lr1 * row_stride;
            out1 = k_out;
            out_stride1 = p.k_dim;
        } else {
            lr1 = r1 - p.q_dim - p.k_dim;
            ptr1 = w_v + lr1 * row_stride;
            out1 = v_out;
            out_stride1 = p.v_dim;
        }
    }

    for (uint t = 0u; t < p.n_tok; ++t) {
        float2 res = dot_2rows_dispatch_sg(
            FC_QUANT_TYPE,
            ptr0,
            ptr1,
            has_r1,
            x_norm + t * p.hidden_size,
            p.hidden_size,
            lane);
        if (lane == 0u) {
            out0[t * out_stride0 + lr0] = res.x;
            if (has_r1) out1[t * out_stride1 + lr1] = res.y;
        }
    }
}

// High-occupancy 1-simdgroup-per-TG (32 threads, 2 rows/TG) fused QKV projection for n_tok = 2..8.
// Reads weights and pre-normalized x_norm ONCE across all tokens in the verify window.
// Grid: (ceil(total_rows / 2), 1, 1), Threads/TG: (32, 1, 1).
kernel void qkv_proj_fused_ntok(
    device const float* x_norm [[buffer(0)]],
    device const uchar* w_q    [[buffer(1)]],
    device const uchar* w_k    [[buffer(2)]],
    device const uchar* w_v    [[buffer(3)]],
    device float* q_out        [[buffer(4)]],
    device float* k_out        [[buffer(5)]],
    device float* v_out        [[buffer(6)]],
    constant QkvProjParams& p  [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint total_rows = p.q_dim + p.k_dim + (FC_K_EQ_V ? 0u : p.v_dim);
    uint r0 = tgid * 2u;
    if (r0 >= total_rows) return;

    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.hidden_size);
    device const uchar* ptr0;
    device float* out0;
    uint lr0;
    uint out_stride0;
    if (r0 < p.q_dim) {
        lr0 = r0;
        ptr0 = w_q + lr0 * row_stride;
        out0 = q_out;
        out_stride0 = p.q_dim;
    } else if (r0 < p.q_dim + p.k_dim) {
        lr0 = r0 - p.q_dim;
        ptr0 = w_k + lr0 * row_stride;
        out0 = k_out;
        out_stride0 = p.k_dim;
    } else {
        lr0 = r0 - p.q_dim - p.k_dim;
        ptr0 = w_v + lr0 * row_stride;
        out0 = v_out;
        out_stride0 = p.v_dim;
    }

    bool has_r1 = (r0 + 1u < total_rows);
    device const uchar* ptr1 = ptr0;
    device float* out1 = out0;
    uint lr1 = lr0;
    uint out_stride1 = out_stride0;
    if (has_r1) {
        uint r1 = r0 + 1u;
        if (r1 < p.q_dim) {
            lr1 = r1;
            ptr1 = w_q + lr1 * row_stride;
            out1 = q_out;
            out_stride1 = p.q_dim;
        } else if (r1 < p.q_dim + p.k_dim) {
            lr1 = r1 - p.q_dim;
            ptr1 = w_k + lr1 * row_stride;
            out1 = k_out;
            out_stride1 = p.k_dim;
        } else {
            lr1 = r1 - p.q_dim - p.k_dim;
            ptr1 = w_v + lr1 * row_stride;
            out1 = v_out;
            out_stride1 = p.v_dim;
        }
    }

    float4 a0, b0, a1, b1;
    dot_2rows_ntok_dispatch_sg(
        FC_QUANT_TYPE,
        ptr0,
        ptr1,
        has_r1,
        x_norm,
        p.n_tok,
        p.hidden_size,
        lane,
        a0,
        b0,
        a1,
        b1);

    if (lane == 0u) {
        if (FC_N_TOK > 0u) { out0[0u * out_stride0 + lr0] = a0.x; if (has_r1) out1[0u * out_stride1 + lr1] = a1.x; }
        if (FC_N_TOK > 1u) { out0[1u * out_stride0 + lr0] = a0.y; if (has_r1) out1[1u * out_stride1 + lr1] = a1.y; }
        if (FC_N_TOK > 2u) { out0[2u * out_stride0 + lr0] = a0.z; if (has_r1) out1[2u * out_stride1 + lr1] = a1.z; }
        if (FC_N_TOK > 3u) { out0[3u * out_stride0 + lr0] = a0.w; if (has_r1) out1[3u * out_stride1 + lr1] = a1.w; }
        if (FC_N_TOK > 4u) { out0[4u * out_stride0 + lr0] = b0.x; if (has_r1) out1[4u * out_stride1 + lr1] = b1.x; }
        if (FC_N_TOK > 5u) { out0[5u * out_stride0 + lr0] = b0.y; if (has_r1) out1[5u * out_stride1 + lr1] = b1.y; }
        if (FC_N_TOK > 6u) { out0[6u * out_stride0 + lr0] = b0.z; if (has_r1) out1[6u * out_stride1 + lr1] = b1.z; }
        if (FC_N_TOK > 7u) { out0[7u * out_stride0 + lr0] = b0.w; if (has_r1) out1[7u * out_stride1 + lr1] = b1.w; }
    }
}

// High-occupancy TG half-sX fused QKV projection for n_tok = 3..8: 256 threads (8 sgs, 2 rows/sg = 16 rows/TG).
// Grid: (ceil(total_rows / 16), 1, 1), Threads/TG: (256, 1, 1).
inline device const uchar* qkv_map_weight(
    uint r,
    uint row_stride,
    uint q_dim,
    uint k_dim,
    device const uchar* w_q,
    device const uchar* w_k,
    device const uchar* w_v)
{
    if (r < q_dim) return w_q + r * row_stride;
    if (r < q_dim + k_dim) return w_k + (r - q_dim) * row_stride;
    return w_v + (r - q_dim - k_dim) * row_stride;
}

inline void qkv_map_output(
    uint r,
    uint q_dim,
    uint k_dim,
    uint v_dim,
    device float* q_out,
    device float* k_out,
    device float* v_out,
    thread device float*& outp,
    thread uint& lr,
    thread uint& out_stride)
{
    if (r < q_dim) {
        lr = r; outp = q_out; out_stride = q_dim;
    } else if (r < q_dim + k_dim) {
        lr = r - q_dim; outp = k_out; out_stride = k_dim;
    } else {
        lr = r - q_dim - k_dim; outp = v_out; out_stride = v_dim;
    }
}

template <typename SXType>
inline void qkv_proj_fused_ntok_impl(
    device const float* x_norm,
    device const uchar* w_q,
    device const uchar* w_k,
    device const uchar* w_v,
    device float* q_out,
    device float* k_out,
    device float* v_out,
    constant QkvProjParams& p,
    threadgroup SXType* sX,
    uint tgid,
    uint tid,
    uint sgid,
    uint lane)
{
    uint total_rows = p.q_dim + p.k_dim + (FC_K_EQ_V ? 0u : p.v_dim);
    uint r0 = tgid * 16u + sgid * 2u;
    bool has_r0 = (r0 < total_rows);
    bool has_r1 = (r0 + 1u < total_rows);

    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.hidden_size);
    device const uchar* ptr0 = has_r0 ? qkv_map_weight(r0, row_stride, p.q_dim, p.k_dim, w_q, w_k, w_v) : w_q;
    device const uchar* ptr1 = has_r1 ? qkv_map_weight(r0 + 1u, row_stride, p.q_dim, p.k_dim, w_q, w_k, w_v) : ptr0;

    uint chunk_cap;
    if (sizeof(SXType) == 2u) {
        chunk_cap = (FC_N_TOK <= 4u) ? 2048u : 1024u;
    } else {
        chunk_cap = (FC_N_TOK <= 2u) ? 2048u : ((FC_N_TOK <= 4u) ? 1024u : 512u);
    }
    float4 a0 = float4(0.0f), b0 = float4(0.0f);
    float4 a1 = float4(0.0f), b1 = float4(0.0f);

    for (uint k_base = 0u; k_base < p.hidden_size; k_base += chunk_cap) {
        uint chunk_elems = min(chunk_cap, p.hidden_size - k_base);
        load_sx_chunk(x_norm, p.hidden_size, k_base, chunk_elems, chunk_cap, sX, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_r0) {
            uint k_byte_off = quant_row_bytes(FC_QUANT_TYPE, k_base);
            if (FC_N_TOK <= 4u) {
                dot_2rows_chunk_sx<false>(FC_QUANT_TYPE, ptr0 + k_byte_off, ptr1 + k_byte_off, has_r1, chunk_elems, chunk_cap, sX, lane, a0, b0, a1, b1);
            } else {
                dot_2rows_chunk_sx<true>(FC_QUANT_TYPE, ptr0 + k_byte_off, ptr1 + k_byte_off, has_r1, chunk_elems, chunk_cap, sX, lane, a0, b0, a1, b1);
            }
        }
        if (k_base + chunk_cap < p.hidden_size) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (has_r0) {
        a0 = simd_sum(a0);
        if (has_r1) a1 = simd_sum(a1);
        if (FC_N_TOK > 4u) {
            b0 = simd_sum(b0);
            if (has_r1) b1 = simd_sum(b1);
        }
        if (lane == 0u) {
            device float* out0 = q_out;
            device float* out1 = q_out;
            uint lr0 = 0u, out_stride0 = p.q_dim, lr1 = 0u, out_stride1 = p.q_dim;
            qkv_map_output(r0, p.q_dim, p.k_dim, p.v_dim, q_out, k_out, v_out, out0, lr0, out_stride0);
            if (has_r1) {
                qkv_map_output(r0 + 1u, p.q_dim, p.k_dim, p.v_dim, q_out, k_out, v_out, out1, lr1, out_stride1);
            }
            if (FC_N_TOK > 0u) { out0[0u * out_stride0 + lr0] = a0.x; if (has_r1) out1[0u * out_stride1 + lr1] = a1.x; }
            if (FC_N_TOK > 1u) { out0[1u * out_stride0 + lr0] = a0.y; if (has_r1) out1[1u * out_stride1 + lr1] = a1.y; }
            if (FC_N_TOK > 2u) { out0[2u * out_stride0 + lr0] = a0.z; if (has_r1) out1[2u * out_stride1 + lr1] = a1.z; }
            if (FC_N_TOK > 3u) { out0[3u * out_stride0 + lr0] = a0.w; if (has_r1) out1[3u * out_stride1 + lr1] = a1.w; }
            if (FC_N_TOK > 4u) { out0[4u * out_stride0 + lr0] = b0.x; if (has_r1) out1[4u * out_stride1 + lr1] = b1.x; }
            if (FC_N_TOK > 5u) { out0[5u * out_stride0 + lr0] = b0.y; if (has_r1) out1[5u * out_stride1 + lr1] = b1.y; }
            if (FC_N_TOK > 6u) { out0[6u * out_stride0 + lr0] = b0.z; if (has_r1) out1[6u * out_stride1 + lr1] = b1.z; }
            if (FC_N_TOK > 7u) { out0[7u * out_stride0 + lr0] = b0.w; if (has_r1) out1[7u * out_stride1 + lr1] = b1.w; }
        }
    }
}

kernel void qkv_proj_fused_ntok_hsx(
    device const float* x_norm [[buffer(0)]],
    device const uchar* w_q    [[buffer(1)]],
    device const uchar* w_k    [[buffer(2)]],
    device const uchar* w_v    [[buffer(3)]],
    device float* q_out        [[buffer(4)]],
    device float* k_out        [[buffer(5)]],
    device float* v_out        [[buffer(6)]],
    constant QkvProjParams& p  [[buffer(7)]],
    threadgroup half* sX       [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    qkv_proj_fused_ntok_impl(x_norm, w_q, w_k, w_v, q_out, k_out, v_out, p, sX, tgid, tid, sgid, lane);
}

// Exact FP32 TG-sX QKV projection for n_tok = 2..8: 256 threads (8 sgs, 16 rows/TG).
kernel void qkv_proj_fused_ntok_fsx(
    device const float* x_norm [[buffer(0)]],
    device const uchar* w_q    [[buffer(1)]],
    device const uchar* w_k    [[buffer(2)]],
    device const uchar* w_v    [[buffer(3)]],
    device float* q_out        [[buffer(4)]],
    device float* k_out        [[buffer(5)]],
    device float* v_out        [[buffer(6)]],
    constant QkvProjParams& p  [[buffer(7)]],
    threadgroup float* sX      [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    qkv_proj_fused_ntok_impl(x_norm, w_q, w_k, w_v, q_out, k_out, v_out, p, sX, tgid, tid, sgid, lane);
}

// Single-dispatch rmsnorm_qkv: reads inpL into TG memory (for hidden <= 4096, n_tok == 1)
// or computes inv_rms per token in TG and normalizes on the fly, projecting Q, K, (V) in ONE dispatch.
kernel void rmsnorm_qkv(
    device const float* inpL   [[buffer(0)]],
    device const float* norm_w [[buffer(1)]],
    device const uchar* w_q    [[buffer(2)]],
    device const uchar* w_k    [[buffer(3)]],
    device const uchar* w_v    [[buffer(4)]],
    device float* q_out        [[buffer(5)]],
    device float* k_out        [[buffer(6)]],
    device float* v_out        [[buffer(7)]],
    constant QkvProjParams& p  [[buffer(8)]],
    threadgroup float* xs      [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint total_rows = p.q_dim + p.k_dim + (FC_K_EQ_V ? 0u : p.v_dim);
    uint r0 = tgid * 4u + sgid * 2u;
    if (tgid * 4u >= total_rows) return;
    bool has_r0 = (r0 < total_rows);
    bool has_r1 = (r0 + 1u < total_rows);

    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.hidden_size);
    device const uchar* ptr0 = w_q;
    device float* out0 = q_out;
    uint lr0 = 0u, out_stride0 = p.q_dim;
    if (has_r0) {
        if (r0 < p.q_dim) {
            lr0 = r0; ptr0 = w_q + lr0 * row_stride; out0 = q_out; out_stride0 = p.q_dim;
        } else if (r0 < p.q_dim + p.k_dim) {
            lr0 = r0 - p.q_dim; ptr0 = w_k + lr0 * row_stride; out0 = k_out; out_stride0 = p.k_dim;
        } else {
            lr0 = r0 - p.q_dim - p.k_dim; ptr0 = w_v + lr0 * row_stride; out0 = v_out; out_stride0 = p.v_dim;
        }
    }

    device const uchar* ptr1 = ptr0;
    device float* out1 = out0;
    uint lr1 = lr0, out_stride1 = out_stride0;
    if (has_r1) {
        uint r1 = r0 + 1u;
        if (r1 < p.q_dim) {
            lr1 = r1; ptr1 = w_q + lr1 * row_stride; out1 = q_out; out_stride1 = p.q_dim;
        } else if (r1 < p.q_dim + p.k_dim) {
            lr1 = r1 - p.q_dim; ptr1 = w_k + lr1 * row_stride; out1 = k_out; out_stride1 = p.k_dim;
        } else {
            lr1 = r1 - p.q_dim - p.k_dim; ptr1 = w_v + lr1 * row_stride; out1 = v_out; out_stride1 = p.v_dim;
        }
    }

    threadgroup float sg_sums[2];

    for (uint t = 0u; t < p.n_tok; ++t) {
        device const float* xp = inpL + t * p.hidden_size;
        float sq = 0.0f;
        for (uint i = tid; i < p.hidden_size; i += 64u) {
            float v = xp[i];
            xs[i] = v;
            sq += v * v;
        }
        sq = simd_sum(sq);
        if (lane == 0u) sg_sums[sgid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = rsqrt((sg_sums[0] + sg_sums[1]) / float(p.hidden_size) + p.eps);
        for (uint i = tid; i < p.hidden_size; i += 64u) {
            xs[i] = xs[i] * inv_rms * norm_w[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_r0) {
            float2 res = dot_2rows_dispatch_sg(
                FC_QUANT_TYPE,
                ptr0,
                ptr1,
                has_r1,
                (threadgroup const float*)xs,
                p.hidden_size,
                lane);
            if (lane == 0u) {
                out0[t * out_stride0 + lr0] = res.x;
                if (has_r1) out1[t * out_stride1 + lr1] = res.y;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct QkNormRopeParams {
    uint n_tok;
    uint n_q_heads;
    uint n_kv_heads;
    uint head_dim;
    uint start_pos;
    uint kv_capacity;
    uint rope_n_dims;
    uint has_rope_freqs;
    float rope_theta;
    float eps;
    uint _pad0;
    uint _pad1;
};

struct BatchedQkNormRopeParams {
    uint batch_size;
    uint n_q_heads;
    uint n_kv_heads;
    uint head_dim;
    uint kv_capacity;
    uint rope_n_dims;
    uint has_rope_freqs;
    float rope_theta;
    float eps;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

inline void qk_v_norm_rope_kv_write_core(
    device float* q,
    device const float* k_in,
    device const float* v_in,
    device const float* q_norm_w,
    device const float* k_norm_w,
    device const float* rope_freqs,
    device half* k_cache,
    device half* v_cache,
    uint n_q_heads,
    uint n_kv_heads,
    uint head_dim,
    uint rope_n_dims,
    uint has_rope_freqs,
    float rope_theta,
    float eps,
    uint h,
    uint t,
    uint pos,
    uint slot,
    uint tid,
    uint sgid,
    uint lane,
    threadgroup float* sg_sums)
{
    uint half_dim = head_dim >> 1;
    bool active = (tid < half_dim);

    float x0 = 0.0f;
    float x1 = 0.0f;
    uint q_head = 0u;
    uint kv_head = 0u;
    uint kind = 0u; // 0 = Q, 1 = K, 2 = V

    if (h < n_q_heads) {
        kind = 0u;
        q_head = h;
        if (active) {
            uint base = (t * n_q_heads + q_head) * head_dim;
            x0 = q[base + tid];
            x1 = q[base + tid + half_dim];
        }
    } else if (h < n_q_heads + n_kv_heads) {
        kind = 1u;
        kv_head = h - n_q_heads;
        if (active) {
            uint base = (t * n_kv_heads + kv_head) * head_dim;
            x0 = k_in[base + tid];
            x1 = k_in[base + tid + half_dim];
        }
    } else {
        kind = 2u;
        kv_head = h - n_q_heads - n_kv_heads;
        if (active) {
            uint base = (t * n_kv_heads + kv_head) * head_dim;
            device const float* v_src = FC_K_EQ_V ? k_in : v_in;
            x0 = v_src[base + tid];
            x1 = v_src[base + tid + half_dim];
        }
    }

    float sq = active ? (x0 * x0 + x1 * x1) : 0.0f;
    sq = simd_sum(sq);
    if (lane == 0u) sg_sums[sgid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        float v = (lane < 8u) ? sg_sums[lane] : 0.0f;
        float sum = simd_sum(v);
        if (lane == 0u) sg_sums[0] = rsqrt(sum / float(head_dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = sg_sums[0];
    uint kv_cache_base = (slot * n_kv_heads + kv_head) * head_dim;

    if (active && kind == 2u) {
        // V: parameterless RMSNorm, NO RoPE.
        v_cache[kv_cache_base + tid]            = half(x0 * inv_rms);
        v_cache[kv_cache_base + tid + half_dim] = half(x1 * inv_rms);
    }

    float nx0 = 0.0f;
    float nx1 = 0.0f;
    if (active && kind != 2u) {
        float w0 = (kind == 0u) ? q_norm_w[tid] : k_norm_w[tid];
        float w1 = (kind == 0u) ? q_norm_w[tid + half_dim] : k_norm_w[tid + half_dim];
        nx0 = x0 * inv_rms * w0;
        nx1 = x1 * inv_rms * w1;
    }

    uint eff_rope_dims = (rope_n_dims > 0u && rope_n_dims < head_dim) ? rope_n_dims : head_dim;
    if (eff_rope_dims == head_dim) {
        if (!active || kind == 2u) return;
        float angle = 0.0f;
        if (!FC_IS_SWA && has_rope_freqs != 0u) {
            float rf = rope_freqs[tid];
            if (isfinite(rf) && rf > 0.0f && rf < 1.0e10f) {
                float freq = metal::precise::pow(rope_theta, -2.0f * float(tid) / float(eff_rope_dims));
                angle = (float(pos) * freq) / rf;
            }
        } else {
            float freq = metal::precise::pow(rope_theta, -2.0f * float(tid) / float(eff_rope_dims));
            angle = float(pos) * freq;
        }

        float c = metal::precise::cos(angle);
        float s = metal::precise::sin(angle);
        float rx0 = nx0 * c - nx1 * s;
        float rx1 = nx0 * s + nx1 * c;

        if (kind == 0u) {
            uint q_base = (t * n_q_heads + q_head) * head_dim;
            q[q_base + tid]            = rx0;
            q[q_base + tid + half_dim] = rx1;
        } else {
            k_cache[kv_cache_base + tid]            = half(rx0);
            k_cache[kv_cache_base + tid + half_dim] = half(rx1);
        }
    } else {
        uint rope_half = eff_rope_dims >> 1;
        // All 256 threads execute both barriers uniformly before inactive threads exit.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active && kind != 2u) {
            sg_sums[tid]            = nx0;
            sg_sums[tid + half_dim] = nx1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!active || kind == 2u) return;

        if (tid < rope_half) {
            float a0 = sg_sums[tid];
            float a1 = sg_sums[tid + rope_half];
            float angle = 0.0f;
            if (!FC_IS_SWA && has_rope_freqs != 0u) {
                float rf = rope_freqs[tid];
                if (isfinite(rf) && rf > 0.0f && rf < 1.0e10f) {
                    float freq = metal::precise::pow(rope_theta, -2.0f * float(tid) / float(eff_rope_dims));
                    angle = (float(pos) * freq) / rf;
                }
            } else {
                float freq = metal::precise::pow(rope_theta, -2.0f * float(tid) / float(eff_rope_dims));
                angle = float(pos) * freq;
            }
            float c = metal::precise::cos(angle);
            float s = metal::precise::sin(angle);
            float rx0 = a0 * c - a1 * s;
            float rx1 = a0 * s + a1 * c;
            if (kind == 0u) {
                uint q_base = (t * n_q_heads + q_head) * head_dim;
                q[q_base + tid]             = rx0;
                q[q_base + tid + rope_half] = rx1;
            } else {
                k_cache[kv_cache_base + tid]             = half(rx0);
                k_cache[kv_cache_base + tid + rope_half] = half(rx1);
            }
        }
        uint j0 = tid;
        uint j1 = tid + half_dim;
        if (kind == 0u) {
            uint q_base = (t * n_q_heads + q_head) * head_dim;
            if (j0 >= eff_rope_dims) q[q_base + j0] = sg_sums[j0];
            if (j1 >= eff_rope_dims) q[q_base + j1] = sg_sums[j1];
        } else {
            if (j0 >= eff_rope_dims) k_cache[kv_cache_base + j0] = half(sg_sums[j0]);
            if (j1 >= eff_rope_dims) k_cache[kv_cache_base + j1] = half(sg_sums[j1]);
        }
    }
}

// Fused Q-RMSNorm + K-RMSNorm + parameterless V-RMSNorm + NEOX RoPE + FP16 KV write!
// Grid: (n_q_heads + 2 * n_kv_heads, n_tok, 1), Threads/TG: (256, 1, 1)
kernel void qk_v_norm_rope_kv_write(
    device float* q               [[buffer(0)]],
    device const float* k_in      [[buffer(1)]],
    device const float* v_in      [[buffer(2)]],
    device const float* q_norm_w  [[buffer(3)]],
    device const float* k_norm_w  [[buffer(4)]],
    device const float* rope_freqs [[buffer(5)]],
    device half* k_cache          [[buffer(6)]],
    device half* v_cache          [[buffer(7)]],
    constant QkNormRopeParams& p  [[buffer(8)]],
    device const uint* step_pos_buf [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint t = tgid.y;
    if (t >= p.n_tok) return;
    uint total_heads = p.n_q_heads + 2u * p.n_kv_heads;
    if (h >= total_heads) return;

    uint pos = (FC_INDIRECT_POS ? step_pos_buf[0] : p.start_pos) + t;
    uint slot = FC_IS_SWA ? (pos % p.kv_capacity) : pos;
    threadgroup float sg_sums[512];
    qk_v_norm_rope_kv_write_core(
        q, k_in, v_in, q_norm_w, k_norm_w, rope_freqs, k_cache, v_cache,
        p.n_q_heads, p.n_kv_heads, p.head_dim, p.rope_n_dims, p.has_rope_freqs,
        p.rope_theta, p.eps, h, t, pos, slot, tid, sgid, lane, sg_sums);
}

// Batched multi-sequence Q/K/V RMSNorm + NEOX RoPE + FP16 KV write with independent seq_pos[b] & kv_slot_base[b].
// Grid: (n_q_heads + 2 * n_kv_heads, batch_size, 1), Threads/TG: (256, 1, 1).
kernel void qk_v_norm_rope_kv_write_batched(
    device float* q                    [[buffer(0)]],
    device const float* k_in           [[buffer(1)]],
    device const float* v_in           [[buffer(2)]],
    device const float* q_norm_w       [[buffer(3)]],
    device const float* k_norm_w       [[buffer(4)]],
    device const float* rope_freqs     [[buffer(5)]],
    device half* k_cache               [[buffer(6)]],
    device half* v_cache               [[buffer(7)]],
    device const uint* kv_slot_base    [[buffer(8)]],
    device const uint* seq_pos         [[buffer(9)]],
    constant BatchedQkNormRopeParams& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint b = tgid.y;
    if (b >= p.batch_size) return;
    uint total_heads = p.n_q_heads + 2u * p.n_kv_heads;
    if (h >= total_heads) return;

    uint pos = seq_pos[b];
    uint slot = kv_slot_base[b] + (FC_IS_SWA ? (pos % p.kv_capacity) : pos);
    threadgroup float sg_sums[512];
    qk_v_norm_rope_kv_write_core(
        q, k_in, v_in, q_norm_w, k_norm_w, rope_freqs, k_cache, v_cache,
        p.n_q_heads, p.n_kv_heads, p.head_dim, p.rope_n_dims, p.has_rope_freqs,
        p.rope_theta, p.eps, h, b, pos, slot, tid, sgid, lane, sg_sums);
}

struct MlpGateUpParams {
    uint hidden_size;
    uint ff_size;
    uint n_tok;
    uint _pad;
};

// Fused gate + up projection + gelu_pytorch_tanh(gate) * up from pre-normalized x_norm.
kernel void dense_mlp_gate_up_from_norm(
    device const float* x_norm [[buffer(0)]],
    device const uchar* w_gate [[buffer(1)]],
    device const uchar* w_up   [[buffer(2)]],
    device float* inter_out    [[buffer(3)]],
    constant MlpGateUpParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint r = tgid * 2u + sgid; // 1 row per simdgroup (handles gate + up row simultaneously!)
    if (r >= p.ff_size) return;
    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.hidden_size);
    device const uchar* pg = w_gate + r * row_stride;
    device const uchar* pu = w_up + r * row_stride;

    for (uint t = 0u; t < p.n_tok; ++t) {
        float2 gu = dot_2rows_dispatch_sg(
            FC_QUANT_TYPE,
            pg,
            pu,
            true,
            x_norm + t * p.hidden_size,
            p.hidden_size,
            lane);
        if (lane == 0u) {
            inter_out[t * p.ff_size + r] = gelu_pytorch_tanh(gu.x) * gu.y;
        }
    }
}

// High-occupancy 1-simdgroup-per-TG (32 threads, 1 gate+up row pair/TG) fused MLP for n_tok = 2..8.
// Grid: (ff_size, 1, 1), Threads/TG: (32, 1, 1).
kernel void dense_mlp_gate_up_ntok(
    device const float* x_norm [[buffer(0)]],
    device const uchar* w_gate [[buffer(1)]],
    device const uchar* w_up   [[buffer(2)]],
    device float* inter_out    [[buffer(3)]],
    constant MlpGateUpParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint r = tgid;
    if (r >= p.ff_size) return;
    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.hidden_size);
    device const uchar* pg = w_gate + r * row_stride;
    device const uchar* pu = w_up + r * row_stride;

    float4 ga, gb, ua, ub;
    dot_2rows_ntok_dispatch_sg(
        FC_QUANT_TYPE,
        pg,
        pu,
        true,
        x_norm,
        p.n_tok,
        p.hidden_size,
        lane,
        ga,
        gb,
        ua,
        ub);

    if (lane == 0u) {
        if (FC_N_TOK > 0u) inter_out[0u * p.ff_size + r] = gelu_pytorch_tanh(ga.x) * ua.x;
        if (FC_N_TOK > 1u) inter_out[1u * p.ff_size + r] = gelu_pytorch_tanh(ga.y) * ua.y;
        if (FC_N_TOK > 2u) inter_out[2u * p.ff_size + r] = gelu_pytorch_tanh(ga.z) * ua.z;
        if (FC_N_TOK > 3u) inter_out[3u * p.ff_size + r] = gelu_pytorch_tanh(ga.w) * ua.w;
        if (FC_N_TOK > 4u) inter_out[4u * p.ff_size + r] = gelu_pytorch_tanh(gb.x) * ub.x;
        if (FC_N_TOK > 5u) inter_out[5u * p.ff_size + r] = gelu_pytorch_tanh(gb.y) * ub.y;
        if (FC_N_TOK > 6u) inter_out[6u * p.ff_size + r] = gelu_pytorch_tanh(gb.z) * ub.z;
        if (FC_N_TOK > 7u) inter_out[7u * p.ff_size + r] = gelu_pytorch_tanh(gb.w) * ub.w;
    }
}

// High-occupancy TG half-sX fused gate+up+gelu*up MLP for n_tok = 3..8: 256 threads (8 sgs, 8 pairs/TG).
// Grid: (ceil(ff_size / 8), 1, 1), Threads/TG: (256, 1, 1).
kernel void dense_mlp_gate_up_ntok_hsx(
    device const float* x_norm [[buffer(0)]],
    device const uchar* w_gate [[buffer(1)]],
    device const uchar* w_up   [[buffer(2)]],
    device float* inter_out    [[buffer(3)]],
    constant MlpGateUpParams& p [[buffer(4)]],
    threadgroup half* sX       [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint r = tgid * 8u + sgid;
    bool valid_r = (r < p.ff_size);
    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.hidden_size);
    device const uchar* pg = valid_r ? (w_gate + r * row_stride) : w_gate;
    device const uchar* pu = valid_r ? (w_up + r * row_stride) : w_up;

    uint chunk_cap = (FC_N_TOK <= 4u) ? 2048u : 1024u;
    float4 ga = float4(0.0f), gb = float4(0.0f);
    float4 ua = float4(0.0f), ub = float4(0.0f);

    for (uint k_base = 0u; k_base < p.hidden_size; k_base += chunk_cap) {
        uint chunk_elems = min(chunk_cap, p.hidden_size - k_base);
        load_sx_chunk(x_norm, p.hidden_size, k_base, chunk_elems, chunk_cap, sX, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_r) {
            uint k_byte_off = quant_row_bytes(FC_QUANT_TYPE, k_base);
            if (FC_N_TOK <= 4u) {
                dot_1row_chunk_sx<false>(FC_QUANT_TYPE, pg + k_byte_off, chunk_elems, chunk_cap, sX, lane, ga, gb);
                dot_1row_chunk_sx<false>(FC_QUANT_TYPE, pu + k_byte_off, chunk_elems, chunk_cap, sX, lane, ua, ub);
            } else {
                dot_1row_chunk_sx<true>(FC_QUANT_TYPE, pg + k_byte_off, chunk_elems, chunk_cap, sX, lane, ga, gb);
                dot_1row_chunk_sx<true>(FC_QUANT_TYPE, pu + k_byte_off, chunk_elems, chunk_cap, sX, lane, ua, ub);
            }
        }
        if (k_base + chunk_cap < p.hidden_size) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (valid_r) {
        ga = simd_sum(ga);
        ua = simd_sum(ua);
        if (FC_N_TOK > 4u) {
            gb = simd_sum(gb);
            ub = simd_sum(ub);
        }
        if (lane == 0u) {
            if (FC_N_TOK > 0u) inter_out[0u * p.ff_size + r] = gelu_pytorch_tanh(ga.x) * ua.x;
            if (FC_N_TOK > 1u) inter_out[1u * p.ff_size + r] = gelu_pytorch_tanh(ga.y) * ua.y;
            if (FC_N_TOK > 2u) inter_out[2u * p.ff_size + r] = gelu_pytorch_tanh(ga.z) * ua.z;
            if (FC_N_TOK > 3u) inter_out[3u * p.ff_size + r] = gelu_pytorch_tanh(ga.w) * ua.w;
            if (FC_N_TOK > 4u) inter_out[4u * p.ff_size + r] = gelu_pytorch_tanh(gb.x) * ub.x;
            if (FC_N_TOK > 5u) inter_out[5u * p.ff_size + r] = gelu_pytorch_tanh(gb.y) * ub.y;
            if (FC_N_TOK > 6u) inter_out[6u * p.ff_size + r] = gelu_pytorch_tanh(gb.z) * ub.z;
            if (FC_N_TOK > 7u) inter_out[7u * p.ff_size + r] = gelu_pytorch_tanh(gb.w) * ub.w;
        }
    }
}

// High-occupancy exact FP32 TG-sX fused gate+up+gelu*up MLP for n_tok = 2..8: 256 threads (8 sgs, 8 pairs/TG).
// Grid: (ceil(ff_size / 8), 1, 1), Threads/TG: (256, 1, 1).
kernel void dense_mlp_gate_up_ntok_fsx(
    device const float* x_norm [[buffer(0)]],
    device const uchar* w_gate [[buffer(1)]],
    device const uchar* w_up   [[buffer(2)]],
    device float* inter_out    [[buffer(3)]],
    constant MlpGateUpParams& p [[buffer(4)]],
    threadgroup float* sX      [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint r = tgid * 8u + sgid;
    bool valid_r = (r < p.ff_size);
    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.hidden_size);
    device const uchar* pg = valid_r ? (w_gate + r * row_stride) : w_gate;
    device const uchar* pu = valid_r ? (w_up + r * row_stride) : w_up;

    uint chunk_cap = (FC_N_TOK <= 2u) ? 2048u : ((FC_N_TOK <= 4u) ? 1024u : 512u);
    float4 ga = float4(0.0f), gb = float4(0.0f);
    float4 ua = float4(0.0f), ub = float4(0.0f);

    for (uint k_base = 0u; k_base < p.hidden_size; k_base += chunk_cap) {
        uint chunk_elems = min(chunk_cap, p.hidden_size - k_base);
        load_sx_chunk(x_norm, p.hidden_size, k_base, chunk_elems, chunk_cap, sX, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_r) {
            uint k_byte_off = quant_row_bytes(FC_QUANT_TYPE, k_base);
            if (FC_N_TOK <= 4u) {
                dot_2rows_chunk_sx<false>(FC_QUANT_TYPE, pg + k_byte_off, pu + k_byte_off, true, chunk_elems, chunk_cap, sX, lane, ga, gb, ua, ub);
            } else {
                dot_2rows_chunk_sx<true>(FC_QUANT_TYPE, pg + k_byte_off, pu + k_byte_off, true, chunk_elems, chunk_cap, sX, lane, ga, gb, ua, ub);
            }
        }
        if (k_base + chunk_cap < p.hidden_size) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (valid_r) {
        ga = simd_sum(ga);
        ua = simd_sum(ua);
        if (FC_N_TOK > 4u) {
            gb = simd_sum(gb);
            ub = simd_sum(ub);
        }
        if (lane == 0u) {
            if (FC_N_TOK > 0u) inter_out[0u * p.ff_size + r] = gelu_pytorch_tanh(ga.x) * ua.x;
            if (FC_N_TOK > 1u) inter_out[1u * p.ff_size + r] = gelu_pytorch_tanh(ga.y) * ua.y;
            if (FC_N_TOK > 2u) inter_out[2u * p.ff_size + r] = gelu_pytorch_tanh(ga.z) * ua.z;
            if (FC_N_TOK > 3u) inter_out[3u * p.ff_size + r] = gelu_pytorch_tanh(ga.w) * ua.w;
            if (FC_N_TOK > 4u) inter_out[4u * p.ff_size + r] = gelu_pytorch_tanh(gb.x) * ub.x;
            if (FC_N_TOK > 5u) inter_out[5u * p.ff_size + r] = gelu_pytorch_tanh(gb.y) * ub.y;
            if (FC_N_TOK > 6u) inter_out[6u * p.ff_size + r] = gelu_pytorch_tanh(gb.z) * ub.z;
            if (FC_N_TOK > 7u) inter_out[7u * p.ff_size + r] = gelu_pytorch_tanh(gb.w) * ub.w;
        }
    }
}

// Single-dispatch fused rms_norm(attn_out, ffn_norm) + ffn_gate + ffn_up + gelu_tanh(gate) * up.
kernel void dense_mlp_gate_up(
    device const float* attn_out [[buffer(0)]],
    device const float* ffn_norm [[buffer(1)]],
    device const uchar* w_gate   [[buffer(2)]],
    device const uchar* w_up     [[buffer(3)]],
    device float* inter_out      [[buffer(4)]],
    constant MlpGateUpParams& p  [[buffer(5)]],
    constant float& eps          [[buffer(6)]],
    threadgroup float* xs        [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint r = tgid * 2u + sgid;
    if (tgid * 2u >= p.ff_size) return;
    bool has_r = (r < p.ff_size);
    uint row_stride = quant_row_bytes(FC_QUANT_TYPE, p.hidden_size);
    device const uchar* pg = has_r ? (w_gate + r * row_stride) : w_gate;
    device const uchar* pu = has_r ? (w_up + r * row_stride) : w_up;
    threadgroup float sg_sums[2];

    for (uint t = 0u; t < p.n_tok; ++t) {
        device const float* xp = attn_out + t * p.hidden_size;
        float sq = 0.0f;
        for (uint i = tid; i < p.hidden_size; i += 64u) {
            float v = xp[i];
            xs[i] = v;
            sq += v * v;
        }
        sq = simd_sum(sq);
        if (lane == 0u) sg_sums[sgid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = rsqrt((sg_sums[0] + sg_sums[1]) / float(p.hidden_size) + eps);
        for (uint i = tid; i < p.hidden_size; i += 64u) {
            xs[i] = xs[i] * inv_rms * ffn_norm[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_r) {
            float2 gu = dot_2rows_dispatch_sg(
                FC_QUANT_TYPE,
                pg,
                pu,
                true,
                (threadgroup const float*)xs,
                p.hidden_size,
                lane);
            if (lane == 0u) {
                inter_out[t * p.ff_size + r] = gelu_pytorch_tanh(gu.x) * gu.y;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
