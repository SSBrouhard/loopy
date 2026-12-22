// Gemma 4 Edge Per-Layer Embedding (PLE) helper kernels.
// Expects common.metal prepended at compile time.

struct PleNormAddParams {
    uint ple_dim;
    uint n_layers;
    uint n_tok;
    float eps_scaled;
    float inv_sqrt2;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct PleGeluMulParams {
    uint n_tok;
    uint n_layers;
    uint layer_idx;
    uint ple_dim;
};

// Adds scaled RMS-normalized model projection into token PLE embeddings in place:
//   ple[t, il, :] += rms_norm(proj[t, il, :], eps * hidden_size) * proj_norm[:] * (1 / sqrt(2))
// Grid: (n_tok * n_layers, 1, 1), Threads/TG: (256, 1, 1).
kernel void ple_norm_add(
    device float* ple                 [[buffer(0)]], // [n_tok, n_layers, ple_dim]
    device const float* proj          [[buffer(1)]], // [n_tok, n_layers, ple_dim]
    device const float* proj_norm     [[buffer(2)]], // [ple_dim]
    constant PleNormAddParams& p      [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    size_t n_rows = (size_t)p.n_tok * (size_t)p.n_layers;
    if ((size_t)tgid >= n_rows) return;
    size_t row_off = (size_t)tgid * (size_t)p.ple_dim;
    device float* dst = ple + row_off;
    device const float* src = proj + row_off;

    threadgroup float sg_sums[8];
    float sq = 0.0f;
    for (size_t i = (size_t)tid; i < (size_t)p.ple_dim; i += 256u) {
        float v = src[i];
        sq += v * v;
    }
    sq = simd_sum(sq);
    if (lane == 0u) sg_sums[sgid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0u) {
        float v = (lane < 8u) ? sg_sums[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0u) sg_sums[0] = rsqrt(total / float(p.ple_dim) + p.eps_scaled);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0] * p.inv_sqrt2;

    for (size_t i = (size_t)tid; i < (size_t)p.ple_dim; i += 256u) {
        dst[i] += src[i] * inv_rms * proj_norm[i];
    }
}

// Applies gelu_tanh(gate[t, c]) * ple[t, layer_idx, c] in place on gate.
// Grid: (ceil(n_tok * ple_dim / 256), 1, 1), Threads/TG: (256, 1, 1).
kernel void ple_gelu_mul(
    device float* gate                [[buffer(0)]], // [n_tok, ple_dim]
    device const float* ple           [[buffer(1)]], // [n_tok, n_layers, ple_dim]
    constant PleGeluMulParams& p      [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]])
{
    size_t idx = (size_t)tgid * 256u + (size_t)tid;
    size_t total = (size_t)p.n_tok * (size_t)p.ple_dim;
    if (idx >= total) return;
    size_t t = idx / (size_t)p.ple_dim;
    size_t c = idx % (size_t)p.ple_dim;
    size_t ple_idx = (t * (size_t)p.n_layers + (size_t)p.layer_idx) * (size_t)p.ple_dim + c;
    gate[idx] = gelu_pytorch_tanh(gate[idx]) * ple[ple_idx];
}
