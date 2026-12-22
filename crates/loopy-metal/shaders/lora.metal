#include <metal_stdlib>
using namespace metal;

// LoRA low-rank delta kernels (F32 weights, F32 accumulate):
//   h[t, r] = sum_i x[t, i] * A[r, i]
//   y[t, o] = (overwrite ? 0 : y[t, o]) + scale * sum_r h[t, r] * B[o, r]

struct LoraAParams {
    uint in_dim;
    uint rank;
    uint n_tok;
    uint x_stride;
};

struct LoraBParams {
    uint rank;
    uint out_dim;
    uint n_tok;
    uint y_stride;
    float scale;
    uint overwrite;
};

// One simdgroup (32 threads) per (t, r) output element.
kernel void lora_a_f32(
    device const float* x [[buffer(0)]],
    device const float* a [[buffer(1)]],
    device float* h [[buffer(2)]],
    constant LoraAParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r = tgid.x;
    uint t = tgid.y;
    if (r >= p.rank || t >= p.n_tok) return;

    device const float* x_row = x + (size_t)t * (size_t)p.x_stride;
    device const float* a_row = a + (size_t)r * (size_t)p.in_dim;

    float sum = 0.0f;
    for (size_t i = (size_t)lane; i < (size_t)p.in_dim; i += 32) {
        sum += x_row[i] * a_row[i];
    }
    sum = simd_sum(sum);
    if (lane == 0u) {
        h[(size_t)t * (size_t)p.rank + (size_t)r] = sum;
    }
}

// One thread per (t, o) output element.
kernel void lora_b_add_f32(
    device const float* h [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant LoraBParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint o = gid.x;
    uint t = gid.y;
    if (o >= p.out_dim || t >= p.n_tok) return;

    device const float* h_row = h + (size_t)t * (size_t)p.rank;
    device const float* b_row = b + (size_t)o * (size_t)p.rank;

    float sum = 0.0f;
    for (uint r = 0u; r < p.rank; r++) {
        sum += h_row[r] * b_row[r];
    }
    size_t out_idx = (size_t)t * (size_t)p.y_stride + (size_t)o;
    float delta = p.scale * sum;
    y[out_idx] = (p.overwrite != 0u) ? delta : (y[out_idx] + delta);
}
