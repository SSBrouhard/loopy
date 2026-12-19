#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Function constants shared across loopy Metal shaders.
constant uint FC_QUANT_TYPE   [[function_constant(0)]];
constant bool FC_K_EQ_V       [[function_constant(1)]];
constant bool FC_FP16_ACC     [[function_constant(2)]];
constant bool FC_IS_SWA       [[function_constant(3)]];
constant uint FC_N_TOK        [[function_constant(4)]];
constant uint FC_QUANT_TYPE_2 [[function_constant(5)]];
constant bool FC_SEPARATE_GU  [[function_constant(6)]];
constant bool FC_USE_SOFTCAP  [[function_constant(7)]];
constant bool FC_INDIRECT_POS [[function_constant(8)]];
// Qwen4 quant suite: dense weights in the 4-row interleaved .loopy-pack layout (q4q_rowp).
constant bool FC_ILV          [[function_constant(9)]];

// GGML quant type IDs (must match GGUF / QuantType in Rust).
constant uint GGML_TYPE_F32  = 0u;
constant uint GGML_TYPE_F16  = 1u;
constant uint GGML_TYPE_Q4_0 = 2u;
constant uint GGML_TYPE_Q8_0 = 8u;
constant uint GGML_TYPE_Q2_K = 10u;
constant uint GGML_TYPE_Q3_K = 11u;
constant uint GGML_TYPE_Q4_K = 12u;
constant uint GGML_TYPE_Q6_K = 14u;
constant uint GGML_TYPE_BF16 = 30u;

// MoE limits for decode/verify grouped plan.
constant uint MOE_MAX_EXPERTS = 256u;
constant uint MOE_MAX_VERIFY_TOKENS = 8u;
constant uint MOE_PLAN_MAX_TOKENS = 16u;

struct IndirectDispatchArgs {
    uint threadgroups_x;
    uint threadgroups_y;
    uint threadgroups_z;
    uint _pad;
};

struct MoeGroupedParams {
    uint hidden_size;
    uint moe_ff;
    uint top_k;
    uint n_tok;
};

struct MoePlan {
    IndirectDispatchArgs gu_dispatch;   // byte offset 0
    IndirectDispatchArgs down_dispatch; // byte offset 16
    uint num_active;                    // byte offset 32
    uint n_tok;                         // byte offset 36
    uint top_k;                         // byte offset 40
    uint _pad0;                         // byte offset 44
    uint active_expert_ids[MOE_MAX_EXPERTS];
    uint expert_tok_counts[MOE_MAX_EXPERTS];
    uint expert_tok_indices[MOE_MAX_EXPERTS * MOE_PLAN_MAX_TOKENS];
    uint expert_tok_kslot[MOE_MAX_EXPERTS * MOE_PLAN_MAX_TOKENS];
    float expert_tok_weights[MOE_MAX_EXPERTS * MOE_PLAN_MAX_TOKENS];
};

inline float gelu_pytorch_tanh(float x) {
    // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    const float k0 = 0.7978845608028654f;
    const float k1 = 0.044715f;
    float inner = k0 * (x + k1 * x * x * x);
    // Clamp to avoid NaN in fast tanh for large magnitudes.
    inner = clamp(inner, -15.0f, 15.0f);
    return 0.5f * x * (1.0f + tanh(inner));
}

inline float bf16_to_float(ushort v) {
    return as_type<float>(uint(v) << 16);
}

inline uint quant_block_elems(uint qtype) {
    switch (qtype) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
            return 32u;
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q6_K:
            return 256u;
        default:
            return 1u;
    }
}

inline uint quant_block_bytes(uint qtype) {
    switch (qtype) {
        case GGML_TYPE_F32:  return 4u;
        case GGML_TYPE_F16:  return 2u;
        case GGML_TYPE_BF16: return 2u;
        case GGML_TYPE_Q4_0: return 18u;
        case GGML_TYPE_Q8_0: return 34u;
        case GGML_TYPE_Q2_K: return 84u;
        case GGML_TYPE_Q3_K: return 110u;
        case GGML_TYPE_Q4_K: return 144u;
        case GGML_TYPE_Q6_K: return 210u;
        default:             return 4u;
    }
}

inline uint quant_row_bytes(uint qtype, uint n_cols) {
    uint be = quant_block_elems(qtype);
    uint bb = quant_block_bytes(qtype);
    return (n_cols / be) * bb;
}

inline uint load_u32_from_u16(device const ushort* p) {
    return uint(p[0]) | (uint(p[1]) << 16);
}

inline float4 load_f4(device const float* p) {
    return *(device const float4*)p;
}

inline float4 load_f4(threadgroup const float* p) {
    return float4(p[0], p[1], p[2], p[3]);
}

inline float4 load_f4(threadgroup const half* p) {
    return float4(*(threadgroup const half4*)p);
}

// Sums `val` over the 256 threads of a threadgroup. Every simdgroup adds up the eight partials
// itself, and the closing barrier holds the next write to `sg_sums` until all of them have read.
// An earlier version returned `sg_sums[0]` after the barrier, so a kernel that summed twice with
// one scratch array let a fast simdgroup overwrite slot 0 before a slow one had read the first
// total. An M4 Pro did that once a dispatch had more than 64 threadgroups.
inline float tg_sum_256(float val, uint sgid, uint lane, threadgroup float* sg_sums) {
    val = simd_sum(val);
    if (lane == 0u) sg_sums[sgid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

inline float2 tg_sum2_256(float2 val, uint sgid, uint lane, threadgroup float2* sg_sums) {
    val = simd_sum(val);
    if (lane == 0u) sg_sums[sgid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 total = simd_sum((lane < 8u) ? sg_sums[lane] : float2(0.0f));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}
