#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct LoopyCudaDeviceInfo {
    int32_t device_id;
    int32_t major;
    int32_t minor;
    int32_t sm_count;
    int32_t memory_clock_khz;
    int32_t memory_bus_width_bits;
    uint64_t total_global_mem_bytes;
    uint64_t l2_cache_bytes;
    char name[256];
};

struct LoopyCudaPackedQ4View {
    uint64_t qs_ptr;
    uint64_t scales_ptr;
    uint32_t n_rows;
    uint32_t n_cols;
};

struct LoopyCudaPackedQ6KView {
    uint64_t ql_ptr;
    uint64_t qh_ptr;
    uint64_t scales_ptr;
    uint64_t d_ptr;
    uint32_t n_rows;
    uint32_t n_cols;
};

int32_t loopy_cuda_device_count(int32_t* out_count);
int32_t loopy_cuda_device_info(int32_t device_id, struct LoopyCudaDeviceInfo* out_info);
int32_t loopy_cuda_set_device(int32_t device_id);
int32_t loopy_cuda_device_synchronize(void);
const char* loopy_cuda_error_string(int32_t err);

int32_t loopy_cuda_stream_create(uint64_t* out_stream);
int32_t loopy_cuda_stream_destroy(uint64_t stream);
int32_t loopy_cuda_stream_synchronize(uint64_t stream);
int32_t loopy_cuda_ctx_set_l2_persist_limit(uint64_t bytes, uint64_t* applied_bytes_out);
int32_t loopy_cuda_stream_set_l2_persist(uint64_t stream, uint64_t base_ptr, uint64_t num_bytes, float hit_ratio);

int32_t loopy_cuda_event_create(uint64_t* out_event);
int32_t loopy_cuda_event_destroy(uint64_t event);
int32_t loopy_cuda_event_record(uint64_t event, uint64_t stream);
int32_t loopy_cuda_event_synchronize(uint64_t event);
int32_t loopy_cuda_event_elapsed_ms(uint64_t start_event, uint64_t end_event, float* out_ms);

int32_t loopy_cuda_malloc(uint64_t bytes, uint64_t* out_ptr);
int32_t loopy_cuda_free(uint64_t ptr);
int32_t loopy_cuda_malloc_host(uint64_t bytes, uint64_t* out_ptr);
int32_t loopy_cuda_free_host(uint64_t ptr);

int32_t loopy_cuda_memcpy_h2d(uint64_t dst, const void* src, uint64_t bytes, uint64_t stream);
int32_t loopy_cuda_memcpy_d2h(void* dst, uint64_t src, uint64_t bytes, uint64_t stream);
int32_t loopy_cuda_memcpy_d2d(uint64_t dst, uint64_t src, uint64_t bytes, uint64_t stream);
int32_t loopy_cuda_memset_async(uint64_t dst, int32_t val, uint64_t bytes, uint64_t stream);

int32_t loopy_cuda_graph_begin_capture(uint64_t stream);
int32_t loopy_cuda_graph_end_capture_instantiate(uint64_t stream, uint64_t* out_graph_exec);
int32_t loopy_cuda_graph_launch(uint64_t graph_exec, uint64_t stream);
int32_t loopy_cuda_graph_destroy(uint64_t graph_exec);
int32_t loopy_cuda_graph_create(uint64_t* out_graph);
int32_t loopy_cuda_graph_destroy_raw(uint64_t graph);
int32_t loopy_cuda_graph_end_capture_raw(uint64_t stream, uint64_t* out_graph);
int32_t loopy_cuda_graph_instantiate(uint64_t graph, uint64_t* out_graph_exec);
int32_t loopy_cuda_graph_add_child_node(
    uint64_t graph, uint64_t child_graph, const uint64_t* deps, uint32_t n_deps, uint64_t* out_node
);
int32_t loopy_cuda_graph_cond_handle_create(
    uint64_t graph, uint32_t default_val, uint32_t flags, uint64_t* out_handle
);
int32_t loopy_cuda_graph_add_cond_node(
    uint64_t graph, uint64_t cond_handle, int32_t cond_type, uint32_t n_bodies,
    const uint64_t* deps, uint32_t n_deps, uint64_t* out_node, uint64_t* out_body_graphs
);

// Repack kernels
int32_t loopy_cuda_repack_q4_0(
    uint64_t stream, uint64_t raw_src, uint64_t dst_qs, uint64_t dst_scales,
    uint32_t n_rows, uint32_t n_blocks, uint32_t dst_row_offset
);
int32_t loopy_cuda_repack_q6_k(
    uint64_t stream, uint64_t raw_src,
    uint64_t dst_ql, uint64_t dst_qh, uint64_t dst_scales, uint64_t dst_d,
    uint32_t n_rows, uint32_t n_blocks
);
int32_t loopy_cuda_repack_q8_0_to_q4_0(
    uint64_t stream, uint64_t raw_q8, uint64_t dst_qs, uint64_t dst_scales,
    uint32_t n_rows, uint32_t n_blocks
);
int32_t loopy_cuda_repack_f32_to_f16(
    uint64_t stream, uint64_t src, uint64_t dst, uint32_t count
);

// Compute kernel wrappers
int32_t loopy_cuda_embed_q6k(
    uint64_t stream, struct LoopyCudaPackedQ6KView embd, uint64_t tok_ids_ptr, uint32_t n_tok,
    uint64_t state_ptr, uint32_t imm_tok_id, int32_t indirect, float scale, uint64_t out_ptr
);
int32_t loopy_cuda_embed_raw(
    uint64_t stream, int32_t qtype, uint64_t raw_embd, uint32_t vocab_size, uint32_t d,
    uint64_t tok_ids_ptr, uint32_t n_tok, uint64_t state_ptr, int32_t indirect, float scale, uint64_t out_ptr
);
int32_t loopy_cuda_fused_rmsnorm_qkv_q4(
    uint64_t stream, uint64_t inp_l, uint64_t attn_norm, float eps,
    struct LoopyCudaPackedQ4View w_qkv, uint32_t q_dim, uint32_t k_dim, uint32_t v_dim,
    uint64_t q_out, uint64_t k_out, uint64_t v_out
);
int32_t loopy_cuda_gemv_q4(
    uint64_t stream, struct LoopyCudaPackedQ4View w, uint64_t x, uint64_t out
);
int32_t loopy_cuda_gemv_raw(
    uint64_t stream, int32_t qtype, uint64_t data, uint32_t rows, uint32_t cols, uint64_t x, uint64_t out
);
int32_t loopy_cuda_rms_norm(
    uint64_t stream, uint64_t x, uint64_t weight, uint32_t d, uint32_t n_tok, float eps, uint64_t out
);
int32_t loopy_cuda_fused_post_attn_prep(
    uint64_t stream, uint64_t attn_proj_out, uint64_t inp_l,
    uint64_t post_attn_norm, uint64_t ffn_norm, uint64_t pre_ffw_norm_2, uint64_t gate_inp_scale,
    uint32_t d, uint32_t n_tok, float eps, int32_t is_moe,
    uint64_t attn_out, uint64_t ffn_in, uint64_t x_moe, uint64_t tmp_router
);
int32_t loopy_cuda_router_f16(
    uint64_t stream, uint64_t gate_inp_f16, uint64_t down_exps_scale, uint64_t tmp_router,
    uint32_t n_experts, uint32_t top_k, uint32_t d, uint32_t n_tok,
    uint64_t router_logits, uint64_t topk_experts, uint64_t topk_weights
);
int32_t loopy_cuda_router_raw(
    uint64_t stream, int32_t qtype, uint64_t gate_inp_raw, uint64_t down_exps_scale, uint64_t tmp_router,
    uint32_t n_experts, uint32_t top_k, uint32_t d, uint32_t n_tok,
    uint64_t router_logits, uint64_t topk_experts, uint64_t topk_weights
);
int32_t loopy_cuda_fused_shared_moe_gu_q4(
    uint64_t stream, uint64_t ffn_in, uint64_t x_moe, struct LoopyCudaPackedQ4View shared_gu,
    uint32_t ff, uint64_t moe_g_qs, uint64_t moe_g_sc, uint64_t moe_u_qs, uint64_t moe_u_sc,
    uint32_t moe_ff, uint32_t d, uint32_t top_k, uint64_t topk_experts,
    uint64_t mlp_inter, uint64_t moe_inter
);
int32_t loopy_cuda_dense_gu_q4(
    uint64_t stream, uint64_t x, struct LoopyCudaPackedQ4View gate, struct LoopyCudaPackedQ4View up,
    uint32_t ff, uint32_t d, uint64_t out
);
int32_t loopy_cuda_fused_shared_moe_down_q4(
    uint64_t stream, uint64_t mlp_inter, uint64_t moe_inter, struct LoopyCudaPackedQ4View shared_down,
    uint64_t moe_d_qs, uint64_t moe_d_sc, uint32_t d, uint32_t ff, uint32_t moe_ff, uint32_t top_k,
    uint64_t topk_experts, uint64_t topk_weights, uint64_t mlp_down, uint64_t moe_acc
);
int32_t loopy_cuda_fused_post_ffn_combine(
    uint64_t stream, uint64_t mlp_down, uint64_t moe_acc, uint64_t attn_out,
    uint64_t p1, uint64_t p2, uint64_t p_final,
    uint32_t d, uint32_t n_tok, float eps, float layer_output_scale, int32_t is_moe, uint64_t inp_l
);
int32_t loopy_cuda_mul_gelu_tanh(uint64_t stream, uint64_t gate, uint64_t up, uint32_t count);
int32_t loopy_cuda_moe_raw_single_token(
    uint64_t stream, int32_t gu_qtype, int32_t dn_qtype,
    uint64_t gate_raw, uint64_t up_raw, int32_t is_fused_gu, uint64_t down_raw,
    uint64_t x_moe, uint32_t d, uint32_t moe_ff, uint32_t top_k,
    uint64_t topk_experts, uint64_t topk_weights, uint64_t moe_inter, uint64_t moe_acc
);

int32_t loopy_cuda_qk_v_norm_rope_kv_write(
    uint64_t stream, uint64_t q, uint64_t k, uint64_t v,
    uint64_t q_norm, uint64_t k_norm, uint64_t rope_freqs, uint64_t kv_k, uint64_t kv_v,
    uint32_t n_heads, uint32_t n_kv, uint32_t hd, uint32_t vd, uint32_t rope_dim,
    float rope_theta, float eps, int32_t k_eq_v, int32_t skip_kv_write,
    uint32_t swa_cap, uint32_t kv_layer_cap, uint32_t n_tok, uint32_t imm_start_pos,
    uint64_t state_ptr, int32_t indirect_pos,
    uint64_t batch_pos, uint64_t batch_k_offsets, uint64_t batch_v_offsets
);
// Per-thread switch for bit-exact Qwen4 Q8_0 GEMMs at 2..16 tokens; returns the previous value.
int loopy_cuda_qwen4_set_ntok_exact(int on);
// Per-thread switch allowing batched 5..16 token dense GEMMs to use Q8_0 x16 tensor cores; returns previous value.
int loopy_cuda_qwen4_set_batch_x16(int on);
// Per-thread override of the LOOPY_QWEN4_PX bitmask (-1 clears it); returns the previous override.
int loopy_cuda_qwen4_set_px_override(int flags);
int32_t loopy_cuda_flash_decoding_splitk(
    uint64_t stream, uint64_t q, uint64_t kv_k, uint64_t kv_v,
    uint32_t n_heads, uint32_t n_kv, uint32_t hd, uint32_t vd,
    float attn_scale, float softcap, uint32_t swa_window, uint32_t swa_cap,
    uint32_t n_splits, uint32_t n_tok, uint32_t imm_pos, uint64_t state_ptr,
    int32_t indirect_pos, uint32_t kv_len_clamp,
    uint64_t batch_pos, uint64_t batch_k_offsets, uint64_t batch_v_offsets,
    uint64_t partial_o, uint64_t partial_ml, uint64_t out
);
int32_t loopy_cuda_flash_decoding_splitk_wide(
    uint64_t stream, uint64_t q, uint64_t kv_k, uint64_t kv_v,
    uint32_t n_heads, uint32_t n_kv, uint32_t hd, uint32_t vd,
    float attn_scale, float softcap, uint32_t swa_window, uint32_t swa_cap,
    uint32_t n_splits, uint32_t n_tok, uint32_t imm_pos, uint64_t state_ptr,
    int32_t indirect_pos, uint32_t kv_len_clamp,
    uint64_t batch_pos, uint64_t batch_k_offsets, uint64_t batch_v_offsets,
    uint64_t partial_o, uint64_t partial_ml, uint64_t out
);
int32_t loopy_cuda_flash_decoding_splitk_gated(
    uint64_t stream, uint64_t q, uint64_t kv_k, uint64_t kv_v,
    uint32_t n_heads, uint32_t n_kv, uint32_t hd, uint32_t vd,
    float attn_scale, float softcap, uint32_t swa_window, uint32_t swa_cap,
    uint32_t n_splits, uint32_t n_tok, uint32_t imm_pos, uint64_t state_ptr,
    int32_t indirect_pos, uint32_t kv_len_clamp,
    uint64_t batch_pos, uint64_t batch_k_offsets, uint64_t batch_v_offsets,
    uint64_t partial_o, uint64_t partial_ml, uint64_t out, uint64_t gate
);
int32_t loopy_cuda_flash_decoding_splitk_wide_gated(
    uint64_t stream, uint64_t q, uint64_t kv_k, uint64_t kv_v,
    uint32_t n_heads, uint32_t n_kv, uint32_t hd, uint32_t vd,
    float attn_scale, float softcap, uint32_t swa_window, uint32_t swa_cap,
    uint32_t n_splits, uint32_t n_tok, uint32_t imm_pos, uint64_t state_ptr,
    int32_t indirect_pos, uint32_t kv_len_clamp,
    uint64_t batch_pos, uint64_t batch_k_offsets, uint64_t batch_v_offsets,
    uint64_t partial_o, uint64_t partial_ml, uint64_t out, uint64_t gate
);
int32_t loopy_cuda_flash_attention_prefill(
    uint64_t stream, uint64_t q, uint64_t kv_k, uint64_t kv_v,
    uint32_t n_tok, uint32_t imm_start_pos, uint64_t state_ptr, int32_t indirect_pos,
    uint32_t n_heads, uint32_t n_kv,
    uint32_t hd, uint32_t vd, float attn_scale, float softcap,
    uint32_t swa_window, uint32_t swa_cap, uint64_t k_slot_offset, uint64_t v_slot_offset, uint64_t out
);

int32_t loopy_cuda_gemm_q4(
    uint64_t stream, struct LoopyCudaPackedQ4View w, uint64_t x, uint32_t n_tok,
    uint32_t q_dim, uint32_t k_dim, uint32_t v_dim, int32_t split_qkv,
    uint64_t out0, uint64_t out1, uint64_t out2
);
int32_t loopy_cuda_gemm_ntok_gate_up_geglu_q4(
    uint64_t stream, struct LoopyCudaPackedQ4View gate, struct LoopyCudaPackedQ4View up,
    uint64_t x, uint32_t ff, uint32_t cols, uint32_t n_tok, uint64_t out
);
int32_t loopy_cuda_gemm_raw(
    uint64_t stream, int32_t qtype, uint64_t data, uint32_t rows, uint32_t cols,
    uint64_t x, uint32_t n_tok, uint32_t q_dim, uint32_t k_dim, uint32_t v_dim,
    int32_t split_qkv, uint64_t out0, uint64_t out1, uint64_t out2
);
int32_t loopy_cuda_moe_grouped_q4_ntok(
    uint64_t stream, uint64_t topk_experts, uint64_t topk_weights,
    uint32_t n_tok, uint32_t top_k, uint32_t n_experts, uint32_t d, uint32_t moe_ff,
    uint64_t x_moe, uint64_t moe_g_qs, uint64_t moe_g_sc,
    uint64_t moe_u_qs, uint64_t moe_u_sc, uint64_t moe_d_qs, uint64_t moe_d_sc,
    uint64_t plan_ptr, uint64_t moe_slot_inter, uint64_t moe_slot_out, uint64_t moe_acc
);
int32_t loopy_cuda_prefill_warmup(uint64_t stream);

int32_t loopy_cuda_lm_head_final_norm(
    uint64_t stream, uint64_t inp_l, uint64_t output_norm,
    uint32_t d, uint32_t n_tok, float eps, uint64_t h_final
);
int32_t loopy_cuda_lm_head_q6k_argmax(
    uint64_t stream, struct LoopyCudaPackedQ6KView lm_head, uint64_t h_final, uint32_t n_tok,
    uint64_t partial_vals, uint64_t partial_idxs, uint64_t out_tokens, uint64_t state_ptr, int32_t update_state
);
int32_t loopy_cuda_lm_head_raw_argmax(
    uint64_t stream, int32_t qtype, uint64_t data, uint32_t rows, uint32_t cols,
    uint64_t h_final, uint32_t n_tok, uint64_t partial_vals, uint64_t partial_idxs,
    uint64_t out_tokens, uint64_t state_ptr, int32_t update_state
);
int32_t loopy_cuda_lm_head_q6k_logits(
    uint64_t stream, struct LoopyCudaPackedQ6KView lm_head, uint64_t h_final,
    uint32_t n_tok, float softcap, uint64_t logits
);
int32_t loopy_cuda_lm_head_raw_logits(
    uint64_t stream, int32_t qtype, uint64_t data, uint32_t rows, uint32_t cols,
    uint64_t h_final, uint32_t n_tok, float softcap, uint64_t logits
);

int32_t loopy_cuda_assistant_concat_embd_and_h(
    uint64_t stream, int32_t embd_qtype, uint64_t embd_raw, struct LoopyCudaPackedQ4View embd_q4,
    int32_t embd_is_packed_q4, uint32_t vocab_size, uint32_t d_out, float scale,
    uint64_t draft_tokens, uint32_t step, uint64_t h_prev, uint64_t xh
);
int32_t loopy_cuda_scale_add_res(
    uint64_t stream, uint64_t a, uint64_t res, float scale, uint32_t count, uint64_t out
);
int32_t loopy_cuda_assistant_shortlist_argmax_conf(
    uint64_t stream, int32_t embd_qtype, uint64_t embd_raw, struct LoopyCudaPackedQ4View embd_q4,
    int32_t embd_is_packed_q4, uint32_t d, uint64_t shortlist_ids, uint32_t shortlist_len,
    uint64_t out_norm, uint64_t shortlist_logits, uint32_t step, uint64_t draft_tokens, uint64_t draft_probs
);

// Qwen4-35B-A3B quantized weight repack & compute kernels (`qwen4_quant.cu`)
int32_t loopy_cuda_repack_q8_0(
    uint64_t stream, uint64_t raw_src, uint64_t dst_qs, uint64_t dst_scales,
    uint32_t n_rows, uint32_t n_blocks, uint32_t dst_row_offset
);
int32_t loopy_cuda_repack_q4_k(
    uint64_t stream, uint64_t raw_src, uint64_t dst_qs, uint64_t dst_scales, uint64_t dst_dm,
    uint32_t n_rows, uint32_t n_blocks, uint32_t dst_row_offset
);
int32_t loopy_cuda_qwen4_quant_warmup(uint64_t stream);
int32_t loopy_cuda_embed_lookup_q8_0(
    uint64_t stream, uint64_t embd_qs, uint64_t embd_scales, uint32_t vocab_size, uint32_t d,
    uint64_t tok_ids, uint32_t n_tok, uint64_t state_ptr, uint32_t imm_tok_id, int32_t indirect, uint64_t out
);
int32_t loopy_cuda_qwen4_embed_lookup_hc_init_q8_0(
    uint64_t stream, uint64_t embd_qs, uint64_t embd_scales, uint32_t vocab_size, uint32_t d,
    uint64_t tok_ids, uint32_t n_tok, uint64_t state_ptr, uint32_t imm_tok_id, int32_t indirect, uint64_t out,
    uint32_t hc_count, uint64_t res_hc
);
int32_t loopy_cuda_lm_head_q8_0_argmax(
    uint64_t stream, uint64_t w_qs, uint64_t w_scales, uint32_t n_rows, uint32_t n_cols,
    uint64_t x, uint32_t n_tok, uint64_t partial_vals, uint64_t partial_idxs,
    uint64_t out_tokens, uint64_t state_ptr, int32_t update_state
);
int32_t loopy_cuda_lm_head_q8_0_argmax_fused(
    uint64_t stream, uint64_t w_qs, uint64_t w_scales, uint32_t n_rows, uint32_t n_cols,
    uint64_t x, uint32_t n_tok, uint64_t partial_vals, uint64_t partial_idxs,
    uint64_t out_tokens, uint64_t state_ptr, int32_t update_state, uint64_t lmh_done
);
int32_t loopy_cuda_qwen4_split_q8_0_bitplane4(
    uint64_t stream, uint64_t w_qs, uint64_t w_scales, uint32_t n_rows, uint32_t n_cols,
    uint64_t w_hi_out, uint64_t r_norm_out
);
int32_t loopy_cuda_lm_head_q8_0_argmax_prune4(
    uint64_t stream, uint64_t w_qs, uint64_t w_scales, uint64_t w_hi, uint64_t w_r_norm,
    uint32_t n_rows, uint32_t n_cols, uint64_t x, uint32_t n_tok, uint64_t seed_tok_ids,
    uint64_t x_norm_tmp, uint64_t lb_u32_tmp, uint64_t partial_vals, uint64_t partial_idxs,
    uint64_t out_tokens, uint64_t state_ptr, int32_t update_state, uint64_t lmh_done
);
int32_t loopy_cuda_qwen4_gdn_qkvg_ba_q8_0_f32(
    uint64_t stream, uint64_t qkvg_qs, uint64_t qkvg_scales, uint32_t n_qkvg_rows,
    uint64_t ba_w_f32, uint32_t n_ba_rows, uint32_t n_cols,
    uint64_t x, uint64_t qkvg_out, uint64_t ba_out
);
int32_t loopy_cuda_lm_head_q8_0_logits(
    uint64_t stream, uint64_t w_qs, uint64_t w_scales, uint32_t n_rows, uint32_t n_cols,
    uint64_t x, uint32_t n_tok, uint64_t logits
);
int32_t loopy_cuda_q8_0_gemm_packed(
    uint64_t stream, uint64_t w_qs, uint64_t w_scales, uint32_t n_rows, uint32_t n_cols,
    uint64_t x, uint32_t n_tok, uint64_t out
);
int32_t loopy_cuda_q4_k_gemm_packed(
    uint64_t stream, uint64_t w_qs, uint64_t w_scales, uint64_t w_dm, uint32_t n_rows, uint32_t n_cols,
    uint64_t x, uint32_t n_tok, uint64_t out
);
int32_t loopy_cuda_q6_k_gemm_packed(
    uint64_t stream, struct LoopyCudaPackedQ6KView w, uint64_t x, uint32_t n_tok, uint64_t out
);
int32_t loopy_cuda_bf16_gemm(
    uint64_t stream, uint64_t w_bf16, uint32_t n_rows, uint32_t n_cols,
    uint64_t x, uint32_t n_tok, uint64_t out
);
int32_t loopy_cuda_f32_gemm(
    uint64_t stream, uint64_t w_f32, uint32_t n_rows, uint32_t n_cols,
    uint64_t x, uint32_t n_tok, uint64_t out
);
int32_t loopy_cuda_qwen4_moe_routed_forward(
    uint64_t stream, uint64_t topk_experts, uint64_t topk_weights,
    uint32_t n_tok, uint32_t top_k, uint32_t n_experts, uint32_t d, uint32_t moe_ff,
    uint64_t x,
    int32_t gate_qtype, uint64_t gate_p0, uint64_t gate_p1, uint64_t gate_p2, uint64_t gate_p3,
    int32_t up_qtype, uint64_t up_p0, uint64_t up_p1, uint64_t up_p2, uint64_t up_p3,
    int32_t down_qtype, uint64_t down_p0, uint64_t down_p1, uint64_t down_p2, uint64_t down_p3,
    uint64_t plan_buf, uint64_t slot_inter, uint64_t slot_out, uint64_t moe_out
);
int32_t loopy_cuda_qwen4_moe_shexp_fused(
    uint64_t stream, uint64_t topk_experts, uint64_t topk_weights,
    uint32_t n_tok, uint32_t top_k, uint32_t n_experts, uint32_t d, uint32_t moe_ff,
    uint64_t x,
    int32_t gate_qtype, uint64_t gate_p0, uint64_t gate_p1, uint64_t gate_p2, uint64_t gate_p3,
    int32_t up_qtype, uint64_t up_p0, uint64_t up_p1, uint64_t up_p2, uint64_t up_p3,
    int32_t down_qtype, uint64_t down_p0, uint64_t down_p1, uint64_t down_p2, uint64_t down_p3,
    uint64_t sh_gate_inp, int32_t sh_qtype,
    uint64_t sh_g_p0, uint64_t sh_g_p1, uint64_t sh_u_p0, uint64_t sh_u_p1, uint64_t sh_d_p0, uint64_t sh_d_p1,
    uint32_t shexp_ff, uint64_t slot_inter, uint64_t moe_out
);
int32_t loopy_cuda_qwen4_moe_shexp_fused_d4(
    uint64_t stream, uint64_t topk_experts, uint64_t topk_weights,
    uint32_t n_tok, uint32_t top_k, uint32_t n_experts, uint32_t d, uint32_t moe_ff,
    uint64_t x,
    int32_t gate_qtype, uint64_t gate_p0, uint64_t gate_p1, uint64_t gate_p2, uint64_t gate_p3,
    int32_t up_qtype, uint64_t up_p0, uint64_t up_p1, uint64_t up_p2, uint64_t up_p3,
    int32_t down_qtype, uint64_t down_p0, uint64_t down_p1, uint64_t down_p2, uint64_t down_p3,
    uint64_t sh_gate_inp, int32_t sh_qtype,
    uint64_t sh_g_p0, uint64_t sh_g_p1, uint64_t sh_u_p0, uint64_t sh_u_p1, uint64_t sh_d_p0, uint64_t sh_d_p1,
    uint32_t shexp_ff, uint64_t slot_inter, uint64_t moe_out, uint64_t d4_scratch
);
int32_t loopy_cuda_qwen4_moe_shexp_fused_batched(
    uint64_t stream, uint64_t topk_experts, uint64_t topk_weights,
    uint32_t n_tok, uint32_t top_k, uint32_t n_experts, uint32_t d, uint32_t moe_ff,
    uint64_t x,
    int32_t gate_qtype, uint64_t gate_p0, uint64_t gate_p1, uint64_t gate_p2, uint64_t gate_p3,
    int32_t up_qtype, uint64_t up_p0, uint64_t up_p1, uint64_t up_p2, uint64_t up_p3,
    int32_t down_qtype, uint64_t down_p0, uint64_t down_p1, uint64_t down_p2, uint64_t down_p3,
    uint64_t sh_gate_inp, int32_t sh_qtype,
    uint64_t sh_g_p0, uint64_t sh_g_p1, uint64_t sh_u_p0, uint64_t sh_u_p1, uint64_t sh_d_p0, uint64_t sh_d_p1,
    uint32_t shexp_ff, uint64_t slot_inter, uint64_t slot_out, uint64_t moe_out, uint64_t plan_buf
);
int32_t loopy_cuda_qwen4_shexp_swiglu_add(
    uint64_t stream, uint64_t x, uint64_t gate_inp_shexp,
    int32_t qtype, uint64_t g_p0, uint64_t g_p1, uint64_t u_p0, uint64_t u_p1,
    uint64_t d_p0, uint64_t d_p1,
    uint32_t d, uint32_t shexp_ff, uint32_t n_tok, uint64_t shexp_inter, uint64_t out_accum
);

// Qwen4-35B-A3B architecture op kernels (`qwen4_ops.cu`)
int32_t loopy_cuda_qwen4_hc_init(
    uint64_t stream, uint64_t embd, uint32_t n_tok, uint32_t hc, uint32_t d, uint64_t res_hc
);
int32_t loopy_cuda_qwen4_grouped_rmsnorm(
    uint64_t stream, uint64_t x, uint64_t w, uint32_t n_tok, uint32_t hc, uint32_t d, float eps, uint64_t out
);
int32_t loopy_cuda_qwen4_hc_silu_scale_split(
    uint64_t stream, uint64_t lo_inject, uint32_t n_tok, uint32_t hc, uint32_t hc_lr,
    uint64_t lo_out, uint64_t inject_out
);
int32_t loopy_cuda_qwen4_hc_gate_collapse(
    uint64_t stream, uint64_t xn, uint64_t gate, uint32_t n_tok, uint32_t hc, uint32_t d, uint64_t cur_out
);
int32_t loopy_cuda_qwen4_hc_post_combine(
    uint64_t stream, uint64_t res_hc, uint64_t block_out, uint64_t inject,
    uint32_t n_tok, uint32_t hc, uint32_t d
);
int32_t loopy_cuda_qwen4_hc_post_combine_rmsnorm(
    uint64_t stream, uint64_t res_hc, uint64_t block_out, uint64_t inject, uint64_t w,
    uint32_t n_tok, uint32_t hc, uint32_t d, float eps, uint64_t out
);
int32_t loopy_cuda_qwen4_ple_gate_norm(
    uint64_t stream, uint64_t key_raw, uint64_t value, uint64_t res_hc,
    uint64_t norm_key, uint64_t norm_query, uint64_t norm_conv,
    uint32_t n_tok, uint32_t hc, uint32_t d, float eps, uint64_t gated_out, uint64_t normed_out
);
int32_t loopy_cuda_qwen4_ple_gate_norm_strided(
    uint64_t stream, uint64_t key_raw, uint64_t value, uint64_t res_hc,
    uint64_t norm_key, uint64_t norm_query, uint64_t norm_conv,
    uint32_t n_tok, uint32_t hc, uint32_t d, uint32_t kv_tok_stride, float eps,
    uint64_t gated_out, uint64_t normed_out
);
int32_t loopy_cuda_qwen4_ple_gate_norm_conv1d_add(
    uint64_t stream, uint64_t key_raw, uint64_t value, uint64_t res_hc,
    uint64_t norm_key, uint64_t norm_query, uint64_t norm_conv,
    uint64_t conv_w_f16, uint64_t ple_conv_state, uint64_t ple_conv_state_mid,
    uint64_t gated_scratch, uint64_t normed_scratch,
    uint32_t n_tok, uint32_t hc, uint32_t d, uint32_t conv_kernel, uint32_t dilation,
    uint32_t kv_tok_stride, float eps
);
int32_t loopy_cuda_qwen4_ple_gather(
    uint64_t stream, uint64_t table, int32_t ggml_type, uint64_t row_bytes, uint64_t n_rows,
    uint32_t head_dim, uint32_t n_heads, uint32_t heads_per_ngram, uint32_t ngram_size, uint32_t eos,
    uint64_t params, uint64_t hist, uint64_t state, uint32_t start_pos, uint32_t n_tok, float scale, uint64_t out
);
int32_t loopy_cuda_qwen4_ple_gather_window(
    uint64_t stream, uint64_t table, int32_t ggml_type, uint64_t row_bytes, uint64_t n_rows,
    uint32_t head_dim, uint32_t n_heads, uint32_t heads_per_ngram, uint32_t ngram_size, uint32_t eos,
    uint64_t params, uint64_t hist, uint64_t state, uint32_t start_pos, uint32_t n_tok, float scale, uint64_t out,
    uint64_t tok_ids
);
int32_t loopy_cuda_qwen4_ple_gather_tree3(
    uint64_t stream, uint64_t table, int32_t ggml_type, uint64_t row_bytes, uint64_t n_rows,
    uint32_t head_dim, uint32_t n_heads, uint32_t heads_per_ngram, uint32_t ngram_size, uint32_t eos,
    uint64_t params, uint64_t hist, uint64_t state, uint32_t start_pos, float scale, uint64_t out,
    uint64_t tok_ids
);
int32_t loopy_cuda_qwen4_ple_gather_batched(
    uint64_t stream, uint64_t table, int32_t ggml_type, uint64_t row_bytes, uint64_t n_rows,
    uint32_t head_dim, uint32_t n_heads, uint32_t heads_per_ngram, uint32_t ngram_size, uint32_t eos,
    uint64_t params, uint64_t hist, uint64_t hist_slot_stride,
    uint64_t batch_pos, uint64_t batch_slots, uint64_t tok_ids,
    uint32_t n_tok, float scale, uint64_t out
);
int32_t loopy_cuda_host_register_readonly(const void* ptr, uint64_t bytes, uint64_t* out_dev_ptr);
int32_t loopy_cuda_host_unregister(const void* ptr);
int32_t loopy_cuda_qwen4_ple_dilated_conv1d_add(
    uint64_t stream, uint64_t normed, uint64_t gated, uint64_t conv_w_f16, uint64_t ple_conv_state,
    uint32_t n_tok, uint32_t channels, uint32_t conv_kernel, uint32_t dilation,
    uint64_t batch_slots, uint64_t batch_state_stride, uint64_t res_hc
);
int32_t loopy_cuda_qwen4_ple_dilated_conv1d_add_pp(
    uint64_t stream, uint64_t normed, uint64_t gated, uint64_t conv_w_f16, uint64_t ple_conv_state,
    uint32_t n_tok, uint32_t channels, uint32_t conv_kernel, uint32_t dilation,
    uint64_t batch_slots, uint64_t batch_state_stride, uint64_t res_hc, uint64_t ple_conv_state_mid
);
int32_t loopy_cuda_qwen4_ple_dilated_conv1d_add_pp2(
    uint64_t stream, uint64_t normed, uint64_t gated, uint64_t conv_w_f16, uint64_t ple_conv_state,
    uint32_t n_tok, uint32_t channels, uint32_t conv_kernel, uint32_t dilation,
    uint64_t batch_slots, uint64_t batch_state_stride, uint64_t res_hc,
    uint64_t ple_conv_state_mid, uint64_t ple_conv_state_mid1
);
int32_t loopy_cuda_qwen4_ple_dilated_conv1d_add_dst(
    uint64_t stream, uint64_t normed, uint64_t gated, uint64_t conv_w_f16, uint64_t ple_conv_state,
    uint32_t n_tok, uint32_t channels, uint32_t conv_kernel, uint32_t dilation,
    uint64_t batch_slots, uint64_t batch_state_stride, uint64_t res_hc,
    uint64_t ple_conv_state_dst
);
int32_t loopy_cuda_qwen4_gdn_beta_decay(
    uint64_t stream, uint64_t ba_or_beta, uint64_t alpha_in, uint64_t dt_bias, uint64_t ssm_a,
    uint32_t n_tok, uint32_t n_v_heads, uint64_t beta_out, uint64_t g_out
);
int32_t loopy_cuda_qwen4_gdn_conv1d_silu_l2norm(
    uint64_t stream, uint64_t qkv_in, uint32_t qkv_stride, uint64_t conv_w, uint64_t conv_state,
    uint32_t n_tok, uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint32_t conv_kernel, float eps, uint64_t batch_slots, uint64_t batch_state_stride,
    uint64_t q_out, uint64_t k_out, uint64_t v_out
);
int32_t loopy_cuda_qwen4_gdn_conv1d_silu_l2norm_pp(
    uint64_t stream, uint64_t qkv_in, uint32_t qkv_stride, uint64_t conv_w, uint64_t conv_state,
    uint32_t n_tok, uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint32_t conv_kernel, float eps, uint64_t batch_slots, uint64_t batch_state_stride,
    uint64_t q_out, uint64_t k_out, uint64_t v_out, uint64_t conv_state_mid
);
int32_t loopy_cuda_qwen4_gdn_conv1d_silu_l2norm_pp2(
    uint64_t stream, uint64_t qkv_in, uint32_t qkv_stride, uint64_t conv_w, uint64_t conv_state,
    uint32_t n_tok, uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint32_t conv_kernel, float eps, uint64_t batch_slots, uint64_t batch_state_stride,
    uint64_t q_out, uint64_t k_out, uint64_t v_out, uint64_t conv_state_mid, uint64_t conv_state_mid1
);
int32_t loopy_cuda_qwen4_gdn_conv1d_ba_ntok_pp2(
    uint64_t stream, uint64_t qkv_in, uint32_t qkv_stride, uint64_t conv_w, uint64_t conv_state,
    uint32_t n_tok, uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint32_t conv_kernel, float eps, uint64_t q_out, uint64_t k_out, uint64_t v_out,
    uint64_t ba_w, uint32_t n_ba_rows, uint32_t n_cols, uint64_t x,
    uint64_t dt_bias, uint64_t ssm_a, uint64_t beta_out, uint64_t g_out,
    uint64_t conv_state_mid, uint64_t conv_state_mid1
);
int32_t loopy_cuda_qwen4_gdn_conv1d_ba_ntok_dst(
    uint64_t stream, uint64_t qkv_in, uint32_t qkv_stride, uint64_t conv_w, uint64_t conv_state,
    uint32_t n_tok, uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint32_t conv_kernel, float eps, uint64_t q_out, uint64_t k_out, uint64_t v_out,
    uint64_t ba_w, uint32_t n_ba_rows, uint32_t n_cols, uint64_t x,
    uint64_t dt_bias, uint64_t ssm_a, uint64_t beta_out, uint64_t g_out,
    uint64_t conv_state_dst
);
int32_t loopy_cuda_qwen4_gdn_conv1d_ba_batched(
    uint64_t stream, uint64_t qkv_in, uint32_t qkv_stride, uint64_t conv_w, uint64_t conv_state,
    uint64_t batch_slots, uint64_t batch_state_stride, uint32_t n_tok,
    uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint32_t conv_kernel, float eps, uint64_t q_out, uint64_t k_out, uint64_t v_out,
    uint64_t ba_w, uint32_t n_ba_rows, uint32_t n_cols, uint64_t x,
    uint64_t dt_bias, uint64_t ssm_a, uint64_t beta_out, uint64_t g_out
);
int32_t loopy_cuda_qwen4_gdn_wy_prefill(
    uint64_t stream, uint64_t q, uint64_t k, uint64_t v, uint64_t g, uint64_t beta, uint64_t ssm_state,
    uint32_t n_tok, uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim, uint64_t out
);
int32_t loopy_cuda_qwen4_gdn_recurrence(
    uint64_t stream, uint64_t q, uint64_t k, uint64_t v, uint64_t g, uint64_t beta, uint64_t ssm_state,
    uint32_t n_tok, uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint64_t batch_slots, uint64_t batch_state_stride, uint64_t out
);
int32_t loopy_cuda_qwen4_gdn_recurrence_gated(
    uint64_t stream, uint64_t q, uint64_t k, uint64_t v, uint64_t g, uint64_t beta, uint64_t ssm_state,
    uint32_t n_tok, uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint64_t batch_slots, uint64_t batch_state_stride, uint64_t out,
    uint64_t z, uint32_t z_stride, uint32_t z_offset, uint64_t ssm_norm, float eps, uint64_t gdn_done
);
int32_t loopy_cuda_qwen4_gdn_recurrence_gated_pp(
    uint64_t stream, uint64_t q, uint64_t k, uint64_t v, uint64_t g, uint64_t beta, uint64_t ssm_state,
    uint32_t n_tok, uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint64_t batch_slots, uint64_t batch_state_stride, uint64_t out,
    uint64_t z, uint32_t z_stride, uint32_t z_offset, uint64_t ssm_norm, float eps, uint64_t gdn_done,
    uint64_t ssm_state_mid
);
int32_t loopy_cuda_qwen4_gdn_recurrence_gated_pp2(
    uint64_t stream, uint64_t q, uint64_t k, uint64_t v, uint64_t g, uint64_t beta, uint64_t ssm_state,
    uint32_t n_tok, uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint64_t batch_slots, uint64_t batch_state_stride, uint64_t out,
    uint64_t z, uint32_t z_stride, uint32_t z_offset, uint64_t ssm_norm, float eps, uint64_t gdn_done,
    uint64_t ssm_state_mid, uint64_t ssm_state_mid1
);
int32_t loopy_cuda_qwen4_gdn_recurrence_gated_dst(
    uint64_t stream, uint64_t q, uint64_t k, uint64_t v, uint64_t g, uint64_t beta, uint64_t ssm_state,
    uint32_t n_tok, uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint64_t batch_slots, uint64_t batch_state_stride, uint64_t out,
    uint64_t z, uint32_t z_stride, uint32_t z_offset, uint64_t ssm_norm, float eps, uint64_t gdn_done,
    uint64_t ssm_state_dst
);
int32_t loopy_cuda_qwen4_gdn_sigmoid_gated_rmsnorm(
    uint64_t stream, uint64_t out, uint64_t z, uint32_t z_stride, uint32_t z_offset, uint64_t ssm_norm,
    uint32_t n_tok, uint32_t h_v, uint32_t head_v_dim, float eps, uint64_t dst
);
int32_t loopy_cuda_qwen4_qsa_qknorm_rope_kvwrite(
    uint64_t stream, uint64_t q_full, uint64_t k, uint64_t v, uint64_t q_norm, uint64_t k_norm,
    uint64_t kv_k, uint64_t kv_v, uint32_t n_tok, uint32_t n_heads, uint32_t n_kv,
    uint32_t head_dim, uint32_t rope_dim, float rope_theta, float eps,
    uint32_t imm_start_pos, uint64_t state, int32_t indirect_pos,
    uint64_t batch_pos, uint64_t batch_k_offsets, uint64_t batch_v_offsets,
    uint64_t q_out, uint64_t gate_out
);
int32_t loopy_cuda_qwen4_qsa_qknorm_rope_kvwrite_packed(
    uint64_t stream, uint64_t q_full, uint64_t k, uint64_t v, uint64_t q_norm, uint64_t k_norm,
    uint64_t kv_k, uint64_t kv_v, uint32_t n_tok, uint32_t n_heads, uint32_t n_kv,
    uint32_t head_dim, uint32_t rope_dim, float rope_theta, float eps,
    uint32_t imm_start_pos, uint64_t state, int32_t indirect_pos,
    uint64_t batch_pos, uint64_t batch_k_offsets, uint64_t batch_v_offsets,
    uint64_t q_out, uint64_t gate_out, uint32_t qkv_stride
);
int32_t loopy_cuda_qwen4_qsa_sigmoid_gate(
    uint64_t stream, uint64_t attn_out, uint64_t gate, uint32_t count
);
int32_t loopy_cuda_qwen4_qsa_indexer_update_pool(
    uint64_t stream, uint64_t k_raw_in, uint64_t indexer_k_norm, uint64_t k_raw_cache, uint64_t k_pool_cache,
    uint32_t n_tok, uint32_t indexer_head_dim, uint32_t kpool, uint32_t rope_dim, float rope_theta, float eps,
    uint32_t imm_start_pos, uint64_t state, int32_t indirect_pos,
    uint64_t batch_pos, uint64_t batch_slots, uint64_t kraw_slot_stride, uint64_t kpool_slot_stride
);
int32_t loopy_cuda_qwen4_qsa_indexer_topk_and_attn(
    uint64_t stream, uint64_t q_idx_in, uint64_t indexer_q_norm, uint64_t k_pool_cache,
    uint64_t q_attn, uint64_t kv_k, uint64_t kv_v,
    uint32_t n_tok, uint32_t n_heads, uint32_t n_kv, uint32_t head_dim,
    uint32_t indexer_n_heads, uint32_t indexer_head_dim, uint32_t kpool, uint32_t indexer_top_k,
    uint32_t rope_dim, float rope_theta, float eps, float attn_scale,
    uint32_t imm_start_pos, uint64_t state, int32_t indirect_pos,
    uint64_t batch_pos, uint64_t batch_k_offsets, uint64_t batch_v_offsets,
    uint64_t batch_slots, uint64_t kpool_slot_stride,
    uint32_t max_blocks, uint64_t block_scores_scratch, uint64_t top_blocks_scratch, uint64_t attn_out
);
int32_t loopy_cuda_qwen4_qsa_indexer_topk_and_attn_gated(
    uint64_t stream, uint64_t q_idx_in, uint64_t indexer_q_norm, uint64_t k_pool_cache,
    uint64_t q_attn, uint64_t kv_k, uint64_t kv_v,
    uint32_t n_tok, uint32_t n_heads, uint32_t n_kv, uint32_t head_dim,
    uint32_t indexer_n_heads, uint32_t indexer_head_dim, uint32_t kpool, uint32_t indexer_top_k,
    uint32_t rope_dim, float rope_theta, float eps, float attn_scale,
    uint32_t imm_start_pos, uint64_t state, int32_t indirect_pos,
    uint64_t batch_pos, uint64_t batch_k_offsets, uint64_t batch_v_offsets,
    uint64_t batch_slots, uint64_t kpool_slot_stride,
    uint32_t max_blocks, uint64_t block_scores_scratch, uint64_t top_blocks_scratch, uint64_t attn_out,
    uint64_t gate
);
int32_t loopy_cuda_qwen4_qsa_dense_attn_gqa8_gated(
    uint64_t stream, uint64_t q_attn, uint64_t kv_k, uint64_t kv_v,
    uint32_t n_tok, uint32_t n_heads, uint32_t n_kv, uint32_t head_dim, uint32_t n_splits,
    float attn_scale, uint32_t imm_start_pos, uint64_t state, int32_t indirect_pos, int32_t tree3_mode,
    uint64_t batch_pos, uint64_t batch_k_offsets, uint64_t batch_v_offsets,
    uint64_t attn_out, uint64_t gate
);
int32_t loopy_cuda_qwen4_draft_head_q8_0_top2(
    uint64_t stream, uint64_t w_qs, uint64_t w_scales, uint32_t n_base, uint32_t n_cols,
    uint64_t x, uint64_t extra_ids, uint64_t n_extra_ptr,
    uint64_t partial_top2, uint64_t out_top2, uint64_t state, uint64_t tok_window
);
int32_t loopy_cuda_qwen4_ple_dilated_conv1d_add_tree3(
    uint64_t stream, uint64_t normed, uint64_t gated, uint64_t conv_w_f16,
    uint64_t ple_conv_state_in, uint64_t ple_conv_state_mid, uint64_t ple_conv_state_a, uint64_t ple_conv_state_b,
    uint32_t channels, uint32_t conv_kernel, uint32_t dilation, uint64_t res_hc
);
int32_t loopy_cuda_qwen4_gdn_conv1d_ba_tree3(
    uint64_t stream, uint64_t qkv_in, uint32_t qkv_stride, uint64_t conv_w,
    uint64_t conv_state_in, uint64_t conv_state_mid, uint64_t conv_state_a, uint64_t conv_state_b,
    uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint32_t conv_kernel, float eps, uint64_t q_out, uint64_t k_out, uint64_t v_out,
    uint64_t ba_w, uint32_t n_ba_rows, uint32_t n_cols, uint64_t x,
    uint64_t dt_bias, uint64_t ssm_a, uint64_t beta_out, uint64_t g_out
);
int32_t loopy_cuda_qwen4_gdn_recurrence_k128_tree3(
    uint64_t stream, uint64_t q, uint64_t k, uint64_t v, uint64_t g, uint64_t beta,
    uint64_t ssm_state_in, uint64_t ssm_state_mid, uint64_t ssm_state_a, uint64_t ssm_state_b,
    uint32_t h_k, uint32_t h_v, uint32_t head_v_dim, uint64_t out,
    uint64_t z, uint32_t z_stride, uint32_t z_offset,
    uint64_t ssm_norm, float eps, uint64_t gdn_done
);
int32_t loopy_cuda_qwen4_qsa_tree3_commit_kv(
    uint64_t stream, uint64_t descs, uint32_t n_layers,
    uint32_t n_kv, uint32_t head_dim, uint32_t value_dim,
    uint32_t idx_head_dim, uint32_t kpool, uint32_t rope_dim, float rope_theta, float eps,
    uint32_t imm_base_pos, uint64_t state, int32_t indirect_pos,
    uint64_t branch_choice_ptr, uint32_t imm_branch_choice
);
int32_t loopy_cuda_qwen4_cond_k1_init(
    uint64_t stream, uint64_t cond_state, uint64_t step_state, uint64_t tok_ids, uint64_t mtp_tok_ids,
    uint64_t cond_while, uint64_t cond_refresh, uint64_t cond_parity
);
int32_t loopy_cuda_qwen4_cond_k1_prep_verify(
    uint64_t stream, uint64_t cond_state, uint64_t step_state, uint64_t tok_ids
);
int32_t loopy_cuda_qwen4_cond_k1_commit_step(
    uint64_t stream, uint64_t cond_state, uint64_t step_state, uint64_t tok_ids, uint64_t mtp_tok_ids,
    uint64_t out_tokens, uint64_t mtp_h_saved, uint64_t mtp_h_draft, uint32_t hc_dim,
    uint64_t cond_while, uint64_t cond_refresh, uint64_t cond_parity
);
int32_t loopy_cuda_qwen4_cond_adaptive_init(
    uint64_t stream, uint64_t cond_state, uint64_t step_state, uint64_t tok_ids, uint64_t mtp_tok_ids,
    uint64_t cond_while, uint64_t cond_refresh
);
int32_t loopy_cuda_qwen4_cond_adaptive_prep_verify(
    uint64_t stream, uint64_t cond_state, uint64_t draft_top2, uint64_t step_state, uint64_t tok_ids,
    uint64_t cond_verify_case
);
int32_t loopy_cuda_qwen4_cond_adaptive_prep_k2_verify(
    uint64_t stream, uint64_t cond_state, uint64_t step_state, uint64_t tok_ids
);
int32_t loopy_cuda_qwen4_cond_adaptive_commit_step(
    uint64_t stream, uint64_t cond_state, uint64_t step_state, uint64_t commit_step_state,
    uint64_t tok_ids, uint64_t mtp_tok_ids, uint64_t out_tokens,
    uint64_t mtp_h_saved, uint64_t mtp_h_draft, uint64_t ple_hist, uint64_t branch_choice_dev,
    uint32_t hc_dim, uint64_t cond_while, uint64_t cond_refresh
);
int32_t loopy_cuda_qwen4_cond_k2_init(
    uint64_t stream, uint64_t cond_state, uint64_t step_state, uint64_t tok_ids, uint64_t mtp_tok_ids
);
int32_t loopy_cuda_qwen4_cond_k2_check_p1(
    uint64_t stream, uint64_t cond_state, uint64_t step_state, uint64_t probs, uint64_t cond_run_d2
);
int32_t loopy_cuda_qwen4_cond_k2_prep_verify(
    uint64_t stream, uint64_t cond_state, uint64_t step_state, uint64_t tok_ids, uint64_t probs,
    uint64_t cond_use_k2
);
int32_t loopy_cuda_qwen4_cond_k2_finish(
    uint64_t stream, uint64_t cond_state, uint64_t out_tokens
);
int32_t loopy_cuda_qwen4_draft_head_q8_0_fused(
    uint64_t stream, uint64_t w_qs, uint64_t w_scales, uint32_t n_base, uint32_t n_cols,
    uint64_t x, uint64_t extra_ids, uint64_t n_extra_ptr,
    uint64_t partial_vals, uint64_t partial_idxs, uint64_t partial_sums, uint64_t done_counter,
    uint64_t out_tokens, uint64_t state, uint64_t probs, uint64_t tok_window
);
int32_t loopy_cuda_qwen4_router_softmax_topk(
    uint64_t stream, uint64_t logits, uint32_t n_tok, uint32_t n_experts, uint32_t top_k,
    uint64_t topk_experts, uint64_t topk_weights
);
int32_t loopy_cuda_qwen4_mtp_eh_concat(
    uint64_t stream, uint64_t embd, uint64_t h_nextn, uint64_t enorm_w, uint64_t hnorm_w,
    uint32_t n_tok, uint32_t hc, uint32_t d, float eps, uint64_t out_concat
);
int32_t loopy_cuda_qwen4_repack_q8_0_to_q4_0(
    uint64_t stream, uint64_t q8_qs, uint64_t q8_scales,
    uint32_t n_rows, uint32_t n_cols, uint64_t q4_qs, uint64_t q4_scales
);
int32_t loopy_cuda_qwen4_draft_head_q4_0(
    uint64_t stream, uint64_t q4_qs, uint64_t q4_scales,
    uint64_t q8_qs, uint64_t q8_scales, uint32_t n_base, uint32_t n_cols,
    uint64_t x, uint64_t extra_ids, uint64_t n_extra_ptr,
    uint64_t partial_vals, uint64_t partial_idxs, uint64_t partial_sums, uint64_t done_counter,
    uint64_t out_tokens, uint64_t state, uint64_t probs, uint64_t tok_window
);
int32_t loopy_cuda_qwen4_repack_q8_0_to_q5_0(
    uint64_t stream, uint64_t q8_qs, uint64_t q8_scales,
    uint32_t n_rows, uint32_t n_cols, uint64_t q5_qs, uint64_t q5_qh, uint64_t q5_scales
);
int32_t loopy_cuda_qwen4_draft_head_q5_0(
    uint64_t stream, uint64_t q5_qs, uint64_t q5_qh, uint64_t q5_scales,
    uint64_t q8_qs, uint64_t q8_scales, uint32_t n_base, uint32_t n_cols,
    uint64_t x, uint64_t extra_ids, uint64_t n_extra_ptr,
    uint64_t partial_vals, uint64_t partial_idxs, uint64_t partial_sums, uint64_t done_counter,
    uint64_t out_tokens, uint64_t state, uint64_t probs, uint64_t tok_window
);
int32_t loopy_cuda_qwen4_hc_mega_q8_0(
    uint64_t stream, uint64_t res_hc, uint64_t block_out, uint64_t in_inject, uint64_t norm_w,
    uint64_t down_qs, uint64_t down_scales, uint32_t down_rows, uint32_t lo_stride,
    uint64_t up_qs, uint64_t up_scales,
    uint64_t lo_inject, uint64_t out_inject, uint64_t xn, uint64_t cur_out,
    uint32_t n_tok, uint32_t hc, uint32_t d, uint32_t hc_lr, float eps, uint32_t fuse_post,
    uint64_t router_w, uint32_t n_experts, uint32_t top_k,
    uint64_t router_logits, uint64_t topk_experts, uint64_t topk_weights,
    uint32_t grid_mult
);
int32_t loopy_cuda_qwen4_hc_postnorm_down_q8_0(
    uint64_t stream, uint64_t res_hc_in, uint64_t res_hc_out,
    uint64_t block_out, uint64_t in_inject, uint64_t norm_w,
    uint64_t w_qs, uint64_t w_scales, uint32_t n_rows, uint32_t n_tok,
    uint32_t hc, uint32_t d, float eps, uint32_t fuse_post,
    uint64_t hc_xn, uint64_t out, uint32_t mode
);
int32_t loopy_cuda_qwen4_draft_head_prune4(
    uint64_t stream, uint64_t w_qs, uint64_t w_scales, uint64_t w_hi, uint64_t w_r_norm,
    uint32_t n_base, uint32_t n_rows_total, uint32_t n_cols,
    uint64_t x, uint64_t extra_ids, uint64_t n_extra_ptr,
    uint64_t x_norm_tmp, uint64_t lb_u32_tmp,
    uint64_t partial_vals, uint64_t partial_idxs, uint64_t partial_sums, uint64_t done_counter,
    uint64_t out_tokens, uint64_t state, uint64_t probs, uint64_t tok_window
);
int32_t loopy_cuda_qwen4_hc_down_up_q8_0_ntok(
    uint64_t stream,
    uint64_t down_qs, uint64_t down_scales, uint32_t down_rows,
    uint64_t up_qs, uint64_t up_scales,
    uint32_t hc, uint32_t d, uint32_t hc_lr,
    uint32_t n_tok, uint64_t xn, uint64_t lo_tmp, uint64_t inject_out, uint64_t cur_out
);

#ifdef __cplusplus
}
#endif
