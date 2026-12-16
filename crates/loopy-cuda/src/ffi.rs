#![allow(non_camel_case_types)]

use std::ffi::CStr;

use crate::error::{CudaError, Result};

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LoopyCudaDeviceInfo {
    pub device_id: i32,
    pub major: i32,
    pub minor: i32,
    pub sm_count: i32,
    pub memory_clock_khz: i32,
    pub memory_bus_width_bits: i32,
    pub total_global_mem_bytes: u64,
    pub l2_cache_bytes: u64,
    pub name: [libc::c_char; 256],
}

impl Default for LoopyCudaDeviceInfo {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct LoopyCudaPackedQ4View {
    pub qs_ptr: u64,
    pub scales_ptr: u64,
    pub n_rows: u32,
    pub n_cols: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Qwen4DraftTop2 {
    pub tok0: u32,
    pub tok1: u32,
    pub p0: f32,
    pub p1: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qwen4QsaCommitDesc {
    pub kv_k: u64,
    pub kv_v: u64,
    pub k_raw: u64,
    pub k_pool: u64,
    pub idx_k_norm: u64,
}

pub const QWEN4_DRAFT_TOP2_PARTIAL_BYTES: usize = 2048 * 32;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4CondLoopState {
    pub cur_tok: u32,
    pub cur_pos: u32,
    pub parity: u32,
    pub has_pending_refresh: u32,
    pub pending_refresh_tok: u32,
    pub steps_done: u32,
    pub max_steps: u32,
    pub max_emit: u32,
    pub emitted_len: u32,
    pub committed_len: u32,
    pub drafted_total: u32,
    pub accepted_total: u32,
    pub stopped: u32,
    pub stop_token: u32,
    pub n_stop_tokens: u32,
    pub _pad: u32,
    pub stop_tokens: [u32; 8],
    pub emitted_tokens: [u32; 64],
    pub committed_tokens: [u32; 64],
}

impl Default for Qwen4CondLoopState {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen4CondAdaptiveState {
    pub cur_tok: u32,
    pub cur_pos: u32,
    pub active_bank: u32,
    pub has_pending_refresh: u32,
    pub pending_refresh_tok: u32,
    pub steps_done: u32,
    pub max_steps: u32,
    pub max_emit: u32,
    pub emitted_len: u32,
    pub committed_len: u32,
    pub drafted_total: u32,
    pub accepted_total: u32,
    pub stopped: u32,
    pub stop_token: u32,
    pub n_stop_tokens: u32,
    pub last_mode: u32,
    pub k2_pending_commit: u32,
    pub k2_n_keep: u32,
    pub k2_accepted: u32,
    pub k2_start_pos: u32,
    pub k2_d1: u32,
    pub k2_d2: u32,
    pub max_pos_in_bucket: u32,
    pub allow_tree3: u32,
    pub allow_k2: u32,
    pub mtp_accept_ema: f32,
    pub min_p_k1: f32,
    pub min_p_tree2: f32,
    pub min_p_multi: f32,
    pub min_ema_multi: f32,
    pub stop_tokens: [u32; 8],
    pub emitted_tokens: [u32; 64],
    pub committed_tokens: [u32; 64],
}

impl Default for Qwen4CondAdaptiveState {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen4CondK2State {
    pub cur_tok: u32,
    pub start_pos: u32,
    pub start_mtp_pos: u32,
    pub has_refresh: u32,
    pub refresh_tok: u32,
    pub refresh_tok2: u32,
    pub p1_min: f32,
    pub p2_min: f32,
    pub did_k2: u32,
    pub d1: u32,
    pub d2: u32,
    pub p1: f32,
    pub p2: f32,
    pub verify_tokens: [u32; 3],
}

impl Default for Qwen4CondK2State {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct LoopyCudaPackedQ6KView {
    pub ql_ptr: u64,
    pub qh_ptr: u64,
    pub scales_ptr: u64,
    pub d_ptr: u64,
    pub n_rows: u32,
    pub n_cols: u32,
}

/// Persistent device-side step state matching `struct DeviceStepState` in `kernels/common.cuh`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DeviceStepState {
    pub cur_tok: u32,
    pub cur_pos: u32,
    pub out_tok: u32,
    pub chain_len: u32,
    pub chain_tokens: [u32; 64],
}

impl Default for DeviceStepState {
    fn default() -> Self {
        Self {
            cur_tok: 0,
            cur_pos: 0,
            out_tok: 0,
            chain_len: 0,
            chain_tokens: [0u32; 64],
        }
    }
}

/// GPU-built expert grouping plan matching `struct MoeVerifyPlan` in `kernels/common.cuh`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CudaMoeVerifyPlan {
    pub n_active_experts: i32,
    pub total_pairs: i32,
    pub active_expert_ids: [i32; 128],
    pub expert_offsets: [i32; 129],
    pub pair_token_idx: [i32; 16384],
    pub pair_slot_idx: [i32; 16384],
    pub pair_weights: [f32; 16384],
}

#[inline]
pub fn check_cuda(err: i32) -> Result<()> {
    if err == 0 {
        return Ok(());
    }
    let msg = unsafe {
        let ptr = loopy_cuda_error_string(err);
        if ptr.is_null() {
            format!("unknown CUDA error code {err}")
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    };
    Err(CudaError::Runtime {
        code: err,
        message: msg,
    })
}

extern "C" {
    pub fn loopy_cuda_device_count(out_count: *mut i32) -> i32;
    pub fn loopy_cuda_device_info(device_id: i32, out_info: *mut LoopyCudaDeviceInfo) -> i32;
    pub fn loopy_cuda_set_device(device_id: i32) -> i32;
    pub fn loopy_cuda_device_synchronize() -> i32;
    pub fn loopy_cuda_profiler_start() -> i32;
    pub fn loopy_cuda_profiler_stop() -> i32;
    pub fn loopy_cuda_error_string(err: i32) -> *const libc::c_char;

    pub fn loopy_cuda_stream_create(out_stream: *mut u64) -> i32;
    pub fn loopy_cuda_stream_destroy(stream: u64) -> i32;
    pub fn loopy_cuda_stream_synchronize(stream: u64) -> i32;
    pub fn loopy_cuda_ctx_set_l2_persist_limit(bytes: u64, applied_bytes_out: *mut u64) -> i32;
    pub fn loopy_cuda_stream_set_l2_persist(
        stream: u64,
        base_ptr: u64,
        num_bytes: u64,
        hit_ratio: f32,
    ) -> i32;

    pub fn loopy_cuda_event_create(out_event: *mut u64) -> i32;
    pub fn loopy_cuda_event_destroy(event: u64) -> i32;
    pub fn loopy_cuda_event_record(event: u64, stream: u64) -> i32;
    pub fn loopy_cuda_stream_wait_event(stream: u64, event: u64) -> i32;
    pub fn loopy_cuda_event_synchronize(event: u64) -> i32;
    pub fn loopy_cuda_event_elapsed_ms(start_event: u64, end_event: u64, out_ms: *mut f32) -> i32;

    pub fn loopy_cuda_malloc(bytes: u64, out_ptr: *mut u64) -> i32;
    pub fn loopy_cuda_free(ptr: u64) -> i32;
    pub fn loopy_cuda_malloc_host(bytes: u64, out_ptr: *mut u64) -> i32;
    pub fn loopy_cuda_free_host(ptr: u64) -> i32;

    pub fn loopy_cuda_memcpy_h2d(dst: u64, src: *const libc::c_void, bytes: u64, stream: u64) -> i32;
    pub fn loopy_cuda_memcpy_d2h(dst: *mut libc::c_void, src: u64, bytes: u64, stream: u64) -> i32;
    pub fn loopy_cuda_memcpy_d2d(dst: u64, src: u64, bytes: u64, stream: u64) -> i32;
    pub fn loopy_cuda_memset_async(dst: u64, val: i32, bytes: u64, stream: u64) -> i32;

    pub fn loopy_cuda_graph_begin_capture(stream: u64) -> i32;
    pub fn loopy_cuda_graph_end_capture_instantiate(stream: u64, out_graph_exec: *mut u64) -> i32;
    pub fn loopy_cuda_graph_launch(graph_exec: u64, stream: u64) -> i32;
    pub fn loopy_cuda_graph_destroy(graph_exec: u64) -> i32;
    pub fn loopy_cuda_graph_create(out_graph: *mut u64) -> i32;
    pub fn loopy_cuda_graph_destroy_raw(graph: u64) -> i32;
    pub fn loopy_cuda_graph_end_capture_raw(stream: u64, out_graph: *mut u64) -> i32;
    pub fn loopy_cuda_graph_instantiate(graph: u64, out_graph_exec: *mut u64) -> i32;
    pub fn loopy_cuda_graph_add_child_node(
        graph: u64, child_graph: u64, deps: *const u64, n_deps: u32, out_node: *mut u64,
    ) -> i32;
    pub fn loopy_cuda_graph_cond_handle_create(
        graph: u64, default_val: u32, flags: u32, out_handle: *mut u64,
    ) -> i32;
    pub fn loopy_cuda_graph_add_cond_node(
        graph: u64, cond_handle: u64, cond_type: i32, n_bodies: u32,
        deps: *const u64, n_deps: u32, out_node: *mut u64, out_body_graphs: *mut u64,
    ) -> i32;

    pub fn loopy_cuda_repack_q4_0(
        stream: u64, raw_src: u64, dst_qs: u64, dst_scales: u64,
        n_rows: u32, n_blocks: u32, dst_row_offset: u32,
    ) -> i32;
    pub fn loopy_cuda_repack_q6_k(
        stream: u64, raw_src: u64,
        dst_ql: u64, dst_qh: u64, dst_scales: u64, dst_d: u64,
        n_rows: u32, n_blocks: u32,
    ) -> i32;
    pub fn loopy_cuda_repack_q8_0_to_q4_0(
        stream: u64, raw_q8: u64, dst_qs: u64, dst_scales: u64,
        n_rows: u32, n_blocks: u32,
    ) -> i32;
    pub fn loopy_cuda_repack_f32_to_f16(
        stream: u64, src: u64, dst: u64, count: u32,
    ) -> i32;

    pub fn loopy_cuda_embed_q6k(
        stream: u64, embd: LoopyCudaPackedQ6KView, tok_ids_ptr: u64, n_tok: u32,
        state_ptr: u64, imm_tok_id: u32, indirect: i32, scale: f32, out_ptr: u64,
    ) -> i32;
    pub fn loopy_cuda_embed_raw(
        stream: u64, qtype: i32, raw_embd: u64, vocab_size: u32, d: u32,
        tok_ids_ptr: u64, n_tok: u32, state_ptr: u64, indirect: i32, scale: f32, out_ptr: u64,
    ) -> i32;
    pub fn loopy_cuda_fused_rmsnorm_qkv_q4(
        stream: u64, inp_l: u64, attn_norm: u64, eps: f32,
        w_qkv: LoopyCudaPackedQ4View, q_dim: u32, k_dim: u32, v_dim: u32,
        q_out: u64, k_out: u64, v_out: u64,
    ) -> i32;
    pub fn loopy_cuda_gemv_q4(
        stream: u64, w: LoopyCudaPackedQ4View, x: u64, out: u64,
    ) -> i32;
    pub fn loopy_cuda_gemv_raw(
        stream: u64, qtype: i32, data: u64, rows: u32, cols: u32, x: u64, out: u64,
    ) -> i32;
    pub fn loopy_cuda_rms_norm(
        stream: u64, x: u64, weight: u64, d: u32, n_tok: u32, eps: f32, out: u64,
    ) -> i32;
    pub fn loopy_cuda_fused_post_attn_prep(
        stream: u64, attn_proj_out: u64, inp_l: u64,
        post_attn_norm: u64, ffn_norm: u64, pre_ffw_norm_2: u64, gate_inp_scale: u64,
        d: u32, n_tok: u32, eps: f32, is_moe: i32,
        attn_out: u64, ffn_in: u64, x_moe: u64, tmp_router: u64,
    ) -> i32;
    pub fn loopy_cuda_router_f16(
        stream: u64, gate_inp_f16: u64, down_exps_scale: u64, tmp_router: u64,
        n_experts: u32, top_k: u32, d: u32, n_tok: u32,
        router_logits: u64, topk_experts: u64, topk_weights: u64,
    ) -> i32;
    pub fn loopy_cuda_router_raw(
        stream: u64, qtype: i32, gate_inp_raw: u64, down_exps_scale: u64, tmp_router: u64,
        n_experts: u32, top_k: u32, d: u32, n_tok: u32,
        router_logits: u64, topk_experts: u64, topk_weights: u64,
    ) -> i32;
    pub fn loopy_cuda_fused_shared_moe_gu_q4(
        stream: u64, ffn_in: u64, x_moe: u64, shared_gu: LoopyCudaPackedQ4View,
        ff: u32, moe_g_qs: u64, moe_g_sc: u64, moe_u_qs: u64, moe_u_sc: u64,
        moe_ff: u32, d: u32, top_k: u32, topk_experts: u64,
        mlp_inter: u64, moe_inter: u64,
    ) -> i32;
    pub fn loopy_cuda_dense_gu_q4(
        stream: u64, x: u64, gate: LoopyCudaPackedQ4View, up: LoopyCudaPackedQ4View,
        ff: u32, d: u32, out: u64,
    ) -> i32;
    pub fn loopy_cuda_fused_shared_moe_down_q4(
        stream: u64, mlp_inter: u64, moe_inter: u64, shared_down: LoopyCudaPackedQ4View,
        moe_d_qs: u64, moe_d_sc: u64, d: u32, ff: u32, moe_ff: u32, top_k: u32,
        topk_experts: u64, topk_weights: u64, mlp_down: u64, moe_acc: u64,
    ) -> i32;
    pub fn loopy_cuda_fused_post_ffn_combine(
        stream: u64, mlp_down: u64, moe_acc: u64, attn_out: u64,
        p1: u64, p2: u64, p_final: u64,
        d: u32, n_tok: u32, eps: f32, layer_output_scale: f32, is_moe: i32, inp_l: u64,
    ) -> i32;
    pub fn loopy_cuda_mul_gelu_tanh(stream: u64, gate: u64, up: u64, count: u32) -> i32;
    pub fn loopy_cuda_moe_raw_single_token(
        stream: u64, gu_qtype: i32, dn_qtype: i32,
        gate_raw: u64, up_raw: u64, is_fused_gu: i32, down_raw: u64,
        x_moe: u64, d: u32, moe_ff: u32, top_k: u32,
        topk_experts: u64, topk_weights: u64, moe_inter: u64, moe_acc: u64,
    ) -> i32;

    pub fn loopy_cuda_qk_v_norm_rope_kv_write(
        stream: u64, q: u64, k: u64, v: u64,
        q_norm: u64, k_norm: u64, rope_freqs: u64, kv_k: u64, kv_v: u64,
        n_heads: u32, n_kv: u32, hd: u32, vd: u32, rope_dim: u32,
        rope_theta: f32, eps: f32, k_eq_v: i32, skip_kv_write: i32,
        swa_cap: u32, kv_layer_cap: u32, n_tok: u32, imm_start_pos: u32,
        state_ptr: u64, indirect_pos: i32,
        batch_pos: u64, batch_k_offsets: u64, batch_v_offsets: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_set_ntok_exact(on: i32) -> i32;
    pub fn loopy_cuda_qwen4_set_batch_x16(on: i32) -> i32;
    pub fn loopy_cuda_qwen4_set_px_override(flags: i32) -> i32;
    pub fn loopy_cuda_flash_decoding_splitk(
        stream: u64, q: u64, kv_k: u64, kv_v: u64,
        n_heads: u32, n_kv: u32, hd: u32, vd: u32,
        attn_scale: f32, softcap: f32, swa_window: u32, swa_cap: u32,
        n_splits: u32, n_tok: u32, imm_pos: u32, state_ptr: u64,
        indirect_pos: i32, kv_len_clamp: u32,
        batch_pos: u64, batch_k_offsets: u64, batch_v_offsets: u64,
        partial_o: u64, partial_ml: u64, out: u64,
    ) -> i32;
    pub fn loopy_cuda_flash_decoding_splitk_wide(
        stream: u64, q: u64, kv_k: u64, kv_v: u64,
        n_heads: u32, n_kv: u32, hd: u32, vd: u32,
        attn_scale: f32, softcap: f32, swa_window: u32, swa_cap: u32,
        n_splits: u32, n_tok: u32, imm_pos: u32, state_ptr: u64,
        indirect_pos: i32, kv_len_clamp: u32,
        batch_pos: u64, batch_k_offsets: u64, batch_v_offsets: u64,
        partial_o: u64, partial_ml: u64, out: u64,
    ) -> i32;
    pub fn loopy_cuda_flash_decoding_splitk_gated(
        stream: u64, q: u64, kv_k: u64, kv_v: u64,
        n_heads: u32, n_kv: u32, hd: u32, vd: u32,
        attn_scale: f32, softcap: f32, swa_window: u32, swa_cap: u32,
        n_splits: u32, n_tok: u32, imm_pos: u32, state_ptr: u64,
        indirect_pos: i32, kv_len_clamp: u32,
        batch_pos: u64, batch_k_offsets: u64, batch_v_offsets: u64,
        partial_o: u64, partial_ml: u64, out: u64, gate: u64,
    ) -> i32;
    pub fn loopy_cuda_flash_decoding_splitk_wide_gated(
        stream: u64, q: u64, kv_k: u64, kv_v: u64,
        n_heads: u32, n_kv: u32, hd: u32, vd: u32,
        attn_scale: f32, softcap: f32, swa_window: u32, swa_cap: u32,
        n_splits: u32, n_tok: u32, imm_pos: u32, state_ptr: u64,
        indirect_pos: i32, kv_len_clamp: u32,
        batch_pos: u64, batch_k_offsets: u64, batch_v_offsets: u64,
        partial_o: u64, partial_ml: u64, out: u64, gate: u64,
    ) -> i32;
    pub fn loopy_cuda_flash_attention_prefill(
        stream: u64, q: u64, kv_k: u64, kv_v: u64,
        n_tok: u32, imm_start_pos: u32, state_ptr: u64, indirect_pos: i32,
        n_heads: u32, n_kv: u32, hd: u32, vd: u32, attn_scale: f32, softcap: f32,
        swa_window: u32, swa_cap: u32, k_slot_offset: u64, v_slot_offset: u64, out: u64,
    ) -> i32;

    pub fn loopy_cuda_gemm_q4(
        stream: u64, w: LoopyCudaPackedQ4View, x: u64, n_tok: u32,
        q_dim: u32, k_dim: u32, v_dim: u32, split_qkv: i32,
        out0: u64, out1: u64, out2: u64,
    ) -> i32;
    pub fn loopy_cuda_gemm_ntok_gate_up_geglu_q4(
        stream: u64, gate: LoopyCudaPackedQ4View, up: LoopyCudaPackedQ4View,
        x: u64, ff: u32, cols: u32, n_tok: u32, out: u64,
    ) -> i32;
    pub fn loopy_cuda_gemm_raw(
        stream: u64, qtype: i32, data: u64, rows: u32, cols: u32,
        x: u64, n_tok: u32, q_dim: u32, k_dim: u32, v_dim: u32,
        split_qkv: i32, out0: u64, out1: u64, out2: u64,
    ) -> i32;
    pub fn loopy_cuda_moe_grouped_q4_ntok(
        stream: u64, topk_experts: u64, topk_weights: u64,
        n_tok: u32, top_k: u32, n_experts: u32, d: u32, moe_ff: u32,
        x_moe: u64, moe_g_qs: u64, moe_g_sc: u64,
        moe_u_qs: u64, moe_u_sc: u64, moe_d_qs: u64, moe_d_sc: u64,
        plan_ptr: u64, moe_slot_inter: u64, moe_slot_out: u64, moe_acc: u64,
    ) -> i32;
    pub fn loopy_cuda_prefill_warmup(stream: u64) -> i32;

    pub fn loopy_cuda_lm_head_final_norm(
        stream: u64, inp_l: u64, output_norm: u64,
        d: u32, n_tok: u32, eps: f32, h_final: u64,
    ) -> i32;
    pub fn loopy_cuda_lm_head_q6k_argmax(
        stream: u64, lm_head: LoopyCudaPackedQ6KView, h_final: u64, n_tok: u32,
        partial_vals: u64, partial_idxs: u64, out_tokens: u64, state_ptr: u64, update_state: i32,
    ) -> i32;
    pub fn loopy_cuda_lm_head_raw_argmax(
        stream: u64, qtype: i32, data: u64, rows: u32, cols: u32,
        h_final: u64, n_tok: u32, partial_vals: u64, partial_idxs: u64,
        out_tokens: u64, state_ptr: u64, update_state: i32,
    ) -> i32;
    pub fn loopy_cuda_lm_head_q6k_logits(
        stream: u64, lm_head: LoopyCudaPackedQ6KView, h_final: u64,
        n_tok: u32, softcap: f32, logits: u64,
    ) -> i32;
    pub fn loopy_cuda_lm_head_raw_logits(
        stream: u64, qtype: i32, data: u64, rows: u32, cols: u32,
        h_final: u64, n_tok: u32, softcap: f32, logits: u64,
    ) -> i32;

    pub fn loopy_cuda_assistant_concat_embd_and_h(
        stream: u64, embd_qtype: i32, embd_raw: u64, embd_q4: LoopyCudaPackedQ4View,
        embd_is_packed_q4: i32, vocab_size: u32, d_out: u32, scale: f32,
        draft_tokens: u64, step: u32, h_prev: u64, xh: u64,
    ) -> i32;
    pub fn loopy_cuda_scale_add_res(
        stream: u64, a: u64, res: u64, scale: f32, count: u32, out: u64,
    ) -> i32;
    pub fn loopy_cuda_assistant_shortlist_argmax_conf(
        stream: u64, embd_qtype: i32, embd_raw: u64, embd_q4: LoopyCudaPackedQ4View,
        embd_is_packed_q4: i32, d: u32, shortlist_ids: u64, shortlist_len: u32,
        out_norm: u64, shortlist_logits: u64, step: u32, draft_tokens: u64, draft_probs: u64,
    ) -> i32;

    // Qwen4 quantized kernels (`qwen4_quant.cu`)
    pub fn loopy_cuda_repack_q8_0(
        stream: u64, raw_src: u64, dst_qs: u64, dst_scales: u64,
        n_rows: u32, n_blocks: u32, dst_row_offset: u32,
    ) -> i32;
    pub fn loopy_cuda_repack_q4_k(
        stream: u64, raw_src: u64, dst_qs: u64, dst_scales: u64, dst_dm: u64,
        n_rows: u32, n_blocks: u32, dst_row_offset: u32,
    ) -> i32;
    pub fn loopy_cuda_qwen4_quant_warmup(stream: u64) -> i32;
    pub fn loopy_cuda_embed_lookup_q8_0(
        stream: u64, embd_qs: u64, embd_scales: u64, vocab_size: u32, d: u32,
        tok_ids: u64, n_tok: u32, state_ptr: u64, imm_tok_id: u32, indirect: i32, out: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_embed_lookup_hc_init_q8_0(
        stream: u64, embd_qs: u64, embd_scales: u64, vocab_size: u32, d: u32,
        tok_ids: u64, n_tok: u32, state_ptr: u64, imm_tok_id: u32, indirect: i32, out: u64,
        hc_count: u32, res_hc: u64,
    ) -> i32;
    pub fn loopy_cuda_lm_head_q8_0_argmax(
        stream: u64, w_qs: u64, w_scales: u64, n_rows: u32, n_cols: u32,
        x: u64, n_tok: u32, partial_vals: u64, partial_idxs: u64,
        out_tokens: u64, state_ptr: u64, update_state: i32,
    ) -> i32;
    pub fn loopy_cuda_lm_head_q8_0_argmax_fused(
        stream: u64, w_qs: u64, w_scales: u64, n_rows: u32, n_cols: u32,
        x: u64, n_tok: u32, partial_vals: u64, partial_idxs: u64,
        out_tokens: u64, state_ptr: u64, update_state: i32, lmh_done: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_split_q8_0_bitplane4(
        stream: u64, w_qs: u64, w_scales: u64, n_rows: u32, n_cols: u32,
        w_hi_out: u64, r_norm_out: u64,
    ) -> i32;
    pub fn loopy_cuda_lm_head_q8_0_argmax_prune4(
        stream: u64, w_qs: u64, w_scales: u64, w_hi: u64, w_r_norm: u64,
        n_rows: u32, n_cols: u32, x: u64, n_tok: u32, seed_tok_ids: u64,
        x_norm_tmp: u64, lb_u32_tmp: u64, partial_vals: u64, partial_idxs: u64,
        out_tokens: u64, state_ptr: u64, update_state: i32, lmh_done: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_gdn_qkvg_ba_q8_0_f32(
        stream: u64, qkvg_qs: u64, qkvg_scales: u64, n_qkvg_rows: u32,
        ba_w_f32: u64, n_ba_rows: u32, n_cols: u32,
        x: u64, qkvg_out: u64, ba_out: u64,
    ) -> i32;
    pub fn loopy_cuda_lm_head_q8_0_logits(
        stream: u64, w_qs: u64, w_scales: u64, n_rows: u32, n_cols: u32,
        x: u64, n_tok: u32, logits: u64,
    ) -> i32;
    pub fn loopy_cuda_q8_0_gemm_packed(
        stream: u64, w_qs: u64, w_scales: u64, n_rows: u32, n_cols: u32,
        x: u64, n_tok: u32, out: u64,
    ) -> i32;
    pub fn loopy_cuda_q4_k_gemm_packed(
        stream: u64, w_qs: u64, w_scales: u64, w_dm: u64, n_rows: u32, n_cols: u32,
        x: u64, n_tok: u32, out: u64,
    ) -> i32;
    pub fn loopy_cuda_q6_k_gemm_packed(
        stream: u64, w: LoopyCudaPackedQ6KView, x: u64, n_tok: u32, out: u64,
    ) -> i32;
    pub fn loopy_cuda_bf16_gemm(
        stream: u64, w_bf16: u64, n_rows: u32, n_cols: u32, x: u64, n_tok: u32, out: u64,
    ) -> i32;
    pub fn loopy_cuda_f32_gemm(
        stream: u64, w_f32: u64, n_rows: u32, n_cols: u32, x: u64, n_tok: u32, out: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_moe_routed_forward(
        stream: u64, topk_experts: u64, topk_weights: u64,
        n_tok: u32, top_k: u32, n_experts: u32, d: u32, moe_ff: u32,
        x: u64,
        gate_qtype: i32, gate_p0: u64, gate_p1: u64, gate_p2: u64, gate_p3: u64,
        up_qtype: i32, up_p0: u64, up_p1: u64, up_p2: u64, up_p3: u64,
        down_qtype: i32, down_p0: u64, down_p1: u64, down_p2: u64, down_p3: u64,
        plan_buf: u64, slot_inter: u64, slot_out: u64, moe_out: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_moe_shexp_fused(
        stream: u64, topk_experts: u64, topk_weights: u64,
        n_tok: u32, top_k: u32, n_experts: u32, d: u32, moe_ff: u32,
        x: u64,
        gate_qtype: i32, gate_p0: u64, gate_p1: u64, gate_p2: u64, gate_p3: u64,
        up_qtype: i32, up_p0: u64, up_p1: u64, up_p2: u64, up_p3: u64,
        down_qtype: i32, down_p0: u64, down_p1: u64, down_p2: u64, down_p3: u64,
        sh_gate_inp: u64, sh_qtype: i32,
        sh_g_p0: u64, sh_g_p1: u64, sh_u_p0: u64, sh_u_p1: u64, sh_d_p0: u64, sh_d_p1: u64,
        shexp_ff: u32, slot_inter: u64, moe_out: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_moe_shexp_fused_d4(
        stream: u64, topk_experts: u64, topk_weights: u64,
        n_tok: u32, top_k: u32, n_experts: u32, d: u32, moe_ff: u32,
        x: u64,
        gate_qtype: i32, gate_p0: u64, gate_p1: u64, gate_p2: u64, gate_p3: u64,
        up_qtype: i32, up_p0: u64, up_p1: u64, up_p2: u64, up_p3: u64,
        down_qtype: i32, down_p0: u64, down_p1: u64, down_p2: u64, down_p3: u64,
        sh_gate_inp: u64, sh_qtype: i32,
        sh_g_p0: u64, sh_g_p1: u64, sh_u_p0: u64, sh_u_p1: u64, sh_d_p0: u64, sh_d_p1: u64,
        shexp_ff: u32, slot_inter: u64, moe_out: u64, d4_scratch: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_moe_shexp_fused_batched(
        stream: u64, topk_experts: u64, topk_weights: u64,
        n_tok: u32, top_k: u32, n_experts: u32, d: u32, moe_ff: u32,
        x: u64,
        gate_qtype: i32, gate_p0: u64, gate_p1: u64, gate_p2: u64, gate_p3: u64,
        up_qtype: i32, up_p0: u64, up_p1: u64, up_p2: u64, up_p3: u64,
        down_qtype: i32, down_p0: u64, down_p1: u64, down_p2: u64, down_p3: u64,
        sh_gate_inp: u64, sh_qtype: i32,
        sh_g_p0: u64, sh_g_p1: u64, sh_u_p0: u64, sh_u_p1: u64, sh_d_p0: u64, sh_d_p1: u64,
        shexp_ff: u32, slot_inter: u64, slot_out: u64, moe_out: u64, plan_buf: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_shexp_swiglu_add(
        stream: u64, x: u64, gate_inp_shexp: u64,
        qtype: i32, g_p0: u64, g_p1: u64, u_p0: u64, u_p1: u64, d_p0: u64, d_p1: u64,
        d: u32, shexp_ff: u32, n_tok: u32, shexp_inter: u64, out_accum: u64,
    ) -> i32;

    // Qwen4 architecture op kernels (`qwen4_ops.cu`)
    pub fn loopy_cuda_qwen4_ple_gather(
        stream: u64, table: u64, ggml_type: i32, row_bytes: u64, n_rows: u64,
        head_dim: u32, n_heads: u32, heads_per_ngram: u32, ngram_size: u32, eos: u32,
        params: u64, hist: u64, state: u64, start_pos: u32, n_tok: u32, scale: f32, out: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_ple_gather_window(
        stream: u64, table: u64, ggml_type: i32, row_bytes: u64, n_rows: u64,
        head_dim: u32, n_heads: u32, heads_per_ngram: u32, ngram_size: u32, eos: u32,
        params: u64, hist: u64, state: u64, start_pos: u32, n_tok: u32, scale: f32, out: u64,
        tok_ids: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_ple_gather_tree3(
        stream: u64, table: u64, ggml_type: i32, row_bytes: u64, n_rows: u64,
        head_dim: u32, n_heads: u32, heads_per_ngram: u32, ngram_size: u32, eos: u32,
        params: u64, hist: u64, state: u64, start_pos: u32, scale: f32, out: u64,
        tok_ids: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_ple_gather_batched(
        stream: u64, table: u64, ggml_type: i32, row_bytes: u64, n_rows: u64,
        head_dim: u32, n_heads: u32, heads_per_ngram: u32, ngram_size: u32, eos: u32,
        params: u64, hist: u64, hist_slot_stride: u64,
        batch_pos: u64, batch_slots: u64, tok_ids: u64,
        n_tok: u32, scale: f32, out: u64,
    ) -> i32;
    pub fn loopy_cuda_host_register_readonly(
        ptr: *const libc::c_void, bytes: u64, out_dev_ptr: *mut u64,
    ) -> i32;
    pub fn loopy_cuda_host_unregister(ptr: *const libc::c_void) -> i32;
    pub fn loopy_cuda_qwen4_hc_init(
        stream: u64, embd: u64, n_tok: u32, hc: u32, d: u32, res_hc: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_grouped_rmsnorm(
        stream: u64, x: u64, w: u64, n_tok: u32, hc: u32, d: u32, eps: f32, out: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_hc_silu_scale_split(
        stream: u64, lo_inject: u64, n_tok: u32, hc: u32, hc_lr: u32, lo_out: u64, inject_out: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_hc_gate_collapse(
        stream: u64, xn: u64, gate: u64, n_tok: u32, hc: u32, d: u32, cur_out: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_hc_post_combine(
        stream: u64, res_hc: u64, block_out: u64, inject: u64, n_tok: u32, hc: u32, d: u32,
    ) -> i32;
    pub fn loopy_cuda_qwen4_hc_post_combine_rmsnorm(
        stream: u64, res_hc: u64, block_out: u64, inject: u64, w: u64,
        n_tok: u32, hc: u32, d: u32, eps: f32, out: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_hc_up_collapse_q8_0(
        stream: u64, w_qs: u64, w_scales: u64, hc: u32, d: u32, hc_lr: u32,
        lo_inject: u64, inject_out: u64, xn: u64, cur_out: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_hc_up_collapse_q8_0_ntok(
        stream: u64, w_qs: u64, w_scales: u64, hc: u32, d: u32, hc_lr: u32,
        lo_stride: u32, lo_inject: u64, n_tok: u32, inject_out: u64, xn: u64, cur_out: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_hc_down_up_q8_0_ntok(
        stream: u64,
        down_qs: u64, down_scales: u64, down_rows: u32,
        up_qs: u64, up_scales: u64,
        hc: u32, d: u32, hc_lr: u32,
        n_tok: u32, xn: u64, lo_tmp: u64, inject_out: u64, cur_out: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_hc_up_collapse_q4_0(
        stream: u64, w_qs: u64, w_scales: u64, hc: u32, d: u32, hc_lr: u32,
        lo_inject: u64, inject_out: u64, xn: u64, cur_out: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_hc_up_collapse_q4_0_ntok(
        stream: u64, w_qs: u64, w_scales: u64, hc: u32, d: u32, hc_lr: u32,
        lo_stride: u32, lo_inject: u64, n_tok: u32, inject_out: u64, xn: u64, cur_out: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_hc_up_collapse_bf16(
        stream: u64, w_bf16: u64, hc: u32, d: u32, hc_lr: u32,
        lo_inject: u64, inject_out: u64, xn: u64, cur_out: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_hc_up_collapse_bf16_ntok(
        stream: u64, w_bf16: u64, hc: u32, d: u32, hc_lr: u32,
        lo_stride: u32, lo_inject: u64, n_tok: u32, inject_out: u64, xn: u64, cur_out: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_router_gemv_topk_f32(
        stream: u64, w_f32: u64, n_rows: u32, n_cols: u32, x: u64, logits: u64,
        top_k: u32, topk_experts: u64, topk_weights: u64, done_counter: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_router_gemv_topk_f32_ntok(
        stream: u64, w_f32: u64, n_rows: u32, n_cols: u32, x: u64, n_tok: u32, logits: u64,
        top_k: u32, topk_experts: u64, topk_weights: u64, done_counter: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_gdn_recurrence_1tok_ba(
        stream: u64, q: u64, k: u64, v: u64, ba: u64, dt_bias: u64, ssm_a: u64,
        ssm_state: u64, h_k: u32, h_v: u32, head_v_dim: u32, out: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_gdn_recurrence_1tok_ba_gated(
        stream: u64, q: u64, k: u64, v: u64, ba: u64, dt_bias: u64, ssm_a: u64,
        ssm_state: u64, h_k: u32, h_v: u32, head_v_dim: u32, out: u64,
        z: u64, z_stride: u32, z_offset: u32, ssm_norm: u64, eps: f32, gdn_done: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_gdn_conv1d_ba_1tok(
        stream: u64, qkv_in: u64, conv_w: u64, conv_state: u64,
        h_k: u32, h_v: u32, head_k_dim: u32, head_v_dim: u32, conv_kernel: u32, eps: f32,
        q_out: u64, k_out: u64, v_out: u64,
        ba_w: u64, n_ba_rows: u32, n_cols: u32, x: u64, ba_out: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_gdn_conv1d_ba_ntok(
        stream: u64, qkv_in: u64, qkv_stride: u32, conv_w: u64, conv_state: u64, n_tok: u32,
        h_k: u32, h_v: u32, head_k_dim: u32, head_v_dim: u32, conv_kernel: u32, eps: f32,
        q_out: u64, k_out: u64, v_out: u64,
        ba_w: u64, n_ba_rows: u32, n_cols: u32, x: u64,
        dt_bias: u64, ssm_a: u64, beta_out: u64, g_out: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_gdn_conv1d_ba_ntok_pp(
        stream: u64, qkv_in: u64, qkv_stride: u32, conv_w: u64, conv_state: u64, n_tok: u32,
        h_k: u32, h_v: u32, head_k_dim: u32, head_v_dim: u32, conv_kernel: u32, eps: f32,
        q_out: u64, k_out: u64, v_out: u64,
        ba_w: u64, n_ba_rows: u32, n_cols: u32, x: u64,
        dt_bias: u64, ssm_a: u64, beta_out: u64, g_out: u64, conv_state_mid: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_gdn_conv1d_ba_ntok_pp2(
        stream: u64, qkv_in: u64, qkv_stride: u32, conv_w: u64, conv_state: u64, n_tok: u32,
        h_k: u32, h_v: u32, head_k_dim: u32, head_v_dim: u32, conv_kernel: u32, eps: f32,
        q_out: u64, k_out: u64, v_out: u64,
        ba_w: u64, n_ba_rows: u32, n_cols: u32, x: u64,
        dt_bias: u64, ssm_a: u64, beta_out: u64, g_out: u64,
        conv_state_mid: u64, conv_state_mid1: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_gdn_conv1d_ba_ntok_dst(
        stream: u64, qkv_in: u64, qkv_stride: u32, conv_w: u64, conv_state: u64, n_tok: u32,
        h_k: u32, h_v: u32, head_k_dim: u32, head_v_dim: u32, conv_kernel: u32, eps: f32,
        q_out: u64, k_out: u64, v_out: u64,
        ba_w: u64, n_ba_rows: u32, n_cols: u32, x: u64,
        dt_bias: u64, ssm_a: u64, beta_out: u64, g_out: u64,
        conv_state_dst: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_gdn_conv1d_ba_batched(
        stream: u64, qkv_in: u64, qkv_stride: u32, conv_w: u64, conv_state: u64,
        batch_slots: u64, batch_state_stride: u64, n_tok: u32,
        h_k: u32, h_v: u32, head_k_dim: u32, head_v_dim: u32, conv_kernel: u32, eps: f32,
        q_out: u64, k_out: u64, v_out: u64,
        ba_w: u64, n_ba_rows: u32, n_cols: u32, x: u64,
        dt_bias: u64, ssm_a: u64, beta_out: u64, g_out: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_ple_gate_norm(
        stream: u64, key_raw: u64, value: u64, res_hc: u64,
        norm_key: u64, norm_query: u64, norm_conv: u64,
        n_tok: u32, hc: u32, d: u32, eps: f32, gated_out: u64, normed_out: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_ple_gate_norm_strided(
        stream: u64, key_raw: u64, value: u64, res_hc: u64,
        norm_key: u64, norm_query: u64, norm_conv: u64,
        n_tok: u32, hc: u32, d: u32, kv_tok_stride: u32, eps: f32,
        gated_out: u64, normed_out: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_ple_gate_norm_conv1d_add(
        stream: u64, key_raw: u64, value: u64, res_hc: u64,
        norm_key: u64, norm_query: u64, norm_conv: u64,
        conv_w_f16: u64, ple_conv_state: u64, ple_conv_state_mid: u64,
        gated_scratch: u64, normed_scratch: u64,
        n_tok: u32, hc: u32, d: u32, conv_kernel: u32, dilation: u32,
        kv_tok_stride: u32, eps: f32,
    ) -> i32;
    pub fn loopy_cuda_qwen4_ple_dilated_conv1d_add(
        stream: u64, normed: u64, gated: u64, conv_w_f16: u64, ple_conv_state: u64,
        n_tok: u32, channels: u32, conv_kernel: u32, dilation: u32,
        batch_slots: u64, batch_state_stride: u64, res_hc: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_ple_dilated_conv1d_add_pp(
        stream: u64, normed: u64, gated: u64, conv_w_f16: u64, ple_conv_state: u64,
        n_tok: u32, channels: u32, conv_kernel: u32, dilation: u32,
        batch_slots: u64, batch_state_stride: u64, res_hc: u64, ple_conv_state_mid: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_ple_dilated_conv1d_add_pp2(
        stream: u64, normed: u64, gated: u64, conv_w_f16: u64, ple_conv_state: u64,
        n_tok: u32, channels: u32, conv_kernel: u32, dilation: u32,
        batch_slots: u64, batch_state_stride: u64, res_hc: u64,
        ple_conv_state_mid: u64, ple_conv_state_mid1: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_ple_dilated_conv1d_add_dst(
        stream: u64, normed: u64, gated: u64, conv_w_f16: u64, ple_conv_state: u64,
        n_tok: u32, channels: u32, conv_kernel: u32, dilation: u32,
        batch_slots: u64, batch_state_stride: u64, res_hc: u64,
        ple_conv_state_dst: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_gdn_beta_decay(
        stream: u64, ba_or_beta: u64, alpha_in: u64, dt_bias: u64, ssm_a: u64,
        n_tok: u32, n_v_heads: u32, beta_out: u64, g_out: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_gdn_conv1d_silu_l2norm(
        stream: u64, qkv_in: u64, qkv_stride: u32, conv_w: u64, conv_state: u64,
        n_tok: u32, h_k: u32, h_v: u32, head_k_dim: u32, head_v_dim: u32,
        conv_kernel: u32, eps: f32, batch_slots: u64, batch_state_stride: u64,
        q_out: u64, k_out: u64, v_out: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_gdn_conv1d_silu_l2norm_pp(
        stream: u64, qkv_in: u64, qkv_stride: u32, conv_w: u64, conv_state: u64,
        n_tok: u32, h_k: u32, h_v: u32, head_k_dim: u32, head_v_dim: u32,
        conv_kernel: u32, eps: f32, batch_slots: u64, batch_state_stride: u64,
        q_out: u64, k_out: u64, v_out: u64, conv_state_mid: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_gdn_conv1d_silu_l2norm_pp2(
        stream: u64, qkv_in: u64, qkv_stride: u32, conv_w: u64, conv_state: u64,
        n_tok: u32, h_k: u32, h_v: u32, head_k_dim: u32, head_v_dim: u32,
        conv_kernel: u32, eps: f32, batch_slots: u64, batch_state_stride: u64,
        q_out: u64, k_out: u64, v_out: u64, conv_state_mid: u64, conv_state_mid1: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_gdn_wy_prefill(
        stream: u64, q: u64, k: u64, v: u64, g: u64, beta: u64, ssm_state: u64,
        n_tok: u32, h_k: u32, h_v: u32, head_k_dim: u32, head_v_dim: u32, out: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_gdn_recurrence(
        stream: u64, q: u64, k: u64, v: u64, g: u64, beta: u64, ssm_state: u64,
        n_tok: u32, h_k: u32, h_v: u32, head_k_dim: u32, head_v_dim: u32,
        batch_slots: u64, batch_state_stride: u64, out: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_gdn_recurrence_gated(
        stream: u64, q: u64, k: u64, v: u64, g: u64, beta: u64, ssm_state: u64,
        n_tok: u32, h_k: u32, h_v: u32, head_k_dim: u32, head_v_dim: u32,
        batch_slots: u64, batch_state_stride: u64, out: u64,
        z: u64, z_stride: u32, z_offset: u32, ssm_norm: u64, eps: f32, gdn_done: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_gdn_recurrence_gated_pp(
        stream: u64, q: u64, k: u64, v: u64, g: u64, beta: u64, ssm_state: u64,
        n_tok: u32, h_k: u32, h_v: u32, head_k_dim: u32, head_v_dim: u32,
        batch_slots: u64, batch_state_stride: u64, out: u64,
        z: u64, z_stride: u32, z_offset: u32, ssm_norm: u64, eps: f32, gdn_done: u64,
        ssm_state_mid: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_gdn_recurrence_gated_pp2(
        stream: u64, q: u64, k: u64, v: u64, g: u64, beta: u64, ssm_state: u64,
        n_tok: u32, h_k: u32, h_v: u32, head_k_dim: u32, head_v_dim: u32,
        batch_slots: u64, batch_state_stride: u64, out: u64,
        z: u64, z_stride: u32, z_offset: u32, ssm_norm: u64, eps: f32, gdn_done: u64,
        ssm_state_mid: u64, ssm_state_mid1: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_gdn_recurrence_gated_dst(
        stream: u64, q: u64, k: u64, v: u64, g: u64, beta: u64, ssm_state: u64,
        n_tok: u32, h_k: u32, h_v: u32, head_k_dim: u32, head_v_dim: u32,
        batch_slots: u64, batch_state_stride: u64, out: u64,
        z: u64, z_stride: u32, z_offset: u32, ssm_norm: u64, eps: f32, gdn_done: u64,
        ssm_state_dst: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_gdn_sigmoid_gated_rmsnorm(
        stream: u64, out: u64, z: u64, z_stride: u32, z_offset: u32, ssm_norm: u64,
        n_tok: u32, h_v: u32, head_v_dim: u32, eps: f32, dst: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_qsa_qknorm_rope_kvwrite(
        stream: u64, q_full: u64, k: u64, v: u64, q_norm: u64, k_norm: u64,
        kv_k: u64, kv_v: u64, n_tok: u32, n_heads: u32, n_kv: u32,
        head_dim: u32, rope_dim: u32, rope_theta: f32, eps: f32,
        imm_start_pos: u32, state: u64, indirect_pos: i32,
        batch_pos: u64, batch_k_offsets: u64, batch_v_offsets: u64,
        q_out: u64, gate_out: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_qsa_qknorm_rope_kvwrite_packed(
        stream: u64, q_full: u64, k: u64, v: u64, q_norm: u64, k_norm: u64,
        kv_k: u64, kv_v: u64, n_tok: u32, n_heads: u32, n_kv: u32,
        head_dim: u32, rope_dim: u32, rope_theta: f32, eps: f32,
        imm_start_pos: u32, state: u64, indirect_pos: i32,
        batch_pos: u64, batch_k_offsets: u64, batch_v_offsets: u64,
        q_out: u64, gate_out: u64, qkv_stride: u32,
    ) -> i32;
    pub fn loopy_cuda_qwen4_qsa_sigmoid_gate(
        stream: u64, attn_out: u64, gate: u64, count: u32,
    ) -> i32;
    pub fn loopy_cuda_qwen4_qsa_indexer_update_pool(
        stream: u64, k_raw_in: u64, indexer_k_norm: u64, k_raw_cache: u64, k_pool_cache: u64,
        n_tok: u32, indexer_head_dim: u32, kpool: u32, rope_dim: u32, rope_theta: f32, eps: f32,
        imm_start_pos: u32, state: u64, indirect_pos: i32,
        batch_pos: u64, batch_slots: u64, kraw_slot_stride: u64, kpool_slot_stride: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_qsa_indexer_kproj_update_pool_bf16(
        stream: u64, w_bf16: u64, n_cols: u32, x: u64, indexer_k_norm: u64,
        k_raw_cache: u64, k_pool_cache: u64, n_tok: u32, indexer_head_dim: u32,
        kpool: u32, rope_dim: u32, rope_theta: f32, eps: f32,
        imm_start_pos: u32, state: u64, indirect_pos: i32, done_counter: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_qsa_indexer_topk_and_attn(
        stream: u64, q_idx_in: u64, indexer_q_norm: u64, k_pool_cache: u64,
        q_attn: u64, kv_k: u64, kv_v: u64,
        n_tok: u32, n_heads: u32, n_kv: u32, head_dim: u32,
        indexer_n_heads: u32, indexer_head_dim: u32, kpool: u32, indexer_top_k: u32,
        rope_dim: u32, rope_theta: f32, eps: f32, attn_scale: f32,
        imm_start_pos: u32, state: u64, indirect_pos: i32,
        batch_pos: u64, batch_k_offsets: u64, batch_v_offsets: u64,
        batch_slots: u64, kpool_slot_stride: u64,
        max_blocks: u32, block_scores_scratch: u64, top_blocks_scratch: u64, attn_out: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_qsa_indexer_topk_and_attn_gated(
        stream: u64, q_idx_in: u64, indexer_q_norm: u64, k_pool_cache: u64,
        q_attn: u64, kv_k: u64, kv_v: u64,
        n_tok: u32, n_heads: u32, n_kv: u32, head_dim: u32,
        indexer_n_heads: u32, indexer_head_dim: u32, kpool: u32, indexer_top_k: u32,
        rope_dim: u32, rope_theta: f32, eps: f32, attn_scale: f32,
        imm_start_pos: u32, state: u64, indirect_pos: i32,
        batch_pos: u64, batch_k_offsets: u64, batch_v_offsets: u64,
        batch_slots: u64, kpool_slot_stride: u64,
        max_blocks: u32, block_scores_scratch: u64, top_blocks_scratch: u64, attn_out: u64,
        gate: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_router_softmax_topk(
        stream: u64, logits: u64, n_tok: u32, n_experts: u32, top_k: u32,
        topk_experts: u64, topk_weights: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_mtp_eh_concat(
        stream: u64, embd: u64, h_nextn: u64, enorm_w: u64, hnorm_w: u64,
        n_tok: u32, hc: u32, d: u32, eps: f32, out_concat: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_multi_copy(stream: u64, descs: u64, n_desc: u32, max_bytes: u64) -> i32;
    pub fn loopy_cuda_qwen4_draft_head_q8_0(
        stream: u64, w_qs: u64, w_scales: u64, n_base: u32, n_cols: u32,
        x: u64, extra_ids: u64, n_extra_ptr: u64,
        partial_vals: u64, partial_idxs: u64, partial_sums: u64,
        out_tokens: u64, state: u64, probs: u64, tok_window: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_draft_head_q8_0_fused(
        stream: u64, w_qs: u64, w_scales: u64, n_base: u32, n_cols: u32,
        x: u64, extra_ids: u64, n_extra_ptr: u64,
        partial_vals: u64, partial_idxs: u64, partial_sums: u64, done_counter: u64,
        out_tokens: u64, state: u64, probs: u64, tok_window: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_repack_q8_0_to_q4_0(
        stream: u64, q8_qs: u64, q8_scales: u64,
        n_rows: u32, n_cols: u32, q4_qs: u64, q4_scales: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_draft_head_q4_0(
        stream: u64, q4_qs: u64, q4_scales: u64,
        q8_qs: u64, q8_scales: u64, n_base: u32, n_cols: u32,
        x: u64, extra_ids: u64, n_extra_ptr: u64,
        partial_vals: u64, partial_idxs: u64, partial_sums: u64, done_counter: u64,
        out_tokens: u64, state: u64, probs: u64, tok_window: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_repack_q8_0_to_q5_0(
        stream: u64, q8_qs: u64, q8_scales: u64,
        n_rows: u32, n_cols: u32, q5_qs: u64, q5_qh: u64, q5_scales: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_draft_head_q5_0(
        stream: u64, q5_qs: u64, q5_qh: u64, q5_scales: u64,
        q8_qs: u64, q8_scales: u64, n_base: u32, n_cols: u32,
        x: u64, extra_ids: u64, n_extra_ptr: u64,
        partial_vals: u64, partial_idxs: u64, partial_sums: u64, done_counter: u64,
        out_tokens: u64, state: u64, probs: u64, tok_window: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_qsa_dense_attn_gqa8_gated(
        stream: u64, q_attn: u64, kv_k: u64, kv_v: u64,
        n_tok: u32, n_heads: u32, n_kv: u32, head_dim: u32, n_splits: u32,
        attn_scale: f32, imm_start_pos: u32, state: u64, indirect_pos: i32, tree3_mode: i32,
        batch_pos: u64, batch_k_offsets: u64, batch_v_offsets: u64,
        attn_out: u64, gate: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_draft_head_q8_0_top2(
        stream: u64, w_qs: u64, w_scales: u64, n_base: u32, n_cols: u32,
        x: u64, extra_ids: u64, n_extra_ptr: u64,
        partial_top2: u64, out_top2: u64, state: u64, tok_window: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_ple_dilated_conv1d_add_tree3(
        stream: u64, normed: u64, gated: u64, conv_w_f16: u64,
        ple_conv_state_in: u64, ple_conv_state_mid: u64, ple_conv_state_a: u64, ple_conv_state_b: u64,
        channels: u32, conv_kernel: u32, dilation: u32, res_hc: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_gdn_conv1d_ba_tree3(
        stream: u64, qkv_in: u64, qkv_stride: u32, conv_w: u64,
        conv_state_in: u64, conv_state_mid: u64, conv_state_a: u64, conv_state_b: u64,
        h_k: u32, h_v: u32, head_k_dim: u32, head_v_dim: u32,
        conv_kernel: u32, eps: f32, q_out: u64, k_out: u64, v_out: u64,
        ba_w: u64, n_ba_rows: u32, n_cols: u32, x: u64,
        dt_bias: u64, ssm_a: u64, beta_out: u64, g_out: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_gdn_recurrence_k128_tree3(
        stream: u64, q: u64, k: u64, v: u64, g: u64, beta: u64,
        ssm_state_in: u64, ssm_state_mid: u64, ssm_state_a: u64, ssm_state_b: u64,
        h_k: u32, h_v: u32, head_v_dim: u32, out: u64,
        z: u64, z_stride: u32, z_offset: u32,
        ssm_norm: u64, eps: f32, gdn_done: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_qsa_tree3_commit_kv(
        stream: u64, descs: u64, n_layers: u32,
        n_kv: u32, head_dim: u32, value_dim: u32,
        idx_head_dim: u32, kpool: u32, rope_dim: u32, rope_theta: f32, eps: f32,
        imm_base_pos: u32, state: u64, indirect_pos: i32,
        branch_choice_ptr: u64, imm_branch_choice: u32,
    ) -> i32;
    pub fn loopy_cuda_qwen4_cond_k1_init(
        stream: u64, cond_state: u64, step_state: u64, tok_ids: u64, mtp_tok_ids: u64,
        cond_while: u64, cond_refresh: u64, cond_parity: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_cond_k1_prep_verify(
        stream: u64, cond_state: u64, step_state: u64, tok_ids: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_cond_k1_commit_step(
        stream: u64, cond_state: u64, step_state: u64, tok_ids: u64, mtp_tok_ids: u64,
        out_tokens: u64, mtp_h_saved: u64, mtp_h_draft: u64, hc_dim: u32,
        cond_while: u64, cond_refresh: u64, cond_parity: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_cond_adaptive_init(
        stream: u64, cond_state: u64, step_state: u64, tok_ids: u64, mtp_tok_ids: u64,
        cond_while: u64, cond_refresh: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_cond_adaptive_prep_verify(
        stream: u64, cond_state: u64, draft_top2: u64, step_state: u64, tok_ids: u64,
        cond_verify_case: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_cond_adaptive_prep_k2_verify(
        stream: u64, cond_state: u64, step_state: u64, tok_ids: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_cond_adaptive_commit_step(
        stream: u64, cond_state: u64, step_state: u64, commit_step_state: u64,
        tok_ids: u64, mtp_tok_ids: u64, out_tokens: u64,
        mtp_h_saved: u64, mtp_h_draft: u64, ple_hist: u64, branch_choice_dev: u64,
        hc_dim: u32, cond_while: u64, cond_refresh: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_cond_k2_init(
        stream: u64, cond_state: u64, step_state: u64, tok_ids: u64, mtp_tok_ids: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_cond_k2_check_p1(
        stream: u64, cond_state: u64, step_state: u64, probs: u64, cond_run_d2: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_cond_k2_prep_verify(
        stream: u64, cond_state: u64, step_state: u64, tok_ids: u64, probs: u64,
        cond_use_k2: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_cond_k2_finish(
        stream: u64, cond_state: u64, out_tokens: u64,
    ) -> i32;
    pub fn loopy_cuda_qwen4_hc_mega_q8_0(
        stream: u64, res_hc: u64, block_out: u64, in_inject: u64, norm_w: u64,
        down_qs: u64, down_scales: u64, down_rows: u32, lo_stride: u32,
        up_qs: u64, up_scales: u64,
        lo_inject: u64, out_inject: u64, xn: u64, cur_out: u64,
        n_tok: u32, hc: u32, d: u32, hc_lr: u32, eps: f32, fuse_post: u32,
        router_w: u64, n_experts: u32, top_k: u32,
        router_logits: u64, topk_experts: u64, topk_weights: u64,
        grid_mult: u32,
    ) -> i32;
    pub fn loopy_cuda_qwen4_hc_postnorm_down_q8_0(
        stream: u64, res_hc_in: u64, res_hc_out: u64,
        block_out: u64, in_inject: u64, norm_w: u64,
        w_qs: u64, w_scales: u64, n_rows: u32, n_tok: u32,
        hc: u32, d: u32, eps: f32, fuse_post: u32,
        hc_xn: u64, out: u64, mode: u32,
    ) -> i32;
    pub fn loopy_cuda_qwen4_draft_head_prune4(
        stream: u64, w_qs: u64, w_scales: u64, w_hi: u64, w_r_norm: u64,
        n_base: u32, n_rows_total: u32, n_cols: u32,
        x: u64, extra_ids: u64, n_extra_ptr: u64,
        x_norm_tmp: u64, lb_u32_tmp: u64,
        partial_vals: u64, partial_idxs: u64, partial_sums: u64, done_counter: u64,
        out_tokens: u64, state: u64, probs: u64, tok_window: u64,
    ) -> i32;
}
