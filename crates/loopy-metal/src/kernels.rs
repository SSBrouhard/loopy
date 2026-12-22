use crate::buffer::{BufferView, MetalBuffer};
use crate::command::CommandBatch;
use crate::error::MetalError;
use crate::pipeline::{PipelineCache, PipelineKey, QuantType, ShaderSuite};

pub const MOE_MAX_EXPERTS: usize = 256;
/// Most experts a token may select. The Gemma routers keep their picks in 16-slot arrays:
/// `chosen_e[16]` and `chosen_p[16]` in moe.metal and prefill.metal, and the `t * 16u + k`
/// rows of `s_chosen_e` and `s_chosen_w` in moe.metal. The shaders have no named constant
/// for it.
pub const MOE_MAX_TOP_K: usize = 16;
pub const MOE_MAX_VERIFY_TOKENS: usize = 8;
pub const MOE_PLAN_MAX_TOKENS: usize = 16;
pub const MOE_PREFILL_MAX_PAIRS: usize = 4096;
pub const LM_ARGMAX_ROWS_PER_TG: u32 = 16;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct IndirectDispatchArgs {
    pub threadgroups_x: u32,
    pub threadgroups_y: u32,
    pub threadgroups_z: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MoePlan {
    pub gu_dispatch: IndirectDispatchArgs,
    pub down_dispatch: IndirectDispatchArgs,
    pub num_active: u32,
    pub n_tok: u32,
    pub top_k: u32,
    pub _pad0: u32,
    pub active_expert_ids: [u32; MOE_MAX_EXPERTS],
    pub expert_tok_counts: [u32; MOE_MAX_EXPERTS],
    pub expert_tok_indices: [u32; MOE_MAX_EXPERTS * MOE_PLAN_MAX_TOKENS],
    pub expert_tok_kslot: [u32; MOE_MAX_EXPERTS * MOE_PLAN_MAX_TOKENS],
    pub expert_tok_weights: [f32; MOE_MAX_EXPERTS * MOE_PLAN_MAX_TOKENS],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MoePrefillTile {
    pub expert_id: u32,
    pub bucket_offset: u32,
    pub m_count: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MoePrefillPlan {
    pub gu_dispatch: IndirectDispatchArgs,
    pub down_dispatch: IndirectDispatchArgs,
    pub num_tiles: u32,
    pub n_tok: u32,
    pub top_k: u32,
    pub _pad0: u32,
    pub expert_counts: [u32; MOE_MAX_EXPERTS],
    pub expert_offsets: [u32; MOE_MAX_EXPERTS],
    pub tiles: [MoePrefillTile; MOE_PREFILL_MAX_PAIRS],
    pub bucket_toks: [u32; MOE_PREFILL_MAX_PAIRS],
    pub bucket_kslots: [u32; MOE_PREFILL_MAX_PAIRS],
    pub bucket_weights: [f32; MOE_PREFILL_MAX_PAIRS],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct QuantGemvParams {
    pub n_rows: u32,
    pub n_cols: u32,
    pub n_tok: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct EmbedParams {
    pub hidden_size: u32,
    pub n_tok: u32,
    pub scale: f32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct EmbedIndirectParams {
    pub hidden_size: u32,
    pub pos_sub: u32,
    pub use_pos_index: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RmsNormParams {
    pub hidden_size: u32,
    pub n_tok: u32,
    pub eps: f32,
    pub has_weight: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RmsNormAddResScaleParams {
    pub hidden_size: u32,
    pub n_tok: u32,
    pub eps: f32,
    pub output_scale: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct QkvProjParams {
    pub hidden_size: u32,
    pub q_dim: u32,
    pub k_dim: u32,
    pub v_dim: u32,
    pub n_tok: u32,
    pub eps: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct QkNormRopeParams {
    pub n_tok: u32,
    pub n_q_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub start_pos: u32,
    pub kv_capacity: u32,
    pub rope_n_dims: u32,
    pub has_rope_freqs: u32,
    pub rope_theta: f32,
    pub eps: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BatchedQkNormRopeParams {
    pub batch_size: u32,
    pub n_q_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub kv_capacity: u32,
    pub rope_n_dims: u32,
    pub has_rope_freqs: u32,
    pub rope_theta: f32,
    pub eps: f32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MlpGateUpParams {
    pub hidden_size: u32,
    pub ff_size: u32,
    pub n_tok: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AttnParams {
    pub n_tok: u32,
    pub n_q_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub start_pos: u32,
    pub kv_capacity: u32,
    pub window_size: u32,
    pub n_splits: u32,
    pub scale: f32,
    pub kv_valid_len: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BatchedAttnParams {
    pub batch_size: u32,
    pub n_q_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub kv_capacity: u32,
    pub window_size: u32,
    pub n_splits: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MoeRouterParams {
    pub hidden_size: u32,
    pub n_experts: u32,
    pub top_k: u32,
    pub n_tok: u32,
    pub moe_ff: u32,
    pub gu_rows_per_tg: u32,
    pub down_rows_per_tg: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MoeGroupedParams {
    pub hidden_size: u32,
    pub moe_ff: u32,
    pub top_k: u32,
    pub n_tok: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MoeReduceParams {
    pub hidden_size: u32,
    pub top_k: u32,
    pub n_tok: u32,
    pub eps: f32,
    pub output_scale: f32,
    pub has_next_norm: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LmHeadParams {
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub n_tok: u32,
    pub softcap: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ArgmaxStage2Params {
    pub count: u32,
    pub n_tok: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ArgmaxAppendParams {
    pub count: u32,
    pub n_tok: u32,
    pub base_pos: u32,
    pub advance_pos: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PrefillGemmParams {
    pub n_tok: u32,
    pub n_rows: u32,
    pub n_cols: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MoePrefillRouterParams {
    pub hidden_size: u32,
    pub n_experts: u32,
    pub top_k: u32,
    pub n_tok: u32,
    pub moe_ff: u32,
    pub eps: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AssistantPreProjParams {
    pub d_main: u32,
    pub d_draft: u32,
    pub token_id: u32,
    pub embed_scale: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AssistantQNormRopeParams {
    pub n_q_heads: u32,
    pub head_dim: u32,
    pub pos: u32,
    pub rope_n_dims: u32,
    pub has_rope_freqs: u32,
    pub rope_theta: f32,
    pub eps: f32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ScaleAddResParams {
    pub hidden_size: u32,
    pub n_tok: u32,
    pub eps: f32,
    pub layer_output_scale: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CopySliceParams {
    pub src_offset_elems: u32,
    pub dst_offset_elems: u32,
    pub count_elems: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AssistantShortlistParams {
    pub v_short: u32,
    pub d_draft: u32,
    pub softcap: f32,
    pub count: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PackedLinearParams {
    pub n_rows: u32,
    pub n_cols: u32,
    pub n_tok: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PackedQkvParams {
    pub q_rows: u32,
    pub k_rows: u32,
    pub v_rows: u32,
    pub n_cols: u32,
    pub n_tok: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PackedMoeGroupedParams {
    pub hidden_size: u32,
    pub moe_ff: u32,
    pub top_k: u32,
    pub n_tok: u32,
    pub expert_slab_stride: u32,
    pub gate_qs_off: u32,
    pub up_qs_off: u32,
    pub down_qs_off: u32,
    pub gate_scales_off: u32,
    pub up_scales_off: u32,
    pub down_scales_off: u32,
    pub _pad: u32,
}

/// View over a `.loopy-pack` `LoopyQ4_0` matrix split across aligned `qs` and `scales` slices.
#[derive(Clone, Copy, Debug)]
pub struct PackedQ4_0View<'a> {
    pub qs: &'a BufferView,
    pub scales: &'a BufferView,
    pub n_rows: u32,
    pub n_cols: u32,
}

/// View over a `.loopy-pack` `LoopyQ6_K` matrix split across aligned `ql`, `qh`, `scales`, and `d` slices.
#[derive(Clone, Copy, Debug)]
pub struct PackedQ6KView<'a> {
    pub ql: &'a BufferView,
    pub qh: &'a BufferView,
    pub scales: &'a BufferView,
    pub d: &'a BufferView,
    pub n_rows: u32,
    pub n_cols: u32,
}

/// View over a `.loopy-pack` `LoopyMoeQ4_0` contiguous-slab MoE expert pack.
#[derive(Clone, Copy, Debug)]
pub struct PackedMoeQ4_0View<'a> {
    pub slab: &'a BufferView,
    pub n_experts: u32,
    pub hidden_size: u32,
    pub moe_ff: u32,
    pub expert_slab_stride: u32,
    pub gate_qs_off: u32,
    pub up_qs_off: u32,
    pub down_qs_off: u32,
    pub gate_scales_off: u32,
    pub up_scales_off: u32,
    pub down_scales_off: u32,
}

pub const LM_PACKED_ROWS_PER_TG: u32 = 32;
const SHORTLIST_ROWS_PER_TG: u32 = 16;
const SHORTLIST_MAX_GROUPS: u32 = 16_384;

const _: () = {
    assert!(std::mem::size_of::<IndirectDispatchArgs>() == 16);
    assert!(std::mem::size_of::<MoeGroupedParams>() == 16);
    assert!(std::mem::size_of::<QuantGemvParams>() == 16);
    assert!(std::mem::size_of::<EmbedParams>() == 16);
    assert!(std::mem::size_of::<EmbedIndirectParams>() == 16);
    assert!(std::mem::size_of::<RmsNormParams>() == 16);
    assert!(std::mem::size_of::<RmsNormAddResScaleParams>() == 16);
    assert!(std::mem::size_of::<QkvProjParams>() == 32);
    assert!(std::mem::size_of::<QkNormRopeParams>() == 48);
    assert!(std::mem::size_of::<BatchedQkNormRopeParams>() == 48);
    assert!(std::mem::size_of::<MlpGateUpParams>() == 16);
    assert!(std::mem::size_of::<AttnParams>() == 48);
    assert!(std::mem::size_of::<BatchedAttnParams>() == 32);
    assert!(std::mem::size_of::<MoeRouterParams>() == 32);
    assert!(std::mem::size_of::<MoeReduceParams>() == 32);
    assert!(std::mem::size_of::<LmHeadParams>() == 16);
    assert!(std::mem::size_of::<ArgmaxStage2Params>() == 16);
    assert!(std::mem::size_of::<ArgmaxAppendParams>() == 16);
    assert!(std::mem::size_of::<PrefillGemmParams>() == 16);
    assert!(std::mem::size_of::<MoePrefillRouterParams>() == 32);
    assert!(std::mem::size_of::<AssistantPreProjParams>() == 16);
    assert!(std::mem::size_of::<AssistantQNormRopeParams>() == 32);
    assert!(std::mem::size_of::<ScaleAddResParams>() == 16);
    assert!(std::mem::size_of::<CopySliceParams>() == 16);
    assert!(std::mem::size_of::<AssistantShortlistParams>() == 16);
    assert!(std::mem::size_of::<PackedLinearParams>() == 16);
    assert!(std::mem::size_of::<PackedQkvParams>() == 32);
    assert!(std::mem::size_of::<PackedMoeGroupedParams>() == 48);
    assert!(std::mem::offset_of!(MoePlan, down_dispatch) == 16);
    assert!(std::mem::offset_of!(MoePlan, num_active) == 32);
    assert!(std::mem::offset_of!(MoePrefillPlan, down_dispatch) == 16);
    assert!(std::mem::offset_of!(MoePrefillPlan, num_tiles) == 32);
};

/// High-level kernel encoder wrapping a `PipelineCache` and `fp16_acc` option.
#[derive(Clone, Debug)]
pub struct LoopyKernels {
    pub cache: std::sync::Arc<PipelineCache>,
    pub fp16_acc: bool,
    router_tmp_buf: std::sync::Arc<MetalBuffer>,
    router_logits_buf: std::sync::Arc<MetalBuffer>,
    dummy_u32_buf: std::sync::Arc<MetalBuffer>,
    shortlist_partial_vals: std::sync::Arc<MetalBuffer>,
    shortlist_partial_idxs: std::sync::Arc<MetalBuffer>,
    shortlist_partial_sum_exp: std::sync::Arc<MetalBuffer>,
    q4q: std::sync::Arc<std::sync::OnceLock<crate::qwen4_quant::Qwen4QuantKernels>>,
    ink2: std::sync::Arc<std::sync::OnceLock<crate::inkling2_quant::Inkling2QuantKernels>>,
}

/// Bit 31 of `MoeRouterParams::gu_rows_per_tg`: the plan's indirect grids are (active experts,
/// row threadgroups) for the Inkling 2 expert kernels (`MOE_PLAN_SLOT_MAJOR` in moe.metal).
const MOE_PLAN_SLOT_MAJOR: u32 = 0x8000_0000;

/// The inputs of `LoopyKernels::moe_prefill_route`, kept together for `moe_route_step`.
pub struct MoeRoute<'a> {
    pub router_qtype: QuantType,
    pub attn_out: &'a BufferView,
    pub gate_inp_weight: &'a BufferView,
    pub gate_inp_scale: &'a BufferView,
    pub down_exps_scale: &'a BufferView,
    pub topk_experts: &'a MetalBuffer,
    pub topk_weights: &'a MetalBuffer,
    /// Scratch for the router logits, `n_tok * n_experts` floats.
    pub inter_bucket: &'a MetalBuffer,
    /// Scratch for the normed router input, `n_tok * hidden_size` floats.
    pub moe_partial: &'a MetalBuffer,
    pub hidden_size: u32,
    pub moe_ff: u32,
    pub n_experts: u32,
    pub top_k: u32,
    pub n_tok: u32,
    pub eps: f32,
}

impl MoeRoute<'_> {
    fn params(&self) -> MoePrefillRouterParams {
        MoePrefillRouterParams {
            hidden_size: self.hidden_size,
            n_experts: self.n_experts,
            top_k: self.top_k,
            n_tok: self.n_tok,
            moe_ff: self.moe_ff,
            eps: self.eps,
            _pad0: 0,
            _pad1: 0,
        }
    }
}

impl LoopyKernels {
    /// The Inkling 2 quant kernels on this pipeline cache, built on first use. Gemma MoE models
    /// whose expert tensors use IQ types run the experts through them.
    pub fn ink2(&self) -> Result<&crate::inkling2_quant::Inkling2QuantKernels, MetalError> {
        if let Some(k) = self.ink2.get() {
            return Ok(k);
        }
        let k = crate::inkling2_quant::Inkling2QuantKernels::new(std::sync::Arc::clone(&self.cache))?;
        Ok(self.ink2.get_or_init(|| k))
    }

    /// The Qwen4 quant kernels on this pipeline cache, built on first use. Gemma models whose
    /// matrices use IQ types run their weight multiplies through them.
    pub fn q4q(&self) -> &crate::qwen4_quant::Qwen4QuantKernels {
        self.q4q
            .get_or_init(|| crate::qwen4_quant::Qwen4QuantKernels::new(std::sync::Arc::clone(&self.cache)))
    }

    fn validate_verify_n_tok(op: &str, n_tok: u32) -> Result<(), MetalError> {
        if n_tok == 0 || n_tok as usize > MOE_MAX_VERIFY_TOKENS {
            return Err(MetalError::InvalidParams(format!(
                "{op}: n_tok={n_tok} must be in 1..={MOE_MAX_VERIFY_TOKENS}"
            )));
        }
        Ok(())
    }

    fn validate_plan_n_tok(op: &str, n_tok: u32) -> Result<(), MetalError> {
        if n_tok == 0 || n_tok as usize > MOE_PLAN_MAX_TOKENS {
            return Err(MetalError::InvalidParams(format!(
                "{op}: n_tok={n_tok} must be in 1..={MOE_PLAN_MAX_TOKENS}"
            )));
        }
        Ok(())
    }

    pub fn new(cache: std::sync::Arc<PipelineCache>, fp16_acc: bool) -> Self {
        let dev = cache.device();
        let router_tmp_buf = dev
            .alloc_shared(MOE_PLAN_MAX_TOKENS * 8192 * 4, Some("loopy_router_tmp"))
            .expect("allocate router_tmp_buf");
        let router_logits_buf = dev
            .alloc_shared(
                MOE_PLAN_MAX_TOKENS * MOE_MAX_EXPERTS * 4,
                Some("loopy_router_logits"),
            )
            .expect("allocate router_logits_buf");
        let dummy_u32_buf = dev
            .alloc_shared_zeroed(16, Some("loopy_dummy_u32"))
            .expect("allocate dummy_u32_buf");
        let shortlist_bytes = (SHORTLIST_MAX_GROUPS as usize) * 4;
        let shortlist_partial_vals = dev
            .alloc_shared(shortlist_bytes, Some("loopy_shortlist_vals"))
            .expect("allocate shortlist_partial_vals");
        let shortlist_partial_idxs = dev
            .alloc_shared(shortlist_bytes, Some("loopy_shortlist_idxs"))
            .expect("allocate shortlist_partial_idxs");
        let shortlist_partial_sum_exp = dev
            .alloc_shared(shortlist_bytes, Some("loopy_shortlist_sum_exp"))
            .expect("allocate shortlist_partial_sum_exp");
        Self {
            cache,
            fp16_acc,
            router_tmp_buf,
            router_logits_buf,
            dummy_u32_buf,
            shortlist_partial_vals,
            shortlist_partial_idxs,
            shortlist_partial_sum_exp,
            q4q: std::sync::Arc::new(std::sync::OnceLock::new()),
            ink2: std::sync::Arc::new(std::sync::OnceLock::new()),
        }
    }

    pub fn quant_dequant_rows(
        &self,
        cmd: &CommandBatch<'_>,
        qtype: QuantType,
        w: &BufferView,
        out: &MetalBuffer,
        n_rows: u32,
        n_cols: u32,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::with_quant(
            ShaderSuite::Quant,
            "quant_dequant_rows",
            qtype,
        ))?;
        let params = QuantGemvParams {
            n_rows,
            n_cols,
            n_tok: 1,
            _pad: 0,
        };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, w);
        cmd.set_buffer(1, out, 0);
        cmd.set_bytes(2, &params);
        cmd.dispatch_threadgroups([n_rows, 1, 1], [128, 1, 1]);
        Ok(())
    }

    /// Optimal linear matmul/GEMV dispatcher across `n_tok = 1..inf`:
    /// - `n_tok == 1`: high-occupancy 2-rows/sg GEMV (64 threads/TG)
    /// - `n_tok in 2..=8`: high-occupancy 1-sg-per-TG 2-rows/TG unrolled GEMV (32 threads/TG)
    /// - `n_tok > 8`: `simdgroup_half8x8` `prefill_gemm` (32x32 tiles)
    #[allow(clippy::too_many_arguments)]
    pub fn linear_forward(
        &self,
        cmd: &CommandBatch<'_>,
        qtype: QuantType,
        w: &BufferView,
        x: &BufferView,
        y: &BufferView,
        n_rows: u32,
        n_cols: u32,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 || n_rows == 0 {
            return Ok(());
        }
        if n_tok == 1 {
            let key = PipelineKey {
                suite: ShaderSuite::Quant,
                fn_name: "quant_gemv",
                quant_type: qtype,
                n_tok: 1,
                fp16_acc: self.fp16_acc,
                ..Default::default()
            };
            let pso = self.cache.get_pipeline(key)?;
            let params = QuantGemvParams {
                n_rows,
                n_cols,
                n_tok,
                _pad: 0,
            };
            cmd.set_pipeline(&pso);
            cmd.set_view(0, w);
            cmd.set_view(1, x);
            cmd.set_view(2, y);
            cmd.set_bytes(3, &params);
            cmd.dispatch_threadgroups([n_rows.div_ceil(4), 1, 1], [64, 1, 1]);
        } else if n_tok <= 8 {
            let use_fsx = n_tok >= 2
                && matches!(
                    qtype,
                    QuantType::Q4_0 | QuantType::Q8_0 | QuantType::Q2K | QuantType::Q3K | QuantType::Q6K | QuantType::Q4K
                )
                && n_cols >= 32
                && n_cols.is_multiple_of(32);
            let params = QuantGemvParams {
                n_rows,
                n_cols,
                n_tok,
                _pad: 0,
            };
            if use_fsx {
                let use_1r = matches!(qtype, QuantType::Q6K | QuantType::Q4K | QuantType::Q3K);
                let key = PipelineKey {
                    suite: ShaderSuite::Quant,
                    fn_name: if use_1r {
                        "quant_gemv_1r_ntok_fsx"
                    } else {
                        "quant_gemv_ntok_fsx"
                    },
                    quant_type: qtype,
                    n_tok,
                    fp16_acc: self.fp16_acc,
                    ..Default::default()
                };
                let pso = self.cache.get_pipeline(key)?;
                let chunk_cap = if n_tok <= 2 {
                    2048
                } else if n_tok <= 4 {
                    1024
                } else {
                    512
                };
                let rpt = if use_1r { 8 } else { 16 };
                cmd.set_pipeline(&pso);
                cmd.set_view(0, w);
                cmd.set_view(1, x);
                cmd.set_view(2, y);
                cmd.set_bytes(3, &params);
                cmd.set_threadgroup_memory(0, (n_tok as usize) * chunk_cap * 4);
                cmd.dispatch_threadgroups([n_rows.div_ceil(rpt), 1, 1], [256, 1, 1]);
            } else {
                let key = PipelineKey {
                    suite: ShaderSuite::Quant,
                    fn_name: "quant_gemv_2r_ntok",
                    quant_type: qtype,
                    n_tok,
                    fp16_acc: self.fp16_acc,
                    ..Default::default()
                };
                let pso = self.cache.get_pipeline(key)?;
                cmd.set_pipeline(&pso);
                cmd.set_view(0, w);
                cmd.set_view(1, x);
                cmd.set_view(2, y);
                cmd.set_bytes(3, &params);
                cmd.dispatch_threadgroups([n_rows.div_ceil(2), 1, 1], [32, 1, 1]);
            }
        } else if !n_cols.is_multiple_of(32) || n_cols < 32 {
            let key = PipelineKey {
                suite: ShaderSuite::Quant,
                fn_name: "quant_gemv",
                quant_type: qtype,
                n_tok: 2,
                fp16_acc: self.fp16_acc,
                ..Default::default()
            };
            let pso = self.cache.get_pipeline(key)?;
            let params = QuantGemvParams {
                n_rows,
                n_cols,
                n_tok,
                _pad: 0,
            };
            cmd.set_pipeline(&pso);
            cmd.set_view(0, w);
            cmd.set_view(1, x);
            cmd.set_view(2, y);
            cmd.set_bytes(3, &params);
            cmd.dispatch_threadgroups([n_rows.div_ceil(4), 1, 1], [64, 1, 1]);
        } else {
            self.prefill_gemm(cmd, qtype, w, x, y, n_rows, n_cols, n_tok)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_prefill_gemm_raw(
        &self,
        cmd: &CommandBatch<'_>,
        qtype: QuantType,
        w: &BufferView,
        x_buf: &MetalBuffer,
        x_off: usize,
        y_buf: &MetalBuffer,
        y_off: usize,
        n_rows: u32,
        n_cols: u32,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        let use_64 = n_tok > 32 && n_cols.is_multiple_of(32);
        let key = PipelineKey {
            suite: ShaderSuite::Prefill,
            fn_name: if use_64 {
                "prefill_gemm_64x64"
            } else {
                "prefill_gemm"
            },
            quant_type: qtype,
            fp16_acc: self.fp16_acc,
            ..Default::default()
        };
        let pso = self.cache.get_pipeline(key)?;
        let params = PrefillGemmParams {
            n_tok,
            n_rows,
            n_cols,
            _pad: 0,
        };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, w);
        cmd.set_buffer(1, x_buf, x_off);
        cmd.set_buffer(2, y_buf, y_off);
        cmd.set_bytes(3, &params);
        if use_64 {
            cmd.dispatch_threadgroups([n_rows.div_ceil(64), n_tok.div_ceil(64), 1], [256, 1, 1]);
        } else {
            cmd.dispatch_threadgroups([n_rows.div_ceil(32), n_tok.div_ceil(32), 1], [128, 1, 1]);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prefill_gemm(
        &self,
        cmd: &CommandBatch<'_>,
        qtype: QuantType,
        w: &BufferView,
        x: &BufferView,
        y: &BufferView,
        n_rows: u32,
        n_cols: u32,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        self.dispatch_prefill_gemm_raw(
            cmd, qtype, w, &x.buffer, x.offset, &y.buffer, y.offset, n_rows, n_cols, n_tok,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn embed_lookup_scale(
        &self,
        cmd: &CommandBatch<'_>,
        qtype: QuantType,
        token_embd: &BufferView,
        token_ids: &MetalBuffer,
        out: &BufferView,
        hidden_size: u32,
        n_tok: u32,
        scale: f32,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::with_quant(
            ShaderSuite::GemvFused,
            "embed_lookup_scale",
            qtype,
        ))?;
        let params = EmbedParams {
            hidden_size,
            n_tok,
            scale,
            _pad: 0,
        };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, token_embd);
        cmd.set_buffer(1, token_ids, 0);
        cmd.set_view(2, out);
        cmd.set_bytes(3, &params);
        cmd.dispatch_threadgroups([n_tok, 1, 1], [128, 1, 1]);
        Ok(())
    }

    /// Embedding lookup + `scale` reading token ID from GPU memory (`token_ids[0]` when `use_pos_index == false`,
    /// or `token_ids[step_pos_buf[0] - pos_sub]` when `use_pos_index == true`).
    #[allow(clippy::too_many_arguments)]
    pub fn embed_lookup_indirect(
        &self,
        cmd: &CommandBatch<'_>,
        qtype: QuantType,
        token_embd: &BufferView,
        token_ids: &MetalBuffer,
        step_pos_buf: &MetalBuffer,
        out: &BufferView,
        hidden_size: u32,
        pos_sub: u32,
        use_pos_index: bool,
        scale: f32,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::with_quant(
            ShaderSuite::GemvFused,
            "embed_lookup_indirect",
            qtype,
        ))?;
        let params = EmbedIndirectParams {
            hidden_size,
            pos_sub,
            use_pos_index: u32::from(use_pos_index),
            scale,
        };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, token_embd);
        cmd.set_buffer(1, token_ids, 0);
        cmd.set_buffer(2, step_pos_buf, 0);
        cmd.set_view(3, out);
        cmd.set_bytes(4, &params);
        cmd.dispatch_threadgroups([1, 1, 1], [128, 1, 1]);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_simple(
        &self,
        cmd: &CommandBatch<'_>,
        x: &BufferView,
        weight: Option<&BufferView>,
        out: &BufferView,
        hidden_size: u32,
        n_tok: u32,
        eps: f32,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::GemvFused,
            "rmsnorm_simple",
        ))?;
        let params = RmsNormParams {
            hidden_size,
            n_tok,
            eps,
            has_weight: if weight.is_some() { 1 } else { 0 },
        };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, x);
        if let Some(w) = weight {
            cmd.set_view(1, w);
        } else {
            cmd.set_view(1, x); // unused when has_weight == 0
        }
        cmd.set_view(2, out);
        cmd.set_bytes(3, &params);
        cmd.dispatch_threadgroups([n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_add_residual(
        &self,
        cmd: &CommandBatch<'_>,
        x: &BufferView,
        norm_w: &BufferView,
        residual: &BufferView,
        out: &BufferView,
        hidden_size: u32,
        n_tok: u32,
        eps: f32,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::GemvFused,
            "rmsnorm_add_residual",
        ))?;
        let params = RmsNormParams {
            hidden_size,
            n_tok,
            eps,
            has_weight: 1,
        };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, x);
        cmd.set_view(1, norm_w);
        cmd.set_view(2, residual);
        cmd.set_view(3, out);
        cmd.set_bytes(4, &params);
        cmd.dispatch_threadgroups([n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// Fused post-attention normalization prep for a layer (`n_tok` threadgroups of 256 threads):
    /// computes `attn_out = rms_norm(tmp_o, post_attention_norm) + inp_l` and writes
    /// `x_mlp`, `x_moe`, and (when `router_tmp_out` is `Some` or `n_tok <= 8 && hidden_size <= 8192`)
    /// `router_tmp` in one pass.
    #[allow(clippy::too_many_arguments)]
    pub fn post_attn_prep_all(
        &self,
        cmd: &CommandBatch<'_>,
        tmp_o: &BufferView,
        post_attention_norm: &BufferView,
        inp_l: &BufferView,
        ffn_norm: &BufferView,
        pre_ffw_norm_2: &BufferView,
        gate_inp_scale: &BufferView,
        attn_out: &BufferView,
        x_mlp: &BufferView,
        x_moe: &BufferView,
        router_tmp_out: Option<&BufferView>,
        hidden_size: u32,
        n_tok: u32,
        eps: f32,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::GemvFused,
            "post_attn_prep_all",
        ))?;
        let write_rt = router_tmp_out.is_some()
            || (n_tok as usize <= MOE_PLAN_MAX_TOKENS && hidden_size <= 8192);
        let params = RmsNormParams {
            hidden_size,
            n_tok,
            eps,
            has_weight: u32::from(write_rt),
        };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, tmp_o);
        cmd.set_view(1, post_attention_norm);
        cmd.set_view(2, inp_l);
        cmd.set_view(3, ffn_norm);
        cmd.set_view(4, pre_ffw_norm_2);
        cmd.set_view(5, gate_inp_scale);
        cmd.set_view(6, attn_out);
        cmd.set_view(7, x_mlp);
        cmd.set_view(8, x_moe);
        if let Some(rt) = router_tmp_out {
            cmd.set_view(9, rt);
        } else {
            cmd.set_buffer(9, &self.router_tmp_buf, 0);
        }
        cmd.set_bytes(10, &params);
        cmd.dispatch_threadgroups([n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// Single-dispatch `rmsnorm_qkv` (computes RMSNorm in TG memory and projects Q, K, and V if `!k_eq_v`).
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_qkv(
        &self,
        cmd: &CommandBatch<'_>,
        qtype: QuantType,
        k_eq_v: bool,
        inp_l: &BufferView,
        norm_w: &BufferView,
        w_q: &BufferView,
        w_k: &BufferView,
        w_v: Option<&BufferView>,
        q_out: &BufferView,
        k_out: &BufferView,
        v_out: &BufferView,
        hidden_size: u32,
        q_dim: u32,
        k_dim: u32,
        v_dim: u32,
        n_tok: u32,
        eps: f32,
    ) -> Result<(), MetalError> {
        Self::validate_verify_n_tok("rmsnorm_qkv", n_tok)?;
        let key = PipelineKey {
            suite: ShaderSuite::GemvFused,
            fn_name: "rmsnorm_qkv",
            quant_type: qtype,
            k_eq_v,
            fp16_acc: self.fp16_acc,
            ..Default::default()
        };
        let pso = self.cache.get_pipeline(key)?;
        let params = QkvProjParams {
            hidden_size,
            q_dim,
            k_dim,
            v_dim,
            n_tok,
            eps,
            _pad0: 0,
            _pad1: 0,
        };
        let total_rows = q_dim + k_dim + if k_eq_v { 0 } else { v_dim };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, inp_l);
        cmd.set_view(1, norm_w);
        cmd.set_view(2, w_q);
        cmd.set_view(3, w_k);
        if let Some(wv) = w_v {
            cmd.set_view(4, wv);
        } else {
            cmd.set_view(4, w_k);
        }
        cmd.set_view(5, q_out);
        cmd.set_view(6, k_out);
        cmd.set_view(7, v_out);
        cmd.set_bytes(8, &params);
        cmd.set_threadgroup_memory(0, (hidden_size as usize) * 4);
        cmd.dispatch_threadgroups([total_rows.div_ceil(4), 1, 1], [64, 1, 1]);
        Ok(())
    }

    /// Ultra-fast QKV projection from pre-normalized `x_norm` (runs ~44% faster on M1 Max than TG-cached `rmsnorm_qkv`
    /// when paired with `rmsnorm_simple`, and routes `n_tok >= 3` to `simdgroup_half8x8`!).
    #[allow(clippy::too_many_arguments)]
    pub fn qkv_proj_from_norm(
        &self,
        cmd: &CommandBatch<'_>,
        qtype: QuantType,
        k_eq_v: bool,
        x_norm: &BufferView,
        w_q: &BufferView,
        w_k: &BufferView,
        w_v: Option<&BufferView>,
        q_out: &BufferView,
        k_out: &BufferView,
        v_out: &BufferView,
        hidden_size: u32,
        q_dim: u32,
        k_dim: u32,
        v_dim: u32,
        n_tok: u32,
        eps: f32,
    ) -> Result<(), MetalError> {
        if n_tok == 1 {
            let key = PipelineKey {
                suite: ShaderSuite::GemvFused,
                fn_name: "qkv_proj_fused",
                quant_type: qtype,
                k_eq_v,
                fp16_acc: self.fp16_acc,
                ..Default::default()
            };
            let pso = self.cache.get_pipeline(key)?;
            let params = QkvProjParams {
                hidden_size,
                q_dim,
                k_dim,
                v_dim,
                n_tok,
                eps,
                _pad0: 0,
                _pad1: 0,
            };
            let total_rows = q_dim + k_dim + if k_eq_v { 0 } else { v_dim };
            cmd.set_pipeline(&pso);
            cmd.set_view(0, x_norm);
            cmd.set_view(1, w_q);
            cmd.set_view(2, w_k);
            if let Some(wv) = w_v {
                cmd.set_view(3, wv);
            } else {
                cmd.set_view(3, w_k);
            }
            cmd.set_view(4, q_out);
            cmd.set_view(5, k_out);
            cmd.set_view(6, v_out);
            cmd.set_bytes(7, &params);
            cmd.dispatch_threadgroups([total_rows.div_ceil(4), 1, 1], [64, 1, 1]);
        } else if n_tok <= 8 {
            let use_fsx = n_tok >= 2
                && matches!(
                    qtype,
                    QuantType::Q4_0 | QuantType::Q8_0 | QuantType::Q2K | QuantType::Q3K | QuantType::Q6K | QuantType::Q4K
                )
                && hidden_size >= 32
                && hidden_size.is_multiple_of(32);
            let key = PipelineKey {
                suite: ShaderSuite::GemvFused,
                fn_name: if use_fsx {
                    "qkv_proj_fused_ntok_fsx"
                } else {
                    "qkv_proj_fused_ntok"
                },
                quant_type: qtype,
                k_eq_v,
                n_tok,
                fp16_acc: self.fp16_acc,
                ..Default::default()
            };
            let pso = self.cache.get_pipeline(key)?;
            let params = QkvProjParams {
                hidden_size,
                q_dim,
                k_dim,
                v_dim,
                n_tok,
                eps,
                _pad0: 0,
                _pad1: 0,
            };
            let total_rows = q_dim + k_dim + if k_eq_v { 0 } else { v_dim };
            cmd.set_pipeline(&pso);
            cmd.set_view(0, x_norm);
            cmd.set_view(1, w_q);
            cmd.set_view(2, w_k);
            if let Some(wv) = w_v {
                cmd.set_view(3, wv);
            } else {
                cmd.set_view(3, w_k);
            }
            cmd.set_view(4, q_out);
            cmd.set_view(5, k_out);
            cmd.set_view(6, v_out);
            cmd.set_bytes(7, &params);
            if use_fsx {
                let chunk_cap = if n_tok <= 2 {
                    2048
                } else if n_tok <= 4 {
                    1024
                } else {
                    512
                };
                cmd.set_threadgroup_memory(0, (n_tok as usize) * chunk_cap * 4);
                cmd.dispatch_threadgroups([total_rows.div_ceil(16), 1, 1], [256, 1, 1]);
            } else {
                cmd.dispatch_threadgroups([total_rows.div_ceil(2), 1, 1], [32, 1, 1]);
            }
        } else {
            self.linear_forward(cmd, qtype, w_q, x_norm, q_out, q_dim, hidden_size, n_tok)?;
            self.linear_forward(cmd, qtype, w_k, x_norm, k_out, k_dim, hidden_size, n_tok)?;
            if !k_eq_v {
                if let Some(wv) = w_v {
                    self.linear_forward(cmd, qtype, wv, x_norm, v_out, v_dim, hidden_size, n_tok)?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qk_v_norm_rope_kv_write(
        &self,
        cmd: &CommandBatch<'_>,
        is_swa: bool,
        k_eq_v: bool,
        q: &BufferView,
        k_in: &BufferView,
        v_in: &BufferView,
        q_norm_w: &BufferView,
        k_norm_w: &BufferView,
        rope_freqs: Option<&BufferView>,
        k_cache: &BufferView,
        v_cache: &BufferView,
        params: QkNormRopeParams,
    ) -> Result<(), MetalError> {
        self.qk_v_norm_rope_kv_write_inner(
            cmd,
            is_swa,
            k_eq_v,
            q,
            k_in,
            v_in,
            q_norm_w,
            k_norm_w,
            rope_freqs,
            k_cache,
            v_cache,
            None,
            params,
        )
    }

    /// Same as `qk_v_norm_rope_kv_write`, reading `base_pos` from `step_pos_buf[0]` on GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_v_norm_rope_kv_write_indirect_pos(
        &self,
        cmd: &CommandBatch<'_>,
        is_swa: bool,
        k_eq_v: bool,
        q: &BufferView,
        k_in: &BufferView,
        v_in: &BufferView,
        q_norm_w: &BufferView,
        k_norm_w: &BufferView,
        rope_freqs: Option<&BufferView>,
        k_cache: &BufferView,
        v_cache: &BufferView,
        step_pos_buf: &MetalBuffer,
        params: QkNormRopeParams,
    ) -> Result<(), MetalError> {
        self.qk_v_norm_rope_kv_write_inner(
            cmd,
            is_swa,
            k_eq_v,
            q,
            k_in,
            v_in,
            q_norm_w,
            k_norm_w,
            rope_freqs,
            k_cache,
            v_cache,
            Some(step_pos_buf),
            params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn qk_v_norm_rope_kv_write_inner(
        &self,
        cmd: &CommandBatch<'_>,
        is_swa: bool,
        k_eq_v: bool,
        q: &BufferView,
        k_in: &BufferView,
        v_in: &BufferView,
        q_norm_w: &BufferView,
        k_norm_w: &BufferView,
        rope_freqs: Option<&BufferView>,
        k_cache: &BufferView,
        v_cache: &BufferView,
        step_pos_buf: Option<&MetalBuffer>,
        params: QkNormRopeParams,
    ) -> Result<(), MetalError> {
        let key = PipelineKey {
            suite: ShaderSuite::GemvFused,
            fn_name: "qk_v_norm_rope_kv_write",
            is_swa,
            k_eq_v,
            indirect_pos: step_pos_buf.is_some(),
            ..Default::default()
        };
        let pso = self.cache.get_pipeline(key)?;
        let total_heads = params.n_q_heads + 2 * params.n_kv_heads;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, q);
        cmd.set_view(1, k_in);
        cmd.set_view(2, v_in);
        cmd.set_view(3, q_norm_w);
        cmd.set_view(4, k_norm_w);
        if let Some(rf) = rope_freqs {
            cmd.set_view(5, rf);
        } else {
            cmd.set_view(5, q_norm_w); // dummy when has_rope_freqs == 0
        }
        cmd.set_view(6, k_cache);
        cmd.set_view(7, v_cache);
        cmd.set_bytes(8, &params);
        cmd.set_buffer(9, step_pos_buf.unwrap_or(&self.dummy_u32_buf), 0);
        cmd.dispatch_threadgroups([total_heads, params.n_tok, 1], [256, 1, 1]);
        Ok(())
    }

    /// Batched multi-sequence Q/K/V RMSNorm + NEOX RoPE + FP16 KV write for `batch_size` concurrent slots.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_v_norm_rope_kv_write_batched(
        &self,
        cmd: &CommandBatch<'_>,
        is_swa: bool,
        k_eq_v: bool,
        q: &BufferView,
        k_in: &BufferView,
        v_in: &BufferView,
        q_norm_w: &BufferView,
        k_norm_w: &BufferView,
        rope_freqs: Option<&BufferView>,
        k_cache: &BufferView,
        v_cache: &BufferView,
        kv_slot_base: &MetalBuffer,
        seq_pos: &MetalBuffer,
        params: BatchedQkNormRopeParams,
    ) -> Result<(), MetalError> {
        let key = PipelineKey {
            suite: ShaderSuite::GemvFused,
            fn_name: "qk_v_norm_rope_kv_write_batched",
            is_swa,
            k_eq_v,
            ..Default::default()
        };
        let pso = self.cache.get_pipeline(key)?;
        let total_heads = params.n_q_heads + 2 * params.n_kv_heads;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, q);
        cmd.set_view(1, k_in);
        cmd.set_view(2, v_in);
        cmd.set_view(3, q_norm_w);
        cmd.set_view(4, k_norm_w);
        if let Some(rf) = rope_freqs {
            cmd.set_view(5, rf);
        } else {
            cmd.set_view(5, q_norm_w);
        }
        cmd.set_view(6, k_cache);
        cmd.set_view(7, v_cache);
        cmd.set_buffer(8, kv_slot_base, 0);
        cmd.set_buffer(9, seq_pos, 0);
        cmd.set_bytes(10, &params);
        cmd.dispatch_threadgroups([total_heads, params.batch_size, 1], [256, 1, 1]);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_forward(
        &self,
        cmd: &CommandBatch<'_>,
        is_swa: bool,
        q: &BufferView,
        k_cache: &BufferView,
        v_cache: &BufferView,
        out_final: &BufferView,
        partial_o: &MetalBuffer,
        partial_ml: &MetalBuffer,
        params: AttnParams,
    ) -> Result<(), MetalError> {
        self.attention_forward_inner(
            cmd, is_swa, q, k_cache, v_cache, out_final, partial_o, partial_ml, None, params,
        )
    }

    /// Same as `attention_forward` for decode/verify (`n_tok <= 8`), reading `start_pos` from `step_pos_buf[0]` on GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_decode_indirect_pos(
        &self,
        cmd: &CommandBatch<'_>,
        is_swa: bool,
        q: &BufferView,
        k_cache: &BufferView,
        v_cache: &BufferView,
        out_final: &BufferView,
        partial_o: &MetalBuffer,
        partial_ml: &MetalBuffer,
        step_pos_buf: &MetalBuffer,
        params: AttnParams,
    ) -> Result<(), MetalError> {
        Self::validate_verify_n_tok("attn_decode_indirect_pos", params.n_tok)?;
        self.attention_forward_inner(
            cmd,
            is_swa,
            q,
            k_cache,
            v_cache,
            out_final,
            partial_o,
            partial_ml,
            Some(step_pos_buf),
            params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_forward_inner(
        &self,
        cmd: &CommandBatch<'_>,
        is_swa: bool,
        q: &BufferView,
        k_cache: &BufferView,
        v_cache: &BufferView,
        out_final: &BufferView,
        partial_o: &MetalBuffer,
        partial_ml: &MetalBuffer,
        step_pos_buf: Option<&MetalBuffer>,
        params: AttnParams,
    ) -> Result<(), MetalError> {
        if params.n_tok > 8 {
            // Batched prefill FlashAttention: GQA-packed simdgroup_half8x8 MMA when hd in {256, 512}.
            let gqa_ratio = params.n_q_heads / params.n_kv_heads;
            // Long windows take the wide kernels: (kernel, threadgroup bytes, query rows per
            // threadgroup). LOOPY_ATTN_WIDE=0 keeps the narrower kernels below.
            let wide_on = std::env::var("LOOPY_ATTN_WIDE").map(|v| v != "0").unwrap_or(true);
            let wide = match params.head_dim {
                256 if wide_on => Some(("attn_prefill_wide_256_q64", 27136, 64u32)),
                512 if wide_on => Some(("attn_prefill_wide_512_q32", 21248, 32)),
                _ => None,
            };
            if let Some((fn_name, tg_bytes, bq)) = wide {
                if gqa_ratio > 0 && bq.is_multiple_of(gqa_ratio) && params.n_tok >= 64 {
                    let pso = self.cache.get_pipeline(PipelineKey {
                        suite: ShaderSuite::Attention,
                        fn_name,
                        is_swa,
                        ..Default::default()
                    })?;
                    cmd.set_pipeline(&pso);
                    cmd.set_view(0, q);
                    cmd.set_view(1, k_cache);
                    cmd.set_view(2, v_cache);
                    cmd.set_view(3, out_final);
                    cmd.set_bytes(4, &params);
                    cmd.set_threadgroup_memory(0, tg_bytes);
                    cmd.dispatch_threadgroups(
                        [params.n_kv_heads, params.n_tok.div_ceil(bq / gqa_ratio), 1],
                        [512, 1, 1],
                    );
                    return Ok(());
                }
            }
            if params.head_dim == 512
                && params.n_tok >= 64
                && gqa_ratio > 0
                && 32u32.is_multiple_of(gqa_ratio)
            {
                let toks_per_tg = 32 / gqa_ratio;
                let pso = self.cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Attention,
                    fn_name: "attn_prefill_flash_mma_512_bq32",
                    is_swa,
                    ..Default::default()
                })?;
                cmd.set_pipeline(&pso);
                cmd.set_view(0, q);
                cmd.set_view(1, k_cache);
                cmd.set_view(2, v_cache);
                cmd.set_view(3, out_final);
                cmd.set_bytes(4, &params);
                cmd.set_threadgroup_memory(0, 25856);
                cmd.dispatch_threadgroups(
                    [params.n_kv_heads, params.n_tok.div_ceil(toks_per_tg), 1],
                    [512, 1, 1],
                );
                return Ok(());
            }
            if params.n_tok > 16
                && gqa_ratio > 0
                && 16u32.is_multiple_of(gqa_ratio)
                && (params.head_dim == 256 || params.head_dim == 512)
            {
                let toks_per_tg = 16 / gqa_ratio;
                let (fn_name, tg_bytes) = if params.head_dim == 256 {
                    ("attn_prefill_flash_mma_256", 13312)
                } else {
                    ("attn_prefill_flash_mma_512", 21504)
                };
                let pso = self.cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Attention,
                    fn_name,
                    is_swa,
                    ..Default::default()
                })?;
                cmd.set_pipeline(&pso);
                cmd.set_view(0, q);
                cmd.set_view(1, k_cache);
                cmd.set_view(2, v_cache);
                cmd.set_view(3, out_final);
                cmd.set_bytes(4, &params);
                cmd.set_threadgroup_memory(0, tg_bytes);
                cmd.dispatch_threadgroups(
                    [params.n_kv_heads, params.n_tok.div_ceil(toks_per_tg), 1],
                    [256, 1, 1],
                );
                return Ok(());
            }

            let key = PipelineKey {
                suite: ShaderSuite::Attention,
                fn_name: "attn_prefill_flash",
                is_swa,
                ..Default::default()
            };
            let pso = self.cache.get_pipeline(key)?;
            cmd.set_pipeline(&pso);
            cmd.set_view(0, q);
            cmd.set_view(1, k_cache);
            cmd.set_view(2, v_cache);
            cmd.set_view(3, out_final);
            cmd.set_bytes(4, &params);
            cmd.set_threadgroup_memory(0, 2 * 8 * (params.head_dim as usize) * 2);
            cmd.dispatch_threadgroups(
                [params.n_q_heads, params.n_tok.div_ceil(8), 1],
                [256, 1, 1],
            );
            return Ok(());
        }

        let gqa_ratio = params.n_q_heads / params.n_kv_heads;
        let use_4t_gqa2 = gqa_ratio == 2
            && params.head_dim <= 256
            && params.head_dim >= 32
            && params.head_dim.is_multiple_of(32)
            && params.n_tok >= 3
            && (params.n_kv_heads * params.n_tok.div_ceil(4) * params.n_splits.max(1)) >= 16;
        let use_2t_gqa2 = !use_4t_gqa2
            && gqa_ratio == 2
            && params.head_dim <= 256
            && params.head_dim >= 32
            && params.head_dim.is_multiple_of(32)
            && params.n_tok >= 2
            && (params.n_kv_heads * params.n_tok.div_ceil(2) * params.n_splits.max(1)) >= 32;
        let use_gqa2 = !use_4t_gqa2
            && !use_2t_gqa2
            && gqa_ratio == 2
            && params.head_dim <= 256
            && params.head_dim >= 32
            && params.head_dim.is_multiple_of(32);
        let use_2t_gqa2_512 = !use_4t_gqa2
            && !use_2t_gqa2
            && !use_gqa2
            && gqa_ratio >= 2
            && gqa_ratio.is_multiple_of(2)
            && params.head_dim > 256
            && params.head_dim <= 512
            && params.head_dim.is_multiple_of(32)
            && params.n_tok >= 2
            && (params.n_q_heads / 2) * params.n_tok.div_ceil(2) * params.n_splits.max(1) >= 16;
        let use_gqa2_512 = !use_4t_gqa2
            && !use_2t_gqa2
            && !use_gqa2
            && !use_2t_gqa2_512
            && gqa_ratio >= 2
            && gqa_ratio.is_multiple_of(2)
            && params.head_dim <= 512
            && params.head_dim >= 32
            && params.head_dim.is_multiple_of(32);
        let use_1q = !use_4t_gqa2
            && !use_2t_gqa2
            && !use_gqa2
            && !use_2t_gqa2_512
            && !use_gqa2_512
            && params.head_dim <= 512
            && params.head_dim >= 32
            && params.head_dim.is_multiple_of(32);
        let use_gqa4_512 = !use_4t_gqa2
            && !use_2t_gqa2
            && !use_gqa2
            && !use_2t_gqa2_512
            && !is_swa
            && params.head_dim > 256
            && params.head_dim <= 512
            && params.head_dim.is_multiple_of(32)
            && gqa_ratio.is_multiple_of(4)
            && params.n_q_heads.is_multiple_of(4)
            && (params.n_q_heads / 4) * params.n_tok * params.n_splits.max(1) >= 16;
        let (split_fn, grid_x, grid_y, tg_threads, tg_mem) = if use_4t_gqa2 {
            (
                "attn_decode_split_4t_gqa2",
                params.n_kv_heads,
                params.n_tok.div_ceil(4),
                256,
                0usize,
            )
        } else if use_2t_gqa2 {
            (
                "attn_decode_split_2t_gqa2",
                params.n_kv_heads,
                params.n_tok.div_ceil(2),
                256,
                0usize,
            )
        } else if use_gqa2 {
            ("attn_decode_split_gqa2", params.n_kv_heads, params.n_tok, 256, 0usize)
        } else if use_2t_gqa2_512 {
            (
                "attn_decode_split_2t_gqa2_512",
                params.n_q_heads / 2,
                params.n_tok.div_ceil(2),
                256,
                8 * (params.head_dim as usize) * 4,
            )
        } else if use_gqa4_512 {
            (
                "attn_decode_split_gqa4_512",
                params.n_q_heads / 4,
                params.n_tok,
                256,
                8 * (params.head_dim as usize) * 4,
            )
        } else if use_gqa2_512 {
            (
                "attn_decode_split_gqa2_512",
                params.n_q_heads / 2,
                params.n_tok,
                256,
                8 * (params.head_dim as usize) * 4,
            )
        } else if use_1q {
            (
                "attn_decode_split_1q",
                params.n_q_heads,
                params.n_tok,
                256,
                8 * (params.head_dim as usize) * 4,
            )
        } else {
            (
                "attn_decode_split",
                params.n_kv_heads,
                params.n_tok,
                gqa_ratio * 32,
                0usize,
            )
        };
        let split_key = PipelineKey {
            suite: ShaderSuite::Attention,
            fn_name: split_fn,
            is_swa,
            indirect_pos: step_pos_buf.is_some(),
            ..Default::default()
        };
        let split_pso = self.cache.get_pipeline(split_key)?;
        cmd.set_pipeline(&split_pso);
        cmd.set_view(0, q);
        cmd.set_view(1, k_cache);
        cmd.set_view(2, v_cache);
        cmd.set_view(3, out_final);
        cmd.set_buffer(4, partial_o, 0);
        cmd.set_buffer(5, partial_ml, 0);
        cmd.set_bytes(6, &params);
        cmd.set_buffer(7, step_pos_buf.unwrap_or(&self.dummy_u32_buf), 0);
        if tg_mem > 0 {
            cmd.set_threadgroup_memory(0, tg_mem);
        }
        cmd.dispatch_threadgroups(
            [grid_x, grid_y, params.n_splits.max(1)],
            [tg_threads, 1, 1],
        );

        if params.n_splits > 1 {
            cmd.memory_barrier_buffers();
            let red_pso = self.cache.get_pipeline(PipelineKey::simple(
                ShaderSuite::Attention,
                "attn_decode_reduce",
            ))?;
            cmd.set_pipeline(&red_pso);
            cmd.set_buffer(0, partial_o, 0);
            cmd.set_buffer(1, partial_ml, 0);
            cmd.set_view(2, out_final);
            cmd.set_bytes(3, &params);
            cmd.dispatch_threadgroups([params.n_q_heads, params.n_tok, 1], [256, 1, 1]);
        }
        Ok(())
    }

    /// Recommend split-K factor matching `LoopyKernels` decode dispatch grid for Apple M1 Max (32 GPU cores).
    pub fn recommend_decode_splits(
        n_kv_heads: u32,
        n_q_heads: u32,
        head_dim: u32,
        n_tok: u32,
        kv_len: u32,
        max_splits: u32,
    ) -> u32 {
        if kv_len <= 64 || max_splits <= 1 {
            return 1;
        }
        let gqa = n_q_heads / n_kv_heads.max(1);
        let base_groups = if gqa == 2 && head_dim <= 256 {
            if n_tok >= 3 {
                n_kv_heads * n_tok.div_ceil(4)
            } else if n_tok == 2 {
                n_kv_heads
            } else {
                n_kv_heads * n_tok
            }
        } else if head_dim > 256 && gqa.is_multiple_of(2) && n_tok >= 2 {
            (n_q_heads / 2) * n_tok.div_ceil(2)
        } else if head_dim > 256 && gqa.is_multiple_of(4) {
            (n_q_heads / 4) * n_tok
        } else {
            n_q_heads * n_tok
        }
        .max(1);
        let target_tg: u32 = if kv_len >= 512 { 64 } else { 32 };
        let wanted = target_tg.div_ceil(base_groups);
        let max_by_k = (kv_len / 64).max(1);
        wanted.min(max_by_k).min(max_splits).max(1)
    }

    /// Batched multi-sequence Flash-Decoding (`B = batch_size` independent sequences in one dispatch)
    /// using per-sequence `kv_slot_base[b]` and `seq_pos[b]`.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_decode_batched(
        &self,
        cmd: &CommandBatch<'_>,
        is_swa: bool,
        q: &BufferView,
        k_cache: &BufferView,
        v_cache: &BufferView,
        out_final: &BufferView,
        partial_o: &MetalBuffer,
        partial_ml: &MetalBuffer,
        kv_slot_base: &MetalBuffer,
        seq_pos: &MetalBuffer,
        params: BatchedAttnParams,
    ) -> Result<(), MetalError> {
        if params.batch_size == 0 {
            return Ok(());
        }
        let gqa_ratio = params.n_q_heads / params.n_kv_heads;
        let use_gqa2 = gqa_ratio == 2
            && params.head_dim <= 256
            && params.head_dim >= 32
            && params.head_dim.is_multiple_of(32);
        let use_gqa4_512 = !use_gqa2
            && params.head_dim > 256
            && params.head_dim <= 512
            && params.head_dim.is_multiple_of(32)
            && gqa_ratio.is_multiple_of(4)
            && params.n_q_heads.is_multiple_of(4);
        let (fn_name, grid_x, tg_threads, tg_mem) = if use_gqa2 {
            ("attn_decode_batched_gqa2", params.n_kv_heads, 256u32, 0usize)
        } else if use_gqa4_512 {
            (
                "attn_decode_batched_gqa4_512",
                params.n_q_heads / 4,
                256u32,
                8 * (params.head_dim as usize) * 4,
            )
        } else {
            (
                "attn_decode_batched_generic",
                params.n_kv_heads,
                gqa_ratio * 32,
                0usize,
            )
        };
        let split_pso = self.cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::Attention,
            fn_name,
            is_swa,
            ..Default::default()
        })?;
        cmd.set_pipeline(&split_pso);
        cmd.set_view(0, q);
        cmd.set_view(1, k_cache);
        cmd.set_view(2, v_cache);
        cmd.set_view(3, out_final);
        cmd.set_buffer(4, partial_o, 0);
        cmd.set_buffer(5, partial_ml, 0);
        cmd.set_bytes(6, &params);
        cmd.set_buffer(7, kv_slot_base, 0);
        cmd.set_buffer(8, seq_pos, 0);
        if tg_mem > 0 {
            cmd.set_threadgroup_memory(0, tg_mem);
        }
        cmd.dispatch_threadgroups(
            [grid_x, params.batch_size, params.n_splits.max(1)],
            [tg_threads, 1, 1],
        );

        if params.n_splits > 1 {
            cmd.memory_barrier_buffers();
            let red_pso = self.cache.get_pipeline(PipelineKey::simple(
                ShaderSuite::Attention,
                "attn_decode_reduce",
            ))?;
            let red_params = AttnParams {
                n_tok: params.batch_size,
                n_q_heads: params.n_q_heads,
                n_kv_heads: params.n_kv_heads,
                head_dim: params.head_dim,
                start_pos: 0,
                kv_capacity: params.kv_capacity,
                window_size: params.window_size,
                n_splits: params.n_splits,
                scale: params.scale,
                kv_valid_len: 0,
                _pad1: 0,
                _pad2: 0,
            };
            cmd.set_pipeline(&red_pso);
            cmd.set_buffer(0, partial_o, 0);
            cmd.set_buffer(1, partial_ml, 0);
            cmd.set_view(2, out_final);
            cmd.set_bytes(3, &red_params);
            cmd.dispatch_threadgroups([params.n_q_heads, params.batch_size, 1], [256, 1, 1]);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_out_postnorm_res(
        &self,
        cmd: &CommandBatch<'_>,
        qtype: QuantType,
        w_o: &BufferView,
        attn_res: &BufferView,
        tmp_o: &BufferView,
        post_attn_norm: &BufferView,
        inp_l: &BufferView,
        attn_out: &BufferView,
        hidden_size: u32,
        q_dim: u32,
        n_tok: u32,
        eps: f32,
    ) -> Result<(), MetalError> {
        self.linear_forward(cmd, qtype, w_o, attn_res, tmp_o, hidden_size, q_dim, n_tok)?;
        cmd.memory_barrier_buffers();
        self.rmsnorm_add_residual(cmd, tmp_o, post_attn_norm, inp_l, attn_out, hidden_size, n_tok, eps)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dense_mlp_gate_up(
        &self,
        cmd: &CommandBatch<'_>,
        qtype: QuantType,
        attn_out: &BufferView,
        ffn_norm: &BufferView,
        w_gate: &BufferView,
        w_up: &BufferView,
        inter_out: &BufferView,
        hidden_size: u32,
        ff_size: u32,
        n_tok: u32,
        eps: f32,
    ) -> Result<(), MetalError> {
        Self::validate_verify_n_tok("dense_mlp_gate_up", n_tok)?;
        let key = PipelineKey {
            suite: ShaderSuite::GemvFused,
            fn_name: "dense_mlp_gate_up",
            quant_type: qtype,
            fp16_acc: self.fp16_acc,
            ..Default::default()
        };
        let pso = self.cache.get_pipeline(key)?;
        let params = MlpGateUpParams {
            hidden_size,
            ff_size,
            n_tok,
            _pad: 0,
        };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, attn_out);
        cmd.set_view(1, ffn_norm);
        cmd.set_view(2, w_gate);
        cmd.set_view(3, w_up);
        cmd.set_view(4, inter_out);
        cmd.set_bytes(5, &params);
        cmd.set_bytes(6, &eps);
        cmd.set_threadgroup_memory(0, (hidden_size as usize) * 4);
        cmd.dispatch_threadgroups([ff_size.div_ceil(2), 1, 1], [64, 1, 1]);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dense_mlp_gate_up_from_norm(
        &self,
        cmd: &CommandBatch<'_>,
        qtype: QuantType,
        x_norm: &BufferView,
        w_gate: &BufferView,
        w_up: &BufferView,
        inter_out: &BufferView,
        hidden_size: u32,
        ff_size: u32,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        if n_tok == 1 {
            let key = PipelineKey {
                suite: ShaderSuite::GemvFused,
                fn_name: "dense_mlp_gate_up_from_norm",
                quant_type: qtype,
                fp16_acc: self.fp16_acc,
                ..Default::default()
            };
            let pso = self.cache.get_pipeline(key)?;
            let params = MlpGateUpParams {
                hidden_size,
                ff_size,
                n_tok,
                _pad: 0,
            };
            cmd.set_pipeline(&pso);
            cmd.set_view(0, x_norm);
            cmd.set_view(1, w_gate);
            cmd.set_view(2, w_up);
            cmd.set_view(3, inter_out);
            cmd.set_bytes(4, &params);
            cmd.dispatch_threadgroups([ff_size.div_ceil(2), 1, 1], [64, 1, 1]);
        } else if n_tok <= 8 {
            let use_fsx = n_tok >= 2
                && matches!(
                    qtype,
                    QuantType::Q4_0 | QuantType::Q8_0 | QuantType::Q2K | QuantType::Q3K | QuantType::Q6K | QuantType::Q4K
                )
                && hidden_size >= 32
                && hidden_size.is_multiple_of(32);
            let key = PipelineKey {
                suite: ShaderSuite::GemvFused,
                fn_name: if use_fsx {
                    "dense_mlp_gate_up_ntok_fsx"
                } else {
                    "dense_mlp_gate_up_ntok"
                },
                quant_type: qtype,
                n_tok,
                fp16_acc: self.fp16_acc,
                ..Default::default()
            };
            let pso = self.cache.get_pipeline(key)?;
            let params = MlpGateUpParams {
                hidden_size,
                ff_size,
                n_tok,
                _pad: 0,
            };
            cmd.set_pipeline(&pso);
            cmd.set_view(0, x_norm);
            cmd.set_view(1, w_gate);
            cmd.set_view(2, w_up);
            cmd.set_view(3, inter_out);
            cmd.set_bytes(4, &params);
            if use_fsx {
                let chunk_cap = if n_tok <= 2 {
                    2048
                } else if n_tok <= 4 {
                    1024
                } else {
                    512
                };
                cmd.set_threadgroup_memory(0, (n_tok as usize) * chunk_cap * 4);
                cmd.dispatch_threadgroups([ff_size.div_ceil(8), 1, 1], [256, 1, 1]);
            } else {
                cmd.dispatch_threadgroups([ff_size, 1, 1], [32, 1, 1]);
            }
        } else {
            let use_64 = n_tok > 32 && hidden_size.is_multiple_of(32);
            let key = PipelineKey {
                suite: ShaderSuite::Prefill,
                fn_name: if use_64 {
                    "prefill_gemm_gu_gelu_mul_64x64"
                } else {
                    "prefill_gemm_gu_gelu_mul"
                },
                quant_type: qtype,
                fp16_acc: self.fp16_acc,
                ..Default::default()
            };
            let pso = self.cache.get_pipeline(key)?;
            let params = PrefillGemmParams {
                n_tok,
                n_rows: ff_size,
                n_cols: hidden_size,
                _pad: 0,
            };
            cmd.set_pipeline(&pso);
            cmd.set_view(0, w_gate);
            cmd.set_view(1, w_up);
            cmd.set_view(2, x_norm);
            cmd.set_view(3, inter_out);
            cmd.set_bytes(4, &params);
            if use_64 {
                cmd.dispatch_threadgroups([ff_size.div_ceil(64), n_tok.div_ceil(64), 1], [256, 1, 1]);
            } else {
                cmd.dispatch_threadgroups([ff_size.div_ceil(32), n_tok.div_ceil(32), 1], [128, 1, 1]);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dense_mlp_down_norm(
        &self,
        cmd: &CommandBatch<'_>,
        qtype: QuantType,
        w_down: &BufferView,
        inter_in: &BufferView,
        tmp_mlp: &BufferView,
        post_ffw_norm_1: &BufferView,
        h_mlp_out: &BufferView,
        hidden_size: u32,
        ff_size: u32,
        n_tok: u32,
        eps: f32,
    ) -> Result<(), MetalError> {
        self.linear_forward(cmd, qtype, w_down, inter_in, tmp_mlp, hidden_size, ff_size, n_tok)?;
        cmd.memory_barrier_buffers();
        self.rmsnorm_simple(
            cmd,
            tmp_mlp,
            Some(post_ffw_norm_1),
            h_mlp_out,
            hidden_size,
            n_tok,
            eps,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn combine_ffn_residual_scale(
        &self,
        cmd: &CommandBatch<'_>,
        h_mlp: &BufferView,
        h_moe: &BufferView,
        post_ffw_norm: &BufferView,
        attn_out: &BufferView,
        out: &BufferView,
        hidden_size: u32,
        n_tok: u32,
        eps: f32,
        output_scale: f32,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::GemvFused,
            "combine_ffn_residual_scale",
        ))?;
        let params = RmsNormAddResScaleParams {
            hidden_size,
            n_tok,
            eps,
            output_scale,
        };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, h_mlp);
        cmd.set_view(1, h_moe);
        cmd.set_view(2, post_ffw_norm);
        cmd.set_view(3, attn_out);
        cmd.set_view(4, out);
        cmd.set_bytes(5, &params);
        cmd.dispatch_threadgroups([n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_router_and_plan_inner(
        &self,
        cmd: &CommandBatch<'_>,
        router_qtype: QuantType,
        attn_out: &BufferView,
        gate_inp_weight: &BufferView,
        gate_inp_scale: &BufferView,
        down_exps_scale: &BufferView,
        plan: &MetalBuffer,
        hidden_size: u32,
        n_experts: u32,
        top_k: u32,
        n_tok: u32,
        moe_ff: u32,
        eps: f32,
        gu_rows_per_tg: u32,
        down_rows_per_tg: u32,
        max_n_tok: usize,
    ) -> Result<(), MetalError> {
        if max_n_tok == MOE_PLAN_MAX_TOKENS {
            Self::validate_plan_n_tok("moe_router_and_plan_packed", n_tok)?;
        } else {
            Self::validate_verify_n_tok("moe_router_and_plan", n_tok)?;
        }
        let params = MoeRouterParams {
            hidden_size,
            n_experts,
            top_k,
            n_tok,
            moe_ff,
            gu_rows_per_tg,
            down_rows_per_tg,
            eps,
        };
        if hidden_size <= 8192 && n_experts as usize <= MOE_MAX_EXPERTS {
            let p_prep = self.cache.get_pipeline(PipelineKey::simple(
                ShaderSuite::Moe,
                "moe_router_prep",
            ))?;
            cmd.set_pipeline(&p_prep);
            cmd.set_view(0, attn_out);
            cmd.set_view(1, gate_inp_scale);
            cmd.set_buffer(2, &self.router_tmp_buf, 0);
            cmd.set_bytes(3, &params);
            cmd.dispatch_threadgroups([n_tok, 1, 1], [256, 1, 1]);
            cmd.memory_barrier_buffers();

            self.moe_router_logits(
                cmd,
                router_qtype,
                gate_inp_weight,
                None,
                None,
                hidden_size,
                n_experts,
                top_k,
                n_tok,
                moe_ff,
                eps,
            )?;
            cmd.memory_barrier_buffers();

            self.moe_build_plan_from_logits_inner(
                cmd,
                None,
                down_exps_scale,
                plan,
                hidden_size,
                n_experts,
                top_k,
                n_tok,
                moe_ff,
                eps,
                gu_rows_per_tg,
                down_rows_per_tg,
                max_n_tok,
            )?;
        } else {
            Self::validate_verify_n_tok("moe_router_and_plan_fallback", n_tok)?;
            let pso = self.cache.get_pipeline(PipelineKey::with_quant(
                ShaderSuite::Moe,
                "moe_router_and_plan",
                router_qtype,
            ))?;
            cmd.set_pipeline(&pso);
            cmd.set_view(0, attn_out);
            cmd.set_view(1, gate_inp_weight);
            cmd.set_view(2, gate_inp_scale);
            cmd.set_view(3, down_exps_scale);
            cmd.set_buffer(4, plan, 0);
            cmd.set_bytes(5, &params);
            cmd.dispatch_threadgroups([1, 1, 1], [256, 1, 1]);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_router_and_plan(
        &self,
        cmd: &CommandBatch<'_>,
        router_qtype: QuantType,
        attn_out: &BufferView,
        gate_inp_weight: &BufferView,
        gate_inp_scale: &BufferView,
        down_exps_scale: &BufferView,
        plan: &MetalBuffer,
        hidden_size: u32,
        n_experts: u32,
        top_k: u32,
        n_tok: u32,
        moe_ff: u32,
        eps: f32,
    ) -> Result<(), MetalError> {
        self.moe_router_and_plan_inner(
            cmd,
            router_qtype,
            attn_out,
            gate_inp_weight,
            gate_inp_scale,
            down_exps_scale,
            plan,
            hidden_size,
            n_experts,
            top_k,
            n_tok,
            moe_ff,
            eps,
            4,
            8,
            MOE_MAX_VERIFY_TOKENS,
        )
    }

    /// Same as `moe_router_and_plan`, populating `MoePlan` indirect dispatch counts for packed
    /// `LoopyMoeQ4_0` grouped MoE (`gu_rows_per_tg = 32`, `down_rows_per_tg = 32`, `n_tok = 1..=16`).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_router_and_plan_packed(
        &self,
        cmd: &CommandBatch<'_>,
        router_qtype: QuantType,
        attn_out: &BufferView,
        gate_inp_weight: &BufferView,
        gate_inp_scale: &BufferView,
        down_exps_scale: &BufferView,
        plan: &MetalBuffer,
        hidden_size: u32,
        n_experts: u32,
        top_k: u32,
        n_tok: u32,
        moe_ff: u32,
        eps: f32,
    ) -> Result<(), MetalError> {
        let (gu_r, dn_r) = if n_tok == 1 { (8, 8) } else { (32, 32) };
        self.moe_router_and_plan_inner(
            cmd,
            router_qtype,
            attn_out,
            gate_inp_weight,
            gate_inp_scale,
            down_exps_scale,
            plan,
            hidden_size,
            n_experts,
            top_k,
            n_tok,
            moe_ff,
            eps,
            gu_r,
            dn_r,
            MOE_PLAN_MAX_TOKENS,
        )
    }

    /// Stage 2 of MoE routing: compute router logits from precomputed `router_tmp` (uses internal
    /// `router_tmp_buf` / `router_logits_buf` when `None`). Safe to run concurrently with dense MLP Gate+Up.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_router_logits(
        &self,
        cmd: &CommandBatch<'_>,
        router_qtype: QuantType,
        gate_inp_weight: &BufferView,
        router_tmp_in: Option<&BufferView>,
        logits_out: Option<&BufferView>,
        hidden_size: u32,
        n_experts: u32,
        top_k: u32,
        n_tok: u32,
        moe_ff: u32,
        eps: f32,
    ) -> Result<(), MetalError> {
        Self::validate_plan_n_tok("moe_router_logits", n_tok)?;
        if router_tmp_in.is_none() && hidden_size > 8192 {
            return Err(MetalError::InvalidParams(format!(
                "moe_router_logits: hidden_size={hidden_size} exceeds internal 8192 scratch"
            )));
        }
        if logits_out.is_none() && n_experts as usize > MOE_MAX_EXPERTS {
            return Err(MetalError::InvalidParams(format!(
                "moe_router_logits: n_experts={n_experts} exceeds MOE_MAX_EXPERTS={MOE_MAX_EXPERTS}"
            )));
        }
        let params = MoeRouterParams {
            hidden_size,
            n_experts,
            top_k,
            n_tok,
            moe_ff,
            gu_rows_per_tg: 4,
            down_rows_per_tg: 8,
            eps,
        };
        let n_slices = if n_tok <= 8 { 1u32 } else { 2u32 };
        let n_tok_fc = n_tok.min(8);
        let p_logits = self.cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::Moe,
            fn_name: "moe_router_logits",
            quant_type: router_qtype,
            n_tok: n_tok_fc,
            fp16_acc: self.fp16_acc,
            ..Default::default()
        })?;
        cmd.set_pipeline(&p_logits);
        cmd.set_view(0, gate_inp_weight);
        if let Some(rt) = router_tmp_in {
            cmd.set_view(1, rt);
        } else {
            cmd.set_buffer(1, &self.router_tmp_buf, 0);
        }
        if let Some(lo) = logits_out {
            cmd.set_view(2, lo);
        } else {
            cmd.set_buffer(2, &self.router_logits_buf, 0);
        }
        cmd.set_bytes(3, &params);
        cmd.dispatch_threadgroups([n_experts, n_slices, 1], [128, 1, 1]);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_build_plan_from_logits_inner(
        &self,
        cmd: &CommandBatch<'_>,
        logits_in: Option<&BufferView>,
        down_exps_scale: &BufferView,
        plan: &MetalBuffer,
        hidden_size: u32,
        n_experts: u32,
        top_k: u32,
        n_tok: u32,
        moe_ff: u32,
        eps: f32,
        gu_rows_per_tg: u32,
        down_rows_per_tg: u32,
        max_n_tok: usize,
    ) -> Result<(), MetalError> {
        if max_n_tok == MOE_PLAN_MAX_TOKENS {
            Self::validate_plan_n_tok("moe_build_plan_from_logits_packed", n_tok)?;
        } else {
            Self::validate_verify_n_tok("moe_build_plan_from_logits", n_tok)?;
        }
        if logits_in.is_none() && n_experts as usize > MOE_MAX_EXPERTS {
            return Err(MetalError::InvalidParams(format!(
                "moe_build_plan_from_logits: n_experts={n_experts} exceeds MOE_MAX_EXPERTS={MOE_MAX_EXPERTS}"
            )));
        }
        let params = MoeRouterParams {
            hidden_size,
            n_experts,
            top_k,
            n_tok,
            moe_ff,
            gu_rows_per_tg,
            down_rows_per_tg,
            eps,
        };
        let p_plan = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::Moe,
            "moe_build_plan_from_logits",
        ))?;
        cmd.set_pipeline(&p_plan);
        if let Some(li) = logits_in {
            cmd.set_view(0, li);
        } else {
            cmd.set_buffer(0, &self.router_logits_buf, 0);
        }
        cmd.set_view(1, down_exps_scale);
        cmd.set_buffer(2, plan, 0);
        cmd.set_bytes(3, &params);
        let n_sg = n_tok.min(MOE_PLAN_MAX_TOKENS as u32).next_power_of_two().max(4);
        cmd.dispatch_threadgroups([1, 1, 1], [n_sg * 32, 1, 1]);
        Ok(())
    }

    /// Stage 3 of MoE routing: softmax + top-k + `MoePlan` indirect dispatch build from `router_logits`.
    /// Safe to run concurrently with dense MLP Down projection.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_build_plan_from_logits(
        &self,
        cmd: &CommandBatch<'_>,
        logits_in: Option<&BufferView>,
        down_exps_scale: &BufferView,
        plan: &MetalBuffer,
        hidden_size: u32,
        n_experts: u32,
        top_k: u32,
        n_tok: u32,
        moe_ff: u32,
        eps: f32,
    ) -> Result<(), MetalError> {
        self.moe_build_plan_from_logits_inner(
            cmd,
            logits_in,
            down_exps_scale,
            plan,
            hidden_size,
            n_experts,
            top_k,
            n_tok,
            moe_ff,
            eps,
            4,
            8,
            MOE_MAX_VERIFY_TOKENS,
        )
    }

    /// Stage 3 of MoE routing for the Inkling 2 expert kernels (`ink2().gmoe_gate_up` and
    /// `gmoe_down`): the plan's grids are (active experts, `gu_row_tgs`) and (active experts,
    /// `down_row_tgs`). `n_tok = 1..=16`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_build_plan_from_logits_slot_major(
        &self,
        cmd: &CommandBatch<'_>,
        logits_in: Option<&BufferView>,
        down_exps_scale: &BufferView,
        plan: &MetalBuffer,
        hidden_size: u32,
        n_experts: u32,
        top_k: u32,
        n_tok: u32,
        moe_ff: u32,
        eps: f32,
        gu_row_tgs: u32,
        down_row_tgs: u32,
    ) -> Result<(), MetalError> {
        self.moe_build_plan_from_logits_inner(
            cmd,
            logits_in,
            down_exps_scale,
            plan,
            hidden_size,
            n_experts,
            top_k,
            n_tok,
            moe_ff,
            eps,
            gu_row_tgs | MOE_PLAN_SLOT_MAJOR,
            down_row_tgs,
            MOE_PLAN_MAX_TOKENS,
        )
    }

    /// `moe_router_and_plan` with the slot-major grids of `moe_build_plan_from_logits_slot_major`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_router_and_plan_slot_major(
        &self,
        cmd: &CommandBatch<'_>,
        router_qtype: QuantType,
        attn_out: &BufferView,
        gate_inp_weight: &BufferView,
        gate_inp_scale: &BufferView,
        down_exps_scale: &BufferView,
        plan: &MetalBuffer,
        hidden_size: u32,
        n_experts: u32,
        top_k: u32,
        n_tok: u32,
        moe_ff: u32,
        eps: f32,
        gu_row_tgs: u32,
        down_row_tgs: u32,
    ) -> Result<(), MetalError> {
        self.moe_router_and_plan_inner(
            cmd,
            router_qtype,
            attn_out,
            gate_inp_weight,
            gate_inp_scale,
            down_exps_scale,
            plan,
            hidden_size,
            n_experts,
            top_k,
            n_tok,
            moe_ff,
            eps,
            gu_row_tgs | MOE_PLAN_SLOT_MAJOR,
            down_row_tgs,
            MOE_PLAN_MAX_TOKENS,
        )
    }

    /// Stage 3 of MoE routing for `LoopyMoeQ4_0` packed kernels (`gu_rows_per_tg = 32`, `down_rows_per_tg = 32`, `n_tok = 1..=16`).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_build_plan_from_logits_packed(
        &self,
        cmd: &CommandBatch<'_>,
        logits_in: Option<&BufferView>,
        down_exps_scale: &BufferView,
        plan: &MetalBuffer,
        hidden_size: u32,
        n_experts: u32,
        top_k: u32,
        n_tok: u32,
        moe_ff: u32,
        eps: f32,
    ) -> Result<(), MetalError> {
        let (gu_r, dn_r) = if n_tok == 1 { (8, 8) } else { (32, 32) };
        self.moe_build_plan_from_logits_inner(
            cmd,
            logits_in,
            down_exps_scale,
            plan,
            hidden_size,
            n_experts,
            top_k,
            n_tok,
            moe_ff,
            eps,
            gu_r,
            dn_r,
            MOE_PLAN_MAX_TOKENS,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_gu_grouped(
        &self,
        cmd: &CommandBatch<'_>,
        qtype: QuantType,
        separate_gu: bool,
        x_moe: &BufferView,
        w_gate_or_gu: &BufferView,
        w_up_sep: Option<&BufferView>,
        plan: &MetalBuffer,
        inter_out: &MetalBuffer,
        hidden_size: u32,
        moe_ff: u32,
        top_k: u32,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        Self::validate_verify_n_tok("moe_gu_grouped", n_tok)?;
        let key = PipelineKey {
            suite: ShaderSuite::Moe,
            fn_name: "moe_gu_grouped",
            quant_type: qtype,
            separate_gu,
            n_tok: if n_tok == 1 { 1 } else if n_tok <= 4 { 4 } else { 8 },
            fp16_acc: self.fp16_acc,
            ..Default::default()
        };
        let pso = self.cache.get_pipeline(key)?;
        let params = MoeGroupedParams {
            hidden_size,
            moe_ff,
            top_k,
            n_tok,
        };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, x_moe);
        cmd.set_view(1, w_gate_or_gu);
        if let Some(wu) = w_up_sep {
            cmd.set_view(2, wu);
        } else {
            cmd.set_view(2, w_gate_or_gu);
        }
        cmd.set_buffer(3, plan, 0);
        cmd.set_buffer(4, inter_out, 0);
        cmd.set_bytes(5, &params);
        cmd.dispatch_indirect(plan, 0, [128, 1, 1]);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_grouped(
        &self,
        cmd: &CommandBatch<'_>,
        qtype: QuantType,
        inter_in: &MetalBuffer,
        w_down: &BufferView,
        plan: &MetalBuffer,
        moe_partial: &MetalBuffer,
        hidden_size: u32,
        moe_ff: u32,
        top_k: u32,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        Self::validate_verify_n_tok("moe_down_grouped", n_tok)?;
        let key = PipelineKey {
            suite: ShaderSuite::Moe,
            fn_name: "moe_down_grouped",
            quant_type: qtype,
            n_tok: if n_tok == 1 { 1 } else if n_tok <= 4 { 4 } else { 8 },
            fp16_acc: self.fp16_acc,
            ..Default::default()
        };
        let pso = self.cache.get_pipeline(key)?;
        let params = MoeGroupedParams {
            hidden_size,
            moe_ff,
            top_k,
            n_tok,
        };
        cmd.set_pipeline(&pso);
        cmd.set_buffer(0, inter_in, 0);
        cmd.set_view(1, w_down);
        cmd.set_buffer(2, plan, 0);
        cmd.set_buffer(3, moe_partial, 0);
        cmd.set_bytes(4, &params);
        cmd.dispatch_indirect(plan, 16, [128, 1, 1]);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_sum_and_norm(
        &self,
        cmd: &CommandBatch<'_>,
        moe_partial: &MetalBuffer,
        post_norm_2: &BufferView,
        h_moe_out: &BufferView,
        hidden_size: u32,
        top_k: u32,
        n_tok: u32,
        eps: f32,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::Moe,
            "moe_sum_and_norm",
        ))?;
        let params = MoeReduceParams {
            hidden_size,
            top_k,
            n_tok,
            eps,
            output_scale: 1.0,
            has_next_norm: 0,
            _pad1: 0,
            _pad2: 0,
        };
        cmd.set_pipeline(&pso);
        cmd.set_buffer(0, moe_partial, 0);
        cmd.set_view(1, post_norm_2);
        cmd.set_view(2, h_moe_out);
        cmd.set_bytes(3, &params);
        cmd.dispatch_threadgroups([n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_sum_norm_combine_scale(
        &self,
        cmd: &CommandBatch<'_>,
        moe_partial: &MetalBuffer,
        post_norm_2: &BufferView,
        h_mlp: &BufferView,
        post_norm: &BufferView,
        attn_out: &BufferView,
        out: &BufferView,
        hidden_size: u32,
        top_k: u32,
        n_tok: u32,
        eps: f32,
        output_scale: f32,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::Moe,
            "moe_sum_norm_combine_scale",
        ))?;
        let params = MoeReduceParams {
            hidden_size,
            top_k,
            n_tok,
            eps,
            output_scale,
            has_next_norm: 0,
            _pad1: 0,
            _pad2: 0,
        };
        cmd.set_pipeline(&pso);
        cmd.set_buffer(0, moe_partial, 0);
        cmd.set_view(1, post_norm_2);
        cmd.set_view(2, h_mlp);
        cmd.set_view(3, post_norm);
        cmd.set_view(4, attn_out);
        cmd.set_view(5, out);
        cmd.set_bytes(6, &params);
        cmd.dispatch_threadgroups([n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// Fully fused layer epilogue: normalizes `moe_partial` reduction + raw `tmp_mlp`, combines with
    /// residual `attn_out` and `output_scale` into `out`, and optionally computes `next_norm_out`
    /// (`rms_norm(out, next_attn_norm)`) in registers in a single dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_sum_norm_combine_scale_fused(
        &self,
        cmd: &CommandBatch<'_>,
        moe_partial: &MetalBuffer,
        post_norm_2: &BufferView,
        tmp_mlp: &BufferView,
        post_ffw_norm_1: &BufferView,
        post_norm: &BufferView,
        attn_out: &BufferView,
        out: &BufferView,
        next_attn_norm: Option<&BufferView>,
        next_norm_out: Option<&BufferView>,
        hidden_size: u32,
        top_k: u32,
        n_tok: u32,
        eps: f32,
        output_scale: f32,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::Moe,
            "moe_sum_norm_combine_scale_fused",
        ))?;
        let has_next = next_attn_norm.is_some() && next_norm_out.is_some();
        let params = MoeReduceParams {
            hidden_size,
            top_k,
            n_tok,
            eps,
            output_scale,
            has_next_norm: u32::from(has_next),
            _pad1: 0,
            _pad2: 0,
        };
        cmd.set_pipeline(&pso);
        cmd.set_buffer(0, moe_partial, 0);
        cmd.set_view(1, post_norm_2);
        cmd.set_view(2, tmp_mlp);
        cmd.set_view(3, post_ffw_norm_1);
        cmd.set_view(4, post_norm);
        cmd.set_view(5, attn_out);
        if let (Some(nw), Some(no)) = (next_attn_norm, next_norm_out) {
            cmd.set_view(6, nw);
            cmd.set_view(7, out);
            cmd.set_view(8, no);
        } else {
            cmd.set_view(6, post_norm);
            cmd.set_view(7, out);
            cmd.set_view(8, out);
        }
        cmd.set_bytes(9, &params);
        cmd.dispatch_threadgroups([n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// Grouped MoE prefill for batched prompts (`n_tok * top_k <= 4096`).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_prefill_forward(
        &self,
        cmd: &CommandBatch<'_>,
        router_qtype: QuantType,
        gu_qtype: QuantType,
        down_qtype: QuantType,
        separate_gu: bool,
        attn_out: &BufferView,
        x_moe: &BufferView,
        gate_inp_weight: &BufferView,
        gate_inp_scale: &BufferView,
        down_exps_scale: &BufferView,
        w_gate_or_gu: &BufferView,
        w_up_sep: Option<&BufferView>,
        w_down: &BufferView,
        topk_experts_buf: &MetalBuffer,
        topk_weights_buf: &MetalBuffer,
        prefill_plan: &MetalBuffer,
        inter_bucket: &MetalBuffer,
        moe_partial: &MetalBuffer,
        hidden_size: u32,
        moe_ff: u32,
        n_experts: u32,
        top_k: u32,
        n_tok: u32,
        eps: f32,
    ) -> Result<(), MetalError> {
        self.moe_prefill_route(
            cmd,
            router_qtype,
            attn_out,
            gate_inp_weight,
            gate_inp_scale,
            down_exps_scale,
            topk_experts_buf,
            topk_weights_buf,
            inter_bucket,
            moe_partial,
            hidden_size,
            moe_ff,
            n_experts,
            top_k,
            n_tok,
            eps,
        )?;
        let rp = MoePrefillRouterParams {
            hidden_size,
            n_experts,
            top_k,
            n_tok,
            moe_ff,
            eps,
            _pad0: 0,
            _pad1: 0,
        };

        let p_build = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::Prefill,
            "moe_prefill_build_tiles",
        ))?;
        cmd.set_pipeline(&p_build);
        cmd.set_buffer(0, topk_experts_buf, 0);
        cmd.set_buffer(1, topk_weights_buf, 0);
        cmd.set_buffer(2, prefill_plan, 0);
        cmd.set_bytes(3, &rp);
        cmd.dispatch_threadgroups([1, 1, 1], [256, 1, 1]);
        cmd.memory_barrier_buffers();

        let gp = MoeGroupedParams {
            hidden_size,
            moe_ff,
            top_k,
            n_tok,
        };
        let p_gu = self.cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::Prefill,
            fn_name: "moe_prefill_gu",
            quant_type: gu_qtype,
            separate_gu,
            fp16_acc: self.fp16_acc,
            ..Default::default()
        })?;
        cmd.set_pipeline(&p_gu);
        cmd.set_view(0, x_moe);
        cmd.set_view(1, w_gate_or_gu);
        if let Some(wu) = w_up_sep {
            cmd.set_view(2, wu);
        } else {
            cmd.set_view(2, w_gate_or_gu);
        }
        cmd.set_buffer(3, prefill_plan, 0);
        cmd.set_buffer(4, inter_bucket, 0);
        cmd.set_bytes(5, &gp);
        cmd.dispatch_indirect(prefill_plan, 0, [256, 1, 1]);
        cmd.memory_barrier_buffers();

        let p_down = self.cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::Prefill,
            fn_name: "moe_prefill_down",
            quant_type: down_qtype,
            fp16_acc: self.fp16_acc,
            ..Default::default()
        })?;
        cmd.set_pipeline(&p_down);
        cmd.set_buffer(0, inter_bucket, 0);
        cmd.set_view(1, w_down);
        cmd.set_buffer(2, prefill_plan, 0);
        cmd.set_buffer(3, moe_partial, 0);
        cmd.set_bytes(4, &gp);
        cmd.dispatch_indirect(prefill_plan, 16, [256, 1, 1]);
        Ok(())
    }

    /// The router of a prefill window: writes the chosen experts and their weights (softmax over
    /// all experts, renormalized over the top k, times `down_exps_scale`) at `[t * top_k + k]`.
    /// `inter_bucket` and `moe_partial` are scratch here.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_prefill_route(
        &self,
        cmd: &CommandBatch<'_>,
        router_qtype: QuantType,
        attn_out: &BufferView,
        gate_inp_weight: &BufferView,
        gate_inp_scale: &BufferView,
        down_exps_scale: &BufferView,
        topk_experts_buf: &MetalBuffer,
        topk_weights_buf: &MetalBuffer,
        inter_bucket: &MetalBuffer,
        moe_partial: &MetalBuffer,
        hidden_size: u32,
        moe_ff: u32,
        n_experts: u32,
        top_k: u32,
        n_tok: u32,
        eps: f32,
    ) -> Result<(), MetalError> {
        let r = MoeRoute {
            router_qtype,
            attn_out,
            gate_inp_weight,
            gate_inp_scale,
            down_exps_scale,
            topk_experts: topk_experts_buf,
            topk_weights: topk_weights_buf,
            inter_bucket,
            moe_partial,
            hidden_size,
            moe_ff,
            n_experts,
            top_k,
            n_tok,
            eps,
        };
        if (n_tok as usize) * (top_k as usize) > MOE_PREFILL_MAX_PAIRS {
            return Err(MetalError::InvalidParams(format!(
                "moe_prefill_forward requires n_tok*top_k <= {MOE_PREFILL_MAX_PAIRS}, got {}",
                n_tok * top_k
            )));
        }
        if self.moe_route_in_steps(&r) {
            for step in 0..3 {
                self.moe_route_step(cmd, &r, step)?;
                cmd.memory_barrier_buffers();
            }
        } else {
            let p_router = self.cache.get_pipeline(PipelineKey::with_quant(
                ShaderSuite::Prefill,
                "moe_prefill_router",
                router_qtype,
            ))?;
            cmd.set_pipeline(&p_router);
            cmd.set_view(0, attn_out);
            cmd.set_view(1, gate_inp_weight);
            cmd.set_view(2, gate_inp_scale);
            cmd.set_view(3, down_exps_scale);
            cmd.set_buffer(4, topk_experts_buf, 0);
            cmd.set_buffer(5, topk_weights_buf, 0);
            cmd.set_bytes(6, &r.params());
            cmd.dispatch_threadgroups([n_tok, 1, 1], [256, 1, 1]);
            cmd.memory_barrier_buffers();
        }

        Ok(())
    }

    /// Whether `moe_prefill_route` runs this window as three steps (`moe_route_step`): the norm
    /// of the router input, the router GEMM and the top-k pick.
    pub fn moe_route_in_steps(&self, r: &MoeRoute<'_>) -> bool {
        (r.n_tok as usize) * (r.top_k as usize) <= MOE_PREFILL_MAX_PAIRS
            && r.n_tok >= 16
            && r.hidden_size >= 32
            && r.hidden_size.is_multiple_of(32)
            && r.moe_partial.len() >= (r.n_tok as usize) * (r.hidden_size as usize) * 4
            && r.inter_bucket.len() >= (r.n_tok as usize) * (r.n_experts as usize) * 4
    }

    /// One step of `moe_prefill_route` with no barrier around it: 0 writes the normed router
    /// input into `moe_partial`, 1 the logits into `inter_bucket`, 2 the picked experts and
    /// their weights. Each step reads what the one before wrote, so the caller puts a barrier
    /// between them and may issue other work that leaves those buffers alone next to a step.
    pub fn moe_route_step(&self, cmd: &CommandBatch<'_>, r: &MoeRoute<'_>, step: u32) -> Result<(), MetalError> {
        let rp = r.params();
        match step {
            0 => {
                let p_prep = self.cache.get_pipeline(PipelineKey::simple(
                    ShaderSuite::Prefill,
                    "moe_prefill_router_prep",
                ))?;
                cmd.set_pipeline(&p_prep);
                cmd.set_view(0, r.attn_out);
                cmd.set_view(1, r.gate_inp_scale);
                cmd.set_buffer(2, r.moe_partial, 0);
                cmd.set_bytes(3, &rp);
                cmd.dispatch_threadgroups([r.n_tok, 1, 1], [256, 1, 1]);
            }
            1 => {
                self.dispatch_prefill_gemm_raw(
                    cmd,
                    r.router_qtype,
                    r.gate_inp_weight,
                    r.moe_partial,
                    0,
                    r.inter_bucket,
                    0,
                    r.n_experts,
                    r.hidden_size,
                    r.n_tok,
                )?;
            }
            _ => {
                let p_topk = self.cache.get_pipeline(PipelineKey::simple(
                    ShaderSuite::Prefill,
                    "moe_prefill_router_topk",
                ))?;
                cmd.set_pipeline(&p_topk);
                cmd.set_buffer(0, r.inter_bucket, 0);
                cmd.set_view(1, r.down_exps_scale);
                cmd.set_buffer(2, r.topk_experts, 0);
                cmd.set_buffer(3, r.topk_weights, 0);
                cmd.set_bytes(4, &rp);
                cmd.dispatch_threadgroups([r.n_tok, 1, 1], [32, 1, 1]);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_logits(
        &self,
        cmd: &CommandBatch<'_>,
        qtype: QuantType,
        use_softcap: bool,
        token_embd: &BufferView,
        h_final: &BufferView,
        logits_out: &MetalBuffer,
        vocab_size: u32,
        hidden_size: u32,
        n_tok: u32,
        softcap: f32,
    ) -> Result<(), MetalError> {
        Self::validate_verify_n_tok("lm_head_logits", n_tok)?;
        let key = PipelineKey {
            suite: ShaderSuite::LmHead,
            fn_name: "lm_head_logits",
            quant_type: qtype,
            n_tok,
            use_softcap,
            fp16_acc: self.fp16_acc,
            ..Default::default()
        };
        let pso = self.cache.get_pipeline(key)?;
        let params = LmHeadParams {
            vocab_size,
            hidden_size,
            n_tok,
            softcap,
        };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, token_embd);
        cmd.set_view(1, h_final);
        cmd.set_buffer(2, logits_out, 0);
        cmd.set_bytes(3, &params);
        let rpt = if n_tok == 1 { 4 } else { 2 };
        cmd.dispatch_threadgroups([vocab_size.div_ceil(rpt), 1, 1], [64, 1, 1]);
        Ok(())
    }

    /// Fused two-stage GPU argmax on LM-head without softcap or 1 MB logits writeback!
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_argmax(
        &self,
        cmd: &CommandBatch<'_>,
        qtype: QuantType,
        token_embd: &BufferView,
        h_final: &BufferView,
        partial_vals: &MetalBuffer,
        partial_idxs: &MetalBuffer,
        out_tokens: &MetalBuffer,
        vocab_size: u32,
        hidden_size: u32,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        self.lm_head_argmax_inner(
            cmd,
            qtype,
            token_embd,
            h_final,
            partial_vals,
            partial_idxs,
            out_tokens,
            0,
            vocab_size,
            hidden_size,
            n_tok,
        )
    }

    /// Same as `lm_head_argmax`, writing output token IDs into a `BufferView` (e.g. `draft_tokens.view(k * 4, 4)`).
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_argmax_view(
        &self,
        cmd: &CommandBatch<'_>,
        qtype: QuantType,
        token_embd: &BufferView,
        h_final: &BufferView,
        partial_vals: &MetalBuffer,
        partial_idxs: &MetalBuffer,
        out_tokens: &BufferView,
        vocab_size: u32,
        hidden_size: u32,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        self.lm_head_argmax_inner(
            cmd,
            qtype,
            token_embd,
            h_final,
            partial_vals,
            partial_idxs,
            &out_tokens.buffer,
            out_tokens.offset,
            vocab_size,
            hidden_size,
            n_tok,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_argmax_stage1(
        &self,
        cmd: &CommandBatch<'_>,
        op: &str,
        qtype: QuantType,
        token_embd: &BufferView,
        h_final: &BufferView,
        partial_vals: &MetalBuffer,
        partial_idxs: &MetalBuffer,
        vocab_size: u32,
        hidden_size: u32,
        n_tok: u32,
    ) -> Result<u32, MetalError> {
        Self::validate_verify_n_tok(op, n_tok)?;
        let (fn_name, rows_per_tg, tg_threads) = if n_tok == 1 {
            ("lm_head_argmax_stage1", LM_ARGMAX_ROWS_PER_TG, 64u32)
        } else {
            ("lm_head_argmax_stage1_ntok", LM_ARGMAX_ROWS_PER_TG, 256u32)
        };
        let n_groups = vocab_size.div_ceil(rows_per_tg);
        let p1 = self.cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::LmHead,
            fn_name,
            quant_type: qtype,
            n_tok,
            fp16_acc: self.fp16_acc,
            ..Default::default()
        })?;
        let lp = LmHeadParams {
            vocab_size,
            hidden_size,
            n_tok,
            softcap: 0.0,
        };
        cmd.set_pipeline(&p1);
        cmd.set_view(0, token_embd);
        cmd.set_view(1, h_final);
        cmd.set_buffer(2, partial_vals, 0);
        cmd.set_buffer(3, partial_idxs, 0);
        cmd.set_bytes(4, &lp);
        if n_tok > 1 {
            let chunk_cap = if n_tok <= 4 { 1536 } else { 1024 };
            cmd.set_threadgroup_memory(0, (n_tok as usize) * chunk_cap * 2);
        }
        cmd.dispatch_threadgroups([n_groups, 1, 1], [tg_threads, 1, 1]);
        cmd.memory_barrier_buffers();
        Ok(n_groups)
    }

    #[allow(clippy::too_many_arguments)]
    fn lm_head_argmax_inner(
        &self,
        cmd: &CommandBatch<'_>,
        qtype: QuantType,
        token_embd: &BufferView,
        h_final: &BufferView,
        partial_vals: &MetalBuffer,
        partial_idxs: &MetalBuffer,
        out_tokens: &MetalBuffer,
        out_offset: usize,
        vocab_size: u32,
        hidden_size: u32,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        let n_groups = self.encode_argmax_stage1(
            cmd,
            "lm_head_argmax",
            qtype,
            token_embd,
            h_final,
            partial_vals,
            partial_idxs,
            vocab_size,
            hidden_size,
            n_tok,
        )?;
        let p2 = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::LmHead,
            "lm_head_argmax_stage2",
        ))?;
        let ap = ArgmaxStage2Params {
            count: n_groups,
            n_tok,
            _pad0: 0,
            _pad1: 0,
        };
        cmd.set_pipeline(&p2);
        cmd.set_buffer(0, partial_vals, 0);
        cmd.set_buffer(1, partial_idxs, 0);
        cmd.set_buffer(2, out_tokens, out_offset);
        cmd.set_bytes(3, &ap);
        cmd.dispatch_threadgroups([1, n_tok, 1], [256, 1, 1]);
        Ok(())
    }

    /// Stage 2 append-only helper: reduces `partial_vals`/`partial_idxs` on GPU, writes `next_tok_buf[0..n_tok]`,
    /// appends `out_history[(pos - base_pos) + 0..n_tok]`, and optionally advances `step_pos_buf[0] += n_tok`.
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_argmax_stage2_append(
        &self,
        cmd: &CommandBatch<'_>,
        partial_vals: &MetalBuffer,
        partial_idxs: &MetalBuffer,
        out_history: &MetalBuffer,
        next_tok_buf: &MetalBuffer,
        step_pos_buf: &MetalBuffer,
        count: u32,
        n_tok: u32,
        base_pos: u32,
        advance_pos: bool,
    ) -> Result<(), MetalError> {
        let p2 = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::LmHead,
            "lm_head_argmax_stage2_append",
        ))?;
        let ap = ArgmaxAppendParams {
            count,
            n_tok,
            base_pos,
            advance_pos: u32::from(advance_pos),
        };
        cmd.set_pipeline(&p2);
        cmd.set_buffer(0, partial_vals, 0);
        cmd.set_buffer(1, partial_idxs, 0);
        cmd.set_buffer(2, out_history, 0);
        cmd.set_buffer(3, next_tok_buf, 0);
        cmd.set_buffer(4, step_pos_buf, 0);
        cmd.set_bytes(5, &ap);
        cmd.dispatch_threadgroups([1, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// Fused LM-head + GPU argmax that appends to `out_history`, updates `next_tok_buf`,
    /// and optionally increments `step_pos_buf[0]` with zero CPU sync.
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_argmax_append(
        &self,
        cmd: &CommandBatch<'_>,
        qtype: QuantType,
        token_embd: &BufferView,
        h_final: &BufferView,
        partial_vals: &MetalBuffer,
        partial_idxs: &MetalBuffer,
        out_history: &MetalBuffer,
        next_tok_buf: &MetalBuffer,
        step_pos_buf: &MetalBuffer,
        vocab_size: u32,
        hidden_size: u32,
        n_tok: u32,
        base_pos: u32,
        advance_pos: bool,
    ) -> Result<(), MetalError> {
        let n_groups = self.encode_argmax_stage1(
            cmd,
            "lm_head_argmax_append",
            qtype,
            token_embd,
            h_final,
            partial_vals,
            partial_idxs,
            vocab_size,
            hidden_size,
            n_tok,
        )?;
        self.lm_head_argmax_stage2_append(
            cmd,
            partial_vals,
            partial_idxs,
            out_history,
            next_tok_buf,
            step_pos_buf,
            n_groups,
            n_tok,
            base_pos,
            advance_pos,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn logits_argmax(
        &self,
        cmd: &CommandBatch<'_>,
        logits: &MetalBuffer,
        partial_vals: &MetalBuffer,
        partial_idxs: &MetalBuffer,
        out_tokens: &MetalBuffer,
        vocab_size: u32,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        let n_groups = vocab_size.div_ceil(1024);
        let p1 = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::LmHead,
            "logits_argmax_stage1",
        ))?;
        let ap1 = ArgmaxStage2Params {
            count: vocab_size,
            n_tok,
            _pad0: 0,
            _pad1: 0,
        };
        cmd.set_pipeline(&p1);
        cmd.set_buffer(0, logits, 0);
        cmd.set_buffer(1, partial_vals, 0);
        cmd.set_buffer(2, partial_idxs, 0);
        cmd.set_bytes(3, &ap1);
        cmd.dispatch_threadgroups([n_groups, n_tok, 1], [256, 1, 1]);
        cmd.memory_barrier_buffers();

        let p2 = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::LmHead,
            "lm_head_argmax_stage2",
        ))?;
        let ap2 = ArgmaxStage2Params {
            count: n_groups,
            n_tok,
            _pad0: 0,
            _pad1: 0,
        };
        cmd.set_pipeline(&p2);
        cmd.set_buffer(0, partial_vals, 0);
        cmd.set_buffer(1, partial_idxs, 0);
        cmd.set_buffer(2, out_tokens, 0);
        cmd.set_bytes(3, &ap2);
        cmd.dispatch_threadgroups([1, n_tok, 1], [256, 1, 1]);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn assistant_build_xh(
        &self,
        cmd: &CommandBatch<'_>,
        main_embd_qtype: QuantType,
        main_tok_embd: &BufferView,
        h_nextn: &BufferView,
        xh_out: &BufferView,
        d_main: u32,
        d_draft: u32,
        token_id: u32,
        embed_scale: f32,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::with_quant(
            ShaderSuite::Assistant,
            "assistant_build_xh",
            main_embd_qtype,
        ))?;
        let params = AssistantPreProjParams {
            d_main,
            d_draft,
            token_id,
            embed_scale,
        };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, main_tok_embd);
        cmd.set_view(1, h_nextn);
        cmd.set_view(2, xh_out);
        cmd.set_bytes(3, &params);
        cmd.dispatch_threadgroups([1, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// Reads `token_ids[token_index]` on GPU so multi-step MTP runs in a single `CommandBatch` with zero CPU sync.
    #[allow(clippy::too_many_arguments)]
    pub fn assistant_build_xh_from_buf(
        &self,
        cmd: &CommandBatch<'_>,
        main_embd_qtype: QuantType,
        main_tok_embd: &BufferView,
        h_nextn: &BufferView,
        token_ids: &BufferView,
        token_index: u32,
        xh_out: &BufferView,
        d_main: u32,
        d_draft: u32,
        embed_scale: f32,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::with_quant(
            ShaderSuite::Assistant,
            "assistant_build_xh_from_buf",
            main_embd_qtype,
        ))?;
        let params = AssistantPreProjParams {
            d_main,
            d_draft,
            token_id: token_index,
            embed_scale,
        };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, main_tok_embd);
        cmd.set_view(1, h_nextn);
        cmd.set_view(2, token_ids);
        cmd.set_view(3, xh_out);
        cmd.set_bytes(4, &params);
        cmd.dispatch_threadgroups([1, 1, 1], [256, 1, 1]);
        Ok(())
    }

    pub fn assistant_q_norm_rope(
        &self,
        cmd: &CommandBatch<'_>,
        is_swa: bool,
        q: &BufferView,
        q_norm_w: &BufferView,
        rope_freqs: Option<&BufferView>,
        params: AssistantQNormRopeParams,
    ) -> Result<(), MetalError> {
        let key = PipelineKey {
            suite: ShaderSuite::Assistant,
            fn_name: "assistant_q_norm_rope",
            is_swa,
            ..Default::default()
        };
        let pso = self.cache.get_pipeline(key)?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, q);
        cmd.set_view(1, q_norm_w);
        if let Some(rf) = rope_freqs {
            cmd.set_view(2, rf);
        } else {
            cmd.set_view(2, q_norm_w);
        }
        cmd.set_bytes(3, &params);
        cmd.dispatch_threadgroups([params.n_q_heads, 1, 1], [256, 1, 1]);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_add_res_scale(
        &self,
        cmd: &CommandBatch<'_>,
        x: &BufferView,
        norm_w: &BufferView,
        residual: &BufferView,
        out: &BufferView,
        hidden_size: u32,
        n_tok: u32,
        eps: f32,
        layer_output_scale: f32,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::Assistant,
            "rmsnorm_add_res_scale",
        ))?;
        let params = ScaleAddResParams {
            hidden_size,
            n_tok,
            eps,
            layer_output_scale,
        };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, x);
        cmd.set_view(1, norm_w);
        cmd.set_view(2, residual);
        cmd.set_view(3, out);
        cmd.set_bytes(4, &params);
        cmd.dispatch_threadgroups([n_tok, 1, 1], [256, 1, 1]);
        Ok(())
    }

    pub fn copy_f32_slice(
        &self,
        cmd: &CommandBatch<'_>,
        src: &BufferView,
        dst: &BufferView,
        src_offset_elems: u32,
        dst_offset_elems: u32,
        count_elems: u32,
    ) -> Result<(), MetalError> {
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::Assistant,
            "copy_f32_slice",
        ))?;
        let params = CopySliceParams {
            src_offset_elems,
            dst_offset_elems,
            count_elems,
            _pad: 0,
        };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, src);
        cmd.set_view(1, dst);
        cmd.set_bytes(2, &params);
        cmd.dispatch_threadgroups([count_elems.div_ceil(256), 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// Sub-millisecond assistant LM-head shortlist projection returning exact softmax top-1 `(token_id, prob)`
    /// over `shortlist_ids[0..v_short]` with zero CPU logits transfer.
    #[allow(clippy::too_many_arguments)]
    pub fn assistant_shortlist_lm_head_argmax(
        &self,
        cmd: &CommandBatch<'_>,
        qtype: QuantType,
        draft_lm_head: &BufferView,
        shortlist_ids: &BufferView,
        h_draft: &BufferView,
        out_token: &BufferView,
        out_prob: &BufferView,
        v_short: u32,
        d_draft: u32,
        softcap: f32,
    ) -> Result<(), MetalError> {
        if v_short == 0 {
            return Err(MetalError::InvalidParams(
                "assistant_shortlist_lm_head_argmax: v_short must be > 0".into(),
            ));
        }
        let n_groups = v_short.div_ceil(SHORTLIST_ROWS_PER_TG);
        if n_groups > SHORTLIST_MAX_GROUPS {
            return Err(MetalError::InvalidParams(format!(
                "assistant_shortlist_lm_head_argmax: v_short={v_short} exceeds max {}",
                SHORTLIST_MAX_GROUPS * SHORTLIST_ROWS_PER_TG
            )));
        }
        let tg_mem = (d_draft as usize) * 4;
        if tg_mem > 32_768 {
            return Err(MetalError::InvalidParams(format!(
                "assistant_shortlist_lm_head_argmax: d_draft={d_draft} exceeds TG sX cap 8192"
            )));
        }

        let p1 = self.cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::Assistant,
            fn_name: "assistant_shortlist_lm_head_stage1",
            quant_type: qtype,
            use_softcap: softcap > 0.0,
            ..Default::default()
        })?;
        let params1 = AssistantShortlistParams {
            v_short,
            d_draft,
            softcap,
            count: n_groups,
        };
        cmd.set_pipeline(&p1);
        cmd.set_view(0, draft_lm_head);
        cmd.set_view(1, shortlist_ids);
        cmd.set_view(2, h_draft);
        cmd.set_buffer(3, &self.shortlist_partial_vals, 0);
        cmd.set_buffer(4, &self.shortlist_partial_idxs, 0);
        cmd.set_buffer(5, &self.shortlist_partial_sum_exp, 0);
        cmd.set_bytes(6, &params1);
        cmd.set_threadgroup_memory(0, tg_mem);
        cmd.dispatch_threadgroups([n_groups, 1, 1], [256, 1, 1]);
        cmd.memory_barrier_buffers();

        let p2 = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::Assistant,
            "assistant_shortlist_lm_head_stage2",
        ))?;
        cmd.set_pipeline(&p2);
        cmd.set_buffer(0, &self.shortlist_partial_vals, 0);
        cmd.set_buffer(1, &self.shortlist_partial_idxs, 0);
        cmd.set_buffer(2, &self.shortlist_partial_sum_exp, 0);
        cmd.set_view(3, out_token);
        cmd.set_view(4, out_prob);
        cmd.set_bytes(5, &params1);
        cmd.dispatch_threadgroups([1, 1, 1], [256, 1, 1]);
        Ok(())
    }

    // ========================================================================
    // .loopy-pack Aligned uint4 / MMA / Split-Plane Q6_K Kernels
    // ========================================================================

    /// High-bandwidth `n_tok = 1` GEMV over `LoopyQ4_0` using 128-bit `uint4` + `half4` loads.
    pub fn quant_packed_gemv_q4_0(
        &self,
        cmd: &CommandBatch<'_>,
        w: PackedQ4_0View<'_>,
        x: &BufferView,
        y: &BufferView,
    ) -> Result<(), MetalError> {
        if w.n_rows == 0 {
            return Ok(());
        }
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::QuantPacked,
            "quant_packed_gemv_q4_0",
        ))?;
        let params = PackedLinearParams {
            n_rows: w.n_rows,
            n_cols: w.n_cols,
            n_tok: 1,
            _pad: 0,
        };
        let row_tiles = w.n_rows.div_ceil(4);
        cmd.set_pipeline(&pso);
        cmd.set_view(0, w.qs);
        cmd.set_view(1, w.scales);
        cmd.set_view(2, x);
        cmd.set_view(3, y);
        cmd.set_bytes(4, &params);
        cmd.dispatch_threadgroups([row_tiles.div_ceil(4), 1, 1], [128, 1, 1]);
        Ok(())
    }

    /// High-reuse 32-row/TG verify GEMV over `LoopyQ4_0` (`n_tok = 1..=8`, XOR-swizzled TG `sX`).
    /// `fp16_sx = true` selects FP16 `sX` (`hsx`, 2x higher TG block capacity); `false` selects FP32 `sX` (`fsx`).
    pub fn quant_packed_gemv_ntok_q4_0(
        &self,
        cmd: &CommandBatch<'_>,
        w: PackedQ4_0View<'_>,
        x: &BufferView,
        y: &BufferView,
        n_tok: u32,
        fp16_sx: bool,
    ) -> Result<(), MetalError> {
        if n_tok == 0 || w.n_rows == 0 {
            return Ok(());
        }
        let max_tok = if fp16_sx { 16 } else { 8 };
        if n_tok > max_tok || w.n_cols < 32 || !w.n_cols.is_multiple_of(32) {
            return Err(MetalError::InvalidParams(format!(
                "quant_packed_gemv_ntok_q4_0: invalid n_tok={n_tok} or n_cols={} (need 1..={max_tok}, multiple of 32)",
                w.n_cols
            )));
        }
        let (n_slices, n_tok_fc) = if fp16_sx && n_tok > 8 { (2u32, 8u32) } else { (1u32, n_tok) };
        let fn_name = if fp16_sx {
            "quant_packed_gemv_ntok_hsx_q4_0"
        } else {
            "quant_packed_gemv_ntok_fsx_q4_0"
        };
        let pso = self.cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::QuantPacked,
            fn_name,
            n_tok: n_tok_fc,
            ..Default::default()
        })?;
        let chunk_cap = if fp16_sx {
            if n_tok_fc <= 4 { 2048usize } else if n_tok_fc <= 8 { 1024usize } else { 512usize }
        } else if n_tok <= 2 {
            2048usize
        } else if n_tok <= 4 {
            1024usize
        } else {
            512usize
        };
        let tg_bytes = (n_tok_fc as usize) * chunk_cap * if fp16_sx { 2 } else { 4 };
        let params = PackedLinearParams {
            n_rows: w.n_rows,
            n_cols: w.n_cols,
            n_tok,
            _pad: 0,
        };
        let row_tiles = w.n_rows.div_ceil(4);
        cmd.set_pipeline(&pso);
        cmd.set_view(0, w.qs);
        cmd.set_view(1, w.scales);
        cmd.set_view(2, x);
        cmd.set_view(3, y);
        cmd.set_bytes(4, &params);
        cmd.set_threadgroup_memory(0, tg_bytes);
        cmd.dispatch_threadgroups([row_tiles.div_ceil(8), n_slices, 1], [256, 1, 1]);
        Ok(())
    }

    /// Small-batch `n_tok = 2..=16` `simdgroup_half8x8 -> simdgroup_float8x8` MMA over `LoopyQ4_0` (`BN=32, BK=128`).
    pub fn quant_packed_mma_q4_0(
        &self,
        cmd: &CommandBatch<'_>,
        w: PackedQ4_0View<'_>,
        x: &BufferView,
        y: &BufferView,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 || w.n_rows == 0 {
            return Ok(());
        }
        if n_tok > 16 {
            return Err(MetalError::InvalidParams(format!(
                "quant_packed_mma_q4_0: n_tok={n_tok} exceeds 16"
            )));
        }
        let pso = self.cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::QuantPacked,
            fn_name: "quant_packed_mma_q4_0",
            n_tok: if n_tok <= 8 { 8 } else { 16 },
            ..Default::default()
        })?;
        let params = PackedLinearParams {
            n_rows: w.n_rows,
            n_cols: w.n_cols,
            n_tok,
            _pad: 0,
        };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, w.qs);
        cmd.set_view(1, w.scales);
        cmd.set_view(2, x);
        cmd.set_view(3, y);
        cmd.set_bytes(4, &params);
        let tg_bytes = if n_tok <= 8 { 5440usize * 2 } else { 6528usize * 2 };
        cmd.set_threadgroup_memory(0, tg_bytes);
        cmd.dispatch_threadgroups([w.n_rows.div_ceil(32), 1, 1], [128, 1, 1]);
        Ok(())
    }

    /// Double-buffered `BM=64, BN=64, BK=32` prefill GEMM directly over `LoopyQ4_0`.
    pub fn prefill_packed_gemm_q4_0_64x64(
        &self,
        cmd: &CommandBatch<'_>,
        w: PackedQ4_0View<'_>,
        x: &BufferView,
        y: &BufferView,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 || w.n_rows == 0 {
            return Ok(());
        }
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::QuantPacked,
            "prefill_packed_gemm_q4_0_64x64",
        ))?;
        let params = PackedLinearParams {
            n_rows: w.n_rows,
            n_cols: w.n_cols,
            n_tok,
            _pad: 0,
        };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, w.qs);
        cmd.set_view(1, w.scales);
        cmd.set_view(2, x);
        cmd.set_view(3, y);
        cmd.set_bytes(4, &params);
        cmd.dispatch_threadgroups([w.n_rows.div_ceil(64), n_tok.div_ceil(64), 1], [256, 1, 1]);
        Ok(())
    }

    /// Unified dispatcher over `LoopyQ4_0` across `n_tok = 1..inf`:
    /// `1` -> 128-bit `uint4` GEMV (`340+ GB/s`); `2..=8` with `n_rows <= 1024` -> 4-row/TG split-K;
    /// `2..=16` -> XOR-swizzled TG FP16-`sX` GEMV (`hsx`, up to `200+ GB/s`); `>16` -> double-buffered `64x64`.
    pub fn linear_packed_q4_0(
        &self,
        cmd: &CommandBatch<'_>,
        w: PackedQ4_0View<'_>,
        x: &BufferView,
        y: &BufferView,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        match n_tok {
            0 => Ok(()),
            1 => self.quant_packed_gemv_q4_0(cmd, w, x, y),
            2..=8 if w.n_rows <= 1024 && w.n_cols >= 32 && w.n_cols.is_multiple_of(32) => {
                if w.n_rows == 0 {
                    return Ok(());
                }
                let pso = self.cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::QuantPacked,
                    fn_name: "quant_packed_gemv_4r_k4_q4_0",
                    n_tok,
                    fp16_acc: self.fp16_acc,
                    ..Default::default()
                })?;
                let params = PackedLinearParams {
                    n_rows: w.n_rows,
                    n_cols: w.n_cols,
                    n_tok,
                    _pad: 0,
                };
                cmd.set_pipeline(&pso);
                cmd.set_view(0, w.qs);
                cmd.set_view(1, w.scales);
                cmd.set_view(2, x);
                cmd.set_view(3, y);
                cmd.set_bytes(4, &params);
                cmd.dispatch_threadgroups([w.n_rows.div_ceil(4), 1, 1], [128, 1, 1]);
                Ok(())
            }
            2..=16 if w.n_cols >= 32 && w.n_cols.is_multiple_of(32) => {
                self.quant_packed_gemv_ntok_q4_0(cmd, w, x, y, n_tok, true)
            }
            2..=16 => self.quant_packed_mma_q4_0(cmd, w, x, y, n_tok),
            _ => self.prefill_packed_gemm_q4_0_64x64(cmd, w, x, y, n_tok),
        }
    }

    /// Fused Q/K/V projection over `LoopyQ4_0` across `n_tok = 1..inf` (reads `x_norm` once).
    #[allow(clippy::too_many_arguments)]
    pub fn quant_packed_qkv_q4_0(
        &self,
        cmd: &CommandBatch<'_>,
        k_eq_v: bool,
        x_norm: &BufferView,
        w_q: PackedQ4_0View<'_>,
        w_k: PackedQ4_0View<'_>,
        w_v: Option<PackedQ4_0View<'_>>,
        q_out: &BufferView,
        k_out: &BufferView,
        v_out: &BufferView,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 {
            return Ok(());
        }
        let wv = w_v.unwrap_or(w_k);
        let params = PackedQkvParams {
            q_rows: w_q.n_rows,
            k_rows: w_k.n_rows,
            v_rows: if k_eq_v { 0 } else { wv.n_rows },
            n_cols: w_q.n_cols,
            n_tok,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let (fn_name, grid, tg_threads, n_tok_fc, fp16_acc, tg_bytes) = if n_tok == 1 {
            let total_tiles =
                w_q.n_rows.div_ceil(4) + w_k.n_rows.div_ceil(4) + if k_eq_v { 0 } else { wv.n_rows.div_ceil(4) };
            ("quant_packed_qkv_q4_0", [total_tiles.div_ceil(4), 1, 1], 128u32, 1u32, false, 0usize)
        } else if n_tok <= 16 && w_q.n_cols >= 32 && w_q.n_cols.is_multiple_of(32) {
            let total_rows = w_q.n_rows + w_k.n_rows + if k_eq_v { 0 } else { wv.n_rows };
            if n_tok > 8 && total_rows >= 4096 {
                let total_blocks =
                    w_q.n_rows.div_ceil(64) + w_k.n_rows.div_ceil(64) + if k_eq_v { 0 } else { wv.n_rows.div_ceil(64) };
                (
                    "quant_packed_qkv_mma64_q4_0",
                    [total_blocks, 1, 1],
                    128u32,
                    16u32,
                    false,
                    5760usize * 2,
                )
            } else {
                let total_tiles =
                    w_q.n_rows.div_ceil(4) + w_k.n_rows.div_ceil(4) + if k_eq_v { 0 } else { wv.n_rows.div_ceil(4) };
                let n_slices = if n_tok <= 8 { 1u32 } else { 2u32 };
                let n_tok_fc = n_tok.min(8);
                let chunk_cap = if n_tok_fc <= 4 { 2048usize } else { 1024usize };
                (
                    "quant_packed_qkv_ntok_hsx_q4_0",
                    [total_tiles.div_ceil(8), n_slices, 1],
                    256u32,
                    n_tok_fc,
                    false,
                    (n_tok_fc as usize) * chunk_cap * 2,
                )
            }
        } else if n_tok <= 16 {
            let total_blocks =
                w_q.n_rows.div_ceil(32) + w_k.n_rows.div_ceil(32) + if k_eq_v { 0 } else { wv.n_rows.div_ceil(32) };
            (
                "quant_packed_qkv_mma_q4_0",
                [total_blocks, 1, 1],
                128u32,
                if n_tok <= 8 { 8 } else { 16 },
                false,
                if n_tok <= 8 { 5440usize * 2 } else { 6528usize * 2 },
            )
        } else {
            let total_blocks =
                w_q.n_rows.div_ceil(64) + w_k.n_rows.div_ceil(64) + if k_eq_v { 0 } else { wv.n_rows.div_ceil(64) };
            (
                "prefill_packed_qkv_q4_0",
                [total_blocks, n_tok.div_ceil(64), 1],
                256u32,
                1u32,
                false,
                0usize,
            )
        };
        let pso = self.cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::QuantPacked,
            fn_name,
            k_eq_v,
            n_tok: n_tok_fc,
            fp16_acc,
            ..Default::default()
        })?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, x_norm);
        cmd.set_view(1, w_q.qs);
        cmd.set_view(2, w_q.scales);
        cmd.set_view(3, w_k.qs);
        cmd.set_view(4, w_k.scales);
        cmd.set_view(5, wv.qs);
        cmd.set_view(6, wv.scales);
        cmd.set_view(7, q_out);
        cmd.set_view(8, k_out);
        cmd.set_view(9, v_out);
        cmd.set_bytes(10, &params);
        if tg_bytes > 0 {
            cmd.set_threadgroup_memory(0, tg_bytes);
        }
        cmd.dispatch_threadgroups(grid, [tg_threads, 1, 1]);
        Ok(())
    }

    /// Fused `gelu_pytorch_tanh(W_gate @ X) * (W_up @ X)` `BM=64, BN=64` prefill GEMM over `LoopyQ4_0`.
    pub fn prefill_packed_gu_gelu_mul_q4_0_64x64(
        &self,
        cmd: &CommandBatch<'_>,
        w_gate: PackedQ4_0View<'_>,
        w_up: PackedQ4_0View<'_>,
        x: &BufferView,
        inter_out: &BufferView,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 || w_gate.n_rows == 0 {
            return Ok(());
        }
        let pso = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::QuantPacked,
            "prefill_packed_gu_gelu_mul_q4_0_64x64",
        ))?;
        let params = PackedLinearParams {
            n_rows: w_gate.n_rows,
            n_cols: w_gate.n_cols,
            n_tok,
            _pad: 0,
        };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, w_gate.qs);
        cmd.set_view(1, w_gate.scales);
        cmd.set_view(2, w_up.qs);
        cmd.set_view(3, w_up.scales);
        cmd.set_view(4, x);
        cmd.set_view(5, inter_out);
        cmd.set_bytes(6, &params);
        cmd.dispatch_threadgroups([w_gate.n_rows.div_ceil(64), n_tok.div_ceil(64), 1], [256, 1, 1]);
        Ok(())
    }

    /// Fused `gelu_pytorch_tanh(W_gate @ X) * (W_up @ X)` over `LoopyQ4_0` across all `n_tok = 1..inf`:
    /// `1` -> single-pass shared-`x` GEMV; `2..=3` (or `<=8` with `n_rows <= 1024`) -> `4r_k8`;
    /// remaining `2..=16` -> `hsx` (2-slice when `n_tok > 8`); `>16` -> `prefill_packed_gu_gelu_mul_q4_0_64x64`.
    pub fn dense_mlp_gate_up_packed_q4_0(
        &self,
        cmd: &CommandBatch<'_>,
        x_norm: &BufferView,
        w_gate: PackedQ4_0View<'_>,
        w_up: PackedQ4_0View<'_>,
        inter_out: &BufferView,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 || w_gate.n_rows == 0 {
            return Ok(());
        }
        if w_gate.n_rows != w_up.n_rows || w_gate.n_cols != w_up.n_cols {
            return Err(MetalError::InvalidParams(format!(
                "dense_mlp_gate_up_packed_q4_0: gate ({}x{}) vs up ({}x{}) mismatch",
                w_gate.n_rows, w_gate.n_cols, w_up.n_rows, w_up.n_cols
            )));
        }
        if n_tok > 16 {
            return self.prefill_packed_gu_gelu_mul_q4_0_64x64(
                cmd, w_gate, w_up, x_norm, inter_out, n_tok,
            );
        }
        let params = PackedLinearParams {
            n_rows: w_gate.n_rows,
            n_cols: w_gate.n_cols,
            n_tok,
            _pad: 0,
        };
        let (fn_name, grid, tg_threads, n_tok_fc, fp16_acc, tg_bytes) = if n_tok == 1 {
            let row_tiles = w_gate.n_rows.div_ceil(4);
            ("quant_packed_gu_q4_0", [row_tiles.div_ceil(4), 1, 1], 128u32, 1u32, false, 0usize)
        } else if (n_tok <= 3 || (n_tok <= 8 && w_gate.n_rows <= 1024))
            && w_gate.n_cols >= 32
            && w_gate.n_cols.is_multiple_of(32)
        {
            let row_tiles = w_gate.n_rows.div_ceil(4);
            ("quant_packed_gu_4r_k8_q4_0", [row_tiles, 1, 1], 256u32, n_tok, self.fp16_acc, 0usize)
        } else if w_gate.n_cols >= 32 && w_gate.n_cols.is_multiple_of(32) {
            let row_tiles = w_gate.n_rows.div_ceil(4);
            let n_slices = if n_tok <= 8 { 1u32 } else { 2u32 };
            let n_tok_fc = n_tok.min(8);
            let chunk_cap = if n_tok_fc <= 4 { 2048usize } else { 1024usize };
            (
                "quant_packed_gu_ntok_hsx_q4_0",
                [row_tiles.div_ceil(8), n_slices, 1],
                256u32,
                n_tok_fc,
                false,
                (n_tok_fc as usize) * chunk_cap * 2,
            )
        } else {
            (
                "quant_packed_gu_mma_q4_0",
                [w_gate.n_rows.div_ceil(32), 1, 1],
                128u32,
                if n_tok <= 8 { 8 } else { 16 },
                false,
                if n_tok <= 8 { 5440usize * 2 } else { 6528usize * 2 },
            )
        };
        let pso = self.cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::QuantPacked,
            fn_name,
            n_tok: n_tok_fc,
            fp16_acc,
            ..Default::default()
        })?;
        cmd.set_pipeline(&pso);
        cmd.set_view(0, w_gate.qs);
        cmd.set_view(1, w_gate.scales);
        cmd.set_view(2, w_up.qs);
        cmd.set_view(3, w_up.scales);
        cmd.set_view(4, x_norm);
        cmd.set_view(5, inter_out);
        cmd.set_bytes(6, &params);
        if tg_bytes > 0 {
            cmd.set_threadgroup_memory(0, tg_bytes);
        }
        cmd.dispatch_threadgroups(grid, [tg_threads, 1, 1]);
        Ok(())
    }

    fn moe_packed_params(moe: PackedMoeQ4_0View<'_>, top_k: u32, n_tok: u32) -> PackedMoeGroupedParams {
        PackedMoeGroupedParams {
            hidden_size: moe.hidden_size,
            moe_ff: moe.moe_ff,
            top_k,
            n_tok,
            expert_slab_stride: moe.expert_slab_stride,
            gate_qs_off: moe.gate_qs_off,
            up_qs_off: moe.up_qs_off,
            down_qs_off: moe.down_qs_off,
            gate_scales_off: moe.gate_scales_off,
            up_scales_off: moe.up_scales_off,
            down_scales_off: moe.down_scales_off,
            _pad: 0,
        }
    }

    /// Grouped MoE Gate+Up+GeLU*Up over contiguous `LoopyMoeQ4_0` slab (`n_tok = 1..=16`, 32 rows/TG, 128 threads).
    /// Must pair with a `MoePlan` created by `moe_router_and_plan_packed` / `moe_build_plan_from_logits_packed`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gu_grouped_packed(
        &self,
        cmd: &CommandBatch<'_>,
        x_moe: &BufferView,
        moe: PackedMoeQ4_0View<'_>,
        plan: &MetalBuffer,
        inter_out: &MetalBuffer,
        top_k: u32,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        Self::validate_plan_n_tok("moe_gu_grouped_packed", n_tok)?;
        let pso = self.cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::Moe,
            fn_name: "moe_gu_grouped_packed",
            n_tok: if n_tok == 1 { 1 } else if n_tok <= 4 { 4 } else if n_tok <= 8 { 8 } else { 16 },
            ..Default::default()
        })?;
        let params = Self::moe_packed_params(moe, top_k, n_tok);
        cmd.set_pipeline(&pso);
        cmd.set_view(0, x_moe);
        cmd.set_view(1, moe.slab);
        cmd.set_buffer(2, plan, 0);
        cmd.set_buffer(3, inter_out, 0);
        cmd.set_bytes(4, &params);
        if n_tok == 1 {
            cmd.dispatch_indirect(plan, 0, [64, 1, 1]);
        } else {
            let tg_bytes = if n_tok <= 8 { 5632usize * 2 } else { 6528usize * 2 };
            cmd.set_threadgroup_memory(0, tg_bytes);
            cmd.dispatch_indirect(plan, 0, [128, 1, 1]);
        }
        Ok(())
    }

    /// Grouped MoE Down projection over contiguous `LoopyMoeQ4_0` slab (`n_tok = 1..=16`).
    /// Must pair with a `MoePlan` created by `moe_router_and_plan_packed` / `moe_build_plan_from_logits_packed`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_down_grouped_packed(
        &self,
        cmd: &CommandBatch<'_>,
        inter_in: &BufferView,
        moe: PackedMoeQ4_0View<'_>,
        plan: &MetalBuffer,
        moe_partial: &MetalBuffer,
        top_k: u32,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        Self::validate_plan_n_tok("moe_down_grouped_packed", n_tok)?;
        let pso = self.cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::Moe,
            fn_name: "moe_down_grouped_packed",
            n_tok: if n_tok == 1 { 1 } else if n_tok <= 4 { 4 } else if n_tok <= 8 { 8 } else { 16 },
            ..Default::default()
        })?;
        let params = Self::moe_packed_params(moe, top_k, n_tok);
        cmd.set_pipeline(&pso);
        cmd.set_view(0, inter_in);
        cmd.set_view(1, moe.slab);
        cmd.set_buffer(2, plan, 0);
        cmd.set_buffer(3, moe_partial, 0);
        cmd.set_bytes(4, &params);
        if n_tok == 1 {
            cmd.dispatch_indirect(plan, 16, [64, 1, 1]);
        } else {
            let tg_bytes = if n_tok <= 8 { 5632usize * 2 } else { 6528usize * 2 };
            cmd.set_threadgroup_memory(0, tg_bytes);
            cmd.dispatch_indirect(plan, 16, [128, 1, 1]);
        }
        Ok(())
    }

    /// Batched MoE Prefill over `LoopyMoeQ4_0` contiguous slab (`BM=8/16/32/64` MMA + `RouterF16`/`F32` support).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_prefill_forward_packed(
        &self,
        cmd: &CommandBatch<'_>,
        router_qtype: QuantType,
        attn_out: &BufferView,
        x_moe: &BufferView,
        gate_inp_weight: &BufferView,
        gate_inp_scale: &BufferView,
        down_exps_scale: &BufferView,
        moe: PackedMoeQ4_0View<'_>,
        topk_experts_buf: &MetalBuffer,
        topk_weights_buf: &MetalBuffer,
        prefill_plan: &MetalBuffer,
        inter_bucket: &MetalBuffer,
        moe_partial: &MetalBuffer,
        n_tok: u32,
        top_k: u32,
        eps: f32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 {
            return Ok(());
        }
        if (n_tok as usize) * (top_k as usize) > MOE_PREFILL_MAX_PAIRS {
            return Err(MetalError::InvalidParams(format!(
                "moe_prefill_forward_packed: n_tok*top_k={} exceeds MOE_PREFILL_MAX_PAIRS={MOE_PREFILL_MAX_PAIRS}",
                n_tok * top_k
            )));
        }
        let rp = MoePrefillRouterParams {
            hidden_size: moe.hidden_size,
            n_experts: moe.n_experts,
            top_k,
            n_tok,
            moe_ff: moe.moe_ff,
            eps,
            _pad0: 0,
            _pad1: 0,
        };
        let tmp_bytes = (n_tok as usize) * (moe.hidden_size as usize) * 4;
        let logits_bytes = (n_tok as usize) * (moe.n_experts as usize) * 4;
        let use_gemm_router = n_tok >= 16
            && moe.hidden_size >= 32
            && moe.hidden_size.is_multiple_of(32)
            && moe_partial.len() >= tmp_bytes
            && inter_bucket.len() >= logits_bytes;
        if use_gemm_router {
            let p_prep = self.cache.get_pipeline(PipelineKey::simple(
                ShaderSuite::Prefill,
                "moe_prefill_router_prep",
            ))?;
            cmd.set_pipeline(&p_prep);
            cmd.set_view(0, attn_out);
            cmd.set_view(1, gate_inp_scale);
            cmd.set_buffer(2, moe_partial, 0);
            cmd.set_bytes(3, &rp);
            cmd.dispatch_threadgroups([n_tok, 1, 1], [256, 1, 1]);
            cmd.memory_barrier_buffers();

            self.dispatch_prefill_gemm_raw(
                cmd,
                router_qtype,
                gate_inp_weight,
                moe_partial,
                0,
                inter_bucket,
                0,
                moe.n_experts,
                moe.hidden_size,
                n_tok,
            )?;
            cmd.memory_barrier_buffers();

            let p_topk = self.cache.get_pipeline(PipelineKey::simple(
                ShaderSuite::Prefill,
                "moe_prefill_router_topk",
            ))?;
            cmd.set_pipeline(&p_topk);
            cmd.set_buffer(0, inter_bucket, 0);
            cmd.set_view(1, down_exps_scale);
            cmd.set_buffer(2, topk_experts_buf, 0);
            cmd.set_buffer(3, topk_weights_buf, 0);
            cmd.set_bytes(4, &rp);
            cmd.dispatch_threadgroups([n_tok, 1, 1], [32, 1, 1]);
            cmd.memory_barrier_buffers();
        } else {
            let p_router = self.cache.get_pipeline(PipelineKey::with_quant(
                ShaderSuite::Prefill,
                "moe_prefill_router",
                router_qtype,
            ))?;
            cmd.set_pipeline(&p_router);
            cmd.set_view(0, attn_out);
            cmd.set_view(1, gate_inp_weight);
            cmd.set_view(2, gate_inp_scale);
            cmd.set_view(3, down_exps_scale);
            cmd.set_buffer(4, topk_experts_buf, 0);
            cmd.set_buffer(5, topk_weights_buf, 0);
            cmd.set_bytes(6, &rp);
            cmd.dispatch_threadgroups([n_tok, 1, 1], [256, 1, 1]);
            cmd.memory_barrier_buffers();
        }

        let p_build = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::Prefill,
            "moe_prefill_build_tiles",
        ))?;
        cmd.set_pipeline(&p_build);
        cmd.set_buffer(0, topk_experts_buf, 0);
        cmd.set_buffer(1, topk_weights_buf, 0);
        cmd.set_buffer(2, prefill_plan, 0);
        cmd.set_bytes(3, &rp);
        cmd.dispatch_threadgroups([1, 1, 1], [256, 1, 1]);
        cmd.memory_barrier_buffers();

        let gp = Self::moe_packed_params(moe, top_k, n_tok);
        let p_gu = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::Prefill,
            "moe_prefill_gu_packed",
        ))?;
        cmd.set_pipeline(&p_gu);
        cmd.set_view(0, x_moe);
        cmd.set_view(1, moe.slab);
        cmd.set_buffer(2, prefill_plan, 0);
        cmd.set_buffer(3, inter_bucket, 0);
        cmd.set_bytes(4, &gp);
        cmd.dispatch_indirect(prefill_plan, 0, [256, 1, 1]);
        cmd.memory_barrier_buffers();

        let p_down = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::Prefill,
            "moe_prefill_down_packed",
        ))?;
        cmd.set_pipeline(&p_down);
        cmd.set_buffer(0, inter_bucket, 0);
        cmd.set_view(1, moe.slab);
        cmd.set_buffer(2, prefill_plan, 0);
        cmd.set_buffer(3, moe_partial, 0);
        cmd.set_bytes(4, &gp);
        cmd.dispatch_indirect(prefill_plan, 16, [256, 1, 1]);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_argmax_packed_q6_k_stage1(
        &self,
        cmd: &CommandBatch<'_>,
        op: &str,
        token_embd: PackedQ6KView<'_>,
        h_final: &BufferView,
        partial_vals: &MetalBuffer,
        partial_idxs: &MetalBuffer,
        n_tok: u32,
    ) -> Result<u32, MetalError> {
        if n_tok == 0 || n_tok > 16 {
            return Err(MetalError::InvalidParams(format!(
                "{op}: n_tok={n_tok} must be in 1..=16"
            )));
        }
        let n_groups = token_embd.n_rows.div_ceil(LM_PACKED_ROWS_PER_TG);
        let (fn_name, tg_mem, tg_threads, n_tok_fc) = if n_tok == 1 {
            let chunk_cap = (token_embd.n_cols as usize).min(4096);
            ("lm_head_argmax_packed_q6_k_stage1", chunk_cap * 4, 256u32, 1u32)
        } else if n_tok <= 8 {
            let chunk_cap = if n_tok <= 4 { 2048usize } else { 1024usize };
            ("lm_head_argmax_packed_q6_k_stage1_ntok", (n_tok as usize) * chunk_cap * 2, 256u32, n_tok)
        } else {
            (
                "lm_head_argmax_packed_q6_k_stage1_mma",
                6528usize * 2,
                128u32,
                16u32,
            )
        };
        let p1 = self.cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::LmHead,
            fn_name,
            n_tok: n_tok_fc,
            ..Default::default()
        })?;
        let lp = LmHeadParams {
            vocab_size: token_embd.n_rows,
            hidden_size: token_embd.n_cols,
            n_tok,
            softcap: 0.0,
        };
        cmd.set_pipeline(&p1);
        cmd.set_view(0, token_embd.ql);
        cmd.set_view(1, token_embd.qh);
        cmd.set_view(2, token_embd.scales);
        cmd.set_view(3, token_embd.d);
        cmd.set_view(4, h_final);
        cmd.set_buffer(5, partial_vals, 0);
        cmd.set_buffer(6, partial_idxs, 0);
        cmd.set_bytes(7, &lp);
        if tg_mem > 0 {
            cmd.set_threadgroup_memory(0, tg_mem);
        }
        cmd.dispatch_threadgroups([n_groups, 1, 1], [tg_threads, 1, 1]);
        cmd.memory_barrier_buffers();
        Ok(n_groups)
    }

    /// Packed `LoopyQ6_K` split-plane LM-head + GPU argmax (`n_tok = 1..=16`).
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_argmax_packed_q6_k(
        &self,
        cmd: &CommandBatch<'_>,
        token_embd: PackedQ6KView<'_>,
        h_final: &BufferView,
        partial_vals: &MetalBuffer,
        partial_idxs: &MetalBuffer,
        out_tokens: &MetalBuffer,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        self.lm_head_argmax_packed_q6_k_inner(
            cmd,
            token_embd,
            h_final,
            partial_vals,
            partial_idxs,
            out_tokens,
            0,
            n_tok,
        )
    }

    /// Same as `lm_head_argmax_packed_q6_k`, writing output token IDs into a `BufferView`.
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_argmax_packed_q6_k_view(
        &self,
        cmd: &CommandBatch<'_>,
        token_embd: PackedQ6KView<'_>,
        h_final: &BufferView,
        partial_vals: &MetalBuffer,
        partial_idxs: &MetalBuffer,
        out_tokens: &BufferView,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        self.lm_head_argmax_packed_q6_k_inner(
            cmd,
            token_embd,
            h_final,
            partial_vals,
            partial_idxs,
            &out_tokens.buffer,
            out_tokens.offset,
            n_tok,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn lm_head_argmax_packed_q6_k_inner(
        &self,
        cmd: &CommandBatch<'_>,
        token_embd: PackedQ6KView<'_>,
        h_final: &BufferView,
        partial_vals: &MetalBuffer,
        partial_idxs: &MetalBuffer,
        out_tokens: &MetalBuffer,
        out_offset: usize,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        let n_groups = self.encode_argmax_packed_q6_k_stage1(
            cmd,
            "lm_head_argmax_packed_q6_k",
            token_embd,
            h_final,
            partial_vals,
            partial_idxs,
            n_tok,
        )?;
        let p2 = self.cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::LmHead,
            "lm_head_argmax_stage2",
        ))?;
        let ap = ArgmaxStage2Params {
            count: n_groups,
            n_tok,
            _pad0: 0,
            _pad1: 0,
        };
        cmd.set_pipeline(&p2);
        cmd.set_buffer(0, partial_vals, 0);
        cmd.set_buffer(1, partial_idxs, 0);
        cmd.set_buffer(2, out_tokens, out_offset);
        cmd.set_bytes(3, &ap);
        cmd.dispatch_threadgroups([1, n_tok, 1], [256, 1, 1]);
        Ok(())
    }

    /// Packed `LoopyQ6_K` GPU-driven LM-head + argmax that appends to `out_history`, updates `next_tok_buf`,
    /// and optionally advances `step_pos_buf[0] += n_tok` (`n_tok = 1..=16`).
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_argmax_packed_q6_k_append(
        &self,
        cmd: &CommandBatch<'_>,
        token_embd: PackedQ6KView<'_>,
        h_final: &BufferView,
        partial_vals: &MetalBuffer,
        partial_idxs: &MetalBuffer,
        out_history: &MetalBuffer,
        next_tok_buf: &MetalBuffer,
        step_pos_buf: &MetalBuffer,
        n_tok: u32,
        base_pos: u32,
        advance_pos: bool,
    ) -> Result<(), MetalError> {
        let n_groups = self.encode_argmax_packed_q6_k_stage1(
            cmd,
            "lm_head_argmax_packed_q6_k_append",
            token_embd,
            h_final,
            partial_vals,
            partial_idxs,
            n_tok,
        )?;
        self.lm_head_argmax_stage2_append(
            cmd,
            partial_vals,
            partial_idxs,
            out_history,
            next_tok_buf,
            step_pos_buf,
            n_groups,
            n_tok,
            base_pos,
            advance_pos,
        )
    }

    /// Fuses RMSNorm (with `eps * hidden_size`), `proj_norm * (1 / sqrt(2))`, and residual add
    /// into `ple` in place (`[n_tok, n_layers, ple_dim]`).
    #[allow(clippy::too_many_arguments)]
    pub fn ple_norm_add(
        &self,
        cmd: &CommandBatch<'_>,
        ple: &BufferView,
        proj: &BufferView,
        proj_norm: &BufferView,
        ple_dim: u32,
        n_layers: u32,
        n_tok: u32,
        eps_scaled: f32,
        inv_sqrt2: f32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 || n_layers == 0 || ple_dim == 0 {
            return Ok(());
        }
        if !eps_scaled.is_finite() || eps_scaled < 0.0 || !inv_sqrt2.is_finite() {
            return Err(MetalError::InvalidParams(format!(
                "ple_norm_add: invalid eps_scaled={eps_scaled} inv_sqrt2={inv_sqrt2}"
            )));
        }
        let n_rows = n_tok
            .checked_mul(n_layers)
            .ok_or_else(|| MetalError::InvalidParams("ple_norm_add: n_tok * n_layers overflow".into()))?;
        let ple_bytes = (n_rows as usize)
            .checked_mul(ple_dim as usize)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| MetalError::InvalidParams("ple_norm_add: buffer size overflow".into()))?;
        let norm_bytes = (ple_dim as usize)
            .checked_mul(4)
            .ok_or_else(|| MetalError::InvalidParams("ple_norm_add: norm size overflow".into()))?;
        check_f32_view("ple_norm_add", "ple", ple, ple_bytes)?;
        check_f32_view("ple_norm_add", "proj", proj, ple_bytes)?;
        check_f32_view("ple_norm_add", "proj_norm", proj_norm, norm_bytes)?;
        let pso = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::Ple, "ple_norm_add"))?;
        let params = PleNormAddParams {
            ple_dim,
            n_layers,
            n_tok,
            eps_scaled,
            inv_sqrt2,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, ple);
        cmd.set_view(1, proj);
        cmd.set_view(2, proj_norm);
        cmd.set_bytes(3, &params);
        cmd.dispatch_threadgroups([n_rows, 1, 1], [256, 1, 1]);
        Ok(())
    }

    /// Computes `gate[t, c] = gelu_tanh(gate[t, c]) * ple[t, layer_idx, c]` in place on `gate`.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_gelu_mul(
        &self,
        cmd: &CommandBatch<'_>,
        gate: &BufferView,
        ple: &BufferView,
        n_layers: u32,
        layer_idx: u32,
        ple_dim: u32,
        n_tok: u32,
    ) -> Result<(), MetalError> {
        if n_tok == 0 || ple_dim == 0 {
            return Ok(());
        }
        if n_layers == 0 || layer_idx >= n_layers {
            return Err(MetalError::InvalidParams(format!(
                "ple_gelu_mul: layer_idx={layer_idx} out of range for n_layers={n_layers}"
            )));
        }
        let total = (n_tok as usize)
            .checked_mul(ple_dim as usize)
            .ok_or_else(|| MetalError::InvalidParams("ple_gelu_mul: n_tok * ple_dim overflow".into()))?;
        let gate_bytes = total
            .checked_mul(4)
            .ok_or_else(|| MetalError::InvalidParams("ple_gelu_mul: gate size overflow".into()))?;
        let ple_bytes = total
            .checked_mul(n_layers as usize)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| MetalError::InvalidParams("ple_gelu_mul: ple size overflow".into()))?;
        check_f32_view("ple_gelu_mul", "gate", gate, gate_bytes)?;
        check_f32_view("ple_gelu_mul", "ple", ple, ple_bytes)?;
        let n_tg = u32::try_from(total.div_ceil(256))
            .map_err(|_| MetalError::InvalidParams("ple_gelu_mul: grid size overflow".into()))?;
        let pso = self.cache.get_pipeline(PipelineKey::simple(ShaderSuite::Ple, "ple_gelu_mul"))?;
        let params = PleGeluMulParams {
            n_tok,
            n_layers,
            layer_idx,
            ple_dim,
        };
        cmd.set_pipeline(&pso);
        cmd.set_view(0, gate);
        cmd.set_view(1, ple);
        cmd.set_bytes(2, &params);
        cmd.dispatch_threadgroups([n_tg, 1, 1], [256, 1, 1]);
        Ok(())
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PleNormAddParams {
    pub ple_dim: u32,
    pub n_layers: u32,
    pub n_tok: u32,
    pub eps_scaled: f32,
    pub inv_sqrt2: f32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PleGeluMulParams {
    pub n_tok: u32,
    pub n_layers: u32,
    pub layer_idx: u32,
    pub ple_dim: u32,
}

fn check_f32_view(op: &str, what: &str, view: &BufferView, need_bytes: usize) -> Result<(), MetalError> {
    if !view.offset.is_multiple_of(4) {
        return Err(MetalError::InvalidParams(format!(
            "{op}: {what} offset {} is not 4-byte aligned",
            view.offset
        )));
    }
    let end = view
        .offset
        .checked_add(view.len)
        .ok_or_else(|| MetalError::InvalidParams(format!("{op}: {what} offset+len overflow")))?;
    if end > view.buffer.len() {
        return Err(MetalError::InvalidParams(format!(
            "{op}: {what} view [{}, {}) exceeds buffer len {}",
            view.offset,
            end,
            view.buffer.len()
        )));
    }
    if view.len < need_bytes {
        return Err(MetalError::InvalidParams(format!(
            "{op}: {what} view len {} < required {need_bytes}",
            view.len
        )));
    }
    Ok(())
}
