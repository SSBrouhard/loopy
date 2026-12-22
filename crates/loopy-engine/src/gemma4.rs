use std::collections::BTreeMap;
use std::sync::Arc;

use loopy_core::{GemmaConfig, GemmaVariant};
use loopy_gguf::LoraAdapter;
use loopy_metal::{
    encode_lora_apply, AttnParams, BatchedAttnParams, BatchedQkNormRopeParams, BufferView,
    CommandBatch, LoopyKernels, MetalBuffer, MetalDevice, MetalLoraPair, MoePlan, MoePrefillPlan,
    MoeRoute, PipelineCache, PipelineKey, QkNormRopeParams, QuantType, ResidencySet, ShaderSuite,
    LM_ARGMAX_ROWS_PER_TG, MOE_MAX_EXPERTS, MOE_MAX_TOP_K, MOE_MAX_VERIFY_TOKENS,
    MOE_PLAN_MAX_TOKENS, MOE_PREFILL_MAX_PAIRS,
};

use crate::error::{EngineError, Result};
use crate::kv_cache::{BatchedKvCache, KvCache, DEFAULT_SWA_SLACK};
use crate::profiler::EngineProfile;
use crate::weights::{gemma_moe_type, ModelWeights, MoeGateUpWeight, MoeLayerWeights, QuantWeight};
use loopy_metal::inkling2_quant::{
    Ink2ScaleView, Inkling2QuantKernels, INK2_MOE_PREFILL_PLAN_BYTES, INK2_MOE_TILE_BYTES,
};
use loopy_metal::qwen4_quant::{Q4Epilogue, Q4Mat, Qwen4QuantKernels, XmoeDims};

/// Largest window on the Qwen4 GEMV kernel. Longer ones use the MMA kernel.
const Q4Q_GEMV_MAX_TOK: u32 = 2;
/// Rows per half of the one-token GEMV. With 4 a lane loads its inputs once per 4 decoded rows,
/// which is 24% faster than 2 on the IQ2_S q/k/v group of Gemma 4 31B and never slower.
const Q4Q_GEMV_ROWS_PER_HALF: u32 = 4;
/// Simdgroups per threadgroup of the MMA kernel. They split K over the same rows.
const Q4Q_MMA_NSG: u32 = 4;
/// Shortest window on the half-staged GEMM (`mmh_multi`), which pays for 64 token slots per tile.
const Q4Q_MMH_MIN_TOK: u32 = 49;
/// (`rg`, `ks`, `tt`) of `mmh_multi` for windows of up to 64 tokens: 32 rows per threadgroup,
/// 64 columns per step, 64 tokens per threadgroup. On an M4 Pro at the Gemma 4 31B shapes a
/// 512-token prefill runs at 93.4 tok/s with it, 91.1 with 128-column steps and 88.5 with 64-row
/// threadgroups, all three at 64 tokens per threadgroup.
const Q4Q_MMH_TILE: (u32, u32, u32) = (1, 4, 1);
/// The tile of windows longer than 64 tokens: 128 tokens per threadgroup, so a row of weights is
/// decoded once per 128 tokens. Same bits as `Q4Q_MMH_TILE`.
const Q4Q_MMH_TILE_WIDE: (u32, u32, u32) = (1, 8, 2);
/// Column chunks of a single matrix of at most `Q4Q_MMH_SPLIT_MAX_ROWS` rows on `mmh_multi` (the
/// attention output and the MLP down projection). Such a dispatch has few threadgroups that each
/// run for all the columns, and the GPU is part idle while the last ones finish. On an M4 Pro a
/// 512-token prefill of Gemma 4 31B runs at 95.0 tok/s with the split and 94.7 without.
const Q4Q_MMH_SPLIT: u32 = 4;
const Q4Q_MMH_SPLIT_MAX_ROWS: u32 = 8192;
const MAX_ATTN_SPLITS: usize = 32;
const MAX_CHAIN_HISTORY: usize = 32;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SamplingMode {
    /// Two-stage GPU argmax skipping tanh softcap and 1 MB logits CPU transfer.
    Greedy,
    /// Full LM-head logits (with softcap if configured) + GPU argmax.
    Logits,
}

#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub fp16_acc: bool,
    pub profile: bool,
    pub precompile_shaders: bool,
    pub initial_full_kv_capacity: usize,
    pub swa_slack: usize,
    pub max_batch_tokens: usize,
    pub default_chunk_size: usize,
    /// Keep attention K/V rows in a host store instead of GPU memory (single-stream Qwen4 only).
    pub kv_offload: Option<crate::kv_offload::KvOffloadTarget>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        let profile = EngineProfile::from_env().enabled;
        Self {
            fp16_acc: false,
            profile,
            precompile_shaders: true,
            initial_full_kv_capacity: 8192,
            swa_slack: DEFAULT_SWA_SLACK,
            max_batch_tokens: 512,
            default_chunk_size: 256,
            kv_offload: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ForwardWindowOutput {
    pub token_ids: Vec<u32>,
    pub logits: Option<Vec<f32>>,
    pub gpu_ms: f64,
    pub wall_ms: f64,
}

#[derive(Clone, Debug)]
pub struct PrefillOutput {
    pub next_token_id: u32,
    pub logits: Option<Vec<f32>>,
    pub prompt_tokens: usize,
    pub gpu_ms: f64,
    pub wall_ms: f64,
    pub eff_gb_s: f64,
}

/// Rows of a window the last layer computes past its K/V write. A prefill chunk reads that
/// layer's output for one token at most: the final norm and LM head take the last token of the
/// last chunk, and the K and V of every token are in the cache before the attention runs. So a
/// chunk that is not the last one stops the last layer after the K/V write, and the last chunk
/// runs the rest of it for its last token alone, on the one-token kernels.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum LastLayerRows {
    All,
    Last,
    None,
}

pub(crate) enum AttentionKvMode<'a> {
    Single {
        kv: &'a KvCache,
        start_pos: usize,
        indirect_pos: bool,
    },
    SingleSlot {
        kv: &'a BatchedKvCache,
        slot: usize,
        start_pos: usize,
    },
    Batched {
        kv: &'a BatchedKvCache,
        swa_slot_base: &'a MetalBuffer,
        full_slot_base: &'a MetalBuffer,
        seq_pos: &'a MetalBuffer,
        active_positions: &'a [usize],
    },
}

pub(crate) enum KvTargetMut<'a> {
    Single(&'a mut KvCache),
    Slot {
        kv: &'a mut BatchedKvCache,
        slot: usize,
    },
}

impl KvTargetMut<'_> {
    fn ensure_capacity(&mut self, needed: usize) -> Result<()> {
        match self {
            Self::Single(kv) => kv.ensure_capacity(needed),
            Self::Slot { kv, .. } => kv.ensure_slot_capacity(needed),
        }
    }

    fn set_len(&mut self, new_len: usize) {
        match self {
            Self::Single(kv) => kv.set_len(new_len),
            Self::Slot { kv, slot } => kv.set_slot_len(*slot, new_len),
        }
    }

    fn as_attention_mode(&self, start_pos: usize, indirect_pos: bool) -> AttentionKvMode<'_> {
        match self {
            Self::Single(kv) => AttentionKvMode::Single {
                kv,
                start_pos,
                indirect_pos,
            },
            Self::Slot { kv, slot } => AttentionKvMode::SingleSlot {
                kv,
                slot: *slot,
                start_pos,
            },
        }
    }
}

pub(crate) struct ScratchBuffers {
    pub(crate) token_ids: Arc<MetalBuffer>,
    pub(crate) inp_l: Arc<MetalBuffer>,
    pub(crate) norm: Arc<MetalBuffer>,
    pub(crate) q: Arc<MetalBuffer>,
    pub(crate) k: Arc<MetalBuffer>,
    pub(crate) v: Arc<MetalBuffer>,
    pub(crate) attn_res: Arc<MetalBuffer>,
    pub(crate) tmp_o: Arc<MetalBuffer>,
    pub(crate) attn_out: Arc<MetalBuffer>,
    pub(crate) mlp_inter: Arc<MetalBuffer>,
    /// Up projection of the dense MLP when the gate and up matrices run on the Qwen4 quant
    /// kernels (`alloc_mlp_up`).
    pub(crate) mlp_up: Option<Arc<MetalBuffer>>,
    /// f16 copy of the input of a linear layer for the half-staged prefill GEMM of the Qwen4
    /// quant kernels (`alloc_mlp_up`).
    pub(crate) q4q_half: Option<Arc<MetalBuffer>>,
    pub(crate) tmp_mlp: Arc<MetalBuffer>,
    pub(crate) h_mlp: Arc<MetalBuffer>,
    pub(crate) x_moe: Arc<MetalBuffer>,
    pub(crate) moe_plan: Option<Arc<MetalBuffer>>,
    pub(crate) moe_prefill_plan: Option<Arc<MetalBuffer>>,
    pub(crate) moe_topk_experts: Option<Arc<MetalBuffer>>,
    pub(crate) moe_topk_weights: Option<Arc<MetalBuffer>>,
    pub(crate) moe_inter: Option<Arc<MetalBuffer>>,
    pub(crate) moe_partial: Option<Arc<MetalBuffer>>,
    pub(crate) ink2_pf: Option<Ink2PrefillScratch>,
    pub(crate) xmoe: Option<XmoeScratch>,
    pub(crate) partial_o: Arc<MetalBuffer>,
    pub(crate) partial_ml: Arc<MetalBuffer>,
    pub(crate) h_final: Arc<MetalBuffer>,
    pub(crate) h_nextn: Arc<MetalBuffer>,
    pub(crate) argmax_partial_vals: Arc<MetalBuffer>,
    pub(crate) argmax_partial_idxs: Arc<MetalBuffer>,
    pub(crate) out_tokens: Arc<MetalBuffer>,
    pub(crate) step_pos_buf: Arc<MetalBuffer>,
    pub(crate) next_tok_buf: Arc<MetalBuffer>,
    pub(crate) chain_history: Arc<MetalBuffer>,
    pub(crate) logits: Option<Arc<MetalBuffer>>,
    pub(crate) residency: ResidencySet,
    pub(crate) max_decode_batch: usize,
}

/// Scratch of the prefill expert pass on the Inkling 2 kernels (`encode_ink2_moe_prefill`).
pub(crate) struct Ink2PrefillScratch {
    plan: Arc<MetalBuffer>,
    pair_tok: Arc<MetalBuffer>,
    pair_kslot: Arc<MetalBuffer>,
    mm_tiles: Arc<MetalBuffer>,
    max_tiles: u32,
    /// Each token's weighted sum over its experts, `[n_tok][d]`.
    out: Arc<MetalBuffer>,
}

/// Scratch of the half-staged expert GEMM of prefill windows (`alloc_mlp_up`): the tile plan and
/// the per-group half copies of the expert inputs and of gelu(gate) * up.
pub(crate) struct XmoeScratch {
    dims: XmoeDims,
    plan: Arc<MetalBuffer>,
    xg: Arc<MetalBuffer>,
    ih: Arc<MetalBuffer>,
}

impl ScratchBuffers {
    pub(crate) fn new(
        device: &MetalDevice,
        config: &GemmaConfig,
        max_batch: usize,
        max_decode_batch: usize,
    ) -> Result<Self> {
        let d = config.hidden_size;
        let ff = config.feed_forward_length;
        let n_heads = config.n_heads;
        let max_hd = config.head_dim_swa.max(config.head_dim_full);
        let max_q_dim = n_heads * max_hd;
        let max_kv_dim = config
            .layers
            .iter()
            .map(|l| l.n_kv_heads * l.head_dim)
            .max()
            .unwrap_or(max_hd);
        let vocab = config.vocab_size;
        let max_verify = max_decode_batch
            .max(MOE_MAX_VERIFY_TOKENS)
            .min(max_batch.max(max_decode_batch).max(1));

        let token_ids = device.alloc_shared_zeroed(max_batch * 4, Some("sc_tok_ids"))?;
        let inp_l = device.alloc_shared_zeroed(max_batch * d * 4, Some("sc_inp_l"))?;
        let norm = device.alloc_shared_zeroed(max_batch * d * 4, Some("sc_norm"))?;
        let q = device.alloc_shared_zeroed(max_batch * max_q_dim * 4, Some("sc_q"))?;
        let k = device.alloc_shared_zeroed(max_batch * max_kv_dim * 4, Some("sc_k"))?;
        let v = device.alloc_shared_zeroed(max_batch * max_kv_dim * 4, Some("sc_v"))?;
        let attn_res = device.alloc_shared_zeroed(max_batch * max_q_dim * 4, Some("sc_attn_res"))?;
        let tmp_o = device.alloc_shared_zeroed(max_batch * d * 4, Some("sc_tmp_o"))?;
        let attn_out = device.alloc_shared_zeroed(max_batch * d * 4, Some("sc_attn_out"))?;
        let mlp_inter = device.alloc_shared_zeroed(max_batch * ff * 4, Some("sc_mlp_inter"))?;
        let tmp_mlp = device.alloc_shared_zeroed(max_batch * d * 4, Some("sc_tmp_mlp"))?;
        let h_mlp = device.alloc_shared_zeroed(max_batch * d * 4, Some("sc_h_mlp"))?;
        let x_moe = device.alloc_shared_zeroed(max_batch * d * 4, Some("sc_x_moe"))?;

        let (
            moe_plan,
            moe_prefill_plan,
            moe_topk_experts,
            moe_topk_weights,
            moe_inter,
            moe_partial,
        ) = if config.is_moe() {
            let top_k = config.n_experts_used;
            let moe_ff = config.expert_feed_forward_length;
            let max_pairs = (max_batch * top_k).min(MOE_PREFILL_MAX_PAIRS);
            (
                Some(device.alloc_shared_zeroed(std::mem::size_of::<MoePlan>(), Some("sc_moe_plan"))?),
                Some(device.alloc_shared_zeroed(
                    std::mem::size_of::<MoePrefillPlan>(),
                    Some("sc_moe_pplan"),
                )?),
                Some(device.alloc_shared_zeroed(max_pairs * 4, Some("sc_moe_topke"))?),
                Some(device.alloc_shared_zeroed(max_pairs * 4, Some("sc_moe_topkw"))?),
                Some(device.alloc_shared_zeroed(max_pairs * moe_ff * 4, Some("sc_moe_inter"))?),
                Some(device.alloc_shared_zeroed(max_pairs * d * 4, Some("sc_moe_partial"))?),
            )
        } else {
            (None, None, None, None, None, None)
        };

        let ink2_pf = if config.is_moe() {
            let max_pairs = (max_batch * config.n_experts_used).min(MOE_PREFILL_MAX_PAIRS);
            let max_tiles = max_pairs + 16;
            Some(Ink2PrefillScratch {
                plan: device.alloc_shared_zeroed(INK2_MOE_PREFILL_PLAN_BYTES, Some("sc_ink2_pplan"))?,
                pair_tok: device.alloc_shared_zeroed(max_pairs * 4, Some("sc_ink2_pair_tok"))?,
                pair_kslot: device.alloc_shared_zeroed(max_pairs * 4, Some("sc_ink2_pair_kslot"))?,
                mm_tiles: device.alloc_shared_zeroed(max_tiles * INK2_MOE_TILE_BYTES, Some("sc_ink2_tiles"))?,
                max_tiles: max_tiles as u32,
                out: device.alloc_shared_zeroed(max_batch * d * 4, Some("sc_ink2_moe_out"))?,
            })
        } else {
            None
        };

        let partial_o = device.alloc_shared_zeroed(
            max_verify * n_heads * MAX_ATTN_SPLITS * max_hd * 4,
            Some("sc_part_o"),
        )?;
        let partial_ml = device.alloc_shared_zeroed(
            max_verify * n_heads * MAX_ATTN_SPLITS * 2 * 4,
            Some("sc_part_ml"),
        )?;
        let h_final = device.alloc_shared_zeroed(max_verify * d * 4, Some("sc_h_final"))?;
        let h_nextn = device.alloc_shared_zeroed(d * 4, Some("sc_h_nextn"))?;

        let n_groups = (vocab as u32).div_ceil(LM_ARGMAX_ROWS_PER_TG) as usize;
        let max_argmax_groups = n_groups.max(vocab.div_ceil(1024));
        let argmax_partial_vals =
            device.alloc_shared_zeroed(max_verify * max_argmax_groups * 4, Some("sc_am_vals"))?;
        let argmax_partial_idxs =
            device.alloc_shared_zeroed(max_verify * max_argmax_groups * 4, Some("sc_am_idxs"))?;
        let out_tokens = device.alloc_shared_zeroed(max_verify * 4, Some("sc_out_toks"))?;
        let step_pos_buf = device.alloc_shared_zeroed(4, Some("sc_step_pos"))?;
        let next_tok_buf = device.alloc_shared_zeroed(4, Some("sc_next_tok"))?;
        let chain_history = device.alloc_shared_zeroed(MAX_CHAIN_HISTORY * 4, Some("sc_chain_hist"))?;

        let residency = device.new_residency_set_or_null(36, Some("loopy_scratch_residency"));
        residency.add_buffers([
            &*token_ids,
            &*inp_l,
            &*norm,
            &*q,
            &*k,
            &*v,
            &*attn_res,
            &*tmp_o,
            &*attn_out,
            &*mlp_inter,
            &*tmp_mlp,
            &*h_mlp,
            &*x_moe,
            &*partial_o,
            &*partial_ml,
            &*h_final,
            &*h_nextn,
            &*argmax_partial_vals,
            &*argmax_partial_idxs,
            &*out_tokens,
            &*step_pos_buf,
            &*next_tok_buf,
            &*chain_history,
        ]);
        for opt in [
            &moe_plan,
            &moe_prefill_plan,
            &moe_topk_experts,
            &moe_topk_weights,
            &moe_inter,
            &moe_partial,
        ]
        .into_iter()
        .flatten()
        {
            residency.add_buffer(opt);
        }
        if let Some(pf) = &ink2_pf {
            residency.add_buffers([&*pf.plan, &*pf.pair_tok, &*pf.pair_kslot, &*pf.mm_tiles, &*pf.out]);
        }
        residency.commit_and_pin();
        device.attach_residency_set(&residency);

        Ok(Self {
            token_ids,
            inp_l,
            norm,
            q,
            k,
            v,
            attn_res,
            tmp_o,
            attn_out,
            mlp_inter,
            mlp_up: None,
            q4q_half: None,
            tmp_mlp,
            h_mlp,
            x_moe,
            moe_plan,
            moe_prefill_plan,
            moe_topk_experts,
            moe_topk_weights,
            moe_inter,
            moe_partial,
            ink2_pf,
            xmoe: None,
            partial_o,
            partial_ml,
            h_final,
            h_nextn,
            argmax_partial_vals,
            argmax_partial_idxs,
            out_tokens,
            step_pos_buf,
            next_tok_buf,
            chain_history,
            logits: None,
            residency,
            max_decode_batch: max_verify,
        })
    }

    /// Allocates `mlp_up` (the size of `mlp_inter`), `q4q_half` (the f16 copy of the widest
    /// linear input and the chunk sums of a split `d`-row matrix) and the logits of a verify
    /// window for models whose MLP runs on the Qwen4 quant kernels. Their greedy LM head writes
    /// logits and takes the argmax after.
    pub(crate) fn alloc_mlp_up(&mut self, device: &MetalDevice, gcfg: &GemmaConfig) -> Result<()> {
        let (d, ff, vocab) = (gcfg.hidden_size, gcfg.feed_forward_length, gcfg.vocab_size);
        // The widest linear input: the MLP down projection, the residual stream, or the
        // attention output that feeds the o projection.
        let max_cols = ff.max(d).max(gcfg.n_heads * gcfg.head_dim_swa.max(gcfg.head_dim_full));
        // Logits of one verify window, for the LM head on the q4q kernels. Sized here and not by
        // ensure_logits, which rounds up to max_decode_batch tokens (1 MiB per token at 262144).
        let lm_bytes = MOE_MAX_VERIFY_TOKENS * vocab * 4;
        if self.logits.as_ref().is_none_or(|b| b.len() < lm_bytes) {
            let buf = device.alloc_shared_zeroed(lm_bytes, Some("sc_logits"))?;
            self.residency.add_buffer(&buf);
            self.logits = Some(buf);
        }
        if self.mlp_up.is_none() {
            let buf = device.alloc_shared_zeroed(self.mlp_inter.len(), Some("sc_mlp_up"))?;
            self.residency.add_buffer(&buf);
            let max_tok = self.mlp_inter.len() / (ff * 4);
            // The f16 copy, then the chunk sums of a column-split matrix with `d` rows.
            let halves = Qwen4QuantKernels::mmh_halves(max_cols as u32, max_tok as u32);
            let split = Qwen4QuantKernels::mmh_split_bytes(d as u32, max_tok as u32, Q4Q_MMH_SPLIT);
            let half = device.alloc_shared_zeroed((halves * 2).next_multiple_of(16) + split, Some("sc_q4q_half"))?;
            self.residency.add_buffer(&half);
            self.residency.commit_and_pin();
            self.mlp_up = Some(buf);
            self.q4q_half = Some(half);
        }
        if gcfg.is_moe() && self.xmoe.is_none() {
            if let Some(topk) = &self.moe_topk_experts {
                let dims = XmoeDims::new(topk.len() / 4, gcfg.n_experts);
                let moe_ff = gcfg.expert_feed_forward_length;
                let x = XmoeScratch {
                    dims,
                    plan: device.alloc_shared_zeroed(dims.plan_bytes(), Some("sc_xmoe_plan"))?,
                    xg: device.alloc_shared_zeroed(dims.half_bytes(d as u32), Some("sc_xmoe_xg"))?,
                    ih: device.alloc_shared_zeroed(dims.half_bytes(moe_ff as u32), Some("sc_xmoe_ih"))?,
                };
                self.residency.add_buffers([&*x.plan, &*x.xg, &*x.ih]);
                self.residency.commit_and_pin();
                self.xmoe = Some(x);
            }
        }
        Ok(())
    }

    pub(crate) fn ensure_logits(
        &mut self,
        device: &MetalDevice,
        vocab_size: usize,
        n_tok: usize,
    ) -> Result<&Arc<MetalBuffer>> {
        let needed = n_tok * vocab_size * 4;
        let recreate = self
            .logits
            .as_ref()
            .is_none_or(|b| b.len() < needed);
        if recreate {
            let alloc_tok = n_tok.max(self.max_decode_batch);
            let buf = device.alloc_shared_zeroed(alloc_tok * vocab_size * 4, Some("sc_logits"))?;
            self.residency.add_buffer(&buf);
            self.residency.commit_and_pin();
            self.logits = Some(buf);
        }
        Ok(self.logits.as_ref().unwrap())
    }
}

#[derive(Default)]
struct GemmaLayerLora {
    attn_q: Option<MetalLoraPair>,
    attn_k: Option<MetalLoraPair>,
    attn_v: Option<MetalLoraPair>,
    attn_output: Option<MetalLoraPair>,
    ffn_gate: Option<MetalLoraPair>,
    ffn_up: Option<MetalLoraPair>,
    ffn_down: Option<MetalLoraPair>,
}

pub(crate) struct MetalGemmaLora {
    layers: Vec<GemmaLayerLora>,
    h: Arc<MetalBuffer>,
    up_tmp: Option<Arc<MetalBuffer>>,
    max_tok: usize,
}

impl MetalGemmaLora {
    fn layer(&self, il: usize) -> Option<&GemmaLayerLora> {
        self.layers.get(il)
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_inplace(
        &self,
        cache: &PipelineCache,
        cmd: &CommandBatch<'_>,
        pair: &MetalLoraPair,
        x: &BufferView,
        x_stride: usize,
        y: &BufferView,
        y_stride: usize,
        n_tok: usize,
    ) -> Result<()> {
        if n_tok > self.max_tok {
            return Err(EngineError::InvalidConfig(format!(
                "LoRA batch size {n_tok} exceeds allocated max_tok {}",
                self.max_tok
            )));
        }
        encode_lora_apply(cache, cmd, pair, x, x_stride, y, y_stride, &self.h.full_view(), n_tok, false)?;
        cmd.memory_barrier_buffers();
        Ok(())
    }
}

pub struct Gemma4Engine {
    device: MetalDevice,
    cache: Arc<PipelineCache>,
    kernels: LoopyKernels,
    weights: ModelWeights,
    kv: KvCache,
    scratch: ScratchBuffers,
    config: EngineConfig,
    profile: EngineProfile,
    cached_tokens: Vec<u32>,
    lora: Option<MetalGemmaLora>,
}

impl Drop for Gemma4Engine {
    fn drop(&mut self) {
        self.scratch.residency.end_residency();
        self.device.detach_residency_set(&self.scratch.residency);
    }
}

impl Gemma4Engine {
    pub fn from_weights(weights: ModelWeights, config: EngineConfig) -> Result<Self> {
        let gcfg = weights.config();
        if gcfg.variant == GemmaVariant::Gemma4EdgePle && weights.ple_global.is_some() {
            return Err(EngineError::Unsupported(
                "Gemma4EdgePle per-layer embedding execution is not yet implemented in Gemma4Engine"
                    .into(),
            ));
        }
        // The MoE shaders index fixed arrays by expert id and by top-k slot.
        gcfg.check_moe_limits("Metal", MOE_MAX_EXPERTS, MOE_MAX_TOP_K)?;
        let max_hd = gcfg.head_dim_swa.max(gcfg.head_dim_full);
        if max_hd < 32 || !max_hd.is_multiple_of(32) || max_hd > 512 {
            return Err(EngineError::InvalidConfig(format!(
                "unsupported head_dim={max_hd} (expected multiple of 32 in 32..=512)"
            )));
        }

        let device = weights.device().clone();
        let cache = Arc::new(PipelineCache::new(device.clone()));
        let uses_q4q = weights.uses_q4q();
        if config.precompile_shaders {
            cache.precompile_all()?;
            // The warm-up list is keyed by the Gemma kernels' types. Models on the Qwen4 quant
            // kernels compile their pipelines on first use.
            if !uses_q4q {
                warm_model_pipelines(&cache, &weights, config.fp16_acc)?;
            }
        }
        let kernels = LoopyKernels::new(Arc::clone(&cache), config.fp16_acc);

        let top_k = gcfg.n_experts_used.max(1);
        let max_moe_batch = if gcfg.is_moe() {
            MOE_PREFILL_MAX_PAIRS / top_k
        } else {
            config.max_batch_tokens
        };
        let max_batch = config
            .max_batch_tokens
            .clamp(MOE_MAX_VERIFY_TOKENS, 512)
            .min(max_moe_batch.max(MOE_MAX_VERIFY_TOKENS));
        let swa_slack = config.swa_slack.max(max_batch);

        let kv = KvCache::new(device.clone(), gcfg, config.initial_full_kv_capacity, swa_slack)?;
        let mut scratch = ScratchBuffers::new(&device, gcfg, max_batch, MOE_MAX_VERIFY_TOKENS)?;
        if uses_q4q {
            scratch.alloc_mlp_up(&device, gcfg)?;
        }
        let profile = EngineProfile::new(config.profile);

        Ok(Self {
            device,
            cache,
            kernels,
            weights,
            kv,
            scratch,
            config: EngineConfig {
                max_batch_tokens: max_batch,
                swa_slack,
                ..config
            },
            profile,
            cached_tokens: Vec::new(),
            lora: None,
        })
    }

    /// Attaches a validated GGUF LoRA adapter to this Gemma 4 Metal engine.
    ///
    /// Supports `attn_q`, `attn_k`, `attn_v`, `attn_output`, `ffn_gate`, `ffn_up`, and `ffn_down`
    /// projections across all transformer layers.
    pub fn set_lora(&mut self, adapter: &LoraAdapter) -> Result<()> {
        let gcfg = self.weights.config();
        adapter.check_arch(&gcfg.arch)?;
        let d = gcfg.hidden_size;
        let ff = gcfg.feed_forward_length;
        let mut layers: Vec<GemmaLayerLora> = (0..gcfg.n_layers)
            .map(|_| GemmaLayerLora::default())
            .collect();
        let mut needs_up_tmp = false;

        for pair in &adapter.pairs {
            let Some(rest) = pair.target.strip_prefix("blk.") else {
                return Err(EngineError::Unsupported(format!(
                    "unsupported Gemma 4 LoRA target '{}'",
                    pair.target
                )));
            };
            let Some((il_str, suffix)) = rest.split_once('.') else {
                return Err(EngineError::Unsupported(format!(
                    "unsupported Gemma 4 LoRA target '{}'",
                    pair.target
                )));
            };
            let il: usize = il_str.parse().map_err(|_| {
                EngineError::Unsupported(format!("invalid layer index in LoRA target '{}'", pair.target))
            })?;
            if il_str != il.to_string() {
                return Err(EngineError::Unsupported(format!(
                    "non-canonical layer index '{il_str}' in LoRA target '{}'",
                    pair.target
                )));
            }
            if il >= gcfg.n_layers {
                return Err(EngineError::InvalidConfig(format!(
                    "LoRA target '{}' layer {il} out of range (model has {} layers)",
                    pair.target, gcfg.n_layers
                )));
            }
            let lcfg = &gcfg.layers[il];
            let q_dim = lcfg.n_heads * lcfg.head_dim;
            let k_dim = lcfg.n_kv_heads * lcfg.head_dim;
            let v_dim = lcfg.n_kv_heads * lcfg.value_dim;
            let (expected_in, expected_out) = match suffix {
                "attn_q.weight" => (d, q_dim),
                "attn_k.weight" if lcfg.kv_source_layer.is_none() => (d, k_dim),
                "attn_v.weight" if lcfg.kv_source_layer.is_none() && !lcfg.k_eq_v => (d, v_dim),
                "attn_output.weight" => (q_dim, d),
                "ffn_gate.weight" => (d, ff),
                "ffn_up.weight" => (d, ff),
                "ffn_down.weight" => (ff, d),
                _ => {
                    return Err(EngineError::Unsupported(format!(
                        "unsupported Gemma 4 LoRA target '{}' on layer {il}",
                        pair.target
                    )));
                }
            };
            if pair.in_dim != expected_in || pair.out_dim != expected_out {
                return Err(EngineError::InvalidConfig(format!(
                    "LoRA target '{}' shape [{}, {}] != expected [{expected_in}, {expected_out}]",
                    pair.target, pair.in_dim, pair.out_dim
                )));
            }
            let slot = &mut layers[il];
            let dst = match suffix {
                "attn_q.weight" => &mut slot.attn_q,
                "attn_k.weight" => &mut slot.attn_k,
                "attn_v.weight" => &mut slot.attn_v,
                "attn_output.weight" => &mut slot.attn_output,
                "ffn_gate.weight" => {
                    needs_up_tmp = true;
                    &mut slot.ffn_gate
                }
                "ffn_up.weight" => {
                    needs_up_tmp = true;
                    &mut slot.ffn_up
                }
                "ffn_down.weight" => &mut slot.ffn_down,
                _ => unreachable!(),
            };
            if dst.is_some() {
                return Err(EngineError::InvalidConfig(format!(
                    "duplicate LoRA target '{}' on layer {il}",
                    pair.target
                )));
            }
            *dst = Some(MetalLoraPair::from_pair(&self.device, pair)?);
        }
        let max_tok = self.config.max_batch_tokens;
        let h_bytes = max_tok
            .checked_mul(adapter.max_rank())
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| EngineError::InvalidConfig("LoRA scratch h byte size overflow".into()))?
            .max(16);
        let h = self.device.alloc_shared(h_bytes, Some("gemma_lora_h"))?;
        let up_tmp = if needs_up_tmp {
            let up_bytes = max_tok
                .checked_mul(ff)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| EngineError::InvalidConfig("LoRA scratch up byte size overflow".into()))?
                .max(16);
            Some(self.device.alloc_shared(up_bytes, Some("gemma_lora_up"))?)
        } else {
            None
        };
        self.reset();
        self.lora = Some(MetalGemmaLora { layers, h, up_tmp, max_tok });
        Ok(())
    }

    pub fn clear_lora(&mut self) {
        self.reset();
        self.lora = None;
    }

    pub fn device(&self) -> &MetalDevice {
        &self.device
    }

    pub fn pipeline_cache(&self) -> &Arc<PipelineCache> {
        &self.cache
    }

    pub fn kernels(&self) -> &LoopyKernels {
        &self.kernels
    }

    pub fn weights(&self) -> &ModelWeights {
        &self.weights
    }

    pub fn model_config(&self) -> &GemmaConfig {
        self.weights.config()
    }

    pub fn engine_config(&self) -> &EngineConfig {
        &self.config
    }

    pub fn kv_cache(&self) -> &KvCache {
        &self.kv
    }

    pub fn kv_cache_mut(&mut self) -> &mut KvCache {
        &mut self.kv
    }

    pub fn kv_len(&self) -> usize {
        self.kv.len()
    }

    pub fn cached_tokens(&self) -> &[u32] {
        &self.cached_tokens
    }

    pub fn push_committed_token(&mut self, token: u32) {
        self.cached_tokens.push(token);
    }

    pub fn set_cached_tokens(&mut self, tokens: Vec<u32>) {
        self.cached_tokens = tokens;
    }

    pub fn reset(&mut self) {
        self.kv.clear();
        self.cached_tokens.clear();
    }

    pub fn truncate_to(&mut self, pos: usize) {
        self.kv.truncate_to(pos);
        if pos < self.cached_tokens.len() {
            self.cached_tokens.truncate(pos);
        }
    }

    pub fn profile(&self) -> &EngineProfile {
        &self.profile
    }

    pub fn profile_mut(&mut self) -> &mut EngineProfile {
        &mut self.profile
    }

    pub fn clear_profile(&mut self) {
        self.profile.clear();
    }

    pub fn set_profiling(&mut self, enabled: bool) {
        self.config.profile = enabled;
        self.profile.enabled = enabled;
    }

    pub fn draft_mtp(
        &mut self,
        assistant: &mut crate::assistant::Gemma4Assistant,
        cur_tok: u32,
        start_pos: usize,
        k: usize,
    ) -> Result<Vec<u32>> {
        let h_view = self.scratch.h_nextn.full_view();
        assistant.draft_k(
            &self.weights,
            &self.kv,
            &h_view,
            cur_tok,
            start_pos,
            k,
            Some(&mut self.profile),
        )
    }

    pub fn draft_mtp_with_conf(
        &mut self,
        assistant: &mut crate::assistant::Gemma4Assistant,
        cur_tok: u32,
        start_pos: usize,
        max_k: usize,
        draft_conf: f32,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let h_view = self.scratch.h_nextn.full_view();
        assistant.draft_k_with_conf(
            &self.weights,
            &self.kv,
            &h_view,
            cur_tok,
            start_pos,
            max_k,
            draft_conf,
            Some(&mut self.profile),
        )
    }

    pub fn supports_indirect_decode(&self) -> bool {
        !self.profile.enabled
            && !self
                .weights
                .config()
                .layers
                .iter()
                .any(|l| l.kv_source_layer.is_some())
    }

    /// Runs `n_steps` sequential greedy decode steps pipelined asynchronously on the GPU
    /// via `commit_async()` and GPU-indirect token/position state, avoiding mid-chain host stalls.
    pub fn forward_chain_greedy(
        &mut self,
        first_tok: u32,
        start_pos: usize,
        n_steps: usize,
    ) -> Result<ForwardWindowOutput> {
        if n_steps == 0 || n_steps > MAX_CHAIN_HISTORY {
            return Err(EngineError::InvalidArgument(format!(
                "forward_chain_greedy requires 1..={MAX_CHAIN_HISTORY} steps, got {n_steps}"
            )));
        }
        if !self.supports_indirect_decode() {
            return Err(EngineError::InvalidArgument(
                "forward_chain_greedy requires non-shared-KV layers and disabled per-stage profiling"
                    .to_string(),
            ));
        }

        self.kv.ensure_capacity(start_pos + n_steps)?;
        self.scratch.next_tok_buf.write_slice(0, &[first_tok]);
        self.scratch.step_pos_buf.write_slice(0, &[start_pos as u32]);

        let gcfg = self.weights.config();
        let d = gcfg.hidden_size;
        let eps = gcfg.rms_norm_eps;
        let vocab = gcfg.vocab_size;
        let h_final_view = self.scratch.h_final.view(0, d * 4);
        let inp_view = self.scratch.inp_l.view(0, d * 4);
        let lm_w = self.weights.lm_head();

        let mut pendings = Vec::with_capacity(n_steps);
        let mut stage_bytes = BTreeMap::new();
        let mut total_bytes = 0u64;
        let wall_t0 = std::time::Instant::now();

        for _step in 0..n_steps {
            let mut cmd = CommandBatch::begin_concurrent(
                &self.device,
                Some(self.weights.residency_set()),
                Some("loopy_chain_step"),
            )?;

            let fused_final_norm = encode_embed_and_layers(
                &self.kernels,
                &self.weights,
                &self.scratch,
                AttentionKvMode::Single {
                    kv: &self.kv,
                    start_pos: start_pos + _step,
                    indirect_pos: true,
                },
                &mut cmd,
                1,
                false,
                Some(&h_final_view),
                LastLayerRows::All,
                self.lora.as_ref(),
                &mut stage_bytes,
                &mut total_bytes,
            )?;

            if !fused_final_norm {
                self.kernels.rmsnorm_simple(
                    &cmd,
                    &inp_view,
                    Some(&self.weights.output_norm),
                    &h_final_view,
                    d as u32,
                    1,
                    eps,
                )?;
                cmd.memory_barrier_buffers();
            }

            total_bytes = total_bytes.saturating_add(lm_w.byte_size as u64);
            if let Some(pk6) = self.weights.packed_lm_head_view() {
                self.kernels.lm_head_argmax_packed_q6_k_append(
                    &cmd,
                    pk6,
                    &h_final_view,
                    &self.scratch.argmax_partial_vals,
                    &self.scratch.argmax_partial_idxs,
                    &self.scratch.chain_history,
                    &self.scratch.next_tok_buf,
                    &self.scratch.step_pos_buf,
                    1,
                    start_pos as u32,
                    true,
                )?;
            } else {
                self.kernels.lm_head_argmax_append(
                    &cmd,
                    lm_w.qtype,
                    &lm_w.view,
                    &h_final_view,
                    &self.scratch.argmax_partial_vals,
                    &self.scratch.argmax_partial_idxs,
                    &self.scratch.chain_history,
                    &self.scratch.next_tok_buf,
                    &self.scratch.step_pos_buf,
                    vocab as u32,
                    d as u32,
                    1,
                    start_pos as u32,
                    true,
                )?;
            }

            pendings.push(cmd.commit_async()?);
        }

        let mut gpu_ms = 0.0f64;
        for pending in pendings {
            let (timing, _) = pending.wait()?;
            gpu_ms += timing.gpu_ms;
        }
        let wall_ms = wall_t0.elapsed().as_secs_f64() * 1000.0;

        self.kv.set_len(start_pos + n_steps);
        self.select_h_nextn_from_window(0)?;
        self.profile
            .record_async_steps(gpu_ms, wall_ms, total_bytes, n_steps);

        let token_ids = self.scratch.chain_history.read_vec::<u32>(n_steps);
        Ok(ForwardWindowOutput {
            token_ids,
            logits: None,
            gpu_ms,
            wall_ms,
        })
    }

    pub fn h_nextn_view(&self) -> BufferView {
        self.scratch.h_nextn.full_view()
    }

    pub fn h_final_view(&self) -> BufferView {
        self.scratch.h_final.full_view()
    }

    pub fn read_h_nextn(&self) -> Vec<f32> {
        let d = self.weights.config().hidden_size;
        self.scratch.h_nextn.read_vec::<f32>(d)
    }

    /// Selects `h_final[token_idx]` from the most recent `forward_window` output into `h_nextn`.
    /// Both buffers are `StorageModeShared` and GPU is idle after `commit_and_wait`, so this is
    /// an instant unified-memory copy with zero command-buffer overhead.
    pub fn select_h_nextn_from_window(&self, token_idx: usize) -> Result<()> {
        copy_h_nextn_from_window(&self.weights, &self.scratch, token_idx)
    }

    /// Single-Command-Buffer Decode & Verify Step (`1 <= tokens.len() <= 8`).
    /// Encodes all transformer layers + `output_norm` + LM head + GPU argmax into ONE
    /// `MTLCommandBuffer` with ZERO mid-step CPU synchronization (unless profiling stage splits
    /// are explicitly enabled).
    pub fn forward_window(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        sampling_mode: SamplingMode,
    ) -> Result<ForwardWindowOutput> {
        if start_pos > self.kv.len() {
            return Err(EngineError::InvalidArgument(format!(
                "start_pos={start_pos} exceeds kv_len={}",
                self.kv.len()
            )));
        }
        if start_pos < self.kv.len() {
            self.kv.truncate_to(start_pos);
        }
        run_forward_window(
            &self.device,
            &self.kernels,
            &self.weights,
            &mut self.scratch,
            &mut self.profile,
            &mut KvTargetMut::Single(&mut self.kv),
            tokens,
            start_pos,
            sampling_mode,
            self.lora.as_ref(),
        )
    }

    /// Chunked Batched Prefill using `prefill.metal` tiled GEMM + grouped MoE prefill +
    /// FlashAttention prefill (chunk 256-512).
    pub fn prefill(
        &mut self,
        tokens: &[u32],
        chunk_size: usize,
        sampling_mode: SamplingMode,
    ) -> Result<PrefillOutput> {
        self.prefill_at(tokens, self.kv.len(), chunk_size, sampling_mode)
    }

    /// Prefills `tokens` starting at `start_pos` (truncating KV if `start_pos < kv_len`).
    pub fn prefill_at(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        chunk_size: usize,
        sampling_mode: SamplingMode,
    ) -> Result<PrefillOutput> {
        if start_pos > self.kv.len() {
            return Err(EngineError::InvalidArgument(format!(
                "prefill start_pos={start_pos} exceeds kv_len={}",
                self.kv.len()
            )));
        }
        if start_pos < self.kv.len() {
            self.kv.truncate_to(start_pos);
        }
        run_prefill(
            &self.device,
            &self.kernels,
            &self.weights,
            &mut self.scratch,
            &mut self.profile,
            &mut KvTargetMut::Single(&mut self.kv),
            self.config.max_batch_tokens,
            tokens,
            start_pos,
            chunk_size,
            sampling_mode,
            self.lora.as_ref(),
        )
    }

    /// Prefix-cached prefill for multi-turn chat and HTTP API servers.
    /// Reuses existing KV entries matching the longest common prefix of `full_prompt`
    /// and returns `(PrefillOutput, reused_prefix_tokens)`.
    pub fn prefill_with_prefix_cache(
        &mut self,
        full_prompt: &[u32],
        chunk_size: usize,
        sampling_mode: SamplingMode,
    ) -> Result<(PrefillOutput, usize)> {
        if full_prompt.is_empty() {
            return Err(EngineError::InvalidArgument("prompt cannot be empty".into()));
        }
        let max_match = self.cached_tokens.len().min(self.kv.len()).min(full_prompt.len());
        let mut lcp = 0usize;
        while lcp < max_match && self.cached_tokens[lcp] == full_prompt[lcp] {
            lcp += 1;
        }
        // Always evaluate at least the final token so next_token_id / logits / h_nextn are fresh.
        if lcp == full_prompt.len() && lcp > 0 {
            lcp -= 1;
        }
        // If SWA ring slots wrapped, entries before (kv_len - swa_slack) may have been overwritten;
        // rolling back further than swa_slack would leave stale wrapped entries inside [lcp - W .. lcp).
        if self.kv.swa_capacity() > 0
            && self.kv.len() > self.kv.swa_capacity()
            && lcp < self.kv.len().saturating_sub(self.config.swa_slack)
        {
            lcp = 0;
        }
        self.truncate_to(lcp);
        let out = self.prefill_at(&full_prompt[lcp..], lcp, chunk_size, sampling_mode)?;
        self.cached_tokens = full_prompt.to_vec();
        Ok((out, lcp))
    }

    pub fn estimate_step_bytes(&self, n_tok: usize, start_pos: usize, include_lm_head: bool) -> u64 {
        estimate_model_step_bytes(&self.weights, n_tok, start_pos, include_lm_head)
    }
}

pub(crate) fn copy_h_nextn_from_window(
    weights: &ModelWeights,
    scratch: &ScratchBuffers,
    token_idx: usize,
) -> Result<()> {
    let d = weights.config().hidden_size;
    let needed_bytes = (token_idx + 1) * d * 4;
    if needed_bytes > scratch.h_final.len() {
        return Err(EngineError::InvalidArgument(format!(
            "h_final index {token_idx} out of bounds"
        )));
    }
    unsafe {
        let src = scratch.h_final.contents_ptr().add(token_idx * d * 4);
        let dst = scratch.h_nextn.contents_ptr();
        std::ptr::copy_nonoverlapping(src, dst, d * 4);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_lm_head_greedy(
    _device: &MetalDevice,
    kernels: &LoopyKernels,
    weights: &ModelWeights,
    scratch: &mut ScratchBuffers,
    cmd: &CommandBatch<'_>,
    h_final_view: &BufferView,
    n_tok: usize,
) -> Result<u64> {
    let gcfg = weights.config();
    let d = gcfg.hidden_size;
    let vocab = gcfg.vocab_size;
    let lm_w = weights.lm_head();
    if n_tok <= 16 {
        if let Some(pk6) = weights.packed_lm_head_view() {
            kernels.lm_head_argmax_packed_q6_k(
                cmd,
                pk6,
                h_final_view,
                &scratch.argmax_partial_vals,
                &scratch.argmax_partial_idxs,
                &scratch.out_tokens,
                n_tok as u32,
            )?;
            return Ok(lm_w.byte_size as u64);
        }
    }
    // Models on the Qwen4 quant kernels: logits on the wide GEMV (one token) or the MMA kernel
    // (a verify window), then the argmax over the logits. On an M4 Pro the Q3_K head of Gemma 4
    // 31B takes 3.7 ms for one token and 6.3 ms for seven this way, against 6.1 and 12.4 ms on
    // `lm_head_argmax`.
    if n_tok <= MOE_MAX_VERIFY_TOKENS && scratch.q4q_half.is_some() && Qwen4QuantKernels::supports(lm_w.qtype) && d.is_multiple_of(256) {
        if let Some(logits) = scratch.logits.as_ref().filter(|b| b.len() >= n_tok * vocab * 4) {
            let mat = Q4Mat {
                w: lm_w.view.clone(),
                ty: lm_w.qtype,
                rows: vocab as u32,
                cols: d as u32,
                out: logits.view(0, n_tok * vocab * 4),
                out_stride: vocab as u32,
                ilv: false,
            };
            encode_q4q_linear(kernels, cmd, &[mat], h_final_view, d as u32, n_tok as u32, None)?;
            cmd.memory_barrier_buffers();
            kernels.logits_argmax(
                cmd,
                logits,
                &scratch.argmax_partial_vals,
                &scratch.argmax_partial_idxs,
                &scratch.out_tokens,
                vocab as u32,
                n_tok as u32,
            )?;
            return Ok(lm_w.byte_size as u64);
        }
    }
    if n_tok <= MOE_MAX_VERIFY_TOKENS {
        kernels.lm_head_argmax(
            cmd,
            lm_w.qtype,
            &lm_w.view,
            h_final_view,
            &scratch.argmax_partial_vals,
            &scratch.argmax_partial_idxs,
            &scratch.out_tokens,
            vocab as u32,
            d as u32,
            n_tok as u32,
        )?;
    } else {
        for chunk_start in (0..n_tok).step_by(MOE_MAX_VERIFY_TOKENS) {
            if chunk_start > 0 {
                cmd.memory_barrier_buffers();
            }
            let chunk_len = (n_tok - chunk_start).min(MOE_MAX_VERIFY_TOKENS);
            let h_slice = h_final_view.slice(chunk_start * d * 4, chunk_len * d * 4);
            let out_slice = scratch.out_tokens.view(chunk_start * 4, chunk_len * 4);
            kernels.lm_head_argmax_view(
                cmd,
                lm_w.qtype,
                &lm_w.view,
                &h_slice,
                &scratch.argmax_partial_vals,
                &scratch.argmax_partial_idxs,
                &out_slice,
                vocab as u32,
                d as u32,
                chunk_len as u32,
            )?;
        }
    }
    Ok(lm_w.byte_size as u64)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_forward_window(
    device: &MetalDevice,
    kernels: &LoopyKernels,
    weights: &ModelWeights,
    scratch: &mut ScratchBuffers,
    profile: &mut EngineProfile,
    kv_target: &mut KvTargetMut<'_>,
    tokens: &[u32],
    start_pos: usize,
    sampling_mode: SamplingMode,
    lora: Option<&MetalGemmaLora>,
) -> Result<ForwardWindowOutput> {
    let n_tok = tokens.len();
    if n_tok == 0 || n_tok > MOE_MAX_VERIFY_TOKENS {
        return Err(EngineError::InvalidArgument(format!(
            "forward_window requires 1..={MOE_MAX_VERIFY_TOKENS} tokens, got {n_tok}"
        )));
    }
    let vocab = weights.config().vocab_size;
    for &tok in tokens {
        if (tok as usize) >= vocab {
            return Err(EngineError::InvalidArgument(format!(
                "token id {tok} out of vocab range ({vocab})"
            )));
        }
    }

    kv_target.ensure_capacity(start_pos + n_tok)?;
    scratch.token_ids.write_slice(0, tokens);
    if sampling_mode == SamplingMode::Logits {
        scratch.ensure_logits(device, vocab, n_tok)?;
    }

    let gcfg = weights.config();
    let d = gcfg.hidden_size;
    let eps = gcfg.rms_norm_eps;
    let profiling = profile.enabled;
    let mut stage_bytes = BTreeMap::new();
    let mut total_bytes = 0u64;

    let mut cmd = if profiling {
        CommandBatch::begin_profiled(
            device,
            Some(weights.residency_set()),
            Some("loopy_forward_window"),
        )?
    } else {
        CommandBatch::begin_concurrent(
            device,
            Some(weights.residency_set()),
            Some("loopy_forward_window"),
        )?
    };

    let h_final_view = scratch.h_final.view(0, n_tok * d * 4);
    let fuse_final = (!profiling).then_some(&h_final_view);
    let fused_final_norm = {
        let kv_mode = kv_target.as_attention_mode(start_pos, false);
        encode_embed_and_layers(
            kernels,
            weights,
            scratch,
            kv_mode,
            &mut cmd,
            n_tok,
            profiling,
            fuse_final,
            LastLayerRows::All,
            lora,
            &mut stage_bytes,
            &mut total_bytes,
        )?
    };

    let inp_view = scratch.inp_l.view(0, n_tok * d * 4);
    if !fused_final_norm {
        kernels.rmsnorm_simple(
            &cmd,
            &inp_view,
            Some(&weights.output_norm),
            &h_final_view,
            d as u32,
            n_tok as u32,
            eps,
        )?;
        cmd.memory_barrier_buffers();
    }

    let lm_w = weights.lm_head();
    let lm_bytes = lm_w.byte_size as u64;
    add_stage_bytes(&mut stage_bytes, &mut total_bytes, "LM Head", lm_bytes, profiling);

    match sampling_mode {
        SamplingMode::Greedy => {
            encode_lm_head_greedy(device, kernels, weights, scratch, &cmd, &h_final_view, n_tok)?;
        }
        SamplingMode::Logits => {
            let softcap = gcfg.final_logit_softcap.unwrap_or(0.0);
            let logits_buf = scratch.logits.as_ref().expect("logits buffer allocated");
            kernels.lm_head_logits(
                &cmd,
                lm_w.qtype,
                softcap > 0.0,
                &lm_w.view,
                &h_final_view,
                logits_buf,
                vocab as u32,
                d as u32,
                n_tok as u32,
                softcap,
            )?;
            cmd.memory_barrier_buffers();
            kernels.logits_argmax(
                &cmd,
                logits_buf,
                &scratch.argmax_partial_vals,
                &scratch.argmax_partial_idxs,
                &scratch.out_tokens,
                vocab as u32,
                n_tok as u32,
            )?;
        }
    }
    if profiling {
        cmd.end_stage("LM Head")?;
    }

    let (timing, report) = cmd.commit_and_wait()?;
    kv_target.set_len(start_pos + n_tok);
    copy_h_nextn_from_window(weights, scratch, n_tok - 1)?;
    profile.record_batch(timing, &report, &stage_bytes, total_bytes, n_tok);

    let token_ids = scratch.out_tokens.read_vec::<u32>(n_tok);
    let logits = if sampling_mode == SamplingMode::Logits {
        Some(
            scratch
                .logits
                .as_ref()
                .unwrap()
                .read_vec::<f32>(n_tok * vocab),
        )
    } else {
        None
    };

    let (gpu_ms, wall_ms) = if profiling && !report.stages.is_empty() {
        (
            report.stages.values().map(|s| s.gpu_ms).sum(),
            report.stages.values().map(|s| s.wall_ms).sum(),
        )
    } else {
        (timing.gpu_ms, timing.wall_ms)
    };

    Ok(ForwardWindowOutput {
        token_ids,
        logits,
        gpu_ms,
        wall_ms,
    })
}

#[allow(clippy::too_many_arguments)]
/// `LOOPY_GEMMA4_PREFILL_TAIL=0` runs the last layer of every prefill chunk for all its tokens.
fn prefill_tail_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LOOPY_GEMMA4_PREFILL_TAIL").map_or(true, |v| v.trim() != "0"))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_prefill(
    device: &MetalDevice,
    kernels: &LoopyKernels,
    weights: &ModelWeights,
    scratch: &mut ScratchBuffers,
    profile: &mut EngineProfile,
    kv_target: &mut KvTargetMut<'_>,
    max_batch_tokens: usize,
    tokens: &[u32],
    start_pos: usize,
    chunk_size: usize,
    sampling_mode: SamplingMode,
    lora: Option<&MetalGemmaLora>,
) -> Result<PrefillOutput> {
    if tokens.is_empty() {
        return Err(EngineError::InvalidArgument("prefill tokens cannot be empty".into()));
    }
    let vocab = weights.config().vocab_size;
    for &tok in tokens {
        if (tok as usize) >= vocab {
            return Err(EngineError::InvalidArgument(format!(
                "token id {tok} out of vocab range ({vocab})"
            )));
        }
    }

    let eff_chunk = chunk_size.clamp(1, max_batch_tokens);
    kv_target.ensure_capacity(start_pos + tokens.len())?;

    let mut total_gpu_ms = 0.0f64;
    let mut total_wall_ms = 0.0f64;
    let mut total_bytes_all = 0u64;
    let mut next_token_id = 0u32;
    let mut last_logits = None;

    let chunks: Vec<&[u32]> = tokens.chunks(eff_chunk).collect();
    let mut cur_pos = start_pos;

    for (ci, chunk) in chunks.iter().enumerate() {
        let is_last = ci + 1 == chunks.len();
        let n_tok = chunk.len();

        if is_last && n_tok <= MOE_MAX_VERIFY_TOKENS {
            let out = run_forward_window(
                device,
                kernels,
                weights,
                scratch,
                profile,
                kv_target,
                chunk,
                cur_pos,
                sampling_mode,
                lora,
            )?;
            total_gpu_ms += out.gpu_ms;
            total_wall_ms += out.wall_ms;
            total_bytes_all += estimate_model_step_bytes(weights, n_tok, cur_pos, true);
            next_token_id = *out.token_ids.last().unwrap();
            last_logits = out.logits.map(|mut l| {
                let tail_start = (n_tok - 1) * vocab;
                l.split_off(tail_start)
            });
            cur_pos += n_tok;
            continue;
        }

        scratch.token_ids.write_slice(0, chunk);
        if is_last && sampling_mode == SamplingMode::Logits {
            scratch.ensure_logits(device, vocab, 1)?;
        }

        let gcfg = weights.config();
        let d = gcfg.hidden_size;
        let eps = gcfg.rms_norm_eps;
        let profiling = profile.enabled;
        let mut stage_bytes = BTreeMap::new();
        let mut chunk_bytes = 0u64;

        let mut cmd = if profiling {
            CommandBatch::begin_profiled(
                device,
                Some(weights.residency_set()),
                Some("loopy_prefill_chunk"),
            )?
        } else {
            CommandBatch::begin_concurrent(
                device,
                Some(weights.residency_set()),
                Some("loopy_prefill_chunk"),
            )?
        };

        {
            let kv_mode = kv_target.as_attention_mode(cur_pos, false);
            let last_rows = if !prefill_tail_on() {
                LastLayerRows::All
            } else if is_last {
                LastLayerRows::Last
            } else {
                LastLayerRows::None
            };
            let _ = encode_embed_and_layers(
                kernels,
                weights,
                scratch,
                kv_mode,
                &mut cmd,
                n_tok,
                profiling,
                None,
                last_rows,
                lora,
                &mut stage_bytes,
                &mut chunk_bytes,
            )?;
        }

        if is_last {
            let last_inp_view = scratch.inp_l.view((n_tok - 1) * d * 4, d * 4);
            let h_nextn_view = scratch.h_nextn.full_view();
            kernels.rmsnorm_simple(
                &cmd,
                &last_inp_view,
                Some(&weights.output_norm),
                &h_nextn_view,
                d as u32,
                1,
                eps,
            )?;
            cmd.memory_barrier_buffers();

            let lm_w = weights.lm_head();
            add_stage_bytes(
                &mut stage_bytes,
                &mut chunk_bytes,
                "LM Head",
                lm_w.byte_size as u64,
                profiling,
            );
            match sampling_mode {
                SamplingMode::Greedy => {
                    encode_lm_head_greedy(device, kernels, weights, scratch, &cmd, &h_nextn_view, 1)?;
                }
                SamplingMode::Logits => {
                    let softcap = gcfg.final_logit_softcap.unwrap_or(0.0);
                    let logits_buf = scratch.logits.as_ref().unwrap();
                    kernels.lm_head_logits(
                        &cmd,
                        lm_w.qtype,
                        softcap > 0.0,
                        &lm_w.view,
                        &h_nextn_view,
                        logits_buf,
                        vocab as u32,
                        d as u32,
                        1,
                        softcap,
                    )?;
                    cmd.memory_barrier_buffers();
                    kernels.logits_argmax(
                        &cmd,
                        logits_buf,
                        &scratch.argmax_partial_vals,
                        &scratch.argmax_partial_idxs,
                        &scratch.out_tokens,
                        vocab as u32,
                        1,
                    )?;
                }
            }
            if profiling {
                cmd.end_stage("LM Head")?;
            }
        }

        let (timing, report) = cmd.commit_and_wait()?;
        kv_target.set_len(cur_pos + n_tok);
        profile.record_batch(timing, &report, &stage_bytes, chunk_bytes, n_tok);

        let (c_gpu, c_wall) = if profiling && !report.stages.is_empty() {
            (
                report.stages.values().map(|s| s.gpu_ms).sum::<f64>(),
                report.stages.values().map(|s| s.wall_ms).sum::<f64>(),
            )
        } else {
            (timing.gpu_ms, timing.wall_ms)
        };
        total_gpu_ms += c_gpu;
        total_wall_ms += c_wall;
        total_bytes_all += chunk_bytes;

        if is_last {
            next_token_id = scratch.out_tokens.read_vec::<u32>(1)[0];
            if sampling_mode == SamplingMode::Logits {
                last_logits = Some(scratch.logits.as_ref().unwrap().read_vec::<f32>(vocab));
            }
        }
        cur_pos += n_tok;
    }

    let eff_gb_s = if total_gpu_ms > 0.0 {
        (total_bytes_all as f64) / (total_gpu_ms * 1e-3) / 1e9
    } else {
        0.0
    };

    Ok(PrefillOutput {
        next_token_id,
        logits: last_logits,
        prompt_tokens: tokens.len(),
        gpu_ms: total_gpu_ms,
        wall_ms: total_wall_ms,
        eff_gb_s,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_embed_and_layers(
    kernels: &LoopyKernels,
    weights: &ModelWeights,
    scratch: &ScratchBuffers,
    kv_mode: AttentionKvMode<'_>,
    cmd: &mut CommandBatch<'_>,
    n_tok: usize,
    profiling: bool,
    fuse_final_output_norm: Option<&BufferView>,
    last_rows: LastLayerRows,
    lora: Option<&MetalGemmaLora>,
    stage_bytes: &mut BTreeMap<String, u64>,
    total_bytes: &mut u64,
) -> Result<bool> {
    let indirect_pos = matches!(kv_mode, AttentionKvMode::Single { indirect_pos: true, .. });
    if indirect_pos && n_tok != 1 {
        return Err(EngineError::InvalidArgument(
            "indirect_pos encode requires n_tok == 1".to_string(),
        ));
    }
    let gcfg = weights.config();
    let d = gcfg.hidden_size;
    let ff = gcfg.feed_forward_length;
    let eps = gcfg.rms_norm_eps;
    let n_tok_u32 = n_tok as u32;
    let d_u32 = d as u32;
    let ff_u32 = ff as u32;

    let inp_view = scratch.inp_l.view(0, n_tok * d * 4);
    let norm_view = scratch.norm.view(0, n_tok * d * 4);
    let q4q_half_view = scratch.q4q_half.as_ref().map(|b| b.full_view());
    let xh = q4q_half_view.as_ref();

    let embed_scale = (d as f32).sqrt();
    if indirect_pos {
        kernels.embed_lookup_indirect(
            cmd,
            weights.token_embd.qtype,
            &weights.token_embd.view,
            &scratch.next_tok_buf,
            &scratch.step_pos_buf,
            &inp_view,
            d_u32,
            0,
            false,
            embed_scale,
        )?;
    } else {
        kernels.embed_lookup_scale(
            cmd,
            weights.token_embd.qtype,
            &weights.token_embd.view,
            &scratch.token_ids,
            &inp_view,
            d_u32,
            n_tok_u32,
            embed_scale,
        )?;
    }
    cmd.memory_barrier_buffers();
    let emb_row_bytes = weights.token_embd.qtype.row_bytes(d) as u64;
    add_stage_bytes(
        stage_bytes,
        total_bytes,
        "Embed",
        (n_tok as u64) * (emb_row_bytes + (d as u64) * 4),
        profiling,
    );
    if profiling {
        cmd.end_stage("Embed")?;
    }

    let mut next_norm_ready = false;
    let mut fused_final_norm = false;

    for layer_idx in 0..gcfg.n_layers {
        let lcfg = &gcfg.layers[layer_idx];
        let lw = &weights.layers[layer_idx];
        let hd = lcfg.head_dim;
        let vd = lcfg.value_dim;
        let q_dim = lcfg.n_heads * hd;
        let k_dim = lcfg.n_kv_heads * hd;
        let v_dim = lcfg.n_kv_heads * vd;

        let q_view = scratch.q.view(0, n_tok * q_dim * 4);
        let k_view = scratch.k.view(0, n_tok * k_dim * 4);
        let v_view = scratch.v.view(0, n_tok * v_dim * 4);
        let layer_lora = lora.and_then(|l| l.layer(layer_idx));

        if !next_norm_ready {
            kernels.rmsnorm_simple(
                cmd,
                &inp_view,
                Some(&lw.attn_norm),
                &norm_view,
                d_u32,
                n_tok_u32,
                eps,
            )?;
            cmd.memory_barrier_buffers();
        }
        next_norm_ready = false;

        let rope_freqs_opt = if lcfg.uses_rope_freqs {
            weights.rope_freqs.as_ref()
        } else {
            None
        };
        let has_rf = u32::from(rope_freqs_opt.is_some());

        let mut qkv_bytes = lw.attn_q.byte_size as u64;
        if lcfg.kv_source_layer.is_some() {
            encode_linear(
                kernels,
                cmd,
                &lw.attn_q,
                &norm_view,
                &q_view,
                q_dim as u32,
                d_u32,
                n_tok_u32,
                xh,
            )?;
            cmd.memory_barrier_buffers();
            if let (Some(l), Some(pair)) = (lora, layer_lora.and_then(|ll| ll.attn_q.as_ref())) {
                l.apply_inplace(&kernels.cache, cmd, pair, &norm_view, d, &q_view, q_dim, n_tok)?;
            }
            for t in 0..n_tok {
                let pos_t = match kv_mode {
                    AttentionKvMode::Single { start_pos, .. } => start_pos + t,
                    AttentionKvMode::SingleSlot { start_pos, .. } => start_pos + t,
                    AttentionKvMode::Batched { active_positions, .. } => active_positions[t],
                };
                let q_slice = q_view.slice(t * q_dim * 4, q_dim * 4);
                kernels.assistant_q_norm_rope(
                    cmd,
                    lcfg.is_swa,
                    &q_slice,
                    &lw.attn_q_norm,
                    rope_freqs_opt,
                    loopy_metal::AssistantQNormRopeParams {
                        n_q_heads: lcfg.n_heads as u32,
                        head_dim: hd as u32,
                        pos: pos_t as u32,
                        rope_n_dims: lcfg.rope_dim as u32,
                        has_rope_freqs: has_rf,
                        rope_theta: lcfg.rope_theta,
                        eps,
                        _pad: 0,
                    },
                )?;
            }
            cmd.memory_barrier_buffers();
        } else {
            let wk = lw.attn_k.as_ref().expect("attn_k present");
            qkv_bytes += wk.byte_size as u64;
            if let Some(wv) = &lw.attn_v {
                qkv_bytes += wv.byte_size as u64;
            }
            let packed_v_ok = lcfg.k_eq_v
                || lw
                    .attn_v
                    .as_ref()
                    .is_some_and(|wv| wv.packed_q4.is_some());
            let same_qtype = lw.attn_q.qtype == wk.qtype
                && lw.attn_v.as_ref().is_none_or(|wv| wv.qtype == lw.attn_q.qtype);

            let qkv_q4q = lw.attn_q.on_q4q(n_tok_u32) || wk.on_q4q(n_tok_u32) || lw.attn_v.as_ref().is_some_and(|wv| wv.on_q4q(n_tok_u32));
            if qkv_q4q {
                let mut mats = vec![
                    q4q_mat(&lw.attn_q, &q_view, q_dim as u32, d_u32),
                    q4q_mat(wk, &k_view, k_dim as u32, d_u32),
                ];
                if !lcfg.k_eq_v {
                    let wv = lw.attn_v.as_ref().expect("attn_v present when !k_eq_v");
                    mats.push(q4q_mat(wv, &v_view, v_dim as u32, d_u32));
                }
                encode_q4q_linear(kernels, cmd, &mats, &norm_view, d_u32, n_tok_u32, xh)?;
            } else if let (Some(pq), Some(pk)) = (&lw.attn_q.packed_q4, &wk.packed_q4) {
                if packed_v_ok {
                    kernels.quant_packed_qkv_q4_0(
                        cmd,
                        lcfg.k_eq_v,
                        &norm_view,
                        pq.as_view(),
                        pk.as_view(),
                        lw.attn_v
                            .as_ref()
                            .and_then(|w| w.packed_q4.as_ref().map(|p| p.as_view())),
                        &q_view,
                        &k_view,
                        &v_view,
                        n_tok_u32,
                    )?;
                } else {
                    encode_linear(kernels, cmd, &lw.attn_q, &norm_view, &q_view, q_dim as u32, d_u32, n_tok_u32, xh)?;
                    encode_linear(kernels, cmd, wk, &norm_view, &k_view, k_dim as u32, d_u32, n_tok_u32, xh)?;
                    if !lcfg.k_eq_v {
                        let wv = lw.attn_v.as_ref().expect("attn_v present when !k_eq_v");
                        encode_linear(kernels, cmd, wv, &norm_view, &v_view, v_dim as u32, d_u32, n_tok_u32, xh)?;
                    }
                }
            } else if same_qtype && lw.attn_q.packed_q4.is_none() && wk.packed_q4.is_none() {
                kernels.qkv_proj_from_norm(
                    cmd,
                    lw.attn_q.qtype,
                    lcfg.k_eq_v,
                    &norm_view,
                    &lw.attn_q.view,
                    &wk.view,
                    lw.attn_v.as_ref().map(|w| &w.view),
                    &q_view,
                    &k_view,
                    &v_view,
                    d_u32,
                    q_dim as u32,
                    k_dim as u32,
                    v_dim as u32,
                    n_tok_u32,
                    eps,
                )?;
            } else {
                encode_linear(
                    kernels,
                    cmd,
                    &lw.attn_q,
                    &norm_view,
                    &q_view,
                    q_dim as u32,
                    d_u32,
                    n_tok_u32,
                    xh,
                )?;
                encode_linear(
                    kernels,
                    cmd,
                    wk,
                    &norm_view,
                    &k_view,
                    k_dim as u32,
                    d_u32,
                    n_tok_u32,
                    xh,
                )?;
                if !lcfg.k_eq_v {
                    let wv = lw.attn_v.as_ref().expect("attn_v present when !k_eq_v");
                    encode_linear(
                        kernels,
                        cmd,
                        wv,
                        &norm_view,
                        &v_view,
                        v_dim as u32,
                        d_u32,
                        n_tok_u32,
                        xh,
                    )?;
                }
            }
            cmd.memory_barrier_buffers();
            if let (Some(l), Some(ll)) = (lora, layer_lora) {
                for (pair, y, y_stride) in [
                    (ll.attn_q.as_ref(), &q_view, q_dim),
                    (ll.attn_k.as_ref(), &k_view, k_dim),
                    (ll.attn_v.as_ref(), &v_view, v_dim),
                ] {
                    if let Some(p) = pair {
                        l.apply_inplace(&kernels.cache, cmd, p, &norm_view, d, y, y_stride, n_tok)?;
                    }
                }
            }

            let kn_view = lw.attn_k_norm.as_ref().expect("attn_k_norm present");
            match kv_mode {
                AttentionKvMode::Single {
                    kv,
                    start_pos,
                    indirect_pos,
                } => {
                    let qkn_params = QkNormRopeParams {
                        n_tok: n_tok_u32,
                        n_q_heads: lcfg.n_heads as u32,
                        n_kv_heads: lcfg.n_kv_heads as u32,
                        head_dim: hd as u32,
                        start_pos: start_pos as u32,
                        kv_capacity: kv.layer_capacity(layer_idx) as u32,
                        rope_n_dims: lcfg.rope_dim as u32,
                        has_rope_freqs: has_rf,
                        rope_theta: lcfg.rope_theta,
                        eps,
                        _pad0: 0,
                        _pad1: 0,
                    };
                    if indirect_pos {
                        kernels.qk_v_norm_rope_kv_write_indirect_pos(
                            cmd,
                            lcfg.is_swa,
                            lcfg.k_eq_v,
                            &q_view,
                            &k_view,
                            &v_view,
                            &lw.attn_q_norm,
                            kn_view,
                            rope_freqs_opt,
                            kv.k_view(layer_idx),
                            kv.v_view(layer_idx),
                            &scratch.step_pos_buf,
                            qkn_params,
                        )?;
                    } else {
                        kernels.qk_v_norm_rope_kv_write(
                            cmd,
                            lcfg.is_swa,
                            lcfg.k_eq_v,
                            &q_view,
                            &k_view,
                            &v_view,
                            &lw.attn_q_norm,
                            kn_view,
                            rope_freqs_opt,
                            kv.k_view(layer_idx),
                            kv.v_view(layer_idx),
                            qkn_params,
                        )?;
                    }
                }
                AttentionKvMode::SingleSlot {
                    kv,
                    slot,
                    start_pos,
                } => {
                    let qkn_params = QkNormRopeParams {
                        n_tok: n_tok_u32,
                        n_q_heads: lcfg.n_heads as u32,
                        n_kv_heads: lcfg.n_kv_heads as u32,
                        head_dim: hd as u32,
                        start_pos: start_pos as u32,
                        kv_capacity: kv.layer_slot_capacity(layer_idx) as u32,
                        rope_n_dims: lcfg.rope_dim as u32,
                        has_rope_freqs: has_rf,
                        rope_theta: lcfg.rope_theta,
                        eps,
                        _pad0: 0,
                        _pad1: 0,
                    };
                    kernels.qk_v_norm_rope_kv_write(
                        cmd,
                        lcfg.is_swa,
                        lcfg.k_eq_v,
                        &q_view,
                        &k_view,
                        &v_view,
                        &lw.attn_q_norm,
                        kn_view,
                        rope_freqs_opt,
                        kv.slot_k_view(layer_idx, slot),
                        kv.slot_v_view(layer_idx, slot),
                        qkn_params,
                    )?;
                }
                AttentionKvMode::Batched {
                    kv,
                    swa_slot_base,
                    full_slot_base,
                    seq_pos,
                    ..
                } => {
                    let slot_base = if lcfg.is_swa {
                        swa_slot_base
                    } else {
                        full_slot_base
                    };
                    kernels.qk_v_norm_rope_kv_write_batched(
                        cmd,
                        lcfg.is_swa,
                        lcfg.k_eq_v,
                        &q_view,
                        &k_view,
                        &v_view,
                        &lw.attn_q_norm,
                        kn_view,
                        rope_freqs_opt,
                        kv.k_view(layer_idx),
                        kv.v_view(layer_idx),
                        slot_base,
                        seq_pos,
                        BatchedQkNormRopeParams {
                            batch_size: n_tok_u32,
                            n_q_heads: lcfg.n_heads as u32,
                            n_kv_heads: lcfg.n_kv_heads as u32,
                            head_dim: hd as u32,
                            kv_capacity: kv.layer_slot_capacity(layer_idx) as u32,
                            rope_n_dims: lcfg.rope_dim as u32,
                            has_rope_freqs: has_rf,
                            rope_theta: lcfg.rope_theta,
                            eps,
                            _pad0: 0,
                            _pad1: 0,
                            _pad2: 0,
                        },
                    )?;
                }
            }
            cmd.memory_barrier_buffers();
        }
        add_stage_bytes(stage_bytes, total_bytes, "QKV", qkv_bytes, profiling);
        if profiling {
            cmd.end_stage("QKV")?;
        }

        // See LastLayerRows. From here on the last layer may run for the last token alone: every
        // view starts at that token's row and the attention at its position.
        let last_rows = if layer_idx + 1 == gcfg.n_layers && !matches!(kv_mode, AttentionKvMode::Batched { .. }) {
            last_rows
        } else {
            LastLayerRows::All
        };
        if last_rows == LastLayerRows::None {
            break;
        }
        let row0 = if last_rows == LastLayerRows::Last { n_tok - 1 } else { 0 };
        let n_tok = n_tok - row0;
        let n_tok_u32 = n_tok as u32;
        let inp_view = scratch.inp_l.view(row0 * d * 4, n_tok * d * 4);
        let norm_view = scratch.norm.view(row0 * d * 4, n_tok * d * 4);
        let tmp_o_view = scratch.tmp_o.view(row0 * d * 4, n_tok * d * 4);
        let attn_out_view = scratch.attn_out.view(row0 * d * 4, n_tok * d * 4);
        let mlp_inter_view = scratch.mlp_inter.view(row0 * ff * 4, n_tok * ff * 4);
        let mlp_up_view = scratch.mlp_up.as_ref().map(|b| b.view(row0 * ff * 4, n_tok * ff * 4));
        let tmp_mlp_view = scratch.tmp_mlp.view(row0 * d * 4, n_tok * d * 4);
        let h_mlp_view = scratch.h_mlp.view(row0 * d * 4, n_tok * d * 4);
        let x_moe_view = scratch.x_moe.view(row0 * d * 4, n_tok * d * 4);
        let q_view = scratch.q.view(row0 * q_dim * 4, n_tok * q_dim * 4);
        let attn_res_view = scratch.attn_res.view(row0 * q_dim * 4, n_tok * q_dim * 4);
        let kv_mode = match kv_mode {
            AttentionKvMode::Single { kv, start_pos, indirect_pos } => {
                AttentionKvMode::Single { kv, start_pos: start_pos + row0, indirect_pos }
            }
            AttentionKvMode::SingleSlot { kv, slot, start_pos } => {
                AttentionKvMode::SingleSlot { kv, slot, start_pos: start_pos + row0 }
            }
            AttentionKvMode::Batched { kv, swa_slot_base, full_slot_base, seq_pos, active_positions } => {
                AttentionKvMode::Batched { kv, swa_slot_base, full_slot_base, seq_pos, active_positions }
            }
        };

        // 2. Attention
        let (kv_src, max_k_pos, attn_seq_count) = match kv_mode {
            AttentionKvMode::Single { kv, start_pos, .. } => {
                (kv.resolve_layer(layer_idx), start_pos + n_tok - 1, 1usize)
            }
            AttentionKvMode::SingleSlot { kv, start_pos, .. } => {
                (kv.resolve_layer(layer_idx), start_pos + n_tok - 1, 1usize)
            }
            AttentionKvMode::Batched {
                kv,
                active_positions,
                ..
            } => (
                kv.resolve_layer(layer_idx),
                active_positions.iter().copied().max().unwrap_or(0),
                active_positions.len().max(1),
            ),
        };
        let k_len = if lcfg.is_swa && gcfg.sliding_window > 0 {
            (max_k_pos + 1).min(gcfg.sliding_window)
        } else {
            max_k_pos + 1
        };

        match kv_mode {
            AttentionKvMode::Single {
                kv,
                start_pos,
                indirect_pos,
            } => {
                let (_, attn_grid_heads) = attn_decode_kernel_info(lcfg.n_heads, lcfg.n_kv_heads, hd);
                let n_splits = if n_tok <= MOE_MAX_VERIFY_TOKENS {
                    choose_attn_splits(attn_grid_heads, n_tok, k_len, MAX_ATTN_SPLITS)
                } else {
                    1
                };
                let attn_params = AttnParams {
                    n_tok: n_tok_u32,
                    n_q_heads: lcfg.n_heads as u32,
                    n_kv_heads: lcfg.n_kv_heads as u32,
                    head_dim: hd as u32,
                    start_pos: start_pos as u32,
                    kv_capacity: kv.layer_capacity(kv_src) as u32,
                    window_size: gcfg.sliding_window as u32,
                    n_splits: n_splits as u32,
                    scale: gcfg.attn_scale,
                    kv_valid_len: 0,
                    _pad1: 0,
                    _pad2: 0,
                };
                if indirect_pos {
                    kernels.attn_decode_indirect_pos(
                        cmd,
                        lcfg.is_swa,
                        &q_view,
                        kv.k_view(kv_src),
                        kv.v_view(kv_src),
                        &attn_res_view,
                        &scratch.partial_o,
                        &scratch.partial_ml,
                        &scratch.step_pos_buf,
                        attn_params,
                    )?;
                } else {
                    kernels.attention_forward(
                        cmd,
                        lcfg.is_swa,
                        &q_view,
                        kv.k_view(kv_src),
                        kv.v_view(kv_src),
                        &attn_res_view,
                        &scratch.partial_o,
                        &scratch.partial_ml,
                        attn_params,
                    )?;
                }
            }
            AttentionKvMode::SingleSlot {
                kv,
                slot,
                start_pos,
            } => {
                let (_, attn_grid_heads) = attn_decode_kernel_info(lcfg.n_heads, lcfg.n_kv_heads, hd);
                let n_splits = if n_tok <= MOE_MAX_VERIFY_TOKENS {
                    choose_attn_splits(attn_grid_heads, n_tok, k_len, MAX_ATTN_SPLITS)
                } else {
                    1
                };
                kernels.attention_forward(
                    cmd,
                    lcfg.is_swa,
                    &q_view,
                    kv.slot_k_view(kv_src, slot),
                    kv.slot_v_view(kv_src, slot),
                    &attn_res_view,
                    &scratch.partial_o,
                    &scratch.partial_ml,
                    AttnParams {
                        n_tok: n_tok_u32,
                        n_q_heads: lcfg.n_heads as u32,
                        n_kv_heads: lcfg.n_kv_heads as u32,
                        head_dim: hd as u32,
                        start_pos: start_pos as u32,
                        kv_capacity: kv.layer_slot_capacity(kv_src) as u32,
                        window_size: gcfg.sliding_window as u32,
                        n_splits: n_splits as u32,
                        scale: gcfg.attn_scale,
                        kv_valid_len: 0,
                        _pad1: 0,
                        _pad2: 0,
                    },
                )?;
            }
            AttentionKvMode::Batched {
                kv,
                swa_slot_base,
                full_slot_base,
                seq_pos,
                active_positions,
            } => {
                let gqa_ratio = lcfg.n_heads / lcfg.n_kv_heads.max(1);
                let batch_grid_heads = if hd > 256
                    && hd <= 512
                    && hd.is_multiple_of(32)
                    && gqa_ratio.is_multiple_of(4)
                    && lcfg.n_heads.is_multiple_of(4)
                {
                    lcfg.n_heads / 4
                } else {
                    lcfg.n_kv_heads
                };
                let n_splits = choose_attn_splits(
                    batch_grid_heads,
                    active_positions.len(),
                    k_len,
                    MAX_ATTN_SPLITS,
                );
                let src_is_swa = gcfg.layers[kv_src].is_swa;
                let slot_base_src = if src_is_swa {
                    swa_slot_base
                } else {
                    full_slot_base
                };
                kernels.attn_decode_batched(
                    cmd,
                    lcfg.is_swa,
                    &q_view,
                    kv.k_view(kv_src),
                    kv.v_view(kv_src),
                    &attn_res_view,
                    &scratch.partial_o,
                    &scratch.partial_ml,
                    slot_base_src,
                    seq_pos,
                    BatchedAttnParams {
                        batch_size: n_tok_u32,
                        n_q_heads: lcfg.n_heads as u32,
                        n_kv_heads: lcfg.n_kv_heads as u32,
                        head_dim: hd as u32,
                        kv_capacity: kv.layer_slot_capacity(kv_src) as u32,
                        window_size: gcfg.sliding_window as u32,
                        n_splits: n_splits as u32,
                        scale: gcfg.attn_scale,
                    },
                )?;
            }
        }
        cmd.memory_barrier_buffers();
        let attn_bytes = (attn_seq_count * k_len * lcfg.n_kv_heads * hd * 2 * 2) as u64;
        add_stage_bytes(stage_bytes, total_bytes, "Attention", attn_bytes, profiling);
        if profiling {
            cmd.end_stage("Attention")?;
        }

        if !(lw.ffn_gate.qtype == lw.ffn_up.qtype && (n_tok <= 2 || d.is_multiple_of(32))) {
            return Err(EngineError::Unsupported(format!(
                "mixed dense MLP quant types ({:?} vs {:?}) or unaligned hidden_size={d} for n_tok={n_tok}",
                lw.ffn_gate.qtype, lw.ffn_up.qtype
            )));
        }

        if let Some(moe) = lw.moe.as_ref().filter(|_| !profiling) {
            let pfn1 = lw.post_ffw_norm_1.as_ref().expect("post_ffw_norm_1 checked");

            encode_linear(
                kernels,
                cmd,
                &lw.attn_output,
                &attn_res_view,
                &tmp_o_view,
                d_u32,
                q_dim as u32,
                n_tok_u32,
                xh,
            )?;
            cmd.memory_barrier_buffers();
            if let (Some(l), Some(pair)) = (lora, layer_lora.and_then(|ll| ll.attn_output.as_ref())) {
                l.apply_inplace(&kernels.cache, cmd, pair, &attn_res_view, q_dim, &tmp_o_view, d, n_tok)?;
            }

            kernels.post_attn_prep_all(
                cmd,
                &tmp_o_view,
                &lw.post_attention_norm,
                &inp_view,
                &lw.ffn_norm,
                &moe.pre_ffw_norm_2,
                &moe.gate_inp_scale,
                &attn_out_view,
                &norm_view,
                &x_moe_view,
                None,
                d_u32,
                n_tok_u32,
                eps,
            )?;
            cmd.memory_barrier_buffers();

            let n_exp = gcfg.n_experts;
            let top_k = gcfg.n_experts_used;
            let moe_ff = gcfg.expert_feed_forward_length;
            let (gu_qtype, sep_gu, w_g_or_gu, w_u_sep) = match &moe.gate_up {
                MoeGateUpWeight::Fused(w) => (w.qtype, false, &w.view, None),
                MoeGateUpWeight::Split { gate, up } => {
                    (gate.qtype, true, &gate.view, Some(&up.view))
                }
            };
            let moe_inter_buf = scratch.moe_inter.as_ref().expect("moe_inter");
            let moe_partial_buf = scratch.moe_partial.as_ref().expect("moe_partial");
            let use_split_router = d <= 8192 && n_exp <= MOE_MAX_EXPERTS;
            let ink2_moe = moe_on_ink2(moe, gu_qtype, sep_gu)?;
            let ink2_tgs = Inkling2QuantKernels::gmoe_row_tgs(
                d_u32,
                moe_ff as u32,
                gu_qtype,
                moe.down_exps.qtype,
                top_k as u32,
                n_tok_u32,
            );
            let use_grouped_moe = ((moe.packed_moe.is_some() || ink2_moe) && n_tok <= MOE_PLAN_MAX_TOKENS)
                || n_tok <= MOE_MAX_VERIFY_TOKENS;
            if ink2_moe && !use_split_router {
                return Err(EngineError::Unsupported(format!(
                    "MoE experts of type {gu_qtype:?}/{:?} need at most {MOE_MAX_EXPERTS} experts and a hidden size up to 8192",
                    moe.down_exps.qtype
                )));
            }
            // Set by the long-window Inkling 2 route: the experts are already summed per token.
            let mut ink2_sum: Option<&MetalBuffer> = None;

            if use_grouped_moe {
                let plan_buf = scratch.moe_plan.as_ref().expect("moe_plan");
                if use_split_router {
                    // The router, the plan and the expert gate/up read nothing the dense MLP
                    // writes. With `lead` each goes one barrier segment earlier, next to a dense
                    // kernel: router with gate/up, plan with the GELU product, expert gate/up
                    // with the dense down. Same kernels and inputs, one segment less per layer.
                    let lead = ink2_moe && moe_lead_on();
                    let router = || {
                        kernels.moe_router_logits(
                            cmd,
                            moe.gate_inp_weight.qtype,
                            &moe.gate_inp_weight.view,
                            None,
                            None,
                            d_u32,
                            n_exp as u32,
                            top_k as u32,
                            n_tok_u32,
                            moe_ff as u32,
                            eps,
                        )
                    };
                    let dense_down = || -> Result<()> {
                        encode_linear(
                            kernels,
                            cmd,
                            &lw.ffn_down,
                            &mlp_inter_view,
                            &tmp_mlp_view,
                            d_u32,
                            ff_u32,
                            n_tok_u32,
                            xh,
                        )?;
                        if let (Some(l), Some(pair)) = (lora, layer_lora.and_then(|ll| ll.ffn_down.as_ref())) {
                            cmd.memory_barrier_buffers();
                            l.apply_inplace(&kernels.cache, cmd, pair, &mlp_inter_view, ff, &tmp_mlp_view, d, n_tok)?;
                        }
                        Ok(())
                    };
                    if lead {
                        router()?;
                    }
                    let split = encode_dense_mlp_gate_up(
                        kernels,
                        cmd,
                        &lw.ffn_gate,
                        &lw.ffn_up,
                        &norm_view,
                        &mlp_inter_view,
                        mlp_up_view.as_ref(),
                        d_u32,
                        ff_u32,
                        n_tok_u32,
                        xh,
                        None,
                        lora,
                        layer_lora,
                    )?;
                    if !lead {
                        router()?;
                        cmd.memory_barrier_buffers();
                        dense_down()?;
                    } else if !split {
                        cmd.memory_barrier_buffers();
                    }
                    if ink2_moe {
                        kernels.moe_build_plan_from_logits_slot_major(
                            cmd,
                            None,
                            &moe.down_exps_scale,
                            plan_buf,
                            d_u32,
                            n_exp as u32,
                            top_k as u32,
                            n_tok_u32,
                            moe_ff as u32,
                            eps,
                            ink2_tgs.0,
                            ink2_tgs.1,
                        )?;
                    } else if moe.packed_moe.is_some() {
                        kernels.moe_build_plan_from_logits_packed(
                            cmd,
                            None,
                            &moe.down_exps_scale,
                            plan_buf,
                            d_u32,
                            n_exp as u32,
                            top_k as u32,
                            n_tok_u32,
                            moe_ff as u32,
                            eps,
                        )?;
                    } else {
                        kernels.moe_build_plan_from_logits(
                            cmd,
                            None,
                            &moe.down_exps_scale,
                            plan_buf,
                            d_u32,
                            n_exp as u32,
                            top_k as u32,
                            n_tok_u32,
                            moe_ff as u32,
                            eps,
                        )?;
                    }
                    cmd.memory_barrier_buffers();
                    if lead {
                        dense_down()?;
                    }
                } else {
                    encode_dense_mlp_gate_up(
                        kernels,
                        cmd,
                        &lw.ffn_gate,
                        &lw.ffn_up,
                        &norm_view,
                        &mlp_inter_view,
                        mlp_up_view.as_ref(),
                        d_u32,
                        ff_u32,
                        n_tok_u32,
                        xh,
                        None,
                        lora,
                        layer_lora,
                    )?;
                    if moe.packed_moe.is_some() {
                        kernels.moe_router_and_plan_packed(
                            cmd,
                            moe.gate_inp_weight.qtype,
                            &attn_out_view,
                            &moe.gate_inp_weight.view,
                            &moe.gate_inp_scale,
                            &moe.down_exps_scale,
                            plan_buf,
                            d_u32,
                            n_exp as u32,
                            top_k as u32,
                            n_tok_u32,
                            moe_ff as u32,
                            eps,
                        )?;
                    } else {
                        kernels.moe_router_and_plan(
                            cmd,
                            moe.gate_inp_weight.qtype,
                            &attn_out_view,
                            &moe.gate_inp_weight.view,
                            &moe.gate_inp_scale,
                            &moe.down_exps_scale,
                            plan_buf,
                            d_u32,
                            n_exp as u32,
                            top_k as u32,
                            n_tok_u32,
                            moe_ff as u32,
                            eps,
                        )?;
                    }
                    cmd.memory_barrier_buffers();
                    encode_linear(
                        kernels,
                        cmd,
                        &lw.ffn_down,
                        &mlp_inter_view,
                        &tmp_mlp_view,
                        d_u32,
                        ff_u32,
                        n_tok_u32,
                        xh,
                    )?;
                    if let (Some(l), Some(pair)) = (lora, layer_lora.and_then(|ll| ll.ffn_down.as_ref())) {
                        cmd.memory_barrier_buffers();
                        l.apply_inplace(&kernels.cache, cmd, pair, &mlp_inter_view, ff, &tmp_mlp_view, d, n_tok)?;
                    }
                }

                if ink2_moe {
                    let q = kernels.ink2()?;
                    let plan_view = plan_buf.full_view();
                    let inter_view = moe_inter_buf.full_view();
                    encode_ink2_gate_up(kernels, cmd, gu_qtype, w_g_or_gu, &x_moe_view, &plan_view, &inter_view, n_tok_u32, d_u32, moe_ff as u32, top_k as u32)?;
                    cmd.memory_barrier_buffers();
                    q.gmoe_down(
                        cmd,
                        moe.down_exps.qtype,
                        &moe.down_exps.view,
                        &inter_view,
                        &plan_view,
                        &moe_partial_buf.full_view(),
                        n_tok_u32,
                        d_u32,
                        moe_ff as u32,
                        top_k as u32,
                    )?;
                    cmd.memory_barrier_buffers();
                } else if let Some(pm) = &moe.packed_moe {
                    kernels.moe_gu_grouped_packed(
                        cmd,
                        &x_moe_view,
                        pm.as_view(),
                        plan_buf,
                        moe_inter_buf,
                        top_k as u32,
                        n_tok_u32,
                    )?;
                    cmd.memory_barrier_buffers();

                    let inter_view = moe_inter_buf.full_view();
                    kernels.moe_down_grouped_packed(
                        cmd,
                        &inter_view,
                        pm.as_view(),
                        plan_buf,
                        moe_partial_buf,
                        top_k as u32,
                        n_tok_u32,
                    )?;
                    cmd.memory_barrier_buffers();
                } else {
                    kernels.moe_gu_grouped(
                        cmd,
                        gu_qtype,
                        sep_gu,
                        &x_moe_view,
                        w_g_or_gu,
                        w_u_sep,
                        plan_buf,
                        moe_inter_buf,
                        d_u32,
                        moe_ff as u32,
                        top_k as u32,
                        n_tok_u32,
                    )?;
                    cmd.memory_barrier_buffers();

                    kernels.moe_down_grouped(
                        cmd,
                        moe.down_exps.qtype,
                        moe_inter_buf,
                        &moe.down_exps.view,
                        plan_buf,
                        moe_partial_buf,
                        d_u32,
                        moe_ff as u32,
                        top_k as u32,
                        n_tok_u32,
                    )?;
                    cmd.memory_barrier_buffers();
                }
            } else {
                let topk_e_buf = scratch.moe_topk_experts.as_ref().expect("moe_topk_experts");
                let topk_w_buf = scratch.moe_topk_weights.as_ref().expect("moe_topk_weights");
                let pplan_buf = scratch.moe_prefill_plan.as_ref().expect("moe_prefill_plan");

                // The router and the expert plan are a chain of short dispatches that the GPU
                // finishes no faster than about 0.3 ms a layer. They read nothing the dense MLP
                // writes, so they go into its barrier segments and run next to its GEMMs.
                // `early` counts the steps issued here: 3 for the router, 4 with the plan.
                let ink2 = ink2_moe.then(|| {
                    Ink2Prefill::new(moe, scratch, &attn_out_view, gu_qtype, d_u32, moe_ff as u32, n_exp as u32, top_k as u32, n_tok_u32, eps)
                });
                let early = std::cell::Cell::new(0u32);
                let hoist = ink2.as_ref().filter(|m| moe_hoist_on() && kernels.moe_route_in_steps(&m.route));
                let cmd_ref: &CommandBatch<'_> = cmd;
                let side_gate_up = |at: u32| -> Result<()> {
                    if let Some(m) = hoist.filter(|_| early.get() == at) {
                        kernels.moe_route_step(cmd_ref, &m.route, at)?;
                        early.set(at + 1);
                    }
                    Ok(())
                };
                encode_dense_mlp_gate_up(
                    kernels,
                    cmd,
                    &lw.ffn_gate,
                    &lw.ffn_up,
                    &norm_view,
                    &mlp_inter_view,
                    mlp_up_view.as_ref(),
                    d_u32,
                    ff_u32,
                    n_tok_u32,
                    xh,
                    Some(&side_gate_up),
                    lora,
                    layer_lora,
                )?;
                cmd.memory_barrier_buffers();
                let side_down = |at: u32| -> Result<()> {
                    let Some(m) = hoist else { return Ok(()) };
                    if at == 0 && early.get() == 2 {
                        kernels.moe_route_step(cmd_ref, &m.route, 2)?;
                        early.set(3);
                    } else if at == 1 && early.get() == 3 && m.encode_xmoe_plan(kernels, cmd_ref)? {
                        early.set(4);
                    }
                    Ok(())
                };
                encode_linear_side(
                    kernels,
                    cmd,
                    &lw.ffn_down,
                    &mlp_inter_view,
                    &tmp_mlp_view,
                    d_u32,
                    ff_u32,
                    n_tok_u32,
                    xh,
                    Some(&side_down),
                )?;
                if let (Some(l), Some(pair)) = (lora, layer_lora.and_then(|ll| ll.ffn_down.as_ref())) {
                    cmd.memory_barrier_buffers();
                    l.apply_inplace(&kernels.cache, cmd, pair, &mlp_inter_view, ff, &tmp_mlp_view, d, n_tok)?;
                }
                if let Some(m) = &ink2 {
                    cmd.memory_barrier_buffers();
                    ink2_sum = Some(m.encode(kernels, cmd, &x_moe_view, w_g_or_gu, early.get())?);
                } else if let Some(pm) = &moe.packed_moe {
                    kernels.moe_prefill_forward_packed(
                        cmd,
                        moe.gate_inp_weight.qtype,
                        &attn_out_view,
                        &x_moe_view,
                        &moe.gate_inp_weight.view,
                        &moe.gate_inp_scale,
                        &moe.down_exps_scale,
                        pm.as_view(),
                        topk_e_buf,
                        topk_w_buf,
                        pplan_buf,
                        moe_inter_buf,
                        moe_partial_buf,
                        n_tok_u32,
                        top_k as u32,
                        eps,
                    )?;
                } else {
                    kernels.moe_prefill_forward(
                        cmd,
                        moe.gate_inp_weight.qtype,
                        gu_qtype,
                        moe.down_exps.qtype,
                        sep_gu,
                        &attn_out_view,
                        &x_moe_view,
                        &moe.gate_inp_weight.view,
                        &moe.gate_inp_scale,
                        &moe.down_exps_scale,
                        w_g_or_gu,
                        w_u_sep,
                        &moe.down_exps.view,
                        topk_e_buf,
                        topk_w_buf,
                        pplan_buf,
                        moe_inter_buf,
                        moe_partial_buf,
                        d_u32,
                        moe_ff as u32,
                        n_exp as u32,
                        top_k as u32,
                        n_tok_u32,
                        eps,
                    )?;
                }
                cmd.memory_barrier_buffers();
            }

            let (next_attn_norm, next_norm_out) = if layer_idx + 1 < gcfg.n_layers {
                next_norm_ready = true;
                (
                    Some(&weights.layers[layer_idx + 1].attn_norm),
                    Some(&norm_view),
                )
            } else if let Some(final_view) = fuse_final_output_norm {
                fused_final_norm = true;
                (Some(&weights.output_norm), Some(final_view))
            } else {
                (None, None)
            };
            kernels.moe_sum_norm_combine_scale_fused(
                cmd,
                ink2_sum.unwrap_or(moe_partial_buf),
                &moe.post_ffw_norm_2,
                &tmp_mlp_view,
                pfn1,
                &lw.post_ffw_norm,
                &attn_out_view,
                &inp_view,
                next_attn_norm,
                next_norm_out,
                d_u32,
                if ink2_sum.is_some() { 1 } else { top_k as u32 },
                n_tok_u32,
                eps,
                lw.layer_output_scale,
            )?;
            cmd.memory_barrier_buffers();
            continue;
        }

        // 3. O-projection + post_attention_norm + residual (profiled or dense-layer path)
        if lw.attn_output.packed_q4.is_some()
            || lw.attn_output.on_q4q(n_tok_u32)
            || layer_lora.is_some_and(|ll| ll.attn_output.is_some())
        {
            encode_linear(
                kernels,
                cmd,
                &lw.attn_output,
                &attn_res_view,
                &tmp_o_view,
                d_u32,
                q_dim as u32,
                n_tok_u32,
                xh,
            )?;
            cmd.memory_barrier_buffers();
            if let (Some(l), Some(pair)) = (lora, layer_lora.and_then(|ll| ll.attn_output.as_ref())) {
                l.apply_inplace(&kernels.cache, cmd, pair, &attn_res_view, q_dim, &tmp_o_view, d, n_tok)?;
            }
            kernels.rmsnorm_add_res_scale(
                cmd,
                &tmp_o_view,
                &lw.post_attention_norm,
                &inp_view,
                &attn_out_view,
                d_u32,
                n_tok_u32,
                eps,
                1.0,
            )?;
        } else {
            kernels.attn_out_postnorm_res(
                cmd,
                lw.attn_output.qtype,
                &lw.attn_output.view,
                &attn_res_view,
                &tmp_o_view,
                &lw.post_attention_norm,
                &inp_view,
                &attn_out_view,
                d_u32,
                q_dim as u32,
                n_tok_u32,
                eps,
            )?;
        }
        cmd.memory_barrier_buffers();
        add_stage_bytes(
            stage_bytes,
            total_bytes,
            "O-proj",
            lw.attn_output.byte_size as u64,
            profiling,
        );
        if profiling {
            cmd.end_stage("O-proj")?;
        }

        // 4. Shared MLP
        kernels.rmsnorm_simple(
            cmd,
            &attn_out_view,
            Some(&lw.ffn_norm),
            &norm_view,
            d_u32,
            n_tok_u32,
            eps,
        )?;
        cmd.memory_barrier_buffers();

        encode_dense_mlp_gate_up(
            kernels,
            cmd,
            &lw.ffn_gate,
            &lw.ffn_up,
            &norm_view,
            &mlp_inter_view,
            mlp_up_view.as_ref(),
            d_u32,
            ff_u32,
            n_tok_u32,
            xh,
            None,
            lora,
            layer_lora,
        )?;
        cmd.memory_barrier_buffers();

        let shared_mlp_bytes = (lw.ffn_gate.byte_size + lw.ffn_up.byte_size + lw.ffn_down.byte_size) as u64;
        add_stage_bytes(stage_bytes, total_bytes, "Shared MLP", shared_mlp_bytes, profiling);

        if let Some(moe) = &lw.moe {
            let pfn1 = lw.post_ffw_norm_1.as_ref().expect("post_ffw_norm_1 checked");
            if lw.ffn_down.packed_q4.is_some()
                || q8_on_mmh(kernels, &lw.ffn_down, ff_u32, n_tok_u32, xh)
                || layer_lora.is_some_and(|ll| ll.ffn_down.is_some())
            {
                encode_linear(
                    kernels,
                    cmd,
                    &lw.ffn_down,
                    &mlp_inter_view,
                    &tmp_mlp_view,
                    d_u32,
                    ff_u32,
                    n_tok_u32,
                    xh,
                )?;
                cmd.memory_barrier_buffers();
                if let (Some(l), Some(pair)) = (lora, layer_lora.and_then(|ll| ll.ffn_down.as_ref())) {
                    l.apply_inplace(&kernels.cache, cmd, pair, &mlp_inter_view, ff, &tmp_mlp_view, d, n_tok)?;
                }
                kernels.rmsnorm_simple(
                    cmd,
                    &tmp_mlp_view,
                    Some(pfn1),
                    &h_mlp_view,
                    d_u32,
                    n_tok_u32,
                    eps,
                )?;
            } else {
                kernels.dense_mlp_down_norm(
                    cmd,
                    lw.ffn_down.qtype,
                    &lw.ffn_down.view,
                    &mlp_inter_view,
                    &tmp_mlp_view,
                    pfn1,
                    &h_mlp_view,
                    d_u32,
                    ff_u32,
                    n_tok_u32,
                    eps,
                )?;
            }
            if profiling {
                cmd.end_stage("Shared MLP")?;
            }

            let n_exp = gcfg.n_experts;
            let top_k = gcfg.n_experts_used;
            let moe_ff = gcfg.expert_feed_forward_length;

            let (gu_qtype, sep_gu, w_g_or_gu, w_u_sep) = match &moe.gate_up {
                MoeGateUpWeight::Fused(w) => (w.qtype, false, &w.view, None),
                MoeGateUpWeight::Split { gate, up } => {
                    (gate.qtype, true, &gate.view, Some(&up.view))
                }
            };

            let gu_total_bytes = match &moe.gate_up {
                MoeGateUpWeight::Fused(w) => w.byte_size,
                MoeGateUpWeight::Split { gate, up } => gate.byte_size + up.byte_size,
            };
            let est_active = (n_tok * top_k).min(n_exp);
            let gu_active_bytes = (gu_total_bytes / n_exp * est_active) as u64;
            let down_active_bytes = (moe.down_exps.byte_size / n_exp * est_active) as u64;

            let moe_inter_buf = scratch.moe_inter.as_ref().expect("moe_inter");
            let moe_partial_buf = scratch.moe_partial.as_ref().expect("moe_partial");

            let ink2_moe = moe_on_ink2(moe, gu_qtype, sep_gu)?;
            let ink2_tgs = Inkling2QuantKernels::gmoe_row_tgs(
                d_u32,
                moe_ff as u32,
                gu_qtype,
                moe.down_exps.qtype,
                top_k as u32,
                n_tok_u32,
            );
            let use_grouped_moe = ((moe.packed_moe.is_some() || ink2_moe) && n_tok <= MOE_PLAN_MAX_TOKENS)
                || n_tok <= MOE_MAX_VERIFY_TOKENS;
            if use_grouped_moe {
                let plan_buf = scratch.moe_plan.as_ref().expect("moe_plan");
                if ink2_moe {
                    kernels.moe_router_and_plan_slot_major(
                        cmd,
                        moe.gate_inp_weight.qtype,
                        &attn_out_view,
                        &moe.gate_inp_weight.view,
                        &moe.gate_inp_scale,
                        &moe.down_exps_scale,
                        plan_buf,
                        d_u32,
                        n_exp as u32,
                        top_k as u32,
                        n_tok_u32,
                        moe_ff as u32,
                        eps,
                        ink2_tgs.0,
                        ink2_tgs.1,
                    )?;
                } else if moe.packed_moe.is_some() {
                    kernels.moe_router_and_plan_packed(
                        cmd,
                        moe.gate_inp_weight.qtype,
                        &attn_out_view,
                        &moe.gate_inp_weight.view,
                        &moe.gate_inp_scale,
                        &moe.down_exps_scale,
                        plan_buf,
                        d_u32,
                        n_exp as u32,
                        top_k as u32,
                        n_tok_u32,
                        moe_ff as u32,
                        eps,
                    )?;
                } else {
                    kernels.moe_router_and_plan(
                        cmd,
                        moe.gate_inp_weight.qtype,
                        &attn_out_view,
                        &moe.gate_inp_weight.view,
                        &moe.gate_inp_scale,
                        &moe.down_exps_scale,
                        plan_buf,
                        d_u32,
                        n_exp as u32,
                        top_k as u32,
                        n_tok_u32,
                        moe_ff as u32,
                        eps,
                    )?;
                }
                kernels.rmsnorm_simple(
                    cmd,
                    &attn_out_view,
                    Some(&moe.pre_ffw_norm_2),
                    &x_moe_view,
                    d_u32,
                    n_tok_u32,
                    eps,
                )?;
                add_stage_bytes(
                    stage_bytes,
                    total_bytes,
                    "Router+Plan",
                    moe.gate_inp_weight.byte_size as u64,
                    profiling,
                );
                if profiling {
                    cmd.end_stage("Router+Plan")?;
                }

                if ink2_moe {
                    let q = kernels.ink2()?;
                    let plan_view = plan_buf.full_view();
                    let inter_view = moe_inter_buf.full_view();
                    cmd.memory_barrier_buffers();
                    encode_ink2_gate_up(kernels, cmd, gu_qtype, w_g_or_gu, &x_moe_view, &plan_view, &inter_view, n_tok_u32, d_u32, moe_ff as u32, top_k as u32)?;
                    cmd.memory_barrier_buffers();
                    add_stage_bytes(stage_bytes, total_bytes, "MoE GateUp", gu_active_bytes, profiling);
                    if profiling {
                        cmd.end_stage("MoE GateUp")?;
                    }
                    q.gmoe_down(
                        cmd,
                        moe.down_exps.qtype,
                        &moe.down_exps.view,
                        &inter_view,
                        &plan_view,
                        &moe_partial_buf.full_view(),
                        n_tok_u32,
                        d_u32,
                        moe_ff as u32,
                        top_k as u32,
                    )?;
                    cmd.memory_barrier_buffers();
                } else if let Some(pm) = &moe.packed_moe {
                    kernels.moe_gu_grouped_packed(
                        cmd,
                        &x_moe_view,
                        pm.as_view(),
                        plan_buf,
                        moe_inter_buf,
                        top_k as u32,
                        n_tok_u32,
                    )?;
                    add_stage_bytes(stage_bytes, total_bytes, "MoE GateUp", gu_active_bytes, profiling);
                    if profiling {
                        cmd.end_stage("MoE GateUp")?;
                    }

                    let inter_view = moe_inter_buf.full_view();
                    kernels.moe_down_grouped_packed(
                        cmd,
                        &inter_view,
                        pm.as_view(),
                        plan_buf,
                        moe_partial_buf,
                        top_k as u32,
                        n_tok_u32,
                    )?;
                } else {
                    kernels.moe_gu_grouped(
                        cmd,
                        gu_qtype,
                        sep_gu,
                        &x_moe_view,
                        w_g_or_gu,
                        w_u_sep,
                        plan_buf,
                        moe_inter_buf,
                        d_u32,
                        moe_ff as u32,
                        top_k as u32,
                        n_tok_u32,
                    )?;
                    add_stage_bytes(stage_bytes, total_bytes, "MoE GateUp", gu_active_bytes, profiling);
                    if profiling {
                        cmd.end_stage("MoE GateUp")?;
                    }

                    kernels.moe_down_grouped(
                        cmd,
                        moe.down_exps.qtype,
                        moe_inter_buf,
                        &moe.down_exps.view,
                        plan_buf,
                        moe_partial_buf,
                        d_u32,
                        moe_ff as u32,
                        top_k as u32,
                        n_tok_u32,
                    )?;
                }
                kernels.moe_sum_norm_combine_scale(
                    cmd,
                    moe_partial_buf,
                    &moe.post_ffw_norm_2,
                    &h_mlp_view,
                    &lw.post_ffw_norm,
                    &attn_out_view,
                    &inp_view,
                    d_u32,
                    top_k as u32,
                    n_tok_u32,
                    eps,
                    lw.layer_output_scale,
                )?;
                add_stage_bytes(stage_bytes, total_bytes, "MoE Down", down_active_bytes, profiling);
                if profiling {
                    cmd.end_stage("MoE Down")?;
                }
            } else {
                let topk_e_buf = scratch.moe_topk_experts.as_ref().expect("moe_topk_experts");
                let topk_w_buf = scratch.moe_topk_weights.as_ref().expect("moe_topk_weights");
                let pplan_buf = scratch.moe_prefill_plan.as_ref().expect("moe_prefill_plan");

                kernels.rmsnorm_simple(
                    cmd,
                    &attn_out_view,
                    Some(&moe.pre_ffw_norm_2),
                    &x_moe_view,
                    d_u32,
                    n_tok_u32,
                    eps,
                )?;
                let mut ink2_sum: Option<&MetalBuffer> = None;
                if ink2_moe {
                    cmd.memory_barrier_buffers();
                    let m = Ink2Prefill::new(moe, scratch, &attn_out_view, gu_qtype, d_u32, moe_ff as u32, n_exp as u32, top_k as u32, n_tok_u32, eps);
                    ink2_sum = Some(m.encode(kernels, cmd, &x_moe_view, w_g_or_gu, 0)?);
                } else if let Some(pm) = &moe.packed_moe {
                    kernels.moe_prefill_forward_packed(
                        cmd,
                        moe.gate_inp_weight.qtype,
                        &attn_out_view,
                        &x_moe_view,
                        &moe.gate_inp_weight.view,
                        &moe.gate_inp_scale,
                        &moe.down_exps_scale,
                        pm.as_view(),
                        topk_e_buf,
                        topk_w_buf,
                        pplan_buf,
                        moe_inter_buf,
                        moe_partial_buf,
                        n_tok_u32,
                        top_k as u32,
                        eps,
                    )?;
                } else {
                    kernels.moe_prefill_forward(
                        cmd,
                        moe.gate_inp_weight.qtype,
                        gu_qtype,
                        moe.down_exps.qtype,
                        sep_gu,
                        &attn_out_view,
                        &x_moe_view,
                        &moe.gate_inp_weight.view,
                        &moe.gate_inp_scale,
                        &moe.down_exps_scale,
                        w_g_or_gu,
                        w_u_sep,
                        &moe.down_exps.view,
                        topk_e_buf,
                        topk_w_buf,
                        pplan_buf,
                        moe_inter_buf,
                        moe_partial_buf,
                        d_u32,
                        moe_ff as u32,
                        n_exp as u32,
                        top_k as u32,
                        n_tok_u32,
                        eps,
                    )?;
                }
                add_stage_bytes(
                    stage_bytes,
                    total_bytes,
                    "MoE GateUp",
                    moe.gate_inp_weight.byte_size as u64 + gu_active_bytes,
                    profiling,
                );
                if profiling {
                    cmd.end_stage("MoE GateUp")?;
                }

                kernels.moe_sum_norm_combine_scale(
                    cmd,
                    ink2_sum.unwrap_or(moe_partial_buf),
                    &moe.post_ffw_norm_2,
                    &h_mlp_view,
                    &lw.post_ffw_norm,
                    &attn_out_view,
                    &inp_view,
                    d_u32,
                    if ink2_sum.is_some() { 1 } else { top_k as u32 },
                    n_tok_u32,
                    eps,
                    lw.layer_output_scale,
                )?;
                add_stage_bytes(stage_bytes, total_bytes, "MoE Down", down_active_bytes, profiling);
                if profiling {
                    cmd.end_stage("MoE Down")?;
                }
            }
        } else {
            encode_linear(
                kernels,
                cmd,
                &lw.ffn_down,
                &mlp_inter_view,
                &tmp_mlp_view,
                d_u32,
                ff_u32,
                n_tok_u32,
                xh,
            )?;
            cmd.memory_barrier_buffers();
            if let (Some(l), Some(pair)) = (lora, layer_lora.and_then(|ll| ll.ffn_down.as_ref())) {
                l.apply_inplace(&kernels.cache, cmd, pair, &mlp_inter_view, ff, &tmp_mlp_view, d, n_tok)?;
            }
            kernels.rmsnorm_add_res_scale(
                cmd,
                &tmp_mlp_view,
                &lw.post_ffw_norm,
                &attn_out_view,
                &inp_view,
                d_u32,
                n_tok_u32,
                eps,
                lw.layer_output_scale,
            )?;
            cmd.memory_barrier_buffers();
            if profiling {
                cmd.end_stage("Shared MLP")?;
            }
        }
    }
    Ok(fused_final_norm)
}

/// True when a layer's expert tensors have a type the Gemma MoE kernels cannot decode (IQ2_S,
/// IQ3_S, IQ4_NL and the like). Those experts run on the Inkling 2 quant kernels, which read the
/// same fused gate/up layout from raw GGUF rows.
/// Grouped expert gate/up of a window of up to 16 tokens for experts off the Gemma MoE kernels.
/// The Qwen4 quant kernels decode the IQ2 and IQ3 grids faster than the Inkling 2 ones and give
/// the same bits. On Gemma 4 26B-A4B (M4 Pro) one-token decode went from 59.3 to 59.7 tok/s.
#[allow(clippy::too_many_arguments)]
fn encode_ink2_gate_up(
    kernels: &LoopyKernels,
    cmd: &CommandBatch<'_>,
    gu_qtype: QuantType,
    w_gu: &BufferView,
    x_moe: &BufferView,
    plan: &BufferView,
    inter: &BufferView,
    n_tok: u32,
    d: u32,
    moe_ff: u32,
    top_k: u32,
) -> Result<()> {
    if Qwen4QuantKernels::supports(gu_qtype) {
        let ks = Inkling2QuantKernels::gmoe_gu_ks(d, moe_ff, gu_qtype, top_k);
        kernels.q4q().gmoe_gate_up(cmd, gu_qtype, w_gu, x_moe, plan, inter, n_tok, d, moe_ff, top_k, ks)?;
    } else {
        kernels.ink2()?.gmoe_gate_up(cmd, gu_qtype, w_gu, x_moe, plan, inter, n_tok, d, moe_ff, top_k)?;
    }
    Ok(())
}

fn moe_on_ink2(moe: &MoeLayerWeights, gu_qtype: QuantType, sep_gu: bool) -> Result<bool> {
    let gemma = gemma_moe_type;
    let dn_qtype = moe.down_exps.qtype;
    if moe.packed_moe.is_some() || (gemma(gu_qtype) && gemma(dn_qtype)) {
        return Ok(false);
    }
    if sep_gu || !Inkling2QuantKernels::moe_supports(gu_qtype) || !Inkling2QuantKernels::moe_supports(dn_qtype) {
        return Err(EngineError::Unsupported(format!(
            "MoE expert weight types {gu_qtype:?} (gate/up, split: {sep_gu}) and {dn_qtype:?} (down)"
        )));
    }
    Ok(true)
}

/// Largest token count of one expert that still runs on the GEMV kernel in a prefill window.
/// Experts with more tokens run on the 32-token GEMM tiles.
fn ink2_moe_gv_max() -> u32 {
    static GV: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *GV.get_or_init(|| {
        std::env::var("LOOPY_GEMMA4_MOE_GV").ok().and_then(|v| v.parse().ok()).unwrap_or(8)
    })
}

/// Whether a prefill window runs its experts on the half-staged tiles of the Qwen4 quant kernels
/// (`LOOPY_GEMMA4_XMOE=0` keeps the Inkling 2 tiles).
fn xmoe_on(gu_qtype: QuantType, dn_qtype: QuantType, d: u32, moe_ff: u32) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("LOOPY_GEMMA4_XMOE").is_ok_and(|v| v.trim() == "0"))
        && Qwen4QuantKernels::xmoe_type_ok(gu_qtype, d)
        && Qwen4QuantKernels::xmoe_type_ok(dn_qtype, moe_ff)
}

/// Largest pair count of one expert that stays on the GEMV kernel next to the half-staged tiles.
fn xmoe_gv_max() -> u32 {
    static GV: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *GV.get_or_init(|| std::env::var("LOOPY_GEMMA4_XMOE_GV").ok().and_then(|v| v.parse().ok()).unwrap_or(4))
}

/// Whether a decode step or a verify window issues its router, plan and expert gate/up one
/// barrier segment early, next to the dense MLP kernels. `LOOPY_GEMMA4_MOE_LEAD=0` keeps them
/// behind the dense MLP.
fn moe_lead_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LOOPY_GEMMA4_MOE_LEAD").map_or(true, |v| v.trim() != "0"))
}

/// Whether a long prefill window issues its router and expert plan next to the dense MLP
/// (`LOOPY_GEMMA4_MOE_HOIST=0` keeps them after it).
fn moe_hoist_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("LOOPY_GEMMA4_MOE_HOIST").is_ok_and(|v| v.trim() == "0"))
}

/// Expert pass of a prefill window on the Inkling 2 kernels. The Gemma router picks the experts
/// and their weights, the Inkling kernels run gate/up and down grouped by expert, and their
/// combine writes each token's weighted expert sum at `[n_tok][d]` into the returned buffer. The
/// Gemma layer epilogue reads that as the partial of a single expert.
struct Ink2Prefill<'a> {
    moe: &'a MoeLayerWeights,
    scratch: &'a ScratchBuffers,
    route: MoeRoute<'a>,
    gu_qtype: QuantType,
    topk_e: &'a Arc<MetalBuffer>,
    topk_w: &'a Arc<MetalBuffer>,
    inter: &'a Arc<MetalBuffer>,
    partial: &'a Arc<MetalBuffer>,
}

impl<'a> Ink2Prefill<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        moe: &'a MoeLayerWeights,
        scratch: &'a ScratchBuffers,
        attn_out: &'a BufferView,
        gu_qtype: QuantType,
        d: u32,
        moe_ff: u32,
        n_exp: u32,
        top_k: u32,
        n_tok: u32,
        eps: f32,
    ) -> Self {
        let topk_e = scratch.moe_topk_experts.as_ref().expect("moe_topk_experts");
        let topk_w = scratch.moe_topk_weights.as_ref().expect("moe_topk_weights");
        let inter = scratch.moe_inter.as_ref().expect("moe_inter");
        let partial = scratch.moe_partial.as_ref().expect("moe_partial");
        let route = MoeRoute {
            router_qtype: moe.gate_inp_weight.qtype,
            attn_out,
            gate_inp_weight: &moe.gate_inp_weight.view,
            gate_inp_scale: &moe.gate_inp_scale,
            down_exps_scale: &moe.down_exps_scale,
            topk_experts: topk_e,
            topk_weights: topk_w,
            inter_bucket: inter,
            moe_partial: partial,
            hidden_size: d,
            moe_ff,
            n_experts: n_exp,
            top_k,
            n_tok,
            eps,
        };
        Self { moe, scratch, route, gu_qtype, topk_e, topk_w, inter, partial }
    }

    /// The scratch of the half-staged expert tiles when this window runs on them.
    fn xmoe(&self) -> Option<&'a XmoeScratch> {
        let r = &self.route;
        self.scratch.xmoe.as_ref().filter(|_| xmoe_on(self.gu_qtype, self.moe.down_exps.qtype, r.hidden_size, r.moe_ff))
    }

    /// Plans the half-staged expert pass from the router's picks. Returns false, with nothing
    /// issued, when the window does not run on the half-staged tiles.
    fn encode_xmoe_plan(&self, kernels: &LoopyKernels, cmd: &CommandBatch<'_>) -> Result<bool> {
        let Some(xs) = self.xmoe() else { return Ok(false) };
        let r = &self.route;
        let pf = self.scratch.ink2_pf.as_ref().expect("ink2_pf");
        let (gv_gu_y, gv_dn_y) =
            Inkling2QuantKernels::moe_prefill_gv_tgs(r.hidden_size, r.moe_ff, self.gu_qtype, self.moe.down_exps.qtype, r.top_k);
        kernels.q4q().xmoe_plan(
            cmd,
            &self.topk_e.full_view(),
            &pf.plan.full_view(),
            &pf.pair_tok.full_view(),
            &pf.pair_kslot.full_view(),
            &xs.plan.full_view(),
            xs.dims,
            r.n_tok,
            r.n_experts,
            r.top_k,
            xmoe_gv_max(),
            r.hidden_size,
            r.moe_ff,
            gv_gu_y,
            gv_dn_y,
        )?;
        Ok(true)
    }

    /// Issues the expert pass. `early` says how much the caller already issued, with a barrier
    /// after it: 0 nothing, 3 the router, 4 the router and `encode_xmoe_plan`.
    fn encode(
        &self,
        kernels: &LoopyKernels,
        cmd: &CommandBatch<'_>,
        x_moe: &BufferView,
        w_gu: &BufferView,
        early: u32,
    ) -> Result<&'a MetalBuffer> {
        let (moe, scratch, gu_qtype) = (self.moe, self.scratch, self.gu_qtype);
        let r = &self.route;
        let (topk_e, topk_w, inter, partial) = (self.topk_e, self.topk_w, self.inter, self.partial);
        let (d, moe_ff, n_exp, top_k, n_tok) = (r.hidden_size, r.moe_ff, r.n_experts, r.top_k, r.n_tok);
        let pf = scratch.ink2_pf.as_ref().expect("ink2_pf");
        let dn_qtype = moe.down_exps.qtype;
        match early {
            0 => {
                kernels.moe_prefill_route(
                    cmd,
                    r.router_qtype,
                    r.attn_out,
                    r.gate_inp_weight,
                    r.gate_inp_scale,
                    r.down_exps_scale,
                    topk_e,
                    topk_w,
                    inter,
                    partial,
                    d,
                    moe_ff,
                    n_exp,
                    top_k,
                    n_tok,
                    r.eps,
                )?;
                cmd.memory_barrier_buffers();
            }
            // A router the caller left partway finishes here.
            1 | 2 => {
                for step in early..3 {
                    kernels.moe_route_step(cmd, r, step)?;
                    cmd.memory_barrier_buffers();
                }
            }
            _ => {}
        }
        let q = kernels.ink2()?;
        let (plan, pair_tok, pair_kslot, tiles) =
            (pf.plan.full_view(), pf.pair_tok.full_view(), pf.pair_kslot.full_view(), pf.mm_tiles.full_view());
        if let Some(xs) = self.xmoe() {
            // Half-staged tiles for experts with more than a few pairs, the Inkling 2 GEMV kernels
            // for the rest. Both write the unweighted down output of a pair, and the combine sums
            // them per token.
            let xq = kernels.q4q();
            let (xp, xg, ih) = (xs.plan.full_view(), xs.xg.full_view(), xs.ih.full_view());
            let (inter_v, partial_v) = (inter.full_view(), partial.full_view());
            if early < 4 {
                self.encode_xmoe_plan(kernels, cmd)?;
                cmd.memory_barrier_buffers();
            }
            xq.xmoe_gather(cmd, x_moe, &xp, &xg, xs.dims, d, d, top_k)?;
            q.moe_prefill_gv_gate_up(cmd, gu_qtype, w_gu, x_moe, &plan, &pair_tok, &pair_kslot, &inter_v, n_tok, d, moe_ff, top_k, d)?;
            cmd.memory_barrier_buffers();
            xq.xmoe_gate_up(cmd, gu_qtype, w_gu, &xg, &xp, &ih, xs.dims, d, moe_ff, top_k)?;
            cmd.memory_barrier_buffers();
            xq.xmoe_down(cmd, dn_qtype, &moe.down_exps.view, &ih, &xp, &partial_v, xs.dims, d, moe_ff, top_k)?;
            q.moe_prefill_gv_down(cmd, dn_qtype, &moe.down_exps.view, &inter_v, &plan, &pair_tok, &pair_kslot, &partial_v, n_tok, d, moe_ff, top_k)?;
            cmd.memory_barrier_buffers();
            xq.xmoe_combine(cmd, &partial_v, &topk_w.full_view(), &pf.out.full_view(), n_tok, d, top_k, d)?;
            cmd.memory_barrier_buffers();
            return Ok(&pf.out);
        }
        q.moe_plan_prefill(
            cmd,
            &topk_e.full_view(),
            &plan,
            &pair_tok,
            &pair_kslot,
            &tiles,
            n_tok,
            n_exp,
            top_k,
            moe_ff,
            d,
            gu_qtype,
            dn_qtype,
            ink2_moe_gv_max(),
            pf.max_tiles,
        )?;
        cmd.memory_barrier_buffers();
        let none = Ink2ScaleView::none();
        q.moe_prefill(
            cmd,
            gu_qtype,
            false,
            w_gu,
            &none,
            0,
            0,
            dn_qtype,
            false,
            &moe.down_exps.view,
            &none,
            0,
            0,
            x_moe,
            &plan,
            &pair_tok,
            &pair_kslot,
            &tiles,
            &inter.full_view(),
            &partial.full_view(),
            &topk_w.full_view(),
            &pf.out.full_view(),
            n_tok,
            d,
            moe_ff,
            top_k,
            d,
            d,
            0.0,
            0.0,
        )?;
        cmd.memory_barrier_buffers();
        Ok(&pf.out)
    }
}

fn q4q_mat(w: &QuantWeight, out: &BufferView, rows: u32, cols: u32) -> Q4Mat {
    Q4Mat {
        w: w.view.clone(),
        ty: w.qtype,
        rows,
        cols,
        out: out.clone(),
        out_stride: rows,
        ilv: w.ilv,
    }
}

/// Whether an `n_tok`-token window of matrices of these types and `cols` columns runs on the
/// half-staged GEMM with its f16 copy of the activations in `h`.
fn mmh_window_ok(q: &Qwen4QuantKernels, mut types: impl Iterator<Item = QuantType>, cols: u32, n_tok: u32, h: &BufferView) -> bool {
    q.half_prefill
        && n_tok >= Q4Q_MMH_MIN_TOK
        && cols.is_multiple_of(8)
        && types.all(|ty| Qwen4QuantKernels::mmh_supports(ty) && Qwen4QuantKernels::mmh_cols_ok(ty, cols, Q4Q_MMH_TILE.1))
        && Qwen4QuantKernels::mmh_halves(cols, n_tok) * 2 <= h.len
}

/// Whether a long window of the Q8_0 matrix `w` (the dense MLP down projection of Gemma 4
/// 26B-A4B) runs on the half-staged GEMM. Shorter windows and single tokens stay on the Gemma
/// kernels: the GEMV and MMA kernels of the Qwen4 suite do not decode Q8_0.
/// `LOOPY_GEMMA4_Q8_MMH=0` keeps long windows there too.
fn q8_on_mmh(kernels: &LoopyKernels, w: &QuantWeight, cols: u32, n_tok: u32, xh: Option<&BufferView>) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    w.qtype == QuantType::Q8_0
        && w.packed_q4.is_none()
        && *ON.get_or_init(|| std::env::var("LOOPY_GEMMA4_Q8_MMH").map_or(true, |v| v.trim() != "0"))
        && xh.is_some_and(|h| mmh_window_ok(kernels.q4q(), std::iter::once(w.qtype), cols, n_tok, h))
}

/// `out[t] = W @ x[t]` for every matrix on the Qwen4 quant kernels. All matrices read the same
/// `x` rows of `cols` floats. One and two tokens use the GEMV. Longer windows use the
/// register-filled MMA kernel, which decodes the weights once per 8 or 64 tokens: a verify window
/// of up to 8 tokens costs about 1.4x one token there, against 1.8x (4 tokens) to 3.4x (8) on the
/// GEMV. Windows of `Q4Q_MMH_MIN_TOK` tokens or more (prefill chunks) use the half-staged GEMM
/// when `xh`, the scratch for the f16 copy of `x`, is given: weights and inputs rounded to f16,
/// sums in f32. The kernels round differently, so a token's bits depend on the window it ran in.
fn encode_q4q_linear(
    kernels: &LoopyKernels,
    cmd: &CommandBatch<'_>,
    mats: &[Q4Mat],
    x: &BufferView,
    cols: u32,
    n_tok: u32,
    xh: Option<&BufferView>,
) -> Result<()> {
    encode_q4q_linear_side(kernels, cmd, mats, x, cols, n_tok, xh, None)
}

/// Dispatches a caller adds next to a half-staged linear. The linear calls `side(0)` in the
/// barrier segment of its f16 copy and `side(1)` in the segment of its GEMM, so the second may
/// read what the first wrote. A linear on any other kernel calls neither.
type Side<'s> = &'s dyn Fn(u32) -> Result<()>;

#[allow(clippy::too_many_arguments)]
fn encode_q4q_linear_side(
    kernels: &LoopyKernels,
    cmd: &CommandBatch<'_>,
    mats: &[Q4Mat],
    x: &BufferView,
    cols: u32,
    n_tok: u32,
    xh: Option<&BufferView>,
    side: Option<Side<'_>>,
) -> Result<()> {
    let q = kernels.q4q();
    // Long windows run on the half-staged GEMM: one f16 copy of the activations feeds every
    // matrix. Another linear may still read the copy, so barriers go on both sides of the write.
    let xh = xh.filter(|h| mmh_window_ok(q, mats.iter().map(|m| m.ty), cols, n_tok, h));
    if let Some(h) = xh {
        cmd.memory_barrier_buffers();
        q.to_half(cmd, x, h, cols, n_tok)?;
        if let Some(side) = side {
            side(0)?;
        }
        cmd.memory_barrier_buffers();
    }
    // One dispatch takes up to 4 matrices of at most 2 types.
    let mut start = 0;
    while start < mats.len() {
        let mut end = start;
        let mut types: [Option<QuantType>; 2] = [None, None];
        while end < mats.len() && end - start < 4 {
            let ty = mats[end].ty;
            if types[0].is_none() || types[0] == Some(ty) {
                types[0] = Some(ty);
            } else if types[1].is_none() || types[1] == Some(ty) {
                types[1] = Some(ty);
            } else {
                break;
            }
            end += 1;
        }
        let group = &mats[start..end];
        if let Some(h) = xh {
            // The chunk sums go at the end of the scratch, past the f16 copy.
            let m = &group[0];
            let part_bytes = Qwen4QuantKernels::mmh_split_bytes(m.rows, n_tok, Q4Q_MMH_SPLIT);
            let part_off = h.len.saturating_sub(part_bytes) & !15;
            let split = q.half_split
                && group.len() == 1
                && m.rows <= Q4Q_MMH_SPLIT_MAX_ROWS
                && Qwen4QuantKernels::mmh_can_split(m, Q4Q_MMH_SPLIT)
                && part_bytes <= h.len
                && Qwen4QuantKernels::mmh_halves(cols, n_tok) * 2 <= part_off;
            let parts = split.then(|| h.slice(part_off, part_bytes));
            // The wide tile steps over 128 columns.
            let wide = n_tok > 64 && group.iter().all(|m| Qwen4QuantKernels::mmh_cols_ok(m.ty, m.cols, Q4Q_MMH_TILE_WIDE.1));
            let (rg, ks, tt) = if wide { Q4Q_MMH_TILE_WIDE } else { Q4Q_MMH_TILE };
            q.mmh_multi(cmd, group, h, cols, n_tok, rg, ks, tt, parts.as_ref().map(|p| (p, Q4Q_MMH_SPLIT)))?;
        } else if n_tok == 1 {
            q.gemv_wide(cmd, group, x, cols, Q4Q_GEMV_ROWS_PER_HALF)?;
        } else if n_tok <= Q4Q_GEMV_MAX_TOK {
            q.gemv_multi(cmd, group, x, cols, n_tok, &Q4Epilogue::None)?;
        } else {
            let (nr, rt) = q4q_mma_tile(n_tok);
            q.mma_multi_tiled(cmd, group, x, cols, n_tok, nr, rt, Q4Q_MMA_NSG, false)?;
        }
        start = end;
    }
    if let (Some(_), Some(side)) = (xh, side) {
        side(1)?;
    }
    Ok(())
}

/// (8-row tiles per simdgroup, 8-token tiles) of the MMA kernel for a window, measured on an
/// M4 Pro at the Gemma 4 31B shapes. A tile pays for all of its token slots, so a window takes
/// the narrowest tile that covers it in few steps: one pass over the weights costs about 140 ms
/// per 8-token tile, 230 ms per 16-token tile and 830 ms per 64-token tile.
fn q4q_mma_tile(n_tok: u32) -> (u32, u32) {
    if n_tok <= 8 {
        (4, 1)
    } else if n_tok <= 48 {
        (4, 2)
    } else {
        (2, 8)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn encode_linear(
    kernels: &LoopyKernels,
    cmd: &CommandBatch<'_>,
    w: &QuantWeight,
    x: &BufferView,
    y: &BufferView,
    n_rows: u32,
    n_cols: u32,
    n_tok: u32,
    xh: Option<&BufferView>,
) -> Result<()> {
    encode_linear_side(kernels, cmd, w, x, y, n_rows, n_cols, n_tok, xh, None)
}

/// `encode_linear` with the caller's `Side` dispatches.
#[allow(clippy::too_many_arguments)]
fn encode_linear_side(
    kernels: &LoopyKernels,
    cmd: &CommandBatch<'_>,
    w: &QuantWeight,
    x: &BufferView,
    y: &BufferView,
    n_rows: u32,
    n_cols: u32,
    n_tok: u32,
    xh: Option<&BufferView>,
    side: Option<Side<'_>>,
) -> Result<()> {
    if w.on_q4q(n_tok) || q8_on_mmh(kernels, w, n_cols, n_tok, xh) {
        return encode_q4q_linear_side(kernels, cmd, &[q4q_mat(w, y, n_rows, n_cols)], x, n_cols, n_tok, xh, side);
    }
    if let Some(p4) = &w.packed_q4 {
        kernels.linear_packed_q4_0(cmd, p4.as_view(), x, y, n_tok)?;
    } else {
        kernels.linear_forward(cmd, w.qtype, &w.view, x, y, n_rows, n_cols, n_tok)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn encode_dense_mlp_gate_up(
    kernels: &LoopyKernels,
    cmd: &CommandBatch<'_>,
    gate: &QuantWeight,
    up: &QuantWeight,
    x_norm: &BufferView,
    inter_out: &BufferView,
    up_tmp: Option<&BufferView>,
    d_u32: u32,
    ff_u32: u32,
    n_tok_u32: u32,
    xh: Option<&BufferView>,
    side: Option<Side<'_>>,
    lora: Option<&MetalGemmaLora>,
    layer_lora: Option<&GemmaLayerLora>,
) -> Result<bool> {
    let lora_gate = layer_lora.and_then(|ll| ll.ffn_gate.as_ref());
    let lora_up = layer_lora.and_then(|ll| ll.ffn_up.as_ref());
    if lora_gate.is_some() || lora_up.is_some() {
        let l = lora.ok_or_else(|| {
            EngineError::InvalidConfig("MLP LoRA requested without MetalGemmaLora".into())
        })?;
        let up_buf = l.up_tmp.as_ref().ok_or_else(|| {
            EngineError::InvalidConfig("MLP LoRA requires up_tmp scratch buffer".into())
        })?;
        let n_tok = n_tok_u32 as usize;
        let d = d_u32 as usize;
        let ff = ff_u32 as usize;
        let up_view = up_buf.view(0, n_tok * ff * 4);
        encode_linear(kernels, cmd, gate, x_norm, inter_out, ff_u32, d_u32, n_tok_u32, xh)?;
        cmd.memory_barrier_buffers();
        if let Some(p) = lora_gate {
            l.apply_inplace(&kernels.cache, cmd, p, x_norm, d, inter_out, ff, n_tok)?;
        }
        encode_linear(kernels, cmd, up, x_norm, &up_view, ff_u32, d_u32, n_tok_u32, xh)?;
        cmd.memory_barrier_buffers();
        if let Some(p) = lora_up {
            l.apply_inplace(&kernels.cache, cmd, p, x_norm, d, &up_view, ff, n_tok)?;
        }
        kernels.q4q().gelu_mul(cmd, inter_out, &up_view, inter_out, n_tok_u32 * ff_u32)?;
        return Ok(true);
    }
    if gate.on_q4q(n_tok_u32) || up.on_q4q(n_tok_u32) {
        let up_tmp = up_tmp.ok_or_else(|| {
            EngineError::InvalidConfig("dense MLP on the Qwen4 quant kernels needs the mlp_up scratch".into())
        })?;
        let mats = [
            q4q_mat(gate, inter_out, ff_u32, d_u32),
            q4q_mat(up, up_tmp, ff_u32, d_u32),
        ];
        encode_q4q_linear_side(kernels, cmd, &mats, x_norm, d_u32, n_tok_u32, xh, side)?;
        cmd.memory_barrier_buffers();
        kernels.q4q().gelu_mul(cmd, inter_out, up_tmp, inter_out, n_tok_u32 * ff_u32)?;
        return Ok(true);
    }
    if let (Some(pg), Some(pu)) = (&gate.packed_q4, &up.packed_q4) {
        kernels.dense_mlp_gate_up_packed_q4_0(
            cmd,
            x_norm,
            pg.as_view(),
            pu.as_view(),
            inter_out,
            n_tok_u32,
        )?;
    } else {
        kernels.dense_mlp_gate_up_from_norm(
            cmd,
            gate.qtype,
            x_norm,
            &gate.view,
            &up.view,
            inter_out,
            d_u32,
            ff_u32,
            n_tok_u32,
        )?;
    }
    Ok(false)
}

pub(crate) fn estimate_model_step_bytes(
    weights: &ModelWeights,
    n_tok: usize,
    start_pos: usize,
    include_lm_head: bool,
) -> u64 {
    let gcfg = weights.config();
    let d = gcfg.hidden_size;
    let emb_rb = weights.token_embd.qtype.row_bytes(d) as u64;
    let mut total = (n_tok as u64) * emb_rb;
    let max_k_pos = start_pos + n_tok.saturating_sub(1);

    for (i, lw) in weights.layers.iter().enumerate() {
        let lcfg = &gcfg.layers[i];
        total += lw.attn_q.byte_size as u64;
        if let Some(wk) = &lw.attn_k {
            total += wk.byte_size as u64;
        }
        if let Some(wv) = &lw.attn_v {
            total += wv.byte_size as u64;
        }
        let k_len = if lcfg.is_swa && gcfg.sliding_window > 0 {
            (max_k_pos + 1).min(gcfg.sliding_window)
        } else {
            max_k_pos + 1
        };
        total += (k_len * lcfg.n_kv_heads * lcfg.head_dim * 4) as u64;
        total += lw.attn_output.byte_size as u64;
        total += (lw.ffn_gate.byte_size + lw.ffn_up.byte_size + lw.ffn_down.byte_size) as u64;
        if let Some(moe) = &lw.moe {
            total += moe.gate_inp_weight.byte_size as u64;
            let n_exp = gcfg.n_experts.max(1);
            let est_active = (n_tok * gcfg.n_experts_used).min(n_exp);
            let gu_bytes = match &moe.gate_up {
                MoeGateUpWeight::Fused(w) => w.byte_size,
                MoeGateUpWeight::Split { gate, up } => gate.byte_size + up.byte_size,
            };
            total += (gu_bytes / n_exp * est_active) as u64;
            total += (moe.down_exps.byte_size / n_exp * est_active) as u64;
        }
    }
    if include_lm_head {
        total += weights.lm_head().byte_size as u64;
    }
    total
}

#[inline]
pub(crate) fn add_stage_bytes(
    stage_bytes: &mut BTreeMap<String, u64>,
    total_bytes: &mut u64,
    stage: &str,
    bytes: u64,
    track_stages: bool,
) {
    *total_bytes = total_bytes.saturating_add(bytes);
    if track_stages {
        *stage_bytes.entry(stage.to_string()).or_insert(0) += bytes;
    }
}

#[inline]
pub(crate) fn attn_decode_gqa4_512_fn(
    is_swa: bool,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> Option<&'static str> {
    let gqa_ratio = n_heads / n_kv_heads.max(1);
    let use_gqa2 = gqa_ratio == 2
        && (32..=256).contains(&head_dim)
        && head_dim.is_multiple_of(32);
    if !use_gqa2
        && !is_swa
        && head_dim > 256
        && head_dim <= 512
        && head_dim.is_multiple_of(32)
        && gqa_ratio.is_multiple_of(4)
        && n_heads.is_multiple_of(4)
    {
        Some("attn_decode_split_gqa4_512")
    } else {
        None
    }
}

#[inline]
pub(crate) fn attn_decode_kernel_info(
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> (&'static str, usize) {
    let gqa_ratio = n_heads / n_kv_heads.max(1);
    let aligned_hd = (32..=512).contains(&head_dim) && head_dim.is_multiple_of(32);
    if gqa_ratio == 2 && head_dim <= 256 && aligned_hd {
        ("attn_decode_split_gqa2", n_kv_heads)
    } else if gqa_ratio >= 2 && gqa_ratio.is_multiple_of(2) && aligned_hd {
        ("attn_decode_split_gqa2_512", n_heads / 2)
    } else if aligned_hd {
        ("attn_decode_split_1q", n_heads)
    } else {
        ("attn_decode_split", n_kv_heads)
    }
}

#[inline]
pub(crate) fn choose_attn_splits(
    grid_heads: usize,
    n_tok: usize,
    k_len: usize,
    max_splits: usize,
) -> usize {
    if k_len <= 64 {
        return 1;
    }
    let base_groups = (grid_heads * n_tok).max(1);
    let target_tg = if k_len >= 512 { 64usize } else { 32usize };
    let wanted = target_tg.div_ceil(base_groups);
    let max_by_k = (k_len / 64).max(1);
    wanted.min(max_by_k).min(max_splits).max(1)
}

pub(crate) fn warm_model_pipelines(
    cache: &PipelineCache,
    weights: &ModelWeights,
    fp16_acc: bool,
) -> Result<()> {
    use std::collections::HashSet;
    let gcfg = weights.config();

    let any_shared_kv = gcfg.layers.iter().any(|l| l.kv_source_layer.is_some());
    if !any_shared_kv {
        cache.get_pipeline(PipelineKey::with_quant(
            ShaderSuite::GemvFused,
            "embed_lookup_indirect",
            weights.token_embd.qtype,
        ))?;
        cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::LmHead,
            "lm_head_argmax_stage2_append",
        ))?;
    }

    let base_keys = [
        PipelineKey::with_quant(
            ShaderSuite::GemvFused,
            "embed_lookup_scale",
            weights.token_embd.qtype,
        ),
        PipelineKey::simple(ShaderSuite::GemvFused, "rmsnorm_simple"),
        PipelineKey::simple(ShaderSuite::GemvFused, "rmsnorm_add_residual"),
        PipelineKey::simple(ShaderSuite::Assistant, "rmsnorm_add_res_scale"),
        PipelineKey::simple(ShaderSuite::Attention, "attn_decode_reduce"),
        PipelineKey::simple(ShaderSuite::LmHead, "lm_head_argmax_stage2"),
        PipelineKey::simple(ShaderSuite::LmHead, "logits_argmax_stage1"),
        PipelineKey {
            suite: ShaderSuite::LmHead,
            fn_name: "lm_head_argmax_stage1",
            quant_type: weights.lm_head().qtype,
            n_tok: 1,
            fp16_acc,
            ..Default::default()
        },
        PipelineKey {
            suite: ShaderSuite::LmHead,
            fn_name: "lm_head_logits",
            quant_type: weights.lm_head().qtype,
            use_softcap: gcfg.final_logit_softcap.is_some(),
            fp16_acc,
            ..Default::default()
        },
    ];
    for k in base_keys {
        cache.get_pipeline(k)?;
    }
    let has_packed_lm = weights.packed_lm_head_view().is_some();
    if has_packed_lm {
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::LmHead,
            fn_name: "lm_head_argmax_packed_q6_k_stage1",
            n_tok: 1,
            ..Default::default()
        })?;
        for n_tok in 2..=(MOE_MAX_VERIFY_TOKENS as u32) {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::LmHead,
                fn_name: "lm_head_argmax_packed_q6_k_stage1_ntok",
                n_tok,
                ..Default::default()
            })?;
        }
    }
    for n_tok in 2..=(MOE_MAX_VERIFY_TOKENS as u32) {
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::LmHead,
            fn_name: "lm_head_argmax_stage1_ntok",
            quant_type: weights.lm_head().qtype,
            n_tok,
            fp16_acc,
            ..Default::default()
        })?;
    }

    #[derive(Hash, PartialEq, Eq)]
    struct AttnWarmKey {
        is_swa: bool,
        k_eq_v: bool,
        shared_kv: bool,
        split_fn: &'static str,
        gqa4_fn: Option<&'static str>,
        prefill_mma_fn: Option<&'static str>,
    }

    let mut linear_qtypes: HashSet<(QuantType, usize)> = HashSet::new();
    let mut mlp_qtypes: HashSet<QuantType> = HashSet::new();
    let mut attn_configs: HashSet<AttnWarmKey> = HashSet::new();
    let mut qkv_pairs: HashSet<(QuantType, bool)> = HashSet::new();
    let mut packed_qkv_keqv: HashSet<bool> = HashSet::new();
    let mut has_packed_linear = false;
    let mut has_packed_mlp = false;
    let mut moe_keys: HashSet<(QuantType, QuantType, QuantType, bool)> = HashSet::new();
    let mut packed_moe_routers: HashSet<QuantType> = HashSet::new();

    for (i, lw) in weights.layers.iter().enumerate() {
        let lcfg = &gcfg.layers[i];
        let q_dim = lcfg.n_heads * lcfg.head_dim;
        if lw.attn_q.packed_q4.is_some() {
            has_packed_linear = true;
        } else {
            linear_qtypes.insert((lw.attn_q.qtype, gcfg.hidden_size));
        }
        if lw.attn_output.packed_q4.is_some() {
            has_packed_linear = true;
        } else {
            linear_qtypes.insert((lw.attn_output.qtype, q_dim));
        }
        if lw.ffn_down.packed_q4.is_some() {
            has_packed_linear = true;
        } else {
            linear_qtypes.insert((lw.ffn_down.qtype, gcfg.feed_forward_length));
        }
        if lw.ffn_gate.packed_q4.is_some() && lw.ffn_up.packed_q4.is_some() {
            has_packed_mlp = true;
        } else {
            mlp_qtypes.insert(lw.ffn_gate.qtype);
        }
        let (split_fn, _) = attn_decode_kernel_info(lcfg.n_heads, lcfg.n_kv_heads, lcfg.head_dim);
        let gqa4_fn = attn_decode_gqa4_512_fn(
            lcfg.is_swa,
            lcfg.n_heads,
            lcfg.n_kv_heads,
            lcfg.head_dim,
        );
        let gqa_ratio = lcfg.n_heads / lcfg.n_kv_heads.max(1);
        let prefill_mma_fn = if gqa_ratio > 0 && 16usize.is_multiple_of(gqa_ratio) {
            if lcfg.head_dim == 256 {
                Some("attn_prefill_flash_mma_256")
            } else if lcfg.head_dim == 512 {
                Some("attn_prefill_flash_mma_512")
            } else {
                None
            }
        } else {
            None
        };
        attn_configs.insert(AttnWarmKey {
            is_swa: lcfg.is_swa,
            k_eq_v: lcfg.k_eq_v,
            shared_kv: lcfg.kv_source_layer.is_some(),
            split_fn,
            gqa4_fn,
            prefill_mma_fn,
        });

        if let Some(wk) = &lw.attn_k {
            if wk.packed_q4.is_some() {
                has_packed_linear = true;
            } else {
                linear_qtypes.insert((wk.qtype, gcfg.hidden_size));
            }
            if let Some(wv) = &lw.attn_v {
                if wv.packed_q4.is_some() {
                    has_packed_linear = true;
                } else {
                    linear_qtypes.insert((wv.qtype, gcfg.hidden_size));
                }
            }
            let packed_v_ok = lcfg.k_eq_v
                || lw
                    .attn_v
                    .as_ref()
                    .is_some_and(|wv| wv.packed_q4.is_some());
            if lw.attn_q.packed_q4.is_some() && wk.packed_q4.is_some() && packed_v_ok {
                packed_qkv_keqv.insert(lcfg.k_eq_v);
            } else {
                let same_qtype = lw.attn_q.qtype == wk.qtype
                    && lw.attn_v.as_ref().is_none_or(|wv| wv.qtype == lw.attn_q.qtype);
                if same_qtype {
                    qkv_pairs.insert((lw.attn_q.qtype, lcfg.k_eq_v));
                }
            }
        }
        if let Some(moe) = &lw.moe {
            if moe.packed_moe.is_some() {
                packed_moe_routers.insert(moe.gate_inp_weight.qtype);
            } else {
                let (gu_qtype, sep_gu) = match &moe.gate_up {
                    MoeGateUpWeight::Fused(w) => (w.qtype, false),
                    MoeGateUpWeight::Split { gate, .. } => (gate.qtype, true),
                };
                moe_keys.insert((
                    moe.gate_inp_weight.qtype,
                    gu_qtype,
                    moe.down_exps.qtype,
                    sep_gu,
                ));
            }
        }
    }

    for (qt, n_cols) in linear_qtypes {
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::Quant,
            fn_name: "quant_gemv",
            quant_type: qt,
            n_tok: 1,
            fp16_acc,
            ..Default::default()
        })?;
        let supports_fsx = matches!(
            qt,
            QuantType::Q4_0
                | QuantType::Q8_0
                | QuantType::Q2K
                | QuantType::Q3K
                | QuantType::Q6K
                | QuantType::Q4K
        ) && n_cols >= 32
            && n_cols.is_multiple_of(32);
        let fsx_fn = if matches!(qt, QuantType::Q6K | QuantType::Q4K | QuantType::Q3K) {
            "quant_gemv_1r_ntok_fsx"
        } else {
            "quant_gemv_ntok_fsx"
        };
        for n_tok in 2..=(MOE_MAX_VERIFY_TOKENS as u32) {
            let fn_name = if supports_fsx {
                fsx_fn
            } else {
                "quant_gemv_2r_ntok"
            };
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::Quant,
                fn_name,
                quant_type: qt,
                n_tok,
                fp16_acc,
                ..Default::default()
            })?;
        }
        if n_cols >= 32 && n_cols.is_multiple_of(32) {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::Prefill,
                fn_name: "prefill_gemm",
                quant_type: qt,
                fp16_acc,
                ..Default::default()
            })?;
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::Prefill,
                fn_name: "prefill_gemm_64x64",
                quant_type: qt,
                fp16_acc,
                ..Default::default()
            })?;
        } else {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::Quant,
                fn_name: "quant_gemv",
                quant_type: qt,
                n_tok: 2,
                fp16_acc,
                ..Default::default()
            })?;
        }
    }

    if has_packed_linear {
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::QuantPacked,
            fn_name: "quant_packed_gemv_q4_0",
            n_tok: 1,
            ..Default::default()
        })?;
        for n_tok in 2..=8u32 {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::QuantPacked,
                fn_name: "quant_packed_gemv_4r_k4_q4_0",
                n_tok,
                fp16_acc,
                ..Default::default()
            })?;
        }
        for n_tok in 2..=8u32 {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::QuantPacked,
                fn_name: "quant_packed_gemv_ntok_hsx_q4_0",
                n_tok,
                ..Default::default()
            })?;
        }
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::QuantPacked,
            fn_name: "quant_packed_mma_q4_0",
            n_tok: 8,
            ..Default::default()
        })?;
        cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::QuantPacked,
            "prefill_packed_gemm_q4_0_64x64",
        ))?;
    }

    for qt in mlp_qtypes {
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::GemvFused,
            fn_name: "dense_mlp_gate_up_from_norm",
            quant_type: qt,
            fp16_acc,
            ..Default::default()
        })?;
        let use_fsx = matches!(
            qt,
            QuantType::Q4_0
                | QuantType::Q8_0
                | QuantType::Q2K
                | QuantType::Q3K
                | QuantType::Q6K
                | QuantType::Q4K
        ) && gcfg.hidden_size >= 32
            && gcfg.hidden_size.is_multiple_of(32);
        let ntok_fn = if use_fsx {
            "dense_mlp_gate_up_ntok_fsx"
        } else {
            "dense_mlp_gate_up_ntok"
        };
        for n_tok in 2..=(MOE_MAX_VERIFY_TOKENS as u32) {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::GemvFused,
                fn_name: ntok_fn,
                quant_type: qt,
                n_tok,
                fp16_acc,
                ..Default::default()
            })?;
        }
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::Prefill,
            fn_name: "prefill_gemm_gu_gelu_mul",
            quant_type: qt,
            fp16_acc,
            ..Default::default()
        })?;
        if gcfg.hidden_size.is_multiple_of(32) {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::Prefill,
                fn_name: "prefill_gemm_gu_gelu_mul_64x64",
                quant_type: qt,
                fp16_acc,
                ..Default::default()
            })?;
        }
    }

    if has_packed_mlp {
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::QuantPacked,
            fn_name: "quant_packed_gu_q4_0",
            n_tok: 1,
            ..Default::default()
        })?;
        for n_tok in 2..=8u32 {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::QuantPacked,
                fn_name: "quant_packed_gu_4r_k8_q4_0",
                n_tok,
                fp16_acc,
                ..Default::default()
            })?;
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::QuantPacked,
                fn_name: "quant_packed_gu_ntok_hsx_q4_0",
                n_tok,
                ..Default::default()
            })?;
        }
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::QuantPacked,
            fn_name: "quant_packed_gu_mma_q4_0",
            n_tok: 8,
            ..Default::default()
        })?;
        cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::QuantPacked,
            "prefill_packed_gu_gelu_mul_q4_0_64x64",
        ))?;
    }

    for k_eq_v in packed_qkv_keqv {
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::QuantPacked,
            fn_name: "quant_packed_qkv_q4_0",
            k_eq_v,
            n_tok: 1,
            ..Default::default()
        })?;
        for n_tok in 2..=8u32 {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::QuantPacked,
                fn_name: "quant_packed_qkv_ntok_hsx_q4_0",
                k_eq_v,
                n_tok,
                ..Default::default()
            })?;
        }
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::QuantPacked,
            fn_name: "quant_packed_qkv_mma_q4_0",
            k_eq_v,
            n_tok: 8,
            ..Default::default()
        })?;
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::QuantPacked,
            fn_name: "prefill_packed_qkv_q4_0",
            k_eq_v,
            n_tok: 1,
            ..Default::default()
        })?;
    }

    for (qt, k_eq_v) in qkv_pairs {
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::GemvFused,
            fn_name: "qkv_proj_fused",
            quant_type: qt,
            k_eq_v,
            fp16_acc,
            ..Default::default()
        })?;
        let use_fsx = matches!(
            qt,
            QuantType::Q4_0
                | QuantType::Q8_0
                | QuantType::Q2K
                | QuantType::Q3K
                | QuantType::Q6K
                | QuantType::Q4K
        ) && gcfg.hidden_size >= 32
            && gcfg.hidden_size.is_multiple_of(32);
        let ntok_fn = if use_fsx {
            "qkv_proj_fused_ntok_fsx"
        } else {
            "qkv_proj_fused_ntok"
        };
        for n_tok in 2..=(MOE_MAX_VERIFY_TOKENS as u32) {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::GemvFused,
                fn_name: ntok_fn,
                quant_type: qt,
                k_eq_v,
                n_tok,
                fp16_acc,
                ..Default::default()
            })?;
        }
    }

    for cfg_k in attn_configs {
        let is_swa = cfg_k.is_swa;
        let k_eq_v = cfg_k.k_eq_v;
        let shared_kv = cfg_k.shared_kv;
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::Attention,
            fn_name: cfg_k.split_fn,
            is_swa,
            ..Default::default()
        })?;
        if let Some(g4_fn) = cfg_k.gqa4_fn {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::Attention,
                fn_name: g4_fn,
                is_swa,
                ..Default::default()
            })?;
        }
        cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::Attention,
            fn_name: "attn_prefill_flash",
            is_swa,
            ..Default::default()
        })?;
        if let Some(mma_fn) = cfg_k.prefill_mma_fn {
            let wide_fn = if mma_fn.ends_with("256") { "attn_prefill_wide_256_q64" } else { "attn_prefill_wide_512_q32" };
            for fn_name in [mma_fn, wide_fn] {
                cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Attention,
                    fn_name,
                    is_swa,
                    ..Default::default()
                })?;
            }
        }
        if shared_kv {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::Assistant,
                fn_name: "assistant_q_norm_rope",
                is_swa,
                ..Default::default()
            })?;
        } else {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::GemvFused,
                fn_name: "qk_v_norm_rope_kv_write",
                is_swa,
                k_eq_v,
                ..Default::default()
            })?;
            if !any_shared_kv {
                cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::GemvFused,
                    fn_name: "qk_v_norm_rope_kv_write",
                    is_swa,
                    k_eq_v,
                    indirect_pos: true,
                    ..Default::default()
                })?;
                cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Attention,
                    fn_name: cfg_k.split_fn,
                    is_swa,
                    indirect_pos: true,
                    ..Default::default()
                })?;
                if let Some(g4_fn) = cfg_k.gqa4_fn {
                    cache.get_pipeline(PipelineKey {
                        suite: ShaderSuite::Attention,
                        fn_name: g4_fn,
                        is_swa,
                        indirect_pos: true,
                        ..Default::default()
                    })?;
                }
            }
        }
    }

    if !moe_keys.is_empty() || !packed_moe_routers.is_empty() {
        cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::GemvFused,
            "post_attn_prep_all",
        ))?;
        cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::Moe,
            "moe_sum_norm_combine_scale",
        ))?;
        cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::Moe,
            "moe_sum_norm_combine_scale_fused",
        ))?;
        cache.get_pipeline(PipelineKey::simple(
            ShaderSuite::Prefill,
            "moe_prefill_build_tiles",
        ))?;
        let use_split_router = gcfg.hidden_size <= 8192 && gcfg.n_experts <= MOE_MAX_EXPERTS;
        let use_gemm_router = gcfg.hidden_size >= 32 && gcfg.hidden_size.is_multiple_of(32);
        if use_split_router {
            cache.get_pipeline(PipelineKey::simple(ShaderSuite::Moe, "moe_router_prep"))?;
            cache.get_pipeline(PipelineKey::simple(
                ShaderSuite::Moe,
                "moe_build_plan_from_logits",
            ))?;
        }
        if use_gemm_router {
            cache.get_pipeline(PipelineKey::simple(
                ShaderSuite::Prefill,
                "moe_prefill_router_prep",
            ))?;
            cache.get_pipeline(PipelineKey::simple(
                ShaderSuite::Prefill,
                "moe_prefill_router_topk",
            ))?;
        }
        for router_qt in packed_moe_routers {
            if use_split_router {
                for n_tok in 1..=(MOE_MAX_VERIFY_TOKENS as u32) {
                    cache.get_pipeline(PipelineKey {
                        suite: ShaderSuite::Moe,
                        fn_name: "moe_router_logits",
                        quant_type: router_qt,
                        n_tok,
                        fp16_acc,
                        ..Default::default()
                    })?;
                }
            } else {
                cache.get_pipeline(PipelineKey::with_quant(
                    ShaderSuite::Moe,
                    "moe_router_and_plan",
                    router_qt,
                ))?;
            }
            if use_gemm_router {
                cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Prefill,
                    fn_name: "prefill_gemm",
                    quant_type: router_qt,
                    fp16_acc,
                    ..Default::default()
                })?;
                cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Prefill,
                    fn_name: "prefill_gemm_64x64",
                    quant_type: router_qt,
                    fp16_acc,
                    ..Default::default()
                })?;
            }
            cache.get_pipeline(PipelineKey::with_quant(
                ShaderSuite::Prefill,
                "moe_prefill_router",
                router_qt,
            ))?;
            for n_tok in [1u32, 4u32, 8u32] {
                cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Moe,
                    fn_name: "moe_gu_grouped_packed",
                    n_tok,
                    ..Default::default()
                })?;
                cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Moe,
                    fn_name: "moe_down_grouped_packed",
                    n_tok,
                    ..Default::default()
                })?;
            }
            cache.get_pipeline(PipelineKey::simple(
                ShaderSuite::Prefill,
                "moe_prefill_gu_packed",
            ))?;
            cache.get_pipeline(PipelineKey::simple(
                ShaderSuite::Prefill,
                "moe_prefill_down_packed",
            ))?;
        }
        for (router_qt, gu_qt, down_qt, sep_gu) in moe_keys {
            if use_split_router {
                for n_tok in 1..=(MOE_MAX_VERIFY_TOKENS as u32) {
                    cache.get_pipeline(PipelineKey {
                        suite: ShaderSuite::Moe,
                        fn_name: "moe_router_logits",
                        quant_type: router_qt,
                        n_tok,
                        fp16_acc,
                        ..Default::default()
                    })?;
                }
            } else {
                cache.get_pipeline(PipelineKey::with_quant(
                    ShaderSuite::Moe,
                    "moe_router_and_plan",
                    router_qt,
                ))?;
            }
            if use_gemm_router {
                cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Prefill,
                    fn_name: "prefill_gemm",
                    quant_type: router_qt,
                    fp16_acc,
                    ..Default::default()
                })?;
                cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Prefill,
                    fn_name: "prefill_gemm_64x64",
                    quant_type: router_qt,
                    fp16_acc,
                    ..Default::default()
                })?;
            }
            for n_tok in [1u32, 4u32, 8u32] {
                cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Moe,
                    fn_name: "moe_gu_grouped",
                    quant_type: gu_qt,
                    separate_gu: sep_gu,
                    n_tok,
                    fp16_acc,
                    ..Default::default()
                })?;
                cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Moe,
                    fn_name: "moe_down_grouped",
                    quant_type: down_qt,
                    n_tok,
                    fp16_acc,
                    ..Default::default()
                })?;
            }
            cache.get_pipeline(PipelineKey::with_quant(
                ShaderSuite::Prefill,
                "moe_prefill_router",
                router_qt,
            ))?;
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::Prefill,
                fn_name: "moe_prefill_gu",
                quant_type: gu_qt,
                separate_gu: sep_gu,
                fp16_acc,
                ..Default::default()
            })?;
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::Prefill,
                fn_name: "moe_prefill_down",
                quant_type: down_qt,
                fp16_acc,
                ..Default::default()
            })?;
        }
    }
    Ok(())
}

pub(crate) fn warm_batched_pipelines(
    cache: &PipelineCache,
    weights: &ModelWeights,
    max_batch: usize,
    fp16_acc: bool,
) -> Result<()> {
    use std::collections::HashSet;
    let gcfg = weights.config();
    if max_batch > MOE_MAX_VERIFY_TOKENS {
        let max_plan_tok = max_batch.min(MOE_PLAN_MAX_TOKENS);
        if weights.packed_lm_head_view().is_some() {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::LmHead,
                fn_name: "lm_head_argmax_packed_q6_k_stage1_mma",
                n_tok: 16,
                ..Default::default()
            })?;
        }
        if weights.layers.iter().any(|l| l.attn_q.packed_q4.is_some()) {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::QuantPacked,
                fn_name: "quant_packed_mma_q4_0",
                n_tok: 16,
                ..Default::default()
            })?;
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::QuantPacked,
                fn_name: "quant_packed_gu_mma_q4_0",
                n_tok: 16,
                ..Default::default()
            })?;
            for k_eq_v in [false, true] {
                cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::QuantPacked,
                    fn_name: "quant_packed_qkv_mma_q4_0",
                    k_eq_v,
                    n_tok: 16,
                    ..Default::default()
                })?;
                cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::QuantPacked,
                    fn_name: "quant_packed_qkv_mma64_q4_0",
                    k_eq_v,
                    n_tok: 16,
                    ..Default::default()
                })?;
            }
        }
        if let Some(moe) = weights
            .layers
            .iter()
            .find_map(|l| l.moe.as_ref().filter(|m| m.packed_moe.is_some()))
        {
            let router_qt = moe.gate_inp_weight.qtype;
            if gcfg.hidden_size <= 8192 && gcfg.n_experts <= MOE_MAX_EXPERTS {
                for n_tok in ((MOE_MAX_VERIFY_TOKENS + 1) as u32)..=(max_plan_tok as u32) {
                    cache.get_pipeline(PipelineKey {
                        suite: ShaderSuite::Moe,
                        fn_name: "moe_router_logits",
                        quant_type: router_qt,
                        n_tok,
                        fp16_acc,
                        ..Default::default()
                    })?;
                }
            }
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::Moe,
                fn_name: "moe_gu_grouped_packed",
                n_tok: 16,
                ..Default::default()
            })?;
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::Moe,
                fn_name: "moe_down_grouped_packed",
                n_tok: 16,
                ..Default::default()
            })?;
        }
    }
    let mut seen_write = HashSet::new();
    let mut seen_attn = HashSet::new();
    for lcfg in &gcfg.layers {
        if lcfg.kv_source_layer.is_none() && seen_write.insert((lcfg.is_swa, lcfg.k_eq_v)) {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::GemvFused,
                fn_name: "qk_v_norm_rope_kv_write_batched",
                is_swa: lcfg.is_swa,
                k_eq_v: lcfg.k_eq_v,
                ..Default::default()
            })?;
        }
        let hd = lcfg.head_dim;
        let gqa_ratio = lcfg.n_heads / lcfg.n_kv_heads.max(1);
        let use_gqa2 = gqa_ratio == 2 && (32..=256).contains(&hd) && hd.is_multiple_of(32);
        let use_gqa4_512 = !use_gqa2
            && hd > 256
            && hd <= 512
            && hd.is_multiple_of(32)
            && gqa_ratio.is_multiple_of(4)
            && lcfg.n_heads.is_multiple_of(4);
        let fn_name = if use_gqa2 {
            "attn_decode_batched_gqa2"
        } else if use_gqa4_512 {
            "attn_decode_batched_gqa4_512"
        } else {
            "attn_decode_batched_generic"
        };
        if seen_attn.insert((lcfg.is_swa, fn_name)) {
            cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::Attention,
                fn_name,
                is_swa: lcfg.is_swa,
                ..Default::default()
            })?;
        }
    }
    Ok(())
}
