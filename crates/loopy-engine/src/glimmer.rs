//! Muse Glimmer 1.5 on Apple Silicon (Metal):
//! - Target engine (plain decode, chunked prefill, tree verification, multi-user batching)
//! - DFlash-2 speculative drafter + depth-32 adaptive trees + SAM copy-lookup
//! - 100% greedy parity across plain, speculative, and batched execution.
//!
//! Uses `Qwen4Quant` (GEMV / `simdgroup_matrix` MMA / half-staged prefill GEMM) and
//! `Inkling2Quant` (`IQ2_XXS`, `Q8_0`, `F16`, `NVFP4`) over zero-copy mmap GGUF spans,
//! combined with Glimmer-specific Metal 2.4 shaders (`GlimmerOps`, `GlimmerDFlash2`).

use std::sync::Arc;
use std::time::Instant;

use loopy_core::{
    DFlash2Config, GlimmerActQuant, GlimmerConfig, GLIMMER_POST_NORM_EPS,
};
use loopy_gguf::GgufFile;
use loopy_metal::glimmer_dflash2::{
    DflBlockAttnParams, DflConvParams, DflQkRopeParams, DflTopkParams, GlimmerDFlash2Ops,
    DFL_METAL_MAX_SPLITS, DFL_METAL_TOPK_TGS,
};
use loopy_metal::glimmer_ops::{
    GlimmerOps, GlmArgmaxParams, GlmAttnParams, GlmCopyTapParams, GlmPostNormResParams,
    GlmQkRopeKvParams, GlmRmsParams, GlmSwigluParams, GlmTreeCommitParams, GLM_METAL_ARGMAX_TGS,
    GLM_METAL_TREE_DEPTH,
};
use loopy_metal::inkling2_quant::Inkling2QuantKernels;
use loopy_metal::qwen4_quant::{Q4Epilogue, Q4Mat, Qwen4QuantKernels};
use loopy_metal::{BufferView, CommandBatch, MetalBuffer, MetalDevice};

use crate::error::{EngineError, Result};
use crate::glimmer_spec::*;
use crate::glimmer_weights::{DFlash2Weights, GlimmerMat, GlimmerWeights};

/// Load and run options of [`MetalGlimmerEngine`].
#[derive(Clone, Debug)]
pub struct GlimmerMetalOptions {
    pub ctx_len: usize,
    /// Largest single forward pass (1..=`GLM_MAX_TOK`). Default is 512.
    pub max_tok: usize,
    /// Target activation quantization (`None` for K/IQ quants, `Int8`/`Int16` for Meta QAT Q4_K).
    pub act: GlimmerActQuant,
    /// Drafter activation quantization (default `None`).
    pub drafter_act: GlimmerActQuant,
    /// Max lookup continuation tokens appended after a draft block. 0 disables lookup.
    pub lookup: usize,
    pub lookup_min_match: usize,
    pub lookup_strong_match: usize,
    pub lookup_strong_level: usize,
    pub lookup_ramp: usize,
    /// Draft tree node budget (excluding root anchor). Default 15; 0 forces linear chain.
    pub tree_nodes: usize,
}

impl Default for GlimmerMetalOptions {
    fn default() -> Self {
        Self {
            ctx_len: 4096,
            max_tok: 512,
            act: GlimmerActQuant::None,
            drafter_act: GlimmerActQuant::None,
            lookup: 112,
            lookup_min_match: 3,
            lookup_strong_match: 12,
            lookup_strong_level: 3,
            lookup_ramp: 2,
            tree_nodes: 7,
        }
    }
}

impl GlimmerMetalOptions {
    pub fn from_env(ctx_len: usize) -> Self {
        let d = Self::default();
        let act = |name: &str, default| {
            std::env::var(name)
                .ok()
                .and_then(|v| GlimmerActQuant::from_name(&v))
                .unwrap_or(default)
        };
        let num = |name: &str, default: usize| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(default)
        };
        Self {
            ctx_len,
            max_tok: num("LOOPY_GLIMMER_MAX_TOK", d.max_tok).clamp(1, GLM_MAX_TOK),
            act: act("LOOPY_GLIMMER_ACT", d.act),
            drafter_act: act("LOOPY_GLIMMER_DRAFT_ACT", d.drafter_act),
            lookup: num("LOOPY_GLIMMER_LOOKUP", d.lookup),
            lookup_min_match: num("LOOPY_GLIMMER_LOOKUP_MIN", d.lookup_min_match).max(1),
            lookup_strong_match: num("LOOPY_GLIMMER_LOOKUP_STRONG", d.lookup_strong_match),
            lookup_strong_level: num("LOOPY_GLIMMER_LOOKUP_STRONG_LEVEL", d.lookup_strong_level)
                .min(LOOKUP_STEPS.len() - 1),
            lookup_ramp: num("LOOPY_GLIMMER_LOOKUP_RAMP", d.lookup_ramp).max(1),
            tree_nodes: num("LOOPY_GLIMMER_TREE", d.tree_nodes).min(GLM_MAX_TREE - 1),
        }
    }
}

fn act_code(act: GlimmerActQuant) -> u32 {
    match act {
        GlimmerActQuant::None => 0,
        GlimmerActQuant::Int8 => 1,
        GlimmerActQuant::Int16 => 2,
    }
}

fn full_view(buf: &Arc<MetalBuffer>) -> BufferView {
    BufferView { buffer: buf.clone(), offset: 0, len: buf.len() }
}

fn sub_view(buf: &Arc<MetalBuffer>, byte_offset: usize, byte_len: usize) -> BufferView {
    BufferView { buffer: buf.clone(), offset: byte_offset, len: byte_len }
}

fn make_rope_freqs(device: &MetalDevice, theta: f32, rope_dim: usize, label: &str) -> Result<Arc<MetalBuffer>> {
    let half = (rope_dim / 2).max(1);
    let mut freqs = vec![0.0f32; half];
    for (i, f) in freqs.iter_mut().enumerate() {
        *f = (theta as f64).powf(-2.0 * (i as f64) / (rope_dim.max(2) as f64)) as f32;
    }
    Ok(device.alloc_shared_init(&freqs, Some(label))?)
}

/// Scratch and KV cache buffers for the target model.
struct TargetScratch {
    x: Arc<MetalBuffer>,            // [max_tok][d] f32 (shared for fast embedding writes)
    h: Arc<MetalBuffer>,            // [max_tok][d] f32
    q: Arc<MetalBuffer>,            // [max_tok][q_dim] f32
    k: Arc<MetalBuffer>,            // [max_tok][kv_dim] f32
    v: Arc<MetalBuffer>,            // [max_tok][kv_dim] f32
    gate: Arc<MetalBuffer>,         // [max_tok][q_dim] f32
    attn_out: Arc<MetalBuffer>,     // [max_tok][q_dim] f32
    attn_part: Arc<MetalBuffer>,    // [max_tok][n_heads][MAX_SPLITS][hd+2] f32
    y_o: Arc<MetalBuffer>,          // [max_tok][d] f32
    ff_gate: Arc<MetalBuffer>,      // [max_tok][ff] f32
    ff_up: Arc<MetalBuffer>,        // [max_tok][ff] f32
    ff_mid: Arc<MetalBuffer>,       // [max_tok][ff] f32
    xh: Arc<MetalBuffer>,           // f16 staged activations for q4q_mmh
    logits: Arc<MetalBuffer>,       // [max_head_tok][vocab] f32
    part_tok: Arc<MetalBuffer>,     // [max_head_tok][ARGMAX_TGS] u32
    part_val: Arc<MetalBuffer>,     // [max_head_tok][ARGMAX_TGS] f32
    out_tok: Arc<MetalBuffer>,      // [max_head_tok] u32 (shared)
    out_val: Arc<MetalBuffer>,      // [max_head_tok] f32 (shared)
    meta: Arc<MetalBuffer>,         // [64 + 64 * 32] u32 (shared: batch slots/pos or tree depth/anc)
    keep: Arc<MetalBuffer>,         // [GLM_TREE_DEPTH] u32 (shared)
    taps: Arc<MetalBuffer>,         // [max_tok][n_taps][d] f32
    rope_freq: Arc<MetalBuffer>,    // [rope_dim / 2] f32
    kv_k: Vec<Arc<MetalBuffer>>,    // [n_layers] of [max_batch * kv_cap * kv_dim] f16
    kv_v: Vec<Arc<MetalBuffer>>,    // [n_layers] of [max_batch * kv_cap * kv_dim] f16
    node_k: Vec<Arc<MetalBuffer>>,  // [n_layers] of [GLM_MAX_TREE * kv_dim] f16
    node_v: Vec<Arc<MetalBuffer>>,  // [n_layers] of [GLM_MAX_TREE * kv_dim] f16
    kv_slot_stride: u32,
    max_head_tok: usize,
    total_bytes: usize,
}

struct MetalDFlash2State {
    weights: DFlash2Weights,
    dfl_ops: GlimmerDFlash2Ops,
    n_ctx: usize,
    ctx_cap: usize,
    // Context KV cache [n_layers] of [ctx_cap * kv_dim] f16
    ctx_k: Vec<Arc<MetalBuffer>>,
    ctx_v: Vec<Arc<MetalBuffer>>,
    // Working buffers
    rope_freq: Arc<MetalBuffer>,
    fused: Arc<MetalBuffer>,        // [max_tok][d] f32
    inj_k: Arc<MetalBuffer>,        // [max_tok][kv_dim] f32
    inj_v: Arc<MetalBuffer>,        // [max_tok][kv_dim] f32
    x: Arc<MetalBuffer>,            // [max_block][d] f32 (shared)
    h: Arc<MetalBuffer>,            // [max_block][d] f32
    dyn_w: Arc<MetalBuffer>,        // [max_block][conv_proj_dim] f32
    conv_in: Arc<MetalBuffer>,      // [max_block][d] f32
    q: Arc<MetalBuffer>,            // [max_block][q_dim] f32
    k: Arc<MetalBuffer>,            // [max_block][kv_dim] f32
    v: Arc<MetalBuffer>,            // [max_block][kv_dim] f32
    attn_part: Arc<MetalBuffer>,    // [max_block][n_heads][MAX_SPLITS][hd+2] f32
    attn_out: Arc<MetalBuffer>,     // [max_block][q_dim] f32
    y_o: Arc<MetalBuffer>,          // [max_block][d] f32
    ff_gate: Arc<MetalBuffer>,      // [max_block][ff] f32
    ff_up: Arc<MetalBuffer>,        // [max_block][ff] f32
    ff_mid: Arc<MetalBuffer>,       // [max_block][ff] f32
    hidden: Arc<MetalBuffer>,       // [max_block][d] f32
    logits: Arc<MetalBuffer>,       // [max_block - 1][vocab] f32
    part_tok: Arc<MetalBuffer>,     // [max_block - 1][TOPK_TGS][top_k] u32
    part_val: Arc<MetalBuffer>,     // [max_block - 1][TOPK_TGS][top_k] f32
    out_cand: Arc<MetalBuffer>,     // [max_block - 1][top_k] u32 (shared)
    out_unary: Arc<MetalBuffer>,    // [max_block - 1][top_k] f32 (shared)
    sel_gate: Arc<MetalBuffer>,     // [max_block - 1][rank] f32 (shared)
    mask_embd: Vec<f32>,            // cached dequantized mask token embedding [d]
    total_bytes: usize,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HeadMode {
    None,
    Last,
    All,
}

pub struct MetalGlimmerEngine {
    weights: GlimmerWeights,
    q4q: Qwen4QuantKernels,
    ink2q: Inkling2QuantKernels,
    ops: GlimmerOps,
    scratch: TargetScratch,
    drafter: Option<MetalDFlash2State>,
    tap_layers: Vec<usize>,
    opts: GlimmerMetalOptions,
    max_batch: usize,
    slot_seq_len: Vec<usize>,
    history: Vec<u32>,
    tree_pending_n: usize,
    tree_parents: Vec<u8>,
    tree_depth: Vec<u8>,
    mat_mode: String,
    mma_nsg: u32,
}

impl MetalGlimmerEngine {
    pub fn load(
        device: MetalDevice,
        gguf: Arc<GgufFile>,
        opts: GlimmerMetalOptions,
        tap_layers: &[usize],
    ) -> Result<Self> {
        Self::load_inner(device, gguf, None, opts, tap_layers, 1)
    }

    pub fn load_with_drafter(
        device: MetalDevice,
        gguf: Arc<GgufFile>,
        drafter_gguf: Arc<GgufFile>,
        opts: GlimmerMetalOptions,
    ) -> Result<Self> {
        let dcfg = DFlash2Config::from_gguf(&drafter_gguf)?;
        let taps = dcfg.target_layers.clone();
        Self::load_inner(device, gguf, Some(drafter_gguf), opts, &taps, 1)
    }

    pub fn load_batch(
        device: MetalDevice,
        gguf: Arc<GgufFile>,
        opts: GlimmerMetalOptions,
        max_batch: usize,
    ) -> Result<Self> {
        if max_batch == 0 || max_batch > GLM_MAX_BATCH {
            return Err(EngineError::InvalidArgument(format!(
                "glimmer metal max_batch {max_batch} outside 1..={GLM_MAX_BATCH}"
            )));
        }
        Self::load_inner(device, gguf, None, opts, &[], max_batch)
    }

    fn load_inner(
        device: MetalDevice,
        gguf: Arc<GgufFile>,
        drafter_gguf: Option<Arc<GgufFile>>,
        mut opts: GlimmerMetalOptions,
        tap_layers: &[usize],
        max_batch: usize,
    ) -> Result<Self> {
        let weights = GlimmerWeights::load_from_gguf_file(device.clone(), gguf)?;
        let cfg = weights.config().clone();
        opts.max_tok = opts.max_tok.clamp(1, GLM_MAX_TOK);

        let pipelines = weights.pipelines().clone();
        let q4q = Qwen4QuantKernels::new(pipelines.clone());
        let ink2q = Inkling2QuantKernels::new(pipelines.clone())?;
        let ops = GlimmerOps::new(pipelines.clone());

        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let ff = cfg.ff_dim;
        let vocab = cfg.vocab_size;
        let mt = opts.max_tok;
        let n_taps = tap_layers.len();
        let max_head_tok = GLM_MAX_TREE.max(max_batch).max(GLM_MAX_BLOCK);

        let total_bytes = std::cell::Cell::new(0usize);
        let alloc_priv = |elems: usize, elem_bytes: usize, label: &str| -> Result<Arc<MetalBuffer>> {
            let bytes = (elems.max(1) * elem_bytes).next_multiple_of(16);
            total_bytes.set(total_bytes.get() + bytes);
            Ok(device.alloc_private(bytes, Some(label))?)
        };
        let alloc_shared = |elems: usize, elem_bytes: usize, label: &str| -> Result<Arc<MetalBuffer>> {
            let bytes = (elems.max(1) * elem_bytes).next_multiple_of(16);
            total_bytes.set(total_bytes.get() + bytes);
            Ok(device.alloc_shared_zeroed(bytes, Some(label))?)
        };

        let x = alloc_shared(mt * d, 4, "glm_x")?;
        let h = alloc_priv(mt * d, 4, "glm_h")?;
        let q = alloc_priv(mt * q_dim, 4, "glm_q")?;
        let k = alloc_priv(mt * kv_dim, 4, "glm_k")?;
        let v = alloc_priv(mt * kv_dim, 4, "glm_v")?;
        let gate = alloc_priv(mt * q_dim, 4, "glm_gate")?;
        let attn_out = alloc_priv(mt * q_dim, 4, "glm_attn_out")?;
        let attn_part = alloc_priv(
            GlimmerOps::attn_partial_floats(mt, cfg.n_heads, cfg.head_dim),
            4,
            "glm_attn_part",
        )?;
        let y_o = alloc_priv(mt * d, 4, "glm_y_o")?;
        let ff_gate = alloc_priv(mt * ff, 4, "glm_ff_gate")?;
        let ff_up = alloc_priv(mt * ff, 4, "glm_ff_up")?;
        let ff_mid = alloc_priv(mt * ff, 4, "glm_ff_mid")?;
        let xh_stride = d.max(q_dim).max(ff) as u32;
        let xh = alloc_priv(Qwen4QuantKernels::mmh_halves(xh_stride, mt as u32), 2, "glm_xh")?;
        let logits = alloc_shared(max_head_tok * vocab, 4, "glm_logits")?;
        let part_tok = alloc_priv(max_head_tok * (GLM_METAL_ARGMAX_TGS as usize), 4, "glm_ptok")?;
        let part_val = alloc_priv(max_head_tok * (GLM_METAL_ARGMAX_TGS as usize), 4, "glm_pval")?;
        let out_tok = alloc_shared(max_head_tok, 4, "glm_otok")?;
        let out_val = alloc_shared(max_head_tok, 4, "glm_oval")?;
        let meta = alloc_shared(64 + 64 * GLM_METAL_TREE_DEPTH, 4, "glm_meta")?;
        let keep = alloc_shared(GLM_METAL_TREE_DEPTH, 4, "glm_keep")?;
        let taps = alloc_priv(mt * n_taps.max(1) * d, 4, "glm_taps")?;
        let rope_freq = make_rope_freqs(&device, cfg.rope_theta, cfg.rope_dim, "glm_rope_freq")?;

        let kv_slot_stride = (opts.ctx_len * kv_dim) as u32;
        let kv_layer_elems = max_batch * opts.ctx_len * kv_dim;
        let node_layer_elems = if max_batch == 1 { GLM_MAX_TREE * kv_dim } else { 1 };
        let mut kv_k = Vec::with_capacity(cfg.n_layers);
        let mut kv_v = Vec::with_capacity(cfg.n_layers);
        let mut node_k = Vec::with_capacity(cfg.n_layers);
        let mut node_v = Vec::with_capacity(cfg.n_layers);
        for il in 0..cfg.n_layers {
            kv_k.push(alloc_priv(kv_layer_elems, 2, &format!("glm_kv_k_{il}"))?);
            kv_v.push(alloc_priv(kv_layer_elems, 2, &format!("glm_kv_v_{il}"))?);
            node_k.push(alloc_priv(node_layer_elems, 2, &format!("glm_node_k_{il}"))?);
            node_v.push(alloc_priv(node_layer_elems, 2, &format!("glm_node_v_{il}"))?);
        }

        let scratch = TargetScratch {
            x,
            h,
            q,
            k,
            v,
            gate,
            attn_out,
            attn_part,
            y_o,
            ff_gate,
            ff_up,
            ff_mid,
            xh,
            logits,
            part_tok,
            part_val,
            out_tok,
            out_val,
            meta,
            keep,
            taps,
            rope_freq,
            kv_k,
            kv_v,
            node_k,
            node_v,
            kv_slot_stride,
            max_head_tok,
            total_bytes: total_bytes.get(),
        };

        let drafter = match drafter_gguf {
            Some(dg) => {
                let dweights = DFlash2Weights::load_from_gguf_file(device.clone(), dg, vocab)?;
                let dcfg = dweights.config().clone();
                if dcfg.hidden_size != cfg.hidden_size {
                    return Err(EngineError::InvalidArgument(format!(
                        "dflash hidden_size {} != target {}",
                        dcfg.hidden_size, cfg.hidden_size
                    )));
                }
                let d_bytes = std::cell::Cell::new(0usize);
                let da_priv = |elems: usize, eb: usize, label: &str| -> Result<Arc<MetalBuffer>> {
                    let bytes = (elems.max(1) * eb).next_multiple_of(16);
                    d_bytes.set(d_bytes.get() + bytes);
                    Ok(device.alloc_private(bytes, Some(label))?)
                };
                let da_shared = |elems: usize, eb: usize, label: &str| -> Result<Arc<MetalBuffer>> {
                    let bytes = (elems.max(1) * eb).next_multiple_of(16);
                    d_bytes.set(d_bytes.get() + bytes);
                    Ok(device.alloc_shared_zeroed(bytes, Some(label))?)
                };

                let nb = dcfg.block_size;
                let n_slots = nb - 1;
                let top_k = dcfg.selector_top_k;
                let dk_dim = dcfg.kv_dim();
                let dq_dim = dcfg.q_dim();
                let ctx_cap = opts.ctx_len + nb;
                let mut ctx_k = Vec::with_capacity(dcfg.n_layers);
                let mut ctx_v = Vec::with_capacity(dcfg.n_layers);
                for il in 0..dcfg.n_layers {
                    ctx_k.push(da_priv(ctx_cap * dk_dim, 2, &format!("dfl_ctx_k_{il}"))?);
                    ctx_v.push(da_priv(ctx_cap * dk_dim, 2, &format!("dfl_ctx_v_{il}"))?);
                }

                let mut mask_embd = vec![0.0f32; d];
                weights
                    .token_embd
                    .dequant_row_host(weights.gguf(), dcfg.mask_token_id as usize, &mut mask_embd)?;

                let dfl_state = MetalDFlash2State {
                    rope_freq: make_rope_freqs(&device, dcfg.rope_theta, dcfg.rope_dim, "dfl_rope_freq")?,
                    fused: da_priv(mt * d, 4, "dfl_fused")?,
                    inj_k: da_priv(mt * dk_dim, 4, "dfl_inj_k")?,
                    inj_v: da_priv(mt * dk_dim, 4, "dfl_inj_v")?,
                    x: da_shared(nb * d, 4, "dfl_x")?,
                    h: da_priv(nb * d, 4, "dfl_h")?,
                    dyn_w: da_priv(nb * dcfg.conv_proj_dim(), 4, "dfl_dyn")?,
                    conv_in: da_priv(nb * d, 4, "dfl_conv_in")?,
                    q: da_priv(nb * dq_dim, 4, "dfl_q")?,
                    k: da_priv(nb * dk_dim, 4, "dfl_k")?,
                    v: da_priv(nb * dk_dim, 4, "dfl_v")?,
                    attn_part: da_priv(
                        nb * dcfg.n_heads * (DFL_METAL_MAX_SPLITS as usize) * (dcfg.head_dim + 2),
                        4,
                        "dfl_attn_part",
                    )?,
                    attn_out: da_priv(nb * dq_dim, 4, "dfl_attn_out")?,
                    y_o: da_priv(nb * d, 4, "dfl_yo")?,
                    ff_gate: da_priv(nb * dcfg.ff_dim, 4, "dfl_ff_gate")?,
                    ff_up: da_priv(nb * dcfg.ff_dim, 4, "dfl_ff_up")?,
                    ff_mid: da_priv(nb * dcfg.ff_dim, 4, "dfl_ff_mid")?,
                    hidden: da_priv(nb * d, 4, "dfl_hidden")?,
                    logits: da_priv(n_slots * vocab, 4, "dfl_logits")?,
                    part_tok: da_priv(n_slots * (DFL_METAL_TOPK_TGS as usize) * top_k, 4, "dfl_ptok")?,
                    part_val: da_priv(n_slots * (DFL_METAL_TOPK_TGS as usize) * top_k, 4, "dfl_pval")?,
                    out_cand: da_shared(n_slots * top_k, 4, "dfl_cand")?,
                    out_unary: da_shared(n_slots * top_k, 4, "dfl_unary")?,
                    sel_gate: da_shared(n_slots * dcfg.selector_rank, 4, "dfl_sel_gate")?,
                    ctx_k,
                    ctx_v,
                    mask_embd,
                    weights: dweights,
                    dfl_ops: GlimmerDFlash2Ops::new(pipelines),
                    n_ctx: 0,
                    ctx_cap,
                    total_bytes: d_bytes.get(),
                };
                Some(dfl_state)
            }
            None => None,
        };

        let mat_mode = std::env::var("LOOPY_GLIMMER_METAL_MODE")
            .unwrap_or_else(|_| "auto".to_string())
            .trim()
            .to_ascii_lowercase();
        let mma_nsg = std::env::var("LOOPY_GLIMMER_METAL_NSG")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(4u32)
            .clamp(1, 8);

        Ok(Self {
            weights,
            q4q,
            ink2q,
            ops,
            scratch,
            drafter,
            tap_layers: tap_layers.to_vec(),
            opts,
            max_batch,
            slot_seq_len: vec![0; max_batch],
            history: Vec::new(),
            tree_pending_n: 0,
            tree_parents: Vec::new(),
            tree_depth: Vec::new(),
            mat_mode,
            mma_nsg,
        })
    }

    pub fn config(&self) -> &GlimmerConfig {
        self.weights.config()
    }

    pub fn drafter_config(&self) -> Option<&DFlash2Config> {
        self.drafter.as_ref().map(|d| d.weights.config())
    }

    pub fn options(&self) -> &GlimmerMetalOptions {
        &self.opts
    }

    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    pub fn set_mat_mode(&mut self, mode: &str) {
        self.mat_mode = mode.trim().to_ascii_lowercase();
    }

    pub fn max_draft(&self) -> usize {
        self.drafter
            .as_ref()
            .map_or(0, |d| d.weights.config().block_size.saturating_sub(1))
    }

    pub fn device_bytes(&self) -> Result<u64> {
        Ok((self.weights.gpu_bytes()
            + self.scratch.total_bytes
            + self.drafter
                .as_ref()
                .map_or(0, |d| d.weights.gpu_bytes() + d.total_bytes)) as u64)
    }

    /// Runs a window of tokens on slot 0 and keeps the logits buffer valid for `last_logits`.
    pub fn score_window(&mut self, tokens: &[u32]) -> Result<Vec<u32>> {
        let (ot, _) = self.forward_slot(0, tokens, HeadMode::All)?;
        Ok(ot)
    }

    /// Returns the logits of token `idx` from the most recent `HeadMode::All` / `Last` pass,
    /// with `logit_scale` and `final_logit_softcap` applied.
    pub fn last_logits(&self, idx: usize) -> Result<Vec<f32>> {
        let vocab = self.weights.config().vocab_size;
        if idx >= self.scratch.max_head_tok {
            return Err(EngineError::InvalidArgument(format!(
                "last_logits idx {idx} >= max_head_tok {}",
                self.scratch.max_head_tok
            )));
        }
        // Safety: command buffer has completed via commit_and_wait.
        let all = unsafe { self.scratch.logits.as_slice::<f32>() };
        let mut out = all[idx * vocab..(idx + 1) * vocab].to_vec();
        let scale = self.weights.config().logit_scale;
        let cap = self.weights.config().final_logit_softcap;
        for v in &mut out {
            if scale != 0.0 {
                *v *= scale;
            }
            if cap > 0.0 {
                *v = cap * (*v / cap).tanh();
            }
        }
        Ok(out)
    }

    /// Reuses any matching committed prefix of `prompt` in slot 0, truncating the tail.
    pub fn reuse_prefix(&mut self, prompt: &[u32]) -> Result<usize> {
        let max_keep = prompt.len().saturating_sub(1).min(self.history.len());
        let mut common = 0usize;
        while common < max_keep && self.history[common] == prompt[common] {
            common += 1;
        }
        if common == 0 {
            self.reset()?;
        } else {
            self.truncate(common)?;
        }
        Ok(common)
    }

    pub fn seq_len(&self) -> usize {
        self.slot_seq_len[0]
    }

    pub fn seq_len_slot(&self, slot: usize) -> usize {
        self.slot_seq_len.get(slot).copied().unwrap_or(0)
    }

    pub fn token_history(&self) -> &[u32] {
        &self.history
    }

    pub fn reset(&mut self) -> Result<()> {
        self.reset_all_slots();
        Ok(())
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<()> {
        if slot >= self.max_batch {
            return Err(EngineError::InvalidArgument(format!(
                "slot {slot} >= max_batch {}",
                self.max_batch
            )));
        }
        self.slot_seq_len[slot] = 0;
        if slot == 0 {
            self.history.clear();
            self.tree_pending_n = 0;
            if let Some(d) = self.drafter.as_mut() {
                d.n_ctx = 0;
            }
        }
        Ok(())
    }

    pub fn reset_all_slots(&mut self) {
        self.slot_seq_len.fill(0);
        self.history.clear();
        self.tree_pending_n = 0;
        if let Some(d) = self.drafter.as_mut() {
            d.n_ctx = 0;
        }
    }

    pub fn truncate(&mut self, len: usize) -> Result<()> {
        if len < self.slot_seq_len[0] {
            self.slot_seq_len[0] = len;
            self.history.truncate(len);
            self.tree_pending_n = 0;
            if let Some(d) = self.drafter.as_mut() {
                d.n_ctx = d.n_ctx.min(len);
            }
        }
        Ok(())
    }

    /// Unified matrix projection dispatcher over raw zero-copy GGUF blocks.
    ///
    /// Automatically groups compatible `Qwen4Quant` matrices (up to 4 matrices, <=2 distinct
    /// quant types) into a single fused kernel dispatch, using:
    /// - `q4q_gemv_multi` for `n_tok == 1` (or when `LOOPY_GLIMMER_METAL_MMA=0`)
    /// - `q4q_mma` (`simdgroup_matrix`, same bits for any `n_tok` at fixed `nsg`) for `n_tok = 2..=32`
    /// - `q4q_mmh` (half-staged `simdgroup_matrix` GEMM) for prefill `n_tok > 32` when supported
    /// Falls back cleanly to `Inkling2Quant` (`IQ2_XXS`, `Q8_0`, `F16`, `NVFP4`).
    fn dispatch_mats(
        q4q: &Qwen4QuantKernels,
        ink2q: &Inkling2QuantKernels,
        cmd: &CommandBatch<'_>,
        mats: &[(&GlimmerMat, BufferView, u32)],
        x: &BufferView,
        xh: Option<&BufferView>,
        x_stride: u32,
        n_tok: u32,
        mat_mode: &str,
        mma_nsg: u32,
    ) -> Result<()> {
        let mut q4_list: Vec<Q4Mat> = Vec::with_capacity(mats.len());
        let mut ink_list: Vec<(&GlimmerMat, BufferView, u32)> = Vec::new();
        for &(m, ref out, stride) in mats {
            if Qwen4QuantKernels::supports(m.ty) && m.cols.is_multiple_of(m.ty.block_elems() as u32) {
                q4_list.push(m.to_q4_mat(out.clone(), stride));
            } else {
                ink_list.push((m, out.clone(), stride));
            }
        }

        let mut xh_converted = false;
        while !q4_list.is_empty() {
            let t0 = q4_list[0].ty;
            let mut t1 = t0;
            let mut group: Vec<Q4Mat> = vec![q4_list[0].clone()];
            let mut taken = vec![false; q4_list.len()];
            taken[0] = true;
            for j in 1..q4_list.len() {
                if group.len() >= 4 {
                    break;
                }
                let tj = q4_list[j].ty;
                if tj == t0 || tj == t1 || t1 == t0 {
                    if t1 == t0 {
                        t1 = tj;
                    }
                    group.push(q4_list[j].clone());
                    taken[j] = true;
                }
            }

            let mmh_min = if mat_mode == "mmh" { 8u32 } else { 32u32 };
            let can_mmh = n_tok >= mmh_min
                && mat_mode != "gemv"
                && mat_mode != "gemm_pf"
                && mat_mode != "mma_f16"
                && xh.is_some()
                && x_stride.is_multiple_of(8)
                && group
                    .iter()
                    .all(|m| Qwen4QuantKernels::mmh_supports(m.ty) && Qwen4QuantKernels::mmh_cols_ok(m.ty, m.cols, 4));

            if n_tok == 1 || mat_mode == "gemv" {
                q4q.gemv_multi(cmd, &group, x, x_stride, n_tok, &Q4Epilogue::None)?;
            } else if can_mmh {
                let xhv = xh.unwrap();
                if !xh_converted {
                    q4q.to_half(cmd, x, xhv, x_stride, n_tok)?;
                    cmd.memory_barrier_buffers();
                    xh_converted = true;
                }
                let use_128 = n_tok >= 96
                    && group.iter().all(|m| Qwen4QuantKernels::mmh_cols_ok(m.ty, m.cols, 8));
                if use_128 {
                    q4q.mmh_multi(cmd, &group, xhv, x_stride, n_tok, 1, 8, 2, None)?;
                } else {
                    q4q.mmh_multi(cmd, &group, xhv, x_stride, n_tok, 1, 4, 1, None)?;
                }
            } else if mat_mode == "gemm_pf" && n_tok >= 8 {
                for m in &group {
                    if n_tok <= 16 {
                        q4q.gemm_batch(cmd, m, x, x_stride, n_tok, &Q4Epilogue::None)?;
                    } else {
                        q4q.gemm_prefill(cmd, m, x, x_stride, n_tok, &Q4Epilogue::None)?;
                    }
                }
            } else if group.iter().all(|m| m.cols.is_multiple_of(256)) {
                let rt = if n_tok <= 8 {
                    1
                } else if n_tok <= 16 {
                    2
                } else if n_tok <= 32 {
                    4
                } else {
                    8
                };
                q4q.mma_multi_tiled(cmd, &group, x, x_stride, n_tok, 2, rt, mma_nsg, true)?;
            } else {
                q4q.gemv_multi(cmd, &group, x, x_stride, n_tok, &Q4Epilogue::None)?;
            }

            q4_list = q4_list
                .into_iter()
                .enumerate()
                .filter_map(|(idx, m)| if taken[idx] { None } else { Some(m) })
                .collect();
        }

        if !ink_list.is_empty() {
            if n_tok >= 16 {
                for (m, out, stride) in &ink_list {
                    let im = m.to_ink2_mat(out.clone(), *stride);
                    ink2q.gemm_prefill(cmd, &im, x, x_stride, n_tok, 0.0)?;
                }
            } else {
                let ims: Vec<_> = ink_list
                    .iter()
                    .map(|(m, out, stride)| m.to_ink2_mat(out.clone(), *stride))
                    .collect();
                ink2q.gemv_multi(cmd, &ims, x, x_stride, n_tok)?;
            }
        }
        Ok(())
    }

    fn write_embeddings_to_buf(
        gguf: &GgufFile,
        embd: &GlimmerMat,
        tokens: &[u32],
        eps: f32,
        dst: &Arc<MetalBuffer>,
    ) -> Result<()> {
        let d = embd.cols as usize;
        let mut raw = vec![0.0f32; d];
        let mut normed = vec![0.0f32; d];
        for (t, &tok) in tokens.iter().enumerate() {
            if tok as usize >= embd.rows as usize {
                return Err(EngineError::InvalidArgument(format!(
                    "token {tok} out of vocab {}",
                    embd.rows
                )));
            }
            embd.dequant_row_host(gguf, tok as usize, &mut raw)?;
            // Muse Glimmer target embeddings pass through a weightless RMSNorm.
            let ss: f32 = raw.iter().map(|&v| v * v).sum();
            let inv = 1.0f32 / (ss / d as f32 + eps).sqrt();
            for (o, &v) in normed.iter_mut().zip(&raw) {
                *o = v * inv;
            }
            dst.write_slice(t * d * 4, &normed);
        }
        Ok(())
    }

    /// Runs one forward pass (`n <= max_tok`) of the target model in a single Metal command buffer.
    /// - `mode == 0`: contiguous pass on `slot` starting at `slot_seq_len[slot]`
    /// - `mode == 1`: multi-user batch pass (`slots.len() == tokens.len()`)
    /// - `mode == 2`: tree pass on slot 0 (`meta` already filled with depths and ancestor matrix)
    fn run_target_pass(
        &mut self,
        tokens: &[u32],
        slot: usize,
        mode: u32,
        head: HeadMode,
        max_keys_hint: u32,
        capture_taps: bool,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let n = tokens.len();
        let cfg = self.weights.config().clone();
        let d = cfg.hidden_size as u32;
        let q_dim = cfg.q_dim() as u32;
        let kv_dim = cfg.kv_dim() as u32;
        let ff = cfg.ff_dim as u32;
        let vocab = cfg.vocab_size as u32;
        let n_u32 = n as u32;
        let pos0 = self.slot_seq_len[slot] as u32;
        let act_q = act_code(self.opts.act);

        Self::write_embeddings_to_buf(
            self.weights.gguf(),
            &self.weights.token_embd,
            tokens,
            cfg.rms_norm_eps,
            &self.scratch.x,
        )?;

        let cmd = CommandBatch::begin(self.weights.device(), self.weights.residency(), Some("glm_fwd"))?;
        let x_v = full_view(&self.scratch.x);
        let h_v = full_view(&self.scratch.h);
        let q_v = full_view(&self.scratch.q);
        let k_v = full_view(&self.scratch.k);
        let v_v = full_view(&self.scratch.v);
        let gate_v = full_view(&self.scratch.gate);
        let attn_out_v = full_view(&self.scratch.attn_out);
        let attn_part_v = full_view(&self.scratch.attn_part);
        let y_o_v = full_view(&self.scratch.y_o);
        let ff_gate_v = full_view(&self.scratch.ff_gate);
        let ff_up_v = full_view(&self.scratch.ff_up);
        let ff_mid_v = full_view(&self.scratch.ff_mid);
        let xh_v = full_view(&self.scratch.xh);
        let meta_v = full_view(&self.scratch.meta);
        let rope_v = full_view(&self.scratch.rope_freq);
        let taps_v = full_view(&self.scratch.taps);

        let n_splits = GlimmerOps::choose_splits(max_keys_hint.max(1), n_u32, cfg.n_heads as u32);
        let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let n_taps = self.tap_layers.len() as u32;

        for il in 0..cfg.n_layers {
            if capture_taps {
                if let Some(ti) = self.tap_layers.iter().position(|&t| t == il) {
                    self.ops.copy_tap(
                        &cmd,
                        &x_v,
                        &taps_v,
                        GlmCopyTapParams {
                            n_tok: n_u32,
                            d,
                            src_stride: d,
                            tap_idx: ti as u32,
                            n_taps,
                            ..Default::default()
                        },
                    )?;
                }
            }

            let layer = &self.weights.layers[il];
            let is_swa = u32::from(cfg.layer_is_swa[il]);

            // 1. Attention pre-norm (+ optional Int8/Int16 fake-quant)
            self.ops.rms_norm(
                &cmd,
                &x_v,
                &layer.attn_norm,
                &h_v,
                GlmRmsParams {
                    n_tok: n_u32,
                    d,
                    x_stride: d,
                    out_stride: d,
                    act_quant: act_q,
                    eps: cfg.rms_norm_eps,
                    ..Default::default()
                },
            )?;
            cmd.memory_barrier_buffers();

            // 2. Q, K, V, Gate projections
            Self::dispatch_mats(
                &self.q4q,
                &self.ink2q,
                &cmd,
                &[
                    (&layer.wq, q_v.clone(), q_dim),
                    (&layer.wk, k_v.clone(), kv_dim),
                    (&layer.wv, v_v.clone(), kv_dim),
                    (&layer.w_gate, gate_v.clone(), q_dim),
                ],
                &h_v,
                Some(&xh_v),
                d,
                n_u32,
                &self.mat_mode,
                self.mma_nsg,
            )?;
            cmd.memory_barrier_buffers();

            // 3. Per-head Q/K norm + interleaved RoPE (SWA only) + KV cache write
            let kv_k_v = full_view(&self.scratch.kv_k[il]);
            let kv_v_v = full_view(&self.scratch.kv_v[il]);
            let node_k_v = full_view(&self.scratch.node_k[il]);
            let node_v_v = full_view(&self.scratch.node_v[il]);
            self.ops.qk_norm_rope_kv(
                &cmd,
                &q_v,
                &k_v,
                &v_v,
                &layer.q_norm,
                &layer.k_norm,
                &rope_v,
                &kv_k_v,
                &kv_v_v,
                &node_k_v,
                &node_v_v,
                &meta_v,
                GlmQkRopeKvParams {
                    n_tok: n_u32,
                    n_heads: cfg.n_heads as u32,
                    n_kv_heads: cfg.n_kv_heads as u32,
                    hd: cfg.head_dim as u32,
                    rope_dim: cfg.rope_dim as u32,
                    q_stride: q_dim,
                    k_stride: kv_dim,
                    v_stride: kv_dim,
                    kv_dim,
                    kv_slot_stride: self.scratch.kv_slot_stride,
                    pos0,
                    slot0: slot as u32,
                    mode,
                    is_swa,
                    eps: cfg.rms_norm_eps,
                    ..Default::default()
                },
            )?;
            cmd.memory_barrier_buffers();

            // 4. Causal GQA attention + fused sigmoid(gate) epilogue
            self.ops.attn_gated(
                &cmd,
                &q_v,
                &kv_k_v,
                &kv_v_v,
                &node_k_v,
                &node_v_v,
                &meta_v,
                &attn_part_v,
                &gate_v,
                &attn_out_v,
                GlmAttnParams {
                    n_tok: n_u32,
                    n_heads: cfg.n_heads as u32,
                    n_kv_heads: cfg.n_kv_heads as u32,
                    hd: cfg.head_dim as u32,
                    q_stride: q_dim,
                    gate_stride: q_dim,
                    out_stride: q_dim,
                    kv_dim,
                    kv_slot_stride: self.scratch.kv_slot_stride,
                    pos0,
                    slot0: slot as u32,
                    sliding_window: cfg.sliding_window as u32,
                    is_swa,
                    mode,
                    n_splits,
                    scale: attn_scale,
                },
            )?;
            if act_q != 0 {
                cmd.memory_barrier_buffers();
                self.ops.fake_quant(
                    &cmd,
                    &attn_out_v,
                    GlmRmsParams {
                        n_tok: n_u32,
                        d: q_dim,
                        x_stride: q_dim,
                        out_stride: q_dim,
                        act_quant: act_q,
                        ..Default::default()
                    },
                )?;
            }
            cmd.memory_barrier_buffers();

            // 5. Output projection + fused post-attention norm & residual add
            Self::dispatch_mats(
                &self.q4q,
                &self.ink2q,
                &cmd,
                &[(&layer.wo, y_o_v.clone(), d)],
                &attn_out_v,
                Some(&xh_v),
                q_dim,
                n_u32,
                &self.mat_mode,
                self.mma_nsg,
            )?;
            cmd.memory_barrier_buffers();

            self.ops.post_norm_res(
                &cmd,
                &x_v,
                &y_o_v,
                &layer.post_attn_norm,
                GlmPostNormResParams {
                    n_tok: n_u32,
                    d,
                    x_stride: d,
                    y_stride: d,
                    eps: GLIMMER_POST_NORM_EPS,
                    ..Default::default()
                },
            )?;
            cmd.memory_barrier_buffers();

            // 6. FFN pre-norm + fused Gate & Up projection
            self.ops.rms_norm(
                &cmd,
                &x_v,
                &layer.ffn_norm,
                &h_v,
                GlmRmsParams {
                    n_tok: n_u32,
                    d,
                    x_stride: d,
                    out_stride: d,
                    act_quant: act_q,
                    eps: cfg.rms_norm_eps,
                    ..Default::default()
                },
            )?;
            cmd.memory_barrier_buffers();

            Self::dispatch_mats(
                &self.q4q,
                &self.ink2q,
                &cmd,
                &[
                    (&layer.ffn_gate, ff_gate_v.clone(), ff),
                    (&layer.ffn_up, ff_up_v.clone(), ff),
                ],
                &h_v,
                Some(&xh_v),
                d,
                n_u32,
                &self.mat_mode,
                self.mma_nsg,
            )?;
            cmd.memory_barrier_buffers();

            // 7. SwiGLU (+ optional fake-quant) + Down projection + fused post-FFN norm & residual add
            self.ops.swiglu(
                &cmd,
                &ff_gate_v,
                &ff_up_v,
                &ff_mid_v,
                GlmSwigluParams {
                    n_tok: n_u32,
                    ff,
                    gate_stride: ff,
                    up_stride: ff,
                    out_stride: ff,
                    act_quant: act_q,
                    ..Default::default()
                },
            )?;
            cmd.memory_barrier_buffers();

            Self::dispatch_mats(
                &self.q4q,
                &self.ink2q,
                &cmd,
                &[(&layer.ffn_down, y_o_v.clone(), d)],
                &ff_mid_v,
                Some(&xh_v),
                ff,
                n_u32,
                &self.mat_mode,
                self.mma_nsg,
            )?;
            cmd.memory_barrier_buffers();

            self.ops.post_norm_res(
                &cmd,
                &x_v,
                &y_o_v,
                &layer.post_ffw_norm,
                GlmPostNormResParams {
                    n_tok: n_u32,
                    d,
                    x_stride: d,
                    y_stride: d,
                    eps: GLIMMER_POST_NORM_EPS,
                    ..Default::default()
                },
            )?;
            cmd.memory_barrier_buffers();
        }

        // Optional post-last-layer tap (if target_layers includes n_layers).
        if capture_taps {
            if let Some(ti) = self.tap_layers.iter().position(|&t| t == cfg.n_layers) {
                self.ops.copy_tap(
                    &cmd,
                    &x_v,
                    &taps_v,
                    GlmCopyTapParams {
                        n_tok: n_u32,
                        d,
                        src_stride: d,
                        tap_idx: ti as u32,
                        n_taps,
                        ..Default::default()
                    },
                )?;
                cmd.memory_barrier_buffers();
            }
        }

        let hn = match head {
            HeadMode::None => 0usize,
            HeadMode::Last => 1usize,
            HeadMode::All => n,
        };
        if hn > self.scratch.max_head_tok {
            return Err(EngineError::InvalidArgument(format!(
                "head tokens {hn} > max_head_tok {}",
                self.scratch.max_head_tok
            )));
        }

        if hn > 0 {
            let x_head = if head == HeadMode::Last {
                sub_view(&self.scratch.x, (n - 1) * (d as usize) * 4, (d as usize) * 4)
            } else {
                x_v.clone()
            };
            self.ops.rms_norm(
                &cmd,
                &x_head,
                &self.weights.output_norm,
                &h_v,
                GlmRmsParams {
                    n_tok: hn as u32,
                    d,
                    x_stride: d,
                    out_stride: d,
                    act_quant: act_q,
                    eps: cfg.rms_norm_eps,
                    ..Default::default()
                },
            )?;
            cmd.memory_barrier_buffers();

            let logits_v = full_view(&self.scratch.logits);
            Self::dispatch_mats(
                &self.q4q,
                &self.ink2q,
                &cmd,
                &[(&self.weights.output, logits_v.clone(), vocab)],
                &h_v,
                Some(&xh_v),
                d,
                hn as u32,
                &self.mat_mode,
                self.mma_nsg,
            )?;
            cmd.memory_barrier_buffers();

            self.ops.argmax(
                &cmd,
                &logits_v,
                &full_view(&self.scratch.part_tok),
                &full_view(&self.scratch.part_val),
                &full_view(&self.scratch.out_tok),
                &full_view(&self.scratch.out_val),
                GlmArgmaxParams {
                    n_tok: hn as u32,
                    vocab,
                    stride: vocab,
                    n_tg: GLM_METAL_ARGMAX_TGS,
                    logit_scale: cfg.logit_scale,
                    softcap: cfg.final_logit_softcap,
                    ..Default::default()
                },
            )?;
        }

        cmd.commit_and_wait()?;

        if hn == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let ot = self.scratch.out_tok.read_vec::<u32>(hn);
        let ov = self.scratch.out_val.read_vec::<f32>(hn);
        Ok((ot, ov))
    }

    /// Forward `tokens` into slot `slot` (contiguous, advancing `slot_seq_len[slot]`).
    pub fn forward_slot(&mut self, slot: usize, tokens: &[u32], head: HeadMode) -> Result<(Vec<u32>, Vec<f32>)> {
        if slot >= self.max_batch || tokens.is_empty() || tokens.len() > self.opts.max_tok {
            return Err(EngineError::InvalidArgument(format!(
                "forward_slot: slot={slot}, len={}, max_tok={}",
                tokens.len(),
                self.opts.max_tok
            )));
        }
        if self.slot_seq_len[slot] + tokens.len() > self.opts.ctx_len {
            return Err(EngineError::InvalidArgument(format!(
                "context length exceeded: pos={} > ctx_len={}",
                self.slot_seq_len[slot] + tokens.len(),
                self.opts.ctx_len
            )));
        }
        let max_k = (self.slot_seq_len[slot] + tokens.len()) as u32;
        let capture_taps = slot == 0 && !self.tap_layers.is_empty();
        let res = self.run_target_pass(tokens, slot, 0, head, max_k, capture_taps)?;
        self.slot_seq_len[slot] += tokens.len();
        if slot == 0 {
            self.history.extend_from_slice(tokens);
            self.tree_pending_n = 0;
        }
        Ok(res)
    }

    /// Forward a tree pass (`tokens.len() <= GLM_MAX_TREE`) on slot 0 without committing KV yet.
    pub fn forward_tree(&mut self, tokens: &[u32], parents: &[u8]) -> Result<(Vec<u32>, Vec<f32>)> {
        let n = tokens.len();
        if n == 0 || n > GLM_MAX_TREE || parents.len() != n {
            return Err(EngineError::InvalidArgument(format!(
                "forward_tree: n={n}, parents={}",
                parents.len()
            )));
        }
        let mut depth = vec![0u8; n];
        let mut anc = vec![0u32; 64 * GLM_METAL_TREE_DEPTH];
        let mut max_d = 0usize;
        anc[0] = 0;
        for i in 1..n {
            let p = parents[i] as usize;
            if p >= i {
                return Err(EngineError::InvalidArgument(format!(
                    "forward_tree: invalid parent {p} for node {i}"
                )));
            }
            let d = depth[p] as usize + 1;
            if d >= GLM_METAL_TREE_DEPTH {
                return Err(EngineError::InvalidArgument(format!(
                    "forward_tree: depth {d} >= {GLM_METAL_TREE_DEPTH}"
                )));
            }
            depth[i] = d as u8;
            for j in 0..d {
                anc[i * GLM_METAL_TREE_DEPTH + j] = anc[p * GLM_METAL_TREE_DEPTH + j];
            }
            anc[i * GLM_METAL_TREE_DEPTH + d] = i as u32;
            max_d = max_d.max(d);
        }
        if self.slot_seq_len[0] + max_d + 1 > self.opts.ctx_len {
            return Err(EngineError::InvalidArgument(format!(
                "context length exceeded: pos={} > ctx_len={}",
                self.slot_seq_len[0] + max_d + 1,
                self.opts.ctx_len
            )));
        }

        let depth_u32: Vec<u32> = depth.iter().map(|&d| d as u32).collect();
        self.scratch.meta.write_slice(0, &depth_u32);
        self.scratch.meta.write_slice(64 * 4, &anc[..n * GLM_METAL_TREE_DEPTH]);

        let max_k = (self.slot_seq_len[0] + max_d + 1) as u32;
        let capture_taps = !self.tap_layers.is_empty();
        let res = self.run_target_pass(tokens, 0, 2, HeadMode::All, max_k, capture_taps)?;
        self.tree_pending_n = n;
        self.tree_parents = parents.to_vec();
        self.tree_depth = depth;
        Ok(res)
    }

    /// Commits the accepted tree path (`keep` node indices, root first) into slot 0 KV cache.
    pub fn tree_commit(&mut self, keep: &[u32], accepted_tokens: &[u32]) -> Result<()> {
        if self.tree_pending_n == 0 || keep.is_empty() || keep.len() != accepted_tokens.len() {
            return Err(EngineError::InvalidArgument("tree_commit: invalid keep slice".into()));
        }
        let n_keep = keep.len();
        let pos0 = self.slot_seq_len[0] as u32;
        let kv_dim = self.weights.config().kv_dim() as u32;
        self.scratch.keep.write_slice(0, keep);

        let cmd = CommandBatch::begin(self.weights.device(), self.weights.residency(), Some("glm_tree_commit"))?;
        let keep_v = full_view(&self.scratch.keep);
        for il in 0..self.weights.config().n_layers {
            self.ops.tree_commit(
                &cmd,
                &full_view(&self.scratch.node_k[il]),
                &full_view(&self.scratch.node_v[il]),
                &full_view(&self.scratch.kv_k[il]),
                &full_view(&self.scratch.kv_v[il]),
                &keep_v,
                GlmTreeCommitParams {
                    n_keep: n_keep as u32,
                    kv_dim,
                    pos0,
                    _pad0: 0,
                },
            )?;
        }
        cmd.commit_and_wait()?;

        self.slot_seq_len[0] += n_keep;
        self.history.extend_from_slice(accepted_tokens);
        self.tree_pending_n = 0;

        // Also inject accepted taps into DFlash-2 drafter if attached!
        if self.drafter.is_some() {
            self.inject_drafter_selected(keep, pos0 as usize)?;
        }
        Ok(())
    }

    /// Multi-user batched decode step: advances each `(slot, token)` pair by 1 token in one pass.
    pub fn step_batch(&mut self, slot_tokens: &[(usize, u32)]) -> Result<Vec<(usize, u32)>> {
        let n = slot_tokens.len();
        if n == 0 || n > self.max_batch {
            return Err(EngineError::InvalidArgument(format!(
                "step_batch: n={n}, max_batch={}",
                self.max_batch
            )));
        }
        if n == 1 {
            let (sl, tok) = slot_tokens[0];
            let (ot, _) = self.forward_slot(sl, &[tok], HeadMode::All)?;
            return Ok(vec![(sl, ot[0])]);
        }
        let mut seen = 0u64;
        let mut max_k = 0usize;
        let mut slots_u32 = vec![0u32; n];
        let mut pos_u32 = vec![0u32; n];
        let mut toks = Vec::with_capacity(n);
        for (i, &(sl, tok)) in slot_tokens.iter().enumerate() {
            if sl >= self.max_batch || (seen & (1u64 << sl)) != 0 {
                return Err(EngineError::InvalidArgument(format!(
                    "step_batch: invalid or duplicate slot {sl}"
                )));
            }
            seen |= 1u64 << sl;
            let pos = self.slot_seq_len[sl];
            if pos + 1 > self.opts.ctx_len {
                return Err(EngineError::InvalidArgument(format!(
                    "context length exceeded: pos={} > ctx_len={}",
                    pos + 1,
                    self.opts.ctx_len
                )));
            }
            slots_u32[i] = sl as u32;
            pos_u32[i] = pos as u32;
            toks.push(tok);
            max_k = max_k.max(pos + 1);
        }
        self.scratch.meta.write_slice(0, &slots_u32);
        self.scratch.meta.write_slice(64 * 4, &pos_u32);

        let (ot, _) = self.run_target_pass(&toks, 0, 1, HeadMode::All, max_k as u32, false)?;
        let mut out = Vec::with_capacity(n);
        for (i, &(sl, _)) in slot_tokens.iter().enumerate() {
            self.slot_seq_len[sl] += 1;
            out.push((sl, ot[i]));
        }
        Ok(out)
    }

    /// Prefill a prompt into `slot`, returning the first predicted token.
    pub fn prefill_slot(&mut self, slot: usize, prompt: &[u32]) -> Result<u32> {
        if prompt.is_empty() {
            return Err(EngineError::InvalidArgument("prefill_slot: empty prompt".into()));
        }
        let chunk = self.opts.max_tok;
        let mut offset = 0usize;
        let mut last_tok = 0u32;
        while offset < prompt.len() {
            let end = (offset + chunk).min(prompt.len());
            let is_last = end == prompt.len();
            let head = if is_last { HeadMode::Last } else { HeadMode::None };
            let pos_before = self.slot_seq_len[slot];
            let (ot, _) = self.forward_slot(slot, &prompt[offset..end], head)?;
            if slot == 0 && self.drafter.is_some() {
                self.inject_drafter_contiguous(end - offset, pos_before)?;
            }
            if is_last {
                last_tok = ot[0];
            }
            offset = end;
        }
        Ok(last_tok)
    }

    pub fn prefill(&mut self, prompt: &[u32]) -> Result<u32> {
        self.prefill_slot(0, prompt)
    }

    /// Injects `n` contiguous tap vectors from `self.scratch.taps[0..n]` into the DFlash-2 KV cache at `pos0`.
    fn inject_drafter_contiguous(&mut self, n: usize, pos0: usize) -> Result<()> {
        let Some(dfl) = self.drafter.as_mut() else {
            return Ok(());
        };
        if n == 0 || pos0 + n > dfl.ctx_cap {
            return Ok(());
        }
        let dcfg = dfl.weights.config().clone();
        let d = dcfg.hidden_size as u32;
        let fc_in = dcfg.fc_in() as u32;
        let kv_dim = dcfg.kv_dim() as u32;
        let n_u32 = n as u32;
        let act_q = act_code(self.opts.drafter_act);

        let cmd = CommandBatch::begin(self.weights.device(), self.weights.residency(), Some("dfl_inject"))?;
        let taps_v = full_view(&self.scratch.taps);
        let fused_v = full_view(&dfl.fused);
        let h_v = full_view(&self.scratch.h);
        let k_v = full_view(&dfl.inj_k);
        let v_v = full_view(&dfl.inj_v);
        let rope_v = full_view(&dfl.rope_freq);

        // fc: [n][fc_in] -> [n][d]
        Self::dispatch_mats(
            &self.q4q,
            &self.ink2q,
            &cmd,
            &[(&dfl.weights.fc, h_v.clone(), d)],
            &taps_v,
            None,
            fc_in,
            n_u32,
            &self.mat_mode,
            self.mma_nsg,
        )?;
        cmd.memory_barrier_buffers();

        // enc_norm: [n][d] -> fused[n][d]
        self.ops.rms_norm(
            &cmd,
            &h_v,
            &dfl.weights.enc_norm,
            &fused_v,
            GlmRmsParams {
                n_tok: n_u32,
                d,
                x_stride: d,
                out_stride: d,
                act_quant: act_q,
                eps: dcfg.rms_norm_eps,
                ..Default::default()
            },
        )?;
        cmd.memory_barrier_buffers();

        for il in 0..dcfg.n_layers {
            let dl = &dfl.weights.layers[il];
            Self::dispatch_mats(
                &self.q4q,
                &self.ink2q,
                &cmd,
                &[(&dl.wk, k_v.clone(), kv_dim), (&dl.wv, v_v.clone(), kv_dim)],
                &fused_v,
                None,
                d,
                n_u32,
                &self.mat_mode,
                self.mma_nsg,
            )?;
            cmd.memory_barrier_buffers();

            dfl.dfl_ops.qk_norm_rope_neox(
                &cmd,
                &k_v,
                &k_v,
                &v_v,
                &dl.k_norm,
                &dl.k_norm,
                &rope_v,
                &full_view(&dfl.ctx_k[il]),
                &full_view(&dfl.ctx_v[il]),
                DflQkRopeParams {
                    n_tok: n_u32,
                    n_heads: dcfg.n_heads as u32,
                    n_kv_heads: dcfg.n_kv_heads as u32,
                    hd: dcfg.head_dim as u32,
                    rope_dim: dcfg.rope_dim as u32,
                    pos0: pos0 as u32,
                    kv_dim,
                    inject_mode: 1,
                    eps: dcfg.rms_norm_eps,
                    ..Default::default()
                },
            )?;
            cmd.memory_barrier_buffers();
        }

        cmd.commit_and_wait()?;
        dfl.n_ctx = pos0 + n;
        Ok(())
    }

    /// Gathers accepted tree node taps into contiguous rows 0..keep.len() and injects into drafter.
    fn inject_drafter_selected(&mut self, keep: &[u32], pos0: usize) -> Result<()> {
        let Some(dfl) = self.drafter.as_mut() else {
            return Ok(());
        };
        let n_keep = keep.len();
        if n_keep == 0 || pos0 + n_keep > dfl.ctx_cap {
            return Ok(());
        }
        // If keep is already [0, 1, ..., n_keep-1], no gather needed!
        let contiguous = keep.iter().enumerate().all(|(i, &k)| k as usize == i);
        if contiguous {
            return self.inject_drafter_contiguous(n_keep, pos0);
        }
        // Gather selected tap rows via blit into a temporary contiguous region (or host copy).
        // `self.scratch.taps` is private; blit row by row into `dfl.fused`? No, fc_in = n_taps * d.
        // Allocate a tiny transient shared or blit into a scratch slice of `taps` after `tree_pending_n`!
        let row_bytes = dfl.weights.config().fc_in() * 4;
        let tmp = self.weights.device().alloc_private(n_keep * row_bytes, Some("dfl_tap_gather"))?;
        {
            let cmd = CommandBatch::begin(self.weights.device(), self.weights.residency(), Some("dfl_tap_gather"))?;
            // Wait: CommandBatch wraps a compute encoder; copy via `glm_copy_tap` or blit?
            // Use `glm_copy_tap` per node (n_keep <= 16, each row is ~80 KB -> ~2 µs total!).
            let d = self.weights.config().hidden_size as u32;
            let n_taps = self.tap_layers.len() as u32;
            let fc_in_bytes = (n_taps as usize) * (d as usize) * 4;
            for (dst_i, &src_node) in keep.iter().enumerate() {
                for ti in 0..n_taps {
                    let src_v = sub_view(
                        &self.scratch.taps,
                        (src_node as usize) * fc_in_bytes + (ti as usize) * (d as usize) * 4,
                        (d as usize) * 4,
                    );
                    let dst_v = sub_view(&tmp, dst_i * fc_in_bytes, fc_in_bytes);
                    self.ops.copy_tap(
                        &cmd,
                        &src_v,
                        &dst_v,
                        GlmCopyTapParams {
                            n_tok: 1,
                            d,
                            src_stride: d,
                            tap_idx: ti,
                            n_taps,
                            ..Default::default()
                        },
                    )?;
                }
            }
            cmd.commit_and_wait()?;
        }
        // Temporarily swap taps buffer, inject, swap back.
        let orig = std::mem::replace(&mut self.scratch.taps, tmp);
        let res = self.inject_drafter_contiguous(n_keep, pos0);
        self.scratch.taps = orig;
        res
    }

    /// Runs one DFlash-2 draft block pass (`[anchor, <mask> * (n_block - 1)]`), returning
    /// `(candidates, unary, scores)` matching `CpuDFlash2Drafter::block` layout:
    /// - `candidates`: `[n_slots * top_k]` (for slots `1..n_block`)
    /// - `unary`: `[n_slots * top_k]`
    /// - `scores`: `[n_slots * top_k * top_k]` (`scores[slot * k * k + ci + k * j]`)
    pub fn draft_lattice(
        &mut self,
        anchor: u32,
        n_block: usize,
    ) -> Result<(Vec<u32>, Vec<f32>, Vec<f32>, usize)> {
        let dfl = self
            .drafter
            .as_ref()
            .ok_or_else(|| EngineError::Unsupported("no DFlash-2 drafter loaded".into()))?;
        let dcfg = dfl.weights.config().clone();
        let n_block = n_block.clamp(2, dcfg.block_size);
        let n_slots = n_block - 1;
        let top_k = dcfg.selector_top_k;
        let rank = dcfg.selector_rank;
        let d = dcfg.hidden_size as u32;
        let q_dim = dcfg.q_dim() as u32;
        let kv_dim = dcfg.kv_dim() as u32;
        let ff = dcfg.ff_dim as u32;
        let vocab = self.weights.config().vocab_size as u32;
        let nb_u32 = n_block as u32;
        let act_q = act_code(self.opts.drafter_act);

        // Write [anchor, mask, mask, ...] embeddings into shared dfl.x
        {
            let du = d as usize;
            let mut anchor_row = vec![0.0f32; du];
            self.weights.token_embd.dequant_row_host(
                self.weights.gguf(),
                anchor as usize,
                &mut anchor_row,
            )?;
            dfl.x.write_slice(0, &anchor_row);
            for s in 1..n_block {
                dfl.x.write_slice(s * du * 4, &dfl.mask_embd);
            }
        }

        let cmd = CommandBatch::begin(self.weights.device(), self.weights.residency(), Some("dfl_draft"))?;
        let x_v = full_view(&dfl.x);
        let h_v = full_view(&dfl.h);
        let dyn_v = full_view(&dfl.dyn_w);
        let conv_in_v = full_view(&dfl.conv_in);
        let q_v = full_view(&dfl.q);
        let k_v = full_view(&dfl.k);
        let v_v = full_view(&dfl.v);
        let attn_part_v = full_view(&dfl.attn_part);
        let attn_out_v = full_view(&dfl.attn_out);
        let y_o_v = full_view(&dfl.y_o);
        let ff_gate_v = full_view(&dfl.ff_gate);
        let ff_up_v = full_view(&dfl.ff_up);
        let ff_mid_v = full_view(&dfl.ff_mid);
        let rope_v = full_view(&dfl.rope_freq);
        let hidden_v = full_view(&dfl.hidden);
        let xh_v = full_view(&self.scratch.xh);

        let n_ctx = dfl.n_ctx as u32;
        let total_keys = n_ctx + nb_u32;
        let n_splits = GlimmerOps::choose_splits(total_keys.max(1), nb_u32, dcfg.n_heads as u32)
            .min(DFL_METAL_MAX_SPLITS);
        let attn_scale = 1.0f32 / (dcfg.head_dim as f32).sqrt();
        let conv_groups = dcfg.conv_groups() as u32;
        let conv_proj_dim = dcfg.conv_proj_dim() as u32;

        for il in 0..dcfg.n_layers {
            let dl = &dfl.weights.layers[il];
            let is_swa = u32::from(dcfg.sliding_window > 0 && dcfg.layer_is_swa[il]);

            // 1. Attn RMSNorm + dyn conv proj + conv side 0
            self.ops.rms_norm(
                &cmd,
                &x_v,
                &dl.attn_norm,
                &h_v,
                GlmRmsParams {
                    n_tok: nb_u32,
                    d,
                    x_stride: d,
                    out_stride: d,
                    act_quant: 0,
                    eps: dcfg.rms_norm_eps,
                    ..Default::default()
                },
            )?;
            cmd.memory_barrier_buffers();

            Self::dispatch_mats(
                &self.q4q,
                &self.ink2q,
                &cmd,
                &[(&dl.attn_conv_proj, dyn_v.clone(), conv_proj_dim)],
                &h_v,
                None,
                d,
                nb_u32,
                &self.mat_mode,
                self.mma_nsg,
            )?;
            cmd.memory_barrier_buffers();

            dfl.dfl_ops.conv_side(
                &cmd,
                &h_v,
                &dyn_v,
                &dl.attn_conv_base,
                &x_v,
                &conv_in_v,
                DflConvParams {
                    n_block: nb_u32,
                    d,
                    kernel_sz: dcfg.conv_kernel as u32,
                    groups: conv_groups,
                    group_size: dcfg.conv_group_size as u32,
                    side: 0,
                    add_res: 0,
                    _pad0: 0,
                },
            )?;
            if act_q != 0 {
                cmd.memory_barrier_buffers();
                self.ops.fake_quant(
                    &cmd,
                    &conv_in_v,
                    GlmRmsParams {
                        n_tok: nb_u32,
                        d,
                        x_stride: d,
                        out_stride: d,
                        act_quant: act_q,
                        ..Default::default()
                    },
                )?;
            }
            cmd.memory_barrier_buffers();

            // 2. Q, K, V + QK norm + NeoX RoPE
            Self::dispatch_mats(
                &self.q4q,
                &self.ink2q,
                &cmd,
                &[
                    (&dl.wq, q_v.clone(), q_dim),
                    (&dl.wk, k_v.clone(), kv_dim),
                    (&dl.wv, v_v.clone(), kv_dim),
                ],
                &conv_in_v,
                Some(&xh_v),
                d,
                nb_u32,
                &self.mat_mode,
                self.mma_nsg,
            )?;
            cmd.memory_barrier_buffers();

            dfl.dfl_ops.qk_norm_rope_neox(
                &cmd,
                &q_v,
                &k_v,
                &v_v,
                &dl.q_norm,
                &dl.k_norm,
                &rope_v,
                &full_view(&dfl.ctx_k[il]),
                &full_view(&dfl.ctx_v[il]),
                DflQkRopeParams {
                    n_tok: nb_u32,
                    n_heads: dcfg.n_heads as u32,
                    n_kv_heads: dcfg.n_kv_heads as u32,
                    hd: dcfg.head_dim as u32,
                    rope_dim: dcfg.rope_dim as u32,
                    pos0: n_ctx,
                    kv_dim,
                    inject_mode: 0,
                    eps: dcfg.rms_norm_eps,
                    ..Default::default()
                },
            )?;
            cmd.memory_barrier_buffers();

            // 3. Non-causal block attention over [ctx_k/v || blk_k/v]
            dfl.dfl_ops.block_attn(
                &cmd,
                &q_v,
                &full_view(&dfl.ctx_k[il]),
                &full_view(&dfl.ctx_v[il]),
                &k_v,
                &v_v,
                &attn_part_v,
                &attn_out_v,
                DflBlockAttnParams {
                    n_ctx,
                    n_block: nb_u32,
                    n_heads: dcfg.n_heads as u32,
                    n_kv_heads: dcfg.n_kv_heads as u32,
                    hd: dcfg.head_dim as u32,
                    kv_dim,
                    sliding_window: dcfg.sliding_window as u32,
                    is_swa,
                    n_splits,
                    scale: attn_scale,
                    ..Default::default()
                },
            )?;
            if act_q != 0 {
                cmd.memory_barrier_buffers();
                self.ops.fake_quant(
                    &cmd,
                    &attn_out_v,
                    GlmRmsParams {
                        n_tok: nb_u32,
                        d: q_dim,
                        x_stride: q_dim,
                        out_stride: q_dim,
                        act_quant: act_q,
                        ..Default::default()
                    },
                )?;
            }
            cmd.memory_barrier_buffers();

            // 4. Attn output proj + conv side 1 + residual add (writes into x_v via y_o -> conv_in -> swap? Write into h_v then copy or add_res into x_v!)
            Self::dispatch_mats(
                &self.q4q,
                &self.ink2q,
                &cmd,
                &[(&dl.wo, y_o_v.clone(), d)],
                &attn_out_v,
                Some(&xh_v),
                q_dim,
                nb_u32,
                &self.mat_mode,
                self.mma_nsg,
            )?;
            cmd.memory_barrier_buffers();

            // Write f = x + conv_side1(y_o) into `conv_in_v` (distinct from `x_v` and `y_o_v`)!
            dfl.dfl_ops.conv_side(
                &cmd,
                &y_o_v,
                &dyn_v,
                &dl.attn_conv_base,
                &x_v,
                &conv_in_v,
                DflConvParams {
                    n_block: nb_u32,
                    d,
                    kernel_sz: dcfg.conv_kernel as u32,
                    groups: conv_groups,
                    group_size: dcfg.conv_group_size as u32,
                    side: 1,
                    add_res: 1,
                    _pad0: 0,
                },
            )?;
            cmd.memory_barrier_buffers();

            // 5. FFN RMSNorm on `conv_in_v` (= f) + dyn conv proj + conv side 0 (writes into `y_o_v`)
            self.ops.rms_norm(
                &cmd,
                &conv_in_v,
                &dl.ffn_norm,
                &h_v,
                GlmRmsParams {
                    n_tok: nb_u32,
                    d,
                    x_stride: d,
                    out_stride: d,
                    act_quant: 0,
                    eps: dcfg.rms_norm_eps,
                    ..Default::default()
                },
            )?;
            cmd.memory_barrier_buffers();

            Self::dispatch_mats(
                &self.q4q,
                &self.ink2q,
                &cmd,
                &[(&dl.ffn_conv_proj, dyn_v.clone(), conv_proj_dim)],
                &h_v,
                None,
                d,
                nb_u32,
                &self.mat_mode,
                self.mma_nsg,
            )?;
            cmd.memory_barrier_buffers();

            dfl.dfl_ops.conv_side(
                &cmd,
                &h_v,
                &dyn_v,
                &dl.ffn_conv_base,
                &conv_in_v,
                &y_o_v,
                DflConvParams {
                    n_block: nb_u32,
                    d,
                    kernel_sz: dcfg.conv_kernel as u32,
                    groups: conv_groups,
                    group_size: dcfg.conv_group_size as u32,
                    side: 0,
                    add_res: 0,
                    _pad0: 0,
                },
            )?;
            if act_q != 0 {
                cmd.memory_barrier_buffers();
                self.ops.fake_quant(
                    &cmd,
                    &y_o_v,
                    GlmRmsParams {
                        n_tok: nb_u32,
                        d,
                        x_stride: d,
                        out_stride: d,
                        act_quant: act_q,
                        ..Default::default()
                    },
                )?;
            }
            cmd.memory_barrier_buffers();

            // 6. Gate + Up + SwiGLU + Down -> h_v
            Self::dispatch_mats(
                &self.q4q,
                &self.ink2q,
                &cmd,
                &[
                    (&dl.gate, ff_gate_v.clone(), ff),
                    (&dl.up, ff_up_v.clone(), ff),
                ],
                &y_o_v,
                Some(&xh_v),
                d,
                nb_u32,
                &self.mat_mode,
                self.mma_nsg,
            )?;
            cmd.memory_barrier_buffers();

            self.ops.swiglu(
                &cmd,
                &ff_gate_v,
                &ff_up_v,
                &ff_mid_v,
                GlmSwigluParams {
                    n_tok: nb_u32,
                    ff,
                    gate_stride: ff,
                    up_stride: ff,
                    out_stride: ff,
                    act_quant: act_q,
                    ..Default::default()
                },
            )?;
            cmd.memory_barrier_buffers();

            Self::dispatch_mats(
                &self.q4q,
                &self.ink2q,
                &cmd,
                &[(&dl.down, h_v.clone(), d)],
                &ff_mid_v,
                Some(&xh_v),
                ff,
                nb_u32,
                &self.mat_mode,
                self.mma_nsg,
            )?;
            cmd.memory_barrier_buffers();

            // 7. FFN conv side 1 + residual `conv_in_v` -> writes back into `x_v`!
            dfl.dfl_ops.conv_side(
                &cmd,
                &h_v,
                &dyn_v,
                &dl.ffn_conv_base,
                &conv_in_v,
                &x_v,
                DflConvParams {
                    n_block: nb_u32,
                    d,
                    kernel_sz: dcfg.conv_kernel as u32,
                    groups: conv_groups,
                    group_size: dcfg.conv_group_size as u32,
                    side: 1,
                    add_res: 1,
                    _pad0: 0,
                },
            )?;
            cmd.memory_barrier_buffers();
        }

        // Final output norm on slots 1..n_block (skipping slot 0!)
        let x_slots = sub_view(&dfl.x, (d as usize) * 4, n_slots * (d as usize) * 4);
        self.ops.rms_norm(
            &cmd,
            &x_slots,
            &dfl.weights.output_norm,
            &hidden_v,
            GlmRmsParams {
                n_tok: n_slots as u32,
                d,
                x_stride: d,
                out_stride: d,
                act_quant: 0,
                eps: dcfg.rms_norm_eps,
                ..Default::default()
            },
        )?;
        cmd.memory_barrier_buffers();

        // Selector hidden projection: gate[n_slots][rank]
        Self::dispatch_mats(
            &self.q4q,
            &self.ink2q,
            &cmd,
            &[(&dfl.weights.selector_hidden, full_view(&dfl.sel_gate), rank as u32)],
            &hidden_v,
            None,
            d,
            n_slots as u32,
            &self.mat_mode,
            self.mma_nsg,
        )?;

        // Optional fake-quant on hidden before shared target LM head
        let head_in = if act_q != 0 {
            self.ops.rms_norm(
                &cmd,
                &x_slots,
                &dfl.weights.output_norm,
                &h_v,
                GlmRmsParams {
                    n_tok: n_slots as u32,
                    d,
                    x_stride: d,
                    out_stride: d,
                    act_quant: act_q,
                    eps: dcfg.rms_norm_eps,
                    ..Default::default()
                },
            )?;
            cmd.memory_barrier_buffers();
            &h_v
        } else {
            &hidden_v
        };

        // Shared target LM head over n_slots
        let logits_v = full_view(&dfl.logits);
        Self::dispatch_mats(
            &self.q4q,
            &self.ink2q,
            &cmd,
            &[(&self.weights.output, logits_v.clone(), vocab)],
            head_in,
            Some(&xh_v),
            d,
            n_slots as u32,
            &self.mat_mode,
            self.mma_nsg,
        )?;
        cmd.memory_barrier_buffers();

        // Exact GPU Top-K over 200K logits
        let softcap_pre = if dcfg.final_logit_softcap > 0.0 && !dcfg.softcap_after_correction {
            dcfg.final_logit_softcap
        } else {
            0.0
        };
        dfl.dfl_ops.topk(
            &cmd,
            &logits_v,
            &full_view(&dfl.part_tok),
            &full_view(&dfl.part_val),
            &full_view(&dfl.out_cand),
            &full_view(&dfl.out_unary),
            DflTopkParams {
                n_slots: n_slots as u32,
                vocab,
                top_k: top_k as u32,
                n_tg: DFL_METAL_TOPK_TGS,
                logit_scale: dcfg.logit_scale,
                softcap: softcap_pre,
                ..Default::default()
            },
        )?;

        cmd.commit_and_wait()?;

        // Read back tiny (~5.7 KB) top-k candidates, unary logits, and selector gates; compute exact pairwise scores on CPU!
        let cand = dfl.out_cand.read_vec::<u32>(n_slots * top_k);
        let unary = dfl.out_unary.read_vec::<f32>(n_slots * top_k);
        let gates = dfl.sel_gate.read_vec::<f32>(n_slots * rank);

        let softcap_post = if dcfg.final_logit_softcap > 0.0 && dcfg.softcap_after_correction {
            dcfg.final_logit_softcap
        } else {
            0.0
        };
        let mut scores = vec![0.0f32; n_slots * top_k * top_k];
        let mut pred_buf = vec![0.0f32; rank];
        let mut succ_buf = vec![0.0f32; rank];
        let mut pred_rows = vec![vec![0.0f32; rank]; top_k];

        for s in 0..n_slots {
            let g_row = &gates[s * rank..(s + 1) * rank];
            let n_preds = if s == 0 { 1 } else { top_k };
            for j in 0..n_preds {
                let ptok = if s == 0 { anchor } else { cand[(s - 1) * top_k + j] };
                dfl.weights
                    .selector_prev
                    .dequant_row_host(dfl.weights.gguf(), ptok as usize, &mut pred_buf)?;
                for r in 0..rank {
                    pred_rows[j][r] = pred_buf[r] * g_row[r];
                }
            }
            let sc_out = &mut scores[s * top_k * top_k..(s + 1) * top_k * top_k];
            for ci in 0..top_k {
                let ctok = cand[s * top_k + ci];
                dfl.weights
                    .selector_next
                    .dequant_row_host(dfl.weights.gguf(), ctok as usize, &mut succ_buf)?;
                let u = unary[s * top_k + ci];
                for j in 0..top_k {
                    let pr = &pred_rows[if s == 0 { 0 } else { j }];
                    let mut dot = 0.0f32;
                    for r in 0..rank {
                        dot += succ_buf[r] * pr[r];
                    }
                    let mut sc = u + dot;
                    if softcap_post > 0.0 {
                        sc = softcap_post * (sc / softcap_post).tanh();
                    }
                    sc_out[ci + top_k * j] = sc;
                }
            }
        }

        Ok((cand, unary, scores, top_k))
    }

    /// Greedy walk over the DFlash-2 selector lattice, returning drafted tokens.
    pub fn draft(&mut self, anchor: u32, max_draft: usize, p_min: f32) -> Result<Vec<u32>> {
        if max_draft == 0 {
            return Ok(Vec::new());
        }
        let n_block = (max_draft + 1).min(self.max_draft() + 1);
        let (cand, _, scores, top_k) = self.draft_lattice(anchor, n_block)?;
        let n_slots = n_block - 1;
        let mut out = Vec::with_capacity(n_slots);
        let mut pred = 0usize;
        for s in 0..n_slots {
            let col = &scores[s * top_k * top_k + pred * top_k..s * top_k * top_k + (pred + 1) * top_k];
            let mut best = 0usize;
            for k in 1..top_k {
                if col[k] > col[best] {
                    best = k;
                }
            }
            if p_min > 0.0 {
                let sum: f32 = col.iter().map(|&v| (v - col[best]).exp()).sum();
                if 1.0 / sum < p_min {
                    break;
                }
            }
            pred = best;
            out.push(cand[s * top_k + best]);
        }
        Ok(out)
    }

    /// Target-only plain greedy generation (for benchmarking & parity ground truth).
    pub fn bench_target(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        stop: &[u32],
    ) -> Result<(Vec<u32>, GlimmerRunStats)> {
        self.reset()?;
        let mut stats = GlimmerRunStats {
            prompt_tokens: prompt.len(),
            ..Default::default()
        };
        let t0 = Instant::now();
        let first = self.prefill(prompt)?;
        stats.prefill_secs = t0.elapsed().as_secs_f64();
        if max_tokens == 0 {
            return Ok((Vec::new(), stats));
        }

        let mut out = Vec::with_capacity(max_tokens);
        out.push(first);
        if stop.contains(&first) || max_tokens == 1 {
            stats.generated = out.len();
            return Ok((out, stats));
        }
        let td = Instant::now();
        let mut cur = first;
        while out.len() < max_tokens && self.seq_len() + 1 <= self.opts.ctx_len {
            let (ot, _) = self.forward_slot(0, &[cur], HeadMode::All)?;
            cur = ot[0];
            out.push(cur);
            if stop.contains(&cur) {
                break;
            }
        }
        stats.decode_secs = td.elapsed().as_secs_f64();
        stats.target_secs = stats.decode_secs;
        stats.generated = out.len();
        Ok((out, stats))
    }

    /// Plain greedy generation (no drafter).
    pub fn generate_greedy<F: FnMut(u32)>(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        stop: &[u32],
        mut on_token: F,
    ) -> Result<(Vec<u32>, GlimmerRunStats)> {
        self.generate_until_with_pmin(prompt, max_tokens, stop, 0, 0.0, |tok| {
            on_token(tok);
            true
        })
    }

    /// Single-user generation (DFlash-2 + adaptive depth-32 trees + SAM copy-lookup when a
    /// drafter is attached, or plain greedy decode otherwise).
    pub fn generate_dflash2<F: FnMut(u32)>(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        stop: &[u32],
        draft_len: usize,
        p_min: f32,
        mut on_token: F,
    ) -> Result<(Vec<u32>, GlimmerRunStats)> {
        self.generate_until_with_pmin(prompt, max_tokens, stop, draft_len, p_min, |tok| {
            on_token(tok);
            true
        })
    }

    /// Cancellable generation (stops immediately when `on_token` returns `false`).
    pub fn generate_until<F: FnMut(u32) -> bool>(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        stop: &[u32],
        draft_len: usize,
        on_token: F,
    ) -> Result<(Vec<u32>, GlimmerRunStats)> {
        self.generate_until_with_pmin(prompt, max_tokens, stop, draft_len, 0.0, on_token)
    }

    fn generate_until_with_pmin<F: FnMut(u32) -> bool>(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        stop: &[u32],
        draft_len: usize,
        p_min: f32,
        mut on_token: F,
    ) -> Result<(Vec<u32>, GlimmerRunStats)> {
        let mut stats = GlimmerRunStats {
            prompt_tokens: prompt.len(),
            ..Default::default()
        };
        if max_tokens == 0 {
            return Ok((Vec::new(), stats));
        }

        let t0 = Instant::now();
        let mut anchor = self.prefill(prompt)?;
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        let mut out = Vec::with_capacity(max_tokens);
        out.push(anchor);
        if !on_token(anchor) || stop.contains(&anchor) || max_tokens == 1 {
            stats.generated = out.len();
            return Ok((out, stats));
        }

        let td = Instant::now();
        let has_drafter = self.drafter.is_some() && draft_len > 0;
        let max_d = draft_len.min(self.max_draft());

        if !has_drafter {
            while out.len() < max_tokens && self.seq_len() + 1 <= self.opts.ctx_len {
                let tt = Instant::now();
                let (ot, _) = self.forward_slot(0, &[anchor], HeadMode::All)?;
                stats.target_secs += tt.elapsed().as_secs_f64();
                anchor = ot[0];
                out.push(anchor);
                if !on_token(anchor) || stop.contains(&anchor) {
                    break;
                }
            }
            stats.decode_secs = td.elapsed().as_secs_f64();
            stats.generated = out.len();
            return Ok((out, stats));
        }

        // Speculative DFlash-2 + adaptive trees + SAM copy-lookup loop (exact greedy parity!).
        let mut sam = SamLookup::new();
        sam.update(&self.history);
        let mut lookup_level = 0usize;
        let max_lookup_level = LOOKUP_STEPS
            .iter()
            .rposition(|&s| s <= self.opts.lookup)
            .unwrap_or(0);
        let hist_cap = max_d + 2;
        stats.spec.hist = vec![0; hist_cap];

        while out.len() < max_tokens && self.seq_len() + 1 <= self.opts.ctx_len {
            let room = (max_tokens - out.len()).min(self.opts.ctx_len - self.seq_len() - 1);
            if room == 0 {
                let tt = Instant::now();
                let (ot, _) = self.forward_slot(0, &[anchor], HeadMode::All)?;
                stats.target_secs += tt.elapsed().as_secs_f64();
                anchor = ot[0];
                out.push(anchor);
                let _ = on_token(anchor);
                break;
            }

            // Check SAM copy continuation from earlier context ending with `anchor`.
            let (copy_toks, copy_m) = if self.opts.lookup > 0 {
                let want = LOOKUP_STEPS[lookup_level.max(self.opts.lookup_strong_level)]
                    .min(self.opts.lookup)
                    .min(room)
                    .min(self.opts.max_tok.saturating_sub(1));
                sam.query(&self.history, &[anchor], self.opts.lookup_min_match, want)
            } else {
                (Vec::new(), 0)
            };

            // Fast copy-only skip pass when we have a strong verbatim match!
            let use_copy_skip = self.opts.lookup > 0
                && !copy_toks.is_empty()
                && copy_m >= self.opts.lookup_strong_match
                && self.opts.lookup_strong_match > 0;

            if use_copy_skip {
                let cap_len = LOOKUP_STEPS[lookup_level.max(self.opts.lookup_strong_level)]
                    .min(copy_toks.len())
                    .min(room)
                    .min(self.scratch.max_head_tok.saturating_sub(1));
                let mut pass = Vec::with_capacity(1 + cap_len);
                pass.push(anchor);
                pass.extend_from_slice(&copy_toks[..cap_len]);
                let pos_before = self.seq_len();
                let tt = Instant::now();
                let (preds, _) = self.forward_slot(0, &pass, HeadMode::All)?;
                stats.target_secs += tt.elapsed().as_secs_f64();
                stats.draft_skipped_steps += 1;
                stats.pass_tokens += pass.len();
                stats.spec.steps += 1;
                stats.spec.drafted += cap_len;
                stats.lookup_drafted += cap_len;

                let mut matched = 0usize;
                while matched < cap_len && preds[matched] == copy_toks[matched] {
                    matched += 1;
                }
                let next_anchor = preds[matched];
                let accept_total = matched + 1; // anchor + matched copies were committed; roll back rejected copies
                let keep_pos = pos_before + accept_total;
                if keep_pos < self.seq_len() {
                    self.truncate(keep_pos)?;
                }
                self.inject_drafter_contiguous(accept_total, pos_before)?;
                sam.update(&self.history);

                stats.spec.accepted += matched;
                stats.lookup_accepted += matched;
                let hb = matched.min(hist_cap - 1);
                stats.spec.hist[hb] += 1;
                lookup_level = if matched == cap_len {
                    (lookup_level + self.opts.lookup_ramp).min(max_lookup_level)
                } else {
                    0
                };

                let mut stopped = false;
                for &t in &copy_toks[..matched] {
                    out.push(t);
                    if !on_token(t) || stop.contains(&t) || out.len() >= max_tokens {
                        stopped = true;
                        break;
                    }
                }
                if stopped {
                    break;
                }
                anchor = next_anchor;
                out.push(anchor);
                if !on_token(anchor) || stop.contains(&anchor) || out.len() >= max_tokens {
                    break;
                }
                continue;
            }

            // Standard DFlash-2 draft pass + optional tree verification!
            let n_block = (max_d + 1).min(room + 1);
            let t_dr = Instant::now();
            let (cand, _unary, scores, top_k) = self.draft_lattice(anchor, n_block)?;
            stats.draft_secs += t_dr.elapsed().as_secs_f64();
            let n_slots = n_block - 1;

            let use_tree = self.opts.tree_nodes > 0 && room >= 2 && p_min == 0.0;
            if use_tree {
                let budget = self
                    .opts
                    .tree_nodes
                    .min(GLM_MAX_TREE - 1)
                    .min(self.scratch.max_head_tok - 1);
                let (mut tree_toks, mut tree_parents) =
                    draft_tree(&cand, &scores, top_k, n_slots, budget);

                // Graft copy tokens onto the tree if a match exists (clamped to GLM_TREE_DEPTH - 1).
                let mut grafted = 0usize;
                if !copy_toks.is_empty() && copy_m >= self.opts.lookup_min_match {
                    let graft_budget = budget;
                    let copy_slice = &copy_toks[..copy_toks.len().min(GLM_TREE_DEPTH - 1)];
                    let first_new = graft_with_budget(
                        &mut tree_toks,
                        &mut tree_parents,
                        copy_slice,
                        graft_budget,
                    );
                    grafted = tree_toks.len().saturating_sub(first_new.saturating_sub(1));
                }

                let mut pass_toks = Vec::with_capacity(1 + tree_toks.len());
                pass_toks.push(anchor);
                pass_toks.extend_from_slice(&tree_toks);
                let mut pass_parents = Vec::with_capacity(1 + tree_parents.len());
                pass_parents.push(0u8);
                pass_parents.extend_from_slice(&tree_parents);

                let tt = Instant::now();
                let (preds, _) = self.forward_tree(&pass_toks, &pass_parents)?;
                stats.target_secs += tt.elapsed().as_secs_f64();
                stats.pass_tokens += pass_toks.len();
                stats.spec.steps += 1;
                stats.spec.drafted += tree_toks.len();
                stats.lookup_drafted += grafted;

                // Walk the accepted greedy path down the tree!
                let mut keep = vec![0u32];
                let mut accepted_pass = vec![anchor];
                let mut cur = 0usize;
                let mut accepted_drafts = Vec::new();
                while accepted_drafts.len() < room {
                    let want = preds[cur];
                    let child = (cur + 1..pass_toks.len())
                        .find(|&i| pass_parents[i] as usize == cur && pass_toks[i] == want);
                    match child {
                        Some(ch) => {
                            keep.push(ch as u32);
                            accepted_pass.push(want);
                            accepted_drafts.push(want);
                            cur = ch;
                        }
                        None => break,
                    }
                }
                let next_anchor = preds[cur];
                self.tree_commit(&keep, &accepted_pass)?;
                sam.update(&self.history);

                let matched = accepted_drafts.len();
                stats.spec.accepted += matched;
                let hb = matched.min(hist_cap - 1);
                stats.spec.hist[hb] += 1;
                if matched >= n_slots {
                    lookup_level = (lookup_level + 1).min(max_lookup_level);
                } else {
                    lookup_level = 0;
                }

                let mut stopped = false;
                for &t in &accepted_drafts {
                    out.push(t);
                    if !on_token(t) || stop.contains(&t) || out.len() >= max_tokens {
                        stopped = true;
                        break;
                    }
                }
                if stopped {
                    break;
                }
                anchor = next_anchor;
                out.push(anchor);
                if !on_token(anchor) || stop.contains(&anchor) || out.len() >= max_tokens {
                    break;
                }
            } else {
                // Linear chain walk
                let mut draft = Vec::with_capacity(n_slots);
                let mut pred = 0usize;
                for s in 0..n_slots {
                    let col = &scores[s * top_k * top_k + pred * top_k..s * top_k * top_k + (pred + 1) * top_k];
                    let mut best = 0usize;
                    for k in 1..top_k {
                        if col[k] > col[best] {
                            best = k;
                        }
                    }
                    if p_min > 0.0 {
                        let sum: f32 = col.iter().map(|&v| (v - col[best]).exp()).sum();
                        if 1.0 / sum < p_min {
                            break;
                        }
                    }
                    pred = best;
                    draft.push(cand[s * top_k + best]);
                }

                let mut pass = Vec::with_capacity(1 + draft.len());
                pass.push(anchor);
                pass.extend_from_slice(&draft);
                let pos_before = self.seq_len();
                let tt = Instant::now();
                let (preds, _) = self.forward_slot(0, &pass, HeadMode::All)?;
                stats.target_secs += tt.elapsed().as_secs_f64();
                stats.pass_tokens += pass.len();
                stats.spec.steps += 1;
                stats.spec.drafted += draft.len();

                let mut matched = 0usize;
                while matched < draft.len() && preds[matched] == draft[matched] {
                    matched += 1;
                }
                let next_anchor = preds[matched];
                let accept_total = matched + 1;
                let keep_pos = pos_before + accept_total;
                if keep_pos < self.seq_len() {
                    self.truncate(keep_pos)?;
                }
                self.inject_drafter_contiguous(accept_total, pos_before)?;
                sam.update(&self.history);

                stats.spec.accepted += matched;
                let hb = matched.min(hist_cap - 1);
                stats.spec.hist[hb] += 1;

                let mut stopped = false;
                for &t in &draft[..matched] {
                    out.push(t);
                    if !on_token(t) || stop.contains(&t) || out.len() >= max_tokens {
                        stopped = true;
                        break;
                    }
                }
                if stopped {
                    break;
                }
                anchor = next_anchor;
                out.push(anchor);
                if !on_token(anchor) || stop.contains(&anchor) || out.len() >= max_tokens {
                    break;
                }
            }
        }

        stats.decode_secs = td.elapsed().as_secs_f64();
        stats.generated = out.len();
        Ok((out, stats))
    }

    /// Multi-user synchronous batched greedy generation for benchmarking & parity verification.
    pub fn generate_batch_greedy(
        &mut self,
        prompts: &[&[u32]],
        max_tokens: &[usize],
        stop: &[u32],
    ) -> Result<GlimmerBatchRunStats> {
        let b = prompts.len();
        if b == 0 || b > self.max_batch || max_tokens.len() != b {
            return Err(EngineError::InvalidArgument(format!(
                "batch size {b} outside 1..={} (max_tokens len {})",
                self.max_batch,
                max_tokens.len()
            )));
        }
        self.reset_all_slots();
        let t_wall = Instant::now();
        let mut streams: Vec<Vec<u32>> = max_tokens.iter().map(|&m| Vec::with_capacity(m)).collect();
        let mut active: Vec<(usize, u32)> = Vec::with_capacity(b);
        let mut prompt_tokens = 0usize;

        for (slot, p) in prompts.iter().enumerate() {
            prompt_tokens += p.len();
            if max_tokens[slot] == 0 {
                continue;
            }
            let first = self.prefill_slot(slot, p)?;
            streams[slot].push(first);
            if !stop.contains(&first)
                && max_tokens[slot] > 1
                && self.seq_len_slot(slot) + 1 <= self.opts.ctx_len
            {
                active.push((slot, first));
            }
        }
        let prefill_secs = t_wall.elapsed().as_secs_f64();

        let t_dec = Instant::now();
        let mut decode_steps = 0usize;
        while !active.is_empty() {
            let preds = self.step_batch(&active)?;
            decode_steps += 1;
            let mut new_active = Vec::with_capacity(preds.len());
            for (slot, tok) in preds {
                streams[slot].push(tok);
                let done = stop.contains(&tok)
                    || streams[slot].len() >= max_tokens[slot]
                    || self.seq_len_slot(slot) + 1 > self.opts.ctx_len;
                if !done {
                    new_active.push((slot, tok));
                }
            }
            active = new_active;
        }
        let decode_secs = t_dec.elapsed().as_secs_f64();
        let wall_secs = t_wall.elapsed().as_secs_f64();
        let generated_tokens: usize = streams.iter().map(Vec::len).sum();

        Ok(GlimmerBatchRunStats {
            batch_size: b,
            prompt_tokens,
            generated_tokens,
            prefill_secs,
            decode_secs,
            wall_secs,
            decode_steps,
            streams,
        })
    }
}
