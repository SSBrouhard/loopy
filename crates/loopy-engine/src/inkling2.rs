//! Inkling 2 (`inkling2`, `inkling2_loop`) execution engine on Metal.
//!
//! Covers single-stream prefill/decode (`MetalInkling2Engine`) and multi-sequence helpers used by
//! `BatchInkling2Engine`. Single-stream greedy decode overlaps encoding token `t + 1` with GPU
//! execution of token `t` via `CommandBatch::finish_encoding` (`LOOPY_INKLING2_PIPE=0` disables
//! pipelining). Profiling (`LOOPY_INKLING2_PROFILE=1` or `EngineConfig::profile`) commits one command
//! buffer per named stage and aggregates GPU timings in `profile_table()`.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use loopy_core::{
    DSparkConfig, DSparkPolicy, DSparkPolicyConfig, Inkling2Config, Sampler, INKLING2_CTRL_COUNT,
    INKLING2_CTRL_FFN, INKLING2_ROUTER_NORM_EPS,
};
use loopy_metal::inkling2_ops::{
    ink2_attn_partial_floats, ConvMode, Inkling2OpsKernels, RowFusedConv, RowFusedMix, INK2_ATTN_SPLIT_KEYS, INK2_MAX_CONV,
    INK2_MAX_GQA, INK2_MIX_MAX_STATES,
};
use loopy_metal::inkling2_quant::{
    Ink2Mat, Inkling2QuantKernels, INK2_LM_ROWS_PER_TG, INK2_ROUTER_PLAN_FUSED_MAX_TOK, INK2_MOE_PLAN_BYTES,
    INK2_MOE_PLAN_SLOTS, INK2_MOE_PREFILL_PLAN_BYTES, INK2_MOE_TILE_BYTES,
};
use loopy_metal::{
    BufferView, CommandBatch, MetalBuffer, MetalDevice, PendingCommandBatch, PipelineKey,
    PreparedCommandBatch, ProfileReport, ShaderSuite, StageStats,
};

use crate::assistant::DEFAULT_MTP_DRAFT_CONF;
use crate::error::{EngineError, Result};
use crate::gemma4::{EngineConfig, ForwardWindowOutput, PrefillOutput, SamplingMode};
use crate::inkling2_dspark::MetalDSparkDrafter;
use crate::inkling2_weights::{Inkling2LayerWeights, Inkling2Mat, Inkling2Weights};
use crate::speculative::{GenerateConfig, GenerationOutput, SpecMode, SpecStats, StopReason};

pub const INKLING2_METAL_MAX_WINDOW: usize = 16;
pub const DEFAULT_INKLING2_PREFILL_CHUNK: usize = 512;
pub const DEFAULT_INKLING2_BATCH_PREFILL_CHUNK: usize = 512;
pub const DEFAULT_INKLING2_MOE_GV: u32 = 8;

pub(crate) fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| matches!(v.trim(), "1" | "true" | "TRUE"))
}

fn shared(dev: &MetalDevice, bytes: usize, label: &str) -> Result<Arc<MetalBuffer>> {
    Ok(dev.alloc_shared_zeroed(bytes.max(16), Some(label))?)
}

fn bytes_of(slots: usize, elem_bytes: usize) -> usize {
    slots.max(1) * elem_bytes
}

fn swa_kv_cap(positions: usize, window: usize, prefill_chunk: usize) -> usize {
    if positions <= window {
        positions.max(64).next_multiple_of(64)
    } else {
        let slack = prefill_chunk.max(INKLING2_METAL_MAX_WINDOW * 2);
        (window + slack)
            .min(positions.max(window + INKLING2_METAL_MAX_WINDOW * 2))
            .next_multiple_of(64)
    }
}

/// Per-sequence KV caches (SWA + Full separated) and per-slot short-conv histories.
struct SeqState {
    seq_len: usize,
    kv_cap_swa: usize,
    kv_cap_full: usize,
    hist_rows: usize,
    kv_swa_buf: Arc<MetalBuffer>,
    kv_full_buf: Arc<MetalBuffer>,
    conv_buf: Arc<MetalBuffer>,
    kv_k: Vec<BufferView>,
    kv_v: Vec<BufferView>,
    conv: Vec<BufferView>,
    slot_kv_cap: Vec<u32>,
}

impl SeqState {
    fn alloc(
        dev: &MetalDevice,
        cfg: &Inkling2Config,
        positions: usize,
        prefill_chunk: usize,
        extra_conv_hist: usize,
    ) -> Result<Self> {
        let kv_cap_full = positions.max(64).next_multiple_of(64);
        let kv_cap_swa = swa_kv_cap(positions, cfg.sliding_window, prefill_chunk);
        let n_slots = cfg.n_slots();
        let kv_dim = cfg.kv_dim();
        let mut swa_slots = 0usize;
        let mut full_slots = 0usize;
        for slot in 0..n_slots {
            if cfg.layer_is_swa[cfg.layer_phys(slot)] {
                swa_slots += 1;
            } else {
                full_slots += 1;
            }
        }
        // F16 KV cache (2 bytes per element)
        let swa_plane_bytes = kv_cap_swa * kv_dim * 2;
        let full_plane_bytes = kv_cap_full * kv_dim * 2;
        let kv_swa_buf = shared(dev, swa_slots * 2 * swa_plane_bytes, "ink2_kv_swa")?;
        let kv_full_buf = shared(dev, full_slots * 2 * full_plane_bytes, "ink2_kv_full")?;

        let hist_rows = cfg.conv_kernel + extra_conv_hist;
        let hist_stride = cfg.conv_channels();
        let slot_conv_bytes = hist_rows * hist_stride * 4;
        let conv_buf = shared(dev, n_slots * slot_conv_bytes, "ink2_conv_hist")?;

        let mut kv_k = Vec::with_capacity(n_slots);
        let mut kv_v = Vec::with_capacity(n_slots);
        let mut conv = Vec::with_capacity(n_slots);
        let mut slot_kv_cap = Vec::with_capacity(n_slots);
        let (mut swa_i, mut full_i) = (0usize, 0usize);
        for slot in 0..n_slots {
            if cfg.layer_is_swa[cfg.layer_phys(slot)] {
                let base = swa_i * 2 * swa_plane_bytes;
                kv_k.push(kv_swa_buf.view(base, swa_plane_bytes));
                kv_v.push(kv_swa_buf.view(base + swa_plane_bytes, swa_plane_bytes));
                slot_kv_cap.push(kv_cap_swa as u32);
                swa_i += 1;
            } else {
                let base = full_i * 2 * full_plane_bytes;
                kv_k.push(kv_full_buf.view(base, full_plane_bytes));
                kv_v.push(kv_full_buf.view(base + full_plane_bytes, full_plane_bytes));
                slot_kv_cap.push(kv_cap_full as u32);
                full_i += 1;
            }
            conv.push(conv_buf.view(slot * slot_conv_bytes, slot_conv_bytes));
        }

        Ok(Self {
            seq_len: 0,
            kv_cap_swa,
            kv_cap_full,
            hist_rows,
            kv_swa_buf,
            kv_full_buf,
            conv_buf,
            kv_k,
            kv_v,
            conv,
            slot_kv_cap,
        })
    }

    fn reset(&mut self) {
        self.conv_buf.zero();
        self.seq_len = 0;
    }
}

/// Shared activation scratch sized for chunks of up to `cap_tok` tokens.
struct Inkling2Scratch {
    cap_tok: usize,
    stream_a: BufferView,
    stream_b: BufferView,
    prelude: Option<BufferView>,
    bank_out: Option<BufferView>,
    blocks_arena: BufferView,
    n_pre: usize,
    n_core: usize,
    mixed: BufferView,
    normed: BufferView,
    msgs: Option<BufferView>,
    ctrl_inv: Option<BufferView>,
    ctrl_g: Option<BufferView>,
    ctrl_concat: Option<BufferView>,
    q_buf: BufferView,
    k_raw: BufferView,
    v_raw: BufferView,
    r_buf: BufferView,
    gate_buf: BufferView,
    sinks_buf: BufferView,
    k_dyn: Option<BufferView>,
    v_dyn: Option<BufferView>,
    attn_out: BufferView,
    attn_proj: BufferView,
    max_attn_splits: usize,
    attn_part: BufferView,
    exp_ids: BufferView,
    exp_wts: BufferView,
    moe_plan_dec: BufferView,
    moe_plan_pf: BufferView,
    pair_tok: BufferView,
    pair_kslot: BufferView,
    mm_tiles: BufferView,
    max_tiles: u32,
    moe_inter: BufferView,
    moe_partial: BufferView,
    moe_out: BufferView,
    tok_ids: BufferView,
    out_tok: BufferView,
    lm_part: BufferView,
    logits: Option<Arc<MetalBuffer>>,
    _owned: Vec<Arc<MetalBuffer>>,
}

impl Inkling2Scratch {
    fn alloc(dev: &MetalDevice, cfg: &Inkling2Config, cap_tok: usize, kv_cap_full: usize) -> Result<Self> {
        let cap_tok = cap_tok.max(INKLING2_METAL_MAX_WINDOW);
        let d = cfg.hidden_size;
        let b = cfg.attn_res_block_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let rel_proj = cfg.rel_proj_dim();
        let conv_proj = cfg.conv_proj_dim();
        let nh = cfg.n_heads;
        let hd = cfg.head_dim;
        let top_k = cfg.n_experts_used;
        let ff = cfg.expert_ff_dim;
        let has_loop = cfg.has_loop();
        let has_full = cfg.layer_is_swa.iter().any(|&s| !s);

        let mut owned = Vec::new();
        let mut mk = |bytes: usize, label: &str| -> Result<BufferView> {
            let buf = shared(dev, bytes, label)?;
            let v = buf.full_view();
            owned.push(buf);
            Ok(v)
        };

        let n_pre = cfg.loop_start.div_ceil(b);
        let n_core = if has_loop { cfg.loop_len() / b } else { 0 };
        let n_coda = (cfg.n_phys_layers - cfg.loop_end).div_ceil(b);
        let n_block_slots = (n_pre + 2 * n_core + n_coda).max(1);

        let stream_a = mk(cap_tok * d * 4, "ink2_stream_a")?;
        let stream_b = mk(cap_tok * d * 4, "ink2_stream_b")?;
        let (prelude, bank_out, msgs, ctrl_inv, ctrl_g, ctrl_concat) = if has_loop {
            let rank = cfg.loop_gate_rank;
            (
                Some(mk(cap_tok * d * 4, "ink2_prelude")?),
                Some(mk(cap_tok * d * 4, "ink2_bank_out")?),
                Some(mk(INKLING2_CTRL_COUNT * cap_tok * d * 4, "ink2_msgs")?),
                Some(mk(3 * cap_tok * 2 * 4, "ink2_ctrl_inv")?),
                Some(mk(3 * cap_tok * rank * 4, "ink2_ctrl_g")?),
                if cap_tok > INKLING2_METAL_MAX_WINDOW {
                    Some(mk(3 * cap_tok * 2 * d * 4, "ink2_ctrl_concat")?)
                } else {
                    None
                },
            )
        } else {
            (None, None, None, None, None, None)
        };

        let blocks_arena = mk(n_block_slots * cap_tok * d * 4, "ink2_blocks_arena")?;
        let mixed = mk(3 * cap_tok * d * 4, "ink2_mixed")?;
        let normed = mk(3 * cap_tok * d * 4, "ink2_normed")?;

        let q_buf = mk(cap_tok * q_dim * 4, "ink2_q")?;
        let k_raw = mk(cap_tok * kv_dim * 4, "ink2_k_raw")?;
        let v_raw = mk(cap_tok * kv_dim * 4, "ink2_v_raw")?;
        let r_buf = mk(cap_tok * rel_proj * 4, "ink2_rel")?;
        let gate_buf = mk(cap_tok * q_dim * 4, "ink2_gate")?;
        let sinks_buf = mk(cap_tok * nh * 4, "ink2_sinks")?;
        let (k_dyn, v_dyn) = if has_full {
            (
                Some(mk(cap_tok * conv_proj * 4, "ink2_k_dyn")?),
                Some(mk(cap_tok * conv_proj * 4, "ink2_v_dyn")?),
            )
        } else {
            (None, None)
        };
        let attn_out = mk(cap_tok * q_dim * 4, "ink2_attn_out")?;
        let attn_proj = mk(cap_tok * d * 4, "ink2_attn_proj")?;

        let max_attn_splits = kv_cap_full.div_ceil(INK2_ATTN_SPLIT_KEYS as usize).max(1);
        let part_bytes =
            ink2_attn_partial_floats(INKLING2_METAL_MAX_WINDOW, max_attn_splits, nh, hd) * 4;
        let attn_part = mk(part_bytes, "ink2_attn_part")?;

        let total_pairs = cap_tok * top_k;
        let exp_ids = mk(total_pairs * 4, "ink2_exp_ids")?;
        let exp_wts = mk(total_pairs * 4, "ink2_exp_wts")?;
        let moe_plan_dec = mk(INK2_MOE_PLAN_BYTES, "ink2_moe_plan_dec")?;
        let moe_plan_pf = mk(INK2_MOE_PREFILL_PLAN_BYTES, "ink2_moe_plan_pf")?;
        let pair_tok = mk(total_pairs * 4, "ink2_pair_tok")?;
        let pair_kslot = mk(total_pairs * 4, "ink2_pair_kslot")?;
        let max_tiles = (total_pairs + 16) as u32;
        let mm_tiles = mk(max_tiles as usize * INK2_MOE_TILE_BYTES, "ink2_mm_tiles")?;
        let moe_inter = mk(total_pairs * ff * 4, "ink2_moe_inter")?;
        let moe_partial = mk(total_pairs * d * 4, "ink2_moe_partial")?;
        let moe_out = mk(cap_tok * d * 4, "ink2_moe_out")?;

        let tok_ids = mk(cap_tok * 4, "ink2_tok_ids")?;
        let out_tok = mk(cap_tok * 4, "ink2_out_tok")?;
        let n_lm_tg = cfg.vocab_size_unpadded.div_ceil(INK2_LM_ROWS_PER_TG as usize);
        let lm_part = mk(INKLING2_METAL_MAX_WINDOW * n_lm_tg * 2 * 4, "ink2_lm_part")?;

        Ok(Self {
            cap_tok,
            stream_a,
            stream_b,
            prelude,
            bank_out,
            blocks_arena,
            n_pre,
            n_core,
            mixed,
            normed,
            msgs,
            ctrl_inv,
            ctrl_g,
            ctrl_concat,
            q_buf,
            k_raw,
            v_raw,
            r_buf,
            gate_buf,
            sinks_buf,
            k_dyn,
            v_dyn,
            attn_out,
            attn_proj,
            max_attn_splits,
            attn_part,
            exp_ids,
            exp_wts,
            moe_plan_dec,
            moe_plan_pf,
            pair_tok,
            pair_kslot,
            mm_tiles,
            max_tiles,
            moe_inter,
            moe_partial,
            moe_out,
            tok_ids,
            out_tok,
            lm_part,
            logits: None,
            _owned: owned,
        })
    }

    fn ensure_attn_part(
        &mut self,
        dev: &MetalDevice,
        cfg: &Inkling2Config,
        kv_cap_full: usize,
    ) -> Result<()> {
        let need_splits = kv_cap_full.div_ceil(INK2_ATTN_SPLIT_KEYS as usize).max(1);
        if need_splits <= self.max_attn_splits {
            return Ok(());
        }
        let bytes = ink2_attn_partial_floats(
            INKLING2_METAL_MAX_WINDOW,
            need_splits,
            cfg.n_heads,
            cfg.head_dim,
        ) * 4;
        let buf = shared(dev, bytes, "ink2_attn_part")?;
        self.attn_part = buf.full_view();
        self._owned.push(buf);
        self.max_attn_splits = need_splits;
        Ok(())
    }

    fn ensure_logits(&mut self, dev: &MetalDevice, vocab_unp: usize) -> Result<BufferView> {
        if let Some(ref buf) = self.logits {
            return Ok(buf.full_view());
        }
        let buf = shared(
            dev,
            bytes_of(INKLING2_METAL_MAX_WINDOW * vocab_unp, 4),
            "ink2_logits",
        )?;
        let v = buf.full_view();
        self.logits = Some(buf);
        Ok(v)
    }
}

#[derive(Copy, Clone, Debug)]
struct Seg {
    seq: usize,
    r0: usize,
    len: usize,
    pos: usize,
}

#[derive(Clone)]
struct StreamRef {
    view: BufferView,
}

pub struct MetalInkling2Engine {
    weights: Arc<Inkling2Weights>,
    device: MetalDevice,
    config: EngineConfig,
    q: Inkling2QuantKernels,
    o: Inkling2OpsKernels,
    prefill_chunk: usize,
    extra_conv_hist: usize,
    moe_gv_max: u32,
    row_fuse: bool,
    router_fuse: bool,
    seqs: Vec<SeqState>,
    s: Inkling2Scratch,
    dspark: Option<MetalDSparkDrafter>,
    dspark_taps: Option<BufferView>,
    dspark_taps_buf: Option<Arc<MetalBuffer>>,
    dspark_pending_inject: Option<(usize, usize)>,
    warmed_up: bool,
    profiling: bool,
    profile: BTreeMap<String, StageStats>,
    dispatches: Cell<u32>,
    last_token_dispatches: u32,
    decode_gpu_ms: f64,
}

impl MetalInkling2Engine {
    pub fn new(weights: Arc<Inkling2Weights>, config: EngineConfig) -> Result<Self> {
        let kv_cap = config.initial_full_kv_capacity;
        let chunk = env_usize("LOOPY_INKLING2_PREFILL_CHUNK", DEFAULT_INKLING2_PREFILL_CHUNK);
        Self::build(weights, config, 1, kv_cap, chunk)
    }

    pub fn with_prefill_chunk(
        weights: Arc<Inkling2Weights>,
        config: EngineConfig,
        prefill_chunk: usize,
    ) -> Result<Self> {
        let kv_cap = config.initial_full_kv_capacity;
        Self::build(weights, config, 1, kv_cap, prefill_chunk)
    }

    pub(crate) fn build(
        weights: Arc<Inkling2Weights>,
        config: EngineConfig,
        n_seqs: usize,
        seq_kv_cap: usize,
        prefill_chunk: usize,
    ) -> Result<Self> {
        let cfg = weights.config();
        if cfg.head_dim > 128 || cfg.rel_dim > 32 || cfg.gqa_group() > INK2_MAX_GQA {
            return Err(EngineError::Unsupported(format!(
                "inkling2: unsupported attention dims hd={}, rel_dim={}, gqa={}",
                cfg.head_dim,
                cfg.rel_dim,
                cfg.gqa_group()
            )));
        }
        if cfg.conv_kernel > INK2_MAX_CONV {
            return Err(EngineError::Unsupported(format!(
                "inkling2: conv_kernel {} > {INK2_MAX_CONV}",
                cfg.conv_kernel
            )));
        }
        if cfg.n_experts == 0 || cfg.n_experts > INK2_MOE_PLAN_SLOTS {
            return Err(EngineError::Unsupported(format!(
                "inkling2: n_experts {} must be in 1..={INK2_MOE_PLAN_SLOTS}",
                cfg.n_experts
            )));
        }
        if cfg.n_experts_used == 0 || cfg.n_experts_used > 16 || cfg.n_experts_used > cfg.n_experts {
            return Err(EngineError::Unsupported(format!(
                "inkling2: n_experts_used {} with n_experts {} exceeds Metal kernel limit 16",
                cfg.n_experts_used, cfg.n_experts
            )));
        }
        if cfg.has_loop() && cfg.loop_gate_rank > 256 {
            return Err(EngineError::Unsupported(format!(
                "inkling2: loop_gate_rank {} > 256",
                cfg.loop_gate_rank
            )));
        }
        let b = cfg.attn_res_block_size;
        let n_pre = cfg.loop_start.div_ceil(b);
        let n_core = if cfg.has_loop() { cfg.loop_len() / b } else { 0 };
        let n_coda = (cfg.n_phys_layers - cfg.loop_end).div_ceil(b);
        if n_pre + n_core + n_coda + 1 > INK2_MIX_MAX_STATES {
            return Err(EngineError::Unsupported(format!(
                "inkling2: max residual blocks {} exceeds {INK2_MIX_MAX_STATES}",
                n_pre + n_core + n_coda + 1
            )));
        }

        let device = weights.device().clone();
        let pipelines = weights.pipelines().clone();
        let q = Inkling2QuantKernels::new(pipelines.clone())?;
        let o = Inkling2OpsKernels::new(pipelines)?;
        let chunk = prefill_chunk.max(INKLING2_METAL_MAX_WINDOW);
        let extra_conv_hist = if n_seqs == 1 { INKLING2_METAL_MAX_WINDOW } else { 0 };
        let kv_cap = seq_kv_cap.max(64).next_multiple_of(64);
        let s = Inkling2Scratch::alloc(&device, cfg, chunk, kv_cap)?;
        let mut seqs = Vec::with_capacity(n_seqs);
        for _ in 0..n_seqs {
            seqs.push(SeqState::alloc(&device, cfg, kv_cap, chunk, extra_conv_hist)?);
        }
        let profiling = config.profile || env_flag("LOOPY_INKLING2_PROFILE");
        let moe_gv_max = env_usize("LOOPY_INKLING2_MOE_GV", DEFAULT_INKLING2_MOE_GV as usize) as u32;
        Ok(Self {
            weights,
            device,
            config,
            q,
            o,
            prefill_chunk: chunk,
            extra_conv_hist,
            moe_gv_max,
            row_fuse: std::env::var("LOOPY_INKLING2_ROW_FUSE").map_or(true, |v| v.trim() != "0"),
            router_fuse: std::env::var("LOOPY_INKLING2_ROUTER_FUSE").map_or(true, |v| v.trim() != "0"),
            seqs,
            s,
            dspark: None,
            dspark_taps: None,
            dspark_taps_buf: None,
            dspark_pending_inject: None,
            warmed_up: false,
            profiling,
            profile: BTreeMap::new(),
            dispatches: Cell::new(0),
            last_token_dispatches: 0,
            decode_gpu_ms: 0.0,
        })
    }

    /// Attaches a DSpark drafter to this single-stream Inkling 2 engine.
    pub fn attach_dspark(&mut self, mut drafter: MetalDSparkDrafter) -> Result<()> {
        if self.seqs.len() != 1 {
            return Err(EngineError::Unsupported(
                "dspark requires single-stream MetalInkling2Engine".into(),
            ));
        }
        drafter.config().check_target(self.cfg())?;
        let need_pos = self.seqs[0].kv_cap_full;
        drafter.ensure_capacity(need_pos, self.s.cap_tok)?;
        let n_feats = drafter.config().n_feats();
        let d = self.cfg().hidden_size;
        let taps_buf = shared(&self.device, n_feats * self.s.cap_tok * d * 4, "ink2_dspark_taps")?;
        let taps_view = taps_buf.full_view();
        if self.warmed_up {
            drafter.warmup(&self.weights)?;
        }
        self.dspark_taps = Some(taps_view);
        self.dspark_taps_buf = Some(taps_buf);
        self.dspark = Some(drafter);
        self.dspark_pending_inject = None;
        self.reset()?;
        Ok(())
    }

    pub fn has_dspark(&self) -> bool {
        self.dspark.is_some()
    }

    pub fn dspark_config(&self) -> Option<&DSparkConfig> {
        self.dspark.as_ref().map(|d| d.config())
    }

    #[inline]
    fn cfg(&self) -> &Inkling2Config {
        self.weights.config()
    }

    pub fn weights(&self) -> &Arc<Inkling2Weights> {
        &self.weights
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    pub fn seq_len(&self) -> usize {
        self.seqs[0].seq_len
    }

    pub(crate) fn n_seqs(&self) -> usize {
        self.seqs.len()
    }

    pub(crate) fn seq_len_of(&self, seq: usize) -> usize {
        self.seqs[seq].seq_len
    }

    pub(crate) fn kv_cap_of(&self, seq: usize) -> usize {
        self.seqs[seq].kv_cap_full
    }

    pub fn warmup(&mut self) -> Result<()> {
        if self.warmed_up {
            return Ok(());
        }
        let cache = self.weights.pipelines();
        let cfg = self.cfg();
        // Touch both suites + hot quant/ops PSOs for tokens=1..=16 and prefill.
        for name in [
            "ink2_rms_norm",
            "ink2_mix",
            "ink2_short_conv_resid",
            "ink2_attn_prep",
            "ink2_attn_decode_split",
            "ink2_attn_decode_split_g3",
            "ink2_attn_decode_split_lpk",
            "ink2_attn_decode_merge",
            "ink2_attn_prefill",
            "ink2_attn_prefill_mma",
        ] {
            let _ = cache.get_pipeline(PipelineKey::simple(ShaderSuite::Inkling2Ops, name))?;
        }
        if cfg.has_loop() {
            let _ = cache.get_pipeline(PipelineKey::simple(ShaderSuite::Inkling2Ops, "ink2_ctrl_inv_rms"))?;
            let _ = cache.get_pipeline(PipelineKey::simple(ShaderSuite::Inkling2Ops, "ink2_ctrl_concat_rms"))?;
            let _ = cache.get_pipeline(PipelineKey::simple(ShaderSuite::Inkling2Ops, "ink2_ctrl_rms_norm"))?;
            let mut ctrl_app_tys = Vec::new();
            let mut ctrl_dn_tys = Vec::new();
            for lp in &self.weights.loops {
                for m in lp.ctrl_gain.iter().chain(lp.ctrl_forget.iter()) {
                    if !ctrl_app_tys.contains(&m.ty) {
                        ctrl_app_tys.push(m.ty);
                    }
                }
                for m in &lp.ctrl_down {
                    if !ctrl_dn_tys.contains(&m.ty) {
                        ctrl_dn_tys.push(m.ty);
                    }
                }
            }
            for &ty in &ctrl_app_tys {
                for nt in [1u32, 2, 4, 8] {
                    let _ = cache.get_pipeline(PipelineKey {
                        suite: ShaderSuite::Inkling2Ops,
                        fn_name: "ink2_ctrl_apply_val",
                        quant_type: ty,
                        n_tok: nt,
                        ..Default::default()
                    })?;
                }
            }
            for &ty in &ctrl_dn_tys {
                for nt in [1u32, 2, 4, 8] {
                    let _ = cache.get_pipeline(PipelineKey {
                        suite: ShaderSuite::Inkling2Ops,
                        fn_name: "ink2_loop_ctrl_down",
                        quant_type: ty,
                        n_tok: nt,
                        ..Default::default()
                    })?;
                }
            }
        }
        let _ = cache.get_pipeline(PipelineKey {
            suite: ShaderSuite::Inkling2Quant,
            fn_name: "ink2_embed_norm",
            quant_type: self.weights.token_embd.ty,
            n_tok: 1,
            ..Default::default()
        })?;
        let mut linear_tys = Vec::new();
        let mut router_tys = Vec::new();
        let mut gu_specs = Vec::new();
        let mut dn_specs = Vec::new();
        for lw in &self.weights.layers {
            for ty in [
                lw.wq.ty,
                lw.wk.ty,
                lw.wv.ty,
                lw.wo.ty,
                lw.w_gate.ty,
                lw.sink_proj.ty,
                lw.rel.ty,
            ]
            .into_iter()
            .chain(lw.k_conv_proj.as_ref().map(|m| m.ty))
            .chain(lw.v_conv_proj.as_ref().map(|m| m.ty))
            {
                if !linear_tys.contains(&ty) {
                    linear_tys.push(ty);
                }
            }
            if !router_tys.contains(&lw.router.ty) {
                router_tys.push(lw.router.ty);
            }
            let gu = (lw.gate_up.ty, lw.gate_up.packed);
            if !gu_specs.contains(&gu) {
                gu_specs.push(gu);
            }
            let dn = (lw.down.ty, lw.down.packed);
            if !dn_specs.contains(&dn) {
                dn_specs.push(dn);
            }
        }
        for &ty in &linear_tys {
            for nt in [1u32, 2, 4, 8] {
                let _ = cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Inkling2Quant,
                    fn_name: "ink2_gemv_typed",
                    quant_type: ty,
                    n_tok: nt,
                    ..Default::default()
                })?;
            }
            for nt in [1u32, 2] {
                let _ = cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Inkling2Quant,
                    fn_name: "ink2_gemm_prefill",
                    quant_type: ty,
                    n_tok: nt,
                    ..Default::default()
                })?;
            }
        }
        for &ty in &router_tys {
            for nt in [1u32, 2, 4, 8] {
                let _ = cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Inkling2Quant,
                    fn_name: "ink2_router_logits",
                    quant_type: ty,
                    n_tok: nt,
                    ..Default::default()
                })?;
            }
        }
        let _ = cache.get_pipeline(PipelineKey::simple(ShaderSuite::Inkling2Quant, "ink2_router_topk"))?;
        for &(ty, packed) in &gu_specs {
            for nt in [1u32, 2, 4] {
                let _ = cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Inkling2Quant,
                    fn_name: "ink2_moe_gate_up",
                    quant_type: ty,
                    n_tok: nt,
                    indirect_pos: packed,
                    ..Default::default()
                })?;
            }
            for fn_name in ["ink2_moe_prefill_gate_up_gv", "ink2_moe_prefill_gate_up_mm"] {
                let _ = cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Inkling2Quant,
                    fn_name,
                    quant_type: ty,
                    n_tok: 1,
                    indirect_pos: packed,
                    ..Default::default()
                })?;
            }
        }
        for &(ty, packed) in &dn_specs {
            for nt in [1u32, 2, 4] {
                let _ = cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Inkling2Quant,
                    fn_name: "ink2_moe_down",
                    quant_type: ty,
                    n_tok: nt,
                    indirect_pos: packed,
                    ..Default::default()
                })?;
            }
            for fn_name in ["ink2_moe_prefill_down_gv", "ink2_moe_prefill_down_mm"] {
                let _ = cache.get_pipeline(PipelineKey {
                    suite: ShaderSuite::Inkling2Quant,
                    fn_name,
                    quant_type: ty,
                    n_tok: 1,
                    indirect_pos: packed,
                    ..Default::default()
                })?;
            }
        }
        for nt in [1u32, 2, 4, 8] {
            let _ = cache.get_pipeline(PipelineKey {
                suite: ShaderSuite::Inkling2Quant,
                fn_name: "ink2_lm_head_argmax_s1",
                quant_type: self.weights.output.ty,
                n_tok: nt,
                ..Default::default()
            })?;
        }
        let _ = cache.get_pipeline(PipelineKey::simple(ShaderSuite::Inkling2Quant, "ink2_moe_plan"))?;
        let _ = cache.get_pipeline(PipelineKey::simple(ShaderSuite::Inkling2Quant, "ink2_moe_plan_prefill"))?;
        let _ = cache.get_pipeline(PipelineKey::simple(ShaderSuite::Inkling2Quant, "ink2_moe_combine"))?;
        if let Some(ref ds) = self.dspark {
            ds.warmup(&self.weights)?;
        }
        self.warmed_up = true;
        Ok(())
    }

    pub fn reset(&mut self) -> Result<()> {
        self.reset_seq(0)
    }

    pub(crate) fn reset_seq(&mut self, seq: usize) -> Result<()> {
        self.seqs[seq].reset();
        if seq == 0 {
            if let Some(ref mut ds) = self.dspark {
                ds.reset();
            }
            self.dspark_pending_inject = None;
        }
        Ok(())
    }

    pub(crate) fn ensure_seq_capacity(&mut self, seq: usize, positions: usize) -> Result<()> {
        let cfg = self.cfg().clone();
        let need_swa = swa_kv_cap(positions, cfg.sliding_window, self.prefill_chunk);
        if self.seqs[seq].kv_cap_full >= positions && self.seqs[seq].kv_cap_swa >= need_swa {
            if seq == 0 {
                if let Some(ref mut ds) = self.dspark {
                    ds.ensure_capacity(self.seqs[0].kv_cap_full, self.s.cap_tok)?;
                }
            }
            return Ok(());
        }
        let new_cap = positions.max(self.seqs[seq].kv_cap_full).max(64).next_multiple_of(64);
        self.s.ensure_attn_part(&self.device, &cfg, new_cap)?;
        self.seqs[seq] = SeqState::alloc(
            &self.device,
            &cfg,
            new_cap,
            self.prefill_chunk,
            self.extra_conv_hist,
        )?;
        if seq == 0 {
            if let Some(ref mut ds) = self.dspark {
                ds.ensure_capacity(new_cap, self.s.cap_tok)?;
            }
        }
        Ok(())
    }

    pub(crate) fn copy_seq(&mut self, src: usize, dst: usize) -> Result<()> {
        if src == dst {
            return Ok(());
        }
        if self.seqs[dst].kv_cap_full != self.seqs[src].kv_cap_full
            || self.seqs[dst].kv_cap_swa != self.seqs[src].kv_cap_swa
        {
            let cfg = self.cfg().clone();
            let cap = self.seqs[src].kv_cap_full;
            self.seqs[dst] = SeqState::alloc(
                &self.device,
                &cfg,
                cap,
                self.prefill_chunk,
                self.extra_conv_hist,
            )?;
        }
        let copy = |a: &MetalBuffer, b: &MetalBuffer| {
            assert_eq!(a.len(), b.len());
            unsafe {
                std::ptr::copy_nonoverlapping(a.contents_ptr(), b.contents_ptr(), a.len());
            }
        };
        let (s, d) = if src < dst {
            let (l, r) = self.seqs.split_at_mut(dst);
            (&l[src], &mut r[0])
        } else {
            let (l, r) = self.seqs.split_at_mut(src);
            (&r[0], &mut l[dst])
        };
        copy(&s.kv_swa_buf, &d.kv_swa_buf);
        copy(&s.kv_full_buf, &d.kv_full_buf);
        copy(&s.conv_buf, &d.conv_buf);
        d.seq_len = s.seq_len;
        Ok(())
    }

    pub fn profile_table(&self) -> String {
        let total: f64 = self.profile.values().map(|s| s.gpu_ms).sum();
        let mut v: Vec<_> = self.profile.iter().collect();
        v.sort_by(|a, b| b.1.gpu_ms.total_cmp(&a.1.gpu_ms));
        let mut out = format!("{:<16} {:>10} {:>8} {:>10}\n", "stage", "gpu_ms", "share", "calls");
        for (k, s) in v {
            out.push_str(&format!(
                "{:<16} {:>10.2} {:>7.1}% {:>10}\n",
                k,
                s.gpu_ms,
                100.0 * s.gpu_ms / total.max(1e-9),
                s.calls
            ));
        }
        out
    }

    pub fn reset_profile(&mut self) {
        self.profile.clear();
    }

    fn add_profile(&mut self, rep: ProfileReport) {
        for (k, v) in rep.stages {
            let e = self.profile.entry(k).or_default();
            e.gpu_ms += v.gpu_ms;
            e.wall_ms += v.wall_ms;
            e.calls += v.calls;
        }
    }

    fn check_tokens(&self, seq: usize, tokens: &[u32]) -> Result<()> {
        let vocab_unp = self.cfg().vocab_size_unpadded;
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= vocab_unp) {
            return Err(EngineError::InvalidArgument(format!(
                "token {t} >= vocab_size_unpadded {vocab_unp}"
            )));
        }
        let sq = &self.seqs[seq];
        if sq.seq_len + tokens.len() > sq.kv_cap_full {
            return Err(EngineError::InvalidArgument(format!(
                "context {} exceeds the KV capacity {}",
                sq.seq_len + tokens.len(),
                sq.kv_cap_full
            )));
        }
        Ok(())
    }

    fn write_u32(v: &BufferView, idx: usize, data: &[u32]) {
        v.buffer.write_slice(v.offset + idx * 4, data);
    }

    fn read_u32(v: &BufferView, idx: usize, n: usize) -> Vec<u32> {
        let p = unsafe { v.buffer.contents_ptr().add(v.offset).cast::<u32>() };
        unsafe { std::slice::from_raw_parts(p.add(idx), n).to_vec() }
    }

    fn read_logits(&self, row: usize) -> Result<Vec<f32>> {
        let buf = self.s.logits.as_ref().ok_or_else(|| {
            EngineError::InvalidArgument("logits buffer was not allocated".into())
        })?;
        let v = self.cfg().vocab_size_unpadded;
        let p = buf.contents_ptr().cast::<f32>();
        Ok(unsafe { std::slice::from_raw_parts(p.add(row * v), v).to_vec() })
    }

    fn begin(&self, label: &str) -> Result<CommandBatch<'_>> {
        let rs = self.weights.residency_set();
        Ok(if self.profiling {
            CommandBatch::begin_profiled(&self.device, rs, Some(label))?
        } else {
            CommandBatch::begin_concurrent(&self.device, rs, Some(label))?
        })
    }

    fn step(&self, cmd: &mut CommandBatch<'_>, n_disp: u32, stage: &str) -> Result<()> {
        record_step(&self.dispatches, self.profiling, cmd, n_disp, stage)
    }

    fn finish(&mut self, pending: PendingCommandBatch) -> Result<f64> {
        let (t, rep) = pending.wait()?;
        let gpu = t.gpu_ms;
        self.add_profile(rep);
        Ok(gpu)
    }

    fn block_offs(&self, slots: &[usize], row_off: usize) -> Vec<u32> {
        let d = self.cfg().hidden_size;
        let cap_tok = self.s.cap_tok;
        slots
            .iter()
            .rev()
            .map(|&sl| ((sl * cap_tok * d + row_off * d) * 4) as u32)
            .collect()
    }

    fn enc_embed(&self, cmd: &mut CommandBatch<'_>, tok_ids: &BufferView, n_tok: usize) -> Result<()> {
        let cfg = self.cfg();
        let d = cfg.hidden_size as u32;
        self.q.embed_norm(
            cmd,
            self.weights.token_embd.ty,
            &self.weights.token_embd.view,
            Some(&self.weights.token_norm),
            tok_ids,
            &self.s.stream_a,
            n_tok as u32,
            d,
            d,
            cfg.vocab_size as u32,
            cfg.rms_norm_eps,
        )?;
        self.step(cmd, 1, "embed_norm")
    }

    fn enc_proj(
        &self,
        cmd: &mut CommandBatch<'_>,
        mats: &[(&Inkling2Mat, BufferView)],
        x: &BufferView,
        x_stride: u32,
        n_tok: usize,
    ) -> Result<u32> {
        if n_tok > INKLING2_METAL_MAX_WINDOW {
            for (m, out) in mats {
                let im = m.to_ink2_mat(out.clone(), m.rows);
                self.q.gemm_prefill(cmd, &im, x, x_stride, n_tok as u32, 0.0)?;
            }
            Ok(mats.len() as u32)
        } else {
            let mut disp = 0u32;
            let mut done = vec![false; mats.len()];
            for start in 0..mats.len() {
                if done[start] {
                    continue;
                }
                let ty = mats[start].0.ty;
                let mut grp: Vec<Ink2Mat> = Vec::with_capacity(4);
                for i in start..mats.len() {
                    if mats[i].0.ty == ty {
                        done[i] = true;
                        grp.push(mats[i].0.to_ink2_mat(mats[i].1.clone(), mats[i].0.rows));
                        if grp.len() == 4 {
                            self.q.gemv_multi(cmd, &grp, x, x_stride, n_tok as u32)?;
                            disp += 1;
                            grp.clear();
                        }
                    }
                }
                if !grp.is_empty() {
                    self.q.gemv_multi(cmd, &grp, x, x_stride, n_tok as u32)?;
                    disp += 1;
                }
            }
            Ok(disp)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn enc_controllers(
        &self,
        cmd: &mut CommandBatch<'_>,
        loop_idx: usize,
        ctrl_range: Range<usize>,
        cur: &BufferView,
        cur_c_stride: u32,
        norm_w: &BufferView,
        norm_w_c_stride: u32,
        out: &BufferView,
        out_c_stride: u32,
        n_tok: usize,
    ) -> Result<()> {
        let cfg = self.cfg();
        let d = cfg.hidden_size;
        let rank = cfg.loop_gate_rank;
        let cap_tok = self.s.cap_tok;
        let lp = &self.weights.loops[loop_idx];
        let msgs = self.s.msgs.as_ref().expect("loop msgs scratch");
        let ctrl_g = self.s.ctrl_g.as_ref().expect("loop ctrl_g scratch");
        let n_ctrls = ctrl_range.len();
        let c0 = ctrl_range.start;

        let msg_slice = |ci: usize| msgs.slice(ci * cap_tok * d * 4, n_tok * d * 4);
        let cur_slice = |local_i: usize| cur.slice(local_i * cur_c_stride as usize * 4, n_tok * d * 4);
        let g_slice = |local_i: usize| ctrl_g.slice(local_i * cap_tok * rank * 4, n_tok * rank * 4);
        let out_slice = |local_i: usize| out.slice(local_i * out_c_stride as usize * 4, n_tok * d * 4);

        stage_gate(cmd, "ctrl_down");
        if n_tok > INKLING2_METAL_MAX_WINDOW {
            let concat = self.s.ctrl_concat.as_ref().expect("loop ctrl_concat scratch");
            let mut disp = 0u32;
            for (li, ci) in ctrl_range.clone().enumerate() {
                let cs = cur_slice(li);
                let ms = msg_slice(ci);
                let cc = concat.slice(li * cap_tok * 2 * d * 4, n_tok * 2 * d * 4);
                self.o.ctrl_concat_rms(cmd, &cs, &ms, &cc, n_tok as u32, d as u32, d as u32, d as u32, (2 * d) as u32)?;
                disp += 1;
            }
            self.step(cmd, disp, "ctrl_concat")?;

            disp = 0;
            for (li, ci) in ctrl_range.clone().enumerate() {
                let cc = concat.slice(li * cap_tok * 2 * d * 4, n_tok * 2 * d * 4);
                let im = lp.ctrl_down[ci].to_ink2_mat(g_slice(li), rank as u32);
                self.q.gemm_prefill(cmd, &im, &cc, (2 * d) as u32, n_tok as u32, 0.0)?;
                disp += 1;
            }
            self.step(cmd, disp, "ctrl_down_mm")?;
        } else {
            let ctrl_inv = self.s.ctrl_inv.as_ref().expect("loop ctrl_inv scratch");
            let down_views: Vec<&BufferView> = ctrl_range.clone().map(|ci| &lp.ctrl_down[ci].view).collect();
            let first_ty = lp.ctrl_down[c0].ty;
            let same_down_ty = ctrl_range.clone().all(|ci| lp.ctrl_down[ci].ty == first_ty);
            if same_down_ty {
                let msg0 = msg_slice(c0);
                self.o.loop_ctrl_down(
                    cmd,
                    first_ty,
                    &down_views,
                    cur,
                    &msg0,
                    ctrl_inv,
                    ctrl_g,
                    n_tok as u32,
                    d as u32,
                    rank as u32,
                    cur_c_stride,
                    d as u32,
                    (cap_tok * d) as u32,
                    d as u32,
                    (cap_tok * rank) as u32,
                    rank as u32,
                )?;
                self.step(cmd, 2, "ctrl_down")?;
            } else {
                let mut inv_disp = 0u32;
                let mut dn_disp = 0u32;
                for (li, ci) in ctrl_range.clone().enumerate() {
                    let cs = cur_slice(li);
                    let ms = msg_slice(ci);
                    let invs = ctrl_inv.slice(li * cap_tok * 2 * 4, n_tok * 2 * 4);
                    let gs = g_slice(li);
                    self.o.loop_ctrl_down(
                        cmd,
                        lp.ctrl_down[ci].ty,
                        &[&lp.ctrl_down[ci].view],
                        &cs,
                        &ms,
                        &invs,
                        &gs,
                        n_tok as u32,
                        d as u32,
                        rank as u32,
                        0,
                        d as u32,
                        0,
                        d as u32,
                        0,
                        rank as u32,
                    )?;
                    inv_disp += 2;
                    dn_disp += 1;
                }
                let _ = inv_disp;
                self.step(cmd, dn_disp, "ctrl_down")?;
            }
        }

        stage_gate(cmd, "ctrl_apply");
        let g_ty = lp.ctrl_gain[c0].ty;
        let g_tr = lp.ctrl_gain[c0].transposed;
        let can_fuse_apply = n_ctrls > 1
            && ctrl_range.clone().all(|ci| {
                lp.ctrl_gain[ci].ty == g_ty
                    && lp.ctrl_forget[ci].ty == g_ty
                    && lp.ctrl_gain[ci].transposed == g_tr
                    && lp.ctrl_forget[ci].transposed == g_tr
            });

        if can_fuse_apply {
            let gains: Vec<&BufferView> = ctrl_range.clone().map(|ci| &lp.ctrl_gain[ci].view).collect();
            let forgets: Vec<&BufferView> = ctrl_range.clone().map(|ci| &lp.ctrl_forget[ci].view).collect();
            let msg0 = msg_slice(c0);
            self.o.loop_ctrl_apply_norm(
                cmd,
                g_ty,
                &gains,
                &forgets,
                g_tr,
                cur,
                &msg0,
                ctrl_g,
                Some(norm_w),
                out,
                n_tok as u32,
                d as u32,
                rank as u32,
                cur_c_stride,
                d as u32,
                (cap_tok * d) as u32,
                d as u32,
                (cap_tok * rank) as u32,
                rank as u32,
                out_c_stride,
                d as u32,
                norm_w_c_stride,
                cfg.rms_norm_eps,
            )?;
            self.step(cmd, 1, "ctrl_apply")?;
        } else {
            let mut disp = 0u32;
            for (li, ci) in ctrl_range.enumerate() {
                let cs = cur_slice(li);
                let ms = msg_slice(ci);
                let gs = g_slice(li);
                let os = out_slice(li);
                let nw = norm_w.slice(li * norm_w_c_stride as usize * 4, d * 4);
                let gm = &lp.ctrl_gain[ci];
                let fm = &lp.ctrl_forget[ci];
                if gm.ty == fm.ty && gm.transposed == fm.transposed {
                    self.o.loop_ctrl_apply_norm(
                        cmd,
                        gm.ty,
                        &[&gm.view],
                        &[&fm.view],
                        gm.transposed,
                        &cs,
                        &ms,
                        &gs,
                        Some(&nw),
                        &os,
                        n_tok as u32,
                        d as u32,
                        rank as u32,
                        0,
                        d as u32,
                        0,
                        d as u32,
                        0,
                        rank as u32,
                        0,
                        d as u32,
                        0,
                        cfg.rms_norm_eps,
                    )?;
                    disp += 1;
                } else {
                    return Err(EngineError::Unsupported(format!(
                        "mismatched controller gain/forget layout on ctrl {ci}"
                    )));
                }
            }
            self.step(cmd, disp, "ctrl_apply")?;
        }
        Ok(())
    }

    fn enc_moe(
        &self,
        cmd: &mut CommandBatch<'_>,
        lw: &Inkling2LayerWeights,
        x: &BufferView,
        n_tok: usize,
        skip_combine: bool,
    ) -> Result<()> {
        let cfg = self.cfg();
        let d = cfg.hidden_size as u32;
        let ff = cfg.expert_ff_dim as u32;
        let n_exp = cfg.n_experts as u32;
        let top_k = cfg.n_experts_used as u32;

        if n_tok as u32 <= INK2_ROUTER_PLAN_FUSED_MAX_TOK && self.router_fuse {
            stage_gate(cmd, "moe_router");
            self.q.router_plan_fused(
                cmd,
                lw.router.ty,
                &lw.router.view,
                lw.exp_probs_b.as_ref(),
                x,
                &self.s.exp_ids,
                &self.s.exp_wts,
                &self.s.moe_plan_dec,
                n_tok as u32,
                d,
                n_exp,
                top_k,
                d,
                cfg.expert_weights_scale,
                INKLING2_ROUTER_NORM_EPS,
                ff,
                lw.gate_up.ty,
                lw.down.ty,
                lw.down.packed,
            )?;
            self.step(cmd, 1, "moe_router")?;
            return self.enc_moe_experts(cmd, lw, x, n_tok, skip_combine);
        }
        stage_gate(cmd, "moe_router");
        self.q.router_select(
            cmd,
            lw.router.ty,
            &lw.router.view,
            lw.exp_probs_b.as_ref(),
            x,
            &self.s.exp_ids,
            &self.s.exp_wts,
            n_tok as u32,
            d,
            n_exp,
            top_k,
            d,
            cfg.expert_weights_scale,
            INKLING2_ROUTER_NORM_EPS,
        )?;
        self.step(cmd, 1, "moe_router")?;

        if n_tok > INKLING2_METAL_MAX_WINDOW {
            self.q.moe_plan_prefill(
                cmd,
                &self.s.exp_ids,
                &self.s.moe_plan_pf,
                &self.s.pair_tok,
                &self.s.pair_kslot,
                &self.s.mm_tiles,
                n_tok as u32,
                n_exp,
                top_k,
                ff,
                d,
                lw.gate_up.ty,
                lw.down.ty,
                self.moe_gv_max,
                self.s.max_tiles,
            )?;
            self.step(cmd, 1, "moe_plan")?;
            self.q.moe_prefill(
                cmd,
                lw.gate_up.ty,
                lw.gate_up.packed,
                &lw.gate_up.view,
                &lw.gate_up.scale,
                lw.gate_up.expert_stride,
                lw.gate_up.d_plane_stride,
                lw.down.ty,
                lw.down.packed,
                &lw.down.view,
                &lw.down.scale,
                lw.down.expert_stride,
                lw.down.d_plane_stride,
                x,
                &self.s.moe_plan_pf,
                &self.s.pair_tok,
                &self.s.pair_kslot,
                &self.s.mm_tiles,
                &self.s.moe_inter,
                &self.s.moe_partial,
                &self.s.exp_wts,
                &self.s.moe_out,
                n_tok as u32,
                d,
                ff,
                top_k,
                d,
                d,
                cfg.situ_beta,
                cfg.situ_linear_beta,
            )?;
            self.step(cmd, 5, "moe_prefill")?;
        } else {
            stage_gate(cmd, "moe_plan");
            self.q.moe_plan(
                cmd,
                &self.s.exp_ids,
                &self.s.exp_wts,
                &self.s.moe_plan_dec,
                n_tok as u32,
                n_exp,
                top_k,
                ff,
                d,
                lw.gate_up.ty,
                lw.down.ty,
                lw.down.packed,
            )?;
            self.step(cmd, 1, "moe_plan")?;
            return self.enc_moe_experts(cmd, lw, x, n_tok, skip_combine);
        }
        Ok(())
    }

    /// Decode-window expert stages after the plan: gate/up, down and (unless fused away) combine.
    fn enc_moe_experts(
        &self,
        cmd: &mut CommandBatch<'_>,
        lw: &Inkling2LayerWeights,
        x: &BufferView,
        n_tok: usize,
        skip_combine: bool,
    ) -> Result<()> {
        let cfg = self.cfg();
        let d = cfg.hidden_size as u32;
        let ff = cfg.expert_ff_dim as u32;
        let top_k = cfg.n_experts_used as u32;
        stage_gate(cmd, "moe_gate_up");
        self.q.moe_gate_up(
            cmd,
            lw.gate_up.ty,
            lw.gate_up.packed,
            &lw.gate_up.view,
            &lw.gate_up.scale,
            x,
            &self.s.moe_plan_dec,
            &self.s.moe_inter,
            n_tok as u32,
            d,
            ff,
            top_k,
            d,
            lw.gate_up.expert_stride,
            lw.gate_up.d_plane_stride,
            cfg.situ_beta,
            cfg.situ_linear_beta,
        )?;
        self.step(cmd, 1, "moe_gate_up")?;
        stage_gate(cmd, "moe_down");
        self.q.moe_down(
            cmd,
            lw.down.ty,
            lw.down.packed,
            &lw.down.view,
            &lw.down.scale,
            &self.s.moe_inter,
            &self.s.moe_plan_dec,
            &self.s.moe_partial,
            n_tok as u32,
            d,
            ff,
            top_k,
            lw.down.expert_stride,
            lw.down.d_plane_stride,
        )?;
        self.step(cmd, 1, "moe_down")?;
        if skip_combine {
            return Ok(());
        }
        stage_gate(cmd, "moe_combine");
        self.q.moe_combine(
            cmd,
            &self.s.moe_partial,
            &self.s.exp_wts,
            &self.s.moe_out,
            n_tok as u32,
            d,
            top_k,
            d,
        )?;
        self.step(cmd, 1, "moe_combine")?;
        Ok(())
    }

    fn enc_visits_with_cur(
        &self,
        cmd: &mut CommandBatch<'_>,
        segs: &[Seg],
        n_tok: usize,
        capture_taps: bool,
    ) -> Result<(Vec<usize>, BufferView)> {
        let cfg = self.cfg();
        let d = cfg.hidden_size;
        let nh = cfg.n_heads;
        let n_kv = cfg.n_kv_heads;
        let hd = cfg.head_dim;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let rel_dim = cfg.rel_dim;
        let rel_proj = cfg.rel_proj_dim();
        let conv_k = cfg.conv_kernel as u32;
        let hist_stride = cfg.conv_channels() as u32;
        let offs = cfg.conv_offsets();
        let conv_proj = cfg.conv_proj_dim();
        let cap_tok = self.s.cap_tok;
        let b = cfg.attn_res_block_size;
        let is_prefill = n_tok > INKLING2_METAL_MAX_WINDOW;
        let mix_slab_stride = (cap_tok * d) as u32;
        let block_t_stride = d as u32;

        let mut cur = StreamRef { view: self.s.stream_a.clone() };
        let alt = StreamRef { view: self.s.stream_b.clone() };
        let mut prelude = self.s.prelude.as_ref().map(|v| StreamRef { view: v.clone() });
        let mut bank_out = self.s.bank_out.as_ref().map(|v| StreamRef { view: v.clone() });

        let mut block_slots: Vec<usize> = Vec::new();
        let mut bank_slots: Vec<usize> = Vec::new();
        let mut prelude_blocks = 0usize;

        // Decode windows of one sequence fuse the single-threadgroup row kernels around each
        // visit (`ink2_row_fused`): the attention tail (post conv + FFN mix + FFN norm) and the
        // FFN tail (MoE combine + post conv), which is deferred into the next visit so it also
        // runs that visit's attention mix and norm. `LOOPY_INKLING2_ROW_FUSE=0` disables it.
        let fuse_rows = self.row_fuse
            && !is_prefill
            && segs.len() == 1
            && segs[0].r0 == 0
            && Inkling2OpsKernels::row_fused_fits(
                n_tok as u32,
                self.seqs[segs[0].seq].hist_rows as u32,
                conv_k,
            );
        struct PendingTail {
            conv_w: BufferView,
            resid: BufferView,
            out: BufferView,
            slot: usize,
        }
        let mut pending_tail: Option<PendingTail> = None;

        for (vi, v) in self.weights.schedule().iter().enumerate() {
            let lw = &self.weights.layers[v.phys];
            let mut is_loop_reset_visit = false;
            if cfg.has_loop() && v.phys == cfg.loop_start {
                if v.pass == 0 {
                    prelude_blocks = block_slots.len();
                    let pr = prelude.as_mut().expect("prelude stream");
                    std::mem::swap(&mut cur, pr);
                    is_loop_reset_visit = true;
                } else {
                    bank_slots = block_slots[prelude_blocks + 1..].to_vec();
                    block_slots.truncate(prelude_blocks);
                    let bo = bank_out.as_mut().expect("bank_out stream");
                    std::mem::swap(&mut cur, bo);
                    is_loop_reset_visit = true;
                }
            }

            let inp_sa: &BufferView = if is_loop_reset_visit {
                &prelude.as_ref().expect("prelude stream").view
            } else {
                &cur.view
            };

            let mut attn_mix_done = false;
            let mut attn_norm_done = false;
            // The fused tail's dispatch, still to be counted by the `attn_mix` step.
            let mut tail_mix_pending = false;
            if let Some(pt) = pending_tail.take() {
                let sg = &segs[0];
                let sq = &self.seqs[sg.seq];
                let taps_here = capture_taps
                    && self
                        .dspark
                        .as_ref()
                        .is_some_and(|ds| ds.config().target_layers.contains(&vi));
                let conv = RowFusedConv {
                    x: &self.s.moe_partial,
                    combine_wts: Some(&self.s.exp_wts),
                    top_k: cfg.n_experts_used as u32,
                    conv_w: &pt.conv_w,
                    resid: &pt.resid,
                    hist: &sq.conv[pt.slot],
                    out: &pt.out,
                    conv_k,
                    hist_rows: sq.hist_rows as u32,
                    hist_stride,
                    hist_off: offs[3] as u32,
                    pos0: sg.pos as u32,
                    scale: cfg.conv_out_scale(false),
                    mode: ConvMode::AddResid,
                };
                // DSpark tap layers take the fused mix too: the separate `mix` and `rms_norm`
                // kernels reduce in a different order, so verify windows would stop matching
                // one-token decode bit for bit.
                match lw.attn_res_query.as_ref() {
                    Some(res_q) if !is_loop_reset_visit => {
                        stage_gate(cmd, "ffn_tail_mix");
                        let boffs = self.block_offs(&block_slots, 0);
                        let n0v = self.s.normed.slice(0, n_tok * d * 4);
                        let with_norm = lw.is_swa && !v.has_messages;
                        let norm = if with_norm {
                            Some((lw.attn_norm.as_ref().expect("swa attn_norm"), &n0v, cfg.rms_norm_eps))
                        } else {
                            None
                        };
                        let mix = RowFusedMix {
                            blocks_arena: &self.s.blocks_arena,
                            block_byte_offs: &boffs,
                            queries: res_q,
                            n_queries: cfg.attn_res_queries(v.phys) as u32,
                            out: &self.s.mixed,
                            out_q_stride: mix_slab_stride,
                            norm,
                        };
                        self.o.row_fused(cmd, &conv, Some(&mix), n_tok as u32, d as u32)?;
                        attn_mix_done = true;
                        attn_norm_done = with_norm;
                        if taps_here {
                            // The tap copy below reads the conv output this kernel writes.
                            self.step(cmd, 1, "ffn_tail_mix")?;
                        } else {
                            tail_mix_pending = true;
                        }
                    }
                    _ => {
                        stage_gate(cmd, "ffn_tail");
                        self.o.row_fused(cmd, &conv, None, n_tok as u32, d as u32)?;
                        self.step(cmd, 1, "ffn_tail")?;
                    }
                }
            }

            if capture_taps {
                if let Some((ds, taps_buf)) = self.dspark.as_ref().zip(self.dspark_taps.as_ref()) {
                    let feat_stride = cap_tok * d;
                    let mut copied = 0u32;
                    for (fi, &tl) in ds.config().target_layers.iter().enumerate() {
                        if tl == vi {
                            let dst = taps_buf.slice(fi * feat_stride * 4, n_tok * d * 4);
                            ds.kernels().copy_f32(cmd, inp_sa, &dst, (n_tok * d) as u32)?;
                            copied += 1;
                        }
                    }
                    if copied > 0 {
                        if self.profiling {
                            self.dispatches.set(self.dispatches.get() + copied);
                            cmd.end_stage("dspark_tap")?;
                        } else {
                            self.dispatches.set(self.dispatches.get() + copied);
                        }
                    }
                }
            }

            stage_gate(cmd, "attn_mix");
            // 1. Attention residual mix (+ loop messages when v.has_messages).
            let mut mix_disp = u32::from(tail_mix_pending);
            if let Some(res_q) = lw.attn_res_query.as_ref().filter(|_| !attn_mix_done) {
                let boffs = self.block_offs(&block_slots, 0);
                let nq = cfg.attn_res_queries(v.phys) as u32;
                self.o.mix(
                    cmd,
                    &self.s.blocks_arena,
                    &boffs,
                    inp_sa,
                    res_q,
                    &self.s.mixed,
                    n_tok as u32,
                    d as u32,
                    nq,
                    block_t_stride,
                    d as u32,
                    d as u32,
                    mix_slab_stride,
                )?;
                mix_disp += 1;
            }
            if v.has_messages {
                let lp = &self.weights.loops[v.phys - cfg.loop_start];
                let boffs = self.block_offs(&bank_slots, 0);
                let bo = &bank_out.as_ref().expect("bank_out").view;
                let msgs = self.s.msgs.as_ref().expect("msgs");
                self.o.mix(
                    cmd,
                    &self.s.blocks_arena,
                    &boffs,
                    bo,
                    &lp.msg_query,
                    msgs,
                    n_tok as u32,
                    d as u32,
                    INKLING2_CTRL_COUNT as u32,
                    block_t_stride,
                    d as u32,
                    d as u32,
                    mix_slab_stride,
                )?;
                mix_disp += 1;
            }
            if mix_disp > 0 {
                self.step(cmd, mix_disp, "attn_mix")?;
            }

            // 2. Attention controllers + RMSNorms.
            let n0 = self.s.normed.slice(0, n_tok * d * 4);
            let n1 = self.s.normed.slice(cap_tok * d * 4, n_tok * d * 4);
            let n2 = self.s.normed.slice(2 * cap_tok * d * 4, n_tok * d * 4);
            let (in_q, in_k, in_v, shared_qkv) = if v.has_messages {
                let (mix_src, cur_c_stride) = if lw.attn_res_query.is_some() {
                    if lw.is_swa {
                        (&self.s.mixed, 0u32)
                    } else {
                        (&self.s.mixed, mix_slab_stride)
                    }
                } else {
                    (inp_sa, 0u32)
                };
                let (norm_w, norm_c_stride) = if lw.is_swa {
                    (lw.attn_norm.as_ref().expect("swa attn_norm"), 0u32)
                } else {
                    (lw.qkv_inp_norm_packed.as_ref().expect("full qkv_inp_norm"), d as u32)
                };
                self.enc_controllers(
                    cmd,
                    v.phys - cfg.loop_start,
                    0..3,
                    mix_src,
                    cur_c_stride,
                    norm_w,
                    norm_c_stride,
                    &self.s.normed,
                    mix_slab_stride,
                    n_tok,
                )?;
                (n0.clone(), n1.clone(), n2.clone(), false)
            } else if lw.is_swa && attn_norm_done {
                (n0.clone(), n0.clone(), n0.clone(), true)
            } else if lw.is_swa {
                let raw0 = if lw.attn_res_query.is_some() {
                    self.s.mixed.slice(0, n_tok * d * 4)
                } else {
                    inp_sa.clone()
                };
                stage_gate(cmd, "attn_norm");
                let w = lw.attn_norm.as_ref().expect("swa attn_norm");
                self.o.rms_norm(
                    cmd,
                    &raw0,
                    Some(w),
                    &n0,
                    d as u32,
                    n_tok as u32,
                    d as u32,
                    d as u32,
                    cfg.rms_norm_eps,
                )?;
                self.step(cmd, 1, "attn_norm")?;
                (n0.clone(), n0.clone(), n0.clone(), true)
            } else {
                let nw = lw.qkv_inp_norm_packed.as_ref().expect("full qkv_inp_norm");
                let r0 = if lw.attn_res_query.is_some() {
                    self.s.mixed.slice(0, n_tok * d * 4)
                } else {
                    inp_sa.clone()
                };
                let r1 = if lw.attn_res_query.is_some() {
                    self.s.mixed.slice(cap_tok * d * 4, n_tok * d * 4)
                } else {
                    inp_sa.clone()
                };
                let r2 = if lw.attn_res_query.is_some() {
                    self.s.mixed.slice(2 * cap_tok * d * 4, n_tok * d * 4)
                } else {
                    inp_sa.clone()
                };
                stage_gate(cmd, "attn_norm");
                self.o.rms_norm(cmd, &r0, Some(&nw.slice(0, d * 4)), &n0, d as u32, n_tok as u32, d as u32, d as u32, cfg.rms_norm_eps)?;
                self.o.rms_norm(cmd, &r1, Some(&nw.slice(d * 4, d * 4)), &n1, d as u32, n_tok as u32, d as u32, d as u32, cfg.rms_norm_eps)?;
                self.o.rms_norm(cmd, &r2, Some(&nw.slice(2 * d * 4, d * 4)), &n2, d as u32, n_tok as u32, d as u32, d as u32, cfg.rms_norm_eps)?;
                self.step(cmd, 3, "attn_norm")?;
                (n0.clone(), n1.clone(), n2.clone(), false)
            };

            stage_gate(cmd, "qkv_proj");
            // 3. QKV, gate, rel, sink, dynamic conv projections.
            let proj_disp = if shared_qkv {
                let mut list = vec![
                    (&lw.wq, self.s.q_buf.clone()),
                    (&lw.wk, self.s.k_raw.clone()),
                    (&lw.wv, self.s.v_raw.clone()),
                    (&lw.w_gate, self.s.gate_buf.clone()),
                    (&lw.rel, self.s.r_buf.clone()),
                    (&lw.sink_proj, self.s.sinks_buf.clone()),
                ];
                if !lw.is_swa {
                    if let (Some(kp), Some(kd)) = (&lw.k_conv_proj, &self.s.k_dyn) {
                        list.push((kp, kd.clone()));
                    }
                    if let (Some(vp), Some(vd)) = (&lw.v_conv_proj, &self.s.v_dyn) {
                        list.push((vp, vd.clone()));
                    }
                }
                self.enc_proj(cmd, &list, &in_q, d as u32, n_tok)?
            } else {
                let q_list = [
                    (&lw.wq, self.s.q_buf.clone()),
                    (&lw.w_gate, self.s.gate_buf.clone()),
                    (&lw.rel, self.s.r_buf.clone()),
                    (&lw.sink_proj, self.s.sinks_buf.clone()),
                ];
                let mut k_list = vec![(&lw.wk, self.s.k_raw.clone())];
                let mut v_list = vec![(&lw.wv, self.s.v_raw.clone())];
                if !lw.is_swa {
                    if let (Some(kp), Some(kd)) = (&lw.k_conv_proj, &self.s.k_dyn) {
                        k_list.push((kp, kd.clone()));
                    }
                    if let (Some(vp), Some(vd)) = (&lw.v_conv_proj, &self.s.v_dyn) {
                        v_list.push((vp, vd.clone()));
                    }
                }
                self.enc_proj(cmd, &q_list, &in_q, d as u32, n_tok)?
                    + self.enc_proj(cmd, &k_list, &in_k, d as u32, n_tok)?
                    + self.enc_proj(cmd, &v_list, &in_v, d as u32, n_tok)?
            };
            self.step(cmd, proj_disp, "qkv_proj")?;

            stage_gate(cmd, "attn_prep");
            // 4. Attention prep (clips, dynamic short conv, KV append).
            let slot = v.slot;
            let k_scale = cfg.conv_out_scale(!lw.is_swa);
            for sg in segs {
                let sq = &self.seqs[sg.seq];
                let r_q = self.s.q_buf.slice(sg.r0 * q_dim * 4, sg.len * q_dim * 4);
                let r_r = self.s.r_buf.slice(sg.r0 * rel_proj * 4, sg.len * rel_proj * 4);
                let r_kr = self.s.k_raw.slice(sg.r0 * kv_dim * 4, sg.len * kv_dim * 4);
                let r_vr = self.s.v_raw.slice(sg.r0 * kv_dim * 4, sg.len * kv_dim * 4);
                let kd = self.s.k_dyn.as_ref().map(|buf| buf.slice(sg.r0 * conv_proj * 4, sg.len * conv_proj * 4));
                let vd = self.s.v_dyn.as_ref().map(|buf| buf.slice(sg.r0 * conv_proj * 4, sg.len * conv_proj * 4));
                self.o.attn_prep(
                    cmd,
                    &r_q,
                    &r_r,
                    &r_kr,
                    &r_vr,
                    &lw.k_conv,
                    &lw.v_conv,
                    kd.as_ref().filter(|_| !lw.is_swa),
                    vd.as_ref().filter(|_| !lw.is_swa),
                    &lw.q_clip,
                    &lw.rel_clip,
                    &sq.conv[slot],
                    &sq.kv_k[slot],
                    &sq.kv_v[slot],
                    None,
                    sg.len as u32,
                    nh as u32,
                    n_kv as u32,
                    hd as u32,
                    rel_dim as u32,
                    conv_k,
                    sq.hist_rows as u32,
                    hist_stride,
                    offs[0] as u32,
                    offs[1] as u32,
                    sq.slot_kv_cap[slot],
                    q_dim as u32,
                    rel_proj as u32,
                    kv_dim as u32,
                    kv_dim as u32,
                    conv_proj as u32,
                    sg.pos as u32,
                    lw.is_swa,
                    cfg.qk_clip,
                    cfg.rel_clip,
                    cfg.rms_norm_eps,
                    k_scale,
                    cfg.log_scale_floor,
                    cfg.log_scale_alpha,
                )?;
            }
            self.step(cmd, segs.len() as u32, "attn_prep")?;

            stage_gate(cmd, "attention");
            // 5. Attention + sigmoid output gate.
            let part_row_bytes = self.s.max_attn_splits * nh * (hd + 2) * 4;
            let mut attn_disp = 0u32;
            if is_prefill {
                for sg in segs {
                    let sq = &self.seqs[sg.seq];
                    let r_q = self.s.q_buf.slice(sg.r0 * q_dim * 4, sg.len * q_dim * 4);
                    let r_r = self.s.r_buf.slice(sg.r0 * rel_proj * 4, sg.len * rel_proj * 4);
                    let r_s = self.s.sinks_buf.slice(sg.r0 * nh * 4, sg.len * nh * 4);
                    let r_g = self.s.gate_buf.slice(sg.r0 * q_dim * 4, sg.len * q_dim * 4);
                    let r_o = self.s.attn_out.slice(sg.r0 * q_dim * 4, sg.len * q_dim * 4);
                    self.o.attn_prefill(
                        cmd,
                        &r_q,
                        &r_r,
                        &r_s,
                        &r_g,
                        &lw.rel_bias,
                        &sq.kv_k[slot],
                        &sq.kv_v[slot],
                        &r_o,
                        sg.len as u32,
                        nh as u32,
                        n_kv as u32,
                        hd as u32,
                        rel_dim as u32,
                        lw.rel_extent,
                        cfg.sliding_window as u32,
                        sq.slot_kv_cap[slot],
                        q_dim as u32,
                        rel_proj as u32,
                        nh as u32,
                        q_dim as u32,
                        q_dim as u32,
                        sg.pos as u32,
                        lw.is_swa,
                    )?;
                    attn_disp += 1;
                }
            } else {
                let mut merges = Vec::with_capacity(segs.len());
                for sg in segs {
                    let sq = &self.seqs[sg.seq];
                    let r_q = self.s.q_buf.slice(sg.r0 * q_dim * 4, sg.len * q_dim * 4);
                    let r_r = self.s.r_buf.slice(sg.r0 * rel_proj * 4, sg.len * rel_proj * 4);
                    let r_s = self.s.sinks_buf.slice(sg.r0 * nh * 4, sg.len * nh * 4);
                    let r_g = self.s.gate_buf.slice(sg.r0 * q_dim * 4, sg.len * q_dim * 4);
                    let r_o = self.s.attn_out.slice(sg.r0 * q_dim * 4, sg.len * q_dim * 4);
                    let r_p = self.s.attn_part.slice(sg.r0 * part_row_bytes, sg.len * part_row_bytes);
                    if let Some(p) = self.o.attn_decode_split(
                        cmd,
                        &r_q,
                        &r_r,
                        &r_s,
                        &r_g,
                        &lw.rel_bias,
                        &sq.kv_k[slot],
                        &sq.kv_v[slot],
                        &r_p,
                        &r_o,
                        None,
                        sg.len as u32,
                        nh as u32,
                        n_kv as u32,
                        hd as u32,
                        rel_dim as u32,
                        lw.rel_extent,
                        cfg.sliding_window as u32,
                        sq.slot_kv_cap[slot],
                        q_dim as u32,
                        rel_proj as u32,
                        nh as u32,
                        q_dim as u32,
                        q_dim as u32,
                        sg.pos as u32,
                        (sg.pos + sg.len - 1) as u32,
                        lw.is_swa,
                    )? {
                        merges.push((r_p, r_g, r_o, p));
                    }
                    attn_disp += 1;
                }
                if !merges.is_empty() {
                    cmd.memory_barrier_buffers();
                    for (r_p, r_g, r_o, p) in merges {
                        self.o.attn_decode_merge(cmd, &r_p, &r_g, &r_o, None, &p)?;
                        attn_disp += 1;
                    }
                }
            }
            self.step(cmd, attn_disp, "attention")?;

            stage_gate(cmd, "attn_wo");
            // 6. Output projection.
            let o_disp = self.enc_proj(
                cmd,
                &[(&lw.wo, self.s.attn_proj.clone())],
                &self.s.attn_out,
                q_dim as u32,
                n_tok,
            )?;
            self.step(cmd, o_disp, "attn_wo")?;

            stage_gate(cmd, "attn_post_conv");
            // 7. Post-attention short conv + residual / new block push.
            let post_scale = cfg.conv_out_scale(false);
            let new_blk_slot = if v.starts_block {
                let sidx = if !cfg.has_loop() || v.phys < cfg.loop_start {
                    v.phys / b
                } else if v.phys < cfg.loop_end {
                    self.s.n_pre + (v.pass % 2) * self.s.n_core + (v.phys - cfg.loop_start) / b
                } else {
                    self.s.n_pre + 2 * self.s.n_core + (v.phys - cfg.loop_end) / b
                };
                Some(sidx)
            } else {
                None
            };
            let mode = if v.starts_block {
                ConvMode::StartsBlock
            } else {
                ConvMode::AddResid
            };
            if fuse_rows {
                stage_gate(cmd, "attn_tail");
                let sg = &segs[0];
                let sq = &self.seqs[sg.seq];
                if let Some(si) = new_blk_slot {
                    block_slots.push(si);
                }
                let boffs = self.block_offs(&block_slots, 0);
                let rx = self.s.attn_proj.slice(0, n_tok * d * 4);
                let rr = inp_sa.slice(0, n_tok * d * 4);
                let ro = alt.view.slice(0, n_tok * d * 4);
                let conv = RowFusedConv {
                    x: &rx,
                    combine_wts: None,
                    top_k: 0,
                    conv_w: &lw.attn_post_conv,
                    resid: &rr,
                    hist: &sq.conv[slot],
                    out: &ro,
                    conv_k,
                    hist_rows: sq.hist_rows as u32,
                    hist_stride,
                    hist_off: offs[2] as u32,
                    pos0: sg.pos as u32,
                    scale: post_scale,
                    mode,
                };
                let with_norm = !v.has_messages;
                let norm = if with_norm { Some((&lw.ffn_norm, &n0, cfg.rms_norm_eps)) } else { None };
                let mix = RowFusedMix {
                    blocks_arena: &self.s.blocks_arena,
                    block_byte_offs: &boffs,
                    queries: &lw.ffn_res_query,
                    n_queries: 1,
                    out: &self.s.mixed,
                    out_q_stride: mix_slab_stride,
                    norm,
                };
                self.o.row_fused(cmd, &conv, Some(&mix), n_tok as u32, d as u32)?;
                self.step(cmd, 1, "attn_tail")?;
                if v.has_messages {
                    let mix0 = self.s.mixed.slice(0, n_tok * d * 4);
                    self.enc_controllers(
                        cmd,
                        v.phys - cfg.loop_start,
                        INKLING2_CTRL_FFN..(INKLING2_CTRL_FFN + 1),
                        &mix0,
                        0,
                        &lw.ffn_norm,
                        0,
                        &n0,
                        0,
                        n_tok,
                    )?;
                }
            } else {
                for sg in segs {
                    let sq = &self.seqs[sg.seq];
                    let rx = self.s.attn_proj.slice(sg.r0 * d * 4, sg.len * d * 4);
                    let rr = inp_sa.slice(sg.r0 * d * 4, sg.len * d * 4);
                    let ro = alt.view.slice(sg.r0 * d * 4, sg.len * d * 4);
                    let bo = new_blk_slot.map(|si| {
                        self.s.blocks_arena.slice((si * cap_tok + sg.r0) * d * 4, sg.len * d * 4)
                    });
                    self.o.short_conv_resid(
                        cmd,
                        &rx,
                        &lw.attn_post_conv,
                        Some(&rr),
                        &sq.conv[slot],
                        &ro,
                        bo.as_ref(),
                        None,
                        sg.len as u32,
                        d as u32,
                        conv_k,
                        sq.hist_rows as u32,
                        hist_stride,
                        offs[2] as u32,
                        sg.pos as u32,
                        d as u32,
                        d as u32,
                        d as u32,
                        d as u32,
                        post_scale,
                        mode,
                    )?;
                }
                if let Some(si) = new_blk_slot {
                    block_slots.push(si);
                }
                self.step(cmd, segs.len() as u32, "attn_post_conv")?;

                stage_gate(cmd, "ffn_mix");
                // 8. FFN mix + optional controller + FFN RMSNorm.
                let boffs = self.block_offs(&block_slots, 0);
                self.o.mix(
                    cmd,
                    &self.s.blocks_arena,
                    &boffs,
                    &alt.view,
                    &lw.ffn_res_query,
                    &self.s.mixed,
                    n_tok as u32,
                    d as u32,
                    1,
                    block_t_stride,
                    d as u32,
                    d as u32,
                    mix_slab_stride,
                )?;
                self.step(cmd, 1, "ffn_mix")?;

                stage_gate(cmd, "ffn_norm");
                let mix0 = self.s.mixed.slice(0, n_tok * d * 4);
                if v.has_messages {
                    self.enc_controllers(
                        cmd,
                        v.phys - cfg.loop_start,
                        INKLING2_CTRL_FFN..(INKLING2_CTRL_FFN + 1),
                        &mix0,
                        0,
                        &lw.ffn_norm,
                        0,
                        &n0,
                        0,
                        n_tok,
                    )?;
                } else {
                    self.o.rms_norm(
                        cmd,
                        &mix0,
                        Some(&lw.ffn_norm),
                        &n0,
                        d as u32,
                        n_tok as u32,
                        d as u32,
                        d as u32,
                        cfg.rms_norm_eps,
                    )?;
                    self.step(cmd, 1, "ffn_norm")?;
                }
            }

            // 9. Routed MoE.
            self.enc_moe(cmd, lw, &n0, n_tok, fuse_rows)?;

            stage_gate(cmd, "ffn_post_conv");
            if fuse_rows {
                // 10. Deferred: MoE combine + post-FFN conv run fused at the next visit (or below).
                pending_tail = Some(PendingTail {
                    conv_w: lw.ffn_post_conv.clone(),
                    resid: alt.view.slice(0, n_tok * d * 4),
                    out: cur.view.slice(0, n_tok * d * 4),
                    slot,
                });
            } else {
                // 10. Post-FFN short conv + residual into `cur`.
                for sg in segs {
                    let sq = &self.seqs[sg.seq];
                    let rx = self.s.moe_out.slice(sg.r0 * d * 4, sg.len * d * 4);
                    let rr = alt.view.slice(sg.r0 * d * 4, sg.len * d * 4);
                    let ro = cur.view.slice(sg.r0 * d * 4, sg.len * d * 4);
                    self.o.short_conv_resid(
                        cmd,
                        &rx,
                        &lw.ffn_post_conv,
                        Some(&rr),
                        &sq.conv[slot],
                        &ro,
                        None,
                        None,
                        sg.len as u32,
                        d as u32,
                        conv_k,
                        sq.hist_rows as u32,
                        hist_stride,
                        offs[3] as u32,
                        sg.pos as u32,
                        d as u32,
                        d as u32,
                        d as u32,
                        0,
                        post_scale,
                        ConvMode::AddResid,
                    )?;
                }
                self.step(cmd, segs.len() as u32, "ffn_post_conv")?;
            }
        }

        if let Some(pt) = pending_tail.take() {
            let sg = &segs[0];
            let sq = &self.seqs[sg.seq];
            stage_gate(cmd, "ffn_tail");
            let conv = RowFusedConv {
                x: &self.s.moe_partial,
                combine_wts: Some(&self.s.exp_wts),
                top_k: cfg.n_experts_used as u32,
                conv_w: &pt.conv_w,
                resid: &pt.resid,
                hist: &sq.conv[pt.slot],
                out: &pt.out,
                conv_k,
                hist_rows: sq.hist_rows as u32,
                hist_stride,
                hist_off: offs[3] as u32,
                pos0: sg.pos as u32,
                scale: cfg.conv_out_scale(false),
                mode: ConvMode::AddResid,
            };
            self.o.row_fused(cmd, &conv, None, n_tok as u32, d as u32)?;
            self.step(cmd, 1, "ffn_tail")?;
        }

        Ok((block_slots, cur.view))
    }

    fn enc_head_norm(
        &self,
        cmd: &mut CommandBatch<'_>,
        cur: &BufferView,
        block_slots: &[usize],
        r0: usize,
        n_head: usize,
        capture_taps: bool,
    ) -> Result<()> {
        let cfg = self.cfg();
        let d = cfg.hidden_size;
        let boffs = self.block_offs(block_slots, r0);
        let cur_slice = cur.slice(r0 * d * 4, n_head * d * 4);
        let mixed0 = self.s.mixed.slice(0, n_head * d * 4);
        let normed0 = self.s.normed.slice(0, n_head * d * 4);
        self.o.mix(
            cmd,
            &self.s.blocks_arena,
            &boffs,
            &cur_slice,
            &self.weights.output_res_query,
            &mixed0,
            n_head as u32,
            d as u32,
            1,
            d as u32,
            d as u32,
            d as u32,
            (n_head * d) as u32,
        )?;
        self.step(cmd, 1, "out_mix")?;

        self.o.rms_norm(
            cmd,
            &mixed0,
            Some(&self.weights.output_norm),
            &normed0,
            d as u32,
            n_head as u32,
            d as u32,
            d as u32,
            cfg.rms_norm_eps,
        )?;
        self.step(cmd, 1, "out_norm")?;

        if capture_taps {
            if let Some((ds, taps_buf)) = self.dspark.as_ref().zip(self.dspark_taps.as_ref()) {
                let n_visits = cfg.n_visits();
                let feat_stride = self.s.cap_tok * d;
                let mut copied = 0u32;
                for (fi, &tl) in ds.config().target_layers.iter().enumerate() {
                    if tl == n_visits {
                        let dst = taps_buf.slice(fi * feat_stride * 4, n_head * d * 4);
                        ds.kernels().copy_f32(cmd, &normed0, &dst, (n_head * d) as u32)?;
                        copied += 1;
                    }
                }
                if copied > 0 {
                    self.step(cmd, copied, "dspark_tap")?;
                }
            }
        }
        Ok(())
    }

    fn enc_lm_head(
        &self,
        cmd: &mut CommandBatch<'_>,
        normed_in: &BufferView,
        n_head: usize,
        sampling: SamplingMode,
    ) -> Result<()> {
        let cfg = self.cfg();
        let d = cfg.hidden_size;
        let out_w = &self.weights.output;
        let n_rows = cfg.vocab_size_unpadded as u32;
        match sampling {
            SamplingMode::Greedy => {
                self.q.lm_head_argmax(
                    cmd,
                    out_w.ty,
                    &out_w.view,
                    &out_w.scale,
                    normed_in,
                    &self.s.lm_part,
                    &self.s.out_tok,
                    n_head as u32,
                    n_rows,
                    d as u32,
                    d as u32,
                )?;
                self.step(cmd, 2, "lm_head")?;
            }
            SamplingMode::Logits => {
                let logits_view = self
                    .s
                    .logits
                    .as_ref()
                    .expect("logits buffer pre-allocated")
                    .full_view();
                self.q.lm_head_logits(
                    cmd,
                    out_w.ty,
                    &out_w.view,
                    &out_w.scale,
                    normed_in,
                    &logits_view,
                    n_head as u32,
                    n_rows,
                    d as u32,
                    d as u32,
                    n_rows,
                    cfg.final_logit_softcap,
                )?;
                self.step(cmd, 1, "lm_head")?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn enc_head(
        &self,
        cmd: &mut CommandBatch<'_>,
        cur: &BufferView,
        block_slots: &[usize],
        r0: usize,
        n_head: usize,
        sampling: SamplingMode,
        capture_taps: bool,
    ) -> Result<()> {
        self.enc_head_norm(cmd, cur, block_slots, r0, n_head, capture_taps)?;
        let d = self.cfg().hidden_size;
        let normed0 = self.s.normed.slice(0, n_head * d * 4);
        self.enc_lm_head(cmd, &normed0, n_head, sampling)
    }

    /// Runs `tokens` (`1..=16`) through sequence 0 and returns one prediction per token.
    pub fn forward_window(
        &mut self,
        tokens: &[u32],
        sampling: SamplingMode,
    ) -> Result<ForwardWindowOutput> {
        self.forward_window_inner(tokens, sampling, false)
    }

    fn forward_window_inner(
        &mut self,
        tokens: &[u32],
        sampling: SamplingMode,
        capture_taps: bool,
    ) -> Result<ForwardWindowOutput> {
        let n = tokens.len();
        if n == 0 || n > INKLING2_METAL_MAX_WINDOW {
            return Err(EngineError::InvalidArgument(format!(
                "window of {n} tokens (must be 1..={INKLING2_METAL_MAX_WINDOW})"
            )));
        }
        self.warmup()?;
        self.check_tokens(0, tokens)?;
        if sampling == SamplingMode::Logits {
            self.s.ensure_logits(&self.device, self.cfg().vocab_size_unpadded)?;
        }

        let wall = Instant::now();
        let start = self.seqs[0].seq_len;
        Self::write_u32(&self.s.tok_ids, 0, tokens);
        self.dispatches.set(0);
        let mut cmd = self.begin("ink2_window")?;
        let tok_ids = self.s.tok_ids.slice(0, n * 4);
        self.enc_embed(&mut cmd, &tok_ids, n)?;
        let segs = [Seg { seq: 0, r0: 0, len: n, pos: start }];
        let (blocks, final_cur) = self.enc_visits_with_cur(&mut cmd, &segs, n, capture_taps)?;
        self.enc_head(&mut cmd, &final_cur, &blocks, 0, n, sampling, capture_taps)?;
        let disp = self.dispatches.get();
        let gpu_ms = self.finish(cmd.commit_async()?)?;
        if n == 1 {
            self.last_token_dispatches = disp;
        }
        self.seqs[0].seq_len += n;
        let wall_ms = wall.elapsed().as_secs_f64() * 1000.0;

        match sampling {
            SamplingMode::Greedy => Ok(ForwardWindowOutput {
                token_ids: Self::read_u32(&self.s.out_tok, 0, n),
                logits: None,
                gpu_ms,
                wall_ms,
            }),
            SamplingMode::Logits => {
                let mut ids = Vec::with_capacity(n);
                let mut last_logits = Vec::new();
                for r in 0..n {
                    let l = self.read_logits(r)?;
                    ids.push(argmax(&l));
                    if r + 1 == n {
                        last_logits = l;
                    }
                }
                Ok(ForwardWindowOutput {
                    token_ids: ids,
                    logits: Some(last_logits),
                    gpu_ms,
                    wall_ms,
                })
            }
        }
    }

    pub fn prefill(&mut self, tokens: &[u32], sampling: SamplingMode) -> Result<PrefillOutput> {
        self.warmup()?;
        // Reset first: the DSpark drafter cannot grow its KV cache while it still holds the
        // previous sequence.
        self.reset()?;
        self.ensure_seq_capacity(0, tokens.len() + 128)?;
        self.prefill_seq_with_dspark(0, tokens, sampling, self.dspark.is_some())
    }

    pub(crate) fn prefill_seq(
        &mut self,
        seq: usize,
        tokens: &[u32],
        sampling: SamplingMode,
    ) -> Result<PrefillOutput> {
        self.prefill_seq_with_dspark(seq, tokens, sampling, false)
    }

    fn prefill_seq_with_dspark(
        &mut self,
        seq: usize,
        tokens: &[u32],
        sampling: SamplingMode,
        use_dspark: bool,
    ) -> Result<PrefillOutput> {
        if tokens.is_empty() {
            return Err(EngineError::InvalidArgument(
                "prefill requires >= 1 token".into(),
            ));
        }
        self.warmup()?;
        self.check_tokens(seq, tokens)?;
        if sampling == SamplingMode::Logits {
            self.s.ensure_logits(&self.device, self.cfg().vocab_size_unpadded)?;
        }
        let use_dspark = use_dspark && seq == 0 && self.dspark.is_some() && self.dspark_taps.is_some();

        let wall = Instant::now();
        let mut gpu_ms = 0.0;
        let chunk = self.s.cap_tok;
        let d = self.cfg().hidden_size;
        let n_chunks = tokens.len().div_ceil(chunk);
        let dev = self.device.clone();
        let rs_target = self.weights.residency_set().cloned();
        let rs_dspark = use_dspark
            .then(|| self.dspark.as_ref().and_then(|ds| ds.weights().residency_set().cloned()))
            .flatten();
        let profiling = self.profiling;
        for (ci, ch) in tokens.chunks(chunk).enumerate() {
            let last = ci + 1 == n_chunks;
            let n = ch.len();
            let start = self.seqs[seq].seq_len;
            Self::write_u32(&self.s.tok_ids, 0, ch);
            self.dispatches.set(0);
            let mut cmd = if profiling {
                CommandBatch::begin_profiled(&dev, rs_target.as_ref(), Some("ink2_prefill"))?
            } else {
                CommandBatch::begin_concurrent(&dev, rs_target.as_ref(), Some("ink2_prefill"))?
            };
            if let Some(ref rs) = rs_dspark {
                cmd.add_residency_set(rs);
            }
            let tok_ids = self.s.tok_ids.slice(0, n * 4);
            self.enc_embed(&mut cmd, &tok_ids, n)?;
            let segs = [Seg { seq, r0: 0, len: n, pos: start }];
            let (blocks, final_cur) = self.enc_visits_with_cur(&mut cmd, &segs, n, use_dspark)?;
            if use_dspark {
                self.enc_head_norm(&mut cmd, &final_cur, &blocks, 0, n, true)?;
                if last {
                    let normed_last = self.s.normed.slice((n - 1) * d * 4, d * 4);
                    self.enc_lm_head(&mut cmd, &normed_last, 1, sampling)?;
                }
                let dispatches = &self.dispatches;
                let ds = self.dspark.as_mut().unwrap();
                let taps_buf = self.dspark_taps.as_ref().unwrap();
                ds.enc_inject(&mut cmd, taps_buf, (chunk * d) as u32, start, n, 0, |c, nd, st| {
                    record_step(dispatches, profiling, c, nd, st)
                })?;
            } else if last {
                self.enc_head(&mut cmd, &final_cur, &blocks, n - 1, 1, sampling, false)?;
            }
            gpu_ms += self.finish(cmd.commit_async()?)?;
            self.seqs[seq].seq_len += n;
        }
        if use_dspark {
            self.dspark_pending_inject = None;
        }
        let wall_ms = wall.elapsed().as_secs_f64() * 1000.0;
        let (next_token_id, logits) = match sampling {
            SamplingMode::Greedy => (Self::read_u32(&self.s.out_tok, 0, 1)[0], None),
            SamplingMode::Logits => {
                let l = self.read_logits(0)?;
                (argmax(&l), Some(l))
            }
        };
        let eff_gb_s = if gpu_ms > 0.0 {
            self.weights.gpu_bytes() as f64 * n_chunks as f64 / (gpu_ms * 1e6)
        } else {
            0.0
        };
        Ok(PrefillOutput {
            next_token_id,
            logits,
            prompt_tokens: tokens.len(),
            gpu_ms,
            wall_ms,
            eff_gb_s,
        })
    }

    pub(crate) fn step_seqs(&mut self, items: &[(usize, u32)]) -> Result<(Vec<u32>, f64)> {
        let n = items.len();
        if n == 0 || n > INKLING2_METAL_MAX_WINDOW {
            return Err(EngineError::InvalidArgument(format!(
                "batch step of {n} rows (1..={INKLING2_METAL_MAX_WINDOW})"
            )));
        }
        self.warmup()?;
        let mut segs = Vec::with_capacity(n);
        let mut toks = Vec::with_capacity(n);
        for (r, &(seq, tok)) in items.iter().enumerate() {
            if segs.iter().any(|s: &Seg| s.seq == seq) {
                return Err(EngineError::InvalidArgument(format!(
                    "sequence {seq} twice in one step"
                )));
            }
            self.check_tokens(seq, &[tok])?;
            segs.push(Seg {
                seq,
                r0: r,
                len: 1,
                pos: self.seqs[seq].seq_len,
            });
            toks.push(tok);
        }
        Self::write_u32(&self.s.tok_ids, 0, &toks);
        self.dispatches.set(0);
        let mut cmd = self.begin("ink2_batch_step")?;
        let tok_ids = self.s.tok_ids.slice(0, n * 4);
        self.enc_embed(&mut cmd, &tok_ids, n)?;
        let (blocks, final_cur) = self.enc_visits_with_cur(&mut cmd, &segs, n, false)?;
        self.enc_head(&mut cmd, &final_cur, &blocks, 0, n, SamplingMode::Greedy, false)?;
        let gpu_ms = self.finish(cmd.commit_async()?)?;
        for sg in &segs {
            self.seqs[sg.seq].seq_len += 1;
        }
        Ok((Self::read_u32(&self.s.out_tok, 0, n), gpu_ms))
    }

    fn encode_single_decode_prepared(&self, pos: usize) -> Result<PreparedCommandBatch> {
        let out_tok_in = self.s.out_tok.slice(0, 4);
        self.dispatches.set(0);
        let mut cmd = self.begin("ink2_decode")?;
        self.enc_embed(&mut cmd, &out_tok_in, 1)?;
        let segs = [Seg { seq: 0, r0: 0, len: 1, pos }];
        let (blocks, final_cur) = self.enc_visits_with_cur(&mut cmd, &segs, 1, false)?;
        self.enc_head(&mut cmd, &final_cur, &blocks, 0, 1, SamplingMode::Greedy, false)?;
        Ok(cmd.finish_encoding())
    }

    fn dspark_draft_step(&mut self, anchor: u32, n_draft: usize) -> Result<(Vec<u32>, Vec<f32>)> {
        let cap_tok = self.s.cap_tok;
        let d = self.cfg().hidden_size;
        let profiling = self.profiling;
        let pending = self.dspark_pending_inject.take();
        self.dispatches.set(0);
        let dev = self.device.clone();
        let rs_dspark = self
            .dspark
            .as_ref()
            .and_then(|ds| ds.weights().residency_set().cloned());
        let rs_target = self.weights.residency_set().cloned();
        let mut cmd = if profiling {
            CommandBatch::begin_profiled(&dev, rs_dspark.as_ref(), Some("ds_draft"))?
        } else {
            CommandBatch::begin_concurrent(&dev, rs_dspark.as_ref(), Some("ds_draft"))?
        };
        if let Some(ref rs) = rs_target {
            cmd.add_residency_set(rs);
        }
        {
            let dispatches = &self.dispatches;
            let weights = &self.weights;
            let taps_opt = self.dspark_taps.as_ref();
            let ds = self.dspark.as_mut().expect("dspark attached");
            if let Some((pos0, n_commit)) = pending {
                let taps_buf = taps_opt.expect("dspark taps buffer");
                ds.enc_inject(
                    &mut cmd,
                    taps_buf,
                    (cap_tok * d) as u32,
                    pos0,
                    n_commit,
                    0,
                    |c, nd, st| record_step(dispatches, profiling, c, nd, st),
                )?;
            }
            ds.enc_draft(&mut cmd, weights, anchor, n_draft, false, |c, nd, st| {
                record_step(dispatches, profiling, c, nd, st)
            })?;
        }
        let gpu_ms = self.finish(cmd.commit_async()?)?;
        self.decode_gpu_ms += gpu_ms;
        Ok(self.dspark.as_ref().unwrap().read_draft_toks_and_conf(n_draft))
    }

    fn build_dspark_policy(&self, cfg: &GenerateConfig) -> DSparkPolicy {
        let ds_cfg = self.dspark.as_ref().expect("dspark attached").config();
        let mut pcfg = DSparkPolicyConfig {
            min_draft: 1,
            gate: 0.85,
            headroom: 1,
            ..DSparkPolicyConfig::default()
        };
        if (cfg.draft_conf - DEFAULT_MTP_DRAFT_CONF).abs() > 1e-6 {
            pcfg.gate = cfg.draft_conf.max(0.0);
        }
        if let Ok(v) = std::env::var("LOOPY_DSPARK_GATE") {
            if let Ok(g) = v.trim().parse::<f32>() {
                pcfg.gate = g.max(0.0);
            }
        }
        if let Ok(v) = std::env::var("LOOPY_DSPARK_MIN_DRAFT") {
            if let Ok(m) = v.trim().parse::<usize>() {
                pcfg.min_draft = m;
            }
        }
        if let Ok(v) = std::env::var("LOOPY_DSPARK_HEADROOM") {
            if let Ok(h) = v.trim().parse::<usize>() {
                pcfg.headroom = h;
            }
        }
        let req_k = match cfg.spec_mode {
            SpecMode::Mtp { draft_len } => draft_len,
            _ => cfg.auto_mtp_draft_len,
        }
        .clamp(1, ds_cfg.max_draft());
        if env_flag("LOOPY_DSPARK_FIXED_K") {
            pcfg.min_draft = req_k;
            pcfg.gate = 0.0;
        }
        let mut policy = DSparkPolicy::new(pcfg, ds_cfg.max_draft());
        policy.cap_max_draft(req_k);
        policy
    }

    fn decode_greedy_pipelined<F>(
        &mut self,
        first_tok: u32,
        max_new: usize,
        mut on_token: F,
    ) -> Result<()>
    where
        F: FnMut(u32) -> bool,
    {
        if max_new == 0 {
            return Ok(());
        }
        self.check_tokens(0, &[first_tok])?;
        Self::write_u32(&self.s.out_tok, 0, &[first_tok]);
        let kv_cap = self.seqs[0].kv_cap_full;
        let prep0 = self.encode_single_decode_prepared(self.seqs[0].seq_len)?;
        self.last_token_dispatches = self.dispatches.get();
        let mut pending = prep0.commit_async()?;
        let mut produced = 0usize;

        loop {
            let pos_next = self.seqs[0].seq_len + 1;
            let more = produced + 1 < max_new && pos_next < kv_cap;
            let next_prep = if more {
                Some(self.encode_single_decode_prepared(pos_next)?)
            } else {
                None
            };
            let (t, rep) = pending.wait()?;
            self.decode_gpu_ms += t.gpu_ms;
            self.add_profile(rep);
            self.seqs[0].seq_len += 1;
            produced += 1;
            let tok = Self::read_u32(&self.s.out_tok, 0, 1)[0];
            let keep = on_token(tok);
            let Some(np) = next_prep else {
                break;
            };
            if !keep {
                drop(np);
                break;
            }
            pending = np.commit_async()?;
        }
        Ok(())
    }

    pub fn generate_with_callback<F>(
        &mut self,
        prompt_tokens: &[u32],
        cfg: &GenerateConfig,
        mut on_tokens: F,
    ) -> Result<GenerationOutput>
    where
        F: FnMut(&[u32]) -> bool,
    {
        if prompt_tokens.is_empty() {
            return Err(EngineError::InvalidArgument(
                "prompt cannot be empty".into(),
            ));
        }
        let greedy = cfg.sampling.is_greedy();
        let mode = if greedy {
            SamplingMode::Greedy
        } else {
            SamplingMode::Logits
        };
        let use_dspark = greedy
            && self.dspark.is_some()
            && matches!(cfg.spec_mode, SpecMode::Mtp { .. } | SpecMode::Auto);
        self.reset()?;
        // `LOOPY_INKLING2_TIMING_FAKE_CTX=N` (timing only, wrong output) continues decode at
        // position N after the prefill, over whatever the KV cache holds, so long-context decode
        // can be timed without a long prefill. Not for DSpark, whose drafter keeps its own cache.
        let fake_ctx = env_usize("LOOPY_INKLING2_TIMING_FAKE_CTX", 0);
        self.ensure_seq_capacity(0, prompt_tokens.len().max(fake_ctx) + cfg.max_tokens + 64)?;

        let t0 = Instant::now();
        self.warmup()?;
        self.reset()?;
        let pf = self.prefill_seq_with_dspark(0, prompt_tokens, mode, use_dspark)?;
        if fake_ctx > self.seqs[0].seq_len && !use_dspark {
            self.seqs[0].seq_len = fake_ctx;
        }
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let prefill_gpu_ms = pf.gpu_ms;
        if self.profiling {
            eprintln!("[inkling2-profile] prefill\n{}", self.profile_table());
            self.reset_profile();
        }

        let mut sampler = Sampler::new(cfg.sampling);
        let mut generated = Vec::with_capacity(cfg.max_tokens);
        let mut stop_reason = StopReason::Length;
        let mut spec_stats = SpecStats::default();
        let is_stop = |tok: u32| -> Option<StopReason> {
            if cfg.eos_token_id == Some(tok) {
                Some(StopReason::Eos)
            } else if cfg.stop_token_ids.contains(&tok) {
                Some(StopReason::Stop)
            } else {
                None
            }
        };

        let decode_start = Instant::now();
        self.decode_gpu_ms = 0.0;
        if cfg.max_tokens > 0 {
            let first = if greedy {
                pf.next_token_id
            } else {
                sampler.sample(pf.logits.as_deref().unwrap_or(&[]))
            };
            if let Some(r) = is_stop(first) {
                stop_reason = r;
            } else {
                generated.push(first);
                if !on_tokens(&[first]) {
                    stop_reason = StopReason::Stop;
                }
            }
        }

        if use_dspark && stop_reason == StopReason::Length && generated.len() < cfg.max_tokens {
            let mut policy = self.build_dspark_policy(cfg);
            let default_gate0 = if env_flag("LOOPY_DSPARK_FIXED_K")
                || ((cfg.draft_conf - DEFAULT_MTP_DRAFT_CONF).abs() > 1e-6
                    && cfg.draft_conf <= 0.0)
            {
                0.0
            } else {
                0.20
            };
            let gate0: f32 = std::env::var("LOOPY_DSPARK_GATE0")
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .unwrap_or(default_gate0)
                .max(0.0);
            let mut anchor = *generated.last().unwrap();
            let kv_cap = self.seqs[0].kv_cap_full;
            let trace = env_flag("LOOPY_DSPARK_TRACE");
            let mut tr_draft_wall = 0.0f64;
            let mut tr_draft_gpu = 0.0f64;
            let mut tr_ver_wall = 0.0f64;
            let mut tr_ver_gpu = 0.0f64;
            let mut tr_steps = 0usize;
            let mut tr_hist = [0usize; 16];
            let mut tr_win_hist = [0usize; 16];

            while stop_reason == StopReason::Length && generated.len() < cfg.max_tokens {
                if self.seqs[0].seq_len >= kv_cap {
                    break;
                }
                let remaining = cfg.max_tokens - generated.len();
                let room = kv_cap.saturating_sub(self.seqs[0].seq_len + 1);
                let k_req = policy.next_len(remaining).min(room);
                if k_req == 0 {
                    let out = self.forward_window(&[anchor], SamplingMode::Greedy)?;
                    self.decode_gpu_ms += out.gpu_ms;
                    let tok = out.token_ids[0];
                    if let Some(r) = is_stop(tok) {
                        stop_reason = r;
                        break;
                    }
                    generated.push(tok);
                    if !on_tokens(&[tok]) {
                        stop_reason = StopReason::Stop;
                    }
                    anchor = tok;
                    continue;
                }

                let td = Instant::now();
                let g0 = self.decode_gpu_ms;
                let (draft_toks, draft_conf) = self.dspark_draft_step(anchor, k_req)?;
                let d_gpu = self.decode_gpu_ms - g0;
                let d_wall = td.elapsed().as_secs_f64() * 1000.0;

                let v = if gate0 > 0.0 && draft_conf[0] < gate0 {
                    0
                } else {
                    policy.gate(&draft_conf).clamp(1, k_req).min(remaining - 1)
                };
                let mut win = Vec::with_capacity(1 + v);
                win.push(anchor);
                win.extend_from_slice(&draft_toks[..v]);

                let start = self.seqs[0].seq_len;
                let ver = self.forward_window_inner(&win, SamplingMode::Greedy, true)?;
                self.decode_gpu_ms += ver.gpu_ms;
                if trace {
                    tr_steps += 1;
                    tr_draft_wall += d_wall;
                    tr_draft_gpu += d_gpu;
                    tr_ver_wall += ver.wall_ms;
                    tr_ver_gpu += ver.gpu_ms;
                    tr_win_hist[win.len().min(15)] += 1;
                }

                let mut accepted = 0usize;
                let mut n_commit = 0usize;
                let mut next_anchor = anchor;
                let mut emitted = Vec::with_capacity(1 + v);
                for (j, &g) in ver.token_ids.iter().enumerate().take(v + 1) {
                    n_commit = j + 1;
                    let draft_match = j < v && draft_toks[j] == g;
                    if draft_match {
                        accepted += 1;
                    }
                    if let Some(r) = is_stop(g) {
                        stop_reason = r;
                        break;
                    }
                    generated.push(g);
                    emitted.push(g);
                    let budget_hit = generated.len() >= cfg.max_tokens;
                    if j == v || !draft_match || budget_hit {
                        next_anchor = g;
                        break;
                    }
                }
                if trace {
                    tr_hist[accepted.min(15)] += 1;
                }
                if !emitted.is_empty() && !on_tokens(&emitted) {
                    stop_reason = StopReason::Stop;
                }

                self.seqs[0].seq_len = start + n_commit;
                self.dspark_pending_inject = Some((start, n_commit));
                spec_stats.verify_steps += 1;
                spec_stats.mtp_steps += 1;
                spec_stats.drafted += v;
                spec_stats.accepted += accepted;
                policy.observe(v, accepted);
                anchor = next_anchor;
            }
            if trace && tr_steps > 0 {
                let s = tr_steps as f64;
                let wall_tot = decode_start.elapsed().as_secs_f64() * 1000.0;
                let max_h = tr_hist.iter().rposition(|&c| c > 0).unwrap_or(0);
                let max_w = tr_win_hist.iter().rposition(|&c| c > 0).unwrap_or(0);
                eprintln!(
                    "[dspark-trace] steps={} wall={:.1}ms ({:.2}ms/step) draft_w={:.2}ms draft_g={:.2}ms (cpu={:.2}ms) | ver_w={:.2}ms ver_g={:.2}ms (cpu={:.2}ms) | acc_hist={:?} win_hist={:?}",
                    tr_steps,
                    wall_tot,
                    wall_tot / s,
                    tr_draft_wall / s,
                    tr_draft_gpu / s,
                    (tr_draft_wall - tr_draft_gpu) / s,
                    tr_ver_wall / s,
                    tr_ver_gpu / s,
                    (tr_ver_wall - tr_ver_gpu) / s,
                    &tr_hist[..=max_h],
                    &tr_win_hist[..=max_w],
                );
            }
        } else {
            let pipelined = std::env::var("LOOPY_INKLING2_PIPE").map_or(true, |v| v.trim() != "0");
            if greedy
                && pipelined
                && !self.profiling
                && stop_reason == StopReason::Length
                && generated.len() < cfg.max_tokens
            {
                let max_new = cfg.max_tokens - generated.len();
                let first = *generated.last().unwrap();
                self.decode_greedy_pipelined(first, max_new, |tok| {
                    if let Some(r) = is_stop(tok) {
                        stop_reason = r;
                        return false;
                    }
                    generated.push(tok);
                    if !on_tokens(&[tok]) {
                        stop_reason = StopReason::Stop;
                        return false;
                    }
                    generated.len() < cfg.max_tokens
                })?;
            }

            while stop_reason == StopReason::Length && generated.len() < cfg.max_tokens {
                let cur = *generated.last().unwrap();
                let out = self.forward_window(&[cur], mode)?;
                self.decode_gpu_ms += out.gpu_ms;
                let tok = if greedy {
                    out.token_ids[0]
                } else {
                    sampler.sample(out.logits.as_deref().unwrap_or(&[]))
                };
                if let Some(r) = is_stop(tok) {
                    stop_reason = r;
                    break;
                }
                generated.push(tok);
                if !on_tokens(&[tok]) {
                    stop_reason = StopReason::Stop;
                }
            }
        }

        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
        let decode_toks = generated.len().saturating_sub(1);
        let decode_tok_s = if decode_ms > 0.0 && decode_toks > 0 {
            decode_toks as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let prefill_tok_s = if prefill_ms > 0.0 {
            prompt_tokens.len() as f64 / (prefill_ms / 1000.0)
        } else {
            0.0
        };
        let active = self.weights.active_bytes_per_token() as f64;
        if self.profiling {
            eprintln!(
                "[inkling2-profile] decode ({} tokens)\n{}",
                decode_toks,
                self.profile_table()
            );
        }

        Ok(GenerationOutput {
            token_ids: generated,
            prompt_tokens: prompt_tokens.len(),
            reused_prefix_tokens: 0,
            ttft_ms: prefill_ms,
            prefill_ms,
            prefill_gpu_ms,
            prefill_eff_gb_s: pf.eff_gb_s,
            decode_ms,
            decode_tok_s,
            prefill_tok_s,
            decode_eff_gb_s: decode_tok_s * active / 1e9,
            spec_stats,
            stop_reason,
        })
    }
}

fn record_step(
    dispatches: &Cell<u32>,
    profiling: bool,
    cmd: &mut CommandBatch<'_>,
    n_disp: u32,
    stage: &str,
) -> Result<()> {
    dispatches.set(dispatches.get() + n_disp);
    cmd.set_suppress(false);
    if profiling {
        cmd.end_stage(stage)?;
    } else if !timing_knobs().no_barrier && !timing_knobs().nobar_after.iter().any(|t| t == stage) {
        cmd.memory_barrier_buffers();
    }
    Ok(())
}

/// Timing-only experiment knobs; both make results wrong.
/// `LOOPY_INKLING2_TIMING_NOBAR=1` drops the barrier between stages.
/// `LOOPY_INKLING2_TIMING_SKIP=moe_down,attention` drops the dispatches of the named stages.
/// `LOOPY_INKLING2_TIMING_NOBAR_AFTER=moe_down,attn_wo` drops only the barriers after the named stages.
struct TimingKnobs {
    no_barrier: bool,
    skip: Vec<String>,
    nobar_after: Vec<String>,
}

fn timing_knobs() -> &'static TimingKnobs {
    static K: std::sync::OnceLock<TimingKnobs> = std::sync::OnceLock::new();
    K.get_or_init(|| TimingKnobs {
        no_barrier: env_flag("LOOPY_INKLING2_TIMING_NOBAR"),
        skip: std::env::var("LOOPY_INKLING2_TIMING_SKIP")
            .unwrap_or_default()
            .split(',')
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty())
            .collect(),
        nobar_after: std::env::var("LOOPY_INKLING2_TIMING_NOBAR_AFTER")
            .unwrap_or_default()
            .split(',')
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty())
            .collect(),
    })
}

/// Marks the start of a named stage for `LOOPY_INKLING2_TIMING_SKIP`.
fn stage_gate(cmd: &CommandBatch<'_>, stage: &str) {
    let k = timing_knobs();
    if !k.skip.is_empty() && k.skip.iter().any(|t| t == stage) {
        cmd.set_suppress(true);
    }
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}
