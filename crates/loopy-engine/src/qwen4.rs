//! Qwen4-35B-A3B (`qwen4exp`) inference engine on Metal.
//!
//! Mirrors the public API of the CUDA `CudaQwen4Engine` so that `loopy run` and `loopy bench`
//! drive both. Kernels come from `loopy_metal::qwen4_quant` (weights) and
//! `loopy_metal::qwen4_ops` (everything else); the plan is `docs/qwen4_metal_port.md`.
//!
//! - Decode encodes a whole token into command buffers with routing on the GPU and no mid-token
//!   readback. Only the argmax token comes back to the CPU, which needs it to hash the next
//!   token's PLE rows. The greedy loop is pipelined: token N+1's embedding and layer 0 are
//!   committed (reading token N's argmax straight from GPU memory) before the CPU has seen
//!   token N; the rest of token N+1 is committed once the CPU has gathered its PLE rows.
//! - Windows of 2..=16 tokens run the decode kernels with `T = n` (bitwise equal per token), so
//!   verify windows give exactly the tokens of one-token decode.
//! - Prefill runs chunks of up to `LOOPY_QWEN4_PREFILL_CHUNK` (default 2048, less for a context
//!   above 49152 positions, see `default_prefill_chunk`) tokens through the
//!   simdgroup GEMMs, grouped MoE GEMMs, batched GDN and tiled causal attention.
//! - GDN conv/SSM states and the PLE conv state live in A/B arenas: every kernel reads arena
//!   `parity` and writes `1 - parity`; the engine flips `parity` after each committed step. A
//!   rejected verify suffix is undone by replaying the kept rows from the old arena (the GDN
//!   inputs of each layer are kept per layer for that).
//! - Built-in MTP (`blk.40`) drafts on the GPU: the draft chain feeds each argmax back as the
//!   next MTP input without a CPU round trip. MTP KV positions written by drafts are rewritten
//!   with the trunk's hidden states once the verify has accepted them.
//! - Several sequences can share one window (`Seg`): token-wise kernels run once over all rows,
//!   while GDN, PLE fusion and attention run per sequence on that sequence's state. The batch
//!   engine (`qwen4_batch.rs`) uses this for continuous batching.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use loopy_core::{Qwen4Config, Sampler, SuffixDrafter, SuffixDrafterConfig};
use loopy_gguf::LoraAdapter;
use loopy_metal::{encode_lora_apply, MetalLoraPair};
use loopy_metal::qwen4_ops::{
    q4o_attn_partial_floats, qwen4_rope_inv_freq, GdnBufs, GdnChunkScratch, IndexerBufs,
    PleFusionBufs, Q4oHcCombineParams, QsaAttnBufs, QsaAttnFusedBufs, QsaPrepBufs, QsaShape,
    Qwen4OpsKernels, Qwen4PleGather, Q4oRouterParams, Q4O_ATTN_SPLIT_KEYS, Q4O_PLE_HIST,
};
use loopy_metal::qwen4_quant::{
    Q4Epilogue, Q4HcShape, Q4Mat, Q4Weight, Qwen4QuantKernels, Q4Q_HC_MAX_POLLS, Q4Q_MOE_SLOTS,
    Q4Q_PLAN_SLOTS, Q4Q_PLAN_WORDS,
};
use loopy_metal::{
    BufferView, CommandBatch, MetalBuffer, MetalDevice, PendingCommandBatch, PreparedCommandBatch,
    QuantType, ResidencySet, StageStats,
};

use crate::error::{EngineError, Result};
use crate::kv_offload::{KvOffload, KvOffloadStats, KvOffloadTarget};
use loopy_metal::qwen4_ops::Q4O_SEL_HEADER;
use crate::qwen4_weights::{
    Qwen4AttnWeights, Qwen4GdnWeights, Qwen4HcWeights, Qwen4LayerWeights, Qwen4MoeLayerWeights,
    Qwen4QsaWeights, Qwen4Tensor, Qwen4Weights,
};
use crate::{
    EngineConfig, ForwardWindowOutput, GenerateConfig, GenerationOutput, PrefillOutput,
    SamplingMode, SpecMode, SpecStats, StopReason,
};

/// Largest window that runs the decode/verify kernels (`T = n`).
pub const QWEN4_METAL_MAX_WINDOW: usize = 16;
/// Prefill chunk of a single-stream engine (`LOOPY_QWEN4_PREFILL_CHUNK`). Its scratch is about
/// 0.3 MB per token, so the batch engine uses `DEFAULT_BATCH_PREFILL_CHUNK` to leave room for
/// 16 slots under the 14 GiB wired limit.
const DEFAULT_PREFILL_CHUNK: usize = 2048;

/// Prefill chunk for a context of `kv_cap` positions when `LOOPY_QWEN4_PREFILL_CHUNK` is unset.
/// The chunk's scratch grows with the context too (the indexer scores are `chunk * kv_cap`
/// bytes), so a large context takes a smaller chunk to leave the memory to the caches.
fn default_prefill_chunk(kv_cap: usize) -> usize {
    match kv_cap {
        0..=49152 => DEFAULT_PREFILL_CHUNK,
        49153..=131072 => 1024,
        _ => 512,
    }
}
pub(crate) const DEFAULT_BATCH_PREFILL_CHUNK: usize = 2048;
const MOE_RENORM_EPS: f32 = 6.103_515_6e-5; // 2^-14
/// Leading vocabulary rows the MTP draft LM head scans (`LOOPY_QWEN4_DRAFT_VOCAB`, 0 = all).
/// The head also scans the rows of every context token outside it (`DraftCtx`). Verify
/// recomputes every position with the full head, so neither changes the output.
const DEFAULT_DRAFT_VOCAB: usize = 32768;
/// MTP confidence gate when `LOOPY_QWEN4_SPEC_GATE` is unset (see `SpecGate`).
const DEFAULT_SPEC_GATE: &str = "p:0.3";
/// Plain decode cost assumed by `--spec auto` before it has measured one (ms per token).
const DEFAULT_PLAIN_MS_PER_TOK: f64 = 18.9;
/// MTP steps `--spec auto` runs before it may switch MTP off.
const AUTO_MIN_MTP_STEPS: usize = 12;
/// Prefill MoE experts with at most this many (token, slot) pairs run the GEMV class.
const DEFAULT_MOE_GV_MAX: u32 = 4;
/// Prefill windows up to this many rows run hc_down with narrow row tiles (more threadgroups).
/// `hc_down_pf_split` beats `hc_down_narrow` across pp40..pp512, so narrow tiles default off (0).
const DEFAULT_HC_NARROW_MAX: usize = 0;
/// Largest prefill window where stream-split `hc_down_pf_split` beats `hc_down_prefill` (1024).
const DEFAULT_HC_PF_SPLIT_MAX: usize = 1024;

/// Counter slots of the split decode HC, one per call in round-robin order.
const HC_SYNC_SLOTS: usize = 64;

/// Row tile of the narrow prefill hc_down for a window of `n` rows (`LOOPY_QWEN4_HC_NARROW_TM`
/// overrides it).
fn hc_narrow_tm(n: usize) -> u32 {
    match env_usize("LOOPY_QWEN4_HC_NARROW_TM", 0) {
        8 => 8,
        16 => 16,
        _ if n <= 64 => 8,
        _ => 16,
    }
}

pub(crate) fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

fn env_f64(name: &str, default: f64) -> f64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v.trim() == "1")
}

fn env_list(name: &str) -> Vec<String> {
    std::env::var(name)
        .unwrap_or_default()
        .split(',')
        .map(|x| x.trim().to_string())
        .filter(|x| !x.is_empty())
        .collect()
}

/// How the trunk kernels of one encode pass are chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// `T <= 16`: decode/verify kernels (token t bitwise equal to a 1-token call).
    Seq,
    /// `T > 16`: prefill GEMMs.
    Prefill,
}

fn mode_for(n: usize) -> Mode {
    if n <= QWEN4_METAL_MAX_WINDOW {
        Mode::Seq
    } else {
        Mode::Prefill
    }
}

/// Rows `r0..r0+len` of a window that belong to sequence `seq`, at positions `pos..`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Seg {
    pub seq: usize,
    pub r0: usize,
    pub len: usize,
    pub pos: usize,
}

/// Which attention layer an encode targets: a trunk layer or the MTP layer.
#[derive(Clone, Copy, Debug)]
enum AttnLayer {
    Trunk(usize),
    Mtp,
}

fn shared(dev: &MetalDevice, bytes: usize, label: &str) -> Result<Arc<MetalBuffer>> {
    Ok(dev.alloc_shared_zeroed(bytes.max(16).next_multiple_of(16), Some(label))?)
}

/// Activation scratch for windows of up to `cap_tok` tokens.
struct Scratch {
    cap_tok: usize,
    res_hc: BufferView,
    hc_li: BufferView,
    inv: BufferView,
    /// Normed `res_hc` and `SiLU(hc_li[..n_lr])` of the decode HC path, `[16][hc_dim]` / `[16][n_lr]`.
    hc_xn: BufferView,
    hc_lo: BufferView,
    /// Stream partials of the split-by-stream decode HC, `[16][4][hc_li_stride]`.
    hc_part: BufferView,
    /// Work counters of the split HC (`HC_SYNC_SLOTS` slots of 4 u32).
    hc_sync: BufferView,
    cur: BufferView,
    /// Shared scratch arena aliasing disjoint QSA, PLE prefill, MoE and (unless `gdn_chunk`) GDN buffers.
    _sub_arena: Arc<MetalBuffer>,
    qkvz: BufferView,
    ba: BufferView,
    /// Per-GDN-layer inputs of windows of up to 16 tokens, kept for verify replay.
    gdn_qkvz_l: BufferView,
    gdn_ba_l: BufferView,
    gdn_out: BufferView,
    qg: BufferView,
    k: BufferView,
    v: BufferView,
    idx_q: BufferView,
    idx_k: BufferView,
    qsa_q: BufferView,
    attn_out: BufferView,
    attn_part: BufferView,
    /// Floats of `attn_part` per window row.
    attn_part_row: usize,
    /// Atomic u32 counters for fused QSA last-TG split merge (256 u32s).
    attn_sync: BufferView,
    scores: BufferView,
    score_row: usize,
    sel: BufferView,
    router_logits: BufferView,
    topk_ids: BufferView,
    topk_w: BufferView,
    moe_inter: BufferView,
    sh_gate: BufferView,
    ys: BufferView,
    plan: BufferView,
    pf_plan: BufferView,
    /// v2 prefill MoE plan (`moe2_plan`); its own buffer so the indirect arguments sit at a
    /// fixed offset.
    pf_plan2: BufferView,
    ple_emb: BufferView,
    ple_key: BufferView,
    ple_val: BufferView,
    /// Dedicated PLE normed buffer for decode/verify/replay (`<= QWEN4_METAL_MAX_WINDOW` rows),
    /// never aliased with prefill intermediates.
    ple_normed_seq: BufferView,
    /// Aliased PLE normed buffer for prefill (`n > QWEN4_METAL_MAX_WINDOW`).
    ple_normed_pf: BufferView,
    tok_ids: BufferView,
    out_tok: BufferView,
    lm_scratch: BufferView,
    logits: BufferView,
    taps: Option<BufferView>,
    mtp: Option<MtpScratch>,
}

/// MTP buffers: the `[e ; h]` input, saved trunk hidden states and token lists.
struct MtpScratch {
    /// f32 `[cap_tok][4][2d]`.
    eh_in: BufferView,
    /// Trunk `res_hc` (`h_nextn`) of the last verify window, `[16][hc_dim]`.
    h_saved: BufferView,
    /// u32 MTP input tokens for prefill and refresh passes, `[cap_tok]`.
    tok: BufferView,
    /// u32 draft chain `[cur_tok, d_1, ..., d_16]`.
    draft: BufferView,
    /// f32 confidence of each draft `[16][4]` (see `Qwen4OpsKernels::argmax_merge`).
    conf: BufferView,
}

impl Scratch {
    #[allow(clippy::too_many_arguments)]
    fn alloc(
        dev: &MetalDevice,
        cfg: &Qwen4Config,
        cap_tok: usize,
        kv_cap: usize,
        shape: &QsaShape,
        n_gdn: usize,
        with_mtp: bool,
        gdn_uses_moe_scratch: bool,
        attn_keys: usize,
    ) -> Result<Self> {
        let c = cap_tok;
        let w = QWEN4_METAL_MAX_WINDOW;
        let d = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hcd = cfg.hc_dim();
        let f = |n: usize, label: &str| -> Result<BufferView> { Ok(shared(dev, n * 4, label)?.full_view()) };
        let li_stride = cfg.hc_low_rank + hc;
        let qkvz_w = cfg.ssm_conv_channels() + cfg.ssm_value_dim();
        let ba_w = 2 * cfg.ssm_time_step_rank;
        let n_head_q = cfg.n_heads * cfg.head_dim;
        // `attn_keys`: the most keys one token attends to.
        let max_splits = attn_keys.div_ceil(Q4O_ATTN_SPLIT_KEYS as usize);
        let score_row = (kv_cap / shape.kpool.max(1) as usize).next_multiple_of(4);
        let slots = Q4Q_MOE_SLOTS as usize;
        let top_k = cfg.n_experts_used;
        let pf_words = Qwen4QuantKernels::moe_prefill_plan_words(c as u32, top_k as u32);
        let lm_bytes = Qwen4QuantKernels::lm_head_scratch_bytes(w as u32, cfg.vocab_size as u32);
        let taps = if env_flag("LOOPY_QWEN4_DEBUG_TAPS") {
            Some(f(2 * cfg.n_trunk_layers * hcd + d, "q4_taps")?)
        } else {
            None
        };
        let attn_part_row = q4o_attn_partial_floats(1, max_splits, cfg.n_heads);
        let mtp = if with_mtp {
            Some(MtpScratch {
                eh_in: f(c * hc * 2 * d, "q4_mtp_eh_in")?,
                h_saved: f(w * hcd, "q4_mtp_h_saved")?,
                tok: f(c, "q4_mtp_tok")?,
                draft: f(w + 1, "q4_mtp_draft")?,
                conf: f(w * 4, "q4_mtp_conf")?,
            })
        } else {
            None
        };

        struct ArenaLayout {
            cur: usize,
            max: usize,
        }
        impl ArenaLayout {
            fn new() -> Self {
                Self { cur: 0, max: 0 }
            }
            fn reset(&mut self) {
                self.cur = 0;
            }
            fn alloc_floats(&mut self, floats: usize) -> (usize, usize) {
                let off = loopy_metal::align_up(self.cur, 256);
                let len = (floats * 4).max(16);
                self.cur = off + len;
                self.max = self.max.max(self.cur);
                (off, len)
            }
        }

        let mut al = ArenaLayout::new();
        // QSA region
        let qg_r = al.alloc_floats(c * 2 * n_head_q);
        let k_r = al.alloc_floats(c * cfg.n_kv_heads * cfg.head_dim);
        let v_r = al.alloc_floats(c * cfg.n_kv_heads * cfg.value_dim);
        let idx_q_r = al.alloc_floats(c * cfg.indexer_n_heads * cfg.indexer_head_dim);
        let idx_k_r = al.alloc_floats(c * cfg.indexer_head_dim);
        let qsa_q_r = al.alloc_floats(c * n_head_q);
        let attn_out_r = al.alloc_floats(c * cfg.n_heads * cfg.value_dim);
        let scores_r = al.alloc_floats(c * score_row);
        let sel_r = al.alloc_floats(c * shape.sel_stride());

        // PLE prefill region
        al.reset();
        let ple_key_r = al.alloc_floats(c * hcd);
        let ple_val_r = al.alloc_floats(c * d);
        let ple_normed_pf_r = al.alloc_floats(c * hcd);

        // MoE region (also reused by hc_down_pf_split `ys`)
        al.reset();
        let router_logits_r = al.alloc_floats(c * cfg.n_experts);
        let topk_ids_r = al.alloc_floats(c * top_k);
        let topk_w_r = al.alloc_floats(c * top_k);
        let moe_inter_r = al.alloc_floats(c * slots * cfg.expert_ff);
        let sh_gate_r = al.alloc_floats(c.next_multiple_of(4));
        let ys_r = al.alloc_floats(c * slots * d);
        let moe_end = al.cur;

        // GDN region
        al.cur = if gdn_uses_moe_scratch { moe_end } else { 0 };
        let qkvz_r = al.alloc_floats(c * qkvz_w);
        let ba_r = al.alloc_floats(c * ba_w);
        let gdn_out_r = al.alloc_floats(c * cfg.ssm_value_dim());

        let sub_arena = shared(dev, al.max.max(256), "q4_sub_arena")?;
        let av = |(off, len): (usize, usize)| sub_arena.view(off, len);

        Ok(Self {
            cap_tok: c,
            res_hc: f(c * hcd, "q4_res_hc")?,
            hc_li: f(c * li_stride, "q4_hc_li")?,
            inv: f(c * hc, "q4_inv")?,
            hc_xn: f(w * hcd, "q4_hc_xn")?,
            hc_lo: f(w * cfg.hc_low_rank, "q4_hc_lo")?,
            hc_part: f(w * hc * li_stride, "q4_hc_part")?,
            hc_sync: f(4 * HC_SYNC_SLOTS, "q4_hc_sync")?,
            cur: f(c * d, "q4_cur")?,
            qkvz: av(qkvz_r),
            ba: av(ba_r),
            gdn_qkvz_l: f(n_gdn.max(1) * w * qkvz_w, "q4_gdn_qkvz_l")?,
            gdn_ba_l: f(n_gdn.max(1) * w * ba_w, "q4_gdn_ba_l")?,
            gdn_out: av(gdn_out_r),
            qg: av(qg_r),
            k: av(k_r),
            v: av(v_r),
            idx_q: av(idx_q_r),
            idx_k: av(idx_k_r),
            qsa_q: av(qsa_q_r),
            attn_out: av(attn_out_r),
            attn_part: f(w * attn_part_row, "q4_attn_part")?,
            attn_part_row,
            attn_sync: f(256, "q4_attn_sync")?,
            scores: av(scores_r),
            score_row,
            sel: av(sel_r),
            router_logits: av(router_logits_r),
            topk_ids: av(topk_ids_r),
            topk_w: av(topk_w_r),
            moe_inter: av(moe_inter_r),
            sh_gate: av(sh_gate_r),
            ys: av(ys_r),
            plan: f(Q4Q_PLAN_WORDS, "q4_plan")?,
            pf_plan: f(pf_words, "q4_pf_plan")?,
            pf_plan2: f(Qwen4QuantKernels::moe2_plan_words(c as u32, top_k as u32), "q4_pf_plan2")?,
            ple_emb: f(c * cfg.ple_dim().max(1), "q4_ple_emb")?,
            ple_key: av(ple_key_r),
            ple_val: av(ple_val_r),
            ple_normed_seq: f(w * hcd, "q4_ple_normed_seq")?,
            ple_normed_pf: av(ple_normed_pf_r),
            _sub_arena: sub_arena,
            tok_ids: f(c, "q4_tok_ids")?,
            out_tok: f(w, "q4_out_tok")?,
            lm_scratch: shared(dev, lm_bytes, "q4_lm_scratch")?.full_view(),
            logits: f(w * cfg.vocab_size, "q4_logits")?,
            taps,
            mtp,
        })
    }
}

struct GdnState {
    conv: [BufferView; 2],
    /// Both entries are the same view when the sequence updates the SSM state in place (batch
    /// slots, which never roll back).
    ssm: [BufferView; 2],
}

struct QsaCache {
    k: BufferView,
    v: BufferView,
    k_raw: BufferView,
    k_pool: BufferView,
    /// Layer index in the K/V offload store (trunk attention layers, in order).
    slot: usize,
}

/// Recurrent state, caches and token history of one sequence.
pub(crate) struct SeqState {
    gdn: Vec<Option<GdnState>>,
    state_buf: Arc<MetalBuffer>,
    qsa: Vec<Option<QsaCache>>,
    mtp_qsa: Option<QsaCache>,
    ple_conv: Option<[BufferView; 2]>,
    shape: QsaShape,
    kv_cap: usize,
    parity: usize,
    history: Vec<u32>,
    seq_len: usize,
    /// K/V offload: where the store goes, and the store itself once the caches exist. With it
    /// on, every trunk attention layer's `k`/`v` view is the same scratch cache.
    offload_target: Option<KvOffloadTarget>,
    offload: Option<KvOffload>,
    /// Rows of each layer's `k_raw` ring (capped at `kv_cap`). The prep kernel only reads the
    /// raw rows of the block that straddles a call's first position, so the ring needs one
    /// call's rows plus a block.
    raw_rows: usize,
}

impl SeqState {
    /// `ab_ssm`: separate SSM arenas (needed for verify rollback); otherwise in place.
    /// `max_rows` is the most positions one forward call writes.
    #[allow(clippy::too_many_arguments)]
    fn new(dev: &MetalDevice, cfg: &Qwen4Config, kv_cap: usize, ab_ssm: bool, with_mtp: bool, offload_target: Option<KvOffloadTarget>, max_rows: usize) -> Result<Self> {
        let conv_bytes = cfg.ssm_conv_history() * cfg.ssm_conv_channels() * 4;
        let ssm_bytes = cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size * 4;
        let n_gdn = cfg.layers.iter().take(cfg.n_trunk_layers).filter(|l| l.is_recurrent).count();
        let per_gdn = 2 * conv_bytes + if ab_ssm { 2 } else { 1 } * ssm_bytes;
        let ple_bytes = if cfg.has_ple() { Q4O_PLE_HIST * cfg.hc_dim() * 4 } else { 0 };
        let buf = shared(dev, n_gdn * per_gdn + 2 * ple_bytes, "q4_seq_state")?;
        let mut off = 0usize;
        let mut take = |b: usize| {
            let v = buf.view(off, b);
            off += b;
            v
        };
        let mut gdn = Vec::with_capacity(cfg.n_trunk_layers);
        for l in cfg.layers.iter().take(cfg.n_trunk_layers) {
            if l.is_recurrent {
                let conv = [take(conv_bytes), take(conv_bytes)];
                let s0 = take(ssm_bytes);
                let s1 = if ab_ssm { take(ssm_bytes) } else { s0.clone() };
                gdn.push(Some(GdnState { conv, ssm: [s0, s1] }));
            } else {
                gdn.push(None);
            }
        }
        let ple_conv = if ple_bytes > 0 { Some([take(ple_bytes), take(ple_bytes)]) } else { None };
        let mut st = Self {
            gdn,
            state_buf: buf.clone(),
            qsa: Vec::new(),
            mtp_qsa: None,
            ple_conv,
            shape: QsaShape::from_config(cfg, 256),
            kv_cap: 0,
            parity: 0,
            history: Vec::new(),
            seq_len: 0,
            offload_target,
            offload: None,
            raw_rows: (max_rows.max(QWEN4_METAL_MAX_WINDOW) + 64).next_multiple_of(128),
        };
        st.alloc_kv(dev, cfg, kv_cap, with_mtp)?;
        Ok(st)
    }

    /// (Re)allocates the attention caches for `kv_cap` positions. Drops their contents.
    fn alloc_kv(&mut self, dev: &MetalDevice, cfg: &Qwen4Config, kv_cap: usize, with_mtp: bool) -> Result<()> {
        let kv_cap = kv_cap.max(256).next_multiple_of(128);
        let hd = cfg.head_dim;
        let idx_hd = cfg.indexer_head_dim;
        let kv_bytes = cfg.n_kv_heads * kv_cap * hd * 2;
        let raw_bytes = self.raw_rows.min(kv_cap) * idx_hd * 4;
        let pool_bytes = (kv_cap / 4) * idx_hd * 4;
        let per = 2 * kv_bytes + raw_bytes + pool_bytes;
        let n_trunk = cfg.layers.iter().take(cfg.n_trunk_layers).filter(|l| !l.is_recurrent).count();
        self.qsa.clear();
        self.mtp_qsa = None;
        self.offload = None;
        // Offload: one K/V scratch cache for the trunk layers (the MTP layer keeps its own).
        let offload = self.offload_target.is_some();
        let total = if offload { 2 * kv_bytes + n_trunk * (raw_bytes + pool_bytes) + with_mtp as usize * per } else { (n_trunk + with_mtp as usize) * per };
        let buf = shared(dev, total, "q4_kv")?;
        let mut off = 0usize;
        let mut take = |b: usize| {
            let v = buf.view(off, b);
            off += b;
            v
        };
        let scratch = if offload { Some((take(kv_bytes), take(kv_bytes))) } else { None };
        let mut slot = 0usize;
        for l in cfg.layers.iter().take(cfg.n_trunk_layers) {
            if l.is_recurrent {
                self.qsa.push(None);
                continue;
            }
            let (k, v) = match &scratch {
                Some((k, v)) => (k.clone(), v.clone()),
                None => (take(kv_bytes), take(kv_bytes)),
            };
            self.qsa.push(Some(QsaCache { k, v, k_raw: take(raw_bytes), k_pool: take(pool_bytes), slot }));
            slot += 1;
        }
        if with_mtp {
            self.mtp_qsa = Some(QsaCache { k: take(kv_bytes), v: take(kv_bytes), k_raw: take(raw_bytes), k_pool: take(pool_bytes), slot: 0 });
        }
        self.shape = QsaShape::from_config(cfg, kv_cap as u32);
        if let Some(target) = &self.offload_target {
            // The caches are f16 `[n_kv_heads][cap][hd]`.
            self.offload = Some(KvOffload::new(target, n_trunk, cfg.n_kv_heads, kv_cap, hd * 2, hd * 2, self.shape.kpool as usize)?);
        }
        self.kv_cap = kv_cap;
        Ok(())
    }

    fn reset(&mut self) {
        // Only the input arena of the next step needs zeros; clear both to keep it simple.
        self.state_buf.zero();
        self.parity = 0;
        self.history.clear();
        self.seq_len = 0;
    }
}

/// Output-head rows of context tokens (prompt and output) outside the draft shortlist, copied
/// byte for byte from `output.weight`, so the MTP draft head scans the shortlist plus every token
/// the sequence has used. Drafts only; verify always scans the full head.
struct DraftCtx {
    /// `[cap][row_bytes]` copies of output-head rows.
    w: BufferView,
    /// u32 `[cap]`: vocabulary id of each copied row.
    ids: BufferView,
    row_bytes: usize,
    cap: usize,
    n: usize,
    /// Bitset over the vocabulary of ids already copied.
    present: Vec<u64>,
}

/// Confidence gate of the MTP verify (`LOOPY_QWEN4_SPEC_GATE=<signal>:<t1>[,<t2>...]`): draft j
/// joins the verify window only if it and every draft before it reach threshold `t[min(j, len-1)]`.
/// `margin` is the draft head's best logit minus the best logit of every other partial, `p` the
/// softmax of the best over the partial maxima. A window of one row is a plain decode step.
/// Default `p:0.3`: past it a 2-token window (about 24.5 ms) pays for itself against a 1-token
/// one (18.5 ms) plus the draft. `off` verifies every draft.
#[derive(Clone, Debug)]
struct SpecGate {
    margin: bool,
    thr: Vec<f32>,
}

impl SpecGate {
    fn from_env() -> Option<Self> {
        let v = std::env::var("LOOPY_QWEN4_SPEC_GATE").unwrap_or_else(|_| DEFAULT_SPEC_GATE.into());
        let (sig, t) = v.trim().split_once(':')?;
        let thr: Vec<f32> = t.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        if thr.is_empty() || !(sig == "margin" || sig == "p") {
            return None;
        }
        Some(Self { margin: sig == "margin", thr })
    }

    fn pass(&self, j: usize, c: [f32; 4]) -> bool {
        let v = if self.margin { c[0] - c[1] } else { 1.0 / c[2] };
        v >= self.thr[j.min(self.thr.len() - 1)]
    }
}

struct PreEncodedMtp {
    pos: usize,
    start: usize,
    k: usize,
    n: usize,
    parity: usize,
    h_draft_row: usize,
    refresh: Option<(usize, usize)>,
    merge_na: Option<usize>,
    ca_dispatches: u32,
    cd: PreparedCommandBatch,
    ca: PreparedCommandBatch,
}

/// Verify bookkeeping encoded at the start of the next GPU submission.
#[derive(Clone, Debug, Default)]
struct PendingCommit {
    /// Replay `n_keep` rows of the last verify window from the old arena into the new one.
    replay: Option<usize>,
    /// MTP pass over `(h_saved[i], mtp.tok[i])` for `i < n` at MTP positions `pos..`.
    refresh: Option<(usize, usize)>,
}

/// Rows of an f32 `[T][width]` buffer: `rows(view, t0, n, width)`.
fn rows(v: &BufferView, t0: usize, n: usize, width: usize) -> BufferView {
    v.slice(t0 * width * 4, n * width * 4)
}

#[derive(Default)]
struct Qwen4LayerLora {
    qkv_gate: Option<MetalLoraPair>,
    ssm_out: Option<MetalLoraPair>,
    attn_q: Option<MetalLoraPair>,
    attn_k: Option<MetalLoraPair>,
    attn_v: Option<MetalLoraPair>,
    attn_output: Option<MetalLoraPair>,
}

struct MetalQwen4Lora {
    layers: Vec<Qwen4LayerLora>,
    h: Arc<MetalBuffer>,
    y: Arc<MetalBuffer>,
    max_tok: usize,
}

impl MetalQwen4Lora {
    fn layer(&self, il: usize) -> Option<&Qwen4LayerLora> {
        self.layers.get(il)
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_inplace(
        &self,
        cache: &loopy_metal::PipelineCache,
        cmd: &CommandBatch<'_>,
        pair: &MetalLoraPair,
        x: &BufferView,
        x_stride: usize,
        y: &BufferView,
        y_stride: usize,
        n: usize,
    ) -> Result<()> {
        if n > self.max_tok {
            return Err(EngineError::InvalidConfig(format!(
                "LoRA batch size {n} exceeds allocated max_tok {}",
                self.max_tok
            )));
        }
        encode_lora_apply(cache, cmd, pair, x, x_stride, y, y_stride, &self.h.full_view(), n, false)?;
        cmd.memory_barrier_buffers();
        Ok(())
    }
}

pub struct MetalQwen4Engine {
    weights: Arc<Qwen4Weights>,
    device: MetalDevice,
    config: EngineConfig,
    q: Qwen4QuantKernels,
    o: Qwen4OpsKernels,
    ple: Option<Qwen4PleGather>,
    hc_shape: Q4HcShape,
    inv_freq: BufferView,
    /// Index of each trunk GDN layer among the GDN layers (`usize::MAX` for QSA layers).
    gdn_idx: Vec<usize>,
    /// First trunk layer with PLE fusion (part B of a pipelined decode token starts here).
    ple_layer: usize,
    seqs: Vec<SeqState>,
    s: Scratch,
    warmed_up: bool,
    dispatches: Cell<u32>,
    last_token_dispatches: u32,
    profiling: bool,
    profile: BTreeMap<String, StageStats>,
    /// Debug: ops that use the decode kernels inside prefill (`LOOPY_QWEN4_PF_SEQ=hc,proj,...`).
    pf_seq: Vec<String>,
    /// Timing experiment: kernel classes left out of decode (`LOOPY_QWEN4_SKIP=hc,moe,...`).
    /// The output is garbage; only the time per token means something.
    skip: Vec<String>,
    decode_gpu_ms: f64,
    // MTP speculation (sequence 0 only).
    mtp_on: bool,
    /// Row of `h_saved` that holds the trunk hidden state of the last committed position.
    h_draft_row: usize,
    /// True once `h_saved[h_draft_row]` matches the current sequence state and adapter.
    h_saved_valid: bool,
    mtp_kv_len: usize,
    draft_rows: u32,
    pending: PendingCommit,
    /// Async submissions whose timing has not been collected yet.
    inflight: Vec<PendingCommandBatch>,
    plain_ms_per_tok: f64,
    /// Exact prefill: prompts up to this many tokens run as 16-token decode windows.
    exact_prefill_max: usize,
    /// Windows up to this many rows run MoE with the per-token kernels instead of a plan and the
    /// grouped kernels (both give the same bits; the per-token form skips two dispatches).
    moe_token_max: usize,
    /// hc_up_collapse reads the inverse RMS hc_down wrote (`LOOPY_QWEN4_HC_INV=0` recomputes it).
    hc_inv_buf: bool,
    /// Windows of 2..=16 tokens run HC as hc_norm + hc_down_xn + hc_up_xn with this many rows per
    /// half (0: always the fused hc_down/hc_up_collapse pair, which one token keeps using). Both
    /// give the same bits. `LOOPY_QWEN4_HC_XN`.
    hc_xn_rows: u32,
    /// Rows per half of hc_down_xn for windows of 8 or more rows (batch steps;
    /// `LOOPY_QWEN4_HC_XN_BIG`). Same bits as any other value.
    hc_xn_rows_big: u32,
    /// Decode/verify windows run HC split by stream (hcs_down + hcs_up) with this many halves per
    /// row (`LOOPY_QWEN4_HC_S`, default 1, 0 = off). It sets the summation order, so it is the
    /// same for every window size. Rows per half: `LOOPY_QWEN4_HC_S_R` for 1 row,
    /// `LOOPY_QWEN4_HC_S_R2` for 2 to 7, `LOOPY_QWEN4_HC_S_RBIG` from 8 (grid only, same bits).
    hc_s_ks: u32,
    hc_s_r: u32,
    hc_s_r2: u32,
    hc_s_rbig: u32,
    /// Output columns per half of hcs_up: `LOOPY_QWEN4_HC_S_UPJ` for 1 row (default 1),
    /// `LOOPY_QWEN4_HC_S_UPJ2` from 2 rows (default 2; 4 is cut to 2 above 4 rows). Grid only,
    /// same bits.
    hc_s_upj: u32,
    hc_s_upj2: u32,
    /// Windows of at least this many rows compute lo once in the last hcs_down threadgroup of the
    /// one-dispatch split HC (`LOOPY_QWEN4_HC_S_FIN`, 0 = never, the default). Same bits.
    hc_s_fin: usize,
    /// Windows of at least this many rows run the split HC as hcs_down_fin + hcs_up_lo (two
    /// dispatches, no wait) instead of the one-dispatch form (`LOOPY_QWEN4_HC_S_TWO`, default 8,
    /// 0 = never). From 8 rows the waiting hcs_up threadgroups slow the hcs_down ones. Same bits.
    hc_s_two: usize,
    /// The split HC shares up tiles in one dispatch
    /// (`LOOPY_QWEN4_HC_FUSE`, default on, 0 = two dispatches); same bits either way.
    hc_fuse: bool,
    /// Readiness polls per helper. Zero leaves every up tile to the last producer.
    hc_spin_cap: u32,
    hc_slot: Cell<u32>,
    /// Prefill MoE: experts with at most this many pairs take the GEMV class of the v2 plan
    /// (`LOOPY_QWEN4_MOE_GV`); `LOOPY_QWEN4_MOE_V1=1` runs the original 32-pair tiles instead.
    moe_gv_max: u32,
    /// Token group cap of the GEMV class (`LOOPY_QWEN4_MOE_GV_NT`, default the smallest that holds
    /// `moe_gv_max`; every value gives the same bits).
    moe_gv_nt: u32,
    /// Prefill MoE: routed experts with 49+ pairs take 64-pair tiles (`LOOPY_QWEN4_MOE_T64=0`
    /// turns them off; the bits do not change).
    moe_t64: bool,
    moe_v1: bool,
    /// Prefill windows up to this many rows run hc_down with 8- or 16-row tiles
    /// (`LOOPY_QWEN4_HC_NARROW`, 0 = off; same bits as the 32-row kernel).
    hc_narrow_max: usize,
    /// Batch steps gather the PLE rows of their slots on several threads
    /// (`LOOPY_QWEN4_PAR_GATHER=0`: one at a time).
    par_gather: bool,
    /// Print a CPU/GPU time split of every batch step (`LOOPY_QWEN4_STEP_TIMING=1`).
    step_timing: bool,
    /// MTP steps queue the draft and the verify window's layers before the PLE layer back to
    /// back, and encode the rest of the window while the GPU runs them (`LOOPY_QWEN4_SPEC_PIPE`).
    spec_pipe: bool,
    /// K/V offload is on: the engine waits for the GPU before each trunk attention, so the
    /// pipelined decode and speculation paths (which encode ahead) are off.
    kv_offload: bool,
    /// Poll for the GPU at offload syncs instead of sleeping (`LOOPY_QWEN4_KV_OFFLOAD_SPIN=0`
    /// turns it off).
    kv_offload_spin: bool,
    /// Threads for the row copies of one offload sync (`LOOPY_QWEN4_KV_OFFLOAD_THREADS`,
    /// default 4 or the core count if lower).
    kv_offload_threads: usize,
    /// The MTP refresh of accepted rows and the next draft row run as one MTP window
    /// (`LOOPY_QWEN4_MTP_MERGE`).
    mtp_merge: bool,
    /// Timing experiment: no barriers between dependent steps (`LOOPY_QWEN4_NOBARRIER=1`). The
    /// output is garbage; only the time means something.
    no_barrier: bool,
    /// Timing experiment: stages whose closing barrier is dropped (`LOOPY_QWEN4_NOBARRIER_AT`).
    nb_stages: Vec<String>,
    /// The per-token MoE gate/up runs the router top-k in its prologue instead of a separate
    /// select dispatch (same bits; `LOOPY_QWEN4_ROUTE_GU=0` goes back to the select dispatch).
    pub route_in_gate_up: bool,
    /// Dispatches and barriers per stage name, counted while `count_stages` is on.
    count_stages: bool,
    stage_counts: std::cell::RefCell<BTreeMap<String, (u64, u64)>>,
    /// Context rows for the draft head (`LOOPY_QWEN4_DRAFT_CTX`, capacity
    /// `LOOPY_QWEN4_DRAFT_CTX_CAP` rows).
    draft_ctx: Option<DraftCtx>,
    /// GPU ms of the MTP steps of the current generation (drafts and verify windows).
    spec_gpu_ms: f64,
    /// The draft head writes the confidence of each draft (`conf`), for the speculation policy
    /// and the log.
    draft_conf: bool,
    /// Print one line per MTP step with the drafts' confidence and how many were accepted
    /// (`LOOPY_QWEN4_SPEC_LOG=1`; `=2` also computes the drafts' full-vocabulary logits).
    spec_log: usize,
    /// Full-vocabulary logits of drafts 0..4 (`LOOPY_QWEN4_SPEC_LOG=2`).
    spec_dbg_logits: Option<BufferView>,
    /// Routed expert ids of every trunk layer of the last window, `[layer][16][top_k]`
    /// (`LOOPY_QWEN4_SPEC_LOG=3`, for the expert overlap of verify windows).
    spec_dbg_topk: Option<BufferView>,
    spec_gate: Option<SpecGate>,
    /// Encode the 1-row verify tail next to the full one before the draft is read.
    spec_gate_pre: bool,
    /// MTP steps of the current generation whose gate let no draft into the verify window.
    gated_steps: usize,
    /// Wall ms of the last MTP step from its first encode: verify encoded, draft done, verify
    /// committed, verify done; then the GPU ms of draft, part A and part B (for `SPECLOG`).
    spec_times: [f64; 7],
    attn_sync_slot: Cell<u32>,
    /// Pairwise 2-token MoE deduplication in decode/verify (`LOOPY_QWEN4_MOE_PAIR`, default on).
    /// Stream-split prefill `hc_down` up to this window size (`LOOPY_QWEN4_HC_PF_SPLIT`, default on
    /// for `n <= LOOPY_QWEN4_HC_PF_SPLIT_MAX` = 1024).
    hc_pf_split: bool,
    hc_pf_split_max: usize,
    /// Use narrow `TN = 8/16` MMA tiles for batched decode projections (`LOOPY_QWEN4_BATCH_MMA=1`
    /// opt-in when `5 <= n <= 16`; default off to preserve `gemv_multi` reduction parity).
    batch_mma: bool,
    moe_pair: bool,
    /// Pre-encode next MTP `cd` + `ca` while current verify runs on GPU (`LOOPY_QWEN4_MTP_PREENC=1`).
    mtp_preenc: bool,
    pre_mtp: Option<PreEncodedMtp>,
    lora: Option<MetalQwen4Lora>,
    lora_max_tok: usize,
}

impl MetalQwen4Engine {
    pub fn new(weights: Arc<Qwen4Weights>, config: EngineConfig) -> Result<Self> {
        let kv_cap = config.initial_full_kv_capacity;
        let with_mtp = weights.has_mtp() && std::env::var("LOOPY_QWEN4_MTP").map_or(true, |v| v != "0");
        let chunk = env_usize("LOOPY_QWEN4_PREFILL_CHUNK", default_prefill_chunk(kv_cap));
        Self::build(weights, config, 1, kv_cap, kv_cap, true, with_mtp, chunk)
    }

    /// Engine with `n_seqs` sequences of `seq_kv_cap` positions each (growable up to
    /// `max_kv_cap`). `ab_ssm = false` updates SSM states in place (no verify rollback).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        weights: Arc<Qwen4Weights>,
        config: EngineConfig,
        n_seqs: usize,
        seq_kv_cap: usize,
        max_kv_cap: usize,
        ab_ssm: bool,
        with_mtp: bool,
        prefill_chunk: usize,
    ) -> Result<Self> {
        let device = weights.device().clone();
        let cfg = weights.config().clone();
        if cfg.hc_count != 4 {
            return Err(EngineError::Unsupported(format!("hc_count {} (kernels need 4)", cfg.hc_count)));
        }
        // The MoE kernels use fixed layouts: a plan with one slot per expert plus the shared
        // one (`Q4Q_PLAN_SLOTS`), and `Q4Q_MOE_SLOTS` rows per token for the routed experts
        // plus the shared one.
        let max_experts = Q4Q_PLAN_SLOTS as usize - 1;
        let max_experts_used = Q4Q_MOE_SLOTS as usize - 1;
        if cfg.n_experts > max_experts || cfg.n_experts_used > max_experts_used {
            return Err(EngineError::Unsupported(format!(
                "{} experts with top {} (kernels take at most {max_experts} and {max_experts_used})",
                cfg.n_experts, cfg.n_experts_used
            )));
        }
        if cfg.has_ple() && (cfg.ple_conv_history() != Q4O_PLE_HIST || cfg.ple_layers.len() != 1) {
            return Err(EngineError::Unsupported(format!(
                "PLE history {} on {} layers (kernels need {} on 1 layer)",
                cfg.ple_conv_history(),
                cfg.ple_layers.len(),
                Q4O_PLE_HIST
            )));
        }
        let q = Qwen4QuantKernels::new(weights.pipelines().clone());
        let o = Qwen4OpsKernels::new(weights.pipelines().clone());
        let kv_cap = max_kv_cap.max(seq_kv_cap).max(256).next_multiple_of(128);
        let hc_shape = Q4HcShape::qwen4(cfg.hidden_size as u32, cfg.hc_count as u32, cfg.hc_low_rank as u32, cfg.rms_norm_eps);
        let chunk = prefill_chunk.max(QWEN4_METAL_MAX_WINDOW);
        let mut gdn_idx = Vec::with_capacity(cfg.n_trunk_layers);
        let mut n_gdn = 0usize;
        let mut ple_layer = cfg.n_trunk_layers;
        for (il, l) in cfg.layers.iter().take(cfg.n_trunk_layers).enumerate() {
            if l.has_ple && ple_layer == cfg.n_trunk_layers {
                ple_layer = il;
            }
            if l.is_recurrent {
                gdn_idx.push(n_gdn);
                n_gdn += 1;
            } else {
                gdn_idx.push(usize::MAX);
            }
        }
        let shape = QsaShape::from_config(&cfg, kv_cap as u32);
        // A layer with an indexer never gives a token `sparse_min_len` keys or more (see
        // `attn_call_splits`), so the split partials only grow with the context if some
        // attention layer is dense.
        let all_indexed = weights
            .layers
            .iter()
            .map(|l| &l.attn)
            .chain(weights.mtp.iter().map(|m| &m.layer.attn))
            .all(|a| !matches!(a, Qwen4AttnWeights::Qsa(q) if q.indexer.is_none()));
        let attn_keys = if all_indexed && o.attn_split_cap { kv_cap.min(shape.sparse_min_len() as usize) } else { kv_cap };
        let s = Scratch::alloc(&device, &cfg, chunk, kv_cap, &shape, n_gdn, with_mtp, o.gdn_chunk, attn_keys)?;
        let inv_freq = device
            .alloc_shared_init(&qwen4_rope_inv_freq(cfg.rope_dim, cfg.rope_theta), Some("q4_inv_freq"))?
            .full_view();
        // `EngineConfig::kv_offload` or `LOOPY_QWEN4_KV_OFFLOAD` (single stream only): see
        // `kv_offload`.
        let kv_offload = if n_seqs == 1 {
            config.kv_offload.clone().or_else(|| KvOffloadTarget::from_env("LOOPY_QWEN4_KV_OFFLOAD"))
        } else {
            None
        };
        let mut seqs = Vec::with_capacity(n_seqs);
        for _ in 0..n_seqs {
            seqs.push(SeqState::new(&device, &cfg, seq_kv_cap, ab_ssm, with_mtp, kv_offload.clone(), s.cap_tok)?);
        }
        let ple = if cfg.has_ple() { Some(Qwen4PleGather::new(weights.gguf().clone(), &cfg)?) } else { None };
        let draft_ctx = if with_mtp && env_usize("LOOPY_QWEN4_DRAFT_CTX", 1) != 0 {
            let out = &weights.output;
            let row_bytes = out.ty.row_bytes(out.cols() as usize);
            let cap = env_usize("LOOPY_QWEN4_DRAFT_CTX_CAP", 4096).max(1);
            Some(DraftCtx {
                w: shared(&device, cap * row_bytes, "q4_draft_ctx_w")?.full_view(),
                ids: shared(&device, cap * 4, "q4_draft_ctx_ids")?.full_view(),
                row_bytes,
                cap,
                n: 0,
                present: vec![0u64; cfg.vocab_size.div_ceil(64)],
            })
        } else {
            None
        };
        let spec_log = env_usize("LOOPY_QWEN4_SPEC_LOG", 0);
        let spec_gate = if with_mtp { SpecGate::from_env() } else { None };
        let spec_dbg_topk = if spec_log >= 3 { Some(shared(&device, cfg.n_trunk_layers * 16 * cfg.n_experts_used * 4, "q4_spec_dbg_topk")?.full_view()) } else { None };
        let spec_dbg_logits = if with_mtp && spec_log == 2 { Some(shared(&device, 4 * cfg.vocab_size * 4, "q4_spec_dbg_logits")?.full_view()) } else { None };
        let draft_vocab = env_usize("LOOPY_QWEN4_DRAFT_VOCAB", DEFAULT_DRAFT_VOCAB);
        let draft_rows = if draft_vocab == 0 { cfg.vocab_size } else { draft_vocab.min(cfg.vocab_size) } as u32;
        Ok(Self {
            weights,
            device,
            config,
            q,
            o,
            ple,
            hc_shape,
            inv_freq,
            gdn_idx,
            ple_layer,
            seqs,
            s,
            warmed_up: false,
            dispatches: Cell::new(0),
            last_token_dispatches: 0,
            profiling: env_flag("LOOPY_QWEN4_PROFILE"),
            profile: BTreeMap::new(),
            pf_seq: env_list("LOOPY_QWEN4_PF_SEQ"),
            skip: env_list("LOOPY_QWEN4_SKIP"),
            decode_gpu_ms: 0.0,
            mtp_on: with_mtp,
            h_draft_row: 0,
            h_saved_valid: false,
            mtp_kv_len: 0,
            draft_rows,
            pending: PendingCommit::default(),
            inflight: Vec::new(),
            plain_ms_per_tok: env_f64("LOOPY_QWEN4_AUTO_OFF_MS", DEFAULT_PLAIN_MS_PER_TOK),
            exact_prefill_max: env_usize("LOOPY_QWEN4_EXACT_PREFILL", 0),
            moe_token_max: env_usize("LOOPY_QWEN4_MOE_TOKEN_MAX", 3),
            hc_inv_buf: std::env::var("LOOPY_QWEN4_HC_INV").map_or(true, |v| v.trim() != "0"),
            hc_xn_rows: env_usize("LOOPY_QWEN4_HC_XN", 1) as u32,
            hc_xn_rows_big: env_usize("LOOPY_QWEN4_HC_XN_BIG", 2) as u32,
            hc_s_ks: env_usize("LOOPY_QWEN4_HC_S", 1) as u32,
            hc_s_r: env_usize("LOOPY_QWEN4_HC_S_R", 2) as u32,
            hc_s_r2: env_usize("LOOPY_QWEN4_HC_S_R2", 2) as u32,
            hc_s_rbig: env_usize("LOOPY_QWEN4_HC_S_RBIG", 2) as u32,
            hc_s_upj: env_usize("LOOPY_QWEN4_HC_S_UPJ", 1) as u32,
            hc_s_upj2: env_usize("LOOPY_QWEN4_HC_S_UPJ2", 2) as u32,
            hc_s_fin: env_usize("LOOPY_QWEN4_HC_S_FIN", 0),
            hc_s_two: env_usize("LOOPY_QWEN4_HC_S_TWO", 8),
            hc_fuse: std::env::var("LOOPY_QWEN4_HC_FUSE").map_or(true, |v| v.trim() != "0"),
            hc_spin_cap: env_usize("LOOPY_QWEN4_HC_SPIN_CAP", Q4Q_HC_MAX_POLLS as usize)
                .min(Q4Q_HC_MAX_POLLS as usize) as u32,
            hc_slot: Cell::new(0),
            moe_gv_max: env_usize("LOOPY_QWEN4_MOE_GV", DEFAULT_MOE_GV_MAX as usize) as u32,
            moe_gv_nt: env_usize(
                "LOOPY_QWEN4_MOE_GV_NT",
                Qwen4QuantKernels::moe2_gv_nt(env_usize("LOOPY_QWEN4_MOE_GV", DEFAULT_MOE_GV_MAX as usize) as u32) as usize,
            ) as u32,
            moe_t64: std::env::var("LOOPY_QWEN4_MOE_T64").map_or(true, |v| v.trim() != "0"),
            moe_v1: env_flag("LOOPY_QWEN4_MOE_V1"),
            hc_narrow_max: env_usize("LOOPY_QWEN4_HC_NARROW", DEFAULT_HC_NARROW_MAX),
            par_gather: std::env::var("LOOPY_QWEN4_PAR_GATHER").map_or(true, |v| v.trim() != "0"),
            step_timing: env_flag("LOOPY_QWEN4_STEP_TIMING"),
            spec_pipe: std::env::var("LOOPY_QWEN4_SPEC_PIPE").map_or(true, |v| v.trim() != "0"),
            kv_offload: kv_offload.is_some(),
            kv_offload_spin: std::env::var("LOOPY_QWEN4_KV_OFFLOAD_SPIN").map_or(true, |v| v.trim() != "0"),
            kv_offload_threads: std::env::var("LOOPY_QWEN4_KV_OFFLOAD_THREADS")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get().min(4)))
                .max(1),
            spec_gpu_ms: 0.0,
            no_barrier: env_flag("LOOPY_QWEN4_NOBARRIER"),
            nb_stages: env_list("LOOPY_QWEN4_NOBARRIER_AT"),
            route_in_gate_up: std::env::var("LOOPY_QWEN4_ROUTE_GU").map_or(true, |v| v.trim() != "0"),
            count_stages: false,
            stage_counts: std::cell::RefCell::new(BTreeMap::new()),
            draft_ctx,
            mtp_merge: std::env::var("LOOPY_QWEN4_MTP_MERGE").map_or(true, |v| v.trim() != "0"),
            draft_conf: with_mtp && (spec_log > 0 || spec_gate.is_some()),
            spec_log,
            spec_dbg_logits,
            spec_dbg_topk,
            spec_gate,
            spec_gate_pre: std::env::var("LOOPY_QWEN4_SPEC_GATE_PRE").map_or(true, |v| v.trim() != "0"),
            gated_steps: 0,
            spec_times: [0.0; 7],
            attn_sync_slot: Cell::new(0),
            hc_pf_split: std::env::var("LOOPY_QWEN4_HC_PF_SPLIT").map_or(true, |v| v.trim() != "0"),
            hc_pf_split_max: env_usize("LOOPY_QWEN4_HC_PF_SPLIT_MAX", DEFAULT_HC_PF_SPLIT_MAX),
            batch_mma: std::env::var("LOOPY_QWEN4_BATCH_MMA").is_ok_and(|v| v.trim() == "1"),
            moe_pair: std::env::var("LOOPY_QWEN4_MOE_PAIR").map_or(true, |v| v.trim() != "0"),
            mtp_preenc: std::env::var("LOOPY_QWEN4_MTP_PREENC").is_ok_and(|v| v.trim() == "1"),
            pre_mtp: None,
            lora: None,
            lora_max_tok: chunk,
        })
    }

    /// Attaches a validated GGUF LoRA adapter to this Qwen4 Metal engine.
    ///
    /// Supports GDN (`attn_qkv_gate.weight`, `ssm_out.weight`) and QSA (`attn_q.weight`,
    /// `attn_k.weight`, `attn_v.weight`, `attn_output.weight`) projections on trunk and MTP layers.
    pub fn set_lora(&mut self, adapter: &LoraAdapter) -> Result<()> {
        let cfg = self.weights.config();
        adapter.check_arch(&cfg.arch)?;
        let total_layers = cfg.n_trunk_layers + usize::from(self.weights.has_mtp());
        let mut layers: Vec<Qwen4LayerLora> = (0..total_layers)
            .map(|_| Qwen4LayerLora::default())
            .collect();
        let d = cfg.hidden_size;
        let qkvz_w = cfg.ssm_conv_channels() + cfg.ssm_value_dim();
        let vd = cfg.ssm_value_dim();
        let qg_w = 2 * cfg.n_heads * cfg.head_dim;
        let kv_w = cfg.n_kv_heads * cfg.head_dim;
        let v_w = cfg.n_kv_heads * cfg.value_dim;
        let ao_w = cfg.n_heads * cfg.value_dim;

        for pair in &adapter.pairs {
            let Some(rest) = pair.target.strip_prefix("blk.") else {
                return Err(EngineError::Unsupported(format!(
                    "unsupported Qwen4 LoRA target '{}'",
                    pair.target
                )));
            };
            let Some((il_str, suffix)) = rest.split_once('.') else {
                return Err(EngineError::Unsupported(format!(
                    "unsupported Qwen4 LoRA target '{}'",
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
            if il >= total_layers || il >= cfg.layers.len() {
                return Err(EngineError::InvalidConfig(format!(
                    "LoRA target '{}' layer {il} out of range (loaded {total_layers} layers)",
                    pair.target
                )));
            }
            let is_rec = cfg.layers[il].is_recurrent;
            let (expected_in, expected_out) = match suffix {
                "attn_qkv_gate.weight" if is_rec => (d, qkvz_w),
                "ssm_out.weight" if is_rec => (vd, d),
                "attn_q.weight" if !is_rec => (d, qg_w),
                "attn_k.weight" if !is_rec => (d, kv_w),
                "attn_v.weight" if !is_rec => (d, v_w),
                "attn_output.weight" if !is_rec => (ao_w, d),
                _ => {
                    return Err(EngineError::Unsupported(format!(
                        "unsupported Qwen4 LoRA target '{}' (layer {il} is_recurrent={is_rec})",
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
                "attn_qkv_gate.weight" => &mut slot.qkv_gate,
                "ssm_out.weight" => &mut slot.ssm_out,
                "attn_q.weight" => &mut slot.attn_q,
                "attn_k.weight" => &mut slot.attn_k,
                "attn_v.weight" => &mut slot.attn_v,
                "attn_output.weight" => &mut slot.attn_output,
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
        let max_tok = self.lora_max_tok;
        let h_bytes = max_tok
            .checked_mul(adapter.max_rank())
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| EngineError::InvalidConfig("LoRA scratch h byte size overflow".into()))?
            .max(16);
        let y_bytes = max_tok
            .checked_mul(d)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| EngineError::InvalidConfig("LoRA scratch y byte size overflow".into()))?
            .max(16);
        let h = self.device.alloc_shared(h_bytes, Some("q4_lora_h"))?;
        let y = self.device.alloc_shared(y_bytes, Some("q4_lora_y"))?;
        for seq in 0..self.seqs.len() {
            self.reset_seq(seq)?;
        }
        self.lora = Some(MetalQwen4Lora { layers, h, y, max_tok });
        Ok(())
    }

    pub fn clear_lora(&mut self) -> Result<()> {
        for seq in 0..self.seqs.len() {
            self.reset_seq(seq)?;
        }
        self.lora = None;
        Ok(())
    }

    pub fn weights(&self) -> &Arc<Qwen4Weights> {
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
        self.seqs[seq].kv_cap
    }

    /// True when the model has the built-in MTP head and the engine drafts with it.
    pub fn has_mtp(&self) -> bool {
        self.mtp_on
    }

    /// Dispatches encoded for the last single decode token.
    pub fn dispatches_per_token(&self) -> u32 {
        self.last_token_dispatches
    }

    pub fn warmup(&mut self) -> Result<()> {
        if !self.warmed_up {
            self.q.warm_up()?;
            self.o.precompile()?;
            self.warmed_up = true;
        }
        Ok(())
    }

    pub fn reset(&mut self) -> Result<()> {
        self.reset_seq(0)
    }

    pub(crate) fn reset_seq(&mut self, seq: usize) -> Result<()> {
        self.drain_inflight()?;
        self.seqs[seq].reset();
        if seq == 0 {
            self.pending = PendingCommit::default();
            self.h_draft_row = 0;
            self.h_saved_valid = false;
            self.mtp_kv_len = 0;
            self.pre_mtp = None;
            self.draft_ctx_reset();
        }
        Ok(())
    }

    /// Makes sure sequence `seq` holds `positions` positions; reallocating clears it.
    pub(crate) fn ensure_seq_capacity(&mut self, seq: usize, positions: usize) -> Result<()> {
        if self.seqs[seq].kv_cap >= positions {
            return Ok(());
        }
        let max = self.s.score_row * self.seqs[seq].shape.kpool as usize;
        if positions > max {
            return Err(EngineError::InvalidArgument(format!(
                "sequence needs {positions} positions; the engine was built for {max}"
            )));
        }
        self.drain_inflight()?;
        let cfg = self.weights.config().clone();
        let with_mtp = self.seqs[seq].mtp_qsa.is_some();
        let dev = self.device.clone();
        self.seqs[seq].alloc_kv(&dev, &cfg, positions, with_mtp)?;
        self.seqs[seq].reset();
        Ok(())
    }

    /// Makes sequence `dst` an exact copy of sequence `src` (recurrent and PLE states, attention
    /// caches, history, position). Used to share the prefill of an identical prompt between batch
    /// slots: the copy decodes exactly as `src` would. Nothing may be in flight for either.
    pub(crate) fn copy_seq(&mut self, src: usize, dst: usize) -> Result<()> {
        if src == dst {
            return Ok(());
        }
        self.drain_inflight()?;
        if self.kv_offload {
            return Err(EngineError::Unsupported("copy_seq with K/V offload".into()));
        }
        if self.seqs[dst].kv_cap != self.seqs[src].kv_cap {
            let cfg = self.weights.config().clone();
            let with_mtp = self.seqs[dst].mtp_qsa.is_some();
            let dev = self.device.clone();
            let cap = self.seqs[src].kv_cap;
            self.seqs[dst].alloc_kv(&dev, &cfg, cap, with_mtp)?;
        }
        let copy = |a: &BufferView, b: &BufferView| {
            assert_eq!(a.len, b.len);
            // Safety: both views are in bounds of shared buffers and no GPU work is in flight.
            unsafe { std::ptr::copy_nonoverlapping(a.buffer.contents_ptr().add(a.offset), b.buffer.contents_ptr().add(b.offset), a.len) };
        };
        let (s, d) = if src < dst {
            let (l, r) = self.seqs.split_at_mut(dst);
            (&l[src], &mut r[0])
        } else {
            let (l, r) = self.seqs.split_at_mut(src);
            (&r[0], &mut l[dst])
        };
        copy(&s.state_buf.full_view(), &d.state_buf.full_view());
        for (a, b) in s.qsa.iter().zip(d.qsa.iter()) {
            if let (Some(a), Some(b)) = (a, b) {
                copy(&a.k, &b.k);
                copy(&a.v, &b.v);
                copy(&a.k_raw, &b.k_raw);
                copy(&a.k_pool, &b.k_pool);
            }
        }
        if let (Some(a), Some(b)) = (&s.mtp_qsa, &d.mtp_qsa) {
            copy(&a.k, &b.k);
            copy(&a.v, &b.v);
            copy(&a.k_raw, &b.k_raw);
            copy(&a.k_pool, &b.k_pool);
        }
        d.parity = s.parity;
        d.history = s.history.clone();
        d.seq_len = s.seq_len;
        d.shape = s.shape;
        Ok(())
    }

    fn drain_inflight(&mut self) -> Result<()> {
        for p in self.inflight.drain(..) {
            p.wait()?;
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Encoding helpers
    // -----------------------------------------------------------------------

    fn begin(&self, label: &str) -> Result<CommandBatch<'_>> {
        begin_cb(&self.device, self.weights.residency_set(), self.profiling, label)
    }

    /// Ends one dependent step: a buffer barrier, or a timed stage boundary when profiling.
    fn step(&self, cmd: &mut CommandBatch<'_>, n_disp: u32, stage: &str) -> Result<()> {
        self.dispatches.set(self.dispatches.get() + n_disp);
        if self.count_stages {
            let mut m = self.stage_counts.borrow_mut();
            let e = m.entry(stage.to_string()).or_default();
            e.0 += n_disp as u64;
            e.1 += 1;
        }
        if self.profiling {
            cmd.end_stage(stage)?;
        } else if !self.no_barrier && (self.nb_stages.is_empty() || !self.nb_stages.iter().any(|x| x == stage)) {
            cmd.memory_barrier_buffers();
        }
        Ok(())
    }

    /// Timing experiments: kernel classes to leave out (`LOOPY_QWEN4_SKIP`) and stages whose
    /// barrier is dropped (`LOOPY_QWEN4_NOBARRIER_AT`). The output is garbage while either is set.
    pub fn debug_set_timing_knobs(&mut self, skip: Vec<String>, nb_stages: Vec<String>) {
        self.skip = skip;
        self.nb_stages = nb_stages;
    }

    /// Experiment knobs of the kernel suites (A/B inside one process).
    pub fn debug_kernels_mut(&mut self) -> (&mut Qwen4QuantKernels, &mut Qwen4OpsKernels) {
        (&mut self.q, &mut self.o)
    }

    /// Starts (true) or stops counting dispatches and barriers per stage, and returns the counts
    /// gathered so far (stage, dispatches, barriers).
    pub fn debug_stage_counts(&mut self, on: bool) -> Vec<(String, u64, u64)> {
        self.count_stages = on;
        let m = std::mem::take(&mut *self.stage_counts.borrow_mut());
        m.into_iter().map(|(k, (d, b))| (k, d, b)).collect()
    }

    /// Rows per half of hc_down_xn for an `n`-row window.
    fn hc_xn_rows_for(&self, n: usize) -> u32 {
        if n >= 8 && self.hc_xn_rows_big > 0 {
            self.hc_xn_rows_big
        } else {
            self.hc_xn_rows
        }
    }

    fn skip(&self, class: &str) -> bool {
        !self.skip.is_empty() && self.skip.iter().any(|x| x == class)
    }

    /// Debug override: `op` runs the decode kernels even in prefill mode.
    fn op_mode(&self, mode: Mode, op: &str) -> Mode {
        if mode == Mode::Prefill && self.pf_seq.iter().any(|x| x == op || x == "all") {
            Mode::Seq
        } else {
            mode
        }
    }

    fn mat(t: &Qwen4Tensor, out: &BufferView, out_stride: usize) -> Q4Mat {
        Q4Mat { w: t.view.clone(), ty: t.ty, rows: t.rows(), cols: t.cols(), out: out.clone(), out_stride: out_stride as u32, ilv: false }
    }

    fn cfg(&self) -> &Qwen4Config {
        self.weights.config()
    }

    fn tap(&self, cmd: &mut CommandBatch<'_>, slot: usize, src: &BufferView, width: usize) -> Result<()> {
        if let Some(t) = &self.s.taps {
            let hcd = self.cfg().hc_dim();
            self.o.copy_f32(cmd, src, &t.slice(slot * hcd * 4, width * 4), width as u32)?;
            self.step(cmd, 1, "tap")?;
        }
        Ok(())
    }

    /// HC pre-mix: `hc_li` (low-rank + inject) and `cur` from `res_hc`.
    fn enc_hc_pre(&self, cmd: &mut CommandBatch<'_>, hc: &Qwen4HcWeights, t0: usize, n: usize, mode: Mode, stage: &str) -> Result<()> {
        if self.skip("hc") {
            return Ok(());
        }
        let s = &self.s;
        let hcd = self.cfg().hc_dim();
        let li = self.hc_shape.hc_li_stride as usize;
        let d = self.cfg().hidden_size;
        let res = rows(&s.res_hc, t0, n, hcd);
        let hc_li = rows(&s.hc_li, t0, n, li);
        let cur = rows(&s.cur, t0, n, d);
        let nt = n as u32;
        match self.op_mode(mode, "hc") {
            Mode::Seq if self.hc_s_ks > 0 && n <= QWEN4_METAL_MAX_WINDOW => {
                self.enc_hcs(cmd, hc, t0, n, stage)?;
            }
            Mode::Seq if self.hc_xn_rows > 0 && (2..=QWEN4_METAL_MAX_WINDOW).contains(&n) => {
                // Scratch rows 0..n (the window may start past row 16 when a prefill runs its head).
                let xn = rows(&s.hc_xn, 0, n, hcd);
                let lo = rows(&s.hc_lo, 0, n, self.hc_shape.n_lr as usize);
                let inv = rows(&s.inv, t0, n, 4);
                self.q.hc_norm(cmd, &res, &hc.norm, &xn, &inv, &self.hc_shape, nt)?;
                self.step(cmd, 1, stage)?;
                self.q.hc_down_xn(cmd, &xn, &hc.down.q4w(), &hc_li, &lo, hc.down.rows(), &self.hc_shape, nt, self.hc_xn_rows_for(n))?;
                self.step(cmd, 1, stage)?;
                self.q.hc_up_xn(cmd, &xn, &lo, &hc.up.q4w(), &cur, d as u32, &self.hc_shape, nt)?;
                self.step(cmd, 1, stage)?;
            }
            Mode::Seq => {
                // hc_down hands its inverse RMS to hc_up_collapse (same bits as recomputing it).
                let inv = self.hc_inv_buf.then(|| rows(&s.inv, t0, n, 4));
                self.q.hc_down_inv(cmd, &res, &hc.norm, &hc.down.q4w(), &hc_li, hc.down.rows(), &self.hc_shape, nt, inv.as_ref())?;
                self.step(cmd, 1, stage)?;
                self.q.hc_up_collapse_inv(cmd, &res, &hc.norm, &hc_li, &hc.up.q4w(), &cur, d as u32, &self.hc_shape, nt, inv.as_ref())?;
                self.step(cmd, 1, stage)?;
            }
            Mode::Prefill => {
                let inv = rows(&s.inv, t0, n, 4);
                self.q.hc_rms(cmd, &res, &inv, &self.hc_shape, nt)?;
                self.step(cmd, 1, stage)?;
                if n <= self.hc_narrow_max {
                    let tm = hc_narrow_tm(n);
                    self.q.hc_down_narrow(cmd, &res, &hc.norm, &inv, &hc.down.q4w(), &hc_li, hc.down.rows(), &self.hc_shape, nt, tm)?;
                    self.step(cmd, 1, stage)?;
                } else if self.hc_pf_split && n <= self.hc_pf_split_max {
                    let tm = if n <= 128 { 16 } else { 32 };
                    self.q.hc_down_pf_split(cmd, &res, &hc.norm, &inv, &hc.down.q4w(), &s.ys, &hc_li, hc.down.rows(), &self.hc_shape, nt, tm)?;
                    self.step(cmd, 2, stage)?;
                } else {
                    self.q.hc_down_prefill(cmd, &res, &hc.norm, &inv, &hc.down.q4w(), &hc_li, hc.down.rows(), &self.hc_shape, nt)?;
                    self.step(cmd, 1, stage)?;
                }
                self.q.hc_up_collapse_prefill(cmd, &res, &hc.norm, &inv, &hc_li, &hc.up.q4w(), &cur, d as u32, &self.hc_shape, nt)?;
                self.step(cmd, 1, stage)?;
            }
        }
        Ok(())
    }

    /// Next wait-counter slot of the one-dispatch split HC (round robin, so calls that may overlap
    /// on the GPU, such as timing runs without barriers, do not share one).
    fn next_hc_slot(&self) -> u32 {
        let v = self.hc_slot.get();
        self.hc_slot.set((v + 1) % HC_SYNC_SLOTS as u32);
        v
    }

    /// Rows per half of hcs_down for an `n`-row window (grid only, same bits).
    fn hc_s_rows(&self, n: usize) -> u32 {
        if n >= 8 {
            self.hc_s_rbig
        } else if n >= 2 {
            self.hc_s_r2
        } else {
            self.hc_s_r
        }
    }

    /// Output columns per half of hcs_up for an `n`-row window (grid only, same bits).
    fn hc_s_cols(&self, n: usize) -> u32 {
        match n {
            1 => self.hc_s_upj,
            2..=4 => self.hc_s_upj2,
            _ => self.hc_s_upj2.min(2),
        }
    }

    /// Split-by-stream decode HC over window rows `t0..t0+n` (scratch rows `0..n`).
    fn enc_hcs(&self, cmd: &mut CommandBatch<'_>, hc: &Qwen4HcWeights, t0: usize, n: usize, stage: &str) -> Result<()> {
        let s = &self.s;
        let hcd = self.cfg().hc_dim();
        let li = self.hc_shape.hc_li_stride as usize;
        let d = self.cfg().hidden_size;
        let res = rows(&s.res_hc, t0, n, hcd);
        let hc_li = rows(&s.hc_li, t0, n, li);
        let cur = rows(&s.cur, t0, n, d);
        let inv = rows(&s.inv, t0, n, 4);
        let part = rows(&s.hc_part, 0, n, 4 * li);
        let nt = n as u32;
        let r = self.hc_s_rows(n);
        let uc = self.hc_s_cols(n);
        if self.hc_s_two > 0 && n >= self.hc_s_two {
            let lo = rows(&s.hc_lo, 0, n, self.hc_shape.n_lr as usize);
            let slot = self.next_hc_slot();
            self.q.hcs_down_fin(cmd, &res, &hc.norm, &hc.down.q4w(), &part, &inv, &lo, &hc_li, hc.down.rows(), &self.hc_shape, nt, r, self.hc_s_ks, &s.hc_sync, slot)?;
            self.step(cmd, 1, stage)?;
            self.q.hcs_up_lo(cmd, &res, &hc.norm, &lo, &inv, &hc.up.q4w(), &cur, d as u32, &self.hc_shape, nt, uc)?;
            return self.step(cmd, 1, stage);
        }
        let lo = (self.hc_s_fin > 0 && n >= self.hc_s_fin).then(|| rows(&s.hc_lo, 0, n, self.hc_shape.n_lr as usize));
        if self.hc_fuse && hc.down.ty == hc.up.ty {
            let slot = self.next_hc_slot();
            self.q.hcs_fused(cmd, &res, &hc.norm, &hc.down.q4w(), &hc.up.q4w(), &part, &inv, &hc_li, &cur, d as u32, hc.down.rows(), &self.hc_shape, nt, r, self.hc_s_ks, uc, lo.as_ref(), &s.hc_sync, slot, self.hc_spin_cap)?;
            return self.step(cmd, 1, stage);
        }
        self.q.hcs_down(cmd, &res, &hc.norm, &hc.down.q4w(), &part, &inv, hc.down.rows(), &self.hc_shape, nt, r, self.hc_s_ks)?;
        self.step(cmd, 1, stage)?;
        self.q.hcs_up(cmd, &res, &hc.norm, &part, &inv, &hc_li, &hc.up.q4w(), &cur, d as u32, hc.down.rows(), &self.hc_shape, nt, uc)?;
        self.step(cmd, 1, stage)?;
        Ok(())
    }

    /// GEMV (`Seq`) or GEMM (`Prefill`) of several matrices sharing the input `x`.
    fn enc_proj(&self, cmd: &CommandBatch<'_>, mats: &[Q4Mat], x: &BufferView, x_stride: usize, n: u32, mode: Mode) -> Result<u32> {
        match self.op_mode(mode, "proj") {
            Mode::Seq if self.batch_mma && n >= 5 && (n as usize) <= QWEN4_METAL_MAX_WINDOW => {
                for m in mats {
                    self.q.gemm_batch(cmd, m, x, x_stride as u32, n, &Q4Epilogue::None)?;
                }
                Ok(mats.len() as u32)
            }
            Mode::Seq => {
                // gemv_multi takes at most 4 matrices of at most 2 types.
                let mut groups: Vec<Vec<Q4Mat>> = Vec::new();
                for m in mats {
                    let fits = groups.last().is_some_and(|g| {
                        let mut tys: Vec<QuantType> = g.iter().map(|x| x.ty).collect();
                        tys.push(m.ty);
                        tys.sort_by_key(|t| *t as u32);
                        tys.dedup();
                        g.len() < 4 && tys.len() <= 2
                    });
                    if fits {
                        groups.last_mut().unwrap().push(m.clone());
                    } else {
                        groups.push(vec![m.clone()]);
                    }
                }
                for g in &groups {
                    self.q.gemv_multi(cmd, g, x, x_stride as u32, n, &Q4Epilogue::None)?;
                }
                Ok(groups.len() as u32)
            }
            Mode::Prefill => {
                for m in mats {
                    self.q.gemm_prefill(cmd, m, x, x_stride as u32, n, &Q4Epilogue::None)?;
                }
                Ok(mats.len() as u32)
            }
        }
    }

    /// `res_hc += 2 sigmoid(inject) * (W @ x + lora(x))` (output projection with the HC epilogue).
    #[allow(clippy::too_many_arguments)]
    fn enc_out_combine(
        &self,
        cmd: &CommandBatch<'_>,
        w: &Qwen4Tensor,
        x: &BufferView,
        x_stride: usize,
        t0: usize,
        n: usize,
        mode: Mode,
        lora_pair: Option<&MetalLoraPair>,
    ) -> Result<()> {
        let s = &self.s;
        let d = self.cfg().hidden_size;
        let hcd = self.cfg().hc_dim();
        let li = self.hc_shape.hc_li_stride as usize;
        let res = rows(&s.res_hc, t0, n, hcd);
        let hc_li = rows(&s.hc_li, t0, n, li);
        let epi = Q4Epilogue::HcCombine { hc_li: hc_li.clone(), shape: self.hc_shape };
        let m = Self::mat(w, &res, hcd);
        match self.op_mode(mode, "proj") {
            Mode::Seq if self.batch_mma && (5..=QWEN4_METAL_MAX_WINDOW).contains(&n) => {
                self.q.gemm_batch(cmd, &m, x, x_stride as u32, n as u32, &epi)?
            }
            Mode::Seq => self.q.gemv_multi(cmd, std::slice::from_ref(&m), x, x_stride as u32, n as u32, &epi)?,
            Mode::Prefill => self.q.gemm_prefill(cmd, &m, x, x_stride as u32, n as u32, &epi)?,
        }
        if let (Some(lora), Some(pair)) = (&self.lora, lora_pair) {
            if n > lora.max_tok {
                return Err(EngineError::InvalidConfig(format!(
                    "LoRA batch size {n} exceeds allocated max_tok {}",
                    lora.max_tok
                )));
            }
            cmd.memory_barrier_buffers();
            let lora_y = lora.y.view(0, n * d * 4);
            encode_lora_apply(
                self.weights.pipelines(),
                cmd,
                pair,
                x,
                x_stride,
                &lora_y,
                d,
                &lora.h.full_view(),
                n,
                true,
            )?;
            cmd.memory_barrier_buffers();
            self.o.hc_combine(
                cmd,
                &res,
                &lora_y,
                &hc_li,
                Q4oHcCombineParams {
                    n_tok: n as u32,
                    d: d as u32,
                    n_streams: self.hc_shape.n_streams,
                    res_stride: hcd as u32,
                    y_stride: d as u32,
                    li_stride: self.hc_shape.hc_li_stride,
                    inject_off: self.hc_shape.n_lr,
                    _pad: 0,
                },
            )?;
        }
        Ok(())
    }

    /// GDN input rows of layer `il` for an `n`-token window: per-layer buffers for verify-sized
    /// windows (kept for replay), the shared prefill scratch otherwise.
    fn gdn_inputs(&self, il: usize, n: usize) -> (BufferView, BufferView) {
        let cfg = self.cfg();
        let qkvz_w = cfg.ssm_conv_channels() + cfg.ssm_value_dim();
        let ba_w = 2 * cfg.ssm_time_step_rank;
        if n <= QWEN4_METAL_MAX_WINDOW {
            let g = self.gdn_idx[il];
            let w = QWEN4_METAL_MAX_WINDOW;
            (
                self.s.gdn_qkvz_l.slice(g * w * qkvz_w * 4, n * qkvz_w * 4),
                self.s.gdn_ba_l.slice(g * w * ba_w * 4, n * ba_w * 4),
            )
        } else {
            (rows(&self.s.qkvz, 0, n, qkvz_w), rows(&self.s.ba, 0, n, ba_w))
        }
    }

    fn enc_gdn(&self, cmd: &mut CommandBatch<'_>, il: usize, gw: &Qwen4GdnWeights, segs: &[Seg], n: usize, mode: Mode) -> Result<()> {
        let cfg = self.cfg();
        let s = &self.s;
        let d = cfg.hidden_size;
        let qkvz_w = cfg.ssm_conv_channels() + cfg.ssm_value_dim();
        let ba_w = 2 * cfg.ssm_time_step_rank;
        let vd = cfg.ssm_value_dim();
        let (qkvz, ba) = self.gdn_inputs(il, n);
        let out = rows(&s.gdn_out, 0, n, vd);
        let cur = rows(&s.cur, 0, n, d);
        if !self.skip("proj") && !self.skip("gdn_proj") {
            let mut nd = self.enc_proj(cmd, &[Self::mat(&gw.qkvz, &qkvz, qkvz_w), Self::mat(&gw.ba, &ba, ba_w)], &cur, d, n as u32, mode)?;
            if let (Some(lora), Some(pair)) = (&self.lora, self.lora.as_ref().and_then(|l| l.layer(il)).and_then(|ll| ll.qkv_gate.as_ref())) {
                cmd.memory_barrier_buffers();
                lora.apply_inplace(self.weights.pipelines(), cmd, pair, &cur, d, &qkvz, qkvz_w, n)?;
                nd += 2;
            }
            self.step(cmd, nd, "gdn_proj")?;
        }
        if !self.skip("gdn") {
            let use_chunk_mode = self.op_mode(mode, "gdn") == Mode::Prefill && self.o.gdn_chunk;
            let mut nd = 0u32;
            let mut used_chunk_scratch = false;
            for sg in segs {
                let sq = &self.seqs[sg.seq];
                let st = sq.gdn[il].as_ref().ok_or_else(|| EngineError::InvalidConfig(format!("layer {il}: no GDN state")))?;
                let p = sq.parity;
                let bufs = GdnBufs {
                    qkvz: &rows(&qkvz, sg.r0, sg.len, qkvz_w),
                    ba: &rows(&ba, sg.r0, sg.len, ba_w),
                    conv_w: &gw.conv1d,
                    dt_bias: &gw.dt_bias,
                    ssm_a: &gw.ssm_a,
                    ssm_norm: &gw.ssm_norm,
                    conv_in: &st.conv[p],
                    conv_out: &st.conv[1 - p],
                    ssm_in: &st.ssm[p],
                    ssm_out: &st.ssm[1 - p],
                    gdn_out: &rows(&out, sg.r0, sg.len, vd),
                };
                if use_chunk_mode && sg.len >= 64 {
                    if used_chunk_scratch {
                        cmd.memory_barrier_buffers();
                    }
                    let sc = GdnChunkScratch { ys: &s.ys, moe_inter: &s.moe_inter };
                    nd += self.o.gdn_chunk(
                        cmd,
                        &bufs,
                        &sc,
                        sg.len as u32,
                        cfg.ssm_group_count as u32,
                        cfg.ssm_time_step_rank as u32,
                        cfg.rms_norm_eps,
                        false,
                    )?;
                    used_chunk_scratch = true;
                } else {
                    if used_chunk_scratch {
                        cmd.memory_barrier_buffers();
                        used_chunk_scratch = false;
                    }
                    self.o.gdn(
                        cmd,
                        &bufs,
                        sg.len as u32,
                        cfg.ssm_group_count as u32,
                        cfg.ssm_time_step_rank as u32,
                        cfg.rms_norm_eps,
                        false,
                    )?;
                    nd += 1;
                }
            }
            self.step(cmd, nd, "gdn")?;
        }
        if !self.skip("out") && !self.skip("gdn_out") {
            let pair = self.lora.as_ref().and_then(|l| l.layer(il)).and_then(|ll| ll.ssm_out.as_ref());
            self.enc_out_combine(cmd, &gw.ssm_out, &out, vd, 0, n, mode, pair)?;
            self.step(cmd, if pair.is_some() { 4 } else { 1 }, "gdn_out")?;
        }
        Ok(())
    }

    fn qsa_cache(&self, which: AttnLayer, seq: usize) -> Result<&QsaCache> {
        let sq = &self.seqs[seq];
        match which {
            AttnLayer::Trunk(il) => sq.qsa[il].as_ref(),
            AttnLayer::Mtp => sq.mtp_qsa.as_ref(),
        }
        .ok_or_else(|| EngineError::InvalidConfig(format!("{which:?}: no QSA cache")))
    }

    /// K/V offload for one segment of a trunk attention layer, with the GPU idle: saves the rows
    /// `sg.pos..sg.pos + sg.len` that `qsa_prep` wrote into the scratch cache, then loads every
    /// older row the segment's tokens read. A dense token (`L < sparse_min_len`, or no selection)
    /// reads rows `0..L`; a sparse one reads its selected blocks and its tail.
    fn kv_page(&self, which: AttnLayer, sg: &Seg, use_sel: bool) -> Result<()> {
        let sq = &self.seqs[sg.seq];
        let Some(off) = &sq.offload else { return Ok(()) };
        let c = self.qsa_cache(which, sg.seq)?;
        let shape = &sq.shape;
        let (pos, n) = (sg.pos, sg.len);
        let kpool = shape.kpool as usize;
        let min_len = shape.sparse_min_len() as usize;
        let stride = shape.sel_stride();
        // Safety: the views are in bounds of shared buffers, the sync point before this call
        // drained the GPU, and the store was built for this cache's row size and capacity.
        unsafe {
            let k = c.k.buffer.contents_ptr().add(c.k.offset);
            let v = c.v.buffer.contents_ptr().add(c.v.offset);
            off.save_rows(c.slot, pos, n, k, v);
            if pos == 0 {
                return Ok(());
            }
            if !use_sel {
                off.load_rows(c.slot, 0, pos, k, v);
                return Ok(());
            }
            if pos + 1 < min_len {
                off.load_rows(c.slot, 0, pos.min(min_len), k, v);
            }
            off.begin_page_in();
            let sel = rows(&self.s.sel, sg.r0, n, stride);
            let sel = std::slice::from_raw_parts(sel.buffer.contents_ptr().add(sel.offset) as *const u32, n * stride);
            // Rows to copy in: every selected block once, clipped to the rows before `pos`, and
            // the tails (the tail of a token is the block after its last complete one, so tails
            // of different tokens are different blocks or the same rows).
            let mut blocks = Vec::new();
            let mut jobs: Vec<(u32, u32)> = Vec::new();
            for t in 0..n {
                if pos + t + 1 < min_len {
                    continue;
                }
                let st = &sel[t * stride..(t + 1) * stride];
                let (nb, tail_start, tail_len) = (st[0] as usize, st[1] as usize, st[2] as usize);
                off.claim_blocks(c.slot, &st[Q4O_SEL_HEADER..Q4O_SEL_HEADER + nb.min(stride - Q4O_SEL_HEADER)], &mut blocks);
                if tail_start < pos && tail_len > 0 {
                    off.claim_blocks(c.slot, &[(tail_start / kpool) as u32], &mut blocks);
                }
            }
            for b in blocks {
                let r0 = b as usize * kpool;
                if r0 < pos {
                    jobs.push((r0 as u32, kpool.min(pos - r0) as u32));
                }
            }
            off.load_jobs(c.slot, &jobs, k, v, self.kv_offload_threads);
        }
        Ok(())
    }

    /// K/V offload counters of the single stream, if offload is on.
    pub fn kv_offload_stats(&self) -> Option<(KvOffloadStats, usize)> {
        self.seqs[0].offload.as_ref().map(|o| (o.stats(), o.bytes()))
    }

    fn enc_qsa(&self, cmd: &mut CommandBatch<'_>, which: AttnLayer, qw: &Qwen4QsaWeights, segs: &[Seg], n: usize, mode: Mode) -> Result<()> {
        let cfg = self.cfg();
        let s = &self.s;
        let d = cfg.hidden_size;
        let hd = cfg.head_dim;
        let qg_w = 2 * cfg.n_heads * hd;
        let kv_w = cfg.n_kv_heads * hd;
        let v_w = cfg.n_kv_heads * cfg.value_dim;
        let idx_hd = cfg.indexer_head_dim;
        let idx_q_w = cfg.indexer_n_heads * idx_hd;
        let q_w = cfg.n_heads * hd;
        let ao_w = cfg.n_heads * cfg.value_dim;
        let cur = rows(&s.cur, 0, n, d);
        let qg = rows(&s.qg, 0, n, qg_w);
        let k = rows(&s.k, 0, n, kv_w);
        let v = rows(&s.v, 0, n, v_w);
        let idx_k = rows(&s.idx_k, 0, n, idx_hd);
        let idx_q = rows(&s.idx_q, 0, n, idx_q_w);
        let qsa_q = rows(&s.qsa_q, 0, n, q_w);
        let attn_out = rows(&s.attn_out, 0, n, ao_w);
        let sparse = |sg: &Seg| {
            qw.indexer.is_some() && (sg.pos + sg.len) as u32 >= self.seqs[sg.seq].shape.sparse_min_len()
        };
        let any_sparse = segs.iter().any(sparse);

        let mut mats = vec![Self::mat(&qw.q, &qg, qg_w), Self::mat(&qw.k, &k, kv_w), Self::mat(&qw.v, &v, v_w)];
        if let Some(ix) = &qw.indexer {
            mats.push(Self::mat(&ix.k_proj, &idx_k, idx_hd));
            if any_sparse {
                mats.push(Self::mat(&ix.q_proj, &idx_q, idx_q_w));
            }
        }
        let il = match which {
            AttnLayer::Trunk(i) => i,
            AttnLayer::Mtp => cfg.n_trunk_layers,
        };
        if !self.skip("proj") && !self.skip("qsa_proj") {
            let mut nd = self.enc_proj(cmd, &mats, &cur, d, n as u32, mode)?;
            if let (Some(lora), Some(ll)) = (&self.lora, self.lora.as_ref().and_then(|l| l.layer(il))) {
                let mut any = false;
                for (pair, y, y_stride) in [
                    (ll.attn_q.as_ref(), &qg, qg_w),
                    (ll.attn_k.as_ref(), &k, kv_w),
                    (ll.attn_v.as_ref(), &v, v_w),
                ] {
                    if let Some(p) = pair {
                        if !any {
                            cmd.memory_barrier_buffers();
                            any = true;
                        }
                        lora.apply_inplace(self.weights.pipelines(), cmd, p, &cur, d, y, y_stride, n)?;
                        nd += 2;
                    }
                }
            }
            self.step(cmd, nd, "qsa_proj")?;
        }

        let skip_attn = self.skip("attn");
        let (idx_k_norm, idx_q_norm) = match &qw.indexer {
            Some(ix) => (&ix.k_norm, &ix.q_norm),
            None => (&qw.k_norm, &qw.q_norm),
        };
        let attn_seq = matches!(self.op_mode(mode, "attn"), Mode::Seq);
        let use_fuse_prep = attn_seq && self.o.attn_lpk && self.o.attn_fuse_prep;
        let use_fuse_merge = attn_seq && self.o.attn_lpk && self.o.attn_fuse_merge;
        if !skip_attn && !self.skip("qsa_prep") {
            for sg in segs {
                let c = self.qsa_cache(which, sg.seq)?;
                let pb = QsaPrepBufs {
                    qsa_qg: &rows(&qg, sg.r0, sg.len, qg_w),
                    qsa_k: &rows(&k, sg.r0, sg.len, kv_w),
                    qsa_v: &rows(&v, sg.r0, sg.len, v_w),
                    idx_k: &rows(&idx_k, sg.r0, sg.len, idx_hd),
                    q_norm: &qw.q_norm,
                    k_norm: &qw.k_norm,
                    idx_k_norm,
                    inv_freq: &self.inv_freq,
                    k_cache: &c.k,
                    v_cache: &c.v,
                    k_raw: &c.k_raw,
                    k_pool: &c.k_pool,
                    qsa_q: &rows(&qsa_q, sg.r0, sg.len, q_w),
                };
                if use_fuse_prep {
                    self.o.qsa_prep_kv(cmd, &pb, &self.seqs[sg.seq].shape, sg.pos as u32, sg.len as u32, qw.indexer.is_some())?;
                } else {
                    self.o.qsa_prep(cmd, &pb, &self.seqs[sg.seq].shape, sg.pos as u32, sg.len as u32, qw.indexer.is_some())?;
                }
            }
            self.step(cmd, segs.len() as u32, "qsa_prep")?;
        }
        let mut use_sel = vec![false; segs.len()];
        if any_sparse && !skip_attn {
            let mut n_idx = 0u32;
            for (i, sg) in segs.iter().enumerate() {
                if !sparse(sg) {
                    continue;
                }
                let shape = &self.seqs[sg.seq].shape;
                let c = self.qsa_cache(which, sg.seq)?;
                let score_stride = ((sg.pos + sg.len) / shape.kpool as usize).next_multiple_of(4);
                let scores = s.scores.slice(sg.r0 * s.score_row * 4, sg.len * score_stride * 4);
                let sel = rows(&s.sel, sg.r0, sg.len, shape.sel_stride());
                use_sel[i] = self.o.indexer_select(
                    cmd,
                    &IndexerBufs { idx_q: &rows(&idx_q, sg.r0, sg.len, idx_q_w), q_norm: idx_q_norm, inv_freq: &self.inv_freq, k_pool: &c.k_pool, scores: &scores, sel: &sel },
                    shape,
                    sg.pos as u32,
                    sg.len as u32,
                )?;
                n_idx += 2 * use_sel[i] as u32;
            }
            if n_idx > 0 {
                self.step(cmd, n_idx, "indexer")?;
            }
        }
        if self.kv_offload && matches!(which, AttnLayer::Trunk(_)) && !skip_attn {
            // The rows this layer just wrote are in the shared scratch cache and the selections
            // are known: wait for the GPU, then swap rows with the store.
            let t0 = std::time::Instant::now();
            cmd.sync_point("qwen4_kv_offload", self.kv_offload_spin)?;
            let t1 = std::time::Instant::now();
            for (i, sg) in segs.iter().enumerate() {
                self.kv_page(which, sg, use_sel[i])?;
            }
            if let Some(off) = segs.first().and_then(|sg| self.seqs[sg.seq].offload.as_ref()) {
                off.note_sync(t1 - t0, t1.elapsed(), n <= QWEN4_METAL_MAX_WINDOW);
            }
        }
        if !skip_attn && !self.skip("qsa_attn") {
            let mut nd = 0u32;
            for (i, sg) in segs.iter().enumerate() {
                let shape = &self.seqs[sg.seq].shape;
                let c = self.qsa_cache(which, sg.seq)?;
                let sel = rows(&s.sel, sg.r0, sg.len, shape.sel_stride());
                let part = s.attn_part.slice(
                    sg.r0.min(QWEN4_METAL_MAX_WINDOW - 1) * s.attn_part_row * 4,
                    sg.len.min(QWEN4_METAL_MAX_WINDOW - sg.r0.min(QWEN4_METAL_MAX_WINDOW - 1)) * s.attn_part_row * 4,
                );
                let bufs = QsaAttnBufs {
                    qsa_q: &rows(&qsa_q, sg.r0, sg.len, q_w),
                    qsa_qg: &rows(&qg, sg.r0, sg.len, qg_w),
                    k_cache: &c.k,
                    v_cache: &c.v,
                    sel: &sel,
                    part: &part,
                    attn_out: &rows(&attn_out, sg.r0, sg.len, ao_w),
                };
                let (pos, nt) = (sg.pos as u32, sg.len as u32);
                match mode {
                    Mode::Prefill if self.op_mode(mode, "attn") == Mode::Seq => {
                        let fbufs = QsaAttnFusedBufs {
                            a: bufs,
                            q_norm: &qw.q_norm,
                            inv_freq: &self.inv_freq,
                            sync: &s.attn_sync,
                        };
                        nd += self.o.qsa_attn_fused(
                            cmd,
                            &fbufs,
                            shape,
                            pos,
                            nt,
                            use_sel[i],
                            loopy_metal::qwen4_ops::Q4O_ATTN_SPLIT_ALL,
                            0,
                            use_fuse_prep,
                            false,
                        )?;
                    }
                    Mode::Seq => {
                        let splits = self.o.attn_call_splits(shape, pos, nt, use_sel[i], Q4O_ATTN_SPLIT_KEYS);
                        let need = (sg.len * shape.n_kv as usize) as u32;
                        let fuse_m = use_fuse_merge && splits > 1 && need <= 256;
                        let sync_base = if fuse_m {
                            let cur_slot = self.attn_sync_slot.get();
                            let base = if cur_slot + need <= 256 { cur_slot } else { 0 };
                            self.attn_sync_slot.set((base + need) % 256);
                            base
                        } else {
                            0
                        };
                        let fbufs = QsaAttnFusedBufs {
                            a: bufs,
                            q_norm: &qw.q_norm,
                            inv_freq: &self.inv_freq,
                            sync: &s.attn_sync,
                        };
                        nd += self.o.qsa_attn_fused(
                            cmd,
                            &fbufs,
                            shape,
                            pos,
                            nt,
                            use_sel[i],
                            Q4O_ATTN_SPLIT_KEYS,
                            sync_base,
                            use_fuse_prep,
                            fuse_m,
                        )?;
                    }
                    Mode::Prefill => {
                        self.o.qsa_attn_prefill(cmd, &bufs, shape, pos, nt, use_sel[i])?;
                        nd += 1 + use_sel[i] as u32;
                    }
                }
            }
            self.step(cmd, nd, "qsa_attn")?;
        }
        if !self.skip("out") && !self.skip("qsa_out") {
            let pair = self.lora.as_ref().and_then(|l| l.layer(il)).and_then(|ll| ll.attn_output.as_ref());
            self.enc_out_combine(cmd, &qw.o, &attn_out, ao_w, 0, n, mode, pair)?;
            self.step(cmd, if pair.is_some() { 4 } else { 1 }, "qsa_out")?;
        }
        Ok(())
    }

    /// `LOOPY_QWEN4_SPEC_LOG=3`: copy this layer's top-k ids (written by router_select or by the
    /// routed gate/up) for the expert-overlap stats.
    fn spec_dbg_copy_topk(&self, cmd: &mut CommandBatch<'_>, mw: &Qwen4MoeLayerWeights, ids: &BufferView, n: usize) -> Result<()> {
        if let Some(dt) = &self.spec_dbg_topk {
            if let Some(il) = self.weights.layers.iter().position(|l| std::ptr::eq(&l.moe, mw)) {
                let top_k = self.cfg().n_experts_used;
                let w = 16 * top_k * 4;
                self.o.copy_f32(cmd, ids, &dt.slice(il * w, n * top_k * 4), (n * top_k) as u32)?;
            }
        }
        Ok(())
    }

    fn enc_moe(&self, cmd: &mut CommandBatch<'_>, mw: &Qwen4MoeLayerWeights, n: usize, mode: Mode) -> Result<()> {
        let cfg = self.cfg();
        let s = &self.s;
        let d = cfg.hidden_size;
        let n_exp = cfg.n_experts;
        let top_k = cfg.n_experts_used;
        let slots = Q4Q_MOE_SLOTS as usize;
        let cur = rows(&s.cur, 0, n, d);
        let logits = rows(&s.router_logits, 0, n, n_exp);
        let ids = rows(&s.topk_ids, 0, n, top_k);
        let tw = rows(&s.topk_w, 0, n, top_k);
        let inter = rows(&s.moe_inter, 0, n, slots * cfg.expert_ff);
        let sh_gate = s.sh_gate.slice(0, n.next_multiple_of(4) * 4);
        let ys = rows(&s.ys, 0, n, slots * d);
        let res = rows(&s.res_hc, 0, n, cfg.hc_dim());
        let hc_li = rows(&s.hc_li, 0, n, self.hc_shape.hc_li_stride as usize);
        let nt = n as u32;
        let m = &mw.moe;
        match self.op_mode(mode, "moe") {
            Mode::Seq => {
                if !self.skip("router") && !self.skip("router_gemv") {
                    self.q.router_gemv(cmd, &mw.router, &cur, d as u32, d as u32, n_exp as u32, &logits, nt)?;
                    self.step(cmd, 1, "router")?;
                }
                let per_token = n <= self.moe_token_max.max(1) || n > QWEN4_METAL_MAX_WINDOW;
                // The per-token gate/up can pick its experts from the logits itself (same bits).
                let fused = per_token && self.route_in_gate_up && !self.skip("router") && !self.skip("topk");
                if !fused && !self.skip("router") && !self.skip("topk") {
                    self.q.router_select(cmd, n_exp as u32, top_k as u32, &logits, &ids, &tw, nt)?;
                    self.step(cmd, 1, "topk")?;
                    self.spec_dbg_copy_topk(cmd, mw, &ids, n)?;
                }
                if self.skip("moe") {
                    return Ok(());
                }
                if per_token {
                    let pair = self.moe_pair && n == 2;
                    if fused && !self.skip("moe_gate_up") {
                        if pair {
                            self.q.moe_gate_up_route_pair(cmd, m, &cur, d as u32, &logits, &ids, &tw, &inter, &sh_gate, nt)?;
                        } else {
                            self.q.moe_gate_up_route(cmd, m, &cur, d as u32, &logits, &ids, &tw, &inter, &sh_gate, nt)?;
                        }
                        self.step(cmd, 1, "moe_gate_up")?;
                        self.spec_dbg_copy_topk(cmd, mw, &ids, n)?;
                    } else if !self.skip("moe_gate_up") {
                        self.q.moe_gate_up(cmd, m, &cur, d as u32, &ids, &inter, &sh_gate, nt)?;
                        self.step(cmd, 1, "moe_gate_up")?;
                    }
                    if !self.skip("moe_down") {
                        if pair {
                            self.q.moe_down_combine_pair(cmd, m, &inter, &ids, &tw, &sh_gate, &res, &hc_li, &self.hc_shape, nt)?;
                        } else {
                            self.q.moe_down_combine(cmd, m, &inter, &ids, &tw, &sh_gate, &res, &hc_li, &self.hc_shape, nt)?;
                        }
                        self.step(cmd, 1, "moe_down")?;
                    }
                } else {
                    self.q.moe_plan(cmd, &ids, &s.plan, top_k as u32, nt)?;
                    self.step(cmd, 1, "moe_plan")?;
                    self.q.moe_gate_up_grouped(cmd, m, &cur, d as u32, &s.plan, &inter, &sh_gate, nt)?;
                    self.step(cmd, 1, "moe_gate_up")?;
                    self.q.moe_down_grouped(cmd, m, &inter, &s.plan, &ys, nt)?;
                    self.step(cmd, 1, "moe_down")?;
                    self.q.moe_combine(cmd, m, &ys, &tw, &sh_gate, &res, &hc_li, &self.hc_shape, nt)?;
                    self.step(cmd, 1, "moe_combine")?;
                }
            }
            Mode::Prefill => {
                let rm = Q4Mat { w: mw.router.clone(), ty: QuantType::F32, rows: n_exp as u32, cols: d as u32, out: logits.clone(), out_stride: n_exp as u32, ilv: false };
                self.q.gemm_prefill(cmd, &rm, &cur, d as u32, nt, &Q4Epilogue::None)?;
                self.step(cmd, 1, "router")?;
                self.o.router_topk(
                    cmd,
                    &logits,
                    &ids,
                    &tw,
                    Q4oRouterParams {
                        n_tok: nt,
                        n_exp: n_exp as u32,
                        top_k: top_k as u32,
                        logit_stride: n_exp as u32,
                        out_stride: top_k as u32,
                        renorm_eps: MOE_RENORM_EPS,
                        _pad: [0; 2],
                    },
                )?;
                self.step(cmd, 1, "router")?;
                if self.moe_v1 {
                    self.q.moe_prefill_plan(cmd, &ids, &s.pf_plan, top_k as u32, nt)?;
                    self.step(cmd, 1, "moe_plan")?;
                    self.q.moe_prefill_gate_up(cmd, m, &cur, d as u32, &s.pf_plan, &inter, &sh_gate, nt)?;
                    self.step(cmd, 1, "moe_gate_up")?;
                    self.q.moe_prefill_down(cmd, m, &inter, &s.pf_plan, &ys, nt)?;
                    self.step(cmd, 1, "moe_down")?;
                } else {
                    // The plan sizes the 8 indirect dispatches that follow; the 4 of each stage
                    // write disjoint rows and run without a barrier between them.
                    self.q.moe2_plan(cmd, m, &ids, &s.pf_plan2, nt, self.moe_gv_max, self.moe_t64)?;
                    self.step(cmd, 1, "moe_plan")?;
                    self.q.moe2_gate_up(cmd, m, &cur, d as u32, &s.pf_plan2, &inter, &sh_gate, nt, self.moe_gv_nt)?;
                    self.step(cmd, 4, "moe_gate_up")?;
                    self.q.moe2_down(cmd, m, &inter, &s.pf_plan2, &ys, nt, self.moe_gv_nt)?;
                    self.step(cmd, 4, "moe_down")?;
                }
                self.q.moe_combine(cmd, m, &ys, &tw, &sh_gate, &res, &hc_li, &self.hc_shape, nt)?;
                self.step(cmd, 1, "moe_combine")?;
            }
        }
        Ok(())
    }

    fn enc_ple(&self, cmd: &mut CommandBatch<'_>, lw: &Qwen4LayerWeights, segs: &[Seg], n: usize, mode: Mode) -> Result<()> {
        let Some(pw) = &lw.ple else { return Ok(()) };
        let cfg = self.cfg();
        let s = &self.s;
        let hcd = cfg.hc_dim();
        let d = cfg.hidden_size;
        let pd = cfg.ple_dim();
        let key = rows(&s.ple_key, 0, n, hcd);
        let val = rows(&s.ple_val, 0, n, d);
        let emb = rows(&s.ple_emb, 0, n, pd);
        let nd = self.enc_proj(cmd, &[Self::mat(&pw.key, &key, hcd), Self::mat(&pw.value, &val, d)], &emb, pd, n as u32, mode)?;
        self.step(cmd, nd, "ple_proj")?;
        let ple_normed = if n <= QWEN4_METAL_MAX_WINDOW { &s.ple_normed_seq } else { &s.ple_normed_pf };
        for sg in segs {
            let sq = &self.seqs[sg.seq];
            let conv = sq.ple_conv.as_ref().ok_or_else(|| EngineError::InvalidConfig("no PLE conv state".into()))?;
            let p = sq.parity;
            self.o.ple_fusion(
                cmd,
                &PleFusionBufs {
                    ple_key: &rows(&key, sg.r0, sg.len, hcd),
                    ple_val: &rows(&val, sg.r0, sg.len, d),
                    res_hc: &rows(&s.res_hc, sg.r0, sg.len, hcd),
                    norm_key: &pw.norm_key,
                    norm_query: &pw.norm_query,
                    norm_conv: &pw.norm_conv,
                    conv1d_bf16: &pw.conv1d,
                    conv_in: &conv[p],
                    conv_out: &conv[1 - p],
                    normed_save: &rows(ple_normed, sg.r0, sg.len, hcd),
                },
                sg.len as u32,
                cfg.rms_norm_eps,
                false,
            )?;
        }
        self.step(cmd, segs.len() as u32, "ple_fusion")?;
        Ok(())
    }

    /// Trunk layers `layers` for window rows `0..n` split into `segs`.
    fn enc_layers(&self, cmd: &mut CommandBatch<'_>, layers: std::ops::Range<usize>, segs: &[Seg], n: usize, mode: Mode) -> Result<()> {
        let hcd = self.cfg().hc_dim();
        for il in layers {
            let lw = &self.weights.layers[il];
            self.enc_ple(cmd, lw, segs, n, mode)?;
            self.enc_hc_pre(cmd, &lw.hc_attn, 0, n, mode, "hc_attn")?;
            match &lw.attn {
                Qwen4AttnWeights::Gdn(gw) => self.enc_gdn(cmd, il, gw, segs, n, mode)?,
                Qwen4AttnWeights::Qsa(qw) => self.enc_qsa(cmd, AttnLayer::Trunk(il), qw, segs, n, mode)?,
            }
            self.tap(cmd, 2 * il, &rows(&self.s.res_hc, n - 1, 1, hcd), hcd)?;
            self.enc_hc_pre(cmd, &lw.hc_ffn, 0, n, mode, "hc_ffn")?;
            self.enc_moe(cmd, &lw.moe, n, mode)?;
            self.tap(cmd, 2 * il + 1, &rows(&self.s.res_hc, n - 1, 1, hcd), hcd)?;
        }
        Ok(())
    }

    /// Embedding of `n` tokens read from `tok_src` (u32 GPU buffer) into `res_hc`.
    fn enc_embed(&self, cmd: &mut CommandBatch<'_>, tok_src: &BufferView, n: usize) -> Result<()> {
        let cfg = self.cfg();
        self.o.embed(
            cmd,
            &self.weights.token_embd.view,
            tok_src,
            &rows(&self.s.res_hc, 0, n, cfg.hc_dim()),
            n as u32,
            cfg.hidden_size as u32,
            cfg.hc_count as u32,
            cfg.vocab_size as u32,
        )?;
        self.step(cmd, 1, "embed")
    }

    /// Output head over window rows `t0..t0+n`: HC collapse, then argmax into `out_tok[0..n]`
    /// (greedy) or full logits into `logits[0..n]`.
    fn enc_head(&self, cmd: &mut CommandBatch<'_>, t0: usize, n: usize, sampling: SamplingMode) -> Result<()> {
        let cfg = self.cfg();
        let d = cfg.hidden_size;
        let hc = &self.weights.output_hc;
        self.enc_hc_pre(cmd, hc, t0, n, Mode::Seq, "hc_head")?;
        let cur = rows(&self.s.cur, t0, n, d);
        self.tap(cmd, 2 * cfg.n_trunk_layers, &rows(&self.s.cur, t0 + n - 1, 1, d), d)?;
        let w = self.weights.output.q4w();
        match sampling {
            SamplingMode::Greedy if self.skip("lm") => {}
            SamplingMode::Greedy => {
                self.q.lm_head_argmax(cmd, &w, d as u32, &cur, d as u32, &self.s.lm_scratch, &self.s.out_tok, n as u32, cfg.vocab_size as u32)?;
                self.step(cmd, 2, "lm_head")?;
            }
            SamplingMode::Logits => {
                self.q.lm_head_logits(cmd, &w, d as u32, cfg.vocab_size as u32, &cur, d as u32, &self.s.logits, n as u32)?;
                self.step(cmd, 1, "lm_head")?;
            }
        }
        Ok(())
    }

    /// MTP layer (`blk.40`) over `n` pairs `(tok_src[i], h_src[i])` at MTP positions `pos..` of
    /// sequence 0. With `head = Some(j)`, the draft argmax of the last row goes to `draft[j + 1]`
    /// (and, with `draft_conf`, its confidence to `conf[j]`). Leaves the MTP `h_nextn` of each row
    /// in `res_hc`.
    fn enc_mtp(&self, cmd: &mut CommandBatch<'_>, tok_src: &BufferView, h_src: &BufferView, n: usize, pos: usize, head: Option<usize>) -> Result<()> {
        let mw = self.weights.mtp.as_ref().ok_or_else(|| EngineError::Unsupported("model has no MTP layer".into()))?;
        let ms = self.s.mtp.as_ref().ok_or_else(|| EngineError::Unsupported("MTP buffers not allocated".into()))?;
        let cfg = self.cfg();
        let d = cfg.hidden_size;
        let hcd = cfg.hc_dim();
        let hc = cfg.hc_count;
        let mode = mode_for(n);
        let eh = rows(&ms.eh_in, 0, n, hc * 2 * d);
        self.o.mtp_prep(
            cmd,
            &self.weights.token_embd.view,
            tok_src,
            &mw.enorm,
            &mw.hnorm,
            h_src,
            &eh,
            n as u32,
            d as u32,
            hc as u32,
            cfg.vocab_size as u32,
            cfg.rms_norm_eps,
        )?;
        self.step(cmd, 1, "mtp_prep")?;
        let res = rows(&self.s.res_hc, 0, n, hcd);
        let m = Self::mat(&mw.eh_proj, &res, d);
        match mode_for(n * hc) {
            Mode::Seq => self.q.gemv_multi(cmd, std::slice::from_ref(&m), &eh, (2 * d) as u32, (n * hc) as u32, &Q4Epilogue::None)?,
            Mode::Prefill => self.q.gemm_prefill(cmd, &m, &eh, (2 * d) as u32, (n * hc) as u32, &Q4Epilogue::None)?,
        }
        self.step(cmd, 1, "mtp_eh")?;
        let lw = &mw.layer;
        let segs = [Seg { seq: 0, r0: 0, len: n, pos }];
        self.enc_hc_pre(cmd, &lw.hc_attn, 0, n, mode, "mtp_hc")?;
        match &lw.attn {
            Qwen4AttnWeights::Qsa(qw) => self.enc_qsa(cmd, AttnLayer::Mtp, qw, &segs, n, mode)?,
            Qwen4AttnWeights::Gdn(_) => return Err(EngineError::Unsupported("recurrent MTP layer".into())),
        }
        self.enc_hc_pre(cmd, &lw.hc_ffn, 0, n, mode, "mtp_hc")?;
        self.enc_moe(cmd, &lw.moe, n, mode)?;
        if let Some(j) = head {
            self.enc_hc_pre(cmd, &mw.hc_head, n - 1, 1, Mode::Seq, "mtp_head")?;
            let cur = rows(&self.s.cur, n - 1, 1, d);
            let w = self.weights.output.q4w();
            let out = ms.draft.slice((j + 1) * 4, 4);
            let conf = rows(&ms.conf, j, 1, 4);
            let ctx = self.draft_ctx.as_ref().filter(|c| c.n > 0 && (self.draft_rows as usize) < self.cfg().vocab_size);
            if ctx.is_none() && !self.draft_conf {
                self.q.lm_head_argmax(cmd, &w, d as u32, &cur, d as u32, &self.s.lm_scratch, &out, 1, self.draft_rows)?;
                self.step(cmd, 2, "mtp_lm")?;
            } else {
                // Shortlist and context rows side by side, then one merge of both partial sets
                // (which also writes the draft's confidence when the policy reads it).
                let ls = &self.s.lm_scratch;
                let n1 = self.q.lm_head_argmax_partials(cmd, &w, d as u32, &cur, ls, self.draft_rows)?;
                let (n2, ids) = match ctx {
                    Some(c) => {
                        let cw = Q4Weight { view: c.w.slice(0, c.n * c.row_bytes), ty: w.ty, packed: false };
                        let part2 = ls.slice(n1 as usize * 8, ls.len - n1 as usize * 8);
                        (self.q.lm_head_argmax_partials(cmd, &cw, d as u32, &cur, &part2, c.n as u32)?, c.ids.clone())
                    }
                    None => (0, ms.tok.clone()),
                };
                self.step(cmd, 1 + (n2 > 0) as u32, "mtp_lm")?;
                self.o.argmax_merge(cmd, ls, n1, n2, &ids, &out, self.draft_conf.then_some(&conf))?;
                self.step(cmd, 1, "mtp_lm")?;
            }
            if let Some(lg) = self.spec_dbg_logits.as_ref().filter(|_| j < 4) {
                let vocab = self.cfg().vocab_size;
                self.q.lm_head_logits(cmd, &w, d as u32, vocab as u32, &cur, d as u32, &lg.slice(j * vocab * 4, vocab * 4), 1)?;
                self.step(cmd, 1, "mtp_lm_dbg")?;
            }
        }
        Ok(())
    }

    /// Encodes the pending verify bookkeeping and a `k`-token MTP draft chain after `draft[0]`,
    /// from MTP position `start`, writing the drafts to `draft[1..=k]`. With `mtp_merge`, a
    /// pending MTP refresh of the accepted rows and the first draft row run as one MTP window
    /// (`T = accepted + 1`); row `t` of a window has the bits of a 1-row pass, so the drafts do not
    /// change.
    fn enc_draft_chain(&self, cmd: &mut CommandBatch<'_>, draft: &BufferView, start: usize, k: usize) -> Result<()> {
        let hcd = self.cfg().hc_dim();
        let ms = self.s.mtp.as_ref().ok_or_else(|| EngineError::Unsupported("MTP buffers not allocated".into()))?;
        let merge = match self.pending.refresh {
            Some((p, na)) if self.mtp_merge && p + na == start && na == self.h_draft_row && na < QWEN4_METAL_MAX_WINDOW => Some(na),
            _ => None,
        };
        let mut h_row = rows(&ms.h_saved, self.h_draft_row, 1, hcd);
        let mut j0 = 0;
        if let Some(na) = merge {
            self.enc_pending_parts(cmd, true, false)?;
            // Rows 0..na are the refresh pairs (h_saved[i], accepted[i]) and row na the first
            // draft pair (h_saved[na], cur); their tokens sit contiguously in `mtp.tok`.
            let cur = Self::read_u32(draft, 0, 1);
            Self::write_u32(&ms.tok, na, &cur);
            let n = na + 1;
            self.enc_mtp(cmd, &ms.tok.slice(0, n * 4), &rows(&ms.h_saved, 0, n, hcd), n, start - na, Some(0))?;
            h_row = rows(&self.s.res_hc, na, 1, hcd);
            j0 = 1;
        } else {
            self.enc_pending(cmd)?;
        }
        for j in j0..k {
            let h = if j == j0 { h_row.clone() } else { rows(&self.s.res_hc, 0, 1, hcd) };
            self.enc_mtp(cmd, &draft.slice(j * 4, 4), &h, 1, start + j, Some(j))?;
        }
        Ok(())
    }

    /// Encodes the verify bookkeeping left by `commit_verify_replay` (replay, then MTP refresh).
    fn enc_pending(&self, cmd: &mut CommandBatch<'_>) -> Result<()> {
        self.enc_pending_parts(cmd, true, true)
    }

    fn enc_pending_parts(&self, cmd: &mut CommandBatch<'_>, do_replay: bool, do_refresh: bool) -> Result<()> {
        if let Some(n_keep) = self.pending.replay.filter(|_| do_replay) {
            let p_new = self.seqs[0].parity;
            self.enc_replay(cmd, 0..self.cfg().n_trunk_layers, n_keep, 1 - p_new, p_new)?;
        }
        if let Some((pos, n)) = self.pending.refresh.filter(|_| do_refresh) {
            let ms = self.s.mtp.as_ref().ok_or_else(|| EngineError::Unsupported("MTP buffers not allocated".into()))?;
            let hcd = self.cfg().hc_dim();
            self.enc_mtp(cmd, &ms.tok.slice(0, n * 4), &rows(&ms.h_saved, 0, n, hcd), n, pos, None)?;
        }
        Ok(())
    }

    /// Replays the first `n_keep` rows of the last window through the GDN and PLE conv states of
    /// `layers`: reads arena `p_old`, writes arena `p_new`, from the GDN inputs each layer kept.
    fn enc_replay(&self, cmd: &mut CommandBatch<'_>, layers: std::ops::Range<usize>, n_keep: usize, p_old: usize, p_new: usize) -> Result<()> {
        {
            let cfg = self.cfg();
            let sq = &self.seqs[0];
            let vd = cfg.ssm_value_dim();
            let mut nd = 0u32;
            for (il, lw) in self.weights.layers.iter().enumerate().take(layers.end).skip(layers.start) {
                if let (Some(pw), Some(conv)) = (&lw.ple, &sq.ple_conv) {
                    let hcd = cfg.hc_dim();
                    self.o.ple_fusion(
                        cmd,
                        &PleFusionBufs {
                            ple_key: &self.s.ple_key,
                            ple_val: &self.s.ple_val,
                            res_hc: &self.s.res_hc,
                            norm_key: &pw.norm_key,
                            norm_query: &pw.norm_query,
                            norm_conv: &pw.norm_conv,
                            conv1d_bf16: &pw.conv1d,
                            conv_in: &conv[p_old],
                            conv_out: &conv[p_new],
                            normed_save: &rows(&self.s.ple_normed_seq, 0, n_keep, hcd),
                        },
                        n_keep as u32,
                        cfg.rms_norm_eps,
                        true,
                    )?;
                    nd += 1;
                }
                if let (Qwen4AttnWeights::Gdn(gw), Some(st)) = (&lw.attn, &sq.gdn[il]) {
                    let (qkvz, ba) = self.gdn_inputs(il, n_keep);
                    self.o.gdn(
                        cmd,
                        &GdnBufs {
                            qkvz: &qkvz,
                            ba: &ba,
                            conv_w: &gw.conv1d,
                            dt_bias: &gw.dt_bias,
                            ssm_a: &gw.ssm_a,
                            ssm_norm: &gw.ssm_norm,
                            conv_in: &st.conv[p_old],
                            conv_out: &st.conv[p_new],
                            ssm_in: &st.ssm[p_old],
                            ssm_out: &st.ssm[p_new],
                            gdn_out: &rows(&self.s.gdn_out, 0, n_keep, vd),
                        },
                        n_keep as u32,
                        cfg.ssm_group_count as u32,
                        cfg.ssm_time_step_rank as u32,
                        cfg.rms_norm_eps,
                        true,
                    )?;
                    nd += 1;
                }
            }
            if nd > 0 {
                self.step(cmd, nd, "replay")?;
            }
        }
        Ok(())
    }

    fn add_profile(&mut self, rep: loopy_metal::ProfileReport) {
        for (k, v) in rep.stages {
            let e = self.profile.entry(k).or_default();
            e.gpu_ms += v.gpu_ms;
            e.wall_ms += v.wall_ms;
            e.calls += v.calls;
        }
    }

    /// Per-stage GPU time table collected with `LOOPY_QWEN4_PROFILE=1` (one command buffer per
    /// stage, so absolute times include a commit round trip per stage).
    pub fn profile_table(&self) -> String {
        let total: f64 = self.profile.values().map(|s| s.gpu_ms).sum();
        let mut v: Vec<_> = self.profile.iter().collect();
        v.sort_by(|a, b| b.1.gpu_ms.total_cmp(&a.1.gpu_ms));
        let mut out = format!("{:<14} {:>10} {:>8} {:>10}\n", "stage", "gpu_ms", "share", "calls");
        for (k, s) in v {
            out.push_str(&format!(
                "{:<14} {:>10.2} {:>7.1}% {:>10}\n",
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

    // -----------------------------------------------------------------------
    // CPU-side token bookkeeping
    // -----------------------------------------------------------------------

    fn check_tokens(&self, seq: usize, tokens: &[u32]) -> Result<()> {
        let vocab = self.cfg().vocab_size;
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= vocab) {
            return Err(EngineError::InvalidArgument(format!("token {t} >= vocab {vocab}")));
        }
        let sq = &self.seqs[seq];
        if sq.seq_len + tokens.len() > sq.kv_cap {
            return Err(EngineError::InvalidArgument(format!(
                "context {} exceeds the KV capacity {} (set a larger one with --ctx-size or LOOPY_QWEN4_KV_CAP)",
                sq.seq_len + tokens.len(),
                sq.kv_cap
            )));
        }
        Ok(())
    }

    /// Appends `tokens` to sequence `seq`'s history and gathers their PLE rows into
    /// `ple_emb[row0..]`. The caller guarantees that no in-flight GPU work reads those rows.
    fn push_tokens_and_gather(&mut self, seq: usize, tokens: &[u32], row0: usize) -> Result<()> {
        let sq = &mut self.seqs[seq];
        let start = sq.history.len();
        sq.history.extend_from_slice(tokens);
        if let Some(g) = &self.ple {
            let pd = g.output_dim();
            g.gather_into(&sq.history, start, tokens.len(), &rows(&self.s.ple_emb, row0, tokens.len(), pd))?;
        }
        Ok(())
    }

    /// `push_tokens_and_gather` for one token of each `(seq, token)` item into row `i`, with the
    /// PLE gathers of the rows spread over threads (a cold gather is page-fault bound). Each row is
    /// gathered by one thread, so the values are the same as one at a time.
    fn push_and_gather_rows(&mut self, items: &[(usize, u32)]) -> Result<()> {
        for &(seq, tok) in items {
            self.seqs[seq].history.push(tok);
        }
        let Some(g) = &self.ple else { return Ok(()) };
        let pd = g.output_dim();
        let threads = if items.len() >= 4 && self.par_gather {
            std::thread::available_parallelism().map_or(1, |n| n.get()).min(8).min(items.len())
        } else {
            1
        };
        let seqs = &self.seqs;
        let emb = &self.s.ple_emb;
        let one = |r: usize, seq: usize| -> Result<()> {
            let h = &seqs[seq].history;
            g.gather_into(h, h.len() - 1, 1, &rows(emb, r, 1, pd))?;
            Ok(())
        };
        if threads <= 1 {
            for (r, &(seq, _)) in items.iter().enumerate() {
                one(r, seq)?;
            }
            return Ok(());
        }
        let per = items.len().div_ceil(threads);
        std::thread::scope(|sc| {
            let jobs: Vec<_> = items
                .chunks(per)
                .enumerate()
                .map(|(c, chunk)| {
                    let one = &one;
                    sc.spawn(move || chunk.iter().enumerate().try_for_each(|(i, &(seq, _))| one(c * per + i, seq)))
                })
                .collect();
            jobs.into_iter()
                .try_for_each(|j| j.join().unwrap_or_else(|_| Err(EngineError::InvalidConfig("PLE gather thread panicked".into()))))
        })
    }

    /// Copies the output-head rows of `tokens` outside the draft shortlist into the draft
    /// context set (no GPU work may be reading it).
    fn draft_ctx_add(&mut self, tokens: &[u32]) {
        let shortlist = self.draft_rows as usize;
        let out = &self.weights.output.view;
        let Some(c) = self.draft_ctx.as_mut() else { return };
        for &t in tokens {
            let t = t as usize;
            if t < shortlist || c.n >= c.cap || c.present[t / 64] >> (t % 64) & 1 != 0 {
                continue;
            }
            c.present[t / 64] |= 1 << (t % 64);
            // Safety: the row lies inside the output tensor's view, the destination inside `w`,
            // and nothing in flight reads `w` or `ids`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    out.buffer.contents_ptr().add(out.offset + t * c.row_bytes),
                    c.w.buffer.contents_ptr().add(c.w.offset + c.n * c.row_bytes),
                    c.row_bytes,
                );
            }
            Self::write_u32(&c.ids, c.n, &[t as u32]);
            c.n += 1;
        }
    }

    fn draft_ctx_reset(&mut self) {
        if let Some(c) = self.draft_ctx.as_mut() {
            c.n = 0;
            c.present.fill(0);
        }
    }

    fn write_u32(v: &BufferView, at: usize, vals: &[u32]) {
        v.buffer.write_slice(v.offset + at * 4, vals);
    }

    fn read_u32(v: &BufferView, at: usize, n: usize) -> Vec<u32> {
        let p = unsafe { v.buffer.contents_ptr().add(v.offset).cast::<u32>() };
        (at..at + n).map(|i| unsafe { p.add(i).read_volatile() }).collect()
    }

    fn read_out_tok(&self, n: usize) -> Result<Vec<u32>> {
        self.check_hc_sync()?;
        Ok(Self::read_u32(&self.s.out_tok, 0, n))
    }

    fn read_logits(&self, row: usize) -> Result<Vec<f32>> {
        self.check_hc_sync()?;
        let v = self.cfg().vocab_size;
        let p = unsafe { self.s.logits.buffer.contents_ptr().add(self.s.logits.offset).cast::<f32>() };
        Ok(unsafe { std::slice::from_raw_parts(p.add(row * v), v).to_vec() })
    }

    /// The next token can already be using the counters. Only word 2 is a sticky error.
    fn check_hc_sync(&self) -> Result<()> {
        let sync = &self.s.hc_sync;
        let words = unsafe { sync.buffer.contents_ptr().add(sync.offset).cast::<u32>() };
        if let Some(slot) = (0..HC_SYNC_SLOTS).find(|&i| unsafe { words.add(4 * i + 2).read_volatile() != 0 }) {
            return Err(EngineError::Unsupported(format!(
                "invalid fused HC tile count in sync slot {slot}. Retry with LOOPY_QWEN4_HC_FUSE=0"
            )));
        }
        Ok(())
    }

    /// Debug taps of the last forward (`LOOPY_QWEN4_DEBUG_TAPS=1`): `res_hc` after every
    /// attention and FFN block of the last token, then the collapsed pre-LM-head state. Same
    /// layout as `CpuQwen4State::taps`.
    pub fn read_debug_taps(&self) -> Option<Vec<Vec<f32>>> {
        let t = self.s.taps.as_ref()?;
        let cfg = self.cfg();
        let hcd = cfg.hc_dim();
        let n = 2 * cfg.n_trunk_layers;
        let all: Vec<f32> = unsafe {
            std::slice::from_raw_parts(t.buffer.contents_ptr().add(t.offset).cast::<f32>(), n * hcd + cfg.hidden_size).to_vec()
        };
        let mut out: Vec<Vec<f32>> = all[..n * hcd].chunks(hcd).map(|c| c.to_vec()).collect();
        out.push(all[n * hcd..].to_vec());
        Some(out)
    }

    /// Waits for a submission plus every async one before it, collecting their timings.
    fn finish(&mut self, pending: PendingCommandBatch) -> Result<f64> {
        let (t, rep) = pending.wait()?;
        let mut gpu = t.gpu_ms;
        for p in std::mem::take(&mut self.inflight) {
            let (t2, rep2) = p.wait()?;
            gpu += t2.gpu_ms;
            self.add_profile(rep2);
        }
        self.add_profile(rep);
        Ok(gpu)
    }

    // -----------------------------------------------------------------------
    // Forward passes
    // -----------------------------------------------------------------------

    /// One synchronous window of `1..=16` tokens of sequence 0 (decode kernels with `T = n`).
    /// With `save_h`, the trunk hidden states of all rows go to `h_saved` (MTP).
    fn run_window(&mut self, tokens: &[u32], sampling: SamplingMode, head_rows: usize, save_h: bool) -> Result<(f64, f64)> {
        let n = tokens.len();
        if n == 0 || n > QWEN4_METAL_MAX_WINDOW {
            return Err(EngineError::InvalidArgument(format!("window of {n} tokens (1..=16)")));
        }
        self.check_tokens(0, tokens)?;
        self.pre_mtp = None;
        let wall = Instant::now();
        self.push_tokens_and_gather(0, tokens, 0)?;
        Self::write_u32(&self.s.tok_ids, 0, tokens);
        let start = self.seqs[0].seq_len;
        self.dispatches.set(0);
        let mut cmd = self.begin("qwen4_window")?;
        self.enc_pending(&mut cmd)?;
        let tok_ids = self.s.tok_ids.slice(0, n * 4);
        self.enc_embed(&mut cmd, &tok_ids, n)?;
        let segs = [Seg { seq: 0, r0: 0, len: n, pos: start }];
        self.enc_layers(&mut cmd, 0..self.cfg().n_trunk_layers, &segs, n, Mode::Seq)?;
        if save_h {
            if let Some(ms) = &self.s.mtp {
                let hcd = self.cfg().hc_dim();
                self.o.copy_f32(&cmd, &rows(&self.s.res_hc, 0, n, hcd), &rows(&ms.h_saved, 0, n, hcd), (n * hcd) as u32)?;
                self.dispatches.set(self.dispatches.get() + 1);
            }
        }
        self.enc_head(&mut cmd, n - head_rows, head_rows, sampling)?;
        let disp = self.dispatches.get();
        let gpu_ms = self.finish(cmd.commit_async()?)?;
        self.pending = PendingCommit::default();
        self.h_saved_valid = false;
        self.mtp_kv_len = self.mtp_kv_len.min(start);
        if n == 1 {
            self.last_token_dispatches = disp;
        }
        let sq = &mut self.seqs[0];
        sq.parity ^= 1;
        sq.seq_len += n;
        Ok((gpu_ms, wall.elapsed().as_secs_f64() * 1000.0))
    }

    /// Runs `tokens` (1..=16) as one window and returns the next token for every position.
    pub fn forward_window(&mut self, tokens: &[u32], sampling: SamplingMode) -> Result<ForwardWindowOutput> {
        let n = tokens.len();
        let (gpu_ms, wall_ms) = self.run_window(tokens, sampling, n, false)?;
        self.window_output(n, sampling, gpu_ms, wall_ms)
    }

    fn window_output(&self, n: usize, sampling: SamplingMode, gpu_ms: f64, wall_ms: f64) -> Result<ForwardWindowOutput> {
        Ok(match sampling {
            SamplingMode::Greedy => ForwardWindowOutput { token_ids: self.read_out_tok(n)?, logits: None, gpu_ms, wall_ms },
            SamplingMode::Logits => {
                let ids = (0..n).map(|r| self.read_logits(r).map(|l| argmax(&l))).collect::<Result<Vec<_>>>()?;
                ForwardWindowOutput { token_ids: ids, logits: Some(self.read_logits(n - 1)?), gpu_ms, wall_ms }
            }
        })
    }

    /// Debug: resets, runs the first `n_layers` trunk layers over `tokens` as one prefill chunk
    /// and returns `res_hc` for every token (`[T][hc_dim]`) and `cur` (`[T][d]`).
    pub fn debug_trunk_res_hc(&mut self, tokens: &[u32], n_layers: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        self.warmup()?;
        self.reset()?;
        self.check_tokens(0, tokens)?;
        let n = tokens.len();
        if n > self.s.cap_tok {
            return Err(EngineError::InvalidArgument("debug_trunk_res_hc: more tokens than the chunk".into()));
        }
        self.push_tokens_and_gather(0, tokens, 0)?;
        Self::write_u32(&self.s.tok_ids, 0, tokens);
        let mode = mode_for(n);
        let mut cmd = self.begin("qwen4_debug")?;
        let tok_ids = self.s.tok_ids.slice(0, n * 4);
        self.enc_embed(&mut cmd, &tok_ids, n)?;
        let segs = [Seg { seq: 0, r0: 0, len: n, pos: 0 }];
        self.enc_layers(&mut cmd, 0..n_layers, &segs, n, mode)?;
        cmd.commit_and_wait()?;
        self.seqs[0].parity ^= 1;
        self.seqs[0].seq_len += n;
        let cfg = self.cfg();
        let read = |v: &BufferView, len: usize| -> Vec<f32> {
            unsafe { std::slice::from_raw_parts(v.buffer.contents_ptr().add(v.offset).cast::<f32>(), len).to_vec() }
        };
        Ok((read(&self.s.res_hc, n * cfg.hc_dim()), read(&self.s.cur, n * cfg.hidden_size)))
    }

    /// Timing experiment: one command buffer that runs only the kernels of `class` for every trunk
    /// layer (real weights, `n`-token windows, current scratch contents), with a buffer barrier
    /// after each dispatch when `barriers`. Returns the median GPU ms of `reps` buffers and the
    /// number of dispatches per buffer. The outputs are garbage. Classes: hc_down, hc_up, hc,
    /// hcx, proj, out, router, moe_gu, moe_dn, moe, moeg (grouped MoE: plan, gate_up, down, combine;
    /// moeg_gu / moeg_dn time the plan plus one half), lm, empty.
    pub fn debug_class_bench(&mut self, class: &str, n: usize, barriers: bool, reps: usize) -> Result<(f64, u32)> {
        self.drain_inflight()?;
        let cfg = self.cfg().clone();
        let s = &self.s;
        let d = cfg.hidden_size;
        let hcd = cfg.hc_dim();
        let li = self.hc_shape.hc_li_stride as usize;
        let nt = n as u32;
        let res = rows(&s.res_hc, 0, n, hcd);
        let hc_li = rows(&s.hc_li, 0, n, li);
        let cur = rows(&s.cur, 0, n, d);
        let inv = rows(&s.inv, 0, n, 4);
        let top_k = cfg.n_experts_used;
        let ids = rows(&s.topk_ids, 0, n, top_k);
        let tw = rows(&s.topk_w, 0, n, top_k);
        let inter = rows(&s.moe_inter, 0, n, Q4Q_MOE_SLOTS as usize * cfg.expert_ff);
        let sh_gate = s.sh_gate.slice(0, n.next_multiple_of(4) * 4);
        let logits = rows(&s.router_logits, 0, n, cfg.n_experts);
        // `LOOPY_CB_OVERLAP=<o>`: the routed experts of row t share o experts with row t - 1 (at
        // other slots), so the MoE classes see the expert reuse of a real verify window.
        if let Some(ov) = std::env::var("LOOPY_CB_OVERLAP").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
            let mut prev: Vec<u32> = (0..top_k as u32).map(|i| (i * 37 + 11) % 256).collect();
            let mut all = Vec::new();
            for t in 0..n {
                if t > 0 {
                    let mut next: Vec<u32> = prev.iter().rev().take(ov.min(top_k)).copied().collect();
                    let mut c = 0u32;
                    while next.len() < top_k {
                        let e = (prev[0] + 101 + 13 * c + 29 * t as u32) % 256;
                        c += 1;
                        if !prev.contains(&e) && !next.contains(&e) {
                            next.push(e);
                        }
                    }
                    next.rotate_left(1);
                    prev = next;
                }
                all.extend_from_slice(&prev);
            }
            Self::write_u32(&ids, 0, &all);
        }
        let mut times = Vec::new();
        let mut nd = 0u32;
        for _ in 0..reps {
            nd = 0;
            let mut cmd = CommandBatch::begin_concurrent(&self.device, self.weights.residency_set(), Some("kbench"))?;
            if class == "ovl" || class == "ovl_serial" {
                // Overlap test: the HC chain of every layer, then the router chain of every layer
                // on other buffers (input `qg`), in one encoder (`ovl_serial`) or two (`ovl`).
                for lw in self.weights.layers.iter().take(cfg.n_trunk_layers) {
                    for hc in [&lw.hc_attn, &lw.hc_ffn] {
                        self.q.hc_down_inv(&cmd, &res, &hc.norm, &hc.down.q4w(), &hc_li, hc.down.rows(), &self.hc_shape, nt, Some(&inv))?;
                        cmd.memory_barrier_buffers();
                        self.q.hc_up_collapse_inv(&cmd, &res, &hc.norm, &hc_li, &hc.up.q4w(), &cur, d as u32, &self.hc_shape, nt, Some(&inv))?;
                        cmd.memory_barrier_buffers();
                        nd += 2;
                    }
                }
                if class == "ovl" {
                    cmd.split_encoder()?;
                }
                let x = rows(&s.qg, 0, n, d);
                for lw in self.weights.layers.iter().take(cfg.n_trunk_layers) {
                    self.q.router_topk(&cmd, &lw.moe.router, &x, d as u32, d as u32, cfg.n_experts as u32, top_k as u32, &logits, &ids, &tw, nt)?;
                    cmd.memory_barrier_buffers();
                    nd += 2;
                }
                let (t, _) = cmd.commit_and_wait()?;
                times.push(t.gpu_ms);
                continue;
            }
            let bar = |cmd: &CommandBatch<'_>, k: u32, nd: &mut u32| {
                *nd += k;
                if barriers {
                    cmd.memory_barrier_buffers();
                }
            };
            for lw in self.weights.layers.iter().take(cfg.n_trunk_layers) {
                for hc in [&lw.hc_attn, &lw.hc_ffn] {
                    // hcx: the three-kernel HC; hcx_norm / hcx_dn / hcx_up time one of them.
                    if class.starts_with("hcx") {
                        let xn = rows(&s.hc_xn, 0, n, hcd);
                        let lo = rows(&s.hc_lo, 0, n, self.hc_shape.n_lr as usize);
                        if class == "hcx" || class == "hcx_norm" {
                            self.q.hc_norm(&cmd, &res, &hc.norm, &xn, &inv, &self.hc_shape, nt)?;
                            bar(&cmd, 1, &mut nd);
                        }
                        if class == "hcx" || class == "hcx_dn" {
                            self.q.hc_down_xn(&cmd, &xn, &hc.down.q4w(), &hc_li, &lo, hc.down.rows(), &self.hc_shape, nt, self.hc_xn_rows_for(n).max(1))?;
                            bar(&cmd, 1, &mut nd);
                        }
                        if class == "hcx" || class == "hcx_up" {
                            self.q.hc_up_xn(&cmd, &xn, &lo, &hc.up.q4w(), &cur, d as u32, &self.hc_shape, nt)?;
                            bar(&cmd, 1, &mut nd);
                        }
                    }
                    if class.starts_with("hcs") {
                        let part = rows(&s.hc_part, 0, n, 4 * li);
                        let r = self.hc_s_rows(n);
                        let ks = self.hc_s_ks.max(1);
                        let uc = self.hc_s_cols(n);
                        let lo = (self.hc_s_fin > 0 && n >= self.hc_s_fin).then(|| rows(&s.hc_lo, 0, n, self.hc_shape.n_lr as usize));
                        if class == "hcs2" || class == "hcs2_dn" {
                            let lo = rows(&s.hc_lo, 0, n, self.hc_shape.n_lr as usize);
                            let slot = self.next_hc_slot();
                            self.q.hcs_down_fin(&cmd, &res, &hc.norm, &hc.down.q4w(), &part, &inv, &lo, &hc_li, hc.down.rows(), &self.hc_shape, nt, r, ks, &s.hc_sync, slot)?;
                            bar(&cmd, 1, &mut nd);
                        }
                        if class == "hcs2" || class == "hcs2_up" {
                            let lo = rows(&s.hc_lo, 0, n, self.hc_shape.n_lr as usize);
                            self.q.hcs_up_lo(&cmd, &res, &hc.norm, &lo, &inv, &hc.up.q4w(), &cur, d as u32, &self.hc_shape, nt, uc)?;
                            bar(&cmd, 1, &mut nd);
                        }
                        if class == "hcsf" {
                            let slot = self.next_hc_slot();
                            self.q.hcs_fused(&cmd, &res, &hc.norm, &hc.down.q4w(), &hc.up.q4w(), &part, &inv, &hc_li, &cur, d as u32, hc.down.rows(), &self.hc_shape, nt, r, ks, uc, lo.as_ref(), &s.hc_sync, slot, self.hc_spin_cap)?;
                            bar(&cmd, 1, &mut nd);
                        }
                        if class == "hcs" || class == "hcs_dn" || class == "hcs_nbm" {
                            self.q.hcs_down(&cmd, &res, &hc.norm, &hc.down.q4w(), &part, &inv, hc.down.rows(), &self.hc_shape, nt, r, ks)?;
                            // hcs_nbm: no barrier between the two kernels (timing bound of a merge).
                            if class == "hcs_nbm" {
                                nd += 1;
                            } else {
                                bar(&cmd, 1, &mut nd);
                            }
                        }
                        if class == "hcs" || class == "hcs_up" || class == "hcs_nbm" {
                            self.q.hcs_up(&cmd, &res, &hc.norm, &part, &inv, &hc_li, &hc.up.q4w(), &cur, d as u32, hc.down.rows(), &self.hc_shape, nt, uc)?;
                            bar(&cmd, 1, &mut nd);
                        }
                    }
                    if class == "hc_down" || class == "hc" {
                        self.q.hc_down_inv(&cmd, &res, &hc.norm, &hc.down.q4w(), &hc_li, hc.down.rows(), &self.hc_shape, nt, Some(&inv))?;
                        bar(&cmd, 1, &mut nd);
                    }
                    if class == "hc_up" || class == "hc" {
                        self.q.hc_up_collapse_inv(&cmd, &res, &hc.norm, &hc_li, &hc.up.q4w(), &cur, d as u32, &self.hc_shape, nt, Some(&inv))?;
                        bar(&cmd, 1, &mut nd);
                    }
                }
                match (class, &lw.attn) {
                    ("proj", Qwen4AttnWeights::Gdn(gw)) => {
                        let (qkvz, ba) = self.gdn_inputs(0, n);
                        let qkvz_w = cfg.ssm_conv_channels() + cfg.ssm_value_dim();
                        let k = self.enc_proj(&cmd, &[Self::mat(&gw.qkvz, &qkvz, qkvz_w), Self::mat(&gw.ba, &ba, 2 * cfg.ssm_time_step_rank)], &cur, d, nt, Mode::Seq)?;
                        bar(&cmd, k, &mut nd);
                    }
                    ("proj", Qwen4AttnWeights::Qsa(qw)) => {
                        let mut mats = vec![
                            Self::mat(&qw.q, &s.qg, 2 * cfg.n_heads * cfg.head_dim),
                            Self::mat(&qw.k, &s.k, cfg.n_kv_heads * cfg.head_dim),
                            Self::mat(&qw.v, &s.v, cfg.n_kv_heads * cfg.value_dim),
                        ];
                        if let Some(ix) = &qw.indexer {
                            mats.push(Self::mat(&ix.k_proj, &s.idx_k, cfg.indexer_head_dim));
                        }
                        let k = self.enc_proj(&cmd, &mats, &cur, d, nt, Mode::Seq)?;
                        bar(&cmd, k, &mut nd);
                    }
                    ("out", Qwen4AttnWeights::Gdn(gw)) => {
                        let vd = cfg.ssm_value_dim();
                        self.enc_out_combine(&cmd, &gw.ssm_out, &s.gdn_out, vd, 0, n, Mode::Seq, None)?;
                        bar(&cmd, 1, &mut nd);
                    }
                    ("out", Qwen4AttnWeights::Qsa(qw)) => {
                        let ao_w = cfg.n_heads * cfg.value_dim;
                        self.enc_out_combine(&cmd, &qw.o, &s.attn_out, ao_w, 0, n, Mode::Seq, None)?;
                        bar(&cmd, 1, &mut nd);
                    }
                    _ => {}
                }
                let m = &lw.moe.moe;
                if class == "router" {
                    self.q.router_topk(&cmd, &lw.moe.router, &cur, d as u32, d as u32, cfg.n_experts as u32, top_k as u32, &logits, &ids, &tw, nt)?;
                    bar(&cmd, 2, &mut nd);
                }
                if class == "moe_gu" || class == "moe" {
                    self.q.moe_gate_up(&cmd, m, &cur, d as u32, &ids, &inter, &sh_gate, nt)?;
                    bar(&cmd, 1, &mut nd);
                }
                if class == "moe_dn" || class == "moe" {
                    self.q.moe_down_combine(&cmd, m, &inter, &ids, &tw, &sh_gate, &res, &hc_li, &self.hc_shape, nt)?;
                    bar(&cmd, 1, &mut nd);
                }
                if class == "moeg" || class == "moeg_gu" || class == "moeg_dn" {
                    let ys = rows(&s.ys, 0, n, Q4Q_MOE_SLOTS as usize * d);
                    self.q.moe_plan(&cmd, &ids, &s.plan, top_k as u32, nt)?;
                    bar(&cmd, 1, &mut nd);
                    if class != "moeg_dn" {
                        self.q.moe_gate_up_grouped(&cmd, m, &cur, d as u32, &s.plan, &inter, &sh_gate, nt)?;
                        bar(&cmd, 1, &mut nd);
                    }
                    if class != "moeg_gu" {
                        self.q.moe_down_grouped(&cmd, m, &inter, &s.plan, &ys, nt)?;
                        bar(&cmd, 1, &mut nd);
                        self.q.moe_combine(&cmd, m, &ys, &tw, &sh_gate, &res, &hc_li, &self.hc_shape, nt)?;
                        bar(&cmd, 1, &mut nd);
                    }
                }
                if class == "empty" {
                    for _ in 0..10 {
                        self.o.copy_f32(&cmd, &s.tok_ids, &s.logits, 4)?;
                        bar(&cmd, 1, &mut nd);
                    }
                }
            }
            if class == "lm" {
                let w = self.weights.output.q4w();
                self.q.lm_head_argmax(&cmd, &w, d as u32, &cur, d as u32, &s.lm_scratch, &s.out_tok, nt, cfg.vocab_size as u32)?;
                bar(&cmd, 2, &mut nd);
            }
            let (t, _) = cmd.commit_and_wait()?;
            times.push(t.gpu_ms);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        Ok((times[times.len() / 2], nd))
    }

    pub fn prefill(&mut self, tokens: &[u32], sampling: SamplingMode) -> Result<PrefillOutput> {
        self.prefill_with_mtp(tokens, sampling, false)
    }

    /// Resets the state and prefills `tokens`. `populate_mtp` also runs the MTP layer over the
    /// prompt (its KV cache for positions `0..n-1`) and keeps the last trunk hidden state for the
    /// first draft.
    pub fn prefill_with_mtp(&mut self, tokens: &[u32], sampling: SamplingMode, populate_mtp: bool) -> Result<PrefillOutput> {
        self.warmup()?;
        self.reset()?;
        let do_mtp = populate_mtp && self.mtp_on;
        self.prefill_seq(0, tokens, sampling, do_mtp)
    }

    /// Prefills sequence `seq` (already reset) with `tokens`.
    pub(crate) fn prefill_seq(&mut self, seq: usize, tokens: &[u32], sampling: SamplingMode, do_mtp: bool) -> Result<PrefillOutput> {
        if tokens.is_empty() {
            return Err(EngineError::InvalidArgument("prefill requires >= 1 token".into()));
        }
        self.check_tokens(seq, tokens)?;
        if do_mtp && seq != 0 {
            return Err(EngineError::InvalidArgument("MTP runs on sequence 0 only".into()));
        }
        if seq == 0 {
            self.pre_mtp = None;
            self.h_saved_valid = false;
            self.mtp_kv_len = 0;
        }
        let initial_seq_len = self.seqs[seq].seq_len;
        let wall = Instant::now();
        let mut gpu_ms = 0.0;
        let total = tokens.len();
        let chunk = if total <= self.exact_prefill_max { QWEN4_METAL_MAX_WINDOW } else { self.s.cap_tok };
        let n_chunks = total.div_ceil(chunk);
        let hcd = self.cfg().hc_dim();
        for (ci, ch) in tokens.chunks(chunk).enumerate() {
            let last = ci + 1 == n_chunks;
            let n = ch.len();
            let offset = ci * chunk;
            let mode = mode_for(n);
            self.push_tokens_and_gather(seq, ch, 0)?;
            Self::write_u32(&self.s.tok_ids, 0, ch);
            // MTP pairs of this chunk: (h[offset+i], tokens[offset+i+1]).
            let n_pairs = if do_mtp { (total - offset - 1).min(n) } else { 0 };
            if n_pairs > 0 {
                let ms = self.s.mtp.as_ref().unwrap();
                Self::write_u32(&ms.tok, 0, &tokens[offset + 1..offset + 1 + n_pairs]);
            }
            let start = self.seqs[seq].seq_len;
            self.dispatches.set(0);
            let mut cmd = self.begin("qwen4_prefill")?;
            let tok_ids = self.s.tok_ids.slice(0, n * 4);
            self.enc_embed(&mut cmd, &tok_ids, n)?;
            let segs = [Seg { seq, r0: 0, len: n, pos: start }];
            self.enc_layers(&mut cmd, 0..self.cfg().n_trunk_layers, &segs, n, mode)?;
            if last {
                self.enc_head(&mut cmd, n - 1, 1, sampling)?;
            }
            if do_mtp {
                let ms = self.s.mtp.as_ref().unwrap();
                if last {
                    self.o.copy_f32(&cmd, &rows(&self.s.res_hc, n - 1, 1, hcd), &rows(&ms.h_saved, 0, 1, hcd), hcd as u32)?;
                }
                if n_pairs > 0 {
                    // `res_hc` rows are the trunk h of this chunk; mtp_prep reads them before the
                    // MTP layer overwrites `res_hc`.
                    let h = rows(&self.s.res_hc, 0, n_pairs, hcd);
                    self.enc_mtp(&mut cmd, &ms.tok.slice(0, n_pairs * 4), &h, n_pairs, offset, None)?;
                }
            }
            gpu_ms += self.finish(cmd.commit_async()?)?;
            let sq = &mut self.seqs[seq];
            sq.parity ^= 1;
            sq.seq_len += n;
        }
        if do_mtp && initial_seq_len == 0 {
            self.h_draft_row = 0;
            self.h_saved_valid = true;
            self.mtp_kv_len = total - 1;
        }
        let wall_ms = wall.elapsed().as_secs_f64() * 1000.0;
        let (next_token_id, logits) = match sampling {
            SamplingMode::Greedy => (self.read_out_tok(1)?[0], None),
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
        Ok(PrefillOutput { next_token_id, logits, prompt_tokens: tokens.len(), gpu_ms, wall_ms, eff_gb_s })
    }

    pub(crate) fn prefill_cap(&self) -> usize {
        self.s.cap_tok
    }

    /// Prefills several independent (already reset) sequences packed into chunks of up to
    /// `cap_tok`, returning each sequence's greedy next token in the order of `items`.
    pub(crate) fn prefill_seqs(&mut self, items: &[(usize, &[u32])]) -> Result<Vec<u32>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        if items.len() > QWEN4_METAL_MAX_WINDOW {
            return Err(EngineError::InvalidArgument(format!("prefill_seqs: {} > {QWEN4_METAL_MAX_WINDOW}", items.len())));
        }
        let cap = self.s.cap_tok;
        for (i, &(seq, toks)) in items.iter().enumerate() {
            if toks.is_empty() {
                return Err(EngineError::InvalidArgument("prefill_seqs: empty prompt".into()));
            }
            if items[..i].iter().any(|&(s, _)| s == seq) {
                return Err(EngineError::InvalidArgument(format!("prefill_seqs: duplicate seq {seq}")));
            }
            self.check_tokens(seq, toks)?;
        }
        let mut out_tokens = vec![0u32; items.len()];
        let mut cursors = vec![0usize; items.len()];
        let hcd = self.cfg().hc_dim();
        loop {
            let mut segs: Vec<Seg> = Vec::new();
            let mut finished: Vec<(usize, usize)> = Vec::new();
            let mut n = 0usize;
            for (i, &(seq, toks)) in items.iter().enumerate() {
                let rem = toks.len() - cursors[i];
                if rem == 0 {
                    continue;
                }
                let take = rem.min(cap - n);
                if take == 0 {
                    break;
                }
                let pos = self.seqs[seq].seq_len;
                let slice = &toks[cursors[i]..cursors[i] + take];
                self.push_tokens_and_gather(seq, slice, n)?;
                Self::write_u32(&self.s.tok_ids, n, slice);
                segs.push(Seg { seq, r0: n, len: take, pos });
                cursors[i] += take;
                if cursors[i] == toks.len() {
                    finished.push((i, n + take - 1));
                }
                n += take;
                if n == cap {
                    break;
                }
            }
            if segs.is_empty() {
                break;
            }
            let mode = mode_for(n);
            self.dispatches.set(0);
            let mut cmd = self.begin("qwen4_prefill_pack")?;
            let tok_ids = self.s.tok_ids.slice(0, n * 4);
            self.enc_embed(&mut cmd, &tok_ids, n)?;
            self.enc_layers(&mut cmd, 0..self.cfg().n_trunk_layers, &segs, n, mode)?;
            if !finished.is_empty() {
                let k = finished.len();
                for (fi, &(_, row)) in finished.iter().enumerate() {
                    self.o.copy_f32(&cmd, &rows(&self.s.res_hc, row, 1, hcd), &rows(&self.s.ple_key, fi, 1, hcd), hcd as u32)?;
                }
                cmd.memory_barrier_buffers();
                self.o.copy_f32(&cmd, &rows(&self.s.ple_key, 0, k, hcd), &rows(&self.s.res_hc, 0, k, hcd), (k * hcd) as u32)?;
                cmd.memory_barrier_buffers();
                self.enc_head(&mut cmd, 0, k, SamplingMode::Greedy)?;
            }
            self.finish(cmd.commit_async()?)?;
            for sg in &segs {
                let sq = &mut self.seqs[sg.seq];
                sq.parity ^= 1;
                sq.seq_len += sg.len;
            }
            if !finished.is_empty() {
                let toks = self.read_out_tok(finished.len())?;
                for ((item_idx, _), tok) in finished.into_iter().zip(toks) {
                    out_tokens[item_idx] = tok;
                }
            }
        }
        Ok(out_tokens)
    }

    /// One decode step for several sequences at once: row `i` is `(seq, token)` at that
    /// sequence's next position. Returns the greedy next token per row.
    pub(crate) fn step_seqs(&mut self, items: &[(usize, u32)]) -> Result<(Vec<u32>, f64)> {
        let n = items.len();
        if n == 0 || n > QWEN4_METAL_MAX_WINDOW {
            return Err(EngineError::InvalidArgument(format!("batch step of {n} rows (1..=16)")));
        }
        let mut segs = Vec::with_capacity(n);
        let mut toks = Vec::with_capacity(n);
        let t0 = std::time::Instant::now();
        for (r, &(seq, tok)) in items.iter().enumerate() {
            if segs.iter().any(|s: &Seg| s.seq == seq) {
                return Err(EngineError::InvalidArgument(format!("sequence {seq} twice in one step")));
            }
            self.check_tokens(seq, &[tok])?;
            segs.push(Seg { seq, r0: r, len: 1, pos: self.seqs[seq].seq_len });
            toks.push(tok);
        }
        self.push_and_gather_rows(items)?;
        Self::write_u32(&self.s.tok_ids, 0, &toks);
        let t1 = std::time::Instant::now();
        self.dispatches.set(0);
        let mut cmd = self.begin("qwen4_batch_step")?;
        let tok_ids = self.s.tok_ids.slice(0, n * 4);
        self.enc_embed(&mut cmd, &tok_ids, n)?;
        self.enc_layers(&mut cmd, 0..self.cfg().n_trunk_layers, &segs, n, Mode::Seq)?;
        self.enc_head(&mut cmd, 0, n, SamplingMode::Greedy)?;
        let pending = cmd.commit_async()?;
        let t2 = std::time::Instant::now();
        let gpu_ms = self.finish(pending)?;
        if self.step_timing {
            let ms = |a: std::time::Instant, b: std::time::Instant| (b - a).as_secs_f64() * 1000.0;
            let t3 = std::time::Instant::now();
            eprintln!(
                "[loopy] step n={n}: prep {:.2} ms, encode {:.2} ms, wait {:.2} ms, gpu {gpu_ms:.2} ms, {} dispatches",
                ms(t0, t1),
                ms(t1, t2),
                ms(t2, t3),
                self.dispatches.get()
            );
        }
        for sg in &segs {
            if sg.seq == 0 {
                self.h_saved_valid = false;
                self.mtp_kv_len = self.mtp_kv_len.min(sg.pos);
            }
            let sq = &mut self.seqs[sg.seq];
            sq.parity ^= 1;
            sq.seq_len += 1;
        }
        Ok((self.read_out_tok(n)?, gpu_ms))
    }

    /// Greedy decode of up to `max_new` tokens after `first_tok`, pipelined across tokens (see
    /// the module docs). `on_token` returns false to stop.
    fn decode_greedy_pipelined<F>(&mut self, first_tok: u32, max_new: usize, mut on_token: F) -> Result<()>
    where
        F: FnMut(u32) -> bool,
    {
        if max_new == 0 {
            return Ok(());
        }
        let n_layers = self.cfg().n_trunk_layers;
        let split = self.ple_layer.min(n_layers);
        self.pre_mtp = None;
        // `out_tok[0]` carries the token to embed. Seed it with the first token.
        self.drain_inflight()?;
        Self::write_u32(&self.s.out_tok, 0, &[first_tok]);
        self.check_tokens(0, &[first_tok])?;
        self.push_tokens_and_gather(0, &[first_tok], 0)?;
        let out_tok = self.s.out_tok.slice(0, 4);
        let dev = self.device.clone();
        let wts = self.weights.clone();
        let rs = wts.residency_set();
        let prof = self.profiling;
        let kv_cap = self.seqs[0].kv_cap;
        let seg_at = |pos: usize| [Seg { seq: 0, r0: 0, len: 1, pos }];

        // Token 0: both parts, committed at once.
        self.dispatches.set(0);
        let mut a = begin_cb(&dev, rs, prof, "qwen4_decode_a")?;
        self.enc_pending(&mut a)?;
        self.enc_embed(&mut a, &out_tok, 1)?;
        self.enc_layers(&mut a, 0..split, &seg_at(self.seqs[0].seq_len), 1, Mode::Seq)?;
        let pa = a.commit_async()?;
        self.pending = PendingCommit::default();
        self.h_saved_valid = false;
        self.mtp_kv_len = self.mtp_kv_len.min(self.seqs[0].seq_len);
        let mut b = begin_cb(&dev, rs, prof, "qwen4_decode_b")?;
        self.enc_layers(&mut b, split..n_layers, &seg_at(self.seqs[0].seq_len), 1, Mode::Seq)?;
        self.enc_head(&mut b, 0, 1, SamplingMode::Greedy)?;
        self.last_token_dispatches = self.dispatches.get();
        let mut pending_b = b.commit_async()?;
        let mut pending_a = Some(pa);
        let mut produced = 0usize;
        loop {
            // State bookkeeping for the token in flight: it reads `parity`, writes `1 - parity`.
            let pos_next = self.seqs[0].seq_len + 1;
            let more = produced + 1 < max_new && pos_next < kv_cap;
            // Encode the next token while the GPU runs the current one.
            let mut next_a = None;
            let mut next_b = None;
            if more {
                self.seqs[0].parity ^= 1;
                let mut a = begin_cb(&dev, rs, prof, "qwen4_decode_a")?;
                self.enc_embed(&mut a, &out_tok, 1)?;
                self.enc_layers(&mut a, 0..split, &seg_at(pos_next), 1, Mode::Seq)?;
                next_a = Some(a.commit_async()?);
                let mut b = begin_cb(&dev, rs, prof, "qwen4_decode_b")?;
                self.enc_layers(&mut b, split..n_layers, &seg_at(pos_next), 1, Mode::Seq)?;
                self.enc_head(&mut b, 0, 1, SamplingMode::Greedy)?;
                next_b = Some(b);
                self.seqs[0].parity ^= 1;
            }
            if let Some(pa) = pending_a.take() {
                let (t, rep) = pa.wait()?;
                self.decode_gpu_ms += t.gpu_ms;
                self.add_profile(rep);
            }
            let (t, rep) = pending_b.wait()?;
            self.decode_gpu_ms += t.gpu_ms;
            self.add_profile(rep);
            self.seqs[0].parity ^= 1;
            self.seqs[0].seq_len += 1;
            produced += 1;
            let tok = self.read_out_tok(1)?[0];
            let keep = on_token(tok);
            let (Some(na), Some(nb)) = (next_a, next_b) else { break };
            if !keep {
                // Drop the uncommitted part B; part A only wrote arena `1 - parity` of the
                // layers before the PLE layer, which the next step overwrites anyway.
                drop(nb);
                let _ = na.wait();
                break;
            }
            self.check_tokens(0, &[tok])?;
            self.push_tokens_and_gather(0, &[tok], 0)?;
            pending_a = Some(na);
            pending_b = nb.commit_async()?;
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Speculative decoding (MTP, suffix)
    // -----------------------------------------------------------------------

    /// Drafts `draft_len` greedy tokens with the built-in MTP layer after `cur_tok` (the token
    /// at position `seq_len`). The chain runs in one command buffer.
    pub fn draft_mtp_greedy(&mut self, cur_tok: u32, draft_len: usize) -> Result<Vec<u32>> {
        self.pre_mtp = None;
        if !self.mtp_on || draft_len == 0 {
            return Ok(Vec::new());
        }
        let start = self.seqs[0].seq_len.saturating_sub(1);
        if !self.h_saved_valid || self.seqs[0].seq_len == 0 || self.mtp_kv_len < start {
            return Err(EngineError::InvalidConfig(
                "MTP hidden state is not populated (run prefill_with_mtp(..., true) or commit_verify_replay(..., true) on a contiguous MTP KV cache after reset/LoRA change)".into(),
            ));
        }
        let k = draft_len.min(QWEN4_METAL_MAX_WINDOW - 1);
        if start + k > self.seqs[0].kv_cap {
            return Ok(Vec::new());
        }
        let draft = {
            let ms = self.s.mtp.as_ref().unwrap();
            Self::write_u32(&ms.draft, 0, &[cur_tok]);
            ms.draft.clone()
        };
        let mut cmd = self.begin("qwen4_mtp_draft")?;
        self.enc_draft_chain(&mut cmd, &draft, start, k)?;
        self.spec_gpu_ms += self.finish(cmd.commit_async()?)?;
        self.pending = PendingCommit::default();
        self.mtp_kv_len = start + 1;
        Ok(Self::read_u32(&draft, 1, k))
    }

    /// One MTP step (draft of `k` tokens after `cur`, then the verify window) with the CPU work
    /// off the GPU's path: the draft chain and the window's layers before the PLE layer go into
    /// two command buffers committed back to back (the window embeds `[cur, drafts]` straight
    /// from the draft buffer), and the rest of the window is encoded while they run. Only the PLE
    /// gather of the drafted tokens waits for the draft. Emits the same tokens as `draft_mtp_greedy`
    /// followed by `spec_step`. Returns `None` when no draft fits the KV cache.
    fn mtp_step_pipelined(&mut self, cur: u32, k: usize, stats: &mut SpecStats) -> Result<Option<Vec<u32>>> {
        let k = k.min(QWEN4_METAL_MAX_WINDOW - 1);
        let n = k + 1;
        let pos = self.seqs[0].seq_len;
        let start = pos.saturating_sub(1);
        if k == 0 || start + k > self.seqs[0].kv_cap || pos + n > self.seqs[0].kv_cap {
            return Ok(None);
        }
        self.check_tokens(0, &[cur])?;
        let n_layers = self.cfg().n_trunk_layers;
        let split = self.ple_layer.min(n_layers);
        let (draft, h_saved) = {
            let ms = self.s.mtp.as_ref().unwrap();
            Self::write_u32(&ms.draft, 0, &[cur]);
            (ms.draft.clone(), ms.h_saved.clone())
        };
        let dev = self.device.clone();
        let wts = self.weights.clone();
        let rs = wts.residency_set();
        let prof = self.profiling;
        let mut pre = self.pre_mtp.take();
        let hit = pre.as_ref().is_some_and(|p| {
            self.pending.replay.is_none()
                && p.pos == pos
                && p.start == start
                && p.k == k
                && p.n == n
                && p.parity == self.seqs[0].parity
                && p.h_draft_row == self.h_draft_row
                && p.refresh == self.pending.refresh
        });
        let (pd, pa, t_start) = if hit {
            let p = pre.take().unwrap();
            if let Some(na) = p.merge_na {
                let ms = self.s.mtp.as_ref().unwrap();
                Self::write_u32(&ms.tok, na, &[cur]);
            }
            let pd = p.cd.commit_async()?;
            self.pending = PendingCommit::default();
            self.mtp_kv_len = start + 1;
            self.dispatches.set(p.ca_dispatches);
            let t_start = Instant::now();
            let pa = p.ca.commit_async()?;
            (pd, pa, t_start)
        } else {
            drop(pre);
            let mut cd = begin_cb(&dev, rs, prof, "qwen4_mtp_draft")?;
            self.enc_draft_chain(&mut cd, &draft, start, k)?;
            let pd = cd.commit_async()?;
            self.pending = PendingCommit::default();
            self.mtp_kv_len = start + 1;
            let segs = [Seg { seq: 0, r0: 0, len: n, pos }];
            self.dispatches.set(0);
            let t_start = Instant::now();
            let mut ca = begin_cb(&dev, rs, prof, "qwen4_verify_a")?;
            self.enc_embed(&mut ca, &draft.slice(0, n * 4), n)?;
            self.enc_layers(&mut ca, 0..split, &segs, n, Mode::Seq)?;
            let pa = ca.commit_async()?;
            (pd, pa, t_start)
        };
        let cb = self.enc_verify_tail(&dev, rs, pos, n, n, &h_saved)?;
        // With the gate on, the 1-row tail is encoded too while the draft runs, so a gated step
        // does not wait for the CPU (`LOOPY_QWEN4_SPEC_GATE_PRE`).
        let mut cb1 = if self.spec_gate.is_some() && self.spec_gate_pre { Some(self.enc_verify_tail(&dev, rs, pos, 1, n, &h_saved)?) } else { None };
        let t_enc = t_start.elapsed().as_secs_f64() * 1000.0;
        let (td, _) = pd.wait()?;
        let t_pd = t_start.elapsed().as_secs_f64() * 1000.0;
        let mut drafts = Self::read_u32(&draft, 1, k);
        // Confidence gate: verify only the leading drafts the draft head is sure enough of. The
        // layers before the PLE layer already ran on all `n` rows; row t of them has the bits of
        // an m-row window, and the recurrent states of those layers are replayed for m rows.
        let m = match &self.spec_gate {
            Some(g) => 1 + (0..k).take_while(|&j| g.pass(j, self.read_conf(j))).count(),
            None => n,
        };
        let pb = if m < n {
            drop(cb);
            drafts.truncate(m - 1);
            let cb = match cb1.take().filter(|_| m == 1) {
                Some(c) => c,
                None => self.enc_verify_tail(&dev, rs, pos, m, n, &h_saved)?,
            };
            let mut win = Vec::with_capacity(m);
            win.push(cur);
            win.extend_from_slice(&drafts);
            self.check_tokens(0, &win)?;
            self.push_tokens_and_gather(0, &win, 0)?;
            cb.commit_async()?
        } else {
            let mut win = Vec::with_capacity(n);
            win.push(cur);
            win.extend_from_slice(&drafts);
            self.check_tokens(0, &win)?;
            self.push_tokens_and_gather(0, &win, 0)?;
            cb.commit_async()?
        };
        let t_commit = t_start.elapsed().as_secs_f64() * 1000.0;
        let next_pos = pos + m;
        let next_start = next_pos.saturating_sub(1);
        let kv = m - 1;
        if self.mtp_preenc
            && !self.profiling
            && !self.kv_offload
            && !self.count_stages
            && self.spec_log == 0
            && self.spec_dbg_logits.is_none()
            && self.spec_dbg_topk.is_none()
            && next_start + k <= self.seqs[0].kv_cap
            && next_pos + n <= self.seqs[0].kv_cap
        {
            let next_refresh = if kv > 0 { Some((pos, kv)) } else { None };
            let next_h_row = kv;
            let saved_parity = self.seqs[0].parity;
            let saved_pending = std::mem::take(&mut self.pending);
            let saved_h_row = self.h_draft_row;
            let saved_h_valid = self.h_saved_valid;
            let saved_disp = self.dispatches.get();
            self.seqs[0].parity = saved_parity ^ 1;
            self.pending = PendingCommit { replay: None, refresh: next_refresh };
            self.h_draft_row = next_h_row;
            self.h_saved_valid = true;
            let merge_na = match next_refresh {
                Some((p, na)) if self.mtp_merge && p + na == next_start && na == next_h_row && na < QWEN4_METAL_MAX_WINDOW => Some(na),
                _ => None,
            };
            let mut next_cd = begin_cb(&dev, rs, prof, "qwen4_mtp_draft")?;
            self.enc_draft_chain(&mut next_cd, &draft, next_start, k)?;
            self.dispatches.set(0);
            let segs = [Seg { seq: 0, r0: 0, len: n, pos: next_pos }];
            let mut next_ca = begin_cb(&dev, rs, prof, "qwen4_verify_a")?;
            self.enc_embed(&mut next_ca, &draft.slice(0, n * 4), n)?;
            self.enc_layers(&mut next_ca, 0..split, &segs, n, Mode::Seq)?;
            let next_ca_disp = self.dispatches.get();
            self.pre_mtp = Some(PreEncodedMtp {
                pos: next_pos,
                start: next_start,
                k,
                n,
                parity: saved_parity ^ 1,
                h_draft_row: next_h_row,
                refresh: next_refresh,
                merge_na,
                ca_dispatches: next_ca_disp,
                cd: next_cd.finish_encoding(),
                ca: next_ca.finish_encoding(),
            });
            self.seqs[0].parity = saved_parity;
            self.pending = saved_pending;
            self.h_draft_row = saved_h_row;
            self.h_saved_valid = saved_h_valid;
            self.dispatches.set(saved_disp);
        }
        let (ta, _) = pa.wait()?;
        let (tb, _) = pb.wait()?;
        let t_end = t_start.elapsed().as_secs_f64() * 1000.0;
        self.spec_times = [t_enc, t_pd, t_commit, t_end, td.gpu_ms, ta.gpu_ms, tb.gpu_ms];
        self.spec_gpu_ms += td.gpu_ms + ta.gpu_ms + tb.gpu_ms;
        let sq = &mut self.seqs[0];
        sq.parity ^= 1;
        sq.seq_len += m;
        let out = self.read_out_tok(m)?;
        let kv = m - 1;
        let mut accepted = 0usize;
        while accepted < kv && drafts[accepted] == out[accepted] {
            accepted += 1;
        }
        if self.spec_log > 0 {
            let full = Self::read_u32(&draft, 1, k);
            self.log_spec_step(pos, &full, &out, accepted, m);
        }
        self.commit_verify_replay(pos, m, accepted + 1, &drafts[..accepted], true)?;
        if kv > 0 {
            stats.verify_steps += 1;
            stats.drafted += kv;
            stats.accepted += accepted;
        } else {
            self.gated_steps += 1;
        }
        Ok(Some(out[..=accepted].to_vec()))
    }

    /// Confidence of draft `j` as the draft head wrote it (`argmax_merge`).
    fn read_conf(&self, j: usize) -> [f32; 4] {
        let ms = self.s.mtp.as_ref().unwrap();
        let p = unsafe { ms.conf.buffer.contents_ptr().add(ms.conf.offset).cast::<f32>() };
        std::array::from_fn(|i| unsafe { p.add(j * 4 + i).read_volatile() })
    }

    /// Prints one `SPECLOG` line per MTP step: position, accepted count, and per draft its token,
    /// the verify token, the partial-based confidence (best logit, best other partial, sum of exp
    /// over partials) and, with the full logits, the top-1 probability, the top-1 to top-2 margin
    /// and the draft's rank over the whole vocabulary.
    fn log_spec_step(&self, pos: usize, drafts: &[u32], out: &[u32], accepted: usize, m: usize) {
        let t = self.spec_times;
        let mut line = format!(
            "SPECLOG pos={pos} k={} m={m} acc={accepted} ms enc={:.3} pd={:.3} commit={:.3} end={:.3} gpu d={:.3} a={:.3} b={:.3}",
            drafts.len(),
            t[0],
            t[1],
            t[2],
            t[3],
            t[4],
            t[5],
            t[6]
        );
        for (j, &dj) in drafts.iter().enumerate() {
            let c = self.read_conf(j);
            let v = out.get(j).map_or(-1, |&x| x as i64);
            line += &format!(" | d={dj} v={v} best={:.4} second={:.4} sumexp={:.5}", c[0], c[1], c[2]);
            if let Some(lg) = self.spec_dbg_logits.as_ref().filter(|_| j < 4) {
                let vocab = self.cfg().vocab_size;
                let p = unsafe { lg.buffer.contents_ptr().add(lg.offset).cast::<f32>().add(j * vocab) };
                let l: Vec<f32> = (0..vocab).map(|i| unsafe { p.add(i).read_volatile() }).collect();
                let (mut b1, mut b2) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
                let mut a1 = 0usize;
                for (i, &x) in l.iter().enumerate() {
                    if x > b1 {
                        b2 = b1;
                        b1 = x;
                        a1 = i;
                    } else if x > b2 {
                        b2 = x;
                    }
                }
                let z: f64 = l.iter().map(|&x| ((x - b1) as f64).exp()).sum();
                let ld = l[dj as usize];
                let rank = l.iter().filter(|&&x| x > ld).count();
                let pv = out.get(j).map_or(0.0, |&o| ((l[o as usize] - b1) as f64).exp() / z);
                line += &format!(" fp1={:.5} fmargin={:.4} frank={rank} fargmax={a1} fpv={pv:.5}", 1.0 / z, b1 - b2);
            }
        }
        if let (Some(dt), true) = (&self.spec_dbg_topk, m >= 2) {
            let top_k = self.cfg().n_experts_used;
            let mut ov = Vec::new();
            for il in 0..self.cfg().n_trunk_layers {
                let a = Self::read_u32(dt, il * 16 * top_k, top_k);
                let b = Self::read_u32(dt, il * 16 * top_k + top_k, top_k);
                ov.push(b.iter().filter(|x| a.contains(x)).count());
            }
            line += &format!(" | overlap {ov:?}");
        }
        eprintln!("{line}");
    }

    /// Part B of an MTP verify window of `m` rows at `pos` whose part A (layers before the PLE
    /// layer) ran on `n >= m` rows: replay of those layers' recurrent states for `m` rows when
    /// `m < n`, the remaining layers, the copy of the hidden states for the MTP refresh, the head.
    fn enc_verify_tail<'d>(&self, dev: &'d MetalDevice, rs: Option<&'d ResidencySet>, pos: usize, m: usize, n: usize, h_saved: &BufferView) -> Result<CommandBatch<'d>> {
        let hcd = self.cfg().hc_dim();
        let n_layers = self.cfg().n_trunk_layers;
        let split = self.ple_layer.min(n_layers);
        let segs = [Seg { seq: 0, r0: 0, len: m, pos }];
        let mut cb = begin_cb(dev, rs, self.profiling, "qwen4_verify_b")?;
        if m < n {
            let p = self.seqs[0].parity;
            self.enc_replay(&mut cb, 0..split, m, p, 1 - p)?;
        }
        self.enc_layers(&mut cb, split..n_layers, &segs, m, Mode::Seq)?;
        self.o.copy_f32(&cb, &rows(&self.s.res_hc, 0, m, hcd), &rows(h_saved, 0, m, hcd), (m * hcd) as u32)?;
        self.enc_head(&mut cb, 0, m, SamplingMode::Greedy)?;
        Ok(cb)
    }

    /// Verify window `[cur_tok, d_1..d_k]` at positions `seq_len..`: greedy next token for every
    /// row, trunk hidden states kept for the MTP refresh and the GDN inputs kept for replay.
    pub fn forward_verify_with_replay(&mut self, tokens: &[u32], sampling: SamplingMode) -> Result<ForwardWindowOutput> {
        self.pre_mtp = None;
        let n = tokens.len();
        let (gpu_ms, wall_ms) = self.run_window(tokens, sampling, n, true)?;
        self.window_output(n, sampling, gpu_ms, wall_ms)
    }

    /// Keeps the first `n_keep` rows of the verify window that started at `verify_start_pos`.
    /// `accepted_tokens` are the accepted drafts (`n_keep - 1` of them). The GDN/PLE replay and
    /// the MTP refresh are encoded at the start of the next submission.
    pub fn commit_verify_replay(&mut self, verify_start_pos: usize, n_verify: usize, n_keep: usize, accepted_tokens: &[u32], refresh_mtp: bool) -> Result<()> {
        if n_keep == 0 || n_keep > n_verify || verify_start_pos + n_verify != self.seqs[0].seq_len {
            return Err(EngineError::InvalidArgument(format!(
                "commit_verify_replay: n_keep={n_keep} n_verify={n_verify} start={verify_start_pos} seq_len={}",
                self.seqs[0].seq_len
            )));
        }
        let mut pend = PendingCommit::default();
        if n_keep < n_verify {
            pend.replay = Some(n_keep);
            let sq = &mut self.seqs[0];
            sq.seq_len = verify_start_pos + n_keep;
            sq.history.truncate(sq.seq_len);
        }
        let need_refresh = n_keep - 1;
        if refresh_mtp
            && self.mtp_on
            && self.mtp_kv_len >= verify_start_pos
            && accepted_tokens.len() >= need_refresh
        {
            if need_refresh > 0 {
                let ms = self.s.mtp.as_ref().unwrap();
                Self::write_u32(&ms.tok, 0, &accepted_tokens[..need_refresh]);
                pend.refresh = Some((verify_start_pos, need_refresh));
            }
            self.h_draft_row = need_refresh;
            self.mtp_kv_len = verify_start_pos + need_refresh;
            self.h_saved_valid = true;
        } else {
            self.h_saved_valid = false;
            self.mtp_kv_len = self.mtp_kv_len.min(verify_start_pos);
        }
        self.pending = pend;
        Ok(())
    }

    /// One speculative step: verify `[cur, drafts..]`, keep the matching prefix plus the
    /// correction. Returns the emitted tokens (1..=drafts+1).
    fn spec_step(&mut self, cur: u32, drafts: &[u32], refresh_mtp: bool, stats: &mut SpecStats) -> Result<Vec<u32>> {
        let mut win = Vec::with_capacity(drafts.len() + 1);
        win.push(cur);
        win.extend_from_slice(drafts);
        let start = self.seqs[0].seq_len;
        let out = self.forward_verify_with_replay(&win, SamplingMode::Greedy)?;
        self.spec_gpu_ms += out.gpu_ms;
        let mut accepted = 0usize;
        while accepted < drafts.len() && drafts[accepted] == out.token_ids[accepted] {
            accepted += 1;
        }
        self.commit_verify_replay(start, win.len(), accepted + 1, &drafts[..accepted], refresh_mtp)?;
        if !drafts.is_empty() {
            stats.verify_steps += 1;
            stats.drafted += drafts.len();
            stats.accepted += accepted;
        }
        Ok(out.token_ids[..=accepted].to_vec())
    }

    pub fn generate_with_callback<F>(&mut self, prompt_tokens: &[u32], cfg: &GenerateConfig, mut on_tokens: F) -> Result<GenerationOutput>
    where
        F: FnMut(&[u32]) -> bool,
    {
        if prompt_tokens.is_empty() {
            return Err(EngineError::InvalidArgument("prompt cannot be empty".into()));
        }
        let greedy = cfg.sampling.is_greedy();
        let mode = if greedy { SamplingMode::Greedy } else { SamplingMode::Logits };
        let use_mtp = greedy && self.mtp_on && matches!(cfg.spec_mode, SpecMode::Mtp { .. } | SpecMode::Auto);
        let use_suffix = greedy && matches!(cfg.spec_mode, SpecMode::Suffix);
        let t0 = Instant::now();
        let pf = self.prefill_with_mtp(prompt_tokens, mode, use_mtp)?;
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let prefill_gpu_ms = pf.gpu_ms;
        if self.profiling {
            eprintln!("[qwen4-profile] prefill\n{}", self.profile_table());
            self.reset_profile();
        }
        let mut sampler = Sampler::new(cfg.sampling);
        let mut generated: Vec<u32> = Vec::with_capacity(cfg.max_tokens);
        let mut stop_reason = StopReason::Length;
        let mut stats = SpecStats::default();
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
        self.spec_gpu_ms = 0.0;
        self.gated_steps = 0;
        let mut spec_wall_ms = 0.0f64;
        if cfg.max_tokens > 0 {
            let first = if greedy { pf.next_token_id } else { sampler.sample(pf.logits.as_deref().unwrap_or(&[])) };
            if let Some(r) = is_stop(first) {
                stop_reason = r;
            } else {
                generated.push(first);
                if !on_tokens(&[first]) {
                    stop_reason = StopReason::Stop;
                }
            }
        }
        // Speculative loop (MTP or suffix drafts). `auto` falls back to the pipelined loop when
        // MTP stops paying for itself.
        if (use_mtp || use_suffix) && stop_reason == StopReason::Length {
            let k_cfg = match cfg.spec_mode {
                SpecMode::Mtp { draft_len } => draft_len,
                SpecMode::Auto => cfg.auto_mtp_draft_len,
                _ => 4,
            }
            .clamp(1, QWEN4_METAL_MAX_WINDOW - 1);
            let auto = matches!(cfg.spec_mode, SpecMode::Auto);
            let mut suffix = if use_suffix {
                let mut sd = SuffixDrafter::new(SuffixDrafterConfig::default());
                sd.push_slice(prompt_tokens);
                sd.push_token(generated[0]);
                Some(sd)
            } else {
                None
            };
            let (mut auto_ms, mut auto_toks, mut auto_steps) = (0.0f64, 0usize, 0usize);
            if use_mtp {
                self.draft_ctx_add(prompt_tokens);
            }
            let mut ctx_seen = 0usize;
            while stop_reason == StopReason::Length && generated.len() < cfg.max_tokens {
                let remaining = cfg.max_tokens - generated.len();
                let cur = *generated.last().unwrap();
                let k = k_cfg.min(remaining - 1).min(self.seqs[0].kv_cap.saturating_sub(self.seqs[0].seq_len + 1));
                let step_t0 = Instant::now();
                if use_mtp {
                    let new_toks = generated[ctx_seen..].to_vec();
                    self.draft_ctx_add(&new_toks);
                    ctx_seen = generated.len();
                }
                if k > 0 && suffix.is_none() && self.spec_pipe && !self.profiling && !self.kv_offload {
                    if let Some(emitted) = self.mtp_step_pipelined(cur, k, &mut stats)? {
                        stats.mtp_steps += 1;
                        spec_wall_ms += step_t0.elapsed().as_secs_f64() * 1000.0;
                        let n_emit = emitted.len();
                        for &tok in &emitted {
                            if let Some(r) = is_stop(tok) {
                                stop_reason = r;
                                break;
                            }
                            generated.push(tok);
                            if !on_tokens(&[tok]) {
                                stop_reason = StopReason::Stop;
                                break;
                            }
                            if generated.len() >= cfg.max_tokens {
                                break;
                            }
                        }
                        if auto {
                            auto_ms += step_t0.elapsed().as_secs_f64() * 1000.0;
                            auto_toks += n_emit;
                            auto_steps += 1;
                            if auto_steps >= AUTO_MIN_MTP_STEPS && auto_ms / auto_toks as f64 > self.plain_ms_per_tok {
                                break;
                            }
                        }
                        continue;
                    }
                }
                let drafts = if k == 0 {
                    Vec::new()
                } else if let Some(sd) = suffix.as_mut() {
                    let mut buf = vec![0u32; k];
                    let m = sd.propose(&mut buf);
                    buf.truncate(m);
                    buf
                } else {
                    self.draft_mtp_greedy(cur, k)?
                };
                if !drafts.is_empty() && suffix.is_none() {
                    stats.mtp_steps += 1;
                } else if !drafts.is_empty() {
                    stats.suffix_steps += 1;
                }
                let emitted = self.spec_step(cur, &drafts, use_mtp, &mut stats)?;
                for &tok in &emitted {
                    if let Some(r) = is_stop(tok) {
                        stop_reason = r;
                        break;
                    }
                    generated.push(tok);
                    if let Some(sd) = suffix.as_mut() {
                        sd.push_token(tok);
                    }
                    if !on_tokens(&[tok]) {
                        stop_reason = StopReason::Stop;
                        break;
                    }
                    if generated.len() >= cfg.max_tokens {
                        break;
                    }
                }
                if !drafts.is_empty() {
                    spec_wall_ms += step_t0.elapsed().as_secs_f64() * 1000.0;
                }
                if auto && !drafts.is_empty() {
                    auto_ms += step_t0.elapsed().as_secs_f64() * 1000.0;
                    auto_toks += emitted.len();
                    auto_steps += 1;
                    // MTP loses once its measured ms per token exceeds plain decode's.
                    if auto_steps >= AUTO_MIN_MTP_STEPS && auto_ms / auto_toks as f64 > self.plain_ms_per_tok {
                        break;
                    }
                }
            }
        }
        let pipelined = !self.kv_offload && std::env::var("LOOPY_QWEN4_PIPE").map_or(true, |v| v != "0");
        if greedy && pipelined && stop_reason == StopReason::Length && generated.len() < cfg.max_tokens {
            let max_new = cfg.max_tokens - generated.len();
            let first = *generated.last().unwrap();
            let t_plain = Instant::now();
            let n_before = generated.len();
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
            let n_plain = generated.len() - n_before;
            if n_plain >= 16 {
                self.plain_ms_per_tok = t_plain.elapsed().as_secs_f64() * 1000.0 / n_plain as f64;
            }
        }
        while stop_reason == StopReason::Length && generated.len() < cfg.max_tokens {
            let cur = *generated.last().unwrap();
            let out = self.forward_window(&[cur], mode)?;
            let tok = if greedy { out.token_ids[0] } else { sampler.sample(out.logits.as_deref().unwrap_or(&[])) };
            if let Some(r) = is_stop(tok) {
                stop_reason = r;
                break;
            }
            generated.push(tok);
            if !on_tokens(&[tok]) {
                stop_reason = StopReason::Stop;
            }
        }
        self.drain_inflight()?;
        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
        let decode_toks = generated.len().saturating_sub(1);
        let decode_tok_s = if decode_ms > 0.0 && decode_toks > 0 { decode_toks as f64 / (decode_ms / 1000.0) } else { 0.0 };
        let prefill_tok_s = if prefill_ms > 0.0 { prompt_tokens.len() as f64 / (prefill_ms / 1000.0) } else { 0.0 };
        let active = self.weights.active_bytes_per_token() as f64;
        if self.profiling {
            eprintln!("[qwen4-profile] decode ({} tokens)\n{}", generated.len().saturating_sub(1), self.profile_table());
        }
        if std::env::var_os("LOOPY_VERBOSE").is_some() {
            eprintln!(
                "[loopy] qwen4 metal: {} dispatches per decode token at seq_len {}; decode GPU {:.3} ms/token, wall {:.3} ms/token; spec {} steps, {} drafted, {} accepted",
                self.last_token_dispatches,
                self.seqs[0].seq_len,
                self.decode_gpu_ms / decode_toks.max(1) as f64,
                decode_ms / decode_toks.max(1) as f64,
                stats.verify_steps,
                stats.drafted,
                stats.accepted
            );
            if stats.verify_steps > 0 {
                let st = stats.verify_steps as f64;
                eprintln!(
                    "[loopy] qwen4 metal spec: {:.3} ms wall, {:.3} ms GPU per MTP step ({} verify steps, {} gated steps)",
                    spec_wall_ms / st,
                    self.spec_gpu_ms / st,
                    stats.verify_steps,
                    self.gated_steps
                );
            }
        }
        Ok(GenerationOutput {
            token_ids: generated,
            prompt_tokens: prompt_tokens.len(),
            reused_prefix_tokens: 0,
            ttft_ms: prefill_ms,
            prefill_ms,
            prefill_gpu_ms,
            prefill_eff_gb_s: 0.0,
            decode_ms,
            decode_tok_s,
            prefill_tok_s,
            decode_eff_gb_s: decode_tok_s * active / 1e9,
            spec_stats: stats,
            stop_reason,
        })
    }
}

fn begin_cb<'a>(dev: &'a MetalDevice, rs: Option<&'a ResidencySet>, profiling: bool, label: &str) -> Result<CommandBatch<'a>> {
    Ok(if profiling {
        CommandBatch::begin_profiled(dev, rs, Some(label))?
    } else {
        CommandBatch::begin_concurrent(dev, rs, Some(label))?
    })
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

#[cfg(test)]
mod tests {
    use super::*;
    use loopy_gguf::{build_mini_qwen4_gguf, GgmlType, GgufBuilder, GgufFile, GgufValue, MiniQwen4Spec};

    fn mini_qwen4_for_metal() -> Vec<u8> {
        let spec = MiniQwen4Spec {
            n_heads: 8,
            n_kv_heads: 1,
            head_dim: 256,
            rope_dim: 64,
            ssm_state_size: 128,
            indexer_head_dim: 128,
            n_experts: 256,
            n_experts_used: 8,
            expert_ff: 256,
            shared_expert_ff: 256,
            hc_low_rank: 256,
            ple_layers: vec![],
            ..MiniQwen4Spec::default()
        };
        let src = GgufFile::from_bytes(build_mini_qwen4_gguf(&spec)).unwrap();
        let mut b = GgufBuilder::new();
        let mut meta: Vec<_> = src.metadata().iter().collect();
        meta.sort_by_key(|(k, _)| k.as_str());
        for (k, v) in meta {
            b = match v {
                GgufValue::String(s) => b.kv_str(k.clone(), s.clone()),
                GgufValue::U32(x) => b.kv_u32(k.clone(), *x),
                GgufValue::I32(x) => b.kv_i32(k.clone(), *x),
                GgufValue::F32(x) => b.kv_f32(k.clone(), *x),
                GgufValue::Bool(x) => b.kv_bool(k.clone(), *x),
                GgufValue::Array(a) => b.kv_array(k.clone(), a.clone()),
                other => panic!("unexpected metadata value for {k}: {other:?}"),
            };
        }
        for t in src.tensors() {
            let name = &t.name;
            let req = if name.ends_with("ffn_gate_exps.weight")
                || name.ends_with("ffn_up_exps.weight")
                || name.ends_with("ffn_down_exps.weight")
                || name.ends_with("ffn_gate_shexp.weight")
                || name.ends_with("ffn_up_shexp.weight")
                || name.ends_with("ffn_down_shexp.weight")
                || name == "token_embd.weight"
                || t.ggml_type == GgmlType::Q8_0
            {
                Some(if (t.dims[0] as usize).is_multiple_of(32) {
                    GgmlType::Q4_0
                } else {
                    GgmlType::F32
                })
            } else if name.ends_with("ple_conv1d.weight") {
                Some(GgmlType::BF16)
            } else {
                None
            };
            if let Some(ty) = req {
                let vals = src.dequantize_tensor(name).unwrap();
                b.add_quantized_tensor(name.clone(), &t.dims, ty, &vals);
            } else {
                b.add_raw_tensor(name.clone(), &t.dims, t.ggml_type, src.tensor_data(t).to_vec());
            }
        }
        b.build()
    }

    #[test]
    fn mtp_h_saved_valid_tracks_commit_and_auto_fallback() {
        let dev = MetalDevice::system_default().expect("Metal device required");
        let gguf = Arc::new(GgufFile::from_bytes(mini_qwen4_for_metal()).unwrap());
        let weights = Arc::new(Qwen4Weights::load_from_gguf_file(dev, gguf).unwrap());
        let mut engine = MetalQwen4Engine::new(
            weights,
            EngineConfig {
                precompile_shaders: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(engine.mtp_on);

        let prompt = [1u32, 2, 3, 4];
        assert!(engine.draft_mtp_greedy(1, 1).is_err());

        // reset() after a populated MTP prefill must invalidate both hidden state and MTP KV prefix.
        let pf0 = engine.prefill_with_mtp(&prompt, SamplingMode::Greedy, true).unwrap();
        assert!(engine.h_saved_valid);
        assert_eq!(engine.mtp_kv_len, prompt.len() - 1);
        assert_eq!(engine.draft_mtp_greedy(pf0.next_token_id, 1).unwrap().len(), 1);
        engine.reset().unwrap();
        assert!(!engine.h_saved_valid);
        assert_eq!(engine.mtp_kv_len, 0);
        assert!(engine.draft_mtp_greedy(pf0.next_token_id, 1).is_err());

        // Continuously refreshed reference drafts across two n_keep=2 verify steps.
        let pf_ref = engine.prefill_with_mtp(&prompt, SamplingMode::Greedy, true).unwrap();
        let d_ref0 = engine.draft_mtp_greedy(pf_ref.next_token_id, 1).unwrap();
        assert_eq!(engine.mtp_kv_len, prompt.len());
        let start = engine.seqs[0].seq_len;
        let win = [pf_ref.next_token_id, d_ref0[0], 2];
        let v = engine.forward_verify_with_replay(&win, SamplingMode::Greedy).unwrap();
        // Pre-commit must leave h_saved_valid false until commit_verify_replay chooses a row.
        assert!(!engine.h_saved_valid);
        assert!(engine.draft_mtp_greedy(v.token_ids[0], 1).is_err());
        engine.commit_verify_replay(start, win.len(), 2, &[win[1]], true).unwrap();
        assert!(engine.h_saved_valid);
        assert_eq!(engine.h_draft_row, 1);
        assert_eq!(engine.mtp_kv_len, start + 1);
        let d_ref1 = engine.draft_mtp_greedy(v.token_ids[1], 1).unwrap();
        let start2 = engine.seqs[0].seq_len;
        let win2 = [v.token_ids[1], d_ref1[0], 3];
        let v2 = engine.forward_verify_with_replay(&win2, SamplingMode::Greedy).unwrap();
        engine.commit_verify_replay(start2, win2.len(), 2, &[win2[1]], true).unwrap();
        assert!(engine.h_saved_valid);
        assert_eq!(engine.h_draft_row, 1);
        assert_eq!(engine.mtp_kv_len, start2 + 1);
        let ref_drafts = engine.draft_mtp_greedy(v2.token_ids[1], 4).unwrap();
        assert_eq!(ref_drafts.len(), 4);

        // Repeat with a non-refresh commit on step 1: step 2's refresh commit must NOT mark the
        // gapped MTP KV cache valid (reproduces the stale-prefix draft bug from Round 4).
        let _ = engine.prefill_with_mtp(&prompt, SamplingMode::Greedy, true).unwrap();
        let _ = engine.draft_mtp_greedy(pf_ref.next_token_id, 1).unwrap();
        let _ = engine.forward_verify_with_replay(&win, SamplingMode::Greedy).unwrap();
        engine.commit_verify_replay(start, win.len(), 2, &[win[1]], false).unwrap();
        assert!(!engine.h_saved_valid);
        assert_eq!(engine.mtp_kv_len, start);
        assert!(engine.draft_mtp_greedy(v.token_ids[1], 1).is_err());
        let _ = engine.forward_verify_with_replay(&win2, SamplingMode::Greedy).unwrap();
        engine.commit_verify_replay(start2, win2.len(), 2, &[win2[1]], true).unwrap();
        assert!(!engine.h_saved_valid);
        assert_eq!(engine.mtp_kv_len, start);
        assert!(engine.draft_mtp_greedy(v2.token_ids[1], 4).is_err());

        // Short accepted_tokens slice for n_keep=2 must also leave h_saved_valid false.
        let _ = engine.prefill_with_mtp(&prompt, SamplingMode::Greedy, true).unwrap();
        let _ = engine.draft_mtp_greedy(pf_ref.next_token_id, 1).unwrap();
        let _ = engine.forward_verify_with_replay(&win, SamplingMode::Greedy).unwrap();
        engine.commit_verify_replay(start, win.len(), 2, &[], true).unwrap();
        assert!(!engine.h_saved_valid);
        assert_eq!(engine.mtp_kv_len, start);
        assert!(engine.draft_mtp_greedy(v.token_ids[1], 1).is_err());

        // Identical second continuously refreshed run matches ref_drafts exactly.
        let _ = engine.prefill_with_mtp(&prompt, SamplingMode::Greedy, true).unwrap();
        let _ = engine.draft_mtp_greedy(pf_ref.next_token_id, 1).unwrap();
        let _ = engine.forward_verify_with_replay(&win, SamplingMode::Greedy).unwrap();
        engine.commit_verify_replay(start, win.len(), 2, &[win[1]], true).unwrap();
        let _ = engine.draft_mtp_greedy(v.token_ids[1], 1).unwrap();
        let _ = engine.forward_verify_with_replay(&win2, SamplingMode::Greedy).unwrap();
        engine.commit_verify_replay(start2, win2.len(), 2, &[win2[1]], true).unwrap();
        assert_eq!(engine.draft_mtp_greedy(v2.token_ids[1], 4).unwrap(), ref_drafts);

        // forward_window explicitly invalidates MTP hidden state.
        engine.forward_window(&[v2.token_ids[1]], SamplingMode::Greedy).unwrap();
        assert!(!engine.h_saved_valid);
        assert!(engine.draft_mtp_greedy(1, 1).is_err());

        // Auto fallback into decode_greedy_pipelined advances seq_len and must invalidate h_saved_valid.
        engine.plain_ms_per_tok = 0.0;
        let gen = engine
            .generate_with_callback(
                &prompt,
                &GenerateConfig {
                    max_tokens: 32,
                    spec_mode: SpecMode::Auto,
                    ..Default::default()
                },
                |_| true,
            )
            .unwrap();
        assert_eq!(gen.token_ids.len(), 32);
        assert!(gen.spec_stats.mtp_steps >= AUTO_MIN_MTP_STEPS);
        let mtp_emitted = 1 + gen.spec_stats.verify_steps + gen.spec_stats.accepted + engine.gated_steps;
        assert!(
            gen.token_ids.len() > mtp_emitted,
            "expected Auto fallback to run plain decode: len={} mtp_emitted={} stats={:?}",
            gen.token_ids.len(),
            mtp_emitted,
            gen.spec_stats
        );
        assert!(!engine.h_saved_valid);
        assert!(engine.draft_mtp_greedy(*gen.token_ids.last().unwrap(), 1).is_err());

        // Ordinary prefill_seq(..., false) clears h_saved_valid even without reset().
        let _ = engine.prefill_with_mtp(&prompt, SamplingMode::Greedy, true).unwrap();
        assert!(engine.h_saved_valid);
        let _ = engine.prefill_seq(0, &[1u32, 2], SamplingMode::Greedy, false).unwrap();
        assert!(!engine.h_saved_valid);
        assert!(engine.draft_mtp_greedy(1, 1).is_err());
    }
}
