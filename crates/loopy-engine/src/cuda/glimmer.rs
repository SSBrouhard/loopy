//! Muse Glimmer on CUDA: greedy decode, prefill in passes of up to 2048 tokens, and DFlash-2
//! speculative decoding.
//!
//! The device side (`loopy_cuda::glimmer`) owns the weights, KV caches and launch graphs. This
//! module repacks the GGUF tensors into the device layouts, uploads them and drives passes.
//! A pass gives every token the same bits whether it runs alone, inside a draft check or in a
//! prefill pass, so speculative output is the plain greedy output.

use std::time::Instant;

use loopy_core::{DFlash2Config, DSparkSpecStats, GlimmerActQuant, GlimmerConfig};
use loopy_cuda::glimmer::{
    GlmContext, GlmDesc, GlmDflDesc, GlmDrafter, GlmHead, GLM_DFL_BF16_ATTN_CONV_PROJ, GLM_DFL_BF16_FFN_CONV_PROJ,
    GLM_DFL_BF16_SEL_HIDDEN, GLM_DFL_BF16_SEL_NEXT, GLM_DFL_BF16_SEL_PREV, GLM_DFL_F32_ATTN_CONV_BASE,
    GLM_DFL_F32_ATTN_NORM, GLM_DFL_F32_ENC_NORM, GLM_DFL_F32_FFN_CONV_BASE, GLM_DFL_F32_FFN_NORM, GLM_DFL_F32_K_NORM,
    GLM_DFL_F32_OUT_NORM, GLM_DFL_F32_Q_NORM, GLM_DFL_MAT_DOWN, GLM_DFL_MAT_FC, GLM_DFL_MAT_GU, GLM_DFL_MAT_KV_ALL,
    GLM_DFL_MAT_O, GLM_DFL_MAT_QKV, GLM_FLAG_GRAPH, GLM_FLAG_PDL, GLM_MAT_DOWN, GLM_MAT_GU, GLM_MAT_HEAD, GLM_MAT_O,
    GLM_MAT_QKVG, GLM_MAX_BLOCK, GLM_MAX_TAPS, GLM_MAX_TOK, GLM_MAX_TOPK, GLM_MAX_TREE, GLM_VEC_ATTN_NORM,
    GLM_VEC_FFN_NORM, GLM_VEC_K_NORM, GLM_VEC_OUT_NORM, GLM_VEC_POST_ATTN, GLM_VEC_POST_FFN, GLM_VEC_Q_NORM,
};
use loopy_cuda::glimmer_layout::{pack_g256_embedding, pack_g256_tiles, G256Part};
use loopy_gguf::{dequantize_tensor_to_f32, GgmlType, GgufFile};

use crate::error::{EngineError, Result};

/// Load and run options of [`CudaGlimmerEngine`].
#[derive(Clone, Debug)]
pub struct GlimmerCudaOptions {
    /// Positions the KV caches hold.
    pub ctx_len: usize,
    /// Largest pass, 1..=`GLM_MAX_TOK` (2048). Default is 512.
    pub max_tok: usize,
    /// Activation codes of the target. `Int8` is the scheme the INT4 checkpoint was trained
    /// with. `None` is not available on the GPU.
    pub act: GlimmerActQuant,
    /// Activation codes of the drafter, whose checkpoint keeps activations in 16-bit floats.
    pub drafter_act: GlimmerActQuant,
    /// Replay passes from captured CUDA graphs.
    pub graphs: bool,
    /// Programmatic dependent launch between the kernels of a pass. Off by default: on an
    /// RTX 5090 it left plain decode unchanged and slowed speculative decode by about 17%.
    pub pdl: bool,
    /// Most tokens a speculative step may append after the drafter's block by copying what
    /// followed the last earlier occurrence of the text's current ending (see
    /// [`lookup_continuation`]). The target checks them like drafts, so the output does not
    /// change. 0 turns the extension off.
    pub lookup: usize,
    /// Shortest repeated ending that starts an extension.
    pub lookup_min_match: usize,
    /// A repeated ending at least this long starts an extension of `LOOKUP_STEPS[lookup_strong_level]`
    /// tokens even when the last block was not accepted whole. 0: never.
    pub lookup_strong_match: usize,
    pub lookup_strong_level: usize,
    /// Levels an extension grows by when it is accepted whole.
    pub lookup_ramp: usize,
    /// Draft tokens of a speculative step that has no lookup extension, checked as a tree
    /// built from the drafter's candidate lattice ([`draft_tree`]) instead of its single
    /// greedy chain. 15 fills the 16-token pass a chain would use; on an RTX 5090 trees of 31
    /// and 63 nodes accepted more tokens per pass but lost more to the longer pass. 0: always
    /// the chain.
    pub tree_nodes: usize,
}

fn env_flag(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) => !matches!(v.trim(), "0" | "false" | "off"),
        Err(_) => default,
    }
}

impl Default for GlimmerCudaOptions {
    fn default() -> Self {
        Self {
            ctx_len: 8192,
            max_tok: 512,
            act: GlimmerActQuant::Int8,
            drafter_act: GlimmerActQuant::Int16,
            graphs: true,
            pdl: false,
            lookup: 112,
            lookup_min_match: 3,
            // Measured on the four-prompt suite on an RTX 5090: 12 / 3 / 2 gave the best mean
            // decode rate, and prompts without copied text lost nothing.
            lookup_strong_match: 12,
            lookup_strong_level: 3,
            lookup_ramp: 2,
            tree_nodes: 15,
        }
    }
}

impl GlimmerCudaOptions {
    /// Defaults with the environment overrides `LOOPY_GLIMMER_ACT`, `LOOPY_GLIMMER_DRAFT_ACT`
    /// (`int8` / `int16`), `LOOPY_GLIMMER_MAX_TOK`, `LOOPY_GLIMMER_GRAPH` and
    /// `LOOPY_GLIMMER_PDL` (`0` turns the feature off), `LOOPY_GLIMMER_LOOKUP`,
    /// `LOOPY_GLIMMER_LOOKUP_MIN`, `LOOPY_GLIMMER_LOOKUP_STRONG`, `LOOPY_GLIMMER_LOOKUP_STRONG_LEVEL`,
    /// `LOOPY_GLIMMER_LOOKUP_RAMP` and `LOOPY_GLIMMER_TREE`.
    pub fn from_env(ctx_len: usize) -> Self {
        let d = Self::default();
        let act = |name: &str, default| {
            std::env::var(name).ok().and_then(|v| GlimmerActQuant::from_name(&v)).unwrap_or(default)
        };
        let num = |name: &str, default: usize| {
            std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
        };
        Self {
            ctx_len,
            max_tok: num("LOOPY_GLIMMER_MAX_TOK", d.max_tok),
            act: act("LOOPY_GLIMMER_ACT", d.act),
            drafter_act: act("LOOPY_GLIMMER_DRAFT_ACT", d.drafter_act),
            graphs: env_flag("LOOPY_GLIMMER_GRAPH", d.graphs),
            pdl: env_flag("LOOPY_GLIMMER_PDL", d.pdl),
            lookup: num("LOOPY_GLIMMER_LOOKUP", d.lookup),
            lookup_min_match: num("LOOPY_GLIMMER_LOOKUP_MIN", d.lookup_min_match).max(1),
            lookup_strong_match: num("LOOPY_GLIMMER_LOOKUP_STRONG", d.lookup_strong_match),
            lookup_strong_level: num("LOOPY_GLIMMER_LOOKUP_STRONG_LEVEL", d.lookup_strong_level).min(LOOKUP_STEPS.len() - 1),
            lookup_ramp: num("LOOPY_GLIMMER_LOOKUP_RAMP", d.lookup_ramp).max(1),
            tree_nodes: num("LOOPY_GLIMMER_TREE", d.tree_nodes).min(GLM_MAX_TREE - 1),
        }
    }
}

/// Timing and speculation counters of one generation.
#[derive(Clone, Debug, Default)]
pub struct GlimmerRunStats {
    pub prompt_tokens: usize,
    pub generated: usize,
    pub prefill_secs: f64,
    /// Wall time from the end of prefill to the last token.
    pub decode_secs: f64,
    /// Time inside drafter passes (part of `decode_secs`).
    pub draft_secs: f64,
    /// Time inside target passes (part of `decode_secs`).
    pub target_secs: f64,
    /// Drafts and lookup tokens together; `spec.hist` counts steps by accepted tokens, with
    /// every step that accepted more than the drafter's block in the last bucket.
    pub spec: DSparkSpecStats,
    /// Steps using a verified copy without invoking the drafter.
    pub draft_skipped_steps: usize,
    /// Steps with a second speculative block.
    pub chained_steps: usize,
    /// Lookup tokens checked and accepted (included in `spec.drafted` and `spec.accepted`).
    pub lookup_drafted: usize,
    pub lookup_accepted: usize,
    /// Tokens in target passes of speculative steps, the anchors included.
    pub pass_tokens: usize,
}

impl GlimmerRunStats {
    pub fn prefill_tok_per_sec(&self) -> f64 {
        if self.prefill_secs > 0.0 {
            self.prompt_tokens as f64 / self.prefill_secs
        } else {
            0.0
        }
    }

    /// Tokens after the first one per second of decode time. The first generated token comes
    /// out of prefill.
    pub fn decode_tok_per_sec(&self) -> f64 {
        if self.decode_secs > 0.0 && self.generated > 1 {
            (self.generated - 1) as f64 / self.decode_secs
        } else {
            0.0
        }
    }
}

/// Lookup extension sizes by level. With the anchor and a 15-token block they give passes of
/// 16, 32, 64, 128 and 256 tokens, the sizes at which a pass gets more expensive.
const LOOKUP_STEPS: [usize; 5] = [0, 16, 48, 112, 240];
/// Longest ending compared when looking for a repeat.
const LOOKUP_MAX_MATCH: usize = 32;

/// Up to `n` tokens that followed the most recent earlier occurrence of the longest ending of
/// `text` (at most [`LOOKUP_MAX_MATCH`] tokens, at least `min_match`), and that ending's length.
/// Text that repeats earlier text, such as code being edited or a quoted passage, tends to go
/// on repeating it.
pub fn lookup_continuation(text: &[u32], min_match: usize, n: usize) -> (Vec<u32>, usize) {
    let len = text.len();
    let (mut best_len, mut best_end) = (0usize, 0usize);
    for end in (1..len).rev() {
        if text[end - 1] != text[len - 1] {
            continue;
        }
        let mut l = 1usize;
        while l < LOOKUP_MAX_MATCH && l < end && text[end - 1 - l] == text[len - 1 - l] {
            l += 1;
        }
        if l > best_len {
            (best_len, best_end) = (l, end);
            if l == LOOKUP_MAX_MATCH {
                break;
            }
        }
    }
    if best_len < min_match.max(1) || n == 0 {
        return (Vec::new(), best_len);
    }
    (text[best_end..len.min(best_end + n)].to_vec(), best_len)
}

/// Index only committed tokens. A query also searches the small speculative tail.
/// At most sixteen recent occurrences of each trigram are retained.
#[derive(Default)]
struct SuffixLookup {
    ends: std::collections::HashMap<[u32; 3], [usize; 16]>,
    indexed: usize,
}

impl SuffixLookup {
    fn update(&mut self, history: &[u32]) {
        for end in (self.indexed + 1).max(3)..=history.len() {
            let key = [history[end - 3], history[end - 2], history[end - 1]];
            let bucket = self.ends.entry(key).or_default();
            bucket.rotate_right(1);
            bucket[0] = end;
        }
        self.indexed = history.len();
    }

    fn query(&self, history: &[u32], tail: &[u32], min_match: usize, cap: usize) -> (Vec<u32>, usize) {
        if min_match < 3 {
            return lookup_continuation(&[history, tail].concat(), min_match, cap);
        }
        let len = history.len() + tail.len();
        if len <= min_match || cap == 0 {
            return (vec![], 0);
        }
        let at = |i: usize| {
            if i < history.len() {
                history[i]
            } else {
                tail[i - history.len()]
            }
        };
        let key = [at(len - 3), at(len - 2), at(len - 1)];
        let mut best = (0, 0);
        let bucket = self.ends.get(&key).into_iter().flatten().copied();
        for end in ((history.len() + 1)..len).rev().chain(bucket) {
            if end == 0 || end >= len {
                continue;
            }
            let mut n = 0;
            while n < end.min(LOOKUP_MAX_MATCH) && at(end - 1 - n) == at(len - 1 - n) {
                n += 1;
            }
            if n > best.0 {
                best = (n, end);
            }
            if n == LOOKUP_MAX_MATCH {
                break;
            }
        }
        if best.0 < min_match {
            return (vec![], best.0);
        }
        ((best.1..len.min(best.1 + cap)).map(at).collect(), best.0)
    }

    fn query_multi(
        &self,
        history: &[u32],
        tail: &[u32],
        min_match: usize,
        cap: usize,
        max_cands: usize,
    ) -> Vec<(Vec<u32>, usize)> {
        if max_cands <= 1 || min_match < 3 {
            let r = self.query(history, tail, min_match, cap);
            return if r.0.is_empty() { vec![] } else { vec![r] };
        }
        let len = history.len() + tail.len();
        if len <= min_match || cap == 0 {
            return vec![];
        }
        let at = |i: usize| {
            if i < history.len() {
                history[i]
            } else {
                tail[i - history.len()]
            }
        };
        let key = [at(len - 3), at(len - 2), at(len - 1)];
        let mut hits: Vec<(usize, usize)> = Vec::new();
        let bucket = self.ends.get(&key).into_iter().flatten().copied();
        for end in ((history.len() + 1)..len).rev().chain(bucket) {
            if end == 0 || end >= len {
                continue;
            }
            let mut n = 0;
            while n < end.min(LOOKUP_MAX_MATCH) && at(end - 1 - n) == at(len - 1 - n) {
                n += 1;
            }
            if n >= min_match {
                hits.push((n, end));
            }
        }
        hits.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        let mut out: Vec<(Vec<u32>, usize)> = Vec::with_capacity(max_cands);
        for (n, end) in hits {
            let cont: Vec<u32> = (end..len.min(end + cap)).map(at).collect();
            if cont.is_empty() || out.iter().any(|(prev, _)| prev.iter().take(4).eq(cont.iter().take(4))) {
                continue;
            }
            out.push((cont, n));
            if out.len() >= max_cands {
                break;
            }
        }
        out
    }
}

// Retain a prefix of the best-first lattice (always ancestor closed), then
// spend only missing edges on the copy branch. If `max_budget > nodes.len()`,
// append missing edges into the extra budget before evicting lattice leaves.
// Return the first new node ID.
fn graft_with_budget(nodes: &mut Vec<u32>, parents: &mut Vec<u8>, copy: &[u32], max_budget: usize) -> usize {
    let orig = nodes.len();
    let budget = max_budget.max(orig);
    let mut parent = 0u8;
    for (depth, &tok) in copy.iter().take(budget).enumerate() {
        if let Some(i) = (0..nodes.len()).find(|&i| parents[i] == parent && nodes[i] == tok) {
            parent = (i + 1) as u8;
            continue;
        }
        let rem = copy.len() - depth;
        let room_extra = budget.saturating_sub(nodes.len());
        let first_new = if room_extra >= rem {
            nodes.len() + 1
        } else {
            let keep = budget.saturating_sub(rem).max(parent as usize).min(nodes.len());
            nodes.truncate(keep);
            parents.truncate(keep);
            keep + 1
        };
        for &id in copy[depth..].iter().take(budget.saturating_sub(nodes.len())) {
            parents.push(parent);
            nodes.push(id);
            parent = nodes.len() as u8;
        }
        return first_new;
    }
    nodes.len() + 1
}

#[cfg(test)]
fn graft(nodes: &mut Vec<u32>, parents: &mut Vec<u8>, copy: &[u32]) -> usize {
    graft_with_budget(nodes, parents, copy, nodes.len())
}

fn score_copy_on_lattice(copy: &[u32], cand: &[u32], scores: &[f32], top_k: usize, n_slots: usize) -> (bool, f32) {
    if copy.is_empty() || n_slots == 0 || top_k == 0 {
        return (false, f32::NEG_INFINITY);
    }
    let mut pred = 0usize;
    let mut sum_lp = 0.0f32;
    let mut first_hit = false;
    for slot in 0..copy.len().min(3).min(n_slots) {
        let cs = &cand[slot * top_k..(slot + 1) * top_k];
        let Some(pos) = cs.iter().position(|&t| t == copy[slot]) else {
            break;
        };
        if slot == 0 {
            first_hit = true;
        }
        let at = slot * top_k * top_k + top_k * pred;
        let col = &scores[at..at + top_k];
        let max = col.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = max + col.iter().map(|v| (v - max).exp()).sum::<f32>().ln();
        sum_lp += col[pos] - lse;
        pred = pos;
    }
    (first_hit, sum_lp)
}

fn adaptive_tree_cut(logps: &[f32], room: usize, draft_ms: f32) -> usize {
    let limit = logps.len().min(room);
    if limit <= 15 {
        return limit;
    }
    let target_ms = |pass_tok: usize| -> f32 {
        if pass_tok <= 16 {
            10.89
        } else if pass_tok <= 24 {
            11.76
        } else if pass_tok <= 32 {
            12.11
        } else if pass_tok <= 48 {
            15.34
        } else {
            17.34
        }
    };
    let cands = [15usize, 23, 31, 47, 63];
    let mut best_k = 15usize;
    let mut best_rate = 0.0f32;
    for &raw_k in &cands {
        let k = raw_k.min(limit);
        let expected: f32 = 1.0 + logps[..k].iter().map(|&lp| lp.exp()).sum::<f32>();
        let rate = expected / (draft_ms + target_ms(k + 1));
        if rate > best_rate {
            best_rate = rate;
            best_k = k;
        }
        if k == limit {
            break;
        }
    }
    best_k
}

#[derive(Clone, Copy)]
struct HeapEntry {
    logp: f32,
    seq: u32,
    par: u8,
    slot: usize,
    cand_idx: usize,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.logp.to_bits() == other.logp.to_bits() && self.seq == other.seq
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.logp.total_cmp(&other.logp).then_with(|| other.seq.cmp(&self.seq))
    }
}

fn tuning(name: &str, fallback: f32) -> f32 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(fallback)
}

/// The `budget` most probable nodes of a draft lattice as a tree: `(token, parent)` per node in
/// pass order, where parent 0 is the anchor and parent `i` is node `i - 1`. `cand` and `scores`
/// are the layouts of `GlmDrafter::lattice`. A node's probability is the product of the selector
/// probabilities along its path, so a confident drafter gives one long chain and an unsure one a
/// bush near the anchor.
pub fn draft_tree(cand: &[u32], scores: &[f32], top_k: usize, n_slots: usize, budget: usize) -> (Vec<u32>, Vec<u8>) {
    ranked_tree(cand, scores, top_k, n_slots, budget, (1.0, 0.0))
}

fn ranked_tree_scored(
    cand: &[u32],
    scores: &[f32],
    top_k: usize,
    n_slots: usize,
    budget: usize,
    (temp, penalty): (f32, f32),
) -> (Vec<u32>, Vec<u8>, Vec<f32>) {
    let budget = budget.min(GLM_MAX_TREE - 1);
    let mut tokens = Vec::with_capacity(budget);
    let mut parent: Vec<u8> = Vec::with_capacity(budget);
    let mut logps: Vec<f32> = Vec::with_capacity(budget);
    let mut heap = std::collections::BinaryHeap::<HeapEntry>::with_capacity((budget + 1) * top_k);
    let mut next_seq = 0u32;
    let expand = |heap: &mut std::collections::BinaryHeap<HeapEntry>,
                  next_seq: &mut u32,
                  logp: f32,
                  node: u8,
                  slot: usize,
                  pred: usize| {
        if slot >= n_slots {
            return;
        }
        let at = slot * top_k * top_k + top_k * pred;
        let col = &scores[at..at + top_k];
        let max = col.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = max / temp + col.iter().map(|v| ((v - max) / temp).exp()).sum::<f32>().ln();
        for (i, v) in col.iter().enumerate() {
            heap.push(HeapEntry {
                logp: logp + v / temp - lse - penalty,
                seq: *next_seq,
                par: node,
                slot,
                cand_idx: i,
            });
            *next_seq = next_seq.wrapping_add(1);
        }
    };
    expand(&mut heap, &mut next_seq, 0.0, 0, 0, 0);
    while tokens.len() < budget {
        let Some(e) = heap.pop() else { break };
        tokens.push(cand[e.slot * top_k + e.cand_idx]);
        parent.push(e.par);
        logps.push(e.logp);
        expand(&mut heap, &mut next_seq, e.logp, tokens.len() as u8, e.slot + 1, e.cand_idx);
    }
    (tokens, parent, logps)
}

fn ranked_tree(
    cand: &[u32],
    scores: &[f32],
    top_k: usize,
    n_slots: usize,
    budget: usize,
    params: (f32, f32),
) -> (Vec<u32>, Vec<u8>) {
    let (tokens, parent, _) = ranked_tree_scored(cand, scores, top_k, n_slots, budget, params);
    (tokens, parent)
}

fn act16(act: GlimmerActQuant, what: &str) -> Result<u32> {
    match act {
        GlimmerActQuant::Int8 => Ok(0),
        GlimmerActQuant::Int16 => Ok(1),
        GlimmerActQuant::None => Err(EngineError::Unsupported(format!(
            "{what}: the CUDA engine runs integer activation codes (int8 or int16); float activations are only in the CPU reference"
        ))),
    }
}

fn tensor_err(name: &str, reason: impl Into<String>) -> EngineError {
    EngineError::TensorError { name: name.to_string(), reason: reason.into() }
}

/// Raw bytes of a Q4_K matrix with GGML shape `[cols, rows]`.
fn q4k_matrix<'a>(gguf: &'a GgufFile, name: &str, cols: usize, rows: usize) -> Result<&'a [u8]> {
    let info = gguf.require_tensor(name)?;
    if info.dims[0] as usize != cols || info.n_elements() != cols * rows {
        return Err(tensor_err(name, format!("expected [{cols}, {rows}], got {:?}", info.dims)));
    }
    if info.ggml_type != GgmlType::Q4_K {
        return Err(tensor_err(
            name,
            format!("the CUDA Glimmer engine needs Q4_K (INT4) weights, got {:?}", info.ggml_type),
        ));
    }
    Ok(gguf.tensor_data(info))
}

fn f32_tensor(gguf: &GgufFile, name: &str, len: usize) -> Result<Vec<f32>> {
    let info = gguf.require_tensor(name)?;
    if info.n_elements() != len {
        return Err(tensor_err(name, format!("expected {len} elements, got {:?}", info.dims)));
    }
    Ok(dequantize_tensor_to_f32(info.ggml_type, gguf.tensor_data(info), len)?)
}

/// A tensor as bf16 words. BF16 data is taken as stored; other float types are rounded to bf16.
fn bf16_tensor(gguf: &GgufFile, name: &str, len: usize) -> Result<Vec<u16>> {
    let info = gguf.require_tensor(name)?;
    if info.n_elements() != len {
        return Err(tensor_err(name, format!("expected {len} elements, got {:?}", info.dims)));
    }
    let raw = gguf.tensor_data(info);
    if info.ggml_type == GgmlType::BF16 {
        return Ok(raw.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect());
    }
    let vals = dequantize_tensor_to_f32(info.ggml_type, raw, len)?;
    Ok(vals.iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect())
}

fn pack(name: &str, parts: &[G256Part<'_>], cols: usize) -> Result<Vec<u8>> {
    pack_g256_tiles(parts, cols).map_err(|e| tensor_err(name, e.to_string()))
}

struct DrafterState {
    dfl: GlmDrafter,
    config: DFlash2Config,
}

const PREFIX_TOKENS: usize = 64;
const MAX_PREFIX_PAGES: usize = 32;

struct PrefixPage {
    id: u64,
    last_used: u64,
    kv: Vec<u16>,
}

/// Branches are keyed by exact token IDs and parent. Never evict an ancestor
/// while its children are present. Host storage is bounded per engine.
#[derive(Default)]
struct PrefixCache {
    pages: std::collections::HashMap<(u64, [u32; PREFIX_TOKENS]), PrefixPage>,
    clock: u64,
    prompt_len: usize,
}

impl PrefixCache {
    fn evict_leaf(&mut self, protect: u64) {
        let parents: std::collections::HashSet<_> = self.pages.keys().map(|k| k.0).collect();
        let oldest = self.pages.iter()
            .filter(|(_, page)| page.id != protect && !parents.contains(&page.id))
            .min_by_key(|(_, page)| page.last_used)
            .map(|(k, _)| *k);
        if let Some(k) = oldest {
            self.pages.remove(&k);
        }
    }
}

/// Muse Glimmer target (and optional DFlash-2 drafter) on one CUDA device.
pub struct CudaGlimmerEngine {
    // Dropped before `ctx`: the drafter uses the target's stream and buffers.
    drafter: Option<DrafterState>,
    ctx: GlmContext,
    config: GlimmerConfig,
    opts: GlimmerCudaOptions,
    tokens: Vec<u32>,
    out_tok: Vec<u32>,
    out_val: Vec<f32>,
    /// Tokens of the tree pass that waits for [`Self::commit_tree`].
    tree_tokens: Vec<u32>,
    prefix: PrefixCache,
}

impl CudaGlimmerEngine {
    /// Repacks and uploads the target. `tap_layers` lists the layers whose input a drafter
    /// reads; [`Self::load_with_drafter`] fills it in.
    pub fn load(gguf: &GgufFile, opts: GlimmerCudaOptions, tap_layers: &[usize]) -> Result<Self> {
        let config = GlimmerConfig::from_gguf(gguf)?;
        let (d, ff, hd) = (config.hidden_size, config.ff_dim, config.head_dim);
        let (q_dim, kv_dim) = (config.q_dim(), config.kv_dim());
        if config.rope_dim != hd {
            return Err(EngineError::Unsupported(format!(
                "rope dimension count {} differs from the head dim {hd}",
                config.rope_dim
            )));
        }
        if opts.max_tok == 0 || opts.max_tok > GLM_MAX_TOK {
            return Err(EngineError::InvalidConfig(format!("pass size {} must be in 1..={GLM_MAX_TOK}", opts.max_tok)));
        }
        if tap_layers.len() > GLM_MAX_TAPS || tap_layers.iter().any(|&l| l > config.n_layers) {
            return Err(EngineError::InvalidConfig(format!("tap layers {tap_layers:?} do not fit the target")));
        }
        let mut desc = GlmDesc {
            n_layers: config.n_layers as u32,
            d: d as u32,
            ff: ff as u32,
            n_heads: config.n_heads as u32,
            n_kv_heads: config.n_kv_heads as u32,
            head_dim: hd as u32,
            vocab: config.vocab_size as u32,
            window: config.sliding_window as u32,
            kv_cap: opts.ctx_len as u32,
            max_tok: opts.max_tok as u32,
            act16: act16(opts.act, "target")?,
            n_taps: tap_layers.len() as u32,
            flags: (if opts.graphs { GLM_FLAG_GRAPH } else { 0 }) | (if opts.pdl { GLM_FLAG_PDL } else { 0 }),
            eps: config.rms_norm_eps,
            post_eps: config.post_norm_eps,
            rope_theta: config.rope_theta,
            logit_scale: config.logit_scale,
            softcap: config.final_logit_softcap,
            ..Default::default()
        };
        for (i, &l) in tap_layers.iter().enumerate() {
            desc.tap_layers[i] = l as u32;
        }
        let mut ctx = GlmContext::new(&desc, &config.layer_is_swa)?;

        let embd = q4k_matrix(gguf, "token_embd.weight", d, config.vocab_size)?;
        let rows = pack_g256_embedding(embd, config.vocab_size, d)
            .map_err(|e| tensor_err("token_embd.weight", e.to_string()))?;
        ctx.set_embd(&rows)?;
        drop(rows);

        let head = q4k_matrix(gguf, "output.weight", d, config.vocab_size)?;
        let tiles = pack("output.weight", &[G256Part { raw: head, rows: config.vocab_size }], d)?;
        ctx.set_matrix(0, GLM_MAT_HEAD, &tiles, config.vocab_size as u32, d as u32)?;
        drop(tiles);
        ctx.set_vector(0, GLM_VEC_OUT_NORM, &f32_tensor(gguf, "output_norm.weight", d)?)?;

        for il in 0..config.n_layers {
            let n = |s: &str| format!("blk.{il}.{s}.weight");
            let l = il as u32;
            let qkvg = pack(
                &n("attn_q"),
                &[
                    G256Part { raw: q4k_matrix(gguf, &n("attn_q"), d, q_dim)?, rows: q_dim },
                    G256Part { raw: q4k_matrix(gguf, &n("attn_k"), d, kv_dim)?, rows: kv_dim },
                    G256Part { raw: q4k_matrix(gguf, &n("attn_v"), d, kv_dim)?, rows: kv_dim },
                    G256Part { raw: q4k_matrix(gguf, &n("attn_gate"), d, q_dim)?, rows: q_dim },
                ],
                d,
            )?;
            ctx.set_matrix(l, GLM_MAT_QKVG, &qkvg, (2 * q_dim + 2 * kv_dim) as u32, d as u32)?;
            let o = pack(
                &n("attn_output"),
                &[G256Part { raw: q4k_matrix(gguf, &n("attn_output"), q_dim, d)?, rows: d }],
                q_dim,
            )?;
            ctx.set_matrix(l, GLM_MAT_O, &o, d as u32, q_dim as u32)?;
            let gu = pack(
                &n("ffn_gate"),
                &[
                    G256Part { raw: q4k_matrix(gguf, &n("ffn_gate"), d, ff)?, rows: ff },
                    G256Part { raw: q4k_matrix(gguf, &n("ffn_up"), d, ff)?, rows: ff },
                ],
                d,
            )?;
            ctx.set_matrix(l, GLM_MAT_GU, &gu, (2 * ff) as u32, d as u32)?;
            let down = pack(
                &n("ffn_down"),
                &[G256Part { raw: q4k_matrix(gguf, &n("ffn_down"), ff, d)?, rows: d }],
                ff,
            )?;
            ctx.set_matrix(l, GLM_MAT_DOWN, &down, d as u32, ff as u32)?;
            for (slot, name, len) in [
                (GLM_VEC_ATTN_NORM, "attn_norm", d),
                (GLM_VEC_POST_ATTN, "post_attention_norm", d),
                (GLM_VEC_FFN_NORM, "ffn_norm", d),
                (GLM_VEC_POST_FFN, "post_ffw_norm", d),
                (GLM_VEC_Q_NORM, "attn_q_norm", hd),
                (GLM_VEC_K_NORM, "attn_k_norm", hd),
            ] {
                ctx.set_vector(l, slot, &f32_tensor(gguf, &n(name), len)?)?;
            }
        }
        ctx.finalize()?;
        Ok(Self {
            drafter: None,
            ctx,
            config,
            opts,
            tokens: Vec::new(),
            out_tok: vec![0; GLM_MAX_TOK],
            out_val: vec![0.0; GLM_MAX_TOK],
            tree_tokens: Vec::new(),
            prefix: PrefixCache::default(),
        })
    }

    /// Loads the target with the taps `drafter_gguf` needs, then the drafter.
    pub fn load_with_drafter(gguf: &GgufFile, drafter_gguf: &GgufFile, opts: GlimmerCudaOptions) -> Result<Self> {
        let dcfg = DFlash2Config::from_gguf(drafter_gguf)?;
        let mut engine = Self::load(gguf, opts, &dcfg.target_layers)?;
        engine.attach_drafter(drafter_gguf, dcfg)?;
        Ok(engine)
    }

    fn attach_drafter(&mut self, gguf: &GgufFile, cfg: DFlash2Config) -> Result<()> {
        let tcfg = &self.config;
        let (d, ff, hd) = (cfg.hidden_size, cfg.ff_dim, cfg.head_dim);
        let (q_dim, kv_dim) = (cfg.q_dim(), cfg.kv_dim());
        if d != tcfg.hidden_size {
            return Err(EngineError::InvalidConfig(format!(
                "drafter hidden size {d} differs from the target's {}",
                tcfg.hidden_size
            )));
        }
        if cfg.rope_dim != hd {
            return Err(EngineError::Unsupported("drafter rope dimension count differs from its head dim".into()));
        }
        if cfg.block_size > GLM_MAX_BLOCK || cfg.selector_top_k > GLM_MAX_TOPK {
            return Err(EngineError::Unsupported(format!(
                "drafter block size {} or selector top-k {} exceeds the kernel limits ({GLM_MAX_BLOCK}, {GLM_MAX_TOPK})",
                cfg.block_size, cfg.selector_top_k
            )));
        }
        let all_swa = cfg.layer_is_swa.iter().all(|&b| b);
        let no_swa = cfg.layer_is_swa.iter().all(|&b| !b);
        if !all_swa && !no_swa {
            return Err(EngineError::Unsupported("drafter with mixed sliding-window and global layers".into()));
        }
        let desc = GlmDflDesc {
            n_layers: cfg.n_layers as u32,
            d: d as u32,
            ff: ff as u32,
            n_heads: cfg.n_heads as u32,
            n_kv_heads: cfg.n_kv_heads as u32,
            head_dim: hd as u32,
            block_size: cfg.block_size as u32,
            conv_kernel: cfg.conv_kernel as u32,
            conv_group: cfg.conv_group_size as u32,
            rank: cfg.selector_rank as u32,
            top_k: cfg.selector_top_k as u32,
            n_taps: cfg.target_layers.len() as u32,
            window: if all_swa && !cfg.layer_is_swa.is_empty() { cfg.sliding_window as u32 } else { 0 },
            ctx_cap: (self.opts.ctx_len + GLM_MAX_BLOCK) as u32,
            act16: act16(self.opts.drafter_act, "drafter")?,
            mask_token: cfg.mask_token_id,
            softcap_post: cfg.softcap_after_correction as u32,
            eps: cfg.rms_norm_eps,
            rope_theta: cfg.rope_theta,
            logit_scale: cfg.logit_scale,
            softcap: cfg.final_logit_softcap,
            ..Default::default()
        };
        let mut dfl = GlmDrafter::new(&self.ctx, &desc)?;
        let fc_in = cfg.fc_in();
        let fc = pack("fc.weight", &[G256Part { raw: q4k_matrix(gguf, "fc.weight", fc_in, d)?, rows: d }], fc_in)?;
        dfl.set_matrix(0, GLM_DFL_MAT_FC, &fc, d as u32, fc_in as u32)?;
        drop(fc);

        let n = |il: usize, s: &str| format!("blk.{il}.{s}.weight");
        let mut kv_parts = Vec::with_capacity(2 * cfg.n_layers);
        for il in 0..cfg.n_layers {
            kv_parts.push(G256Part { raw: q4k_matrix(gguf, &n(il, "attn_k"), d, kv_dim)?, rows: kv_dim });
            kv_parts.push(G256Part { raw: q4k_matrix(gguf, &n(il, "attn_v"), d, kv_dim)?, rows: kv_dim });
        }
        let kv_all = pack("attn_k / attn_v", &kv_parts, d)?;
        dfl.set_matrix(0, GLM_DFL_MAT_KV_ALL, &kv_all, (cfg.n_layers * 2 * kv_dim) as u32, d as u32)?;
        drop(kv_all);

        let proj = cfg.conv_proj_dim();
        let base_len = 2 * cfg.conv_kernel * d;
        for il in 0..cfg.n_layers {
            let l = il as u32;
            let qkv = pack(
                &n(il, "attn_q"),
                &[
                    G256Part { raw: q4k_matrix(gguf, &n(il, "attn_q"), d, q_dim)?, rows: q_dim },
                    kv_parts[2 * il],
                    kv_parts[2 * il + 1],
                ],
                d,
            )?;
            dfl.set_matrix(l, GLM_DFL_MAT_QKV, &qkv, (q_dim + 2 * kv_dim) as u32, d as u32)?;
            let o = pack(
                &n(il, "attn_output"),
                &[G256Part { raw: q4k_matrix(gguf, &n(il, "attn_output"), q_dim, d)?, rows: d }],
                q_dim,
            )?;
            dfl.set_matrix(l, GLM_DFL_MAT_O, &o, d as u32, q_dim as u32)?;
            let gu = pack(
                &n(il, "ffn_gate"),
                &[
                    G256Part { raw: q4k_matrix(gguf, &n(il, "ffn_gate"), d, ff)?, rows: ff },
                    G256Part { raw: q4k_matrix(gguf, &n(il, "ffn_up"), d, ff)?, rows: ff },
                ],
                d,
            )?;
            dfl.set_matrix(l, GLM_DFL_MAT_GU, &gu, (2 * ff) as u32, d as u32)?;
            let down = pack(
                &n(il, "ffn_down"),
                &[G256Part { raw: q4k_matrix(gguf, &n(il, "ffn_down"), ff, d)?, rows: d }],
                ff,
            )?;
            dfl.set_matrix(l, GLM_DFL_MAT_DOWN, &down, d as u32, ff as u32)?;
            for (slot, name, len) in [
                (GLM_DFL_F32_ATTN_NORM, n(il, "attn_norm"), d),
                (GLM_DFL_F32_FFN_NORM, n(il, "ffn_norm"), d),
                (GLM_DFL_F32_Q_NORM, n(il, "attn_q_norm"), hd),
                (GLM_DFL_F32_K_NORM, n(il, "attn_k_norm"), hd),
                (GLM_DFL_F32_ATTN_CONV_BASE, format!("blk.{il}.attn_conv_base"), base_len),
                (GLM_DFL_F32_FFN_CONV_BASE, format!("blk.{il}.ffn_conv_base"), base_len),
            ] {
                dfl.set_f32(l, slot, &f32_tensor(gguf, &name, len)?)?;
            }
            dfl.set_bf16(l, GLM_DFL_BF16_ATTN_CONV_PROJ, &bf16_tensor(gguf, &n(il, "attn_conv_proj"), proj * d)?)?;
            dfl.set_bf16(l, GLM_DFL_BF16_FFN_CONV_PROJ, &bf16_tensor(gguf, &n(il, "ffn_conv_proj"), proj * d)?)?;
        }
        dfl.set_f32(0, GLM_DFL_F32_ENC_NORM, &f32_tensor(gguf, "enc.output_norm.weight", d)?)?;
        dfl.set_f32(0, GLM_DFL_F32_OUT_NORM, &f32_tensor(gguf, "output_norm.weight", d)?)?;
        let vocab = tcfg.vocab_size;
        let rank = cfg.selector_rank;
        dfl.set_bf16(0, GLM_DFL_BF16_SEL_HIDDEN, &bf16_tensor(gguf, "selector_hidden.weight", rank * d)?)?;
        dfl.set_bf16(0, GLM_DFL_BF16_SEL_PREV, &bf16_tensor(gguf, "selector_predecessor.weight", rank * vocab)?)?;
        dfl.set_bf16(0, GLM_DFL_BF16_SEL_NEXT, &bf16_tensor(gguf, "selector_successor.weight", rank * vocab)?)?;
        dfl.finalize()?;
        self.drafter = Some(DrafterState { dfl, config: cfg });
        Ok(())
    }

    pub fn config(&self) -> &GlimmerConfig {
        &self.config
    }

    pub fn options(&self) -> &GlimmerCudaOptions {
        &self.opts
    }

    pub fn drafter_config(&self) -> Option<&DFlash2Config> {
        self.drafter.as_ref().map(|d| &d.config)
    }

    /// Most tokens one draft can propose (0 without a drafter).
    pub fn max_draft(&self) -> usize {
        self.drafter
            .as_ref()
            .map(|d| d.config.max_draft().min(self.opts.max_tok.saturating_sub(1)))
            .unwrap_or(0)
    }

    pub fn seq_len(&self) -> usize {
        self.tokens.len()
    }

    pub fn token_history(&self) -> &[u32] {
        &self.tokens
    }

    /// Bytes held on the device by the target and the drafter.
    pub fn device_bytes(&self) -> Result<u64> {
        let mut total = self.ctx.device_bytes()?;
        if let Some(d) = &self.drafter {
            total += d.dfl.device_bytes()?;
        }
        Ok(total)
    }

    /// Drops every position at or past `len`, in the target and the drafter context.
    pub fn truncate(&mut self, len: usize) -> Result<()> {
        if len >= self.tokens.len() {
            return Ok(());
        }
        self.ctx.truncate(len as u32)?;
        if let Some(d) = &mut self.drafter {
            d.dfl.truncate(len as u32)?;
        }
        self.tokens.truncate(len);
        Ok(())
    }

    pub fn reset(&mut self) -> Result<()> {
        if self.prefix.prompt_len > 0 || !self.prefix.pages.is_empty() {
            self.prefix = PrefixCache::default();
        }
        self.truncate(0)
    }

    fn check_room(&self, n: usize) -> Result<()> {
        if self.tokens.len() + n > self.opts.ctx_len {
            return Err(EngineError::InvalidArgument(format!(
                "{} positions plus {n} exceed the context of {}",
                self.tokens.len(),
                self.opts.ctx_len
            )));
        }
        Ok(())
    }

    /// One pass over `toks` at the next positions. The greedy tokens land in `self.out_tok`.
    fn pass(&mut self, toks: &[u32], head: GlmHead) -> Result<usize> {
        self.check_room(toks.len())?;
        let n = self.ctx.forward(toks, head, &mut self.out_tok, &mut self.out_val)?;
        self.tokens.extend_from_slice(toks);
        Ok(n)
    }

    /// Runs `tokens` in passes of up to `max_tok` and returns the greedy token after the last
    /// one. With a drafter, every position's context is injected as well.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<u32> {
        self.prefill_inner(tokens, true)
    }

    fn prefill_inner(&mut self, tokens: &[u32], inject: bool) -> Result<u32> {
        if tokens.is_empty() {
            return Err(EngineError::InvalidArgument("prefill needs at least one token".into()));
        }
        let n_chunks = tokens.len().div_ceil(self.opts.max_tok);
        for (i, chunk) in tokens.chunks(self.opts.max_tok).enumerate() {
            let head = if i + 1 == n_chunks { GlmHead::Last } else { GlmHead::None };
            self.pass(chunk, head)?;
            if let Some(d) = self.drafter.as_mut().filter(|_| inject) {
                d.dfl.inject(chunk.len() as u32)?;
            }
        }
        Ok(self.out_tok[0])
    }

    /// Runs one token and returns the greedy next token.
    pub fn step(&mut self, token: u32) -> Result<u32> {
        self.pass(&[token], GlmHead::All)?;
        if let Some(d) = &mut self.drafter {
            d.dfl.inject(1)?;
        }
        Ok(self.out_tok[0])
    }

    /// Runs `window` in one pass and returns the greedy token after each of its tokens. The
    /// positions stay committed (in the drafter context too); use [`Self::truncate`] to drop
    /// rejected ones.
    pub fn forward_window(&mut self, window: &[u32]) -> Result<Vec<u32>> {
        let n = self.pass(window, GlmHead::All)?;
        if let Some(d) = &mut self.drafter {
            d.dfl.inject(window.len() as u32)?;
        }
        Ok(self.out_tok[..n].to_vec())
    }

    /// Teacher-forced scoring with the same numerical path as prefill.
    pub fn score_window(&mut self, window: &[u32]) -> Result<Vec<u32>> {
        let n = self.pass(window, GlmHead::Score)?;
        if let Some(d) = &mut self.drafter {
            d.dfl.inject(n as u32)?;
        }
        Ok(self.out_tok[..n].to_vec())
    }

    /// Runs a draft tree at the next positions and returns the greedy token after each of its
    /// tokens. `tokens[0]` is the root (the next position) and `parent[i] < i` the parent of
    /// token `i`; a token stands one position after its parent and attends to the committed
    /// positions and its own ancestors, so it gets the bits plain decoding along its path
    /// gives. Nothing is committed until [`Self::commit_tree`]; any other pass drops the tree.
    pub fn forward_tree(&mut self, tokens: &[u32], parent: &[u8]) -> Result<Vec<u32>> {
        self.check_room(1)?;
        self.ctx.forward_tree(tokens, parent, &mut self.out_tok, &mut self.out_val)?;
        self.tree_tokens.clear();
        self.tree_tokens.extend_from_slice(tokens);
        Ok(self.out_tok[..tokens.len()].to_vec())
    }

    /// Commits a root path of the last tree pass: `keep[0] == 0` and every entry is a child of
    /// the one before. Its tokens become the next positions (in the drafter context too).
    pub fn commit_tree(&mut self, keep: &[u32]) -> Result<()> {
        if keep.iter().any(|&i| i as usize >= self.tree_tokens.len()) {
            return Err(EngineError::InvalidArgument("commit_tree: no such token in the last tree pass".into()));
        }
        self.ctx.tree_commit(keep)?;
        for &i in keep {
            self.tokens.push(self.tree_tokens[i as usize]);
        }
        self.tree_tokens.clear();
        if let Some(d) = &mut self.drafter {
            d.dfl.inject(keep.len() as u32)?;
        }
        Ok(())
    }

    /// Logits (after scale and soft cap) of pass token `tok` of the last pass.
    pub fn last_logits(&self, tok: usize) -> Result<Vec<f32>> {
        Ok(self.ctx.logits(tok as u32)?)
    }

    /// Final normalized hidden state of pass token `tok` of the last pass.
    pub fn last_hidden(&self, tok: usize) -> Result<Vec<f32>> {
        Ok(self.ctx.hidden(tok as u32)?)
    }

    /// Tap rows (one per tap layer) of pass token `tok` of the last pass.
    pub fn last_taps(&self, tok: usize) -> Result<Vec<Vec<f32>>> {
        let d = self.config.hidden_size;
        Ok(self.ctx.taps(tok as u32)?.chunks(d).map(<[f32]>::to_vec).collect())
    }

    /// Drafts up to `k` tokens after `anchor` from the current context.
    pub fn draft(&mut self, anchor: u32, k: usize, p_min: f32) -> Result<(Vec<u32>, Vec<f32>)> {
        let k = k.min(self.max_draft());
        let d = self
            .drafter
            .as_mut()
            .ok_or_else(|| EngineError::InvalidArgument("no drafter is loaded".into()))?;
        if k == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut tok = [0u32; GLM_MAX_BLOCK];
        let mut conf = [0.0f32; GLM_MAX_BLOCK];
        let n = d.dfl.draft(anchor, k as u32 + 1, p_min, &mut tok, &mut conf)?;
        Ok((tok[..n].to_vec(), conf[..n].to_vec()))
    }

    /// Candidates and selector scores of block slot `slot` (1 or later) of the last draft.
    pub fn last_draft_lattice(&self, slot: usize) -> Result<(Vec<u32>, Vec<f32>)> {
        let d = self
            .drafter
            .as_ref()
            .ok_or_else(|| EngineError::InvalidArgument("no drafter is loaded".into()))?;
        Ok((d.dfl.candidates(slot as u32)?, d.dfl.scores(slot as u32)?))
    }

    /// Final hidden state of block slot `slot` of the last draft.
    pub fn last_draft_hidden(&self, slot: usize) -> Result<Vec<f32>> {
        let d = self
            .drafter
            .as_ref()
            .ok_or_else(|| EngineError::InvalidArgument("no drafter is loaded".into()))?;
        Ok(d.dfl.hidden(slot as u32)?)
    }

    /// Isolated target benchmark. Leave both caches empty on return, since
    /// the target advanced without keeping a matching drafter context.
    pub fn bench_target(&mut self, prompt: &[u32], count: usize, stop: &[u32]) -> Result<(Vec<u32>, GlimmerRunStats)> {
        self.reset()?;
        let result = self.greedy_inner(prompt, count, stop, |_| true, false);
        self.reset()?;
        result
    }

    /// Reuse the live committed prefix or a previously saved prompt branch.
    /// Recompute the last prompt token to obtain fresh logits.
    pub fn reuse_prefix(&mut self, prompt: &[u32]) -> Result<usize> {
        let n = prompt
            .iter()
            .zip(&self.tokens)
            .take_while(|(x, y)| x == y)
            .count()
            .min(prompt.len().saturating_sub(1));
        // Cache complete pages of the previous prompt only when changing
        // branches. Consecutive turns on the same path reuse live device rows.
        let previous = self.prefix.prompt_len.min(self.tokens.len());
        let mut parent = 0;
        if previous > n {
            for (i, chunk) in self.tokens[..previous].chunks_exact(PREFIX_TOKENS).take(MAX_PREFIX_PAGES).enumerate() {
                let key = (parent, chunk.try_into().unwrap());
                self.prefix.clock += 1;
                if let Some(page) = self.prefix.pages.get_mut(&key) {
                    page.last_used = self.prefix.clock;
                    parent = page.id;
                    continue;
                }
                if self.prefix.pages.len() == MAX_PREFIX_PAGES {
                    self.prefix.evict_leaf(parent);
                }
                let mut kv = Vec::new();
                self.ctx.prefix_page(self.drafter.as_mut().map(|d| &mut d.dfl), (i * PREFIX_TOKENS) as u32, &mut kv, false)?;
                parent = self.prefix.clock;
                self.prefix.pages.insert(key, PrefixPage { id: parent, last_used: parent, kv });
            }
        }
        self.prefix.prompt_len = prompt.len();
        self.truncate(n)?;
        let limit = prompt.len().saturating_sub(1);
        parent = 0;
        for (i, chunk) in prompt[..limit].chunks_exact(PREFIX_TOKENS).enumerate() {
            let key = (parent, chunk.try_into().unwrap());
            let Some(page) = self.prefix.pages.get_mut(&key) else { break };
            self.prefix.clock += 1;
            page.last_used = self.prefix.clock;
            parent = page.id;
            let start = i * PREFIX_TOKENS;
            if start + PREFIX_TOKENS <= n {
                continue;
            }
            if self.tokens.len() > start {
                self.ctx.truncate(start as u32)?;
                if let Some(d) = &mut self.drafter {
                    d.dfl.truncate(start as u32)?;
                }
                self.tokens.truncate(start);
            }
            self.ctx.prefix_page(self.drafter.as_mut().map(|d| &mut d.dfl), start as u32, &mut page.kv, true)?;
            self.tokens.extend_from_slice(chunk);
        }
        Ok(self.tokens.len())
    }

    /// Greedy generation one token per pass. Emits up to `max_new` tokens, the stop token
    /// included, and calls `on_token` for each.
    pub fn generate_greedy(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        stop_ids: &[u32],
        mut on_token: impl FnMut(u32),
    ) -> Result<(Vec<u32>, GlimmerRunStats)> {
        self.greedy_inner(prompt, max_new, stop_ids, |t| { on_token(t); true }, true)
    }

    /// Streaming greedy generation. Returning false from the callback stops
    /// after that token, leaving the committed target and drafter synchronized.
    pub fn generate_until(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        stop_ids: &[u32],
        draft_len: usize,
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, GlimmerRunStats)> {
        if draft_len == 0 {
            self.greedy_inner(prompt, max_new, stop_ids, on_token, true)
        } else {
            self.dflash_inner(prompt, max_new, stop_ids, draft_len, 0., |_, _| {}, on_token)
        }
    }

    fn greedy_inner(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        stop_ids: &[u32],
        mut on_token: impl FnMut(u32) -> bool,
        inject: bool,
    ) -> Result<(Vec<u32>, GlimmerRunStats)> {
        let mut stats = GlimmerRunStats { prompt_tokens: prompt.len(), ..Default::default() };
        let t0 = Instant::now();
        let mut next = self.prefill_inner(prompt, inject)?;
        stats.prefill_secs = t0.elapsed().as_secs_f64();
        let mut out = Vec::with_capacity(max_new);
        let t1 = Instant::now();
        while out.len() < max_new {
            out.push(next);
            if !on_token(next) || stop_ids.contains(&next) || out.len() >= max_new {
                break;
            }
            next = if inject {
                self.step(next)?
            } else {
                self.pass(&[next], GlmHead::All)?;
                self.out_tok[0]
            };
            stats.spec.plain_steps += 1;
        }
        stats.decode_secs = t1.elapsed().as_secs_f64();
        stats.target_secs = stats.decode_secs;
        stats.generated = out.len();
        Ok((out, stats))
    }

    /// Greedy generation with DFlash-2 drafts of up to `n_draft` tokens. The target checks
    /// each draft in one pass and keeps its longest matching prefix, so the output is the
    /// output of [`Self::generate_greedy`]. `edit_draft(step, draft)` may rewrite a draft before
    /// it is checked (tests use it).
    ///
    /// Strong repeated suffixes can bypass drafting. Other copies can occupy
    /// unused or low-probability leaves in the draft tree. While whole blocks
    /// are being accepted, a step can also append lookup tokens
    /// ([`GlimmerCudaOptions::lookup`]) after the block. The extension grows through
    /// [`LOOKUP_STEPS`] while it is accepted whole and shrinks when most of it is rejected.
    /// A step without an extension checks a tree of [`GlimmerCudaOptions::tree_nodes`] lattice
    /// nodes instead of the drafter's chain; `edit_draft` does not see or change a tree.
    pub fn generate_dflash2_with(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        stop_ids: &[u32],
        n_draft: usize,
        p_min: f32,
        edit_draft: impl FnMut(usize, &mut Vec<u32>),
        mut on_token: impl FnMut(u32),
    ) -> Result<(Vec<u32>, GlimmerRunStats)> {
        self.dflash_inner(prompt, max_new, stop_ids, n_draft, p_min, edit_draft, |t| {
            on_token(t);
            true
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn dflash_inner(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        stop_ids: &[u32],
        n_draft: usize,
        p_min: f32,
        mut edit_draft: impl FnMut(usize, &mut Vec<u32>),
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, GlimmerRunStats)> {
        if self.drafter.is_none() {
            return Err(EngineError::InvalidArgument("no drafter is loaded".into()));
        }
        let n_draft = n_draft.min(self.max_draft());
        let mut stats = GlimmerRunStats { prompt_tokens: prompt.len(), ..Default::default() };
        stats.spec.hist = vec![0; n_draft + 1];
        let t0 = Instant::now();
        if let Some(d) = &mut self.drafter {
            d.dfl.set_prompt(prompt)?;
        }
        let mut anchor = self.prefill(prompt)?;
        stats.prefill_secs = t0.elapsed().as_secs_f64();
        let mut out = Vec::with_capacity(max_new);
        if max_new == 0 {
            return Ok((out, stats));
        }
        let t1 = Instant::now();
        out.push(anchor);
        let mut keep_going = on_token(anchor);
        let mut window = Vec::with_capacity(GLM_MAX_BLOCK);
        let ext240 = env_flag("LOOPY_GLIMMER_LOOKUP_EXT240", false) && self.opts.max_tok >= 256;
        let max_lookup_level = if ext240 { LOOKUP_STEPS.len() - 1 } else { (LOOKUP_STEPS.len() - 1).min(3) };
        let lookup_cap = if ext240 { self.opts.lookup.max(240) } else { self.opts.lookup };
        let lookup_max = lookup_cap.min(self.opts.max_tok.saturating_sub(n_draft + 1));
        let mut lookup_level = 0usize;
        let strong_level = self.opts.lookup_strong_level.min(max_lookup_level);
        let mut index = SuffixLookup::default();
        let skip_min = tuning("LOOPY_GLIMMER_LOOKUP_SKIP_MATCH", 10.) as usize;
        let graft_max = (tuning("LOOPY_GLIMMER_GRAFT", 4.) as usize).min(8);
        let lookup_multi = env_flag("LOOPY_GLIMMER_LOOKUP_MULTI", false);
        let min_graft_match = tuning("LOOPY_GLIMMER_LOOKUP_MIN_GRAFT_MATCH", 0.) as usize;
        let graft_expand = env_flag("LOOPY_GLIMMER_LOOKUP_GRAFT_EXPAND", false);
        let adaptive_tree = env_flag("LOOPY_GLIMMER_ADAPTIVE_TREE", true);
        let adaptive_draft_ms = tuning("LOOPY_GLIMMER_ADAPTIVE_DRAFT_MS", 1.89);
        let ranking = (
            tuning("LOOPY_GLIMMER_TREE_TEMP", 1.).clamp(0.05, 10.),
            tuning("LOOPY_GLIMMER_TREE_DEPTH_PENALTY", 0.),
        );
        let chain_p = tuning("LOOPY_GLIMMER_CHAIN_MIN_P", 0.);
        let chain_path_p = tuning("LOOPY_GLIMMER_CHAIN_PATH_P", 0.);
        let mut ema = 0.5f32;
        let mut cooldown = false;
        let tree_nodes = self.opts.tree_nodes.min(self.opts.max_tok.saturating_sub(1));
        let (mut tree_cand, mut tree_scores) = (Vec::new(), Vec::new());
        let mut tree_parent: Vec<u8> = Vec::new();
        let mut tree_keep: Vec<u32> = Vec::new();
        while keep_going && !stop_ids.contains(&anchor) && out.len() < max_new {
            let k = n_draft.min(max_new - out.len() - 1);
            let mut draft = Vec::new();
            let mut n_block = 0usize;
            let mut copy = Vec::new();
            let mut copy_cands: Vec<(Vec<u32>, usize)> = Vec::new();
            let mut copy_matched = 0usize;
            let mut chained = false;
            let mut skipped = false;
            let mut graft_start = usize::MAX;
            if k > 0 {
                let room = (max_new - out.len() - 1)
                    .min(self.opts.ctx_len.saturating_sub(self.tokens.len() + 1))
                    .min(self.opts.max_tok - 1);
                if lookup_max > 0 {
                    index.update(&self.tokens);
                    let (proposal, matched) = if lookup_multi {
                        copy_cands = index.query_multi(
                            &self.tokens,
                            &[anchor],
                            self.opts.lookup_min_match.max(4),
                            room.min(n_draft + lookup_max),
                            4,
                        );
                        copy_cands.first().cloned().unwrap_or_default()
                    } else {
                        index.query(
                            &self.tokens,
                            &[anchor],
                            self.opts.lookup_min_match.max(4),
                            room.min(n_draft + lookup_max),
                        )
                    };
                    copy_matched = matched;
                    if matched >= 10 {
                        ema = ema.max(0.5);
                    }
                    if !cooldown
                        && skip_min > 0
                        && proposal.len() >= n_draft
                        && (matched >= skip_min || (lookup_level >= 2 && matched >= 6))
                    {
                        draft = proposal;
                        draft.truncate(n_draft + LOOKUP_STEPS[lookup_level.max(strong_level).min(max_lookup_level)]);
                        stats.draft_skipped_steps += 1;
                        stats.lookup_drafted += draft.len();
                        skipped = true;
                    } else if ema >= 0.25 || matched >= 6 {
                        copy = proposal;
                        copy.truncate(graft_max.min(k).min(room));
                    }
                }
                if !skipped {
                    let td = Instant::now();
                    let (mut block, conf) = self.draft(anchor, k, p_min)?;
                    edit_draft(stats.spec.steps, &mut block);
                    block.truncate(k.min(room));
                    draft = block;
                    let path_p: f32 = conf.iter().copied().product();
                    let want_chain = (chain_p > 0. && conf.iter().all(|&p| p >= chain_p))
                        || (chain_path_p > 0. && path_p >= chain_path_p);
                    if want_chain
                        && draft.len() == n_draft
                        && room >= 2 * n_draft
                        && conf.len() == n_draft
                    {
                        let mut ids = [0; GLM_MAX_BLOCK];
                        let mut probs = [0.; GLM_MAX_BLOCK];
                        let n = self.drafter.as_mut().unwrap().dfl.chain(
                            *draft.last().unwrap(),
                            n_draft as u32 + 1,
                            p_min,
                            &mut ids,
                            &mut probs,
                        )?;
                        draft.extend_from_slice(&ids[..n]);
                        chained = true;
                        stats.chained_steps += 1;
                    }
                    stats.draft_secs += td.elapsed().as_secs_f64();
                    n_block = draft.len();
                    let strong = self.opts.lookup_strong_match;
                    if lookup_max > 0 && n_block == n_draft && room > n_block && (lookup_level > 0 || strong > 0) {
                        window.clear();
                        window.push(anchor);
                        window.extend_from_slice(&draft);
                        let min = if ema < 0.25 {
                            self.opts.lookup_min_match.max(6)
                        } else {
                            self.opts.lookup_min_match
                        };
                        let (mut more, matched) =
                            index.query(&self.tokens, &window, min, lookup_max.min(room - n_block));
                        let level = if strong > 0 && matched >= strong {
                            lookup_level.max(strong_level)
                        } else if (tree_nodes > 0 && matched < 6) || (ema < 0.25 && lookup_level <= 1) {
                            0
                        } else {
                            lookup_level
                        };
                        more.truncate(LOOKUP_STEPS[level]);
                        stats.lookup_drafted += more.len();
                        draft.extend_from_slice(&more);
                    }
                }
                stats.spec.steps += 1;
                stats.spec.drafted += draft.len();
                stats.pass_tokens += 1 + draft.len();
            } else {
                stats.spec.plain_steps += 1;
            }

            let mut use_tree = !chained
                && tree_nodes > 0
                && n_block > 0
                && draft.len() == n_block
                && self.tokens.len() + 1 + n_block <= self.opts.ctx_len;
            let (mut nodes, mut parents) = (Vec::new(), Vec::new());
            if use_tree {
                let room_now = (max_new - out.len() - 1)
                    .min(self.opts.ctx_len.saturating_sub(self.tokens.len() + 1))
                    .min(self.opts.max_tok - 1);
                let d = self.drafter.as_ref().expect("checked above");
                d.dfl.lattice(n_block, &mut tree_cand, &mut tree_scores)?;
                let top_k = d.config.selector_top_k;
                let max_budget = if adaptive_tree {
                    tree_nodes.max(63).min(room_now).min(GLM_MAX_TREE - 1)
                } else {
                    tree_nodes.min(room_now).min(GLM_MAX_TREE - 1)
                };
                let (mut tnodes, mut tparents, tlogps) = ranked_tree_scored(
                    &tree_cand,
                    &tree_scores,
                    top_k,
                    n_block,
                    max_budget,
                    ranking,
                );
                if adaptive_tree {
                    let cut = adaptive_tree_cut(&tlogps, room_now, adaptive_draft_ms);
                    tnodes.truncate(cut);
                    tparents.truncate(cut);
                }
                nodes = tnodes;
                parents = tparents;
                if lookup_multi && !copy_cands.is_empty() && (ema >= 0.25 || copy_matched >= 6) {
                    let mut best_choice: Option<(bool, f32, usize, Vec<u32>)> = None;
                    for (cand_seq, mlen) in &copy_cands {
                        let (hit0, lp) = score_copy_on_lattice(cand_seq, &tree_cand, &tree_scores, top_k, n_block);
                        let cand_key = (hit0, lp, *mlen);
                        if best_choice
                            .as_ref()
                            .is_none_or(|b| (cand_key.0, cand_key.1, cand_key.2) > (b.0, b.1, b.2))
                        {
                            best_choice = Some((hit0, lp, *mlen, cand_seq.clone()));
                        }
                    }
                    if let Some((hit0, _, mlen, chosen)) = best_choice {
                        if min_graft_match > 0 && mlen < min_graft_match && !hit0 {
                            copy.clear();
                        } else {
                            copy = chosen;
                            copy.truncate(graft_max.min(n_block).min(room_now));
                        }
                    }
                } else if min_graft_match > 0 && !copy.is_empty() && copy_matched < min_graft_match {
                    let hit0 = tree_cand.iter().take(top_k).any(|&t| t == copy[0]);
                    if !hit0 {
                        copy.clear();
                    }
                }
                copy.truncate(n_block);
                let g_budget = if graft_expand {
                    nodes.len().max(31).min(room_now).min(GLM_MAX_TREE - 1)
                } else {
                    nodes.len()
                };
                graft_start = graft_with_budget(&mut nodes, &mut parents, &copy, g_budget);
                stats.lookup_drafted += nodes.len() + 1 - graft_start;
                // A tree that is one chain of the block's length goes as a plain window, which
                // is the cheaper pass.
                if graft_start > nodes.len()
                    && nodes.len() == draft.len()
                    && parents.iter().enumerate().all(|(i, &p)| p as usize == i)
                {
                    draft.copy_from_slice(&nodes);
                    use_tree = false;
                }
            }
            let mut emitted = 0usize;
            let mut accepted = 0usize;
            let pos0 = self.tokens.len();
            if use_tree {
                // The chain was counted above; the tree replaces it.
                stats.spec.drafted += nodes.len();
                stats.spec.drafted -= draft.len();
                stats.pass_tokens += nodes.len();
                stats.pass_tokens -= draft.len();
                window.clear();
                window.push(anchor);
                window.extend_from_slice(&nodes);
                tree_parent.clear();
                tree_parent.push(0);
                tree_parent.extend_from_slice(&parents);
                let tt = Instant::now();
                self.ctx.forward_tree(&window, &tree_parent, &mut self.out_tok, &mut self.out_val)?;
                stats.target_secs += tt.elapsed().as_secs_f64();
                // Walk down from the anchor while the target's token is a child.
                tree_keep.clear();
                tree_keep.push(0);
                let mut cur = 0usize;
                loop {
                    let g = self.out_tok[cur];
                    out.push(g);
                    keep_going = on_token(g);
                    emitted += 1;
                    if !keep_going || stop_ids.contains(&g) || out.len() >= max_new {
                        break;
                    }
                    match (1..window.len()).find(|&i| tree_parent[i] as usize == cur && window[i] == g) {
                        Some(i) => {
                            cur = i;
                            tree_keep.push(i as u32);
                            accepted += 1;
                        }
                        None => break,
                    }
                }
                self.ctx.tree_commit(&tree_keep)?;
                for &i in &tree_keep {
                    self.tokens.push(window[i as usize]);
                }
                if let Some(d) = &mut self.drafter {
                    d.dfl.inject(emitted as u32)?;
                }
            } else {
                window.clear();
                window.push(anchor);
                window.extend_from_slice(&draft);
                let tt = Instant::now();
                let n = self.pass(&window, GlmHead::All)?;
                stats.target_secs += tt.elapsed().as_secs_f64();
                debug_assert_eq!(n, window.len());

                // The target's token after window[j] is valid while every draft before it matched.
                for j in 0..window.len() {
                    let g = self.out_tok[j];
                    out.push(g);
                    keep_going = on_token(g);
                    emitted += 1;
                    let hit = j < draft.len() && g == draft[j];
                    if hit {
                        accepted += 1;
                    }
                    if !keep_going || !hit || stop_ids.contains(&g) || out.len() >= max_new {
                        break;
                    }
                }
            }
            if k > 0 {
                stats.spec.accepted += accepted;
                stats.spec.hist[accepted.min(n_draft)] += 1;
                let n_more = if use_tree {
                    nodes.len() + 1 - graft_start
                } else {
                    draft.len() - n_block
                };
                let more_hits = if use_tree {
                    tree_keep.iter().filter(|&&i| i as usize >= graft_start).count()
                } else {
                    accepted.saturating_sub(n_block)
                };
                if n_more > 0 {
                    ema = 0.75 * ema + 0.25 * more_hits as f32 / n_more as f32;
                }
                cooldown = skipped && accepted < n_draft;
                stats.lookup_accepted += more_hits;
                if !skipped && (n_block < n_draft || accepted < n_block) {
                    // The block itself was cut short or missed: this is not copied text.
                    lookup_level = lookup_level.saturating_sub(1);
                } else if n_more == 0 {
                    lookup_level = lookup_level.max(1);
                } else if more_hits == n_more {
                    // The level the extension was sized by may be the strong-match one.
                    let used = LOOKUP_STEPS.iter().position(|&s| s >= n_more).unwrap_or(max_lookup_level);
                    lookup_level = (used.max(lookup_level) + self.opts.lookup_ramp).min(max_lookup_level);
                } else if more_hits < n_more / 2 {
                    lookup_level = lookup_level.saturating_sub(1).max(1);
                }
            }
            if !use_tree {
                // Keep the anchor and the drafts that produced the emitted tokens.
                self.ctx.truncate((pos0 + emitted) as u32)?;
                self.tokens.truncate(pos0 + emitted);
                if let Some(d) = &mut self.drafter {
                    d.dfl.inject(emitted as u32)?;
                }
            }
            debug_assert_eq!(self.tokens.len(), pos0 + emitted);
            anchor = out[out.len() - 1];
        }
        stats.decode_secs = t1.elapsed().as_secs_f64();
        stats.generated = out.len();
        Ok((out, stats))
    }

    /// [`Self::generate_dflash2_with`] without draft edits.
    pub fn generate_dflash2(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        stop_ids: &[u32],
        n_draft: usize,
        p_min: f32,
        on_token: impl FnMut(u32),
    ) -> Result<(Vec<u32>, GlimmerRunStats)> {
        self.generate_dflash2_with(prompt, max_new, stop_ids, n_draft, p_min, |_, _| {}, on_token)
    }
}

#[cfg(test)]
mod lookup_tests {
    use super::*;

    #[test]
    fn incremental_tail_and_overlap() {
        let text = [4, 1, 2, 3, 7, 1, 2, 3, 9, 1, 2, 3, 7, 1, 2, 3];
        let mut index = SuffixLookup::default();
        for i in 0..=text.len() {
            index.update(&text[..i]);
            for j in i..=text.len() {
                let (want, n) = lookup_continuation(&text[..j], 3, 8);
                let (got, m) = index.query(&text[..i], &text[i..j], 3, 8);
                assert_eq!(got, want);
                if n >= 3 {
                    assert_eq!(m, n);
                }
            }
        }
    }

    #[test]
    fn graft_keeps_shared_edges_and_ancestors() {
        let mut nodes = vec![1, 2, 3, 4, 5];
        let mut parents = vec![0, 1, 0, 1, 2];
        assert_eq!(graft(&mut nodes, &mut parents, &[1, 2, 8, 9]), 4);
        assert_eq!(nodes, [1, 2, 3, 8, 9]);
        assert_eq!(parents, [0, 1, 0, 2, 4]);
        assert_eq!(graft(&mut nodes, &mut parents, &[1, 2, 8]), 6);
    }
}
