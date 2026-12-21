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
    GLM_MAT_QKVG, GLM_MAX_BATCH, GLM_MAX_BLOCK, GLM_MAX_TAPS, GLM_MAX_TOK, GLM_MAX_TOPK, GLM_MAX_TREE, GLM_TREE_DEPTH,
    GLM_VEC_ATTN_NORM,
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

/// Timing and output tokens of a multi-user batched Muse Glimmer run.
#[derive(Clone, Debug, Default)]
pub struct GlimmerBatchRunStats {
    pub batch_size: usize,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    pub wall_secs: f64,
    pub decode_steps: usize,
    pub streams: Vec<Vec<u32>>,
}

impl GlimmerBatchRunStats {
    /// Aggregate decode throughput across all concurrent streams (tokens generated during
    /// batched decode steps divided by decode wall time).
    pub fn agg_decode_tok_per_sec(&self) -> f64 {
        let decode_toks = self.generated_tokens.saturating_sub(self.batch_size);
        if self.decode_secs > 0.0 && decode_toks > 0 {
            decode_toks as f64 / self.decode_secs
        } else {
            0.0
        }
    }

    /// Aggregate end-to-end throughput (all generated tokens over prefill + decode wall time).
    pub fn agg_e2e_tok_per_sec(&self) -> f64 {
        if self.wall_secs > 0.0 && self.generated_tokens > 0 {
            self.generated_tokens as f64 / self.wall_secs
        } else {
            0.0
        }
    }

    /// Mean per-stream decode throughput across the batch.
    pub fn per_stream_decode_tok_per_sec(&self) -> f64 {
        if self.batch_size > 0 {
            self.agg_decode_tok_per_sec() / self.batch_size as f64
        } else {
            0.0
        }
    }
}

/// Lookup extension sizes by level. With the anchor and a 15-token block they give passes of
/// 16, 32, 64, 128 and 256 tokens, the sizes at which a pass gets more expensive.
const LOOKUP_STEPS: [usize; 5] = [0, 16, 48, 112, 240];

/// Up to `n` tokens that followed the most recent earlier occurrence of the longest ending of
/// `text` (at least `min_match` tokens, unlimited match length), and that ending's length.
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
        while l < end && text[end - 1 - l] == text[len - 1 - l] {
            l += 1;
        }
        if l > best_len {
            (best_len, best_end) = (l, end);
            if l == end {
                break;
            }
        }
    }
    if best_len < min_match.max(1) || n == 0 {
        return (Vec::new(), best_len);
    }
    (text[best_end..len.min(best_end + n)].to_vec(), best_len)
}

/// Compact outgoing transition table for a Suffix Automaton state.
/// Most states have 1–2 outgoing edges; high-degree states promote to a hash map.
#[derive(Clone)]
enum SamTrans {
    Small(Vec<(u32, u32)>),
    Map(std::collections::HashMap<u32, u32>),
}

impl Default for SamTrans {
    fn default() -> Self {
        Self::Small(Vec::new())
    }
}

impl SamTrans {
    #[inline]
    fn get(&self, tok: u32) -> Option<u32> {
        match self {
            Self::Small(v) => v.iter().find(|&&(k, _)| k == tok).map(|&(_, s)| s),
            Self::Map(m) => m.get(&tok).copied(),
        }
    }

    #[inline]
    fn insert(&mut self, tok: u32, dst: u32) {
        match self {
            Self::Small(v) => {
                if let Some(entry) = v.iter_mut().find(|(k, _)| *k == tok) {
                    entry.1 = dst;
                    return;
                }
                if v.len() < 12 {
                    v.push((tok, dst));
                    return;
                }
                let mut m = std::collections::HashMap::with_capacity(v.len() * 2);
                for &(k, s) in v.iter() {
                    m.insert(k, s);
                }
                m.insert(tok, dst);
                *self = Self::Map(m);
            }
            Self::Map(m) => {
                m.insert(tok, dst);
            }
        }
    }
}

#[derive(Clone)]
struct SamState {
    len: u32,
    link: u32, // u32::MAX for root
    /// Exact total number of occurrences of substrings in this equivalence class inside
    /// committed `tokens` (strictly within-prompt, zero cross-prompt state).
    occ: u32,
    /// Up to 4 most recent 1-indexed end positions of substrings in this equivalence class
    /// (`ends[0]` is most recent; 0 = unused). Enables top-2/3 distinct continuations per suffix.
    ends: [u32; 4],
    trans: SamTrans,
}

/// Incremental Suffix Automaton over committed tokens (`prompt + output`).
///
/// - O(1) amortized extension per committed token.
/// - Zero eviction across the entire context window and unlimited match length.
/// - Exact rollback/rebuild when `history` is truncated or replaced.
/// - O(1) incremental state stepping (`step_state`) for querying every node of a draft tree.
/// - Tracks exact occurrence counts (`occ`) and up to 4 recent occurrences per state for
///   continuation-frequency prior re-weighting and multi-continuation branching.
struct SamLookup {
    states: Vec<SamState>,
    last: u32,
    tokens: Vec<u32>,
}

impl Default for SamLookup {
    fn default() -> Self {
        Self::new()
    }
}

impl SamLookup {
    fn new() -> Self {
        Self {
            states: vec![SamState {
                len: 0,
                link: u32::MAX,
                occ: 0,
                ends: [0; 4],
                trans: SamTrans::default(),
            }],
            last: 0,
            tokens: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.states.clear();
        self.states.push(SamState {
            len: 0,
            link: u32::MAX,
            occ: 0,
            ends: [0; 4],
            trans: SamTrans::default(),
        });
        self.last = 0;
        self.tokens.clear();
    }

    fn extend(&mut self, tok: u32) {
        self.tokens.push(tok);
        let end = self.tokens.len() as u32;
        let cur = self.states.len() as u32;
        self.states.push(SamState {
            len: end,
            link: 0,
            occ: 1,
            ends: [end, 0, 0, 0],
            trans: SamTrans::default(),
        });

        let mut p = self.last;
        while p != u32::MAX && self.states[p as usize].trans.get(tok).is_none() {
            self.states[p as usize].trans.insert(tok, cur);
            p = self.states[p as usize].link;
        }
        if p == u32::MAX {
            self.states[cur as usize].link = 0;
        } else {
            let q = self.states[p as usize].trans.get(tok).unwrap();
            if self.states[p as usize].len + 1 == self.states[q as usize].len {
                self.states[cur as usize].link = q;
            } else {
                let clone = self.states.len() as u32;
                let cloned = SamState {
                    len: self.states[p as usize].len + 1,
                    link: self.states[q as usize].link,
                    occ: self.states[q as usize].occ,
                    ends: self.states[q as usize].ends,
                    trans: self.states[q as usize].trans.clone(),
                };
                self.states.push(cloned);
                while p != u32::MAX && self.states[p as usize].trans.get(tok) == Some(q) {
                    self.states[p as usize].trans.insert(tok, clone);
                    p = self.states[p as usize].link;
                }
                self.states[q as usize].link = clone;
                self.states[cur as usize].link = clone;
            }
        }
        self.last = cur;

        // Maintain exact occurrence counts and 4 most-recent end positions on every suffix-link
        // ancestor of `cur`.
        let mut u = self.states[cur as usize].link;
        while u != u32::MAX {
            let st = &mut self.states[u as usize];
            if st.ends[0] == end {
                break;
            }
            st.occ = st.occ.saturating_add(1);
            st.ends.rotate_right(1);
            st.ends[0] = end;
            u = st.link;
        }
    }

    /// Synchronizes the automaton with `history`. Extends incrementally when `history` grows
    /// monotonically; rebuilds cleanly if `history` was truncated or replaced.
    fn update(&mut self, history: &[u32]) {
        let cur_len = self.tokens.len();
        if history.len() < cur_len || history[..cur_len] != self.tokens[..] {
            self.clear();
            for &t in history {
                self.extend(t);
            }
            return;
        }
        for &t in &history[cur_len..] {
            self.extend(t);
        }
    }

    /// Advances `(state, matched)` by one token `tok` along the committed SAM.
    #[inline]
    fn step_state(&self, mut state: u32, mut matched: u32, tok: u32) -> (u32, u32) {
        while state != 0 && self.states[state as usize].trans.get(tok).is_none() {
            state = self.states[state as usize].link;
            matched = self.states[state as usize].len;
        }
        if let Some(nxt) = self.states[state as usize].trans.get(tok) {
            (nxt, matched + 1)
        } else {
            (0, 0)
        }
    }

    /// Starting from the end of committed `history`, steps by `anchor`.
    #[inline]
    fn step_from_end(&self, anchor: u32) -> (u32, u32) {
        let start_len = self.tokens.len() as u32;
        self.step_state(self.last, start_len, anchor)
    }

    /// Queries exact within-prompt continuation statistics for appending `tok` after the
    /// current SAM state `(state, matched)`:
    /// Returns `(m_ctx, next_occ, ctx_occ)` where:
    /// - `m_ctx`: length of the longest matched context suffix that was followed by `tok`
    ///   earlier in committed `tokens` (`0` if `tok` never followed even the preceding token).
    /// - `next_occ`: exact number of times `(matched_context ++ [tok])` occurred in `tokens`.
    /// - `ctx_occ`: exact number of times `matched_context` occurred before a successor token
    ///   in `tokens` (`next_occ <= ctx_occ`).
    #[inline]
    fn context_match(&self, mut state: u32, mut matched: u32, tok: u32) -> (usize, u32, u32) {
        while state != 0 && self.states[state as usize].trans.get(tok).is_none() {
            state = self.states[state as usize].link;
            matched = self.states[state as usize].len;
        }
        if state == 0 || matched == 0 {
            return (0, 0, 0);
        }
        if let Some(nxt) = self.states[state as usize].trans.get(tok) {
            let next_occ = self.states[nxt as usize].occ;
            let st = &self.states[state as usize];
            // Exclude a trailing occurrence ending at `self.tokens.len()` (which has no
            // committed successor yet) so `next_occ / ctx_occ` is an exact conditional rate.
            let has_trailing = st.ends[0] as usize == self.tokens.len();
            let ctx_occ = st.occ.saturating_sub(u32::from(has_trailing)).max(next_occ);
            (matched as usize, next_occ, ctx_occ)
        } else {
            (0, 0, 0)
        }
    }

    /// Returns `(end_pos, match_len)` of the most recent occurrence in committed `history`
    /// strictly before `total_len`, walking suffix links if `state` only occurred at `total_len`.
    #[inline]
    fn earlier_match(&self, mut state: u32, mut matched: u32, total_len: usize) -> Option<(usize, usize)> {
        while state != 0 {
            let st = &self.states[state as usize];
            for &e in &st.ends {
                if e == 0 {
                    break;
                }
                if (e as usize) < total_len && matched > 0 {
                    return Some((e as usize, matched as usize));
                }
            }
            state = st.link;
            matched = if state != u32::MAX { self.states[state as usize].len } else { 0 };
        }
        None
    }

    /// Collects up to `max_cands` (<= 3) earlier occurrences in committed `history` strictly
    /// before `total_len` with **distinct** next continuation tokens, ordered by
    /// `(match_len desc, recency desc)`. Walks suffix links down to `min_link_match` when a
    /// long match has fewer than `max_cands` distinct continuations.
    fn earlier_matches_distinct(
        &self,
        mut state: u32,
        mut matched: u32,
        total_len: usize,
        min_link_match: usize,
        max_cands: usize,
        mut resolve_tok: impl FnMut(usize) -> Option<u32>,
        out: &mut [(usize, usize, u32); 3],
    ) -> usize {
        let cap = max_cands.min(3);
        let mut count = 0usize;
        while state != 0 && count < cap {
            if count > 0 && (matched as usize) < min_link_match {
                break;
            }
            let st = &self.states[state as usize];
            if matched > 0 {
                for &e in &st.ends {
                    if e == 0 {
                        break;
                    }
                    let end = e as usize;
                    if end >= total_len {
                        continue;
                    }
                    let Some(tok) = resolve_tok(end) else { continue };
                    if out[..count].iter().any(|&(_, _, prev_tok)| prev_tok == tok) {
                        continue;
                    }
                    out[count] = (end, matched as usize, tok);
                    count += 1;
                    if count >= cap {
                        break;
                    }
                }
            }
            state = st.link;
            matched = if state != u32::MAX { self.states[state as usize].len } else { 0 };
        }
        count
    }

    /// Longest earlier occurrence of a suffix of `history ++ tail`, breaking length ties by
    /// recency. Returns `(continuation[..<=cap], match_len)`.
    fn query(&self, history: &[u32], tail: &[u32], min_match: usize, cap: usize) -> (Vec<u32>, usize) {
        let h_len = history.len();
        let len = h_len + tail.len();
        if len <= 1 || cap == 0 {
            return (Vec::new(), 0);
        }
        let at = |i: usize| {
            if i < h_len {
                history[i]
            } else {
                tail[i - h_len]
            }
        };

        // 1) Best match ending inside committed `history` via O(|tail|) SAM walk.
        let mut best_len = 0usize;
        let mut best_end = 0usize;
        if self.tokens.len() == h_len {
            let mut st = self.last;
            let mut m = h_len as u32;
            for &tok in tail {
                (st, m) = self.step_state(st, m, tok);
            }
            if let Some((end, mlen)) = self.earlier_match(st, m, len) {
                best_len = mlen;
                best_end = end;
            }
        } else {
            return lookup_continuation(&[history, tail].concat(), min_match, cap);
        }

        // 2) Check matches ending inside the short speculative `tail` (more recent on ties).
        if tail.len() > 1 {
            let last_tok = at(len - 1);
            for end in (h_len + 1..len).rev() {
                if at(end - 1) != last_tok {
                    continue;
                }
                let mut l = 1usize;
                while l < end && at(end - 1 - l) == at(len - 1 - l) {
                    l += 1;
                }
                if l > best_len || (l == best_len && end > best_end) {
                    best_len = l;
                    best_end = end;
                }
            }
        }

        if best_len < min_match.max(1) {
            return (Vec::new(), best_len);
        }
        ((best_end..len.min(best_end + cap)).map(at).collect(), best_len)
    }
}

/// Effective cold/warm anchor match threshold for bypassing DFlash-2 with a verbatim lookup pass.
///
/// - When `LOOPY_GLIMMER_SKIP_DRAFT_MIN_MATCH` is explicitly set (`explicit_override = true`),
///   it overrides `HYBRID_COPY_TREE`'s cold floor of `16` so aggressive cold thresholds (`8|10|12`)
///   can be cleanly swept.
/// - When `skip_warm_ema > 0.0` and `ema >= skip_warm_ema` (copy-heavy prompts such as CanItEdit
///   and CNN/DailyMail, unlike MT-Bench prose where `ema < 0.25`), cold skips drop to
///   `base_skip_min.min(8)` immediately instead of waiting for 16 matched tokens.
#[inline]
fn effective_skip_min(
    base_skip_min: usize,
    explicit_override: bool,
    hybrid_copy_tree: bool,
    tree_enabled: bool,
    lookup_level: usize,
    ema: f32,
    skip_warm_ema: f32,
) -> usize {
    if base_skip_min == 0 {
        return 0;
    }
    if lookup_level > 0 {
        return base_skip_min;
    }
    if skip_warm_ema > 0.0 && ema >= skip_warm_ema {
        return base_skip_min.min(8);
    }
    if explicit_override {
        return base_skip_min;
    }
    if hybrid_copy_tree && tree_enabled {
        base_skip_min.max(16)
    } else {
        base_skip_min
    }
}

/// Cold-skip ramp decision for bypassing DFlash-2 when a strong suffix match exists at the anchor,
/// allowing an explicit minimum verbatim proposal length (`min_proposal_len`, default `n_draft`).
///
/// Cold (`lookup_level == 0`) probes cheaply (`cold_cap`, default 47 -> T048 pass) on moderate
/// matches (`skip_min <= matched < 16`) instead of jumping to T128, while very long verbatim
/// matches (`matched >= 16`) or warm verified copy streaks (`lookup_level >= 1`) unlock `T128`
/// (`127`-token) passes. When `max_lookup_level >= 4` (`LOOPY_GLIMMER_LOOKUP_MAX_256=1`), a
/// verified full `T128` verbatim copy (`lookup_level >= 4 && matched >= 12`) or warm `>= 64`-token
/// exact streak (`lookup_level >= 2 && matched >= 64`) unlocks `T256` (`255`-token) passes.
#[allow(clippy::too_many_arguments)]
fn skip_draft_limit_with_min_len(
    matched: usize,
    proposal_len: usize,
    lookup_level: usize,
    strong_level: usize,
    max_lookup_level: usize,
    skip_min: usize,
    cold_cap: usize,
    n_draft: usize,
    min_proposal_len: usize,
    cooldown: bool,
) -> Option<usize> {
    let min_len = min_proposal_len.max(1);
    if cooldown || skip_min == 0 || proposal_len < min_len {
        return None;
    }
    let cap_128 = n_draft + LOOKUP_STEPS[lookup_level.max(strong_level).min(3).min(max_lookup_level)];
    if lookup_level == 0 {
        if matched < skip_min || cold_cap < min_len {
            return None;
        }
        let probe = if matched >= 16.max(skip_min + 4) {
            cap_128
        } else {
            cold_cap
        };
        return Some(probe.min(proposal_len));
    }
    let warm_min = if lookup_level >= 2 { 6 } else { 8 };
    if matched < warm_min {
        return None;
    }
    let cap = if max_lookup_level >= 4
        && ((lookup_level >= 4 && matched >= skip_min.min(12))
            || (lookup_level >= 2 && matched >= 64))
    {
        n_draft + LOOKUP_STEPS[4]
    } else {
        cap_128
    };
    Some(cap.min(proposal_len))
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn skip_draft_limit(
    matched: usize,
    proposal_len: usize,
    lookup_level: usize,
    strong_level: usize,
    max_lookup_level: usize,
    skip_min: usize,
    cold_cap: usize,
    n_draft: usize,
    cooldown: bool,
) -> Option<usize> {
    skip_draft_limit_with_min_len(
        matched,
        proposal_len,
        lookup_level,
        strong_level,
        max_lookup_level,
        skip_min,
        cold_cap,
        n_draft,
        n_draft,
        cooldown,
    )
}

/// Resolves `(max_lookup_level, lookup_cap)` respecting `lookup == 0` (lookup disabled).
#[inline]
fn effective_lookup_limits(lookup: usize, want_max_256: bool, max_tok: usize) -> (usize, usize) {
    let max_256 = lookup > 0 && want_max_256 && max_tok >= 256;
    let max_level = if max_256 { LOOKUP_STEPS.len() - 1 } else { (LOOKUP_STEPS.len() - 1).min(3) };
    let cap = if max_256 { lookup.max(240) } else { lookup };
    (max_level, cap)
}

/// Promotes `lookup_level` after a 100%-accepted lookup skip or linear extension.
/// Only a fully verified `T128` pass (`used >= 3`) may unlock `T256` (`level == 4`); shorter
/// cold probes (`T048`/`T064`, `used <= 2`) cap at `T128` (`level == 3`).
#[inline]
fn promote_lookup_level(used: usize, lookup_level: usize, ramp: usize, max_lookup_level: usize) -> usize {
    let cap = if used >= 3 { max_lookup_level } else { max_lookup_level.min(3) };
    (used.max(lookup_level) + ramp).min(cap)
}

/// Legacy graft helper retained for unit tests.
#[cfg(test)]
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

/// Target verify latency curve across seven tree-pass size buckets:
/// `[<=16, <=24, <=32, <=48, <=64, <=96, <=128]` tokens (anchor included).
#[derive(Clone, Copy, Debug)]
struct TreeLatencyCurve {
    ms: [f32; 7],
}

impl TreeLatencyCurve {
    /// Measured RTX 5090 v3 baseline latency curve (`LOOPY_GLIMMER_TREE_LAT_MS=v3`).
    const V3_DEFAULT: Self = Self { ms: [10.89, 11.76, 12.11, 15.34, 17.34, 22.50, 27.90] };
    /// Measured Wave 4.5 RTX 5090 latency curve (`LOOPY_GLIMMER_TREE_LAT_MS=w45`).
    const DEFAULT_5090: Self = Self { ms: [10.66, 11.07, 11.48, 13.60, 16.03, 19.71, 23.40] };
    /// Wave 5 target RTX 5090 latency curve (FlashDecoding + flattened GEMMs: R032 < 10ms,
    /// R048/R064 = 11.0/12.2ms -> unlocks `k=47/63` automatically; `LOOPY_GLIMMER_TREE_LAT_MS=w5`).
    const W5_5090: Self = Self { ms: [9.20, 9.50, 9.80, 11.00, 12.20, 14.60, 17.00] };
    /// Aggressive Wave 5 flattened R048/R064/R096 preset (`LOOPY_GLIMMER_TREE_LAT_MS=w5_flat`).
    const W5_FLAT_5090: Self = Self { ms: [8.90, 9.15, 9.40, 10.30, 11.20, 13.00, 14.80] };
    /// Ultra-flat R048/R064/R096 curve preset (`LOOPY_GLIMMER_TREE_LAT_MS=flat`).
    const FLAT_5090: Self = Self { ms: [9.50, 9.70, 9.90, 10.30, 10.60, 11.80, 13.00] };

    fn from_env() -> Self {
        match std::env::var("LOOPY_GLIMMER_TREE_LAT_MS") {
            Ok(raw) => Self::parse(&raw),
            Err(_) => Self::DEFAULT_5090,
        }
    }

    fn parse(raw: &str) -> Self {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("flat") {
            return Self::FLAT_5090;
        }
        if trimmed.eq_ignore_ascii_case("w5_flat") || trimmed.eq_ignore_ascii_case("w5-flat") {
            return Self::W5_FLAT_5090;
        }
        if trimmed.eq_ignore_ascii_case("w5") {
            return Self::W5_5090;
        }
        if trimmed.eq_ignore_ascii_case("w45") || trimmed.eq_ignore_ascii_case("w4.5") {
            return Self::DEFAULT_5090;
        }
        if trimmed.eq_ignore_ascii_case("v3") {
            return Self::V3_DEFAULT;
        }
        let vals: Vec<f32> = trimmed
            .split(',')
            .filter_map(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .collect();
        if vals.len() == 7 {
            Self { ms: [vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6]] }
        } else if vals.len() == 5 {
            // Backward-compatible 5-bucket input (`t16,t24,t32,t48,t64`): extrapolate R096/R128 smoothly.
            let slope = (vals[4] - vals[3]).max(0.5);
            Self { ms: [vals[0], vals[1], vals[2], vals[3], vals[4], vals[4] + 1.5 * slope, vals[4] + 3.0 * slope] }
        } else {
            Self::DEFAULT_5090
        }
    }

    #[inline]
    fn target_ms(&self, pass_tok: usize) -> f32 {
        if pass_tok <= 16 {
            self.ms[0]
        } else if pass_tok <= 24 {
            self.ms[1]
        } else if pass_tok <= 32 {
            self.ms[2]
        } else if pass_tok <= 48 {
            self.ms[3]
        } else if pass_tok <= 64 {
            self.ms[4]
        } else if pass_tok <= 96 {
            self.ms[5]
        } else {
            self.ms[6]
        }
    }
}

/// Calibration parameters for DFlash-2 lattice log-probabilities and within-prompt context priors.
#[derive(Clone, Copy, Debug)]
struct TreeCalibration {
    temp: f32,
    /// Optional temperature override specifically for depth-0 (`!is_secondary && slot == 0`, where
    /// `12-19%` of MT-Bench prose steps reject at `acc == 0`); `0.0` disables and falls back to
    /// `shallow_temp` / `temp` (`LOOPY_GLIMMER_DEPTH0_TEMP`).
    depth0_temp: f32,
    /// Optional temperature override for shallow slots (`slot <= 2`, where ~62% of MT-Bench steps
    /// reject); `0.0` disables and uses `temp`. Default `1.35` (verified Wave 5.4 winner on 5090).
    shallow_temp: f32,
    /// Entropy-aware temperature slope: `eff_temp = base_temp + entropy_temp * H(slot)`, where `H`
    /// is raw candidate softmax entropy in nats (`0` on confident code/math -> untouched, `1.5..2.2`
    /// on uncertain MT-Bench prose -> widens depths `0..3`).
    entropy_temp: f32,
    /// Empirical log-rank decay bias (`-rank_decay * ln(1 + rank)` applied before sibling softmax;
    /// negative widens rank 1..15 relative to rank 0, positive sharpens).
    rank_decay: f32,
    /// Multiplicative non-top-1 probability boost (`LOOPY_GLIMMER_RANK_SCALE`, default `1.0`):
    /// adds `ln(rank_scale)` to every `rank >= 1` candidate before sibling softmax normalization,
    /// preserving `sum p_i == 1.0` while correcting DFlash-2 rank-0 overconfidence on prose.
    rank_scale: f32,
    /// Pure heap-priority depth decay (`rank_score = logp - shape_decay * depth`) that shifts
    /// tree capacity toward shallow depths `0..3` WITHOUT deflating `logps` for `adaptive_tree_cut`.
    /// Default `0.15` (verified Wave 5.4 winner on 5090; `0.0` disables).
    shape_decay: f32,
    depth_penalty: f32,
    slot_decay: f32,
    lse_weight: f32,
    /// Within-prompt `SamLookup` n-gram continuation-frequency logit prior weight
    /// (`LOOPY_GLIMMER_CONTEXT_PRIOR`; `0.0` disables, strictly zero cross-prompt state).
    context_prior: f32,
    /// Shortest matched context suffix length (`m_ctx`) eligible for `context_prior` (default `2`).
    context_prior_min_m: usize,
}

impl TreeCalibration {
    const fn uncalibrated() -> Self {
        Self {
            temp: 1.0,
            depth0_temp: 0.0,
            shallow_temp: 0.0,
            entropy_temp: 0.0,
            rank_decay: 0.0,
            rank_scale: 1.0,
            shape_decay: 0.0,
            depth_penalty: 0.0,
            slot_decay: 0.0,
            lse_weight: 0.0,
            context_prior: 0.0,
            context_prior_min_m: 2,
        }
    }

    fn from_env() -> Self {
        let raw_depth0 = tuning("LOOPY_GLIMMER_DEPTH0_TEMP", 0.0);
        let raw_shallow = tuning("LOOPY_GLIMMER_TREE_SHALLOW_TEMP", 1.35);
        Self {
            // Avoid double-penalizing alongside `lse_topM` tail mass (v4.1 eval showed
            // temp=0.85 + depth_penalty=0.08 + lse_weight=1.0 shrank pass_tok 33.1 -> 24.5;
            // Wave 3 audit showed 0.20 still mildly shrank R032 -> R024 on prose, so default 0.05).
            temp: tuning("LOOPY_GLIMMER_TREE_TEMP", 1.0).clamp(0.05, 10.0),
            depth0_temp: if raw_depth0 > 0.0 { raw_depth0.clamp(0.05, 10.0) } else { 0.0 },
            shallow_temp: if raw_shallow > 0.0 { raw_shallow.clamp(0.05, 10.0) } else { 0.0 },
            entropy_temp: tuning("LOOPY_GLIMMER_TREE_ENTROPY_TEMP", 0.0).clamp(-1.0, 2.0),
            rank_decay: tuning("LOOPY_GLIMMER_TREE_RANK_DECAY", 0.0).clamp(-2.0, 2.0),
            rank_scale: tuning("LOOPY_GLIMMER_RANK_SCALE", 1.0).clamp(0.1, 4.0),
            shape_decay: tuning("LOOPY_GLIMMER_TREE_SHAPE_DECAY", 0.15).clamp(0.0, 1.0),
            depth_penalty: tuning("LOOPY_GLIMMER_TREE_DEPTH_PENALTY", 0.0).max(0.0),
            slot_decay: tuning("LOOPY_GLIMMER_TREE_SLOT_DECAY", 0.0).max(0.0),
            lse_weight: tuning("LOOPY_GLIMMER_TREE_LSE_WEIGHT", 0.05).clamp(0.0, 2.0),
            context_prior: tuning("LOOPY_GLIMMER_CONTEXT_PRIOR", 0.0).clamp(0.0, 4.0),
            context_prior_min_m: (tuning("LOOPY_GLIMMER_CONTEXT_PRIOR_MIN_M", 2.0) as usize).max(1),
        }
    }
}

/// Within-prompt n-gram continuation prior bonus (in logit units) for a DFlash-2 candidate
/// that appeared after the exact same `m_ctx`-token suffix earlier in the current prompt/output.
///
/// Uses Laplace-smoothed conditional continuation probability `next_occ / (ctx_occ + alpha)`
/// weighted by matched suffix length `m_ctx` and bounded log-occurrence confidence so noisy
/// stopword bigrams receive ~0 boost while repeated in-context phrases (`m_ctx >= 2`, or
/// high-exclusivity `m_ctx == 1`) receive a clean logit lift before sibling softmax normalization.
#[inline]
fn context_prior_bonus(m_ctx: usize, next_occ: u32, ctx_occ: u32, weight: f32, min_m: usize) -> f32 {
    if weight <= 0.0 || m_ctx < min_m.max(1) || next_occ == 0 {
        return 0.0;
    }
    let (len_scale, alpha) = match m_ctx {
        1 => {
            // Filter out noisy single-hit stopword bigrams (`1 / 40`) when `min_m == 1`.
            if next_occ < 2 && ctx_occ > 2 {
                return 0.0;
            }
            (0.35f32, 2.0f32)
        }
        2 => (0.75f32, 0.75f32),
        3 => (1.15f32, 0.50f32),
        4..=5 => (1.50f32, 0.35f32),
        _ => (1.80f32, 0.25f32),
    };
    let p_cond = (next_occ as f32) / (ctx_occ.max(next_occ) as f32 + alpha);
    let freq_mult = (1.0 + 0.22 * (next_occ as f32).ln().max(0.0)).min(1.45);
    (weight * len_scale * p_cond * freq_mult).min(2.5)
}

/// Configuration for unified probability-ranked multi-branch SAM tree-leaf grafting.
#[derive(Clone, Copy, Debug)]
struct UnifiedGraftConfig {
    enabled: bool,
    min_match: usize,
    max_ext: usize,
    max_branches: usize,
    max_multi_cands: usize,
    prob_scale: f32,
    allow_bigram_topk: bool,
    /// Multi-branch `SamLookup` (`LOOPY_GLIMMER_MULTI_COPY=1`): allows top-2/3 distinct
    /// continuations to branch in parallel on `m >= 4` matches even when `ema < 0.45`.
    multi_copy: bool,
    /// Leaf copy-splicing (`LOOPY_GLIMMER_LEAF_COPY=1`): unlocks top-k-confirmed `m == 3`
    /// leaf splicing regardless of `ema`, raises branch budget, and avoids burning branch slots
    /// on edges already present in DFlash-2's `top_k` so rank-2/3 leaves at depths 1..6 splice too.
    leaf_copy: bool,
    /// Hybrid copy-tree calibration (`LOOPY_GLIMMER_HYBRID_COPY_TREE=1`): preserves shallow
    /// DFlash-2 recovery branches on uncertain copies and avoids over-decaying strong (`m >= 8`)
    /// verbatim copy spines inside the hybrid tree.
    hybrid_copy_tree: bool,
}

impl UnifiedGraftConfig {
    const fn disabled() -> Self {
        Self {
            enabled: false,
            min_match: 4,
            max_ext: 0,
            max_branches: 0,
            max_multi_cands: 1,
            prob_scale: 1.0,
            allow_bigram_topk: false,
            multi_copy: false,
            leaf_copy: false,
            hybrid_copy_tree: false,
        }
    }

    fn from_env(lookup_enabled: bool) -> Self {
        let max_multi_cands = match std::env::var("LOOPY_GLIMMER_GRAFT_MULTI") {
            Ok(v) => match v.trim() {
                "0" | "false" | "off" => 1,
                "1" | "true" | "on" => 3,
                s => s.parse::<usize>().unwrap_or(3).clamp(1, 3),
            },
            Err(_) => 3,
        };
        let multi_copy = env_flag("LOOPY_GLIMMER_MULTI_COPY", true);
        let leaf_copy = env_flag("LOOPY_GLIMMER_LEAF_COPY", true);
        let hybrid_copy_tree = env_flag("LOOPY_GLIMMER_HYBRID_COPY_TREE", true);
        let default_branches = if leaf_copy { 12.0 } else { 6.0 };
        let default_ext = if hybrid_copy_tree { 24.0 } else { 16.0 };
        Self {
            enabled: lookup_enabled && env_flag("LOOPY_GLIMMER_UNIFIED_GRAFT", true),
            // Default to m>=4 (blocking noisy 2-grams & unconfirmed 3-grams) with calibrated
            // prob_scale=0.70 so lookup recovers genuine copy grafts without evicting shallow prose.
            min_match: (tuning("LOOPY_GLIMMER_GRAFT_MIN_MATCH", 4.0) as usize).max(2),
            max_ext: (tuning("LOOPY_GLIMMER_GRAFT_LEN", default_ext) as usize).min(GLM_TREE_DEPTH - 1),
            max_branches: (tuning("LOOPY_GLIMMER_GRAFT_BRANCHES", default_branches) as usize).min(32),
            max_multi_cands: if multi_copy { max_multi_cands.max(3) } else { max_multi_cands },
            prob_scale: tuning("LOOPY_GLIMMER_GRAFT_SCALE", 0.70).clamp(0.1, 2.0),
            allow_bigram_topk: env_flag("LOOPY_GLIMMER_GRAFT_BIGRAM", false),
            multi_copy,
            leaf_copy,
            hybrid_copy_tree,
        }
    }
}

/// Pure eligibility gate for tree-preserving 2-block DFlash-2 chaining (`DepthEndLeaf`).
/// Requires strictly enough tree budget (`max_budget >= n_block + 4`) and depth (`max_depth > n_block`)
/// so `fixed_t15` / tight budgets never waste a secondary `dfl.chain` call with zero room for Block 2.
#[allow(clippy::too_many_arguments)]
#[inline]
fn can_chain_tree_step(
    chain_tree_p: f32,
    path_p: f32,
    n_block: usize,
    spine_len: usize,
    n_draft: usize,
    max_depth: usize,
    max_budget: usize,
    committed_len: usize,
    ctx_len: usize,
) -> bool {
    chain_tree_p > 0.0
        && path_p >= chain_tree_p
        && n_block == n_draft
        && spine_len == n_draft
        && n_draft > 0
        && max_depth > n_block
        && max_budget >= n_block + 4
        && committed_len + 2 * (n_block + 1) - 1 <= ctx_len + GLM_MAX_BLOCK
}

fn adaptive_tree_cut_damped(
    logps: &[f32],
    parents: Option<&[u8]>,
    room: usize,
    draft_ms: f32,
    lat: TreeLatencyCurve,
    min_k: usize,
    tail_scale: f32,
    corr_decay: f32,
) -> usize {
    let limit = logps.len().min(room);
    let floor_k = min_k.max(15).min(limit);
    if limit <= floor_k {
        return limit;
    }
    let ts = tail_scale.clamp(0.05, 2.0);
    let cd = corr_decay.clamp(0.0, 1.0);
    // Compute exact per-node tree depth (`1..=GLM_TREE_DEPTH-1`) when `corr_decay > 0.0` so
    // `adaptive_tree_cut` accounts for cumulative parallel-draft conditional correlation across
    // ALL depths `0..15` (and all pass buckets `R016..R064`), not just tail nodes `i >= 31`.
    let mut depth_of = [0u8; 128];
    let use_depth = cd > 0.0 && parents.is_some_and(|p| p.len() >= limit);
    if use_depth {
        let pars = parents.unwrap();
        let n = limit.min(depth_of.len() - 1);
        for i in 0..n {
            let p = (pars[i] as usize).min(i);
            depth_of[i + 1] = depth_of[p].saturating_add(1);
        }
    }
    let cands = [15usize, 23, 31, 47, 63, 95, 127];
    let mut best_k = floor_k;
    let mut best_rate = 0.0f32;
    for &raw_k in &cands {
        let k = raw_k.min(limit);
        if k < floor_k {
            continue;
        }
        let mut expected = 1.0f32;
        for i in 0..k {
            let d_pen = if use_depth && i + 1 < depth_of.len() {
                cd * (depth_of[i + 1] as f32)
            } else {
                0.0
            };
            let w = if i >= 31 { ts } else { 1.0 };
            expected += w * (logps[i] - d_pen).exp();
        }
        let rate = expected / (draft_ms + lat.target_ms(k + 1));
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

#[cfg(test)]
fn adaptive_tree_cut_with_min(
    logps: &[f32],
    room: usize,
    draft_ms: f32,
    lat: TreeLatencyCurve,
    min_k: usize,
) -> usize {
    adaptive_tree_cut_damped(logps, None, room, draft_ms, lat, min_k, 1.0, 0.0)
}

#[cfg(test)]
fn adaptive_tree_cut(logps: &[f32], room: usize, draft_ms: f32, lat: TreeLatencyCurve) -> usize {
    adaptive_tree_cut_with_min(logps, room, draft_ms, lat, 15)
}

#[derive(Clone, Copy)]
enum HeapKind {
    /// DFlash-2 primary lattice candidate at `(slot, cand_idx)`.
    Draft { slot: u8, cand_idx: u8 },
    /// Secondary DFlash-2 lattice candidate (depth-1 fork conditional draft or depth-15 chained block).
    Secondary { slot: u8, cand_idx: u8 },
    /// SAM suffix continuation token `tok` whose next continuation index in `history ++ path`
    /// is `src_pos`, with remaining extension budget `rem` and match length `match_len`.
    Lookup { tok: u32, src_pos: u32, match_len: u16, rem: u8, offset: u8 },
}

/// Attachment point for a secondary DFlash-2 lattice merged inside `build_hybrid_tree_with_secondary`.
#[derive(Clone, Copy, Debug)]
enum SecondaryAttach {
    /// Conditioned continuation for a depth-1 fork token (`par == 0 && tok == fork_tok`).
    /// Replaces Block 1's unconditioned `slot = 1..` subtree under `fork_tok` with the
    /// fork-conditioned lattice (`slot2 = 0..n_slots2`).
    Depth1Fork { fork_tok: u32 },
    /// Tree-preserving 2-block chaining: attaches Block 2's lattice (`slot2 = 0..n_slots2`)
    /// onto Block 1's depth-`spine_len` greedy leaf (exact match along `spine_tokens[..spine_len]`)
    /// while preserving all of Block 1's tree branches at depths `1..=spine_len`.
    /// `attach_logp_bias <= 0.0` discounts Block 2 (conditioned on predicted hidden states)
    /// so it never evicts high-value Block-1 depth `1..14` alternatives or SAM grafts.
    DepthEndLeaf { spine_tokens: [u32; GLM_MAX_BLOCK], spine_len: usize, attach_logp_bias: f32 },
}

/// Optional secondary DFlash-2 lattice merged directly into the primary `BinaryHeap`.
#[derive(Clone, Copy)]
struct SecondaryLattice<'a> {
    attach: SecondaryAttach,
    cand: &'a [u32],
    scores: &'a [f32],
    top_k: usize,
    n_slots: usize,
    lse_top_m: Option<&'a [f32]>,
}

/// Checks Block 1's depth-1 candidate distribution (slot 0, pred 0) for a high-entropy
/// 2-way fork where `p(top1) < max_p1 && p(top2) >= min_p2`. Returns `Some(top2_token)` when
/// conditional fork drafting is worthwhile, or `None` otherwise.
fn select_depth1_fork(
    cand: &[u32],
    scores: &[f32],
    top_k: usize,
    max_p1: f32,
    min_p2: f32,
) -> Option<u32> {
    if top_k < 2 || cand.len() < top_k || scores.len() < top_k {
        return None;
    }
    let col = &scores[..top_k];
    let max_s = col.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max_s.is_finite() {
        return None;
    }
    let mut sum = 0.0f32;
    for &s in col {
        sum += (s - max_s).exp();
    }
    if !(sum > 0.0 && sum.is_finite()) {
        return None;
    }
    let mut best_i = 0usize;
    let mut best_s = f32::NEG_INFINITY;
    for (i, &s) in col.iter().enumerate() {
        if s > best_s {
            best_s = s;
            best_i = i;
        }
    }
    let top1_tok = cand[best_i];
    let p1 = (best_s - max_s).exp() / sum;
    if p1 >= max_p1 {
        return None;
    }
    let mut second_i = None;
    let mut second_s = f32::NEG_INFINITY;
    for (i, &s) in col.iter().enumerate() {
        if i != best_i && cand[i] != top1_tok && s > second_s {
            second_s = s;
            second_i = Some(i);
        }
    }
    let i2 = second_i?;
    let p2 = (second_s - max_s).exp() / sum;
    if p2 >= min_p2 {
        Some(cand[i2])
    } else {
        None
    }
}

#[derive(Clone, Copy)]
struct HeapEntry {
    /// Priority key used by the max-heap (`logp - shape_decay * depth`). Equal to `logp` when
    /// `shape_decay == 0.0`.
    rank: f32,
    /// Calibrated path log-probability stored for `adaptive_tree_cut`.
    logp: f32,
    seq: u32,
    par: u8,
    kind: HeapKind,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.rank.to_bits() == other.rank.to_bits() && self.seq == other.seq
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
        self.rank.total_cmp(&other.rank).then_with(|| other.seq.cmp(&self.seq))
    }
}

/// Calibrated empirical step log-probability for a SAM continuation token.
/// Monotonically negative (`p <= 0.96`) so parent nodes always pop before children.
/// When `preserve_verbatim` is enabled (`HYBRID_COPY_TREE` / `LEAF_COPY` / `MULTI_COPY`),
/// strong verbatim matches (`match_len >= 8`) and continuing copies (`offset >= 1 && match_len >= 6`)
/// avoid over-attenuation by low `ema` / `prob_scale` so long copy spines survive alongside
/// shallow DFlash-2 recovery branches inside hybrid trees.
#[inline]
fn lookup_step_logp(
    match_len: usize,
    offset: usize,
    topk_confirmed: bool,
    ema: f32,
    prob_scale: f32,
    preserve_verbatim: bool,
) -> f32 {
    let base_p: f32 = if offset == 0 {
        match match_len {
            0..=1 => 0.05,
            2 => if topk_confirmed { 0.52 } else { 0.15 },
            3 => if topk_confirmed { 0.66 } else { 0.42 },
            4..=5 => if topk_confirmed { 0.78 } else { 0.70 },
            6..=9 => if topk_confirmed { 0.86 } else { 0.82 },
            10..=15 => 0.90,
            _ => 0.94,
        }
    } else {
        // Conditional continuation rate once earlier tokens in the copied span matched.
        match match_len {
            0..=2 => 0.55,
            3 => 0.68,
            4..=5 => 0.78,
            6..=9 => 0.87,
            10..=15 => 0.92,
            _ => 0.95,
        }
    };
    let mut ema_factor = 0.65 + 0.35 * ema.clamp(0.0, 1.0);
    let mut eff_scale = prob_scale;
    if preserve_verbatim {
        if match_len >= 8 {
            ema_factor = ema_factor.max(0.90);
            eff_scale = eff_scale.max(0.92);
        } else if offset >= 1 && match_len >= 6 {
            ema_factor = ema_factor.max(0.85);
            eff_scale = eff_scale.max(0.88);
        }
    }
    let p = (base_p * ema_factor * eff_scale).clamp(1e-4, 0.96);
    p.ln()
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
    let (tokens, parent, _) = ranked_tree_scored(
        cand,
        scores,
        top_k,
        n_slots,
        budget,
        TreeCalibration::uncalibrated(),
        None,
    );
    (tokens, parent)
}

/// Calibrated DFlash-2 lattice tree builder.
///
/// Accepts optional per-slot `lse_top_m` (`log sum exp` over the drafter head's top-M candidates,
/// capturing out-of-top-k tail probability mass when wired to `loopy_glm_dfl_last_lse`). When
/// `None`, falls back cleanly to calibrated temperature + per-slot depth decay.
fn ranked_tree_scored(
    cand: &[u32],
    scores: &[f32],
    top_k: usize,
    n_slots: usize,
    budget: usize,
    cal: TreeCalibration,
    lse_top_m: Option<&[f32]>,
) -> (Vec<u32>, Vec<u8>, Vec<f32>) {
    let (tokens, parents, logps, _) = build_hybrid_tree(
        cand,
        scores,
        top_k,
        n_slots,
        budget,
        GLM_TREE_DEPTH - 1,
        cal,
        lse_top_m,
        None,
        &[],
        0,
        UnifiedGraftConfig::disabled(),
        0.5,
    );
    (tokens, parents, logps)
}

/// Resolves token at position `idx` inside `history ++ root_path(node)` without heap allocation.
#[inline]
fn path_token_at(history: &[u32], anchor: u32, tokens: &[u32], parents: &[u8], node: u8, idx: usize) -> Option<u32> {
    if idx < history.len() {
        return Some(history[idx]);
    }
    let rel = idx - history.len();
    if rel == 0 {
        return Some(anchor);
    }
    let mut buf = [0u32; GLM_TREE_DEPTH];
    let mut len = 0usize;
    let mut cur = node;
    while cur != 0 && len < GLM_TREE_DEPTH {
        buf[len] = tokens[cur as usize - 1];
        len += 1;
        cur = parents[cur as usize - 1];
    }
    if rel <= len {
        Some(buf[len - rel])
    } else {
        None
    }
}

/// Unified probability-ranked tree builder combining calibrated DFlash-2 lattice expansions with
/// multi-branch `SamLookup` grafting across root and top tree leaves (depths `0..n_slots`
/// extending up to `max_depth <= GLM_TREE_DEPTH - 1`).
///
/// Guarantees:
/// - Strict parent-before-child ordering (`parents[i] <= i`, 1-indexed node IDs, 0 = anchor).
/// - Strict depth bound (`depth <= max_depth <= GLM_TREE_DEPTH - 1`).
/// - Zero duplicate `(parent, token)` siblings (full edge sharing between DFlash-2 & SAM).
/// - Monotonically non-increasing `logps` for clean truncation by `adaptive_tree_cut`.
#[allow(clippy::too_many_arguments)]
fn build_hybrid_tree(
    cand: &[u32],
    scores: &[f32],
    top_k: usize,
    n_slots: usize,
    budget: usize,
    max_depth: usize,
    cal: TreeCalibration,
    lse_top_m: Option<&[f32]>,
    sam: Option<&SamLookup>,
    history: &[u32],
    anchor: u32,
    graft_cfg: UnifiedGraftConfig,
    ema: f32,
) -> (Vec<u32>, Vec<u8>, Vec<f32>, Vec<bool>) {
    build_hybrid_tree_with_secondary(
        cand,
        scores,
        top_k,
        n_slots,
        budget,
        max_depth,
        cal,
        lse_top_m,
        None,
        sam,
        history,
        anchor,
        graft_cfg,
        ema,
    )
}

/// Unified probability-ranked tree builder with optional `SecondaryLattice` merging
/// (`Depth1Fork` conditional fork drafting or `DepthEndLeaf` tree-preserving 2-block chaining).
#[allow(clippy::too_many_arguments)]
fn build_hybrid_tree_with_secondary(
    cand: &[u32],
    scores: &[f32],
    top_k: usize,
    n_slots: usize,
    budget: usize,
    max_depth: usize,
    cal: TreeCalibration,
    lse_top_m: Option<&[f32]>,
    secondary: Option<&SecondaryLattice<'_>>,
    sam: Option<&SamLookup>,
    history: &[u32],
    anchor: u32,
    graft_cfg: UnifiedGraftConfig,
    ema: f32,
) -> (Vec<u32>, Vec<u8>, Vec<f32>, Vec<bool>) {
    let budget = budget.min(GLM_MAX_TREE - 1);
    let max_depth = max_depth.min(GLM_TREE_DEPTH - 1);
    if budget == 0 || max_depth == 0 || top_k == 0 || n_slots == 0 {
        return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    }

    let mut tokens: Vec<u32> = Vec::with_capacity(budget);
    let mut parents: Vec<u8> = Vec::with_capacity(budget);
    let mut logps: Vec<f32> = Vec::with_capacity(budget);
    let mut is_lookup: Vec<bool> = Vec::with_capacity(budget);

    // Per-node metadata (index 0 = anchor root; index i = node i-1 in `tokens`).
    let mut depths: Vec<u8> = Vec::with_capacity(budget + 1);
    let mut dfl_expanded: Vec<bool> = Vec::with_capacity(budget + 1);
    let mut sec_expanded: Vec<bool> = Vec::with_capacity(budget + 1);
    let mut on_spine: Vec<bool> = Vec::with_capacity(budget + 1);
    let mut sam_states: Vec<(u32, u32)> = Vec::with_capacity(budget + 1);
    depths.push(0);
    dfl_expanded.push(true);
    sec_expanded.push(true);
    on_spine.push(true);

    let sam_usable = sam.is_some_and(|s| !history.is_empty() && s.tokens.len() == history.len());
    let sam_active = graft_cfg.enabled
        && graft_cfg.max_ext > 0
        && graft_cfg.max_branches > 0
        && sam_usable;
    let sam_track = sam_usable && (sam_active || cal.context_prior > 0.0);
    if sam_track {
        let s = sam.unwrap();
        sam_states.push(s.step_from_end(anchor));
    } else {
        sam_states.push((0, 0));
    }

    let mut heap = std::collections::BinaryHeap::<HeapEntry>::with_capacity((budget + 1) * top_k + 32);
    let mut next_seq = 0u32;
    let mut branches_sprouted = 0usize;

    let expand_lattice = |heap: &mut std::collections::BinaryHeap<HeapEntry>,
                          next_seq: &mut u32,
                          base_logp: f32,
                          node: u8,
                          node_depth: usize,
                          node_sam: (u32, u32),
                          slot: usize,
                          pred: usize,
                          lat_cand: &[u32],
                          lat_scores: &[f32],
                          lat_top_k: usize,
                          lat_n_slots: usize,
                          lat_lse: Option<&[f32]>,
                          is_secondary: bool| {
        if lat_top_k == 0 || lat_top_k > GLM_MAX_TOPK || slot >= lat_n_slots || node_depth + 1 > max_depth {
            return;
        }
        let at = slot * lat_top_k * lat_top_k + lat_top_k * pred;
        if at + lat_top_k > lat_scores.len() {
            return;
        }
        let col = &lat_scores[at..at + lat_top_k];
        let max = col.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let need_raw_stats = cal.lse_weight > 0.0 || cal.entropy_temp != 0.0;
        let (lse_raw, entropy) = if need_raw_stats {
            let mut sum_w = 0.0f32;
            let mut w_dot_d = 0.0f32;
            for &v in col {
                let d = v - max;
                let w = d.exp();
                sum_w += w;
                w_dot_d += w * d;
            }
            let lse_shift = sum_w.ln();
            let h = if sum_w > 0.0 && lse_shift.is_finite() {
                (lse_shift - w_dot_d / sum_w).max(0.0)
            } else {
                0.0
            };
            (max + lse_shift, h)
        } else {
            (0.0, 0.0)
        };
        let base_temp = if cal.depth0_temp > 0.0 && !is_secondary && slot == 0 {
            cal.depth0_temp
        } else if cal.shallow_temp > 0.0 && slot <= 2 {
            cal.shallow_temp
        } else {
            cal.temp
        };
        let eff_temp = if cal.entropy_temp != 0.0 {
            (base_temp + cal.entropy_temp * entropy).clamp(0.05, 10.0)
        } else {
            base_temp
        };

        // Build calibrated candidate logits on the stack (temperature + optional rank-decay /
        // non-top-1 rank-scale + optional within-prompt SAM continuation prior), then renormalize
        // so sibling probabilities strictly sum to 1.0 (preserving `adaptive_tree_cut` calibration).
        let mut adj = [0.0f32; GLM_MAX_TOPK];
        let mut adj_max = f32::NEG_INFINITY;
        let cand_off = slot * lat_top_k;
        let use_ctx = sam_track && cal.context_prior > 0.0 && node_sam.0 != 0 && cand_off + lat_top_k <= lat_cand.len();
        let use_rank_scale = (cal.rank_scale - 1.0).abs() > 1e-6;
        let rank_scale_ln = if use_rank_scale { cal.rank_scale.ln() } else { 0.0 };
        let mut ranks = [0u8; GLM_MAX_TOPK];
        if cal.rank_decay != 0.0 || use_rank_scale {
            let mut order = [0u8; GLM_MAX_TOPK];
            for i in 0..lat_top_k {
                order[i] = i as u8;
            }
            order[..lat_top_k].sort_unstable_by(|&a, &b| {
                col[b as usize].total_cmp(&col[a as usize]).then_with(|| a.cmp(&b))
            });
            for (r, &idx) in order[..lat_top_k].iter().enumerate() {
                ranks[idx as usize] = r as u8;
            }
        }
        for (i, &v) in col.iter().enumerate() {
            let mut s = v / eff_temp;
            if cal.rank_decay != 0.0 {
                s -= cal.rank_decay * (1.0 + ranks[i] as f32).ln();
            }
            if use_rank_scale && ranks[i] > 0 {
                s += rank_scale_ln;
            }
            if use_ctx {
                let tok = lat_cand[cand_off + i];
                let (m_ctx, next_occ, ctx_occ) = sam.unwrap().context_match(node_sam.0, node_sam.1, tok);
                if m_ctx > 0 {
                    s += context_prior_bonus(m_ctx, next_occ, ctx_occ, cal.context_prior, cal.context_prior_min_m);
                }
            }
            adj[i] = s;
            if s > adj_max {
                adj_max = s;
            }
        }
        let lse_t = adj_max + adj[..lat_top_k].iter().map(|&s| (s - adj_max).exp()).sum::<f32>().ln();
        // Optional true out-of-top-k probability tail mass from drafter `lse_topM`.
        let tail_pen = if cal.lse_weight > 0.0 {
            if let Some(lse_slice) = lat_lse {
                if slot < lse_slice.len() && lse_slice[slot].is_finite() {
                    cal.lse_weight * (lse_raw - lse_slice[slot]).min(0.0).max(-4.0)
                } else {
                    0.0
                }
            } else {
                0.0
            }
        } else {
            0.0
        };
        let step_pen = cal.depth_penalty + cal.slot_decay * (slot as f32);
        let child_depth = (node_depth + 1) as f32;
        for (i, &s) in adj[..lat_top_k].iter().enumerate() {
            let lp = (base_logp + s - lse_t + tail_pen - step_pen).min(base_logp - 1e-6);
            let rank = lp - cal.shape_decay * child_depth;
            let kind = if is_secondary {
                HeapKind::Secondary { slot: slot as u8, cand_idx: i as u8 }
            } else {
                HeapKind::Draft { slot: slot as u8, cand_idx: i as u8 }
            };
            heap.push(HeapEntry {
                rank,
                logp: lp,
                seq: *next_seq,
                par: node,
                kind,
            });
            *next_seq = next_seq.wrapping_add(1);
        }
    };

    let preserve_verbatim = graft_cfg.hybrid_copy_tree || graft_cfg.leaf_copy || graft_cfg.multi_copy;
    let try_sprout_sam = |heap: &mut std::collections::BinaryHeap<HeapEntry>,
                          next_seq: &mut u32,
                          branches_sprouted: &mut usize,
                          node: u8,
                          depth: usize,
                          base_logp: f32,
                          st_pair: (u32, u32),
                          next_slot_cands: Option<&[u32]>,
                          tokens: &[u32],
                          parents: &[u8]| {
        if !sam_active || *branches_sprouted >= graft_cfg.max_branches || depth >= max_depth {
            return;
        }
        let s = sam.unwrap();
        let total_len = history.len() + 1 + depth;
        let max_cands = graft_cfg.max_multi_cands.clamp(1, 3);
        let min_link_match = if graft_cfg.leaf_copy {
            3
        } else if graft_cfg.multi_copy {
            4
        } else {
            graft_cfg.min_match.min(3)
        };
        let mut hits = [(0usize, 0usize, 0u32); 3];
        let n_hits = s.earlier_matches_distinct(
            st_pair.0,
            st_pair.1,
            total_len,
            min_link_match,
            max_cands,
            |end_pos| path_token_at(history, anchor, tokens, parents, node, end_pos),
            &mut hits,
        );
        if n_hits == 0 {
            return;
        }
        let best_mlen = hits[0].1;
        let mut sprouted_here = false;
        let mut sprouted_novel = false;
        let child_depth = (depth + 1) as f32;
        for (rank, &(end_pos, mlen, next_tok)) in hits[..n_hits].iter().enumerate() {
            if mlen < 2 {
                continue;
            }
            let topk_confirmed = next_slot_cands.is_some_and(|sl| sl.contains(&next_tok));
            // Secondary continuations: default requires m >= 6 or ema >= 0.45; `MULTI_COPY=1`
            // unlocks parallel top-2/3 continuations on m >= 4 matches (code/lists/summaries).
            if rank > 0 {
                let allow_multi = if graft_cfg.multi_copy {
                    mlen >= 4 && (rank == 1 || mlen >= 5 || topk_confirmed)
                } else {
                    mlen >= 6 || ema >= 0.45
                };
                if !allow_multi {
                    continue;
                }
            }
            let eligible = if mlen >= graft_cfg.min_match {
                true
            } else if mlen == 4 {
                topk_confirmed || ema >= 0.45
            } else if mlen == 3 {
                rank == 0 && topk_confirmed && (graft_cfg.leaf_copy || ema >= 0.45)
            } else if mlen == 2 {
                rank == 0 && graft_cfg.allow_bigram_topk && topk_confirmed
            } else {
                false
            };
            if !eligible {
                continue;
            }
            // Cap short-match extension length so noisy 3-5 token matches do not flood shallow trees.
            let eff_max_ext = if mlen >= 8 || depth >= n_slots {
                graft_cfg.max_ext
            } else if mlen == 3 {
                graft_cfg.max_ext.min(4)
            } else {
                graft_cfg.max_ext.min(8)
            };
            // Calibrated multi-continuation discount keeps total branch probability mass <= 1.0
            // so secondary continuations only displace weaker DFlash-2 tail leaves.
            let rank_scale = match rank {
                0 => 1.0f32,
                1 => {
                    if topk_confirmed {
                        if graft_cfg.multi_copy { 0.60 } else { 0.55 }
                    } else if mlen < best_mlen {
                        if graft_cfg.multi_copy { 0.40 } else { 0.35 }
                    } else if graft_cfg.multi_copy {
                        0.50
                    } else {
                        0.45
                    }
                }
                _ => {
                    if topk_confirmed {
                        0.35
                    } else if mlen < best_mlen {
                        0.22
                    } else if graft_cfg.multi_copy {
                        0.30
                    } else {
                        0.25
                    }
                }
            };
            let step_lp = lookup_step_logp(
                mlen,
                0,
                topk_confirmed,
                ema,
                graft_cfg.prob_scale * rank_scale,
                preserve_verbatim && rank == 0,
            );
            let lp = (base_logp + step_lp).min(base_logp - 1e-6);
            sprouted_here = true;
            if !topk_confirmed || depth >= n_slots {
                sprouted_novel = true;
            }
            heap.push(HeapEntry {
                rank: lp - cal.shape_decay * child_depth,
                logp: lp,
                seq: *next_seq,
                par: node,
                kind: HeapKind::Lookup {
                    tok: next_tok,
                    src_pos: (end_pos + 1) as u32,
                    match_len: mlen.min(u16::MAX as usize) as u16,
                    rem: eff_max_ext.saturating_sub(1).min(u8::MAX as usize) as u8,
                    offset: 0,
                },
            });
            *next_seq = next_seq.wrapping_add(1);
        }
        // Under `LEAF_COPY=1`, shared DFlash-2 top-k edges do not consume branch budget so
        // rank-2/3 leaves at depths 1..6 and depth-`n_slots` leaves remain eligible for splicing.
        if sprouted_here && (!graft_cfg.leaf_copy || sprouted_novel) {
            *branches_sprouted += 1;
        }
    };

    // Seed root (anchor = node 0): DFlash-2 slot 0 + optional SAM root sprout.
    expand_lattice(
        &mut heap,
        &mut next_seq,
        0.0,
        0,
        0,
        sam_states[0],
        0,
        0,
        cand,
        scores,
        top_k,
        n_slots,
        lse_top_m,
        false,
    );
    if sam_active {
        let root_cands = if 0 < n_slots && top_k <= cand.len() { Some(&cand[..top_k]) } else { None };
        try_sprout_sam(
            &mut heap,
            &mut next_seq,
            &mut branches_sprouted,
            0,
            0,
            0.0,
            sam_states[0],
            root_cands,
            &tokens,
            &parents,
        );
    }

    while tokens.len() < budget {
        let Some(e) = heap.pop() else { break };
        let par_depth = depths[e.par as usize] as usize;
        let depth = par_depth + 1;
        if depth > max_depth {
            continue;
        }
        let tok = match e.kind {
            HeapKind::Draft { slot, cand_idx } => cand[slot as usize * top_k + cand_idx as usize],
            HeapKind::Secondary { slot, cand_idx } => {
                let sec = secondary.expect("Secondary heap entry without secondary lattice");
                sec.cand[slot as usize * sec.top_k + cand_idx as usize]
            }
            HeapKind::Lookup { tok, .. } => tok,
        };

        // Check for an existing sibling with the same (parent, token) to share edges cleanly.
        if let Some(existing_idx) = (0..tokens.len()).find(|&i| parents[i] == e.par && tokens[i] == tok) {
            let existing_node = (existing_idx + 1) as u8;
            match e.kind {
                HeapKind::Draft { slot, cand_idx } => {
                    // Shared edge: mark as non-lookup-only and expand DFlash-2 children if not yet done.
                    is_lookup[existing_idx] = false;
                    if !dfl_expanded[existing_node as usize] {
                        dfl_expanded[existing_node as usize] = true;
                        expand_lattice(
                            &mut heap,
                            &mut next_seq,
                            e.logp,
                            existing_node,
                            depth,
                            sam_states[existing_node as usize],
                            slot as usize + 1,
                            cand_idx as usize,
                            cand,
                            scores,
                            top_k,
                            n_slots,
                            lse_top_m,
                            false,
                        );
                    }
                }
                HeapKind::Secondary { slot, cand_idx } => {
                    is_lookup[existing_idx] = false;
                    if !sec_expanded[existing_node as usize] {
                        if let Some(sec) = secondary {
                            sec_expanded[existing_node as usize] = true;
                            expand_lattice(
                                &mut heap,
                                &mut next_seq,
                                e.logp,
                                existing_node,
                                depth,
                                sam_states[existing_node as usize],
                                slot as usize + 1,
                                cand_idx as usize,
                                sec.cand,
                                sec.scores,
                                sec.top_k,
                                sec.n_slots,
                                sec.lse_top_m,
                                true,
                            );
                        }
                    }
                }
                HeapKind::Lookup { src_pos, match_len, rem, offset, .. } => {
                    // Edge already present in the tree: advance continuation for free onto `existing_node`.
                    if rem > 0 && depth < max_depth {
                        if let Some(next_tok) = path_token_at(history, anchor, &tokens, &parents, existing_node, src_pos as usize) {
                            let next_m = (match_len as usize).saturating_add(1);
                            let next_off = offset.saturating_add(1);
                            let topk_conf = depth < n_slots
                                && cand[depth * top_k..(depth + 1) * top_k].contains(&next_tok);
                            let step_lp = lookup_step_logp(
                                next_m,
                                next_off as usize,
                                topk_conf,
                                ema,
                                graft_cfg.prob_scale,
                                preserve_verbatim,
                            );
                            // Keep strictly below popped `e.logp` (and existing node's logp) to preserve monotonicity.
                            let base = logps[existing_idx].min(e.logp);
                            let lp = (base + step_lp).min(e.logp - 1e-6);
                            heap.push(HeapEntry {
                                rank: lp - cal.shape_decay * ((depth + 1) as f32),
                                logp: lp,
                                seq: next_seq,
                                par: existing_node,
                                kind: HeapKind::Lookup {
                                    tok: next_tok,
                                    src_pos: src_pos + 1,
                                    match_len: next_m.min(u16::MAX as usize) as u16,
                                    rem: rem - 1,
                                    offset: next_off,
                                },
                            });
                            next_seq = next_seq.wrapping_add(1);
                        }
                    }
                }
            }
            continue;
        }

        // Insert new node.
        tokens.push(tok);
        parents.push(e.par);
        logps.push(e.logp);
        let node_id = tokens.len() as u8;
        depths.push(depth as u8);
        let st_pair = if sam_track {
            let (ps, pm) = sam_states[e.par as usize];
            sam.unwrap().step_state(ps, pm, tok)
        } else {
            (0, 0)
        };
        sam_states.push(st_pair);

        let node_on_spine = match secondary.map(|s| s.attach) {
            Some(SecondaryAttach::DepthEndLeaf { spine_tokens, spine_len, .. }) => {
                on_spine[e.par as usize] && depth <= spine_len && tok == spine_tokens[depth - 1]
            }
            _ => false,
        };
        on_spine.push(node_on_spine);

        // Check whether a SecondaryLattice attaches directly to this newly inserted node
        // (either `Depth1Fork` on `par == 0 && tok == fork_tok` or `DepthEndLeaf` on the
        // depth-`spine_len` greedy spine leaf). Doing this uniformly prevents unconditioned
        // Block-1 children from sneaking in if `Lookup` popped this node before `Draft`.
        let attached_sec = secondary.filter(|sec| match sec.attach {
            SecondaryAttach::Depth1Fork { fork_tok } => e.par == 0 && tok == fork_tok,
            SecondaryAttach::DepthEndLeaf { spine_len, .. } => node_on_spine && depth == spine_len,
        });

        if let Some(sec) = attached_sec {
            dfl_expanded.push(true);
            sec_expanded.push(true);
            let sec_base_logp = match sec.attach {
                SecondaryAttach::DepthEndLeaf { attach_logp_bias, .. } => {
                    (e.logp + attach_logp_bias.min(0.0)).min(e.logp)
                }
                SecondaryAttach::Depth1Fork { .. } => e.logp,
            };
            expand_lattice(
                &mut heap,
                &mut next_seq,
                sec_base_logp,
                node_id,
                depth,
                st_pair,
                0,
                0,
                sec.cand,
                sec.scores,
                sec.top_k,
                sec.n_slots,
                sec.lse_top_m,
                true,
            );
            match e.kind {
                HeapKind::Draft { .. } | HeapKind::Secondary { .. } => {
                    is_lookup.push(false);
                    if sam_active {
                        let next_cands = if sec.n_slots > 0 && sec.top_k <= sec.cand.len() {
                            Some(&sec.cand[..sec.top_k])
                        } else {
                            None
                        };
                        try_sprout_sam(
                            &mut heap,
                            &mut next_seq,
                            &mut branches_sprouted,
                            node_id,
                            depth,
                            e.logp,
                            st_pair,
                            next_cands,
                            &tokens,
                            &parents,
                        );
                    }
                }
                HeapKind::Lookup { src_pos, match_len, rem, offset, .. } => {
                    is_lookup.push(true);
                    if rem > 0 && depth < max_depth {
                        if let Some(next_tok) = path_token_at(history, anchor, &tokens, &parents, node_id, src_pos as usize) {
                            let next_m = (match_len as usize).saturating_add(1);
                            let next_off = offset.saturating_add(1);
                            let topk_conf = sec.n_slots > 0
                                && sec.top_k <= sec.cand.len()
                                && sec.cand[..sec.top_k].contains(&next_tok);
                            let step_lp = lookup_step_logp(
                                next_m,
                                next_off as usize,
                                topk_conf,
                                ema,
                                graft_cfg.prob_scale,
                                preserve_verbatim,
                            );
                            let lp = (e.logp + step_lp).min(e.logp - 1e-6);
                            heap.push(HeapEntry {
                                rank: lp - cal.shape_decay * ((depth + 1) as f32),
                                logp: lp,
                                seq: next_seq,
                                par: node_id,
                                kind: HeapKind::Lookup {
                                    tok: next_tok,
                                    src_pos: src_pos + 1,
                                    match_len: next_m.min(u16::MAX as usize) as u16,
                                    rem: rem - 1,
                                    offset: next_off,
                                },
                            });
                            next_seq = next_seq.wrapping_add(1);
                        }
                    }
                }
            }
            continue;
        }

        match e.kind {
            HeapKind::Draft { slot, cand_idx } => {
                is_lookup.push(false);
                dfl_expanded.push(true);
                sec_expanded.push(false);
                expand_lattice(
                    &mut heap,
                    &mut next_seq,
                    e.logp,
                    node_id,
                    depth,
                    st_pair,
                    slot as usize + 1,
                    cand_idx as usize,
                    cand,
                    scores,
                    top_k,
                    n_slots,
                    lse_top_m,
                    false,
                );
                if sam_active {
                    let next_cands = if depth < n_slots && (depth + 1) * top_k <= cand.len() {
                        Some(&cand[depth * top_k..(depth + 1) * top_k])
                    } else {
                        None
                    };
                    try_sprout_sam(
                        &mut heap,
                        &mut next_seq,
                        &mut branches_sprouted,
                        node_id,
                        depth,
                        e.logp,
                        st_pair,
                        next_cands,
                        &tokens,
                        &parents,
                    );
                }
            }
            HeapKind::Secondary { slot, cand_idx } => {
                let sec = secondary.expect("Secondary heap entry without secondary lattice");
                is_lookup.push(false);
                dfl_expanded.push(true);
                sec_expanded.push(true);
                let next_slot = slot as usize + 1;
                expand_lattice(
                    &mut heap,
                    &mut next_seq,
                    e.logp,
                    node_id,
                    depth,
                    st_pair,
                    next_slot,
                    cand_idx as usize,
                    sec.cand,
                    sec.scores,
                    sec.top_k,
                    sec.n_slots,
                    sec.lse_top_m,
                    true,
                );
                if sam_active {
                    let next_cands = if next_slot < sec.n_slots && (next_slot + 1) * sec.top_k <= sec.cand.len() {
                        Some(&sec.cand[next_slot * sec.top_k..(next_slot + 1) * sec.top_k])
                    } else {
                        None
                    };
                    try_sprout_sam(
                        &mut heap,
                        &mut next_seq,
                        &mut branches_sprouted,
                        node_id,
                        depth,
                        e.logp,
                        st_pair,
                        next_cands,
                        &tokens,
                        &parents,
                    );
                }
            }
            HeapKind::Lookup { src_pos, match_len, rem, offset, .. } => {
                is_lookup.push(true);
                dfl_expanded.push(false);
                sec_expanded.push(false);
                if rem > 0 && depth < max_depth {
                    if let Some(next_tok) = path_token_at(history, anchor, &tokens, &parents, node_id, src_pos as usize) {
                        let next_m = (match_len as usize).saturating_add(1);
                        let next_off = offset.saturating_add(1);
                        let topk_conf = depth < n_slots
                            && cand[depth * top_k..(depth + 1) * top_k].contains(&next_tok);
                        let step_lp = lookup_step_logp(
                            next_m,
                            next_off as usize,
                            topk_conf,
                            ema,
                            graft_cfg.prob_scale,
                            preserve_verbatim,
                        );
                        let lp = (e.logp + step_lp).min(e.logp - 1e-6);
                        heap.push(HeapEntry {
                            rank: lp - cal.shape_decay * ((depth + 1) as f32),
                            logp: lp,
                            seq: next_seq,
                            par: node_id,
                            kind: HeapKind::Lookup {
                                tok: next_tok,
                                src_pos: src_pos + 1,
                                match_len: next_m.min(u16::MAX as usize) as u16,
                                rem: rem - 1,
                                offset: next_off,
                            },
                        });
                        next_seq = next_seq.wrapping_add(1);
                    }
                }
            }
        }
    }

    (tokens, parents, logps, is_lookup)
}

/// Exact mutually-exclusive classification of a tree verification rejection point
/// (`LOOPY_GLIMMER_TREE_DIAG=1`), separating tree-width truncation (`47`/`63`), DFlash-2
/// `top_k` allocation misses, within-prompt SAM misses, and genuine out-of-top-k misses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TreeRejectKind {
    /// Target token was a child of the rejection node in pre-cut `nodes[executed_len..47]`.
    InTree47,
    /// Target token was a child of the rejection node in pre-cut `nodes[47..63]`.
    InTree63,
    /// Target token was in DFlash-2's `top_k` at `reject_depth`, not placed in the 63-node tree.
    InTopK { rank: usize },
    /// Target token was not in `top_k`/63-node tree, but matched within-prompt `SamLookup` (`m >= 2`).
    InSam { m_ctx: usize },
    /// Target token was absent from the 63-node tree, DFlash-2 `top_k`, and `SamLookup` (`m >= 2`).
    OutOfTopK,
}

#[derive(Default, Debug)]
struct TreeDiagStats {
    tree_steps: usize,
    cut_sum: usize,
    total_rejects: usize,
    acc0_rejects: usize,
    shallow_rejects: usize,
    in_tree_47: usize,
    in_tree_63: usize,
    in_topk_missed: usize,
    in_topk_shallow: usize,
    /// Rank histogram of `InTopK` misses: `[r0, r1, r2, r3..=5, r6+]`.
    in_topk_rank_hist: [usize; 5],
    in_sam_missed: usize,
    out_of_topk: usize,
}

impl TreeDiagStats {
    fn record(&mut self, reject_depth: usize, kind: TreeRejectKind) {
        self.total_rejects += 1;
        if reject_depth == 0 {
            self.acc0_rejects += 1;
        }
        if reject_depth <= 3 {
            self.shallow_rejects += 1;
        }
        match kind {
            TreeRejectKind::InTree47 => self.in_tree_47 += 1,
            TreeRejectKind::InTree63 => self.in_tree_63 += 1,
            TreeRejectKind::InTopK { rank } => {
                self.in_topk_missed += 1;
                if reject_depth <= 3 {
                    self.in_topk_shallow += 1;
                }
                let bucket = match rank {
                    0 => 0,
                    1 => 1,
                    2 => 2,
                    3..=5 => 3,
                    _ => 4,
                };
                self.in_topk_rank_hist[bucket] += 1;
            }
            TreeRejectKind::InSam { .. } => self.in_sam_missed += 1,
            TreeRejectKind::OutOfTopK => self.out_of_topk += 1,
        }
    }

    fn format_summary(&self) -> String {
        let steps = self.tree_steps.max(1) as f64;
        let rej = self.total_rejects.max(1) as f64;
        let pct = |n: usize| 100.0 * (n as f64) / rej;
        format!(
            "[glimmer_tree_diag] steps={} avg_cut={:.1} rej={} acc0={} shallow={} | in47={} ({:.1}%) in63={} ({:.1}%) topk_miss={} ({:.1}%, sh={}, r0/1/2/3-5/6+={}/{}/{}/{}/{}) sam_miss={} ({:.1}%) out_topk={} ({:.1}%)",
            self.tree_steps,
            self.cut_sum as f64 / steps,
            self.total_rejects,
            self.acc0_rejects,
            self.shallow_rejects,
            self.in_tree_47,
            pct(self.in_tree_47),
            self.in_tree_63,
            pct(self.in_tree_63),
            self.in_topk_missed,
            pct(self.in_topk_missed),
            self.in_topk_shallow,
            self.in_topk_rank_hist[0],
            self.in_topk_rank_hist[1],
            self.in_topk_rank_hist[2],
            self.in_topk_rank_hist[3],
            self.in_topk_rank_hist[4],
            self.in_sam_missed,
            pct(self.in_sam_missed),
            self.out_of_topk,
            pct(self.out_of_topk),
        )
    }
}

/// Classifies the exact rejection cause for target greedy token `target_tok` at window node `cur`
/// (`reject_depth == accepted`), given the pre-truncation 63-node tree (`precut_nodes`,
/// `precut_parents`), primary DFlash-2 lattice (`cand`, `scores`, `top_k`, `n_block`), and
/// within-prompt `SamLookup` matched context length `sam_m_ctx`.
#[allow(clippy::too_many_arguments)]
fn classify_tree_rejection(
    cur: usize,
    reject_depth: usize,
    target_tok: u32,
    parent_tok: Option<u32>,
    executed_len: usize,
    precut_nodes: &[u32],
    precut_parents: &[u8],
    cand: &[u32],
    scores: &[f32],
    top_k: usize,
    n_block: usize,
    sam_m_ctx: usize,
) -> TreeRejectKind {
    let precut_len = precut_nodes.len().min(precut_parents.len());
    let end47 = 47.min(precut_len);
    if executed_len < end47
        && (executed_len..end47).any(|idx| precut_parents[idx] as usize == cur && precut_nodes[idx] == target_tok)
    {
        return TreeRejectKind::InTree47;
    }
    let start63 = executed_len.max(47);
    let end63 = 63.min(precut_len);
    if start63 < end63
        && (start63..end63).any(|idx| precut_parents[idx] as usize == cur && precut_nodes[idx] == target_tok)
    {
        return TreeRejectKind::InTree63;
    }
    if reject_depth < n_block && top_k > 0 {
        let cand_off = reject_depth * top_k;
        if cand_off + top_k <= cand.len() {
            if let Some(pos) = cand[cand_off..cand_off + top_k].iter().position(|&t| t == target_tok) {
                let pred = if reject_depth == 0 {
                    0
                } else if let Some(ptok) = parent_tok {
                    let prev_off = (reject_depth - 1) * top_k;
                    cand[prev_off..prev_off + top_k]
                        .iter()
                        .position(|&t| t == ptok)
                        .unwrap_or(0)
                } else {
                    0
                };
                let score_off = reject_depth * top_k * top_k + pred * top_k;
                let rank = if score_off + top_k <= scores.len() {
                    let col = &scores[score_off..score_off + top_k];
                    let target_score = col[pos];
                    col.iter().filter(|&&v| v > target_score).count()
                } else {
                    pos
                };
                return TreeRejectKind::InTopK { rank };
            }
        }
    }
    if sam_m_ctx >= 2 {
        return TreeRejectKind::InSam { m_ctx: sam_m_ctx };
    }
    TreeRejectKind::OutOfTopK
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
        Self::load_inner(gguf, opts, tap_layers, 1)
    }

    /// Repacks and uploads the target with `max_batch` independent KV cache slots (1..=`GLM_MAX_BATCH`)
    /// for concurrent multi-user serving and batched benchmarking.
    pub fn load_batch(gguf: &GgufFile, opts: GlimmerCudaOptions, max_batch: usize) -> Result<Self> {
        Self::load_inner(gguf, opts, &[], max_batch)
    }

    fn load_inner(gguf: &GgufFile, opts: GlimmerCudaOptions, tap_layers: &[usize], max_batch: usize) -> Result<Self> {
        let config = GlimmerConfig::from_gguf(gguf)?;
        let (d, ff, hd) = (config.hidden_size, config.ff_dim, config.head_dim);
        let (q_dim, kv_dim) = (config.q_dim(), config.kv_dim());
        if config.rope_dim != hd {
            return Err(EngineError::Unsupported(format!(
                "rope dimension count {} differs from the head dim {hd}",
                config.rope_dim
            )));
        }
        if max_batch == 0 || max_batch > GLM_MAX_BATCH {
            return Err(EngineError::InvalidConfig(format!(
                "max_batch {max_batch} must be in 1..={GLM_MAX_BATCH}"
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
        let mut ctx = GlmContext::new_batch(&desc, &config.layer_is_swa, max_batch)?;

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

    /// Number of independent KV cache slots in this engine (`1` for single-stream).
    pub fn max_batch(&self) -> usize {
        self.ctx.max_batch()
    }

    /// Current committed KV cache length for slot `slot`.
    pub fn seq_len_slot(&self, slot: usize) -> Result<usize> {
        Ok(self.ctx.seq_len_slot(slot)? as usize)
    }

    /// Reset a single KV cache slot back to position 0.
    pub fn reset_slot(&mut self, slot: usize) -> Result<()> {
        self.ctx.truncate_slot(slot, 0)?;
        if slot == 0 {
            self.tokens.clear();
            self.tree_tokens.clear();
            if let Some(d) = &mut self.drafter {
                d.dfl.truncate(0)?;
            }
        }
        Ok(())
    }

    /// Reset every KV cache slot back to position 0.
    pub fn reset_all_slots(&mut self) -> Result<()> {
        for slot in 0..self.ctx.max_batch() {
            self.ctx.truncate_slot(slot, 0)?;
        }
        self.tokens.clear();
        self.tree_tokens.clear();
        if let Some(d) = &mut self.drafter {
            d.dfl.truncate(0)?;
        }
        Ok(())
    }

    /// Prefill `prompt` into KV slot `slot` (starting from its current length, usually 0) and
    /// return the greedy first generated token.
    pub fn prefill_slot(&mut self, slot: usize, prompt: &[u32]) -> Result<u32> {
        if prompt.is_empty() {
            return Err(EngineError::InvalidConfig("prefill_slot requires at least one token".into()));
        }
        let cur = self.ctx.seq_len_slot(slot)? as usize;
        if cur + prompt.len() > self.opts.ctx_len {
            return Err(EngineError::InvalidConfig(format!(
                "slot {slot}: prompt ({} tokens at pos {cur}) exceeds ctx_len {}",
                prompt.len(),
                self.opts.ctx_len
            )));
        }
        let mut last_tok = 0u32;
        let max_tok = self.opts.max_tok;
        let mut off = 0usize;
        while off < prompt.len() {
            let end = (off + max_tok).min(prompt.len());
            let head = if end == prompt.len() { GlmHead::Last } else { GlmHead::None };
            self.ctx.forward_slot(slot, &prompt[off..end], head, &mut self.out_tok, &mut self.out_val)?;
            if end == prompt.len() {
                last_tok = self.out_tok[0];
            }
            off = end;
        }
        Ok(last_tok)
    }

    /// Run one greedy batched decode step across all `(slot, token)` pairs in `active`.
    /// Returns `(slot, next_token)` in the same order.
    pub fn step_batch(&mut self, active: &[(usize, u32)]) -> Result<Vec<(usize, u32)>> {
        if active.is_empty() {
            return Ok(Vec::new());
        }
        let mut slots = [0u32; GLM_MAX_BATCH];
        let mut toks = [0u32; GLM_MAX_BATCH];
        let n = active.len();
        if n > self.ctx.max_batch() || n > GLM_MAX_BATCH {
            return Err(EngineError::InvalidConfig(format!(
                "step_batch size {n} exceeds max_batch {}",
                self.ctx.max_batch()
            )));
        }
        for (i, &(slot, tok)) in active.iter().enumerate() {
            slots[i] = slot as u32;
            toks[i] = tok;
        }
        self.ctx.forward_batch(&slots[..n], &toks[..n], &mut self.out_tok[..n], &mut self.out_val[..n])?;
        Ok(active.iter().enumerate().map(|(i, &(slot, _))| (slot, self.out_tok[i])).collect())
    }

    /// Prefill `prompts` into slots `0..prompts.len()` and decode all active streams concurrently
    /// with greedy selection until each hits `max_tokens[i]` or a stop token.
    pub fn generate_batch_greedy(
        &mut self,
        prompts: &[&[u32]],
        max_tokens: &[usize],
        stop_ids: &[u32],
    ) -> Result<GlimmerBatchRunStats> {
        let b = prompts.len();
        if b == 0 || b > self.ctx.max_batch() || max_tokens.len() != b {
            return Err(EngineError::InvalidConfig(format!(
                "generate_batch_greedy invalid batch size {b} (max_batch {}, max_tokens len {})",
                self.ctx.max_batch(),
                max_tokens.len()
            )));
        }
        self.reset_all_slots()?;
        let t_wall = Instant::now();
        let t_pf = Instant::now();
        let mut streams: Vec<Vec<u32>> = max_tokens.iter().map(|&m| Vec::with_capacity(m)).collect();
        let mut active: Vec<(usize, u32)> = Vec::with_capacity(b);
        let mut prompt_tokens = 0usize;
        for (slot, &prompt) in prompts.iter().enumerate() {
            prompt_tokens += prompt.len();
            let first = self.prefill_slot(slot, prompt)?;
            if max_tokens[slot] > 0 {
                streams[slot].push(first);
                if streams[slot].len() < max_tokens[slot] && !stop_ids.contains(&first) {
                    active.push((slot, first));
                }
            }
        }
        let prefill_secs = t_pf.elapsed().as_secs_f64();

        let t_dec = Instant::now();
        let mut decode_steps = 0usize;
        while !active.is_empty() {
            let next_pairs = self.step_batch(&active)?;
            decode_steps += 1;
            active.clear();
            for (slot, tok) in next_pairs {
                streams[slot].push(tok);
                if streams[slot].len() < max_tokens[slot] && !stop_ids.contains(&tok) {
                    active.push((slot, tok));
                }
            }
        }
        let decode_secs = t_dec.elapsed().as_secs_f64();
        let wall_secs = t_wall.elapsed().as_secs_f64();
        let generated_tokens = streams.iter().map(Vec::len).sum();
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
        let want_max_256 = env_flag("LOOPY_GLIMMER_LOOKUP_MAX_256", true)
            || env_flag("LOOPY_GLIMMER_LOOKUP_EXT240", false);
        let (max_lookup_level, lookup_cap) =
            effective_lookup_limits(self.opts.lookup, want_max_256, self.opts.max_tok);
        let lookup_max = lookup_cap.min(self.opts.max_tok.saturating_sub(n_draft + 1));
        let mut lookup_level = 0usize;
        let strong_level = self.opts.lookup_strong_level.min(3).min(max_lookup_level);
        let mut index = SamLookup::default();
        let (skip_min, skip_min_explicit) = match std::env::var("LOOPY_GLIMMER_SKIP_DRAFT_MIN_MATCH") {
            Ok(v) => match v.trim().parse::<f32>() {
                Ok(x) if x.is_finite() && x >= 0.0 => (x as usize, true),
                _ => (tuning("LOOPY_GLIMMER_LOOKUP_SKIP_MATCH", 12.) as usize, false),
            },
            Err(_) => (tuning("LOOPY_GLIMMER_LOOKUP_SKIP_MATCH", 12.) as usize, false),
        };
        let skip_min_len = match std::env::var("LOOPY_GLIMMER_SKIP_DRAFT_MIN_LEN") {
            Ok(v) => match v.trim().parse::<f32>() {
                Ok(x) if x.is_finite() && x >= 1.0 => (x as usize).clamp(4, n_draft.max(4)),
                _ => n_draft,
            },
            Err(_) => n_draft,
        };
        let skip_warm_ema = tuning("LOOPY_GLIMMER_SKIP_WARM_EMA", 0.0).clamp(0.0, 1.0);
        let cold_skip_cap = tuning("LOOPY_GLIMMER_LOOKUP_COLD_SKIP_CAP", 47.) as usize;
        let tree_diag = env_flag("LOOPY_GLIMMER_TREE_DIAG", false);
        let mut tree_diag_stats = TreeDiagStats::default();
        let adaptive_tree = env_flag("LOOPY_GLIMMER_ADAPTIVE_TREE", true);
        let adaptive_draft_ms = tuning("LOOPY_GLIMMER_ADAPTIVE_DRAFT_MS", 1.35);
        let tree_min_k = (tuning("LOOPY_GLIMMER_TREE_MIN_K", 15.) as usize).clamp(15, GLM_MAX_TREE - 1);
        let tree_max = (tuning("LOOPY_GLIMMER_TREE_MAX", (GLM_MAX_TREE - 1) as f32) as usize).min(GLM_MAX_TREE - 1);
        let cut_tail_scale = tuning("LOOPY_GLIMMER_CUT_TAIL_SCALE", 1.0).clamp(0.05, 2.0);
        let cut_corr_decay = tuning("LOOPY_GLIMMER_CUT_CORR_DECAY", 0.0).clamp(0.0, 1.0);
        let tree_lat = TreeLatencyCurve::from_env();
        let tree_cal = TreeCalibration::from_env();
        let graft_cfg = UnifiedGraftConfig::from_env(lookup_max > 0);
        let hybrid_copy_min_p = tuning("LOOPY_GLIMMER_HYBRID_COPY_MIN_P", 0.25).clamp(0.0, 1.0);
        let chain_p = tuning("LOOPY_GLIMMER_CHAIN_MIN_P", 0.);
        let chain_path_p = tuning("LOOPY_GLIMMER_CHAIN_PATH_P", 0.);
        let chain_tree_p = tuning("LOOPY_GLIMMER_CHAIN_TREE_P", 0.65);
        let chain_tree_bias = tuning("LOOPY_GLIMMER_CHAIN_TREE_BIAS", -0.35).min(0.0);
        let chain_min_k = (tuning("LOOPY_GLIMMER_CHAIN_MIN_K", 0.) as usize).min(GLM_MAX_TREE - 1);
        let fork_draft = env_flag("LOOPY_GLIMMER_FORK_DRAFT", false);
        let fork_max_p1 = tuning("LOOPY_GLIMMER_FORK_MAX_P1", 0.55);
        let fork_min_p2 = tuning("LOOPY_GLIMMER_FORK_MIN_P2", 0.25);
        let ext_min_path_p = tuning("LOOPY_GLIMMER_LOOKUP_EXT_PATH_P", 0.05);
        let mut ema = 0.35f32;
        let mut cooldown = false;
        let tree_nodes = self.opts.tree_nodes.min(self.opts.max_tok.saturating_sub(1));
        let (mut tree_cand, mut tree_scores) = (Vec::new(), Vec::new());
        let (mut sec_cand, mut sec_scores) = (Vec::new(), Vec::new());
        let mut tree_parent: Vec<u8> = Vec::new();
        let mut tree_keep: Vec<u32> = Vec::new();
        while keep_going && !stop_ids.contains(&anchor) && out.len() < max_new {
            let k = n_draft.min(max_new - out.len() - 1);
            let mut draft = Vec::new();
            let mut n_block = 0usize;
            let mut path_p = 0.0f32;
            let mut spine_tokens = [0u32; GLM_MAX_BLOCK];
            let mut spine_len = 0usize;
            let mut chained = false;
            let mut skipped = false;
            let mut tree_is_lookup: Vec<bool> = Vec::new();
            if k > 0 {
                let room = (max_new - out.len() - 1)
                    .min(self.opts.ctx_len.saturating_sub(self.tokens.len() + 1))
                    .min(self.opts.max_tok - 1);
                if lookup_max > 0 || tree_cal.context_prior > 0.0 || tree_diag {
                    index.update(&self.tokens);
                }
                if lookup_max > 0 {
                    let (proposal, matched) = index.query(
                        &self.tokens,
                        &[anchor],
                        self.opts.lookup_min_match.max(4),
                        room.min(n_draft + lookup_max),
                    );
                    // Under `HYBRID_COPY_TREE=1`, moderate cold anchor matches (12..15 tokens)
                    // route through the unified DFlash-2 + Copy hybrid tree instead of skipping
                    // DFlash-2, preserving shallow recovery branches at depths 1..4 if the copy
                    // diverges early; explicit `LOOPY_GLIMMER_SKIP_DRAFT_MIN_MATCH` or high-EMA
                    // `LOOPY_GLIMMER_SKIP_WARM_EMA` can opt into lower cold skip thresholds.
                    let eff_skip_min = effective_skip_min(
                        skip_min,
                        skip_min_explicit,
                        graft_cfg.hybrid_copy_tree,
                        tree_nodes > 0,
                        lookup_level,
                        ema,
                        skip_warm_ema,
                    );
                    if let Some(cap) = skip_draft_limit_with_min_len(
                        matched,
                        proposal.len(),
                        lookup_level,
                        strong_level,
                        max_lookup_level,
                        eff_skip_min,
                        cold_skip_cap,
                        n_draft,
                        skip_min_len,
                        cooldown,
                    ) {
                        draft = proposal;
                        draft.truncate(cap.min(room));
                        stats.draft_skipped_steps += 1;
                        stats.lookup_drafted += draft.len();
                        skipped = true;
                    }
                }
                if !skipped {
                    let td = Instant::now();
                    let (mut block, conf) = self.draft(anchor, k, p_min)?;
                    spine_len = block.len().min(k).min(room).min(GLM_MAX_BLOCK);
                    spine_tokens[..spine_len].copy_from_slice(&block[..spine_len]);
                    edit_draft(stats.spec.steps, &mut block);
                    block.truncate(k.min(room));
                    draft = block;
                    path_p = conf.iter().copied().product();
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
                    // Switch to a linear post-block lookup extension when DFlash-2 is confident
                    // in its 15-token block (`path_p >= ext_min_path_p`) AND enters a strong/warm
                    // suffix match (swallowing 48-112 copied tokens in one pass instead of trapping
                    // them inside a 31-node tree). Uncertain prose steps stay in the unified tree.
                    let want_linear_ext = lookup_max > 0
                        && n_block == n_draft
                        && room > n_block
                        && (lookup_level > 0 || strong > 0);
                    if want_linear_ext {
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
                        let confident_block = path_p >= ext_min_path_p || tree_nodes == 0;
                        let cap_level = if max_lookup_level >= 4
                            && ((lookup_level >= 4 && matched >= strong.min(12).max(1))
                                || (lookup_level >= 2 && matched >= 64))
                        {
                            max_lookup_level
                        } else {
                            max_lookup_level.min(3)
                        };
                        let level = if tree_nodes > 0 && graft_cfg.enabled {
                            if strong > 0 && matched >= strong {
                                // Under `HYBRID_COPY_TREE=1`, when cold and DFlash-2's 15-token block
                                // is uncertain (`path_p < hybrid_copy_min_p`), keep the unified tree
                                // so shallow DFlash-2 recovery branches (depths 1..4) are preserved
                                // alongside the leaf-spliced copy spine instead of running a brittle
                                // linear T064/T128 pass.
                                if graft_cfg.hybrid_copy_tree
                                    && lookup_level == 0
                                    && path_p < hybrid_copy_min_p
                                {
                                    0
                                } else if lookup_level == 0 && matched < 16 {
                                    // Cold 12..15-token match: T064 (15+48) pass.
                                    2.min(cap_level)
                                } else {
                                    lookup_level.max(strong_level).min(cap_level)
                                }
                            } else if confident_block && lookup_level >= 1 && matched >= 6 {
                                lookup_level.min(cap_level)
                            } else {
                                0
                            }
                        } else if strong > 0 && matched >= strong {
                            if lookup_level == 0 && matched < 16 {
                                2.min(cap_level)
                            } else {
                                lookup_level.max(strong_level).min(cap_level)
                            }
                        } else if (tree_nodes > 0 && matched < 6) || (ema < 0.25 && lookup_level <= 1) {
                            0
                        } else {
                            lookup_level.min(cap_level)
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
            let (mut diag_precut_nodes, mut diag_precut_parents) = (Vec::new(), Vec::new());
            let mut diag_top_k = 0usize;
            if use_tree {
                let room_now = (max_new - out.len() - 1)
                    .min(self.opts.ctx_len.saturating_sub(self.tokens.len() + 1))
                    .min(self.opts.max_tok - 1);
                let max_depth = (GLM_TREE_DEPTH - 1).min(room_now);
                let (top_k, lse_buf) = {
                    let d = self.drafter.as_ref().expect("checked above");
                    d.dfl.lattice(n_block, &mut tree_cand, &mut tree_scores)?;
                    (d.config.selector_top_k, d.dfl.last_lse_15(n_block)?)
                };
                diag_top_k = top_k;
                let max_budget = if adaptive_tree {
                    tree_nodes.max(tree_max).min(room_now).min(GLM_MAX_TREE - 1)
                } else {
                    tree_nodes.min(room_now).min(GLM_MAX_TREE - 1)
                };
                let lse_top_m = lse_buf.as_ref().map(|b| &b[..n_block]);

                // Optional secondary DFlash-2 lattice merged directly into the unified tree:
                // 1) Tree-preserving depth-15 2-block chaining (`LOOPY_GLIMMER_CHAIN_TREE_P`):
                //    when Block 1 is confident and no strong lookup match fired, draft Block 2 via
                //    `dfl.chain` (refreshed KV) and graft its lattice onto depth-15 spine leaf.
                // 2) Depth-1 fork conditional drafting (`LOOPY_GLIMMER_FORK_DRAFT`):
                //    on high-entropy prose forks (`p(top1) < 0.55 && p(top2) >= 0.25`), call
                //    `dfl.draft_prefix(&[anchor, alt_tok_1], ...)` and graft its conditioned
                //    continuation (slots `1..n_block`) directly under `alt_tok_1`.
                let mut sec_lse_buf: Option<[f32; GLM_MAX_BLOCK - 1]> = None;
                let mut sec_spec: Option<(SecondaryAttach, usize, usize)> = None;
                let can_chain_tree = can_chain_tree_step(
                    chain_tree_p,
                    path_p,
                    n_block,
                    spine_len,
                    n_draft,
                    max_depth,
                    max_budget,
                    self.tokens.len(),
                    self.opts.ctx_len,
                );
                // Skip 2-block chaining when SAM already has a >=4-token exact suffix match at
                // Block 1's depth-15 spine leaf (free 0-ms SAM continuations beat a 1.35-ms chain).
                let sam_leaf_matched = if can_chain_tree && lookup_max > 0 {
                    window.clear();
                    window.push(anchor);
                    window.extend_from_slice(&spine_tokens[..spine_len]);
                    index.query(&self.tokens, &window, 4, 1).1 >= 4
                } else {
                    false
                };
                if can_chain_tree && !sam_leaf_matched {
                    let td2 = Instant::now();
                    let mut ids2 = [0u32; GLM_MAX_BLOCK];
                    let mut probs2 = [0.0f32; GLM_MAX_BLOCK];
                    let d = self.drafter.as_mut().expect("checked above");
                    d.dfl.chain(
                        spine_tokens[spine_len - 1],
                        n_draft as u32 + 1,
                        p_min,
                        &mut ids2,
                        &mut probs2,
                    )?;
                    d.dfl.lattice(n_block, &mut sec_cand, &mut sec_scores)?;
                    sec_lse_buf = d.dfl.last_lse_15(n_block)?;
                    stats.draft_secs += td2.elapsed().as_secs_f64();
                    stats.chained_steps += 1;
                    sec_spec = Some((
                        SecondaryAttach::DepthEndLeaf {
                            spine_tokens,
                            spine_len,
                            attach_logp_bias: chain_tree_bias,
                        },
                        0,
                        n_block,
                    ));
                } else if fork_draft && n_block >= 2 && max_depth >= 2 {
                    if let Some(fork_tok) = select_depth1_fork(&tree_cand, &tree_scores, top_k, fork_max_p1, fork_min_p2) {
                        let td2 = Instant::now();
                        let mut ids2 = [0u32; GLM_MAX_BLOCK];
                        let mut probs2 = [0.0f32; GLM_MAX_BLOCK];
                        let d = self.drafter.as_mut().expect("checked above");
                        d.dfl.draft_prefix(
                            &[anchor, fork_tok],
                            n_block as u32 + 1,
                            p_min,
                            &mut ids2,
                            &mut probs2,
                        )?;
                        d.dfl.lattice(n_block, &mut sec_cand, &mut sec_scores)?;
                        sec_lse_buf = d.dfl.last_lse_15(n_block)?;
                        stats.draft_secs += td2.elapsed().as_secs_f64();
                        // Slot 0 of `draft_prefix(&[anchor, fork_tok], ...)` is fixed `fork_tok`;
                        // conditioned predictions start at slot 1 (pred = 0) for depths `2..=n_block`.
                        sec_spec = Some((
                            SecondaryAttach::Depth1Fork { fork_tok },
                            1,
                            n_block - 1,
                        ));
                    }
                }
                let secondary_lattice = sec_spec.map(|(attach, start_slot, n_slots2)| SecondaryLattice {
                    attach,
                    cand: &sec_cand[start_slot * top_k..(start_slot + n_slots2) * top_k],
                    scores: &sec_scores[start_slot * top_k * top_k..(start_slot + n_slots2) * top_k * top_k],
                    top_k,
                    n_slots: n_slots2,
                    lse_top_m: sec_lse_buf.as_ref().map(|b| &b[start_slot..start_slot + n_slots2]),
                });

                let (mut tnodes, mut tparents, tlogps, mut tis_lookup) = build_hybrid_tree_with_secondary(
                    &tree_cand,
                    &tree_scores,
                    top_k,
                    n_block,
                    max_budget,
                    max_depth,
                    tree_cal,
                    lse_top_m,
                    secondary_lattice.as_ref(),
                    if lookup_max > 0 || tree_cal.context_prior > 0.0 { Some(&index) } else { None },
                    &self.tokens,
                    anchor,
                    graft_cfg,
                    ema,
                );
                if tree_diag {
                    diag_precut_nodes = tnodes.clone();
                    diag_precut_parents = tparents.clone();
                }
                if adaptive_tree {
                    // When a secondary drafter pass ran (2-block chain or depth-1 fork), reflect
                    // the 2x draft cost so `adaptive_tree_cut` properly amortizes it across width.
                    let is_chain_tree = matches!(
                        sec_spec.as_ref().map(|(a, _, _)| a),
                        Some(SecondaryAttach::DepthEndLeaf { .. })
                    );
                    let step_draft_ms = if sec_spec.is_some() {
                        2.0 * adaptive_draft_ms
                    } else {
                        adaptive_draft_ms
                    };
                    let eff_min_k = if is_chain_tree && chain_min_k > tree_min_k {
                        chain_min_k.min(room_now).min(max_budget)
                    } else {
                        tree_min_k
                    };
                    let cut = adaptive_tree_cut_damped(
                        &tlogps,
                        Some(&tparents),
                        room_now,
                        step_draft_ms,
                        tree_lat,
                        eff_min_k,
                        cut_tail_scale,
                        cut_corr_decay,
                    );
                    tnodes.truncate(cut);
                    tparents.truncate(cut);
                    tis_lookup.truncate(cut);
                }
                nodes = tnodes;
                parents = tparents;
                tree_is_lookup = tis_lookup;
                let n_tree_lookup = tree_is_lookup.iter().filter(|&&b| b).count();
                stats.lookup_drafted += n_tree_lookup;
                // A tree that is one straight chain goes as a plain window, which is the cheaper pass.
                if n_tree_lookup == 0
                    && nodes.len() >= draft.len()
                    && parents.iter().enumerate().all(|(i, &p)| p as usize == i)
                {
                    let extra = nodes.len() - draft.len();
                    stats.spec.drafted += extra;
                    stats.pass_tokens += extra;
                    draft = nodes.clone();
                    n_block = draft.len();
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
                let mut reject_tok: Option<u32> = None;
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
                        None => {
                            reject_tok = Some(g);
                            break;
                        }
                    }
                }
                if tree_diag {
                    tree_diag_stats.tree_steps += 1;
                    tree_diag_stats.cut_sum += nodes.len();
                    if let Some(g) = reject_tok {
                        let sam_m_ctx = if index.tokens.len() == pos0 {
                            let mut st = index.step_from_end(window[0]);
                            for &ki in &tree_keep[1..] {
                                st = index.step_state(st.0, st.1, window[ki as usize]);
                            }
                            index.context_match(st.0, st.1, g).0
                        } else {
                            0
                        };
                        let parent_tok = if accepted > 0 { Some(window[cur]) } else { None };
                        let kind = classify_tree_rejection(
                            cur,
                            accepted,
                            g,
                            parent_tok,
                            nodes.len(),
                            &diag_precut_nodes,
                            &diag_precut_parents,
                            &tree_cand,
                            &tree_scores,
                            diag_top_k,
                            n_block,
                            sam_m_ctx,
                        );
                        tree_diag_stats.record(accepted, kind);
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
                    tree_is_lookup.iter().filter(|&&b| b).count()
                } else {
                    draft.len() - n_block
                };
                let more_hits = if use_tree {
                    tree_keep.iter().skip(1).filter(|&&i| tree_is_lookup[i as usize - 1]).count()
                } else {
                    accepted.saturating_sub(n_block)
                };
                if n_more > 0 {
                    // For multi-branch tree grafting, normalize against a single-branch cap so
                    // sibling lookup branches cannot depress EMA when one branch hits cleanly.
                    let denom = if use_tree { n_more.min(graft_cfg.max_ext.max(1)) } else { n_more };
                    let hit_rate = (more_hits as f32 / denom as f32).min(1.0);
                    ema = 0.75 * ema + 0.25 * hit_rate;
                }
                let skip_ok_floor = n_draft.min(draft.len());
                cooldown = skipped && accepted < skip_ok_floor;
                stats.lookup_accepted += more_hits;
                if skipped {
                    if n_more > 0 && more_hits == n_more {
                        if n_more < n_draft {
                            lookup_level = lookup_level.max(1).min(max_lookup_level.min(2));
                        } else {
                            let used = LOOKUP_STEPS
                                .iter()
                                .position(|&s| n_draft + s >= n_more)
                                .unwrap_or(max_lookup_level);
                            lookup_level =
                                promote_lookup_level(used, lookup_level, self.opts.lookup_ramp, max_lookup_level);
                        }
                    } else if more_hits >= skip_ok_floor && more_hits >= n_more / 2 {
                        lookup_level = lookup_level.min(3).max(1);
                    } else if more_hits < skip_ok_floor {
                        lookup_level = 0;
                    } else {
                        lookup_level = lookup_level.saturating_sub(1).min(3).max(1);
                    }
                } else if use_tree {
                    // Only warm `lookup_level` when lookup tokens were actually accepted; do not
                    // promote `lookup_level` on non-lookup DFlash-2 hits (prevents false warm skips).
                    if more_hits >= 4 && accepted >= n_block {
                        lookup_level = (lookup_level + 1).min(max_lookup_level.min(3));
                    } else if more_hits == 0 {
                        lookup_level = lookup_level.saturating_sub(1);
                    }
                } else if n_block < n_draft || accepted < n_block {
                    // The block itself was cut short or missed: this is not copied text.
                    lookup_level = lookup_level.saturating_sub(1);
                } else if n_more == 0 {
                    lookup_level = lookup_level.max(1);
                } else if more_hits == n_more {
                    // The level the extension was sized by may be the strong-match one.
                    let used = LOOKUP_STEPS.iter().position(|&s| s >= n_more).unwrap_or(max_lookup_level);
                    lookup_level = promote_lookup_level(used, lookup_level, self.opts.lookup_ramp, max_lookup_level);
                } else if more_hits < n_more / 2 {
                    lookup_level = lookup_level.saturating_sub(1).min(3).max(1);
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
        if tree_diag && tree_diag_stats.tree_steps > 0 {
            eprintln!("{}", tree_diag_stats.format_summary());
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

    fn verify_tree_invariants(tokens: &[u32], parents: &[u8], logps: &[f32], max_depth: usize) {
        assert_eq!(tokens.len(), parents.len());
        assert_eq!(tokens.len(), logps.len());
        assert!(tokens.len() < GLM_MAX_TREE);
        let mut depths = vec![0usize; tokens.len() + 1];
        let mut edges = std::collections::HashSet::new();
        for i in 0..tokens.len() {
            let p = parents[i] as usize;
            assert!(p <= i, "parent {p} must precede node {}", i + 1);
            let d = depths[p] + 1;
            assert!(d <= max_depth && d < GLM_TREE_DEPTH, "depth {d} exceeds limit {max_depth}");
            depths[i + 1] = d;
            assert!(
                edges.insert((p, tokens[i])),
                "duplicate sibling edge (parent={p}, tok={})",
                tokens[i]
            );
            if i > 0 {
                assert!(
                    logps[i] <= logps[i - 1] + 1e-5,
                    "logps not monotone at {i}: {} > {}",
                    logps[i],
                    logps[i - 1]
                );
            }
        }
    }

    #[test]
    fn incremental_tail_and_overlap() {
        let text = [4, 1, 2, 3, 7, 1, 2, 3, 9, 1, 2, 3, 7, 1, 2, 3];
        let mut index = SamLookup::default();
        for i in 0..=text.len() {
            index.update(&text[..i]);
            for j in i..=text.len() {
                for min_m in [1usize, 2, 3, 4] {
                    let (want, n) = lookup_continuation(&text[..j], min_m, 8);
                    let (got, m) = index.query(&text[..i], &text[i..j], min_m, 8);
                    assert_eq!(got, want, "i={i} j={j} min_m={min_m}");
                    assert_eq!(m, n, "match len mismatch i={i} j={j} min_m={min_m}");
                }
            }
        }
    }

    #[test]
    fn sam_no_eviction_unlimited_match_and_rollback() {
        // Construct a long prompt (>30 occurrences of a common trigram [1,2,3]) so a 16-entry
        // ring buffer would evict the earliest 40-token passage, then verify SamLookup still
        // finds the full 40-token match (> old LOOKUP_MAX_MATCH=32 cap).
        let mut seq = Vec::new();
        let passage: Vec<u32> = (100..140).collect();
        seq.extend_from_slice(&[1, 2, 3]);
        seq.extend_from_slice(&passage);
        seq.extend_from_slice(&[999, 998, 997]);
        // Repeat the common trigram [1,2,3] 30 times with different noise after it.
        for rep in 0..30u32 {
            seq.extend_from_slice(&[1, 2, 3, 500 + rep, 600 + rep]);
        }
        // Now append [1, 2, 3] + first 39 tokens of `passage`, and query with the 40th token as tail.
        seq.extend_from_slice(&[1, 2, 3]);
        seq.extend_from_slice(&passage[..39]);

        let mut sam = SamLookup::default();
        sam.update(&seq);
        let tail = [passage[39]];
        let (cont, mlen) = sam.query(&seq, &tail, 3, 8);
        // Matched [1,2,3] + 40 passage tokens = 43 tokens (> 32)!
        assert_eq!(mlen, 43);
        assert_eq!(cont, vec![999, 998, 997, 1, 2, 3, 500, 600]);

        // Rollback/truncate test: shrink & replace history, verify exact agreement with brute force.
        let replaced = [7u32, 8, 9, 10, 7, 8, 9, 20, 7, 8];
        sam.update(&replaced);
        let (cont2, mlen2) = sam.query(&replaced, &[9], 2, 4);
        assert_eq!(mlen2, 3);
        assert_eq!(cont2, vec![20, 7, 8, 9]);

        // Clear/reset produces empty state.
        sam.clear();
        assert_eq!(sam.query(&[], &[9], 1, 4), (vec![], 0));
    }

    #[test]
    fn sam_fuzz_matches_brute_force() {
        let mut seed = 0x1234_5678u32;
        let mut next_u32 = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 16
        };
        for alphabet in [2u32, 4, 8] {
            let text: Vec<u32> = (0..64).map(|_| next_u32() % alphabet).collect();
            let mut sam = SamLookup::default();
            for split in [0usize, 1, 8, 17, 32, 49, 60, 64] {
                sam.update(&text[..split]);
                for end in split..=text.len() {
                    let (want, wn) = lookup_continuation(&text[..end], 2, 10);
                    let (got, gn) = sam.query(&text[..split], &text[split..end], 2, 10);
                    assert_eq!(got, want, "alpha={alphabet} split={split} end={end}");
                    assert_eq!(gn, wn, "alpha={alphabet} split={split} end={end}");
                }
            }
        }
    }

    #[test]
    fn cold_skip_ramp_prevents_t128_explosions() {
        // Cold (lookup_level = 0): matched=10 (< skip_min=12) does not skip.
        assert_eq!(skip_draft_limit(10, 127, 0, 3, 3, 12, 47, 15, false), None);
        // Cold (lookup_level = 0): moderate match=12..15 probes cheaply at cold_cap=47 (T048), NOT 127.
        assert_eq!(skip_draft_limit(12, 127, 0, 3, 3, 12, 47, 15, false), Some(47));
        assert_eq!(skip_draft_limit(15, 127, 0, 3, 3, 12, 47, 15, false), Some(47));
        // Cold with very strong 16+ token verbatim match jumps straight to 127 without chopping the run.
        assert_eq!(skip_draft_limit(16, 127, 0, 3, 3, 12, 47, 15, false), Some(127));
        // Cooldown blocks skipping completely.
        assert_eq!(skip_draft_limit(30, 127, 3, 3, 3, 12, 47, 15, true), None);
        // Warm verified copy streaks (lookup_level >= 1) unlock full 127-token pass.
        assert_eq!(skip_draft_limit(8, 127, 1, 3, 3, 12, 47, 15, false), Some(127));
        assert_eq!(skip_draft_limit(6, 127, 2, 3, 3, 12, 47, 15, false), Some(127));
        assert_eq!(skip_draft_limit(6, 127, 3, 3, 3, 12, 47, 15, false), Some(127));
        // Proposal shorter than n_draft never skips.
        assert_eq!(skip_draft_limit(20, 10, 3, 3, 3, 12, 47, 15, false), None);
    }

    #[test]
    fn unified_multi_branch_leaf_grafting_and_depth_limit() {
        // History has two distinct copied spans:
        //   Span A: [100, 101, 102, 103] -> [201, 202, 203, 204, 205, 206, 207, 208]
        //   Span B: [100, 101, 302, 303] -> [401, 402, 403, 404, 405]
        let mut history = vec![
            100, 101, 102, 103, 201, 202, 203, 204, 205, 206, 207, 208, 999,
            100, 101, 302, 303, 401, 402, 403, 404, 405, 998,
            100,
        ];
        let anchor = 101u32;
        let mut sam = SamLookup::default();
        sam.update(&history);

        // 2-slot DFlash-2 lattice (top_k=2):
        //   slot 0: 102 (p=0.55) or 302 (p=0.45)
        //   slot 1 after 102: 103 (p=0.95) or 900 (p=0.05)
        //   slot 1 after 302: 303 (p=0.95) or 901 (p=0.05)
        // Both leaves (102->103 and 302->303) enter 4-gram SAM matches in `history`!
        let cand = [102u32, 302, 103, 303];
        let l = |p: f32| p.ln();
        let scores = [
            l(0.55), l(0.45), l(0.55), l(0.45),
            l(0.95), l(0.05), l(0.05), l(0.95),
        ];
        let graft_cfg = UnifiedGraftConfig {
            enabled: true,
            min_match: 4,
            max_ext: 16,
            max_branches: 8,
            max_multi_cands: 3,
            prob_scale: 1.0,
            allow_bigram_topk: true,
            ..UnifiedGraftConfig::disabled()
        };
        let (tokens, parents, logps, is_lookup) = build_hybrid_tree(
            &cand,
            &scores,
            2,
            2,
            31,
            GLM_TREE_DEPTH - 1,
            TreeCalibration::uncalibrated(),
            None,
            Some(&sam),
            &history,
            anchor,
            graft_cfg,
            0.8,
        );
        verify_tree_invariants(&tokens, &parents, &logps, GLM_TREE_DEPTH - 1);
        // Both Span A (201..208) AND Span B (401..405) must be grafted onto their respective leaves!
        assert!(tokens.contains(&201) && tokens.contains(&208), "missing Span A leaf graft: {tokens:?}");
        assert!(tokens.contains(&401) && tokens.contains(&405), "missing Span B leaf graft: {tokens:?}");
        assert!(is_lookup.iter().any(|&b| b));

        // Verify strict depth <= GLM_TREE_DEPTH - 1 even with a 50-token match extending past depth 15.
        history.clear();
        for t in 1..=60u32 {
            history.push(t);
        }
        history.extend_from_slice(&[1, 2, 3, 4]);
        sam.update(&history);
        let (toks2, pars2, lps2, _) = build_hybrid_tree(
            &[6u32, 70, 7, 71],
            &[l(0.9), l(0.1), l(0.9), l(0.1), l(0.9), l(0.1), l(0.5), l(0.5)],
            2,
            2,
            63,
            GLM_TREE_DEPTH - 1,
            TreeCalibration::uncalibrated(),
            None,
            Some(&sam),
            &history,
            5,
            UnifiedGraftConfig { max_ext: 31, ..graft_cfg },
            0.9,
        );
        verify_tree_invariants(&toks2, &pars2, &lps2, GLM_TREE_DEPTH - 1);
        // Also verify smaller max_depth clamp (e.g. near ctx_len boundary).
        let (toks3, pars3, lps3, _) = build_hybrid_tree(
            &[6u32, 70, 7, 71],
            &[l(0.9), l(0.1), l(0.9), l(0.1), l(0.9), l(0.1), l(0.5), l(0.5)],
            2,
            2,
            63,
            5,
            TreeCalibration::uncalibrated(),
            None,
            Some(&sam),
            &history,
            5,
            UnifiedGraftConfig { max_ext: 31, ..graft_cfg },
            0.9,
        );
        verify_tree_invariants(&toks3, &pars3, &lps3, 5);
    }

    #[test]
    fn calibrated_scoring_lse_tail_and_adaptive_cut() {
        // 3 slots, top_k=2. Slot 0 has two close candidates; slot 1 is certain inside top-2.
        let cand = [10u32, 11, 20, 21, 30, 31];
        let scores = [
            2.0f32, 1.5, 2.0, 1.5,
            4.0, 0.0, 4.0, 0.0,
            4.0, 0.0, 4.0, 0.0,
        ];
        let cal = TreeCalibration {
            temp: 0.85,
            depth_penalty: 0.08,
            slot_decay: 0.02,
            lse_weight: 1.0,
            ..TreeCalibration::uncalibrated()
        };

        // Without lse_top_m vs with high lse_top_m (meaning lots of probability mass outside top_k):
        let (t0, p0, lp0) = ranked_tree_scored(&cand, &scores, 2, 3, 12, cal, None);
        let lse_high = [6.0f32, 6.0, 6.0];
        let (t1, p1, lp1) = ranked_tree_scored(&cand, &scores, 2, 3, 12, cal, Some(&lse_high));
        verify_tree_invariants(&t0, &p0, &lp0, GLM_TREE_DEPTH - 1);
        verify_tree_invariants(&t1, &p1, &lp1, GLM_TREE_DEPTH - 1);
        // True tail mass must lower calibrated node probabilities.
        assert!(lp1[0] < lp0[0], "lse_top_m tail penalty should reduce logp: {} vs {}", lp1[0], lp0[0]);

        // Adaptive tree cut: with flat 5090 latency curve, medium-entropy 63-node tree selects k=63
        // (or 47), whereas with v3 cliff curve it stays at k=31; confident tree cuts at k=15.
        let medium_logps: Vec<f32> = (0..63).map(|i| -0.35 - 0.055 * (i as f32)).collect();
        let cut_v3 = adaptive_tree_cut(&medium_logps, 63, 1.85, TreeLatencyCurve::V3_DEFAULT);
        let cut_flat = adaptive_tree_cut(&medium_logps, 63, 1.20, TreeLatencyCurve::FLAT_5090);
        assert!(cut_v3 <= 31, "v3 cliff should block k=47/63, got {cut_v3}");
        assert!(cut_flat >= 47, "flat 5090 curve should unlock k=47/63, got {cut_flat}");

        let confident_logps: Vec<f32> = (0..63).map(|i| if i < 15 { -0.05 * (i as f32 + 1.0) } else { -6.0 }).collect();
        assert_eq!(adaptive_tree_cut(&confident_logps, 63, 1.20, TreeLatencyCurve::FLAT_5090), 15);
    }

    #[test]
    fn bigram_topk_confirmation_and_shared_edge_extension() {
        // History contains bigram [10, 20] followed by [30, 31, 32, 33].
        // At root (history ends with 10, anchor = 20), match_len == 2.
        let history = [5u32, 10, 20, 30, 31, 32, 33, 99, 10];
        let anchor = 20u32;
        let mut sam = SamLookup::default();
        sam.update(&history);
        let l = |p: f32| p.ln();
        let graft_cfg = UnifiedGraftConfig {
            enabled: true,
            min_match: 4,
            max_ext: 8,
            max_branches: 4,
            max_multi_cands: 3,
            prob_scale: 1.0,
            allow_bigram_topk: true,
            ..UnifiedGraftConfig::disabled()
        };

        // Case 1: 30 IS in DFlash-2 slot-0 top_k -> bigram confirmed, shares edge 30 and extends 31..33!
        let cand_hit = [30u32, 80, 90, 91];
        let scores = [l(0.7), l(0.3), l(0.7), l(0.3), l(0.6), l(0.4), l(0.6), l(0.4)];
        let (toks, pars, lps, is_lk) = build_hybrid_tree(
            &cand_hit,
            &scores,
            2,
            2,
            15,
            GLM_TREE_DEPTH - 1,
            TreeCalibration::uncalibrated(),
            None,
            Some(&sam),
            &history,
            anchor,
            graft_cfg,
            0.5,
        );
        verify_tree_invariants(&toks, &pars, &lps, GLM_TREE_DEPTH - 1);
        assert!(toks.contains(&31) && toks.contains(&32), "expected bigram-confirmed extension: {toks:?}");
        // Shared root edge 30 must be marked non-lookup-only (not duplicated).
        let idx30 = toks.iter().position(|&t| t == 30).unwrap();
        assert!(!is_lk[idx30]);

        // Case 2: 30 is NOT in DFlash-2 slot-0 top_k -> unconfirmed bigram must NOT graft!
        let cand_miss = [77u32, 80, 90, 91];
        let (toks2, pars2, lps2, is_lk2) = build_hybrid_tree(
            &cand_miss,
            &scores,
            2,
            2,
            15,
            GLM_TREE_DEPTH - 1,
            TreeCalibration::uncalibrated(),
            None,
            Some(&sam),
            &history,
            anchor,
            graft_cfg,
            0.5,
        );
        verify_tree_invariants(&toks2, &pars2, &lps2, GLM_TREE_DEPTH - 1);
        assert!(!toks2.contains(&30) && !is_lk2.iter().any(|&b| b), "unconfirmed bigram should not graft: {toks2:?}");
    }

    #[test]
    fn multi_continuation_sam_branches_distinct_continuations() {
        // Repeated 4-gram [10, 11, 12, 13] appears three times with THREE distinct continuations:
        //   [201, 202, 203], [301, 302, 303], and [401, 402, 403] (most recent).
        let history = [
            10u32, 11, 12, 13, 201, 202, 203, 990,
            10, 11, 12, 13, 301, 302, 303, 991,
            10, 11, 12, 13, 401, 402, 403, 992,
            10, 11, 12,
        ];
        let anchor = 13u32;
        let mut sam = SamLookup::default();
        sam.update(&history);
        let l = |p: f32| p.ln();
        let cand = [800u32, 801, 802, 803];
        let scores = [l(0.5), l(0.5), l(0.5), l(0.5), l(0.5), l(0.5), l(0.5), l(0.5)];
        let graft_multi = UnifiedGraftConfig {
            enabled: true,
            min_match: 4,
            max_ext: 4,
            max_branches: 8,
            max_multi_cands: 3,
            prob_scale: 1.0,
            allow_bigram_topk: true,
            ..UnifiedGraftConfig::disabled()
        };
        let (toks, pars, lps, _) = build_hybrid_tree(
            &cand,
            &scores,
            2,
            2,
            31,
            GLM_TREE_DEPTH - 1,
            TreeCalibration::uncalibrated(),
            None,
            Some(&sam),
            &history,
            anchor,
            graft_multi,
            0.8,
        );
        verify_tree_invariants(&toks, &pars, &lps, GLM_TREE_DEPTH - 1);
        // All 3 distinct continuations (401->402, 301->302, 201->202) should branch under root!
        assert!(toks.contains(&401) && toks.contains(&402), "missing primary cont: {toks:?}");
        assert!(toks.contains(&301) && toks.contains(&302), "missing 2nd cont: {toks:?}");
        assert!(toks.contains(&201) && toks.contains(&202), "missing 3rd cont: {toks:?}");

        // With max_multi_cands = 1 (LOOPY_GLIMMER_GRAFT_MULTI=0), only the most recent (401) sprouts.
        let (toks1, pars1, lps1, _) = build_hybrid_tree(
            &cand,
            &scores,
            2,
            2,
            31,
            GLM_TREE_DEPTH - 1,
            TreeCalibration::uncalibrated(),
            None,
            Some(&sam),
            &history,
            anchor,
            UnifiedGraftConfig { max_multi_cands: 1, ..graft_multi },
            0.8,
        );
        verify_tree_invariants(&toks1, &pars1, &lps1, GLM_TREE_DEPTH - 1);
        assert!(toks1.contains(&401) && !toks1.contains(&301) && !toks1.contains(&201));
    }

    #[test]
    fn latency_curve_parsing_and_sam_long_repeat() {
        assert_eq!(TreeLatencyCurve::parse("flat").ms, TreeLatencyCurve::FLAT_5090.ms);
        assert_eq!(TreeLatencyCurve::parse("v3").ms, TreeLatencyCurve::V3_DEFAULT.ms);
        let p5 = TreeLatencyCurve::parse("9.1, 9.3, 9.5, 9.8, 10.1");
        assert_eq!(&p5.ms[..5], &[9.1, 9.3, 9.5, 9.8, 10.1]);
        assert!(p5.ms[5] > p5.ms[4] && p5.ms[6] > p5.ms[5]);
        let p7 = TreeLatencyCurve::parse("9.0, 9.2, 9.4, 9.7, 10.0, 10.5, 11.2");
        assert_eq!(p7.ms, [9.0, 9.2, 9.4, 9.7, 10.0, 10.5, 11.2]);
        assert_eq!(TreeLatencyCurve::parse("invalid").ms, TreeLatencyCurve::DEFAULT_5090.ms);

        // Min-k floor enforces minimum tree size (e.g. R032 when R016..R032 is flat).
        let steep_logps: Vec<f32> = (0..63).map(|i| if i < 15 { -0.05 * (i as f32 + 1.0) } else { -8.0 }).collect();
        assert_eq!(adaptive_tree_cut_with_min(&steep_logps, 63, 1.35, TreeLatencyCurve::DEFAULT_5090, 15), 15);
        assert_eq!(adaptive_tree_cut_with_min(&steep_logps, 63, 1.35, TreeLatencyCurve::DEFAULT_5090, 31), 31);

        // Adaptive tree cut supports k=95 and k=127 when logps/room allow and R096/R128 are flat.
        let wide_logps: Vec<f32> = (0..127).map(|i| -0.6 - 0.02 * (i as f32)).collect();
        let cut_wide = adaptive_tree_cut(&wide_logps, 127, 1.0, p7);
        assert!(cut_wide >= 95, "expected flat R096/R128 to pick >=95, got {cut_wide}");
        let cut_v3 = adaptive_tree_cut(&wide_logps, 127, 1.85, TreeLatencyCurve::V3_DEFAULT);
        assert!(cut_v3 <= 63, "v3 cliff should avoid k=95/127, got {cut_v3}");

        // Pathological long repeat: 2048 identical tokens should complete fast with exact match len 2048.
        let rep = vec![42u32; 2048];
        let mut sam = SamLookup::default();
        sam.update(&rep);
        let (cont, mlen) = sam.query(&rep, &[42], 3, 16);
        assert_eq!(mlen, 2048);
        assert_eq!(cont, vec![42]);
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

    #[test]
    fn select_depth1_fork_boundaries() {
        let l = |p: f32| p.ln();
        let cand = [100u32, 200, 300, 400];
        // 0.45 / 0.35 / 0.15 / 0.05 -> triggers (p1 < 0.55 && p2 >= 0.25) and returns top2=200.
        let s_fork = [l(0.45), l(0.35), l(0.15), l(0.05)];
        assert_eq!(select_depth1_fork(&cand, &s_fork, 4, 0.55, 0.25), Some(200));

        // 0.60 / 0.30 / 0.05 / 0.05 -> confident top1 (p1 >= 0.55), must NOT trigger.
        let s_conf = [l(0.60), l(0.30), l(0.05), l(0.05)];
        assert_eq!(select_depth1_fork(&cand, &s_conf, 4, 0.55, 0.25), None);

        // 0.35 / 0.22 / 0.22 / 0.21 -> flat entropy (p2 < 0.25), must NOT trigger.
        let s_flat = [l(0.35), l(0.22), l(0.22), l(0.21)];
        assert_eq!(select_depth1_fork(&cand, &s_flat, 4, 0.55, 0.25), None);

        // Unsorted scores: cand[2] = 300 is top1 (0.48), cand[0] = 100 is top2 (0.32).
        let s_unsorted = [l(0.32), l(0.10), l(0.48), l(0.10)];
        assert_eq!(select_depth1_fork(&cand, &s_unsorted, 4, 0.55, 0.25), Some(100));
    }

    #[test]
    fn secondary_depth1_fork_replaces_unconditioned_branch() {
        let l = |p: f32| p.ln();
        // Block 1: 3 slots, top_k = 2.
        // Slot 0: 10 (p=0.50), 20 (p=0.50).
        // Slot 1 unconditioned: after 10 -> 11 (0.9), after 20 -> 999 (0.9) [unconditioned].
        // Slot 2 unconditioned: after 11 -> 12 (0.9), after 999 -> 998 (0.9).
        let cand1 = [10u32, 20, 11, 999, 12, 998];
        let scores1 = [
            // slot 0 (pred 0, pred 1)
            l(0.50), l(0.50), l(0.50), l(0.50),
            // slot 1: pred 0 (=10) favors 11; pred 1 (=20) favors 999
            l(0.90), l(0.10), l(0.10), l(0.90),
            // slot 2: pred 0 (=11) favors 12; pred 1 (=999) favors 998
            l(0.90), l(0.10), l(0.10), l(0.90),
        ];

        // Secondary fork lattice conditioned on [anchor, 20]: 2 slots, top_k = 2.
        // Slot 0 (depth 2 under 20): 21 (0.92), 29 (0.08).
        // Slot 1 (depth 3 under 21): 22 (0.92), 28 (0.08).
        let cand2 = [21u32, 29, 22, 28];
        let scores2 = [
            l(0.92), l(0.08), l(0.92), l(0.08),
            l(0.92), l(0.08), l(0.50), l(0.50),
        ];
        let sec = SecondaryLattice {
            attach: SecondaryAttach::Depth1Fork { fork_tok: 20 },
            cand: &cand2,
            scores: &scores2,
            top_k: 2,
            n_slots: 2,
            lse_top_m: None,
        };
        let no_graft = UnifiedGraftConfig::disabled();
        let (toks, pars, lps, _) = build_hybrid_tree_with_secondary(
            &cand1,
            &scores1,
            2,
            3,
            15,
            GLM_TREE_DEPTH - 1,
            TreeCalibration::uncalibrated(),
            None,
            Some(&sec),
            None,
            &[],
            0,
            no_graft,
            0.5,
        );
        verify_tree_invariants(&toks, &pars, &lps, GLM_TREE_DEPTH - 1);
        // Primary branch 10 -> 11 -> 12 must remain intact.
        assert!(toks.contains(&10) && toks.contains(&11) && toks.contains(&12), "missing primary branch: {toks:?}");
        // Fork branch 20 -> 21 -> 22 must be grafted under 20, and unconditioned 999/998 must NOT appear under 20!
        let n20 = (toks.iter().position(|&t| t == 20).unwrap() + 1) as u8;
        let idx21 = toks.iter().position(|&t| t == 21).expect("missing conditioned fork token 21");
        assert_eq!(pars[idx21], n20);
        let idx22 = toks.iter().position(|&t| t == 22).expect("missing conditioned fork token 22");
        assert_eq!(pars[idx22], (idx21 + 1) as u8);
        assert!(
            !toks.iter().enumerate().any(|(i, &t)| pars[i] == n20 && t == 999),
            "unconditioned token 999 should not expand under fork_tok 20: {toks:?}"
        );
    }

    #[test]
    fn secondary_depth_end_leaf_chains_2_blocks_and_preserves_block1_tree() {
        let l = |p: f32| p.ln();
        // Block 1: 15 slots, top_k = 2.
        // Slot 0 has a genuine Block-1 branch: 101 (0.72) vs 501 (0.28).
        // Slots 1..14 have high confidence (0.97) along greedy spine 101..=115.
        let n_slots = 15usize;
        let top_k = 2usize;
        let mut cand1 = vec![0u32; n_slots * top_k];
        let mut scores1 = vec![0.0f32; n_slots * top_k * top_k];
        let mut spine_tokens = [0u32; GLM_MAX_BLOCK];
        for s in 0..n_slots {
            let main_tok = 101 + s as u32;
            let alt_tok = 501 + s as u32;
            spine_tokens[s] = main_tok;
            cand1[s * top_k] = main_tok;
            cand1[s * top_k + 1] = alt_tok;
            let (p0, p1) = if s == 0 { (0.72, 0.28) } else { (0.97, 0.03) };
            for pred in 0..top_k {
                let at = s * top_k * top_k + pred * top_k;
                scores1[at] = l(p0);
                scores1[at + 1] = l(p1);
            }
        }
        // Block 2: 15 slots (depths 16..=30), greedy tokens 201..=215 with p = 0.96.
        let mut cand2 = vec![0u32; n_slots * top_k];
        let mut scores2 = vec![0.0f32; n_slots * top_k * top_k];
        for s in 0..n_slots {
            cand2[s * top_k] = 201 + s as u32;
            cand2[s * top_k + 1] = 601 + s as u32;
            for pred in 0..top_k {
                let at = s * top_k * top_k + pred * top_k;
                scores2[at] = l(0.96);
                scores2[at + 1] = l(0.04);
            }
        }
        let sec = SecondaryLattice {
            attach: SecondaryAttach::DepthEndLeaf {
                spine_tokens,
                spine_len: n_slots,
                attach_logp_bias: -0.35,
            },
            cand: &cand2,
            scores: &scores2,
            top_k,
            n_slots,
            lse_top_m: None,
        };
        let no_graft = UnifiedGraftConfig::disabled();
        let (toks, pars, lps, _) = build_hybrid_tree_with_secondary(
            &cand1,
            &scores1,
            top_k,
            n_slots,
            47,
            GLM_TREE_DEPTH - 1,
            TreeCalibration::uncalibrated(),
            None,
            Some(&sec),
            None,
            &[],
            0,
            no_graft,
            0.5,
        );
        verify_tree_invariants(&toks, &pars, &lps, GLM_TREE_DEPTH - 1);
        // Block 1's depth-1 branch 501 MUST be preserved alongside the 2-block spine!
        assert!(toks.contains(&501), "Block-1 branch 501 must be preserved: {toks:?}");
        // Block 1 spine ends at 115 (depth 15), and Block 2 attaches 201..=215 (depths 16..=30)!
        let n115 = (toks.iter().position(|&t| t == 115).expect("missing depth-15 spine leaf 115") + 1) as u8;
        let idx201 = toks.iter().position(|&t| t == 201).expect("missing Block-2 depth-16 token 201");
        assert_eq!(pars[idx201], n115);
        assert!(toks.contains(&215), "missing Block-2 depth-30 token 215: {toks:?}");

        // Verify strict clamping when max_depth = 20 (Block 2 must stop at depth 20 = token 205).
        let (toks_c, pars_c, lps_c, _) = build_hybrid_tree_with_secondary(
            &cand1,
            &scores1,
            top_k,
            n_slots,
            47,
            20,
            TreeCalibration::uncalibrated(),
            None,
            Some(&sec),
            None,
            &[],
            0,
            no_graft,
            0.5,
        );
        verify_tree_invariants(&toks_c, &pars_c, &lps_c, 20);
        assert!(toks_c.contains(&205) && !toks_c.contains(&206), "expected clamp at depth 20: {toks_c:?}");
    }

    #[test]
    fn secondary_depth1_fork_with_sam_shared_edge_never_leaks_unconditioned_children() {
        let l = |p: f32| p.ln();
        // History has an exact 6-token match ending in [anchor=100] -> [20, 21, 777, 778]
        // so SAM pops fork_tok=20 at root BEFORE DFlash-2 Draft(slot=0, cand_idx=1) pops!
        let history = [1u32, 2, 3, 4, 5, 100, 20, 21, 777, 778, 999, 1, 2, 3, 4, 5];
        let anchor = 100u32;
        let mut sam = SamLookup::default();
        sam.update(&history);

        // Block 1: slot 0 has 10 (0.52) and 20 (0.48). Unconditioned after 20 is 888!
        let cand1 = [10u32, 20, 11, 888];
        let scores1 = [
            l(0.52), l(0.48), l(0.52), l(0.48),
            l(0.90), l(0.10), l(0.10), l(0.90),
        ];
        // Fork conditioned lattice on [anchor, 20]: slot 0 -> 21 (0.90), 25 (0.10); slot 1 -> 22 (0.90), 26 (0.10).
        let cand2 = [21u32, 25, 22, 26];
        let scores2 = [
            l(0.90), l(0.10), l(0.90), l(0.10),
            l(0.90), l(0.10), l(0.50), l(0.50),
        ];
        let sec = SecondaryLattice {
            attach: SecondaryAttach::Depth1Fork { fork_tok: 20 },
            cand: &cand2,
            scores: &scores2,
            top_k: 2,
            n_slots: 2,
            lse_top_m: None,
        };
        let graft_cfg = UnifiedGraftConfig {
            enabled: true,
            min_match: 4,
            max_ext: 6,
            max_branches: 4,
            max_multi_cands: 2,
            prob_scale: 1.0,
            allow_bigram_topk: false,
            ..UnifiedGraftConfig::disabled()
        };
        let (toks, pars, lps, is_lk) = build_hybrid_tree_with_secondary(
            &cand1,
            &scores1,
            2,
            2,
            23,
            GLM_TREE_DEPTH - 1,
            TreeCalibration::uncalibrated(),
            None,
            Some(&sec),
            Some(&sam),
            &history,
            anchor,
            graft_cfg,
            0.9,
        );
        verify_tree_invariants(&toks, &pars, &lps, GLM_TREE_DEPTH - 1);
        let idx20 = toks.iter().position(|&t| t == 20).expect("missing fork_tok 20");
        let n20 = (idx20 + 1) as u8;
        // Shared edge 20 is confirmed by Draft -> non-lookup-only.
        assert!(!is_lk[idx20]);
        // Unconditioned Block-1 child 888 must NEVER appear under 20!
        assert!(
            !toks.iter().enumerate().any(|(i, &t)| pars[i] == n20 && t == 888),
            "unconditioned 888 leaked under SAM-first fork_tok 20: {toks:?}"
        );
        // Both conditioned continuation (21 -> 22) AND SAM continuation (21 -> 777) share edge 21!
        let idx21 = toks.iter().position(|&t| t == 21).expect("missing shared child 21");
        let n21 = (idx21 + 1) as u8;
        assert_eq!(pars[idx21], n20);
        assert!(toks.iter().enumerate().any(|(i, &t)| pars[i] == n21 && t == 22), "missing conditioned 22: {toks:?}");
        assert!(toks.iter().enumerate().any(|(i, &t)| pars[i] == n21 && t == 777), "missing SAM 777: {toks:?}");
    }

    #[test]
    fn t256_verbatim_skip_ramp_and_promotion() {
        // Cold probes (used <= 2: T048 / T064) must NEVER jump straight to level 4 (T256).
        assert_eq!(promote_lookup_level(2, 0, 2, 4), 3);
        assert_eq!(promote_lookup_level(1, 0, 2, 4), 3);
        // A fully verified T128 pass (used == 3) promotes to level 4 (T256) when enabled.
        assert_eq!(promote_lookup_level(3, 0, 2, 4), 4);
        assert_eq!(promote_lookup_level(3, 3, 2, 4), 4);
        // When max_lookup_level == 3 (T256 disabled), cap stays at 3.
        assert_eq!(promote_lookup_level(3, 3, 2, 3), 3);

        // Cold skip never jumps straight to T256 even on huge matches (`matched = 80`).
        assert_eq!(skip_draft_limit(80, 300, 0, 3, 4, 12, 47, 15, false), Some(127));
        // Warm level 1/2 with moderate match stays at T128.
        assert_eq!(skip_draft_limit(20, 300, 2, 3, 4, 12, 47, 15, false), Some(127));
        // Warm level >= 2 with >= 64 consecutive exact matched tokens unlocks T256 (255 tokens).
        assert_eq!(skip_draft_limit(64, 300, 2, 3, 4, 12, 47, 15, false), Some(255));
        // Verified full T128 (lookup_level == 4) unlocks T256 when continuing match >= 12.
        assert_eq!(skip_draft_limit(12, 300, 4, 3, 4, 12, 47, 15, false), Some(255));
        assert_eq!(skip_draft_limit(128, 300, 4, 3, 4, 12, 47, 15, false), Some(255));
        // Short 8-token match after T128 falls back safely to T128 instead of blasting T256.
        assert_eq!(skip_draft_limit(8, 300, 4, 3, 4, 12, 47, 15, false), Some(127));
        // Clamped cleanly by available proposal length.
        assert_eq!(skip_draft_limit(128, 180, 4, 3, 4, 12, 47, 15, false), Some(180));
        // Disabled (`max_lookup_level == 3`) never exceeds 127.
        assert_eq!(skip_draft_limit(128, 300, 3, 3, 3, 12, 47, 15, false), Some(127));
    }

    #[test]
    fn sam_exact_occ_and_context_match_fuzz() {
        let mut seed = 0x9E37_79B9u32;
        let mut next_u32 = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 16
        };
        for alphabet in [2u32, 4, 7] {
            let text: Vec<u32> = (0..48).map(|_| next_u32() % alphabet).collect();
            let mut sam = SamLookup::default();
            for prefix_len in [1usize, 5, 16, 31, 47] {
                let hist = &text[..prefix_len];
                sam.update(hist);
                // Test stepping with several anchor tokens and checking every candidate tok.
                for anchor in 0..alphabet {
                    let (st, m) = sam.step_from_end(anchor);
                    let mut ctx_seq = hist.to_vec();
                    ctx_seq.push(anchor);
                    for tok in 0..alphabet {
                        let (got_m, got_next, got_ctx) = sam.context_match(st, m, tok);
                        // Brute-force longest suffix of `ctx_seq` that appeared before `tok` in `hist`.
                        let mut want_m = 0usize;
                        for l in (1..=ctx_seq.len().min(hist.len())).rev() {
                            let suf = &ctx_seq[ctx_seq.len() - l..];
                            let found = (0..hist.len().saturating_sub(l)).any(|i| &hist[i..i + l] == suf && hist[i + l] == tok);
                            if found {
                                want_m = l;
                                break;
                            }
                        }
                        if want_m == 0 {
                            assert_eq!((got_m, got_next, got_ctx), (0, 0, 0));
                        } else {
                            let suf = &ctx_seq[ctx_seq.len() - want_m..];
                            let want_next = (0..hist.len().saturating_sub(want_m))
                                .filter(|&i| &hist[i..i + want_m] == suf && hist[i + want_m] == tok)
                                .count() as u32;
                            let want_ctx = (0..hist.len().saturating_sub(want_m))
                                .filter(|&i| &hist[i..i + want_m] == suf)
                                .count() as u32;
                            assert_eq!(
                                (got_m, got_next, got_ctx),
                                (want_m, want_next, want_ctx),
                                "alpha={alphabet} prefix={prefix_len} anchor={anchor} tok={tok}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn within_prompt_context_prior_reweights_heap_without_graft() {
        // Prompt repeats 2-gram [10, 20] -> 300 three times; candidate 300 is rank 2 in DFlash-2
        // (slightly below 400 which never appeared in context).
        let history = [10u32, 20, 300, 91, 10, 20, 300, 92, 10, 20, 300, 93, 10];
        let anchor = 20u32;
        let mut sam = SamLookup::default();
        sam.update(&history);

        let l = |p: f32| p.ln();
        // Slot 0: 400 (0.52) vs 300 (0.48); slot 1: 401/301.
        let cand = [400u32, 300, 401, 301];
        let scores = [
            l(0.52), l(0.48), l(0.52), l(0.48),
            l(0.90), l(0.10), l(0.10), l(0.90),
        ];
        let no_graft = UnifiedGraftConfig::disabled();

        // Baseline (context_prior = 0.0): 400 pops first.
        let (t0, p0, lp0, _) = build_hybrid_tree(
            &cand,
            &scores,
            2,
            2,
            4,
            GLM_TREE_DEPTH - 1,
            TreeCalibration::uncalibrated(),
            None,
            Some(&sam),
            &history,
            anchor,
            no_graft,
            0.35,
        );
        verify_tree_invariants(&t0, &p0, &lp0, GLM_TREE_DEPTH - 1);
        assert_eq!(t0[0], 400);

        // With within-prompt context prior (`LOOPY_GLIMMER_CONTEXT_PRIOR=0.6`):
        // 300 (3/3 exact 2-gram continuation in-context!) overtakes 400 even with SAM graft off!
        let cal_prior = TreeCalibration {
            context_prior: 0.6,
            context_prior_min_m: 2,
            ..TreeCalibration::uncalibrated()
        };
        let (t1, p1, lp1, _) = build_hybrid_tree(
            &cand,
            &scores,
            2,
            2,
            4,
            GLM_TREE_DEPTH - 1,
            cal_prior,
            None,
            Some(&sam),
            &history,
            anchor,
            no_graft,
            0.35,
        );
        verify_tree_invariants(&t1, &p1, &lp1, GLM_TREE_DEPTH - 1);
        assert_eq!(t1[0], 300, "context prior should promote in-context 300 above 400: {t1:?}");
        // Sibling probabilities remain strictly normalized (< 0 logp, sum of slot-0 exp(lp) == 1.0).
        let idx300 = t1.iter().position(|&t| t == 300).unwrap();
        let idx400 = t1.iter().position(|&t| t == 400).unwrap();
        let p_sum = lp1[idx300].exp() + lp1[idx400].exp();
        assert!((p_sum - 1.0).abs() < 1e-4, "renormalized sibling probs should sum to 1.0, got {p_sum}");

        // Verify stopword filtering for m=1 (`1/10` gets 0.0, `3/3` gets positive boost).
        assert_eq!(context_prior_bonus(1, 1, 10, 0.8, 1), 0.0);
        assert!(context_prior_bonus(1, 3, 3, 0.8, 1) > 0.1);
        assert_eq!(context_prior_bonus(1, 3, 3, 0.8, 2), 0.0);
    }

    #[test]
    fn entropy_temp_shallow_temp_and_rank_decay_calibration() {
        // 2 slots, top_k = 4.
        // Case A: uncertain high-entropy slot 0; Case B: confident peaked slot 0.
        let cand = [10u32, 11, 12, 13, 20, 21, 22, 23];
        let mut scores_uncertain = vec![0.0f32; 2 * 4 * 4];
        let mut scores_confident = vec![0.0f32; 2 * 4 * 4];
        for pred in 0..4 {
            // Slot 0
            let a0 = pred * 4;
            scores_uncertain[a0..a0 + 4].copy_from_slice(&[1.6, 1.1, 0.7, 0.3]);
            scores_confident[a0..a0 + 4].copy_from_slice(&[8.0, 0.0, -1.0, -2.0]);
            // Slot 1
            let a1 = 16 + pred * 4;
            scores_uncertain[a1..a1 + 4].copy_from_slice(&[3.0, 0.0, -1.0, -2.0]);
            scores_confident[a1..a1 + 4].copy_from_slice(&[8.0, 0.0, -1.0, -2.0]);
        }

        let base = TreeCalibration::uncalibrated();
        let ent = TreeCalibration { entropy_temp: 0.35, ..base };
        let (_, _, lp_u_base) = ranked_tree_scored(&cand, &scores_uncertain, 4, 2, 8, base, None);
        let (tu_e, pu_e, lp_u_ent) = ranked_tree_scored(&cand, &scores_uncertain, 4, 2, 8, ent, None);
        verify_tree_invariants(&tu_e, &pu_e, &lp_u_ent, GLM_TREE_DEPTH - 1);

        let (_, _, lp_c_base) = ranked_tree_scored(&cand, &scores_confident, 4, 2, 8, base, None);
        let (tc_e, pc_e, lp_c_ent) = ranked_tree_scored(&cand, &scores_confident, 4, 2, 8, ent, None);
        verify_tree_invariants(&tc_e, &pc_e, &lp_c_ent, GLM_TREE_DEPTH - 1);

        // Uncertain slot softens top-1 meaningfully (widening rank 1..3), while confident slot stays virtually unchanged!
        let drop_uncertain = (lp_u_base[0].exp() - lp_u_ent[0].exp()).abs();
        let drop_confident = (lp_c_base[0].exp() - lp_c_ent[0].exp()).abs();
        assert!(drop_uncertain > 0.04, "entropy_temp should soften uncertain slot: {drop_uncertain}");
        assert!(drop_confident < 0.002, "entropy_temp should leave confident slot untouched: {drop_confident}");

        // Negative rank_decay widens rank 1..3 relative to rank 0; shallow_temp softens slot <= 2.
        let rd = TreeCalibration { rank_decay: -0.25, shallow_temp: 1.25, ..base };
        let (t_rd, p_rd, lp_rd) = ranked_tree_scored(&cand, &scores_uncertain, 4, 2, 8, rd, None);
        verify_tree_invariants(&t_rd, &p_rd, &lp_rd, GLM_TREE_DEPTH - 1);
        assert!(lp_rd[0] < lp_u_base[0], "shallow_temp + neg rank_decay should flatten top-1");
    }

    #[test]
    fn w5_latency_curve_presets_unlock_wider_trees() {
        assert_eq!(TreeLatencyCurve::parse("w5").ms, TreeLatencyCurve::W5_5090.ms);
        assert_eq!(TreeLatencyCurve::parse("w5_flat").ms, TreeLatencyCurve::W5_FLAT_5090.ms);
        assert_eq!(TreeLatencyCurve::parse("w5-flat").ms, TreeLatencyCurve::W5_FLAT_5090.ms);
        assert_eq!(TreeLatencyCurve::parse("w45").ms, TreeLatencyCurve::DEFAULT_5090.ms);
        assert_eq!(TreeLatencyCurve::parse("w4.5").ms, TreeLatencyCurve::DEFAULT_5090.ms);

        // Medium-entropy 63-node prose tree: Wave 4.5 stays at k=31 due to R048 cliff (11.48->13.60ms),
        // while Wave 5 flattened curves automatically widen to k=47/63!
        let prose_logps: Vec<f32> = (0..63).map(|i| -0.65 - 0.048 * (i as f32)).collect();
        let cut_w45 = adaptive_tree_cut(&prose_logps, 63, 1.35, TreeLatencyCurve::DEFAULT_5090);
        let cut_w5 = adaptive_tree_cut(&prose_logps, 63, 1.00, TreeLatencyCurve::W5_5090);
        let cut_w5_flat = adaptive_tree_cut(&prose_logps, 63, 0.95, TreeLatencyCurve::W5_FLAT_5090);
        assert_eq!(cut_w45, 31, "w45 should cut at k=31, got {cut_w45}");
        assert!(cut_w5 >= 47, "w5 curve should unlock k=47/63, got {cut_w5}");
        assert!(cut_w5_flat >= cut_w5, "w5_flat should be >= w5 cut: {cut_w5_flat} vs {cut_w5}");
    }

    #[test]
    fn hybrid_copy_tree_keeps_shallow_branches_and_extends_verbatim_copy() {
        // History contains a 10-token exact match [1..=10] followed by a 16-token verbatim span [201..=216].
        // With low `ema = 0.20` and `prob_scale = 0.70`, legacy decay (`preserve_verbatim = false`)
        // collapses after ~5 tokens (`0.44^6 = 0.007`), whereas `hybrid_copy_tree = true` keeps BOTH
        // shallow DFlash-2 recovery branches (301/302/303) AND the full verbatim copy spine (201..=212)!
        let mut history: Vec<u32> = (1..=10).collect();
        history.extend(201..=216);
        history.push(999);
        history.extend(1..=9);
        let anchor = 10u32;
        let mut sam = SamLookup::default();
        sam.update(&history);

        let l = |p: f32| p.ln();
        // 3-slot, top_k=3 lattice with uncertain depth-1 recovery branches 301/302/303.
        let cand = [
            301u32, 302, 303,
            311, 312, 313,
            321, 322, 323,
        ];
        let mut scores = vec![0.0f32; 3 * 3 * 3];
        for slot in 0..3 {
            for pred in 0..3 {
                let at = slot * 9 + pred * 3;
                scores[at] = l(0.45);
                scores[at + 1] = l(0.35);
                scores[at + 2] = l(0.20);
            }
        }
        let cfg_legacy = UnifiedGraftConfig {
            enabled: true,
            min_match: 4,
            max_ext: 16,
            max_branches: 6,
            max_multi_cands: 3,
            prob_scale: 0.70,
            allow_bigram_topk: false,
            multi_copy: false,
            leaf_copy: false,
            hybrid_copy_tree: false,
        };
        let cfg_hybrid = UnifiedGraftConfig { hybrid_copy_tree: true, ..cfg_legacy };
        let (t_leg, p_leg, lp_leg, _) = build_hybrid_tree(
            &cand, &scores, 3, 3, 31, GLM_TREE_DEPTH - 1, TreeCalibration::uncalibrated(), None,
            Some(&sam), &history, anchor, cfg_legacy, 0.20,
        );
        let (t_hyb, p_hyb, lp_hyb, _) = build_hybrid_tree(
            &cand, &scores, 3, 3, 31, GLM_TREE_DEPTH - 1, TreeCalibration::uncalibrated(), None,
            Some(&sam), &history, anchor, cfg_hybrid, 0.20,
        );
        verify_tree_invariants(&t_leg, &p_leg, &lp_leg, GLM_TREE_DEPTH - 1);
        verify_tree_invariants(&t_hyb, &p_hyb, &lp_hyb, GLM_TREE_DEPTH - 1);
        // Shallow recovery branches (301, 302, 303) MUST remain in the hybrid tree!
        assert!(t_hyb.contains(&301) && t_hyb.contains(&302) && t_hyb.contains(&303));
        // And the verbatim copy spine must reach strictly deeper under `hybrid_copy_tree = true`!
        let copy_len_leg = (201..=216).filter(|x| t_leg.contains(x)).count();
        let copy_len_hyb = (201..=216).filter(|x| t_hyb.contains(x)).count();
        assert!(
            copy_len_hyb >= 10 && copy_len_hyb > copy_len_leg,
            "hybrid_copy_tree should extend verbatim spine longer: hyb={copy_len_hyb} vs leg={copy_len_leg}"
        );
    }

    #[test]
    fn multi_copy_branches_on_4gram_with_low_ema() {
        // 4-gram [10, 11, 12, 13] appears with 3 distinct continuations; low ema = 0.20 blocks
        // secondary continuations by default, while `multi_copy = true` verifies all 3 in parallel!
        let history = [
            10u32, 11, 12, 13, 201, 202, 990,
            10, 11, 12, 13, 301, 302, 991,
            10, 11, 12, 13, 401, 402, 992,
            10, 11, 12,
        ];
        let anchor = 13u32;
        let mut sam = SamLookup::default();
        sam.update(&history);
        let l = |p: f32| p.ln();
        let cand = [800u32, 201, 802, 803];
        let scores = [l(0.5), l(0.5), l(0.5), l(0.5), l(0.5), l(0.5), l(0.5), l(0.5)];
        let base_cfg = UnifiedGraftConfig {
            enabled: true,
            min_match: 4,
            max_ext: 4,
            max_branches: 6,
            max_multi_cands: 3,
            prob_scale: 0.70,
            allow_bigram_topk: false,
            multi_copy: false,
            leaf_copy: false,
            hybrid_copy_tree: false,
        };
        let (t0, p0, lp0, _) = build_hybrid_tree(
            &cand, &scores, 2, 2, 23, GLM_TREE_DEPTH - 1, TreeCalibration::uncalibrated(), None,
            Some(&sam), &history, anchor, base_cfg, 0.20,
        );
        let (t1, p1, lp1, _) = build_hybrid_tree(
            &cand, &scores, 2, 2, 23, GLM_TREE_DEPTH - 1, TreeCalibration::uncalibrated(), None,
            Some(&sam), &history, anchor, UnifiedGraftConfig { multi_copy: true, ..base_cfg }, 0.20,
        );
        verify_tree_invariants(&t0, &p0, &lp0, GLM_TREE_DEPTH - 1);
        verify_tree_invariants(&t1, &p1, &lp1, GLM_TREE_DEPTH - 1);
        // Default blocks rank-1 continuation 301 on m=4 when ema < 0.45.
        assert!(!t0.contains(&301), "default should block m=4 secondary cont at low ema: {t0:?}");
        // `multi_copy = true` unlocks all 3 parallel continuations (401, 301, 201->202)!
        assert!(t1.contains(&401) && t1.contains(&301) && t1.contains(&202), "multi_copy should splice parallel branches: {t1:?}");
    }

    #[test]
    fn leaf_copy_splices_m3_topk_and_preserves_branch_budget() {
        // Prompt has a 3-gram [10, 20, 30] -> [301, 302, 303] on rank-2 leaf (30) at depth 1.
        // `301` is in DFlash-2's slot-1 top_k (confirming the 3-gram) but with low DFlash-2 prob
        // (`0.04`), so under budget=5 default (`ema=0.20`) blocks the m=3 splice and never reaches
        // `301 -> 302`, whereas `leaf_copy = true` splices `30 -> 301 -> 302` cleanly!
        let history = [5u32, 10, 20, 30, 301, 302, 303, 99, 10];
        let anchor = 20u32;
        let mut sam = SamLookup::default();
        sam.update(&history);
        let l = |p: f32| p.ln();
        // Slot 0: 90 (0.55), 30 (0.45). Slot 1: 91 (0.96 after 90; 0.96 after 30), 301 (0.04).
        let cand = [90u32, 30, 91, 301];
        let scores = [
            l(0.55), l(0.45), l(0.55), l(0.45),
            l(0.96), l(0.04), l(0.96), l(0.04),
        ];
        let cfg_off = UnifiedGraftConfig {
            enabled: true,
            min_match: 4,
            max_ext: 8,
            max_branches: 6,
            max_multi_cands: 3,
            prob_scale: 0.70,
            allow_bigram_topk: false,
            multi_copy: false,
            leaf_copy: false,
            hybrid_copy_tree: false,
        };
        let cfg_on = UnifiedGraftConfig { leaf_copy: true, ..cfg_off };
        let (t0, p0, lp0, _) = build_hybrid_tree(
            &cand, &scores, 2, 2, 5, GLM_TREE_DEPTH - 1, TreeCalibration::uncalibrated(), None,
            Some(&sam), &history, anchor, cfg_off, 0.20,
        );
        let (t1, p1, lp1, _) = build_hybrid_tree(
            &cand, &scores, 2, 2, 6, GLM_TREE_DEPTH - 1, TreeCalibration::uncalibrated(), None,
            Some(&sam), &history, anchor, cfg_on, 0.20,
        );
        verify_tree_invariants(&t0, &p0, &lp0, GLM_TREE_DEPTH - 1);
        verify_tree_invariants(&t1, &p1, &lp1, GLM_TREE_DEPTH - 1);
        assert!(!t0.contains(&302), "default should not splice m=3 at low ema: {t0:?}");
        assert!(t1.contains(&301) && t1.contains(&302), "leaf_copy should splice m=3 topk leaf: {t1:?}");
    }

    #[test]
    fn shape_decay_widens_shallow_depths_without_distorting_expected_logps() {
        // 4 slots, top_k = 3: top1 chain has strong per-step prob (0.70), while depth-1 rank-3
        // has prob 0.10. Under `shape_decay = 0.0`, top1 depth-4 (0.70^4 = 0.24) beats rank-3 (0.10).
        // Under `shape_decay = 0.35`, depth-1 rank-3 (ln 0.10 - 0.35 = -2.65) outranks depth-4
        // (4*ln 0.70 - 1.40 = -2.83) while `logps` keeps exact unpenalized probabilities!
        let cand = [10u32, 11, 12, 20, 21, 22, 30, 31, 32, 40, 41, 42];
        let l = |p: f32| p.ln();
        let mut scores = vec![0.0f32; 4 * 3 * 3];
        for slot in 0..4 {
            for pred in 0..3 {
                let at = slot * 9 + pred * 3;
                scores[at] = l(0.70);
                scores[at + 1] = l(0.20);
                scores[at + 2] = l(0.10);
            }
        }
        let (t0, _, lp0) = ranked_tree_scored(&cand, &scores, 3, 4, 6, TreeCalibration::uncalibrated(), None);
        let cal_sd = TreeCalibration { shape_decay: 0.35, ..TreeCalibration::uncalibrated() };
        let (t1, p1, lp1) = ranked_tree_scored(&cand, &scores, 3, 4, 6, cal_sd, None);
        // Check structural invariants (parent-before-child, depth, unique edges).
        assert_eq!(t1.len(), 6);
        for i in 0..t1.len() {
            assert!((p1[i] as usize) <= i);
        }
        // Rank-3 depth-1 candidate `12` must enter top-6 under `shape_decay = 0.35`!
        assert!(!t0.contains(&12), "uncalibrated top-6 should prefer deeper chain over rank-3: {t0:?}");
        assert!(t1.contains(&12), "shape_decay should promote shallow rank-3 node 12: {t1:?}");
        // Unpenalized probability of top-1 node `10` stays identical (not deflated for adaptive_tree_cut!).
        assert!((lp1[0] - lp0[0]).abs() < 1e-5, "shape_decay must not deflate logp[0]: {} vs {}", lp1[0], lp0[0]);
    }

    #[test]
    fn chain_tree_budget_gate_blocks_wasted_chain_at_t15() {
        // Fixed t=15 (`max_budget == 15 == n_block`) has zero room for Block 2 -> must NOT chain!
        assert!(!can_chain_tree_step(0.65, 0.90, 15, 15, 15, 31, 15, 100, 8192));
        assert!(!can_chain_tree_step(0.65, 0.90, 15, 15, 15, 31, 18, 100, 8192));
        // `max_budget >= 19` (`R024`/`R032`/`R048`/`R064`) with confident Block 1 -> eligible!
        assert!(can_chain_tree_step(0.65, 0.90, 15, 15, 15, 31, 31, 100, 8192));
        assert!(can_chain_tree_step(0.65, 0.90, 15, 15, 15, 31, 47, 100, 8192));
        // Low `path_p` or insufficient `max_depth` -> blocked!
        assert!(!can_chain_tree_step(0.65, 0.50, 15, 15, 15, 31, 47, 100, 8192));
        assert!(!can_chain_tree_step(0.65, 0.90, 15, 15, 15, 15, 47, 100, 8192));
    }

    #[test]
    fn default_knobs_promote_wave54_winners() {
        // Without env overrides, TreeCalibration defaults promote Wave 5.4 proven winners:
        // SHALLOW_TEMP=1.35 and SHAPE_DECAY=0.15, while DEPTH0_TEMP=0.0 and RANK_SCALE=1.0 stay opt-in.
        if std::env::var("LOOPY_GLIMMER_TREE_SHALLOW_TEMP").is_err()
            && std::env::var("LOOPY_GLIMMER_TREE_SHAPE_DECAY").is_err()
            && std::env::var("LOOPY_GLIMMER_DEPTH0_TEMP").is_err()
            && std::env::var("LOOPY_GLIMMER_RANK_SCALE").is_err()
        {
            let cal = TreeCalibration::from_env();
            assert!((cal.shallow_temp - 1.35).abs() < 1e-5, "expected default shallow_temp=1.35, got {}", cal.shallow_temp);
            assert!((cal.shape_decay - 0.15).abs() < 1e-5, "expected default shape_decay=0.15, got {}", cal.shape_decay);
            assert_eq!(cal.depth0_temp, 0.0);
            assert!((cal.rank_scale - 1.0).abs() < 1e-5);
        }
        // Without env overrides, UnifiedGraftConfig defaults promote HYBRID_COPY_TREE, MULTI_COPY, LEAF_COPY.
        if std::env::var("LOOPY_GLIMMER_HYBRID_COPY_TREE").is_err()
            && std::env::var("LOOPY_GLIMMER_MULTI_COPY").is_err()
            && std::env::var("LOOPY_GLIMMER_LEAF_COPY").is_err()
        {
            let g = UnifiedGraftConfig::from_env(true);
            assert!(g.hybrid_copy_tree && g.multi_copy && g.leaf_copy);
            assert_eq!(g.max_branches, 12);
            assert_eq!(g.max_ext, 24);
        }
        if std::env::var("LOOPY_GLIMMER_TREE_LAT_MS").is_err() {
            let lat = TreeLatencyCurve::from_env();
            assert!((lat.target_ms(32) - TreeLatencyCurve::DEFAULT_5090.target_ms(32)).abs() < 1e-5);
        }
        // `LOOPY_GLIMMER_LOOKUP=0` must strictly disable lookup even when `MAX_256=1` is default!
        assert_eq!(effective_lookup_limits(0, true, 2048), (3, 0));
        assert_eq!(effective_lookup_limits(112, true, 2048), (4, 240));
        assert_eq!(effective_lookup_limits(112, false, 2048), (3, 112));
        assert_eq!(effective_lookup_limits(112, true, 128), (3, 112));

        // Tail damping (`LOOPY_GLIMMER_CUT_TAIL_SCALE`) curbs over-optimistic R048/R064 picks
        // when tail nodes `i >= 31` have correlated parallel-draft probabilities.
        let flat_logps: Vec<f32> = (0..63).map(|i| -0.65 - 0.048 * (i as f32)).collect();
        let w52 = TreeLatencyCurve::parse("10.40,10.68,11.06,12.05,13.18");
        let cut_undamped = adaptive_tree_cut_damped(&flat_logps, None, 63, 1.33, w52, 15, 1.0, 0.0);
        let cut_damped = adaptive_tree_cut_damped(&flat_logps, None, 63, 1.33, w52, 15, 0.35, 0.0);
        assert!(cut_undamped >= 47 && cut_damped <= 31, "tail damping should curb R048: undamped={cut_undamped}, damped={cut_damped}");

        // Per-depth correlation damping (`LOOPY_GLIMMER_CUT_CORR_DECAY`):
        // Deep correlated tail nodes (`depth = 6..15`) get damped much more strongly than shallow
        // breadth nodes (`depth = 1..2`), letting `adaptive_tree_cut` stay wide for genuine shallow
        // breadth while curbing over-optimistic deep correlated chains!
        let mut deep_parents = vec![0u8; 63];
        for i in 0..63 {
            // 4 chains of depth ~16: nodes 31..62 are mostly at depths 8..16.
            deep_parents[i] = if i < 4 { 0 } else { (i - 3) as u8 };
        }
        let shallow_parents = vec![0u8; 63]; // all depth 1
        let cut_deep_cd = adaptive_tree_cut_damped(&flat_logps, Some(&deep_parents), 63, 1.33, w52, 15, 1.0, 0.12);
        let cut_shallow_cd = adaptive_tree_cut_damped(&flat_logps, Some(&shallow_parents), 63, 1.33, w52, 15, 1.0, 0.12);
        assert!(
            cut_deep_cd < cut_shallow_cd,
            "corr_decay should damp deep correlated tails more than shallow breadth: deep={cut_deep_cd}, shallow={cut_shallow_cd}"
        );
    }

    #[test]
    fn aggressive_skip_draft_min_match_min_len_and_warm_ema() {
        // Under HYBRID_COPY_TREE=1 without explicit override, cold floor is 16 on prose (ema=0.20).
        assert_eq!(effective_skip_min(12, false, true, true, 0, 0.20, 0.0), 16);
        // Explicit `LOOPY_GLIMMER_SKIP_DRAFT_MIN_MATCH=10` bypasses the cold floor of 16!
        assert_eq!(effective_skip_min(10, true, true, true, 0, 0.20, 0.0), 10);
        // `LOOPY_GLIMMER_SKIP_WARM_EMA=0.45`: prose (ema=0.20) stays at 16, copy-heavy (ema=0.50) drops to 8!
        assert_eq!(effective_skip_min(12, false, true, true, 0, 0.20, 0.45), 16);
        assert_eq!(effective_skip_min(12, false, true, true, 0, 0.50, 0.45), 8);
        // Disabling (`base_skip_min == 0`) always returns 0.
        assert_eq!(effective_skip_min(0, true, true, true, 0, 0.80, 0.45), 0);
        // Warm streak (`lookup_level > 0`) uses base_skip_min directly.
        assert_eq!(effective_skip_min(12, false, true, true, 1, 0.20, 0.0), 12);

        // `skip_draft_limit_with_min_len`: short verbatim tail (`proposal_len = 10 < n_draft = 15`)
        // is blocked under default `min_proposal_len = 15`, but allowed when `min_proposal_len = 8`!
        assert_eq!(
            skip_draft_limit_with_min_len(12, 10, 0, 3, 4, 10, 47, 15, 15, false),
            None
        );
        assert_eq!(
            skip_draft_limit_with_min_len(12, 10, 0, 3, 4, 10, 47, 15, 8, false),
            Some(10)
        );
        assert_eq!(
            skip_draft_limit_with_min_len(12, 7, 0, 3, 4, 10, 47, 15, 8, false),
            None
        );
        // Cold moderate match (10 < 16) still probes cheaply at cold_cap=47; strong match (>=16) unlocks T128.
        assert_eq!(
            skip_draft_limit_with_min_len(10, 120, 0, 3, 4, 10, 47, 15, 8, false),
            Some(47)
        );
        assert_eq!(
            skip_draft_limit_with_min_len(16, 120, 0, 3, 4, 10, 47, 15, 8, false),
            Some(120)
        );
    }

    #[test]
    fn depth0_temp_and_rank_scale_calibrate_prose_preserving_simplex() {
        let l = |p: f32| p.ln();
        // 2 slots, top_k = 3: sharp distribution (0.80, 0.14, 0.06) at both slots.
        let cand = [10u32, 11, 12, 20, 21, 22];
        let mut scores = vec![0.0f32; 2 * 3 * 3];
        for slot in 0..2 {
            for pred in 0..3 {
                let at = slot * 9 + pred * 3;
                scores[at] = l(0.80);
                scores[at + 1] = l(0.14);
                scores[at + 2] = l(0.06);
            }
        }
        // `depth0_temp = 2.0` widens slot 0 while leaving slot 1 at `temp = 1.0`.
        let cal_base = TreeCalibration::uncalibrated();
        let cal_d0 = TreeCalibration { depth0_temp: 2.0, ..cal_base };
        let (t0, p0, lp0) = ranked_tree_scored(&cand, &scores, 3, 2, 12, cal_base, None);
        let (t1, p1, lp1) = ranked_tree_scored(&cand, &scores, 3, 2, 12, cal_d0, None);
        verify_tree_invariants(&t0, &p0, &lp0, 2);
        verify_tree_invariants(&t1, &p1, &lp1, 2);
        // Depth-1 siblings (parent == 0) must still sum to 1.0 under depth0_temp!
        let sum_d1_p: f32 = (0..t1.len()).filter(|&i| p1[i] == 0).map(|i| lp1[i].exp()).sum();
        assert!((sum_d1_p - 1.0).abs() < 1e-4, "depth0_temp broke simplex: sum={sum_d1_p}");
        // Rank-2 depth-1 node `11` gets higher probability under depth0_temp=2.0 than under 1.0.
        let p11_base = lp0[t0.iter().position(|&x| x == 11).unwrap()].exp();
        let p11_d0 = lp1[t1.iter().position(|&x| x == 11).unwrap()].exp();
        assert!(p11_d0 > p11_base + 0.05, "depth0_temp should lift depth-1 alt: {p11_d0} vs {p11_base}");
        // Conditional probability of depth-2 top-1 (`20` under `10`) stays exact 0.80 (slot 1 untouched!).
        let idx10 = t1.iter().position(|&x| x == 10).unwrap();
        let idx20 = (0..t1.len()).find(|&i| p1[i] as usize == idx10 + 1 && t1[i] == 20).unwrap();
        let cond_p20 = (lp1[idx20] - lp1[idx10]).exp();
        assert!((cond_p20 - 0.80).abs() < 1e-4, "depth0_temp must not alter slot 1 conditional prob: {cond_p20}");

        // `rank_scale = 2.0` boosts rank >= 1 by 2x relative to rank 0, preserving sum p_i == 1.0:
        // (0.80, 0.28, 0.12) normalized by 1.20 -> (0.6667, 0.2333, 0.1000).
        let cal_rs = TreeCalibration { rank_scale: 2.0, ..cal_base };
        let (tr, pr, lpr) = ranked_tree_scored(&cand, &scores, 3, 2, 12, cal_rs, None);
        verify_tree_invariants(&tr, &pr, &lpr, 2);
        let sum_rs_p: f32 = (0..tr.len()).filter(|&i| pr[i] == 0).map(|i| lpr[i].exp()).sum();
        assert!((sum_rs_p - 1.0).abs() < 1e-4, "rank_scale broke simplex: sum={sum_rs_p}");
        let p10_rs = lpr[tr.iter().position(|&x| x == 10).unwrap()].exp();
        let p11_rs = lpr[tr.iter().position(|&x| x == 11).unwrap()].exp();
        let p12_rs = lpr[tr.iter().position(|&x| x == 12).unwrap()].exp();
        assert!((p10_rs - (0.80 / 1.20)).abs() < 1e-4, "p10_rs={p10_rs}");
        assert!((p11_rs - (0.28 / 1.20)).abs() < 1e-4, "p11_rs={p11_rs}");
        assert!((p12_rs - (0.12 / 1.20)).abs() < 1e-4, "p12_rs={p12_rs}");
    }

    #[test]
    fn tree_diag_classifies_all_five_rejection_buckets() {
        // Build a synthetic 63-node pre-cut tree where executed_len = 31:
        // - node index 35 (in 31..47) has parent = 1, token = 500 -> InTree47
        // - node index 52 (in 47..63) has parent = 1, token = 501 -> InTree63
        let mut precut_nodes = vec![900u32; 63];
        let mut precut_parents = vec![0u8; 63];
        precut_nodes[0] = 100; // window[1] = 100 at depth 1
        precut_nodes[35] = 500;
        precut_parents[35] = 1;
        precut_nodes[52] = 501;
        precut_parents[52] = 1;

        // 2-slot, top_k = 3 lattice:
        // slot 0: [100, 101, 102]
        // slot 1 (pred = 0 for parent 100): [200 (0.60), 201 (0.30), 202 (0.10)]
        let cand = [100u32, 101, 102, 200, 201, 202];
        let scores = [
            0.0f32, -1.0, -2.0, 0.0, -1.0, -2.0, 0.0, -1.0, -2.0,
            -0.5, -1.2, -2.3, -0.5, -1.2, -2.3, -0.5, -1.2, -2.3,
        ];

        let mut diag = TreeDiagStats { tree_steps: 5, cut_sum: 155, ..Default::default() };

        // 1) InTree47 (child of cur=1 in precut[31..47])
        let k1 = classify_tree_rejection(1, 1, 500, Some(100), 31, &precut_nodes, &precut_parents, &cand, &scores, 3, 2, 0);
        assert_eq!(k1, TreeRejectKind::InTree47);
        diag.record(1, k1);

        // 2) InTree63 (child of cur=1 in precut[47..63])
        let k2 = classify_tree_rejection(1, 1, 501, Some(100), 31, &precut_nodes, &precut_parents, &cand, &scores, 3, 2, 0);
        assert_eq!(k2, TreeRejectKind::InTree63);
        diag.record(1, k2);

        // 3) InTopK (token 202 is rank 2 in slot 1 for parent 100, absent from precut)
        let k3 = classify_tree_rejection(1, 1, 202, Some(100), 31, &precut_nodes, &precut_parents, &cand, &scores, 3, 2, 0);
        assert_eq!(k3, TreeRejectKind::InTopK { rank: 2 });
        diag.record(1, k3);

        // 4) InSam (not in precut or top_k, but SAM matched m_ctx = 3)
        let k4 = classify_tree_rejection(0, 0, 777, None, 31, &precut_nodes, &precut_parents, &cand, &scores, 3, 2, 3);
        assert_eq!(k4, TreeRejectKind::InSam { m_ctx: 3 });
        diag.record(0, k4);

        // 5) OutOfTopK (absent from precut, top_k, and SAM m<2)
        let k5 = classify_tree_rejection(0, 0, 888, None, 31, &precut_nodes, &precut_parents, &cand, &scores, 3, 2, 1);
        assert_eq!(k5, TreeRejectKind::OutOfTopK);
        diag.record(0, k5);

        assert_eq!(diag.total_rejects, 5);
        assert_eq!(diag.acc0_rejects, 2);
        assert_eq!(diag.shallow_rejects, 5);
        assert_eq!(diag.in_tree_47, 1);
        assert_eq!(diag.in_tree_63, 1);
        assert_eq!(diag.in_topk_missed, 1);
        assert_eq!(diag.in_topk_shallow, 1);
        assert_eq!(diag.in_topk_rank_hist, [0, 0, 1, 0, 0]);
        assert_eq!(diag.in_sam_missed, 1);
        assert_eq!(diag.out_of_topk, 1);
        let line = diag.format_summary();
        assert!(line.starts_with("[glimmer_tree_diag] steps=5 avg_cut=31.0 rej=5 acc0=2 shallow=5 |"));
        assert!(line.contains("in47=1 (20.0%) in63=1 (20.0%) topk_miss=1 (20.0%, sh=1, r0/1/2/3-5/6+=0/0/1/0/0) sam_miss=1 (20.0%) out_topk=1 (20.0%)"));
    }
}
