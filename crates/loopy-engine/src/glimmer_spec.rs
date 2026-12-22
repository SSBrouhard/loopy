//! Backend-agnostic Muse Glimmer speculative decoding helpers:
//! timing stats, Suffix Automaton (`SamLookup`), adaptive depth-32 draft trees,
//! hybrid copy+tree grafting, and latency curve calibration.
//!
//! Shared between the CUDA (`cuda::glimmer`) and Metal (`glimmer`) engines.

#![allow(dead_code, clippy::too_many_arguments)]

use loopy_core::DSparkSpecStats;

pub const GLM_MAX_TOK: usize = 2048;
pub const GLM_MAX_TREE: usize = 64;
pub const GLM_TREE_DEPTH: usize = 32;
pub const GLM_MAX_BATCH: usize = 64;
pub const GLM_MAX_TAPS: usize = 8;
pub const GLM_MAX_TOPK: usize = 16;
pub const GLM_MAX_BLOCK: usize = 16;

pub(crate) fn env_flag(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) => !matches!(v.trim(), "0" | "false" | "off"),
        Err(_) => default,
    }
}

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
pub(crate) const LOOKUP_STEPS: [usize; 5] = [0, 16, 48, 112, 240];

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
pub(crate) enum SamTrans {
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
    pub(crate) fn get(&self, tok: u32) -> Option<u32> {
        match self {
            Self::Small(v) => v.iter().find(|&&(k, _)| k == tok).map(|&(_, s)| s),
            Self::Map(m) => m.get(&tok).copied(),
        }
    }

    #[inline]
    pub(crate) fn insert(&mut self, tok: u32, dst: u32) {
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
pub(crate) struct SamState {
    pub(crate) len: u32,
    pub(crate) link: u32, // u32::MAX for root
    /// Exact total number of occurrences of substrings in this equivalence class inside
    /// committed `tokens` (strictly within-prompt, zero cross-prompt state).
    pub(crate) occ: u32,
    /// Up to 4 most recent 1-indexed end positions of substrings in this equivalence class
    /// (`ends[0]` is most recent; 0 = unused). Enables top-2/3 distinct continuations per suffix.
    pub(crate) ends: [u32; 4],
    pub(crate) trans: SamTrans,
}

/// Incremental Suffix Automaton over committed tokens (`prompt + output`).
///
/// - O(1) amortized extension per committed token.
/// - Zero eviction across the entire context window and unlimited match length.
/// - Exact rollback/rebuild when `history` is truncated or replaced.
/// - O(1) incremental state stepping (`step_state`) for querying every node of a draft tree.
/// - Tracks exact occurrence counts (`occ`) and up to 4 recent occurrences per state for
///   continuation-frequency prior re-weighting and multi-continuation branching.
pub(crate) struct SamLookup {
    pub(crate) states: Vec<SamState>,
    pub(crate) last: u32,
    pub(crate) tokens: Vec<u32>,
}

impl Default for SamLookup {
    fn default() -> Self {
        Self::new()
    }
}

impl SamLookup {
    pub(crate) fn new() -> Self {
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

    pub(crate) fn clear(&mut self) {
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

    pub(crate) fn extend(&mut self, tok: u32) {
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
    pub(crate) fn update(&mut self, history: &[u32]) {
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
    pub(crate) fn step_state(&self, mut state: u32, mut matched: u32, tok: u32) -> (u32, u32) {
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
    pub(crate) fn step_from_end(&self, anchor: u32) -> (u32, u32) {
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
    pub(crate) fn context_match(&self, mut state: u32, mut matched: u32, tok: u32) -> (usize, u32, u32) {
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
    pub(crate) fn earlier_match(&self, mut state: u32, mut matched: u32, total_len: usize) -> Option<(usize, usize)> {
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
    pub(crate) fn earlier_matches_distinct(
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
    pub(crate) fn query(&self, history: &[u32], tail: &[u32], min_match: usize, cap: usize) -> (Vec<u32>, usize) {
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
pub(crate) fn effective_skip_min(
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
pub(crate) fn skip_draft_limit_with_min_len(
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
pub(crate) fn skip_draft_limit(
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
pub(crate) fn effective_lookup_limits(lookup: usize, want_max_256: bool, max_tok: usize) -> (usize, usize) {
    let max_256 = lookup > 0 && want_max_256 && max_tok >= 256;
    let max_level = if max_256 { LOOKUP_STEPS.len() - 1 } else { (LOOKUP_STEPS.len() - 1).min(3) };
    let cap = if max_256 { lookup.max(240) } else { lookup };
    (max_level, cap)
}

/// Promotes `lookup_level` after a 100%-accepted lookup skip or linear extension.
/// Only a fully verified `T128` pass (`used >= 3`) may unlock `T256` (`level == 4`); shorter
/// cold probes (`T048`/`T064`, `used <= 2`) cap at `T128` (`level == 3`).
#[inline]
pub(crate) fn promote_lookup_level(used: usize, lookup_level: usize, ramp: usize, max_lookup_level: usize) -> usize {
    let cap = if used >= 3 { max_lookup_level } else { max_lookup_level.min(3) };
    (used.max(lookup_level) + ramp).min(cap)
}

/// Legacy graft helper retained for unit tests.
pub(crate) fn graft_with_budget(nodes: &mut Vec<u32>, parents: &mut Vec<u8>, copy: &[u32], max_budget: usize) -> usize {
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
pub(crate) fn graft(nodes: &mut Vec<u32>, parents: &mut Vec<u8>, copy: &[u32]) -> usize {
    graft_with_budget(nodes, parents, copy, nodes.len())
}

/// Target verify latency curve across seven tree-pass size buckets:
/// `[<=16, <=24, <=32, <=48, <=64, <=96, <=128]` tokens (anchor included).
#[derive(Clone, Copy, Debug)]
pub(crate) struct TreeLatencyCurve {
    /// Target pass latency at `pass_tok <= 8` (same as `ms[0]` on RTX 5090, ~1.79x faster on Apple M6).
    pub(crate) ms_t8: f32,
    pub(crate) ms: [f32; 7],
}

impl TreeLatencyCurve {
    /// Measured RTX 5090 v3 baseline latency curve (`LOOPY_GLIMMER_TREE_LAT_MS=v3`).
    const V3_DEFAULT: Self = Self { ms_t8: 10.89, ms: [10.89, 11.76, 12.11, 15.34, 17.34, 22.50, 27.90] };
    /// Measured Wave 4.5 RTX 5090 latency curve (`LOOPY_GLIMMER_TREE_LAT_MS=w45`).
    const DEFAULT_5090: Self = Self { ms_t8: 10.66, ms: [10.66, 11.07, 11.48, 13.60, 16.03, 19.71, 23.40] };
    /// Wave 5 target RTX 5090 latency curve (FlashDecoding + flattened GEMMs: R032 < 10ms,
    /// R048/R064 = 11.0/12.2ms -> unlocks `k=47/63` automatically; `LOOPY_GLIMMER_TREE_LAT_MS=w5`).
    const W5_5090: Self = Self { ms_t8: 9.20, ms: [9.20, 9.50, 9.80, 11.00, 12.20, 14.60, 17.00] };
    /// Aggressive Wave 5 flattened R048/R064/R096 preset (`LOOPY_GLIMMER_TREE_LAT_MS=w5_flat`).
    const W5_FLAT_5090: Self = Self { ms_t8: 8.90, ms: [8.90, 9.15, 9.40, 10.30, 11.20, 13.00, 14.80] };
    /// Ultra-flat R048/R064/R096 curve preset (`LOOPY_GLIMMER_TREE_LAT_MS=flat`).
    const FLAT_5090: Self = Self { ms_t8: 9.50, ms: [9.50, 9.70, 9.90, 10.30, 10.60, 11.80, 13.00] };

    pub(crate) fn from_env() -> Self {
        match std::env::var("LOOPY_GLIMMER_TREE_LAT_MS") {
            Ok(raw) => Self::parse(&raw),
            Err(_) => Self::DEFAULT_5090,
        }
    }

    pub(crate) fn parse(raw: &str) -> Self {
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
        if vals.len() == 8 {
            Self { ms_t8: vals[0], ms: [vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7]] }
        } else if vals.len() == 7 {
            Self { ms_t8: vals[0], ms: [vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6]] }
        } else if vals.len() == 5 {
            // Backward-compatible 5-bucket input (`t16,t24,t32,t48,t64`): extrapolate R096/R128 smoothly.
            let slope = (vals[4] - vals[3]).max(0.5);
            Self { ms_t8: vals[0], ms: [vals[0], vals[1], vals[2], vals[3], vals[4], vals[4] + 1.5 * slope, vals[4] + 3.0 * slope] }
        } else {
            Self::DEFAULT_5090
        }
    }

    #[inline]
    pub(crate) fn target_ms(&self, pass_tok: usize) -> f32 {
        if pass_tok <= 8 {
            self.ms_t8
        } else if pass_tok <= 16 {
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
pub(crate) struct TreeCalibration {
    pub(crate) temp: f32,
    /// Optional temperature override specifically for depth-0 (`!is_secondary && slot == 0`, where
    /// `12-19%` of MT-Bench prose steps reject at `acc == 0`); `0.0` disables and falls back to
    /// `shallow_temp` / `temp` (`LOOPY_GLIMMER_DEPTH0_TEMP`).
    pub(crate) depth0_temp: f32,
    /// Optional temperature override for shallow slots (`slot <= 2`, where ~62% of MT-Bench steps
    /// reject); `0.0` disables and uses `temp`. Default `1.35` (verified Wave 5.4 winner on 5090).
    pub(crate) shallow_temp: f32,
    /// Entropy-aware temperature slope: `eff_temp = base_temp + entropy_temp * H(slot)`, where `H`
    /// is raw candidate softmax entropy in nats (`0` on confident code/math -> untouched, `1.5..2.2`
    /// on uncertain MT-Bench prose -> widens depths `0..3`).
    pub(crate) entropy_temp: f32,
    /// Empirical log-rank decay bias (`-rank_decay * ln(1 + rank)` applied before sibling softmax;
    /// negative widens rank 1..15 relative to rank 0, positive sharpens).
    pub(crate) rank_decay: f32,
    /// Multiplicative non-top-1 probability boost (`LOOPY_GLIMMER_RANK_SCALE`, default `1.0`):
    /// adds `ln(rank_scale)` to every `rank >= 1` candidate before sibling softmax normalization,
    /// preserving `sum p_i == 1.0` while correcting DFlash-2 rank-0 overconfidence on prose.
    pub(crate) rank_scale: f32,
    /// Pure heap-priority depth decay (`rank_score = logp - shape_decay * depth`) that shifts
    /// tree capacity toward shallow depths `0..3` WITHOUT deflating `logps` for `adaptive_tree_cut`.
    /// Default `0.15` (verified Wave 5.4 winner on 5090; `0.0` disables).
    pub(crate) shape_decay: f32,
    pub(crate) depth_penalty: f32,
    pub(crate) slot_decay: f32,
    pub(crate) lse_weight: f32,
    /// Within-prompt `SamLookup` n-gram continuation-frequency logit prior weight
    /// (`LOOPY_GLIMMER_CONTEXT_PRIOR`; `0.0` disables, strictly zero cross-prompt state).
    pub(crate) context_prior: f32,
    /// Shortest matched context suffix length (`m_ctx`) eligible for `context_prior` (default `2`).
    pub(crate) context_prior_min_m: usize,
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

    pub(crate) fn from_env() -> Self {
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
pub(crate) fn context_prior_bonus(m_ctx: usize, next_occ: u32, ctx_occ: u32, weight: f32, min_m: usize) -> f32 {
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
pub(crate) struct UnifiedGraftConfig {
    pub(crate) enabled: bool,
    pub(crate) min_match: usize,
    pub(crate) max_ext: usize,
    pub(crate) max_branches: usize,
    pub(crate) max_multi_cands: usize,
    pub(crate) prob_scale: f32,
    pub(crate) allow_bigram_topk: bool,
    /// Multi-branch `SamLookup` (`LOOPY_GLIMMER_MULTI_COPY=1`): allows top-2/3 distinct
    /// continuations to branch in parallel on `m >= 4` matches even when `ema < 0.45`.
    pub(crate) multi_copy: bool,
    /// Leaf copy-splicing (`LOOPY_GLIMMER_LEAF_COPY=1`): unlocks top-k-confirmed `m == 3`
    /// leaf splicing regardless of `ema`, raises branch budget, and avoids burning branch slots
    /// on edges already present in DFlash-2's `top_k` so rank-2/3 leaves at depths 1..6 splice too.
    pub(crate) leaf_copy: bool,
    /// Hybrid copy-tree calibration (`LOOPY_GLIMMER_HYBRID_COPY_TREE=1`): preserves shallow
    /// DFlash-2 recovery branches on uncertain copies and avoids over-decaying strong (`m >= 8`)
    /// verbatim copy spines inside the hybrid tree.
    pub(crate) hybrid_copy_tree: bool,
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

    pub(crate) fn from_env(lookup_enabled: bool) -> Self {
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
pub(crate) fn can_chain_tree_step(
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

pub(crate) fn adaptive_tree_cut_damped(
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
    let floor_k = min_k.max(7).min(limit);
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
    let cands = [7usize, 15, 23, 31, 47, 63, 95, 127];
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
pub(crate) fn adaptive_tree_cut_with_min(
    logps: &[f32],
    room: usize,
    draft_ms: f32,
    lat: TreeLatencyCurve,
    min_k: usize,
) -> usize {
    adaptive_tree_cut_damped(logps, None, room, draft_ms, lat, min_k, 1.0, 0.0)
}

#[cfg(test)]
pub(crate) fn adaptive_tree_cut(logps: &[f32], room: usize, draft_ms: f32, lat: TreeLatencyCurve) -> usize {
    adaptive_tree_cut_with_min(logps, room, draft_ms, lat, 15)
}

#[derive(Clone, Copy)]
pub(crate) enum HeapKind {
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
pub(crate) enum SecondaryAttach {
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
pub(crate) struct SecondaryLattice<'a> {
    pub(crate) attach: SecondaryAttach,
    pub(crate) cand: &'a [u32],
    pub(crate) scores: &'a [f32],
    pub(crate) top_k: usize,
    pub(crate) n_slots: usize,
    pub(crate) lse_top_m: Option<&'a [f32]>,
}

/// Checks Block 1's depth-1 candidate distribution (slot 0, pred 0) for a high-entropy
/// 2-way fork where `p(top1) < max_p1 && p(top2) >= min_p2`. Returns `Some(top2_token)` when
/// conditional fork drafting is worthwhile, or `None` otherwise.
pub(crate) fn select_depth1_fork(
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
pub(crate) struct HeapEntry {
    /// Priority key used by the max-heap (`logp - shape_decay * depth`). Equal to `logp` when
    /// `shape_decay == 0.0`.
    pub(crate) rank: f32,
    /// Calibrated path log-probability stored for `adaptive_tree_cut`.
    pub(crate) logp: f32,
    pub(crate) seq: u32,
    pub(crate) par: u8,
    pub(crate) kind: HeapKind,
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
pub(crate) fn lookup_step_logp(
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

pub(crate) fn tuning(name: &str, fallback: f32) -> f32 {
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
pub(crate) fn ranked_tree_scored(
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
pub(crate) fn path_token_at(history: &[u32], anchor: u32, tokens: &[u32], parents: &[u8], node: u8, idx: usize) -> Option<u32> {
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
pub(crate) fn build_hybrid_tree(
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
pub(crate) fn build_hybrid_tree_with_secondary(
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
pub(crate) enum TreeRejectKind {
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
pub(crate) struct TreeDiagStats {
    pub(crate) tree_steps: usize,
    pub(crate) cut_sum: usize,
    pub(crate) total_rejects: usize,
    pub(crate) acc0_rejects: usize,
    pub(crate) shallow_rejects: usize,
    pub(crate) in_tree_47: usize,
    pub(crate) in_tree_63: usize,
    pub(crate) in_topk_missed: usize,
    pub(crate) in_topk_shallow: usize,
    /// Rank histogram of `InTopK` misses: `[r0, r1, r2, r3..=5, r6+]`.
    pub(crate) in_topk_rank_hist: [usize; 5],
    pub(crate) in_sam_missed: usize,
    pub(crate) out_of_topk: usize,
}

impl TreeDiagStats {
    pub(crate) fn record(&mut self, reject_depth: usize, kind: TreeRejectKind) {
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

    pub(crate) fn format_summary(&self) -> String {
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
pub(crate) fn classify_tree_rejection(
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

