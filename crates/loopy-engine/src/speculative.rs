use std::time::Instant;

use loopy_core::{
    Sampler, SamplingParams, SuffixDrafter, SuffixDrafterConfig, DEFAULT_SHORTLIST_SIZE,
};
use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::{
    Gemma4Assistant, Gemma4Engine, PrefillOutput, SamplingMode, DEFAULT_MTP_DRAFT_CONF,
    DEFAULT_MTP_K_MAX, MAX_ASSISTANT_DRAFT_LEN,
};

const AUTO_MTP_WINDOW: usize = 10;
const AUTO_MTP_EARLY_WINDOW: usize = 6;
const AUTO_MTP_REPROBE_WINDOW: usize = 4;
const AUTO_MTP_PAUSE_STEPS: usize = 40;
const AUTO_MTP_EARLY_MAX_MEAN_LEN: f64 = 1.65;
const AUTO_MTP_MIN_MEAN_LEN_K2: f64 = 1.72;
const AUTO_MTP_MIN_MEAN_LEN_K3: f64 = 1.80;
const AUTO_MTP_REPROBE_MIN_MEAN_LEN: f64 = 1.85;
#[cfg(target_os = "macos")]
const AUTO_MTP_DEFAULT_OFF_MS_PER_TOK: f64 = 12.6;
#[cfg(not(target_os = "macos"))]
const AUTO_MTP_DEFAULT_OFF_MS_PER_TOK: f64 = 2.80;
const AUTO_MTP_SPEEDUP_RATIO: f64 = 1.02;
const AUTO_SUFFIX_MIN_EMA: f32 = 0.60;
const AUTO_SUFFIX_REPEAT_LEN: usize = 6;
const AUTO_SUFFIX_COOLDOWN_STEPS: usize = 32;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[derive(Default)]
pub enum SpecMode {
    Off,
    Suffix,
    Mtp { draft_len: usize },
    #[default]
    Auto,
}


impl SpecMode {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Suffix => "suffix",
            Self::Mtp { .. } => "mtp",
            Self::Auto => "auto",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StopReason {
    Length,
    Eos,
    Stop,
}

impl StopReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Length => "length",
            Self::Eos => "eos",
            Self::Stop => "stop",
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SpecStats {
    pub verify_steps: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub suffix_steps: usize,
    pub mtp_steps: usize,
}

impl SpecStats {
    pub fn accept_rate(&self) -> f64 {
        if self.drafted > 0 {
            (self.accepted as f64) / (self.drafted as f64)
        } else {
            0.0
        }
    }

    pub fn mean_accept_len(&self) -> f64 {
        if self.verify_steps > 0 {
            ((self.accepted + self.verify_steps) as f64) / (self.verify_steps as f64)
        } else {
            1.0
        }
    }
}

#[derive(Clone, Debug)]
pub struct GenerateConfig {
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    pub spec_mode: SpecMode,
    pub auto_mtp_draft_len: usize,
    pub draft_conf: f32,
    pub draft_shortlist: usize,
    pub chunk_size: usize,
    pub stop_token_ids: Vec<u32>,
    pub eos_token_id: Option<u32>,
    pub prefix_cache: bool,
}

impl Default for GenerateConfig {
    fn default() -> Self {
        #[cfg(target_os = "macos")]
        let default_chunk = 256;
        #[cfg(not(target_os = "macos"))]
        let default_chunk = 2048;
        Self {
            max_tokens: 128,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Auto,
            auto_mtp_draft_len: DEFAULT_MTP_K_MAX,
            draft_conf: DEFAULT_MTP_DRAFT_CONF,
            draft_shortlist: DEFAULT_SHORTLIST_SIZE,
            chunk_size: default_chunk,
            stop_token_ids: Vec::new(),
            eos_token_id: None,
            prefix_cache: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GenerationOutput {
    pub token_ids: Vec<u32>,
    pub prompt_tokens: usize,
    pub reused_prefix_tokens: usize,
    pub ttft_ms: f64,
    pub prefill_ms: f64,
    pub prefill_gpu_ms: f64,
    pub prefill_eff_gb_s: f64,
    pub decode_ms: f64,
    pub decode_tok_s: f64,
    pub prefill_tok_s: f64,
    pub decode_eff_gb_s: f64,
    pub spec_stats: SpecStats,
    pub stop_reason: StopReason,
}

#[derive(Clone, Debug)]
pub struct StepTokens {
    pub tokens: Vec<u32>,
    pub finished: bool,
    pub stop_reason: Option<StopReason>,
}

/// Adaptive pause gate for `SpecMode::Auto` MTP speculation on low-acceptance or sub-baseline prompts.
struct AutoMtpGate {
    draft_len: usize,
    tried_k3: bool,
    hist_accepted: [u8; AUTO_MTP_WINDOW],
    hist_len: usize,
    hist_cursor: usize,
    eval_window: usize,
    pause_remaining: usize,
    consec_pauses: usize,
    early_checked: bool,
    block_ns: u64,
    block_emitted: usize,
    off_ms_per_tok: f64,
}

impl AutoMtpGate {
    fn new(draft_len: usize) -> Self {
        let k = draft_len.clamp(1, MAX_ASSISTANT_DRAFT_LEN);
        Self {
            draft_len: k,
            tried_k3: k <= 3,
            hist_accepted: [0; AUTO_MTP_WINDOW],
            hist_len: 0,
            hist_cursor: 0,
            eval_window: if k > 3 {
                AUTO_MTP_EARLY_WINDOW
            } else {
                AUTO_MTP_WINDOW
            },
            pause_remaining: 0,
            consec_pauses: 0,
            early_checked: false,
            block_ns: 0,
            block_emitted: 0,
            off_ms_per_tok: AUTO_MTP_DEFAULT_OFF_MS_PER_TOK,
        }
    }

    fn draft_len(&self) -> usize {
        self.draft_len
    }

    fn is_paused(&self) -> bool {
        self.pause_remaining > 0
    }

    fn pause_remaining(&self) -> usize {
        self.pause_remaining
    }

    fn consume_pause_steps(&mut self, steps: usize) {
        self.pause_remaining = self.pause_remaining.saturating_sub(steps);
    }

    fn tick_pause(&mut self) {
        if self.pause_remaining > 0 {
            self.pause_remaining -= 1;
        }
    }

    fn record_off_block(&mut self, tokens: usize, elapsed_ns: u64) {
        if tokens >= 4 && elapsed_ns > 0 {
            let measured = ((elapsed_ns as f64) * 1e-6) / (tokens as f64);
            if (0.3..=100.0).contains(&measured) {
                self.off_ms_per_tok = self.off_ms_per_tok * 0.65 + measured * 0.35;
            }
        }
    }

    fn reset_block(&mut self, eval_window: usize) {
        self.hist_len = 0;
        self.hist_cursor = 0;
        self.block_ns = 0;
        self.block_emitted = 0;
        self.eval_window = eval_window;
    }

    fn trigger_pause(&mut self) {
        let pause_steps = if self.consec_pauses == 0 {
            AUTO_MTP_PAUSE_STEPS
        } else {
            AUTO_MTP_PAUSE_STEPS * 2
        };
        self.pause_remaining = pause_steps;
        self.consec_pauses = self.consec_pauses.saturating_add(1);
        self.reset_block(AUTO_MTP_REPROBE_WINDOW);
        self.early_checked = true;
    }

    fn record_outcome(&mut self, accepted: usize, _drafted: usize, elapsed_ns: u64) {
        self.hist_accepted[self.hist_cursor] = accepted.min(u8::MAX as usize) as u8;
        self.hist_cursor = (self.hist_cursor + 1) % AUTO_MTP_WINDOW;
        if self.hist_len < AUTO_MTP_WINDOW {
            self.hist_len += 1;
        }
        self.block_ns = self.block_ns.saturating_add(elapsed_ns);
        self.block_emitted += 1 + accepted;

        let n = self.hist_len;
        let sum_accepted: usize = self.hist_accepted[..n].iter().map(|&v| v as usize).sum();
        let mean_len = (sum_accepted + n) as f64 / (n as f64);

        // One-time early bailout when acceptance is unmistakably prose-like (<=1.65).
        if !self.early_checked && self.consec_pauses == 0 && n == AUTO_MTP_EARLY_WINDOW {
            self.early_checked = true;
            if mean_len <= AUTO_MTP_EARLY_MAX_MEAN_LEN {
                self.trigger_pause();
                return;
            }
        }

        if n >= self.eval_window {
            let min_mean_len = if self.consec_pauses > 0 {
                AUTO_MTP_REPROBE_MIN_MEAN_LEN
            } else if self.draft_len <= 2 {
                AUTO_MTP_MIN_MEAN_LEN_K2
            } else {
                AUTO_MTP_MIN_MEAN_LEN_K3
            };
            let slow_vs_off = self.block_emitted > 0
                && self.block_ns > 0
                && (((self.block_ns as f64) * 1e-6) / (self.block_emitted as f64))
                    > self.off_ms_per_tok * AUTO_MTP_SPEEDUP_RATIO;

            if slow_vs_off || mean_len < min_mean_len {
                if self.draft_len > 3 && !self.tried_k3 {
                    self.draft_len = 3;
                    self.tried_k3 = true;
                    self.reset_block(AUTO_MTP_EARLY_WINDOW);
                } else {
                    self.trigger_pause();
                }
            } else {
                self.consec_pauses = 0;
                self.reset_block(AUTO_MTP_WINDOW);
            }
        }
    }
}

/// Stateful speculative decoding session supporting `Off`, `Suffix`, `Mtp`, and `Auto`.
pub struct SpeculativeSession {
    cfg: GenerateConfig,
    sampler: Sampler,
    suffix: SuffixDrafter,
    pending_tok: u32,
    cur_pos: usize,
    emitted_count: usize,
    finished: bool,
    stop_reason: StopReason,
    stats: SpecStats,
    draft_buf: Vec<u32>,
    decode_bytes: u64,
    decode_gpu_ms: f64,
    rng_state: u64,
    mtp_gate: AutoMtpGate,
    suffix_trials: usize,
    suffix_probe_cooldown: usize,
    shortlist_synced_len: usize,
    generated_tokens: Vec<u32>,
}

impl SpeculativeSession {
    pub fn start(
        engine: &mut Gemma4Engine,
        prompt: &[u32],
        cfg: GenerateConfig,
    ) -> Result<(Self, PrefillOutput, usize, StepTokens)> {
        let sampling_mode = if cfg.sampling.is_greedy() {
            SamplingMode::Greedy
        } else {
            SamplingMode::Logits
        };

        let t0 = Instant::now();
        let (prefill_out, reused) = if cfg.prefix_cache {
            engine.prefill_with_prefix_cache(prompt, cfg.chunk_size, sampling_mode)?
        } else {
            engine.reset();
            let out = engine.prefill(prompt, cfg.chunk_size, sampling_mode)?;
            engine.set_cached_tokens(prompt.to_vec());
            (out, 0)
        };
        let _prefill_wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut sampler = Sampler::new(cfg.sampling);
        let first_tok = match sampling_mode {
            SamplingMode::Greedy => prefill_out.next_token_id,
            SamplingMode::Logits => {
                let logits = prefill_out.logits.as_deref().expect("logits requested");
                sampler.sample(logits)
            }
        };

        let mut suffix = SuffixDrafter::new(SuffixDrafterConfig::default());
        suffix.push_slice(prompt);

        let mtp_gate = AutoMtpGate::new(cfg.auto_mtp_draft_len);
        if cfg.max_tokens == 0 {
            let session = Self {
                cfg,
                sampler,
                suffix,
                pending_tok: first_tok,
                cur_pos: engine.kv_len(),
                emitted_count: 0,
                finished: true,
                stop_reason: StopReason::Length,
                stats: SpecStats::default(),
                draft_buf: vec![0; MAX_ASSISTANT_DRAFT_LEN],
                decode_bytes: 0,
                decode_gpu_ms: 0.0,
                rng_state: 0x9E37_79B9_7F4A_7C15,
                mtp_gate,
                suffix_trials: 0,
                suffix_probe_cooldown: 0,
                shortlist_synced_len: 0,
                generated_tokens: Vec::new(),
            };
            let initial = StepTokens {
                tokens: Vec::new(),
                finished: true,
                stop_reason: Some(StopReason::Length),
            };
            return Ok((session, prefill_out, reused, initial));
        }

        let stop_check = check_stop(first_tok, &cfg);
        let emitted_count = 1;
        let finished = stop_check.is_some() || emitted_count >= cfg.max_tokens;
        let stop_reason = stop_check.unwrap_or(StopReason::Length);

        if !finished {
            suffix.push_token(first_tok);
        }

        let mut generated_tokens = Vec::with_capacity(cfg.max_tokens);
        generated_tokens.push(first_tok);
        let session = Self {
            cfg,
            sampler,
            suffix,
            pending_tok: first_tok,
            cur_pos: engine.kv_len(),
            emitted_count,
            finished,
            stop_reason,
            stats: SpecStats::default(),
            draft_buf: vec![0; MAX_ASSISTANT_DRAFT_LEN],
            decode_bytes: 0,
            decode_gpu_ms: 0.0,
            rng_state: 0x9E37_79B9_7F4A_7C15 ^ 0xBF58_476D_1CE4_E5B9,
            mtp_gate,
            suffix_trials: 0,
            suffix_probe_cooldown: 0,
            shortlist_synced_len: 0,
            generated_tokens,
        };
        let initial = StepTokens {
            tokens: vec![first_tok],
            finished,
            stop_reason: if finished { Some(stop_reason) } else { None },
        };
        Ok((session, prefill_out, reused, initial))
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }

    pub fn stats(&self) -> &SpecStats {
        &self.stats
    }

    pub fn stop_reason(&self) -> StopReason {
        self.stop_reason
    }

    pub fn decode_eff_gb_s(&self) -> f64 {
        if self.decode_gpu_ms > 0.0 {
            (self.decode_bytes as f64) / (self.decode_gpu_ms * 1e-3) / 1e9
        } else {
            0.0
        }
    }

    #[inline]
    fn next_rand_f32(&mut self) -> f32 {
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32) / ((1u32 << 24) as f32)
    }

    fn propose_suffix(&mut self, max_draft: usize) -> Vec<u32> {
        let cap = max_draft.min(self.suffix.current_draft_limit());
        let n = self.suffix.propose(&mut self.draft_buf[..cap]);
        self.draft_buf[..n].to_vec()
    }

    fn suffix_allowed_with_assistant(&self, engine: &Gemma4Engine) -> bool {
        if !self.suffix.has_high_confidence_match() {
            return false;
        }
        if self.suffix_trials > 0 && self.suffix.ema_acceptance() >= AUTO_SUFFIX_MIN_EMA {
            return true;
        }
        self.suffix_probe_cooldown == 0
            && has_verbatim_ngram_repeat(
                engine.cached_tokens(),
                self.pending_tok,
                AUTO_SUFFIX_REPEAT_LEN,
            )
    }

    pub fn next_step(
        &mut self,
        engine: &mut Gemma4Engine,
        mut assistant: Option<&mut Gemma4Assistant>,
    ) -> Result<StepTokens> {
        if self.finished {
            return Ok(StepTokens {
                tokens: Vec::new(),
                finished: true,
                stop_reason: Some(self.stop_reason),
            });
        }

        let remaining = self.cfg.max_tokens - self.emitted_count;
        let is_greedy = self.cfg.sampling.is_greedy();
        let use_chained_off = is_greedy
            && remaining >= 2
            && engine.supports_indirect_decode()
            && (matches!(self.cfg.spec_mode, SpecMode::Off)
                || (matches!(self.cfg.spec_mode, SpecMode::Auto)
                    && self.mtp_gate.pause_remaining() >= 2
                    && !self.suffix_allowed_with_assistant(engine)));
        if use_chained_off {
            let max_chain = match self.cfg.spec_mode {
                SpecMode::Auto => remaining.min(self.mtp_gate.pause_remaining()).min(8),
                _ => remaining.min(8),
            };
            let t_chain = Instant::now();
            let out = engine.forward_chain_greedy(self.pending_tok, self.cur_pos, max_chain)?;
            let chain_ns = t_chain.elapsed().as_nanos() as u64;
            let step_bytes = engine.estimate_step_bytes(1, self.cur_pos, true) * (max_chain as u64);
            self.decode_bytes = self.decode_bytes.saturating_add(step_bytes);
            self.decode_gpu_ms += out.gpu_ms;

            let mut emitted = Vec::with_capacity(max_chain);
            let mut hit_stop = None;
            let mut last_tok = self.pending_tok;
            let mut consumed = 0usize;
            for &tok in &out.token_ids {
                emitted.push(tok);
                consumed += 1;
                last_tok = tok;
                if let Some(sr) = check_stop(tok, &self.cfg) {
                    hit_stop = Some(sr);
                    break;
                }
            }
            let committed_kv_len = self.cur_pos + consumed;
            if consumed < max_chain {
                engine.truncate_to(committed_kv_len);
            }
            engine.push_committed_token(self.pending_tok);
            for &t in &emitted[..consumed.saturating_sub(1)] {
                engine.push_committed_token(t);
            }
            self.stats.verify_steps += consumed;
            if self.suffix_probe_cooldown > 0 {
                self.suffix_probe_cooldown = self.suffix_probe_cooldown.saturating_sub(consumed);
            }
            if matches!(self.cfg.spec_mode, SpecMode::Auto) {
                self.mtp_gate.record_off_block(consumed, chain_ns);
                self.mtp_gate.consume_pause_steps(consumed);
            }
            self.emitted_count += emitted.len();
            self.generated_tokens.extend_from_slice(&emitted);
            if let Some(sr) = hit_stop {
                self.finished = true;
                self.stop_reason = sr;
            } else if self.emitted_count >= self.cfg.max_tokens {
                self.finished = true;
                self.stop_reason = StopReason::Length;
            } else {
                self.pending_tok = last_tok;
                self.cur_pos = committed_kv_len;
                for &t in &emitted {
                    self.suffix.push_token(t);
                }
            }
            return Ok(StepTokens {
                tokens: emitted,
                finished: self.finished,
                stop_reason: if self.finished {
                    Some(self.stop_reason)
                } else {
                    None
                },
            });
        }

        let t_step = Instant::now();
        let max_draft = remaining.saturating_sub(1).min(MAX_ASSISTANT_DRAFT_LEN);

        if let Some(asst) = assistant.as_deref_mut() {
            let cached = engine.cached_tokens();
            if self.shortlist_synced_len == 0 {
                asst.ensure_shortlist(engine.weights().gguf(), self.cfg.draft_shortlist)?;
                asst.merge_shortlist_prompt(cached);
                self.shortlist_synced_len = cached.len();
            } else if self.shortlist_synced_len < cached.len() {
                asst.push_shortlist_tokens(&cached[self.shortlist_synced_len..]);
                self.shortlist_synced_len = cached.len();
            }
        }

        enum DraftSource {
            None,
            Suffix,
            Mtp,
        }

        let (draft, source) = if max_draft == 0 {
            (Vec::new(), DraftSource::None)
        } else {
            match self.cfg.spec_mode {
                SpecMode::Off => (Vec::new(), DraftSource::None),
                SpecMode::Suffix => {
                    let d = self.propose_suffix(max_draft);
                    let src = if d.is_empty() { DraftSource::None } else { DraftSource::Suffix };
                    (d, src)
                }
                SpecMode::Mtp { draft_len } => {
                    if let Some(asst) = assistant.as_deref_mut() {
                        let k = draft_len.clamp(1, max_draft);
                        let (d, _) = engine.draft_mtp_with_conf(
                            asst,
                            self.pending_tok,
                            self.cur_pos,
                            k,
                            self.cfg.draft_conf,
                        )?;
                        (d, DraftSource::Mtp)
                    } else {
                        (Vec::new(), DraftSource::None)
                    }
                }
                SpecMode::Auto => {
                    let allow_suffix = if assistant.is_none() {
                        self.suffix.has_high_confidence_match()
                    } else {
                        self.suffix_allowed_with_assistant(engine)
                    };
                    let s_draft = if allow_suffix {
                        self.propose_suffix(max_draft)
                    } else {
                        Vec::new()
                    };
                    if !s_draft.is_empty() {
                        (s_draft, DraftSource::Suffix)
                    } else if !self.mtp_gate.is_paused() {
                        if let Some(asst) = assistant {
                            let k = self.mtp_gate.draft_len().clamp(1, max_draft);
                            let (d, _) = engine.draft_mtp_with_conf(
                                asst,
                                self.pending_tok,
                                self.cur_pos,
                                k,
                                self.cfg.draft_conf,
                            )?;
                            (d, DraftSource::Mtp)
                        } else {
                            let d = self.propose_suffix(max_draft);
                            let src = if d.is_empty() { DraftSource::None } else { DraftSource::Suffix };
                            (d, src)
                        }
                    } else {
                        (Vec::new(), DraftSource::None)
                    }
                }
            }
        };

        let mut verify_tokens = Vec::with_capacity(1 + draft.len());
        verify_tokens.push(self.pending_tok);
        verify_tokens.extend_from_slice(&draft);

        let is_greedy = self.cfg.sampling.is_greedy();
        let sampling_mode = if is_greedy {
            SamplingMode::Greedy
        } else {
            SamplingMode::Logits
        };

        let step_bytes = engine.estimate_step_bytes(verify_tokens.len(), self.cur_pos, true);
        let out = engine.forward_window(&verify_tokens, self.cur_pos, sampling_mode)?;
        self.decode_bytes = self.decode_bytes.saturating_add(step_bytes);
        self.decode_gpu_ms += out.gpu_ms;

        let mut emitted = Vec::with_capacity(1 + draft.len());
        let mut accepted = 0usize;
        let mut hit_stop = None;
        let mut bonus_or_correction: Option<u32> = None;

        if is_greedy {
            while accepted < draft.len() && out.token_ids[accepted] == draft[accepted] {
                let d_tok = draft[accepted];
                emitted.push(d_tok);
                accepted += 1;
                if let Some(sr) = check_stop(d_tok, &self.cfg) {
                    hit_stop = Some(sr);
                    break;
                }
            }
            if hit_stop.is_none() {
                let next_tok = out.token_ids[accepted];
                emitted.push(next_tok);
                bonus_or_correction = Some(next_tok);
                if let Some(sr) = check_stop(next_tok, &self.cfg) {
                    hit_stop = Some(sr);
                }
            }
        } else {
            let vocab = engine.model_config().vocab_size;
            let logits_all = out.logits.as_deref().expect("logits present");
            for (i, &d_tok) in draft.iter().enumerate() {
                let logits_i = &logits_all[i * vocab..(i + 1) * vocab];
                let probs = filtered_probs(logits_i, &self.cfg.sampling);
                let p_draft = probs.get(d_tok as usize).copied().unwrap_or(0.0);
                if self.next_rand_f32() < p_draft {
                    emitted.push(d_tok);
                    accepted += 1;
                    if let Some(sr) = check_stop(d_tok, &self.cfg) {
                        hit_stop = Some(sr);
                        break;
                    }
                } else {
                    let corr = sample_residual(&probs, d_tok, self.next_rand_f32());
                    emitted.push(corr);
                    bonus_or_correction = Some(corr);
                    if let Some(sr) = check_stop(corr, &self.cfg) {
                        hit_stop = Some(sr);
                    }
                    break;
                }
            }
            if hit_stop.is_none() && bonus_or_correction.is_none() {
                let logits_last = &logits_all[accepted * vocab..(accepted + 1) * vocab];
                let bonus = self
                    .sampler
                    .sample_with_history(logits_last, &self.generated_tokens);
                emitted.push(bonus);
                bonus_or_correction = Some(bonus);
                if let Some(sr) = check_stop(bonus, &self.cfg) {
                    hit_stop = Some(sr);
                }
            }
        }

        // Roll back KV cache to committed prefix and align h_nextn to the last accepted position.
        let committed_kv_len = self.cur_pos + 1 + accepted;
        engine.truncate_to(committed_kv_len);
        engine.select_h_nextn_from_window(accepted)?;

        engine.push_committed_token(self.pending_tok);
        for &d_tok in &draft[..accepted] {
            engine.push_committed_token(d_tok);
        }

        self.stats.verify_steps += 1;
        self.stats.drafted += draft.len();
        self.stats.accepted += accepted;
        match source {
            DraftSource::Suffix => {
                self.stats.suffix_steps += 1;
                self.suffix.record_outcome(draft.len(), accepted);
                self.suffix_trials += 1;
                if self.suffix.ema_acceptance() < AUTO_SUFFIX_MIN_EMA {
                    self.suffix_probe_cooldown = AUTO_SUFFIX_COOLDOWN_STEPS;
                }
                self.mtp_gate.tick_pause();
            }
            DraftSource::Mtp => {
                self.stats.mtp_steps += 1;
                if self.suffix_probe_cooldown > 0 {
                    self.suffix_probe_cooldown -= 1;
                }
                if matches!(self.cfg.spec_mode, SpecMode::Auto) {
                    let step_ns = t_step.elapsed().as_nanos() as u64;
                    self.mtp_gate.record_outcome(accepted, draft.len(), step_ns);
                }
            }
            DraftSource::None => {
                if self.suffix_probe_cooldown > 0 {
                    self.suffix_probe_cooldown -= 1;
                }
                self.mtp_gate.tick_pause();
            }
        }

        self.emitted_count += emitted.len();
        self.generated_tokens.extend_from_slice(&emitted);
        if let Some(sr) = hit_stop {
            self.finished = true;
            self.stop_reason = sr;
        } else if self.emitted_count >= self.cfg.max_tokens {
            self.finished = true;
            self.stop_reason = StopReason::Length;
        } else if let Some(next_tok) = bonus_or_correction {
            self.pending_tok = next_tok;
            self.cur_pos = committed_kv_len;
            for &t in &emitted {
                self.suffix.push_token(t);
            }
        }

        Ok(StepTokens {
            tokens: emitted,
            finished: self.finished,
            stop_reason: if self.finished {
                Some(self.stop_reason)
            } else {
                None
            },
        })
    }
}

pub fn generate_with_callback(
    engine: &mut Gemma4Engine,
    assistant: Option<&mut Gemma4Assistant>,
    prompt: &[u32],
    cfg: GenerateConfig,
    mut on_tokens: impl FnMut(&[u32]),
) -> Result<GenerationOutput> {
    generate_until(engine, assistant, prompt, cfg, |tokens| {
        on_tokens(tokens);
        true
    })
}

/// Return false from the callback to stop before the next decode step.
pub fn generate_until(
    engine: &mut Gemma4Engine,
    mut assistant: Option<&mut Gemma4Assistant>,
    prompt: &[u32],
    cfg: GenerateConfig,
    mut on_tokens: impl FnMut(&[u32]) -> bool,
) -> Result<GenerationOutput> {
    let t_start = Instant::now();
    let (mut session, prefill_out, reused, initial) =
        SpeculativeSession::start(engine, prompt, cfg.clone())?;
    let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;

    let mut all_tokens = Vec::with_capacity(cfg.max_tokens);
    let mut cancelled = false;
    if !initial.tokens.is_empty() {
        cancelled = !on_tokens(&initial.tokens);
        all_tokens.extend_from_slice(&initial.tokens);
    }

    let t_decode = Instant::now();
    while !cancelled && !session.is_finished() {
        let step = session.next_step(engine, assistant.as_deref_mut())?;
        if !step.tokens.is_empty() {
            cancelled = !on_tokens(&step.tokens);
            all_tokens.extend_from_slice(&step.tokens);
        }
    }
    let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
    let prefill_ms = prefill_out.wall_ms;
    let prefill_tok_s = if prefill_ms > 0.0 {
        (prefill_out.prompt_tokens as f64) / (prefill_ms * 1e-3)
    } else {
        0.0
    };
    let decode_gen = all_tokens.len().saturating_sub(1);
    let decode_tok_s = if decode_ms > 0.0 && decode_gen > 0 {
        (decode_gen as f64) / (decode_ms * 1e-3)
    } else if decode_ms > 0.0 {
        (all_tokens.len() as f64) / (decode_ms * 1e-3)
    } else {
        0.0
    };

    Ok(GenerationOutput {
        token_ids: all_tokens,
        prompt_tokens: prompt.len(),
        reused_prefix_tokens: reused,
        ttft_ms,
        prefill_ms,
        prefill_gpu_ms: prefill_out.gpu_ms,
        prefill_eff_gb_s: prefill_out.eff_gb_s,
        decode_ms,
        decode_tok_s,
        prefill_tok_s,
        decode_eff_gb_s: session.decode_eff_gb_s(),
        spec_stats: session.stats().clone(),
        stop_reason: if cancelled { StopReason::Stop } else { session.stop_reason() },
    })
}

fn has_verbatim_ngram_repeat(committed: &[u32], pending_tok: u32, n: usize) -> bool {
    if n < 2 || committed.len() + 1 < 2 * n {
        return false;
    }
    let tail_prefix = &committed[committed.len() - (n - 1)..];
    committed
        .windows(n)
        .any(|w| &w[..n - 1] == tail_prefix && w[n - 1] == pending_tok)
}

fn check_stop(tok: u32, cfg: &GenerateConfig) -> Option<StopReason> {
    if cfg.eos_token_id == Some(tok) {
        return Some(StopReason::Eos);
    }
    if cfg.stop_token_ids.contains(&tok) {
        return Some(StopReason::Stop);
    }
    None
}

fn filtered_probs(logits: &[f32], params: &SamplingParams) -> Vec<f32> {
    let inv_temp = if params.temperature > 0.0 {
        1.0f32 / params.temperature
    } else {
        1.0
    };
    let mut items: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v * inv_temp))
        .collect();
    if params.top_k > 0 && params.top_k < items.len() {
        items.select_nth_unstable_by(params.top_k, |a, b| b.1.total_cmp(&a.1));
        items.truncate(params.top_k);
    }
    items.sort_by(|a, b| b.1.total_cmp(&a.1));

    let max_l = items[0].1;
    let mut sum = 0.0f32;
    for (_, v) in &mut items {
        let p = (*v - max_l).exp();
        *v = p;
        sum += p;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for (_, v) in &mut items {
            *v *= inv;
        }
    }

    if params.min_p > 0.0 && params.min_p < 1.0 {
        let cutoff = params.min_p * items[0].1;
        let keep = items
            .iter()
            .position(|&(_, p)| p < cutoff)
            .unwrap_or(items.len())
            .max(1);
        items.truncate(keep);
    }
    if params.top_p > 0.0 && params.top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = items.len();
        for (idx, &(_, p)) in items.iter().enumerate() {
            cum += p;
            if cum >= params.top_p {
                keep = idx + 1;
                break;
            }
        }
        items.truncate(keep.max(1));
    }

    let kept_sum: f32 = items.iter().map(|&(_, p)| p).sum();
    let mut probs = vec![0.0f32; logits.len()];
    if kept_sum > 0.0 {
        let inv = 1.0 / kept_sum;
        for (idx, p) in items {
            probs[idx] = p * inv;
        }
    }
    probs
}

fn sample_residual(probs: &[f32], rejected_tok: u32, rand_u: f32) -> u32 {
    let rej_p = probs.get(rejected_tok as usize).copied().unwrap_or(0.0);
    let rem_sum = (1.0f32 - rej_p).max(0.0);
    if rem_sum <= 1e-12 {
        return rejected_tok;
    }
    let target = rand_u * rem_sum;
    let mut acc = 0.0f32;
    for (idx, &p) in probs.iter().enumerate() {
        if idx as u32 == rejected_tok || p <= 0.0 {
            continue;
        }
        acc += p;
        if acc >= target {
            return idx as u32;
        }
    }
    probs
        .iter()
        .enumerate()
        .filter(|&(i, _)| i as u32 != rejected_tok)
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(rejected_tok, |(i, _)| i as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_verbatim_ngram_repeat_and_auto_pause_logic() {
        // Short 3-gram repeat must NOT pass the 6-gram verbatim check used to preempt MTP.
        let prompt_with_3gram = [10, 11, 12, 99, 100, 101, 10, 11];
        assert!(!has_verbatim_ngram_repeat(&prompt_with_3gram, 12, AUTO_SUFFIX_REPEAT_LEN));

        // Exact 6-gram cycle (like synthetic tg128/tg256) must trigger immediately.
        let cyclic = [1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5];
        assert!(has_verbatim_ngram_repeat(&cyclic, 6, AUTO_SUFFIX_REPEAT_LEN));

        // Early bailout triggers at step 6 when mean_len <= 1.65.
        let mut g_early = AutoMtpGate::new(3);
        assert_eq!(g_early.draft_len(), 3);
        for &acc in &[0, 0, 1, 0, 1, 0] {
            g_early.record_outcome(acc, 3, 20_000_000);
        }
        assert_eq!(g_early.pause_remaining, AUTO_MTP_PAUSE_STEPS);

        // Verify low-acceptance prose pauses cleanly after 10 steps EVEN if step 10 accepted 2 tokens!
        let mut g = AutoMtpGate::new(3);
        for &acc in &[1, 1, 0, 1, 0, 1, 1, 0, 0, 2] {
            g.record_outcome(acc, 3, 15_000_000);
        }
        assert_eq!(g.pause_remaining, AUTO_MTP_PAUSE_STEPS);
        assert_eq!(g.eval_window, AUTO_MTP_REPROBE_WINDOW);

        // Consecutive low-acceptance reprobe (4 steps, hysteresis <1.85) backs off from 40 to 80 steps.
        g.pause_remaining = 0;
        for &acc in &[0, 1, 1, 1] {
            g.record_outcome(acc, 3, 15_000_000);
        }
        assert_eq!(g.pause_remaining, AUTO_MTP_PAUSE_STEPS * 2);
        g.pause_remaining = 0;
        for &acc in &[0, 0, 1, 0] {
            g.record_outcome(acc, 3, 15_000_000);
        }
        assert_eq!(g.pause_remaining, AUTO_MTP_PAUSE_STEPS * 2);

        // Medium-acceptance 10-step stretch at K=3 (>= 1.80) and fast vs Off does NOT pause.
        let mut g_med = AutoMtpGate::new(3);
        let fast_step_ns_k3 = (AUTO_MTP_DEFAULT_OFF_MS_PER_TOK * 1.5 * 1_000_000.0) as u64;
        for &acc in &[1, 1, 0, 1, 1, 1, 1, 1, 1, 1] {
            g_med.record_outcome(acc, 3, fast_step_ns_k3);
        }
        assert_eq!(g_med.pause_remaining, 0);

        // K=6 throughput step-down: slow K=6 (> off_ms_per_tok) steps down to K=3 after 6 steps,
        // and if K=3 is also slower than Off, pauses to chained Off.
        let mut g_k6 = AutoMtpGate::new(6);
        assert_eq!(g_k6.draft_len(), 6);
        let slow_step_ns_k6 = (AUTO_MTP_DEFAULT_OFF_MS_PER_TOK * 4.2 * 1_000_000.0) as u64;
        for _ in 0..AUTO_MTP_EARLY_WINDOW {
            g_k6.record_outcome(2, 6, slow_step_ns_k6); // 4.2*off / 3 tok = 1.4*off > 1.1*off
        }
        assert_eq!(g_k6.draft_len(), 3);
        assert_eq!(g_k6.pause_remaining, 0);
        let slow_step_ns_k3 = (AUTO_MTP_DEFAULT_OFF_MS_PER_TOK * 2.8 * 1_000_000.0) as u64;
        for _ in 0..AUTO_MTP_EARLY_WINDOW {
            g_k6.record_outcome(1, 3, slow_step_ns_k3); // 2.8*off / 2 tok = 1.4*off > 1.1*off
        }
        assert_eq!(g_k6.pause_remaining, AUTO_MTP_PAUSE_STEPS);

        // Fast K=6 (< off_ms_per_tok) stays at K=6 without pausing.
        let mut g_fast = AutoMtpGate::new(6);
        let fast_step_ns_k6 = (AUTO_MTP_DEFAULT_OFF_MS_PER_TOK * 2.5 * 1_000_000.0) as u64;
        for _ in 0..AUTO_MTP_EARLY_WINDOW {
            g_fast.record_outcome(3, 6, fast_step_ns_k6); // 2.5*off / 4 tok = 0.625*off < 1.1*off
        }
        assert_eq!(g_fast.draft_len(), 6);
        assert_eq!(g_fast.pause_remaining, 0);
    }
}
