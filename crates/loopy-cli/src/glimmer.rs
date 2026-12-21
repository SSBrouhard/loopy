//! Muse Glimmer paths of `loopy run` and `loopy bench`.
//!
//! The model runs on the CUDA engine with greedy decoding. With a DFlash-2 drafter (`--assistant`,
//! or a `dflash-<model file>` next to the model) and `--spec auto|mtp`, the drafter proposes up to
//! 15 tokens per step and the target checks them in one pass; the output is the plain greedy
//! output.

use std::path::{Path, PathBuf};

use loopy_gguf::{glimmer_reasoning_strength, GLIMMER_DEFAULT_REASONING_STRENGTH};

use crate::SpecArg;

/// Drafts per verify step when `--draft-len` is not given: 15 on CUDA (full DFlash-2 block),
/// 7 on Apple Silicon Metal (fits inside one 8-token `simdgroup_matrix` tile).
#[cfg(not(target_os = "macos"))]
pub const DEFAULT_GLIMMER_DRAFT_LEN: usize = 15;
#[cfg(target_os = "macos")]
pub const DEFAULT_GLIMMER_DRAFT_LEN: usize = 7;
/// Largest `--draft-len`: the block of 16 holds the anchor and 15 drafts.
pub const MAX_GLIMMER_DRAFT_LEN: usize = 15;

/// The drafter to load: `--assistant`, else `dflash-<model file>` beside the model.
#[cfg_attr(target_os = "macos", allow(dead_code))]
pub fn resolve_drafter(model: &Path, assistant: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = assistant {
        return Some(p.to_path_buf());
    }
    let name = model.file_name()?.to_str()?;
    let sibling = model.with_file_name(format!("dflash-{name}"));
    sibling.exists().then_some(sibling)
}

/// `(use the drafter, drafts per step)` for `--spec` and `--draft-len`.
#[cfg_attr(target_os = "macos", allow(dead_code))]
pub fn resolve_glimmer_spec(spec: SpecArg, draft_len: Option<usize>, has_drafter: bool) -> anyhow::Result<(bool, usize)> {
    let k = draft_len.unwrap_or(DEFAULT_GLIMMER_DRAFT_LEN).clamp(1, MAX_GLIMMER_DRAFT_LEN);
    match spec {
        SpecArg::Off => Ok((false, 0)),
        SpecArg::Suffix => {
            anyhow::bail!("--spec suffix is not available for Muse Glimmer; use --spec mtp with a DFlash-2 drafter")
        }
        SpecArg::Mtp => {
            anyhow::ensure!(
                has_drafter,
                "--spec mtp needs a DFlash-2 drafter: pass --assistant <dflash-*.gguf> or place it next to the model"
            );
            Ok((true, k))
        }
        SpecArg::Auto => Ok((has_drafter, if has_drafter { k } else { 0 })),
    }
}

/// Reasoning strength for the chat template: `LOOPY_GLIMMER_REASONING` as a level name
/// (`low`, `medium`, `high`, `xhigh`) or a number, else the template default.
#[cfg_attr(target_os = "macos", allow(dead_code))]
pub fn reasoning_strength_from_env() -> u32 {
    match std::env::var("LOOPY_GLIMMER_REASONING") {
        Ok(v) => glimmer_reasoning_strength(&v)
            .or_else(|| v.trim().parse().ok())
            .unwrap_or(GLIMMER_DEFAULT_REASONING_STRENGTH),
        Err(_) => GLIMMER_DEFAULT_REASONING_STRENGTH,
    }
}

/// Today's UTC date as `YYYY-MM-DD` (the template's `Current date` line).
pub fn utc_date_today() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    civil_date(secs.div_euclid(86_400))
}

/// Proleptic Gregorian date of a day count since 1970-01-01.
fn civil_date(days: i64) -> String {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

pub use backend::{execute_bench, execute_run};

pub(crate) mod backend {
    use std::collections::BTreeMap;
    use std::io::{self, BufRead, Write};
    use std::path::Path;
    use std::time::Instant;

    use loopy_core::{GlimmerConfig, ModelArch};
    use loopy_engine::{GlimmerRunStats, GLM_MAX_BATCH};
    #[cfg(not(target_os = "macos"))]
    use loopy_engine::{CudaGlimmerEngine as GlimmerEngine, GlimmerCudaOptions as GlimmerOptions};
    #[cfg(target_os = "macos")]
    use loopy_engine::{Device, GlimmerMetalOptions as GlimmerOptions, MetalGlimmerEngine as GlimmerEngine};
    use loopy_gguf::{format_glimmer_chat_with, ChatFormatOptions, ChatMessage, GgufFile, Tokenizer};
    use serde::Serialize;

    use super::{reasoning_strength_from_env, resolve_drafter, resolve_glimmer_spec, utc_date_today};
    use crate::bench::{prepare_prompts, BenchArgs, PromptEntry};
    use crate::run::{RunArgs, TokenDump};
    use crate::sys::peak_rss_bytes;

    #[cfg(not(target_os = "macos"))]
    const DEFAULT_CTX: usize = 8192;
    #[cfg(target_os = "macos")]
    const DEFAULT_CTX: usize = 4096;

    pub(crate) struct Loaded {
        pub(crate) engine: GlimmerEngine,
        pub(crate) tokenizer: Tokenizer,
        pub(crate) stop_ids: Vec<u32>,
        drafter: Option<String>,
        load_ms: f64,
    }

    /// Stop tokens of a turn: end of text and `<|eot|>`. `<|eom|>` only ends one message of the
    /// turn (reasoning, commentary), so generation continues past it.
    fn stop_ids(cfg: &GlimmerConfig, tokenizer: &Tokenizer) -> Vec<u32> {
        let eom = tokenizer.token_to_id("<|eom|>");
        let mut ids: Vec<u32> = tokenizer.eog_token_ids().to_vec();
        ids.extend(cfg.eos_token_id);
        ids.extend(cfg.eot_token_id);
        ids.extend(tokenizer.token_to_id("<|eot|>"));
        ids.retain(|&t| Some(t) != eom);
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    pub(crate) fn load(model: &Path, drafter: Option<&Path>, ctx_size: Option<usize>) -> anyhow::Result<Loaded> {
        let t0 = Instant::now();
        let gguf = std::sync::Arc::new(GgufFile::open(model)?);
        let tokenizer = Tokenizer::from_gguf(&gguf)?;
        let ctx = ctx_size
            .or_else(|| {
                std::env::var("LOOPY_GLIMMER_CTX")
                    .ok()
                    .and_then(|v| v.trim().parse().ok())
            })
            .unwrap_or(DEFAULT_CTX);
        let opts = GlimmerOptions::from_env(ctx);
        #[cfg(not(target_os = "macos"))]
        let engine = match drafter {
            Some(p) => {
                anyhow::ensure!(p.exists(), "DFlash-2 drafter GGUF not found: {}", p.display());
                let dg = GgufFile::open(p)?;
                GlimmerEngine::load_with_drafter(&gguf, &dg, opts)?
            }
            None => GlimmerEngine::load(&gguf, opts, &[])?,
        };
        #[cfg(target_os = "macos")]
        let engine = {
            let dev = Device::system_default()?;
            match drafter {
                Some(p) => {
                    anyhow::ensure!(p.exists(), "DFlash-2 drafter GGUF not found: {}", p.display());
                    let dg = std::sync::Arc::new(GgufFile::open(p)?);
                    GlimmerEngine::load_with_drafter(dev, gguf, dg, opts)?
                }
                None => GlimmerEngine::load(dev, gguf, opts, &[])?,
            }
        };
        let stop_ids = stop_ids(engine.config(), &tokenizer);
        let load_ms = t0.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "[glimmer] loaded in {:.1} s: {} layers, {:.2} GiB on device, activations {}{}, context {}",
            load_ms / 1e3,
            engine.config().n_layers,
            engine.device_bytes()? as f64 / (1u64 << 30) as f64,
            engine.options().act.name(),
            match drafter {
                Some(p) => format!(", drafter {} ({})", p.display(), engine.options().drafter_act.name()),
                None => String::new(),
            },
            ctx
        );
        Ok(Loaded {
            engine,
            tokenizer,
            stop_ids,
            drafter: drafter.map(|p| p.display().to_string()),
            load_ms,
        })
    }

    pub(crate) fn load_batch(model: &Path, ctx_size: Option<usize>, max_batch: usize) -> anyhow::Result<Loaded> {
        let t0 = Instant::now();
        let gguf = std::sync::Arc::new(GgufFile::open(model)?);
        let tokenizer = Tokenizer::from_gguf(&gguf)?;
        let ctx = ctx_size
            .or_else(|| {
                std::env::var("LOOPY_GLIMMER_CTX")
                    .ok()
                    .and_then(|v| v.trim().parse().ok())
            })
            .unwrap_or(DEFAULT_CTX);
        let opts = GlimmerOptions::from_env(ctx);
        #[cfg(not(target_os = "macos"))]
        let engine = GlimmerEngine::load_batch(&gguf, opts, max_batch)?;
        #[cfg(target_os = "macos")]
        let engine = GlimmerEngine::load_batch(Device::system_default()?, gguf, opts, max_batch)?;
        let stop_ids = stop_ids(engine.config(), &tokenizer);
        let load_ms = t0.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "[glimmer] loaded batch(max={max_batch}) in {:.1} s: {} layers, {:.2} GiB on device, activations {}, context {}",
            load_ms / 1e3,
            engine.config().n_layers,
            engine.device_bytes()? as f64 / (1u64 << 30) as f64,
            engine.options().act.name(),
            ctx
        );
        Ok(Loaded {
            engine,
            tokenizer,
            stop_ids,
            drafter: None,
            load_ms,
        })
    }

    fn format_chat(messages: &[ChatMessage]) -> String {
        format_glimmer_chat_with(
            messages,
            ChatFormatOptions::default(),
            reasoning_strength_from_env(),
            Some(&utc_date_today()),
        )
    }

    fn check_fits(engine: &GlimmerEngine, prompt: usize, max_new: usize) -> anyhow::Result<()> {
        // A verify pass may run a full block past the last kept token.
        let need = prompt + max_new + 16;
        anyhow::ensure!(
            need <= engine.options().ctx_len,
            "prompt ({prompt} tokens) plus --max-tokens ({max_new}) exceeds the engine context of {} tokens; raise --ctx-size",
            engine.options().ctx_len
        );
        Ok(())
    }

    pub(crate) fn start_prompt(engine: &mut GlimmerEngine, prompt: &[u32]) -> anyhow::Result<usize> {
        if std::env::var("LOOPY_GLIMMER_PREFIX_CACHE").as_deref() == Ok("1") {
            for var in ["LOOPY_GLIMMER_PF_ATTN", "LOOPY_GLIMMER_PF_FP4", "LOOPY_GLIMMER_DYNAMIC_SPLIT"] {
                anyhow::ensure!(std::env::var(var).as_deref().unwrap_or("0") == "0",
                    "prefix caching requires exact prefill, disable {var}");
            }
            Ok(engine.reuse_prefix(prompt)?)
        } else {
            engine.reset()?;
            Ok(0)
        }
    }

    fn generate(
        engine: &mut GlimmerEngine,
        stop: &[u32],
        prompt: &[u32],
        max_new: usize,
        draft_len: usize,
        on_token: impl FnMut(u32),
    ) -> anyhow::Result<(Vec<u32>, GlimmerRunStats)> {
        check_fits(engine, prompt.len(), max_new)?;
        let cached = start_prompt(engine, prompt)?;
        let prompt = &prompt[cached..];
        Ok(if draft_len > 0 {
            engine.generate_dflash2(prompt, max_new, stop, draft_len, 0.0, on_token)?
        } else {
            engine.generate_greedy(prompt, max_new, stop, on_token)?
        })
    }

    fn print_stats(stats: &GlimmerRunStats, draft_len: usize) {
        eprintln!(
            "[stats] prompt {} tokens, prefill {:.1} tok/s ({:.1} ms); generated {} tokens, decode {:.1} tok/s",
            stats.prompt_tokens,
            stats.prefill_tok_per_sec(),
            stats.prefill_secs * 1e3,
            stats.generated,
            stats.decode_tok_per_sec()
        );
        if draft_len > 0 {
            eprintln!(
                "[dflash2] {} verify steps, {:.2} tokens per step, {} / {} drafts accepted ({} / {} of them lookup tokens), accept hist {:?}, draft {:.1} ms, target {:.1} ms",
                stats.spec.steps,
                stats.spec.mean_accepted_len(),
                stats.spec.accepted,
                stats.spec.drafted,
                stats.lookup_accepted,
                stats.lookup_drafted,
                stats.spec.hist,
                stats.draft_secs * 1e3,
                stats.target_secs * 1e3
            );
        }
    }

    pub fn execute_run(args: RunArgs, model: &Path, raw_prompt: Option<String>) -> anyhow::Result<()> {
        anyhow::ensure!(
            args.temp <= 0.0,
            "the Muse Glimmer engine decodes greedily; run with --temp 0 (the default)"
        );
        let drafter = resolve_drafter(model, args.assistant.as_deref());
        let (use_drafter, draft_len) = resolve_glimmer_spec(args.spec, args.draft_len, drafter.is_some())?;
        let mut rt = load(model, drafter.as_deref().filter(|_| use_drafter), args.ctx_size)?;
        let spec_name = if use_drafter { "dflash2" } else { "off" };

        let run_turn = |rt: &mut Loaded, prompt: &[u32]| -> anyhow::Result<(Vec<u32>, GlimmerRunStats, String)> {
            let mut stdout = io::stdout();
            // Special tokens are shown: they carry the recipient structure of the reply.
            let mut decoder = rt.tokenizer.stream_decoder(false);
            let mut text = String::new();
            let (tokens, stats) = generate(&mut rt.engine, &rt.stop_ids, prompt, args.max_tokens, draft_len, |t| {
                let piece = decoder.push(t);
                if !piece.is_empty() {
                    text.push_str(&piece);
                    let _ = stdout.write_all(piece.as_bytes());
                    let _ = stdout.flush();
                }
            })?;
            let tail = decoder.finish();
            text.push_str(&tail);
            stdout.write_all(tail.as_bytes())?;
            writeln!(stdout)?;
            stdout.flush()?;
            Ok((tokens, stats, text))
        };

        if args.chat {
            let mut messages: Vec<ChatMessage> = Vec::new();
            let system = args.system.clone().filter(|s| !s.is_empty());
            messages.extend(system.clone().map(ChatMessage::system));
            eprintln!(
                "Interactive Muse Glimmer chat ready (model={}, spec={spec_name}, /reset to clear, /exit to quit).",
                model.display()
            );
            let stdin = io::stdin();
            let mut reader = stdin.lock();
            let mut line = String::new();
            loop {
                eprint!("\n> ");
                io::stderr().flush()?;
                line.clear();
                if reader.read_line(&mut line)? == 0 {
                    break;
                }
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if matches!(trimmed, "/exit" | "/quit") {
                    break;
                }
                if trimmed == "/reset" {
                    rt.engine.reset()?;
                    messages.clear();
                    messages.extend(system.clone().map(ChatMessage::system));
                    eprintln!("[chat] State cleared.");
                    continue;
                }
                messages.push(ChatMessage::user(trimmed.to_string()));
                let prompt = rt.tokenizer.encode(&format_chat(&messages), rt.tokenizer.add_bos_token())?;
                let (_, stats, text) = run_turn(&mut rt, &prompt)?;
                messages.push(ChatMessage::assistant(text));
                print_stats(&stats, draft_len);
            }
            return Ok(());
        }

        let raw_prompt = raw_prompt.unwrap_or_default();
        let formatted = if args.chat_template {
            let mut msgs = Vec::new();
            msgs.extend(args.system.clone().filter(|s| !s.is_empty()).map(ChatMessage::system));
            msgs.push(ChatMessage::user(raw_prompt));
            format_chat(&msgs)
        } else {
            raw_prompt
        };
        let prompt = rt.tokenizer.encode(&formatted, rt.tokenizer.add_bos_token())?;
        let (tokens, stats, text) = run_turn(&mut rt, &prompt)?;
        print_stats(&stats, draft_len);

        if let Some(ref dump_path) = args.dump_tokens_json {
            if let Some(parent) = dump_path.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)?;
            }
            let dump = TokenDump {
                model: model.display().to_string(),
                spec_mode: spec_name.to_string(),
                prompt_tokens: prompt,
                generated_tokens: tokens,
                text,
                ttft_ms: stats.prefill_secs * 1e3,
                prefill_tok_s: stats.prefill_tok_per_sec(),
                decode_tok_s: stats.decode_tok_per_sec(),
                eff_gb_s: 0.0,
                spec_accept_rate: stats.spec.acceptance_rate(),
                peak_rss_bytes: peak_rss_bytes(),
            };
            serde_json::to_writer_pretty(std::fs::File::create(dump_path)?, &dump)?;
        }
        Ok(())
    }

    #[derive(Debug, Serialize)]
    struct ModeResult {
        decode_tok_s: f64,
        decode_ms: f64,
        prefill_tok_s: f64,
        prefill_ms: f64,
        generated_tokens: usize,
        verify_steps: usize,
        plain_steps: usize,
        drafted: usize,
        accepted: usize,
        mean_tokens_per_step: f64,
        accept_hist: Vec<usize>,
        draft_skipped_steps: usize,
        chained_steps: usize,
        /// Copies proposed and accepted, including tree branches and skipped drafts.
        lookup_drafted: usize,
        lookup_accepted: usize,
        /// Mean tokens in the target pass of a verify step, the anchor included.
        pass_tokens_per_step: f64,
        draft_ms: f64,
        target_ms: f64,
        /// Decode rate of every timed repetition.
        reps_decode_tok_s: Vec<f64>,
    }

    #[derive(Debug, Serialize)]
    struct PromptResult {
        id: String,
        prompt_tokens: usize,
        max_tokens: usize,
        plain: Option<ModeResult>,
        dflash2: Option<ModeResult>,
        /// Speculative tokens equal the plain greedy tokens (`None` when only one mode ran).
        tokens_match: Option<bool>,
        token_ids: Vec<u32>,
        text: String,
    }

    #[derive(Debug, Serialize)]
    struct SyntheticResult {
        n_prompt: usize,
        n_gen: usize,
        wall_ms: f64,
        tok_per_sec: f64,
    }

    #[derive(Debug, Serialize)]
    struct BatchResult {
        batch_size: usize,
        prompt_tokens: usize,
        generated_tokens: usize,
        prefill_ms: f64,
        decode_ms: f64,
        wall_ms: f64,
        decode_steps: usize,
        agg_decode_tok_s: f64,
        agg_e2e_tok_s: f64,
        per_stream_decode_tok_s: f64,
        device_bytes: u64,
        exact_match_slots: Option<usize>,
        reps_agg_decode_tok_s: Vec<f64>,
    }

    #[derive(Debug, Serialize)]
    struct GlimmerBenchOutput {
        engine: &'static str,
        model: String,
        drafter: Option<String>,
        activations: String,
        drafter_activations: Option<String>,
        draft_len: usize,
        reps: usize,
        model_load_ms: f64,
        device_bytes: u64,
        peak_rss_bytes: u64,
        synthetic: BTreeMap<String, SyntheticResult>,
        prompts: Vec<PromptResult>,
        #[serde(skip_serializing_if = "BTreeMap::is_empty")]
        batches: BTreeMap<String, BatchResult>,
    }

    fn median(mut v: Vec<f64>) -> f64 {
        v.sort_by(f64::total_cmp);
        if v.is_empty() {
            0.0
        } else {
            v[v.len() / 2]
        }
    }

    /// One warm-up run (it captures the launch graphs of every pass size it meets), then
    /// `reps` timed runs. Reports the repetition with the median decode rate.
    fn bench_mode(
        rt: &mut Loaded,
        prompt: &[u32],
        max_new: usize,
        draft_len: usize,
        reps: usize,
    ) -> anyhow::Result<(ModeResult, Vec<u32>)> {
        let run = |rt: &mut Loaded| -> anyhow::Result<_> {
            check_fits(&rt.engine, prompt.len(), max_new)?;
            rt.engine.reset()?;
            if draft_len == 0 {
                Ok(rt.engine.bench_target(prompt, max_new, &rt.stop_ids)?)
            } else {
                generate(&mut rt.engine, &rt.stop_ids, prompt, max_new, draft_len, |_| {})
            }
        };
        let (tokens, _) = run(rt)?;
        let mut runs: Vec<GlimmerRunStats> = Vec::with_capacity(reps);
        for _ in 0..reps {
            let (again, stats) = run(rt)?;
            anyhow::ensure!(again == tokens, "a repeated run produced different tokens");
            runs.push(stats);
        }
        let rates: Vec<f64> = runs.iter().map(GlimmerRunStats::decode_tok_per_sec).collect();
        let mid = median(rates.clone());
        let pick = runs
            .iter()
            .min_by(|a, b| {
                (a.decode_tok_per_sec() - mid)
                    .abs()
                    .total_cmp(&(b.decode_tok_per_sec() - mid).abs())
            })
            .expect("at least one repetition");
        let prefill = median(runs.iter().map(GlimmerRunStats::prefill_tok_per_sec).collect());
        Ok((
            ModeResult {
                decode_tok_s: pick.decode_tok_per_sec(),
                decode_ms: pick.decode_secs * 1e3,
                prefill_tok_s: prefill,
                prefill_ms: median(runs.iter().map(|r| r.prefill_secs * 1e3).collect()),
                generated_tokens: pick.generated,
                verify_steps: pick.spec.steps,
                plain_steps: pick.spec.plain_steps,
                drafted: pick.spec.drafted,
                accepted: pick.spec.accepted,
                mean_tokens_per_step: pick.spec.mean_accepted_len(),
                accept_hist: pick.spec.hist.clone(),
                draft_skipped_steps: pick.draft_skipped_steps,
                chained_steps: pick.chained_steps,
                lookup_drafted: pick.lookup_drafted,
                lookup_accepted: pick.lookup_accepted,
                pass_tokens_per_step: if pick.spec.steps > 0 {
                    pick.pass_tokens as f64 / pick.spec.steps as f64
                } else {
                    0.0
                },
                draft_ms: pick.draft_secs * 1e3,
                target_ms: pick.target_secs * 1e3,
                reps_decode_tok_s: rates,
            },
            tokens,
        ))
    }

    pub fn execute_bench(args: BenchArgs, entries: Option<&[PromptEntry]>) -> anyhow::Result<()> {
        let drafter = resolve_drafter(&args.model, args.assistant.as_deref());
        let (use_drafter, draft_len) = resolve_glimmer_spec(args.spec, args.draft_len, drafter.is_some())?;
        let run_batches = !args.batch.is_empty();
        let run_single = !args.skip_synthetic
            || !args.skip_prompts
            || std::env::var("LOOPY_GLIMMER_PPL_TEXT").is_ok()
            || !run_batches;
        let reps: usize = std::env::var("LOOPY_BENCH_REPS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(3)
            .max(1);

        let mut synthetic = BTreeMap::new();
        let mut prompts = Vec::new();
        let mut model_load_ms = 0.0;
        let mut device_bytes = 0u64;
        let mut drafter_name = None;
        let mut act_name = String::new();
        let mut drafter_act_name = None;
        let mut batch_prompt_pool: Vec<(String, Vec<u32>, usize)> = Vec::new();

        if run_single {
            let mut rt = load(&args.model, drafter.as_deref().filter(|_| use_drafter), args.ctx_size)?;
            model_load_ms = rt.load_ms;
            device_bytes = rt.engine.device_bytes()?;
            drafter_name = rt.drafter.clone();
            act_name = rt.engine.options().act.name().to_string();
            drafter_act_name = rt.drafter.as_ref().map(|_| rt.engine.options().drafter_act.name().to_string());
            let all_prepared = match entries {
                Some(e) if !args.skip_prompts || run_batches => prepare_prompts(ModelArch::Glimmer, &rt.tokenizer, e)?,
                _ => Vec::new(),
            };
            if run_batches {
                for p in &all_prepared {
                    let max_new = args.max_tokens.or(p.entry.max_tokens).unwrap_or(128);
                    batch_prompt_pool.push((p.entry.id.clone(), p.tokens.clone(), max_new));
                }
            }
            let prepared = if args.skip_prompts { Vec::new() } else { all_prepared };

            if let Ok(path) = std::env::var("LOOPY_GLIMMER_PPL_TEXT") {
                let text = std::fs::read_to_string(path)?;
                let ids = rt.tokenizer.encode(&text, rt.tokenizer.add_bos_token())?;
                let mut predictions = Vec::new();
                let mut nll = 0f64;
                let mut correct = 0usize;
                let mut count = 0usize;
                for block in ids.chunks_exact(512).take(64) {
                    rt.engine.reset()?;
                    let mut pos = 0;
                    for chunk in block[..511].chunks(rt.engine.options().max_tok) {
                        let pred = rt.engine.score_window(chunk)?;
                        for (i, &top) in pred.iter().enumerate() {
                            let logits = rt.engine.last_logits(i)?;
                            let label = block[pos + 1];
                            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                            nll += max - logits[label as usize] as f64
                                + logits.iter().map(|&x| (x as f64 - max).exp()).sum::<f64>().ln();
                            predictions.push(top);
                            correct += usize::from(top == label);
                            count += 1;
                            pos += 1;
                        }
                    }
                }
                anyhow::ensure!(count > 0, "need at least 512 tokens");
                if let Ok(path) = std::env::var("LOOPY_GLIMMER_PPL_DUMP") {
                    let mut bytes = Vec::new();
                    for id in ids.iter().take(count / 511 * 512).chain(&predictions) {
                        bytes.extend_from_slice(&id.to_le_bytes());
                    }
                    std::fs::write(path, bytes)?;
                }
                println!(
                    "{}",
                    serde_json::json!({"tokens": count, "ppl": (nll/count as f64).exp(), "top1_accuracy": correct as f64/count as f64})
                );
                return Ok(());
            }
            if !args.skip_synthetic {
                // Prompt-shaped tokens: the longest suite prompt repeated, else a fixed id pattern.
                let vocab = rt.engine.config().vocab_size;
                let base: Vec<u32> = prepared
                    .iter()
                    .map(|p| p.tokens.clone())
                    .max_by_key(Vec::len)
                    .unwrap_or_else(|| (0..997u32).map(|i| 1000 + (i * 7919) % (vocab as u32 / 2)).collect());
                let ctx = rt.engine.options().ctx_len;
                for n in [128usize, 512, 2048] {
                    if n + 16 > ctx {
                        continue;
                    }
                    let toks: Vec<u32> = base.iter().copied().cycle().take(n).collect();
                    rt.engine.bench_target(&toks, 0, &[])?;
                    let mut best = f64::INFINITY;
                    for _ in 0..reps {
                        best = best.min(rt.engine.bench_target(&toks, 0, &[])?.1.prefill_secs);
                    }
                    synthetic.insert(
                        format!("pp{n}"),
                        SyntheticResult { n_prompt: n, n_gen: 0, wall_ms: best * 1e3, tok_per_sec: n as f64 / best },
                    );
                }
                // Plain decode of 128 tokens after a short prompt, stop tokens ignored.
                let toks: Vec<u32> = base.iter().copied().take(32).collect();
                let mut best = f64::INFINITY;
                for rep in 0..=reps {
                    let (_, stats) = rt.engine.bench_target(&toks, 129, &[])?;
                    if rep > 0 {
                        best = best.min(stats.decode_secs);
                    }
                }
                synthetic.insert(
                    "tg128".to_string(),
                    SyntheticResult { n_prompt: 32, n_gen: 128, wall_ms: best * 1e3, tok_per_sec: 128.0 / best },
                );
            }

            // A tuning sweep may reuse an independent greedy reference. Do not
            // copy its timings into the new run or label them as measured here.
            let mut reference = BTreeMap::<String, Vec<u32>>::new();
            if let Ok(path) = std::env::var("LOOPY_GLIMMER_REFERENCE") {
                anyhow::ensure!(use_drafter && args.json, "a saved reference requires DFlash-2 and --json");
                let data: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
                for row in data["prompts"].as_array().ok_or_else(|| anyhow::anyhow!("no reference prompts"))? {
                    reference.insert(serde_json::from_value(row["id"].clone())?, serde_json::from_value(row["token_ids"].clone())?);
                }
                anyhow::ensure!(!reference.is_empty(), "empty reference");
            }
            prompts.reserve(prepared.len());
            for (index, p) in prepared.iter().enumerate() {
                eprintln!("[glimmer] {}/{} {}", index + 1, prepared.len(), p.entry.id);
                let max_new = args.max_tokens.or(p.entry.max_tokens).unwrap_or(128);
                let (plain, plain_tokens) = if reference.is_empty() {
                    let (timing, ids) = bench_mode(&mut rt, &p.tokens, max_new, 0, reps)?;
                    (Some(timing), ids)
                } else {
                    let ids = reference.get(&p.entry.id).ok_or_else(|| anyhow::anyhow!("missing reference {}", p.entry.id))?;
                    (None, ids[..max_new.min(ids.len())].to_vec())
                };
                let (spec, tokens_match, actual) = if use_drafter {
                    let (m, spec_tokens) = bench_mode(&mut rt, &p.tokens, max_new, draft_len, reps)?;
                    let same = spec_tokens == plain_tokens;
                    if !same {
                        eprintln!("[warn] prompt '{}': speculative tokens differ from plain greedy tokens", p.entry.id);
                    }
                    (Some(m), Some(same), spec_tokens)
                } else {
                    (None, None, Vec::new())
                };
                let saved = if plain.is_some() { plain_tokens } else { actual };
                let text = rt.tokenizer.decode(&saved, false)?;
                prompts.push(PromptResult {
                    id: p.entry.id.clone(),
                    prompt_tokens: p.tokens.len(),
                    max_tokens: max_new,
                    plain,
                    dflash2: spec,
                    tokens_match,
                    token_ids: saved,
                    text,
                });
            }
            // Drop single-stream runtime before loading the multi-slot batched engine so weights
            // are never resident twice on a 32 GB GPU.
            drop(rt);
        }

        let mut batches = BTreeMap::new();
        if run_batches {
            let max_batch_req = args.batch.iter().copied().max().unwrap_or(1).clamp(1, GLM_MAX_BATCH);
            let mut brt = load_batch(&args.model, args.ctx_size, max_batch_req)?;
            let batch_dev_bytes = brt.engine.device_bytes()?;
            if !run_single {
                model_load_ms = brt.load_ms;
                device_bytes = batch_dev_bytes;
                act_name = brt.engine.options().act.name().to_string();
            }
            if batch_prompt_pool.is_empty() {
                if let Some(e) = entries {
                    for p in prepare_prompts(ModelArch::Glimmer, &brt.tokenizer, e)? {
                        let max_new = args.max_tokens.or(p.entry.max_tokens).unwrap_or(128);
                        batch_prompt_pool.push((p.entry.id, p.tokens, max_new));
                    }
                }
            }
            if batch_prompt_pool.is_empty() {
                let vocab = brt.engine.config().vocab_size as u32;
                let max_new = args.max_tokens.unwrap_or(128);
                let toks: Vec<u32> = (0..128u32).map(|i| 1000 + (i * 7919) % (vocab / 2)).collect();
                batch_prompt_pool.push(("synthetic".to_string(), toks, max_new));
            }
            let verify_parity = std::env::var("LOOPY_GLIMMER_BATCH_VERIFY").as_deref() != Ok("0");
            let mut single_ref_cache: BTreeMap<usize, Vec<u32>> = BTreeMap::new();

            for &req_b in &args.batch {
                let b = req_b.clamp(1, max_batch_req);
                let mut b_prompts: Vec<&[u32]> = Vec::with_capacity(b);
                let mut b_max: Vec<usize> = Vec::with_capacity(b);
                let mut b_pool_idx: Vec<usize> = Vec::with_capacity(b);
                let ctx_lim = brt.engine.options().ctx_len;
                for slot in 0..b {
                    let idx = slot % batch_prompt_pool.len();
                    let (_, ref toks, max_new) = batch_prompt_pool[idx];
                    anyhow::ensure!(
                        toks.len() + max_new + 16 <= ctx_lim,
                        "batch{b} slot {slot} prompt ({} + {max_new}) exceeds --ctx-size {ctx_lim}",
                        toks.len()
                    );
                    b_prompts.push(toks.as_slice());
                    b_max.push(max_new);
                    b_pool_idx.push(idx);
                }
                // Warmup pass (captures CUDA graphs for prefill chunks and batch size b).
                let warm = brt.engine.generate_batch_greedy(&b_prompts, &b_max, &brt.stop_ids)?;
                let mut runs = Vec::with_capacity(reps);
                for _ in 0..reps {
                    let st = brt.engine.generate_batch_greedy(&b_prompts, &b_max, &brt.stop_ids)?;
                    anyhow::ensure!(st.streams == warm.streams, "batch{b}: repeated run produced different tokens");
                    runs.push(st);
                }
                let exact_match_slots = if verify_parity {
                    let mut matched = 0usize;
                    for (slot, &idx) in b_pool_idx.iter().enumerate() {
                        let ref_toks = if let Some(cached) = single_ref_cache.get(&idx) {
                            cached.clone()
                        } else {
                            let (_, ref toks, max_new) = batch_prompt_pool[idx];
                            let one = brt.engine.generate_batch_greedy(&[toks.as_slice()], &[max_new], &brt.stop_ids)?;
                            let v = one.streams[0].clone();
                            single_ref_cache.insert(idx, v.clone());
                            v
                        };
                        if warm.streams[slot] == ref_toks {
                            matched += 1;
                        } else {
                            eprintln!("[warn] batch{b} slot {slot} ({}) differs from B=1 greedy", batch_prompt_pool[idx].0);
                        }
                    }
                    Some(matched)
                } else {
                    None
                };
                let rates: Vec<f64> = runs.iter().map(|r| r.agg_decode_tok_per_sec()).collect();
                let mid = median(rates.clone());
                let pick = runs
                    .iter()
                    .min_by(|a, b| {
                        (a.agg_decode_tok_per_sec() - mid)
                            .abs()
                            .total_cmp(&(b.agg_decode_tok_per_sec() - mid).abs())
                    })
                    .expect("at least one repetition");
                eprintln!(
                    "[glimmer] batch{b}: {:.1} tok/s agg decode ({:.1}/stream, {:.1} agg e2e, {} tok in {:.1} ms, parity {:?}/{b})",
                    pick.agg_decode_tok_per_sec(),
                    pick.per_stream_decode_tok_per_sec(),
                    pick.agg_e2e_tok_per_sec(),
                    pick.generated_tokens,
                    pick.decode_secs * 1e3,
                    exact_match_slots,
                );
                batches.insert(
                    format!("batch{b}"),
                    BatchResult {
                        batch_size: b,
                        prompt_tokens: pick.prompt_tokens,
                        generated_tokens: pick.generated_tokens,
                        prefill_ms: pick.prefill_secs * 1e3,
                        decode_ms: pick.decode_secs * 1e3,
                        wall_ms: pick.wall_secs * 1e3,
                        decode_steps: pick.decode_steps,
                        agg_decode_tok_s: pick.agg_decode_tok_per_sec(),
                        agg_e2e_tok_s: pick.agg_e2e_tok_per_sec(),
                        per_stream_decode_tok_s: pick.per_stream_decode_tok_per_sec(),
                        device_bytes: batch_dev_bytes,
                        exact_match_slots,
                        reps_agg_decode_tok_s: rates,
                    },
                );
            }
        }

        let out = GlimmerBenchOutput {
            engine: if cfg!(target_os = "macos") { "loopy-metal" } else { "loopy-cuda" },
            model: args.model.display().to_string(),
            drafter: drafter_name,
            activations: act_name,
            drafter_activations: drafter_act_name,
            draft_len,
            reps,
            model_load_ms,
            device_bytes,
            peak_rss_bytes: peak_rss_bytes(),
            synthetic,
            prompts,
            batches,
        };
        if args.json {
            println!("{}", serde_json::to_string_pretty(&out)?);
            return Ok(());
        }
        println!("Muse Glimmer on CUDA: {}", out.model);
        for (name, s) in &out.synthetic {
            println!("  {name:<8} {:>9.1} tok/s  ({:.1} ms)", s.tok_per_sec, s.wall_ms);
        }
        if !out.prompts.is_empty() {
            println!(
                "  {:<16} {:>7} {:>12} {:>12} {:>12} {:>10} {:>7}",
                "prompt", "tokens", "prefill t/s", "plain t/s", "dflash2 t/s", "tok/step", "match"
            );
            for p in &out.prompts {
                let plain = p.plain.as_ref();
                let spec = p.dflash2.as_ref();
                println!(
                    "  {:<16} {:>7} {:>12.1} {:>12.1} {:>12} {:>10} {:>7}",
                    p.id,
                    p.prompt_tokens,
                    plain.map_or(0.0, |m| m.prefill_tok_s),
                    plain.map_or(0.0, |m| m.decode_tok_s),
                    spec.map_or("-".to_string(), |m| format!("{:.1}", m.decode_tok_s)),
                    spec.map_or("-".to_string(), |m| format!("{:.2}", m.mean_tokens_per_step)),
                    p.tokens_match.map_or("-", |b| if b { "yes" } else { "NO" })
                );
            }
        }
        if !out.batches.is_empty() {
            println!("\nBatched throughput:");
            println!(
                "  {:<8} {:>7} {:>7} {:>9} {:>10} {:>10} {:>9} {:>8}",
                "Batch", "P-Tok", "G-Tok", "Dec (ms)", "AggDec/s", "AggE2E/s", "Stream/s", "Parity"
            );
            for (name, b) in &out.batches {
                let par = b.exact_match_slots.map_or("-".to_string(), |m| format!("{m}/{}", b.batch_size));
                println!(
                    "  {:<8} {:>7} {:>7} {:>9.1} {:>10.1} {:>10.1} {:>9.1} {:>8}",
                    name,
                    b.prompt_tokens,
                    b.generated_tokens,
                    b.decode_ms,
                    b.agg_decode_tok_s,
                    b.agg_e2e_tok_s,
                    b.per_stream_decode_tok_s,
                    par
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_resolution() {
        assert_eq!(resolve_glimmer_spec(SpecArg::Off, Some(8), true).unwrap(), (false, 0));
        assert_eq!(resolve_glimmer_spec(SpecArg::Auto, None, false).unwrap(), (false, 0));
        assert_eq!(resolve_glimmer_spec(SpecArg::Auto, None, true).unwrap(), (true, DEFAULT_GLIMMER_DRAFT_LEN));
        assert_eq!(resolve_glimmer_spec(SpecArg::Mtp, Some(40), true).unwrap(), (true, 15));
        assert_eq!(resolve_glimmer_spec(SpecArg::Mtp, Some(0), true).unwrap(), (true, 1));
        assert!(resolve_glimmer_spec(SpecArg::Mtp, None, false).is_err());
        assert!(resolve_glimmer_spec(SpecArg::Suffix, None, true).is_err());
    }

    #[test]
    fn civil_dates() {
        assert_eq!(civil_date(0), "1970-01-01");
        assert_eq!(civil_date(19_782), "2024-02-29");
        assert_eq!(civil_date(20_805), "2026-12-18");
        assert_eq!(civil_date(-1), "1969-12-31");
    }

    #[test]
    fn drafter_lookup() {
        let dir = std::env::temp_dir().join(format!("loopy-glimmer-drafter-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("Model-INT4-Q4_K.gguf");
        assert_eq!(resolve_drafter(&model, None), None);
        let sibling = dir.join("dflash-Model-INT4-Q4_K.gguf");
        std::fs::write(&sibling, b"x").unwrap();
        assert_eq!(resolve_drafter(&model, None), Some(sibling));
        let explicit = dir.join("other.gguf");
        assert_eq!(resolve_drafter(&model, Some(&explicit)), Some(explicit));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
