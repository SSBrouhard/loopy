use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use clap::Args;
use loopy_core::{ModelArch, SamplingParams, DEFAULT_SHORTLIST_SIZE};
#[cfg(target_os = "macos")]
use loopy_engine::{BatchInkling2Engine, Inkling2Weights};
#[cfg(not(target_os = "macos"))]
use loopy_engine::{
    BatchInkling2Engine, Inkling2Weights, INKLING2_MAX_BATCH_SEQS,
};
use loopy_engine::{BatchQwen4Engine, Device, Qwen4Weights};
use loopy_engine::{
    generate_with_callback, BatchEngineConfig, BatchGemma4Engine, EngineConfig, GenerateConfig,
    SamplingMode, SpecMode, MAX_BATCH_SEQS,
};
#[cfg(target_os = "macos")]
use loopy_gguf::GgufFile;
use loopy_gguf::{ChatFormatOptions, ChatMessage, Tokenizer};
use serde::{Deserialize, Serialize};

#[cfg(target_os = "macos")]
use crate::common::LoadedInkling2Runtime;
#[cfg(not(target_os = "macos"))]
use crate::common::{resolve_inkling2_repack, LoadedInkling2Runtime};
use crate::common::{
    resolve_spec_mode_for_arch, LoadedQwen4Runtime,
};
use crate::common::{
    detect_model_arch, format_chat_for_arch, open_weights, resolve_spec_mode, LoadedRuntime,
    RuntimeOpts,
};
use crate::sys::{format_bytes, peak_rss_bytes};
use crate::SpecArg;

/// Run standardized microbenchmarks (pp128/512/2048, tg128/256), prompt suite, and batch benchmarks.
#[derive(Debug, Args)]
pub struct BenchArgs {
    /// Built-in name, cached filename or local GGUF path.
    #[arg(short = 'm', long)]
    pub model: PathBuf,

    /// Gemma MTP, Inkling 2 DSpark, or Qwen4 DFlash2 assistant name or path.
    #[arg(long)]
    pub assistant: Option<PathBuf>,

    /// Path to standardized prompts JSON (defaults to bench/prompts.json if present).
    #[arg(long)]
    pub prompts_json: Option<PathBuf>,

    /// Speculative decoding strategy.
    #[arg(long, value_enum, default_value_t = SpecArg::Auto)]
    pub spec: SpecArg,

    /// Draft length K for speculative decoding.
    #[arg(long)]
    pub draft_len: Option<usize>,

    /// Override max_tokens for prompt suite and batch runs.
    #[arg(long)]
    pub max_tokens: Option<usize>,

    /// Skip synthetic pp128/512/2048 and tg128/256 microbenchmarks.
    #[arg(long)]
    pub skip_synthetic: bool,

    /// Skip single-stream prompt suite benchmarks.
    #[arg(long)]
    pub skip_prompts: bool,

    /// Emit machine-readable JSON to stdout.
    #[arg(long)]
    pub json: bool,

    /// Include per-stage GPU profiling breakdown.
    #[arg(long)]
    pub profile: bool,

    /// Enable FP16 accumulation paths where supported.
    #[arg(long)]
    pub fp16_acc: bool,

    /// Qwen4 single-stream context size in tokens, prompt plus output (default 8192).
    /// For Gemma 4 it is the starting size of the full-attention K/V, which grows on demand.
    #[arg(long)]
    pub ctx_size: Option<usize>,

    /// Run parallel batched throughput benchmarks for one or more batch sizes (e.g. --batch 8 or --batch 4,8,16).
    #[arg(long, alias = "parallel", value_delimiter = ',')]
    pub batch: Vec<usize>,

    /// Reference JSON from `loopy reference` (e.g. bench/results/qwen4_f32_reference.json).
    /// Reports, per prompt, where greedy tokens leave the reference and whether that step is
    /// a near-tie in the reference.
    #[arg(long)]
    pub reference: Option<PathBuf>,

    /// Reference margin (logits) under which a divergence counts as a near-tie.
    #[arg(long, default_value_t = 0.25)]
    pub near_tie: f32,

    #[command(flatten)]
    pub runtime_opts: RuntimeOpts,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum PromptSuiteFile {
    Wrapped { prompts: Vec<PromptEntry> },
    List(Vec<PromptEntry>),
}

impl PromptSuiteFile {
    pub fn into_prompts(self) -> Vec<PromptEntry> {
        match self {
            PromptSuiteFile::Wrapped { prompts } => prompts,
            PromptSuiteFile::List(prompts) => prompts,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct PromptEntry {
    pub id: String,
    pub prompt: String,
    #[serde(default)]
    pub chat_template: bool,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub formatted_prompt: Option<String>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temp: Option<f32>,
    #[serde(default)]
    pub expected_prompt_tokens: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct BenchOutput {
    pub engine: &'static str,
    pub model: String,
    pub assistant_model: Option<String>,
    pub spec_mode: String,
    pub draft_len: usize,
    pub fp16_acc: bool,
    pub packed: bool,
    pub model_load_ms: f64,
    pub peak_rss_bytes: u64,
    pub synthetic: BTreeMap<String, SyntheticBenchResult>,
    pub prompts: Vec<PromptBenchResult>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub batches: BTreeMap<String, BatchBenchResult>,
    pub profile: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_parity: Option<serde_json::Value>,
}

#[derive(Debug, Serialize)]
pub struct SyntheticBenchResult {
    pub n_prompt: usize,
    pub n_gen: usize,
    pub wall_ms: f64,
    pub tok_per_sec: f64,
    pub eff_gb_s: f64,
    pub accept_rate: f64,
    pub drafted: usize,
    pub accepted: usize,
}

#[derive(Debug, Serialize)]
pub struct PromptBenchResult {
    pub id: String,
    pub prompt_tokens: usize,
    pub prompt_token_ids: Vec<u32>,
    pub generated_tokens: usize,
    pub ttft_ms: f64,
    pub prefill_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_ms: f64,
    pub decode_tok_s: f64,
    pub total_ms: f64,
    pub eff_gb_s: f64,
    pub verify_steps: usize,
    pub spec_accept_rate: f64,
    pub spec_drafted: usize,
    pub spec_accepted: usize,
    pub mean_accept_len: f64,
    pub stop_reason: String,
    pub token_ids: Vec<u32>,
    pub text: String,
    pub peak_rss_bytes: u64,
}

#[derive(Debug, Serialize)]
pub struct BatchBenchResult {
    pub batch_size: usize,
    pub total_prompt_tokens: usize,
    pub total_generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub total_wall_ms: f64,
    pub aggregate_decode_tok_s: f64,
    pub aggregate_e2e_gen_tok_s: f64,
    pub aggregate_total_tok_s: f64,
    pub per_stream_decode_tok_s: f64,
    pub mean_ttft_ms: f64,
    pub eff_gb_s: f64,
    pub peak_rss_bytes: u64,
    pub streams: Vec<BatchStreamResult>,
}

#[derive(Debug, Serialize)]
pub struct BatchStreamResult {
    pub slot: usize,
    pub prompt_id: String,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub ttft_ms: f64,
    pub decode_tok_s: f64,
    pub token_ids: Vec<u32>,
}

pub(crate) struct PreparedPrompt {
    pub(crate) entry: PromptEntry,
    pub(crate) tokens: Vec<u32>,
}

fn synthetic_tokens(n: usize, vocab_size: usize, bos: u32) -> Vec<u32> {
    let span = vocab_size.saturating_sub(16).max(1);
    (0..n)
        .map(|i| {
            if i == 0 {
                bos
            } else {
                ((i % span) + 10) as u32
            }
        })
        .collect()
}

/// Token ids of a synthetic prefill case. The default is BOS and then consecutive ids.
/// `LOOPY_BENCH_PP_TOKENS=random` (or `random:<seed>`) draws ids uniformly over the vocabulary
/// after BOS, which is what llama-bench feeds its pp cases. Dense models run both at the same
/// speed. A MoE model routes consecutive ids to fewer experts than random or natural text
/// (64 of 128 on Gemma 4 26B-A4B at 512 tokens against 87 and about 100), so use random ids to
/// compare its prefill with llama-bench.
fn pp_tokens(n: usize, vocab_size: usize, bos: u32) -> Vec<u32> {
    let mut tokens = synthetic_tokens(n, vocab_size, bos);
    let mode = std::env::var("LOOPY_BENCH_PP_TOKENS").unwrap_or_default();
    if let Some(rest) = mode.trim().strip_prefix("random") {
        let seed: u64 = rest.strip_prefix(':').and_then(|v| v.parse().ok()).unwrap_or(1);
        let mut st = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        for t in tokens.iter_mut().skip(1) {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            *t = (st % vocab_size.max(1) as u64) as u32;
        }
    }
    tokens
}

pub(crate) fn prepare_prompts(
    arch: ModelArch,
    tokenizer: &Tokenizer,
    entries: &[PromptEntry],
) -> anyhow::Result<Vec<PreparedPrompt>> {
    let mut out = Vec::with_capacity(entries.len());
    for entry in entries {
        let formatted = if entry.chat_template {
            format_chat_for_arch(
                arch,
                &[ChatMessage::user(&entry.prompt)],
                ChatFormatOptions {
                    add_generation_prompt: true,
                    enable_thinking: entry.enable_thinking.unwrap_or(false),
                    include_bos_token: false,
                },
            )
        } else {
            entry.prompt.clone()
        };
        if let Some(ref expected_fmt) = entry.formatted_prompt {
            if &formatted != expected_fmt {
                eprintln!(
                    "[warn] prompt '{}' formatted text differs from prompts.json formatted_prompt",
                    entry.id
                );
            }
        }
        let tokens = tokenizer.encode(&formatted, tokenizer.add_bos_token())?;
        if let Some(exp_len) = entry.expected_prompt_tokens {
            if tokens.len() != exp_len {
                eprintln!(
                    "[warn] prompt '{}' tokenized to {} tokens (expected {})",
                    entry.id,
                    tokens.len(),
                    exp_len
                );
            }
        }
        out.push(PreparedPrompt {
            entry: entry.clone(),
            tokens,
        });
    }
    Ok(out)
}

/// `LOOPY_PROFILE_RANGE=1` brackets timed synthetic cases with cudaProfilerStart/Stop.
fn profile_range_enabled() -> bool {
    std::env::var("LOOPY_PROFILE_RANGE").is_ok_and(|v| v.trim() == "1")
}

/// `LOOPY_BENCH_ONLY=pp512,tg128` restricts synthetic cases (handy under a profiler).
fn synthetic_case_enabled(name: &str) -> bool {
    match std::env::var("LOOPY_BENCH_ONLY") {
        Ok(v) if !v.trim().is_empty() => v.split(',').any(|c| c.trim() == name),
        _ => true,
    }
}

fn warmup_runtime(rt: &mut LoadedRuntime) -> anyhow::Result<()> {
    let bos = rt.tokenizer.bos_token_id();
    let vocab = rt.engine.model_config().vocab_size;
    let tok1 = (((bos as usize) + 1) % vocab.max(1)) as u32;
    let chunk_size = rt.engine.engine_config().default_chunk_size;
    rt.engine.reset();
    let out = rt
        .engine
        .prefill(&[bos, tok1], chunk_size, SamplingMode::Greedy)?;
    let _ = rt
        .engine
        .forward_window(&[out.next_token_id], 2, SamplingMode::Greedy)?;
    // A full prefill chunk, two short ones and a verify window compile the pipelines of the longer
    // token windows, so the first timed case does not pay for them. 56 tokens is a window between
    // the short-window kernels and the 128-token tiles of the quant GEMM, which has its own.
    let max_batch = rt.engine.engine_config().max_batch_tokens;
    for n in [chunk_size.min(max_batch), 56, 12] {
        if n < 3 {
            continue;
        }
        let toks = synthetic_tokens(n, vocab, bos);
        rt.engine.reset();
        let out = rt.engine.prefill(&toks, chunk_size, SamplingMode::Greedy)?;
        let _ = rt
            .engine
            .forward_window(&[out.next_token_id; 3], n, SamplingMode::Greedy)?;
        // Every verify window size has its own pipelines, the chained greedy decode has its own
        // attention kernels, and a long context picks other attention pipelines than a short one.
        // A speculative run uses windows of 2 to draft length + 1 tokens. Compile all of them
        // here, after a short and after a long prefill, and not inside the first timed prompt.
        if n != 56 {
            for w in (2..=8usize).filter(|&w| w != 3 && w <= max_batch) {
                let _ = rt.engine.forward_window(&vec![out.next_token_id; w], n, SamplingMode::Greedy)?;
            }
            if rt.engine.supports_indirect_decode() {
                rt.engine.truncate_to(n);
                let _ = rt.engine.forward_chain_greedy(out.next_token_id, n, 8)?;
            }
        }
    }
    rt.engine.reset();
    rt.engine.clear_profile();
    Ok(())
}

fn bench_pp(rt: &mut LoadedRuntime, n_prompt: usize) -> anyhow::Result<SyntheticBenchResult> {
    let vocab = rt.engine.model_config().vocab_size;
    let bos = rt.tokenizer.bos_token_id();
    let chunk_size = rt.engine.engine_config().default_chunk_size;
    let tokens = pp_tokens(n_prompt, vocab, bos);

    rt.engine.reset();
    let t0 = Instant::now();
    let out = rt.engine.prefill(&tokens, chunk_size, SamplingMode::Greedy)?;
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let tok_per_sec = if wall_ms > 0.0 {
        (n_prompt as f64) / (wall_ms * 1e-3)
    } else {
        0.0
    };

    Ok(SyntheticBenchResult {
        n_prompt,
        n_gen: 0,
        wall_ms,
        tok_per_sec,
        eff_gb_s: out.eff_gb_s,
        accept_rate: 0.0,
        drafted: 0,
        accepted: 0,
    })
}

fn bench_tg(
    rt: &mut LoadedRuntime,
    n_gen: usize,
    spec_mode: SpecMode,
    draft_len: usize,
) -> anyhow::Result<SyntheticBenchResult> {
    let bos = rt.tokenizer.bos_token_id();
    rt.engine.reset();

    if spec_mode == SpecMode::Off {
        let mut cur_tok = bos;
        let mut total_bytes = 0u64;
        let mut total_gpu_ms = 0.0f64;
        // Greedy generation decodes up to 8 tokens per command buffer where the model allows it
        // (see `next_step`), so the synthetic case times that path and not one wait per token.
        let chain = if rt.engine.supports_indirect_decode() { 8 } else { 1 };
        let t0 = Instant::now();
        let mut pos = 0usize;
        while pos < n_gen {
            let steps = chain.min(n_gen - pos);
            total_bytes = total_bytes.saturating_add(rt.engine.estimate_step_bytes(1, pos, true) * steps as u64);
            let out = if steps > 1 {
                rt.engine.forward_chain_greedy(cur_tok, pos, steps)?
            } else {
                rt.engine.forward_window(&[cur_tok], pos, SamplingMode::Greedy)?
            };
            total_gpu_ms += out.gpu_ms;
            cur_tok = *out.token_ids.last().expect("a decode step returns a token");
            pos += steps;
        }
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let tok_per_sec = if wall_ms > 0.0 {
            (n_gen as f64) / (wall_ms * 1e-3)
        } else {
            0.0
        };
        let eff_gb_s = if total_gpu_ms > 0.0 {
            (total_bytes as f64) / (total_gpu_ms * 1e-3) / 1e9
        } else {
            0.0
        };
        Ok(SyntheticBenchResult {
            n_prompt: 0,
            n_gen,
            wall_ms,
            tok_per_sec,
            eff_gb_s,
            accept_rate: 0.0,
            drafted: 0,
            accepted: 0,
        })
    } else {
        let chunk_size = rt.engine.engine_config().default_chunk_size;
        let cfg = GenerateConfig {
            max_tokens: n_gen,
            sampling: SamplingParams::greedy(),
            spec_mode,
            auto_mtp_draft_len: draft_len,
            draft_conf: rt.runtime_opts.draft_conf,
            draft_shortlist: rt.runtime_opts.draft_shortlist_or(DEFAULT_SHORTLIST_SIZE),
            chunk_size,
            stop_token_ids: Vec::new(),
            eos_token_id: None,
            prefix_cache: false,
        };
        let t0 = Instant::now();
        let out = generate_with_callback(&mut rt.engine, rt.assistant.as_mut(), &[bos], cfg, |_| {})?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let tok_per_sec = if wall_ms > 0.0 {
            (out.token_ids.len() as f64) / (wall_ms * 1e-3)
        } else {
            0.0
        };
        Ok(SyntheticBenchResult {
            n_prompt: 0,
            n_gen: out.token_ids.len(),
            wall_ms,
            tok_per_sec,
            eff_gb_s: out.decode_eff_gb_s,
            accept_rate: out.spec_stats.accept_rate(),
            drafted: out.spec_stats.drafted,
            accepted: out.spec_stats.accepted,
        })
    }
}

pub(crate) fn load_prompts_file(path: &Path) -> anyhow::Result<Vec<PromptEntry>> {
    let raw = std::fs::read_to_string(path)?;
    let parsed: PromptSuiteFile = serde_json::from_str(&raw)?;
    Ok(parsed.into_prompts())
}

fn inkling2_has_chat_template(model_path: &Path) -> bool {
    loopy_gguf::GgufFile::open(model_path)
        .ok()
        .is_some_and(|gguf| {
            gguf.get_str("tokenizer.chat_template")
                .is_some_and(|s| !s.trim().is_empty())
        })
}

fn resolve_prompts_path(
    explicit: Option<PathBuf>,
    arch: ModelArch,
    model_path: &Path,
) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p);
    }
    if arch == ModelArch::Qwen4 {
        let qwen4_path = PathBuf::from("bench/prompts_qwen4.json");
        if qwen4_path.exists() {
            return Some(qwen4_path);
        }
    } else if arch == ModelArch::Inkling2 {
        if !inkling2_has_chat_template(model_path) {
            let base_path = PathBuf::from("bench/prompts_inkling2_base.json");
            if base_path.exists() {
                return Some(base_path);
            }
        }
        let inkling2_path = PathBuf::from("bench/prompts_inkling2.json");
        if inkling2_path.exists() {
            return Some(inkling2_path);
        }
    }
    if arch == ModelArch::Glimmer {
        let glimmer_path = PathBuf::from("bench/prompts_glimmer.json");
        if glimmer_path.exists() {
            return Some(glimmer_path);
        }
    }
    let default_path = PathBuf::from("bench/prompts.json");
    if default_path.exists() {
        Some(default_path)
    } else {
        None
    }
}

fn run_batch_suite(
    args: &BenchArgs,
    prompts_entries: Option<&[PromptEntry]>,
    batches_out: &mut BTreeMap<String, BatchBenchResult>,
) -> anyhow::Result<(bool, f64, Option<serde_json::Value>)> {
    let lw = open_weights(&args.model, args.runtime_opts.no_pack)?;
    let is_packed = lw.weights.is_packed();
    let load_ms = lw.load_ms;
    let tokenizer = lw.tokenizer;

    let max_batch_req = args.batch.iter().copied().max().unwrap_or(1).clamp(1, MAX_BATCH_SEQS);
    let max_ctx_needed = if let Some(entries) = prompts_entries {
        let max_p = entries
            .iter()
            .filter_map(|e| e.expected_prompt_tokens)
            .max()
            .unwrap_or(2048);
        (max_p + args.max_tokens.unwrap_or(128) + 64).max(2048)
    } else {
        2048
    };

    let mut batch_engine = BatchGemma4Engine::from_weights(
        lw.weights,
        BatchEngineConfig {
            max_batch: max_batch_req,
            fp16_acc: args.fp16_acc,
            initial_full_kv_capacity: max_ctx_needed,
            profile: args.profile,
            ..BatchEngineConfig::default()
        },
    )?;

    // Warmup batch slot 0 before timed batch runs.
    let bos = tokenizer.bos_token_id();
    let vocab = batch_engine.weights().config().vocab_size.max(1);
    let tok1 = (((bos as usize) + 1) % vocab) as u32;
    let prefill_chunk = EngineConfig::default().default_chunk_size;
    let pre = batch_engine.prefill_slot(0, &[bos, tok1], prefill_chunk, SamplingMode::Greedy)?;
    let _ = batch_engine.step_batch(&[(0, pre.next_token_id)])?;
    batch_engine.clear();
    batch_engine.clear_profile();

    let prepared = match prompts_entries {
        Some(entries) if !entries.is_empty() => {
            prepare_prompts(ModelArch::Gemma4, &tokenizer, entries)?
        }
        _ => vec![PreparedPrompt {
            entry: PromptEntry {
                id: "synthetic64".to_string(),
                prompt: String::new(),
                chat_template: false,
                enable_thinking: None,
                formatted_prompt: None,
                max_tokens: args.max_tokens,
                temp: Some(0.0),
                expected_prompt_tokens: None,
            },
            tokens: synthetic_tokens(64, vocab, bos),
        }],
    };

    let eos_id = Some(tokenizer.eos_token_id());
    let eog_ids = tokenizer.eog_token_ids().to_vec();
    let max_tokens = args.max_tokens.unwrap_or(128);

    for &req_b in &args.batch {
        let b = req_b.clamp(1, MAX_BATCH_SEQS);
        let mut slot_prompts: Vec<&[u32]> = Vec::with_capacity(b);
        let mut slot_ids: Vec<String> = Vec::with_capacity(b);
        for slot in 0..b {
            let p = &prepared[slot % prepared.len()];
            slot_prompts.push(&p.tokens);
            slot_ids.push(p.entry.id.clone());
        }

        batch_engine.clear();
        batch_engine.clear_profile();

        let t0 = Instant::now();
        let stats = batch_engine.generate_batch_greedy(
            &slot_prompts,
            max_tokens,
            eos_id,
            &eog_ids,
            prefill_chunk,
        )?;
        let total_wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let eff_gb_s = batch_engine.profile().effective_gb_s();
        let rss = peak_rss_bytes();

        let total_prompt_tokens: usize = stats.streams.iter().map(|s| s.prompt_tokens).sum();
        let aggregate_e2e_gen_tok_s = if total_wall_ms > 0.0 {
            (stats.total_generated as f64) / (total_wall_ms * 1e-3)
        } else {
            0.0
        };
        let aggregate_total_tok_s = if total_wall_ms > 0.0 {
            ((total_prompt_tokens + stats.total_generated) as f64) / (total_wall_ms * 1e-3)
        } else {
            0.0
        };
        let mean_ttft_ms = if !stats.streams.is_empty() {
            stats.streams.iter().map(|s| s.ttft_ms).sum::<f64>() / (stats.streams.len() as f64)
        } else {
            0.0
        };

        let mut streams_out = Vec::with_capacity(stats.streams.len());
        let mut sum_stream_decode = 0.0f64;
        for s in stats.streams {
            let dec_toks = s.generated.len().saturating_sub(1).max(1) as f64;
            let dec_tok_s = if stats.decode_wall_ms > 0.0 {
                dec_toks / (stats.decode_wall_ms * 1e-3)
            } else {
                0.0
            };
            sum_stream_decode += dec_tok_s;
            streams_out.push(BatchStreamResult {
                slot: s.slot,
                prompt_id: slot_ids[s.request_index].clone(),
                prompt_tokens: s.prompt_tokens,
                generated_tokens: s.generated.len(),
                ttft_ms: s.ttft_ms,
                decode_tok_s: dec_tok_s,
                token_ids: s.generated,
            });
        }
        let per_stream_decode_tok_s = if !streams_out.is_empty() {
            sum_stream_decode / (streams_out.len() as f64)
        } else {
            0.0
        };

        batches_out.insert(
            format!("batch{b}"),
            BatchBenchResult {
                batch_size: b,
                total_prompt_tokens,
                total_generated_tokens: stats.total_generated,
                prefill_ms: stats.prefill_wall_ms,
                decode_ms: stats.decode_wall_ms,
                total_wall_ms,
                aggregate_decode_tok_s: stats.agg_decode_tok_per_sec,
                aggregate_e2e_gen_tok_s,
                aggregate_total_tok_s,
                per_stream_decode_tok_s,
                mean_ttft_ms,
                eff_gb_s,
                peak_rss_bytes: rss,
                streams: streams_out,
            },
        );
    }

    let prof_val = if args.profile {
        Some(serde_json::to_value(batch_engine.profile())?)
    } else {
        None
    };

    Ok((is_packed, load_ms, prof_val))
}

fn print_human_summary(out: &BenchOutput, profile_text: Option<&str>) {
    println!(
        "loopy bench | model={} | spec={} | packed={} | load={:.1} ms | peak_rss={}",
        out.model,
        out.spec_mode,
        out.packed,
        out.model_load_ms,
        format_bytes(out.peak_rss_bytes),
    );
    if !out.synthetic.is_empty() {
        println!("\nSynthetic microbenchmarks:");
        println!(
            "  {:<8} {:>8} {:>8} {:>10} {:>11} {:>10}",
            "Case", "Prompt", "Gen", "Wall (ms)", "Tok/s", "Eff GB/s"
        );
        let fixed = ["pp128", "pp512", "pp2048", "tg128", "tg256"];
        let extra = out.synthetic.keys().map(String::as_str).filter(|k| !fixed.contains(k));
        for name in extra.chain(fixed) {
            if let Some(r) = out.synthetic.get(name) {
                println!(
                    "  {:<8} {:>8} {:>8} {:>10.2} {:>11.2} {:>10.1}",
                    name, r.n_prompt, r.n_gen, r.wall_ms, r.tok_per_sec, r.eff_gb_s
                );
            }
        }
    }
    if !out.prompts.is_empty() {
        println!("\nPrompt suite:");
        println!(
            "  {:<15} {:>6} {:>6} {:>9} {:>9} {:>9} {:>9} {:>8} {:>8}",
            "Prompt", "P-Tok", "G-Tok", "TTFT ms", "PP tok/s", "TG tok/s", "GB/s", "MeanAcc", "Acc%"
        );
        for p in &out.prompts {
            println!(
                "  {:<15} {:>6} {:>6} {:>9.1} {:>9.1} {:>9.2} {:>9.1} {:>8.2} {:>7.1}%",
                p.id,
                p.prompt_tokens,
                p.generated_tokens,
                p.ttft_ms,
                p.prefill_tok_s,
                p.decode_tok_s,
                p.eff_gb_s,
                p.mean_accept_len,
                p.spec_accept_rate * 100.0
            );
        }
    }
    if !out.batches.is_empty() {
        println!("\nBatched throughput:");
        println!(
            "  {:<8} {:>7} {:>7} {:>10} {:>11} {:>11} {:>11} {:>9}",
            "Batch", "P-Tok", "G-Tok", "Wall (ms)", "AggDec/s", "AggE2E/s", "Stream/s", "Eff GB/s"
        );
        for (name, b) in &out.batches {
            println!(
                "  {:<8} {:>7} {:>7} {:>10.1} {:>11.2} {:>11.2} {:>11.2} {:>9.1}",
                name,
                b.total_prompt_tokens,
                b.total_generated_tokens,
                b.total_wall_ms,
                b.aggregate_decode_tok_s,
                b.aggregate_e2e_gen_tok_s,
                b.per_stream_decode_tok_s,
                b.eff_gb_s
            );
        }
    }
    if let Some(v) = &out.reference_parity {
        crate::reference::print_reference_parity(v);
    }
    if let Some(txt) = profile_text {
        println!("\n{txt}");
    }
}

/// `cudaProfilerStart` / `Stop` around a timed range (CUDA only; no-op on Metal).
fn qwen4_profiler_range(start: bool) {
    #[cfg(not(target_os = "macos"))]
    {
        if start {
            loopy_cuda::profiler_start();
        } else {
            loopy_cuda::profiler_stop();
        }
    }
    #[cfg(target_os = "macos")]
    let _ = start;
}

fn execute_qwen4_bench(
    args: BenchArgs,
    prompt_entries: Option<&[PromptEntry]>,
) -> anyhow::Result<()> {
    let run_single = !args.skip_synthetic || !args.skip_prompts;
    let run_batches = !args.batch.is_empty();
    let mut synthetic = BTreeMap::new();
    let mut prompt_results = Vec::new();
    let mut batches = BTreeMap::new();
    let mut model_load_ms = 0.0f64;
    let mut resolved_spec_mode = SpecMode::Off;
    let mut resolved_draft_len = 0usize;

    if run_single {
        let assistant_for_load = if args.spec == SpecArg::Off {
            None
        } else {
            args.assistant.as_deref()
        };
        let mut rt = LoadedQwen4Runtime::load(
            &args.model,
            assistant_for_load,
            args.fp16_acc,
            args.profile,
            args.ctx_size,
            &args.runtime_opts,
        )?;
        model_load_ms = rt.model_load_ms;
        let (spec_mode, draft_len) =
            resolve_spec_mode_for_arch(ModelArch::Qwen4, args.spec, args.draft_len, rt.has_spec_head())?;
        resolved_spec_mode = spec_mode;
        resolved_draft_len = draft_len;

        // Warmup cuBLAS prefill (n_tok > 16), single-token decode graph, and MTP draft graph
        // before timed runs so `pp128` / `tg128` / `short_qa` never pay cold first-launch cost.
        rt.engine.warmup()?;
        let vocab = rt.engine.weights().config().vocab_size.max(1);
        let seed_tok = 10u32.min((vocab - 1) as u32);
        let warm_toks = synthetic_tokens(32, vocab, seed_tok);
        let prepared_prompts = if !args.skip_prompts {
            prompt_entries
                .map(|entries| prepare_prompts(ModelArch::Qwen4, &rt.tokenizer, entries))
                .transpose()?
        } else {
            None
        };
        let warm_mtp = !rt.has_dflash()
            && rt.engine.has_mtp()
            && matches!(spec_mode, SpecMode::Mtp { .. } | SpecMode::Auto);
        // CUDA graphs for the MTP verify windows; Metal has no graph cache to warm.
        #[cfg(not(target_os = "macos"))]
        if warm_mtp {
            let max_prompt_plus_gen = prepared_prompts
                .as_ref()
                .map(|ps| {
                    ps.iter()
                        .map(|p| {
                            p.tokens.len() + args.max_tokens.or(p.entry.max_tokens).unwrap_or(128) + 64
                        })
                        .max()
                        .unwrap_or(4096)
                })
                .unwrap_or(4096)
                .max(if !args.skip_synthetic { 2048 + 256 + 64 } else { 0 });
            rt.engine.warmup_mtp_spec_graphs(max_prompt_plus_gen)?;
        }
        let pf = rt
            .engine
            .prefill_with_mtp(&warm_toks, SamplingMode::Greedy, warm_mtp)?;
        if warm_mtp {
            let k_warm = draft_len.clamp(1, 3);
            let draft = rt.engine.draft_mtp_greedy(pf.next_token_id, k_warm)?;
            let mut verify_win = Vec::with_capacity(1 + draft.len());
            verify_win.push(pf.next_token_id);
            verify_win.extend_from_slice(&draft);
            let v_start = rt.engine.seq_len();
            let _ = rt
                .engine
                .forward_verify_with_replay(&verify_win, SamplingMode::Greedy)?;
            rt.engine
                .commit_verify_replay(v_start, verify_win.len(), 1, &[], true)?;
        }
        let _ = rt
            .engine
            .forward_window(&[pf.next_token_id], SamplingMode::Greedy)?;
        // Short prompts can take the exact 16-token-window prefill (LOOPY_QWEN4_EXACT_PREFILL),
        // so also warm the batched prefill GEMMs with a prompt longer than that limit.
        rt.engine.reset()?;
        let _ = rt
            .engine
            .prefill(&synthetic_tokens(96, vocab, seed_tok), SamplingMode::Greedy)?;
        rt.engine.reset()?;

        if !args.skip_synthetic {
            let ctx_len = rt.engine.weights().config().context_length;
            // `LOOPY_BENCH_PP_EXTRA=40,...` adds more prefill lengths (short-prompt TTFT).
            let mut pp_lens: Vec<usize> = std::env::var("LOOPY_BENCH_PP_EXTRA")
                .unwrap_or_default()
                .split(',')
                .filter_map(|v| v.trim().parse().ok())
                .collect();
            pp_lens.extend([128usize, 512, 2048]);
            for n in pp_lens {
                if n <= ctx_len && synthetic_case_enabled(&format!("pp{n}")) {
                    let tokens = pp_tokens(n, vocab, seed_tok);
                    if bench_warm_pass() {
                        rt.engine.reset()?;
                        rt.engine.prefill(&tokens, SamplingMode::Greedy)?;
                    }
                    rt.engine.reset()?;
                    let prof = profile_range_enabled();
                    if prof {
                        qwen4_profiler_range(true);
                    }
                    let t0 = Instant::now();
                    let out = rt.engine.prefill(&tokens, SamplingMode::Greedy)?;
                    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    if prof {
                        qwen4_profiler_range(false);
                    }
                    let tok_per_sec = if wall_ms > 0.0 {
                        (n as f64) / (wall_ms * 1e-3)
                    } else {
                        0.0
                    };
                    synthetic.insert(
                        format!("pp{n}"),
                        SyntheticBenchResult {
                            n_prompt: n,
                            n_gen: 0,
                            wall_ms,
                            tok_per_sec,
                            eff_gb_s: out.eff_gb_s,
                            accept_rate: 0.0,
                            drafted: 0,
                            accepted: 0,
                        },
                    );
                }
            }

            let active_bytes = rt.engine.weights().active_bytes_per_token() as f64;
            for n_gen in [128usize, 256] {
                if !synthetic_case_enabled(&format!("tg{n_gen}")) {
                    continue;
                }
                rt.engine.reset()?;
                if bench_warm_pass() {
                    // Decode the same greedy tokens once untimed, so their PLE rows are resident
                    // like those of the warmed prefill and prompt cases.
                    let mut cfg = rt.generate_config(
                        n_gen,
                        SamplingParams::greedy(),
                        spec_mode,
                        draft_len,
                        false,
                    );
                    cfg.stop_token_ids.clear();
                    cfg.eos_token_id = None;
                    let _ = rt
                        .engine
                        .generate_with_callback(&[seed_tok], &cfg, |_| true)?;
                    rt.engine.reset()?;
                }
                if spec_mode == SpecMode::Off {
                    let mut cur_tok = seed_tok;
                    let mut total_gpu_ms = 0.0f64;
                    let prof = profile_range_enabled();
                    if prof {
                        qwen4_profiler_range(true);
                    }
                    let t0 = Instant::now();
                    if std::env::var_os("LOOPY_BENCH_TG_STEPWISE").is_some() {
                        // Old method: one synchronous forward_window per token.
                        for _ in 0..n_gen {
                            let out = rt
                                .engine
                                .forward_window(&[cur_tok], SamplingMode::Greedy)?;
                            total_gpu_ms += out.gpu_ms;
                            cur_tok = out.token_ids[0];
                        }
                    } else {
                        // Same path users hit: 1-token prefill of the seed, then n_gen - 1
                        // decode steps through generate (pipelined when available).
                        let cfg = GenerateConfig {
                            max_tokens: n_gen,
                            sampling: SamplingParams::greedy(),
                            spec_mode: SpecMode::Off,
                            auto_mtp_draft_len: draft_len,
                            draft_conf: rt.runtime_opts.draft_conf,
                            draft_shortlist: rt.runtime_opts.draft_shortlist_or(DEFAULT_SHORTLIST_SIZE),
                            chunk_size: rt.engine.config().default_chunk_size,
                            stop_token_ids: Vec::new(),
                            eos_token_id: None,
                            prefix_cache: false,
                        };
                        let out = rt.engine.generate_with_callback(&[cur_tok], &cfg, |_| true)?;
                        total_gpu_ms = out.decode_ms + out.prefill_ms;
                    }
                    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    if prof {
                        qwen4_profiler_range(false);
                    }
                    let tok_per_sec = if wall_ms > 0.0 {
                        (n_gen as f64) / (wall_ms * 1e-3)
                    } else {
                        0.0
                    };
                    let eff_gb_s = if total_gpu_ms > 0.0 {
                        ((n_gen as f64) * active_bytes) / (total_gpu_ms * 1e6)
                    } else {
                        0.0
                    };
                    synthetic.insert(
                        format!("tg{n_gen}"),
                        SyntheticBenchResult {
                            n_prompt: 0,
                            n_gen,
                            wall_ms,
                            tok_per_sec,
                            eff_gb_s,
                            accept_rate: 0.0,
                            drafted: 0,
                            accepted: 0,
                        },
                    );
                } else {
                    let cfg = GenerateConfig {
                        max_tokens: n_gen,
                        sampling: SamplingParams::greedy(),
                        spec_mode,
                        auto_mtp_draft_len: draft_len,
                        draft_conf: rt.runtime_opts.draft_conf,
                        draft_shortlist: rt.runtime_opts.draft_shortlist_or(DEFAULT_SHORTLIST_SIZE),
                        chunk_size: rt.engine.config().default_chunk_size,
                        stop_token_ids: Vec::new(),
                        eos_token_id: None,
                        prefix_cache: false,
                    };
                    let prof = profile_range_enabled();
                    if prof {
                        qwen4_profiler_range(true);
                    }
                    let t0 = Instant::now();
                    let out = rt
                        .engine
                        .generate_with_callback(&[seed_tok], &cfg, |_| true)?;
                    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    if prof {
                        qwen4_profiler_range(false);
                    }
                    let tok_per_sec = if wall_ms > 0.0 {
                        (out.token_ids.len() as f64) / (wall_ms * 1e-3)
                    } else {
                        0.0
                    };
                    synthetic.insert(
                        format!("tg{n_gen}"),
                        SyntheticBenchResult {
                            n_prompt: 0,
                            n_gen: out.token_ids.len(),
                            wall_ms,
                            tok_per_sec,
                            eff_gb_s: out.decode_eff_gb_s,
                            accept_rate: out.spec_stats.accept_rate(),
                            drafted: out.spec_stats.drafted,
                            accepted: out.spec_stats.accepted,
                        },
                    );
                }
            }
        }

        if !args.skip_prompts {
            if let Some(prepared) = prepared_prompts {
                let prof_prompts = args.skip_synthetic && profile_range_enabled();
                if prof_prompts {
                    qwen4_profiler_range(true);
                }
                for p in prepared {
                    let max_tokens = args.max_tokens.or(p.entry.max_tokens).unwrap_or(128);
                    let temp = p.entry.temp.unwrap_or(0.0);
                    let sampling = SamplingParams {
                        temperature: temp,
                        top_k: if temp <= 0.0 { 1 } else { 20 },
                        top_p: 0.95,
                        min_p: 0.0,
                        seed: 0x5EED_1009,
                        ..SamplingParams::default()
                    };
                    let cfg = rt.generate_config(max_tokens, sampling, spec_mode, draft_len, false);
                    // `LOOPY_BENCH_REPS=N` runs each prompt N times and keeps the median-decode run.
                    let reps = std::env::var("LOOPY_BENCH_REPS")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(1)
                        .max(1);
                    // `LOOPY_BENCH_WARM=1` runs each prompt once untimed first, so the PLE rows of
                    // its tokens and the expert pages it routes to are in the page cache.
                    if bench_warm_pass() {
                        rt.generate(&p.tokens, &cfg, |_| true)?;
                    }
                    let mut runs = Vec::with_capacity(reps);
                    for _ in 0..reps {
                        runs.push(rt.generate(&p.tokens, &cfg, |_| true)?);
                    }
                    if reps > 1 {
                        let all: Vec<String> = runs.iter().map(|o| format!("{:.1}", o.decode_tok_s)).collect();
                        eprintln!("[bench-reps] {} decode tok/s: {}", p.entry.id, all.join(" "));
                        // Repeat runs in one process must give the same tokens and acceptance.
                        let same = runs.iter().all(|o| o.token_ids == runs[0].token_ids);
                        let acc: Vec<String> =
                            runs.iter().map(|o| format!("{:.4}", o.spec_stats.mean_accept_len())).collect();
                        eprintln!(
                            "[bench-reps] {} tokens {} across {} reps, mean accept len: {}",
                            p.entry.id,
                            if same { "IDENTICAL" } else { "DIFFER" },
                            reps,
                            acc.join(" ")
                        );
                    }
                    runs.sort_by(|a, b| a.decode_tok_s.total_cmp(&b.decode_tok_s));
                    let out = runs.swap_remove(reps / 2);
                    let text = rt.tokenizer.decode(&out.token_ids, true)?;
                    let total_ms = out.prefill_ms + out.decode_ms;
                    let rss = peak_rss_bytes();
                    prompt_results.push(PromptBenchResult {
                        id: p.entry.id,
                        prompt_tokens: out.prompt_tokens,
                        prompt_token_ids: p.tokens,
                        generated_tokens: out.token_ids.len(),
                        ttft_ms: out.ttft_ms,
                        prefill_ms: out.prefill_ms,
                        prefill_tok_s: out.prefill_tok_s,
                        decode_ms: out.decode_ms,
                        decode_tok_s: out.decode_tok_s,
                        total_ms,
                        eff_gb_s: out.decode_eff_gb_s,
                        verify_steps: out.spec_stats.verify_steps,
                        spec_accept_rate: out.spec_stats.accept_rate(),
                        spec_drafted: out.spec_stats.drafted,
                        spec_accepted: out.spec_stats.accepted,
                        mean_accept_len: out.spec_stats.mean_accept_len(),
                        stop_reason: out.stop_reason.as_str().to_string(),
                        token_ids: out.token_ids,
                        text,
                        peak_rss_bytes: rss,
                    });
                }
                if prof_prompts {
                    qwen4_profiler_range(false);
                }
            }
        }
    }

    if run_batches {
        // The single-stream runtime above must be gone before the batch engine maps the weights
        // again (16 GB of RAM holds one copy).
        let t_load = Instant::now();
        let device = Device::system_default()?;
        let weights = Arc::new(Qwen4Weights::load_from_gguf(device, &args.model)?);
        let tokenizer = Tokenizer::from_gguf(weights.gguf())?;
        let batch_load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        if !run_single {
            model_load_ms = batch_load_ms;
            let (sm, dl) = resolve_spec_mode_for_arch(
                ModelArch::Qwen4,
                args.spec,
                args.draft_len,
                weights.has_mtp(),
            )?;
            resolved_spec_mode = sm;
            resolved_draft_len = dl;
        }

        let max_batch_req = args.batch.iter().copied().max().unwrap_or(1).clamp(1, MAX_BATCH_SEQS);
        let max_ctx_needed = if let Some(entries) = prompt_entries {
            let max_p = entries
                .iter()
                .filter_map(|e| e.expected_prompt_tokens)
                .max()
                .unwrap_or(3200);
            (max_p + args.max_tokens.unwrap_or(128) + 64).max(2048)
        } else {
            2048
        };

        let active_bytes = weights.active_bytes_per_token() as f64;
        let vocab = weights.config().vocab_size.max(1);
        let seed_tok = 10u32.min((vocab - 1) as u32);

        let mut batch_engine = BatchQwen4Engine::from_weights(
            weights,
            BatchEngineConfig {
                max_batch: max_batch_req,
                fp16_acc: args.fp16_acc,
                initial_full_kv_capacity: max_ctx_needed,
                profile: args.profile,
                ..BatchEngineConfig::default()
            },
        )?;
        let prefill_chunk = EngineConfig::default().default_chunk_size;
        batch_engine.warmup()?;
        let warm_toks = synthetic_tokens(32, vocab, seed_tok);
        let pre = batch_engine.prefill_slot(0, &warm_toks, prefill_chunk, SamplingMode::Greedy)?;
        let _ = batch_engine.step_batch(&[(0, pre.next_token_id)])?;
        batch_engine.reset_slot(0)?;

        let prepared = match prompt_entries {
            Some(entries) if !entries.is_empty() => {
                prepare_prompts(ModelArch::Qwen4, &tokenizer, entries)?
            }
            _ => vec![PreparedPrompt {
                entry: PromptEntry {
                    id: "synthetic64".to_string(),
                    prompt: String::new(),
                    chat_template: false,
                    enable_thinking: None,
                    formatted_prompt: None,
                    max_tokens: args.max_tokens,
                    temp: Some(0.0),
                    expected_prompt_tokens: None,
                },
                tokens: synthetic_tokens(64, vocab, seed_tok),
            }],
        };

        let eos_id = Some(tokenizer.eos_token_id());
        let eog_ids = tokenizer.eog_token_ids().to_vec();
        let max_tokens = args.max_tokens.unwrap_or(128);

        for &req_b in &args.batch {
            let b = req_b.clamp(1, MAX_BATCH_SEQS);
            let mut slot_prompts: Vec<&[u32]> = Vec::with_capacity(b);
            let mut slot_ids: Vec<String> = Vec::with_capacity(b);
            for slot in 0..b {
                let p = &prepared[slot % prepared.len()];
                slot_prompts.push(&p.tokens);
                slot_ids.push(p.entry.id.clone());
            }

            let prof = profile_range_enabled();
            if prof {
                qwen4_profiler_range(true);
            }
            let t0 = Instant::now();
            let stats = batch_engine.generate_batch_greedy(
                &slot_prompts,
                max_tokens,
                eos_id,
                &eog_ids,
                prefill_chunk,
            )?;
            let total_wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if prof {
                qwen4_profiler_range(false);
            }
            #[cfg(target_os = "macos")]
            if batch_engine.shared_prefills > 0 {
                eprintln!("[loopy] batch {b}: {} of {} slots copied an identical prompt's prefill", batch_engine.shared_prefills, b);
            }
            let eff_gb_s = if stats.decode_gpu_ms > 0.0 {
                let steps = (stats.decode_tokens as f64) / (b as f64);
                (steps * active_bytes) / (stats.decode_gpu_ms * 1e6)
            } else {
                0.0
            };
            let rss = peak_rss_bytes();
            let total_prompt_tokens: usize = stats.streams.iter().map(|s| s.prompt_tokens).sum();
            let aggregate_e2e_gen_tok_s = if total_wall_ms > 0.0 {
                (stats.total_generated as f64) / (total_wall_ms * 1e-3)
            } else {
                0.0
            };
            let aggregate_total_tok_s = if total_wall_ms > 0.0 {
                ((total_prompt_tokens + stats.total_generated) as f64) / (total_wall_ms * 1e-3)
            } else {
                0.0
            };
            let mean_ttft_ms = if !stats.streams.is_empty() {
                stats.streams.iter().map(|s| s.ttft_ms).sum::<f64>() / (stats.streams.len() as f64)
            } else {
                0.0
            };

            let mut streams_out = Vec::with_capacity(stats.streams.len());
            let mut sum_stream_decode = 0.0f64;
            for s in stats.streams {
                let dec_toks = s.generated.len().saturating_sub(1).max(1) as f64;
                let dec_tok_s = if stats.decode_wall_ms > 0.0 {
                    dec_toks / (stats.decode_wall_ms * 1e-3)
                } else {
                    0.0
                };
                sum_stream_decode += dec_tok_s;
                streams_out.push(BatchStreamResult {
                    slot: s.slot,
                    prompt_id: slot_ids[s.request_index].clone(),
                    prompt_tokens: s.prompt_tokens,
                    generated_tokens: s.generated.len(),
                    ttft_ms: s.ttft_ms,
                    decode_tok_s: dec_tok_s,
                    token_ids: s.generated,
                });
            }
            let per_stream_decode_tok_s = if !streams_out.is_empty() {
                sum_stream_decode / (streams_out.len() as f64)
            } else {
                0.0
            };

            batches.insert(
                format!("batch{b}"),
                BatchBenchResult {
                    batch_size: b,
                    total_prompt_tokens,
                    total_generated_tokens: stats.total_generated,
                    prefill_ms: stats.prefill_wall_ms,
                    decode_ms: stats.decode_wall_ms,
                    total_wall_ms,
                    aggregate_decode_tok_s: stats.agg_decode_tok_per_sec,
                    aggregate_e2e_gen_tok_s,
                    aggregate_total_tok_s,
                    per_stream_decode_tok_s,
                    mean_ttft_ms,
                    eff_gb_s,
                    peak_rss_bytes: rss,
                    streams: streams_out,
                },
            );
        }
    }

    let mut bench_out = BenchOutput {
        engine: "loopy",
        model: args.model.display().to_string(),
        assistant_model: None,
        spec_mode: resolved_spec_mode.name().to_string(),
        draft_len: resolved_draft_len,
        fp16_acc: args.fp16_acc,
        packed: true,
        model_load_ms,
        peak_rss_bytes: peak_rss_bytes(),
        synthetic,
        prompts: prompt_results,
        batches,
        profile: None,
        reference_parity: None,
    };
    if let Some(path) = args.reference.as_deref() {
        bench_out.reference_parity = Some(crate::reference::bench_reference_parity(
            path,
            args.near_tie,
            &bench_out.prompts,
        )?);
    }

    if args.json {
        println!("{}", serde_json::to_string_pretty(&bench_out)?);
    } else {
        print_human_summary(&bench_out, None);
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn execute_inkling2_bench(
    args: BenchArgs,
    prompt_entries: Option<&[PromptEntry]>,
) -> anyhow::Result<()> {
    let run_single = !args.skip_synthetic || !args.skip_prompts;
    let run_batches = !args.batch.is_empty();
    let mut synthetic = BTreeMap::new();
    let mut prompt_results = Vec::new();
    let mut batches = BTreeMap::new();
    let mut model_load_ms = 0.0f64;
    let mut is_packed = false;
    let mut profile_text: Option<String> = None;
    let mut loaded_assistant: Option<String> = None;
    let mut resolved_spec_mode = SpecMode::Off;
    let mut resolved_draft_len = 0usize;

    if run_single {
        let (spec_mode, draft_len) = resolve_spec_mode_for_arch(
            ModelArch::Inkling2,
            args.spec,
            args.draft_len,
            args.assistant.is_some(),
        )?;
        let assistant_for_load = if spec_mode == SpecMode::Off {
            None
        } else {
            args.assistant.as_deref()
        };
        loaded_assistant = assistant_for_load.map(|p| p.display().to_string());
        resolved_spec_mode = spec_mode;
        resolved_draft_len = draft_len;
        let mut rt = LoadedInkling2Runtime::load(
            &args.model,
            assistant_for_load,
            args.fp16_acc,
            args.profile,
            &args.runtime_opts,
        )?;
        model_load_ms = rt.model_load_ms;
        is_packed = rt.engine.weights().is_packed();

        rt.engine.warmup()?;
        let vocab = rt.engine.weights().config().vocab_size_unpadded.max(1);
        let seed_tok = 10u32.min((vocab - 1) as u32);
        let warm_toks = synthetic_tokens(32, vocab, seed_tok);
        let pf = rt.engine.prefill(&warm_toks, SamplingMode::Greedy)?;
        let _ = rt.engine.forward_window(&[pf.next_token_id], SamplingMode::Greedy)?;
        if rt.engine.has_dspark() && matches!(spec_mode, SpecMode::Mtp { .. } | SpecMode::Auto) {
            let mut wcfg = rt.generate_config(
                4,
                SamplingParams::greedy(),
                spec_mode,
                draft_len,
                false,
            );
            wcfg.stop_token_ids.clear();
            wcfg.eos_token_id = None;
            let _ = rt.engine.generate_with_callback(&[seed_tok], &wcfg, |_| true)?;
        }
        rt.engine.reset()?;
        rt.engine.reset_profile();

        if !args.skip_synthetic {
            let ctx_len = rt.engine.weights().config().context_length;
            let mut pp_lens: Vec<usize> = std::env::var("LOOPY_BENCH_PP_EXTRA")
                .unwrap_or_default()
                .split(',')
                .filter_map(|v| v.trim().parse().ok())
                .collect();
            pp_lens.extend([128usize, 512, 2048]);
            for n in pp_lens {
                if n <= ctx_len && synthetic_case_enabled(&format!("pp{n}")) {
                    let tokens = pp_tokens(n, vocab, seed_tok);
                    if bench_warm_pass() {
                        rt.engine.reset()?;
                        rt.engine.prefill(&tokens, SamplingMode::Greedy)?;
                    }
                    rt.engine.reset()?;
                    let t0 = Instant::now();
                    let out = rt.engine.prefill(&tokens, SamplingMode::Greedy)?;
                    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let tok_per_sec = if wall_ms > 0.0 {
                        (n as f64) / (wall_ms * 1e-3)
                    } else {
                        0.0
                    };
                    synthetic.insert(
                        format!("pp{n}"),
                        SyntheticBenchResult {
                            n_prompt: n,
                            n_gen: 0,
                            wall_ms,
                            tok_per_sec,
                            eff_gb_s: out.eff_gb_s,
                            accept_rate: 0.0,
                            drafted: 0,
                            accepted: 0,
                        },
                    );
                }
            }

            let active_bytes = rt.engine.weights().active_bytes_per_token() as f64;
            for n_gen in [128usize, 256] {
                if !synthetic_case_enabled(&format!("tg{n_gen}")) {
                    continue;
                }
                rt.engine.reset()?;
                if bench_warm_pass() {
                    let mut cfg = rt.generate_config(
                        n_gen,
                        SamplingParams::greedy(),
                        spec_mode,
                        draft_len,
                        false,
                    );
                    cfg.stop_token_ids.clear();
                    cfg.eos_token_id = None;
                    let _ = rt
                        .engine
                        .generate_with_callback(&[seed_tok], &cfg, |_| true)?;
                    rt.engine.reset()?;
                }
                let t0 = Instant::now();
                let (wall_ms, total_gpu_ms, n_out, accept_rate, drafted, accepted, decode_eff_gb_s) =
                    if std::env::var_os("LOOPY_BENCH_TG_STEPWISE").is_some() {
                        let mut cur_tok = seed_tok;
                        let mut gpu = 0.0f64;
                        for _ in 0..n_gen {
                            let out = rt.engine.forward_window(&[cur_tok], SamplingMode::Greedy)?;
                            gpu += out.gpu_ms;
                            cur_tok = out.token_ids[0];
                        }
                        (t0.elapsed().as_secs_f64() * 1000.0, gpu, n_gen, 0.0, 0, 0, None)
                    } else {
                        let cfg = GenerateConfig {
                            max_tokens: n_gen,
                            sampling: SamplingParams::greedy(),
                            spec_mode,
                            auto_mtp_draft_len: draft_len,
                            draft_conf: rt.runtime_opts.draft_conf,
                            draft_shortlist: rt.runtime_opts.draft_shortlist_or(DEFAULT_SHORTLIST_SIZE),
                            chunk_size: rt.engine.config().default_chunk_size,
                            stop_token_ids: Vec::new(),
                            eos_token_id: None,
                            prefix_cache: false,
                        };
                        let out = rt.engine.generate_with_callback(&[seed_tok], &cfg, |_| true)?;
                        (
                            t0.elapsed().as_secs_f64() * 1000.0,
                            out.decode_ms + out.prefill_ms,
                            out.token_ids.len(),
                            out.spec_stats.accept_rate(),
                            out.spec_stats.drafted,
                            out.spec_stats.accepted,
                            Some(out.decode_eff_gb_s),
                        )
                    };
                let tok_per_sec = if wall_ms > 0.0 {
                    (n_out as f64) / (wall_ms * 1e-3)
                } else {
                    0.0
                };
                let eff_gb_s = if spec_mode != SpecMode::Off {
                    decode_eff_gb_s.unwrap_or(0.0)
                } else if total_gpu_ms > 0.0 {
                    ((n_out as f64) * active_bytes) / (total_gpu_ms * 1e6)
                } else {
                    0.0
                };
                synthetic.insert(
                    format!("tg{n_gen}"),
                    SyntheticBenchResult {
                        n_prompt: 0,
                        n_gen: n_out,
                        wall_ms,
                        tok_per_sec,
                        eff_gb_s,
                        accept_rate,
                        drafted,
                        accepted,
                    },
                );
            }
        }

        if !args.skip_prompts {
            if let Some(entries) = prompt_entries {
                let prepared = prepare_prompts(ModelArch::Inkling2, &rt.tokenizer, entries)?;
                for p in prepared {
                    let max_tokens = args.max_tokens.or(p.entry.max_tokens).unwrap_or(128);
                    let temp = p.entry.temp.unwrap_or(0.0);
                    let sampling = SamplingParams {
                        temperature: temp,
                        top_k: if temp <= 0.0 { 1 } else { 20 },
                        top_p: 0.95,
                        min_p: 0.0,
                        seed: 0x5EED_1009,
                        ..SamplingParams::default()
                    };
                    let cfg = rt.generate_config(max_tokens, sampling, spec_mode, draft_len, false);
                    let reps = std::env::var("LOOPY_BENCH_REPS")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(1)
                        .max(1);
                    if bench_warm_pass() {
                        rt.engine.generate_with_callback(&p.tokens, &cfg, |_| true)?;
                    }
                    let mut runs = Vec::with_capacity(reps);
                    for _ in 0..reps {
                        runs.push(rt.engine.generate_with_callback(&p.tokens, &cfg, |_| true)?);
                    }
                    runs.sort_by(|a, b| a.decode_tok_s.total_cmp(&b.decode_tok_s));
                    let out = runs.swap_remove(reps / 2);
                    let text = rt.tokenizer.decode(&out.token_ids, true)?;
                    let total_ms = out.prefill_ms + out.decode_ms;
                    let rss = peak_rss_bytes();
                    prompt_results.push(PromptBenchResult {
                        id: p.entry.id,
                        prompt_tokens: out.prompt_tokens,
                        prompt_token_ids: p.tokens,
                        generated_tokens: out.token_ids.len(),
                        ttft_ms: out.ttft_ms,
                        prefill_ms: out.prefill_ms,
                        prefill_tok_s: out.prefill_tok_s,
                        decode_ms: out.decode_ms,
                        decode_tok_s: out.decode_tok_s,
                        total_ms,
                        eff_gb_s: out.decode_eff_gb_s,
                        verify_steps: out.spec_stats.verify_steps,
                        spec_accept_rate: out.spec_stats.accept_rate(),
                        spec_drafted: out.spec_stats.drafted,
                        spec_accepted: out.spec_stats.accepted,
                        mean_accept_len: out.spec_stats.mean_accept_len(),
                        stop_reason: out.stop_reason.as_str().to_string(),
                        token_ids: out.token_ids,
                        text,
                        peak_rss_bytes: rss,
                    });
                }
            }
        }
        if args.profile {
            profile_text = Some(rt.engine.profile_table());
        }
    }

    if run_batches {
        // Release single-stream runtime before mapping weights for the batch engine (16 GB host).
        let t_load = Instant::now();
        let device = Device::system_default()?;
        let weights = if args.runtime_opts.no_pack {
            let gguf = Arc::new(GgufFile::open(&args.model)?);
            Arc::new(Inkling2Weights::load_from_gguf_with_pack(device, gguf, None)?)
        } else {
            Arc::new(Inkling2Weights::load_from_gguf(device, &args.model)?)
        };
        let tokenizer = Tokenizer::from_gguf(weights.gguf())?;
        let batch_load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        is_packed = weights.is_packed();
        if !run_single {
            model_load_ms = batch_load_ms;
            let (sm, dl) =
                resolve_spec_mode_for_arch(ModelArch::Inkling2, args.spec, args.draft_len, false)?;
            resolved_spec_mode = sm;
            resolved_draft_len = dl;
        }

        let max_batch_req = args.batch.iter().copied().max().unwrap_or(1).clamp(1, MAX_BATCH_SEQS);
        let max_ctx_needed = if let Some(entries) = prompt_entries {
            let max_p = entries
                .iter()
                .filter_map(|e| e.expected_prompt_tokens)
                .max()
                .unwrap_or(3200);
            (max_p + args.max_tokens.unwrap_or(128) + 64).max(2048)
        } else {
            2048
        };

        let active_bytes = weights.active_bytes_per_token() as f64;
        let vocab = weights.config().vocab_size_unpadded.max(1);
        let seed_tok = 10u32.min((vocab - 1) as u32);

        let mut batch_engine = BatchInkling2Engine::from_weights(
            weights,
            BatchEngineConfig {
                max_batch: max_batch_req,
                fp16_acc: args.fp16_acc,
                initial_full_kv_capacity: max_ctx_needed,
                profile: args.profile,
                ..BatchEngineConfig::default()
            },
        )?;
        let prefill_chunk = EngineConfig::default().default_chunk_size;
        batch_engine.warmup()?;
        let warm_toks = synthetic_tokens(32, vocab, seed_tok);
        let pre = batch_engine.prefill_slot(0, &warm_toks, prefill_chunk, SamplingMode::Greedy)?;
        let _ = batch_engine.step_batch(&[(0, pre.next_token_id)])?;
        batch_engine.reset_slot(0)?;
        batch_engine.reset_profile();

        let prepared = match prompt_entries {
            Some(entries) if !entries.is_empty() => {
                prepare_prompts(ModelArch::Inkling2, &tokenizer, entries)?
            }
            _ => vec![PreparedPrompt {
                entry: PromptEntry {
                    id: "synthetic64".to_string(),
                    prompt: String::new(),
                    chat_template: false,
                    enable_thinking: None,
                    formatted_prompt: None,
                    max_tokens: args.max_tokens,
                    temp: Some(0.0),
                    expected_prompt_tokens: None,
                },
                tokens: synthetic_tokens(64, vocab, seed_tok),
            }],
        };

        let eos_id = Some(tokenizer.eos_token_id());
        let eog_ids = tokenizer.eog_token_ids().to_vec();
        let max_tokens = args.max_tokens.unwrap_or(128);

        for &req_b in &args.batch {
            let b = req_b.clamp(1, MAX_BATCH_SEQS);
            let mut slot_prompts: Vec<&[u32]> = Vec::with_capacity(b);
            let mut slot_ids: Vec<String> = Vec::with_capacity(b);
            for slot in 0..b {
                let p = &prepared[slot % prepared.len()];
                slot_prompts.push(&p.tokens);
                slot_ids.push(p.entry.id.clone());
            }

            let t0 = Instant::now();
            let stats = batch_engine.generate_batch_greedy(
                &slot_prompts,
                max_tokens,
                eos_id,
                &eog_ids,
                prefill_chunk,
            )?;
            let total_wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if batch_engine.shared_prefills > 0 {
                eprintln!(
                    "[loopy] batch {b}: {} of {} slots copied an identical prompt's prefill",
                    batch_engine.shared_prefills, b
                );
            }
            let eff_gb_s = if stats.decode_gpu_ms > 0.0 {
                let steps = (stats.decode_tokens as f64) / (b as f64);
                (steps * active_bytes) / (stats.decode_gpu_ms * 1e6)
            } else {
                0.0
            };
            let rss = peak_rss_bytes();
            let total_prompt_tokens: usize = stats.streams.iter().map(|s| s.prompt_tokens).sum();
            let aggregate_e2e_gen_tok_s = if total_wall_ms > 0.0 {
                (stats.total_generated as f64) / (total_wall_ms * 1e-3)
            } else {
                0.0
            };
            let aggregate_total_tok_s = if total_wall_ms > 0.0 {
                ((total_prompt_tokens + stats.total_generated) as f64) / (total_wall_ms * 1e-3)
            } else {
                0.0
            };
            let mean_ttft_ms = if !stats.streams.is_empty() {
                stats.streams.iter().map(|s| s.ttft_ms).sum::<f64>() / (stats.streams.len() as f64)
            } else {
                0.0
            };

            let mut streams_out = Vec::with_capacity(stats.streams.len());
            let mut sum_stream_decode = 0.0f64;
            for s in stats.streams {
                let dec_toks = s.generated.len().saturating_sub(1).max(1) as f64;
                let dec_tok_s = if stats.decode_wall_ms > 0.0 {
                    dec_toks / (stats.decode_wall_ms * 1e-3)
                } else {
                    0.0
                };
                sum_stream_decode += dec_tok_s;
                streams_out.push(BatchStreamResult {
                    slot: s.slot,
                    prompt_id: slot_ids[s.request_index].clone(),
                    prompt_tokens: s.prompt_tokens,
                    generated_tokens: s.generated.len(),
                    ttft_ms: s.ttft_ms,
                    decode_tok_s: dec_tok_s,
                    token_ids: s.generated,
                });
            }
            let per_stream_decode_tok_s = if !streams_out.is_empty() {
                sum_stream_decode / (streams_out.len() as f64)
            } else {
                0.0
            };

            batches.insert(
                format!("batch{b}"),
                BatchBenchResult {
                    batch_size: b,
                    total_prompt_tokens,
                    total_generated_tokens: stats.total_generated,
                    prefill_ms: stats.prefill_wall_ms,
                    decode_ms: stats.decode_wall_ms,
                    total_wall_ms,
                    aggregate_decode_tok_s: stats.agg_decode_tok_per_sec,
                    aggregate_e2e_gen_tok_s,
                    aggregate_total_tok_s,
                    per_stream_decode_tok_s,
                    mean_ttft_ms,
                    eff_gb_s,
                    peak_rss_bytes: rss,
                    streams: streams_out,
                },
            );
        }
        if args.profile && profile_text.is_none() {
            profile_text = Some(batch_engine.profile_table());
        }
    }

    let profile_json = profile_text
        .as_ref()
        .map(|txt| serde_json::json!({ "table": txt }));
    let mut bench_out = BenchOutput {
        engine: "loopy",
        model: args.model.display().to_string(),
        assistant_model: loaded_assistant,
        spec_mode: resolved_spec_mode.name().to_string(),
        draft_len: resolved_draft_len,
        fp16_acc: args.fp16_acc,
        packed: is_packed,
        model_load_ms,
        peak_rss_bytes: peak_rss_bytes(),
        synthetic,
        prompts: prompt_results,
        batches,
        profile: profile_json,
        reference_parity: None,
    };
    if let Some(path) = args.reference.as_deref() {
        bench_out.reference_parity = Some(crate::reference::bench_reference_parity(
            path,
            args.near_tie,
            &bench_out.prompts,
        )?);
    }

    if args.json {
        println!("{}", serde_json::to_string_pretty(&bench_out)?);
    } else {
        print_human_summary(&bench_out, profile_text.as_deref());
    }
    Ok(())
}

/// Inkling 2 bench on the CUDA engine: pp128/512/2048, tg128/256, prompt suite, and `--batch`.
#[cfg(not(target_os = "macos"))]
fn execute_inkling2_bench(
    args: BenchArgs,
    prompt_entries: Option<&[PromptEntry]>,
) -> anyhow::Result<()> {
    let (spec_mode, draft_len) =
        resolve_spec_mode_for_arch(ModelArch::Inkling2, args.spec, args.draft_len, args.assistant.is_some())?;
    let run_single = !args.skip_synthetic || !args.skip_prompts;
    let run_batches = !args.batch.is_empty();

    let mut synthetic = BTreeMap::new();
    let mut prompt_results = Vec::new();
    let mut batches = BTreeMap::new();

    let (mut model_load_ms, profile_json, profile_text) = if run_single {
        let mut rt = LoadedInkling2Runtime::load(
            &args.model,
            args.assistant.as_deref(),
            args.fp16_acc,
            args.profile,
            &args.runtime_opts,
        )?;
        let load_ms = rt.model_load_ms;
        let max_context = rt.engine.max_context();
        let vocab = rt.engine.weights().config().vocab_size_unpadded.max(1);
        let seed_tok = 10u32.min((vocab - 1) as u32);
        let active_bytes = rt.engine.weights().active_bytes_per_token() as f64;
        let bench_cfg = |rt: &LoadedInkling2Runtime, max_tokens: usize, spec_mode: SpecMode| GenerateConfig {
            max_tokens,
            sampling: SamplingParams::greedy(),
            spec_mode,
            auto_mtp_draft_len: draft_len,
            draft_conf: rt.runtime_opts.draft_conf,
            draft_shortlist: rt
                .runtime_opts
                .draft_shortlist_or(crate::common::DEFAULT_INKLING2_DSPARK_SHORTLIST),
            chunk_size: rt.engine.config().default_chunk_size,
            stop_token_ids: Vec::new(),
            eos_token_id: None,
            prefix_cache: false,
        };

        // Warm every graph the timed cases use: the full 16-token prefill chunks (with and without
        // the LM head), the single-token decode graph, and a verify window for suffix drafts.
        rt.engine.warmup()?;
        let pf = rt
            .engine
            .prefill(&synthetic_tokens(32, vocab, seed_tok), SamplingMode::Greedy)?;
        let _ = rt
            .engine
            .generate_with_callback(&[pf.next_token_id], &bench_cfg(&rt, 8, SpecMode::Off), |_| true)?;
        if spec_mode == SpecMode::Suffix {
            rt.engine.reset()?;
            let warm = synthetic_tokens(8, vocab, seed_tok);
            let start = rt.engine.seq_len();
            let _ = rt.engine.forward_verify_with_replay(&warm, SamplingMode::Greedy)?;
            rt.engine.commit_verify_replay(start, warm.len(), 1, &[], false)?;
        }
        rt.engine.reset()?;
        rt.engine.reset_profile();

        if !args.skip_synthetic {
            for n in [128usize, 512, 2048] {
                if n > max_context || !synthetic_case_enabled(&format!("pp{n}")) {
                    continue;
                }
                let tokens = synthetic_tokens(n, vocab, seed_tok);
                rt.engine.reset()?;
                let prof = profile_range_enabled();
                if prof {
                    loopy_cuda::profiler_start();
                }
                let t0 = Instant::now();
                let out = rt.engine.prefill(&tokens, SamplingMode::Greedy)?;
                let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
                if prof {
                    loopy_cuda::profiler_stop();
                }
                let tok_per_sec = if wall_ms > 0.0 {
                    (n as f64) / (wall_ms * 1e-3)
                } else {
                    0.0
                };
                synthetic.insert(
                    format!("pp{n}"),
                    SyntheticBenchResult {
                        n_prompt: n,
                        n_gen: 0,
                        wall_ms,
                        tok_per_sec,
                        eff_gb_s: out.eff_gb_s,
                        accept_rate: 0.0,
                        drafted: 0,
                        accepted: 0,
                    },
                );
            }

            for n_gen in [128usize, 256] {
                if !synthetic_case_enabled(&format!("tg{n_gen}")) {
                    continue;
                }
                rt.engine.reset()?;
                // Same path users hit: a one-token prefill of the seed, then decode steps through
                // generate (pipelined graph for plain greedy decode).
                let cfg = bench_cfg(&rt, n_gen, spec_mode);
                let prof = profile_range_enabled();
                if prof {
                    loopy_cuda::profiler_start();
                }
                let t0 = Instant::now();
                let out = rt.generate(&[seed_tok], &cfg, |_| true)?;
                let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
                if prof {
                    loopy_cuda::profiler_stop();
                }
                let n_out = out.token_ids.len();
                let tok_per_sec = if wall_ms > 0.0 {
                    (n_out as f64) / (wall_ms * 1e-3)
                } else {
                    0.0
                };
                // Weight bytes read per second. With suffix drafts a verify window reads the
                // weights once for several tokens, so this is only meaningful for plain decode.
                let eff_gb_s = if spec_mode == SpecMode::Off && wall_ms > 0.0 {
                    ((n_out as f64) * active_bytes) / (wall_ms * 1e6)
                } else {
                    out.decode_eff_gb_s
                };
                synthetic.insert(
                    format!("tg{n_gen}"),
                    SyntheticBenchResult {
                        n_prompt: 0,
                        n_gen: n_out,
                        wall_ms,
                        tok_per_sec,
                        eff_gb_s,
                        accept_rate: out.spec_stats.accept_rate(),
                        drafted: out.spec_stats.drafted,
                        accepted: out.spec_stats.accepted,
                    },
                );
            }
        }

        if !args.skip_prompts {
            if let Some(entries) = prompt_entries {
                let prepared = prepare_prompts(ModelArch::Inkling2, &rt.tokenizer, entries)?;
                let prof_prompts = args.skip_synthetic && profile_range_enabled();
                if prof_prompts {
                    loopy_cuda::profiler_start();
                }
                // `LOOPY_BENCH_REPS=N` runs each prompt N times and keeps the median-decode run.
                let reps = std::env::var("LOOPY_BENCH_REPS")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(1)
                    .max(1);
                for p in prepared {
                    let max_tokens = args.max_tokens.or(p.entry.max_tokens).unwrap_or(128);
                    if p.tokens.len() + max_tokens > max_context {
                        eprintln!(
                            "[bench] skipping prompt '{}': {} prompt tokens plus {} new tokens exceeds the engine context of {} (raise LOOPY_INKLING2_CTX)",
                            p.entry.id,
                            p.tokens.len(),
                            max_tokens,
                            max_context
                        );
                        continue;
                    }
                    let temp = p.entry.temp.unwrap_or(0.0);
                    let sampling = SamplingParams {
                        temperature: temp,
                        top_k: if temp <= 0.0 { 1 } else { 20 },
                        top_p: 0.95,
                        min_p: 0.0,
                        seed: 0x5EED_1009,
                        ..SamplingParams::default()
                    };
                    let cfg = rt.generate_config(max_tokens, sampling, spec_mode, draft_len, false);
                    let mut runs = Vec::with_capacity(reps);
                    for _ in 0..reps {
                        runs.push(rt.generate(&p.tokens, &cfg, |_| true)?);
                        if let Some(ds) = rt.last_dspark.as_ref() {
                            eprintln!(
                                "[dspark] {} accept hist {:?}, gated {}, draft {:.1} ms, verify {:.1} ms, inject {:.1} ms",
                                p.entry.id, ds.hist, ds.gated, ds.draft_ms, ds.verify_ms, ds.inject_ms
                            );
                        }
                    }
                    if reps > 1 {
                        let all: Vec<String> = runs.iter().map(|o| format!("{:.1}", o.decode_tok_s)).collect();
                        let same = runs.iter().all(|o| o.token_ids == runs[0].token_ids);
                        eprintln!(
                            "[bench-reps] {} decode tok/s: {} (tokens {} across {} reps)",
                            p.entry.id,
                            all.join(" "),
                            if same { "IDENTICAL" } else { "DIFFER" },
                            reps
                        );
                    }
                    runs.sort_by(|a, b| a.decode_tok_s.total_cmp(&b.decode_tok_s));
                    let out = runs.swap_remove(reps / 2);
                    let text = rt.tokenizer.decode(&out.token_ids, true)?;
                    let total_ms = out.prefill_ms + out.decode_ms;
                    let rss = peak_rss_bytes();
                    prompt_results.push(PromptBenchResult {
                        id: p.entry.id,
                        prompt_tokens: out.prompt_tokens,
                        prompt_token_ids: p.tokens,
                        generated_tokens: out.token_ids.len(),
                        ttft_ms: out.ttft_ms,
                        prefill_ms: out.prefill_ms,
                        prefill_tok_s: out.prefill_tok_s,
                        decode_ms: out.decode_ms,
                        decode_tok_s: out.decode_tok_s,
                        total_ms,
                        eff_gb_s: out.decode_eff_gb_s,
                        verify_steps: out.spec_stats.verify_steps,
                        spec_accept_rate: out.spec_stats.accept_rate(),
                        spec_drafted: out.spec_stats.drafted,
                        spec_accepted: out.spec_stats.accepted,
                        mean_accept_len: out.spec_stats.mean_accept_len(),
                        stop_reason: out.stop_reason.as_str().to_string(),
                        token_ids: out.token_ids,
                        text,
                        peak_rss_bytes: rss,
                    });
                }
                if prof_prompts {
                    loopy_cuda::profiler_stop();
                }
            }
        }

        // With --profile every launch was synced and timed, so the speeds above are not the real
        // ones. The table shows where the time goes per kernel kind.
        let (profile_json, profile_text) = if args.profile {
            let rows: Vec<serde_json::Value> = rt
                .engine
                .profile_rows()
                .into_iter()
                .map(|(name, launches, ms)| serde_json::json!({ "kernel": name, "launches": launches, "ms": ms }))
                .collect();
            (Some(serde_json::Value::Array(rows)), Some(rt.engine.profile_table()))
        } else {
            (None, None)
        };
        (load_ms, profile_json, profile_text)
    } else {
        (0.0, None, None)
    };

    if run_batches {
        let t_load = Instant::now();
        let device = Device::system_default()?;
        let repack_mode = resolve_inkling2_repack(&args.runtime_opts);
        let weights = Arc::new(Inkling2Weights::load_from_gguf_with_repack(
            device,
            &args.model,
            repack_mode,
        )?);
        let tokenizer = Tokenizer::from_gguf(weights.gguf())?;
        let batch_load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        if !run_single {
            model_load_ms = batch_load_ms;
        }

        let max_batch_req = args
            .batch
            .iter()
            .copied()
            .max()
            .unwrap_or(1)
            .clamp(1, INKLING2_MAX_BATCH_SEQS);
        let max_ctx_needed = if let Some(entries) = prompt_entries {
            let max_p = entries
                .iter()
                .filter_map(|e| e.expected_prompt_tokens)
                .max()
                .unwrap_or(3200);
            (max_p + args.max_tokens.unwrap_or(128) + 64).max(2048)
        } else {
            2048
        };

        let active_bytes = weights.active_bytes_per_token() as f64;
        let vocab = weights.config().vocab_size_unpadded.max(1);
        let seed_tok = 10u32.min((vocab - 1) as u32);

        let mut batch_engine = BatchInkling2Engine::from_weights(
            weights,
            BatchEngineConfig {
                max_batch: max_batch_req,
                fp16_acc: args.fp16_acc,
                initial_full_kv_capacity: max_ctx_needed,
                profile: args.profile,
                ..BatchEngineConfig::default()
            },
        )?;
        let prefill_chunk = EngineConfig::default().default_chunk_size;
        batch_engine.warmup()?;
        let warm_toks = synthetic_tokens(32, vocab, seed_tok);
        let pre = batch_engine.prefill_slot(0, &warm_toks, prefill_chunk, SamplingMode::Greedy)?;
        let _ = batch_engine.step_batch(&[(0, pre.next_token_id)])?;
        batch_engine.reset_slot(0)?;

        let prepared = match prompt_entries {
            Some(entries) if !entries.is_empty() => {
                prepare_prompts(ModelArch::Inkling2, &tokenizer, entries)?
            }
            _ => vec![PreparedPrompt {
                entry: PromptEntry {
                    id: "synthetic64".to_string(),
                    prompt: String::new(),
                    chat_template: false,
                    enable_thinking: None,
                    formatted_prompt: None,
                    max_tokens: args.max_tokens,
                    temp: Some(0.0),
                    expected_prompt_tokens: None,
                },
                tokens: synthetic_tokens(64, vocab, seed_tok),
            }],
        };

        let eos_id = Some(tokenizer.eos_token_id());
        let eog_ids = tokenizer.eog_token_ids().to_vec();
        let max_tokens = args.max_tokens.unwrap_or(128);

        for &req_b in &args.batch {
            let b = req_b.clamp(1, INKLING2_MAX_BATCH_SEQS);
            let mut slot_prompts: Vec<&[u32]> = Vec::with_capacity(b);
            let mut slot_ids: Vec<String> = Vec::with_capacity(b);
            for slot in 0..b {
                let p = &prepared[slot % prepared.len()];
                slot_prompts.push(&p.tokens);
                slot_ids.push(p.entry.id.clone());
            }

            let prof = profile_range_enabled();
            if prof {
                loopy_cuda::profiler_start();
            }
            let t0 = Instant::now();
            let stats = batch_engine.generate_batch_greedy(
                &slot_prompts,
                max_tokens,
                eos_id,
                &eog_ids,
                prefill_chunk,
            )?;
            let total_wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if prof {
                loopy_cuda::profiler_stop();
            }
            let eff_gb_s = if stats.decode_gpu_ms > 0.0 {
                let steps = (stats.decode_tokens as f64) / (b as f64);
                (steps * active_bytes) / (stats.decode_gpu_ms * 1e6)
            } else {
                0.0
            };
            let rss = peak_rss_bytes();
            let total_prompt_tokens: usize = stats.streams.iter().map(|s| s.prompt_tokens).sum();
            let aggregate_e2e_gen_tok_s = if total_wall_ms > 0.0 {
                (stats.total_generated as f64) / (total_wall_ms * 1e-3)
            } else {
                0.0
            };
            let aggregate_total_tok_s = if total_wall_ms > 0.0 {
                ((total_prompt_tokens + stats.total_generated) as f64) / (total_wall_ms * 1e-3)
            } else {
                0.0
            };
            let mean_ttft_ms = if !stats.streams.is_empty() {
                stats.streams.iter().map(|s| s.ttft_ms).sum::<f64>() / (stats.streams.len() as f64)
            } else {
                0.0
            };

            let mut streams_out = Vec::with_capacity(stats.streams.len());
            let mut sum_stream_decode = 0.0f64;
            for s in stats.streams {
                let dec_toks = s.generated.len().saturating_sub(1).max(1) as f64;
                let dec_tok_s = if stats.decode_wall_ms > 0.0 {
                    dec_toks / (stats.decode_wall_ms * 1e-3)
                } else {
                    0.0
                };
                sum_stream_decode += dec_tok_s;
                streams_out.push(BatchStreamResult {
                    slot: s.slot,
                    prompt_id: slot_ids[s.request_index].clone(),
                    prompt_tokens: s.prompt_tokens,
                    generated_tokens: s.generated.len(),
                    ttft_ms: s.ttft_ms,
                    decode_tok_s: dec_tok_s,
                    token_ids: s.generated,
                });
            }
            let per_stream_decode_tok_s = if !streams_out.is_empty() {
                sum_stream_decode / (streams_out.len() as f64)
            } else {
                0.0
            };

            batches.insert(
                format!("batch{b}"),
                BatchBenchResult {
                    batch_size: b,
                    total_prompt_tokens,
                    total_generated_tokens: stats.total_generated,
                    prefill_ms: stats.prefill_wall_ms,
                    decode_ms: stats.decode_wall_ms,
                    total_wall_ms,
                    aggregate_decode_tok_s: stats.agg_decode_tok_per_sec,
                    aggregate_e2e_gen_tok_s,
                    aggregate_total_tok_s,
                    per_stream_decode_tok_s,
                    mean_ttft_ms,
                    eff_gb_s,
                    peak_rss_bytes: rss,
                    streams: streams_out,
                },
            );
        }
    }

    let mut bench_out = BenchOutput {
        engine: "loopy",
        model: args.model.display().to_string(),
        assistant_model: args.assistant.as_ref().map(|p| p.display().to_string()),
        spec_mode: spec_mode.name().to_string(),
        draft_len,
        fp16_acc: args.fp16_acc,
        packed: false,
        model_load_ms,
        peak_rss_bytes: peak_rss_bytes(),
        synthetic,
        prompts: prompt_results,
        batches,
        profile: profile_json,
        reference_parity: None,
    };
    if let Some(path) = args.reference.as_deref() {
        bench_out.reference_parity = Some(crate::reference::bench_reference_parity(
            path,
            args.near_tie,
            &bench_out.prompts,
        )?);
    }

    if args.json {
        println!("{}", serde_json::to_string_pretty(&bench_out)?);
    } else {
        print_human_summary(&bench_out, profile_text.as_deref());
    }
    Ok(())
}

pub fn execute(mut args: BenchArgs) -> anyhow::Result<()> {
    args.model = crate::models::resolve_model_arg(&args.model)?;
    args.assistant = crate::models::resolve_assistant(args.assistant.as_deref())?;

    let arch = detect_model_arch(&args.model)?;
    let prompts_path = resolve_prompts_path(args.prompts_json.clone(), arch, &args.model);
    let prompt_entries = match prompts_path {
        Some(ref path) => {
            if !path.exists() {
                anyhow::bail!("Prompts file not found: {}", path.display());
            }
            Some(load_prompts_file(path)?)
        }
        None => None,
    };

    if arch == ModelArch::Qwen4 {
        return execute_qwen4_bench(args, prompt_entries.as_deref());
    }
    if arch == ModelArch::Inkling2 {
        return execute_inkling2_bench(args, prompt_entries.as_deref());
    }
    if arch == ModelArch::Glimmer {
        return crate::glimmer::execute_bench(args, prompt_entries.as_deref());
    }

    let run_single = !args.skip_synthetic || !args.skip_prompts;
    let run_batches = !args.batch.is_empty();

    let (mut spec_mode, mut draft_len) = resolve_spec_mode(
        args.spec,
        args.draft_len,
        args.assistant.is_some(),
    )?;

    let mut synthetic = BTreeMap::new();
    let mut prompt_results = Vec::new();
    let mut batches = BTreeMap::new();
    let mut is_packed = false;
    let mut model_load_ms = 0.0f64;
    let mut profile_val: Option<serde_json::Value> = None;
    let mut profile_text: Option<String> = None;

    if run_single {
        let mut rt = LoadedRuntime::load(
            &args.model,
            args.assistant.as_deref(),
            args.fp16_acc,
            args.profile,
            args.ctx_size,
            &args.runtime_opts,
        )?;
        is_packed = rt.engine.weights().is_packed();
        model_load_ms = rt.model_load_ms;
        (spec_mode, draft_len) = rt.resolve_spec(args.spec, args.draft_len)?;

        warmup_runtime(&mut rt)?;

        if !args.skip_synthetic {
            // `LOOPY_BENCH_PP_EXTRA=51,...` adds more prefill lengths (short-prompt TTFT).
            let mut pp_lens: Vec<usize> = std::env::var("LOOPY_BENCH_PP_EXTRA")
                .unwrap_or_default()
                .split(',')
                .filter_map(|v| v.trim().parse().ok())
                .collect();
            pp_lens.extend([128usize, 512, 2048]);
            for n in pp_lens {
                if n <= rt.engine.model_config().context_length && synthetic_case_enabled(&format!("pp{n}")) {
                    synthetic.insert(format!("pp{n}"), bench_pp(&mut rt, n)?);
                }
            }
            for n in [128usize, 256] {
                if synthetic_case_enabled(&format!("tg{n}")) {
                    synthetic.insert(format!("tg{n}"), bench_tg(&mut rt, n, spec_mode, draft_len)?);
                }
            }
        }

        if !args.skip_prompts {
            if let Some(ref entries) = prompt_entries {
                let prepared = prepare_prompts(ModelArch::Gemma4, &rt.tokenizer, entries)?;

                for p in prepared {
                    let max_tokens = args.max_tokens.or(p.entry.max_tokens).unwrap_or(128);
                    let temp = p.entry.temp.unwrap_or(0.0);
                    let sampling = SamplingParams {
                        temperature: temp,
                        top_k: if temp <= 0.0 { 1 } else { 64 },
                        top_p: 0.95,
                        min_p: 0.0,
                        seed: 0x5EED_1009,
                        ..SamplingParams::default()
                    };
                    let cfg = rt.generate_config(max_tokens, sampling, spec_mode, draft_len, false);

                    let out = generate_with_callback(
                        &mut rt.engine,
                        rt.assistant.as_mut(),
                        &p.tokens,
                        cfg,
                        |_| {},
                    )?;
                    let text = rt.tokenizer.decode(&out.token_ids, true)?;
                    let total_ms = out.prefill_ms + out.decode_ms;
                    let rss = peak_rss_bytes();

                    prompt_results.push(PromptBenchResult {
                        id: p.entry.id,
                        prompt_tokens: out.prompt_tokens,
                        prompt_token_ids: p.tokens,
                        generated_tokens: out.token_ids.len(),
                        ttft_ms: out.ttft_ms,
                        prefill_ms: out.prefill_ms,
                        prefill_tok_s: out.prefill_tok_s,
                        decode_ms: out.decode_ms,
                        decode_tok_s: out.decode_tok_s,
                        total_ms,
                        eff_gb_s: out.decode_eff_gb_s,
                        verify_steps: out.spec_stats.verify_steps,
                        spec_accept_rate: out.spec_stats.accept_rate(),
                        spec_drafted: out.spec_stats.drafted,
                        spec_accepted: out.spec_stats.accepted,
                        mean_accept_len: out.spec_stats.mean_accept_len(),
                        stop_reason: out.stop_reason.as_str().to_string(),
                        token_ids: out.token_ids,
                        text,
                        peak_rss_bytes: rss,
                    });
                }
            } else {
                eprintln!(
                    "[bench] No prompts JSON found at bench/prompts.json; skipping prompt suite."
                );
            }
        }

        if args.profile {
            profile_val = Some(serde_json::to_value(rt.engine.profile())?);
            profile_text = Some(rt.engine.profile().format_table());
        }
    }

    if run_batches {
        let (batch_packed, batch_load_ms, batch_prof) =
            run_batch_suite(&args, prompt_entries.as_deref(), &mut batches)?;
        if !run_single {
            is_packed = batch_packed;
            model_load_ms = batch_load_ms;
            profile_val = batch_prof;
        }
    }

    let mut bench_out = BenchOutput {
        engine: "loopy",
        model: args.model.display().to_string(),
        assistant_model: args.assistant.as_ref().map(|p| p.display().to_string()),
        spec_mode: spec_mode.name().to_string(),
        draft_len,
        fp16_acc: args.fp16_acc,
        packed: is_packed,
        model_load_ms,
        peak_rss_bytes: peak_rss_bytes(),
        synthetic,
        prompts: prompt_results,
        batches,
        profile: profile_val,
        reference_parity: None,
    };
    if let Some(path) = args.reference.as_deref() {
        bench_out.reference_parity = Some(crate::reference::bench_reference_parity(
            path,
            args.near_tie,
            &bench_out.prompts,
        )?);
    }

    if args.json {
        println!("{}", serde_json::to_string_pretty(&bench_out)?);
    } else {
        print_human_summary(&bench_out, profile_text.as_deref());
    }

    Ok(())
}

/// `LOOPY_BENCH_WARM=1`: every timed Metal Qwen4 prefill and prompt runs once untimed first. The
/// PLE table (10.7 GiB) is read from the SSD through mmap, and on a 16 GiB machine its pages and
/// the expert pages evict each other, so without this the first process after a different
/// workload measures page faults.
fn bench_warm_pass() -> bool {
    std::env::var("LOOPY_BENCH_WARM").is_ok_and(|v| v.trim() == "1")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bench_schemas_roundtrip() {
        let prompt_json = r#"{"schema_version":1,"prompts":[{"id":"short_qa","prompt":"What is 2+2?","chat_template":true,"enable_thinking":false,"formatted_prompt":"...","max_tokens":128,"temp":0.0,"expected_prompt_tokens":40}]}"#;
        let suite: PromptSuiteFile = serde_json::from_str(prompt_json).unwrap();
        let entries = suite.into_prompts();
        assert_eq!(entries[0].id, "short_qa");
        assert_eq!(entries[0].prompt, "What is 2+2?");
        assert!(entries[0].chat_template);
        assert_eq!(entries[0].enable_thinking, Some(false));
        assert_eq!(entries[0].formatted_prompt.as_deref(), Some("..."));
        assert_eq!(entries[0].max_tokens, Some(128));
        assert_eq!(entries[0].temp, Some(0.0));
        assert_eq!(entries[0].expected_prompt_tokens, Some(40));

        let mut synthetic = BTreeMap::new();
        synthetic.insert(
            "tg128".to_string(),
            SyntheticBenchResult {
                n_prompt: 0,
                n_gen: 128,
                wall_ms: 1000.0,
                tok_per_sec: 128.0,
                eff_gb_s: 300.0,
                accept_rate: 0.0,
                drafted: 0,
                accepted: 0,
            },
        );
        let out = BenchOutput {
            engine: "loopy",
            model: "m.gguf".to_string(),
            assistant_model: None,
            spec_mode: "off".to_string(),
            draft_len: 3,
            fp16_acc: false,
            packed: true,
            model_load_ms: 5.0,
            peak_rss_bytes: 1024,
            synthetic,
            prompts: vec![PromptBenchResult {
                id: "short_qa".to_string(),
                prompt_tokens: 10,
                prompt_token_ids: vec![2, 105],
                generated_tokens: 128,
                ttft_ms: 10.0,
                prefill_ms: 10.0,
                prefill_tok_s: 1000.0,
                decode_ms: 1000.0,
                decode_tok_s: 128.0,
                total_ms: 1010.0,
                eff_gb_s: 300.0,
                verify_steps: 128,
                spec_accept_rate: 0.0,
                spec_drafted: 0,
                spec_accepted: 0,
                mean_accept_len: 1.0,
                stop_reason: "length".to_string(),
                token_ids: vec![1, 2, 3],
                text: "4".to_string(),
                peak_rss_bytes: 1024,
            }],
            batches: {
                let mut m = BTreeMap::new();
                m.insert(
                    "batch8".to_string(),
                    BatchBenchResult {
                        batch_size: 8,
                        total_prompt_tokens: 80,
                        total_generated_tokens: 1024,
                        prefill_ms: 50.0,
                        decode_ms: 2000.0,
                        total_wall_ms: 2050.0,
                        aggregate_decode_tok_s: 512.0,
                        aggregate_e2e_gen_tok_s: 499.5,
                        aggregate_total_tok_s: 499.5,
                        per_stream_decode_tok_s: 64.0,
                        mean_ttft_ms: 55.0,
                        eff_gb_s: 280.0,
                        peak_rss_bytes: 1024,
                        streams: vec![BatchStreamResult {
                            slot: 0,
                            prompt_id: "short_qa".to_string(),
                            prompt_tokens: 10,
                            generated_tokens: 128,
                            ttft_ms: 55.0,
                            decode_tok_s: 64.0,
                            token_ids: vec![1, 2, 3],
                        }],
                    },
                );
                m
            },
            profile: None,
            reference_parity: None,
        };
        let encoded = serde_json::to_string(&out).unwrap();
        assert!(encoded.contains("short_qa"));
        assert!(encoded.contains("prompt_token_ids"));
        assert!(encoded.contains("verify_steps"));
        assert!(encoded.contains("stop_reason"));
        assert!(encoded.contains("aggregate_decode_tok_s"));
        assert!(!encoded.contains("reference_parity"));

        let ref_path = std::env::temp_dir().join(format!("loopy_ref_parity_{}.json", std::process::id()));
        std::fs::write(
            &ref_path,
            r#"{"prompts":{"short_qa":{"prompt_token_ids":[2,105],"token_ids":[1,5,3],"min_margin":0.1,
               "steps":[{"margin":1.0,"top":[[1,9.0],[7,8.0]]},{"margin":0.1,"top":[[5,10.0],[2,9.9]]},
                        {"margin":2.0,"top":[[3,5.0],[4,3.0]]}]}}}"#,
        )
        .unwrap();
        let v = crate::reference::bench_reference_parity(&ref_path, 0.25, &out.prompts).unwrap();
        std::fs::remove_file(&ref_path).ok();
        let row = &v["prompts"][0];
        assert_eq!(row["status"], "diff");
        assert_eq!(row["first_divergence"], 1);
        assert_eq!(row["got_token"], 2);
        assert_eq!(row["ref_token"], 5);
        assert_eq!(row["near_tie"], true);
        assert!((row["ref_gap"].as_f64().unwrap() - 0.1).abs() < 1e-9);
        assert_eq!(row["ref_near_ties"], 1);
    }
}
