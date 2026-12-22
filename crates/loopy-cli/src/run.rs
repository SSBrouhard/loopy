use std::io::{self, BufRead, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};

use clap::Args;
use loopy_core::{ModelArch, SamplingParams};
use loopy_engine::generate_with_callback;
#[cfg(target_os = "macos")]
use loopy_engine::SpecMode;
use loopy_gguf::{format_gemma4_chat, ChatFormatOptions, ChatMessage};
use serde::Serialize;

#[cfg(target_os = "macos")]
use crate::common::LoadedInkling2Runtime;
#[cfg(not(target_os = "macos"))]
use crate::common::qwen4_generate;
#[cfg(not(target_os = "macos"))]
use crate::common::{inkling2_generate, LoadedInkling2Runtime};
use crate::common::{
    format_chat_for_arch, resolve_spec_mode_for_arch, LoadedQwen4Runtime,
};
use crate::common::{
    detect_model_arch, prepare_prefix_cache_safe, LoadedRuntime, RuntimeOpts,
};
use crate::sys::{format_bytes, peak_rss_bytes};
use crate::SpecArg;

/// Run single-shot or interactive multi-turn chat inference.
#[derive(Debug, Args)]
pub struct RunArgs {
    #[command(flatten)]
    pub model: crate::models::ModelInput,

    /// Gemma MTP, Inkling 2 DSpark, or Qwen4 DFlash2 assistant name or path.
    #[arg(long)]
    pub assistant: Option<PathBuf>,

    /// Path to a GGUF LoRA adapter (supported on Gemma 4 and Qwen4 on Metal).
    #[arg(long)]
    pub lora: Option<PathBuf>,

    /// Multiplier applied on top of the adapter's alpha/rank scaling (requires --lora).
    #[arg(long, default_value_t = 1.0, requires = "lora", allow_negative_numbers = true)]
    pub lora_scale: f32,

    /// Run one prompt. Reads stdin when no prompt or chat mode is specified.
    #[arg(short = 'p', long, conflicts_with = "prompt_file")]
    pub prompt: Option<String>,

    /// Read input prompt from a UTF-8 file.
    #[arg(short = 'f', long)]
    pub prompt_file: Option<PathBuf>,

    /// Wrap prompt in the model chat template.
    #[arg(long)]
    pub chat_template: bool,

    /// Start terminal chat. Use /reset to clear it and /exit to quit.
    #[arg(long, conflicts_with_all = ["prompt", "prompt_file"])]
    pub chat: bool,

    /// Optional system prompt used with --chat or --chat-template.
    #[arg(long)]
    pub system: Option<String>,

    /// Maximum number of tokens to generate per turn.
    #[arg(short = 'n', long, default_value_t = 256)]
    pub max_tokens: usize,

    /// Sampling temperature (0.0 for greedy decoding).
    #[arg(long, default_value_t = 0.0)]
    pub temp: f32,

    /// Top-k sampling cutoff (0 disables top-k filtering).
    #[arg(long, default_value_t = 64)]
    pub top_k: usize,

    /// Nucleus sampling cumulative probability threshold.
    #[arg(long, default_value_t = 0.95)]
    pub top_p: f32,

    /// Minimum probability threshold relative to the top token.
    #[arg(long)]
    pub min_p: Option<f32>,

    /// Speculative decoding strategy.
    #[arg(long, value_enum, default_value_t = SpecArg::Auto)]
    pub spec: SpecArg,

    /// Draft length K for speculative decoding.
    #[arg(long)]
    pub draft_len: Option<usize>,

    /// Print per-stage GPU profiling breakdown.
    #[arg(long)]
    pub profile: bool,

    /// Enable FP16 accumulation paths where supported.
    #[arg(long)]
    pub fp16_acc: bool,

    /// Optional RNG seed for stochastic sampling.
    #[arg(long)]
    pub seed: Option<u64>,

    /// Dump prompt and generated token IDs plus timing stats to a JSON file.
    #[arg(long)]
    pub dump_tokens_json: Option<PathBuf>,

    /// Qwen4 context size in tokens, prompt plus output (default 8192).
    /// For Gemma 4 it is the starting size of the full-attention K/V, which grows on demand.
    #[arg(long)]
    pub ctx_size: Option<usize>,

    #[command(flatten, next_help_heading = "Runtime tuning")]
    pub runtime_opts: RuntimeOpts,
}

#[derive(Debug, Serialize)]
pub struct TokenDump {
    pub model: String,
    pub spec_mode: String,
    pub prompt_tokens: Vec<u32>,
    pub generated_tokens: Vec<u32>,
    pub text: String,
    pub ttft_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub eff_gb_s: f64,
    pub spec_accept_rate: f64,
    pub peak_rss_bytes: u64,
}

fn sampling_from_args(args: &RunArgs) -> SamplingParams {
    SamplingParams {
        temperature: args.temp,
        top_k: args.top_k,
        top_p: args.top_p,
        min_p: args.min_p.unwrap_or(0.0),
        seed: args.seed.unwrap_or(0x5EED_1009),
        ..SamplingParams::default()
    }
}

fn print_stats(out: &loopy_engine::GenerationOutput, rss_bytes: u64) {
    let accept_pct = out.spec_stats.accept_rate() * 100.0;
    let mean_len = out.spec_stats.mean_accept_len();
    eprintln!(
        "\n[stats] TTFT: {:.1} ms | Prefill: {:.1} tok/s ({} tok, cached {}) | Decode: {:.2} tok/s ({} tok) | Eff BW: {:.1} GB/s | Spec: {:.1}% ({}/{}, mean {:.2}) | Peak RSS: {}",
        out.ttft_ms,
        out.prefill_tok_s,
        out.prompt_tokens,
        out.reused_prefix_tokens,
        out.decode_tok_s,
        out.token_ids.len(),
        out.decode_eff_gb_s,
        accept_pct,
        out.spec_stats.accepted,
        out.spec_stats.drafted,
        mean_len,
        format_bytes(rss_bytes),
    );
}

fn read_one_shot_prompt(args: &RunArgs) -> anyhow::Result<String> {
    if let Some(ref p) = args.prompt {
        return Ok(p.clone());
    }
    if let Some(ref path) = args.prompt_file {
        return Ok(std::fs::read_to_string(path)?);
    }
    if !io::stdin().is_terminal() {
        let mut buf = String::new();
        io::stdin().read_to_string(&mut buf)?;
        if !buf.is_empty() {
            return Ok(buf);
        }
    }
    anyhow::bail!("Provide --prompt, --prompt-file, stdin input, or --chat");
}

fn run_single_turn(
    rt: &mut LoadedRuntime,
    prompt_tokens: &[u32],
    cfg: loopy_engine::GenerateConfig,
    stream_to_stdout: bool,
) -> anyhow::Result<(loopy_engine::GenerationOutput, String)> {
    let mut stdout = io::stdout();
    let mut decoder = rt.tokenizer.stream_decoder(true);
    let mut full_text = String::new();

    let out = generate_with_callback(
        &mut rt.engine,
        rt.assistant.as_mut(),
        prompt_tokens,
        cfg,
        |toks| {
            for &t in toks {
                let piece = decoder.push(t);
                if !piece.is_empty() {
                    full_text.push_str(&piece);
                    if stream_to_stdout {
                        let _ = stdout.write_all(piece.as_bytes());
                        let _ = stdout.flush();
                    }
                }
            }
        },
    )?;

    let tail = decoder.finish();
    if !tail.is_empty() {
        full_text.push_str(&tail);
        if stream_to_stdout {
            stdout.write_all(tail.as_bytes())?;
        }
    }
    if stream_to_stdout {
        writeln!(stdout)?;
        stdout.flush()?;
    }

    Ok((out, full_text))
}

fn run_interactive_chat(
    rt: &mut LoadedRuntime,
    args: &RunArgs,
    model: &Path,
    spec_mode: loopy_engine::SpecMode,
    draft_len: usize,
) -> anyhow::Result<()> {
    let mut messages: Vec<ChatMessage> = Vec::new();
    if let Some(ref sys) = args.system {
        if !sys.is_empty() {
            messages.push(ChatMessage::system(sys.clone()));
        }
    }

    eprintln!(
        "Interactive chat ready (model={}, spec={}, /reset to clear KV, /exit to quit).",
        model.display(),
        spec_mode.name()
    );

    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut line = String::new();
    let sampling = sampling_from_args(args);

    loop {
        eprint!("\n> ");
        io::stderr().flush()?;
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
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
            messages.clear();
            if let Some(ref sys) = args.system {
                if !sys.is_empty() {
                    messages.push(ChatMessage::system(sys.clone()));
                }
            }
            rt.engine.reset();
            rt.engine.clear_profile();
            eprintln!("[chat] KV cache cleared.");
            continue;
        }

        messages.push(ChatMessage::user(trimmed.to_string()));
        let formatted = format_gemma4_chat(&messages, ChatFormatOptions::default());
        let prompt_tokens = rt
            .tokenizer
            .encode(&formatted, rt.tokenizer.add_bos_token())?;

        prepare_prefix_cache_safe(&mut rt.engine, &prompt_tokens);
        if args.profile {
            rt.engine.clear_profile();
        }

        let cfg = rt.generate_config(args.max_tokens, sampling, spec_mode, draft_len, true);
        let (out, reply_text) = run_single_turn(rt, &prompt_tokens, cfg, true)?;
        messages.push(ChatMessage::assistant(reply_text));

        let rss = peak_rss_bytes();
        print_stats(&out, rss);
        if args.profile {
            eprintln!("{}", rt.engine.profile().format_table());
        }
    }
    Ok(())
}

fn execute_qwen4(args: RunArgs, model: &Path, raw_prompt: Option<String>) -> anyhow::Result<()> {
    let assistant_for_load = if args.spec == SpecArg::Off {
        None
    } else {
        args.assistant.as_deref()
    };
    let mut rt = LoadedQwen4Runtime::load(
        model,
        assistant_for_load,
        args.fp16_acc,
        args.profile,
        args.ctx_size,
        &args.runtime_opts,
    )?;
    if let Some(ref lora_path) = args.lora {
        #[cfg(target_os = "macos")]
        {
            let adapter = loopy_gguf::LoraAdapter::open(lora_path, args.lora_scale)?;
            rt.engine.set_lora(&adapter)?;
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = lora_path;
            anyhow::bail!("--lora is currently supported only on Apple Silicon Metal");
        }
    }
    let (spec_mode, draft_len) = resolve_spec_mode_for_arch(
        ModelArch::Qwen4,
        args.spec,
        args.draft_len,
        rt.has_spec_head(),
    )?;

    let run_turn = |rt: &mut LoadedQwen4Runtime,
                    prompt_tokens: &[u32],
                    cfg: &loopy_engine::GenerateConfig|
     -> anyhow::Result<(loopy_engine::GenerationOutput, String)> {
        let mut stdout = io::stdout();
        let mut decoder = rt.tokenizer.stream_decoder(true);
        let mut full_text = String::new();
        #[cfg(not(target_os = "macos"))]
        let out = qwen4_generate(
            &mut rt.engine,
            &mut rt.dflash,
            &mut rt.last_dflash,
            prompt_tokens,
            cfg,
            |toks| {
                for &t in toks {
                    let piece = decoder.push(t);
                    if !piece.is_empty() {
                        full_text.push_str(&piece);
                        let _ = stdout.write_all(piece.as_bytes());
                        let _ = stdout.flush();
                    }
                }
                true
            },
        )?;
        #[cfg(target_os = "macos")]
        let out = rt.engine.generate_with_callback(prompt_tokens, cfg, |toks| {
            for &t in toks {
                let piece = decoder.push(t);
                if !piece.is_empty() {
                    full_text.push_str(&piece);
                    let _ = stdout.write_all(piece.as_bytes());
                    let _ = stdout.flush();
                }
            }
            true
        })?;
        let tail = decoder.finish();
        if !tail.is_empty() {
            full_text.push_str(&tail);
            stdout.write_all(tail.as_bytes())?;
        }
        writeln!(stdout)?;
        stdout.flush()?;
        Ok((out, full_text))
    };

    if args.chat {
        let mut messages: Vec<ChatMessage> = Vec::new();
        if let Some(ref sys) = args.system {
            if !sys.is_empty() {
                messages.push(ChatMessage::system(sys.clone()));
            }
        }
        eprintln!(
            "Interactive Qwen4 chat ready (model={}, spec={}, mtp={}, /reset to clear, /exit to quit).",
            model.display(),
            spec_mode.name(),
            rt.engine.has_mtp(),
        );
        let stdin = io::stdin();
        let mut reader = stdin.lock();
        let mut line = String::new();
        let sampling = sampling_from_args(&args);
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
                messages.clear();
                if let Some(ref sys) = args.system {
                    if !sys.is_empty() {
                        messages.push(ChatMessage::system(sys.clone()));
                    }
                }
                rt.engine.reset()?;
                eprintln!("[chat] State cleared.");
                continue;
            }
            messages.push(ChatMessage::user(trimmed.to_string()));
            let formatted = format_chat_for_arch(
                ModelArch::Qwen4,
                &messages,
                ChatFormatOptions::default(),
            );
            let prompt_tokens = rt
                .tokenizer
                .encode(&formatted, rt.tokenizer.add_bos_token())?;
            let cfg = rt.generate_config(args.max_tokens, sampling, spec_mode, draft_len, false);
            let (out, reply_text) = run_turn(&mut rt, &prompt_tokens, &cfg)?;
            messages.push(ChatMessage::assistant(reply_text));
            print_stats(&out, peak_rss_bytes());
        }
        return Ok(());
    }

    let raw_prompt = raw_prompt.unwrap_or_default();
    let formatted = if args.chat_template {
        let mut msgs = Vec::new();
        if let Some(ref sys) = args.system {
            if !sys.is_empty() {
                msgs.push(ChatMessage::system(sys.clone()));
            }
        }
        msgs.push(ChatMessage::user(raw_prompt));
        format_chat_for_arch(ModelArch::Qwen4, &msgs, ChatFormatOptions::default())
    } else {
        raw_prompt
    };

    let prompt_tokens = rt
        .tokenizer
        .encode(&formatted, rt.tokenizer.add_bos_token())?;
    let cfg = rt.generate_config(
        args.max_tokens,
        sampling_from_args(&args),
        spec_mode,
        draft_len,
        false,
    );
    let (out, full_text) = run_turn(&mut rt, &prompt_tokens, &cfg)?;
    let rss = peak_rss_bytes();
    print_stats(&out, rss);

    if let Some(ref dump_path) = args.dump_tokens_json {
        if let Some(parent) = dump_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let dump = TokenDump {
            model: model.display().to_string(),
            spec_mode: spec_mode.name().to_string(),
            prompt_tokens,
            generated_tokens: out.token_ids.clone(),
            text: full_text,
            ttft_ms: out.ttft_ms,
            prefill_tok_s: out.prefill_tok_s,
            decode_tok_s: out.decode_tok_s,
            eff_gb_s: out.decode_eff_gb_s,
            spec_accept_rate: out.spec_stats.accept_rate(),
            peak_rss_bytes: rss,
        };
        let file = std::fs::File::create(dump_path)?;
        serde_json::to_writer_pretty(file, &dump)?;
    }

    Ok(())
}

#[cfg(target_os = "macos")]
fn execute_inkling2(args: RunArgs, model: &Path, raw_prompt: Option<String>) -> anyhow::Result<()> {
    anyhow::ensure!(
        args.lora.is_none(),
        "--lora is not yet supported for Inkling 2"
    );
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
    let mut rt = LoadedInkling2Runtime::load(
        model,
        assistant_for_load,
        args.fp16_acc,
        args.profile,
        &args.runtime_opts,
    )?;

    let run_turn = |rt: &mut LoadedInkling2Runtime,
                    prompt_tokens: &[u32],
                    cfg: &loopy_engine::GenerateConfig|
     -> anyhow::Result<(loopy_engine::GenerationOutput, String)> {
        let mut stdout = io::stdout();
        let mut decoder = rt.tokenizer.stream_decoder(true);
        let mut full_text = String::new();
        let out = rt.engine.generate_with_callback(prompt_tokens, cfg, |toks| {
            for &t in toks {
                let piece = decoder.push(t);
                if !piece.is_empty() {
                    full_text.push_str(&piece);
                    let _ = stdout.write_all(piece.as_bytes());
                    let _ = stdout.flush();
                }
            }
            true
        })?;
        let tail = decoder.finish();
        if !tail.is_empty() {
            full_text.push_str(&tail);
            stdout.write_all(tail.as_bytes())?;
        }
        writeln!(stdout)?;
        stdout.flush()?;
        Ok((out, full_text))
    };

    if args.chat {
        let mut messages: Vec<ChatMessage> = Vec::new();
        if let Some(ref sys) = args.system {
            if !sys.is_empty() {
                messages.push(ChatMessage::system(sys.clone()));
            }
        }
        eprintln!(
            "Interactive Inkling 2 chat ready (model={}, packed={}, spec={}, dspark={}, /reset to clear, /exit to quit).",
            model.display(),
            rt.engine.weights().is_packed(),
            spec_mode.name(),
            rt.engine.has_dspark(),
        );
        let stdin = io::stdin();
        let mut reader = stdin.lock();
        let mut line = String::new();
        let sampling = sampling_from_args(&args);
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
                messages.clear();
                if let Some(ref sys) = args.system {
                    if !sys.is_empty() {
                        messages.push(ChatMessage::system(sys.clone()));
                    }
                }
                rt.engine.reset()?;
                rt.engine.reset_profile();
                eprintln!("[chat] State cleared.");
                continue;
            }
            messages.push(ChatMessage::user(trimmed.to_string()));
            let formatted = if rt.tokenizer.has_chat_template() {
                format_chat_for_arch(
                    ModelArch::Inkling2,
                    &messages,
                    ChatFormatOptions::default(),
                )
            } else {
                trimmed.to_string()
            };
            let prompt_tokens = rt
                .tokenizer
                .encode(&formatted, rt.tokenizer.add_bos_token())?;
            let cfg = rt.generate_config(args.max_tokens, sampling, spec_mode, draft_len, false);
            let (out, reply_text) = run_turn(&mut rt, &prompt_tokens, &cfg)?;
            messages.push(ChatMessage::assistant(reply_text));
            print_stats(&out, peak_rss_bytes());
        }
        return Ok(());
    }

    let raw_prompt = raw_prompt.unwrap_or_default();
    let formatted = if args.chat_template && rt.tokenizer.has_chat_template() {
        let mut msgs = Vec::new();
        if let Some(ref sys) = args.system {
            if !sys.is_empty() {
                msgs.push(ChatMessage::system(sys.clone()));
            }
        }
        msgs.push(ChatMessage::user(raw_prompt));
        format_chat_for_arch(ModelArch::Inkling2, &msgs, ChatFormatOptions::default())
    } else {
        raw_prompt
    };

    let prompt_tokens = rt
        .tokenizer
        .encode(&formatted, rt.tokenizer.add_bos_token())?;
    let cfg = rt.generate_config(
        args.max_tokens,
        sampling_from_args(&args),
        spec_mode,
        draft_len,
        false,
    );
    let (out, full_text) = run_turn(&mut rt, &prompt_tokens, &cfg)?;
    let rss = peak_rss_bytes();
    print_stats(&out, rss);

    if let Some(ref dump_path) = args.dump_tokens_json {
        if let Some(parent) = dump_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let dump = TokenDump {
            model: model.display().to_string(),
            spec_mode: spec_mode.name().to_string(),
            prompt_tokens,
            generated_tokens: out.token_ids.clone(),
            text: full_text,
            ttft_ms: out.ttft_ms,
            prefill_tok_s: out.prefill_tok_s,
            decode_tok_s: out.decode_tok_s,
            eff_gb_s: out.decode_eff_gb_s,
            spec_accept_rate: out.spec_stats.accept_rate(),
            peak_rss_bytes: rss,
        };
        let file = std::fs::File::create(dump_path)?;
        serde_json::to_writer_pretty(file, &dump)?;
    }

    Ok(())
}

/// Inkling 2 single-shot and interactive chat on the CUDA engine. Every turn prefills the whole
/// conversation again (no prefix reuse yet).
#[cfg(not(target_os = "macos"))]
fn execute_inkling2(args: RunArgs, model: &Path, raw_prompt: Option<String>) -> anyhow::Result<()> {
    anyhow::ensure!(
        args.lora.is_none(),
        "--lora is not yet supported for Inkling 2"
    );
    // Resolve the spec mode before the load so a bad flag fails in milliseconds.
    let (spec_mode, draft_len) =
        resolve_spec_mode_for_arch(ModelArch::Inkling2, args.spec, args.draft_len, args.assistant.is_some())?;
    let mut rt = LoadedInkling2Runtime::load(
        model,
        args.assistant.as_deref(),
        args.fp16_acc,
        args.profile,
        &args.runtime_opts,
    )?;
    if args.profile {
        // Drop the warmup step from the profile.
        rt.engine.reset_profile();
    }

    let run_turn = |rt: &mut LoadedInkling2Runtime,
                    prompt_tokens: &[u32],
                    cfg: &loopy_engine::GenerateConfig|
     -> anyhow::Result<(loopy_engine::GenerationOutput, String)> {
        if prompt_tokens.len() + cfg.max_tokens > rt.engine.max_context() {
            anyhow::bail!(
                "prompt ({} tokens) plus --max-tokens ({}) exceeds the engine context of {} tokens; raise LOOPY_INKLING2_CTX",
                prompt_tokens.len(),
                cfg.max_tokens,
                rt.engine.max_context()
            );
        }
        let mut stdout = io::stdout();
        let mut decoder = rt.tokenizer.stream_decoder(true);
        let mut full_text = String::new();
        let out = inkling2_generate(&mut rt.engine, &mut rt.dspark, &mut rt.last_dspark, prompt_tokens, cfg, |toks| {
            for &t in toks {
                let piece = decoder.push(t);
                if !piece.is_empty() {
                    full_text.push_str(&piece);
                    let _ = stdout.write_all(piece.as_bytes());
                    let _ = stdout.flush();
                }
            }
            true
        })?;
        let tail = decoder.finish();
        if !tail.is_empty() {
            full_text.push_str(&tail);
            stdout.write_all(tail.as_bytes())?;
        }
        writeln!(stdout)?;
        stdout.flush()?;
        if let Some(ds) = rt.last_dspark.as_ref() {
            eprintln!(
                "[dspark] accept hist {:?}, gated {}, plain steps {}, draft {:.1} ms, verify {:.1} ms, inject {:.1} ms",
                ds.hist, ds.gated, ds.plain_steps, ds.draft_ms, ds.verify_ms, ds.inject_ms
            );
        }
        Ok((out, full_text))
    };

    if args.chat {
        let mut messages: Vec<ChatMessage> = Vec::new();
        if let Some(ref sys) = args.system {
            if !sys.is_empty() {
                messages.push(ChatMessage::system(sys.clone()));
            }
        }
        eprintln!(
            "Interactive Inkling 2 chat ready (model={}, spec={}, /reset to clear, /exit to quit).",
            model.display(),
            spec_mode.name(),
        );
        let stdin = io::stdin();
        let mut reader = stdin.lock();
        let mut line = String::new();
        let sampling = sampling_from_args(&args);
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
                messages.clear();
                if let Some(ref sys) = args.system {
                    if !sys.is_empty() {
                        messages.push(ChatMessage::system(sys.clone()));
                    }
                }
                rt.engine.reset()?;
                eprintln!("[chat] State cleared.");
                continue;
            }
            messages.push(ChatMessage::user(trimmed.to_string()));
            let formatted = if rt.tokenizer.has_chat_template() {
                format_chat_for_arch(
                    ModelArch::Inkling2,
                    &messages,
                    ChatFormatOptions::default(),
                )
            } else {
                trimmed.to_string()
            };
            let prompt_tokens = rt
                .tokenizer
                .encode(&formatted, rt.tokenizer.add_bos_token())?;
            let cfg = rt.generate_config(args.max_tokens, sampling, spec_mode, draft_len, false);
            let (out, reply_text) = run_turn(&mut rt, &prompt_tokens, &cfg)?;
            messages.push(ChatMessage::assistant(reply_text));
            print_stats(&out, peak_rss_bytes());
        }
        return Ok(());
    }

    let raw_prompt = raw_prompt.unwrap_or_default();
    let formatted = if args.chat_template && rt.tokenizer.has_chat_template() {
        let mut msgs = Vec::new();
        if let Some(ref sys) = args.system {
            if !sys.is_empty() {
                msgs.push(ChatMessage::system(sys.clone()));
            }
        }
        msgs.push(ChatMessage::user(raw_prompt));
        format_chat_for_arch(ModelArch::Inkling2, &msgs, ChatFormatOptions::default())
    } else {
        raw_prompt
    };

    let prompt_tokens = rt
        .tokenizer
        .encode(&formatted, rt.tokenizer.add_bos_token())?;
    let cfg = rt.generate_config(
        args.max_tokens,
        sampling_from_args(&args),
        spec_mode,
        draft_len,
        false,
    );
    let (out, full_text) = run_turn(&mut rt, &prompt_tokens, &cfg)?;
    let rss = peak_rss_bytes();
    print_stats(&out, rss);
    if args.profile {
        eprintln!("{}", rt.engine.profile_table());
    }

    if let Some(ref dump_path) = args.dump_tokens_json {
        if let Some(parent) = dump_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let dump = TokenDump {
            model: model.display().to_string(),
            spec_mode: spec_mode.name().to_string(),
            prompt_tokens,
            generated_tokens: out.token_ids.clone(),
            text: full_text,
            ttft_ms: out.ttft_ms,
            prefill_tok_s: out.prefill_tok_s,
            decode_tok_s: out.decode_tok_s,
            eff_gb_s: out.decode_eff_gb_s,
            spec_accept_rate: out.spec_stats.accept_rate(),
            peak_rss_bytes: rss,
        };
        let file = std::fs::File::create(dump_path)?;
        serde_json::to_writer_pretty(file, &dump)?;
    }

    Ok(())
}

pub fn execute(mut args: RunArgs) -> anyhow::Result<()> {
    if args.lora.is_some() {
        anyhow::ensure!(
            args.lora_scale.is_finite(),
            "--lora-scale must be finite, got {}",
            args.lora_scale
        );
        #[cfg(not(target_os = "macos"))]
        anyhow::bail!("--lora is currently supported only on Apple Silicon Metal");
    }
    let model = crate::models::resolve_model_arg(args.model.raw())?;
    args.assistant = crate::models::resolve_assistant(args.assistant.as_deref())?;

    let raw_prompt = if args.chat {
        None
    } else {
        Some(read_one_shot_prompt(&args)?)
    };

    match detect_model_arch(&model)? {
        ModelArch::Qwen4 => return execute_qwen4(args, &model, raw_prompt),
        ModelArch::Inkling2 => return execute_inkling2(args, &model, raw_prompt),
        ModelArch::Glimmer => return crate::glimmer::execute_run(args, &model, raw_prompt),
        ModelArch::Gemma4 => {}
    }

    let mut rt = LoadedRuntime::load(
        &model,
        args.assistant.as_deref(),
        args.fp16_acc,
        args.profile,
        args.ctx_size,
        &args.runtime_opts,
    )?;
    if let Some(ref lora_path) = args.lora {
        #[cfg(target_os = "macos")]
        {
            let adapter = loopy_gguf::LoraAdapter::open(lora_path, args.lora_scale)?;
            rt.engine.set_lora(&adapter)?;
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = lora_path;
            anyhow::bail!("--lora is currently supported only on Apple Silicon Metal");
        }
    }

    let (spec_mode, draft_len) = rt.resolve_spec(args.spec, args.draft_len)?;

    if args.chat {
        return run_interactive_chat(&mut rt, &args, &model, spec_mode, draft_len);
    }

    let raw_prompt = raw_prompt.unwrap_or_default();
    let formatted = if args.chat_template {
        let mut msgs = Vec::new();
        if let Some(ref sys) = args.system {
            if !sys.is_empty() {
                msgs.push(ChatMessage::system(sys.clone()));
            }
        }
        msgs.push(ChatMessage::user(raw_prompt));
        format_gemma4_chat(&msgs, ChatFormatOptions::default())
    } else {
        raw_prompt
    };

    let prompt_tokens = rt
        .tokenizer
        .encode(&formatted, rt.tokenizer.add_bos_token())?;
    let cfg = rt.generate_config(
        args.max_tokens,
        sampling_from_args(&args),
        spec_mode,
        draft_len,
        false,
    );

    let (out, full_text) = run_single_turn(&mut rt, &prompt_tokens, cfg, true)?;
    let rss = peak_rss_bytes();
    print_stats(&out, rss);

    if args.profile {
        eprintln!("{}", rt.engine.profile().format_table());
    }

    if let Some(ref dump_path) = args.dump_tokens_json {
        if let Some(parent) = dump_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let dump = TokenDump {
            model: model.display().to_string(),
            spec_mode: spec_mode.name().to_string(),
            prompt_tokens,
            generated_tokens: out.token_ids.clone(),
            text: full_text,
            ttft_ms: out.ttft_ms,
            prefill_tok_s: out.prefill_tok_s,
            decode_tok_s: out.decode_tok_s,
            eff_gb_s: out.decode_eff_gb_s,
            spec_accept_rate: out.spec_stats.accept_rate(),
            peak_rss_bytes: rss,
        };
        let file = std::fs::File::create(dump_path)?;
        serde_json::to_writer_pretty(file, &dump)?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_dump_serializes() {
        let dump = TokenDump {
            model: "test.gguf".to_string(),
            spec_mode: "auto".to_string(),
            prompt_tokens: vec![2, 10],
            generated_tokens: vec![20, 30, 106],
            text: "ok".to_string(),
            ttft_ms: 12.3,
            prefill_tok_s: 500.0,
            decode_tok_s: 120.0,
            eff_gb_s: 280.0,
            spec_accept_rate: 0.75,
            peak_rss_bytes: 1024,
        };
        let s = serde_json::to_string(&dump).unwrap();
        assert!(s.contains("prompt_tokens"));
    }
}
