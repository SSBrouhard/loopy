//! `loopy reference`: high-precision reference for Qwen4 greedy decoding.
//!
//! Runs the GGUF weights token by token. Every weight row is dequantized exactly to f32 and every
//! matvec dot product is accumulated in f64 (`--accum f64`, default); activations, KV cache,
//! attention softmax and the Gated DeltaNet state stay f32. No f16 staging and no int8
//! activations anywhere. For each prompt it records the greedy tokens and, per step, the top-k
//! logits and the top-1 minus top-2 margin. Optional `--compare` sequences (other engines' greedy
//! tokens) are scored against the reference: first divergence, the reference margin there, and
//! (with `--teacher-force`) per-step agreement when the reference is fed that engine's own tokens.
//!
//! Devices (`--device`):
//! - `cpu` (default): `CpuQwen4Model` in loopy-core. On the RTX 5090 box a full run takes 45 to
//!   70 minutes, mostly disk reads, because the weights do not stay in the page cache.
//! - `gpu`: `loopy_cuda::GpuQwen4Ref`, separate naive CUDA kernels in
//!   `crates/loopy-cuda/kernels/qwen4_ref_f64.cu` that share no code with the production kernels.
//!   The trunk weights are uploaded unchanged (about 21 GiB of VRAM) and dequantized on the fly.
//!   It repeats the CPU reference's arithmetic operation for operation: the same f64 dot-product
//!   order, the same f32 steps, no FMA contraction, and a port of glibc's expf. On
//!   Qwen4-35B-A3B-Q4_K_M its logits equal the CPU reference's bit for bit. A full four-prompt
//!   run takes about 4.5 minutes on the 5090 (0.06 s per token, prompt tokens included).
//!   `--accum f32` and `LOOPY_REF_KV_F16` are CPU-only.
//!
//! Both devices write the same JSON (plus a `device` field).
//!
//! Inkling 2 (`inkling2`, `inkling2_loop`) runs through `CpuInkling2Model` with the same prompt
//! handling and the same JSON schema (`kind` is `inkling2_high_precision_reference`). It is CPU
//! only and slow: one Inkling 2 Mini token is 48 layer visits and about 4.4 billion weight
//! multiplies plus a 200K-row LM head, all read from the mapped file. `--device gpu` is rejected.
//! When `--out` is left at its default the result goes to
//! `bench/results/inkling2_f32_reference.json`.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use clap::{Args, ValueEnum};
use loopy_core::{
    detect_architecture, set_ref_compute, CpuInkling2Model, CpuInkling2Snapshot, CpuInkling2State,
    CpuQwen4Model, CpuQwen4Snapshot, CpuQwen4State, ModelArch,
};
use loopy_gguf::{GgufFile, Tokenizer};
use serde_json::{json, Value};

use crate::bench::{load_prompts_file, prepare_prompts};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum RefDevice {
    Cpu,
    Gpu,
}

impl RefDevice {
    fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
        }
    }
}

#[derive(Debug, Args)]
pub struct ReferenceArgs {
    /// Qwen4 or Inkling 2 model name or GGUF path. Inkling 2 runs on the CPU only and is slow
    /// (48 layer visits per token).
    #[arg(short = 'm', long)]
    pub model: PathBuf,

    /// Prompt suite (same file and chat formatting as `loopy bench`). Inkling 2 models default
    /// to bench/prompts_inkling2.json when that file exists.
    #[arg(long, default_value = DEFAULT_QWEN4_PROMPTS)]
    pub prompts_json: PathBuf,

    /// Generated tokens per prompt (defaults to each prompt's max_tokens, else 128).
    #[arg(long)]
    pub max_tokens: Option<usize>,

    /// Comma-separated prompt ids to run (default: all).
    #[arg(long, value_delimiter = ',')]
    pub only: Vec<String>,

    /// Where to run: cpu (default) or gpu (CUDA f64 reference kernels, same arithmetic and the
    /// same output format; see the module docs). Inkling 2 supports cpu only.
    #[arg(long, value_enum, default_value = "cpu")]
    pub device: RefDevice,

    /// CPU worker threads (default: all cores). Ignored with --device gpu.
    #[arg(long)]
    pub threads: Option<usize>,

    /// Dot-product accumulation: f64 (default) or f32.
    #[arg(long, default_value = "f64")]
    pub accum: String,

    /// Number of top logits recorded per step.
    #[arg(long, default_value_t = 5)]
    pub topk: usize,

    /// Token sequences to score, as `label=path` (bench JSON with prompts[].token_ids) or
    /// `label=path#engine` (compare.py JSON, raw_rounds[0].prompts[engine]). Repeatable.
    #[arg(long)]
    pub compare: Vec<String>,

    /// Also feed each compared sequence's own tokens to the reference and count the steps where
    /// that engine picked the reference argmax.
    #[arg(long)]
    pub teacher_force: bool,

    /// Stop at end-of-generation tokens like the bench does (default: run all max tokens).
    #[arg(long)]
    pub stop_at_eog: bool,

    /// Output JSON path. Inkling 2 models default to bench/results/inkling2_f32_reference.json.
    #[arg(long, default_value = DEFAULT_QWEN4_OUT)]
    pub out: PathBuf,
}

const DEFAULT_QWEN4_PROMPTS: &str = "bench/prompts_qwen4.json";
const DEFAULT_INKLING2_PROMPTS: &str = "bench/prompts_inkling2.json";
const DEFAULT_QWEN4_OUT: &str = "bench/results/qwen4_f32_reference.json";
const DEFAULT_INKLING2_OUT: &str = "bench/results/inkling2_f32_reference.json";

fn load_json_lenient(path: &str) -> anyhow::Result<Value> {
    let raw = std::fs::read_to_string(path)?;
    let start = raw.find('{').unwrap_or(0);
    Ok(serde_json::from_str(&raw[start..])?)
}

/// Reads `prompt id -> token ids` from a bench JSON or a compare.py JSON (`path#engine`).
fn load_sequences(spec: &str) -> anyhow::Result<(String, BTreeMap<String, Vec<u32>>)> {
    let (label, rest) = spec
        .split_once('=')
        .ok_or_else(|| anyhow::anyhow!("--compare expects label=path[#engine], got {spec}"))?;
    let (path, engine) = match rest.split_once('#') {
        Some((p, e)) => (p, Some(e)),
        None => (rest, None),
    };
    let v = load_json_lenient(path)?;
    let rows: Vec<Value> = match engine {
        Some(e) => v["raw_rounds"][0]["prompts"][e]
            .as_array()
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("{path}: no raw_rounds[0].prompts[{e}]"))?,
        None => v["prompts"]
            .as_array()
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("{path}: no prompts[]"))?,
    };
    let mut out = BTreeMap::new();
    for r in rows {
        let id = r["id"].as_str().unwrap_or_default().to_string();
        let toks: Vec<u32> = r["token_ids"]
            .as_array()
            .map(|a| a.iter().filter_map(|t| t.as_u64().map(|x| x as u32)).collect())
            .unwrap_or_default();
        out.insert(id, toks);
    }
    Ok((label.to_string(), out))
}

/// Top-k (id, logit), sorted by logit descending, ties by lower id (matches greedy_argmax).
fn top_k(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    for (i, &v) in logits.iter().enumerate() {
        if best.len() < k || v > best[best.len() - 1].1 {
            let pos = best.partition_point(|&(_, b)| b >= v);
            best.insert(pos, (i as u32, v));
            if best.len() > k {
                best.pop();
            }
        }
    }
    best
}

fn rank_of(logits: &[f32], tok: u32) -> usize {
    let v = logits[tok as usize];
    logits.iter().filter(|&&x| x > v).count()
}

/// A reference model with one sequence state and one snapshot slot.
trait RefBackend {
    /// Starts a new, empty sequence.
    fn reset(&mut self) -> anyhow::Result<()>;
    /// Runs `tok` at position `pos` (must equal the current length). Returns the logits, or an
    /// empty vector when `want_logits` is false.
    fn forward(&mut self, tok: u32, pos: usize, want_logits: bool) -> anyhow::Result<Vec<f32>>;
    fn snapshot(&mut self) -> anyhow::Result<()>;
    fn restore(&mut self) -> anyhow::Result<()>;
}

struct CpuBackend {
    model: CpuQwen4Model,
    state: CpuQwen4State,
    snap: Option<CpuQwen4Snapshot>,
}

impl RefBackend for CpuBackend {
    fn reset(&mut self) -> anyhow::Result<()> {
        self.state = CpuQwen4State::new(self.model.config());
        Ok(())
    }

    fn forward(&mut self, tok: u32, pos: usize, want_logits: bool) -> anyhow::Result<Vec<f32>> {
        Ok(if want_logits {
            self.model.forward_token(tok, pos, &mut self.state)?.logits
        } else {
            self.model.forward_token_no_logits(tok, pos, &mut self.state)?;
            Vec::new()
        })
    }

    fn snapshot(&mut self) -> anyhow::Result<()> {
        self.snap = Some(self.state.snapshot());
        Ok(())
    }

    fn restore(&mut self) -> anyhow::Result<()> {
        let snap = self
            .snap
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("restore without snapshot"))?;
        self.state.restore(snap);
        Ok(())
    }
}

struct CpuInkling2Backend {
    model: CpuInkling2Model,
    state: CpuInkling2State,
    snap: Option<CpuInkling2Snapshot>,
}

impl RefBackend for CpuInkling2Backend {
    fn reset(&mut self) -> anyhow::Result<()> {
        self.state.reset();
        Ok(())
    }

    fn forward(&mut self, tok: u32, pos: usize, want_logits: bool) -> anyhow::Result<Vec<f32>> {
        Ok(if want_logits {
            self.model.forward_token(tok, pos, &mut self.state)?.logits
        } else {
            self.model.forward_token_no_logits(tok, pos, &mut self.state)?;
            Vec::new()
        })
    }

    fn snapshot(&mut self) -> anyhow::Result<()> {
        self.snap = Some(self.state.snapshot());
        Ok(())
    }

    fn restore(&mut self) -> anyhow::Result<()> {
        let snap = self
            .snap
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("restore without snapshot"))?;
        self.state.restore(snap);
        Ok(())
    }
}

#[cfg(not(target_os = "macos"))]
struct GpuBackend(loopy_cuda::GpuQwen4Ref);

#[cfg(not(target_os = "macos"))]
impl RefBackend for GpuBackend {
    fn reset(&mut self) -> anyhow::Result<()> {
        Ok(self.0.reset()?)
    }

    fn forward(&mut self, tok: u32, pos: usize, want_logits: bool) -> anyhow::Result<Vec<f32>> {
        anyhow::ensure!(
            pos == self.0.seq_len(),
            "gpu reference expects pos == seq_len ({}), got {pos}",
            self.0.seq_len()
        );
        Ok(self.0.forward(tok, want_logits)?)
    }

    fn snapshot(&mut self) -> anyhow::Result<()> {
        Ok(self.0.snapshot()?)
    }

    fn restore(&mut self) -> anyhow::Result<()> {
        Ok(self.0.restore()?)
    }
}

#[cfg(not(target_os = "macos"))]
fn gpu_backend(gguf: Arc<GgufFile>, max_ctx: usize) -> anyhow::Result<Box<dyn RefBackend>> {
    let t0 = Instant::now();
    let m = loopy_cuda::GpuQwen4Ref::new(gguf, max_ctx, true)?;
    let (up_s, bytes) = m.upload_stats();
    eprintln!(
        "[ref] gpu reference ready: {:.2} GiB of weights uploaded in {up_s:.1}s, setup {:.1}s, max context {max_ctx}",
        bytes as f64 / (1u64 << 30) as f64,
        t0.elapsed().as_secs_f64()
    );
    Ok(Box::new(GpuBackend(m)))
}

#[cfg(target_os = "macos")]
fn gpu_backend(_gguf: Arc<GgufFile>, _max_ctx: usize) -> anyhow::Result<Box<dyn RefBackend>> {
    anyhow::bail!("--device gpu needs the CUDA build (not available on macOS)")
}

pub fn execute(mut args: ReferenceArgs) -> anyhow::Result<()> {
    let t_start = Instant::now();
    let threads = args.threads.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    });
    let f64_accum = match args.accum.as_str() {
        "f64" => true,
        "f32" => false,
        other => anyhow::bail!("--accum must be f64 or f32, got {other}"),
    };
    if args.device == RefDevice::Gpu {
        anyhow::ensure!(f64_accum, "--device gpu supports only --accum f64");
        anyhow::ensure!(
            std::env::var("LOOPY_REF_KV_F16").map_or(true, |v| v != "1"),
            "LOOPY_REF_KV_F16 is a CPU-only diagnostic"
        );
    }
    args.model = crate::models::resolve_model_arg(&args.model)?;
    let gguf = Arc::new(GgufFile::open(&args.model)?);
    let arch = detect_architecture(&gguf)?;
    match arch {
        ModelArch::Qwen4 => {}
        ModelArch::Inkling2 => {
            anyhow::ensure!(
                args.device == RefDevice::Cpu,
                "the Inkling 2 reference runs on the CPU only (no --device gpu yet)"
            );
            if args.out == std::path::Path::new(DEFAULT_QWEN4_OUT) {
                args.out = PathBuf::from(DEFAULT_INKLING2_OUT);
            }
            if args.prompts_json == std::path::Path::new(DEFAULT_QWEN4_PROMPTS)
                && std::path::Path::new(DEFAULT_INKLING2_PROMPTS).exists()
            {
                args.prompts_json = PathBuf::from(DEFAULT_INKLING2_PROMPTS);
            }
        }
        ModelArch::Gemma4 => {
            anyhow::bail!("loopy reference supports Qwen4 and Inkling 2 models, not Gemma")
        }
        ModelArch::Glimmer => {
            anyhow::bail!(
                "loopy reference does not cover Muse Glimmer yet; its CPU reference is loopy_core::CpuGlimmerModel"
            )
        }
    }
    // Process-wide switch, set only after the arguments have been accepted.
    set_ref_compute(threads, f64_accum);
    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    let eog: Vec<u32> = tokenizer.eog_token_ids().to_vec();

    let entries = load_prompts_file(&args.prompts_json)?;
    let prepared = prepare_prompts(arch, &tokenizer, &entries)?;
    let prepared: Vec<_> = prepared
        .into_iter()
        .filter(|p| args.only.is_empty() || args.only.contains(&p.entry.id))
        .collect();
    let mut compares = Vec::new();
    for c in &args.compare {
        compares.push(load_sequences(c)?);
    }

    let mut backend: Box<dyn RefBackend> = match args.device {
        RefDevice::Cpu if arch == ModelArch::Inkling2 => {
            let model = CpuInkling2Model::from_gguf(Arc::clone(&gguf))?;
            let state = model.new_state();
            eprintln!(
                "[ref] Inkling 2 CPU reference: {} layer visits per token, expect seconds per token",
                model.config().n_visits()
            );
            Box::new(CpuInkling2Backend {
                model,
                state,
                snap: None,
            })
        }
        RefDevice::Cpu => {
            let model = CpuQwen4Model::from_gguf(Arc::clone(&gguf))?;
            let state = CpuQwen4State::new(model.config());
            Box::new(CpuBackend {
                model,
                state,
                snap: None,
            })
        }
        RefDevice::Gpu => {
            let max_ctx = prepared
                .iter()
                .map(|p| p.tokens.len() + args.max_tokens.or(p.entry.max_tokens).unwrap_or(128))
                .max()
                .unwrap_or(1);
            gpu_backend(Arc::clone(&gguf), max_ctx)?
        }
    };
    let dev_desc = match args.device {
        RefDevice::Cpu => format!("cpu, {threads} threads"),
        RefDevice::Gpu => "gpu".to_string(),
    };

    let mut prompts_out = serde_json::Map::new();
    for p in prepared {
        let id = p.entry.id.clone();
        let max_tokens = args.max_tokens.or(p.entry.max_tokens).unwrap_or(128);
        let n_prompt = p.tokens.len();
        eprintln!("[ref] {id}: {n_prompt} prompt tokens, {max_tokens} greedy steps, {dev_desc}, accum {}", args.accum);

        // Prefill token by token (LM head only on the last prompt token).
        let t0 = Instant::now();
        backend.reset()?;
        for (pos, &tok) in p.tokens[..n_prompt - 1].iter().enumerate() {
            backend.forward(tok, pos, false)?;
            if pos % 256 == 255 {
                eprintln!("[ref] {id}: prefill {}/{n_prompt} ({:.1}s)", pos + 1, t0.elapsed().as_secs_f64());
            }
        }
        backend.snapshot()?;
        let first_logits = backend.forward(p.tokens[n_prompt - 1], n_prompt - 1, true)?;
        let prefill_s = t0.elapsed().as_secs_f64();

        // Free-running greedy decode.
        let t1 = Instant::now();
        let mut logits = first_logits;
        let mut tokens: Vec<u32> = Vec::with_capacity(max_tokens);
        let mut steps = Vec::with_capacity(max_tokens);
        let mut margins = Vec::with_capacity(max_tokens);
        let mut stop = "length";
        for step in 0..max_tokens {
            let top = top_k(&logits, args.topk.max(2));
            let tok = top[0].0;
            let margin = top[0].1 - top[1].1;
            let mut cand = serde_json::Map::new();
            for (label, seqs) in &compares {
                if let Some(t) = seqs.get(&id).and_then(|s| s.get(step)) {
                    cand.insert(label.clone(), json!([t, logits[*t as usize]]));
                }
            }
            steps.push(json!({
                "top": top.iter().map(|&(i, v)| json!([i, v])).collect::<Vec<_>>(),
                "margin": margin,
                "cand": cand,
            }));
            margins.push(margin);
            tokens.push(tok);
            if args.stop_at_eog && eog.contains(&tok) {
                stop = "eog";
                break;
            }
            if step + 1 < max_tokens {
                logits = backend.forward(tok, n_prompt + step, true)?;
            }
        }
        let decode_s = t1.elapsed().as_secs_f64();
        eprintln!(
            "[ref] {id}: prefill {prefill_s:.1}s, decode {decode_s:.1}s ({:.2}s/tok)",
            decode_s / tokens.len().max(1) as f64
        );

        let (min_i, min_m) = margins
            .iter()
            .copied()
            .enumerate()
            .fold((0usize, f32::INFINITY), |a, (i, m)| if m < a.1 { (i, m) } else { a });

        // Compare sequences against the reference.
        let t2 = Instant::now();
        let mut cmp_out = serde_json::Map::new();
        for (label, seqs) in &compares {
            let Some(other) = seqs.get(&id) else { continue };
            let div = tokens
                .iter()
                .zip(other.iter())
                .position(|(a, b)| a != b);
            let mut entry = serde_json::Map::new();
            entry.insert("first_divergence".into(), json!(div));
            entry.insert("compared".into(), json!(tokens.len().min(other.len())));
            if let Some(k) = div {
                let s = &steps[k];
                let other_logit = s["cand"][label][1].as_f64().unwrap_or(f64::NAN);
                let ref_logit = s["top"][0][1].as_f64().unwrap_or(f64::NAN);
                entry.insert("ref_token".into(), json!(tokens[k]));
                entry.insert("other_token".into(), json!(other[k]));
                entry.insert("ref_margin".into(), json!(margins[k]));
                entry.insert("ref_gap_to_other".into(), json!(ref_logit - other_logit));
            }
            if args.teacher_force {
                backend.restore()?;
                let mut lg = backend.forward(p.tokens[n_prompt - 1], n_prompt - 1, true)?;
                let n = other.len().min(max_tokens);
                let mut agree = 0usize;
                let mut dis = Vec::new();
                for (i, &t) in other.iter().enumerate().take(n) {
                    let am = top_k(&lg, 2);
                    if am[0].0 == t {
                        agree += 1;
                    } else {
                        dis.push(json!({
                            "step": i,
                            "token": t,
                            "ref_token": am[0].0,
                            "gap": am[0].1 - lg[t as usize],
                            "rank": rank_of(&lg, t),
                        }));
                    }
                    if i + 1 < n {
                        lg = backend.forward(t, n_prompt + i, true)?;
                    }
                }
                eprintln!("[ref] {id}: teacher-forced {label}: {agree}/{n} steps agree with the reference argmax");
                entry.insert(
                    "teacher_forced".into(),
                    json!({"steps": n, "agree": agree, "disagreements": dis}),
                );
            }
            cmp_out.insert(label.clone(), Value::Object(entry));
        }
        let compare_s = t2.elapsed().as_secs_f64();
        if args.teacher_force && !compares.is_empty() {
            eprintln!("[ref] {id}: teacher forcing {compare_s:.1}s");
        }

        let text = tokenizer.decode(&tokens, true).unwrap_or_default();
        prompts_out.insert(
            id.clone(),
            json!({
                "prompt_tokens": n_prompt,
                "prompt_token_ids": p.tokens,
                "token_ids": tokens,
                "text": text,
                "stop": stop,
                "min_margin": min_m,
                "min_margin_step": min_i,
                "near_ties_lt_0_1": margins.iter().filter(|&&m| m < 0.1).count(),
                "near_ties_lt_0_5": margins.iter().filter(|&&m| m < 0.5).count(),
                "prefill_s": prefill_s,
                "decode_s": decode_s,
                "compare_s": compare_s,
                "steps": steps,
                "compare": cmp_out,
            }),
        );
        // Write after every prompt so a long run keeps partial results.
        write_out(&args, arch, threads, t_start.elapsed().as_secs_f64(), &prompts_out)?;
    }
    let wall_s = t_start.elapsed().as_secs_f64();
    write_out(&args, arch, threads, wall_s, &prompts_out)?;
    eprintln!("[ref] wrote {} (wall time {wall_s:.1}s)", args.out.display());
    Ok(())
}

fn write_out(
    args: &ReferenceArgs,
    arch: ModelArch,
    threads: usize,
    wall_s: f64,
    prompts: &serde_json::Map<String, Value>,
) -> anyhow::Result<()> {
    let method = match args.device {
        RefDevice::Cpu if arch == ModelArch::Inkling2 => format!(
            "CpuInkling2Model token by token; weights dequantized exactly to f32; matvec dot products accumulated in {}; f32 activations, f32 KV cache, f32 short-conv state, f32 attention softmax with relative bias and zero sink; .scale tensors applied, .input_scale ignored; greedy argmax with ties to the lower id",
            args.accum
        ),
        RefDevice::Cpu => format!(
            "CpuQwen4Model token by token; weights dequantized exactly to f32; matvec dot products accumulated in {}; f32 activations, f32 KV cache, f32 attention softmax, f32 Gated DeltaNet state; greedy argmax with ties to the lower id",
            args.accum
        ),
        RefDevice::Gpu => "GpuQwen4Ref (CUDA f64 reference kernels) token by token, repeating CpuQwen4Model's arithmetic: weights dequantized exactly to f32; matvec dot products accumulated in f64 in the CPU order; f32 activations, f32 KV cache, f32 attention softmax, f32 Gated DeltaNet state; greedy argmax with ties to the lower id".to_string(),
    };
    let out = json!({
        "schema_version": 1,
        "kind": if arch == ModelArch::Inkling2 {
            "inkling2_high_precision_reference"
        } else {
            "qwen4_high_precision_reference"
        },
        "model": args.model.display().to_string(),
        "prompts_json": args.prompts_json.display().to_string(),
        "method": method,
        "device": args.device.name(),
        "accum": args.accum,
        "threads": if args.device == RefDevice::Cpu { json!(threads) } else { Value::Null },
        "wall_s": wall_s,
        "prompts": prompts,
    });
    if let Some(dir) = args.out.parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir)?;
        }
    }
    std::fs::write(&args.out, serde_json::to_string(&out)?)?;
    Ok(())
}

/// Scores `loopy bench` greedy outputs against a reference JSON written by `loopy reference`.
///
/// Per prompt it reports the first step where the engine leaves the reference's tokens, the
/// reference's top-1 minus top-2 margin there, and how far the engine's token sits below the
/// reference token in reference logits. A divergence with margin under `near_tie` is flagged:
/// the reference barely prefers its own token at that step, so fp16 rounding alone can flip it.
pub(crate) fn bench_reference_parity(
    path: &std::path::Path,
    near_tie: f32,
    prompts: &[crate::bench::PromptBenchResult],
) -> anyhow::Result<Value> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| anyhow::anyhow!("reading reference {}: {e}", path.display()))?;
    let reference: Value = serde_json::from_str(&text)?;
    let ref_prompts = reference.get("prompts").cloned().unwrap_or(Value::Null);
    let near = near_tie as f64;
    let mut rows = Vec::new();
    for p in prompts {
        let Some(rp) = ref_prompts.get(&p.id) else {
            rows.push(json!({"id": p.id, "status": "no_ref"}));
            continue;
        };
        let ids = |v: Option<&Value>| -> Vec<u32> {
            v.and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_u64).map(|x| x as u32).collect())
                .unwrap_or_default()
        };
        let ref_prompt_ids = ids(rp.get("prompt_token_ids"));
        if !ref_prompt_ids.is_empty() && ref_prompt_ids != p.prompt_token_ids {
            rows.push(json!({"id": p.id, "status": "prompt_mismatch"}));
            continue;
        }
        let ref_ids = ids(rp.get("token_ids"));
        let steps = rp.get("steps").and_then(Value::as_array).cloned().unwrap_or_default();
        let margin_at = |i: usize| -> f64 {
            steps.get(i).and_then(|s| s.get("margin")).and_then(Value::as_f64).unwrap_or(f64::NAN)
        };
        let ref_near_ties = (0..steps.len()).filter(|&i| margin_at(i) < near).count();
        let n_cmp = ref_ids.len().min(p.token_ids.len());
        let div = (0..n_cmp).find(|&i| ref_ids[i] != p.token_ids[i]);
        let mut row = json!({
            "id": p.id,
            "compared": n_cmp,
            "ref_len": ref_ids.len(),
            "ref_min_margin": rp.get("min_margin").cloned().unwrap_or(Value::Null),
            "ref_near_ties": ref_near_ties,
        });
        match div {
            None => {
                row["status"] = json!(if p.token_ids.len() >= ref_ids.len() { "match" } else { "short" });
            }
            Some(d) => {
                let got = p.token_ids[d];
                let top = steps
                    .get(d)
                    .and_then(|s| s.get("top"))
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                let logit = |e: &Value| e.get(1).and_then(Value::as_f64);
                let top0 = top.first().and_then(logit);
                let gap = top
                    .iter()
                    .find(|e| e.get(0).and_then(Value::as_u64) == Some(got as u64))
                    .and_then(|e| Some(top0? - logit(e)?));
                let margin = margin_at(d);
                row["status"] = json!("diff");
                row["first_divergence"] = json!(d);
                row["ref_token"] = json!(ref_ids[d]);
                row["got_token"] = json!(got);
                row["ref_margin"] = json!(margin);
                row["ref_gap"] = json!(gap);
                row["near_tie"] = json!(margin < near);
            }
        }
        rows.push(row);
    }
    Ok(json!({
        "path": path.display().to_string(),
        "near_tie": near_tie,
        "prompts": rows,
    }))
}

pub(crate) fn print_reference_parity(v: &Value) {
    let near = v.get("near_tie").and_then(Value::as_f64).unwrap_or(0.0);
    println!(
        "\nReference parity ({}; near-tie means reference margin < {near:.2} logits):",
        v.get("path").and_then(Value::as_str).unwrap_or("?")
    );
    let empty = Vec::new();
    for r in v.get("prompts").and_then(Value::as_array).unwrap_or(&empty) {
        let id = r.get("id").and_then(Value::as_str).unwrap_or("?");
        let f = |k: &str| r.get(k).and_then(Value::as_f64).unwrap_or(f64::NAN);
        let u = |k: &str| r.get(k).and_then(Value::as_u64).unwrap_or(0);
        let line = match r.get("status").and_then(Value::as_str).unwrap_or("?") {
            "match" => format!(
                "MATCH {}/{} (reference min margin {:.3}, {} near-ties)",
                u("compared"),
                u("ref_len"),
                f("ref_min_margin"),
                u("ref_near_ties")
            ),
            "diff" => {
                let gap = r
                    .get("ref_gap")
                    .and_then(Value::as_f64)
                    .map(|g| format!("{g:.3} below"))
                    .unwrap_or_else(|| "outside the reference top-k".to_string());
                let tie = if r.get("near_tie").and_then(Value::as_bool) == Some(true) {
                    "near-tie"
                } else {
                    "NOT a near-tie"
                };
                format!(
                    "DIFF @{}: got {} vs reference {}, reference margin {:.3} ({tie}), got token {gap}",
                    u("first_divergence"),
                    u("got_token"),
                    u("ref_token"),
                    f("ref_margin")
                )
            }
            other => other.to_uppercase(),
        };
        println!("  {id:<15} {line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use loopy_gguf::{build_mini_inkling2_gguf, MiniInkling2Spec};

    /// Runs the Inkling 2 CPU reference end to end on a synthetic model and checks the JSON
    /// against a direct greedy decode, then teacher-forces the reference's own tokens.
    #[test]
    fn inkling2_cpu_reference_end_to_end() {
        let dir = std::env::temp_dir().join(format!("loopy_ref_inkling2_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let model_path = dir.join("mini_inkling2.gguf");
        std::fs::write(&model_path, build_mini_inkling2_gguf(&MiniInkling2Spec::default())).unwrap();
        let prompts_path = dir.join("prompts.json");
        std::fs::write(
            &prompts_path,
            r#"{"prompts":[{"id":"p1","prompt":"hello world, the world","chat_template":false,"max_tokens":5}]}"#,
        )
        .unwrap();
        let out_path = dir.join("ref.json");

        let args = |compare: Vec<String>, out: &std::path::Path| ReferenceArgs {
            model: model_path.clone(),
            prompts_json: prompts_path.clone(),
            max_tokens: None,
            only: Vec::new(),
            device: RefDevice::Cpu,
            threads: Some(1),
            accum: "f32".to_string(),
            topk: 3,
            compare,
            teacher_force: true,
            stop_at_eog: false,
            out: out.to_path_buf(),
        };
        execute(args(Vec::new(), &out_path)).unwrap();
        let v: Value = serde_json::from_str(&std::fs::read_to_string(&out_path).unwrap()).unwrap();
        assert_eq!(v["kind"], "inkling2_high_precision_reference");
        assert_eq!(v["device"], "cpu");
        let p = &v["prompts"]["p1"];
        let ids = |x: &Value| -> Vec<u32> {
            x.as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect()
        };
        let prompt_ids = ids(&p["prompt_token_ids"]);
        let tokens = ids(&p["token_ids"]);
        assert!(prompt_ids.len() >= 2);
        assert_eq!(tokens.len(), 5);
        assert_eq!(p["steps"].as_array().unwrap().len(), 5);
        assert_eq!(p["steps"][0]["top"].as_array().unwrap().len(), 3);

        let gguf = Arc::new(GgufFile::open(&model_path).unwrap());
        let model = CpuInkling2Model::from_gguf(gguf).unwrap();
        let mut state = model.new_state();
        let direct = model.generate_greedy(&prompt_ids, 5, &[], &mut state).unwrap();
        assert_eq!(tokens, direct);

        // Score the reference's own tokens: no divergence and full teacher-forced agreement.
        let cmp_path = dir.join("self.json");
        std::fs::write(
            &cmp_path,
            serde_json::to_string(&json!({"prompts": [{"id": "p1", "token_ids": tokens}]})).unwrap(),
        )
        .unwrap();
        let out2 = dir.join("ref2.json");
        execute(args(vec![format!("self={}", cmp_path.display())], &out2)).unwrap();
        let v2: Value = serde_json::from_str(&std::fs::read_to_string(&out2).unwrap()).unwrap();
        let c = &v2["prompts"]["p1"]["compare"]["self"];
        assert!(c["first_divergence"].is_null());
        assert_eq!(c["teacher_forced"]["agree"], 5);
        assert_eq!(c["teacher_forced"]["steps"], 5);

        // The GPU device is rejected for Inkling 2.
        let mut gpu = args(Vec::new(), &out_path);
        gpu.device = RefDevice::Gpu;
        gpu.accum = "f64".to_string();
        gpu.threads = Some(1);
        let err = execute(gpu).unwrap_err().to_string();
        assert!(err.contains("CPU only"), "{err}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
