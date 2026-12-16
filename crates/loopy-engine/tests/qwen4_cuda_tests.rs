#![cfg(not(target_os = "macos"))]

use std::path::PathBuf;
use std::sync::Arc;

use loopy_core::{greedy_argmax, CpuQwen4Model, CpuQwen4State, SamplingParams};
use loopy_engine::{
    generate_qwen4_dflash2, warmup_qwen4_dflash2, BatchEngineConfig, BatchQwen4Engine,
    CudaQwen4DFlash2Drafter, CudaQwen4Engine, Device, EngineConfig, GenerateConfig,
    Q4DFlashOptions, Q4DFlashRunStats, Qwen4Weights, SamplingMode, SpecMode,
    UnifiedMtpStepResult,
};
use loopy_gguf::{
    build_mini_qwen4_gguf, format_qwen4_chat, ChatMessage, GgufFile, MiniQwen4Spec, Tokenizer,
};

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn test_cuda_synthetic_qwen4_cpu_ref_parity_and_spec_modes() {
    let spec = MiniQwen4Spec::default();
    let bytes = build_mini_qwen4_gguf(&spec);
    let gguf = Arc::new(GgufFile::from_bytes(bytes).expect("parse synthetic qwen4 gguf"));

    let cpu_model = CpuQwen4Model::from_gguf(Arc::clone(&gguf)).expect("cpu qwen4 model");
    let device = Device::system_default().expect("cuda device");
    let weights =
        Arc::new(Qwen4Weights::load_from_gguf_file(device, Arc::clone(&gguf)).expect("load weights"));
    assert!(weights.has_mtp(), "MiniQwen4Spec must include built-in MTP");

    let mut engine = CudaQwen4Engine::new(Arc::clone(&weights), EngineConfig::default())
        .expect("cuda qwen4 engine");
    engine.warmup().expect("warmup");

    // 1. 16-token prompt crosses `indexer_top_k + kpool - 1 = 11` (tests BOTH dense and sparse QSA!).
    let prompt: Vec<u32> = (0..16).map(|i| ((i * 7 + 3) % (spec.vocab_size - 8)) as u32).collect();

    let mut cpu_state = CpuQwen4State::new(cpu_model.config());
    let cpu_outs = cpu_model
        .forward_tokens(&prompt, 0, &mut cpu_state)
        .expect("cpu prefill");
    let cpu_last = cpu_outs.last().unwrap();

    let gpu_pf = engine
        .prefill(&prompt, SamplingMode::Logits)
        .expect("gpu prefill");
    let gpu_logits = gpu_pf.logits.as_ref().expect("prefill logits");
    let pf_diff = max_abs_diff(&cpu_last.logits, gpu_logits);
    assert!(
        pf_diff < 5e-2,
        "prefill logits max_abs_diff too large: {pf_diff}"
    );
    assert_eq!(
        greedy_argmax(&cpu_last.logits),
        gpu_pf.next_token_id,
        "prefill greedy token mismatch"
    );

    // 2. Step-by-step decode parity vs CPU across 6 sparse-QSA decode steps (positions 16..22).
    let mut cur_tok = gpu_pf.next_token_id;
    for step in 0..6 {
        let pos = prompt.len() + step;
        let cpu_step = cpu_model
            .forward_token(cur_tok, pos, &mut cpu_state)
            .expect("cpu decode");
        let gpu_step = engine
            .forward_window(&[cur_tok], SamplingMode::Logits)
            .expect("gpu decode");
        let step_logits = gpu_step.logits.as_ref().expect("step logits");
        let diff = max_abs_diff(&cpu_step.logits, step_logits);
        assert!(
            diff < 5e-2,
            "decode step {step} (pos={pos}) max_abs_diff too large: {diff}"
        );
        assert_eq!(
            greedy_argmax(&cpu_step.logits),
            gpu_step.token_ids[0],
            "decode step {step} greedy mismatch"
        );
        cur_tok = gpu_step.token_ids[0];
    }

    // 3. Built-in MTP (`blk.4`) 2-step parity vs CpuQwen4Model::forward_mtp_step at pos=0,1.
    let mut cpu_mtp_state = CpuQwen4State::new(cpu_model.config());
    engine.reset().expect("reset before mtp check");
    let seed_h = cpu_last.h_nextn.clone();
    let tok0 = greedy_argmax(&cpu_last.logits);

    let cpu_m0 = cpu_model
        .forward_mtp_step(tok0, 0, &seed_h, &mut cpu_mtp_state)
        .expect("cpu mtp 0");
    let (gpu_m0_logits, gpu_m0_h) = engine
        .forward_mtp_step_logits(tok0, 0, &seed_h)
        .expect("gpu mtp 0");
    assert!(
        max_abs_diff(&cpu_m0.logits, &gpu_m0_logits) < 5e-2,
        "mtp step 0 logits mismatch"
    );
    assert!(
        max_abs_diff(&cpu_m0.h_nextn, &gpu_m0_h) < 5e-2,
        "mtp step 0 h_nextn mismatch"
    );
    let draft0 = greedy_argmax(&cpu_m0.logits);
    assert_eq!(draft0, greedy_argmax(&gpu_m0_logits));

    let cpu_m1 = cpu_model
        .forward_mtp_step(draft0, 1, &cpu_m0.h_nextn, &mut cpu_mtp_state)
        .expect("cpu mtp 1");
    let (gpu_m1_logits, gpu_m1_h) = engine
        .forward_mtp_step_logits(draft0, 1, &gpu_m0_h)
        .expect("gpu mtp 1");
    assert!(
        max_abs_diff(&cpu_m1.logits, &gpu_m1_logits) < 5e-2,
        "mtp step 1 logits mismatch"
    );
    assert!(
        max_abs_diff(&cpu_m1.h_nextn, &gpu_m1_h) < 5e-2,
        "mtp step 1 h_nextn mismatch"
    );
    assert_eq!(greedy_argmax(&cpu_m1.logits), greedy_argmax(&gpu_m1_logits));

    // 4. Speculative mode exact greedy parity: Off == Suffix == Mtp(3) == Auto!
    let run_mode = |eng: &mut CudaQwen4Engine, mode: SpecMode| -> Vec<u32> {
        let cfg = GenerateConfig {
            max_tokens: 24,
            sampling: SamplingParams::greedy(),
            spec_mode: mode,
            auto_mtp_draft_len: 3,
            ..GenerateConfig::default()
        };
        eng.generate_with_callback(&prompt, &cfg, |_| true)
            .expect("generate")
            .token_ids
    };

    let toks_off = run_mode(&mut engine, SpecMode::Off);
    let toks_suffix = run_mode(&mut engine, SpecMode::Suffix);
    let toks_mtp = run_mode(&mut engine, SpecMode::Mtp { draft_len: 3 });
    let toks_auto = run_mode(&mut engine, SpecMode::Auto);

    assert_eq!(toks_off.len(), 24);
    assert_eq!(toks_off, toks_suffix, "Suffix must match Off bit-for-bit");
    assert_eq!(toks_off, toks_mtp, "Mtp(3) must match Off bit-for-bit");
    assert_eq!(toks_off, toks_auto, "Auto must match Off bit-for-bit");

    // 5. BatchQwen4Engine Batch-4 & Batch-8 parity vs single-stream Off (including sparse QSA!).
    let batch_prompts: Vec<Vec<u32>> = (0..8)
        .map(|s| {
            let len = 6 + (s % 4) * 4; // lengths 6, 10, 14, 18 (mix of dense and sparse!)
            (0..len)
                .map(|i| ((i * 5 + s * 13 + 1) % (spec.vocab_size - 8)) as u32)
                .collect()
        })
        .collect();

    let mut single_refs = Vec::with_capacity(batch_prompts.len());
    for p in &batch_prompts {
        let cfg = GenerateConfig {
            max_tokens: 16,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Off,
            ..GenerateConfig::default()
        };
        single_refs.push(
            engine
                .generate_with_callback(p, &cfg, |_| true)
                .expect("single ref")
                .token_ids,
        );
    }

    let mut batch_engine = BatchQwen4Engine::from_weights(
        Arc::clone(&weights),
        BatchEngineConfig {
            max_batch: 8,
            initial_full_kv_capacity: 128,
            ..BatchEngineConfig::default()
        },
    )
    .expect("batch qwen4 engine");

    for &b in &[4usize, 8usize] {
        let slices: Vec<&[u32]> = batch_prompts[..b].iter().map(Vec::as_slice).collect();
        let stats = batch_engine
            .generate_batch_greedy(&slices, 16, None, &[], 64)
            .expect("batch generate");
        assert_eq!(stats.streams.len(), b);
        for (i, st) in stats.streams.iter().enumerate() {
            assert_eq!(
                st.generated, single_refs[i],
                "Batch-{b} stream {i} mismatch vs single-stream Off"
            );
        }
    }
}

#[test]
fn test_cuda_synthetic_qwen4_wide_verify_ntok_and_rollback() {
    // Wide synthetic model with `hc_dim = 4096` (`4 * 4096 = 16384 > QWEN4_SMEM_MAX_FLOATS`)
    // and `ssm_state_size = 128` (`qwen4_gdn_recurrence_k128_kernel`) to catch tail-tile SMEM
    // bugs (`n_tok = 5, 6, 7`) and GDN/PLE state-only replay bugs under partial acceptance.
    let spec = MiniQwen4Spec {
        n_trunk_layers: 2,
        nextn_predict_layers: 1,
        is_recurrent: vec![true, false, false],
        compress_ratios: vec![0, 4, 4],
        full_attention_interval: 2,
        hidden_size: 1024,
        hc_count: 4,
        hc_low_rank: 32,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 64,
        rope_dim: 32,
        ssm_state_size: 128,
        ssm_group_count: 2,
        ssm_time_step_rank: 4,
        n_experts: 4,
        n_experts_used: 2,
        expert_ff: 256,
        shared_expert_ff: 64,
        indexer_n_heads: 2,
        indexer_head_dim: 32,
        indexer_top_k: 8,
        ple_layers: vec![1],
        ple_head_dim: 64,
        vocab_size: 288,
        ..MiniQwen4Spec::default()
    };
    let bytes = build_mini_qwen4_gguf(&spec);
    let gguf = Arc::new(GgufFile::from_bytes(bytes).expect("parse wide synthetic qwen4 gguf"));
    let device = Device::system_default().expect("cuda device");
    let weights = Arc::new(
        Qwen4Weights::load_from_gguf_file(device, Arc::clone(&gguf)).expect("load wide weights"),
    );

    let mut engine =
        CudaQwen4Engine::new(Arc::clone(&weights), EngineConfig::default()).expect("wide engine");
    engine.warmup().expect("warmup");

    // Prompt length 10 sits right below `dense_limit = 11`, so drafting 4-5 tokens crosses the
    // dense -> sparse QSA boundary inside a single `draft_mtp_greedy` chain!
    let prompt: Vec<u32> = (0..10).map(|i| ((i * 11 + 5) % (spec.vocab_size - 8)) as u32).collect();

    let run_mode = |eng: &mut CudaQwen4Engine, mode: SpecMode| -> Vec<u32> {
        let cfg = GenerateConfig {
            max_tokens: 18,
            sampling: SamplingParams::greedy(),
            spec_mode: mode,
            auto_mtp_draft_len: 4,
            ..GenerateConfig::default()
        };
        eng.generate_with_callback(&prompt, &cfg, |_| true)
            .expect("generate")
            .token_ids
    };

    let toks_off = run_mode(&mut engine, SpecMode::Off);
    let toks_suffix = run_mode(&mut engine, SpecMode::Suffix);
    let toks_mtp4 = run_mode(&mut engine, SpecMode::Mtp { draft_len: 4 });
    let toks_mtp5 = run_mode(&mut engine, SpecMode::Mtp { draft_len: 5 });
    let toks_auto = run_mode(&mut engine, SpecMode::Auto);

    assert_eq!(toks_off.len(), 18);
    assert_eq!(toks_off, toks_suffix, "Wide Suffix != Off");
    assert_eq!(toks_off, toks_mtp4, "Wide Mtp(4) != Off");
    assert_eq!(toks_off, toks_mtp5, "Wide Mtp(5) != Off");
    assert_eq!(toks_off, toks_auto, "Wide Auto != Off");

    // Direct verify + partial rollback sweep over `n_verify in {2, 3, 5, 6, 7}` (covers `tc = 1, 2, 3`).
    let pf = engine
        .prefill(&prompt, SamplingMode::Greedy)
        .expect("prefill for direct verify");
    assert_eq!(pf.next_token_id, toks_off[0]);
    let mut emitted = vec![pf.next_token_id];
    let mut cur = pf.next_token_id;
    for &(n_verify, keep_cap) in &[(5usize, 2usize), (6, 1), (7, 3), (3, 2), (2, 1)] {
        let verify_start = engine.seq_len();
        let mut window = Vec::with_capacity(n_verify);
        window.push(cur);
        for d in 1..n_verify {
            // Mix real next token (for first `keep_cap - 1` drafts) and bogus token to force rollback.
            let tok = if d < keep_cap && emitted.len() + d - 1 < toks_off.len() {
                toks_off[emitted.len() + d - 1]
            } else {
                ((cur as usize + d * 17 + 3) % (spec.vocab_size - 8)) as u32
            };
            window.push(tok);
        }
        let vout = engine
            .forward_verify_with_replay(&window, SamplingMode::Greedy)
            .expect("forward_verify_with_replay");
        let mut accepted = 0usize;
        for i in 0..(n_verify - 1) {
            if vout.token_ids[i] == window[i + 1] {
                accepted += 1;
            } else {
                break;
            }
        }
        let bonus = vout.token_ids[accepted];
        let n_keep = accepted + 1;
        engine
            .commit_verify_replay(verify_start, n_verify, n_keep, &window[1..=accepted], false)
            .expect("commit_verify_replay");
        for &t in &window[1..=accepted] {
            emitted.push(t);
        }
        emitted.push(bonus);
        cur = bonus;
    }
    let cmp_len = emitted.len().min(toks_off.len());
    assert_eq!(
        &emitted[..cmp_len],
        &toks_off[..cmp_len],
        "Direct verify+rollback sweep diverged from Off"
    );
}

#[test]
#[ignore]
fn test_real_qwen4_35b_cuda_5090_suite() {
    let model_path = std::env::var("LOOPY_QWEN4_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").expect("HOME env");
            PathBuf::from(home).join(".cache/loopy/models/Qwen4-35B-A3B-Q4_K_M.gguf")
        });
    assert!(
        model_path.exists(),
        "Real Qwen4 GGUF not found at {}",
        model_path.display()
    );

    let device = Device::system_default().expect("cuda device");
    let weights =
        Arc::new(Qwen4Weights::load_from_gguf(device, &model_path).expect("load real Qwen4"));
    let vram_gib = (weights.vram_bytes() as f64) / (1024.0 * 1024.0 * 1024.0);
    eprintln!(
        "[qwen4-5090] Loaded weights: {:.2} GiB VRAM (has_mtp={})",
        vram_gib,
        weights.has_mtp()
    );
    assert!(
        vram_gib < 25.0,
        "VRAM usage {vram_gib:.2} GiB too high — PLE table must stay host-mmap'd!"
    );
    assert!(weights.has_mtp(), "Qwen4-35B-A3B must have built-in MTP");

    let tokenizer = Tokenizer::from_gguf(weights.gguf()).expect("tokenizer");
    let mut engine = CudaQwen4Engine::new(Arc::clone(&weights), EngineConfig::default())
        .expect("cuda qwen4 engine");
    engine.warmup().expect("warmup");

    // 1. Short ChatML prompt parity across Off, Suffix, Mtp(3), Auto.
    let prompt_str = format_qwen4_chat(
        &[ChatMessage::user(
            "Explain why virtual memory uses multi-level page tables instead of a flat array.",
        )],
        false,
    );
    let prompt_toks = tokenizer
        .encode(&prompt_str, tokenizer.add_bos_token())
        .expect("encode");
    let eog = tokenizer.eog_token_ids().to_vec();
    let eos = Some(tokenizer.eos_token_id());

    let run = |eng: &mut CudaQwen4Engine, mode: SpecMode, max_toks: usize, toks: &[u32]| {
        let cfg = GenerateConfig {
            max_tokens: max_toks,
            sampling: SamplingParams::greedy(),
            spec_mode: mode,
            auto_mtp_draft_len: 3,
            stop_token_ids: eog.clone(),
            eos_token_id: eos,
            ..GenerateConfig::default()
        };
        eng.generate_with_callback(toks, &cfg, |_| true)
            .expect("generate")
    };

    let out_off = run(&mut engine, SpecMode::Off, 48, &prompt_toks);
    let out_suf = run(&mut engine, SpecMode::Suffix, 48, &prompt_toks);
    let out_mtp = run(&mut engine, SpecMode::Mtp { draft_len: 3 }, 48, &prompt_toks);
    let out_auto = run(&mut engine, SpecMode::Auto, 48, &prompt_toks);

    eprintln!(
        "[qwen4-5090] Short prompt: Off={:.1} tok/s, Mtp(3)={:.1} tok/s (mean_acc={:.2}), Auto={:.1} tok/s",
        out_off.decode_tok_s,
        out_mtp.decode_tok_s,
        out_mtp.spec_stats.mean_accept_len(),
        out_auto.decode_tok_s
    );
    assert_eq!(out_off.token_ids, out_suf.token_ids, "Real Suffix != Off");
    assert_eq!(out_off.token_ids, out_mtp.token_ids, "Real Mtp(3) != Off");
    assert_eq!(out_off.token_ids, out_auto.token_ids, "Real Auto != Off");

    // 2. Long prompt (> 2,051 tokens) crossing QSA Lightning Indexer boundary.
    let long_body = "The quick brown fox jumps over the lazy dog while systems engineers optimize GPU kernels for sparse attention and gated delta networks. ".repeat(110);
    let long_str = format_qwen4_chat(&[ChatMessage::user(long_body)], false);
    let long_toks = tokenizer
        .encode(&long_str, tokenizer.add_bos_token())
        .expect("encode long");
    assert!(
        long_toks.len() > 2060,
        "expected long prompt > 2060 tokens, got {}",
        long_toks.len()
    );
    let long_off = run(&mut engine, SpecMode::Off, 24, &long_toks);
    let long_mtp = run(&mut engine, SpecMode::Mtp { draft_len: 3 }, 24, &long_toks);
    eprintln!(
        "[qwen4-5090] Long ({} tok) sparse QSA: Off={:.1} tok/s (PP {:.0} tok/s), Mtp(3)={:.1} tok/s (mean_acc={:.2})",
        long_toks.len(),
        long_off.decode_tok_s,
        long_off.prefill_tok_s,
        long_mtp.decode_tok_s,
        long_mtp.spec_stats.mean_accept_len(),
    );
    // Verify windows use the same per-token arithmetic as 1-token decode (Q8_0/BF16/F32
    // GEMMs, split-K attention, sparse top-k), so MTP must reproduce Off exactly.
    assert_eq!(
        long_off.token_ids, long_mtp.token_ids,
        "Long sparse-QSA Mtp(3) != Off"
    );

    // 3. Batch-4 parity check vs single-stream Off.
    drop(engine);
    let mut batch_engine = BatchQwen4Engine::from_weights(
        Arc::clone(&weights),
        BatchEngineConfig {
            max_batch: 4,
            initial_full_kv_capacity: 512,
            ..BatchEngineConfig::default()
        },
    )
    .expect("batch engine");
    let b_prompts = [
        prompt_toks.as_slice(),
        prompt_toks.as_slice(),
        prompt_toks.as_slice(),
        prompt_toks.as_slice(),
    ];
    let b_stats = batch_engine
        .generate_batch_greedy(&b_prompts, 48, eos, &eog, 2048)
        .expect("batch 4");
    eprintln!(
        "[qwen4-5090] Batch-4 agg decode: {:.1} tok/s",
        b_stats.agg_decode_tok_per_sec
    );
    for (i, st) in b_stats.streams.iter().enumerate() {
        assert_eq!(
            st.generated, out_off.token_ids,
            "Real Batch-4 slot {i} != single-stream Off"
        );
    }
}

/// Debug helper: prefill the comma-separated token ids in `LOOPY_DEBUG_TOKS` and print the top-8
/// next-token logits. Run twice with `LOOPY_QWEN4_MMQ=0/1` to compare prefill GEMM paths.
#[test]
#[ignore]
fn debug_real_qwen4_prefill_top_logits() {
    let model_path = std::env::var("LOOPY_QWEN4_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").expect("HOME env");
            PathBuf::from(home).join(".cache/loopy/models/Qwen4-35B-A3B-Q4_K_M.gguf")
        });
    let toks_path = std::env::var("LOOPY_DEBUG_TOKS").expect("LOOPY_DEBUG_TOKS");
    let toks: Vec<u32> = std::fs::read_to_string(toks_path)
        .expect("read toks")
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let device = Device::system_default().expect("cuda device");
    let weights =
        Arc::new(Qwen4Weights::load_from_gguf(device, &model_path).expect("load real Qwen4"));
    let mut ecfg = EngineConfig::default();
    if let Some(c) = std::env::var("LOOPY_DEBUG_CHUNK").ok().and_then(|v| v.parse().ok()) {
        ecfg.default_chunk_size = c;
    }
    let mut engine = CudaQwen4Engine::new(Arc::clone(&weights), ecfg).expect("cuda qwen4 engine");
    engine.warmup().expect("warmup");
    // LOOPY_DEBUG_STEPWISE=1: feed the prompt one token at a time through the decode path
    // (a reference for the batched prefill kernels).
    let stepwise = std::env::var("LOOPY_DEBUG_STEPWISE").is_ok_and(|v| v == "1");
    let logits = if stepwise {
        engine
            .prefill(&toks[..1], loopy_engine::SamplingMode::Greedy)
            .expect("prefill first token");
        let mut last = Vec::new();
        for &t in &toks[1..] {
            last = engine
                .forward_window(&[t], loopy_engine::SamplingMode::Logits)
                .expect("step")
                .logits
                .expect("logits");
        }
        last
    } else {
        engine
            .prefill(&toks, loopy_engine::SamplingMode::Logits)
            .expect("prefill")
            .logits
            .expect("logits")
    };
    if std::env::var("LOOPY_DEBUG_COMPARE").is_ok_and(|v| v == "1") {
        // Also run the stepwise decode reference in the same process and report the drift.
        engine.reset().expect("reset");
        engine
            .prefill(&toks[..1], loopy_engine::SamplingMode::Greedy)
            .expect("prefill first token");
        let mut reference = Vec::new();
        for &t in &toks[1..] {
            reference = engine
                .forward_window(&[t], loopy_engine::SamplingMode::Logits)
                .expect("step")
                .logits
                .expect("logits");
        }
        let n = reference.len() as f64;
        let mean = reference.iter().map(|&v| v as f64).sum::<f64>() / n;
        let var = reference.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
        let se = logits
            .iter()
            .zip(&reference)
            .map(|(&a, &b)| ((a - b) as f64).powi(2))
            .sum::<f64>()
            / n;
        eprintln!(
            "[debug] vs stepwise: max|diff|={:.4} rms diff={:.4} (logit std {:.3}) argmax {} vs {}",
            max_abs_diff(&logits, &reference),
            se.sqrt(),
            var.sqrt(),
            greedy_argmax(&logits),
            greedy_argmax(&reference)
        );
    }
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
    let top: Vec<String> = idx[..8]
        .iter()
        .map(|&i| format!("{i}:{:.4}", logits[i]))
        .collect();
    eprintln!("[debug] n_tok={} top8 {}", toks.len(), top.join(" "));
}

/// The 2..16-token Q8_0 GEMM (decode batches, MTP verify) must agree with the 1-token GEMV
/// up to fp16/fp32 rounding, including a row count that is not a multiple of the 16-row tile.
#[test]
fn test_cuda_q8_0_ntok_gemm_matches_1tok_gemv() {
    use loopy_cuda::{CudaDevice, CudaKernels, CudaStream};
    let device = CudaDevice::new(0).expect("cuda device");
    let stream = CudaStream::new().expect("stream");
    let kernels = CudaKernels::new();

    let mut seed = 0x1234_5678_u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    // One shape per 1-token dispatch class: wide (LANE_W 32), small_m (<= 512 rows),
    // LANE_W 16, LANE_W 4, and a K too large to stage x in SMEM for 8 tokens.
    // (8194, 256) and (259, 8192) hit the row-blocked kernels with partial row groups.
    for (rows, cols) in [
        (1000usize, 2048usize),
        (256, 2048),
        (300, 160),
        (100, 64),
        (520, 4096),
        (8194, 256),
        (259, 8192),
    ] {
        let qs: Vec<u8> = (0..rows * cols).map(|_| rnd() as u8).collect();
        // f16 bit patterns for 2^-8, 2^-7, 2^-6.
        let scale_bits = [0x1C00u16, 0x2000, 0x2400];
        let scales: Vec<u16> =
            (0..rows * cols / 32).map(|_| scale_bits[(rnd() % 3) as usize]).collect();
        let max_tok = 16usize;
        let x: Vec<f32> = (0..max_tok * cols)
            .map(|_| (rnd() % 20001) as f32 / 10000.0 - 1.0)
            .collect();

        let as_bytes =
            |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
        let w_buf = device.alloc_uninit(qs.len(), None).unwrap();
        w_buf.upload_sync(&stream, &qs).unwrap();
        let s_bytes: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
        let s_buf = device.alloc_uninit(s_bytes.len(), None).unwrap();
        s_buf.upload_sync(&stream, &s_bytes).unwrap();
        let x_buf = device.alloc_uninit(x.len() * 4, None).unwrap();
        x_buf.upload_sync(&stream, &as_bytes(&x)).unwrap();
        let out_buf = device.alloc_uninit(max_tok * rows * 4, None).unwrap();

        // Both LOOPY_QWEN4_PX modes: f16-staged x (0) and f32 x with exact weights (7). The
        // n_tok kernels must follow whichever mode is active.
        for px in [0i32, 7] {
        let prev_px = CudaKernels::qwen4_set_px_override(px);
        let mut reference = Vec::with_capacity(max_tok * rows);
        for t in 0..max_tok {
            kernels
                .q8_0_gemm_packed(
                    &stream,
                    w_buf.dev_ptr(),
                    s_buf.dev_ptr(),
                    rows as u32,
                    cols as u32,
                    x_buf.dev_ptr() + (t * cols * 4) as u64,
                    1,
                    out_buf.dev_ptr(),
                )
                .unwrap();
            reference.extend(out_buf.read_f32(&stream, rows).unwrap());
        }

        for n_tok in [2usize, 3, 4, 8, 9, 12, 16] {
            kernels
                .q8_0_gemm_packed(
                    &stream,
                    w_buf.dev_ptr(),
                    s_buf.dev_ptr(),
                    rows as u32,
                    cols as u32,
                    x_buf.dev_ptr(),
                    n_tok as u32,
                    out_buf.dev_ptr(),
                )
                .unwrap();
            let got = out_buf.read_f32(&stream, n_tok * rows).unwrap();
            let mismatches = got
                .iter()
                .zip(&reference[..n_tok * rows])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                mismatches, 0,
                "px={px} rows={rows} cols={cols} n_tok={n_tok}: {mismatches} outputs differ from the 1-token GEMV"
            );
        }
        if px != 0 {
            // PX is exact weights times f32 x with f32 sums, so token 0 must sit within f32 rounding
            // (relative to sum |terms|) of an f64 reference.
            let mut worst = 0.0f64;
            for r in 0..rows {
                let (mut exact, mut mag) = (0.0f64, 0.0f64);
                for c in 0..cols {
                    let d = half_bits_to_f32(scales[(r * cols + c) / 32]) as f64;
                    let term = d * (qs[r * cols + c] as i8 as f64) * x[c] as f64;
                    exact += term;
                    mag += term.abs();
                }
                worst = worst.max((reference[r] as f64 - exact).abs() / mag.max(1e-30));
            }
            assert!(worst < 4e-6, "px rows={rows} cols={cols}: rel error {worst:.3e} vs f64");
        }
        CudaKernels::qwen4_set_px_override(prev_px);
        }
    }
}

fn half_bits_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = (h & 0x3FF) as f32;
    match exp {
        0 => sign * mant * 2f32.powi(-24),
        31 => sign * f32::INFINITY,
        _ => sign * (1.0 + mant / 1024.0) * 2f32.powi(exp - 15),
    }
}

/// The prompt GDN recurrences (v1 for 2..16 tokens, v2 above 16) must give the same output and
/// final state bits as running the 1-token decode kernel once per token. With that, the prefill
/// state that decode continues from does not depend on which recurrence kernel ran.
#[test]
fn test_cuda_gdn_prefill_recurrence_matches_1tok() {
    use loopy_cuda::{CudaDevice, CudaKernels, CudaStream};
    let device = CudaDevice::new(0).expect("cuda device");
    let stream = CudaStream::new().expect("stream");
    let kernels = CudaKernels::new();

    let mut seed = 0x51ED_2701_u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let mut unit = move || (rnd() % 20001) as f32 / 10000.0 - 1.0;
    // Qwen4 35B GDN shape.
    let (h_k, h_v, dk, dv) = (16usize, 32usize, 128usize, 128usize);
    let max_tok = 72usize;
    let as_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
    let q: Vec<f32> = (0..max_tok * h_k * dk).map(|_| 0.09 * unit()).collect();
    let k: Vec<f32> = (0..max_tok * h_k * dk).map(|_| 0.09 * unit()).collect();
    let v: Vec<f32> = (0..max_tok * h_v * dv).map(|_| unit()).collect();
    // g is the log decay (<= 0), beta the write strength in (0, 1).
    let g: Vec<f32> = (0..max_tok * h_v).map(|_| -0.5 * (unit() + 1.0) - 0.01).collect();
    let beta: Vec<f32> = (0..max_tok * h_v).map(|_| 0.5 * (unit() + 1.0)).collect();
    let state0: Vec<f32> = (0..h_v * dv * dk).map(|_| 0.2 * unit()).collect();

    let upload = |data: &[f32]| {
        let b = device.alloc_uninit(data.len() * 4, None).unwrap();
        b.upload_sync(&stream, &as_bytes(data)).unwrap();
        b
    };
    let (q_buf, k_buf, v_buf) = (upload(&q), upload(&k), upload(&v));
    let (g_buf, b_buf) = (upload(&g), upload(&beta));
    let st_buf = device.alloc_uninit(state0.len() * 4, None).unwrap();
    let out_buf = device.alloc_uninit(max_tok * h_v * dv * 4, None).unwrap();

    // n_tok 8 and 16 run the v1 prompt kernel, 17 and up v2 (with a partial last tile).
    for n_tok in [8usize, 16, 17, 40, 72] {
        st_buf.upload_sync(&stream, &as_bytes(&state0)).unwrap();
        for t in 0..n_tok {
            kernels
                .qwen4_gdn_recurrence(
                    &stream,
                    q_buf.dev_ptr() + (t * h_k * dk * 4) as u64,
                    k_buf.dev_ptr() + (t * h_k * dk * 4) as u64,
                    v_buf.dev_ptr() + (t * h_v * dv * 4) as u64,
                    g_buf.dev_ptr() + (t * h_v * 4) as u64,
                    b_buf.dev_ptr() + (t * h_v * 4) as u64,
                    st_buf.dev_ptr(),
                    1,
                    h_k as u32,
                    h_v as u32,
                    dk as u32,
                    dv as u32,
                    0,
                    0,
                    out_buf.dev_ptr() + (t * h_v * dv * 4) as u64,
                )
                .unwrap();
        }
        let ref_out = out_buf.read_f32(&stream, n_tok * h_v * dv).unwrap();
        let ref_state = st_buf.read_f32(&stream, state0.len()).unwrap();

        st_buf.upload_sync(&stream, &as_bytes(&state0)).unwrap();
        kernels
            .qwen4_gdn_recurrence(
                &stream,
                q_buf.dev_ptr(),
                k_buf.dev_ptr(),
                v_buf.dev_ptr(),
                g_buf.dev_ptr(),
                b_buf.dev_ptr(),
                st_buf.dev_ptr(),
                n_tok as u32,
                h_k as u32,
                h_v as u32,
                dk as u32,
                dv as u32,
                0,
                0,
                out_buf.dev_ptr(),
            )
            .unwrap();
        let got_out = out_buf.read_f32(&stream, n_tok * h_v * dv).unwrap();
        let got_state = st_buf.read_f32(&stream, state0.len()).unwrap();
        let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        assert_eq!(diff(&got_out, &ref_out), 0, "n_tok={n_tok}: GDN outputs differ from the 1-token kernel");
        assert_eq!(diff(&got_state, &ref_state), 0, "n_tok={n_tok}: GDN state differs from the 1-token kernel");
    }
}

/// The fused 1-token router (LOOPY_QWEN4_FUSE_ROUTER) must give the same logits, expert ids and
/// expert weights as the F32 GEMV + softmax top-k pair it replaces.
#[test]
fn test_cuda_router_fused_matches_unfused() {
    use loopy_cuda::{CudaDevice, CudaKernels, CudaStream};
    let device = CudaDevice::new(0).expect("cuda device");
    let stream = CudaStream::new().expect("stream");
    let kernels = CudaKernels::new();

    let mut seed = 0x00DD_BA11_u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let mut unit = move || (rnd() % 20001) as f32 / 10000.0 - 1.0;
    let as_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
    let (d, top_k, iters) = (2048usize, 8usize, 40usize);
    for n_exp in [128usize, 256] {
        let w: Vec<f32> = (0..n_exp * d).map(|_| 0.05 * unit()).collect();
        let w_buf = device.alloc_uninit(w.len() * 4, None).unwrap();
        w_buf.upload_sync(&stream, &as_bytes(&w)).unwrap();
        let x_buf = device.alloc_uninit(d * 4, None).unwrap();
        let logits_a = device.alloc_uninit(n_exp * 4, None).unwrap();
        let logits_b = device.alloc_uninit(n_exp * 4, None).unwrap();
        let (ea, wa) = (device.alloc_uninit(top_k * 4, None).unwrap(), device.alloc_uninit(top_k * 4, None).unwrap());
        let (eb, wb) = (device.alloc_uninit(top_k * 4, None).unwrap(), device.alloc_uninit(top_k * 4, None).unwrap());
        let done = device.alloc_zeroed(16, None).unwrap();
        for it in 0..iters {
            let x: Vec<f32> = (0..d).map(|_| unit()).collect();
            x_buf.upload_sync(&stream, &as_bytes(&x)).unwrap();
            kernels
                .f32_gemm(&stream, w_buf.dev_ptr(), n_exp as u32, d as u32, x_buf.dev_ptr(), 1, logits_a.dev_ptr())
                .unwrap();
            kernels
                .qwen4_router_softmax_topk(&stream, logits_a.dev_ptr(), 1, n_exp as u32, top_k as u32, ea.dev_ptr(), wa.dev_ptr())
                .unwrap();
            let ran = kernels
                .qwen4_router_gemv_topk_f32(
                    &stream,
                    w_buf.dev_ptr(),
                    n_exp as u32,
                    d as u32,
                    x_buf.dev_ptr(),
                    logits_b.dev_ptr(),
                    top_k as u32,
                    eb.dev_ptr(),
                    wb.dev_ptr(),
                    done.dev_ptr(),
                )
                .unwrap();
            assert!(ran, "fused router declined n_exp={n_exp}");
            let la = logits_a.read_f32(&stream, n_exp).unwrap();
            let lb = logits_b.read_f32(&stream, n_exp).unwrap();
            let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<u32>>();
            assert_eq!(bits(&la), bits(&lb), "n_exp={n_exp} it={it}: router logits differ");
            let (ida, idb) = (ea.read_f32(&stream, top_k).unwrap(), eb.read_f32(&stream, top_k).unwrap());
            assert_eq!(bits(&ida), bits(&idb), "n_exp={n_exp} it={it}: expert ids differ");
            let (wwa, wwb) = (wa.read_f32(&stream, top_k).unwrap(), wb.read_f32(&stream, top_k).unwrap());
            assert_eq!(bits(&wwa), bits(&wwb), "n_exp={n_exp} it={it}: expert weights differ");
        }
    }

    // Multi-token (n_tok = 2, 3, 4) router verification covering LOOPY_QWEN4_ROUTER_ATOMIC=1..4.
    let atomic_mode = std::env::var("LOOPY_QWEN4_ROUTER_ATOMIC")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(0);
    let fast_top8 = atomic_mode == 3 || atomic_mode == 4;
    let n_exp = 256usize;
    let w: Vec<f32> = (0..n_exp * d).map(|_| 0.05 * unit()).collect();
    let w_buf = device.alloc_uninit(w.len() * 4, None).unwrap();
    w_buf.upload_sync(&stream, &as_bytes(&w)).unwrap();
    let done = device.alloc_zeroed(16, None).unwrap();
    for n_tok in [2usize, 3, 4] {
        let x_buf = device.alloc_uninit(n_tok * d * 4, None).unwrap();
        let logits_a = device.alloc_uninit(n_tok * n_exp * 4, None).unwrap();
        let logits_b = device.alloc_uninit(n_tok * n_exp * 4, None).unwrap();
        let (ea, wa) = (
            device.alloc_uninit(n_tok * top_k * 4, None).unwrap(),
            device.alloc_uninit(n_tok * top_k * 4, None).unwrap(),
        );
        let (eb, wb) = (
            device.alloc_uninit(n_tok * top_k * 4, None).unwrap(),
            device.alloc_uninit(n_tok * top_k * 4, None).unwrap(),
        );
        for it in 0..8usize {
            let x: Vec<f32> = (0..n_tok * d).map(|_| unit()).collect();
            x_buf.upload_sync(&stream, &as_bytes(&x)).unwrap();
            kernels
                .f32_gemm(&stream, w_buf.dev_ptr(), n_exp as u32, d as u32, x_buf.dev_ptr(), n_tok as u32, logits_a.dev_ptr())
                .unwrap();
            kernels
                .qwen4_router_softmax_topk(&stream, logits_a.dev_ptr(), n_tok as u32, n_exp as u32, top_k as u32, ea.dev_ptr(), wa.dev_ptr())
                .unwrap();
            let ran = kernels
                .qwen4_router_gemv_topk_f32_ntok(
                    &stream,
                    w_buf.dev_ptr(),
                    n_exp as u32,
                    d as u32,
                    x_buf.dev_ptr(),
                    n_tok as u32,
                    logits_b.dev_ptr(),
                    top_k as u32,
                    eb.dev_ptr(),
                    wb.dev_ptr(),
                    done.dev_ptr(),
                )
                .unwrap();
            assert!(ran, "fused ntok router declined n_tok={n_tok}");
            let la = logits_a.read_f32(&stream, n_tok * n_exp).unwrap();
            let lb = logits_b.read_f32(&stream, n_tok * n_exp).unwrap();
            let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<u32>>();
            assert_eq!(bits(&la), bits(&lb), "ntok={n_tok} it={it}: router logits differ");
            let (ida, idb) = (ea.read_f32(&stream, n_tok * top_k).unwrap(), eb.read_f32(&stream, n_tok * top_k).unwrap());
            assert_eq!(bits(&ida), bits(&idb), "ntok={n_tok} it={it}: expert ids differ");
            let (wwa, wwb) = (wa.read_f32(&stream, n_tok * top_k).unwrap(), wb.read_f32(&stream, n_tok * top_k).unwrap());
            if fast_top8 {
                let max_d = wwa.iter().zip(wwb.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_d < 1e-6, "ntok={n_tok} it={it}: FAST_TOP8 weight diff={max_d}");
            } else {
                assert_eq!(bits(&wwa), bits(&wwb), "ntok={n_tok} it={it}: expert weights differ");
            }
        }
    }
}

#[test]
fn test_cuda_q8_0_ntok_lm_head_argmax_matches_1tok() {
    // cols = 4096 makes the PX f32 x of 16 tokens too big for SMEM, so it covers the split
    // (two CTAs per row group, 8 + n_tok - 8 tokens) as well.
    lm_head_argmax_matches_1tok_case(40_003, 2048);
    lm_head_argmax_matches_1tok_case(20_011, 4096);
}

fn lm_head_argmax_matches_1tok_case(rows: usize, cols: usize) {
    use loopy_cuda::{CudaDevice, CudaKernels, CudaStream};
    let device = CudaDevice::new(0).expect("cuda device");
    let stream = CudaStream::new().expect("stream");
    let kernels = CudaKernels::new();

    let mut seed = 0x9E37_79B9_u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let max_tok = 16usize;
    let qs: Vec<u8> = (0..rows * cols).map(|_| rnd() as u8).collect();
    let scale_bits = [0x1C00u16, 0x2000, 0x2400];
    let scales: Vec<u16> = (0..rows * cols / 32).map(|_| scale_bits[(rnd() % 3) as usize]).collect();
    let x: Vec<f32> = (0..max_tok * cols)
        .map(|_| (rnd() % 20001) as f32 / 10000.0 - 1.0)
        .collect();
    let w_buf = device.alloc_uninit(qs.len(), None).unwrap();
    w_buf.upload_sync(&stream, &qs).unwrap();
    let s_bytes: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
    let s_buf = device.alloc_uninit(s_bytes.len(), None).unwrap();
    s_buf.upload_sync(&stream, &s_bytes).unwrap();
    let x_bytes: Vec<u8> = x.iter().flat_map(|f| f.to_le_bytes()).collect();
    let x_buf = device.alloc_uninit(x_bytes.len(), None).unwrap();
    x_buf.upload_sync(&stream, &x_bytes).unwrap();
    let pv = device.alloc_zeroed(max_tok * 2048 * 4, None).unwrap();
    let pi = device.alloc_zeroed(max_tok * 2048 * 4, None).unwrap();
    let out = device.alloc_zeroed(max_tok * 4, None).unwrap();

    let read_u32 = |n: usize| -> Vec<u32> {
        out.read_f32(&stream, n).unwrap().iter().map(|f| f.to_bits()).collect()
    };
    for px in [0i32, 7] {
    let prev_px = CudaKernels::qwen4_set_px_override(px);
    let mut reference = Vec::with_capacity(max_tok);
    for t in 0..max_tok {
        kernels
            .lm_head_q8_0_argmax(
                &stream,
                w_buf.dev_ptr(),
                s_buf.dev_ptr(),
                rows as u32,
                cols as u32,
                x_buf.dev_ptr() + (t * cols * 4) as u64,
                1,
                pv.dev_ptr(),
                pi.dev_ptr(),
                out.dev_ptr(),
                0,
                false,
            )
            .unwrap();
        reference.push(read_u32(1)[0]);
    }
    for n_tok in [2usize, 3, 5, 8, 11, 16] {
        kernels
            .lm_head_q8_0_argmax(
                &stream,
                w_buf.dev_ptr(),
                s_buf.dev_ptr(),
                rows as u32,
                cols as u32,
                x_buf.dev_ptr(),
                n_tok as u32,
                pv.dev_ptr(),
                pi.dev_ptr(),
                out.dev_ptr(),
                0,
                false,
            )
            .unwrap();
        assert_eq!(read_u32(n_tok), reference[..n_tok], "px={px} cols={cols} n_tok={n_tok} argmax differs from 1-token");
    }
    CudaKernels::qwen4_set_px_override(prev_px);
    }
}

#[test]
fn test_cuda_qwen4_hc_mega_parity_and_graph() {
    use loopy_cuda::{CudaDevice, CudaKernels, CudaStream, GraphCapture};
    let device = CudaDevice::new(0).expect("cuda device");
    let stream = CudaStream::new().expect("stream");
    let kernels = CudaKernels::new();
    let prev_px = CudaKernels::qwen4_set_px_override(7);

    let (hc, d, hc_lr, n_exp, top_k, max_tok) = (4usize, 2048usize, 256usize, 256usize, 8usize, 3usize);
    let hc_dim = hc * d;
    let eps = 1e-6f32;
    let mut seed = 0xCAFE_BABE_1234_u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let mut unit = move || (rnd() % 20001) as f32 / 10000.0 - 1.0;
    let as_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
    let scale_bits = [0x1C00u16, 0x2000, 0x2400];

    let down_rows_max = hc_lr + hc;
    let down_qs: Vec<u8> = (0..down_rows_max * hc_dim).map(|_| rnd() as u8).collect();
    let down_scales: Vec<u16> = (0..down_rows_max * hc_dim / 32)
        .map(|_| scale_bits[(rnd() % 3) as usize])
        .collect();
    let up_qs: Vec<u8> = (0..hc_dim * hc_lr).map(|_| rnd() as u8).collect();
    let up_scales: Vec<u16> = (0..hc_dim * hc_lr / 32)
        .map(|_| scale_bits[(rnd() % 3) as usize])
        .collect();
    let norm_w: Vec<f32> = (0..hc_dim).map(|_| 0.5 + 0.5 * unit()).collect();
    let router_w: Vec<f32> = (0..n_exp * d).map(|_| 0.05 * unit()).collect();
    let res_init: Vec<f32> = (0..max_tok * hc_dim).map(|_| unit()).collect();
    let block_out: Vec<f32> = (0..max_tok * d).map(|_| unit()).collect();
    let inj_init: Vec<f32> = (0..max_tok * hc).map(|_| unit()).collect();

    let down_qs_buf = device.alloc_uninit(down_qs.len(), None).unwrap();
    down_qs_buf.upload_sync(&stream, &down_qs).unwrap();
    let down_sc_bytes: Vec<u8> = down_scales.iter().flat_map(|s| s.to_le_bytes()).collect();
    let down_sc_buf = device.alloc_uninit(down_sc_bytes.len(), None).unwrap();
    down_sc_buf.upload_sync(&stream, &down_sc_bytes).unwrap();
    let up_qs_buf = device.alloc_uninit(up_qs.len(), None).unwrap();
    up_qs_buf.upload_sync(&stream, &up_qs).unwrap();
    let up_sc_bytes: Vec<u8> = up_scales.iter().flat_map(|s| s.to_le_bytes()).collect();
    let up_sc_buf = device.alloc_uninit(up_sc_bytes.len(), None).unwrap();
    up_sc_buf.upload_sync(&stream, &up_sc_bytes).unwrap();
    let norm_buf = device.alloc_uninit(norm_w.len() * 4, None).unwrap();
    norm_buf.upload_sync(&stream, &as_bytes(&norm_w)).unwrap();
    let router_w_buf = device.alloc_uninit(router_w.len() * 4, None).unwrap();
    router_w_buf.upload_sync(&stream, &as_bytes(&router_w)).unwrap();
    let block_out_buf = device.alloc_uninit(block_out.len() * 4, None).unwrap();
    block_out_buf.upload_sync(&stream, &as_bytes(&block_out)).unwrap();

    let res_ref = device.alloc_uninit(max_tok * hc_dim * 4, None).unwrap();
    let res_mega = device.alloc_uninit(max_tok * hc_dim * 4, None).unwrap();
    let inj_ref = device.alloc_uninit(max_tok * hc * 4, None).unwrap();
    let inj_mega = device.alloc_uninit(max_tok * hc * 4, None).unwrap();
    let xn_ref = device.alloc_uninit(max_tok * hc_dim * 4, None).unwrap();
    let xn_mega = device.alloc_uninit(max_tok * hc_dim * 4, None).unwrap();
    let lo_ref = device.alloc_uninit(max_tok * down_rows_max * 4, None).unwrap();
    let lo_mega = device.alloc_uninit(max_tok * down_rows_max * 4, None).unwrap();
    let cur_ref = device.alloc_uninit(max_tok * d * 4, None).unwrap();
    let cur_mega = device.alloc_uninit(max_tok * d * 4, None).unwrap();
    let rlog_ref = device.alloc_uninit(max_tok * n_exp * 4, None).unwrap();
    let rlog_mega = device.alloc_uninit(max_tok * n_exp * 4, None).unwrap();
    let exp_ref = device.alloc_uninit(max_tok * top_k * 4, None).unwrap();
    let exp_mega = device.alloc_uninit(max_tok * top_k * 4, None).unwrap();
    let wgt_ref = device.alloc_uninit(max_tok * top_k * 4, None).unwrap();
    let wgt_mega = device.alloc_uninit(max_tok * top_k * 4, None).unwrap();

    let assert_close = |a: &[f32], b: &[f32], tol: f32, tag: &str| {
        assert_eq!(a.len(), b.len(), "{tag}: len mismatch");
        let mut max_d = 0.0f32;
        for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
            let diff = (x - y).abs();
            if diff > max_d {
                max_d = diff;
            }
            assert!(diff <= tol, "{tag}@{i}: ref={x} mega={y} diff={diff}");
        }
    };

    let mut ref_cur_graph = Vec::new();
    for &n_tok in &[1u32, 2, 3] {
        for &down_rows in &[260u32, 256] {
            for &fuse_post in &[false, true] {
                for &with_router in &[false, true] {
                    if down_rows == 256 && with_router {
                        continue;
                    }
                    for &grid_mult in &[1u32, 2] {
                        let want_inj = down_rows == 260;
                        let nt = n_tok as usize;
                        res_ref.upload_sync(&stream, &as_bytes(&res_init[..nt * hc_dim])).unwrap();
                        res_mega.upload_sync(&stream, &as_bytes(&res_init[..nt * hc_dim])).unwrap();
                        inj_ref.upload_sync(&stream, &as_bytes(&inj_init[..nt * hc])).unwrap();
                        inj_mega.upload_sync(&stream, &as_bytes(&inj_init[..nt * hc])).unwrap();

                        if fuse_post {
                            kernels
                                .qwen4_hc_post_combine_rmsnorm(
                                    &stream,
                                    res_ref.dev_ptr(),
                                    block_out_buf.dev_ptr(),
                                    inj_ref.dev_ptr(),
                                    norm_buf.dev_ptr(),
                                    n_tok,
                                    hc as u32,
                                    d as u32,
                                    eps,
                                    xn_ref.dev_ptr(),
                                )
                                .unwrap();
                        } else {
                            kernels
                                .qwen4_grouped_rmsnorm(
                                    &stream,
                                    res_ref.dev_ptr(),
                                    norm_buf.dev_ptr(),
                                    n_tok,
                                    hc as u32,
                                    d as u32,
                                    eps,
                                    xn_ref.dev_ptr(),
                                )
                                .unwrap();
                        }
                        kernels
                            .q8_0_gemm_packed(
                                &stream,
                                down_qs_buf.dev_ptr(),
                                down_sc_buf.dev_ptr(),
                                down_rows,
                                hc_dim as u32,
                                xn_ref.dev_ptr(),
                                n_tok,
                                lo_ref.dev_ptr(),
                            )
                            .unwrap();
                        let out_inj_ref = if want_inj { inj_ref.dev_ptr() } else { 0 };
                        let up_ok = if n_tok == 1 {
                            kernels
                                .qwen4_hc_up_collapse_q8_0(
                                    &stream,
                                    up_qs_buf.dev_ptr(),
                                    up_sc_buf.dev_ptr(),
                                    hc as u32,
                                    d as u32,
                                    hc_lr as u32,
                                    lo_ref.dev_ptr(),
                                    out_inj_ref,
                                    xn_ref.dev_ptr(),
                                    cur_ref.dev_ptr(),
                                )
                                .unwrap()
                        } else {
                            kernels
                                .qwen4_hc_up_collapse_q8_0_ntok(
                                    &stream,
                                    up_qs_buf.dev_ptr(),
                                    up_sc_buf.dev_ptr(),
                                    hc as u32,
                                    d as u32,
                                    hc_lr as u32,
                                    down_rows,
                                    lo_ref.dev_ptr(),
                                    n_tok,
                                    out_inj_ref,
                                    xn_ref.dev_ptr(),
                                    cur_ref.dev_ptr(),
                                )
                                .unwrap()
                        };
                        assert!(up_ok, "reference up_collapse declined n_tok={n_tok}");
                        if with_router {
                            kernels
                                .f32_gemm(
                                    &stream,
                                    router_w_buf.dev_ptr(),
                                    n_exp as u32,
                                    d as u32,
                                    cur_ref.dev_ptr(),
                                    n_tok,
                                    rlog_ref.dev_ptr(),
                                )
                                .unwrap();
                            kernels
                                .qwen4_router_softmax_topk(
                                    &stream,
                                    rlog_ref.dev_ptr(),
                                    n_tok,
                                    n_exp as u32,
                                    top_k as u32,
                                    exp_ref.dev_ptr(),
                                    wgt_ref.dev_ptr(),
                                )
                                .unwrap();
                        }

                        let ran = kernels
                            .qwen4_hc_mega_q8_0(
                                &stream,
                                res_mega.dev_ptr(),
                                block_out_buf.dev_ptr(),
                                inj_mega.dev_ptr(),
                                norm_buf.dev_ptr(),
                                down_qs_buf.dev_ptr(),
                                down_sc_buf.dev_ptr(),
                                down_rows,
                                down_rows,
                                up_qs_buf.dev_ptr(),
                                up_sc_buf.dev_ptr(),
                                lo_mega.dev_ptr(),
                                if want_inj { inj_mega.dev_ptr() } else { 0 },
                                xn_mega.dev_ptr(),
                                cur_mega.dev_ptr(),
                                n_tok,
                                hc as u32,
                                d as u32,
                                hc_lr as u32,
                                eps,
                                u32::from(fuse_post),
                                if with_router { router_w_buf.dev_ptr() } else { 0 },
                                n_exp as u32,
                                top_k as u32,
                                rlog_mega.dev_ptr(),
                                exp_mega.dev_ptr(),
                                wgt_mega.dev_ptr(),
                                grid_mult,
                            )
                            .unwrap();
                        assert!(ran, "hc_mega declined n_tok={n_tok}");

                        let tag = format!("t={n_tok} dr={down_rows} fp={fuse_post} rt={with_router} gm={grid_mult}");
                        assert_close(&res_ref.read_f32(&stream, nt * hc_dim).unwrap(), &res_mega.read_f32(&stream, nt * hc_dim).unwrap(), 1e-6, &format!("{tag} res"));
                        assert_close(&xn_ref.read_f32(&stream, nt * hc_dim).unwrap(), &xn_mega.read_f32(&stream, nt * hc_dim).unwrap(), 1e-6, &format!("{tag} xn"));
                        assert_close(&inj_ref.read_f32(&stream, nt * hc).unwrap(), &inj_mega.read_f32(&stream, nt * hc).unwrap(), 1e-5, &format!("{tag} inj"));
                        let cur_r = cur_ref.read_f32(&stream, nt * d).unwrap();
                        assert_close(&cur_r, &cur_mega.read_f32(&stream, nt * d).unwrap(), 1e-5, &format!("{tag} cur"));
                        if n_tok == 3 && down_rows == 260 && fuse_post && with_router && grid_mult == 2 {
                            ref_cur_graph = cur_r;
                        }
                        if with_router {
                            assert_close(&rlog_ref.read_f32(&stream, nt * n_exp).unwrap(), &rlog_mega.read_f32(&stream, nt * n_exp).unwrap(), 1e-5, &format!("{tag} rlog"));
                            assert_close(&wgt_ref.read_f32(&stream, nt * top_k).unwrap(), &wgt_mega.read_f32(&stream, nt * top_k).unwrap(), 1e-5, &format!("{tag} wgt"));
                            let ea: Vec<u32> = exp_ref.read_f32(&stream, nt * top_k).unwrap().into_iter().map(f32::to_bits).collect();
                            let eb: Vec<u32> = exp_mega.read_f32(&stream, nt * top_k).unwrap().into_iter().map(f32::to_bits).collect();
                            assert_eq!(ea, eb, "{tag} topk_experts differ");
                        }
                    }
                }
            }
        }
    }

    // Verify cooperative kernel capture + twice replay inside CudaGraph (n_tok=3, fuse_post=true, router=true, grid_mult=2).
    GraphCapture::begin(&stream).unwrap();
    let ran = kernels
        .qwen4_hc_mega_q8_0(
            &stream,
            res_mega.dev_ptr(),
            block_out_buf.dev_ptr(),
            inj_mega.dev_ptr(),
            norm_buf.dev_ptr(),
            down_qs_buf.dev_ptr(),
            down_sc_buf.dev_ptr(),
            260,
            260,
            up_qs_buf.dev_ptr(),
            up_sc_buf.dev_ptr(),
            lo_mega.dev_ptr(),
            inj_mega.dev_ptr(),
            xn_mega.dev_ptr(),
            cur_mega.dev_ptr(),
            3,
            hc as u32,
            d as u32,
            hc_lr as u32,
            eps,
            1,
            router_w_buf.dev_ptr(),
            n_exp as u32,
            top_k as u32,
            rlog_mega.dev_ptr(),
            exp_mega.dev_ptr(),
            wgt_mega.dev_ptr(),
            2,
        )
        .unwrap();
    assert!(ran);
    let g_exec = GraphCapture::end_instantiate(&stream).unwrap();

    let mut replay_cur: Vec<Vec<u32>> = Vec::new();
    let mut replay_exp: Vec<Vec<u32>> = Vec::new();
    for _ in 0..2 {
        res_mega.upload_sync(&stream, &as_bytes(&res_init)).unwrap();
        inj_mega.upload_sync(&stream, &as_bytes(&inj_init)).unwrap();
        g_exec.launch(&stream).unwrap();
        stream.synchronize().unwrap();
        replay_cur.push(cur_mega.read_f32(&stream, max_tok * d).unwrap().into_iter().map(f32::to_bits).collect());
        replay_exp.push(exp_mega.read_f32(&stream, max_tok * top_k).unwrap().into_iter().map(f32::to_bits).collect());
    }
    assert_eq!(replay_cur[0], replay_cur[1], "hc_mega graph replay cur mismatch");
    assert_eq!(replay_exp[0], replay_exp[1], "hc_mega graph replay exp mismatch");
    assert_close(&ref_cur_graph, &cur_mega.read_f32(&stream, max_tok * d).unwrap(), 1e-5, "graph cur vs ref");

    CudaKernels::qwen4_set_px_override(prev_px);
}

#[test]
fn test_cuda_qwen4_draft_head_top2_and_tree3_gdn_bit_exact() {
    use loopy_cuda::{
        pack_f32_to_f16_bytes, CudaDevice, CudaKernels, CudaStream, Qwen4DraftTop2,
        Qwen4QsaCommitDesc, QWEN4_DRAFT_TOP2_PARTIAL_BYTES,
    };

    let device = CudaDevice::new(0).expect("cuda device");
    let stream = CudaStream::new().expect("stream");
    let kernels = CudaKernels::new();

    let mut seed = 0x517C_C1B7_2722_0A95u64;
    fn next_u32(seed: &mut u64) -> u32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 33) as u32
    }
    fn next_f32(seed: &mut u64, scale: f32) -> f32 {
        (((next_u32(seed) % 20001) as f32) / 10000.0 - 1.0) * scale
    }

    // 1. Top-2 draft head vs top-1 reference.
    let rows = 4096usize;
    let n_base = 4000usize;
    let cols = 2048usize;
    let qs: Vec<u8> = (0..rows * cols).map(|_| next_u32(&mut seed) as u8).collect();
    let scale_bits = [0x1C00u16, 0x2000, 0x2400];
    let scales: Vec<u16> = (0..rows * cols / 32)
        .map(|_| scale_bits[(next_u32(&mut seed) % 3) as usize])
        .collect();
    let x: Vec<f32> = (0..cols).map(|_| next_f32(&mut seed, 0.25)).collect();
    let extra_ids_vec: Vec<u32> = vec![4010, 4025, 4050, 4088];

    let to_f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
    let to_u32_bytes = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|u| u.to_le_bytes()).collect() };

    let wq_buf = device.alloc_uninit(qs.len(), None).unwrap();
    wq_buf.upload_sync(&stream, &qs).unwrap();
    let ws_bytes: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
    let ws_buf = device.alloc_uninit(ws_bytes.len(), None).unwrap();
    ws_buf.upload_sync(&stream, &ws_bytes).unwrap();
    let x_buf = device.alloc_uninit(cols * 4, None).unwrap();
    x_buf.upload_sync(&stream, &to_f32_bytes(&x)).unwrap();
    let extra_buf = device.alloc_uninit(extra_ids_vec.len() * 4, None).unwrap();
    extra_buf.upload_sync(&stream, &to_u32_bytes(&extra_ids_vec)).unwrap();
    let n_extra_buf = device.alloc_uninit(16, None).unwrap();
    n_extra_buf
        .upload_sync(&stream, &to_u32_bytes(&[extra_ids_vec.len() as u32, 0, 0, 0]))
        .unwrap();

    let pv = device.alloc_zeroed(2048 * 4, None).unwrap();
    let pi = device.alloc_zeroed(2048 * 4, None).unwrap();
    let ps = device.alloc_zeroed(2048 * 4, None).unwrap();
    let out1 = device.alloc_zeroed(16, None).unwrap();
    let prob1 = device.alloc_zeroed(16, None).unwrap();
    let win1 = device.alloc_zeroed(16, None).unwrap();

    kernels
        .qwen4_draft_head_q8_0(
            &stream,
            wq_buf.dev_ptr(),
            ws_buf.dev_ptr(),
            n_base as u32,
            cols as u32,
            x_buf.dev_ptr(),
            extra_buf.dev_ptr(),
            n_extra_buf.dev_ptr(),
            pv.dev_ptr(),
            pi.dev_ptr(),
            ps.dev_ptr(),
            out1.dev_ptr(),
            0,
            prob1.dev_ptr(),
            win1.dev_ptr(),
        )
        .unwrap();

    let partial_top2 = device.alloc_zeroed(QWEN4_DRAFT_TOP2_PARTIAL_BYTES, None).unwrap();
    let out_top2 = device
        .alloc_zeroed(std::mem::size_of::<Qwen4DraftTop2>(), None)
        .unwrap();
    let win_top2 = device.alloc_zeroed(16, None).unwrap();

    kernels
        .qwen4_draft_head_q8_0_top2(
            &stream,
            wq_buf.dev_ptr(),
            ws_buf.dev_ptr(),
            n_base as u32,
            cols as u32,
            x_buf.dev_ptr(),
            extra_buf.dev_ptr(),
            n_extra_buf.dev_ptr(),
            partial_top2.dev_ptr(),
            out_top2.dev_ptr(),
            0,
            win_top2.dev_ptr(),
        )
        .unwrap();

    let ref_tok = out1.read_u32(&stream, 1).unwrap()[0];
    let ref_prob = prob1.read_f32(&stream, 1).unwrap()[0];
    let top2 = out_top2.read_pod::<Qwen4DraftTop2>(&stream).unwrap();
    let win2 = win_top2.read_u32(&stream, 4).unwrap();
    assert_eq!(top2.tok0, ref_tok);
    assert_ne!(top2.tok1, top2.tok0);
    assert!((top2.p0 - ref_prob).abs() < 1e-5);
    assert!(top2.p0 >= top2.p1 && top2.p1 >= 0.0 && top2.p0 + top2.p1 <= 1.0001);
    assert_eq!(win2[1], top2.tok0);
    assert_eq!(win2[2], top2.tok1);

    // 2. Width-2 depth-1 tree3 GDN recurrence bit-exact parity vs linear [t0], [t0, t1], [t0, t2].
    let (h_k, h_v, vd) = (4usize, 8usize, 128usize);
    let q_vec: Vec<f32> = (0..3 * h_k * 128).map(|_| next_f32(&mut seed, 0.2)).collect();
    let k_vec: Vec<f32> = (0..3 * h_k * 128).map(|_| next_f32(&mut seed, 0.2)).collect();
    let v_vec: Vec<f32> = (0..3 * h_v * vd).map(|_| next_f32(&mut seed, 0.5)).collect();
    let g_vec: Vec<f32> = (0..3 * h_v).map(|_| -0.05 - (next_f32(&mut seed, 0.4).abs())).collect();
    let beta_vec: Vec<f32> = (0..3 * h_v).map(|_| 0.1 + 0.7 * next_f32(&mut seed, 0.5).abs()).collect();
    let z_vec: Vec<f32> = (0..3 * h_v * vd).map(|_| next_f32(&mut seed, 0.5)).collect();
    let norm_vec: Vec<f32> = (0..vd).map(|_| 0.8 + next_f32(&mut seed, 0.2)).collect();
    let s_init: Vec<f32> = (0..h_v * vd * 128).map(|_| next_f32(&mut seed, 0.1)).collect();

    let alloc_f32 = |v: &[f32]| -> Arc<loopy_cuda::CudaBuffer> {
        let b = device.alloc_uninit(v.len() * 4, None).unwrap();
        b.upload_sync(&stream, &to_f32_bytes(v)).unwrap();
        b
    };

    let q_buf = alloc_f32(&q_vec);
    let k_buf = alloc_f32(&k_vec);
    let v_buf = alloc_f32(&v_vec);
    let g_buf = alloc_f32(&g_vec);
    let beta_buf = alloc_f32(&beta_vec);
    let z_buf = alloc_f32(&z_vec);
    let norm_buf = alloc_f32(&norm_vec);

    // Alias ssm_state_in == ssm_state_a to verify safe register-first aliasing.
    let ssm_tree_a = alloc_f32(&s_init);
    let ssm_tree_mid = device.alloc_zeroed(s_init.len() * 4, None).unwrap();
    let ssm_tree_b = device.alloc_zeroed(s_init.len() * 4, None).unwrap();
    let out_tree = device.alloc_zeroed(3 * h_v * vd * 4, None).unwrap();
    let gdn_done = device.alloc_zeroed(h_v * 4, None).unwrap();

    kernels
        .qwen4_gdn_recurrence_k128_tree3(
            &stream,
            q_buf.dev_ptr(),
            k_buf.dev_ptr(),
            v_buf.dev_ptr(),
            g_buf.dev_ptr(),
            beta_buf.dev_ptr(),
            ssm_tree_a.dev_ptr(),
            ssm_tree_mid.dev_ptr(),
            ssm_tree_a.dev_ptr(),
            ssm_tree_b.dev_ptr(),
            h_k as u32,
            h_v as u32,
            vd as u32,
            out_tree.dev_ptr(),
            z_buf.dev_ptr(),
            (h_v * vd) as u32,
            0,
            norm_buf.dev_ptr(),
            1e-6,
            gdn_done.dev_ptr(),
        )
        .unwrap();

    let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<u32>>();
    let tree_o = out_tree.read_f32(&stream, 3 * h_v * vd).unwrap();
    let tree_s_mid = ssm_tree_mid.read_f32(&stream, s_init.len()).unwrap();
    let tree_s_a = ssm_tree_a.read_f32(&stream, s_init.len()).unwrap();
    let tree_s_b = ssm_tree_b.read_f32(&stream, s_init.len()).unwrap();

    // Linear [t0] state parity.
    let ssm_ref_m = alloc_f32(&s_init);
    kernels
        .qwen4_gdn_recurrence(
            &stream,
            q_buf.dev_ptr(),
            k_buf.dev_ptr(),
            v_buf.dev_ptr(),
            g_buf.dev_ptr(),
            beta_buf.dev_ptr(),
            ssm_ref_m.dev_ptr(),
            1,
            h_k as u32,
            h_v as u32,
            128,
            vd as u32,
            0,
            0,
            0,
        )
        .unwrap();
    assert_eq!(
        bits(&tree_s_mid),
        bits(&ssm_ref_m.read_f32(&stream, s_init.len()).unwrap()),
        "tree3 mid state differs from 1-tok recurrence"
    );

    // Linear [t0, t1] output + state parity.
    let ssm_ref_a = alloc_f32(&s_init);
    let out_ref_a = device.alloc_zeroed(2 * h_v * vd * 4, None).unwrap();
    gdn_done.zero_async(&stream).unwrap();
    kernels
        .qwen4_gdn_recurrence_gated(
            &stream,
            q_buf.dev_ptr(),
            k_buf.dev_ptr(),
            v_buf.dev_ptr(),
            g_buf.dev_ptr(),
            beta_buf.dev_ptr(),
            ssm_ref_a.dev_ptr(),
            2,
            h_k as u32,
            h_v as u32,
            128,
            vd as u32,
            0,
            0,
            out_ref_a.dev_ptr(),
            z_buf.dev_ptr(),
            (h_v * vd) as u32,
            0,
            norm_buf.dev_ptr(),
            1e-6,
            gdn_done.dev_ptr(),
        )
        .unwrap();
    assert_eq!(
        bits(&tree_o[..2 * h_v * vd]),
        bits(&out_ref_a.read_f32(&stream, 2 * h_v * vd).unwrap()),
        "tree3 branch A out differs from linear [t0, t1]"
    );
    assert_eq!(
        bits(&tree_s_a),
        bits(&ssm_ref_a.read_f32(&stream, s_init.len()).unwrap()),
        "tree3 branch A state differs from linear [t0, t1]"
    );

    // Linear [t0, t2] output + state parity (compact slice copies).
    let pack2 = |src: &[f32], stride: usize| -> Vec<f32> {
        let mut v = Vec::with_capacity(2 * stride);
        v.extend_from_slice(&src[..stride]);
        v.extend_from_slice(&src[2 * stride..3 * stride]);
        v
    };
    let qb = alloc_f32(&pack2(&q_vec, h_k * 128));
    let kb = alloc_f32(&pack2(&k_vec, h_k * 128));
    let vb = alloc_f32(&pack2(&v_vec, h_v * vd));
    let gb = alloc_f32(&pack2(&g_vec, h_v));
    let bb = alloc_f32(&pack2(&beta_vec, h_v));
    let zb = alloc_f32(&pack2(&z_vec, h_v * vd));
    let ssm_ref_b = alloc_f32(&s_init);
    let out_ref_b = device.alloc_zeroed(2 * h_v * vd * 4, None).unwrap();
    gdn_done.zero_async(&stream).unwrap();
    kernels
        .qwen4_gdn_recurrence_gated(
            &stream,
            qb.dev_ptr(),
            kb.dev_ptr(),
            vb.dev_ptr(),
            gb.dev_ptr(),
            bb.dev_ptr(),
            ssm_ref_b.dev_ptr(),
            2,
            h_k as u32,
            h_v as u32,
            128,
            vd as u32,
            0,
            0,
            out_ref_b.dev_ptr(),
            zb.dev_ptr(),
            (h_v * vd) as u32,
            0,
            norm_buf.dev_ptr(),
            1e-6,
            gdn_done.dev_ptr(),
        )
        .unwrap();
    let ref_b_o = out_ref_b.read_f32(&stream, 2 * h_v * vd).unwrap();
    assert_eq!(
        bits(&tree_o[2 * h_v * vd..3 * h_v * vd]),
        bits(&ref_b_o[h_v * vd..2 * h_v * vd]),
        "tree3 branch B out differs from linear [t0, t2]"
    );
    assert_eq!(
        bits(&tree_s_b),
        bits(&ssm_ref_b.read_f32(&stream, s_init.len()).unwrap()),
        "tree3 branch B state differs from linear [t0, t2]"
    );

    // 3. GQA=8 dense QSA tree3_mode == 1 vs tree3_commit_kv(branch=2) + linear.
    let (q_heads, kv_heads, hd) = (16usize, 2usize, 256usize);
    let q_qsa: Vec<f32> = (0..3 * q_heads * hd).map(|_| next_f32(&mut seed, 0.25)).collect();
    let gate_qsa: Vec<f32> = (0..3 * q_heads * hd).map(|_| next_f32(&mut seed, 0.5)).collect();
    let kv_k_f32: Vec<f32> = (0..12 * kv_heads * hd).map(|_| next_f32(&mut seed, 0.25)).collect();
    let kv_v_f32: Vec<f32> = (0..12 * kv_heads * hd).map(|_| next_f32(&mut seed, 0.25)).collect();
    let qq_buf = alloc_f32(&q_qsa);
    let gq_buf = alloc_f32(&gate_qsa);
    let kk_buf = device.alloc_uninit(kv_k_f32.len() * 2, None).unwrap();
    kk_buf
        .upload_sync(&stream, &pack_f32_to_f16_bytes(&kv_k_f32))
        .unwrap();
    let kv_buf = device.alloc_uninit(kv_v_f32.len() * 2, None).unwrap();
    kv_buf
        .upload_sync(&stream, &pack_f32_to_f16_bytes(&kv_v_f32))
        .unwrap();
    let attn_tree = device.alloc_zeroed(3 * q_heads * hd * 4, None).unwrap();
    kernels
        .qwen4_qsa_dense_attn_gqa8_gated(
            &stream,
            qq_buf.dev_ptr(),
            kk_buf.dev_ptr(),
            kv_buf.dev_ptr(),
            3,
            q_heads as u32,
            kv_heads as u32,
            hd as u32,
            0,
            1.0 / (hd as f32).sqrt(),
            5,
            0,
            false,
            1,
            0,
            0,
            0,
            attn_tree.dev_ptr(),
            gq_buf.dev_ptr(),
        )
        .unwrap();

    let descs = [Qwen4QsaCommitDesc {
        kv_k: kk_buf.dev_ptr(),
        kv_v: kv_buf.dev_ptr(),
        k_raw: 0,
        k_pool: 0,
        idx_k_norm: 0,
    }];
    let desc_bytes = unsafe {
        std::slice::from_raw_parts(
            descs.as_ptr() as *const u8,
            std::mem::size_of::<Qwen4QsaCommitDesc>(),
        )
    };
    let desc_buf = device.alloc_uninit(desc_bytes.len(), None).unwrap();
    desc_buf.upload_sync(&stream, desc_bytes).unwrap();
    kernels
        .qwen4_qsa_tree3_commit_kv(
            &stream,
            desc_buf.dev_ptr(),
            1,
            kv_heads as u32,
            hd as u32,
            hd as u32,
            0,
            0,
            64,
            10_000_000.0,
            1e-6,
            5,
            0,
            false,
            0,
            2,
        )
        .unwrap();

    // Now kv[pos=6] holds original kv[pos=7]; linear [pos=5, pos=6] at tok=1 must match tree tok=2.
    let q_b_vec = [
        &q_qsa[..q_heads * hd],
        &q_qsa[2 * q_heads * hd..3 * q_heads * hd],
    ]
    .concat();
    let g_b_vec = [
        &gate_qsa[..q_heads * hd],
        &gate_qsa[2 * q_heads * hd..3 * q_heads * hd],
    ]
    .concat();
    let qb_qsa = alloc_f32(&q_b_vec);
    let gb_qsa = alloc_f32(&g_b_vec);
    let attn_lin_b = device.alloc_zeroed(2 * q_heads * hd * 4, None).unwrap();
    kernels
        .qwen4_qsa_dense_attn_gqa8_gated(
            &stream,
            qb_qsa.dev_ptr(),
            kk_buf.dev_ptr(),
            kv_buf.dev_ptr(),
            2,
            q_heads as u32,
            kv_heads as u32,
            hd as u32,
            0,
            1.0 / (hd as f32).sqrt(),
            5,
            0,
            false,
            0,
            0,
            0,
            0,
            attn_lin_b.dev_ptr(),
            gb_qsa.dev_ptr(),
        )
        .unwrap();

    let tree_qsa_out = attn_tree.read_f32(&stream, 3 * q_heads * hd).unwrap();
    let lin_qsa_out = attn_lin_b.read_f32(&stream, 2 * q_heads * hd).unwrap();
    assert_eq!(
        bits(&tree_qsa_out[2 * q_heads * hd..3 * q_heads * hd]),
        bits(&lin_qsa_out[q_heads * hd..2 * q_heads * hd]),
        "QSA dense GQA8 tree3_mode=1 tok=2 differs from committed branch B"
    );
}

#[test]
fn test_cuda_qwen4_cond_loop_k1_matches_off() {
    let spec = MiniQwen4Spec::default();
    let bytes = build_mini_qwen4_gguf(&spec);
    let gguf = Arc::new(GgufFile::from_bytes(bytes).expect("parse synthetic qwen4 gguf"));
    let device = Device::system_default().expect("cuda device");
    let weights =
        Arc::new(Qwen4Weights::load_from_gguf_file(device, Arc::clone(&gguf)).expect("load weights"));
    assert!(weights.has_mtp(), "MiniQwen4Spec must include built-in MTP");

    let mut engine = CudaQwen4Engine::new(Arc::clone(&weights), EngineConfig::default())
        .expect("cuda qwen4 engine");
    engine.warmup().expect("warmup");
    engine.set_cond_loop_enabled(true);

    let full_prompt: Vec<u32> = (0..16)
        .map(|i| ((i * 7 + 3) % (spec.vocab_size - 8)) as u32)
        .collect();
    for prompt in [&full_prompt[..], &full_prompt[..6]] {
        let off_cfg = GenerateConfig {
            max_tokens: 24,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Off,
            ..GenerateConfig::default()
        };
        let off_out = engine
            .generate_with_callback(prompt, &off_cfg, |_| true)
            .expect("generate off");

        let cond_cfg = GenerateConfig {
            max_tokens: 24,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Mtp { draft_len: 1 },
            ..GenerateConfig::default()
        };
        let cond_out = engine
            .generate_with_callback(prompt, &cond_cfg, |_| true)
            .expect("generate cond k1");

        assert_eq!(
            cond_out.token_ids,
            off_out.token_ids,
            "cond loop K=1 output differed for prompt len {}",
            prompt.len()
        );
    }
}

#[test]
fn test_cuda_qwen4_cond_k2_matches_off() {
    let spec = MiniQwen4Spec::default();
    let bytes = build_mini_qwen4_gguf(&spec);
    let gguf = Arc::new(GgufFile::from_bytes(bytes).expect("parse synthetic qwen4 gguf"));
    let device = Device::system_default().expect("cuda device");
    let weights =
        Arc::new(Qwen4Weights::load_from_gguf_file(device, Arc::clone(&gguf)).expect("load weights"));
    assert!(weights.has_mtp(), "MiniQwen4Spec must include built-in MTP");

    let mut engine = CudaQwen4Engine::new(Arc::clone(&weights), EngineConfig::default())
        .expect("cuda qwen4 engine");
    engine.warmup().expect("warmup");
    engine.set_cond_loop_enabled(false);
    engine.set_adaptive_k2_enabled(true);
    engine.set_cond_k2_enabled(true);

    let full_prompt: Vec<u32> = (0..16)
        .map(|i| ((i * 7 + 3) % (spec.vocab_size - 8)) as u32)
        .collect();
    for prompt in [&full_prompt[..], &full_prompt[..6]] {
        let off_cfg = GenerateConfig {
            max_tokens: 24,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Off,
            ..GenerateConfig::default()
        };
        let off_out = engine
            .generate_with_callback(prompt, &off_cfg, |_| true)
            .expect("generate off");

        let k2_cfg = GenerateConfig {
            max_tokens: 24,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Mtp { draft_len: 2 },
            ..GenerateConfig::default()
        };
        let cond_out = engine
            .generate_with_callback(prompt, &k2_cfg, |_| true)
            .expect("generate cond k2");

        assert_eq!(
            cond_out.token_ids,
            off_out.token_ids,
            "cond K2 output differed for prompt len {}",
            prompt.len()
        );
    }
}

#[test]
fn test_cuda_qwen4_tree3_matches_off() {
    let spec = MiniQwen4Spec {
        hidden_size: 512,
        n_heads: 8,
        n_kv_heads: 1,
        head_dim: 256,
        rope_dim: 64,
        ssm_state_size: 128,
        ssm_group_count: 2,
        ssm_time_step_rank: 4,
        indexer_n_heads: 2,
        indexer_head_dim: 64,
        indexer_top_k: 64,
        ..Default::default()
    };

    let bytes = build_mini_qwen4_gguf(&spec);
    let gguf = Arc::new(GgufFile::from_bytes(bytes).expect("parse synthetic qwen4 gguf"));
    let device = Device::system_default().expect("cuda device");
    let weights =
        Arc::new(Qwen4Weights::load_from_gguf_file(device, Arc::clone(&gguf)).expect("load weights"));
    assert!(weights.has_mtp(), "MiniQwen4Spec must include built-in MTP");

    let mut engine = CudaQwen4Engine::new(Arc::clone(&weights), EngineConfig::default())
        .expect("cuda qwen4 engine");
    engine.warmup().expect("warmup");
    engine.set_tree3_enabled(true);

    let full_prompt: Vec<u32> = (0..16)
        .map(|i| ((i * 7 + 3) % (spec.vocab_size - 8)) as u32)
        .collect();
    for prompt in [&full_prompt[..], &full_prompt[..6]] {
        engine.set_cond_loop_enabled(false);
        let off_cfg = GenerateConfig {
            max_tokens: 24,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Off,
            ..GenerateConfig::default()
        };
        let off_out = engine
            .generate_with_callback(prompt, &off_cfg, |_| true)
            .expect("generate off");

        let tree3_cfg = GenerateConfig {
            max_tokens: 24,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Mtp { draft_len: 1 },
            ..GenerateConfig::default()
        };
        let host_tree3_out = engine
            .generate_with_callback(prompt, &tree3_cfg, |_| true)
            .expect("generate host tree3");
        assert_eq!(
            host_tree3_out.token_ids,
            off_out.token_ids,
            "host tree3 output differed from Off for prompt len {}",
            prompt.len()
        );

        engine.set_cond_loop_enabled(true);
        let cond_tree3_out = engine
            .generate_with_callback(prompt, &tree3_cfg, |_| true)
            .expect("generate cond tree3");
        assert_eq!(
            cond_tree3_out.token_ids,
            off_out.token_ids,
            "cond loop tree3 output differed from Off for prompt len {}",
            prompt.len()
        );
    }
}

#[test]
fn test_cuda_qwen4_unified_tree3_matches_off() {
    for (top_k, prompt_len, max_tokens) in [(64usize, 16usize, 24usize), (16usize, 32usize, 36usize)] {
        let spec = MiniQwen4Spec {
            hidden_size: 512,
            n_heads: 8,
            n_kv_heads: 1,
            head_dim: 256,
            rope_dim: 64,
            ssm_state_size: 128,
            ssm_group_count: 2,
            ssm_time_step_rank: 4,
            indexer_n_heads: 2,
            indexer_head_dim: 64,
            indexer_top_k: top_k,
            ..Default::default()
        };

        let bytes = build_mini_qwen4_gguf(&spec);
        let gguf = Arc::new(GgufFile::from_bytes(bytes).expect("parse synthetic qwen4 gguf"));
        let device = Device::system_default().expect("cuda device");
        let weights = Arc::new(
            Qwen4Weights::load_from_gguf_file(device, Arc::clone(&gguf)).expect("load weights"),
        );
        assert!(weights.has_mtp(), "MiniQwen4Spec must include built-in MTP");

        let mut engine = CudaQwen4Engine::new(Arc::clone(&weights), EngineConfig::default())
            .expect("cuda qwen4 engine");
        engine.warmup().expect("warmup");

        let prompt: Vec<u32> = (0..prompt_len)
            .map(|i| ((i * 7 + 3) % (spec.vocab_size - 8)) as u32)
            .collect();
        let off_cfg = GenerateConfig {
            max_tokens,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Off,
            ..GenerateConfig::default()
        };
        let off_out = engine
            .generate_with_callback(&prompt, &off_cfg, |_| true)
            .expect("generate off");

        engine.set_unified_tree3(false);
        engine.set_tree3_enabled(true);
        engine.set_cond_loop_enabled(false);
        let tree3_cfg = GenerateConfig {
            max_tokens,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Mtp { draft_len: 1 },
            ..GenerateConfig::default()
        };
        let tree3_out = engine
            .generate_with_callback(&prompt, &tree3_cfg, |_| true)
            .expect("generate sparse tree3");
        assert_eq!(
            tree3_out.token_ids, off_out.token_ids,
            "tree3 differed from Off (top_k={top_k}, prompt_len={prompt_len})"
        );

        engine.set_tree3_enabled(false);
        engine.set_unified_tree3(true);
        engine.set_adaptive_k2_enabled(true);
        engine.set_k2_pingpong_enabled(true);
        let unified_cfg = GenerateConfig {
            max_tokens,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Mtp { draft_len: 2 },
            ..GenerateConfig::default()
        };
        let unified_out = engine
            .generate_with_callback(&prompt, &unified_cfg, |_| true)
            .expect("generate unified tree3");
        assert_eq!(
            unified_out.token_ids, off_out.token_ids,
            "unified tree3 differed from Off (top_k={top_k}, prompt_len={prompt_len})"
        );

        if top_k == 16 {
            for (p1_min, p2_min, tree3_p2_min, on_fb, label) in [
                (0.9999f32, 0.9999f32, 0.0f32, true, "p1_low_to_tree3"),
                (0.0f32, 0.9999f32, 0.0f32, true, "k2_fallback_to_tree3"),
            ] {
                let pf = engine
                    .prefill_with_mtp(&prompt, SamplingMode::Greedy, true)
                    .expect("prefill for direct unified step");
                let cur_tok = pf.next_token_id;
                assert_eq!(cur_tok, off_out.token_ids[0], "{label}: prefill token");
                let res = engine
                    .mtp_unified_step(cur_tok, p1_min, p2_min, tree3_p2_min, on_fb)
                    .expect(label);
                match res {
                    UnifiedMtpStepResult::Tree3 { d1, d2, action, .. } => {
                        let mut got = vec![cur_tok];
                        if action.accepted_tokens > 0 {
                            got.push(if action.branch == 2 { d2 } else { d1 });
                        }
                        got.push(action.bonus_tok);
                        assert_eq!(
                            got,
                            off_out.token_ids[..got.len()],
                            "{label}: tree3 direct step tokens mismatched Off"
                        );
                    }
                    UnifiedMtpStepResult::Chain { .. } => {
                        panic!("{label}: expected Tree3 branch");
                    }
                }
            }
        }
    }
}

#[test]
fn test_cuda_qwen4_adaptive_k2_matches_off() {
    let spec = MiniQwen4Spec {
        hidden_size: 512,
        n_heads: 8,
        n_kv_heads: 1,
        head_dim: 256,
        rope_dim: 64,
        ssm_state_size: 128,
        ssm_group_count: 2,
        ssm_time_step_rank: 4,
        indexer_n_heads: 2,
        indexer_head_dim: 64,
        indexer_top_k: 64,
        ..Default::default()
    };

    let bytes = build_mini_qwen4_gguf(&spec);
    let gguf = Arc::new(GgufFile::from_bytes(bytes).expect("parse synthetic qwen4 gguf"));
    let device = Device::system_default().expect("cuda device");
    let weights =
        Arc::new(Qwen4Weights::load_from_gguf_file(device, Arc::clone(&gguf)).expect("load weights"));
    assert!(weights.has_mtp(), "MiniQwen4Spec must include built-in MTP");

    let mut engine = CudaQwen4Engine::new(Arc::clone(&weights), EngineConfig::default())
        .expect("cuda qwen4 engine");
    engine.warmup().expect("warmup");
    engine.set_tree3_enabled(false);
    engine.set_cond_loop_enabled(false);
    engine.set_adaptive_k2_enabled(true);

    let full_prompt: Vec<u32> = (0..16)
        .map(|i| ((i * 7 + 3) % (spec.vocab_size - 8)) as u32)
        .collect();
    for prompt in [&full_prompt[..], &full_prompt[..6]] {
        let off_cfg = GenerateConfig {
            max_tokens: 24,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Off,
            ..GenerateConfig::default()
        };
        let off_out = engine
            .generate_with_callback(prompt, &off_cfg, |_| true)
            .expect("generate off");

        for draft_len in [1usize, 2usize] {
            let k2_cfg = GenerateConfig {
                max_tokens: 24,
                sampling: SamplingParams::greedy(),
                spec_mode: SpecMode::Mtp { draft_len },
                ..GenerateConfig::default()
            };
            let k2_out = engine
                .generate_with_callback(prompt, &k2_cfg, |_| true)
                .expect("generate adaptive k2");
            assert_eq!(
                k2_out.token_ids,
                off_out.token_ids,
                "adaptive K2 (draft_len={}) output differed from Off for prompt len {}",
                draft_len,
                prompt.len()
            );
        }
    }
}

#[test]
fn test_cuda_qwen4_k2_pingpong_matches_off() {
    let spec = MiniQwen4Spec {
        hidden_size: 512,
        n_heads: 8,
        n_kv_heads: 1,
        head_dim: 256,
        rope_dim: 64,
        ssm_state_size: 128,
        ssm_group_count: 2,
        ssm_time_step_rank: 4,
        indexer_n_heads: 2,
        indexer_head_dim: 64,
        indexer_top_k: 64,
        ..Default::default()
    };

    let bytes = build_mini_qwen4_gguf(&spec);
    let gguf = Arc::new(GgufFile::from_bytes(bytes).expect("parse synthetic qwen4 gguf"));
    let device = Device::system_default().expect("cuda device");
    let weights =
        Arc::new(Qwen4Weights::load_from_gguf_file(device, Arc::clone(&gguf)).expect("load weights"));
    assert!(weights.has_mtp(), "MiniQwen4Spec must include built-in MTP");

    let mut engine = CudaQwen4Engine::new(Arc::clone(&weights), EngineConfig::default())
        .expect("cuda qwen4 engine");
    engine.warmup().expect("warmup");
    engine.set_tree3_enabled(false);
    engine.set_cond_loop_enabled(false);
    engine.set_adaptive_k2_enabled(true);
    engine.set_k2_pingpong_enabled(true);

    let full_prompt: Vec<u32> = (0..16)
        .map(|i| ((i * 7 + 3) % (spec.vocab_size - 8)) as u32)
        .collect();
    for prompt in [&full_prompt[..], &full_prompt[..6]] {
        let off_cfg = GenerateConfig {
            max_tokens: 32,
            sampling: SamplingParams::greedy(),
            spec_mode: SpecMode::Off,
            ..GenerateConfig::default()
        };
        let off_out = engine
            .generate_with_callback(prompt, &off_cfg, |_| true)
            .expect("generate off");

        for draft_len in [1usize, 2usize] {
            let k2_cfg = GenerateConfig {
                max_tokens: 32,
                sampling: SamplingParams::greedy(),
                spec_mode: SpecMode::Mtp { draft_len },
                ..GenerateConfig::default()
            };
            let k2_out = engine
                .generate_with_callback(prompt, &k2_cfg, |_| true)
                .expect("generate k2 pingpong");
            assert_eq!(
                k2_out.token_ids,
                off_out.token_ids,
                "K2 pingpong (draft_len={}) output differed from Off for prompt len {}",
                draft_len,
                prompt.len()
            );
        }

        // Exercise all 3-bank rollback transitions (accepted=0, 1, 2 across banks 0->1->2->0) plus K=1 from bank 2.
        engine.reset().expect("reset");
        let pf = engine.prefill(prompt, SamplingMode::Greedy).expect("prefill replay");
        assert_eq!(pf.next_token_id, off_out.token_ids[0]);
        let mut got = vec![off_out.token_ids[0]];
        for step in 0..8usize {
            let pos = got.len() - 1;
            if pos + 3 > off_out.token_ids.len() {
                break;
            }
            let start = engine.seq_len();
            let cur = got[pos];
            match step % 5 {
                0 | 1 => {
                    // step 0: bank 0 -> 1; step 1: bank 1 -> 2 (n_keep = 1, mid0 = (live+1)%3)
                    let bogus = [(off_out.token_ids[pos + 1] + 1) % (spec.vocab_size as u32), 5];
                    let win = [cur, bogus[0], bogus[1]];
                    let v = engine.forward_verify_with_replay(&win, SamplingMode::Greedy).expect("v0");
                    assert_eq!(v.token_ids[0], off_out.token_ids[pos + 1]);
                    got.push(v.token_ids[0]);
                    engine.commit_verify_replay(start, 3, 1, &[], false).expect("c0");
                }
                2 => {
                    // K2 from bank 2 with n_keep = 3 (stays on bank 2)
                    let d1 = off_out.token_ids[pos + 1];
                    let d2 = off_out.token_ids[pos + 2];
                    let win = [cur, d1, d2];
                    let v = engine.forward_verify_with_replay(&win, SamplingMode::Greedy).expect("v2");
                    assert_eq!(v.token_ids[0], d1);
                    assert_eq!(v.token_ids[1], d2);
                    assert_eq!(v.token_ids[2], off_out.token_ids[pos + 3]);
                    got.push(d1);
                    got.push(d2);
                    got.push(v.token_ids[2]);
                    engine.commit_verify_replay(start, 3, 3, &[d1, d2], false).expect("c2");
                }
                3 => {
                    // K2 from bank 2 with n_keep = 2 (mid1 = (2+2)%3 = 1)
                    let d1 = off_out.token_ids[pos + 1];
                    let d2 = (off_out.token_ids[pos + 2] + 1) % (spec.vocab_size as u32);
                    let win = [cur, d1, d2];
                    let v = engine.forward_verify_with_replay(&win, SamplingMode::Greedy).expect("v1");
                    assert_eq!(v.token_ids[0], d1);
                    assert_eq!(v.token_ids[1], off_out.token_ids[pos + 2]);
                    got.push(d1);
                    got.push(v.token_ids[1]);
                    engine.commit_verify_replay(start, 3, 2, &[d1], false).expect("c1");
                }
                _ => {
                    // K1 from bank 1 with n_keep = 1 (rolls back to bank 0)
                    let d1 = (off_out.token_ids[pos + 1] + 2) % (spec.vocab_size as u32);
                    let win = [cur, d1];
                    let v = engine.forward_verify_with_replay(&win, SamplingMode::Greedy).expect("v3");
                    assert_eq!(v.token_ids[0], off_out.token_ids[pos + 1]);
                    got.push(v.token_ids[0]);
                    engine.commit_verify_replay(start, 2, 1, &[], false).expect("c3");
                }
            }
        }
        assert_eq!(got, off_out.token_ids[..got.len()]);
    }
}

/// Debug helper: on the long sparse-QSA prompt, compares the logits that predict Off token
/// `LOOPY_DEBUG_IDX` (default 8) from 1-token decode steps against 4-token verify windows.
#[test]
#[ignore]
fn debug_real_qwen4_long_sparse_margin() {
    let model_path = std::env::var("LOOPY_QWEN4_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").expect("HOME env");
            PathBuf::from(home).join(".cache/loopy/models/Qwen4-35B-A3B-Q4_K_M.gguf")
        });
    let idx: usize = std::env::var("LOOPY_DEBUG_IDX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let device = Device::system_default().expect("cuda device");
    let weights =
        Arc::new(Qwen4Weights::load_from_gguf(device, &model_path).expect("load real Qwen4"));
    let tokenizer = Tokenizer::from_gguf(weights.gguf()).expect("tokenizer");
    let mut engine = CudaQwen4Engine::new(Arc::clone(&weights), EngineConfig::default())
        .expect("cuda qwen4 engine");
    engine.warmup().expect("warmup");
    let reps = std::env::var("LOOPY_DEBUG_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(110usize);
    let long_body = "The quick brown fox jumps over the lazy dog while systems engineers optimize GPU kernels for sparse attention and gated delta networks. ".repeat(reps);
    let long_str = format_qwen4_chat(&[ChatMessage::user(long_body)], false);
    let toks = tokenizer
        .encode(&long_str, tokenizer.add_bos_token())
        .expect("encode long");
    let vocab = weights.config().vocab_size;
    let top3 = |row: &[f32]| -> String {
        let mut ids: Vec<usize> = (0..row.len()).collect();
        ids.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap());
        ids[..3]
            .iter()
            .map(|&i| format!("{i}:{:.4}", row[i]))
            .collect::<Vec<_>>()
            .join(" ")
    };

    // Off reference via 1-token steps.
    let pf = engine.prefill(&toks, SamplingMode::Greedy).expect("prefill");
    let mut off = vec![pf.next_token_id];
    let mut ref_rows: Vec<Vec<f32>> = Vec::new();
    for step in 0..idx {
        let out = engine
            .forward_window(&[off[step]], SamplingMode::Logits)
            .expect("step");
        let row = out.logits.expect("logits");
        let row = row[row.len() - vocab..].to_vec();
        off.push(greedy_argmax(&row));
        if step + 1 >= idx.saturating_sub(1) {
            eprintln!("[1tok] predicts idx {}: {}", step + 1, top3(&row));
        }
        ref_rows.push(row);
    }
    eprintln!("[1tok] off tokens {off:?}");

    for w in [2usize, 4] {
        engine.reset().expect("reset");
        engine.prefill(&toks, SamplingMode::Greedy).expect("prefill");
        // Feed off[0..idx] in windows of size w ending exactly at off[idx-1].
        let inputs = &off[..idx];
        let mut start = 0usize;
        let first = inputs.len() % w;
        let mut bounds = Vec::new();
        if first > 0 {
            bounds.push((0, first));
            start = first;
        }
        while start < inputs.len() {
            bounds.push((start, start + w));
            start += w;
        }
        let mut last_rows = String::new();
        let mut diffs = Vec::new();
        for (a, b) in bounds {
            let out = engine
                .forward_window(&inputs[a..b], SamplingMode::Logits)
                .expect("window");
            let all = out.logits.expect("logits");
            let n = b - a;
            for j in 0..n {
                let row = &all[j * vocab..(j + 1) * vocab];
                diffs.push(max_abs_diff(row, &ref_rows[a + j]));
                if a + j + 1 >= idx.saturating_sub(1) {
                    last_rows.push_str(&format!(" | predicts idx {}: {}", a + j + 1, top3(row)));
                }
            }
        }
        let diffs: Vec<String> = diffs.iter().map(|d| format!("{d:.2e}")).collect();
        eprintln!("[win{w}] max|diff| per step [{}]{last_rows}", diffs.join(" "));
    }
}

/// Debug helper: replays Off output through verify windows with oracle drafts.
/// `LOOPY_DEBUG_CORRUPT=1` makes the last draft of each window wrong, which exercises
/// partial commits (state rollback). Prints the first position where the window path
/// disagrees with Off.
#[test]
#[ignore]
fn debug_real_qwen4_oracle_verify() {
    let model_path = std::env::var("LOOPY_QWEN4_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").expect("HOME env");
            PathBuf::from(home).join(".cache/loopy/models/Qwen4-35B-A3B-Q4_K_M.gguf")
        });
    let toks: Vec<u32> = std::fs::read_to_string(std::env::var("LOOPY_DEBUG_TOKS").expect("toks"))
        .expect("read toks")
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let corrupt = std::env::var("LOOPY_DEBUG_CORRUPT").is_ok_and(|v| v == "1");
    let ks: Vec<usize> = std::env::var("LOOPY_DEBUG_KS")
        .unwrap_or_else(|_| "3".into())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let mut step = 0usize;
    let n_gen = 128usize;
    let device = Device::system_default().expect("cuda device");
    let weights =
        Arc::new(Qwen4Weights::load_from_gguf(device, &model_path).expect("load real Qwen4"));
    let vocab = weights.config().vocab_size as u32;
    let mut engine = CudaQwen4Engine::new(Arc::clone(&weights), EngineConfig::default())
        .expect("cuda qwen4 engine");
    engine.warmup().expect("warmup");

    if std::env::var("LOOPY_DEBUG_BENCH_WARMUP").is_ok_and(|v| v == "1") {
        // Same sequence as `loopy bench` runs before timed prompts (non-MTP modes).
        let warm: Vec<u32> = (0..32u32).map(|i| 10 + i).collect();
        let pf = engine.prefill_with_mtp(&warm, SamplingMode::Greedy, false).expect("warm");
        let _ = engine
            .forward_window(&[pf.next_token_id], SamplingMode::Greedy)
            .expect("warm step");
        engine.reset().expect("reset");
    }
    let cfg = GenerateConfig {
        max_tokens: n_gen,
        sampling: SamplingParams::greedy(),
        spec_mode: SpecMode::Off,
        stop_token_ids: vec![],
        ..GenerateConfig::default()
    };
    let off = engine
        .generate_with_callback(&toks, &cfg, |_| true)
        .expect("off")
        .token_ids;

    eprintln!("[generate] Off tokens {off:?}");
    for mode in [SpecMode::Suffix, SpecMode::Mtp { draft_len: 3 }, SpecMode::Auto] {
        let cfg_m = GenerateConfig {
            spec_mode: mode,
            ..cfg.clone()
        };
        let t = engine
            .generate_with_callback(&toks, &cfg_m, |_| true)
            .expect("spec")
            .token_ids;
        let d = (0..t.len().min(off.len())).find(|&j| t[j] != off[j]);
        eprintln!("[generate] {mode:?} vs Off first diff {d:?} (len {} vs {})", t.len(), off.len());
    }

    engine.reset().expect("reset");
    let pf = engine.prefill(&toks, SamplingMode::Greedy).expect("prefill");
    assert_eq!(pf.next_token_id, off[0]);
    let mut got = vec![off[0]];
    while got.len() < off.len() {
        let i = got.len() - 1;
        let cur = got[i];
        let k = ks[step % ks.len()];
        step += 1;
        if k == 0 {
            let out = engine
                .forward_window(&[cur], SamplingMode::Greedy)
                .expect("step");
            got.push(out.token_ids[0]);
            let n = got.len().min(off.len());
            if let Some(d) = (0..n).find(|&j| got[j] != off[j]) {
                eprintln!("[oracle] diverged at {d} after a 1-token step: off={} got={}", off[d], got[d]);
                return;
            }
            continue;
        }
        let mut drafts: Vec<u32> = off[i + 1..(i + 1 + k).min(off.len())].to_vec();
        if drafts.is_empty() {
            break;
        }
        if corrupt {
            let last = drafts.len() - 1;
            drafts[last] = (drafts[last] + 1) % vocab;
        }
        let start = engine.seq_len();
        let mut window = vec![cur];
        window.extend_from_slice(&drafts);
        let out = engine
            .forward_verify_with_replay(&window, SamplingMode::Greedy)
            .expect("verify");
        let mut accepted = 0;
        while accepted < drafts.len() && out.token_ids[accepted] == drafts[accepted] {
            accepted += 1;
        }
        let bonus = out.token_ids[accepted];
        got.extend_from_slice(&drafts[..accepted]);
        got.push(bonus);
        engine
            .commit_verify_replay(start, window.len(), accepted + 1, &drafts[..accepted], false)
            .expect("commit");
        let n = got.len().min(off.len());
        if let Some(d) = (0..n).find(|&j| got[j] != off[j]) {
            eprintln!(
                "[oracle] corrupt={corrupt} diverged at {d}: off={} got={} (window k={k} start pos {start}, accepted {accepted})",
                off[d], got[d]
            );
            return;
        }
    }
    eprintln!("[oracle] ks={ks:?} corrupt={corrupt} matched all {} tokens", off.len());
}

/// Prefill accuracy sweep: for each bench prompt (and several prefixes of the long ones),
/// compares chunked-prefill logits against a token-by-token decode reference.
/// The reference logits are cached in LOOPY_DEBUG_REF_DIR (default /tmp/loopy_prefill_ref) so
/// several prefill configurations (env toggles, one process each) share one reference pass.
/// Prints max|diff|, rms diff, argmax agreement and top-5 overlap per case plus an aggregate.
#[test]
#[ignore]
fn debug_real_qwen4_prefill_drift_suite() {
    let model_path = std::env::var("LOOPY_QWEN4_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").expect("HOME env");
            PathBuf::from(home).join(".cache/loopy/models/Qwen4-35B-A3B-Q4_K_M.gguf")
        });
    let label = std::env::var("LOOPY_DEBUG_LABEL").unwrap_or_else(|_| "default".into());
    let ref_dir = PathBuf::from(
        std::env::var("LOOPY_DEBUG_REF_DIR").unwrap_or_else(|_| "/tmp/loopy_prefill_ref".into()),
    );
    std::fs::create_dir_all(&ref_dir).expect("ref dir");
    let prompts_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../bench/prompts_qwen4.json");
    let pj: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(prompts_path).expect("prompts json"))
            .expect("parse prompts");
    let device = Device::system_default().expect("cuda device");
    let weights =
        Arc::new(Qwen4Weights::load_from_gguf(device, &model_path).expect("load real Qwen4"));
    let tokenizer = Tokenizer::from_gguf(weights.gguf()).expect("tokenizer");
    let mut ecfg = EngineConfig::default();
    if let Some(c) = std::env::var("LOOPY_DEBUG_CHUNK").ok().and_then(|v| v.parse().ok()) {
        ecfg.default_chunk_size = c;
    }
    let mut engine = CudaQwen4Engine::new(Arc::clone(&weights), ecfg).expect("cuda qwen4 engine");
    engine.warmup().expect("warmup");

    let read_f32 = |p: &PathBuf| -> Option<Vec<f32>> {
        let b = std::fs::read(p).ok()?;
        Some(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    };
    let top_k = |v: &[f32], k: usize| -> Vec<usize> {
        let mut idx: Vec<usize> = (0..v.len()).collect();
        idx.sort_by(|&a, &b| v[b].partial_cmp(&v[a]).unwrap());
        idx.truncate(k);
        idx
    };

    let mut sum_se = 0.0f64;
    let mut sum_n = 0.0f64;
    let mut n_cases = 0usize;
    let mut n_argmax = 0usize;
    let mut max_all = 0.0f32;
    let mut rms_list = Vec::new();
    for p in pj["prompts"].as_array().expect("prompts array") {
        let id = p["id"].as_str().unwrap();
        let text = p["formatted_prompt"].as_str().unwrap();
        let toks = tokenizer.encode(text, tokenizer.add_bos_token()).expect("encode");
        let n = toks.len();
        let mut lens: Vec<usize> = [20usize, 28, 40, 56, 80, 112, 160, 224, 320, 448, 640, 900, 1280, 1800, 2500]
            .into_iter()
            .filter(|&l| l + 8 < n)
            .collect();
        lens.push(n);
        // Reference: one stepwise pass, logits saved at every checkpoint length.
        let paths: Vec<PathBuf> =
            lens.iter().map(|l| ref_dir.join(format!("{id}_{l}.f32"))).collect();
        if paths.iter().any(|p| !p.exists()) {
            engine.reset().expect("reset");
            engine
                .prefill(&toks[..1], SamplingMode::Greedy)
                .expect("prefill first token");
            for (i, &t) in toks.iter().enumerate().skip(1) {
                let lg = engine
                    .forward_window(&[t], SamplingMode::Logits)
                    .expect("step")
                    .logits
                    .expect("logits");
                if let Some(j) = lens.iter().position(|&l| l == i + 1) {
                    let bytes: Vec<u8> = lg.iter().flat_map(|f| f.to_le_bytes()).collect();
                    std::fs::write(&paths[j], bytes).expect("write ref");
                }
            }
        }
        for (j, &l) in lens.iter().enumerate() {
            let reference = read_f32(&paths[j]).expect("read ref");
            engine.reset().expect("reset");
            let logits = engine
                .prefill(&toks[..l], SamplingMode::Logits)
                .expect("prefill")
                .logits
                .expect("logits");
            let se: f64 = logits
                .iter()
                .zip(&reference)
                .map(|(&a, &b)| ((a - b) as f64).powi(2))
                .sum();
            let rms = (se / logits.len() as f64).sqrt();
            let md = max_abs_diff(&logits, &reference);
            let am = greedy_argmax(&logits) == greedy_argmax(&reference);
            let t5a = top_k(&logits, 5);
            let t5b = top_k(&reference, 5);
            let overlap = t5a.iter().filter(|i| t5b.contains(i)).count();
            eprintln!(
                "[drift] {label} {id:14} len={l:5} max|diff|={md:.4} rms={rms:.4} argmax={} top5={overlap}/5",
                if am { "same" } else { "DIFF" }
            );
            sum_se += se;
            sum_n += logits.len() as f64;
            n_cases += 1;
            n_argmax += am as usize;
            max_all = max_all.max(md);
            rms_list.push(rms);
        }
    }
    rms_list.sort_by(|a, b| a.partial_cmp(b).unwrap());
    eprintln!(
        "[drift-summary] {label} cases={n_cases} pooled_rms={:.4} median_rms={:.4} max|diff|={max_all:.4} argmax_same={n_argmax}/{n_cases}",
        (sum_se / sum_n).sqrt(),
        rms_list[rms_list.len() / 2]
    );
}

fn rel_err(a: &[f32], reference: &[f32]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &r) in a.iter().zip(reference) {
        num += ((x - r) as f64).powi(2);
        den += (r as f64).powi(2);
    }
    (num / den.max(1e-30)).sqrt()
}

/// Per-layer cross-check of the CUDA engine against the high-precision CPU reference
/// (`CpuQwen4Model` with f64 dot-product accumulation). Feeds the comma-separated token ids in
/// `LOOPY_DEBUG_TOKS` to both engines. The CUDA side prefills the first `LOOPY_DEBUG_PREFILL`
/// tokens (default 1) in one chunk and then runs 1-token decode steps; the reference runs token
/// by token. For every token from `LOOPY_DEBUG_FROM` (default = prefill length) it compares the
/// residual streams after each attention/FFN block, the pre-LM-head hidden state and the logits,
/// and prints the mean relative error per tap, the argmax agreement and the reference margin.
/// `LOOPY_REF_ACCUM=f32` switches the reference to f32 accumulation. `LOOPY_REF_CACHE=<file>`
/// stores the reference taps and logits on the first run and reuses them afterwards (the file
/// is keyed only by the token list and LOOPY_DEBUG_FROM, so delete it when changing either).
#[test]
#[ignore]
fn debug_real_qwen4_ref_layers() {
    let model_path = std::env::var("LOOPY_QWEN4_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").expect("HOME env");
            PathBuf::from(home).join(".cache/loopy/models/Qwen4-35B-A3B-Q4_K_M.gguf")
        });
    let toks: Vec<u32> = std::fs::read_to_string(std::env::var("LOOPY_DEBUG_TOKS").expect("toks"))
        .expect("read toks")
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let n_prefill: usize = std::env::var("LOOPY_DEBUG_PREFILL")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1)
        .clamp(1, toks.len());
    let from: usize = std::env::var("LOOPY_DEBUG_FROM")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(n_prefill)
        .max(n_prefill - 1);
    let f64_accum = std::env::var("LOOPY_REF_ACCUM").map_or(true, |v| v != "f32");
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get()).min(12);
    loopy_core::set_ref_compute(threads, f64_accum);
    std::env::set_var("LOOPY_QWEN4_DEBUG_TAPS", "1");
    // LOOPY_REF_ONLY=1 with LOOPY_REF_CACHE: only build the CPU reference cache, no GPU use,
    // so the slow part can run outside a GPU job.
    let ref_only = std::env::var("LOOPY_REF_ONLY").is_ok_and(|v| v == "1");

    let mut engine = if ref_only {
        None
    } else {
        let device = Device::system_default().expect("cuda device");
        let weights =
            Arc::new(Qwen4Weights::load_from_gguf(device, &model_path).expect("load real Qwen4"));
        let mut engine = CudaQwen4Engine::new(Arc::clone(&weights), EngineConfig::default())
            .expect("cuda qwen4 engine");
        engine.warmup().expect("warmup");
        engine.reset().expect("reset");
        Some(engine)
    };

    let gguf = Arc::new(GgufFile::open(&model_path).expect("gguf"));
    let cpu = CpuQwen4Model::from_gguf(Arc::clone(&gguf)).expect("cpu model");
    let mut st = CpuQwen4State::new(cpu.config());
    let n_layers = cpu.config().n_trunk_layers;
    let n_taps = 2 * n_layers + 1;
    let hc_dim = cpu.config().hc_dim();
    let vocab = cpu.config().vocab_size;
    let tap_len = |k: usize| if k + 1 == n_taps { cpu.config().hidden_size } else { hc_dim };
    let rec_len: usize = (0..n_taps).map(tap_len).sum::<usize>() + vocab;
    let key: Vec<u32> = [toks.len() as u32, from as u32]
        .into_iter()
        .chain(toks.iter().copied())
        .collect();
    let cache_path = std::env::var("LOOPY_REF_CACHE").ok();
    let mut cached: Option<Vec<f32>> = cache_path.as_ref().and_then(|p| {
        let bytes = std::fs::read(p).ok()?;
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if words.len() < key.len() || words[..key.len()] != key[..] {
            eprintln!("[ref-layers] cache {p} does not match these tokens, recomputing");
            return None;
        }
        eprintln!("[ref-layers] using cached reference {p}");
        Some(words[key.len()..].iter().map(|&w| f32::from_bits(w)).collect())
    });
    let mut to_cache: Vec<f32> = Vec::new();
    let mut cache_off = 0usize;

    let mut sum_err = vec![0.0f64; n_taps];
    let mut max_err = vec![0.0f64; n_taps];
    let mut n_meas = 0usize;
    let mut agree = 0usize;
    let mut logit_rms_sum = 0.0f64;
    let mut rows = Vec::new();
    for (i, &t) in toks.iter().enumerate() {
        let measure = i >= from && i >= n_prefill - 1;
        // Reference (from the cache when present).
        let (ref_taps, ref_logits): (Vec<Vec<f32>>, Vec<f32>) = if let Some(c) = cached.as_ref() {
            if measure {
                let mut taps = Vec::with_capacity(n_taps);
                for k in 0..n_taps {
                    taps.push(c[cache_off..cache_off + tap_len(k)].to_vec());
                    cache_off += tap_len(k);
                }
                let lg = c[cache_off..cache_off + vocab].to_vec();
                cache_off += vocab;
                (taps, lg)
            } else {
                (Vec::new(), Vec::new())
            }
        } else {
            st.taps = if measure { Some(Vec::new()) } else { None };
            let out = if measure {
                cpu.forward_token(t, i, &mut st).expect("cpu fwd")
            } else {
                cpu.forward_token_no_logits(t, i, &mut st).expect("cpu fwd")
            };
            let taps = st.taps.take().unwrap_or_default();
            if measure && cache_path.is_some() {
                for tp in &taps {
                    to_cache.extend_from_slice(tp);
                }
                to_cache.extend_from_slice(&out.logits);
            }
            (taps, out.logits)
        };
        // CUDA.
        let Some(engine) = engine.as_mut() else {
            continue;
        };
        let gpu_logits = if i + 1 < n_prefill {
            None
        } else if i + 1 == n_prefill {
            engine
                .prefill(&toks[..n_prefill], SamplingMode::Logits)
                .expect("prefill")
                .logits
        } else {
            engine
                .forward_window(&[t], SamplingMode::Logits)
                .expect("step")
                .logits
        };
        if !measure {
            continue;
        }
        let gpu_taps = engine.read_debug_taps().expect("taps").expect("taps enabled");
        let mut errs = Vec::with_capacity(n_taps);
        for k in 0..n_taps {
            let e = rel_err(&gpu_taps[k], &ref_taps[k]);
            sum_err[k] += e;
            max_err[k] = max_err[k].max(e);
            errs.push(e);
        }
        n_meas += 1;
        let gl = gpu_logits.expect("gpu logits");
        let rl = &ref_logits;
        let (r1, g1) = (greedy_argmax(rl), greedy_argmax(&gl));
        let mut sorted: Vec<f32> = rl.clone();
        sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let margin = sorted[0] - sorted[1];
        let lrms = (rl
            .iter()
            .zip(&gl)
            .map(|(&a, &b)| ((a - b) as f64).powi(2))
            .sum::<f64>()
            / rl.len() as f64)
            .sqrt();
        logit_rms_sum += lrms;
        if r1 == g1 {
            agree += 1;
        }
        rows.push(format!(
            "[ref-layers] tok#{i:5} ref={r1:6} gpu={g1:6} {} margin={margin:.3} gap={:.3} logit_rms={lrms:.4} hidden_rel={:.2e}",
            if r1 == g1 { "ok  " } else { "DIFF" },
            rl[r1 as usize] - rl[g1 as usize],
            errs[n_taps - 1],
        ));
    }
    if cached.take().is_none() {
        if let Some(p) = &cache_path {
            let mut bytes = Vec::with_capacity((key.len() + to_cache.len()) * 4);
            for w in &key {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            for v in &to_cache {
                bytes.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            std::fs::write(p, bytes).expect("write ref cache");
            eprintln!("[ref-layers] wrote reference cache {p} ({} records of {rec_len})", to_cache.len() / rec_len.max(1));
        }
    }
    for r in &rows {
        eprintln!("{r}");
    }
    let n = n_meas.max(1) as f64;
    for l in 0..n_layers {
        eprintln!(
            "[ref-layers] layer {l:2} attn mean={:.2e} max={:.2e} | ffn mean={:.2e} max={:.2e}",
            sum_err[2 * l] / n,
            max_err[2 * l],
            sum_err[2 * l + 1] / n,
            max_err[2 * l + 1]
        );
    }
    eprintln!(
        "[ref-layers] hidden mean={:.2e} max={:.2e}; argmax agree {agree}/{n_meas}; mean logit rms diff {:.4}",
        sum_err[n_taps - 1] / n,
        max_err[n_taps - 1],
        logit_rms_sum / n
    );
}

#[test]
#[ignore]
fn bench_cuda_qwen4_d1_kernels() {
    use loopy_cuda::{CudaDevice, CudaEvent, CudaKernels, CudaQuantType, CudaQwen4MoeWeightView, CudaStream};
    use std::collections::BTreeSet;
    use std::io::{Read, Write};

    let ref_dir = std::env::temp_dir();
    let ref_a = ref_dir.join("loopy_d1_ref_a.bin");
    let ref_b = ref_dir.join("loopy_d1_ref_b.bin");
    let ref_c = ref_dir.join("loopy_d1_ref_c.bin");
    let worker = std::env::var("LOOPY_D1_WORKER").ok();
    if worker.is_none() {
        for p in [&ref_a, &ref_b, &ref_c] {
            let _ = std::fs::remove_file(p);
        }
        let exe = std::env::current_exe().expect("current_exe");
        let spawn = |tag: &str, envs: &[(&str, &str)]| {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", "bench_cuda_qwen4_d1_kernels", "--ignored", "--nocapture"]);
            cmd.env("LOOPY_D1_WORKER", tag);
            for (k, v) in envs {
                cmd.env(k, v);
            }
            let out = cmd.output().expect("spawn d1 worker");
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            if !stdout.is_empty() {
                print!("{stdout}");
            }
            if !out.status.success() {
                eprint!("{stderr}");
                panic!("d1 worker {tag} failed with {:?}", out.status);
            }
        };

        spawn("ref:all", &[
            ("LOOPY_QWEN4_DENSE_PIPE", "0"),
            ("LOOPY_QWEN4_DENSE_V2", "0"),
            ("LOOPY_QWEN4_MOE_V3", "0"),
            ("LOOPY_QWEN4_MOE_D2", "0"),
            ("LOOPY_QWEN4_HCUP_V4", "0"),
            ("LOOPY_QWEN4_HCUP_V6", "0"),
            ("LOOPY_QWEN4_HCUP_LDG256", "0"),
            ("LOOPY_QWEN4_MOE_BENCH_STAGE", "0"),
        ]);
        spawn("chk:dp=3", &[
            ("LOOPY_QWEN4_DENSE_PIPE", "3"),
            ("LOOPY_QWEN4_DENSE_V2", "0"),
            ("LOOPY_QWEN4_MOE_V3", "0"),
            ("LOOPY_QWEN4_MOE_D2", "0"),
            ("LOOPY_QWEN4_HCUP_V4", "0"),
            ("LOOPY_QWEN4_HCUP_V6", "0"),
            ("LOOPY_QWEN4_HCUP_LDG256", "0"),
            ("LOOPY_QWEN4_MOE_BENCH_STAGE", "0"),
        ]);
        for dv2 in [1, 2, 3, 4, 5, 7, 8] {
            spawn(
                &format!("chk:dv2={dv2}"),
                &[
                    ("LOOPY_QWEN4_DENSE_PIPE", "0"),
                    ("LOOPY_QWEN4_DENSE_V2", &dv2.to_string()),
                    ("LOOPY_QWEN4_MOE_V3", "0"),
                    ("LOOPY_QWEN4_MOE_D2", "0"),
                    ("LOOPY_QWEN4_HCUP_V4", "0"),
                    ("LOOPY_QWEN4_HCUP_V6", "0"),
                    ("LOOPY_QWEN4_HCUP_LDG256", "0"),
                    ("LOOPY_QWEN4_MOE_BENCH_STAGE", "0"),
                ],
            );
        }
        for hv6 in 1..=4 {
            spawn(
                &format!("chk:hv6={hv6}"),
                &[
                    ("LOOPY_QWEN4_DENSE_PIPE", "0"),
                    ("LOOPY_QWEN4_DENSE_V2", "0"),
                    ("LOOPY_QWEN4_MOE_V3", "0"),
                    ("LOOPY_QWEN4_MOE_D2", "0"),
                    ("LOOPY_QWEN4_HCUP_V4", "0"),
                    ("LOOPY_QWEN4_HCUP_V6", &hv6.to_string()),
                    ("LOOPY_QWEN4_HCUP_LDG256", "0"),
                    ("LOOPY_QWEN4_MOE_BENCH_STAGE", "0"),
                ],
            );
        }
        for md2 in 1..=3 {
            spawn(
                &format!("chk:md2={md2}"),
                &[
                    ("LOOPY_QWEN4_DENSE_PIPE", "0"),
                    ("LOOPY_QWEN4_DENSE_V2", "0"),
                    ("LOOPY_QWEN4_MOE_V3", "0"),
                    ("LOOPY_QWEN4_MOE_D2", &md2.to_string()),
                    ("LOOPY_QWEN4_HCUP_V4", "0"),
                    ("LOOPY_QWEN4_HCUP_V6", "0"),
                    ("LOOPY_QWEN4_MOE_BENCH_STAGE", "0"),
                ],
            );
            for st in [1, 2] {
                let stage_tag = if st == 1 { "gate_up" } else { "down_red" };
                spawn(
                    &format!("moe:d2={md2}:{stage_tag}"),
                    &[
                        ("LOOPY_QWEN4_MOE_V3", "0"),
                        ("LOOPY_QWEN4_MOE_D2", &md2.to_string()),
                        ("LOOPY_QWEN4_MOE_BENCH_STAGE", &st.to_string()),
                    ],
                );
            }
        }
        for st in [1, 2] {
            let stage_tag = if st == 1 { "gate_up" } else { "down_red" };
            spawn(
                &format!("moe:d2=0:{stage_tag}"),
                &[
                    ("LOOPY_QWEN4_MOE_V3", "0"),
                    ("LOOPY_QWEN4_MOE_D2", "0"),
                    ("LOOPY_QWEN4_MOE_BENCH_STAGE", &st.to_string()),
                ],
            );
        }
        for p in [&ref_a, &ref_b, &ref_c] {
            let _ = std::fs::remove_file(p);
        }
        return;
    }

    let tag = worker.unwrap();
    let is_ref = tag.starts_with("ref:");
    let only_suite_b = tag.starts_with("moe:");
    let dp_mode = std::env::var("LOOPY_QWEN4_DENSE_PIPE").unwrap_or_else(|_| "0".into());
    let dv2_mode = std::env::var("LOOPY_QWEN4_DENSE_V2").unwrap_or_else(|_| "0".into());
    let mv_mode = std::env::var("LOOPY_QWEN4_MOE_V3").unwrap_or_else(|_| "0".into());
    let md2_mode = std::env::var("LOOPY_QWEN4_MOE_D2").unwrap_or_else(|_| "0".into());
    let md3_mode = std::env::var("LOOPY_QWEN4_MOE_D3").unwrap_or_else(|_| "0".into());
    let hv_mode = std::env::var("LOOPY_QWEN4_HCUP_V4").unwrap_or_else(|_| "0".into());
    let hv6_mode = std::env::var("LOOPY_QWEN4_HCUP_V6").unwrap_or_else(|_| "0".into());

    let device = CudaDevice::new(0).expect("cuda device");
    let stream = CudaStream::new().expect("cuda stream");
    let kernels = CudaKernels::new();
    let _prev_px = CudaKernels::qwen4_set_px_override(7);

    // 128 MiB L2-eviction buffer (RTX 5090 has 96 MiB L2).
    let l2_evict = device.alloc_zeroed(128 * 1024 * 1024, Some("d1_l2_evict")).unwrap();
    let ev_start = CudaEvent::new().unwrap();
    let ev_end = CudaEvent::new().unwrap();

    let make_rng = |init: u64| {
        let mut seed = init;
        move || -> u32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        }
    };
    let as_f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
    let scale_bits = [0x1C00u16, 0x2000, 0x2400];

    let measure_us = |launch: &mut dyn FnMut()| -> f64 {
        for _ in 0..8 {
            l2_evict.zero_async(&stream).unwrap();
            launch();
        }
        stream.synchronize().unwrap();
        let reps = 40usize;
        let mut total_ms = 0.0f64;
        for _ in 0..reps {
            l2_evict.zero_async(&stream).unwrap();
            ev_start.record(&stream).unwrap();
            launch();
            ev_end.record(&stream).unwrap();
            ev_end.synchronize().unwrap();
            total_ms += CudaEvent::elapsed_ms(&ev_start, &ev_end).unwrap();
        }
        total_ms * 1000.0 / reps as f64
    };

    let write_bits = |path: &std::path::Path, data: &[u32]| {
        let mut f = std::fs::File::create(path).expect("create ref bits");
        for u in data {
            f.write_all(&u.to_le_bytes()).unwrap();
        }
    };
    let load_bits = |path: &std::path::Path| -> Vec<u32> {
        let mut f = std::fs::File::open(path).expect("open ref bits");
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).unwrap();
        buf.chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let verify_bits = |label: &str, exp: &[u32], got: &[f32]| {
        assert_eq!(exp.len(), got.len(), "[{label}] len mismatch");
        let mut mismatches = 0usize;
        for (idx, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
            if g.to_bits() != e {
                if mismatches < 4 {
                    eprintln!(
                        "D1 MISMATCH [{label}] idx={idx}: got={g} (0x{:08x}) exp={} (0x{e:08x})",
                        g.to_bits(),
                        f32::from_bits(e)
                    );
                }
                mismatches += 1;
            }
        }
        assert_eq!(mismatches, 0, "[{label}] bit-exact check failed ({mismatches} diffs)");
    };

    // Suite A: Dense Q8_0 PX GEMM
    if !only_suite_b && (is_ref || dp_mode != "0" || dv2_mode != "0") {
        let mut rnd = make_rng(0x51A7_9C3B_0001_u64);
        let mut bits_a: Vec<u32> = Vec::new();
        let ref_bits_a = if is_ref { Vec::new() } else { load_bits(&ref_a) };
        let mut cur_a = 0usize;
        let max_tok = 4usize;
        for &(rows, cols) in &[(12288usize, 2048usize), (9216, 2048), (2048, 4096)] {
            let qs: Vec<u8> = (0..rows * cols).map(|_| rnd() as u8).collect();
            let scales: Vec<u16> = (0..rows * cols / 32)
                .map(|_| scale_bits[(rnd() % 3) as usize])
                .collect();
            let x: Vec<f32> = (0..max_tok * cols)
                .map(|_| (rnd() % 20001) as f32 / 10000.0 - 1.0)
                .collect();
            let s_bytes: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
            let w_buf = device.alloc_uninit(qs.len(), None).unwrap();
            w_buf.upload_sync(&stream, &qs).unwrap();
            let s_buf = device.alloc_uninit(s_bytes.len(), None).unwrap();
            s_buf.upload_sync(&stream, &s_bytes).unwrap();
            let x_buf = device.alloc_uninit(x.len() * 4, None).unwrap();
            x_buf.upload_sync(&stream, &as_f32_bytes(&x)).unwrap();
            let out_buf = device.alloc_uninit(max_tok * rows * 4, None).unwrap();

            for n_tok in [2usize, 3, 4] {
                kernels
                    .q8_0_gemm_packed(
                        &stream,
                        w_buf.dev_ptr(),
                        s_buf.dev_ptr(),
                        rows as u32,
                        cols as u32,
                        x_buf.dev_ptr(),
                        n_tok as u32,
                        out_buf.dev_ptr(),
                    )
                    .unwrap();
                let got = out_buf.read_f32(&stream, n_tok * rows).unwrap();
                if is_ref {
                    bits_a.extend(got.iter().map(|v| v.to_bits()));
                } else {
                    verify_bits(
                        &format!("suiteA:dp={dp_mode},dv2={dv2_mode}:{rows}x{cols}:t={n_tok}"),
                        &ref_bits_a[cur_a..cur_a + got.len()],
                        &got,
                    );
                    cur_a += got.len();
                }

                let us = measure_us(&mut || {
                    kernels
                        .q8_0_gemm_packed(
                            &stream,
                            w_buf.dev_ptr(),
                            s_buf.dev_ptr(),
                            rows as u32,
                            cols as u32,
                            x_buf.dev_ptr(),
                            n_tok as u32,
                            out_buf.dev_ptr(),
                        )
                        .unwrap();
                });
                let bytes = ((rows * cols / 32) * 34 + n_tok * (cols + rows) * 4) as f64;
                let gbs = bytes / (us * 1e3);
                println!("[SuiteA dp={dp_mode} dv2={dv2_mode}] {rows:5}x{cols:<4} t={n_tok} -> {us:6.2} us | {gbs:7.1} GB/s");
            }
        }
        if is_ref {
            write_bits(&ref_a, &bits_a);
        } else {
            assert_eq!(cur_a, ref_bits_a.len(), "suiteA len mismatch");
        }
    }

    // Suite B: MoE Gate+Up + Down+Reduce (d=2048, moe_ff=512, n_experts=256, top_k=8)
    if only_suite_b || is_ref || mv_mode != "0" || md2_mode != "0" || md3_mode != "0" {
        let mut rnd = make_rng(0x51A7_9C3B_0002_u64);
        let mut bits_b: Vec<u32> = Vec::new();
        let ref_bits_b = if is_ref || only_suite_b { Vec::new() } else { load_bits(&ref_b) };
        let mut cur_b = 0usize;
        let (d, moe_ff, n_experts, top_k, max_tok) = (2048usize, 512usize, 256usize, 8usize, 4usize);
        let topk_lists: [[i32; 8]; 4] = [
            [0, 17, 34, 51, 68, 85, 102, 119],
            [0, 17, 34, 136, 153, 170, 187, 204],
            [17, 34, 136, 153, 210, 221, 232, 243],
            [0, 136, 153, 210, 22, 44, 66, 88],
        ];
        let mut exp_ids = Vec::with_capacity(max_tok * top_k);
        let mut exp_ws = Vec::with_capacity(max_tok * top_k);
        for list in topk_lists.iter().take(max_tok) {
            for (k, &eid) in list.iter().enumerate().take(top_k) {
                exp_ids.push(eid);
                exp_ws.push((16 - k) as f32 / 100.0);
            }
        }
        let mk_q4k = |rng: &mut dyn FnMut() -> u32, rows_per_exp: usize, cols: usize, n_exp: usize| -> (Vec<u8>, Vec<u8>) {
            let nb = cols / 256;
            let n_sb = n_exp * rows_per_exp * nb;
            let qs: Vec<u8> = (0..n_sb * 128).map(|_| rng() as u8).collect();
            let mut sc = Vec::with_capacity(n_sb * 16);
            for _ in 0..n_sb {
                let w0 = rng() & 0x3F3F_3F3Fu32;
                let w1 = rng() & 0x3F3F_3F3Fu32;
                let w2 = rng() & 0x3F3F_3F3Fu32;
                let d0 = scale_bits[(rng() % 3) as usize] as u32;
                let d1 = scale_bits[(rng() % 3) as usize] as u32;
                let dm = d0 | (d1 << 16);
                for w in [w0, w1, w2, dm] {
                    sc.extend_from_slice(&w.to_le_bytes());
                }
            }
            (qs, sc)
        };
        let mk_q8 = |rng: &mut dyn FnMut() -> u32, rows: usize, cols: usize| -> (Vec<u8>, Vec<u8>) {
            let qs: Vec<u8> = (0..rows * cols).map(|_| rng() as u8).collect();
            let sc: Vec<u8> = (0..rows * cols / 32)
                .flat_map(|_| scale_bits[(rng() % 3) as usize].to_le_bytes())
                .collect();
            (qs, sc)
        };

        let (g_qs, g_sc) = mk_q4k(&mut rnd, moe_ff, d, n_experts);
        let (u_qs, u_sc) = mk_q4k(&mut rnd, moe_ff, d, n_experts);
        let (d_qs, d_sc) = mk_q4k(&mut rnd, d, moe_ff, n_experts);
        let (sh_g_q, sh_g_s) = mk_q8(&mut rnd, moe_ff, d);
        let (sh_u_q, sh_u_s) = mk_q8(&mut rnd, moe_ff, d);
        let (sh_d_q, sh_d_s) = mk_q8(&mut rnd, d, moe_ff);
        let x: Vec<f32> = (0..max_tok * d)
            .map(|_| (rnd() % 20001) as f32 / 10000.0 - 1.0)
            .collect();
        let sh_gi: Vec<f32> = (0..d).map(|_| (rnd() % 201) as f32 / 1000.0 - 0.1).collect();

        let up = |b: &[u8], name: &str| {
            let buf = device.alloc_uninit(b.len(), Some(name)).unwrap();
            buf.upload_sync(&stream, b).unwrap();
            buf
        };
        let g_p0 = up(&g_qs, "d1_gp0");
        let g_p1 = up(&g_sc, "d1_gp1");
        let u_p0 = up(&u_qs, "d1_up0");
        let u_p1 = up(&u_sc, "d1_up1");
        let d_p0 = up(&d_qs, "d1_dp0");
        let d_p1 = up(&d_sc, "d1_dp1");
        let shg0 = up(&sh_g_q, "d1_shg0");
        let shg1 = up(&sh_g_s, "d1_shg1");
        let shu0 = up(&sh_u_q, "d1_shu0");
        let shu1 = up(&sh_u_s, "d1_shu1");
        let shd0 = up(&sh_d_q, "d1_shd0");
        let shd1 = up(&sh_d_s, "d1_shd1");
        let exp_b: Vec<u8> = exp_ids.iter().flat_map(|v| v.to_le_bytes()).collect();
        let eid_buf = up(&exp_b, "d1_eid");
        let ews_buf = up(&as_f32_bytes(&exp_ws), "d1_ews");
        let x_buf = up(&as_f32_bytes(&x), "d1_mx");
        let shgi_buf = up(&as_f32_bytes(&sh_gi), "d1_shgi");
        let init_inter: Vec<f32> = (0..max_tok * ((top_k + 1) * moe_ff + 8))
            .map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let slot_inter = up(&as_f32_bytes(&init_inter), "d1_inter");
        let moe_out = device.alloc_zeroed(max_tok * d * 4, Some("d1_mout")).unwrap();

        let g_view = CudaQwen4MoeWeightView { qtype: CudaQuantType::Q4_K, p0: g_p0.dev_ptr(), p1: g_p1.dev_ptr(), p2: 0, p3: 0 };
        let u_view = CudaQwen4MoeWeightView { qtype: CudaQuantType::Q4_K, p0: u_p0.dev_ptr(), p1: u_p1.dev_ptr(), p2: 0, p3: 0 };
        let d_view = CudaQwen4MoeWeightView { qtype: CudaQuantType::Q4_K, p0: d_p0.dev_ptr(), p1: d_p1.dev_ptr(), p2: 0, p3: 0 };

        for n_tok in [2usize, 3, 4] {
            if md3_mode != "0" && n_tok > 3 {
                continue;
            }
            let uniq: BTreeSet<i32> = exp_ids[..n_tok * top_k].iter().copied().collect();
            let n_uniq = uniq.len();
            let ok = kernels
                .qwen4_moe_shexp_fused(
                    &stream, eid_buf.dev_ptr(), ews_buf.dev_ptr(), n_tok as u32, top_k as u32,
                    n_experts as u32, d as u32, moe_ff as u32, x_buf.dev_ptr(),
                    g_view, u_view, d_view, shgi_buf.dev_ptr(), CudaQuantType::Q8_0,
                    (shg0.dev_ptr(), shg1.dev_ptr()), (shu0.dev_ptr(), shu1.dev_ptr()), (shd0.dev_ptr(), shd1.dev_ptr()),
                    moe_ff as u32, slot_inter.dev_ptr(), moe_out.dev_ptr(),
                )
                .unwrap();
            assert!(ok, "shexp_fused declined n_tok={n_tok}");
            if !only_suite_b {
                let got = moe_out.read_f32(&stream, n_tok * d).unwrap();
                if is_ref {
                    bits_b.extend(got.iter().map(|v| v.to_bits()));
                } else if md3_mode != "0" {
                    let exp = &ref_bits_b[cur_b..cur_b + got.len()];
                    let mut ulp_diffs = 0usize;
                    let mut t0_ulp_diffs = 0usize;
                    let mut max_abs = 0.0f32;
                    let mut max_rel = 0.0f32;
                    for (idx, (&g, &eb)) in got.iter().zip(exp.iter()).enumerate() {
                        let e = f32::from_bits(eb);
                        if g.to_bits() != eb {
                            ulp_diffs += 1;
                            if idx < d {
                                t0_ulp_diffs += 1;
                            }
                        }
                        let diff = (g - e).abs();
                        if diff > max_abs {
                            max_abs = diff;
                        }
                        let rel = diff / e.abs().max(1e-6);
                        if rel > max_rel {
                            max_rel = rel;
                        }
                    }
                    println!("[SuiteB md3={md3_mode} chk] t={n_tok} max_abs={max_abs:.2e} max_rel={max_rel:.2e} t0_ulp={t0_ulp_diffs}/{d} ulp_diffs={ulp_diffs}/{}", got.len());
                    if md3_mode == "1" {
                        verify_bits(&format!("suiteB:md3=1:t={n_tok}"), exp, &got);
                    } else {
                        assert_eq!(t0_ulp_diffs, 0, "[suiteB:md3={md3_mode}:t={n_tok}] t0_ulp={t0_ulp_diffs} != 0");
                        assert!(max_rel <= 1e-5, "[suiteB:md3={md3_mode}:t={n_tok}] max_rel={max_rel:.3e} exceeds 1e-5");
                    }
                    cur_b += got.len();
                } else {
                    verify_bits(
                        &format!("suiteB:mv={mv_mode},md2={md2_mode}:t={n_tok}"),
                        &ref_bits_b[cur_b..cur_b + got.len()],
                        &got,
                    );
                    cur_b += got.len();
                }
            }
            let us = measure_us(&mut || {
                kernels
                    .qwen4_moe_shexp_fused(
                        &stream, eid_buf.dev_ptr(), ews_buf.dev_ptr(), n_tok as u32, top_k as u32,
                        n_experts as u32, d as u32, moe_ff as u32, x_buf.dev_ptr(),
                        g_view, u_view, d_view, shgi_buf.dev_ptr(), CudaQuantType::Q8_0,
                        (shg0.dev_ptr(), shg1.dev_ptr()), (shu0.dev_ptr(), shu1.dev_ptr()), (shd0.dev_ptr(), shd1.dev_ptr()),
                        moe_ff as u32, slot_inter.dev_ptr(), moe_out.dev_ptr(),
                    )
                    .unwrap();
            });
            let gu_bytes = (2 * n_uniq * moe_ff * (d / 256) * 144 + 2 * moe_ff * (d / 32) * 34) as f64;
            let dn_bytes = (n_uniq * d * (moe_ff / 256) * 144 + d * (moe_ff / 32) * 34) as f64;
            let stage = std::env::var("LOOPY_QWEN4_MOE_BENCH_STAGE").unwrap_or_else(|_| "0".into());
            let (label, bytes) = match stage.as_str() {
                "1" => ("gate_up", gu_bytes),
                "2" => ("down_red", dn_bytes),
                _ => ("fused", gu_bytes + dn_bytes),
            };
            let gbs = bytes / (us * 1e3);
            println!("[SuiteB mv={mv_mode} md2={md2_mode} md3={md3_mode} {label:8}] t={n_tok} uniq={n_uniq:2} -> {us:6.2} us | {gbs:7.1} eff_GB/s");
        }
        if is_ref {
            write_bits(&ref_b, &bits_b);
        } else if !only_suite_b && md3_mode == "0" {
            assert_eq!(cur_b, ref_bits_b.len(), "suiteB len mismatch");
        }
    }

    // Suite C: HC Up Collapse Q8_0 (hc=4, d=2048, hc_lr=256)
    if !only_suite_b && (is_ref || hv_mode != "0" || hv6_mode != "0") {
        let mut rnd = make_rng(0x51A7_9C3B_0003_u64);
        let mut bits_c: Vec<u32> = Vec::new();
        let ref_bits_c = if is_ref { Vec::new() } else { load_bits(&ref_c) };
        let mut cur_c = 0usize;
        let (hc, d, hc_lr, lo_stride, max_tok) = (4usize, 2048usize, 256usize, 260usize, 4usize);
        let qs: Vec<u8> = (0..hc * d * hc_lr).map(|_| rnd() as u8).collect();
        let sc: Vec<u8> = (0..hc * d * hc_lr / 32)
            .flat_map(|_| scale_bits[(rnd() % 3) as usize].to_le_bytes())
            .collect();
        let lo_inj: Vec<f32> = (0..max_tok * lo_stride)
            .map(|_| (rnd() % 20001) as f32 / 10000.0 - 1.0)
            .collect();
        let xn: Vec<f32> = (0..max_tok * hc * d)
            .map(|_| (rnd() % 20001) as f32 / 10000.0 - 1.0)
            .collect();
        let w_buf = device.alloc_uninit(qs.len(), None).unwrap();
        w_buf.upload_sync(&stream, &qs).unwrap();
        let s_buf = device.alloc_uninit(sc.len(), None).unwrap();
        s_buf.upload_sync(&stream, &sc).unwrap();
        let lo_buf = device.alloc_uninit(lo_inj.len() * 4, None).unwrap();
        lo_buf.upload_sync(&stream, &as_f32_bytes(&lo_inj)).unwrap();
        let xn_buf = device.alloc_uninit(xn.len() * 4, None).unwrap();
        xn_buf.upload_sync(&stream, &as_f32_bytes(&xn)).unwrap();
        let inj_out = device.alloc_zeroed(max_tok * hc * 4, None).unwrap();
        let cur_out = device.alloc_zeroed(max_tok * d * 4, None).unwrap();

        for n_tok in [2usize, 3, 4] {
            let ran = kernels
                .qwen4_hc_up_collapse_q8_0_ntok(
                    &stream, w_buf.dev_ptr(), s_buf.dev_ptr(), hc as u32, d as u32, hc_lr as u32,
                    lo_stride as u32, lo_buf.dev_ptr(), n_tok as u32, inj_out.dev_ptr(),
                    xn_buf.dev_ptr(), cur_out.dev_ptr(),
                )
                .unwrap();
            assert!(ran, "hcup declined n_tok={n_tok}");
            let got_inj = inj_out.read_f32(&stream, n_tok * hc).unwrap();
            let got_cur = cur_out.read_f32(&stream, n_tok * d).unwrap();
            if is_ref {
                bits_c.extend(got_inj.iter().map(|v| v.to_bits()));
                bits_c.extend(got_cur.iter().map(|v| v.to_bits()));
            } else {
                verify_bits(
                    &format!("suiteC:hv={hv_mode},hv6={hv6_mode}:inj:t={n_tok}"),
                    &ref_bits_c[cur_c..cur_c + got_inj.len()],
                    &got_inj,
                );
                cur_c += got_inj.len();
                verify_bits(
                    &format!("suiteC:hv={hv_mode},hv6={hv6_mode}:cur:t={n_tok}"),
                    &ref_bits_c[cur_c..cur_c + got_cur.len()],
                    &got_cur,
                );
                cur_c += got_cur.len();
            }

            let us = measure_us(&mut || {
                kernels
                    .qwen4_hc_up_collapse_q8_0_ntok(
                        &stream, w_buf.dev_ptr(), s_buf.dev_ptr(), hc as u32, d as u32, hc_lr as u32,
                        lo_stride as u32, lo_buf.dev_ptr(), n_tok as u32, inj_out.dev_ptr(),
                        xn_buf.dev_ptr(), cur_out.dev_ptr(),
                    )
                    .unwrap();
            });
            let bytes = ((hc * d * hc_lr / 32) * 34 + n_tok * (lo_stride + (hc + 1) * d) * 4) as f64;
            let gbs = bytes / (us * 1e3);
            println!("[SuiteC hv={hv_mode} hv6={hv6_mode}] {hc}x{d}x{hc_lr} t={n_tok} -> {us:6.2} us | {gbs:7.1} GB/s");
        }
        if is_ref {
            write_bits(&ref_c, &bits_c);
        } else {
            assert_eq!(cur_c, ref_bits_c.len(), "suiteC len mismatch");
        }
    }
}

#[test]
fn test_cuda_qwen4_lmh_prune4_bit_exact() {
    let device = loopy_cuda::CudaDevice::new(0).expect("cuda");
    let stream = loopy_cuda::CudaStream::new().expect("stream");
    let kernels = loopy_cuda::CudaKernels::new();
    let _prev_px = loopy_cuda::CudaKernels::qwen4_set_px_override(7);

    let (n_rows, n_cols) = (248_320usize, 2048usize);
    let n_blocks = n_cols / 32;
    let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
    let mut rnd = || -> u32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };

    let mut w_qs = vec![0u8; n_rows * n_cols];
    for chunk in w_qs.chunks_exact_mut(4) {
        chunk.copy_from_slice(&rnd().to_le_bytes());
    }
    let scale_bits = [0x1C00u16, 0x2000, 0x2400, 0x2800];
    let mut w_scales = vec![0u16; n_rows * n_blocks];
    for s in &mut w_scales {
        *s = scale_bits[(rnd() % 4) as usize];
    }
    // Zero-scale row + deliberate near-tie pair near the end of the vocabulary.
    for b in 0..n_blocks {
        w_scales[17 * n_blocks + b] = 0;
        let a = (n_rows - 101) * n_blocks + b;
        let c = (n_rows - 100) * n_blocks + b;
        w_scales[a] = 0x3800; // 0.5
        w_scales[c] = 0x3800;
    }
    let tie_a = (n_rows - 101) * n_cols;
    let tie_b = (n_rows - 100) * n_cols;
    w_qs[tie_a..tie_a + n_cols].fill(0x20u8);
    w_qs[tie_b..tie_b + n_cols].fill(0x20u8);
    w_qs[tie_b] = 0x21u8; // slightly higher or exact near-tie depending on x sign

    let s_bytes: Vec<u8> = w_scales.iter().flat_map(|s| s.to_le_bytes()).collect();
    let qs_dev = device.alloc_uninit(w_qs.len(), Some("t_p4_qs")).unwrap();
    qs_dev.upload_sync(&stream, &w_qs).unwrap();
    let sc_dev = device.alloc_uninit(s_bytes.len(), Some("t_p4_sc")).unwrap();
    sc_dev.upload_sync(&stream, &s_bytes).unwrap();
    let hi_dev = device.alloc_uninit(n_rows * (n_cols / 2), Some("t_p4_hi")).unwrap();
    let rnorm_dev = device.alloc_uninit(n_rows * 2, Some("t_p4_rn")).unwrap();
    kernels
        .qwen4_split_q8_0_bitplane4(
            &stream,
            qs_dev.dev_ptr(),
            sc_dev.dev_ptr(),
            n_rows as u32,
            n_cols as u32,
            hi_dev.dev_ptr(),
            rnorm_dev.dev_ptr(),
        )
        .unwrap();

    // Strong x aligned with row (n_rows - 101) / (n_rows - 100) for near-tie tests, plus random x.
    let mut x = vec![0.0f32; 4 * n_cols];
    for j in 0..n_cols {
        x[j] = if j == 0 { 0.0001 } else { 1.0 }; // makes tie_b beat tie_a by ~0.00005!
        x[n_cols + j] = if j == 0 { -0.0001 } else { 1.0 }; // makes tie_a beat tie_b!
        x[2 * n_cols + j] = if j == 0 { 0.0 } else { 1.0 }; // exact tie between tie_a and tie_b -> must pick smaller ID!
        x[3 * n_cols + j] = ((rnd() % 20001) as f32 / 10000.0) - 1.0;
    }
    let x_bytes: Vec<u8> = x.iter().flat_map(|f| f.to_le_bytes()).collect();
    let x_dev = device.alloc_uninit(x_bytes.len(), Some("t_p4_x")).unwrap();
    x_dev.upload_sync(&stream, &x_bytes).unwrap();

    let seed_toks_dev = device.alloc_uninit(16, Some("t_p4_seeds")).unwrap();
    let seeds_bytes: Vec<u8> = [0u32, (n_rows - 101) as u32, 42u32, 7u32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    seed_toks_dev.upload_sync(&stream, &seeds_bytes).unwrap();

    let xnorm_dev = device.alloc_zeroed(64, Some("t_p4_xn")).unwrap();
    let lb_dev = device.alloc_zeroed(64, Some("t_p4_lb")).unwrap();
    let pvals_dev = device.alloc_zeroed(4 * 2048 * 4, Some("t_p4_pv")).unwrap();
    let pidxs_dev = device.alloc_zeroed(4 * 2048 * 4, Some("t_p4_pi")).unwrap();
    let done_dev = device.alloc_zeroed(16, Some("t_p4_done")).unwrap();
    let out_ref_dev = device.alloc_zeroed(16, Some("t_p4_oref")).unwrap();
    let out_p4_dev = device.alloc_zeroed(16, Some("t_p4_op4")).unwrap();

    for &n_tok in &[1usize, 2, 3, 4] {
        kernels
            .lm_head_q8_0_argmax_fused(
                &stream,
                qs_dev.dev_ptr(),
                sc_dev.dev_ptr(),
                n_rows as u32,
                n_cols as u32,
                x_dev.dev_ptr(),
                n_tok as u32,
                pvals_dev.dev_ptr(),
                pidxs_dev.dev_ptr(),
                out_ref_dev.dev_ptr(),
                0,
                false,
                done_dev.dev_ptr(),
            )
            .unwrap();
        let ref_ids = out_ref_dev.read_u32(&stream, n_tok).unwrap();

        kernels
            .lm_head_q8_0_argmax_prune4(
                &stream,
                qs_dev.dev_ptr(),
                sc_dev.dev_ptr(),
                hi_dev.dev_ptr(),
                rnorm_dev.dev_ptr(),
                n_rows as u32,
                n_cols as u32,
                x_dev.dev_ptr(),
                n_tok as u32,
                if n_tok > 1 { seed_toks_dev.dev_ptr() } else { 0 },
                xnorm_dev.dev_ptr(),
                lb_dev.dev_ptr(),
                pvals_dev.dev_ptr(),
                pidxs_dev.dev_ptr(),
                out_p4_dev.dev_ptr(),
                0,
                false,
                done_dev.dev_ptr(),
            )
            .unwrap();
        let p4_ids = out_p4_dev.read_u32(&stream, n_tok).unwrap();

        assert_eq!(p4_ids, ref_ids, "prune4 mismatch for n_tok={n_tok}");
    }
}

#[test]
fn test_cuda_qwen4_moe_d4_parity() {
    let device = loopy_cuda::CudaDevice::new(0).expect("cuda");
    let stream = loopy_cuda::CudaStream::new().expect("stream");
    let kernels = loopy_cuda::CudaKernels::new();
    let _prev_px = loopy_cuda::CudaKernels::qwen4_set_px_override(7);

    let (n_experts, top_k, d, moe_ff) = (32usize, 8usize, 2048usize, 512usize);
    let mut seed = 0xD1CE_CAFE_BEEF_1234_u64;
    let mut rnd = || -> u32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let rand_bytes = |n: usize, r: &mut dyn FnMut() -> u32| -> Vec<u8> {
        let mut v = vec![0u8; n];
        for c in v.chunks_exact_mut(4) {
            c.copy_from_slice(&r().to_le_bytes());
        }
        v
    };
    let scale_bits = [0x1C00u16, 0x2000, 0x2400, 0x2800];
    let rand_f16 = |n: usize, r: &mut dyn FnMut() -> u32| -> Vec<u8> {
        (0..n)
            .flat_map(|_| scale_bits[(r() % 4) as usize].to_le_bytes())
            .collect()
    };
    let rand_q4k_scdm = |n_blk: usize, r: &mut dyn FnMut() -> u32| -> Vec<u8> {
        let mut v = Vec::with_capacity(n_blk * 16);
        for _ in 0..n_blk {
            v.extend_from_slice(&(r() & 0x3F3F_3F3F).to_le_bytes());
            v.extend_from_slice(&(r() & 0x3F3F_3F3F).to_le_bytes());
            v.extend_from_slice(&r().to_le_bytes());
            v.extend_from_slice(&scale_bits[(r() % 4) as usize].to_le_bytes());
            v.extend_from_slice(&scale_bits[(r() % 4) as usize].to_le_bytes());
        }
        v
    };

    // Gate & Up weights: Q4_K [n_experts, moe_ff, d]
    let gu_nb = d / 256;
    let gu_rows = n_experts * moe_ff;
    let g_qs = device.alloc_uninit(gu_rows * gu_nb * 128, Some("m4_gqs")).unwrap();
    g_qs.upload_sync(&stream, &rand_bytes(g_qs.len(), &mut rnd)).unwrap();
    let g_sc = device.alloc_uninit(gu_rows * gu_nb * 16, Some("m4_gsc")).unwrap();
    g_sc.upload_sync(&stream, &rand_q4k_scdm(gu_rows * gu_nb, &mut rnd)).unwrap();
    let u_qs = device.alloc_uninit(gu_rows * gu_nb * 128, Some("m4_uqs")).unwrap();
    u_qs.upload_sync(&stream, &rand_bytes(u_qs.len(), &mut rnd)).unwrap();
    let u_sc = device.alloc_uninit(gu_rows * gu_nb * 16, Some("m4_usc")).unwrap();
    u_sc.upload_sync(&stream, &rand_q4k_scdm(gu_rows * gu_nb, &mut rnd)).unwrap();

    // Down Q4_K: [n_experts, d, moe_ff]
    let dn_nb = moe_ff / 256;
    let dn_rows = n_experts * d;
    let d4k_qs = device.alloc_uninit(dn_rows * dn_nb * 128, Some("m4_d4qs")).unwrap();
    d4k_qs.upload_sync(&stream, &rand_bytes(d4k_qs.len(), &mut rnd)).unwrap();
    let d4k_sc = device.alloc_uninit(dn_rows * dn_nb * 16, Some("m4_d4sc")).unwrap();
    d4k_sc.upload_sync(&stream, &rand_q4k_scdm(dn_rows * dn_nb, &mut rnd)).unwrap();

    // Down Q6_K: [n_experts, d, moe_ff]
    let d6k_ql = device.alloc_uninit(dn_rows * dn_nb * 128, Some("m4_d6ql")).unwrap();
    d6k_ql.upload_sync(&stream, &rand_bytes(d6k_ql.len(), &mut rnd)).unwrap();
    let d6k_qh = device.alloc_uninit(dn_rows * dn_nb * 64, Some("m4_d6qh")).unwrap();
    d6k_qh.upload_sync(&stream, &rand_bytes(d6k_qh.len(), &mut rnd)).unwrap();
    let d6k_sc = device.alloc_uninit(dn_rows * dn_nb * 16, Some("m4_d6sc")).unwrap();
    d6k_sc.upload_sync(&stream, &rand_bytes(d6k_sc.len(), &mut rnd)).unwrap();
    let d6k_d = device.alloc_uninit(dn_rows * dn_nb * 2, Some("m4_d6d")).unwrap();
    d6k_d.upload_sync(&stream, &rand_f16(dn_rows * dn_nb, &mut rnd)).unwrap();

    // Shared expert: Q8_0 [moe_ff, d] / [d, moe_ff]
    let sh_gu_nb = d / 32;
    let sh_dn_nb = moe_ff / 32;
    let sh_g_qs = device.alloc_uninit(moe_ff * sh_gu_nb * 32, Some("m4_sgqs")).unwrap();
    sh_g_qs.upload_sync(&stream, &rand_bytes(sh_g_qs.len(), &mut rnd)).unwrap();
    let sh_g_sc = device.alloc_uninit(moe_ff * sh_gu_nb * 2, Some("m4_sgsc")).unwrap();
    sh_g_sc.upload_sync(&stream, &rand_f16(moe_ff * sh_gu_nb, &mut rnd)).unwrap();
    let sh_u_qs = device.alloc_uninit(moe_ff * sh_gu_nb * 32, Some("m4_suqs")).unwrap();
    sh_u_qs.upload_sync(&stream, &rand_bytes(sh_u_qs.len(), &mut rnd)).unwrap();
    let sh_u_sc = device.alloc_uninit(moe_ff * sh_gu_nb * 2, Some("m4_susc")).unwrap();
    sh_u_sc.upload_sync(&stream, &rand_f16(moe_ff * sh_gu_nb, &mut rnd)).unwrap();
    let sh_d_qs = device.alloc_uninit(d * sh_dn_nb * 32, Some("m4_sdqs")).unwrap();
    sh_d_qs.upload_sync(&stream, &rand_bytes(sh_d_qs.len(), &mut rnd)).unwrap();
    let sh_d_sc = device.alloc_uninit(d * sh_dn_nb * 2, Some("m4_sdsc")).unwrap();
    sh_d_sc.upload_sync(&stream, &rand_f16(d * sh_dn_nb, &mut rnd)).unwrap();
    let sh_gate_inp_f32: Vec<f32> = (0..d).map(|_| ((rnd() % 2001) as f32 / 1000.0) - 1.0).collect();
    let sh_gate_inp = device.alloc_uninit(d * 4, Some("m4_sginp")).unwrap();
    sh_gate_inp
        .upload_sync(&stream, &sh_gate_inp_f32.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
        .unwrap();

    // Inputs, routing with overlap + duplicate slot within token 0.
    let x_f32: Vec<f32> = (0..4 * d).map(|_| ((rnd() % 2001) as f32 / 1000.0) - 1.0).collect();
    let x_dev = device.alloc_uninit(x_f32.len() * 4, Some("m4_x")).unwrap();
    x_dev
        .upload_sync(&stream, &x_f32.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
        .unwrap();

    let experts_host: [i32; 32] = [
        3, 5, 7, 3, 11, 13, 17, 19,
        3, 5, 7, 9, 11, 13, 21, 23,
        3, 7, 11, 15, 21, 25, 27, 29,
        5, 9, 15, 19, 23, 27, 30, 31,
    ];
    let weights_host: [f32; 32] = [0.125; 32];
    let exp_dev = device.alloc_uninit(experts_host.len() * 4, Some("m4_exp")).unwrap();
    exp_dev
        .upload_sync(&stream, &experts_host.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
        .unwrap();
    let w_dev = device.alloc_uninit(weights_host.len() * 4, Some("m4_w")).unwrap();
    w_dev
        .upload_sync(&stream, &weights_host.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
        .unwrap();

    let inter_dev = device.alloc_zeroed(4 * ((top_k + 1) * moe_ff + 4) * 4, Some("m4_int")).unwrap();
    let d4_scratch = device.alloc_zeroed(512 * 1024, Some("m4_d4s")).unwrap();
    let out_ref_dev = device.alloc_zeroed(4 * d * 4, Some("m4_oref")).unwrap();
    let out_d4_dev = device.alloc_zeroed(4 * d * 4, Some("m4_od4")).unwrap();

    let gate_view = loopy_cuda::CudaQwen4MoeWeightView {
        qtype: loopy_cuda::CudaQuantType::Q4_K,
        p0: g_qs.dev_ptr(),
        p1: g_sc.dev_ptr(),
        p2: 0,
        p3: 0,
    };
    let up_view = loopy_cuda::CudaQwen4MoeWeightView {
        qtype: loopy_cuda::CudaQuantType::Q4_K,
        p0: u_qs.dev_ptr(),
        p1: u_sc.dev_ptr(),
        p2: 0,
        p3: 0,
    };
    let dn_q4k = loopy_cuda::CudaQwen4MoeWeightView {
        qtype: loopy_cuda::CudaQuantType::Q4_K,
        p0: d4k_qs.dev_ptr(),
        p1: d4k_sc.dev_ptr(),
        p2: 0,
        p3: 0,
    };
    let dn_q6k = loopy_cuda::CudaQwen4MoeWeightView {
        qtype: loopy_cuda::CudaQuantType::Q6_K,
        p0: d6k_ql.dev_ptr(),
        p1: d6k_qh.dev_ptr(),
        p2: d6k_sc.dev_ptr(),
        p3: d6k_d.dev_ptr(),
    };

    let x_small_f32: Vec<f32> = x_f32.iter().map(|&v| v * 0.01).collect();
    let x_small_dev = device.alloc_uninit(x_small_f32.len() * 4, Some("m4_xs")).unwrap();
    x_small_dev
        .upload_sync(
            &stream,
            &x_small_f32.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap();

    let up_q6k = loopy_cuda::CudaQwen4MoeWeightView {
        qtype: loopy_cuda::CudaQuantType::Q6_K,
        p0: d6k_ql.dev_ptr(),
        p1: d6k_qh.dev_ptr(),
        p2: d6k_sc.dev_ptr(),
        p3: d6k_d.dev_ptr(),
    };

    for (label, up_v, down_view) in [
        ("Q4_K", up_view, dn_q4k),
        ("Q6_K", up_view, dn_q6k),
        ("MixedQ6Up", up_q6k, dn_q6k),
    ] {
        for &n_tok in &[2usize, 3, 4] {
            for (scale_label, x_ptr, abs_tol) in [
                ("full", x_dev.dev_ptr(), None),
                ("small", x_small_dev.dev_ptr(), Some(1e-3f32)),
            ] {
                let ok_ref = kernels
                    .qwen4_moe_shexp_fused(
                        &stream,
                        exp_dev.dev_ptr(),
                        w_dev.dev_ptr(),
                        n_tok as u32,
                        top_k as u32,
                        n_experts as u32,
                        d as u32,
                        moe_ff as u32,
                        x_ptr,
                        gate_view,
                        up_v,
                        down_view,
                        sh_gate_inp.dev_ptr(),
                        loopy_cuda::CudaQuantType::Q8_0,
                        (sh_g_qs.dev_ptr(), sh_g_sc.dev_ptr()),
                        (sh_u_qs.dev_ptr(), sh_u_sc.dev_ptr()),
                        (sh_d_qs.dev_ptr(), sh_d_sc.dev_ptr()),
                        moe_ff as u32,
                        inter_dev.dev_ptr(),
                        out_ref_dev.dev_ptr(),
                    )
                    .unwrap();
                assert!(ok_ref, "ref failed for {label} {scale_label} t={n_tok}");

                let ok_d4 = kernels
                    .qwen4_moe_shexp_fused_d4(
                        &stream,
                        exp_dev.dev_ptr(),
                        w_dev.dev_ptr(),
                        n_tok as u32,
                        top_k as u32,
                        n_experts as u32,
                        d as u32,
                        moe_ff as u32,
                        x_ptr,
                        gate_view,
                        up_v,
                        down_view,
                        sh_gate_inp.dev_ptr(),
                        loopy_cuda::CudaQuantType::Q8_0,
                        (sh_g_qs.dev_ptr(), sh_g_sc.dev_ptr()),
                        (sh_u_qs.dev_ptr(), sh_u_sc.dev_ptr()),
                        (sh_d_qs.dev_ptr(), sh_d_sc.dev_ptr()),
                        moe_ff as u32,
                        inter_dev.dev_ptr(),
                        out_d4_dev.dev_ptr(),
                        d4_scratch.dev_ptr(),
                    )
                    .unwrap();
                assert!(ok_d4, "d4 skipped for {label} {scale_label} t={n_tok} (ensure LOOPY_QWEN4_MOE_D4=1)");

                let ref_out = out_ref_dev.read_f32(&stream, n_tok * d).unwrap();
                let d4_out = out_d4_dev.read_f32(&stream, n_tok * d).unwrap();
                let mut max_abs = 0.0f32;
                let mut max_rel = 0.0f32;
                let mut max_ref_mag = 0.0f32;
                let mut worst_idx = 0usize;
                let mut worst_rel_idx = 0usize;
                for (i, (&a, &b)) in ref_out.iter().zip(d4_out.iter()).enumerate() {
                    let abs_d = (a - b).abs();
                    let denom = a.abs().max(b.abs()).max(1.0);
                    let rel_d = abs_d / denom;
                    max_ref_mag = max_ref_mag.max(a.abs());
                    if abs_d > max_abs {
                        max_abs = abs_d;
                        worst_idx = i;
                    }
                    if rel_d > max_rel {
                        max_rel = rel_d;
                        worst_rel_idx = i;
                    }
                }
                let norm_rel = max_abs / max_ref_mag.max(1.0);
                eprintln!(
                    "[moe_d4] {label} {scale_label} t={n_tok}: max_abs={max_abs:.6e} norm_rel={norm_rel:.6e} max_rel={max_rel:.6e} max_ref_mag={max_ref_mag:.6e} worst_abs=({worst_idx}, ref={}, d4={}) worst_rel=({worst_rel_idx}, ref={}, d4={})",
                    ref_out[worst_idx],
                    d4_out[worst_idx],
                    ref_out[worst_rel_idx],
                    d4_out[worst_rel_idx],
                );
                assert!(
                    norm_rel < 1e-5,
                    "moe_d4 norm_rel mismatch for {label} {scale_label} t={n_tok}: norm_rel={norm_rel} max_abs={max_abs}"
                );
                if let Some(tol) = abs_tol {
                    assert!(
                        max_abs < tol,
                        "moe_d4 abs mismatch for {label} {scale_label} t={n_tok}: max_abs={max_abs}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_cuda_qwen4_hc_postnorm_down_parity() {
    use loopy_cuda::{CudaDevice, CudaKernels, CudaStream};
    let device = CudaDevice::new(0).expect("cuda device");
    let stream = CudaStream::new().expect("stream");
    let kernels = CudaKernels::new();
    let _prev_px = CudaKernels::qwen4_set_px_override(7);

    let (hc, d, hc_lr, max_tok) = (4usize, 2048usize, 256usize, 16usize);
    let hc_dim = hc * d;
    let eps = 1e-6f32;
    let mut seed = 0x51A7_C0DE_9876_u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let mut unit = move || (rnd() % 20001) as f32 / 10000.0 - 1.0;
    let as_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
    let scale_bits = [0x1C00u16, 0x2000, 0x2400];

    let max_rows = hc_lr + hc;
    let w_qs: Vec<u8> = (0..max_rows * hc_dim).map(|_| rnd() as u8).collect();
    let w_scales: Vec<u16> = (0..max_rows * hc_dim / 32)
        .map(|_| scale_bits[(rnd() % 3) as usize])
        .collect();
    let norm_w: Vec<f32> = (0..hc_dim).map(|_| 0.5 + 0.5 * unit()).collect();
    let res_init: Vec<f32> = (0..max_tok * hc_dim).map(|_| unit()).collect();
    let block_out: Vec<f32> = (0..max_tok * d).map(|_| unit()).collect();
    let in_inject: Vec<f32> = (0..max_tok * hc).map(|_| unit()).collect();

    let w_qs_buf = device.alloc_uninit(w_qs.len(), Some("pnd_qs")).unwrap();
    w_qs_buf.upload_sync(&stream, &w_qs).unwrap();
    let w_sc_bytes: Vec<u8> = w_scales.iter().flat_map(|s| s.to_le_bytes()).collect();
    let w_sc_buf = device.alloc_uninit(w_sc_bytes.len(), Some("pnd_sc")).unwrap();
    w_sc_buf.upload_sync(&stream, &w_sc_bytes).unwrap();
    let norm_buf = device.alloc_uninit(norm_w.len() * 4, Some("pnd_nw")).unwrap();
    norm_buf.upload_sync(&stream, &as_bytes(&norm_w)).unwrap();
    let block_out_buf = device.alloc_uninit(block_out.len() * 4, Some("pnd_bo")).unwrap();
    block_out_buf.upload_sync(&stream, &as_bytes(&block_out)).unwrap();
    let inj_buf = device.alloc_uninit(in_inject.len() * 4, Some("pnd_inj")).unwrap();
    inj_buf.upload_sync(&stream, &as_bytes(&in_inject)).unwrap();

    let res_ref = device.alloc_uninit(max_tok * hc_dim * 4, Some("pnd_rref")).unwrap();
    let res_in = device.alloc_uninit(max_tok * hc_dim * 4, Some("pnd_rin")).unwrap();
    let res_out = device.alloc_uninit(max_tok * hc_dim * 4, Some("pnd_rout")).unwrap();
    let xn_ref = device.alloc_uninit(max_tok * hc_dim * 4, Some("pnd_xref")).unwrap();
    let xn_fused = device.alloc_uninit(max_tok * hc_dim * 4, Some("pnd_xfus")).unwrap();
    let out_ref = device.alloc_uninit(max_tok * max_rows * 4, Some("pnd_oref")).unwrap();
    let out_fused = device.alloc_uninit(max_tok * max_rows * 4, Some("pnd_ofus")).unwrap();

    for &mode in &[1u32, 2u32] {
        for &n_rows in &[256usize, 260usize] {
            for &fuse_post in &[false, true] {
                for &n_tok in &[1usize, 2, 3, 4] {
                    let res_bytes = as_bytes(&res_init[..n_tok * hc_dim]);
                    res_ref.upload_sync(&stream, &res_bytes).unwrap();
                    res_in.upload_sync(&stream, &res_bytes).unwrap();
                    res_out.zero_async(&stream).unwrap();
                    xn_ref.zero_async(&stream).unwrap();
                    xn_fused.zero_async(&stream).unwrap();
                    out_ref.zero_async(&stream).unwrap();
                    out_fused.zero_async(&stream).unwrap();

                    if fuse_post {
                        kernels
                            .qwen4_hc_post_combine_rmsnorm(
                                &stream,
                                res_ref.dev_ptr(),
                                block_out_buf.dev_ptr(),
                                inj_buf.dev_ptr(),
                                norm_buf.dev_ptr(),
                                n_tok as u32,
                                hc as u32,
                                d as u32,
                                eps,
                                xn_ref.dev_ptr(),
                            )
                            .unwrap();
                    } else {
                        kernels
                            .qwen4_grouped_rmsnorm(
                                &stream,
                                res_ref.dev_ptr(),
                                norm_buf.dev_ptr(),
                                n_tok as u32,
                                hc as u32,
                                d as u32,
                                eps,
                                xn_ref.dev_ptr(),
                            )
                            .unwrap();
                    }
                    kernels
                        .q8_0_gemm_packed(
                            &stream,
                            w_qs_buf.dev_ptr(),
                            w_sc_buf.dev_ptr(),
                            n_rows as u32,
                            hc_dim as u32,
                            xn_ref.dev_ptr(),
                            n_tok as u32,
                            out_ref.dev_ptr(),
                        )
                        .unwrap();

                    let ok = kernels
                        .qwen4_hc_postnorm_down_q8_0(
                            &stream,
                            res_in.dev_ptr(),
                            if fuse_post { res_out.dev_ptr() } else { 0 },
                            if fuse_post { block_out_buf.dev_ptr() } else { 0 },
                            if fuse_post { inj_buf.dev_ptr() } else { 0 },
                            norm_buf.dev_ptr(),
                            w_qs_buf.dev_ptr(),
                            w_sc_buf.dev_ptr(),
                            n_rows as u32,
                            n_tok as u32,
                            hc as u32,
                            d as u32,
                            eps,
                            u32::from(fuse_post),
                            xn_fused.dev_ptr(),
                            out_fused.dev_ptr(),
                            mode,
                        )
                        .unwrap();
                    assert!(
                        ok,
                        "hc_postnorm_down skipped mode={mode} rows={n_rows} fp={fuse_post} t={n_tok}"
                    );

                    let check = |a: &[f32], b: &[f32], label: &str| {
                        let mut max_d = 0.0f32;
                        for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
                            let diff = (x - y).abs();
                            if diff > max_d {
                                max_d = diff;
                            }
                            assert!(
                                diff < 1e-4,
                                "hc_postnorm_down {label} mode={mode} rows={n_rows} fp={fuse_post} t={n_tok}@{i}: ref={x} fused={y} diff={diff}"
                            );
                        }
                        max_d
                    };
                    if fuse_post {
                        let rr = res_ref.read_f32(&stream, n_tok * hc_dim).unwrap();
                        let rf = res_out.read_f32(&stream, n_tok * hc_dim).unwrap();
                        check(&rr, &rf, "res_hc_out");
                    }
                    let xr = xn_ref.read_f32(&stream, n_tok * hc_dim).unwrap();
                    let xf = xn_fused.read_f32(&stream, n_tok * hc_dim).unwrap();
                    let max_xn = check(&xr, &xf, "hc_xn");

                    let or = out_ref.read_f32(&stream, n_tok * n_rows).unwrap();
                    let of = out_fused.read_f32(&stream, n_tok * n_rows).unwrap();
                    let max_out = check(&or, &of, "hc_lo_inject");
                    if n_tok == 4 && n_rows == 260 {
                        eprintln!(
                            "[hc_postnorm_down] mode={mode} rows={n_rows} fp={fuse_post} t={n_tok}: max_xn={max_xn:.2e} max_out={max_out:.2e}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn test_cuda_qwen4_draft_head_prune4_parity() {
    let device = loopy_cuda::CudaDevice::new(0).expect("cuda");
    let stream = loopy_cuda::CudaStream::new().expect("stream");
    let kernels = loopy_cuda::CudaKernels::new();
    let _prev_px = loopy_cuda::CudaKernels::qwen4_set_px_override(7);

    let (n_rows, n_cols) = (16_384usize, 2048usize);
    let n_blocks = n_cols / 32;
    let mut seed = 0xD4AF_7B17_E042_u64;
    let mut rnd = || -> u32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };

    let mut w_qs = vec![0u8; n_rows * n_cols];
    for chunk in w_qs.chunks_exact_mut(4) {
        chunk.copy_from_slice(&rnd().to_le_bytes());
    }
    let scale_bits = [0x1C00u16, 0x2000, 0x2400];
    let mut w_scales = vec![0u16; n_rows * n_blocks];
    for s in &mut w_scales {
        *s = scale_bits[(rnd() % 3) as usize];
    }
    // Near-tie extra row above n_base + exact-tie pair inside n_base.
    let n_base = 8192usize;
    let extra_winner = n_base + 501;
    for b in 0..n_blocks {
        w_scales[extra_winner * n_blocks + b] = 0x2C00; // slightly larger scale so it cleanly wins when included
        w_scales[4090 * n_blocks + b] = 0x2800;
        w_scales[4091 * n_blocks + b] = 0x2800;
    }
    w_qs[extra_winner * n_cols..(extra_winner + 1) * n_cols].fill(0x28u8);
    w_qs[4090 * n_cols..4091 * n_cols].fill(0x28u8);
    w_qs[4091 * n_cols..4092 * n_cols].fill(0x28u8);

    let qs_dev = device.alloc_uninit(w_qs.len(), Some("dhp4_qs")).unwrap();
    qs_dev.upload_sync(&stream, &w_qs).unwrap();
    let sc_bytes: Vec<u8> = w_scales.iter().flat_map(|s| s.to_le_bytes()).collect();
    let sc_dev = device.alloc_uninit(sc_bytes.len(), Some("dhp4_sc")).unwrap();
    sc_dev.upload_sync(&stream, &sc_bytes).unwrap();
    let hi_dev = device.alloc_uninit(n_rows * (n_cols / 2), Some("dhp4_hi")).unwrap();
    let rnorm_dev = device.alloc_uninit(n_rows * 2, Some("dhp4_rn")).unwrap();
    kernels
        .qwen4_split_q8_0_bitplane4(
            &stream,
            qs_dev.dev_ptr(),
            sc_dev.dev_ptr(),
            n_rows as u32,
            n_cols as u32,
            hi_dev.dev_ptr(),
            rnorm_dev.dev_ptr(),
        )
        .unwrap();

    let mut x = vec![0.0f32; n_cols];
    for (j, slot) in x.iter_mut().enumerate() {
        *slot = if j < 64 {
            0.05
        } else {
            ((rnd() % 20001) as f32 / 10000.0 - 1.0) * 0.01
        };
    }
    let x_bytes: Vec<u8> = x.iter().flat_map(|f| f.to_le_bytes()).collect();
    let x_dev = device.alloc_uninit(x_bytes.len(), Some("dhp4_x")).unwrap();
    x_dev.upload_sync(&stream, &x_bytes).unwrap();

    let extra_ids_vec: Vec<u32> = (0..128)
        .map(|i| if i == 17 { extra_winner as u32 } else { (n_base + 10 + i * 7) as u32 })
        .collect();
    let extra_bytes: Vec<u8> = extra_ids_vec.iter().flat_map(|v| v.to_le_bytes()).collect();
    let extra_dev = device.alloc_uninit(extra_bytes.len(), Some("dhp4_ex")).unwrap();
    extra_dev.upload_sync(&stream, &extra_bytes).unwrap();
    let n_extra_dev = device.alloc_zeroed(16, Some("dhp4_nex")).unwrap();
    n_extra_dev
        .upload_sync(&stream, &(extra_ids_vec.len() as u32).to_le_bytes())
        .unwrap();

    let xnorm_dev = device.alloc_zeroed(64, Some("dhp4_xn")).unwrap();
    let lb_dev = device.alloc_zeroed(64, Some("dhp4_lb")).unwrap();
    let pvals_dev = device.alloc_zeroed(2048 * 4, Some("dhp4_pv")).unwrap();
    let pidxs_dev = device.alloc_zeroed(2048 * 4, Some("dhp4_pi")).unwrap();
    let psums_dev = device.alloc_zeroed(2048 * 4, Some("dhp4_ps")).unwrap();
    let done_dev = device.alloc_zeroed(16, Some("dhp4_done")).unwrap();
    let out_ref_dev = device.alloc_zeroed(16, Some("dhp4_oref")).unwrap();
    let out_p4_dev = device.alloc_zeroed(16, Some("dhp4_op4")).unwrap();
    let probs_ref_dev = device.alloc_zeroed(256, Some("dhp4_pref")).unwrap();
    let probs_p4_dev = device.alloc_zeroed(256, Some("dhp4_pp4")).unwrap();

    for &(use_extra, expected_tok) in &[(false, 4090u32), (true, extra_winner as u32)] {
        let ex_ptr = if use_extra { extra_dev.dev_ptr() } else { 0 };
        let nex_ptr = if use_extra { n_extra_dev.dev_ptr() } else { 0 };

        kernels
            .qwen4_draft_head_q8_0(
                &stream,
                qs_dev.dev_ptr(),
                sc_dev.dev_ptr(),
                n_base as u32,
                n_cols as u32,
                x_dev.dev_ptr(),
                ex_ptr,
                nex_ptr,
                pvals_dev.dev_ptr(),
                pidxs_dev.dev_ptr(),
                psums_dev.dev_ptr(),
                out_ref_dev.dev_ptr(),
                0,
                probs_ref_dev.dev_ptr(),
                0,
            )
            .unwrap();
        let ref_tok = out_ref_dev.read_u32(&stream, 1).unwrap()[0];
        let ref_prob = probs_ref_dev.read_f32(&stream, 1).unwrap()[0];

        let ok = kernels
            .qwen4_draft_head_prune4(
                &stream,
                qs_dev.dev_ptr(),
                sc_dev.dev_ptr(),
                hi_dev.dev_ptr(),
                rnorm_dev.dev_ptr(),
                n_base as u32,
                n_rows as u32,
                n_cols as u32,
                x_dev.dev_ptr(),
                ex_ptr,
                nex_ptr,
                xnorm_dev.dev_ptr(),
                lb_dev.dev_ptr(),
                pvals_dev.dev_ptr(),
                pidxs_dev.dev_ptr(),
                psums_dev.dev_ptr(),
                done_dev.dev_ptr(),
                out_p4_dev.dev_ptr(),
                0,
                probs_p4_dev.dev_ptr(),
                0,
            )
            .unwrap();
        assert!(ok, "draft_head_prune4 returned skipped for use_extra={use_extra}");
        let p4_tok = out_p4_dev.read_u32(&stream, 1).unwrap()[0];
        let p4_prob = probs_p4_dev.read_f32(&stream, 1).unwrap()[0];
        let pdiff = (p4_prob - ref_prob).abs();
        eprintln!(
            "[draft_head_prune4] use_extra={use_extra}: ref_tok={ref_tok} p4_tok={p4_tok} (expected={expected_tok}) ref_p={ref_prob:.5} p4_p={p4_prob:.5} pdiff={pdiff:.5}"
        );
        assert_eq!(ref_tok, expected_tok, "ref_tok mismatch");
        assert_eq!(p4_tok, ref_tok, "prune4 top1_tok mismatch vs q8_0");
        assert!(pdiff < 0.05, "prune4 prob delta too large: {pdiff}");
    }
}

#[test]
fn test_cuda_qwen4_ple_gather_batched_parity() {
    use loopy_core::PleHasher;
    use loopy_cuda::{CudaDevice, CudaKernels, CudaStream};

    let device = CudaDevice::new(0).expect("cuda");
    let stream = CudaStream::new().expect("stream");
    let kernels = CudaKernels::new();

    let mut seed = 0x51E0_CAFE_1234_5679_u64;
    let mut rnd = || -> u32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };

    let head_dim = 64usize;
    let ngram_size = 5usize;
    let heads_per_ngram = 4usize;
    let n_heads = (ngram_size - 1) * heads_per_ngram; // 16
    let n_rows = 256usize;
    let eos = 2u32;
    let max_slots = 16usize;
    let hist_slot_stride = 32usize;
    let ple_scale = 0.5f32;

    let layer_multipliers = vec![6364136223846793005u64, 3935559000370003845, 2685821657736338717, 1181783497276652981, 7664345821815920749];
    let head_offsets: Vec<u64> = (0..n_heads).map(|h| (h as u64) * 11 % 128).collect();
    let head_vocab_sizes: Vec<u64> = (0..n_heads).map(|h| 64 + ((h as u64) * 7 % 64)).collect();
    let hasher = PleHasher {
        ngram_size,
        heads_per_ngram,
        head_dim,
        eos_token_id: eos,
        layer_multipliers: layer_multipliers.clone(),
        head_offsets: head_offsets.clone(),
        head_vocab_sizes: head_vocab_sizes.clone(),
    };

    let mut params_u64 = Vec::with_capacity(ngram_size + 2 * n_heads);
    params_u64.extend_from_slice(&layer_multipliers);
    params_u64.extend_from_slice(&head_offsets);
    params_u64.extend_from_slice(&head_vocab_sizes);
    let params_bytes: Vec<u8> = params_u64.iter().flat_map(|v| v.to_le_bytes()).collect();
    let params_dev = device.alloc_uninit(params_bytes.len(), Some("pleb_params")).unwrap();
    params_dev.upload_sync(&stream, &params_bytes).unwrap();

    // Distinct prefix histories per slot (lengths 0..7), including internal `eos` and decode-time `eos`.
    let mut slot_histories: Vec<Vec<u32>> = Vec::with_capacity(max_slots);
    let mut step_toks: Vec<u32> = Vec::with_capacity(max_slots);
    for s in 0..max_slots {
        let pre_len = s % 8;
        let mut h = Vec::with_capacity(pre_len + 1);
        for k in 0..pre_len {
            let tok = if s % 4 == 1 && k + 1 == pre_len / 2 {
                eos
            } else {
                100 + (s as u32) * 37 + (k as u32) * 13
            };
            h.push(tok);
        }
        let cur = if s == 5 { eos } else { 5000 + (s as u32) * 19 };
        step_toks.push(cur);
        slot_histories.push(h);
    }

    // Q8_0 (ggml_type = 8) with unit 1.0f16 scales to verify PleHasher::hash_position directly,
    // plus F16 (ggml_type = 1) with arbitrary non-zero F16 bit patterns against 1-slot window gather.
    let q8_blocks_per_row = head_dim / 32;
    let q8_row_bytes = q8_blocks_per_row * 34;
    let mut q8_table = vec![0u8; n_rows * q8_row_bytes];
    for r in 0..n_rows {
        for b in 0..q8_blocks_per_row {
            let off = r * q8_row_bytes + b * 34;
            q8_table[off..off + 2].copy_from_slice(&0x3C00u16.to_le_bytes()); // 1.0f
            for i in 0..32 {
                q8_table[off + 2 + i] = ((r as i32 * 5 + b as i32 * 17 + i as i32 - 64) as i8) as u8;
            }
        }
    }
    let q8_table_dev = device.alloc_uninit(q8_table.len(), Some("pleb_q8")).unwrap();
    q8_table_dev.upload_sync(&stream, &q8_table).unwrap();

    let f16_scale_bits = [0x1C00u16, 0x2000, 0x2400, 0x2800, 0x3800, 0x3C00, 0xBC00, 0xA400];
    let f16_row_bytes = head_dim * 2;
    let f16_table: Vec<u8> = (0..n_rows * head_dim)
        .flat_map(|_| f16_scale_bits[(rnd() % f16_scale_bits.len() as u32) as usize].to_le_bytes())
        .collect();
    let f16_table_dev = device.alloc_uninit(f16_table.len(), Some("pleb_f16")).unwrap();
    f16_table_dev.upload_sync(&stream, &f16_table).unwrap();

    let hist_bat_dev = device.alloc_zeroed(max_slots * hist_slot_stride * 4, Some("pleb_hist")).unwrap();
    let hist_ref_dev = device.alloc_zeroed(hist_slot_stride * 4, Some("pleb_href")).unwrap();
    let tok_single_dev = device.alloc_uninit(16, Some("pleb_ts")).unwrap();
    let out_single_dev = device.alloc_uninit(n_heads * head_dim * 4, Some("pleb_os")).unwrap();
    let out_bat_dev = device.alloc_uninit(max_slots * n_heads * head_dim * 4, Some("pleb_ob")).unwrap();

    let slot_order: [u32; 16] = [11, 3, 15, 0, 7, 12, 5, 9, 2, 14, 1, 8, 6, 13, 4, 10];
    let batch_slots_bytes: Vec<u8> = slot_order.iter().flat_map(|v| v.to_le_bytes()).collect();
    let batch_pos_vec: Vec<u32> = slot_order.iter().map(|&s| slot_histories[s as usize].len() as u32).collect();
    let batch_pos_bytes: Vec<u8> = batch_pos_vec.iter().flat_map(|v| v.to_le_bytes()).collect();
    let batch_toks_vec: Vec<u32> = slot_order.iter().map(|&s| step_toks[s as usize]).collect();
    let batch_toks_bytes: Vec<u8> = batch_toks_vec.iter().flat_map(|v| v.to_le_bytes()).collect();

    let bslots_dev = device.alloc_uninit(batch_slots_bytes.len(), Some("pleb_bs")).unwrap();
    bslots_dev.upload_sync(&stream, &batch_slots_bytes).unwrap();
    let bpos_dev = device.alloc_uninit(batch_pos_bytes.len(), Some("pleb_bp")).unwrap();
    bpos_dev.upload_sync(&stream, &batch_pos_bytes).unwrap();
    let btoks_dev = device.alloc_uninit(batch_toks_bytes.len(), Some("pleb_bt")).unwrap();
    btoks_dev.upload_sync(&stream, &batch_toks_bytes).unwrap();

    for (label, table_ptr, ggml_type, row_bytes, verify_cpu_q8) in [
        ("Q8_0", q8_table_dev.dev_ptr(), 8i32, q8_row_bytes as u64, true),
        ("F16", f16_table_dev.dev_ptr(), 1i32, f16_row_bytes as u64, false),
    ] {
        // Upload slot histories into batched `hist_bat_dev` (prefix tokens at indices 0..pre_len).
        let mut host_hist = vec![0u32; max_slots * hist_slot_stride];
        for (s, h) in slot_histories.iter().enumerate() {
            host_hist[s * hist_slot_stride..s * hist_slot_stride + h.len()].copy_from_slice(h);
        }
        hist_bat_dev
            .upload_sync(&stream, &host_hist.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
            .unwrap();

        kernels
            .qwen4_ple_gather_batched(
                &stream,
                table_ptr,
                ggml_type,
                row_bytes,
                n_rows as u64,
                head_dim as u32,
                n_heads as u32,
                heads_per_ngram as u32,
                ngram_size as u32,
                eos,
                params_dev.dev_ptr(),
                hist_bat_dev.dev_ptr(),
                hist_slot_stride as u64,
                bpos_dev.dev_ptr(),
                bslots_dev.dev_ptr(),
                btoks_dev.dev_ptr(),
                max_slots as u32,
                ple_scale,
                out_bat_dev.dev_ptr(),
            )
            .unwrap();
        let bat_out = out_bat_dev.read_f32(&stream, max_slots * n_heads * head_dim).unwrap();
        let updated_hist = hist_bat_dev.read_u32(&stream, max_slots * hist_slot_stride).unwrap();

        for (t, &slot) in slot_order.iter().enumerate() {
            let s = slot as usize;
            let pos = slot_histories[s].len();
            assert_eq!(
                updated_hist[s * hist_slot_stride + pos],
                step_toks[s],
                "{label} slot={s} hist[{pos}] not updated by qwen4_ple_gather_batched"
            );

            // Reference 1: single-stream `qwen4_ple_gather_window` on standalone `hist_ref_dev`.
            let mut single_hist = vec![0u32; hist_slot_stride];
            single_hist[..pos].copy_from_slice(&slot_histories[s]);
            hist_ref_dev
                .upload_sync(&stream, &single_hist.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
                .unwrap();
            tok_single_dev
                .upload_sync(&stream, &step_toks[s].to_le_bytes())
                .unwrap();
            kernels
                .qwen4_ple_gather_window(
                    &stream,
                    table_ptr,
                    ggml_type,
                    row_bytes,
                    n_rows as u64,
                    head_dim as u32,
                    n_heads as u32,
                    heads_per_ngram as u32,
                    ngram_size as u32,
                    eos,
                    params_dev.dev_ptr(),
                    hist_ref_dev.dev_ptr(),
                    0,
                    pos as u32,
                    1,
                    ple_scale,
                    out_single_dev.dev_ptr(),
                    tok_single_dev.dev_ptr(),
                )
                .unwrap();
            let single_out = out_single_dev.read_f32(&stream, n_heads * head_dim).unwrap();
            let got_slice = &bat_out[t * n_heads * head_dim..(t + 1) * n_heads * head_dim];
            let mm: usize = got_slice
                .iter()
                .zip(&single_out)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(mm, 0, "{label} t={t} slot={s} pos={pos}: {mm} ULP mismatches vs qwen4_ple_gather_window");

            if verify_cpu_q8 {
                let mut full_hist = slot_histories[s].clone();
                full_hist.push(step_toks[s]);
                let cpu_rows = hasher.hash_rows(&full_hist, pos).unwrap();
                for h in 0..n_heads {
                    let row = cpu_rows[h] as usize;
                    for e in 0..head_dim {
                        let got = got_slice[h * head_dim + e];
                        if row >= n_rows {
                            assert_eq!(got, 0.0, "oob row expected 0.0");
                        } else {
                            let b = e / 32;
                            let j = e % 32;
                            let q = q8_table[row * q8_row_bytes + b * 34 + 2 + j] as i8 as f32;
                            let expected = q * ple_scale;
                            assert_eq!(
                                got.to_bits(),
                                expected.to_bits(),
                                "{label} t={t} slot={s} h={h} e={e}: got={got} expected={expected}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn test_cuda_qwen4_moe_batch16_dedup_parity() {
    let device = loopy_cuda::CudaDevice::new(0).expect("cuda");
    let stream = loopy_cuda::CudaStream::new().expect("stream");
    let kernels = loopy_cuda::CudaKernels::new();
    kernels.qwen4_quant_warmup(&stream).expect("quant warmup");
    let prev_px = loopy_cuda::CudaKernels::qwen4_set_px_override(7);
    struct PxGuard(i32);
    impl Drop for PxGuard {
        fn drop(&mut self) {
            loopy_cuda::CudaKernels::qwen4_set_px_override(self.0);
        }
    }
    let _px_guard = PxGuard(prev_px);

    let (n_experts, top_k, d, moe_ff) = (32usize, 8usize, 2048usize, 512usize);
    let max_tok = 16usize;
    let mut seed = 0xB16D_ED0B_CAFE_4321_u64;
    let mut rnd = || -> u32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let rand_bytes = |n: usize, r: &mut dyn FnMut() -> u32| -> Vec<u8> {
        let mut v = vec![0u8; n];
        for c in v.chunks_exact_mut(4) {
            c.copy_from_slice(&r().to_le_bytes());
        }
        v
    };
    let scale_bits = [0x1C00u16, 0x2000, 0x2400, 0x2800];
    let rand_f16 = |n: usize, r: &mut dyn FnMut() -> u32| -> Vec<u8> {
        (0..n)
            .flat_map(|_| scale_bits[(r() % 4) as usize].to_le_bytes())
            .collect()
    };
    let rand_q4k_scdm = |n_blk: usize, r: &mut dyn FnMut() -> u32| -> Vec<u8> {
        let mut v = Vec::with_capacity(n_blk * 16);
        for _ in 0..n_blk {
            v.extend_from_slice(&(r() & 0x3F3F_3F3F).to_le_bytes());
            v.extend_from_slice(&(r() & 0x3F3F_3F3F).to_le_bytes());
            v.extend_from_slice(&r().to_le_bytes());
            v.extend_from_slice(&scale_bits[(r() % 4) as usize].to_le_bytes());
            v.extend_from_slice(&scale_bits[(r() % 4) as usize].to_le_bytes());
        }
        v
    };

    let gu_nb = d / 256;
    let gu_rows = n_experts * moe_ff;
    let g_qs = device.alloc_uninit(gu_rows * gu_nb * 128, Some("mb16_gqs")).unwrap();
    g_qs.upload_sync(&stream, &rand_bytes(g_qs.len(), &mut rnd)).unwrap();
    let g_sc = device.alloc_uninit(gu_rows * gu_nb * 16, Some("mb16_gsc")).unwrap();
    g_sc.upload_sync(&stream, &rand_q4k_scdm(gu_rows * gu_nb, &mut rnd)).unwrap();
    let u_qs = device.alloc_uninit(gu_rows * gu_nb * 128, Some("mb16_uqs")).unwrap();
    u_qs.upload_sync(&stream, &rand_bytes(u_qs.len(), &mut rnd)).unwrap();
    let u_sc = device.alloc_uninit(gu_rows * gu_nb * 16, Some("mb16_usc")).unwrap();
    u_sc.upload_sync(&stream, &rand_q4k_scdm(gu_rows * gu_nb, &mut rnd)).unwrap();
    let u6k_ql = device.alloc_uninit(gu_rows * gu_nb * 128, Some("mb16_u6ql")).unwrap();
    u6k_ql.upload_sync(&stream, &rand_bytes(u6k_ql.len(), &mut rnd)).unwrap();
    let u6k_qh = device.alloc_uninit(gu_rows * gu_nb * 64, Some("mb16_u6qh")).unwrap();
    u6k_qh.upload_sync(&stream, &rand_bytes(u6k_qh.len(), &mut rnd)).unwrap();
    let u6k_sc = device.alloc_uninit(gu_rows * gu_nb * 16, Some("mb16_u6sc")).unwrap();
    u6k_sc.upload_sync(&stream, &rand_bytes(u6k_sc.len(), &mut rnd)).unwrap();
    let u6k_d = device.alloc_uninit(gu_rows * gu_nb * 2, Some("mb16_u6d")).unwrap();
    u6k_d.upload_sync(&stream, &rand_f16(gu_rows * gu_nb, &mut rnd)).unwrap();

    let dn_nb = moe_ff / 256;
    let dn_rows = n_experts * d;
    let d4k_qs = device.alloc_uninit(dn_rows * dn_nb * 128, Some("mb16_d4qs")).unwrap();
    d4k_qs.upload_sync(&stream, &rand_bytes(d4k_qs.len(), &mut rnd)).unwrap();
    let d4k_sc = device.alloc_uninit(dn_rows * dn_nb * 16, Some("mb16_d4sc")).unwrap();
    d4k_sc.upload_sync(&stream, &rand_q4k_scdm(dn_rows * dn_nb, &mut rnd)).unwrap();

    let d6k_ql = device.alloc_uninit(dn_rows * dn_nb * 128, Some("mb16_d6ql")).unwrap();
    d6k_ql.upload_sync(&stream, &rand_bytes(d6k_ql.len(), &mut rnd)).unwrap();
    let d6k_qh = device.alloc_uninit(dn_rows * dn_nb * 64, Some("mb16_d6qh")).unwrap();
    d6k_qh.upload_sync(&stream, &rand_bytes(d6k_qh.len(), &mut rnd)).unwrap();
    let d6k_sc = device.alloc_uninit(dn_rows * dn_nb * 16, Some("mb16_d6sc")).unwrap();
    d6k_sc.upload_sync(&stream, &rand_bytes(d6k_sc.len(), &mut rnd)).unwrap();
    let d6k_d = device.alloc_uninit(dn_rows * dn_nb * 2, Some("mb16_d6d")).unwrap();
    d6k_d.upload_sync(&stream, &rand_f16(dn_rows * dn_nb, &mut rnd)).unwrap();

    let sh_gu_nb = d / 32;
    let sh_dn_nb = moe_ff / 32;
    let sh_g_qs = device.alloc_uninit(moe_ff * sh_gu_nb * 32, Some("mb16_sgqs")).unwrap();
    sh_g_qs.upload_sync(&stream, &rand_bytes(sh_g_qs.len(), &mut rnd)).unwrap();
    let sh_g_sc = device.alloc_uninit(moe_ff * sh_gu_nb * 2, Some("mb16_sgsc")).unwrap();
    sh_g_sc.upload_sync(&stream, &rand_f16(moe_ff * sh_gu_nb, &mut rnd)).unwrap();
    let sh_u_qs = device.alloc_uninit(moe_ff * sh_gu_nb * 32, Some("mb16_suqs")).unwrap();
    sh_u_qs.upload_sync(&stream, &rand_bytes(sh_u_qs.len(), &mut rnd)).unwrap();
    let sh_u_sc = device.alloc_uninit(moe_ff * sh_gu_nb * 2, Some("mb16_susc")).unwrap();
    sh_u_sc.upload_sync(&stream, &rand_f16(moe_ff * sh_gu_nb, &mut rnd)).unwrap();
    let sh_d_qs = device.alloc_uninit(d * sh_dn_nb * 32, Some("mb16_sdqs")).unwrap();
    sh_d_qs.upload_sync(&stream, &rand_bytes(sh_d_qs.len(), &mut rnd)).unwrap();
    let sh_d_sc = device.alloc_uninit(d * sh_dn_nb * 2, Some("mb16_sdsc")).unwrap();
    sh_d_sc.upload_sync(&stream, &rand_f16(d * sh_dn_nb, &mut rnd)).unwrap();
    let sh_gate_inp_f32: Vec<f32> = (0..d).map(|_| ((rnd() % 2001) as f32 / 1000.0) - 1.0).collect();
    let sh_gate_inp = device.alloc_uninit(d * 4, Some("mb16_sginp")).unwrap();
    sh_gate_inp
        .upload_sync(&stream, &sh_gate_inp_f32.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
        .unwrap();

    let x_f32: Vec<f32> = (0..max_tok * d).map(|_| ((rnd() % 2001) as f32 / 1000.0) - 1.0).collect();
    let x_dev = device.alloc_uninit(x_f32.len() * 4, Some("mb16_x")).unwrap();
    x_dev
        .upload_sync(&stream, &x_f32.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
        .unwrap();
    let x_small_f32: Vec<f32> = x_f32.iter().map(|&v| v * 0.01).collect();
    let x_small_dev = device.alloc_uninit(x_small_f32.len() * 4, Some("mb16_xs")).unwrap();
    x_small_dev
        .upload_sync(&stream, &x_small_f32.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
        .unwrap();

    // 16 tokens x 8 experts, overlapping heavily + duplicate expert slots inside token 0 and token 9.
    let mut experts_host = vec![0i32; max_tok * top_k];
    for t in 0..max_tok {
        for s in 0..top_k {
            experts_host[t * top_k + s] = ((t * 3 + s * 5 + 3) % n_experts) as i32;
        }
    }
    experts_host[3] = experts_host[0];
    experts_host[9 * top_k + 4] = experts_host[9 * top_k + 1];
    let exp_dev = device.alloc_uninit(experts_host.len() * 4, Some("mb16_exp")).unwrap();
    exp_dev
        .upload_sync(&stream, &experts_host.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
        .unwrap();

    let weights_host: Vec<f32> = (0..max_tok * top_k).map(|i| 0.04 + ((i % 9) as f32) * 0.025).collect();
    let w_dev = device.alloc_uninit(weights_host.len() * 4, Some("mb16_w")).unwrap();
    w_dev
        .upload_sync(&stream, &weights_host.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
        .unwrap();

    let inter_dev = device
        .alloc_uninit((max_tok * ((top_k + 1) * moe_ff + 1)) * 4, Some("mb16_int"))
        .unwrap();
    let slot_out_dev = device
        .alloc_uninit((max_tok * (top_k + 1) * d) * 4, Some("mb16_sout"))
        .unwrap();
    let plan_dev = device.alloc_zeroed(loopy_cuda::QWEN4_MOE_PLAN_BYTES, Some("mb16_plan")).unwrap();
    let out_ref_dev = device.alloc_zeroed(d * 4, Some("mb16_oref")).unwrap();
    let out_bat_dev = device.alloc_zeroed(max_tok * d * 4, Some("mb16_obat")).unwrap();

    let gate_view = loopy_cuda::CudaQwen4MoeWeightView {
        qtype: loopy_cuda::CudaQuantType::Q4_K,
        p0: g_qs.dev_ptr(),
        p1: g_sc.dev_ptr(),
        p2: 0,
        p3: 0,
    };
    let up_q4k = loopy_cuda::CudaQwen4MoeWeightView {
        qtype: loopy_cuda::CudaQuantType::Q4_K,
        p0: u_qs.dev_ptr(),
        p1: u_sc.dev_ptr(),
        p2: 0,
        p3: 0,
    };
    let up_q6k = loopy_cuda::CudaQwen4MoeWeightView {
        qtype: loopy_cuda::CudaQuantType::Q6_K,
        p0: u6k_ql.dev_ptr(),
        p1: u6k_qh.dev_ptr(),
        p2: u6k_sc.dev_ptr(),
        p3: u6k_d.dev_ptr(),
    };
    let dn_q4k = loopy_cuda::CudaQwen4MoeWeightView {
        qtype: loopy_cuda::CudaQuantType::Q4_K,
        p0: d4k_qs.dev_ptr(),
        p1: d4k_sc.dev_ptr(),
        p2: 0,
        p3: 0,
    };
    let dn_q6k = loopy_cuda::CudaQwen4MoeWeightView {
        qtype: loopy_cuda::CudaQuantType::Q6_K,
        p0: d6k_ql.dev_ptr(),
        p1: d6k_qh.dev_ptr(),
        p2: d6k_sc.dev_ptr(),
        p3: d6k_d.dev_ptr(),
    };

    for (label, up_view, down_view) in [
        ("Q4_K/Q4_K/Q4_K", up_q4k, dn_q4k),
        ("Q4_K/Q4_K/Q6_K", up_q4k, dn_q6k),
        ("Q4_K/Q6_K/Q4_K", up_q6k, dn_q4k),
        ("Q4_K/Q6_K/Q6_K", up_q6k, dn_q6k),
    ] {
        for &n_tok in &[5usize, 8, 9, 13, 16] {
            for (scale_label, x_ptr, abs_tol) in [
                ("full", x_dev.dev_ptr(), None),
                ("small", x_small_dev.dev_ptr(), Some(1e-3f32)),
            ] {
                let mut ref_all = Vec::with_capacity(n_tok * d);
                for t in 0..n_tok {
                    let ok_1 = kernels
                        .qwen4_moe_shexp_fused(
                            &stream,
                            exp_dev.dev_ptr() + (t * top_k * 4) as u64,
                            w_dev.dev_ptr() + (t * top_k * 4) as u64,
                            1,
                            top_k as u32,
                            n_experts as u32,
                            d as u32,
                            moe_ff as u32,
                            x_ptr + (t * d * 4) as u64,
                            gate_view,
                            up_view,
                            down_view,
                            sh_gate_inp.dev_ptr(),
                            loopy_cuda::CudaQuantType::Q8_0,
                            (sh_g_qs.dev_ptr(), sh_g_sc.dev_ptr()),
                            (sh_u_qs.dev_ptr(), sh_u_sc.dev_ptr()),
                            (sh_d_qs.dev_ptr(), sh_d_sc.dev_ptr()),
                            moe_ff as u32,
                            inter_dev.dev_ptr(),
                            out_ref_dev.dev_ptr(),
                        )
                        .unwrap();
                    assert!(ok_1, "1tok ref failed for {label} {scale_label} t={t}");
                    ref_all.extend(out_ref_dev.read_f32(&stream, d).unwrap());
                }

                let ok_bat = kernels
                    .qwen4_moe_shexp_fused_batched(
                        &stream,
                        exp_dev.dev_ptr(),
                        w_dev.dev_ptr(),
                        n_tok as u32,
                        top_k as u32,
                        n_experts as u32,
                        d as u32,
                        moe_ff as u32,
                        x_ptr,
                        gate_view,
                        up_view,
                        down_view,
                        sh_gate_inp.dev_ptr(),
                        loopy_cuda::CudaQuantType::Q8_0,
                        (sh_g_qs.dev_ptr(), sh_g_sc.dev_ptr()),
                        (sh_u_qs.dev_ptr(), sh_u_sc.dev_ptr()),
                        (sh_d_qs.dev_ptr(), sh_d_sc.dev_ptr()),
                        moe_ff as u32,
                        inter_dev.dev_ptr(),
                        slot_out_dev.dev_ptr(),
                        out_bat_dev.dev_ptr(),
                        plan_dev.dev_ptr(),
                    )
                    .unwrap();
                assert!(ok_bat, "batched dedup declined {label} {scale_label} n_tok={n_tok}");
                let bat_all = out_bat_dev.read_f32(&stream, n_tok * d).unwrap();
                let mut max_abs = 0.0f32;
                let mut max_ref_mag = 0.0f32;
                for (&a, &b) in ref_all.iter().zip(&bat_all) {
                    max_abs = max_abs.max((a - b).abs());
                    max_ref_mag = max_ref_mag.max(a.abs());
                }
                let norm_rel = max_abs / max_ref_mag.max(1.0);
                assert!(
                    norm_rel < 1e-5,
                    "moe_batch16_dedup {label} {scale_label} n_tok={n_tok}: norm_rel={norm_rel} max_abs={max_abs}"
                );
                if let Some(tol) = abs_tol {
                    let eff_tol = tol * (max_ref_mag / 500.0).max(1.0);
                    assert!(
                        max_abs < eff_tol,
                        "moe_batch16_dedup {label} {scale_label} n_tok={n_tok}: max_abs={max_abs} eff_tol={eff_tol} max_ref_mag={max_ref_mag}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_cuda_qwen4_ldg256_b16_and_prune4_b16_parity() {
    use loopy_cuda::{CudaDevice, CudaKernels, CudaStream, GraphCapture};

    let device = CudaDevice::new(0).expect("cuda");
    let stream = CudaStream::new().expect("stream");
    let kernels = CudaKernels::new();
    kernels.qwen4_quant_warmup(&stream).expect("quant warmup");

    let prev_exact = CudaKernels::qwen4_set_ntok_exact(true);
    let prev_px = CudaKernels::qwen4_set_px_override(7);
    struct FlagsGuard(bool, i32);
    impl Drop for FlagsGuard {
        fn drop(&mut self) {
            CudaKernels::qwen4_set_ntok_exact(self.0);
            CudaKernels::qwen4_set_px_override(self.1);
        }
    }
    let _flags_guard = FlagsGuard(prev_exact, prev_px);

    let mut seed = 0x5090_B16A_CE55_7777_u64;
    let mut rnd = || -> u32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let scale_bits = [0x1C00u16, 0x2000, 0x2400, 0x2800];

    // Part A: n_tok=5..16 LDG.E.256 exact-row GEMMs (smallm k=8192 & lowreg_kc) vs 1tok GEMV.
    for (rows, cols) in [(260usize, 8192usize), (512, 2048), (256, 4096)] {
        let max_tok = 16usize;
        let qs: Vec<u8> = (0..rows * cols).map(|_| rnd() as u8).collect();
        let scales: Vec<u16> = (0..rows * cols / 32)
            .map(|_| scale_bits[(rnd() % 4) as usize])
            .collect();
        let x: Vec<f32> = (0..max_tok * cols)
            .map(|_| (rnd() % 20001) as f32 / 10000.0 - 1.0)
            .collect();

        let w_buf = device.alloc_uninit(qs.len(), Some("b16g_w")).unwrap();
        w_buf.upload_sync(&stream, &qs).unwrap();
        let s_bytes: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
        let s_buf = device.alloc_uninit(s_bytes.len(), Some("b16g_s")).unwrap();
        s_buf.upload_sync(&stream, &s_bytes).unwrap();
        let x_bytes: Vec<u8> = x.iter().flat_map(|f| f.to_le_bytes()).collect();
        let x_buf = device.alloc_uninit(x_bytes.len(), Some("b16g_x")).unwrap();
        x_buf.upload_sync(&stream, &x_bytes).unwrap();
        let out_buf = device.alloc_uninit(max_tok * rows * 4, Some("b16g_o")).unwrap();

        let mut reference = Vec::with_capacity(max_tok * rows);
        for t in 0..max_tok {
            kernels
                .q8_0_gemm_packed(
                    &stream,
                    w_buf.dev_ptr(),
                    s_buf.dev_ptr(),
                    rows as u32,
                    cols as u32,
                    x_buf.dev_ptr() + (t * cols * 4) as u64,
                    1,
                    out_buf.dev_ptr(),
                )
                .unwrap();
            reference.extend(out_buf.read_f32(&stream, rows).unwrap());
        }

        for n_tok in [5usize, 8, 9, 13, 16] {
            kernels
                .q8_0_gemm_packed(
                    &stream,
                    w_buf.dev_ptr(),
                    s_buf.dev_ptr(),
                    rows as u32,
                    cols as u32,
                    x_buf.dev_ptr(),
                    n_tok as u32,
                    out_buf.dev_ptr(),
                )
                .unwrap();
            let got = out_buf.read_f32(&stream, n_tok * rows).unwrap();
            let mm = got
                .iter()
                .zip(&reference[..n_tok * rows])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                mm, 0,
                "ldg256 b16 gemm rows={rows} cols={cols} n_tok={n_tok}: {mm} ULP mismatches vs 1tok"
            );
        }
    }

    // Part B: n_tok=5..16 prune4 bit-exact parity vs lm_head_q8_0_argmax_fused + CUDA graph capture.
    let (n_rows, n_cols) = (248_320usize, 2048usize);
    let n_blocks = n_cols / 32;
    let max_tok = 16usize;

    let mut w_qs = vec![0u8; n_rows * n_cols];
    for chunk in w_qs.chunks_exact_mut(4) {
        chunk.copy_from_slice(&rnd().to_le_bytes());
    }
    let mut w_scales = vec![0u16; n_rows * n_blocks];
    for s in &mut w_scales {
        *s = scale_bits[(rnd() % 4) as usize];
    }
    for b in 0..n_blocks {
        w_scales[17 * n_blocks + b] = 0;
        w_scales[(n_rows - 101) * n_blocks + b] = 0x3800;
        w_scales[(n_rows - 100) * n_blocks + b] = 0x3800;
    }
    let tie_a = (n_rows - 101) * n_cols;
    let tie_b = (n_rows - 100) * n_cols;
    w_qs[tie_a..tie_a + n_cols].fill(0x20u8);
    w_qs[tie_b..tie_b + n_cols].fill(0x20u8);
    w_qs[tie_b] = 0x21u8;

    let s_bytes: Vec<u8> = w_scales.iter().flat_map(|s| s.to_le_bytes()).collect();
    let qs_dev = device.alloc_uninit(w_qs.len(), Some("b16p4_qs")).unwrap();
    qs_dev.upload_sync(&stream, &w_qs).unwrap();
    let sc_dev = device.alloc_uninit(s_bytes.len(), Some("b16p4_sc")).unwrap();
    sc_dev.upload_sync(&stream, &s_bytes).unwrap();
    let hi_dev = device.alloc_uninit(n_rows * (n_cols / 2), Some("b16p4_hi")).unwrap();
    let rnorm_dev = device.alloc_uninit(n_rows * 2, Some("b16p4_rn")).unwrap();
    kernels
        .qwen4_split_q8_0_bitplane4(
            &stream,
            qs_dev.dev_ptr(),
            sc_dev.dev_ptr(),
            n_rows as u32,
            n_cols as u32,
            hi_dev.dev_ptr(),
            rnorm_dev.dev_ptr(),
        )
        .unwrap();

    let mut x = vec![0.0f32; max_tok * n_cols];
    for j in 0..n_cols {
        x[j] = if j == 0 { 0.0001 } else { 1.0 };
        x[n_cols + j] = if j == 0 { -0.0001 } else { 1.0 };
        x[2 * n_cols + j] = if j == 0 { 0.0 } else { 1.0 };
        for t in 3..max_tok {
            x[t * n_cols + j] = ((rnd() % 20001) as f32 / 10000.0) - 1.0;
        }
    }
    let x_bytes: Vec<u8> = x.iter().flat_map(|f| f.to_le_bytes()).collect();
    let x_dev = device.alloc_uninit(x_bytes.len(), Some("b16p4_x")).unwrap();
    x_dev.upload_sync(&stream, &x_bytes).unwrap();

    let seeds_vec: Vec<u32> = (0..max_tok)
        .map(|t| match t {
            1 => (n_rows - 101) as u32,
            2 => (n_rows - 100) as u32,
            _ => ((t * 13 + 7) % n_rows) as u32,
        })
        .collect();
    let seeds_bytes: Vec<u8> = seeds_vec.iter().flat_map(|v| v.to_le_bytes()).collect();
    let seed_toks_dev = device.alloc_uninit(seeds_bytes.len(), Some("b16p4_seeds")).unwrap();
    seed_toks_dev.upload_sync(&stream, &seeds_bytes).unwrap();

    let xnorm_dev = device.alloc_zeroed(max_tok * 4, Some("b16p4_xn")).unwrap();
    let lb_dev = device.alloc_zeroed(max_tok * 4, Some("b16p4_lb")).unwrap();
    let pvals_dev = device.alloc_zeroed(max_tok * 2048 * 4, Some("b16p4_pv")).unwrap();
    let pidxs_dev = device.alloc_zeroed(max_tok * 2048 * 4, Some("b16p4_pi")).unwrap();
    let done_dev = device.alloc_zeroed(16, Some("b16p4_done")).unwrap();
    let out_ref_dev = device.alloc_zeroed(max_tok * 4, Some("b16p4_oref")).unwrap();
    let out_p4_dev = device.alloc_zeroed(max_tok * 4, Some("b16p4_op4")).unwrap();

    for &n_tok in &[5usize, 8, 9, 13, 16] {
        kernels
            .lm_head_q8_0_argmax_fused(
                &stream,
                qs_dev.dev_ptr(),
                sc_dev.dev_ptr(),
                n_rows as u32,
                n_cols as u32,
                x_dev.dev_ptr(),
                n_tok as u32,
                pvals_dev.dev_ptr(),
                pidxs_dev.dev_ptr(),
                out_ref_dev.dev_ptr(),
                0,
                false,
                0,
            )
            .unwrap();
        let ref_ids = out_ref_dev.read_u32(&stream, n_tok).unwrap();

        kernels
            .lm_head_q8_0_argmax_prune4(
                &stream,
                qs_dev.dev_ptr(),
                sc_dev.dev_ptr(),
                hi_dev.dev_ptr(),
                rnorm_dev.dev_ptr(),
                n_rows as u32,
                n_cols as u32,
                x_dev.dev_ptr(),
                n_tok as u32,
                seed_toks_dev.dev_ptr(),
                xnorm_dev.dev_ptr(),
                lb_dev.dev_ptr(),
                pvals_dev.dev_ptr(),
                pidxs_dev.dev_ptr(),
                out_p4_dev.dev_ptr(),
                0,
                false,
                done_dev.dev_ptr(),
            )
            .unwrap();
        let p4_ids = out_p4_dev.read_u32(&stream, n_tok).unwrap();
        assert_eq!(p4_ids, ref_ids, "prune4 b16 mismatch for n_tok={n_tok}");

        if n_tok == 8 || n_tok == 16 {
            GraphCapture::begin(&stream).unwrap();
            kernels
                .lm_head_q8_0_argmax_prune4(
                    &stream,
                    qs_dev.dev_ptr(),
                    sc_dev.dev_ptr(),
                    hi_dev.dev_ptr(),
                    rnorm_dev.dev_ptr(),
                    n_rows as u32,
                    n_cols as u32,
                    x_dev.dev_ptr(),
                    n_tok as u32,
                    seed_toks_dev.dev_ptr(),
                    xnorm_dev.dev_ptr(),
                    lb_dev.dev_ptr(),
                    pvals_dev.dev_ptr(),
                    pidxs_dev.dev_ptr(),
                    out_p4_dev.dev_ptr(),
                    0,
                    false,
                    done_dev.dev_ptr(),
                )
                .unwrap();
            let gexec = GraphCapture::end_instantiate(&stream).unwrap();
            for _ in 0..2 {
                gexec.launch(&stream).unwrap();
                stream.synchronize().unwrap();
                let g_ids = out_p4_dev.read_u32(&stream, n_tok).unwrap();
                assert_eq!(g_ids, ref_ids, "prune4 graph replay mismatch for n_tok={n_tok}");
            }
        }
    }
}

#[test]
fn test_cuda_qwen4_shexp_prefill_n571_parity() {
    use loopy_cuda::{CudaDevice, CudaKernels, CudaQuantType, CudaStream};

    let device = CudaDevice::new(0).expect("cuda");
    let stream = CudaStream::new().expect("stream");
    let kernels = CudaKernels::new();
    kernels.qwen4_quant_warmup(&stream).expect("quant warmup");

    let n_tok = 571usize;
    let mut seed = 0x5710_BEEF_CAFE_2026_u64;
    let mut rnd = || -> u32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let rand_i8_bytes = |n: usize, r: &mut dyn FnMut() -> u32| -> Vec<u8> {
        (0..n).map(|_| ((r() % 25) as i8 - 12) as u8).collect()
    };
    let scale_bits = [0x1C00u16, 0x2000, 0x2400, 0x2800];
    let rand_scales = |n: usize, r: &mut dyn FnMut() -> u32| -> Vec<u16> {
        (0..n).map(|_| scale_bits[(r() % 4) as usize]).collect()
    };
    let dequant_mat = |qs: &[u8], sc: &[u16], rows: usize, cols: usize| -> Vec<f32> {
        let nb = cols / 32;
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for b in 0..nb {
                let d_val = half_bits_to_f32(sc[r * nb + b]);
                let base = (r * nb + b) * 32;
                for i in 0..32 {
                    out[base + i] = (qs[base + i] as i8) as f32 * d_val;
                }
            }
        }
        out
    };
    let to_bytes_u16 = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let to_bytes_f32 = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };

    for (d, shexp_ff) in [(512usize, 256usize), (2048usize, 512usize)] {
        let g_qs = rand_i8_bytes(shexp_ff * d, &mut rnd);
        let g_sc = rand_scales(shexp_ff * (d / 32), &mut rnd);
        let u_qs = rand_i8_bytes(shexp_ff * d, &mut rnd);
        let u_sc = rand_scales(shexp_ff * (d / 32), &mut rnd);
        let d_qs = rand_i8_bytes(d * shexp_ff, &mut rnd);
        let d_sc = rand_scales(d * (shexp_ff / 32), &mut rnd);
        let gate_inp: Vec<f32> = (0..d)
            .map(|_| ((rnd() % 2001) as f32 / 1000.0 - 1.0) * 0.1)
            .collect();

        let g_f32 = dequant_mat(&g_qs, &g_sc, shexp_ff, d);
        let u_f32 = dequant_mat(&u_qs, &u_sc, shexp_ff, d);
        let d_f32 = dequant_mat(&d_qs, &d_sc, d, shexp_ff);

        let g_qs_dev = device.alloc_uninit(g_qs.len(), Some("sh571_gqs")).unwrap();
        g_qs_dev.upload_sync(&stream, &g_qs).unwrap();
        let g_sc_dev = device.alloc_uninit(g_sc.len() * 2, Some("sh571_gsc")).unwrap();
        g_sc_dev.upload_sync(&stream, &to_bytes_u16(&g_sc)).unwrap();
        let u_qs_dev = device.alloc_uninit(u_qs.len(), Some("sh571_uqs")).unwrap();
        u_qs_dev.upload_sync(&stream, &u_qs).unwrap();
        let u_sc_dev = device.alloc_uninit(u_sc.len() * 2, Some("sh571_usc")).unwrap();
        u_sc_dev.upload_sync(&stream, &to_bytes_u16(&u_sc)).unwrap();
        let d_qs_dev = device.alloc_uninit(d_qs.len(), Some("sh571_dqs")).unwrap();
        d_qs_dev.upload_sync(&stream, &d_qs).unwrap();
        let d_sc_dev = device.alloc_uninit(d_sc.len() * 2, Some("sh571_dsc")).unwrap();
        d_sc_dev.upload_sync(&stream, &to_bytes_u16(&d_sc)).unwrap();
        let gi_dev = device.alloc_uninit(gate_inp.len() * 4, Some("sh571_gi")).unwrap();
        gi_dev.upload_sync(&stream, &to_bytes_f32(&gate_inp)).unwrap();

        let x_dev = device.alloc_uninit(n_tok * d * 4, Some("sh571_x")).unwrap();
        let inter_dev = device.alloc_uninit(n_tok * shexp_ff * 4, Some("sh571_inter")).unwrap();
        let out_dev = device.alloc_uninit(n_tok * d * 4, Some("sh571_out")).unwrap();

        // Run twice back-to-back with fresh mutable buffers at the same device addresses to catch stale __ldg/L1 reads.
        for iter in 0..2 {
            let x: Vec<f32> = (0..n_tok * d)
                .map(|_| ((rnd() % 2001) as f32 / 1000.0 - 1.0) * 0.5)
                .collect();
            let init_out: Vec<f32> = (0..n_tok * d)
                .map(|_| ((rnd() % 2001) as f32 / 1000.0 - 1.0) * 0.25)
                .collect();
            x_dev.upload_sync(&stream, &to_bytes_f32(&x)).unwrap();
            out_dev.upload_sync(&stream, &to_bytes_f32(&init_out)).unwrap();

            kernels
                .qwen4_shexp_swiglu_add(
                    &stream,
                    x_dev.dev_ptr(),
                    gi_dev.dev_ptr(),
                    CudaQuantType::Q8_0,
                    g_qs_dev.dev_ptr(),
                    g_sc_dev.dev_ptr(),
                    u_qs_dev.dev_ptr(),
                    u_sc_dev.dev_ptr(),
                    d_qs_dev.dev_ptr(),
                    d_sc_dev.dev_ptr(),
                    d as u32,
                    shexp_ff as u32,
                    n_tok as u32,
                    inter_dev.dev_ptr(),
                    out_dev.dev_ptr(),
                )
                .unwrap();
            stream.synchronize().unwrap();
            let got_out = out_dev.read_f32(&stream, n_tok * d).unwrap();
            let got_inter = inter_dev.read_f32(&stream, n_tok * shexp_ff).unwrap();

            let mut ref_inter = vec![0.0f32; n_tok * shexp_ff];
            let mut ref_out = init_out.clone();
            for t in 0..n_tok {
                let xt = &x[t * d..(t + 1) * d];
                let mut gdot = 0.0f64;
                for i in 0..d {
                    gdot += (gate_inp[i] as f64) * (xt[i] as f64);
                }
                let sh_gate = (1.0f64 / (1.0f64 + (-gdot).exp())) as f32;
                for r in 0..shexp_ff {
                    let mut gs = 0.0f64;
                    let mut us = 0.0f64;
                    let row_g = &g_f32[r * d..(r + 1) * d];
                    let row_u = &u_f32[r * d..(r + 1) * d];
                    for c in 0..d {
                        gs += (row_g[c] as f64) * (xt[c] as f64);
                        us += (row_u[c] as f64) * (xt[c] as f64);
                    }
                    let gf = gs as f32;
                    let silu_g = gf / (1.0f32 + (-gf).exp());
                    ref_inter[t * shexp_ff + r] = silu_g * (us as f32);
                }
                let it = &ref_inter[t * shexp_ff..(t + 1) * shexp_ff];
                for r in 0..d {
                    let mut ds = 0.0f64;
                    let row_d = &d_f32[r * shexp_ff..(r + 1) * shexp_ff];
                    for c in 0..shexp_ff {
                        ds += (row_d[c] as f64) * (it[c] as f64);
                    }
                    ref_out[t * d + r] += sh_gate * (ds as f32);
                }
            }

            let diff_inter = max_abs_diff(&got_inter, &ref_inter);
            let diff_out = max_abs_diff(&got_out, &ref_out);
            assert!(
                diff_inter < 5e-3,
                "shexp prefill n571 d={d} ff={shexp_ff} iter={iter} inter diff={diff_inter}"
            );
            assert!(
                diff_out < 2e-2,
                "shexp prefill n571 d={d} ff={shexp_ff} iter={iter} out diff={diff_out}"
            );
        }
    }
}

#[test]
fn test_cuda_qwen4_gdn_wy_prefill_parity() {
    use loopy_cuda::{CudaDevice, CudaKernels, CudaStream};
    let device = CudaDevice::new(0).expect("cuda device");
    let stream = CudaStream::new().expect("stream");
    let kernels = CudaKernels::new();

    let (h_k, h_v, dk, dv) = (16usize, 32usize, 128usize, 128usize);
    let as_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };

    for &n_tok in &[64usize, 100usize, 571usize, 2048usize] {
        let mut seed = 0x9E37_79B9_u64 ^ (n_tok as u64);
        let next_u32 = |s: &mut u64| -> u32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (*s >> 33) as u32
        };
        let mut unit = |scale: f32| -> f32 {
            ((next_u32(&mut seed) % 20001) as f32 / 10000.0 - 1.0) * scale
        };

        let q: Vec<f32> = (0..n_tok * h_k * dk).map(|_| unit(0.2)).collect();
        let k: Vec<f32> = (0..n_tok * h_k * dk).map(|_| unit(0.15)).collect();
        let v: Vec<f32> = (0..n_tok * h_v * dv).map(|_| unit(0.5)).collect();
        let s_init: Vec<f32> = (0..h_v * dv * dk).map(|_| unit(0.25)).collect();
        let g: Vec<f32> = (0..n_tok * h_v)
            .map(|_| -0.02 - ((next_u32(&mut seed) % 500) as f32) * 1e-4)
            .collect();
        let beta: Vec<f32> = (0..n_tok * h_v)
            .map(|_| 0.05 + ((next_u32(&mut seed) % 900) as f32) * 1e-3)
            .collect();

        let q_dev = device.alloc_uninit(q.len() * 4, Some("wy_q")).unwrap();
        let k_dev = device.alloc_uninit(k.len() * 4, Some("wy_k")).unwrap();
        let v_dev = device.alloc_uninit(v.len() * 4, Some("wy_v")).unwrap();
        let g_dev = device.alloc_uninit(g.len() * 4, Some("wy_g")).unwrap();
        let b_dev = device.alloc_uninit(beta.len() * 4, Some("wy_b")).unwrap();
        q_dev.upload_sync(&stream, &as_bytes(&q)).unwrap();
        k_dev.upload_sync(&stream, &as_bytes(&k)).unwrap();
        v_dev.upload_sync(&stream, &as_bytes(&v)).unwrap();
        g_dev.upload_sync(&stream, &as_bytes(&g)).unwrap();
        b_dev.upload_sync(&stream, &as_bytes(&beta)).unwrap();

        let s_wy_dev = device.alloc_uninit(s_init.len() * 4, Some("wy_s")).unwrap();
        let s_ref_dev = device.alloc_uninit(s_init.len() * 4, Some("wy_s_ref")).unwrap();
        s_wy_dev.upload_sync(&stream, &as_bytes(&s_init)).unwrap();
        s_ref_dev.upload_sync(&stream, &as_bytes(&s_init)).unwrap();

        let out_wy_dev = device.alloc_zeroed(n_tok * h_v * dv * 4, Some("wy_out")).unwrap();
        let out_ref_dev = device.alloc_zeroed(n_tok * h_v * dv * 4, Some("wy_out_ref")).unwrap();

        kernels
            .qwen4_gdn_wy_prefill(
                &stream,
                q_dev.dev_ptr(),
                k_dev.dev_ptr(),
                v_dev.dev_ptr(),
                g_dev.dev_ptr(),
                b_dev.dev_ptr(),
                s_wy_dev.dev_ptr(),
                n_tok as u32,
                h_k as u32,
                h_v as u32,
                dk as u32,
                dv as u32,
                out_wy_dev.dev_ptr(),
            )
            .unwrap();

        // Force reference chunked recurrence via non-WY sequential chunks of 32 tokens.
        for t0 in (0..n_tok).step_by(32) {
            let tc = (n_tok - t0).min(32);
            kernels
                .qwen4_gdn_recurrence(
                    &stream,
                    q_dev.dev_ptr() + ((t0 * h_k * dk * 4) as u64),
                    k_dev.dev_ptr() + ((t0 * h_k * dk * 4) as u64),
                    v_dev.dev_ptr() + ((t0 * h_v * dv * 4) as u64),
                    g_dev.dev_ptr() + ((t0 * h_v * 4) as u64),
                    b_dev.dev_ptr() + ((t0 * h_v * 4) as u64),
                    s_ref_dev.dev_ptr(),
                    tc as u32,
                    h_k as u32,
                    h_v as u32,
                    dk as u32,
                    dv as u32,
                    0,
                    0,
                    out_ref_dev.dev_ptr() + ((t0 * h_v * dv * 4) as u64),
                )
                .unwrap();
        }
        stream.synchronize().unwrap();

        let out_wy = out_wy_dev.read_f32(&stream, n_tok * h_v * dv).unwrap();
        let out_ref = out_ref_dev.read_f32(&stream, n_tok * h_v * dv).unwrap();
        let s_wy = s_wy_dev.read_f32(&stream, s_init.len()).unwrap();
        let s_ref = s_ref_dev.read_f32(&stream, s_init.len()).unwrap();

        let out_diff = max_abs_diff(&out_wy, &out_ref);
        let state_diff = max_abs_diff(&s_wy, &s_ref);
        assert!(
            out_diff < 1e-4,
            "WY GDN n_tok={n_tok} out max_abs_diff={out_diff}"
        );
        assert!(
            state_diff < 1e-4,
            "WY GDN n_tok={n_tok} state max_abs_diff={state_diff}"
        );
    }
}

#[test]
fn test_cuda_flash_attention_prefill_br64_parity() {
    use loopy_cuda::{pack_f32_to_f16_bytes, CudaDevice, CudaKernels, CudaStream};
    let device = CudaDevice::new(0).expect("cuda device");
    let stream = CudaStream::new().expect("stream");
    let kernels = CudaKernels::new();

    let (n_heads, n_kv, hd) = (16usize, 2usize, 256usize);
    let attn_scale = 1.0f32 / (hd as f32).sqrt();
    let as_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };

    for &n_tok in &[64usize, 100usize, 571usize] {
        let mut seed = 0x51A7_FA64_u64 ^ (n_tok as u64);
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        let mut unit = |scale: f32| -> f32 { ((rnd() % 20001) as f32 / 10000.0 - 1.0) * scale };

        let q: Vec<f32> = (0..n_tok * n_heads * hd).map(|_| unit(0.5)).collect();
        let kv_k_f32: Vec<f32> = (0..n_tok * n_kv * hd).map(|_| unit(0.5)).collect();
        let kv_v_f32: Vec<f32> = (0..n_tok * n_kv * hd).map(|_| unit(0.5)).collect();
        let kv_k_bytes = pack_f32_to_f16_bytes(&kv_k_f32);
        let kv_v_bytes = pack_f32_to_f16_bytes(&kv_v_f32);
        let kv_k_q: Vec<f32> = kv_k_bytes
            .chunks_exact(2)
            .map(|c| half_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        let kv_v_q: Vec<f32> = kv_v_bytes
            .chunks_exact(2)
            .map(|c| half_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();

        let q_dev = device.alloc_uninit(q.len() * 4, Some("fa64_q")).unwrap();
        let k_dev = device.alloc_uninit(kv_k_bytes.len(), Some("fa64_k")).unwrap();
        let v_dev = device.alloc_uninit(kv_v_bytes.len(), Some("fa64_v")).unwrap();
        let out_dev = device.alloc_zeroed(n_tok * n_heads * hd * 4, Some("fa64_out")).unwrap();
        q_dev.upload_sync(&stream, &as_bytes(&q)).unwrap();
        k_dev.upload_sync(&stream, &kv_k_bytes).unwrap();
        v_dev.upload_sync(&stream, &kv_v_bytes).unwrap();

        kernels
            .flash_attention_prefill(
                &stream,
                q_dev.dev_ptr(),
                k_dev.dev_ptr(),
                v_dev.dev_ptr(),
                n_tok as u32,
                0,
                0,
                false,
                n_heads as u32,
                n_kv as u32,
                hd as u32,
                hd as u32,
                attn_scale,
                0.0,
                0,
                0,
                0,
                0,
                out_dev.dev_ptr(),
            )
            .unwrap();
        stream.synchronize().unwrap();
        let got = out_dev.read_f32(&stream, n_tok * n_heads * hd).unwrap();

        // CPU f64 reference against quantized f16 K/V (matching tensor-core inputs).
        let gqa = n_heads / n_kv;
        let mut cpu_out = vec![0.0f32; n_tok * n_heads * hd];
        let mut scores = vec![0.0f64; n_tok];
        for h in 0..n_heads {
            let kvh = h / gqa;
            for qi in 0..n_tok {
                let q_row = &q[(qi * n_heads + h) * hd..(qi * n_heads + h + 1) * hd];
                let mut m = f64::NEG_INFINITY;
                for ti in 0..=qi {
                    let k_row = &kv_k_q[(ti * n_kv + kvh) * hd..(ti * n_kv + kvh + 1) * hd];
                    let mut dot = 0.0f64;
                    for d in 0..hd {
                        dot += (q_row[d] as f64) * (k_row[d] as f64);
                    }
                    let s = dot * (attn_scale as f64);
                    scores[ti] = s;
                    if s > m {
                        m = s;
                    }
                }
                let mut denom = 0.0f64;
                for score in scores.iter_mut().take(qi + 1) {
                    let p = (*score - m).exp();
                    *score = p;
                    denom += p;
                }
                let dst = &mut cpu_out[(qi * n_heads + h) * hd..(qi * n_heads + h + 1) * hd];
                for d in 0..hd {
                    let mut acc = 0.0f64;
                    for ti in 0..=qi {
                        acc += scores[ti] * (kv_v_q[(ti * n_kv + kvh) * hd + d] as f64);
                    }
                    dst[d] = (acc / denom) as f32;
                }
            }
        }
        let diff = max_abs_diff(&got, &cpu_out);
        assert!(
            diff < 1e-3,
            "FA br64 n_tok={n_tok} max_abs_diff={diff}"
        );
    }
}

/// Phase 1/2 microbenchmark on real Qwen4-35B-A3B Q4_K_M measuring:
/// 1) `forward_window` (T=1) & `forward_verify_with_replay` (T=1..16) wall/gpu ms
/// 2) `commit_verify_replay` rollback cost at T=8 (n_keep=1 vs 4 vs 8)
/// 3) Per-stage GPU execution breakdown at T=1 and T=8
/// 4) Greedy token parity on `short_qa` against `SpecMode::Off`.
#[test]
#[ignore]
fn bench_cuda_qwen4_verify_widths() {
    let model_path = std::env::var("LOOPY_QWEN4_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").expect("HOME env");
            PathBuf::from(home).join(".cache/loopy/models/Qwen4-35B-A3B-Q4_K_M.gguf")
        });
    assert!(
        model_path.exists(),
        "Real Qwen4 GGUF not found at {}",
        model_path.display()
    );

    let device = Device::system_default().expect("cuda device");
    let weights =
        Arc::new(Qwen4Weights::load_from_gguf(device, &model_path).expect("load real Qwen4"));
    let tokenizer = Tokenizer::from_gguf(weights.gguf()).expect("tokenizer");
    let mut engine = CudaQwen4Engine::new(Arc::clone(&weights), EngineConfig::default())
        .expect("cuda qwen4 engine");
    engine.warmup().expect("warmup");

    let prompt_str = format_qwen4_chat(
        &[ChatMessage::user(
            "Build a single-file HTML5 neon arcade shooter game with canvas rendering.",
        )],
        false,
    );
    let prompt_toks = tokenizer
        .encode(&prompt_str, tokenizer.add_bos_token())
        .expect("encode");

    let median_f64 = |mut v: Vec<f64>| -> f64 {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    };

    // 1. Non-replay T=1 decode graph baseline.
    engine.reset().expect("reset");
    engine.prefill(&prompt_toks, SamplingMode::Greedy).expect("prefill");
    let mut cur = 123u32;
    for _ in 0..5 {
        cur = engine.forward_window(&[cur], SamplingMode::Greedy).expect("warmup t1").token_ids[0];
    }
    let mut g_t1 = Vec::new();
    let mut w_t1 = Vec::new();
    for _ in 0..25 {
        let out = engine.forward_window(&[cur], SamplingMode::Greedy).expect("step t1");
        cur = out.token_ids[0];
        g_t1.push(out.gpu_ms as f64);
        w_t1.push(out.wall_ms);
    }
    let med_g = median_f64(g_t1);
    let med_w = median_f64(w_t1);
    eprintln!(
        "[verify-bench] decode_graph T=1: gpu={med_g:.3} ms  wall={med_w:.3} ms  ({:.1} tok/s)",
        1000.0 / med_w
    );

    // 2. Verify-with-replay widths T = 1, 2, 3, 4, 6, 8, 12, 16.
    for &t in &[1usize, 2, 3, 4, 6, 8, 12, 16] {
        engine.reset().expect("reset");
        engine.prefill(&prompt_toks, SamplingMode::Greedy).expect("prefill");
        let win: Vec<u32> = (0..t).map(|i| 100 + (i as u32) * 7).collect();
        for _ in 0..3 {
            let start = engine.seq_len();
            let _ = engine
                .forward_verify_with_replay(&win, SamplingMode::Greedy)
                .expect("warmup verify");
            if t > 1 {
                engine
                    .commit_verify_replay(start, t, t, &[], false)
                    .expect("warmup commit");
            }
        }
        let mut gpus = Vec::new();
        let mut walls = Vec::new();
        for _ in 0..20 {
            let start = engine.seq_len();
            let t0 = std::time::Instant::now();
            let out = engine
                .forward_verify_with_replay(&win, SamplingMode::Greedy)
                .expect("verify step");
            if t > 1 {
                engine
                    .commit_verify_replay(start, t, t, &[], false)
                    .expect("commit step");
            }
            let total_w = t0.elapsed().as_secs_f64() * 1000.0;
            gpus.push(out.gpu_ms as f64);
            walls.push(total_w);
        }
        let mg = median_f64(gpus);
        let mw = median_f64(walls);
        eprintln!(
            "[verify-bench] verify T={t:2}: gpu={mg:6.3} ms  wall={mw:6.3} ms  max_tok/s={:7.1}",
            (t as f64) * 1000.0 / mw
        );
    }

    // 3. Rollback cost on T=8 (n_keep = 1, 4, 8).
    for &keep in &[1usize, 4, 8] {
        engine.reset().expect("reset");
        engine.prefill(&prompt_toks, SamplingMode::Greedy).expect("prefill");
        let win: Vec<u32> = (0..8).map(|i| 200 + (i as u32) * 5).collect();
        let mut commits = Vec::new();
        let mut totals = Vec::new();
        for it in 0..12 {
            let start = engine.seq_len();
            let t0 = std::time::Instant::now();
            let _ = engine
                .forward_verify_with_replay(&win, SamplingMode::Greedy)
                .expect("verify t8");
            let tc = std::time::Instant::now();
            engine
                .commit_verify_replay(start, 8, keep, &win[..keep - 1], false)
                .expect("commit rollback");
            let c_ms = tc.elapsed().as_secs_f64() * 1000.0;
            let tot_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if it >= 2 {
                commits.push(c_ms);
                totals.push(tot_ms);
            }
        }
        eprintln!(
            "[verify-bench] T=8 n_keep={keep}: commit_replay={:.3} ms  verify+commit={:.3} ms",
            median_f64(commits),
            median_f64(totals)
        );
    }

    // 4. Per-stage GPU profiler breakdown at T=1 and T=8.
    for &t in &[1usize, 8usize] {
        engine.reset().expect("reset");
        engine.prefill(&prompt_toks, SamplingMode::Greedy).expect("prefill");
        let win: Vec<u32> = (0..t).map(|i| 300 + (i as u32) * 3).collect();
        let _ = engine
            .profile_verify_stages(&win, t > 1)
            .expect("warmup profile");
        let stages = engine
            .profile_verify_stages(&win, t > 1)
            .expect("profile");
        let total: f32 = stages.iter().map(|&(_, ms)| ms).sum();
        eprintln!("[verify-bench] stage profile T={t} (sum={total:.3} ms):");
        for (name, ms) in stages {
            eprintln!("  {name:14}: {ms:7.3} ms ({:5.1}%)", 100.0 * ms / total.max(1e-6));
        }
    }

    // 5. Parity & tok/s check on 4 benchmark prompts (SpecMode::Off vs Mtp(2) and Mtp(4)).
    let eog = tokenizer.eog_token_ids().to_vec();
    let eos = Some(tokenizer.eos_token_id());
    let sample_prompts = [
        ("short_qa", "Explain why virtual memory uses multi-level page tables instead of a flat array."),
        ("code_prompt", "Write a Rust async ring buffer with wait-free push and pop for two threads."),
    ];
    for (label, text) in sample_prompts {
        let s = format_qwen4_chat(&[ChatMessage::user(text)], false);
        let toks = tokenizer.encode(&s, tokenizer.add_bos_token()).expect("encode");
        let run = |eng: &mut CudaQwen4Engine, spec: SpecMode| {
            eng.generate_with_callback(
                &toks,
                &GenerateConfig {
                    max_tokens: 128,
                    sampling: SamplingParams::greedy(),
                    spec_mode: spec,
                    stop_token_ids: eog.clone(),
                    eos_token_id: eos,
                    ..GenerateConfig::default()
                },
                |_| true,
            )
            .expect("gen")
        };
        let off = run(&mut engine, SpecMode::Off);
        let mtp2 = run(&mut engine, SpecMode::Mtp { draft_len: 2 });
        let mtp5 = run(&mut engine, SpecMode::Mtp { draft_len: 5 });
        eprintln!(
            "[verify-bench] parity {label}: Off={:.1} Mtp2={:.1} (acc={:.2}) Mtp5={:.1} (acc={:.2})",
            off.decode_tok_s,
            mtp2.decode_tok_s,
            mtp2.spec_stats.mean_accept_len(),
            mtp5.decode_tok_s,
            mtp5.spec_stats.mean_accept_len(),
        );
        assert_eq!(off.token_ids, mtp2.token_ids, "{label} Mtp(2) != Off");
        assert_eq!(off.token_ids, mtp5.token_ids, "{label} Mtp(5) != Off");
    }
}

#[test]
#[ignore]
fn test_cuda_qwen4_dflash2_numerical_and_parity() {
    let model_path = std::env::var("LOOPY_TEST_QWEN4_GGUF")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/data/home/.cache/loopy/models/Qwen4-35B-A3B-Q4_K_M.gguf"));
    let df_path = std::env::var("LOOPY_TEST_QWEN4_DFLASH")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/data/home/.cache/loopy/models/Qwen4-35B-A3B-Dflash2"));

    let device = Device::system_default().expect("cuda device");
    let weights = Arc::new(Qwen4Weights::load_from_gguf(device, &model_path).expect("load qwen4"));
    let tokenizer = Tokenizer::from_gguf(weights.gguf()).expect("tokenizer");
    let mut engine = CudaQwen4Engine::new(Arc::clone(&weights), EngineConfig::default())
        .expect("qwen4 engine");
    engine.warmup().expect("warmup");

    let eog = tokenizer.eog_token_ids().to_vec();
    let eos = Some(tokenizer.eos_token_id());

    // 1. Optional numerical dump in bf16 exact mode when LOOPY_DFLASH_DUMP_DIR is set.
    if let Ok(dump_dir) = std::env::var("LOOPY_DFLASH_DUMP_DIR") {
        let mut opts = Q4DFlashOptions::from_env();
        opts.fmt = "bf16".to_string();
        opts.use_graph = false;
        opts.debug_select = true;
        opts.shortlist = 49_152;
        let mut drafter = CudaQwen4DFlash2Drafter::load(&mut engine, &df_path, &opts)
            .expect("load bf16 debug drafter");

        let s = format_qwen4_chat(
            &[ChatMessage::user(
                "Write a minimal Rust function that adds two integers.",
            )],
            false,
        );
        let toks = tokenizer.encode(&s, tokenizer.add_bos_token()).expect("encode");
        let n_tok = toks.len();
        let d = weights.config().hidden_size;
        let mut captured_taps = vec![vec![0.0f32; n_tok * d]; 5];

        drafter.reset();
        drafter.note_tokens(&toks);
        let pf = engine
            .prefill_with_dflash_taps(&toks, SamplingMode::Greedy, |stream, offset, len, ptrs| {
                stream.synchronize()?;
                for (si, &p) in ptrs.iter().enumerate() {
                    let mut tmp = vec![0.0f32; len * d];
                    loopy_cuda::ffi::check_cuda(unsafe {
                        loopy_cuda::ffi::loopy_cuda_memcpy_d2h(
                            tmp.as_mut_ptr() as *mut std::ffi::c_void,
                            p,
                            (len * d * 4) as u64,
                            stream.raw(),
                        )
                    })?;
                    stream.synchronize()?;
                    captured_taps[si][offset * d..(offset + len) * d].copy_from_slice(&tmp);
                }
                drafter.inject(stream, ptrs, 0, offset, len)
            })
            .expect("prefill with taps");
        drafter.set_ctx_len(n_tok);
        let anchor = pf.next_token_id;
        drafter.note_tokens(&[anchor]);
        let dbg = drafter
            .draft_debug(engine.dflash_stream(), anchor)
            .expect("draft_debug");

        // Dequantize anchor & mask embeddings from GGUF for Python reference input.
        let emb_info = weights.gguf().require_tensor("token_embd.weight").expect("embd");
        let emb_data = weights.gguf().tensor_data(emb_info);
        let row_bytes = emb_info
            .ggml_type
            .row_byte_size(d as u64)
            .expect("row_byte_size");
        let mask_id = drafter.config().dflash_config.mask_token_id as usize;
        let mut emb_anchor = vec![0.0f32; d];
        let mut emb_mask = vec![0.0f32; d];
        loopy_gguf::dequantize_row(
            emb_info.ggml_type,
            &emb_data[(anchor as usize) * row_bytes..(anchor as usize + 1) * row_bytes],
            &mut emb_anchor,
        )
        .expect("dequant anchor");
        loopy_gguf::dequantize_row(
            emb_info.ggml_type,
            &emb_data[mask_id * row_bytes..(mask_id + 1) * row_bytes],
            &mut emb_mask,
        )
        .expect("dequant mask");

        let dump_dir = PathBuf::from(dump_dir);
        std::fs::create_dir_all(&dump_dir).expect("mkdir");
        let meta = serde_json::json!({
            "tokens": toks,
            "anchor": anchor,
            "mask_token_id": mask_id,
            "n_tok": n_tok,
            "d": d,
            "draft_tokens": dbg.tokens,
            "draft_confs": dbg.confs,
            "cand_ids": dbg.cand_ids,
            "unary": dbg.unary,
            "scores": dbg.scores,
        });
        std::fs::write(dump_dir.join("meta.json"), serde_json::to_string(&meta).unwrap())
            .expect("write meta");
        let write_f32 = |name: &str, v: &[f32]| {
            let b = unsafe {
                std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v))
            };
            std::fs::write(dump_dir.join(name), b).expect("write bin");
        };
        for (i, t) in captured_taps.iter().enumerate() {
            write_f32(&format!("tap_{i}.bin"), t);
        }
        write_f32("emb_anchor.bin", &emb_anchor);
        write_f32("emb_mask.bin", &emb_mask);
        write_f32("hidden_out.bin", &dbg.hidden);
        eprintln!(
            "[dflash2-debug] dumped n_tok={n_tok} anchor={anchor} draft_toks={:?}",
            dbg.tokens
        );
    }

    // 2. Full end-to-end greedy parity & acceptance rate test with default NVFP4 drafter.
    let dopts = Q4DFlashOptions::from_env();
    let mut drafter =
        CudaQwen4DFlash2Drafter::load(&mut engine, &df_path, &dopts).expect("load nvfp4 drafter");
    warmup_qwen4_dflash2(&mut engine, &mut drafter).expect("warmup dflash2");
    eprintln!(
        "[dflash2] loaded {:.1} MiB on device (fmt={}, shortlist={}, graph={})",
        drafter.vram_bytes() as f64 / (1024.0 * 1024.0),
        dopts.fmt,
        dopts.shortlist,
        dopts.use_graph
    );

    let prompts = [
        (
            "short_qa",
            "Explain why virtual memory uses multi-level page tables instead of a flat array.",
        ),
        (
            "code_prompt",
            "Write a complete self-contained HTML5 + JavaScript single-file 3D orbital gravity simulator with a glowing sun, 6 planets, orbital trails, and click-to-launch comets.",
        ),
    ];
    for (label, text) in prompts {
        let s = format_qwen4_chat(&[ChatMessage::user(text)], false);
        let toks = tokenizer.encode(&s, tokenizer.add_bos_token()).expect("encode");
        let off = engine
            .generate_with_callback(
                &toks,
                &GenerateConfig {
                    max_tokens: 256,
                    sampling: SamplingParams::greedy(),
                    spec_mode: SpecMode::Off,
                    stop_token_ids: eog.clone(),
                    eos_token_id: eos,
                    ..GenerateConfig::default()
                },
                |_| true,
            )
            .expect("off gen");

        let mut stats = Q4DFlashRunStats::default();
        let df = generate_qwen4_dflash2(
            &mut engine,
            &mut drafter,
            &toks,
            &GenerateConfig {
                max_tokens: 256,
                sampling: SamplingParams::greedy(),
                spec_mode: SpecMode::Auto,
                stop_token_ids: eog.clone(),
                eos_token_id: eos,
                ..GenerateConfig::default()
            },
            &mut stats,
            |_| true,
        )
        .expect("dflash2 gen");

        eprintln!(
            "[dflash2-parity] {label}: Off={:.1} tok/s  DFlash2={:.1} tok/s (mean_acc={:.2}, drafted={}, acc={}, draft={:.1}ms, verify={:.1}ms, inject={:.1}ms, suffix={}, misses={}, hist={:?})",
            off.decode_tok_s,
            df.decode_tok_s,
            df.spec_stats.mean_accept_len(),
            df.spec_stats.drafted,
            df.spec_stats.accepted,
            stats.draft_ms,
            stats.verify_ms,
            stats.inject_ms,
            stats.suffix_steps,
            stats.shortlist_misses,
            &stats.hist[..9]
        );
        assert_eq!(
            off.token_ids, df.token_ids,
            "{label} DFlash2 output diverged from SpecMode::Off!"
        );
    }
}
