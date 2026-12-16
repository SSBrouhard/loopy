#![cfg(not(target_os = "macos"))]
//! Batched Inkling 2 CUDA engine tests (F16 KV, FP8 KV, CUDA graph, B < 8 and B >= 8).

use std::sync::Arc;

use loopy_core::SamplingParams;
use loopy_engine::{
    BatchEngineConfig, BatchInkling2Engine, CudaInkling2Engine, Device, EngineConfig,
    GenerateConfig, Inkling2Weights, SamplingMode, SpecMode,
};
use loopy_gguf::{build_mini_inkling2_gguf, GgufFile, MiniInkling2Spec};

const LOGIT_TOL: f32 = 5e-2;

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn test_tokens(n: usize, seed: usize, vocab: usize) -> Vec<u32> {
    (0..n)
        .map(|i| ((i * 7 + 3 + seed * 13) % (vocab - 8)) as u32)
        .collect()
}

fn greedy_single_tokens(engine: &mut CudaInkling2Engine, prompt: &[u32], max_tokens: usize) -> Vec<u32> {
    let cfg = GenerateConfig {
        max_tokens,
        sampling: SamplingParams::greedy(),
        spec_mode: SpecMode::Off,
        stop_token_ids: Vec::new(),
        eos_token_id: None,
        ..GenerateConfig::default()
    };
    let mut out_tokens = Vec::new();
    let res = engine
        .generate_with_callback(prompt, &cfg, |toks| {
            out_tokens.extend_from_slice(toks);
            true
        })
        .expect("single generate");
    assert_eq!(out_tokens, res.token_ids);
    res.token_ids
}

#[test]
fn test_inkling2_batch_matches_single_f16_kv() {
    check_batch_f16(&MiniInkling2Spec::default(), [5, 12, 20, 35]);
}

#[test]
fn test_inkling2_batch_wide_heads_mixed_splits() {
    let spec = MiniInkling2Spec {
        n_heads: 6,
        n_kv_heads: 2,
        head_dim: 128,
        rel_dim: 16,
        rel_extent: 40,
        sliding_window: 48,
        ..MiniInkling2Spec::default()
    };
    // Full attention spans multiple splits. The 48-key sliding window crosses
    // a block boundary during decode but still uses a single split.
    check_batch_f16(&spec, [62, 5, 127, 197]);
}

fn check_batch_f16(spec: &MiniInkling2Spec, lengths: [usize; 4]) {
    let gguf = Arc::new(
        GgufFile::from_bytes(build_mini_inkling2_gguf(spec)).expect("parse synthetic gguf"),
    );
    let device = Device::system_default().expect("cuda device");
    let weights = Arc::new(
        Inkling2Weights::load_from_gguf_file(device, Arc::clone(&gguf)).expect("load weights"),
    );

    let mut single = CudaInkling2Engine::new(Arc::clone(&weights), EngineConfig::default())
        .expect("single engine");

    let prompts: Vec<_> = lengths
        .into_iter()
        .enumerate()
        .map(|(seed, len)| test_tokens(len, seed, spec.vocab_size_unpadded))
        .collect();
    let max_tokens = 8usize;

    let mut expected_tokens = Vec::with_capacity(prompts.len());
    let mut expected_logits = Vec::with_capacity(prompts.len());
    for p in &prompts {
        single.reset().expect("reset single");
        let pf = single.prefill(p, SamplingMode::Logits).expect("single prefill");
        expected_logits.push(pf.logits.expect("single logits"));
        expected_tokens.push(greedy_single_tokens(&mut single, p, max_tokens));
    }

    let mut batch = BatchInkling2Engine::with_fp8_kv(
        Arc::clone(&weights),
        BatchEngineConfig {
            max_batch: 4,
            initial_full_kv_capacity: 256,
            ..BatchEngineConfig::default()
        },
        false,
    )
    .expect("batch engine f16 kv");

    // 1. Check B=1 with graph disabled and graph enabled against single prefill logits and decode.
    for graph_on in [false, true] {
        batch.set_graph_enabled(graph_on);
        batch.clear();
        let pf = batch
            .prefill_slot(0, &prompts[0], 0, SamplingMode::Logits)
            .expect("batch prefill b1");
        let blogits = pf.logits.as_ref().expect("batch logits");
        let diff = max_abs_diff(&expected_logits[0], blogits);
        assert!(diff < LOGIT_TOL, "graph={graph_on} short prefill logit diff {diff}");
        assert_eq!(pf.next_token_id, expected_tokens[0][0]);

        let mut gen = vec![pf.next_token_id];
        let mut cur = pf.next_token_id;
        for _ in 1..max_tokens {
            let step = batch.step_batch(&[(0, cur)]).expect("step b1");
            cur = step.slot_tokens[0].1;
            gen.push(cur);
        }
        assert_eq!(gen, expected_tokens[0], "b1 greedy mismatch (graph={graph_on})");
    }

    // 2. Check B=4 heterogeneous lengths (mix of <= 16 and > 16 fast prefill) with graph enabled.
    batch.set_graph_enabled(true);
    let p_refs: Vec<&[u32]> = prompts.iter().map(Vec::as_slice).collect();
    let stats = batch
        .generate_batch_greedy(&p_refs, max_tokens, None, &[], 0)
        .expect("generate_batch_greedy b4");
    assert_eq!(stats.streams.len(), 4);
    for (i, st) in stats.streams.iter().enumerate() {
        assert_eq!(
            st.generated, expected_tokens[i],
            "stream {i} (len={}) diverged from single-stream greedy",
            prompts[i].len()
        );
    }
}

#[test]
fn test_inkling2_batch_fp8_kv_and_b16() {
    let spec = MiniInkling2Spec::default();
    let gguf = Arc::new(
        GgufFile::from_bytes(build_mini_inkling2_gguf(&spec)).expect("parse synthetic gguf"),
    );
    let device = Device::system_default().expect("cuda device");
    let weights = Arc::new(
        Inkling2Weights::load_from_gguf_file(device, Arc::clone(&gguf)).expect("load weights"),
    );

    let mut single = CudaInkling2Engine::new(Arc::clone(&weights), EngineConfig::default())
        .expect("single engine");

    let base_prompts: Vec<Vec<u32>> = (0..16)
        .map(|i| test_tokens(8 + (i % 4) * 9, i, spec.vocab_size_unpadded))
        .collect();
    let max_tokens = 6usize;

    let mut batch = BatchInkling2Engine::with_fp8_kv(
        Arc::clone(&weights),
        BatchEngineConfig {
            max_batch: 16,
            initial_full_kv_capacity: 256,
            ..BatchEngineConfig::default()
        },
        true,
    )
    .expect("batch engine fp8 kv");
    assert!(batch.fp8_kv());
    batch.warmup().expect("warmup fp8 b16");

    // Verify long prompt fast prefill + FP8 quantization produces finite logits and close match.
    let long_p = test_tokens(28, 9, spec.vocab_size_unpadded);
    single.reset().expect("reset single");
    let single_pf = single.prefill(&long_p, SamplingMode::Logits).expect("single long");
    let batch_pf = batch
        .prefill_slot(0, &long_p, 0, SamplingMode::Logits)
        .expect("batch fp8 long");
    let bl = batch_pf.logits.as_ref().expect("fp8 logits");
    assert!(bl.iter().all(|v| v.is_finite()), "non-finite logits in fp8 prefill");
    let diff = max_abs_diff(single_pf.logits.as_ref().unwrap(), bl);
    assert!(diff < 0.25, "fp8 prefill logit drift {diff} too large");

    let p_refs: Vec<&[u32]> = base_prompts.iter().map(Vec::as_slice).collect();
    let stats = batch
        .generate_batch_greedy(&p_refs, max_tokens, None, &[], 0)
        .expect("generate_batch_greedy fp8 b16");
    assert_eq!(stats.streams.len(), 16);
    for (i, st) in stats.streams.iter().enumerate() {
        assert_eq!(st.generated.len(), max_tokens, "stream {i} token count");
        assert!(
            st.generated.iter().all(|&t| (t as usize) < spec.vocab_size_unpadded),
            "stream {i} invalid token id"
        );
    }
}

#[test]
#[ignore]
fn test_real_inkling2_mini_batch() {
    let Ok(path) = std::env::var("LOOPY_INKLING2_GGUF") else {
        eprintln!("LOOPY_INKLING2_GGUF is not set, skipping");
        return;
    };
    let gguf = Arc::new(GgufFile::open(&path).expect("open gguf"));
    let device = Device::system_default().expect("cuda device");
    let weights = Arc::new(
        Inkling2Weights::load_from_gguf_file(device, gguf).expect("load weights"),
    );
    let vocab = weights.config().vocab_size_unpadded;

    let mut single = CudaInkling2Engine::new(Arc::clone(&weights), EngineConfig::default())
        .expect("single engine");
    let prompt = test_tokens(32, 7, vocab);
    let max_tokens = 16usize;

    let mut single_logits_steps = Vec::with_capacity(max_tokens);
    let mut ref_tokens = Vec::with_capacity(max_tokens);
    let spf = single.prefill(&prompt, SamplingMode::Logits).expect("single prefill");
    ref_tokens.push(spf.next_token_id);
    single_logits_steps.push(spf.logits.expect("single pf logits"));
    for step in 1..max_tokens {
        let cur = ref_tokens[step - 1];
        let fw = single.forward_window(&[cur], SamplingMode::Logits).expect("single forward");
        ref_tokens.push(fw.token_ids[0]);
        single_logits_steps.push(fw.logits.expect("single step logits"));
    }
    drop(single);

    // B=8 F16 KV: inspect logits step by step vs single-stream greedy on the real model.
    let mut b8 = BatchInkling2Engine::with_fp8_kv(
        Arc::clone(&weights),
        BatchEngineConfig {
            max_batch: 8,
            initial_full_kv_capacity: 256,
            ..BatchEngineConfig::default()
        },
        false,
    )
    .expect("batch b8 f16");
    b8.warmup().expect("warmup b8");

    let top2_info = |logits: &[f32]| -> (u32, f32, u32, f32) {
        let mut best1 = (0u32, f32::NEG_INFINITY);
        let mut best2 = (0u32, f32::NEG_INFINITY);
        for (i, &v) in logits.iter().enumerate() {
            if v > best1.1 {
                best2 = best1;
                best1 = (i as u32, v);
            } else if v > best2.1 {
                best2 = (i as u32, v);
            }
        }
        (best1.0, best1.1, best2.0, best2.1)
    };

    let mut b8_cur = Vec::with_capacity(8);
    let bpf0 = b8.prefill_slot(0, &prompt, 0, SamplingMode::Logits).expect("b8 pf 0");
    let b8_logits0 = bpf0.logits.expect("b8 pf0 logits");
    b8_cur.push(bpf0.next_token_id);
    for s in 1..8 {
        let bpf = b8.prefill_slot(s, &prompt, 0, SamplingMode::Greedy).expect("b8 pf");
        b8_cur.push(bpf.next_token_id);
    }
    let d0 = max_abs_diff(&single_logits_steps[0], &b8_logits0);
    assert!(d0 < 1e-2, "real model B=8 step 0 logit diff {d0} too large");
    assert_eq!(b8_cur[0], ref_tokens[0], "real model B=8 step 0 token mismatch");

    let mut b8_seq = vec![b8_cur[0]];
    let mut diverged = false;
    for step in 1..max_tokens {
        let active: Vec<(usize, u32)> = b8_cur.iter().copied().enumerate().collect();
        let (st, b_logits) = b8.step_batch_with_slot0_logits(&active).expect("b8 step");
        for (slot, tok) in st.slot_tokens {
            b8_cur[slot] = tok;
        }
        let b8_tok = b8_cur[0];
        b8_seq.push(b8_tok);
        let (b1, _, _, _) = top2_info(&b_logits);
        assert_eq!(b8_tok, b1, "real model B=8 step {step} argmax mismatch vs logits");
        if !diverged {
            if b8_tok == ref_tokens[step] {
                let d = max_abs_diff(&single_logits_steps[step], &b_logits);
                assert!(d < 5e-2, "real model B=8 step {step} logit diff {d} too large");
            } else {
                assert!(step >= 5, "real model B=8 diverged early at step {step}");
                let (s1, sv1, _s2, sv2) = top2_info(&single_logits_steps[step]);
                assert_eq!(s1, ref_tokens[step]);
                let top2_margin = sv1 - sv2;
                let gap = single_logits_steps[step][ref_tokens[step] as usize]
                    - single_logits_steps[step][b8_tok as usize];
                assert!(
                    top2_margin < 0.10 && gap < 0.10,
                    "real model B=8 step {step} non-near-tie divergence: ref={} b8={} margin={top2_margin:.4} gap={gap:.4}",
                    ref_tokens[step], b8_tok
                );
                diverged = true;
            }
        }
    }

    b8.clear();
    let prompts8 = vec![prompt.as_slice(); 8];
    let res8 = b8
        .generate_batch_greedy(&prompts8, max_tokens, None, &[], 0)
        .expect("generate b8");
    assert_eq!(res8.streams[0].generated, b8_seq, "real model B=8 stream 0 non-deterministic");
    for (i, s) in res8.streams.iter().enumerate() {
        assert_eq!(
            s.generated, res8.streams[0].generated,
            "real model B=8 stream {i} differed from stream 0"
        );
    }
    drop(b8);

    // B=32 auto FP8 KV: exercise large batching + FP8 KV + dynamic conv taps.
    let mut b32 = BatchInkling2Engine::from_weights(
        weights,
        BatchEngineConfig {
            max_batch: 32,
            initial_full_kv_capacity: 256,
            ..BatchEngineConfig::default()
        },
    )
    .expect("batch b32 fp8");
    assert!(b32.fp8_kv());
    b32.warmup().expect("warmup b32");
    let prompts32 = vec![prompt.as_slice(); 32];
    let res32 = b32
        .generate_batch_greedy(&prompts32, max_tokens, None, &[], 0)
        .expect("generate b32");
    assert_eq!(res32.streams.len(), 32);
    eprintln!(
        "real Inkling 2 Mini B=32 FP8 KV: {:.1} agg decode tok/s",
        res32.agg_decode_tok_per_sec
    );
}
