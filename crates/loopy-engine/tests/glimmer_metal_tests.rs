#![cfg(target_os = "macos")]
//! Muse Glimmer 1.5 and DFlash-2 Metal GPU parity tests.
//!
//! Verifies target logits/greedy against `CpuGlimmerModel`, DFlash-2 candidates/scores against
//! `CpuDFlash2Drafter`, tree verification parity, speculative DFlash-2 + tree + SAM copy-lookup
//! exact greedy parity, and multi-user batch exact parity against single-stream decode.

use std::sync::Arc;

use loopy_core::{greedy_argmax, CpuDFlash2Drafter, CpuGlimmerModel, GlimmerActQuant};
use loopy_engine::{Device, GlimmerHeadMode, GlimmerMetalOptions, MetalGlimmerEngine};
use loopy_gguf::{
    build_mini_dflash2_gguf, build_mini_glimmer_gguf, GgufFile, MiniDFlash2Spec, MiniGlimmerSpec,
};

fn ref_kv_f16() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| std::env::set_var("LOOPY_REF_KV_F16", "1"));
}

fn target_gguf() -> Arc<GgufFile> {
    Arc::new(GgufFile::from_bytes(build_mini_glimmer_gguf(&MiniGlimmerSpec::default())).unwrap())
}

fn drafter_gguf() -> Arc<GgufFile> {
    Arc::new(GgufFile::from_bytes(build_mini_dflash2_gguf(&MiniDFlash2Spec::default())).unwrap())
}

fn test_tokens(n: usize, vocab: usize, seed: u32) -> Vec<u32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 8) % (vocab as u32 - 8)
        })
        .collect()
}

fn opts(act: GlimmerActQuant, max_tok: usize) -> GlimmerMetalOptions {
    GlimmerMetalOptions {
        ctx_len: 192,
        max_tok,
        act,
        drafter_act: GlimmerActQuant::None,
        lookup: 0,
        tree_nodes: 0,
        ..GlimmerMetalOptions::default()
    }
}

#[test]
fn target_greedy_matches_cpu_reference() {
    ref_kv_f16();
    let gguf = target_gguf();
    let vocab = MiniGlimmerSpec::default().vocab_size;
    let toks = test_tokens(24, vocab, 5);
    let dev = Device::system_default().unwrap();

    for act in [GlimmerActQuant::None, GlimmerActQuant::Int16, GlimmerActQuant::Int8] {
        let cpu = CpuGlimmerModel::from_gguf_with(gguf.clone(), act).unwrap();
        let mut state = cpu.new_state();
        let mut engine = MetalGlimmerEngine::load(dev.clone(), gguf.clone(), opts(act, 64), &[]).unwrap();

        let mut same = 0usize;
        for (pos, &tok) in toks.iter().enumerate() {
            let cpu_out = cpu.forward_token(tok, pos, &mut state).unwrap();
            let cpu_tok = greedy_argmax(&cpu_out.logits);
            let (gpu_tok, gpu_val) = engine.forward_slot(0, &[tok], GlimmerHeadMode::All).unwrap();
            if gpu_tok[0] == cpu_tok {
                same += 1;
            }
            let cpu_max = cpu_out.logits[cpu_tok as usize];
            let diff = (gpu_val[0] - cpu_max).abs();
            assert!(
                diff < if act == GlimmerActQuant::Int8 { 0.35 } else { 0.02 },
                "act={act:?} pos={pos}: gpu_val={} cpu_max={} diff={diff}",
                gpu_val[0],
                cpu_max
            );
        }
        assert!(
            same >= toks.len() - 1,
            "act={act:?}: only {same}/{} top-1 tokens matched CPU ref",
            toks.len()
        );
    }
}

#[test]
fn prefill_and_decode_match_single_steps() {
    let gguf = target_gguf();
    let vocab = MiniGlimmerSpec::default().vocab_size;
    let prompt = test_tokens(40, vocab, 19);
    let dev = Device::system_default().unwrap();

    let mut single = MetalGlimmerEngine::load(dev.clone(), gguf.clone(), opts(GlimmerActQuant::None, 64), &[]).unwrap();
    let mut last_single = 0u32;
    for &t in &prompt {
        let (ot, _) = single.forward_slot(0, &[t], GlimmerHeadMode::All).unwrap();
        last_single = ot[0];
    }
    let mut seq_single = vec![last_single];
    let mut cur = last_single;
    for _ in 0..19 {
        let (ot, _) = single.forward_slot(0, &[cur], GlimmerHeadMode::All).unwrap();
        cur = ot[0];
        seq_single.push(cur);
    }

    let mut batched = MetalGlimmerEngine::load(dev, gguf, opts(GlimmerActQuant::None, 64), &[]).unwrap();
    let (seq_batched, _) = batched.bench_target(&prompt, 20, &[]).unwrap();
    assert_eq!(seq_batched, seq_single);
}

#[test]
fn drafter_matches_cpu_reference() {
    ref_kv_f16();
    let tg = target_gguf();
    let dg = drafter_gguf();
    let vocab = MiniGlimmerSpec::default().vocab_size;
    let prompt = test_tokens(20, vocab, 31);
    let dev = Device::system_default().unwrap();

    let cpu_t = CpuGlimmerModel::from_gguf_with(tg.clone(), GlimmerActQuant::None).unwrap();
    let cpu_d = CpuDFlash2Drafter::from_gguf_with(dg.clone(), tg.clone(), GlimmerActQuant::None).unwrap();
    let taps = cpu_d.config().target_layers.clone();
    let mut t_state = cpu_t.new_state();
    let mut d_state = cpu_d.new_state();
    let mut anchor = 0u32;
    for (pos, &tok) in prompt.iter().enumerate() {
        let (out, captured) = cpu_t.forward_token_taps(tok, pos, &mut t_state, true, &taps).unwrap();
        let refs: Vec<&[f32]> = captured.layer_inputs.iter().map(Vec::as_slice).collect();
        cpu_d.inject(&mut d_state, pos, &refs).unwrap();
        anchor = greedy_argmax(&out.logits);
    }
    let n_block = cpu_d.config().block_size;
    let cpu_blk = cpu_d.block(&d_state, anchor, n_block).unwrap();
    let cpu_draft = cpu_d.walk(&cpu_blk, 0.0);

    let mut gpu = MetalGlimmerEngine::load_with_drafter(dev, tg, dg, opts(GlimmerActQuant::None, 64)).unwrap();
    let gpu_anchor = gpu.prefill(&prompt).unwrap();
    assert_eq!(gpu_anchor, anchor);

    let (cand, unary, scores, top_k) = gpu.draft_lattice(gpu_anchor, n_block).unwrap();
    let n_slots = n_block - 1;
    for s in 0..n_slots {
        let g_cand = &cand[s * top_k..(s + 1) * top_k];
        let c_cand = &cpu_blk.candidates[s + 1];
        assert_eq!(g_cand[0], c_cand[0], "slot {s}: top-1 candidate mismatch");
        let u_diff = (unary[s * top_k] - cpu_blk.unary[s + 1][0]).abs();
        assert!(u_diff < 0.05, "slot {s}: unary diff {u_diff}");
        let sc_diff = (scores[s * top_k * top_k] - cpu_blk.scores[s + 1][0]).abs();
        assert!(sc_diff < 0.05, "slot {s}: score diff {sc_diff}");
    }

    let gpu_draft = gpu.draft(gpu_anchor, n_slots, 0.0).unwrap();
    assert_eq!(gpu_draft, cpu_draft.tokens);
}

#[test]
fn speculative_dflash2_trees_and_lookup_match_plain_greedy() {
    let tg = target_gguf();
    let dg = drafter_gguf();
    let vocab = MiniGlimmerSpec::default().vocab_size;
    let mut prompt = test_tokens(32, vocab, 77);
    // Append a repeated span so lookup copy paths are exercised too.
    let repeat = prompt[4..20].to_vec();
    prompt.extend_from_slice(&repeat);
    let dev = Device::system_default().unwrap();

    let mut plain = MetalGlimmerEngine::load(dev.clone(), tg.clone(), opts(GlimmerActQuant::None, 64), &[]).unwrap();
    let (expected, _) = plain.bench_target(&prompt, 40, &[]).unwrap();

    // 1. Chain only (no trees, no lookup)
    let mut eng_chain = MetalGlimmerEngine::load_with_drafter(
        dev.clone(),
        tg.clone(),
        dg.clone(),
        opts(GlimmerActQuant::None, 64),
    )
    .unwrap();
    let max_d = eng_chain.max_draft();
    let (actual_chain, st_chain) = eng_chain.generate_dflash2(&prompt, 40, &[], max_d, 0.0, |_| {}).unwrap();
    assert_eq!(actual_chain, expected, "chain speculative output diverged from plain greedy");
    assert!(st_chain.spec.steps > 0);

    // 2. Trees + SAM lookup enabled
    let tree_opts = GlimmerMetalOptions {
        ctx_len: 192,
        max_tok: 64,
        act: GlimmerActQuant::None,
        drafter_act: GlimmerActQuant::None,
        lookup: 48,
        lookup_min_match: 3,
        lookup_strong_match: 8,
        lookup_strong_level: 1,
        lookup_ramp: 1,
        tree_nodes: 15,
    };
    let mut eng_tree = MetalGlimmerEngine::load_with_drafter(dev, tg, dg, tree_opts).unwrap();
    let (actual_tree, st_tree) = eng_tree.generate_dflash2(&prompt, 40, &[], max_d, 0.0, |_| {}).unwrap();
    assert_eq!(actual_tree, expected, "tree+lookup speculative output diverged from plain greedy");
    assert!(st_tree.spec.steps > 0);
}

#[test]
fn multi_user_batch_matches_single_stream_exact() {
    let tg = target_gguf();
    let vocab = MiniGlimmerSpec::default().vocab_size;
    let dev = Device::system_default().unwrap();

    let prompts: Vec<Vec<u32>> = (0..8)
        .map(|i| test_tokens(10 + i * 3, vocab, 100 + i as u32 * 17))
        .collect();
    let refs: Vec<&[u32]> = prompts.iter().map(Vec::as_slice).collect();

    let mut single = MetalGlimmerEngine::load(dev.clone(), tg.clone(), opts(GlimmerActQuant::None, 64), &[]).unwrap();
    let mut expected = Vec::with_capacity(8);
    for p in &refs {
        let (toks, _) = single.bench_target(p, 24, &[]).unwrap();
        expected.push(toks);
    }

    // Verify exact batch-size invariance: B=2, B=4, B=8 must match each other token-for-token,
    // and match single-stream greedy under exact f32 GEMV (`LOOPY_GLIMMER_METAL_MODE=gemv`).
    let mut batch_eng = MetalGlimmerEngine::load_batch(dev.clone(), tg.clone(), opts(GlimmerActQuant::None, 64), 8).unwrap();
    let s8 = batch_eng.generate_batch_greedy(&refs[..8], &[24; 8], &[]).unwrap();
    for b in [2usize, 4] {
        let max_toks = vec![24usize; b];
        let stats = batch_eng.generate_batch_greedy(&refs[..b], &max_toks, &[]).unwrap();
        assert_eq!(stats.streams.len(), b);
        for s in 0..b {
            assert_eq!(
                stats.streams[s], s8.streams[s],
                "Metal batch B={b} slot {s} diverged from B=8"
            );
        }
    }
    // Verify exact parity vs B=1 single-stream in bit-exact GEMV mode.
    let mut batch_exact = MetalGlimmerEngine::load_batch(dev, tg, opts(GlimmerActQuant::None, 64), 8).unwrap();
    batch_exact.set_mat_mode("gemv");
    let exact4 = batch_exact.generate_batch_greedy(&refs[..4], &[24; 4], &[]).unwrap();
    for s in 0..4 {
        assert_eq!(
            exact4.streams[s], expected[s],
            "Metal exact batch B=4 slot {s} diverged from single-stream greedy"
        );
    }
}
