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
        assert!(u_diff < 0.08, "slot {s}: unary diff {u_diff}");
        let sc_diff = (scores[s * top_k * top_k] - cpu_blk.scores[s + 1][0]).abs();
        assert!(sc_diff < 0.08, "slot {s}: score diff {sc_diff}");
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

#[test]
fn flash_attn_gqa16_and_dfl_match_split_exact() {
    use loopy_metal::glimmer_dflash2::{DflBlockAttnParams, GlimmerDFlash2Ops};
    use loopy_metal::glimmer_ops::{GlmAttnParams, GlimmerOps};
    use loopy_metal::{CommandBatch, MetalDevice, PipelineCache};
    use std::sync::Arc;

    let dev = MetalDevice::system_default().unwrap();
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    let ops = GlimmerOps::new(cache.clone());
    let dfl_ops = GlimmerDFlash2Ops::new(cache);

    let mut seed = 1337u64;
    let mut next_f = || -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((seed >> 40) as f32) / ((1u64 << 24) as f32)) * 2.0 - 1.0
    };

    // 1. Target GQA-16 FlashAttention (32 heads, 2 kv_heads, hd=128) across modes 0, 1, 2 (SWA + Full).
    let (n_heads, n_kv, hd) = (32usize, 2usize, 128usize);
    let q_dim = n_heads * hd;
    let kv_dim = n_kv * hd;
    let max_tok = 16usize;
    let kv_cap = 320usize;
    let n_slots = 4usize;

    let q_data: Vec<f32> = (0..max_tok * q_dim).map(|_| next_f() * 0.5).collect();
    let g_data: Vec<f32> = (0..max_tok * q_dim).map(|_| next_f()).collect();
    let kv_k_data: Vec<u16> = (0..n_slots * kv_cap * kv_dim)
        .map(|_| half::f16::from_f32(next_f() * 0.5).to_bits())
        .collect();
    let kv_v_data: Vec<u16> = (0..n_slots * kv_cap * kv_dim)
        .map(|_| half::f16::from_f32(next_f() * 0.5).to_bits())
        .collect();
    let nk_data: Vec<u16> = (0..max_tok * kv_dim)
        .map(|_| half::f16::from_f32(next_f() * 0.5).to_bits())
        .collect();
    let nv_data: Vec<u16> = (0..max_tok * kv_dim)
        .map(|_| half::f16::from_f32(next_f() * 0.5).to_bits())
        .collect();

    let q_v = dev.alloc_shared_init(&q_data, None).unwrap().full_view();
    let g_v = dev.alloc_shared_init(&g_data, None).unwrap().full_view();
    let kv_k_v = dev.alloc_shared_init(&kv_k_data, None).unwrap().full_view();
    let kv_v_v = dev.alloc_shared_init(&kv_v_data, None).unwrap().full_view();
    let nk_v = dev.alloc_shared_init(&nk_data, None).unwrap().full_view();
    let nv_v = dev.alloc_shared_init(&nv_data, None).unwrap().full_view();
    let part_v = dev
        .alloc_shared_zeroed(GlimmerOps::attn_partial_floats(max_tok, n_heads, hd) * 4, None)
        .unwrap()
        .full_view();
    let out_ref_v = dev.alloc_shared_zeroed(max_tok * q_dim * 4, None).unwrap().full_view();
    let out_fl_v = dev.alloc_shared_zeroed(max_tok * q_dim * 4, None).unwrap().full_view();

    // Build tree meta (mode=2) for 13 nodes with branching parents.
    let parents: [usize; 13] = [0, 0, 1, 2, 1, 4, 0, 6, 7, 3, 9, 5, 10];
    let mut tree_meta = vec![0u32; 64 + 64 * 32];
    let mut depths = [0u32; 13];
    for t in 0..13 {
        if t > 0 {
            depths[t] = depths[parents[t]] + 1;
        }
        tree_meta[t] = depths[t];
        let mut chain = Vec::new();
        let mut cur = t;
        loop {
            chain.push(cur as u32);
            if cur == 0 {
                break;
            }
            cur = parents[cur];
        }
        chain.reverse();
        for (d, &nid) in chain.iter().enumerate() {
            tree_meta[64 + t * 32 + d] = nid;
        }
    }
    let tree_meta_v = dev.alloc_shared_init(&tree_meta, None).unwrap().full_view();

    // Build batch meta (mode=1) for 4 slots at different positions.
    let mut batch_meta = vec![0u32; 128];
    for s in 0..4 {
        batch_meta[s] = s as u32;
        batch_meta[64 + s] = (40 + s * 61) as u32;
    }
    let batch_meta_v = dev.alloc_shared_init(&batch_meta, None).unwrap().full_view();

    let scale = 1.0f32 / (hd as f32).sqrt();
    for &(mode, n_tok, pos0, is_swa, sw, n_splits) in &[
        (0u32, 1u32, 180u32, 0u32, 128u32, 1u32),
        (0, 11, 200, 1, 128, 1),
        (0, 11, 200, 0, 128, 4),
        (1, 4, 0, 1, 128, 1),
        (1, 4, 0, 0, 128, 4),
        (2, 13, 190, 0, 128, 1),
        (2, 13, 190, 1, 128, 4),
    ] {
        let meta_v = if mode == 1 { &batch_meta_v } else { &tree_meta_v };
        let p = GlmAttnParams {
            n_tok,
            n_heads: n_heads as u32,
            n_kv_heads: n_kv as u32,
            hd: hd as u32,
            q_stride: q_dim as u32,
            gate_stride: q_dim as u32,
            out_stride: q_dim as u32,
            kv_dim: kv_dim as u32,
            kv_slot_stride: (kv_cap * kv_dim) as u32,
            pos0,
            slot0: 0,
            sliding_window: sw,
            is_swa,
            mode,
            n_splits,
            scale,
        };
        std::env::set_var("LOOPY_GLIMMER_FLASH_ATTN", "0");
        let cmd = CommandBatch::begin(&dev, None, Some("attn_ref")).unwrap();
        ops.attn_gated(&cmd, &q_v, &kv_k_v, &kv_v_v, &nk_v, &nv_v, meta_v, &part_v, &g_v, &out_ref_v, p).unwrap();
        cmd.commit_and_wait().unwrap();

        std::env::remove_var("LOOPY_GLIMMER_FLASH_ATTN");
        let cmd = CommandBatch::begin(&dev, None, Some("attn_fl")).unwrap();
        ops.attn_gated(&cmd, &q_v, &kv_k_v, &kv_v_v, &nk_v, &nv_v, meta_v, &part_v, &g_v, &out_fl_v, p).unwrap();
        cmd.commit_and_wait().unwrap();

        let r = out_ref_v.buffer.read_vec::<f32>(n_tok as usize * q_dim);
        let f = out_fl_v.buffer.read_vec::<f32>(n_tok as usize * q_dim);
        let max_d = r.iter().zip(&f).fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(
            max_d < 2e-3,
            "glm_attn_gqa16_flash mismatch mode={mode} n={n_tok} swa={is_swa} sp={n_splits}: max_diff={max_d}"
        );
    }

    // 2. DFlash-2 GQA-2 and GQA-4 FlashAttention (hd=128) for n_block=8 & 16 (SWA + Full).
    for &(dh, dkv) in &[(16usize, 8usize), (32usize, 8usize)] {
        let dq_dim = dh * hd;
        let dkv_dim = dkv * hd;
        let dq_v = dev.alloc_shared_init(&(0..16 * dq_dim).map(|_| next_f() * 0.5).collect::<Vec<_>>(), None).unwrap().full_view();
        let dck_v = dev.alloc_shared_init(&(0..220 * dkv_dim).map(|_| half::f16::from_f32(next_f() * 0.5).to_bits()).collect::<Vec<_>>(), None).unwrap().full_view();
        let dcv_v = dev.alloc_shared_init(&(0..220 * dkv_dim).map(|_| half::f16::from_f32(next_f() * 0.5).to_bits()).collect::<Vec<_>>(), None).unwrap().full_view();
        let dbk_v = dev.alloc_shared_init(&(0..16 * dkv_dim).map(|_| next_f() * 0.5).collect::<Vec<_>>(), None).unwrap().full_view();
        let dbv_v = dev.alloc_shared_init(&(0..16 * dkv_dim).map(|_| next_f() * 0.5).collect::<Vec<_>>(), None).unwrap().full_view();
        let dpart_v = dev.alloc_shared_zeroed(GlimmerOps::attn_partial_floats(16, dh, hd) * 4, None).unwrap().full_view();
        let dref_v = dev.alloc_shared_zeroed(16 * dq_dim * 4, None).unwrap().full_view();
        let dfl_v = dev.alloc_shared_zeroed(16 * dq_dim * 4, None).unwrap().full_view();

        for &(n_block, n_ctx, is_swa) in &[(8u32, 190u32, 0u32), (16, 190, 0), (16, 190, 1)] {
            let dp = DflBlockAttnParams {
                n_block,
                n_ctx,
                n_heads: dh as u32,
                n_kv_heads: dkv as u32,
                hd: hd as u32,
                kv_dim: dkv_dim as u32,
                sliding_window: 128,
                is_swa,
                n_splits: 2,
                scale,
                _pad0: 0,
                _pad1: 0,
            };
            std::env::set_var("LOOPY_GLIMMER_FLASH_ATTN", "0");
            let cmd = CommandBatch::begin(&dev, None, Some("dfl_ref")).unwrap();
            dfl_ops.block_attn(&cmd, &dq_v, &dck_v, &dcv_v, &dbk_v, &dbv_v, &dpart_v, &dref_v, dp).unwrap();
            cmd.commit_and_wait().unwrap();

            std::env::remove_var("LOOPY_GLIMMER_FLASH_ATTN");
            let cmd = CommandBatch::begin(&dev, None, Some("dfl_fl")).unwrap();
            dfl_ops.block_attn(&cmd, &dq_v, &dck_v, &dcv_v, &dbk_v, &dbv_v, &dpart_v, &dfl_v, dp).unwrap();
            cmd.commit_and_wait().unwrap();

            let r = dref_v.buffer.read_vec::<f32>(n_block as usize * dq_dim);
            let f = dfl_v.buffer.read_vec::<f32>(n_block as usize * dq_dim);
            let max_d = r.iter().zip(&f).fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
            assert!(
                max_d < 2e-3,
                "dfl_block_attn_flash mismatch dh={dh} dkv={dkv} n_block={n_block} swa={is_swa}: max_diff={max_d}"
            );
        }
    }
}
