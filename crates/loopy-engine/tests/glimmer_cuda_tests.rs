#![cfg(not(target_os = "macos"))]
//! Muse Glimmer and its DFlash-2 drafter on CUDA. These need a CUDA device, so they only run on
//! the GPU box.
//!
//! The synthetic tests check the engine against `loopy_core::CpuGlimmerModel` and
//! `CpuDFlash2Drafter` on the mini models, that a token gets the same bits in every kind of
//! pass, and that speculative decoding emits the plain greedy tokens. The real-model test is
//! ignored by default:
//! `LOOPY_GLIMMER_GGUF=... LOOPY_GLIMMER_DFLASH_GGUF=... cargo test --release -p loopy-engine
//! --test glimmer_cuda_tests -- --ignored --nocapture`.

use std::sync::Arc;

use loopy_core::{CpuDFlash2Drafter, CpuGlimmerModel, GlimmerActQuant};
use loopy_engine::{CudaGlimmerEngine, GlimmerCudaOptions};
use loopy_gguf::{
    build_mini_dflash2_gguf, build_mini_glimmer_gguf, GgufFile, MiniDFlash2Spec, MiniGlimmerSpec,
};

/// The CPU target rounds cached K and V to f16 like the engine.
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

/// Lookup extension and draft trees off: the tests that script drafts count on one chain of
/// one block per step.
fn opts(act: GlimmerActQuant, max_tok: usize) -> GlimmerCudaOptions {
    GlimmerCudaOptions { ctx_len: 160, max_tok, act, lookup: 0, tree_nodes: 0, ..GlimmerCudaOptions::default() }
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

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Per-token logits, taps and greedy tokens of single-token passes.
fn single_steps(engine: &mut CudaGlimmerEngine, toks: &[u32], taps: bool) -> (Vec<Vec<f32>>, Vec<Vec<Vec<f32>>>, Vec<u32>) {
    let mut logits = Vec::new();
    let mut tap_rows = Vec::new();
    let mut greedy = Vec::new();
    for &t in toks {
        greedy.push(engine.step(t).unwrap());
        logits.push(engine.last_logits(0).unwrap());
        if taps {
            tap_rows.push(engine.last_taps(0).unwrap());
        }
    }
    (logits, tap_rows, greedy)
}

#[test]
fn logits_match_the_cpu_reference() {
    ref_kv_f16();
    let gguf = target_gguf();
    let vocab = MiniGlimmerSpec::default().vocab_size;
    let toks = test_tokens(24, vocab, 5);
    // The bounds are the reference's own sensitivity to float rounding: with f64 instead of f32
    // dot products it moves its logits by 3e-3 (int16) and 9e-2 (int8) on this model, because a
    // last-bit change can move an activation code or an f16 cache entry by one step. Until the
    // first such step the int8 engine follows the reference to float precision, which the
    // first positions check.
    for (act, tol) in [(GlimmerActQuant::Int16, 1e-2f32), (GlimmerActQuant::Int8, 0.3)] {
        let cpu = CpuGlimmerModel::from_gguf_with(gguf.clone(), act).unwrap();
        let mut state = cpu.new_state();
        let mut engine = CudaGlimmerEngine::load(&gguf, opts(act, 128), &[]).unwrap();
        let mut worst = 0.0f32;
        let mut same_top = 0usize;
        for (pos, &t) in toks.iter().enumerate() {
            let want = cpu.forward_token(t, pos, &mut state).unwrap();
            let g = engine.step(t).unwrap();
            let got = engine.last_logits(0).unwrap();
            let dl = max_abs_diff(&got, &want.logits);
            let dh = max_abs_diff(&engine.last_hidden(0).unwrap(), &want.h_nextn);
            if std::env::var("LOOPY_TEST_VERBOSE").is_ok() {
                let ml = want.logits.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                let mh = want.h_nextn.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                eprintln!("{act:?} pos {pos}: logit diff {dl:.3e} of {ml:.3e}, hidden diff {dh:.3e} of {mh:.3e}");
            }
            worst = worst.max(dl);
            worst = worst.max(dh * 0.1);
            if act == GlimmerActQuant::Int8
                && pos < 3
                && std::env::var("LOOPY_GLIMMER_F16_SCALES").as_deref() == Ok("0")
            {
                assert!(dl <= 1e-4 && dh <= 1e-4, "int8 pos {pos}: logit diff {dl}, hidden diff {dh}");
            }
            let top = want
                .logits
                .iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b })
                .0;
            same_top += (top as u32 == g) as usize;
            // The engine's greedy token is the first maximum of its own logits.
            let own = got
                .iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b })
                .0;
            assert_eq!(own as u32, g, "{act:?} pos {pos}: greedy token is not the argmax of the logits");
        }
        eprintln!("{act:?}: max |logit diff| {worst:.3e}, same greedy token {same_top}/{}", toks.len());
        assert!(worst <= tol, "{act:?}: max logit diff {worst} > {tol}");
        if act == GlimmerActQuant::Int16 {
            assert_eq!(same_top, toks.len());
        }
    }
}

#[test]
fn every_pass_shape_gives_the_same_bits() {
    let gguf = target_gguf();
    let spec = MiniGlimmerSpec::default();
    let toks = test_tokens(70, spec.vocab_size, 11);
    for act in [GlimmerActQuant::Int8, GlimmerActQuant::Int16] {
        let mut engine = CudaGlimmerEngine::load(&gguf, opts(act, 128), &[1, 4, 7]).unwrap();
        let (logits, taps, greedy) = single_steps(&mut engine, &toks, true);

        // Windows of every size class of the GEMM (1..=8, 9..=16, 17..=32, more).
        for win in [2usize, 7, 8, 9, 16, 17, 33, 70] {
            engine.reset().unwrap();
            let mut at = 0usize;
            while at < toks.len() {
                let end = (at + win).min(toks.len());
                let g = engine.forward_window(&toks[at..end]).unwrap();
                for j in 0..end - at {
                    assert_eq!(g[j], greedy[at + j], "{act:?} window {win} token {}", at + j);
                    assert_eq!(
                        bits(&engine.last_logits(j).unwrap()),
                        bits(&logits[at + j]),
                        "{act:?} window {win} token {}: logits differ from the single step",
                        at + j
                    );
                    let t = engine.last_taps(j).unwrap();
                    for (a, b) in t.iter().zip(&taps[at + j]) {
                        assert_eq!(bits(a), bits(b), "{act:?} window {win} token {}: taps differ", at + j);
                    }
                }
                at = end;
            }
        }

        // Prefill passes (LM head on the last token only).
        for max_tok in [5usize, 32, 128] {
            let mut pre = CudaGlimmerEngine::load(&gguf, opts(act, max_tok), &[]).unwrap();
            let next = pre.prefill(&toks).unwrap();
            assert_eq!(next, *greedy.last().unwrap(), "{act:?} prefill pass size {max_tok}");
        }
    }
}

/// Passes of several token blocks of the tiled matmul (more than 128 tokens) against windows
/// of 16.
#[test]
fn passes_longer_than_a_token_block_give_the_same_bits() {
    let gguf = target_gguf();
    let toks = test_tokens(300, MiniGlimmerSpec::default().vocab_size, 23);
    for act in [GlimmerActQuant::Int8, GlimmerActQuant::Int16] {
        let o = GlimmerCudaOptions { ctx_len: 320, max_tok: 512, act, ..GlimmerCudaOptions::default() };
        let mut engine = CudaGlimmerEngine::load(&gguf, o, &[1, 4, 7]).unwrap();
        let mut want = Vec::new();
        for chunk in toks.chunks(16) {
            let g = engine.forward_window(chunk).unwrap();
            for (j, tok) in g.iter().enumerate() {
                want.push((*tok, bits(&engine.last_logits(j).unwrap())));
            }
        }
        for win in [129usize, 300] {
            engine.reset().unwrap();
            let mut at = 0usize;
            for chunk in toks.chunks(win) {
                let g = engine.forward_window(chunk).unwrap();
                for (j, tok) in g.iter().enumerate() {
                    assert_eq!(*tok, want[at + j].0, "{act:?} window {win} token {}", at + j);
                    assert_eq!(
                        bits(&engine.last_logits(j).unwrap()),
                        want[at + j].1,
                        "{act:?} window {win} token {}: logits differ from windows of 16",
                        at + j
                    );
                }
                at += chunk.len();
            }
        }
    }
}

#[test]
fn graphs_and_pdl_do_not_change_results() {
    let gguf = target_gguf();
    let toks = test_tokens(40, MiniGlimmerSpec::default().vocab_size, 3);
    let mut base: Option<Vec<Vec<u32>>> = None;
    for (graphs, pdl) in [(true, true), (false, true), (true, false), (false, false)] {
        let o = GlimmerCudaOptions { graphs, pdl, ..opts(GlimmerActQuant::Int8, 128) };
        let mut engine = CudaGlimmerEngine::load(&gguf, o, &[]).unwrap();
        let mut rows = Vec::new();
        // Twice, so replayed graphs are covered as well as their capture.
        for _ in 0..2 {
            engine.reset().unwrap();
            for chunk in toks.chunks(9) {
                engine.forward_window(chunk).unwrap();
                rows.push(bits(&engine.last_logits(chunk.len() - 1).unwrap()));
            }
        }
        match &base {
            None => base = Some(rows),
            Some(b) => assert_eq!(&rows, b, "graphs {graphs} pdl {pdl}"),
        }
    }
}

#[test]
fn rollback_replays_exactly() {
    let gguf = target_gguf();
    let vocab = MiniGlimmerSpec::default().vocab_size;
    let toks = test_tokens(30, vocab, 17);
    let other = test_tokens(12, vocab, 99);
    let mut engine = CudaGlimmerEngine::load(&gguf, opts(GlimmerActQuant::Int8, 128), &[]).unwrap();
    engine.prefill(&toks[..18]).unwrap();
    let want_g = engine.forward_window(&toks[18..]).unwrap();
    let want: Vec<Vec<u32>> = (0..12).map(|j| bits(&engine.last_logits(j).unwrap())).collect();
    // Overwrite the tail with other tokens, roll back, and run the originals again.
    engine.truncate(18).unwrap();
    engine.forward_window(&other).unwrap();
    engine.truncate(21).unwrap();
    assert_eq!(engine.seq_len(), 21);
    engine.truncate(18).unwrap();
    let got_g = engine.forward_window(&toks[18..]).unwrap();
    assert_eq!(got_g, want_g);
    for (j, w) in want.iter().enumerate() {
        assert_eq!(&bits(&engine.last_logits(j).unwrap()), w, "token {j} after rollback");
    }
    assert_eq!(engine.token_history(), &toks[..]);
}

#[test]
fn drafter_matches_the_cpu_reference() {
    ref_kv_f16();
    let tg = target_gguf();
    let dg = drafter_gguf();
    let dspec = MiniDFlash2Spec::default();
    let vocab = MiniGlimmerSpec::default().vocab_size;
    // Both sides run the target and the drafter with int16 codes, so the drafter's inputs agree.
    let act = GlimmerActQuant::Int16;
    let cpu_t = CpuGlimmerModel::from_gguf_with(tg.clone(), act).unwrap();
    let cpu_d = CpuDFlash2Drafter::from_gguf_with(dg.clone(), tg.clone(), act).unwrap();
    let o = GlimmerCudaOptions { drafter_act: act, ..opts(act, 128) };
    let mut engine = CudaGlimmerEngine::load_with_drafter(&tg, &dg, o).unwrap();
    assert_eq!(engine.max_draft(), dspec.block_size - 1);

    let toks = test_tokens(19, vocab, 23);
    let mut ts = cpu_t.new_state();
    let mut ds = cpu_d.new_state();
    for (pos, &t) in toks.iter().enumerate() {
        let (_, taps) = cpu_t.forward_token_taps(t, pos, &mut ts, false, &dspec.target_layers).unwrap();
        let refs: Vec<&[f32]> = taps.layer_inputs.iter().map(Vec::as_slice).collect();
        cpu_d.inject(&mut ds, pos, &refs).unwrap();
    }
    // Context injected in two prefill passes and one single step.
    engine.prefill(&toks[..11]).unwrap();
    engine.prefill(&toks[11..18]).unwrap();
    engine.step(toks[18]).unwrap();

    let top_k = dspec.selector_top_k;
    for (anchor, n_block) in [(7u32, dspec.block_size), (41, 3), (300, 2)] {
        let block = cpu_d.block(&ds, anchor, n_block).unwrap();
        let want = cpu_d.walk(&block, 0.0);
        let (got, conf) = engine.draft(anchor, n_block - 1, 0.0).unwrap();
        let mut worst_h = 0.0f32;
        let mut worst_s = 0.0f32;
        let mut mag_h = 0.0f32;
        let mut mag_s = 0.0f32;
        for slot in 0..n_block {
            worst_h = worst_h.max(max_abs_diff(&engine.last_draft_hidden(slot).unwrap(), &block.hidden[slot]));
            mag_h = block.hidden[slot].iter().fold(mag_h, |m, x| m.max(x.abs()));
            if slot == 0 {
                continue;
            }
            let (cand, scores) = engine.last_draft_lattice(slot).unwrap();
            assert_eq!(cand, block.candidates[slot], "anchor {anchor} slot {slot}: candidates");
            assert_eq!(scores.len(), top_k * top_k);
            worst_s = worst_s.max(max_abs_diff(&scores, &block.scores[slot]));
            mag_s = block.scores[slot].iter().fold(mag_s, |m, x| m.max(x.abs()));
        }
        eprintln!(
            "anchor {anchor} block {n_block}: hidden diff {worst_h:.3e} of {mag_h:.3e}, score diff {worst_s:.3e} of {mag_s:.3e}"
        );
        // Relative bounds a few times the reference's own sensitivity to float rounding (see
        // `logits_match_the_cpu_reference`). The candidates and the draft must agree exactly.
        assert!(worst_h <= 5e-3 * mag_h.max(1.0), "hidden diff {worst_h} of {mag_h}");
        assert!(worst_s <= 5e-3 * mag_s.max(1.0), "score diff {worst_s} of {mag_s}");
        assert_eq!(got, want.tokens, "anchor {anchor}: draft tokens");
        assert_eq!(conf.len(), got.len());
        for (a, b) in conf.iter().zip(&want.confidence) {
            assert!((a - b).abs() <= 5e-2, "confidence {a} vs {b}");
        }
    }

    // Rollback of the drafter context: dropping positions and injecting them again gives the
    // same draft.
    let (before, _) = engine.draft(7, dspec.block_size - 1, 0.0).unwrap();
    engine.truncate(12).unwrap();
    engine.prefill(&toks[12..]).unwrap();
    let (after, _) = engine.draft(7, dspec.block_size - 1, 0.0).unwrap();
    assert_eq!(before, after);
}

#[test]
fn speculative_output_is_the_greedy_output() {
    let tg = target_gguf();
    let dg = drafter_gguf();
    let vocab = MiniGlimmerSpec::default().vocab_size;
    let n_draft = MiniDFlash2Spec::default().block_size - 1;
    let mut engine =
        CudaGlimmerEngine::load_with_drafter(&tg, &dg, opts(GlimmerActQuant::Int8, 128)).unwrap();
    for seed in [1u32, 2, 3] {
        let prompt = test_tokens(9 + seed as usize * 4, vocab, seed);
        let max_new = 48usize;
        engine.reset().unwrap();
        let (want, _) = engine.generate_greedy(&prompt, max_new, &[], |_| {}).unwrap();
        assert_eq!(want.len(), max_new);

        // The drafter's own drafts.
        engine.reset().unwrap();
        let mut seen = Vec::new();
        let (got, stats) = engine.generate_dflash2(&prompt, max_new, &[], n_draft, 0.0, |t| seen.push(t)).unwrap();
        assert_eq!(got, want, "seed {seed}: drafter drafts");
        assert_eq!(seen, want);
        assert_eq!(stats.generated, max_new);
        eprintln!(
            "seed {seed}: {} verify steps, {} / {} drafts accepted",
            stats.spec.steps, stats.spec.accepted, stats.spec.drafted
        );

        // Oracle drafts (the true continuation): everything is accepted.
        engine.reset().unwrap();
        let mut done = 1usize;
        let w = want.clone();
        let (got, stats) = engine
            .generate_dflash2_with(
                &prompt,
                max_new,
                &[],
                n_draft,
                0.0,
                |_, draft| {
                    let k = draft.len().max(1).min(w.len() - done);
                    *draft = w[done..done + k].to_vec();
                    done += k + 1;
                },
                |_| {},
            )
            .unwrap();
        assert_eq!(got, want, "seed {seed}: oracle drafts");
        assert_eq!(stats.spec.accepted, stats.spec.drafted);
        assert!(stats.spec.steps < max_new / 2, "oracle drafts must shorten the run");

        // Drafts that are right for a while and then wrong, and empty drafts.
        engine.reset().unwrap();
        let mut emitted = 1usize;
        let w = want.clone();
        let (got, _) = engine
            .generate_dflash2_with(
                &prompt,
                max_new,
                &[],
                n_draft,
                0.0,
                |step, draft| {
                    let good = step % 4;
                    let k = draft.len().min(w.len() - emitted);
                    let mut d: Vec<u32> = w[emitted..emitted + k].to_vec();
                    if step % 5 == 4 {
                        d.clear();
                    }
                    for (i, t) in d.iter_mut().enumerate() {
                        if i >= good {
                            *t = (*t + 1) % (vocab as u32 - 8);
                        }
                    }
                    emitted += good.min(d.len()) + 1;
                    *draft = d;
                },
                |_| {},
            )
            .unwrap();
        assert_eq!(got, want, "seed {seed}: partly wrong drafts");

        // A stop token inside an accepted run ends the output there.
        let stop = want[max_new / 2];
        let cut = want.iter().position(|&t| t == stop).unwrap() + 1;
        engine.reset().unwrap();
        let mut done = 1usize;
        let w = want.clone();
        let (got, _) = engine
            .generate_dflash2_with(
                &prompt,
                max_new,
                &[stop],
                n_draft,
                0.0,
                |_, draft| {
                    let k = draft.len().max(1).min(w.len() - done);
                    *draft = w[done..done + k].to_vec();
                    done += k + 1;
                },
                |_| {},
            )
            .unwrap();
        assert_eq!(got, want[..cut].to_vec(), "seed {seed}: stop token");
        engine.reset().unwrap();
        let (plain, _) = engine.generate_greedy(&prompt, max_new, &[stop], |_| {}).unwrap();
        assert_eq!(plain, want[..cut].to_vec());
    }
}

/// Real checkpoints: speculative output equals plain greedy output, with timing.
#[test]
#[ignore]
fn real_model_speculative_equals_greedy() {
    let (Ok(model), Ok(drafter)) = (std::env::var("LOOPY_GLIMMER_GGUF"), std::env::var("LOOPY_GLIMMER_DFLASH_GGUF")) else {
        eprintln!("set LOOPY_GLIMMER_GGUF and LOOPY_GLIMMER_DFLASH_GGUF");
        return;
    };
    let tg = GgufFile::open(&model).unwrap();
    let dg = GgufFile::open(&drafter).unwrap();
    let mut engine = CudaGlimmerEngine::load_with_drafter(&tg, &dg, GlimmerCudaOptions::from_env(4096)).unwrap();
    let cfg = engine.config().clone();
    let bos = cfg.bos_token_id.unwrap_or(0);
    let prompt: Vec<u32> = std::iter::once(bos).chain((0..40).map(|i| 1000 + 37 * i)).collect();
    let stop: Vec<u32> = cfg.eos_token_id.into_iter().chain(cfg.eot_token_id).collect();
    let max_new = 256;
    let (want, plain) = engine.generate_greedy(&prompt, max_new, &stop, |_| {}).unwrap();
    engine.reset().unwrap();
    let n_draft = engine.max_draft();
    let (got, spec) = engine.generate_dflash2(&prompt, max_new, &stop, n_draft, 0.0, |_| {}).unwrap();
    eprintln!(
        "plain {:.1} tok/s, dflash2 {:.1} tok/s, {:.2} tokens per verify step, prefill {:.0} tok/s",
        plain.decode_tok_per_sec(),
        spec.decode_tok_per_sec(),
        spec.spec.mean_accepted_len(),
        spec.prefill_tok_per_sec()
    );
    assert_eq!(got, want);
}

/// Diagnostic for a greedy run that parts from another engine's run of the same prompt: how far
/// apart the two candidate tokens are in this engine's logits at the first differing position.
/// `LOOPY_GLIMMER_MARGIN_JSON` names a file with `[{"id", "prompt", "other", "ours"}]`, token
/// ids of the prompt and of the two continuations. `LOOPY_GLIMMER_ACT` picks the activation
/// codes, so the same positions can be read in int8 and in int16.
#[test]
#[ignore = "diagnostic print, needs the real model"]
fn real_model_margin_where_another_engine_differs() {
    let (Ok(model), Ok(cases)) = (std::env::var("LOOPY_GLIMMER_GGUF"), std::env::var("LOOPY_GLIMMER_MARGIN_JSON")) else {
        eprintln!("set LOOPY_GLIMMER_GGUF and LOOPY_GLIMMER_MARGIN_JSON");
        return;
    };
    let cases: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(cases).unwrap()).unwrap();
    let ids = |v: &serde_json::Value| -> Vec<u32> {
        v.as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect()
    };
    let tg = GgufFile::open(&model).unwrap();
    let opts = GlimmerCudaOptions::from_env(8192);
    let max_tok = opts.max_tok;
    let act = opts.act;
    let mut engine = CudaGlimmerEngine::load(&tg, opts, &[]).unwrap();
    for case in cases.as_array().unwrap() {
        let id = case["id"].as_str().unwrap();
        let (prompt, other, ours) = (ids(&case["prompt"]), ids(&case["other"]), ids(&case["ours"]));
        engine.reset().unwrap();
        let (run, _) = engine.generate_greedy(&prompt, ours.len(), &[], |_| {}).unwrap();
        let first = |a: &[u32], b: &[u32]| a.iter().zip(b).position(|(x, y)| x != y);
        eprintln!(
            "{id} {act:?}: this run parts from `ours` at {:?}, from `other` at {:?}",
            first(&run, &ours),
            first(&run, &other)
        );
        let Some(d) = first(&ours, &other) else {
            eprintln!("{id}: `ours` and `other` agree on {} tokens", ours.len().min(other.len()));
            continue;
        };
        let feed: Vec<u32> = prompt.iter().chain(&ours[..d]).copied().collect();
        engine.reset().unwrap();
        engine.prefill(&feed).unwrap();
        let logits = engine.last_logits((feed.len() - 1) % max_tok).unwrap();
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
        eprintln!(
            "{id} {act:?}: position {d}: top {} = {:.4}, next {} = {:.4}, third {} = {:.4}; ours {} = {:.4}, other {} = {:.4}, gap {:.4}",
            order[0],
            logits[order[0]],
            order[1],
            logits[order[1]],
            order[2],
            logits[order[2]],
            ours[d],
            logits[ours[d] as usize],
            other[d],
            logits[other[d] as usize],
            logits[ours[d] as usize] - logits[other[d] as usize]
        );
    }
}

/// Lookup tokens after a block are checked like drafts: with oracle blocks (so the extension
/// grows to its largest size) and with the drafter's own, the output is the greedy output, and
/// passes longer than a block leave the engine in the state plain decoding would have.
#[test]
fn lookup_extension_keeps_the_greedy_output() {
    let tg = target_gguf();
    let dg = drafter_gguf();
    let vocab = MiniGlimmerSpec::default().vocab_size;
    let n_draft = MiniDFlash2Spec::default().block_size - 1;
    let o = GlimmerCudaOptions { ctx_len: 320, lookup: 112, lookup_min_match: 1, ..opts(GlimmerActQuant::Int8, 128) };
    let mut engine = CudaGlimmerEngine::load_with_drafter(&tg, &dg, o).unwrap();
    for seed in [1u32, 2, 3] {
        let prompt = test_tokens(20 + seed as usize * 4, vocab, seed);
        let max_new = 230usize;
        engine.reset().unwrap();
        let (want, _) = engine.generate_greedy(&prompt, max_new, &[], |_| {}).unwrap();

        engine.reset().unwrap();
        let (got, stats) = engine.generate_dflash2(&prompt, max_new, &[], n_draft, 0.0, |_| {}).unwrap();
        assert_eq!(got, want, "seed {seed}: drafter blocks");

        engine.reset().unwrap();
        let emitted = std::cell::Cell::new(0usize);
        let (got, oracle) = engine
            .generate_dflash2_with(
                &prompt,
                max_new,
                &[],
                n_draft,
                0.0,
                |_, draft| {
                    let done = emitted.get();
                    let k = draft.len().min(want.len() - done);
                    *draft = want[done..done + k].to_vec();
                },
                |_| emitted.set(emitted.get() + 1),
            )
            .unwrap();
        assert_eq!(got, want, "seed {seed}: oracle blocks");
        assert!(oracle.lookup_drafted > 0, "seed {seed}: no lookup token was checked");
        eprintln!(
            "seed {seed}: drafter blocks {} steps, lookup {} / {}; oracle blocks {} steps, lookup {} / {}, {:.1} pass tokens per step",
            stats.spec.steps,
            stats.lookup_accepted,
            stats.lookup_drafted,
            oracle.spec.steps,
            oracle.lookup_accepted,
            oracle.lookup_drafted,
            oracle.pass_tokens as f64 / oracle.spec.steps.max(1) as f64
        );
        // The engine continues exactly as after plain decoding.
        let next_spec = engine.step(*want.last().unwrap()).unwrap();
        engine.reset().unwrap();
        engine.generate_greedy(&prompt, max_new, &[], |_| {}).unwrap();
        let next_plain = engine.step(*want.last().unwrap()).unwrap();
        assert_eq!(next_spec, next_plain, "seed {seed}: state after the run");
    }
}

/// `lookup_continuation` returns what followed the last earlier occurrence of the longest ending.
#[test]
fn lookup_continuation_follows_the_longest_repeat() {
    use loopy_engine::glimmer_lookup_continuation as look;
    // "1 2 3 4 5" earlier, then "9 2 3": the ending "2 3" repeats, "9 2 3" does not.
    let text = [1u32, 2, 3, 4, 5, 6, 9, 2, 3];
    assert_eq!(look(&text, 2, 3), (vec![4, 5, 6], 2));
    assert_eq!(look(&text, 2, 16), (vec![4, 5, 6, 9, 2, 3], 2));
    assert_eq!(look(&text, 3, 3), (vec![], 2));
    // Two candidates of equal length: the more recent one wins.
    let text = [7u32, 1, 8, 7, 1, 9, 7, 1];
    assert_eq!(look(&text, 1, 1), (vec![9], 2));
    // Nothing repeats.
    assert_eq!(look(&[1u32, 2, 3], 1, 4), (vec![], 0));
    assert_eq!(look(&[], 1, 4), (vec![], 0));
}

/// Pass indices of the root path of tree token `i`, root first.
fn tree_path(parent: &[u8], i: usize) -> Vec<u32> {
    let mut path = vec![i as u32];
    let mut n = i;
    while n != 0 {
        n = parent[n] as usize;
        path.push(n as u32);
    }
    path.reverse();
    path
}

/// A tree pass gives every token the logits bits of plain decoding along its root path, at
/// prompt lengths that put the tree before, on and across a key tile boundary, and a chain
/// checked as a tree gives the bits of the same chain checked as a window. Committing a path
/// leaves the engine where plain decoding of that path leaves it.
#[test]
fn tree_pass_gives_every_token_the_bits_of_its_path() {
    let tg = target_gguf();
    let vocab = MiniGlimmerSpec::default().vocab_size;
    // Depths 0 to 10 with branches at the root, at depth 1 and at depth 2.
    let bush: [u8; 16] = [0, 0, 1, 2, 0, 4, 1, 6, 7, 8, 9, 10, 11, 12, 13, 2];
    let chain: Vec<u8> = (0..16u8).map(|i| i.saturating_sub(1)).collect();
    for act in [GlimmerActQuant::Int8, GlimmerActQuant::Int16] {
        let mut engine = CudaGlimmerEngine::load(&tg, opts(act, 128), &[]).unwrap();
        for (n_prompt, seed) in [(9usize, 5u32), (16, 6), (30, 7), (47, 8)] {
            let prompt = test_tokens(n_prompt, vocab, seed);
            let toks = test_tokens(16, vocab, seed + 100);
            for parent in [&bush[..], &chain[..]] {
                engine.reset().unwrap();
                engine.prefill(&prompt).unwrap();
                let got = engine.forward_tree(&toks, parent).unwrap();
                let tree_bits: Vec<Vec<u32>> = (0..toks.len()).map(|i| bits(&engine.last_logits(i).unwrap())).collect();
                assert_eq!(engine.seq_len(), n_prompt, "a tree pass commits nothing");
                for i in 0..toks.len() {
                    engine.reset().unwrap();
                    engine.prefill(&prompt).unwrap();
                    let mut next = 0u32;
                    for &n in &tree_path(parent, i) {
                        next = engine.step(toks[n as usize]).unwrap();
                    }
                    assert_eq!(next, got[i], "{act:?} prompt {n_prompt} token {i}: greedy token");
                    assert_eq!(bits(&engine.last_logits(0).unwrap()), tree_bits[i], "{act:?} prompt {n_prompt} token {i}: logits");
                }
            }
            // The chain as one window.
            engine.reset().unwrap();
            engine.prefill(&prompt).unwrap();
            let tree = engine.forward_tree(&toks, &chain).unwrap();
            engine.reset().unwrap();
            engine.prefill(&prompt).unwrap();
            assert_eq!(engine.forward_window(&toks).unwrap(), tree, "{act:?} prompt {n_prompt}: chain as a window");

            // Commit the deepest path of the bush, then go on: a plain step and another tree.
            let keep = tree_path(&bush, 14);
            let probe = test_tokens(16, vocab, seed + 200);
            let after = |engine: &mut CudaGlimmerEngine| {
                let next = engine.step(probe[0]).unwrap();
                let step_bits = bits(&engine.last_logits(0).unwrap());
                let tree = engine.forward_tree(&probe, &bush).unwrap();
                let tree_bits: Vec<Vec<u32>> = (0..probe.len()).map(|i| bits(&engine.last_logits(i).unwrap())).collect();
                (next, step_bits, tree, tree_bits)
            };
            engine.reset().unwrap();
            engine.prefill(&prompt).unwrap();
            engine.forward_tree(&toks, &bush).unwrap();
            engine.commit_tree(&keep).unwrap();
            assert_eq!(engine.seq_len(), n_prompt + keep.len());
            let committed = after(&mut engine);
            engine.reset().unwrap();
            engine.prefill(&prompt).unwrap();
            for &n in &keep {
                engine.step(toks[n as usize]).unwrap();
            }
            let plain = after(&mut engine);
            assert!(committed == plain, "{act:?} prompt {n_prompt}: state after a commit");
        }
        // A path that is no root path is refused, and so is a commit without a tree pass.
        engine.reset().unwrap();
        engine.prefill(&test_tokens(9, vocab, 5)).unwrap();
        engine.forward_tree(&test_tokens(16, vocab, 105), &bush).unwrap();
        assert!(engine.commit_tree(&[0, 2]).is_err());
        assert!(engine.commit_tree(&[1]).is_err());
        engine.commit_tree(&[0, 1, 2]).unwrap();
        assert!(engine.commit_tree(&[0]).is_err());
    }
}

/// After a tree commit the drafter has the context plain decoding gives it: the taps of the
/// accepted path, in order.
#[test]
fn tree_commit_feeds_the_drafter_like_plain_decoding() {
    let tg = target_gguf();
    let dg = drafter_gguf();
    let vocab = MiniGlimmerSpec::default().vocab_size;
    let dspec = MiniDFlash2Spec::default();
    let bush: [u8; 16] = [0, 0, 1, 2, 0, 4, 1, 6, 7, 8, 9, 10, 11, 12, 13, 2];
    let mut engine = CudaGlimmerEngine::load_with_drafter(&tg, &dg, opts(GlimmerActQuant::Int8, 128)).unwrap();
    for (n_prompt, node) in [(9usize, 14usize), (16, 15), (30, 5), (21, 0)] {
        let prompt = test_tokens(n_prompt, vocab, 31);
        let toks = test_tokens(16, vocab, 131);
        let keep = tree_path(&bush, node);
        let draft_of = |engine: &mut CudaGlimmerEngine| {
            let (draft, conf) = engine.draft(11, dspec.block_size - 1, 0.0).unwrap();
            let hidden: Vec<Vec<u32>> =
                (0..dspec.block_size).map(|s| bits(&engine.last_draft_hidden(s).unwrap())).collect();
            (draft, bits(&conf), hidden)
        };
        engine.reset().unwrap();
        engine.prefill(&prompt).unwrap();
        engine.forward_tree(&toks, &bush).unwrap();
        engine.commit_tree(&keep).unwrap();
        let tree = draft_of(&mut engine);
        engine.reset().unwrap();
        engine.prefill(&prompt).unwrap();
        let path: Vec<u32> = keep.iter().map(|&n| toks[n as usize]).collect();
        engine.forward_window(&path).unwrap();
        let plain = draft_of(&mut engine);
        assert!(tree == plain, "prompt {n_prompt}, path to token {node}");
    }
}

/// Speculative decoding with draft trees of 15, 31 and 63 nodes emits the greedy tokens.
#[test]
fn speculative_trees_keep_the_greedy_output() {
    let tg = target_gguf();
    let dg = drafter_gguf();
    let vocab = MiniGlimmerSpec::default().vocab_size;
    let n_draft = MiniDFlash2Spec::default().block_size - 1;
    for nodes in [15usize, 31, 63] {
        let o = GlimmerCudaOptions { tree_nodes: nodes, ..opts(GlimmerActQuant::Int8, 128) };
        let mut engine = CudaGlimmerEngine::load_with_drafter(&tg, &dg, o).unwrap();
        for seed in [1u32, 2, 3] {
            let prompt = test_tokens(9 + seed as usize * 4, vocab, seed);
            let max_new = 100usize;
            engine.reset().unwrap();
            let (want, _) = engine.generate_greedy(&prompt, max_new, &[], |_| {}).unwrap();
            engine.reset().unwrap();
            let (got, stats) = engine.generate_dflash2(&prompt, max_new, &[], n_draft, 0.0, |_| {}).unwrap();
            assert_eq!(got, want, "{nodes} nodes, seed {seed}");
            eprintln!(
                "{nodes} nodes, seed {seed}: {} steps, {} / {} tree tokens accepted, {:.1} pass tokens per step",
                stats.spec.steps,
                stats.spec.accepted,
                stats.spec.drafted,
                stats.pass_tokens as f64 / stats.spec.steps.max(1) as f64
            );
            let next_spec = engine.step(*want.last().unwrap()).unwrap();
            engine.reset().unwrap();
            engine.generate_greedy(&prompt, max_new, &[], |_| {}).unwrap();
            assert_eq!(engine.step(*want.last().unwrap()).unwrap(), next_spec, "{nodes} nodes, seed {seed}: state after the run");
        }
    }
}

/// `draft_tree` takes the most probable lattice nodes, parents before children.
#[test]
fn draft_tree_takes_the_most_probable_nodes() {
    use loopy_engine::glimmer_draft_tree as tree;
    // Two slots, two candidates. Slot 0: candidate 0 has p = 0.9. Slot 1 after candidate 0 is
    // 50 / 50, after candidate 1 it is all candidate 1.
    let cand = [10u32, 11, 20, 21];
    let l = |p: f32| p.ln();
    let scores = [l(0.9), l(0.1), l(0.9), l(0.1), l(0.5), l(0.5), l(0.001), l(0.999)];
    // p: 10 = 0.9; 10-20 = 0.45; 10-21 = 0.45; 11 = 0.1; 11-21 = 0.0999.
    assert_eq!(tree(&cand, &scores, 2, 2, 1), (vec![10], vec![0]));
    assert_eq!(tree(&cand, &scores, 2, 2, 3), (vec![10, 20, 21], vec![0, 1, 1]));
    assert_eq!(tree(&cand, &scores, 2, 2, 5), (vec![10, 20, 21, 11, 21], vec![0, 1, 1, 0, 4]));
    assert_eq!(tree(&cand, &scores, 2, 2, 9).0.len(), 6);
    // One slot only.
    assert_eq!(tree(&cand, &scores, 2, 1, 9), (vec![10, 11], vec![0, 0]));
}

/// One draft tree of a simulated verify step: `(parent, slot, token)` per node, parents first.
/// Best-first by cumulative selector probability, `budget` nodes at most.
fn sim_tree(lattice: &[(Vec<u32>, Vec<f32>)], top_k: usize, budget: usize) -> Vec<(usize, usize, u32)> {
    // Heap entries: (log probability, parent node or usize::MAX for the anchor, slot, candidate).
    let mut heap: Vec<(f32, usize, usize, usize)> = Vec::new();
    let push_children = |heap: &mut Vec<(f32, usize, usize, usize)>, logp: f32, parent: usize, slot: usize, pred: usize| {
        if slot >= lattice.len() {
            return;
        }
        let col: Vec<f32> = (0..top_k).map(|k| lattice[slot].1[k + top_k * pred]).collect();
        let max = col.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = max + col.iter().map(|v| (v - max).exp()).sum::<f32>().ln();
        for (k, v) in col.iter().enumerate() {
            heap.push((logp + v - lse, parent, slot, k));
        }
    };
    let mut nodes: Vec<(usize, usize, u32)> = Vec::new();
    push_children(&mut heap, 0.0, usize::MAX, 0, 0);
    while nodes.len() < budget && !heap.is_empty() {
        let best = (0..heap.len()).max_by(|a, b| heap[*a].0.total_cmp(&heap[*b].0)).unwrap();
        let (logp, parent, slot, k) = heap.swap_remove(best);
        nodes.push((parent, slot, lattice[slot].0[k]));
        let me = nodes.len() - 1;
        push_children(&mut heap, logp, me, slot + 1, k);
    }
    nodes
}

/// Tokens that followed the most recent earlier occurrence of the longest suffix of `ctx`
/// (at least `min_len` tokens), up to `n`.
fn sim_suffix_continuation(ctx: &[u32], min_len: usize, n: usize) -> Vec<u32> {
    let len = ctx.len();
    let mut best = (0usize, 0usize);
    for end in (1..len).rev() {
        let mut l = 0usize;
        while l < 32 && l < end && ctx[end - 1 - l] == ctx[len - 1 - l] {
            l += 1;
        }
        if l > best.0 {
            best = (l, end);
        }
    }
    if best.0 < min_len {
        return Vec::new();
    }
    ctx[best.1..len.min(best.1 + n)].to_vec()
}

/// Diagnostic: how many tokens per verify step other draft shapes would give on the real model,
/// without building them. The plain greedy tokens are known, so a step's accepted length is
/// read off the draft lattice and the pass is fed the true tokens. Policies: `linear` is what
/// the engine does; `tree N` checks the N most probable lattice nodes; `+ext E` appends up to E
/// tokens that followed the last earlier occurrence of the text's current ending.
/// `LOOPY_GLIMMER_MARGIN_JSON` as in the margin test (`prompt` and `ours`).
#[test]
#[ignore = "diagnostic print, needs the real model and drafter"]
fn real_model_draft_shape_simulation() {
    let (Ok(model), Ok(drafter), Ok(cases)) = (
        std::env::var("LOOPY_GLIMMER_GGUF"),
        std::env::var("LOOPY_GLIMMER_DFLASH_GGUF"),
        std::env::var("LOOPY_GLIMMER_MARGIN_JSON"),
    ) else {
        eprintln!("set LOOPY_GLIMMER_GGUF, LOOPY_GLIMMER_DFLASH_GGUF and LOOPY_GLIMMER_MARGIN_JSON");
        return;
    };
    let cases: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(cases).unwrap()).unwrap();
    let ids = |v: &serde_json::Value| -> Vec<u32> {
        v.as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect()
    };
    let tg = GgufFile::open(&model).unwrap();
    let dg = GgufFile::open(&drafter).unwrap();
    let mut engine = CudaGlimmerEngine::load_with_drafter(&tg, &dg, GlimmerCudaOptions::from_env(8192)).unwrap();
    let top_k = engine.drafter_config().unwrap().selector_top_k;
    let k_max = engine.max_draft();
    // (name, tree budget or 0 for the engine's greedy walk, extension tokens)
    let policies: [(&str, usize, usize); 13] = [
        ("linear", 0, 0),
        ("tree 15", 15, 0),
        ("tree 31", 31, 0),
        ("tree 47", 47, 0),
        ("tree 63", 63, 0),
        ("tree 95", 95, 0),
        ("tree 127", 127, 0),
        ("all candidates", 16 * 15, 0),
        ("linear +ext 16", 0, 16),
        ("linear +ext 48", 0, 48),
        ("tree 31 +ext 16", 31, 16),
        ("tree 47 +ext 16", 47, 16),
        ("tree 63 +ext 32", 63, 32),
    ];
    for case in cases.as_array().unwrap() {
        let id = case["id"].as_str().unwrap();
        let (prompt, truth) = (ids(&case["prompt"]), ids(&case["ours"]));
        for (name, budget, ext) in policies {
            engine.reset().unwrap();
            let mut anchor = engine.prefill(&prompt).unwrap();
            assert_eq!(anchor, truth[0], "{id}: first token");
            let mut n_out = 1usize;
            let (mut steps, mut pass_tokens, mut hits_ext) = (0usize, 0usize, 0usize);
            while n_out < truth.len() {
                let k = k_max.min(truth.len() - n_out - 1);
                let rest = &truth[n_out..];
                let mut depth = 0usize;
                let mut pass = 1usize;
                if k > 0 {
                    let (greedy, _) = engine.draft(anchor, k, 0.0).unwrap();
                    let lattice: Vec<(Vec<u32>, Vec<f32>)> =
                        (1..=k).map(|s| engine.last_draft_lattice(s).unwrap()).collect();
                    // The chain an extension hangs on, and the matched depth inside the lattice.
                    let chain: Vec<u32>;
                    if budget == 0 {
                        depth = greedy.iter().zip(rest).take_while(|(a, b)| a == b).count();
                        pass += greedy.len();
                        chain = greedy;
                    } else {
                        let nodes = sim_tree(&lattice, top_k, budget);
                        pass += nodes.len();
                        let mut cur = usize::MAX;
                        while depth < rest.len() {
                            let next = nodes
                                .iter()
                                .position(|&(parent, slot, tok)| parent == cur && slot == depth && tok == rest[depth]);
                            match next {
                                Some(n) => {
                                    cur = n;
                                    depth += 1;
                                }
                                None => break,
                            }
                        }
                        // Deepest node, first found; its path is the chain.
                        let leaf = (0..nodes.len()).max_by_key(|&n| (nodes[n].1, std::cmp::Reverse(n))).unwrap();
                        let mut path = Vec::new();
                        let mut n = leaf;
                        while n != usize::MAX {
                            path.push(nodes[n].2);
                            n = nodes[n].0;
                        }
                        path.reverse();
                        chain = path;
                    }
                    if ext > 0 && chain.len() == k {
                        let mut ctx: Vec<u32> = prompt.iter().chain(&truth[..n_out]).copied().collect();
                        ctx.extend_from_slice(&chain);
                        let more = sim_suffix_continuation(&ctx, 3, ext);
                        pass += more.len();
                        if depth == k && chain[..] == rest[..k.min(rest.len())] {
                            let extra = more.iter().zip(&rest[k..]).take_while(|(a, b)| a == b).count();
                            depth += extra;
                            hits_ext += extra;
                        }
                    }
                }
                depth = depth.min(truth.len() - n_out - 1);
                let window: Vec<u32> = std::iter::once(anchor).chain(rest[..depth].iter().copied()).collect();
                let got = engine.forward_window(&window).unwrap();
                assert_eq!(got[..], truth[n_out..n_out + depth + 1], "{id} {name}: the pass must give the known tokens");
                n_out += depth + 1;
                anchor = truth[n_out - 1];
                steps += 1;
                pass_tokens += pass;
            }
            eprintln!(
                "{id:14} {name:16} steps {steps:3}  tok/step {:6.2}  pass tokens/step {:6.1}  from ext {hits_ext}",
                (truth.len() - 1) as f64 / steps as f64,
                pass_tokens as f64 / steps as f64
            );
        }
    }
}

/// Diagnostic: time of one target pass by token count, after a 200-token context.
#[test]
#[ignore = "diagnostic print, needs the real model"]
fn real_model_pass_time_by_size() {
    let Ok(model) = std::env::var("LOOPY_GLIMMER_GGUF") else {
        eprintln!("set LOOPY_GLIMMER_GGUF");
        return;
    };
    let tg = GgufFile::open(&model).unwrap();
    let mut engine = CudaGlimmerEngine::load(&tg, GlimmerCudaOptions::from_env(8192), &[]).unwrap();
    let toks: Vec<u32> = (0..712u32).map(|i| 1000 + (i * 7919) % 90_000).collect();
    engine.prefill(&toks[..200]).unwrap();
    for n in [1usize, 2, 4, 8, 12, 16, 17, 24, 32, 48, 64, 96, 128, 192, 256, 512] {
        let mut best = f64::INFINITY;
        for _ in 0..7 {
            let t = std::time::Instant::now();
            engine.forward_window(&toks[200..200 + n]).unwrap();
            best = best.min(t.elapsed().as_secs_f64());
            engine.truncate(200).unwrap();
        }
        eprintln!("pass of {n:3} tokens: {:7.3} ms, {:6.3} ms per token", best * 1e3, best * 1e3 / n as f64);
    }
    // Tree passes: a chain and a bush of 16, plus bushes of 24/32/48/64, and a commit followed by a one-token pass.
    let bush: [u8; 16] = [0, 0, 1, 2, 0, 4, 1, 6, 7, 8, 9, 10, 11, 12, 13, 2];
    let chain: Vec<u8> = (0..16u8).map(|i| i.saturating_sub(1)).collect();
    for (name, parent) in [("chain", &chain[..]), ("bush", &bush[..])] {
        let (mut best, mut best_commit) = (f64::INFINITY, f64::INFINITY);
        for _ in 0..7 {
            let t = std::time::Instant::now();
            engine.forward_tree(&toks[200..216], parent).unwrap();
            best = best.min(t.elapsed().as_secs_f64());
            let t = std::time::Instant::now();
            engine.commit_tree(&[0, 1, 2, 3]).unwrap();
            engine.forward_window(&toks[300..301]).unwrap();
            best_commit = best_commit.min(t.elapsed().as_secs_f64());
            engine.truncate(200).unwrap();
        }
        eprintln!("tree pass of 16 tokens ({name}): {:7.3} ms; commit of 4 + pass of 1: {:7.3} ms", best * 1e3, best_commit * 1e3);
    }
    for n in [24usize, 32, 48, 64] {
        // Balanced shallow bush within GLM_TREE_DEPTH = 16.
        let mut p = vec![0u8; n];
        for i in 1..n {
            p[i] = ((i - 1) / 3) as u8;
        }
        let mut best = f64::INFINITY;
        for _ in 0..7 {
            let t = std::time::Instant::now();
            engine.forward_tree(&toks[200..200 + n], &p).unwrap();
            best = best.min(t.elapsed().as_secs_f64());
            engine.truncate(200).unwrap();
        }
        eprintln!("tree pass of {n:2} tokens (bush): {:7.3} ms", best * 1e3);
    }
}

/// Diagnostic (Step 3.6): dump real drafter final hidden states (slots 1..=15) across 10 diverse
/// eval token sequences to LOOPY_GLIMMER_HIDDEN_OUT for offline 2-stage LM head recall probing.
#[test]
#[ignore = "diagnostic dump, needs the real model and drafter"]
fn real_model_draft_head_probe() {
    let (Ok(model), Ok(drafter), Ok(eval_path), Ok(out_path)) = (
        std::env::var("LOOPY_GLIMMER_GGUF"),
        std::env::var("LOOPY_GLIMMER_DFLASH_GGUF"),
        std::env::var("LOOPY_GLIMMER_EVAL_JSON"),
        std::env::var("LOOPY_GLIMMER_HIDDEN_OUT"),
    ) else {
        eprintln!("set LOOPY_GLIMMER_GGUF, LOOPY_GLIMMER_DFLASH_GGUF, LOOPY_GLIMMER_EVAL_JSON, LOOPY_GLIMMER_HIDDEN_OUT");
        return;
    };
    let eval: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(eval_path).unwrap()).unwrap();
    let rows = eval["prompts"].as_array().unwrap();
    let tg = GgufFile::open(&model).unwrap();
    let dg = GgufFile::open(&drafter).unwrap();
    let mut engine = CudaGlimmerEngine::load_with_drafter(&tg, &dg, GlimmerCudaOptions::from_env(4096)).unwrap();
    let n_draft = engine.max_draft();
    let d = engine.config().hidden_size;
    let mut buf: Vec<u8> = Vec::new();
    let mut n_vec = 0usize;
    let indices = [0usize, 10, 25, 45, 65, 80, 90, 100, 110, 119];
    for &idx in &indices {
        if idx >= rows.len() {
            continue;
        }
        let ids: Vec<u32> = rows[idx]["token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        for &cut in &[32usize, 96, 192] {
            if ids.len() <= cut + 1 {
                continue;
            }
            engine.reset().unwrap();
            engine.prefill(&ids[..cut]).unwrap();
            engine.draft(ids[cut - 1], n_draft, 0.0).unwrap();
            for slot in 1..=n_draft {
                let h = engine.last_draft_hidden(slot).unwrap();
                assert_eq!(h.len(), d);
                for v in h {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                n_vec += 1;
            }
        }
    }
    std::fs::write(&out_path, &buf).unwrap();
    eprintln!("dumped {n_vec} vectors of dim {d} ({} bytes) to {out_path}", buf.len());
}

/// The drafter's FC input of the real model (five taps of 6656) is too long for shared memory,
/// so the vector kernel keeps it in global memory. `LOOPY_GLIMMER_VEC_SMEM` forces that path on
/// the mini drafter; the draft must come out bit for bit the same.
#[test]
fn long_vectors_outside_shared_memory_give_the_same_bits() {
    let tg = target_gguf();
    let dg = drafter_gguf();
    let dspec = MiniDFlash2Spec::default();
    let toks = test_tokens(14, MiniGlimmerSpec::default().vocab_size, 77);
    let run = |limit: Option<&str>| {
        match limit {
            Some(v) => std::env::set_var("LOOPY_GLIMMER_VEC_SMEM", v),
            None => std::env::remove_var("LOOPY_GLIMMER_VEC_SMEM"),
        }
        let o = opts(GlimmerActQuant::Int8, 128);
        let mut engine = CudaGlimmerEngine::load_with_drafter(&tg, &dg, o).unwrap();
        std::env::remove_var("LOOPY_GLIMMER_VEC_SMEM");
        engine.prefill(&toks).unwrap();
        let (draft, conf) = engine.draft(9, dspec.block_size - 1, 0.0).unwrap();
        let hidden: Vec<Vec<u32>> =
            (0..dspec.block_size).map(|s| bits(&engine.last_draft_hidden(s).unwrap())).collect();
        (draft, bits(&conf), hidden)
    };
    let base = run(None);
    // 512 keeps hidden (256) and FFN (512) vectors in shared memory and moves the FC input out.
    let wide = run(Some("512"));
    assert_eq!(base, wide);
}

/// Diagnostic: residual stream entering each layer, engine against the CPU reference.
/// `cargo test ... -- --ignored --nocapture layer_inputs_against_the_cpu_reference`.
#[test]
#[ignore = "diagnostic print"]
fn layer_inputs_against_the_cpu_reference() {
    ref_kv_f16();
    let gguf = target_gguf();
    let spec = MiniGlimmerSpec::default();
    let layers: Vec<usize> = (0..=spec.n_layers).filter(|l| *l <= spec.n_layers).take(8).collect();
    let toks = test_tokens(10, spec.vocab_size, 11);
    for act in [GlimmerActQuant::Int16, GlimmerActQuant::Int8] {
        let cpu = CpuGlimmerModel::from_gguf_with(gguf.clone(), act).unwrap();
        let mut state = cpu.new_state();
        let mut engine = CudaGlimmerEngine::load(&gguf, opts(act, 128), &layers).unwrap();
        for (pos, &t) in toks.iter().enumerate() {
            let (_, taps) = cpu.forward_token_taps(t, pos, &mut state, false, &layers).unwrap();
            engine.step(t).unwrap();
            let got = engine.last_taps(0).unwrap();
            let line: Vec<String> = layers
                .iter()
                .enumerate()
                .map(|(i, l)| format!("L{l} {:.1e}", max_abs_diff(&got[i], &taps.layer_inputs[i])))
                .collect();
            eprintln!("{act:?} pos {pos}: {}", line.join("  "));
        }
    }
}

#[test]
fn target_bench_and_prefix_reuse_are_isolated() {
    let tg = target_gguf();
    let dg = drafter_gguf();
    let mut engine = CudaGlimmerEngine::load_with_drafter(&tg, &dg, opts(GlimmerActQuant::Int8, 128)).unwrap();
    let prompt = test_tokens(35, MiniGlimmerSpec::default().vocab_size, 14);
    let n = engine.max_draft();
    let (expected, _) = engine.bench_target(&prompt, 32, &[]).unwrap();
    assert_eq!(engine.seq_len(), 0);
    engine.prefill(&prompt[..27]).unwrap();
    let reused = engine.reuse_prefix(&prompt).unwrap();
    assert_eq!(reused, 27);
    let (got, _) = engine.generate_dflash2(&prompt[reused..], 32, &[], n, 0., |_| {}).unwrap();
    assert_eq!(got, expected);
    let reused = engine.reuse_prefix(&prompt).unwrap();
    assert_eq!(reused, prompt.len() - 1);
    let (got, _) = engine.generate_dflash2(&prompt[reused..], 32, &[], n, 0., |_| {}).unwrap();
    assert_eq!(got, expected);
    assert_eq!(engine.reuse_prefix(&[]).unwrap(), 0);
}

#[test]
fn overlap_replays_draft_and_chain_preserves_target() {
    let tg = target_gguf();
    let dg = drafter_gguf();
    let prompt = test_tokens(83, MiniGlimmerSpec::default().vocab_size, 35);
    let load = || CudaGlimmerEngine::load_with_drafter(&tg, &dg, opts(GlimmerActQuant::Int8, 64)).unwrap();
    let mut base = load();
    let mut overlapped = {
        let prev = std::env::var_os("LOOPY_GLIMMER_OVERLAP");
        std::env::set_var("LOOPY_GLIMMER_OVERLAP", "1");
        let engine = load();
        if let Some(v) = prev { std::env::set_var("LOOPY_GLIMMER_OVERLAP", v); }
        else { std::env::remove_var("LOOPY_GLIMMER_OVERLAP"); }
        engine
    };
    let n = base.max_draft();
    for length in [16, 65, 72, 83] {
        base.reset().unwrap();
        overlapped.reset().unwrap();
        let anchor = base.prefill(&prompt[..length]).unwrap();
        assert_eq!(anchor, overlapped.prefill(&prompt[..length]).unwrap());
        assert_eq!(base.draft(anchor, n, 0.).unwrap(), overlapped.draft(anchor, n, 0.).unwrap());
    }
    let (expected, _) = base.bench_target(&prompt, 40, &[]).unwrap();
    overlapped.reset().unwrap();
    let prev = std::env::var_os("LOOPY_GLIMMER_CHAIN_MIN_P");
    std::env::set_var("LOOPY_GLIMMER_CHAIN_MIN_P", "0.0000001");
    let result = overlapped.generate_dflash2(&prompt, 40, &[], n, 0., |_| {});
    if let Some(v) = prev { std::env::set_var("LOOPY_GLIMMER_CHAIN_MIN_P", v); }
    else { std::env::remove_var("LOOPY_GLIMMER_CHAIN_MIN_P"); }
    let (actual, stats) = result.unwrap();
    assert!(stats.chained_steps > 0);
    assert_eq!(actual, expected);
}

#[test]
fn prefix_cache_restores_branches_and_cancelled_turns() {
    let tg = target_gguf();
    let dg = drafter_gguf();
    let vocab = MiniGlimmerSpec::default().vocab_size;
    let a = test_tokens(141, vocab, 42);
    let mut b = a.clone();
    b[74..].copy_from_slice(&test_tokens(a.len() - 74, vocab, 125));
    let c = test_tokens(132, vocab, 31);
    let options = GlimmerCudaOptions { ctx_len: 320, tree_nodes: 15, ..opts(GlimmerActQuant::Int8, 64) };
    let mut engine = CudaGlimmerEngine::load_with_drafter(&tg, &dg, options.clone()).unwrap();
    let n = engine.max_draft();
    let mut reference = CudaGlimmerEngine::load_with_drafter(&tg, &dg, options).unwrap();
    for (prompt, expected_prefix, length) in [(&a, 0, 7), (&b, 74, 3), (&c, 0, 1), (&a, 128, 25), (&b, 128, 25)] {
        let cached = engine.reuse_prefix(prompt).unwrap();
        assert_eq!(cached, expected_prefix);
        assert_eq!(engine.token_history(), &prompt[..cached]);
        let mut remaining = length;
        let (tokens, _) = engine.generate_until(&prompt[cached..], 25, &[], n, |_| {
            remaining -= 1;
            remaining > 0
        }).unwrap();
        reference.reset().unwrap();
        let (wanted, _) = reference.generate_dflash2(prompt, length, &[], n, 0., |_| {}).unwrap();
        assert_eq!(tokens, wanted);
        assert_eq!(reference.token_history(), engine.token_history());
        let anchor = *wanted.last().unwrap();
        assert_eq!(engine.draft(anchor, n, 0.).unwrap(), reference.draft(anchor, n, 0.).unwrap());
    }
    engine.reset().unwrap();
    assert_eq!(engine.reuse_prefix(&a).unwrap(), 0);
}

// Run in a separate process so the reduced vocabulary cannot affect other tests.
#[test]
fn prompt_shortlist_maps_candidates_to_original_ids() {
    const CHILD: &str = "LOOPY_TEST_GLIMMER_SHORTLIST";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "prompt_shortlist_maps_candidates_to_original_ids"])
            .env(CHILD, "1")
            .env("LOOPY_GLIMMER_DFL_SHORTLIST", "32")
            .env("LOOPY_GLIMMER_DFL_PROMPT_ROWS", "16")
            .status().unwrap();
        assert!(status.success());
        return;
    }
    let tg = target_gguf();
    let dg = drafter_gguf();
    let mut engine = CudaGlimmerEngine::load_with_drafter(&tg, &dg, opts(GlimmerActQuant::Int8, 64)).unwrap();
    let n = engine.max_draft();
    for start in [128, 256] {
        let prompt: Vec<u32> = (start..start+16).collect();
        let (expected, _) = engine.bench_target(&prompt, 18, &[]).unwrap();
        let (actual, _) = engine.generate_dflash2(&prompt, 18, &[], n, 0., |_| {}).unwrap();
        assert_eq!(actual, expected);
        engine.draft(*actual.last().unwrap(), n, 0.).unwrap();
        let mut hits = 0;
        for slot in 1..=n {
            for id in engine.last_draft_lattice(slot).unwrap().0 {
                assert!(id < 32 || prompt.contains(&id));
                hits += usize::from(prompt.contains(&id));
            }
        }
        assert!(hits > 0);
    }
}

#[test]
fn drafter_two_stage_head_matches_exact_head() {
    const CHILD: &str = "LOOPY_TEST_GLIMMER_H2STAGE";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "drafter_two_stage_head_matches_exact_head"])
            .env(CHILD, "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let tg = target_gguf();
    let dg = drafter_gguf();
    let vocab = MiniGlimmerSpec::default().vocab_size;
    let prompt = test_tokens(24, vocab, 41);
    let run = |mode: &str, m: &str| {
        std::env::set_var("LOOPY_GLIMMER_DFL_HEAD_2STAGE", mode);
        std::env::set_var("LOOPY_GLIMMER_DFL_HEAD_M", m);
        let o = GlimmerCudaOptions { drafter_act: GlimmerActQuant::Int8, ..opts(GlimmerActQuant::Int8, 128) };
        let mut engine = CudaGlimmerEngine::load_with_drafter(&tg, &dg, o).unwrap();
        let n = engine.max_draft();
        let anchor = engine.prefill(&prompt).unwrap();
        let (draft, conf) = engine.draft(anchor, n, 0.0).unwrap();
        let lats: Vec<(Vec<u32>, Vec<f32>)> = (1..=n).map(|s| engine.last_draft_lattice(s).unwrap()).collect();
        (draft, conf, lats)
    };
    let base = run("0", "4096");
    let two = run("2", "4096");
    assert_eq!(base.0, two.0, "draft tokens must match when M >= vocab");
    assert_eq!(base.2.len(), two.2.len());
    for (s, ((bc, bs), (tc, ts))) in base.2.iter().zip(&two.2).enumerate() {
        assert_eq!(bc, tc, "slot {}: candidates must match", s + 1);
        let diff = max_abs_diff(bs, ts);
        assert!(diff <= 1e-4, "slot {}: score diff {diff}", s + 1);
    }
    for (i, (a, b)) in base.1.iter().zip(&two.1).enumerate() {
        assert!((a - b).abs() <= 1e-4, "conf {i}: {a} vs {b}");
    }
}

#[test]
fn depth_32_tree_matches_plain_path() {
    let tg = target_gguf();
    let vocab = MiniGlimmerSpec::default().vocab_size;
    // 32-token chain (depth 31, max GLM_TREE_DEPTH = 32) plus a branch at depth 15.
    let mut parent = vec![0u8; 33];
    for i in 1..32 {
        parent[i] = (i - 1) as u8;
    }
    parent[32] = 15;
    for direct in ["0", "1"] {
        std::env::set_var("LOOPY_GLIMMER_TREE_DIRECT", direct);
        let mut engine = CudaGlimmerEngine::load(&tg, opts(GlimmerActQuant::Int8, 128), &[]).unwrap();
        for n_prompt in [11usize, 16, 31] {
            let prompt = test_tokens(n_prompt, vocab, 73);
            let toks = test_tokens(33, vocab, 173);
            engine.reset().unwrap();
            engine.prefill(&prompt).unwrap();
            let got = engine.forward_tree(&toks, &parent).unwrap();
            let tree_bits: Vec<Vec<u32>> = (0..toks.len()).map(|i| bits(&engine.last_logits(i).unwrap())).collect();
            for check_idx in [0usize, 15, 31, 32] {
                engine.reset().unwrap();
                engine.prefill(&prompt).unwrap();
                let mut next = 0u32;
                for &n in &tree_path(&parent, check_idx) {
                    next = engine.step(toks[n as usize]).unwrap();
                }
                assert_eq!(next, got[check_idx], "direct={direct} prompt={n_prompt} node={check_idx}");
                assert_eq!(bits(&engine.last_logits(0).unwrap()), tree_bits[check_idx]);
            }
            // Commit full depth-32 path and confirm follow-up step matches plain decoding.
            let keep = tree_path(&parent, 31);
            assert_eq!(keep.len(), 32);
            engine.reset().unwrap();
            engine.prefill(&prompt).unwrap();
            engine.forward_tree(&toks, &parent).unwrap();
            engine.commit_tree(&keep).unwrap();
            let after_tree = engine.step(toks[0]).unwrap();
            engine.reset().unwrap();
            engine.prefill(&prompt).unwrap();
            for &n in &keep {
                engine.step(toks[n as usize]).unwrap();
            }
            assert_eq!(after_tree, engine.step(toks[0]).unwrap(), "direct={direct} prompt={n_prompt} post-commit");
        }
        std::env::remove_var("LOOPY_GLIMMER_TREE_DIRECT");
    }
}

/// Multi-user batched decode (`B = 4, 8`) with heterogeneous prompt lengths matches
/// single-stream greedy decoding token for token on every slot.
#[test]
fn multi_user_batch_matches_single_stream_exact() {
    let tg = target_gguf();
    let vocab = MiniGlimmerSpec::default().vocab_size;
    let prompt_lens = [5usize, 16, 17, 31, 9, 24, 12, 33];
    let prompts: Vec<Vec<u32>> = prompt_lens
        .iter()
        .enumerate()
        .map(|(i, &len)| test_tokens(len, vocab, 300 + i as u32))
        .collect();
    let max_new = 24usize;
    for act in [GlimmerActQuant::Int8, GlimmerActQuant::Int16] {
        let mut single = CudaGlimmerEngine::load(&tg, opts(act, 128), &[]).unwrap();
        let mut expected = Vec::with_capacity(prompts.len());
        for p in &prompts {
            single.reset().unwrap();
            let (toks, _) = single.generate_greedy(p, max_new, &[], |_| {}).unwrap();
            expected.push(toks);
        }
        drop(single);

        let mut batch = CudaGlimmerEngine::load_batch(&tg, opts(act, 128), 8).unwrap();
        for b in [2usize, 4, 8] {
            let refs: Vec<&[u32]> = prompts[..b].iter().map(Vec::as_slice).collect();
            let lens = vec![max_new; b];
            let stats = batch.generate_batch_greedy(&refs, &lens, &[]).unwrap();
            assert_eq!(stats.batch_size, b);
            assert_eq!(stats.streams.len(), b);
            for slot in 0..b {
                assert_eq!(
                    stats.streams[slot], expected[slot],
                    "{act:?} batch={b} slot={slot} (prompt len {}) differed from single-stream",
                    prompts[slot].len()
                );
            }
        }
    }
}

/// Continuous batching: slots finishing early are reset and immediately reused by new
/// arriving requests mid-batch, producing bit-identical outputs to single-stream greedy.
#[test]
fn multi_user_continuous_batch_slot_reuse_matches_single_stream() {
    let tg = target_gguf();
    let vocab = MiniGlimmerSpec::default().vocab_size;
    let specs = [
        (7usize, 6usize, 401u32),
        (18, 16, 402),
        (11, 9, 403),
        (25, 19, 404),
        (14, 12, 405),
        (6, 15, 406),
    ];
    let prompts: Vec<Vec<u32>> = specs.iter().map(|&(len, _, seed)| test_tokens(len, vocab, seed)).collect();

    let mut single = CudaGlimmerEngine::load(&tg, opts(GlimmerActQuant::Int8, 128), &[]).unwrap();
    let mut expected = Vec::with_capacity(specs.len());
    for (i, &(_, max_new, _)) in specs.iter().enumerate() {
        single.reset().unwrap();
        let (toks, _) = single.generate_greedy(&prompts[i], max_new, &[], |_| {}).unwrap();
        expected.push(toks);
    }
    drop(single);

    // 3 concurrent slots serving 6 staggered requests.
    let mut engine = CudaGlimmerEngine::load_batch(&tg, opts(GlimmerActQuant::Int8, 128), 3).unwrap();
    let mut free_slots: Vec<usize> = vec![2, 1, 0];
    let mut next_req = 0usize;
    let mut active: Vec<(usize, usize, u32)> = Vec::new(); // (slot, req_idx, current_tok)
    let mut outputs: Vec<Vec<u32>> = vec![Vec::new(); specs.len()];

    loop {
        while let Some(slot) = free_slots.pop() {
            if next_req >= specs.len() {
                free_slots.push(slot);
                break;
            }
            let r = next_req;
            next_req += 1;
            engine.reset_slot(slot).unwrap();
            let first = engine.prefill_slot(slot, &prompts[r]).unwrap();
            outputs[r].push(first);
            if outputs[r].len() < specs[r].1 {
                active.push((slot, r, first));
            } else {
                engine.reset_slot(slot).unwrap();
                free_slots.push(slot);
            }
        }
        if active.is_empty() {
            break;
        }
        let pairs: Vec<(usize, u32)> = active.iter().map(|&(s, _, tok)| (s, tok)).collect();
        let res = engine.step_batch(&pairs).unwrap();
        let mut next_active = Vec::new();
        for (&(slot, r, _), (_, tok)) in active.iter().zip(res.into_iter()) {
            outputs[r].push(tok);
            if outputs[r].len() < specs[r].1 {
                next_active.push((slot, r, tok));
            } else {
                engine.reset_slot(slot).unwrap();
                free_slots.push(slot);
            }
        }
        active = next_active;
    }

    for i in 0..specs.len() {
        assert_eq!(outputs[i], expected[i], "continuous-batch request {i} differed from single-stream");
    }
}
