//! Metal Qwen4 engine checks on the real model. Each test needs `LOOPY_QWEN4_GGUF` and skips
//! without it. Run on the Mac box under the GPU lock, one test at a time:
//! `cargo test --release -p loopy-engine --test qwen4_metal_tests -- --test-threads=1 --nocapture`.
#![cfg(target_os = "macos")]

use std::sync::Arc;

use loopy_engine::{EngineConfig, MetalQwen4Engine, Qwen4Weights, SamplingMode};
use loopy_metal::MetalDevice;

fn weights() -> Option<Arc<Qwen4Weights>> {
    let path = std::env::var("LOOPY_QWEN4_GGUF").ok()?;
    let dev = MetalDevice::system_default().unwrap();
    Some(Arc::new(Qwen4Weights::load_from_gguf(dev, path).unwrap()))
}

/// Prompt token ids of a bench prompt, from the llama.cpp baseline JSON.
fn prompt_tokens(id: &str) -> Vec<u32> {
    let path = std::env::var("LOOPY_QWEN4_BASELINE")
        .unwrap_or_else(|_| "../../bench/results/mac/llama_qwen4_mac_baseline.json".into());
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    v["reference_prompts"][id]["prompt_token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

fn engine(w: &Arc<Qwen4Weights>, chunk: usize) -> MetalQwen4Engine {
    std::env::set_var("LOOPY_QWEN4_PREFILL_CHUNK", chunk.to_string());
    std::env::set_var("LOOPY_QWEN4_DEBUG_TAPS", "1");
    MetalQwen4Engine::new(w.clone(), EngineConfig::default()).unwrap()
}

fn rel_diff(a: &[f32], b: &[f32]) -> (f64, f64) {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut max = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let d = (x as f64 - y as f64).abs();
        num += d * d;
        den += (y as f64) * (y as f64);
        max = max.max(d);
    }
    ((num / den.max(1e-30)).sqrt(), max)
}

/// Prefill (GEMM path) against 16-token windows (decode kernels), layer by layer, on the last
/// prompt token. Both are f32; a real bug shows up as a jump in one block.
#[test]
fn prefill_matches_window_path_per_layer() {
    let Some(w) = weights() else { return };
    let id = std::env::var("LOOPY_QWEN4_PROMPT").unwrap_or_else(|_| "code_refactor".into());
    let toks = prompt_tokens(&id);
    let mut seq = engine(&w, 16);
    let a = seq.prefill(&toks, SamplingMode::Logits).unwrap();
    let taps_a = seq.read_debug_taps().unwrap();
    drop(seq);
    let mut pf = engine(&w, 512);
    let b = pf.prefill(&toks, SamplingMode::Logits).unwrap();
    let taps_b = pf.read_debug_taps().unwrap();
    println!("{id}: {} tokens, window path next {} / prefill path next {}", toks.len(), a.next_token_id, b.next_token_id);
    for (i, (ta, tb)) in taps_a.iter().zip(&taps_b).enumerate() {
        let (rel, max) = rel_diff(tb, ta);
        let kind = if i == taps_a.len() - 1 { "head".to_string() } else { format!("L{} {}", i / 2, if i % 2 == 0 { "attn" } else { "ffn" }) };
        println!("tap {i:3} {kind:<10} rel {rel:.3e} max {max:.3e}");
    }
    let (rel, _) = rel_diff(b.logits.as_ref().unwrap(), a.logits.as_ref().unwrap());
    println!("logits rel {rel:.3e}");
}

/// All-token `res_hc` after each of the first layers: prefill kernels vs decode kernels
/// (`LOOPY_QWEN4_PF_SEQ=all`) on one chunk. Prints the worst tokens per layer.
#[test]
fn prefill_vs_seq_all_tokens() {
    let Some(w) = weights() else { return };
    let id = std::env::var("LOOPY_QWEN4_PROMPT").unwrap_or_else(|_| "code_refactor".into());
    let toks = prompt_tokens(&id);
    let max_layers: usize = std::env::var("LOOPY_QWEN4_LAYERS").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let hcd = w.config().hc_dim();
    for nl in 1..=max_layers {
        std::env::set_var("LOOPY_QWEN4_PF_SEQ", "all");
        let mut a = engine(&w, 1024);
        let (ra, _) = a.debug_trunk_res_hc(&toks, nl).unwrap();
        drop(a);
        std::env::set_var("LOOPY_QWEN4_PF_SEQ", "");
        let mut b = engine(&w, 1024);
        let (rb, _) = b.debug_trunk_res_hc(&toks, nl).unwrap();
        drop(b);
        let mut per: Vec<(f64, usize)> = (0..toks.len())
            .map(|t| (rel_diff(&rb[t * hcd..(t + 1) * hcd], &ra[t * hcd..(t + 1) * hcd]).0, t))
            .collect();
        per.sort_by(|x, y| y.0.total_cmp(&x.0));
        let (all, _) = rel_diff(&rb, &ra);
        println!("layers {nl}: all rel {all:.3e}; worst tokens {:?}", per[..6].iter().map(|(r, t)| format!("{t}:{r:.2e}")).collect::<Vec<_>>());
    }
}

/// Router probabilities of one token at one layer, from the FFN input `cur` of the decode-kernel
/// path and of the prefill path (`LOOPY_QWEN4_TOKEN`, `LOOPY_QWEN4_LAYER`).
#[test]
fn router_near_tie_probe() {
    let Some(w) = weights() else { return };
    let id = std::env::var("LOOPY_QWEN4_PROMPT").unwrap_or_else(|_| "code_refactor".into());
    let toks = prompt_tokens(&id);
    let tok: usize = std::env::var("LOOPY_QWEN4_TOKEN").ok().and_then(|v| v.parse().ok()).unwrap_or(47);
    let layer: usize = std::env::var("LOOPY_QWEN4_LAYER").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let d = w.config().hidden_size;
    let n_exp = w.config().n_experts;
    let gguf = w.gguf().clone();
    let router = gguf.dequantize_tensor(&format!("blk.{layer}.ffn_gate_inp.weight")).unwrap();
    for (label, seq) in [("decode kernels", "all"), ("prefill kernels", "")] {
        std::env::set_var("LOOPY_QWEN4_PF_SEQ", seq);
        let mut e = engine(&w, 1024);
        let (_, cur) = e.debug_trunk_res_hc(&toks, layer + 1).unwrap();
        let x = &cur[tok * d..(tok + 1) * d];
        let logits: Vec<f64> = (0..n_exp)
            .map(|r| (0..d).map(|i| router[r * d + i] as f64 * x[i] as f64).sum())
            .collect();
        let m = logits.iter().cloned().fold(f64::MIN, f64::max);
        let z: f64 = logits.iter().map(|l| (l - m).exp()).sum();
        let mut p: Vec<(f64, usize)> = logits.iter().enumerate().map(|(i, l)| ((l - m).exp() / z, i)).collect();
        p.sort_by(|a, b| b.0.total_cmp(&a.0));
        println!(
            "{label}: token {tok} layer {layer} top10 {:?}",
            p[6..10].iter().map(|(v, i)| format!("{i}:{v:.12}")).collect::<Vec<_>>()
        );
    }
}

/// Per-layer `res_hc` taps of the last prompt token against `CpuQwen4Model` (f64 dot products,
/// f16 KV like the engine) on a short prompt (`short_qa` by default), for both the prefill
/// kernels and the decode kernels (16-token windows).
#[test]
fn taps_match_cpu_reference() {
    let Some(w) = weights() else { return };
    let id = std::env::var("LOOPY_QWEN4_PROMPT").unwrap_or_else(|_| "short_qa".into());
    let toks = prompt_tokens(&id);
    std::env::set_var("LOOPY_REF_KV_F16", "1");
    loopy_core::set_ref_compute(10, true);
    let cpu = loopy_core::CpuQwen4Model::from_gguf(w.gguf().clone()).unwrap();
    let mut st = loopy_core::CpuQwen4State::new(cpu.config());
    st.taps = Some(Vec::new());
    let outs = cpu.forward_tokens(&toks, 0, &mut st).unwrap();
    let ref_taps = st.taps.take().unwrap();
    let ref_logits = &outs.last().unwrap().logits;
    for (label, chunk) in [("prefill kernels", 512usize), ("decode kernels", 16)] {
        std::env::set_var("LOOPY_QWEN4_PF_SEQ", "");
        let mut e = engine(&w, chunk);
        let out = e.prefill(&toks, SamplingMode::Logits).unwrap();
        let taps = e.read_debug_taps().unwrap();
        let mut worst = (0.0f64, 0usize);
        for (i, (g, r)) in taps.iter().zip(&ref_taps).enumerate() {
            let (rel, _) = rel_diff(g, r);
            if rel > worst.0 {
                worst = (rel, i);
            }
            if i % 10 == 0 || i + 1 == taps.len() {
                println!("{label}: tap {i:3} rel {rel:.3e}");
            }
        }
        let (lrel, lmax) = rel_diff(out.logits.as_ref().unwrap(), ref_logits);
        println!("{label}: worst tap {} rel {:.3e}; logits rel {lrel:.3e} max {lmax:.3e}", worst.1, worst.0);
        assert!(worst.0 < 1e-3, "{label}: tap {} rel {:.3e}", worst.1, worst.0);
    }
}

/// Timing of the speculative building blocks: n-token windows (verify) and MTP drafts.
#[test]
fn spec_block_timing() {
    let Some(w) = weights() else { return };
    let toks = prompt_tokens("short_qa");
    std::env::set_var("LOOPY_QWEN4_PREFILL_CHUNK", "512");
    let mut e = MetalQwen4Engine::new(w.clone(), EngineConfig::default()).unwrap();
    let pf = e.prefill_with_mtp(&toks, SamplingMode::Greedy, true).unwrap();
    let mut cur = pf.next_token_id;
    for n in [1usize, 2, 3, 4, 8, 16, 1] {
        let mut ms = Vec::new();
        for _ in 0..6 {
            let win: Vec<u32> = std::iter::once(cur).chain(std::iter::repeat_n(cur, n - 1)).collect();
            let t = std::time::Instant::now();
            let out = e.forward_window(&win, SamplingMode::Greedy).unwrap();
            ms.push((t.elapsed().as_secs_f64() * 1000.0, out.gpu_ms));
            cur = out.token_ids[0];
        }
        ms.sort_by(|a, b| a.0.total_cmp(&b.0));
        println!("window n={n:2}: wall {:.2} ms, gpu {:.2} ms (median of 6)", ms[3].0, ms[3].1);
    }
    let pf = e.prefill_with_mtp(&toks, SamplingMode::Greedy, true).unwrap();
    cur = pf.next_token_id;
    for k in [1usize, 2, 3, 4] {
        let mut v = Vec::new();
        for _ in 0..6 {
            let t = std::time::Instant::now();
            let d = e.draft_mtp_greedy(cur, k).unwrap();
            v.push(t.elapsed().as_secs_f64() * 1000.0);
            assert_eq!(d.len(), k);
        }
        v.sort_by(|a, b| a.total_cmp(b));
        println!("draft k={k}: wall {:.2} ms (median of 6)", v[3]);
    }
}

/// Per-stage GPU time of 1..4-token windows (`LOOPY_QWEN4_PROFILE=1` must be set).
#[test]
fn window_stage_profile() {
    let Some(w) = weights() else { return };
    let toks = prompt_tokens("short_qa");
    let mut e = MetalQwen4Engine::new(w.clone(), EngineConfig::default()).unwrap();
    let pf = e.prefill(&toks, SamplingMode::Greedy).unwrap();
    let cur = pf.next_token_id;
    let ns: Vec<usize> = std::env::var("LOOPY_WIN_NS").unwrap_or("1,2".into()).split(',').map(|x| x.parse().unwrap()).collect();
    for n in ns {
        e.reset_profile();
        for _ in 0..8 {
            let win = vec![cur; n];
            e.forward_window(&win, SamplingMode::Greedy).unwrap();
        }
        println!("== n={n} (8 windows)\n{}", e.profile_table());
    }
}

/// Prefill wall time by prompt length (synthetic tokens), median of 3. With
/// `LOOPY_QWEN4_PROFILE=1` it prints the per-stage table of the last run of each length instead.
#[test]
fn prefill_length_timing() {
    let Some(w) = weights() else { return };
    let mut e = MetalQwen4Engine::new(w.clone(), EngineConfig::default()).unwrap();
    let ns: Vec<usize> = std::env::var("LOOPY_PF_NS").unwrap_or("16,32,64,128,512".into()).split(',').map(|x| x.parse().unwrap()).collect();
    let base = prompt_tokens("long_context");
    e.prefill(&base[..64], SamplingMode::Greedy).unwrap();
    for n in ns {
        let toks: Vec<u32> = base.iter().cycle().take(n).copied().collect();
        let mut ms = Vec::new();
        for _ in 0..3 {
            e.reset_profile();
            let t = std::time::Instant::now();
            e.prefill(&toks, SamplingMode::Greedy).unwrap();
            ms.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        ms.sort_by(|a, b| a.total_cmp(b));
        println!("prefill n={n:5}: {:.1} ms, {:.0} tok/s", ms[1], n as f64 / ms[1] * 1000.0);
        if std::env::var("LOOPY_QWEN4_PROFILE").is_ok_and(|v| v == "1") {
            println!("{}", e.profile_table());
        }
    }
}

/// Weight bytes and weight count one token reads in a `class_bench` class over the trunk layers
/// (the 8 routed experts of a token plus the shared expert for MoE; the full head for lm).
fn class_bytes(w: &Qwen4Weights, class: &str) -> (f64, f64) {
    use loopy_engine::qwen4_weights::{Qwen4AttnWeights, Qwen4Tensor};
    let n_trunk = w.config().n_trunk_layers;
    let t = |x: &Qwen4Tensor| (x.view.len as f64, (x.ne[0] * x.ne[1]) as f64);
    let mut b = 0.0;
    let mut n = 0.0;
    let mut add = |(bb, nn): (f64, f64)| {
        b += bb;
        n += nn;
    };
    for lw in w.layers.iter().take(n_trunk) {
        for hc in [&lw.hc_attn, &lw.hc_ffn] {
            if matches!(class, "hc" | "hcx" | "hc_down" | "hcx_dn" | "hcs" | "hcs_dn" | "hcs_nbm" | "hcsf" | "hcs2" | "hcs2_dn") {
                add(t(&hc.down));
            }
            if matches!(class, "hc" | "hcx" | "hc_up" | "hcx_up" | "hcs" | "hcs_up" | "hcs_nbm" | "hcsf" | "hcs2" | "hcs2_up") {
                add(t(&hc.up));
            }
        }
        match (&lw.attn, class) {
            (Qwen4AttnWeights::Gdn(g), "proj") => {
                add(t(&g.qkvz));
                add(t(&g.ba));
            }
            (Qwen4AttnWeights::Qsa(q), "proj") => {
                add(t(&q.q));
                add(t(&q.k));
                add(t(&q.v));
                if let Some(ix) = &q.indexer {
                    add(t(&ix.k_proj));
                }
            }
            (Qwen4AttnWeights::Gdn(g), "out") => add(t(&g.ssm_out)),
            (Qwen4AttnWeights::Qsa(q), "out") => add(t(&q.o)),
            _ => {}
        }
        let m = &lw.moe.moe;
        let (d, ff, k) = (m.d as f64, m.ff as f64, m.top_k as f64);
        if class == "router" {
            add((lw.moe.router.len as f64, d * m.n_experts as f64));
        }
        if matches!(class, "moe_gu" | "moe") {
            add((k * 2.0 * m.gate_exps.len as f64 / m.n_experts as f64 + 2.0 * m.sh_gate.len as f64, (k + 1.0) * 2.0 * d * ff));
        }
        if matches!(class, "moe_dn" | "moe") {
            add((k * m.down_exps.len as f64 / m.n_experts as f64 + m.sh_down.len as f64, (k + 1.0) * d * ff));
        }
    }
    if class == "lm" {
        add(t(&w.output));
    }
    (b, n)
}

/// Per-class decode kernel time over all 40 trunk layers with real weights
/// (`MetalQwen4Engine::debug_class_bench`), with and without buffer barriers between dispatches.
/// Also prints the weight bytes one token reads, GB/s against those bytes, and weights times
/// tokens per us (the per-token MoE kernels read each token's experts separately).
#[test]
fn class_bench() {
    let Some(w) = weights() else { return };
    let mut e = MetalQwen4Engine::new(w.clone(), EngineConfig::default()).unwrap();
    let toks = prompt_tokens("short_qa");
    e.prefill(&toks, SamplingMode::Greedy).unwrap();
    let classes: Vec<String> = std::env::var("LOOPY_CB_CLASSES")
        .unwrap_or("empty,hc_down,hc_up,hc,proj,out,router,moe_gu,moe_dn,moe,lm".into())
        .split(',')
        .map(|s| s.to_string())
        .collect();
    let cb_reps: usize = std::env::var("LOOPY_CB_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(7);
    let ns: Vec<usize> = std::env::var("LOOPY_CB_NS").unwrap_or("1,2".into()).split(',').map(|x| x.parse().unwrap()).collect();
    // Warm the weights once.
    for c in &classes {
        e.debug_class_bench(c, 1, true, 1).unwrap();
    }
    for c in &classes {
        for &n in &ns {
            let (b, nd) = e.debug_class_bench(c, n, true, cb_reps).unwrap();
            let (nb, _) = e.debug_class_bench(c, n, false, cb_reps).unwrap();
            let (bytes, nw) = class_bytes(&w, c);
            println!(
                "CB {c:8} n={n} dispatches {nd:4}: barriers {b:7.3} ms ({:6.2} us/disp), no barriers {nb:7.3} ms | {:6.1} MB/tok {:6.1} GB/s ({:6.1} nb) {:5.0} Kw*t/us ({:5.0} nb)",
                b * 1000.0 / nd.max(1) as f64,
                bytes / 1e6,
                bytes / (b * 1e6),
                bytes / (nb * 1e6),
                nw * n as f64 / (b * 1e6),
                nw * n as f64 / (nb * 1e6),
            );
        }
    }
}

/// Decode speed in one process: every prompt of the suite (or `LOOPY_DB_PROMPTS`), each mode of
/// `LOOPY_DB_MODES` (off, mtpK, auto), `LOOPY_DB_REPS` timed runs after one untimed run, 128
/// greedy tokens. Prints per-run decode tok/s, the medians, and checks that every run of every
/// mode emits the tokens of the first `off` run. Then times 1- and 2-token windows and a k=1 draft.
#[test]
fn decode_bench() {
    use loopy_engine::{GenerateConfig, SpecMode};
    let Some(w) = weights() else { return };
    let mut e = MetalQwen4Engine::new(w.clone(), EngineConfig::default()).unwrap();
    let prompts: Vec<String> = std::env::var("LOOPY_DB_PROMPTS")
        .unwrap_or("short_qa,code_refactor,long_context,story_gen".into())
        .split(',')
        .map(|s| s.to_string())
        .collect();
    let modes: Vec<String> = std::env::var("LOOPY_DB_MODES").unwrap_or("off,mtp1".into()).split(',').map(|s| s.to_string()).collect();
    let reps: usize = std::env::var("LOOPY_DB_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
    let max_tokens: usize = std::env::var("LOOPY_DB_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(128);
    let mut bad = 0;
    for pid in &prompts {
        let toks = prompt_tokens(pid);
        let mut ref_toks: Option<Vec<u32>> = None;
        for m in &modes {
            let spec = match m.as_str() {
                "off" => SpecMode::Off,
                "auto" => SpecMode::Auto,
                x if x.starts_with("mtp") => SpecMode::Mtp { draft_len: x[3..].parse().unwrap_or(1) },
                x => panic!("mode {x}"),
            };
            let cfg = GenerateConfig { max_tokens, spec_mode: spec, auto_mtp_draft_len: 1, ..Default::default() };
            let mut tps = Vec::new();
            let mut acc = 0.0;
            for r in 0..=reps {
                let out = e.generate_with_callback(&toks, &cfg, |_| true).unwrap();
                match &ref_toks {
                    None => ref_toks = Some(out.token_ids.clone()),
                    Some(rt) => {
                        if *rt != out.token_ids {
                            let d = rt.iter().zip(&out.token_ids).position(|(a, b)| a != b);
                            println!("MISMATCH {pid} {m} rep {r}: first diff {d:?}");
                            bad += 1;
                        }
                    }
                }
                if r > 0 {
                    tps.push(out.decode_tok_s);
                    acc = out.spec_stats.mean_accept_len();
                }
            }
            let mut s = tps.clone();
            s.sort_by(|a, b| a.total_cmp(b));
            println!(
                "DB {pid:14} {m:6} median {:7.2} tok/s ({:.2} ms/tok) accept_len {acc:.2} runs {:?}",
                s[s.len() / 2],
                1000.0 / s[s.len() / 2],
                tps.iter().map(|x| (x * 100.0).round() / 100.0).collect::<Vec<_>>()
            );
        }
        if let Some(rt) = &ref_toks {
            println!("DBTOK {pid} {rt:?}");
        }
    }
    // Window and draft timing at the end of the short_qa prompt.
    let toks = prompt_tokens("short_qa");
    let pf = e.prefill_with_mtp(&toks, SamplingMode::Greedy, true).unwrap();
    let mut cur = pf.next_token_id;
    for n in [1usize, 2, 3, 1, 2] {
        let mut ms = Vec::new();
        for _ in 0..9 {
            let win = vec![cur; n];
            let t = std::time::Instant::now();
            let out = e.forward_window(&win, SamplingMode::Greedy).unwrap();
            ms.push((t.elapsed().as_secs_f64() * 1000.0, out.gpu_ms));
            cur = out.token_ids[0];
        }
        ms.sort_by(|a, b| a.0.total_cmp(&b.0));
        println!("DBWIN n={n}: wall {:.2} ms, gpu {:.2} ms (median of 9)", ms[4].0, ms[4].1);
    }
    let pf = e.prefill_with_mtp(&toks, SamplingMode::Greedy, true).unwrap();
    cur = pf.next_token_id;
    let mut v = Vec::new();
    e.reset_profile();
    for _ in 0..9 {
        let t = std::time::Instant::now();
        e.draft_mtp_greedy(cur, 1).unwrap();
        v.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    v.sort_by(|a, b| a.total_cmp(b));
    println!("DBDRAFT k=1: wall {:.2} ms (median of 9)", v[4]);
    if std::env::var("LOOPY_QWEN4_PROFILE").is_ok_and(|v| v == "1") {
        println!("DBDRAFT profile (9 drafts)\n{}", e.profile_table());
    }
    assert_eq!(bad, 0, "token mismatches");
}

/// Batch decode step timing: `LOOPY_BS_SLOTS` (default 8 and 16) slots prefilled with the bench
/// prompts in turn, then `LOOPY_BS_STEPS` greedy steps of all slots. Prints the median GPU and
/// wall ms of a step and the aggregate tok/s, and a hash of the emitted tokens so runs of
/// different kernels can be compared. With `LOOPY_QWEN4_PROFILE=1` it prints the per-stage table.
#[test]
fn batch_step_bench() {
    use loopy_engine::{BatchEngineConfig, BatchQwen4Engine};
    let Some(w) = weights() else { return };
    let slots: Vec<usize> = std::env::var("LOOPY_BS_SLOTS").unwrap_or("8,16".into()).split(',').map(|x| x.parse().unwrap()).collect();
    let steps: usize = std::env::var("LOOPY_BS_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(24);
    let ids: Vec<String> = std::env::var("LOOPY_BS_PROMPTS")
        .unwrap_or("short_qa,code_refactor,long_context,story_gen".into())
        .split(',')
        .map(|s| s.to_string())
        .collect();
    let prompts: Vec<Vec<u32>> = ids.iter().map(|p| prompt_tokens(p)).collect();
    let max_b = *slots.iter().max().unwrap();
    let max_len = prompts.iter().map(|p| p.len()).max().unwrap() + steps + 128;
    let mut e = BatchQwen4Engine::from_weights(
        w.clone(),
        BatchEngineConfig { max_batch: max_b, initial_full_kv_capacity: max_len, ..BatchEngineConfig::default() },
    )
    .unwrap();
    e.warmup().unwrap();
    for &b in &slots {
        let mut cur = Vec::new();
        let t = std::time::Instant::now();
        for s in 0..b {
            let p = &prompts[s % prompts.len()];
            e.ensure_slot_capacity(s, p.len() + steps + 128).unwrap();
            let pf = e.prefill_slot(s, p, 0, SamplingMode::Greedy).unwrap();
            cur.push((s, pf.next_token_id));
        }
        let pf_ms = t.elapsed().as_secs_f64() * 1000.0;
        e.reset_profile();
        let mut gpu = Vec::new();
        let mut wall = Vec::new();
        let mut hash = 0u64;
        for i in 0..steps {
            let out = e.step_batch(&cur).unwrap();
            if i >= 2 {
                gpu.push(out.gpu_ms);
                wall.push(out.wall_ms);
            }
            for (k, &(s, tok)) in out.slot_tokens.iter().enumerate() {
                hash = hash.wrapping_mul(1_000_003).wrapping_add(tok as u64 * 31 + s as u64);
                cur[k] = (s, tok);
            }
        }
        gpu.sort_by(|a, b| a.total_cmp(b));
        wall.sort_by(|a, b| a.total_cmp(b));
        let (g, wl) = (gpu[gpu.len() / 2], wall[wall.len() / 2]);
        println!(
            "BS b={b:2}: prefill {pf_ms:.0} ms, step gpu {g:.2} ms, wall {wl:.2} ms, {:.1} tok/s (wall), tokens hash {hash:016x}",
            b as f64 * 1000.0 / wl
        );
        if std::env::var("LOOPY_QWEN4_PROFILE").is_ok_and(|v| v == "1") {
            println!("{}", e.profile_table());
        }
        for s in 0..b {
            e.reset_slot(s).unwrap();
        }
    }
}

/// Dependency-cost sweep: GPU ms of 1- and 2-token windows and the wall ms of a k=1 draft under
/// timing knobs, configs alternating round by round in one process. `LOOPY_SW_CFGS` is a
/// `;`-separated list of `base`, `nb:<stage>,<stage>` (drop the barrier after these stages) and
/// `skip:<class>,<class>` (leave these kernel classes out); `+` joins an nb and a skip part.
/// Knobs other than `base` give garbage tokens. Also prints dispatches and barriers per stage of
/// one 1-token and one 2-token window and of a k=1 draft.
#[test]
fn barrier_sweep() {
    let Some(w) = weights() else { return };
    let mut e = MetalQwen4Engine::new(w.clone(), EngineConfig::default()).unwrap();
    let toks = prompt_tokens("short_qa");
    let cfgs: Vec<String> = std::env::var("LOOPY_SW_CFGS").unwrap_or("base".into()).split(';').map(|s| s.trim().to_string()).collect();
    let rounds: usize = std::env::var("LOOPY_SW_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    let reps: usize = std::env::var("LOOPY_SW_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
    let parse = |c: &str| -> (Vec<String>, Vec<String>) {
        let (mut skip, mut nb) = (Vec::new(), Vec::new());
        for part in c.split('+') {
            if let Some(x) = part.strip_prefix("nb:") {
                nb.extend(x.split(',').map(|s| s.to_string()));
            } else if let Some(x) = part.strip_prefix("skip:") {
                skip.extend(x.split(',').map(|s| s.to_string()));
            }
        }
        (skip, nb)
    };
    // Kernel knobs: `attn:lpk` or `attn:<keys per load step of q4o_qsa_attn>`, `route:<0|1>`; the
    // defaults are restored before each config.
    let (attn0, lpk0) = {
        let o = e.debug_kernels_mut().1;
        (o.attn_unroll, o.attn_lpk)
    };
    let route0 = e.route_in_gate_up;
    let set_knobs = |e: &mut MetalQwen4Engine, c: &str| {
        e.route_in_gate_up = route0;
        let (_, o) = e.debug_kernels_mut();
        o.attn_unroll = attn0;
        o.attn_lpk = lpk0;
        for part in c.split('+') {
            if let Some(x) = part.strip_prefix("attn:") {
                o.attn_lpk = x == "lpk";
                if !o.attn_lpk {
                    o.attn_unroll = x.parse().unwrap();
                }
            }
        }
        for part in c.split('+') {
            if let Some(x) = part.strip_prefix("route:") {
                e.route_in_gate_up = x == "1";
            }
        }
    };
    let pf = e.prefill_with_mtp(&toks, SamplingMode::Greedy, true).unwrap();
    let mut cur = pf.next_token_id;
    let print_counts = |what: &str, c: Vec<(String, u64, u64)>| {
        let (td, tb) = c.iter().fold((0, 0), |a, x| (a.0 + x.1, a.1 + x.2));
        println!("SWCOUNT {what} total dispatches {td} barriers {tb}");
        for (k, d, b) in &c {
            println!("SWCOUNT {what} {k:14} dispatches {d:4} barriers {b:4}");
        }
    };
    for n in [1usize, 2] {
        e.debug_stage_counts(true);
        let out = e.forward_window(&vec![cur; n], SamplingMode::Greedy).unwrap();
        cur = out.token_ids[0];
        print_counts(&format!("n={n}"), e.debug_stage_counts(false));
    }
    let pf = e.prefill_with_mtp(&toks, SamplingMode::Greedy, true).unwrap();
    cur = pf.next_token_id;
    e.debug_stage_counts(true);
    e.draft_mtp_greedy(cur, 1).unwrap();
    print_counts("draft", e.debug_stage_counts(false));
    let mut res: Vec<[Vec<f64>; 3]> = vec![[Vec::new(), Vec::new(), Vec::new()]; cfgs.len()];
    for _ in 0..rounds {
        for (ci, c) in cfgs.iter().enumerate() {
            e.debug_set_timing_knobs(Vec::new(), Vec::new());
            e.reset().unwrap();
            let pf = e.prefill_with_mtp(&toks, SamplingMode::Greedy, true).unwrap();
            let mut cur = pf.next_token_id;
            let (skip, nb) = parse(c);
            e.debug_set_timing_knobs(skip.clone(), nb.clone());
            set_knobs(&mut e, c);
            for (slot, n) in [(0usize, 1usize), (1, 2)] {
                for r in 0..reps + 1 {
                    let out = e.forward_window(&vec![cur; n], SamplingMode::Greedy).unwrap();
                    cur = out.token_ids[0].min(1000);
                    if r > 0 {
                        res[ci][slot].push(out.gpu_ms);
                    }
                }
            }
            e.debug_set_timing_knobs(Vec::new(), Vec::new());
            let pf = e.prefill_with_mtp(&toks, SamplingMode::Greedy, true).unwrap();
            let cur = pf.next_token_id;
            e.debug_set_timing_knobs(skip, nb);
            set_knobs(&mut e, c);
            for r in 0..reps + 1 {
                let t = std::time::Instant::now();
                e.draft_mtp_greedy(cur, 1).unwrap();
                if r > 0 {
                    res[ci][2].push(t.elapsed().as_secs_f64() * 1000.0);
                }
            }
        }
    }
    e.debug_set_timing_knobs(Vec::new(), Vec::new());
    let med = |v: &Vec<f64>| {
        let mut s = v.clone();
        s.sort_by(|a, b| a.total_cmp(b));
        s[s.len() / 2]
    };
    let base: Vec<f64> = (0..3).map(|i| med(&res[0][i])).collect();
    for (ci, c) in cfgs.iter().enumerate() {
        let m: Vec<f64> = (0..3).map(|i| med(&res[ci][i])).collect();
        println!(
            "SW {c:40} n1 {:7.3} ({:+6.3}) n2 {:7.3} ({:+6.3}) draft {:6.3} ({:+6.3})",
            m[0],
            m[0] - base[0],
            m[1],
            m[1] - base[1],
            m[2],
            m[2] - base[2]
        );
    }
}
