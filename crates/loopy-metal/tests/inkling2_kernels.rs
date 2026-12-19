#![cfg(target_os = "macos")]
//! Parity tests for `loopy_metal::inkling2_quant` and `loopy_metal::inkling2_ops`.

use std::path::Path;
use std::sync::Arc;

use half::{bf16, f16};
use loopy_core::softmax_inplace;
use loopy_gguf::{
    dequantize_row, inkling2_moe_down_iq4nl_layout, inkling2_moe_down_nvfp4_layout,
    inkling2_moe_gate_up_layout, pack_inkling2_bf16_mat, pack_inkling2_moe_down_iq4nl_expert,
    pack_inkling2_moe_down_nvfp4_expert, pack_inkling2_moe_gate_up_expert, quantize_row_q4_k,
    quantize_row_q6_k, quantize_row_q8_0, GgmlType,
};
use loopy_metal::inkling2_ops::*;
use loopy_metal::inkling2_quant::*;
use loopy_metal::{BufferView, CommandBatch, MetalDevice, MetalError, PipelineCache, QuantType};

struct Ctx {
    dev: MetalDevice,
    cache: Arc<PipelineCache>,
    q: Inkling2QuantKernels,
    ops: Inkling2OpsKernels,
}

fn ctx() -> Ctx {
    let dev = MetalDevice::system_default().expect("Metal device");
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    let q = Inkling2QuantKernels::new(cache.clone()).expect("Inkling2QuantKernels");
    let ops = Inkling2OpsKernels::new(cache.clone()).expect("Inkling2OpsKernels");
    Ctx { dev, cache, q, ops }
}

impl Ctx {
    fn upload<T: Copy>(&self, data: &[T]) -> BufferView {
        if data.is_empty() {
            self.dev.alloc_shared_zeroed(16, None).unwrap().full_view()
        } else {
            self.dev.alloc_shared_init(data, None).unwrap().full_view()
        }
    }

    fn zeros(&self, bytes: usize) -> BufferView {
        self.dev.alloc_shared_zeroed(bytes.max(16), None).unwrap().full_view()
    }

    fn run(&self, f: impl FnOnce(&CommandBatch<'_>) -> Result<(), MetalError>) {
        let cmd = CommandBatch::begin_concurrent(&self.dev, None, Some("ink2_test")).unwrap();
        f(&cmd).unwrap();
        cmd.commit_and_wait().unwrap();
    }
}

fn read<T: Copy>(v: &BufferView, n: usize) -> Vec<T> {
    assert!(n * std::mem::size_of::<T>() <= v.len);
    unsafe { std::slice::from_raw_parts(v.buffer.contents_ptr().add(v.offset).cast::<T>(), n).to_vec() }
}

fn write<T: Copy>(v: &BufferView, data: &[T]) {
    v.buffer.write_slice(v.offset, data);
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn sym(&mut self, scale: f32) -> f32 {
        let u = ((self.next() >> 40) as f32) / ((1u64 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.sym(scale)).collect()
    }
}

fn to_ggml(ty: QuantType) -> GgmlType {
    match ty {
        QuantType::F32 => GgmlType::F32,
        QuantType::F16 => GgmlType::F16,
        QuantType::BF16 => GgmlType::BF16,
        QuantType::Q4_0 => GgmlType::Q4_0,
        QuantType::Q8_0 => GgmlType::Q8_0,
        QuantType::Q4K => GgmlType::Q4_K,
        QuantType::Q5K => GgmlType::Q5_K,
        QuantType::Q6K => GgmlType::Q6_K,
        QuantType::IQ2XXS => GgmlType::IQ2_XXS,
        QuantType::IQ2XS => GgmlType::IQ2_XS,
        QuantType::IQ3XXS => GgmlType::IQ3_XXS,
        QuantType::IQ4NL => GgmlType::IQ4_NL,
        QuantType::IQ2S => GgmlType::IQ2_S,
        QuantType::IQ3S => GgmlType::IQ3_S,
        QuantType::IQ4XS => GgmlType::IQ4_XS,
        QuantType::NVFP4 => GgmlType::NVFP4,
        QuantType::Q2K => GgmlType::Q2_K,
        QuantType::Q3K => GgmlType::Q3_K,
    }
}

fn fixture_stem(ty: QuantType) -> Option<&'static str> {
    match ty {
        QuantType::IQ2XXS => Some("iq2_xxs"),
        QuantType::IQ2XS => Some("iq2_xs"),
        QuantType::IQ2S => Some("iq2_s"),
        QuantType::IQ3S => Some("iq3_s"),
        QuantType::IQ3XXS => Some("iq3_xxs"),
        QuantType::Q5K => Some("q5_k"),
        QuantType::IQ4NL => Some("iq4_nl"),
        QuantType::NVFP4 => Some("nvfp4"),
        _ => None,
    }
}

fn make_weight_bytes(ty: QuantType, rows: usize, cols: usize, seed: u64) -> (Vec<u8>, Vec<f32>) {
    let gty = to_ggml(ty);
    if let Some(stem) = fixture_stem(ty) {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../loopy-gguf/tests/fixtures/ggml_dequant")
            .join(format!("{stem}_model.blocks"));
        let raw_blocks = std::fs::read(path).expect("fixture blocks");
        let bb = gty.type_size();
        let n_blocks_available = raw_blocks.len() / bb;
        let need_blocks = (rows * cols) / gty.block_size();
        let mut bytes = Vec::with_capacity(need_blocks * bb);
        for b in 0..need_blocks {
            let src_b = ((b + seed as usize * 7) % n_blocks_available) * bb;
            bytes.extend_from_slice(&raw_blocks[src_b..src_b + bb]);
        }
        let mut f32_w = vec![0.0f32; rows * cols];
        let rb = gty.row_byte_size(cols as u64).unwrap();
        for r in 0..rows {
            dequantize_row(gty, &bytes[r * rb..(r + 1) * rb], &mut f32_w[r * cols..(r + 1) * cols])
                .unwrap();
        }
        return (bytes, f32_w);
    }

    let mut rng = Rng::new(seed);
    let src = rng.vec(rows * cols, 0.5);
    let rb = gty.row_byte_size(cols as u64).unwrap();
    let mut bytes = Vec::with_capacity(rows * rb);
    for r in 0..rows {
        let row = &src[r * cols..(r + 1) * cols];
        match ty {
            QuantType::F32 => {
                for &v in row {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            QuantType::F16 => {
                for &v in row {
                    bytes.extend_from_slice(&f16::from_f32(v).to_le_bytes());
                }
            }
            QuantType::BF16 => {
                for &v in row {
                    bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                }
            }
            QuantType::Q8_0 => bytes.extend_from_slice(&quantize_row_q8_0(row).unwrap()),
            QuantType::Q4K => bytes.extend_from_slice(&quantize_row_q4_k(row).unwrap()),
            QuantType::Q6K => bytes.extend_from_slice(&quantize_row_q6_k(row).unwrap()),
            _ => unreachable!("unsupported test quant {ty:?}"),
        }
    }
    let mut f32_w = vec![0.0f32; rows * cols];
    for r in 0..rows {
        dequantize_row(gty, &bytes[r * rb..(r + 1) * rb], &mut f32_w[r * cols..(r + 1) * cols]).unwrap();
    }
    (bytes, f32_w)
}

fn assert_close(label: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    let mut worst = 0.0f32;
    let mut worst_i = 0usize;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(g.is_finite(), "{label}[{i}] is not finite: {g}");
        let err = (g - w).abs();
        let lim = tol * w.abs().max(1.0);
        if err > worst {
            worst = err;
            worst_i = i;
        }
        assert!(
            err <= lim,
            "{label}[{i}]: got={g} want={w} diff={err} > lim={lim}"
        );
    }
    let _ = (worst, worst_i);
}

fn assert_bits_eq(label: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "{label}[{i}]: {g} != {w}");
    }
}

fn cpu_matvec(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let mut s = 0.0f64;
        for c in 0..cols {
            s += (w[r * cols + c] as f64) * (x[c] as f64);
        }
        out[r] = s as f32;
    }
    out
}

fn cpu_rms_norm(x: &[f32], w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let inv = 1.0f32 / ((ss as f32) / (x.len() as f32) + eps).sqrt();
    match w {
        Some(wt) => x.iter().zip(wt).map(|(&a, &b)| a * inv * b).collect(),
        None => x.iter().map(|&a| a * inv).collect(),
    }
}

const ALL_QUANTS: [QuantType; 14] = [
    QuantType::F32,
    QuantType::F16,
    QuantType::BF16,
    QuantType::Q8_0,
    QuantType::Q4K,
    QuantType::Q5K,
    QuantType::Q6K,
    QuantType::IQ2XXS,
    QuantType::IQ2XS,
    QuantType::IQ3XXS,
    QuantType::IQ4NL,
    QuantType::IQ2S,
    QuantType::NVFP4,
    QuantType::IQ3S,
];

#[test]
fn precompile_inkling2_suites() {
    let c = ctx();
    c.cache.precompile_all().expect("precompile all shader suites including Inkling2");
}

#[test]
fn gemv_multi_all_13_quants_and_scales() {
    let c = ctx();
    let mut rng = Rng::new(101);

    for (qi, &ty) in ALL_QUANTS.iter().enumerate() {
        let cols = match ty {
            QuantType::NVFP4 | QuantType::IQ4NL | QuantType::Q8_0 | QuantType::F32 | QuantType::BF16 => 1152usize,
            QuantType::F16 => 80usize, // not divisible by 64: tests 16-elem dense tail path
            _ => 512usize,
        };
        let rows = 37usize;
        let (wb, wf) = make_weight_bytes(ty, rows, cols, qi as u64 + 1);
        let scales: Vec<f32> = (0..rows).map(|r| 0.5 + 0.03 * (r as f32)).collect();
        let mode = match qi % 3 {
            0 => ScaleMode::None,
            1 => ScaleMode::PerTensor,
            _ => ScaleMode::PerRow,
        };
        let w_buf = c.upload(&wb);
        let sc_buf = match mode {
            ScaleMode::None => None,
            ScaleMode::PerTensor => Some(c.upload(&[scales[0]])),
            ScaleMode::PerRow => Some(c.upload(&scales)),
            ScaleMode::PerRowExpert => unreachable!(),
        };

        let n_tok = 4usize;
        let xs = rng.vec(n_tok * cols, 0.7);
        let x_buf = c.upload(&xs);
        let out_multi = c.zeros(n_tok * rows * 4);

        c.run(|b| {
            c.q.gemv_multi(
                b,
                &[Ink2Mat {
                    w: w_buf.clone(),
                    ty,
                    rows: rows as u32,
                    cols: cols as u32,
                    out: out_multi.clone(),
                    out_stride: rows as u32,
                    scale: Ink2ScaleView {
                        view: sc_buf.clone(),
                        mode,
                    },
                }],
                &x_buf,
                cols as u32,
                n_tok as u32,
            )
        });
        let got_multi: Vec<f32> = read(&out_multi, n_tok * rows);

        for t in 0..n_tok {
            let x_single = c.upload(&xs[t * cols..(t + 1) * cols]);
            let out_single = c.zeros(rows * 4);
            c.run(|b| {
                c.q.gemv_multi(
                    b,
                    &[Ink2Mat {
                        w: w_buf.clone(),
                        ty,
                        rows: rows as u32,
                        cols: cols as u32,
                        out: out_single.clone(),
                        out_stride: rows as u32,
                        scale: Ink2ScaleView {
                            view: sc_buf.clone(),
                            mode,
                        },
                    }],
                    &x_single,
                    cols as u32,
                    1,
                )
            });
            let got_single: Vec<f32> = read(&out_single, rows);
            assert_bits_eq(
                &format!("gemv_{ty:?}_t{t}_vs_t1"),
                &got_multi[t * rows..(t + 1) * rows],
                &got_single,
            );

            let mut want = cpu_matvec(&wf, &xs[t * cols..(t + 1) * cols], rows, cols);
            match mode {
                ScaleMode::None => {}
                ScaleMode::PerTensor => want.iter_mut().for_each(|v| *v *= scales[0]),
                ScaleMode::PerRow => {
                    for (v, &s) in want.iter_mut().zip(&scales) {
                        *v *= s;
                    }
                }
                ScaleMode::PerRowExpert => unreachable!(),
            }
            assert_close(&format!("gemv_{ty:?}_t{t}_cpu"), &got_single, &want, 1e-4);
        }
    }

    // Heterogeneous 4-matrix dispatch mixing 4 different quant types & scale modes.
    let cols = 256usize;
    let n_tok = 5usize;
    let x = rng.vec(n_tok * cols, 0.5);
    let x_buf = c.upload(&x);
    let specs = [
        (QuantType::IQ2XXS, 32usize, ScaleMode::None),
        (QuantType::NVFP4, 48usize, ScaleMode::PerTensor),
        (QuantType::Q5K, 19usize, ScaleMode::PerRow),
        (QuantType::BF16, 25usize, ScaleMode::None),
    ];
    let mut mats = Vec::new();
    let mut cpu_refs = Vec::new();
    for (idx, &(ty, rows, mode)) in specs.iter().enumerate() {
        let (wb, wf) = make_weight_bytes(ty, rows, cols, 500 + idx as u64);
        let sc: Vec<f32> = (0..rows).map(|r| 0.8 + 0.01 * (r as f32)).collect();
        let sc_buf = match mode {
            ScaleMode::None => None,
            ScaleMode::PerTensor => Some(c.upload(&[sc[0]])),
            ScaleMode::PerRow => Some(c.upload(&sc)),
            ScaleMode::PerRowExpert => unreachable!(),
        };
        let out = c.zeros(n_tok * rows * 4);
        mats.push(Ink2Mat {
            w: c.upload(&wb),
            ty,
            rows: rows as u32,
            cols: cols as u32,
            out,
            out_stride: rows as u32,
            scale: Ink2ScaleView { view: sc_buf, mode },
        });
        cpu_refs.push((wf, sc, mode, rows));
    }
    c.run(|b| c.q.gemv_multi(b, &mats, &x_buf, cols as u32, n_tok as u32));
    for (m, (wf, sc, mode, rows)) in mats.iter().zip(cpu_refs.iter()) {
        let got: Vec<f32> = read(&m.out, n_tok * rows);
        for t in 0..n_tok {
            let mut want = cpu_matvec(wf, &x[t * cols..(t + 1) * cols], *rows, cols);
            if *mode == ScaleMode::PerTensor {
                want.iter_mut().for_each(|v| *v *= sc[0]);
            } else if *mode == ScaleMode::PerRow {
                for (v, &s) in want.iter_mut().zip(sc.iter()) {
                    *v *= s;
                }
            }
            assert_close(&format!("gemv_het_{:?}_t{t}", m.ty), &got[t * rows..(t + 1) * rows], &want, 1e-4);
        }
    }
}

#[test]
fn gemm_prefill_all_13_quants() {
    let c = ctx();
    let mut rng = Rng::new(202);
    let n_tok = 40usize; // non-multiple of 32

    for (qi, &ty) in ALL_QUANTS.iter().enumerate() {
        let cols = if matches!(ty, QuantType::NVFP4 | QuantType::IQ4NL | QuantType::Q8_0) {
            320usize.max(if ty == QuantType::NVFP4 { 1152 } else { 320 })
        } else {
            256usize
        };
        let rows = 41usize;
        let (wb, wf) = make_weight_bytes(ty, rows, cols, 900 + qi as u64);
        let xs = rng.vec(n_tok * cols, 0.5);
        let sc: Vec<f32> = (0..rows).map(|r| 0.7 + 0.015 * (r as f32)).collect();
        let softcap = if qi % 2 == 0 { 0.0f32 } else { 30.0f32 };
        let w_buf = c.upload(&wb);
        let sc_buf = c.upload(&sc);
        let x_buf = c.upload(&xs);
        let out_buf = c.zeros(n_tok * rows * 4);
        let mat = Ink2Mat {
            w: w_buf,
            ty,
            rows: rows as u32,
            cols: cols as u32,
            out: out_buf.clone(),
            out_stride: rows as u32,
            scale: Ink2ScaleView {
                view: Some(sc_buf),
                mode: ScaleMode::PerRow,
            },
        };

        c.run(|b| {
            c.q.gemm_prefill(
                b,
                &mat,
                &x_buf,
                cols as u32,
                n_tok as u32,
                softcap,
            )
        });

        let got: Vec<f32> = read(&out_buf, n_tok * rows);
        for t in 0..n_tok {
            let mut want = cpu_matvec(&wf, &xs[t * cols..(t + 1) * cols], rows, cols);
            for (v, &s) in want.iter_mut().zip(&sc) {
                let mut z = *v * s;
                if softcap != 0.0 {
                    z = (z / softcap).clamp(-40.0, 40.0).tanh() * softcap;
                }
                *v = z;
            }
            assert_close(&format!("gemm_{ty:?}_t{t}"), &got[t * rows..(t + 1) * rows], &want, 2e-3);
        }
    }
}

#[test]
fn embed_norm_and_lm_head() {
    let c = ctx();
    let mut rng = Rng::new(303);

    for ty in [QuantType::Q6K, QuantType::Q8_0] {
        let d = 256usize;
        let vocab = 16usize;
        let (wb, wf) = make_weight_bytes(ty, vocab, d, 31);
        let nw = rng.vec(d, 1.0);
        let tok_ids = [3u32, 0, 15, 7, 999]; // out-of-range clamps to 0
        let w_buf = c.upload(&wb);
        let nw_buf = c.upload(&nw);
        let ids_buf = c.upload(&tok_ids);
        let out_buf = c.zeros(tok_ids.len() * d * 4);
        c.run(|b| {
            c.q.embed_norm(
                b,
                ty,
                &w_buf,
                Some(&nw_buf),
                &ids_buf,
                &out_buf,
                tok_ids.len() as u32,
                d as u32,
                d as u32,
                vocab as u32,
                1e-6,
            )
        });
        let got: Vec<f32> = read(&out_buf, tok_ids.len() * d);
        for (ti, &tok) in tok_ids.iter().enumerate() {
            let id = if (tok as usize) < vocab { tok as usize } else { 0 };
            let want = cpu_rms_norm(&wf[id * d..(id + 1) * d], Some(&nw), 1e-6);
            assert_close(&format!("embed_{ty:?}_t{ti}"), &got[ti * d..(ti + 1) * d], &want, 1e-5);
        }
    }

    // LM head argmax & logits across T=1, T=4, T=20 with unpadded rows=77 & softcap=30
    let d = 256usize;
    let n_rows = 77usize;
    let (wb, wf) = make_weight_bytes(QuantType::Q5K, n_rows + 19, d, 42);
    let sc: Vec<f32> = (0..n_rows).map(|r| 0.6 + 0.02 * (r as f32)).collect();
    let w_buf = c.upload(&wb);
    let sc_buf = c.upload(&sc);
    let sv = Ink2ScaleView {
        view: Some(sc_buf),
        mode: ScaleMode::PerRow,
    };

    for &n_tok in &[1usize, 4, 20] {
        let xs = rng.vec(n_tok * d, 0.4);
        let x_buf = c.upload(&xs);
        let logits_buf = c.zeros(n_tok * n_rows * 4);
        let n_tg = n_rows.div_ceil(INK2_LM_ROWS_PER_TG as usize);
        let part_buf = c.zeros(n_tok * n_tg * 8);
        let tok_buf = c.zeros(n_tok * 4);

        c.run(|b| {
            c.q.lm_head_logits(
                b,
                QuantType::Q5K,
                &w_buf,
                &sv,
                &x_buf,
                &logits_buf,
                n_tok as u32,
                n_rows as u32,
                d as u32,
                d as u32,
                n_rows as u32,
                30.0,
            )?;
            c.q.lm_head_argmax(
                b,
                QuantType::Q5K,
                &w_buf,
                &sv,
                &x_buf,
                &part_buf,
                &tok_buf,
                n_tok as u32,
                n_rows as u32,
                d as u32,
                d as u32,
            )
        });
        let got_l: Vec<f32> = read(&logits_buf, n_tok * n_rows);
        let got_t: Vec<u32> = read(&tok_buf, n_tok);
        let tol = if n_tok > 16 { 2e-3 } else { 1e-4 };
        for t in 0..n_tok {
            let raw = cpu_matvec(&wf[..n_rows * d], &xs[t * d..(t + 1) * d], n_rows, d);
            let want_l: Vec<f32> = raw
                .iter()
                .zip(&sc)
                .map(|(&v, &s)| ((v * s) / 30.0).clamp(-40.0, 40.0).tanh() * 30.0)
                .collect();
            let want_t = raw
                .iter()
                .zip(&sc)
                .enumerate()
                .max_by(|a, b| (a.1 .0 * a.1 .1).total_cmp(&(b.1 .0 * b.1 .1)).then_with(|| b.0.cmp(&a.0)))
                .unwrap()
                .0 as u32;
            assert_eq!(got_t[t], want_t, "lm_argmax n_tok={n_tok} t={t}");
            assert_close(&format!("lm_logits_T{n_tok}_t{t}"), &got_l[t * n_rows..(t + 1) * n_rows], &want_l, tol);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_moe(
    n_tok: usize,
    d: usize,
    ff: usize,
    top_k: usize,
    gu_w: &[f32],
    gu_sc: &[f32],
    dn_w: &[f32],
    dn_sc: &[f32],
    xs: &[f32],
    exp_ids: &[u32],
    exp_wts: &[f32],
    situ_beta: f32,
    situ_lin_beta: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; n_tok * d];
    for t in 0..n_tok {
        let xt = &xs[t * d..(t + 1) * d];
        for k in 0..top_k {
            let e = exp_ids[t * top_k + k] as usize;
            let wt = exp_wts[t * top_k + k];
            let ge = &gu_w[e * 2 * ff * d..];
            let gs = &gu_sc[e * 2 * ff..];
            let mut inter = vec![0.0f32; ff];
            for j in 0..ff {
                let mut sg = 0.0f64;
                let mut su = 0.0f64;
                for c in 0..d {
                    sg += (ge[j * d + c] as f64) * (xt[c] as f64);
                    su += (ge[(ff + j) * d + c] as f64) * (xt[c] as f64);
                }
                let gv = (sg as f32) * gs[j];
                let uv = (su as f32) * gs[ff + j];
                let a = (gv / situ_beta).clamp(-40.0, 40.0).tanh() * situ_beta * (1.0 / (1.0 + (-gv).exp()));
                let ua = if situ_lin_beta > 0.0 {
                    (uv / situ_lin_beta).clamp(-40.0, 40.0).tanh() * situ_lin_beta
                } else {
                    uv
                };
                inter[j] = a * ua;
            }
            let de = &dn_w[e * d * ff..];
            let ds = &dn_sc[e * d..];
            for i in 0..d {
                let mut sd = 0.0f64;
                for j in 0..ff {
                    sd += (de[i * ff + j] as f64) * (inter[j] as f64);
                }
                out[t * d + i] += ((sd as f32) * ds[i]) * wt;
            }
        }
    }
    out
}

#[test]
fn router_and_moe_decode_and_prefill() {
    let c = ctx();
    let mut rng = Rng::new(404);

    // 1. Router selection (F32 & BF16, bias, expert_weights_scale)
    let d_r = 256usize;
    let n_exp = 32usize;
    let top_k = 4usize;
    let n_tok_r = 4usize;
    let router_raw: Vec<f32> = (0..(n_exp * d_r))
        .map(|i| bf16::from_f32(((i % 37) as f32 - 18.0) * 0.03).to_f32())
        .collect();
    let mut router_f32_bytes = Vec::with_capacity(router_raw.len() * 4);
    for &v in &router_raw {
        router_f32_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut router_bf16_bytes = vec![0u8; router_raw.len() * 2];
    pack_inkling2_bf16_mat(&router_f32_bytes, n_exp, d_r, false, &mut router_bf16_bytes);
    let bias = rng.vec(n_exp, 0.25);
    let x_r = rng.vec(n_tok_r * d_r, 0.5);
    let w_scale = 2.5f32;
    let x_r_buf = c.upload(&x_r);
    let bias_buf = c.upload(&bias);

    for (rty, rbytes) in [(QuantType::F32, router_f32_bytes), (QuantType::BF16, router_bf16_bytes)] {
        let rb = c.upload(&rbytes);
        let ids_buf = c.zeros(n_tok_r * top_k * 4);
        let wts_buf = c.zeros(n_tok_r * top_k * 4);
        c.run(|b| {
            c.q.router_select(
                b,
                rty,
                &rb,
                Some(&bias_buf),
                &x_r_buf,
                &ids_buf,
                &wts_buf,
                n_tok_r as u32,
                d_r as u32,
                n_exp as u32,
                top_k as u32,
                d_r as u32,
                w_scale,
                1e-20,
            )
        });
        let got_ids: Vec<u32> = read(&ids_buf, n_tok_r * top_k);
        let got_wts: Vec<f32> = read(&wts_buf, n_tok_r * top_k);
        for t in 0..n_tok_r {
            let logits = cpu_matvec(&router_raw, &x_r[t * d_r..(t + 1) * d_r], n_exp, d_r);
            let probs: Vec<f32> = logits.iter().map(|&l| 1.0 / (1.0 + (-l).exp())).collect();
            let mut ranked: Vec<(usize, f32)> = probs.iter().zip(&bias).map(|(&p, &bi)| p + bi).enumerate().collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let sel: Vec<usize> = ranked[..top_k].iter().map(|&(e, _)| e).collect();
            let sum: f32 = sel.iter().map(|&e| probs[e]).sum();
            let want_wts: Vec<f32> = sel.iter().map(|&e| (probs[e] / (sum + 1e-20)) * w_scale).collect();
            let got_sel: Vec<usize> = got_ids[t * top_k..(t + 1) * top_k].iter().map(|&x| x as usize).collect();
            assert_eq!(got_sel, sel, "router {rty:?} ids t={t}");
            assert_close(&format!("router_{rty:?}_wts_t{t}"), &got_wts[t * top_k..(t + 1) * top_k], &want_wts, 1e-5);
        }
    }

    // 2. MoE decode (T=1 vs T=4 bitwise) and prefill (T=32, hitting both gv & mm) for raw & packed
    struct MoeCase {
        name: &'static str,
        gu_ty: QuantType,
        dn_ty: QuantType,
        packed: bool,
        d: usize,
        ff: usize,
    }
    let cases = [
        MoeCase { name: "raw_iq2xxs_nvfp4", gu_ty: QuantType::IQ2XXS, dn_ty: QuantType::NVFP4, packed: false, d: 256, ff: 64 },
        MoeCase { name: "packed_iq2xxs_nvfp4", gu_ty: QuantType::IQ2XXS, dn_ty: QuantType::NVFP4, packed: true, d: 256, ff: 1152 },
        MoeCase { name: "packed_iq2xs_iq4nl", gu_ty: QuantType::IQ2XS, dn_ty: QuantType::IQ4NL, packed: true, d: 256, ff: 1152 },
        MoeCase { name: "packed_iq2s_iq4nl", gu_ty: QuantType::IQ2S, dn_ty: QuantType::IQ4NL, packed: true, d: 256, ff: 64 },
        MoeCase { name: "packed_iq3xxs_nvfp4", gu_ty: QuantType::IQ3XXS, dn_ty: QuantType::NVFP4, packed: true, d: 256, ff: 64 },
        // Inkling 2 Mini shapes: d = 2304 makes the down kernel's K split 1.
        MoeCase { name: "packed_iq2xxs_nvfp4_ks1", gu_ty: QuantType::IQ2XXS, dn_ty: QuantType::NVFP4, packed: true, d: 2304, ff: 1152 },
        MoeCase { name: "packed_iq2xs_iq4nl_ks1", gu_ty: QuantType::IQ2XS, dn_ty: QuantType::IQ4NL, packed: true, d: 2304, ff: 1152 },
    ];
    let ne = 6usize;
    let tk = 2usize;
    let situ_beta = 3.0f32;
    let situ_lin_beta = 2.0f32;

    for (ci, mc) in cases.iter().enumerate() {
        let (gu_raw, gu_f) = make_weight_bytes(mc.gu_ty, ne * 2 * mc.ff, mc.d, 700 + ci as u64);
        let (dn_raw, dn_f) = make_weight_bytes(mc.dn_ty, ne * mc.d, mc.ff, 800 + ci as u64);
        let gu_norm = gu_f.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        let dn_norm = dn_f.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        let gu_sc: Vec<f32> = (0..(ne * 2 * mc.ff))
            .map(|i| (0.75 + 0.001 * ((i % 29) as f32)) / gu_norm)
            .collect();
        let dn_sc: Vec<f32> = (0..(ne * mc.d))
            .map(|i| (0.85 + 0.002 * ((i % 23) as f32)) / dn_norm)
            .collect();

        let (gu_bytes, gu_stride, gu_dplane) = if mc.packed {
            let (dp, _, es) = inkling2_moe_gate_up_layout(to_ggml(mc.gu_ty), mc.d, mc.ff).unwrap();
            let mut buf = vec![0u8; ne * es];
            let rb = mc.gu_ty.row_bytes(mc.d);
            let half_b = mc.ff * rb;
            for e in 0..ne {
                pack_inkling2_moe_gate_up_expert(
                    to_ggml(mc.gu_ty),
                    &gu_raw[e * 2 * half_b..e * 2 * half_b + half_b],
                    &gu_raw[e * 2 * half_b + half_b..(e + 1) * 2 * half_b],
                    mc.ff,
                    mc.d,
                    dp,
                    &mut buf[e * es..(e + 1) * es],
                );
            }
            (buf, es as u32, dp as u32)
        } else {
            (gu_raw, 0, 0)
        };

        let (dn_bytes, dn_stride, dn_dplane) = if mc.packed {
            let rb = mc.dn_ty.row_bytes(mc.ff);
            let mat_b = mc.d * rb;
            if mc.dn_ty == QuantType::NVFP4 {
                let (dp, es) = inkling2_moe_down_nvfp4_layout(mc.d, mc.ff).unwrap();
                let mut buf = vec![0u8; ne * es];
                for e in 0..ne {
                    pack_inkling2_moe_down_nvfp4_expert(&dn_raw[e * mat_b..(e + 1) * mat_b], mc.d, mc.ff, dp, &mut buf[e * es..(e + 1) * es]);
                }
                (buf, es as u32, dp as u32)
            } else {
                let (dp, es) = inkling2_moe_down_iq4nl_layout(mc.d, mc.ff).unwrap();
                let mut buf = vec![0u8; ne * es];
                for e in 0..ne {
                    pack_inkling2_moe_down_iq4nl_expert(&dn_raw[e * mat_b..(e + 1) * mat_b], mc.d, mc.ff, dp, &mut buf[e * es..(e + 1) * es]);
                }
                (buf, es as u32, dp as u32)
            }
        } else {
            (dn_raw, 0, 0)
        };

        let gu_buf = c.upload(&gu_bytes);
        let dn_buf = c.upload(&dn_bytes);
        let gu_sc_v = Ink2ScaleView { view: Some(c.upload(&gu_sc)), mode: ScaleMode::PerRowExpert };
        let dn_sc_v = Ink2ScaleView { view: Some(c.upload(&dn_sc)), mode: ScaleMode::PerRowExpert };

        // Decode T=4 vs T=1 bitwise & CPU parity
        let nt_dec = 4usize;
        let xs_dec = rng.vec(nt_dec * mc.d, 0.4);
        let ids_dec = [0u32, 1, 2, 1, 0, 3, 5, 1];
        let wts_dec = [0.6f32, 0.4, 0.7, 0.3, 0.55, 0.45, 0.8, 0.2];
        let x_buf = c.upload(&xs_dec);
        let ids_buf = c.upload(&ids_dec);
        let wts_buf = c.upload(&wts_dec);
        let plan_buf = c.zeros(INK2_MOE_PLAN_BYTES);
        let inter_buf = c.zeros(nt_dec * tk * mc.ff * 4);
        let part_buf = c.zeros(nt_dec * tk * mc.d * 4);
        let out_dec = c.zeros(nt_dec * mc.d * 4);

        c.run(|b| {
            c.q.moe_plan(b, &ids_buf, &wts_buf, &plan_buf, nt_dec as u32, ne as u32, tk as u32, mc.ff as u32, mc.d as u32, mc.gu_ty, mc.dn_ty, false)?;
            b.memory_barrier_buffers();
            c.q.moe_gate_up(b, mc.gu_ty, mc.packed, &gu_buf, &gu_sc_v, &x_buf, &plan_buf, &inter_buf, nt_dec as u32, mc.d as u32, mc.ff as u32, tk as u32, mc.d as u32, gu_stride, gu_dplane, situ_beta, situ_lin_beta)?;
            b.memory_barrier_buffers();
            c.q.moe_down(b, mc.dn_ty, mc.packed, &dn_buf, &dn_sc_v, &inter_buf, &plan_buf, &part_buf, nt_dec as u32, mc.d as u32, mc.ff as u32, tk as u32, dn_stride, dn_dplane)?;
            b.memory_barrier_buffers();
            c.q.moe_combine(b, &part_buf, &wts_buf, &out_dec, nt_dec as u32, mc.d as u32, tk as u32, mc.d as u32)
        });
        let got_dec: Vec<f32> = read(&out_dec, nt_dec * mc.d);
        let want_dec = cpu_moe(nt_dec, mc.d, mc.ff, tk, &gu_f, &gu_sc, &dn_f, &dn_sc, &xs_dec, &ids_dec, &wts_dec, situ_beta, situ_lin_beta);
        assert_close(&format!("moe_dec_{}", mc.name), &got_dec, &want_dec, 1e-4);

        // Single token 0 bitwise check vs token 0 of T=4
        let out_1 = c.zeros(mc.d * 4);
        let x_1 = c.upload(&xs_dec[..mc.d]);
        let ids_1 = c.upload(&ids_dec[..tk]);
        let wts_1 = c.upload(&wts_dec[..tk]);
        c.run(|b| {
            c.q.moe_plan(b, &ids_1, &wts_1, &plan_buf, 1, ne as u32, tk as u32, mc.ff as u32, mc.d as u32, mc.gu_ty, mc.dn_ty, false)?;
            b.memory_barrier_buffers();
            c.q.moe_gate_up(b, mc.gu_ty, mc.packed, &gu_buf, &gu_sc_v, &x_1, &plan_buf, &inter_buf, 1, mc.d as u32, mc.ff as u32, tk as u32, mc.d as u32, gu_stride, gu_dplane, situ_beta, situ_lin_beta)?;
            b.memory_barrier_buffers();
            c.q.moe_down(b, mc.dn_ty, mc.packed, &dn_buf, &dn_sc_v, &inter_buf, &plan_buf, &part_buf, 1, mc.d as u32, mc.ff as u32, tk as u32, dn_stride, dn_dplane)?;
            b.memory_barrier_buffers();
            c.q.moe_combine(b, &part_buf, &wts_1, &out_1, 1, mc.d as u32, tk as u32, mc.d as u32)
        });
        assert_bits_eq(&format!("moe_dec_bitwise_{}", mc.name), &got_dec[..mc.d], &read::<f32>(&out_1, mc.d));

        // Prefill T=32 with gv_max=4 so some experts hit gv and expert 0/1 hit mm tiles
        let nt_pf = 32usize;
        let xs_pf = rng.vec(nt_pf * mc.d, 0.35);
        let mut ids_pf = Vec::with_capacity(nt_pf * tk);
        let mut wts_pf = Vec::with_capacity(nt_pf * tk);
        for t in 0..nt_pf {
            if t < 2 {
                ids_pf.extend_from_slice(&[2, 3]);
            } else {
                ids_pf.extend_from_slice(&[(t % 2) as u32, ((t + 1) % 2) as u32]);
            }
            wts_pf.extend_from_slice(&[0.65, 0.35]);
        }
        let max_tiles = nt_pf * tk + 16;
        let x_pf_buf = c.upload(&xs_pf);
        let ids_pf_buf = c.upload(&ids_pf);
        let wts_pf_buf = c.upload(&wts_pf);
        let pf_plan = c.zeros(INK2_MOE_PREFILL_PLAN_BYTES);
        let pair_tok = c.zeros(nt_pf * tk * 4);
        let pair_kslot = c.zeros(nt_pf * tk * 4);
        let mm_tiles = c.zeros(max_tiles * INK2_MOE_TILE_BYTES);
        let pf_inter = c.zeros(nt_pf * tk * mc.ff * 4);
        let pf_part = c.zeros(nt_pf * tk * mc.d * 4);
        let out_pf = c.zeros(nt_pf * mc.d * 4);

        c.run(|b| {
            c.q.moe_plan_prefill(
                b, &ids_pf_buf, &pf_plan, &pair_tok, &pair_kslot, &mm_tiles,
                nt_pf as u32, ne as u32, tk as u32, mc.ff as u32, mc.d as u32,
                mc.gu_ty, mc.dn_ty, 4, max_tiles as u32,
            )?;
            b.memory_barrier_buffers();
            c.q.moe_prefill(
                b, mc.gu_ty, mc.packed, &gu_buf, &gu_sc_v, gu_stride, gu_dplane,
                mc.dn_ty, mc.packed, &dn_buf, &dn_sc_v, dn_stride, dn_dplane,
                &x_pf_buf, &pf_plan, &pair_tok, &pair_kslot, &mm_tiles,
                &pf_inter, &pf_part, &wts_pf_buf, &out_pf,
                nt_pf as u32, mc.d as u32, mc.ff as u32, tk as u32, mc.d as u32, mc.d as u32,
                situ_beta, situ_lin_beta,
            )
        });
        let got_pf: Vec<f32> = read(&out_pf, nt_pf * mc.d);
        let want_pf = cpu_moe(nt_pf, mc.d, mc.ff, tk, &gu_f, &gu_sc, &dn_f, &dn_sc, &xs_pf, &ids_pf, &wts_pf, situ_beta, situ_lin_beta);
        assert_close(&format!("moe_pf_{}", mc.name), &got_pf, &want_pf, 2e-3);
    }
}

#[test]
fn ops_mix_ctrl_conv() {
    let c = ctx();
    let mut rng = Rng::new(505);

    // 1. ink2_mix (n_blocks = 0, 1, 5; n_queries = 1, 3; n_tok = 1, 4)
    let d = 128usize;
    let max_blocks = 5usize;
    let block_slot_bytes = 4 * d * 4;
    let blocks_data = rng.vec(max_blocks * 4 * d, 0.5);
    let arena = c.upload(&blocks_data);
    let cur = rng.vec(4 * d, 0.5);
    let cur_buf = c.upload(&cur);

    for n_blocks in [0usize, 1, 5] {
        for n_q in [1usize, 3] {
            for n_tok in [1usize, 4] {
                let queries = rng.vec(n_q * d, 0.4);
                let q_buf = c.upload(&queries);
                let out_buf = c.zeros(n_q * n_tok * d * 4);
                // Newest first byte offsets in arena: block (n_blocks-1-k)
                let offs: Vec<u32> = (0..n_blocks).map(|k| ((n_blocks - 1 - k) * block_slot_bytes) as u32).collect();
                c.run(|b| {
                    c.ops.mix(
                        b, &arena, &offs, &cur_buf, &q_buf, &out_buf,
                        n_tok as u32, d as u32, n_q as u32, d as u32, d as u32, d as u32, (n_tok * d) as u32,
                    )
                });
                let got: Vec<f32> = read(&out_buf, n_q * n_tok * d);
                let scale = 1.0 / (d as f32).sqrt();
                for t in 0..n_tok {
                    let cur_n = cpu_rms_norm(&cur[t * d..(t + 1) * d], None, 1e-6);
                    let mut states: Vec<&[f32]> = Vec::new();
                    for &off in &offs {
                        let start = (off as usize) / 4 + t * d;
                        states.push(&blocks_data[start..start + d]);
                    }
                    states.push(&cur_n);
                    for qi in 0..n_q {
                        let qv = &queries[qi * d..(qi + 1) * d];
                        let mut scores: Vec<f32> = states
                            .iter()
                            .map(|st| st.iter().zip(qv).map(|(&a, &b)| a * b).sum::<f32>() * scale)
                            .collect();
                        softmax_inplace(&mut scores);
                        let mut want = vec![0.0f32; d];
                        for (&p, st) in scores.iter().zip(states.iter()) {
                            for i in 0..d {
                                want[i] += p * st[i];
                            }
                        }
                        assert_close(
                            &format!("mix_b{n_blocks}_q{n_q}_t{t}_qi{qi}"),
                            &got[qi * n_tok * d + t * d..qi * n_tok * d + (t + 1) * d],
                            &want,
                            1e-5,
                        );
                    }
                }
            }
        }
    }

    // 2. loop_ctrl_down + loop_ctrl_apply_norm (BF16 transposed vs F32 non-transposed, 1 and 3 ctrls, T=1 vs T=4) + ctrl_concat_rms
    let d_ctrl = 256usize;
    let rank = 16usize;
    let eps = 1e-6f32;
    for &(ty, transposed, n_ctrls, norm_stride) in &[
        (QuantType::BF16, true, 3usize, d_ctrl),
        (QuantType::F32, false, 1usize, 0usize),
    ] {
        let mut cd_vecs = Vec::new();
        let mut cg_vecs = Vec::new();
        let mut cf_vecs = Vec::new();
        let mut cd_bufs = Vec::new();
        let mut cg_bufs = Vec::new();
        let mut cf_bufs = Vec::new();
        for ci in 0..n_ctrls {
            let (cd_raw, cd_f) = make_weight_bytes(ty, rank, 2 * d_ctrl, 600 + ci as u64);
            let (_, cg_f) = make_weight_bytes(ty, d_ctrl, rank, 620 + ci as u64);
            let (_, cf_f) = make_weight_bytes(ty, d_ctrl, rank, 640 + ci as u64);
            let cg_bytes = if ty == QuantType::BF16 {
                let mut fbytes = Vec::with_capacity(cg_f.len() * 4);
                for &v in &cg_f { fbytes.extend_from_slice(&v.to_le_bytes()); }
                let mut out = vec![0u8; cg_f.len() * 2];
                pack_inkling2_bf16_mat(&fbytes, d_ctrl, rank, transposed, &mut out);
                out
            } else {
                let mut fbytes = Vec::with_capacity(cg_f.len() * 4);
                for &v in &cg_f { fbytes.extend_from_slice(&v.to_le_bytes()); }
                fbytes
            };
            let cf_bytes = if ty == QuantType::BF16 {
                let mut fbytes = Vec::with_capacity(cf_f.len() * 4);
                for &v in &cf_f { fbytes.extend_from_slice(&v.to_le_bytes()); }
                let mut out = vec![0u8; cf_f.len() * 2];
                pack_inkling2_bf16_mat(&fbytes, d_ctrl, rank, transposed, &mut out);
                out
            } else {
                let mut fbytes = Vec::with_capacity(cf_f.len() * 4);
                for &v in &cf_f { fbytes.extend_from_slice(&v.to_le_bytes()); }
                fbytes
            };
            cd_vecs.push(cd_f);
            cg_vecs.push(cg_f);
            cf_vecs.push(cf_f);
            cd_bufs.push(c.upload(&cd_raw));
            cg_bufs.push(c.upload(&cg_bytes));
            cf_bufs.push(c.upload(&cf_bytes));
        }
        let cd_refs: Vec<&BufferView> = cd_bufs.iter().collect();
        let cg_refs: Vec<&BufferView> = cg_bufs.iter().collect();
        let cf_refs: Vec<&BufferView> = cf_bufs.iter().collect();

        let n_tok = 4usize;
        let cur_in = rng.vec(n_ctrls * n_tok * d_ctrl, 0.5);
        let msg_in = rng.vec(n_ctrls * n_tok * d_ctrl, 0.5);
        let nw = rng.vec(n_ctrls.max(1) * d_ctrl, 1.0);
        let cur_b = c.upload(&cur_in);
        let msg_b = c.upload(&msg_in);
        let nw_b = c.upload(&nw);
        let inv_b = c.zeros(n_ctrls * n_tok * 8);
        let g_b = c.zeros(n_ctrls * n_tok * rank * 4);
        let out_b = c.zeros(n_ctrls * n_tok * d_ctrl * 4);

        let cur_c = (n_tok * d_ctrl) as u32;
        let g_c = (n_tok * rank) as u32;
        c.run(|b| {
            c.ops.loop_ctrl_down(
                b, ty, &cd_refs, &cur_b, &msg_b, &inv_b, &g_b,
                n_tok as u32, d_ctrl as u32, rank as u32,
                cur_c, d_ctrl as u32, cur_c, d_ctrl as u32, g_c, rank as u32,
            )?;
            b.memory_barrier_buffers();
            c.ops.loop_ctrl_apply_norm(
                b, ty, &cg_refs, &cf_refs, transposed,
                &cur_b, &msg_b, &g_b, Some(&nw_b), &out_b,
                n_tok as u32, d_ctrl as u32, rank as u32,
                cur_c, d_ctrl as u32, cur_c, d_ctrl as u32, g_c, rank as u32,
                cur_c, d_ctrl as u32, norm_stride as u32, eps,
            )
        });
        let got: Vec<f32> = read(&out_b, n_ctrls * n_tok * d_ctrl);

        for ci in 0..n_ctrls {
            for t in 0..n_tok {
                let off = ci * n_tok * d_ctrl + t * d_ctrl;
                let xc = &cur_in[off..off + d_ctrl];
                let xm = &msg_in[off..off + d_ctrl];
                let mut cat = cpu_rms_norm(xc, None, 1e-6);
                cat.extend_from_slice(&cpu_rms_norm(xm, None, 1e-6));
                let g = cpu_matvec(&cd_vecs[ci], &cat, rank, 2 * d_ctrl);
                let gain = cpu_matvec(&cg_vecs[ci], &g, d_ctrl, rank);
                let forget = cpu_matvec(&cf_vecs[ci], &g, d_ctrl, rank);
                let val: Vec<f32> = (0..d_ctrl)
                    .map(|i| (xc[i] - forget[i].tanh() * xc[i]) + gain[i].tanh() * xm[i])
                    .collect();
                let nws = if norm_stride == 0 { &nw[..d_ctrl] } else { &nw[ci * norm_stride..ci * norm_stride + d_ctrl] };
                let want = cpu_rms_norm(&val, Some(nws), eps);
                assert_close(&format!("ctrl_{ty:?}_c{ci}_t{t}"), &got[off..off + d_ctrl], &want, 1e-4);
            }
        }
    }

    // ctrl_concat_rms at T=32
    let cur_cc = rng.vec(32 * d_ctrl, 0.5);
    let msg_cc = rng.vec(32 * d_ctrl, 0.5);
    let cur_cc_b = c.upload(&cur_cc);
    let msg_cc_b = c.upload(&msg_cc);
    let cc_out = c.zeros(32 * 2 * d_ctrl * 4);
    c.run(|b| {
        c.ops.ctrl_concat_rms(b, &cur_cc_b, &msg_cc_b, &cc_out, 32, d_ctrl as u32, d_ctrl as u32, d_ctrl as u32, (2 * d_ctrl) as u32)
    });
    let got_cc: Vec<f32> = read(&cc_out, 32 * 2 * d_ctrl);
    for t in 0..32 {
        let mut want = cpu_rms_norm(&cur_cc[t * d_ctrl..(t + 1) * d_ctrl], None, 1e-6);
        want.extend_from_slice(&cpu_rms_norm(&msg_cc[t * d_ctrl..(t + 1) * d_ctrl], None, 1e-6));
        assert_close(&format!("concat_rms_t{t}"), &got_cc[t * 2 * d_ctrl..(t + 1) * 2 * d_ctrl], &want, 1e-5);
    }

    // 3. short_conv_resid: OutOnly, AddResid, StartsBlock across T=1 (step-by-step) vs T=4 vs T=40 (triggers hist_update), plus use_pos_arr batch
    let conv_k = 4usize;
    let hist_rows = 8usize;
    let dim_c = 128usize;
    let conv_w = rng.vec(dim_c * conv_k, 0.3);
    let cw_buf = c.upload(&conv_w);
    let conv_scale = 1.0f32 / (conv_k as f32 + 1.0).sqrt();

    let n_long = 40usize;
    let x_seq = rng.vec(n_long * dim_c, 0.4);
    let res_seq = rng.vec(n_long * dim_c, 0.4);

    for mode in [ConvMode::OutOnly, ConvMode::AddResid, ConvMode::StartsBlock] {
        // CPU sequential step reference
        let mut hist_cpu = vec![0.0f32; dim_c * (conv_k - 1)];
        let mut want_out = Vec::with_capacity(n_long * dim_c);
        let mut want_blk = Vec::with_capacity(n_long * dim_c);
        for t in 0..n_long {
            let xt = &x_seq[t * dim_c..(t + 1) * dim_c];
            let rt = &res_seq[t * dim_c..(t + 1) * dim_c];
            for ch in 0..dim_c {
                let st = &mut hist_cpu[ch * (conv_k - 1)..(ch + 1) * (conv_k - 1)];
                let wc = &conv_w[ch * conv_k..(ch + 1) * conv_k];
                let mut sum = 0.0f32;
                for i in 0..conv_k - 1 {
                    sum += st[i] * wc[i];
                }
                sum += xt[ch] * wc[conv_k - 1];
                let cv = (xt[ch] + sum) * conv_scale;
                want_out.push(if mode == ConvMode::AddResid { rt[ch] + cv } else { cv });
                st.copy_within(1.., 0);
                st[conv_k - 2] = xt[ch];
            }
            if mode == ConvMode::StartsBlock {
                want_blk.extend_from_slice(&cpu_rms_norm(rt, None, 1e-6));
            }
        }

        // GPU T=40 (triggers hist_update)
        let hist_gpu = c.zeros(hist_rows * dim_c * 4);
        let out_gpu = c.zeros(n_long * dim_c * 4);
        let blk_gpu = c.zeros(n_long * dim_c * 4);
        let x_b = c.upload(&x_seq);
        let r_b = c.upload(&res_seq);
        c.run(|b| {
            c.ops.short_conv_resid(
                b, &x_b, &cw_buf, Some(&r_b), &hist_gpu, &out_gpu, Some(&blk_gpu), None,
                n_long as u32, dim_c as u32, conv_k as u32, hist_rows as u32, dim_c as u32, 0,
                0, dim_c as u32, dim_c as u32, dim_c as u32, dim_c as u32, conv_scale, mode,
            )
        });
        assert_close(&format!("conv_{mode:?}_T40_out"), &read::<f32>(&out_gpu, n_long * dim_c), &want_out, 1e-5);
        if mode == ConvMode::StartsBlock {
            assert_close(&format!("conv_{mode:?}_T40_blk"), &read::<f32>(&blk_gpu, n_long * dim_c), &want_blk, 1e-5);
        }

        // Follow-up T=4 verifying ring history preserved after hist_update
        let x4 = rng.vec(4 * dim_c, 0.4);
        let r4 = rng.vec(4 * dim_c, 0.4);
        let mut want4 = Vec::with_capacity(4 * dim_c);
        for t in 0..4 {
            let xt = &x4[t * dim_c..(t + 1) * dim_c];
            let rt = &r4[t * dim_c..(t + 1) * dim_c];
            for ch in 0..dim_c {
                let st = &mut hist_cpu[ch * (conv_k - 1)..(ch + 1) * (conv_k - 1)];
                let wc = &conv_w[ch * conv_k..(ch + 1) * conv_k];
                let mut sum = 0.0f32;
                for i in 0..conv_k - 1 {
                    sum += st[i] * wc[i];
                }
                sum += xt[ch] * wc[conv_k - 1];
                let cv = (xt[ch] + sum) * conv_scale;
                want4.push(if mode == ConvMode::AddResid { rt[ch] + cv } else { cv });
                st.copy_within(1.., 0);
                st[conv_k - 2] = xt[ch];
            }
        }
        let x4_b = c.upload(&x4);
        let r4_b = c.upload(&r4);
        let out4_b = c.zeros(4 * dim_c * 4);
        c.run(|b| {
            c.ops.short_conv_resid(
                b, &x4_b, &cw_buf, Some(&r4_b), &hist_gpu, &out4_b, Some(&blk_gpu), None,
                4, dim_c as u32, conv_k as u32, hist_rows as u32, dim_c as u32, 0,
                n_long as u32, dim_c as u32, dim_c as u32, dim_c as u32, dim_c as u32, conv_scale, mode,
            )
        });
        assert_close(&format!("conv_{mode:?}_followup_T4"), &read::<f32>(&out4_b, 4 * dim_c), &want4, 1e-5);
    }

    // Batched use_pos_arr test: 2 independent slots in hist
    let h2 = c.zeros(2 * hist_rows * dim_c * 4);
    let pos_arr = c.upload(&[0u32, 0, 0, hist_rows as u32]);
    let xb = c.upload(&x_seq[..2 * dim_c]);
    let rb = c.upload(&res_seq[..2 * dim_c]);
    let ob = c.zeros(2 * dim_c * 4);
    c.run(|b| {
        c.ops.short_conv_resid(
            b, &xb, &cw_buf, Some(&rb), &h2, &ob, None, Some(&pos_arr),
            2, dim_c as u32, conv_k as u32, hist_rows as u32, dim_c as u32, 0,
            0, dim_c as u32, dim_c as u32, dim_c as u32, 0, conv_scale, ConvMode::OutOnly,
        )
    });
    let mut want_pos0 = Vec::with_capacity(2 * dim_c);
    for t in 0..2 {
        for ch in 0..dim_c {
            want_pos0.push(x_seq[t * dim_c + ch] * (1.0 + conv_w[ch * conv_k + conv_k - 1]) * conv_scale);
        }
    }
    assert_close("conv_batch_pos_arr", &read::<f32>(&ob, 2 * dim_c), &want_pos0, 1e-5);
}

#[test]
fn ops_attn_prep_decode_prefill() {
    let c = ctx();
    let mut rng = Rng::new(606);

    let nh = 8usize;
    let n_kv = 2usize;
    let hd = 64usize;
    let kv_dim = n_kv * hd;
    let rel_dim = 16usize;
    let conv_k = 4usize;
    let swa = 32usize;
    let rel_extent = 64usize;
    let kv_cap = 256usize;
    let hist_rows = 8usize;
    let hist_stride = 2 * kv_dim;
    let n_tok = 40usize;

    for is_swa in [true, false] {
        let q = rng.vec(n_tok * nh * hd, 0.35);
        let r = rng.vec(n_tok * nh * rel_dim, 0.35);
        let k_raw = rng.vec(n_tok * kv_dim, 0.35);
        let v_raw = rng.vec(n_tok * kv_dim, 0.35);
        let k_conv = rng.vec(kv_dim * conv_k, 0.25);
        let v_conv = rng.vec(kv_dim * conv_k, 0.25);
        let k_dyn = if is_swa { None } else { Some(rng.vec(n_tok * n_kv * conv_k, 0.2)) };
        let v_dyn = if is_swa { None } else { Some(rng.vec(n_tok * n_kv * conv_k, 0.2)) };
        let q_clip_w = rng.vec(nh * hd, 1.0);
        let r_clip_w = rng.vec(nh * rel_dim, 1.0);
        let sinks = rng.vec(n_tok * nh, 0.2);
        let gate = rng.vec(n_tok * nh * hd, 0.5);
        let rel_bias = rng.vec(rel_extent * rel_dim, 0.2);
        let conv_scale = 1.0f32 / (if is_swa { conv_k + 1 } else { 2 * conv_k + 1 } as f32).sqrt();

        // Prefill path on full T=40
        let q_pf = c.upload(&q);
        let r_pf = c.upload(&r);
        let kr_b = c.upload(&k_raw);
        let vr_b = c.upload(&v_raw);
        let kc_b = c.upload(&k_conv);
        let vc_b = c.upload(&v_conv);
        let kd_b = k_dyn.as_ref().map(|v| c.upload(v));
        let vd_b = v_dyn.as_ref().map(|v| c.upload(v));
        let qc_b = c.upload(&q_clip_w);
        let rc_b = c.upload(&r_clip_w);
        let sk_b = c.upload(&sinks);
        let gt_b = c.upload(&gate);
        let rb_b = c.upload(&rel_bias);
        let hist_pf = c.zeros(hist_rows * hist_stride * 4);
        let kvk_pf = c.zeros(kv_cap * kv_dim * 2);
        let kvv_pf = c.zeros(kv_cap * kv_dim * 2);
        let out_pf = c.zeros(n_tok * nh * hd * 4);

        c.run(|b| {
            c.ops.attn_prep(
                b, &q_pf, &r_pf, &kr_b, &vr_b, &kc_b, &vc_b,
                kd_b.as_ref(), vd_b.as_ref(), &qc_b, &rc_b, &hist_pf, &kvk_pf, &kvv_pf, None,
                n_tok as u32, nh as u32, n_kv as u32, hd as u32, rel_dim as u32, conv_k as u32,
                hist_rows as u32, hist_stride as u32, 0, kv_dim as u32, kv_cap as u32,
                (nh * hd) as u32, (nh * rel_dim) as u32, kv_dim as u32, kv_dim as u32,
                (n_kv * conv_k) as u32, 0, is_swa, 2.0, 1.0, 1e-6, conv_scale, 4, 0.1,
            )?;
            b.memory_barrier_buffers();
            c.ops.attn_prefill(
                b, &q_pf, &r_pf, &sk_b, &gt_b, &rb_b, &kvk_pf, &kvv_pf, &out_pf,
                n_tok as u32, nh as u32, n_kv as u32, hd as u32, rel_dim as u32,
                rel_extent as u32, swa as u32, kv_cap as u32,
                (nh * hd) as u32, (nh * rel_dim) as u32, nh as u32, (nh * hd) as u32, (nh * hd) as u32,
                0, is_swa,
            )
        });
        let got_pf: Vec<f32> = read(&out_pf, n_tok * nh * hd);

        // Token-by-token decode path for exact comparison
        let q_dec = c.upload(&q);
        let r_dec = c.upload(&r);
        let hist_dec = c.zeros(hist_rows * hist_stride * 4);
        let kvk_dec = c.zeros(kv_cap * kv_dim * 2);
        let kvv_dec = c.zeros(kv_cap * kv_dim * 2);
        let part_dec = c.zeros(ink2_attn_partial_floats(1, 2, nh, hd) * 4);
        let mut got_dec_seq = Vec::with_capacity(n_tok * nh * hd);

        for pos in 0..n_tok {
            let qv = c.upload(&q[pos * nh * hd..(pos + 1) * nh * hd]);
            let rv = c.upload(&r[pos * nh * rel_dim..(pos + 1) * nh * rel_dim]);
            let kv = c.upload(&k_raw[pos * kv_dim..(pos + 1) * kv_dim]);
            let vv = c.upload(&v_raw[pos * kv_dim..(pos + 1) * kv_dim]);
            let kdv = k_dyn.as_ref().map(|d| c.upload(&d[pos * n_kv * conv_k..(pos + 1) * n_kv * conv_k]));
            let vdv = v_dyn.as_ref().map(|d| c.upload(&d[pos * n_kv * conv_k..(pos + 1) * n_kv * conv_k]));
            let skv = c.upload(&sinks[pos * nh..(pos + 1) * nh]);
            let gtv = c.upload(&gate[pos * nh * hd..(pos + 1) * nh * hd]);
            let ov = c.zeros(nh * hd * 4);
            c.run(|b| {
                c.ops.attn_prep(
                    b, &qv, &rv, &kv, &vv, &kc_b, &vc_b,
                    kdv.as_ref(), vdv.as_ref(), &qc_b, &rc_b, &hist_dec, &kvk_dec, &kvv_dec, None,
                    1, nh as u32, n_kv as u32, hd as u32, rel_dim as u32, conv_k as u32,
                    hist_rows as u32, hist_stride as u32, 0, kv_dim as u32, kv_cap as u32,
                    (nh * hd) as u32, (nh * rel_dim) as u32, kv_dim as u32, kv_dim as u32,
                    (n_kv * conv_k) as u32, pos as u32, is_swa, 2.0, 1.0, 1e-6, conv_scale, 4, 0.1,
                )?;
                b.memory_barrier_buffers();
                c.ops.attn_decode(
                    b, &qv, &rv, &skv, &gtv, &rb_b, &kvk_dec, &kvv_dec, &part_dec, &ov, None,
                    1, nh as u32, n_kv as u32, hd as u32, rel_dim as u32,
                    rel_extent as u32, swa as u32, kv_cap as u32,
                    (nh * hd) as u32, (nh * rel_dim) as u32, nh as u32, (nh * hd) as u32, (nh * hd) as u32,
                    pos as u32, pos as u32, is_swa,
                )
            });
            got_dec_seq.extend_from_slice(&read::<f32>(&ov, nh * hd));
        }
        let _ = (&q_dec, &r_dec);
        assert_close(&format!("attn_pf_vs_dec_swa{is_swa}"), &got_pf, &got_dec_seq, 2e-3);
    }

    // Split-K decode (pos=180 -> n_splits=2 > 1) vs CPU + batched use_pos_arr mixing pos=5 and pos=180
    let pos_hi = 180usize;
    let pos_lo = 5usize;
    let kv_slot_cap = 256usize;
    let k_host: Vec<f16> = rng.vec((pos_hi + 1) * kv_dim, 0.3).into_iter().map(f16::from_f32).collect();
    let v_host: Vec<f16> = rng.vec((pos_hi + 1) * kv_dim, 0.3).into_iter().map(f16::from_f32).collect();
    // Place two slot KV caches back-to-back in one buffer (slot0 base=0, slot1 base=kv_slot_cap)
    let mut kv_k_both = vec![f16::ZERO; 2 * kv_slot_cap * kv_dim];
    let mut kv_v_both = vec![f16::ZERO; 2 * kv_slot_cap * kv_dim];
    kv_k_both[..(pos_hi + 1) * kv_dim].copy_from_slice(&k_host);
    kv_v_both[..(pos_hi + 1) * kv_dim].copy_from_slice(&v_host);
    kv_k_both[kv_slot_cap * kv_dim..kv_slot_cap * kv_dim + (pos_lo + 1) * kv_dim].copy_from_slice(&k_host[..(pos_lo + 1) * kv_dim]);
    kv_v_both[kv_slot_cap * kv_dim..kv_slot_cap * kv_dim + (pos_lo + 1) * kv_dim].copy_from_slice(&v_host[..(pos_lo + 1) * kv_dim]);

    let q2 = rng.vec(2 * nh * hd, 0.3);
    let r2 = rng.vec(2 * nh * rel_dim, 0.3);
    let sk2 = rng.vec(2 * nh, 0.2);
    let gt2 = rng.vec(2 * nh * hd, 0.4);
    let rb = rng.vec(rel_extent * rel_dim, 0.2);

    let kv_k_b = c.upload(&kv_k_both);
    let kv_v_b = c.upload(&kv_v_both);
    let q2_b = c.upload(&q2);
    let r2_b = c.upload(&r2);
    let sk2_b = c.upload(&sk2);
    let gt2_b = c.upload(&gt2);
    let rb_b = c.upload(&rb);
    // pos_arr triples: [pos, hbase, kv_base]
    let pa_b = c.upload(&[pos_hi as u32, 0, 0, pos_lo as u32, 0, kv_slot_cap as u32]);
    let part_b = c.zeros(ink2_attn_partial_floats(2, 2, nh, hd) * 4);
    let out2_b = c.zeros(2 * nh * hd * 4);

    c.run(|b| {
        c.ops.attn_decode(
            b, &q2_b, &r2_b, &sk2_b, &gt2_b, &rb_b, &kv_k_b, &kv_v_b, &part_b, &out2_b, Some(&pa_b),
            2, nh as u32, n_kv as u32, hd as u32, rel_dim as u32,
            rel_extent as u32, swa as u32, kv_slot_cap as u32,
            (nh * hd) as u32, (nh * rel_dim) as u32, nh as u32, (nh * hd) as u32, (nh * hd) as u32,
            0, pos_hi as u32, false,
        )
    });
    let got2: Vec<f32> = read(&out2_b, 2 * nh * hd);

    let kq_scale = 1.0f32 / (hd as f32).sqrt();
    let group = nh / n_kv;
    for (ti, &pos) in [pos_hi, pos_lo].iter().enumerate() {
        let mut want = vec![0.0f32; nh * hd];
        for h in 0..nh {
            let hk = h / group;
            let qh = &q2[ti * nh * hd + h * hd..ti * nh * hd + (h + 1) * hd];
            let rh = &r2[ti * nh * rel_dim + h * rel_dim..ti * nh * rel_dim + (h + 1) * rel_dim];
            let sink = sk2[ti * nh + h];
            let mut lgts = vec![0.0f32; pos + 1];
            let mut max = 0.0f32;
            for j in 0..=pos {
                let mut kd = 0.0f32;
                for ch in 0..hd {
                    kd += qh[ch] * k_host[j * kv_dim + hk * hd + ch].to_f32();
                }
                let dist = pos - j;
                let bd = if dist < rel_extent {
                    (0..rel_dim).map(|i| rb[dist * rel_dim + i] * rh[i]).sum()
                } else {
                    0.0
                };
                let l = kd * kq_scale + (bd - sink);
                lgts[j] = l;
                if l > max {
                    max = l;
                }
            }
            let mut sum = (-max).exp() as f64;
            for l in &mut lgts {
                *l = (*l - max).exp();
                sum += *l as f64;
            }
            let inv = (1.0 / sum) as f32;
            for j in 0..=pos {
                let p = lgts[j] * inv;
                for ch in 0..hd {
                    want[h * hd + ch] += p * v_host[j * kv_dim + hk * hd + ch].to_f32();
                }
            }
            for ch in 0..hd {
                let g = gt2[ti * nh * hd + h * hd + ch];
                want[h * hd + ch] *= 1.0 / (1.0 + (-g).exp());
            }
        }
        assert_close(&format!("attn_splitk_batch_t{ti}_pos{pos}"), &got2[ti * nh * hd..(ti + 1) * nh * hd], &want, 1e-4);
    }

    // Verify invalid dims return InvalidParams
    let dummy = c.zeros(64);
    let err = c.ops.attn_decode(
        &CommandBatch::begin(&c.dev, None, None).unwrap(),
        &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, None,
        1, 8, 2, 256, 16, 16, 32, 32, 256, 16, 8, 256, 256, 0, 0, false,
    );
    assert!(matches!(err, Err(MetalError::InvalidParams(_))));

    let err_rank = c.ops.loop_ctrl_apply_norm(
        &CommandBatch::begin(&c.dev, None, None).unwrap(),
        QuantType::F32, &[&dummy], &[&dummy], false, &dummy, &dummy, &dummy, None, &dummy,
        1, 64, 512, 64, 64, 64, 64, 512, 512, 64, 64, 0, 1e-6,
    );
    assert!(matches!(err_rank, Err(MetalError::InvalidParams(_))));
    let _ = write::<f32>;
}

/// Long full-attention scans use `ink2_attn_decode_split_lpk` from `INK2_ATTN_LPK_MIN_KEYS` keys.
/// Checks it against an f64 CPU softmax, and that a verify window that straddles the threshold
/// matches the single-token decode of each position bit for bit.
#[test]
fn ops_attn_decode_lpk() {
    use loopy_metal::inkling2_ops::INK2_ATTN_LPK_MIN_KEYS;
    let c = ctx();
    let mut rng = Rng::new(909);
    let (nh, n_kv, hd, rel_dim, rel_extent) = (6usize, 2usize, 128usize, 16usize, 64usize);
    let kv_dim = n_kv * hd;
    let thr = INK2_ATTN_LPK_MIN_KEYS as usize;
    let pos_hi = thr + 300;
    let kv_cap = (pos_hi + 1).next_multiple_of(64);
    let k_host: Vec<f16> = rng.vec(kv_cap * kv_dim, 1.0).into_iter().map(f16::from_f32).collect();
    let v_host: Vec<f16> = rng.vec(kv_cap * kv_dim, 0.5).into_iter().map(f16::from_f32).collect();
    let rb = rng.vec(rel_extent * rel_dim, 0.3);
    let kv_k = c.upload(&k_host);
    let kv_v = c.upload(&v_host);
    let rb_b = c.upload(&rb);
    let max_splits = kv_cap.div_ceil(128);

    let run = |pos0: usize, n: usize, q: &[f32], r: &[f32], sk: &[f32], gt: &[f32]| -> Vec<f32> {
        let (qb, rbuf, sb, gb) = (c.upload(q), c.upload(r), c.upload(sk), c.upload(gt));
        let part = c.zeros(ink2_attn_partial_floats(n, max_splits, nh, hd) * 4);
        let out = c.zeros(n * nh * hd * 4);
        c.run(|b| {
            c.ops.attn_decode(
                b, &qb, &rbuf, &sb, &gb, &rb_b, &kv_k, &kv_v, &part, &out, None,
                n as u32, nh as u32, n_kv as u32, hd as u32, rel_dim as u32,
                rel_extent as u32, 1024, kv_cap as u32,
                (nh * hd) as u32, (nh * rel_dim) as u32, nh as u32, (nh * hd) as u32, (nh * hd) as u32,
                pos0 as u32, (pos0 + n - 1) as u32, false,
            )
        });
        read(&out, n * nh * hd)
    };

    // One token well past the threshold against an f64 softmax.
    let q = rng.vec(nh * hd, 1.0);
    let r = rng.vec(nh * rel_dim, 0.3);
    let sk = rng.vec(nh, 0.2);
    let gt = rng.vec(nh * hd, 0.4);
    let got = run(pos_hi, 1, &q, &r, &sk, &gt);
    let kq_scale = 1.0f64 / (hd as f64).sqrt();
    let group = nh / n_kv;
    let mut want = vec![0.0f32; nh * hd];
    for h in 0..nh {
        let hk = h / group;
        let mut lg = vec![0.0f64; pos_hi + 1];
        for (j, l) in lg.iter_mut().enumerate() {
            let kd: f64 = (0..hd).map(|ch| q[h * hd + ch] as f64 * k_host[j * kv_dim + hk * hd + ch].to_f32() as f64).sum();
            let dist = pos_hi - j;
            let bd: f64 = if dist < rel_extent {
                (0..rel_dim).map(|i| rb[dist * rel_dim + i] as f64 * r[h * rel_dim + i] as f64).sum()
            } else {
                0.0
            };
            *l = kd * kq_scale + (bd - sk[h] as f64);
        }
        let mx = lg.iter().cloned().fold(0.0f64, f64::max);
        let den: f64 = (-mx).exp() + lg.iter().map(|l| (l - mx).exp()).sum::<f64>();
        for ch in 0..hd {
            let acc: f64 = lg.iter().enumerate().map(|(j, l)| (l - mx).exp() * v_host[j * kv_dim + hk * hd + ch].to_f32() as f64).sum();
            let g = gt[h * hd + ch] as f64;
            want[h * hd + ch] = (acc / den / (1.0 + (-g).exp())) as f32;
        }
    }
    assert_close("attn_lpk_vs_f64", &got, &want, 1e-4);

    // A 4-token window over the threshold: two tokens on each kernel.
    let (pos0, n) = (thr - 3, 4usize);
    let q = rng.vec(n * nh * hd, 1.0);
    let r = rng.vec(n * nh * rel_dim, 0.3);
    let sk = rng.vec(n * nh, 0.2);
    let gt = rng.vec(n * nh * hd, 0.4);
    let win = run(pos0, n, &q, &r, &sk, &gt);
    for t in 0..n {
        let one = run(
            pos0 + t,
            1,
            &q[t * nh * hd..(t + 1) * nh * hd],
            &r[t * nh * rel_dim..(t + 1) * nh * rel_dim],
            &sk[t * nh..(t + 1) * nh],
            &gt[t * nh * hd..(t + 1) * nh * hd],
        );
        let w = &win[t * nh * hd..(t + 1) * nh * hd];
        assert!(
            w.iter().zip(&one).all(|(a, b)| a.to_bits() == b.to_bits()),
            "attn_lpk window token {t} (pos {}) differs from its single-token decode",
            pos0 + t
        );
        assert!(one.iter().all(|x| x.is_finite()) && one.iter().any(|x| *x != 0.0));
    }
}

#[test]
fn gemm_prefill_64x64_tile() {
    let c = ctx();
    let mut rng = Rng::new(707);
    let n_tok = 70usize;
    let rows = 128usize;
    let cols = 256usize;
    let quants = [
        QuantType::F32,
        QuantType::BF16,
        QuantType::Q8_0,
        QuantType::NVFP4,
        QuantType::IQ3XXS,
    ];
    for (qi, &ty) in quants.iter().enumerate() {
        let (wb, wf) = make_weight_bytes(ty, rows, cols, 1200 + qi as u64);
        let xs = rng.vec(n_tok * cols, 0.5);
        let sc: Vec<f32> = (0..rows).map(|r| 0.6 + 0.01 * (r as f32)).collect();
        let softcap = if qi % 2 == 0 { 0.0f32 } else { 25.0f32 };
        let w_buf = c.upload(&wb);
        let sc_buf = c.upload(&sc);
        let x_buf = c.upload(&xs);
        let out_buf = c.zeros(n_tok * rows * 4);
        let mat = Ink2Mat {
            w: w_buf,
            ty,
            rows: rows as u32,
            cols: cols as u32,
            out: out_buf.clone(),
            out_stride: rows as u32,
            scale: Ink2ScaleView {
                view: Some(sc_buf),
                mode: ScaleMode::PerRow,
            },
        };
        c.run(|b| {
            c.q.gemm_prefill(b, &mat, &x_buf, cols as u32, n_tok as u32, softcap)
        });
        let got: Vec<f32> = read(&out_buf, n_tok * rows);
        for t in 0..n_tok {
            let mut want = cpu_matvec(&wf, &xs[t * cols..(t + 1) * cols], rows, cols);
            for (v, &s) in want.iter_mut().zip(&sc) {
                let mut z = *v * s;
                if softcap != 0.0 {
                    z = (z / softcap).clamp(-40.0, 40.0).tanh() * softcap;
                }
                *v = z;
            }
            assert_close(
                &format!("gemm64_{ty:?}_t{t}"),
                &got[t * rows..(t + 1) * rows],
                &want,
                2e-3,
            );
        }
    }
}

#[test]
fn router_select_nt8_parallel() {
    let c = ctx();
    let mut rng = Rng::new(808);
    let d_r = 256usize;
    let n_exp = 64usize;
    let top_k = 8usize;
    let n_tok_r = 12usize;
    let router_raw: Vec<f32> = (0..(n_exp * d_r))
        .map(|i| bf16::from_f32(((i % 41) as f32 - 20.0) * 0.025).to_f32())
        .collect();
    let mut router_f32_bytes = Vec::with_capacity(router_raw.len() * 4);
    for &v in &router_raw {
        router_f32_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut router_bf16_bytes = vec![0u8; router_raw.len() * 2];
    pack_inkling2_bf16_mat(&router_f32_bytes, n_exp, d_r, false, &mut router_bf16_bytes);
    let bias = rng.vec(n_exp, 0.2);
    let x_r = rng.vec(n_tok_r * d_r, 0.45);
    let w_scale = 2.0f32;
    let x_r_buf = c.upload(&x_r);
    let bias_buf = c.upload(&bias);

    for (rty, rbytes) in [
        (QuantType::F32, router_f32_bytes),
        (QuantType::BF16, router_bf16_bytes),
    ] {
        let rb = c.upload(&rbytes);
        let ids_buf = c.zeros(n_tok_r * top_k * 4);
        let wts_buf = c.zeros(n_tok_r * top_k * 4);
        c.run(|b| {
            c.q.router_select(
                b,
                rty,
                &rb,
                Some(&bias_buf),
                &x_r_buf,
                &ids_buf,
                &wts_buf,
                n_tok_r as u32,
                d_r as u32,
                n_exp as u32,
                top_k as u32,
                d_r as u32,
                w_scale,
                1e-20,
            )
        });
        let got_ids: Vec<u32> = read(&ids_buf, n_tok_r * top_k);
        let got_wts: Vec<f32> = read(&wts_buf, n_tok_r * top_k);
        for t in 0..n_tok_r {
            let logits = cpu_matvec(&router_raw, &x_r[t * d_r..(t + 1) * d_r], n_exp, d_r);
            let probs: Vec<f32> = logits.iter().map(|&l| 1.0 / (1.0 + (-l).exp())).collect();
            let mut ranked: Vec<(usize, f32)> =
                probs.iter().zip(&bias).map(|(&p, &bi)| p + bi).enumerate().collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let sel: Vec<usize> = ranked[..top_k].iter().map(|&(e, _)| e).collect();
            let sum: f32 = sel.iter().map(|&e| probs[e]).sum();
            let want_wts: Vec<f32> = sel
                .iter()
                .map(|&e| (probs[e] / (sum + 1e-20)) * w_scale)
                .collect();
            let got_sel: Vec<usize> = got_ids[t * top_k..(t + 1) * top_k]
                .iter()
                .map(|&x| x as usize)
                .collect();
            assert_eq!(got_sel, sel, "router nt8 {rty:?} ids t={t}");
            assert_close(
                &format!("router_nt8_{rty:?}_wts_t{t}"),
                &got_wts[t * top_k..(t + 1) * top_k],
                &want_wts,
                1e-5,
            );
        }
    }
}

#[test]
fn ops_attn_prefill_mma() {
    let c = ctx();
    let mut rng = Rng::new(909);
    let nh = 24usize;
    let n_kv = 8usize;
    let hd = 128usize;
    let kv_dim = n_kv * hd;
    let rel_dim = 16usize;
    let swa = 32usize;
    let rel_extent = 128usize;
    let kv_cap = 256usize;
    let n_tok = 70usize;
    let group = nh / n_kv;
    let kq_scale = 1.0f32 / (hd as f32).sqrt();

    for is_swa in [true, false] {
        for pos0 in [0usize, 40usize] {
            let total_pos = pos0 + n_tok;
            let k_host: Vec<f16> = rng
                .vec(kv_cap * kv_dim, 0.25)
                .into_iter()
                .map(f16::from_f32)
                .collect();
            let v_host: Vec<f16> = rng
                .vec(kv_cap * kv_dim, 0.25)
                .into_iter()
                .map(f16::from_f32)
                .collect();
            let q = rng.vec(n_tok * nh * hd, 0.25);
            let r = rng.vec(n_tok * nh * rel_dim, 0.25);
            let sinks = rng.vec(n_tok * nh, 0.2);
            let gate = rng.vec(n_tok * nh * hd, 0.5);
            let rel_bias = rng.vec(rel_extent * rel_dim, 0.2);

            let q_b = c.upload(&q);
            let r_b = c.upload(&r);
            let sk_b = c.upload(&sinks);
            let gt_b = c.upload(&gate);
            let rb_b = c.upload(&rel_bias);
            let kk_b = c.upload(&k_host);
            let kv_b = c.upload(&v_host);
            let out_b = c.zeros(n_tok * nh * hd * 4);

            c.run(|b| {
                c.ops.attn_prefill(
                    b,
                    &q_b,
                    &r_b,
                    &sk_b,
                    &gt_b,
                    &rb_b,
                    &kk_b,
                    &kv_b,
                    &out_b,
                    n_tok as u32,
                    nh as u32,
                    n_kv as u32,
                    hd as u32,
                    rel_dim as u32,
                    rel_extent as u32,
                    swa as u32,
                    kv_cap as u32,
                    (nh * hd) as u32,
                    (nh * rel_dim) as u32,
                    nh as u32,
                    (nh * hd) as u32,
                    (nh * hd) as u32,
                    pos0 as u32,
                    is_swa,
                )
            });
            let got: Vec<f32> = read(&out_b, n_tok * nh * hd);

            for t in 0..n_tok {
                let q_pos = pos0 + t;
                let k_first = if is_swa && q_pos + 1 > swa {
                    q_pos + 1 - swa
                } else {
                    0
                };
                let mut want = vec![0.0f32; nh * hd];
                for h in 0..nh {
                    let hk = h / group;
                    let qh = &q[t * nh * hd + h * hd..t * nh * hd + (h + 1) * hd];
                    let rh = &r[t * nh * rel_dim + h * rel_dim..t * nh * rel_dim + (h + 1) * rel_dim];
                    let sink = sinks[t * nh + h];
                    let mut lgts = vec![0.0f32; q_pos + 1 - k_first];
                    let mut mx = 0.0f32;
                    for (idx, kp) in (k_first..=q_pos).enumerate() {
                        let kv_row = kp % kv_cap;
                        let mut kd = 0.0f32;
                        for ch in 0..hd {
                            kd += qh[ch] * k_host[kv_row * kv_dim + hk * hd + ch].to_f32();
                        }
                        let dist = q_pos - kp;
                        let bd = if dist < rel_extent {
                            (0..rel_dim).map(|i| rel_bias[dist * rel_dim + i] * rh[i]).sum()
                        } else {
                            0.0
                        };
                        let l = kd * kq_scale + (bd - sink);
                        lgts[idx] = l;
                        if l > mx {
                            mx = l;
                        }
                    }
                    let mut sum = (-mx).exp() as f64;
                    for l in &mut lgts {
                        *l = (*l - mx).exp();
                        sum += *l as f64;
                    }
                    let inv = (1.0 / sum) as f32;
                    for (idx, kp) in (k_first..=q_pos).enumerate() {
                        let p = lgts[idx] * inv;
                        let kv_row = kp % kv_cap;
                        for ch in 0..hd {
                            want[h * hd + ch] += p * v_host[kv_row * kv_dim + hk * hd + ch].to_f32();
                        }
                    }
                    for ch in 0..hd {
                        let g = gate[t * nh * hd + h * hd + ch];
                        want[h * hd + ch] *= 1.0 / (1.0 + (-g).exp());
                    }
                }
                let _ = total_pos;
                assert_close(
                    &format!("attn_pf_mma_swa{is_swa}_pos0_{pos0}_t{t}"),
                    &got[t * nh * hd..(t + 1) * nh * hd],
                    &want,
                    1e-3,
                );
            }
        }
    }
}
