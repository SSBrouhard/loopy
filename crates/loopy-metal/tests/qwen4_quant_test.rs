#![cfg(target_os = "macos")]
//! Tests for the Qwen4 weight kernels (`loopy_metal::qwen4_quant`) against CPU dequant + f64
//! math, plus the bitwise n-token rules of docs/qwen4_metal_port.md.
//!
//! Real-model checks run when `LOOPY_QWEN4_GGUF` points at the IQ2_XS GGUF.
//! Bandwidth numbers: `LOOPY_Q4Q_BENCH=1 cargo test --release --test qwen4_quant_test bench -- --nocapture`.

use std::sync::Arc;

use half::{bf16, f16};
use loopy_gguf::{
    dequantize_row, pack_qwen4_hc_down_stream, pack_qwen4_hc_up_col_major,
    pack_qwen4_moe_down_expert, pack_qwen4_moe_gate_up_expert,
    qwen4_moe_down_packed_layout_params, qwen4_moe_gu_packed_layout_params, GgmlType, GgufFile,
};
use loopy_metal::qwen4_quant::*;
use loopy_metal::{BufferView, CommandBatch, MetalDevice, PipelineCache, QuantType};

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

struct Ctx {
    dev: MetalDevice,
    k: Qwen4QuantKernels,
}

fn ctx() -> Ctx {
    let dev = MetalDevice::system_default().expect("Metal device");
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    Ctx { k: Qwen4QuantKernels::new(cache), dev }
}

impl Ctx {
    fn f32s(&self, data: &[f32]) -> BufferView {
        self.dev.alloc_shared_init(data, None).unwrap().full_view()
    }
    fn u32s(&self, data: &[u32]) -> BufferView {
        self.dev.alloc_shared_init(data, None).unwrap().full_view()
    }
    fn bytes(&self, data: &[u8]) -> BufferView {
        self.dev.alloc_shared_init(data, None).unwrap().full_view()
    }
    fn zeros(&self, n_bytes: usize) -> BufferView {
        self.dev.alloc_shared_zeroed(n_bytes.max(16), None).unwrap().full_view()
    }
    fn run(&self, f: impl FnOnce(&CommandBatch<'_>)) -> f64 {
        let cmd = CommandBatch::begin_concurrent(&self.dev, None, Some("q4q_test")).unwrap();
        f(&cmd);
        let (t, _) = cmd.commit_and_wait().unwrap();
        t.gpu_ms
    }
}

fn read_f32(v: &BufferView, n: usize) -> Vec<f32> {
    assert_eq!(v.offset, 0);
    v.buffer.read_vec::<f32>(n)
}

fn read_u32(v: &BufferView, n: usize) -> Vec<u32> {
    assert_eq!(v.offset, 0);
    v.buffer.read_vec::<u32>(n)
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn uniform(&mut self) -> f32 {
        ((self.next() >> 40) as f32) / ((1u64 << 24) as f32)
    }
    fn sym(&mut self, scale: f32) -> f32 {
        (self.uniform() * 2.0 - 1.0) * scale
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.sym(scale)).collect()
    }
    fn fill(&mut self, buf: &mut [u8]) {
        for c in buf.chunks_mut(8) {
            let v = self.next().to_le_bytes();
            c.copy_from_slice(&v[..c.len()]);
        }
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

const ALL_TYPES: [QuantType; 12] = [
    QuantType::IQ3S,
    QuantType::IQ4XS,
    QuantType::Q3K,
    QuantType::Q6K,
    QuantType::Q5K,
    QuantType::Q4K,
    QuantType::Q4_0,
    QuantType::IQ2XS,
    QuantType::IQ2S,
    QuantType::IQ3XXS,
    QuantType::BF16,
    QuantType::F32,
];

fn put_f16(b: &mut [u8], off: usize, v: f32) {
    b[off..off + 2].copy_from_slice(&f16::from_f32(v).to_le_bytes());
}

/// Random raw blocks with sane f16 scales: every grid index, sign bit and sub-scale is reachable.
fn rand_weights(ty: QuantType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let n = rows * cols;
    match ty {
        QuantType::F32 => {
            let v = rng.vec(n, 0.5);
            return v.iter().flat_map(|x| x.to_le_bytes()).collect();
        }
        QuantType::BF16 => {
            let v = rng.vec(n, 0.5);
            return v.iter().flat_map(|x| bf16::from_f32(*x).to_le_bytes()).collect();
        }
        _ => {}
    }
    let bb = ty.block_bytes();
    let nblk = n / ty.block_elems();
    let mut out = vec![0u8; nblk * bb];
    rng.fill(&mut out);
    for b in 0..nblk {
        let blk = &mut out[b * bb..(b + 1) * bb];
        let s = 0.5 + rng.uniform();
        match ty {
            QuantType::Q4_0 => put_f16(blk, 0, 0.02 * s),
            QuantType::Q4K | QuantType::Q5K => {
                put_f16(blk, 0, 0.004 * s);
                put_f16(blk, 2, 0.004 * (0.5 + rng.uniform()));
            }
            QuantType::Q6K => put_f16(blk, 208, 0.001 * s),
            QuantType::Q8_0 => put_f16(blk, 0, 0.001 * s),
            QuantType::IQ2XS | QuantType::IQ2S | QuantType::IQ3XXS => put_f16(blk, 0, 0.004 * s),
            QuantType::IQ3S => put_f16(blk, 0, 0.002 * s),
            QuantType::IQ4XS => put_f16(blk, 0, 0.0002 * s),
            QuantType::IQ4NL => put_f16(blk, 0, 0.002 * s),
            QuantType::Q3K => put_f16(blk, 108, 0.002 * s),
            _ => unreachable!(),
        }
    }
    out
}

fn dequant(ty: QuantType, w: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let rb = ty.row_bytes(cols);
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        dequantize_row(to_ggml(ty), &w[r * rb..(r + 1) * rb], &mut out[r * cols..(r + 1) * cols]).unwrap();
    }
    out
}

/// (value, sum |w x|) in f64.
fn dot64(w: &[f32], x: &[f32]) -> (f64, f64) {
    let mut s = 0.0f64;
    let mut a = 0.0f64;
    for (wi, xi) in w.iter().zip(x) {
        let p = *wi as f64 * *xi as f64;
        s += p;
        a += p.abs();
    }
    (s, a)
}

fn gemv_tol(abs: f64) -> f64 {
    1e-5 * abs + 1e-6
}

fn sigmoid64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn assert_bits_eq(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{what}: element {i}: {x} vs {y}");
    }
}

// ---------------------------------------------------------------------------
// Dequant (prefill path) is bit-exact with loopy_gguf / ggml
// ---------------------------------------------------------------------------

#[test]
fn dequant_rows_bit_exact_all_types() {
    let c = ctx();
    for ty in ALL_TYPES {
        let (rows, cols) = (9usize, 512usize);
        let w = rand_weights(ty, rows, cols, 11 + ty as u64);
        let want = dequant(ty, &w, rows, cols);
        let wv = c.bytes(&w);
        let out = c.zeros(rows * cols * 4);
        c.run(|cmd| {
            c.k.dequant_rows(cmd, &Q4Weight::raw(wv.clone(), ty), rows as u32, cols as u32, &out).unwrap()
        });
        let got = read_f32(&out, rows * cols);
        assert_bits_eq(&got, &want, &format!("dequant {ty:?}"));
    }
}

// ---------------------------------------------------------------------------
// GEMV
// ---------------------------------------------------------------------------

fn run_gemv(c: &Ctx, mats: &[(QuantType, usize, usize, Vec<u8>)], x: &[f32], x_stride: usize, n_tok: usize) -> Vec<Vec<f32>> {
    let xv = c.f32s(x);
    let ws: Vec<BufferView> = mats.iter().map(|m| c.bytes(&m.3)).collect();
    let outs: Vec<BufferView> = mats.iter().map(|m| c.zeros(n_tok * m.1 * 4)).collect();
    let qm: Vec<Q4Mat> = mats
        .iter()
        .enumerate()
        .map(|(i, m)| Q4Mat {
            w: ws[i].clone(),
            ty: m.0,
            rows: m.1 as u32,
            cols: m.2 as u32,
            out: outs[i].clone(),
            out_stride: m.1 as u32,
            ilv: false,
        })
        .collect();
    c.run(|cmd| c.k.gemv_multi(cmd, &qm, &xv, x_stride as u32, n_tok as u32, &Q4Epilogue::None).unwrap());
    mats.iter().enumerate().map(|(i, m)| read_f32(&outs[i], n_tok * m.1)).collect()
}

fn check_gemv_case(c: &Ctx, ty: QuantType, rows: usize, cols: usize, seed: u64) {
    let w = rand_weights(ty, rows, cols, seed);
    let wd = dequant(ty, &w, rows, cols);
    let t_max = 16usize;
    let x = Rng::new(seed + 1).vec(t_max * cols, 1.0);
    let single: Vec<Vec<f32>> = (0..t_max)
        .map(|t| run_gemv(c, &[(ty, rows, cols, w.clone())], &x[t * cols..(t + 1) * cols], cols, 1).remove(0))
        .collect();
    for t in 0..t_max {
        for r in 0..rows {
            let (v, a) = dot64(&wd[r * cols..(r + 1) * cols], &x[t * cols..(t + 1) * cols]);
            let g = single[t][r] as f64;
            assert!(
                (g - v).abs() <= gemv_tol(a),
                "{ty:?} {rows}x{cols} t{t} r{r}: gpu {g} ref {v} (sum|wx| {a})"
            );
        }
    }
    for n_tok in [2usize, 5, 16] {
        let multi = run_gemv(c, &[(ty, rows, cols, w.clone())], &x, cols, n_tok).remove(0);
        for t in 0..n_tok {
            assert_bits_eq(&multi[t * rows..(t + 1) * rows], &single[t], &format!("{ty:?} {rows}x{cols} T{n_tok} t{t}"));
        }
    }
}

#[test]
fn gemv_small_shapes_all_types() {
    let c = ctx();
    for ty in ALL_TYPES {
        check_gemv_case(&c, ty, 5, 256, 100 + ty as u64);
        check_gemv_case(&c, ty, 37, 512, 200 + ty as u64);
        // Many blocks per row: exercises the ks > 1 split.
        check_gemv_case(&c, ty, 21, 4096, 300 + ty as u64);
    }
}

#[test]
fn gemv_real_shapes() {
    let c = ctx();
    // (type, rows, cols): attn_qkv_gate, ssm_out, hc down_inject, hc_up, router, indexer k,
    // expert gate, expert down, MTP eh_proj.
    let cases = [
        (QuantType::Q6K, 12288, 2048),
        (QuantType::Q6K, 2048, 4096),
        (QuantType::Q5K, 260, 8192),
        (QuantType::Q5K, 8192, 256),
        (QuantType::F32, 256, 2048),
        (QuantType::BF16, 128, 2048),
        (QuantType::IQ2XS, 512, 2048),
        (QuantType::IQ2S, 2048, 512),
        (QuantType::IQ3XXS, 2048, 512),
        (QuantType::Q4K, 2048, 4096),
    ];
    for (i, (ty, rows, cols)) in cases.into_iter().enumerate() {
        let w = rand_weights(ty, rows, cols, 1000 + i as u64);
        let wd = dequant(ty, &w, rows, cols);
        let n_tok = 5usize;
        let x = Rng::new(2000 + i as u64).vec(n_tok * cols, 1.0);
        let got = run_gemv(&c, &[(ty, rows, cols, w.clone())], &x, cols, n_tok).remove(0);
        let one = run_gemv(&c, &[(ty, rows, cols, w)], &x[..cols], cols, 1).remove(0);
        assert_bits_eq(&got[..rows], &one, &format!("{ty:?} {rows}x{cols} T5 vs T1"));
        let mut worst = 0.0f64;
        for t in 0..n_tok {
            for r in 0..rows {
                let (v, a) = dot64(&wd[r * cols..(r + 1) * cols], &x[t * cols..(t + 1) * cols]);
                let e = (got[t * rows + r] as f64 - v).abs();
                assert!(e <= gemv_tol(a), "{ty:?} {rows}x{cols} t{t} r{r}: gpu {} ref {v}", got[t * rows + r]);
                worst = worst.max(e / (a + 1e-30));
            }
        }
        eprintln!("gemv {ty:?} {rows}x{cols}: worst |err|/sum|wx| = {worst:.2e}");
    }
}

#[test]
fn gemv_multi_mixed_types_and_hc_combine() {
    let c = ctx();
    // q + k + v (Q6_K) + idx_k (BF16) sharing x, in one dispatch.
    let cols = 2048usize;
    let specs = [(QuantType::Q6K, 64usize), (QuantType::Q6K, 48), (QuantType::Q6K, 32), (QuantType::BF16, 16)];
    let mats: Vec<(QuantType, usize, usize, Vec<u8>)> = specs
        .iter()
        .enumerate()
        .map(|(i, (ty, rows))| (*ty, *rows, cols, rand_weights(*ty, *rows, cols, 40 + i as u64)))
        .collect();
    for n_tok in [1usize, 2, 5, 16] {
        let x = Rng::new(7).vec(n_tok * cols, 1.0);
        let got = run_gemv(&c, &mats, &x, cols, n_tok);
        for (mi, m) in mats.iter().enumerate() {
            let wd = dequant(m.0, &m.3, m.1, cols);
            for t in 0..n_tok {
                for r in 0..m.1 {
                    let (v, a) = dot64(&wd[r * cols..(r + 1) * cols], &x[t * cols..(t + 1) * cols]);
                    assert!((got[mi][t * m.1 + r] as f64 - v).abs() <= gemv_tol(a), "mixed m{mi} t{t} r{r}");
                }
            }
            let single = run_gemv(&c, &mats[mi..mi + 1], &x[(n_tok - 1) * cols..], cols, 1).remove(0);
            assert_bits_eq(&got[mi][(n_tok - 1) * m.1..], &single, &format!("mixed m{mi} T{n_tok}"));
        }
    }

    // HcCombine epilogue (ssm_out / attn_output): res_hc[t][s][r] += 2 sigmoid(inj) * y.
    let (rows, cols) = (2048usize, 4096usize);
    let ty = QuantType::Q6K;
    let w = rand_weights(ty, rows, cols, 77);
    let wd = dequant(ty, &w, rows, cols);
    let shape = Q4HcShape::qwen4(2048, 4, 256, 1e-6);
    let mut outs: Vec<Vec<f32>> = Vec::new();
    for n_tok in [1usize, 3] {
        let x = Rng::new(78).vec(n_tok * cols, 1.0);
        let res0 = Rng::new(79).vec(n_tok * 4 * rows, 1.0);
        let hc_li = Rng::new(80).vec(n_tok * 260, 2.0);
        let (wv, xv, resv, hv) = (c.bytes(&w), c.f32s(&x), c.f32s(&res0), c.f32s(&hc_li));
        let mat = Q4Mat { w: wv, ty, rows: rows as u32, cols: cols as u32, out: resv.clone(), out_stride: 0, ilv: false };
        // CommandBatch holds unretained references: keep `mat` (and its buffers) alive past commit.
        let mats = [mat];
        c.run(|cmd| {
            c.k.gemv_multi(cmd, &mats, &xv, cols as u32, n_tok as u32, &Q4Epilogue::HcCombine { hc_li: hv.clone(), shape })
                .unwrap()
        });
        let got = read_f32(&resv, n_tok * 4 * rows);
        for t in 0..n_tok {
            for r in (0..rows).step_by(7) {
                let (y, a) = dot64(&wd[r * cols..(r + 1) * cols], &x[t * cols..(t + 1) * cols]);
                for s in 0..4 {
                    let wgt = 2.0 * sigmoid64(hc_li[t * 260 + 256 + s] as f64);
                    let want = res0[(t * 4 + s) * rows + r] as f64 + wgt * y;
                    let g = got[(t * 4 + s) * rows + r] as f64;
                    assert!((g - want).abs() <= 2.0 * gemv_tol(a) + 1e-6 * want.abs(), "hc_combine t{t} s{s} r{r}: {g} vs {want}");
                }
            }
        }
        outs.push(got[..4 * rows].to_vec());
    }
    assert_bits_eq(&outs[1], &outs[0], "hc_combine T3 vs T1");
}

// ---------------------------------------------------------------------------
// Hyper-connections
// ---------------------------------------------------------------------------

fn xn_ref(res_t: &[f32], nw: &[f32], d: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; res_t.len()];
    for s in 0..res_t.len() / d {
        let x = &res_t[s * d..(s + 1) * d];
        let ss: f64 = x.iter().map(|v| (*v as f64) * (*v as f64)).sum();
        let inv = (1.0 / ((ss / d as f64) + eps as f64).sqrt()) as f32;
        for j in 0..d {
            out[s * d + j] = x[j] * inv * nw[s * d + j];
        }
    }
    out
}

#[test]
fn hc_down_and_up_collapse() {
    let c = ctx();
    let shape = Q4HcShape::qwen4(2048, 4, 256, 1e-6);
    let (d, hc_dim) = (2048usize, 8192usize);
    for (ty, n_out) in [(QuantType::Q5K, 260usize), (QuantType::Q6K, 256), (QuantType::Q4K, 256)] {
        let wdn = rand_weights(ty, n_out, hc_dim, 500 + ty as u64);
        let wup = rand_weights(ty, hc_dim, 256, 600 + ty as u64);
        let wdn_d = dequant(ty, &wdn, n_out, hc_dim);
        let wup_d = dequant(ty, &wup, hc_dim, 256);
        let nw: Vec<f32> = Rng::new(9).vec(hc_dim, 1.0).iter().map(|v| 1.0 + 0.5 * v).collect();
        let t_max = 16usize;
        let res: Vec<f32> = Rng::new(10).vec(t_max * hc_dim, 3.0);
        let (wdv, wuv, nwv) = (c.bytes(&wdn), c.bytes(&wup), c.f32s(&nw));
        let run = |n_tok: usize, res_slice: &[f32]| -> (Vec<f32>, Vec<f32>) {
            let resv = c.f32s(res_slice);
            let hc_li = c.zeros(n_tok * 260 * 4);
            let cur = c.zeros(n_tok * d * 4);
            c.run(|cmd| {
                c.k.hc_down(cmd, &resv, &nwv, &Q4Weight::raw(wdv.clone(), ty), &hc_li, n_out as u32, &shape, n_tok as u32)
                    .unwrap();
                cmd.memory_barrier_buffers();
                c.k.hc_up_collapse(cmd, &resv, &nwv, &hc_li, &Q4Weight::raw(wuv.clone(), ty), &cur, d as u32, &shape, n_tok as u32)
                    .unwrap();
            });
            (read_f32(&hc_li, n_tok * 260), read_f32(&cur, n_tok * d))
        };
        let (li16, cur16) = run(t_max, &res);
        // The inverse-RMS handoff (hc_down_inv -> hc_up_collapse_inv) gives the same bits, for
        // every token-group size.
        // The experimental kernel variants (LOOPY_Q4_EXP bits) give the same bits.
        let variants: Vec<(String, Qwen4QuantKernels)> = [0u32, 7]
            .iter()
            .map(|&exp| {
                let mut k = c.k.clone();
                k.exp = exp;
                (format!("exp{exp}"), k)
            })
            .collect();
        for n_tok in [1usize, 2, 3, 4, 8, 16] {
            let resv = c.f32s(&res[..n_tok * hc_dim]);
            for (vn, kv) in &variants {
            let (hc_li, cur, inv) = (c.zeros(n_tok * 260 * 4), c.zeros(n_tok * d * 4), c.zeros(n_tok * 16));
            c.run(|cmd| {
                let wd = Q4Weight::raw(wdv.clone(), ty);
                kv.hc_down_inv(cmd, &resv, &nwv, &wd, &hc_li, n_out as u32, &shape, n_tok as u32, Some(&inv)).unwrap();
                cmd.memory_barrier_buffers();
                let wu = Q4Weight::raw(wuv.clone(), ty);
                kv.hc_up_collapse_inv(cmd, &resv, &nwv, &hc_li, &wu, &cur, d as u32, &shape, n_tok as u32, Some(&inv)).unwrap();
            });
            let (li_n, cur_n) = (read_f32(&hc_li, n_tok * 260), read_f32(&cur, n_tok * d));
            for t in 0..n_tok {
                assert_bits_eq(&li_n[t * 260..t * 260 + n_out], &li16[t * 260..t * 260 + n_out], &format!("hc_down_inv {vn} {ty:?} T{n_tok} t{t}"));
                assert_bits_eq(&cur_n[t * d..(t + 1) * d], &cur16[t * d..(t + 1) * d], &format!("hc_up_inv {vn} {ty:?} T{n_tok} t{t}"));
            }
            // The hoisted-norm path (hc_norm -> hc_down_xn -> hc_up_xn) gives the same bits too,
            // for every rows-per-half choice.
            for rph in [1u32, 2, 4] {
                let (hc_li, cur, inv) = (c.zeros(n_tok * 260 * 4), c.zeros(n_tok * d * 4), c.zeros(n_tok * 16));
                let (xn, lo) = (c.zeros(n_tok * hc_dim * 4), c.zeros(n_tok * 256 * 4));
                c.run(|cmd| {
                    kv.hc_norm(cmd, &resv, &nwv, &xn, &inv, &shape, n_tok as u32).unwrap();
                    cmd.memory_barrier_buffers();
                    let wd = Q4Weight::raw(wdv.clone(), ty);
                    kv.hc_down_xn(cmd, &xn, &wd, &hc_li, &lo, n_out as u32, &shape, n_tok as u32, rph).unwrap();
                    cmd.memory_barrier_buffers();
                    let wu = Q4Weight::raw(wuv.clone(), ty);
                    kv.hc_up_xn(cmd, &xn, &lo, &wu, &cur, d as u32, &shape, n_tok as u32).unwrap();
                });
                let (li_x, cur_x) = (read_f32(&hc_li, n_tok * 260), read_f32(&cur, n_tok * d));
                for t in 0..n_tok {
                    assert_bits_eq(&li_x[t * 260..t * 260 + n_out], &li16[t * 260..t * 260 + n_out], &format!("hc_down_xn {vn} {ty:?} T{n_tok} r{rph} t{t}"));
                    assert_bits_eq(&cur_x[t * d..(t + 1) * d], &cur16[t * d..(t + 1) * d], &format!("hc_up_xn {vn} {ty:?} T{n_tok} r{rph} t{t}"));
                }
            }
            }
        }
        for t in [0usize, 4, 15] {
            let (li1, cur1) = run(1, &res[t * hc_dim..(t + 1) * hc_dim]);
            assert_bits_eq(&li16[t * 260..t * 260 + n_out], &li1[..n_out], &format!("hc_down {ty:?} T16 t{t}"));
            assert_bits_eq(&cur16[t * d..(t + 1) * d], &cur1, &format!("hc_up {ty:?} T16 t{t}"));
        }
        for t in [0usize, 7, 15] {
            let xn = xn_ref(&res[t * hc_dim..(t + 1) * hc_dim], &nw, d, 1e-6);
            for r in 0..n_out {
                let (v, a) = dot64(&wdn_d[r * hc_dim..(r + 1) * hc_dim], &xn);
                let g = li16[t * 260 + r] as f64;
                assert!((g - 0.25 * v).abs() <= 0.25 * gemv_tol(a) * 1.5, "hc_down {ty:?} t{t} r{r}: {g} vs {}", 0.25 * v);
            }
            // hc_up_collapse from the GPU hc_li (isolates this kernel).
            let lo: Vec<f32> = li16[t * 260..t * 260 + 256]
                .iter()
                .map(|v| v * (1.0 / (1.0 + (-v).exp())))
                .collect();
            for j in (0..d).step_by(3) {
                let mut want = 0.0f64;
                let mut bound = 0.0f64;
                for s in 0..4 {
                    let row = s * d + j;
                    let (g, a) = dot64(&wup_d[row * 256..(row + 1) * 256], &lo);
                    want += xn[row] as f64 * sigmoid64(g);
                    bound += (xn[row] as f64).abs() * (0.25 * gemv_tol(a) + 1e-6);
                }
                want *= 0.25;
                let got = cur16[t * d + j] as f64;
                assert!((got - want).abs() <= 0.25 * bound + 1e-6 * want.abs() + 1e-7, "hc_up {ty:?} t{t} j{j}: {got} vs {want}");
            }
        }
    }
}

/// Decode HC split by stream (hcs_down + hcs_up): token t of a T-token call is bitwise equal to a
/// 1-token call for every rows-per-half choice, the inverse RMS has the bits of hc_down_inv, and
/// hc_li / cur agree with the f64 reference.
#[test]
fn hc_split_by_stream() {
    let c = ctx();
    let shape = Q4HcShape::qwen4(2048, 4, 256, 1e-6);
    let (d, hc_dim) = (2048usize, 8192usize);
    for (ty, n_out) in [(QuantType::Q5K, 260usize), (QuantType::Q6K, 256), (QuantType::Q4K, 256)] {
        let wdn = rand_weights(ty, n_out, hc_dim, 510 + ty as u64);
        let wup = rand_weights(ty, hc_dim, 256, 610 + ty as u64);
        let wdn_d = dequant(ty, &wdn, n_out, hc_dim);
        let wup_d = dequant(ty, &wup, hc_dim, 256);
        let nw: Vec<f32> = Rng::new(19).vec(hc_dim, 1.0).iter().map(|v| 1.0 + 0.5 * v).collect();
        let t_max = 16usize;
        let res: Vec<f32> = Rng::new(20).vec(t_max * hc_dim, 3.0);
        let (wdv, wuv, nwv) = (c.bytes(&wdn), c.bytes(&wup), c.f32s(&nw));
        let wd = Q4Weight::raw(wdv.clone(), ty);
        let wu = Q4Weight::raw(wuv.clone(), ty);
        // Reference inverse RMS from hc_down_inv.
        let inv_ref = {
            let resv = c.f32s(&res);
            let (hc_li, inv) = (c.zeros(t_max * 260 * 4), c.zeros(t_max * 16));
            c.run(|cmd| c.k.hc_down_inv(cmd, &resv, &nwv, &wd, &hc_li, n_out as u32, &shape, t_max as u32, Some(&inv)).unwrap());
            read_f32(&inv, t_max * 4)
        };
        let run = |k: &Qwen4QuantKernels, res_slice: &[f32], n_tok: usize, r: u32, ks: u32, uc: u32| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
            let resv = c.f32s(res_slice);
            let (hc_li, cur, inv, part) = (c.zeros(n_tok * 260 * 4), c.zeros(n_tok * d * 4), c.zeros(n_tok * 16), c.zeros(n_tok * 4 * 260 * 4));
            c.run(|cmd| {
                k.hcs_down(cmd, &resv, &nwv, &wd, &part, &inv, n_out as u32, &shape, n_tok as u32, r, ks).unwrap();
                cmd.memory_barrier_buffers();
                k.hcs_up(cmd, &resv, &nwv, &part, &inv, &hc_li, &wu, &cur, d as u32, n_out as u32, &shape, n_tok as u32, uc).unwrap();
            });
            (read_f32(&hc_li, n_tok * 260), read_f32(&cur, n_tok * d), read_f32(&inv, n_tok * 4))
        };
        let mut kp = c.k.clone();
        kp.par_epi_min = 1;
        let mut kj = c.k.clone();
        kj.par_epi_min = 2;
        for ks in [1u32, 2, 8] {
            let (li16, cur16, inv16) = run(&c.k, &res, t_max, 4, ks, 1);
            assert_bits_eq(&inv16, &inv_ref, &format!("hcs inv {ty:?} ks{ks}"));
            // (name, kernels, up columns per half; 4 falls back to 2 above 4 tokens)
            for (kn, k, uc_max) in [("seq", &c.k, 1u32), ("par", &kp, 1), ("upj2", &kj, 2), ("upj4", &kj, 4)] {
                for n_tok in [1usize, 2, 3, 4, 8, 16] {
                    let uc = if n_tok > 4 { uc_max.min(2) } else { uc_max };
                    for r in [1u32, 2, 4] {
                        let (li, cur, _) = run(k, &res[..n_tok * hc_dim], n_tok, r, ks, uc);
                        for t in 0..n_tok {
                            let tag = format!("hcs {kn} {ty:?} ks{ks} T{n_tok} r{r} t{t}");
                            assert_bits_eq(&li[t * 260..t * 260 + n_out], &li16[t * 260..t * 260 + n_out], &format!("{tag} hc_li"));
                            assert_bits_eq(&cur[t * d..(t + 1) * d], &cur16[t * d..(t + 1) * d], &format!("{tag} cur"));
                        }
                        // Reuse one sync slot across calls. Also force every helper to retire
                        // on a representative shape, with and without the SiLU finalizer.
                        let resv = c.f32s(&res[..n_tok * hc_dim]);
                        let (inv, part, lo) = (c.zeros(n_tok * 16), c.zeros(n_tok * 4 * 260 * 4), c.zeros(n_tok * 256 * 4));
                        let sync = c.zeros(64 * 16);
                        let force_retirement = kn == "seq" && n_tok == 4 && ks == 2 && r == 2;
                        let calls = if force_retirement { 5 } else { 3 };
                        let outs: Vec<_> = (0..calls).map(|_| (c.zeros(n_tok * 260 * 4), c.zeros(n_tok * d * 4))).collect();
                        c.run(|cmd| {
                            for (i, (hc_li, cur)) in outs.iter().enumerate() {
                                if i > 0 {
                                    cmd.memory_barrier_buffers();
                                }
                                let budget = if i < 3 { 1 << 24 } else { 0 };
                                k.hcs_fused(cmd, &resv, &nwv, &wd, &wu, &part, &inv, hc_li, cur, d as u32, n_out as u32, &shape, n_tok as u32, r, ks, uc, matches!(i, 1 | 3).then_some(&lo), &sync, 5, budget)
                                    .unwrap();
                            }
                        });
                        assert_eq!(read_u32(&sync, 64 * 4), vec![0u32; 64 * 4], "hcs_fused sync slot not reset");
                        for (i, (hc_li, cur)) in outs.iter().enumerate() {
                            let (li, cur) = (read_f32(hc_li, n_tok * 260), read_f32(cur, n_tok * d));
                            for t in 0..n_tok {
                                let tag = format!("hcs_fused#{i} {kn} {ty:?} ks{ks} T{n_tok} r{r} t{t}");
                                assert_bits_eq(&li[t * 260..t * 260 + n_out], &li16[t * 260..t * 260 + n_out], &format!("{tag} hc_li"));
                                assert_bits_eq(&cur[t * d..(t + 1) * d], &cur16[t * d..(t + 1) * d], &format!("{tag} cur"));
                            }
                        }
                        // Two dispatches without a wait: hcs_down_fin + hcs_up_lo.
                        let sync_two = c.zeros(64 * 16);
                        let (hc_li, cur) = (c.zeros(n_tok * 260 * 4), c.zeros(n_tok * d * 4));
                        c.run(|cmd| {
                            k.hcs_down_fin(cmd, &resv, &nwv, &wd, &part, &inv, &lo, &hc_li, n_out as u32, &shape, n_tok as u32, r, ks, &sync_two, 7).unwrap();
                            cmd.memory_barrier_buffers();
                            k.hcs_up_lo(cmd, &resv, &nwv, &lo, &inv, &wu, &cur, d as u32, &shape, n_tok as u32, uc).unwrap();
                        });
                        assert_eq!(read_u32(&sync_two, 64 * 4), vec![0u32; 64 * 4], "hcs_down_fin sync slot not reset");
                        let (li, cur) = (read_f32(&hc_li, n_tok * 260), read_f32(&cur, n_tok * d));
                        for t in 0..n_tok {
                            let tag = format!("hcs_two {kn} {ty:?} ks{ks} T{n_tok} r{r} t{t}");
                            assert_bits_eq(&li[t * 260..t * 260 + n_out], &li16[t * 260..t * 260 + n_out], &format!("{tag} hc_li"));
                            assert_bits_eq(&cur[t * d..(t + 1) * d], &cur16[t * d..(t + 1) * d], &format!("{tag} cur"));
                        }
                    }
                }
            }
            for t in [0usize, 7, 15] {
                let xn = xn_ref(&res[t * hc_dim..(t + 1) * hc_dim], &nw, d, 1e-6);
                for r in 0..n_out {
                    let (v, a) = dot64(&wdn_d[r * hc_dim..(r + 1) * hc_dim], &xn);
                    let g = li16[t * 260 + r] as f64;
                    assert!((g - 0.25 * v).abs() <= 0.25 * gemv_tol(a) * 1.5, "hcs_down {ty:?} ks{ks} t{t} r{r}: {g} vs {}", 0.25 * v);
                }
                let lo: Vec<f32> = li16[t * 260..t * 260 + 256].iter().map(|v| v * (1.0 / (1.0 + (-v).exp()))).collect();
                for j in (0..d).step_by(3) {
                    let mut want = 0.0f64;
                    let mut bound = 0.0f64;
                    for s in 0..4 {
                        let row = s * d + j;
                        let (g, a) = dot64(&wup_d[row * 256..(row + 1) * 256], &lo);
                        want += xn[row] as f64 * sigmoid64(g);
                        bound += (xn[row] as f64).abs() * (0.25 * gemv_tol(a) + 1e-6);
                    }
                    want *= 0.25;
                    let got = cur16[t * d + j] as f64;
                    assert!((got - want).abs() <= 0.25 * bound + 1e-6 * want.abs() + 1e-7, "hcs_up {ty:?} ks{ks} t{t} j{j}: {got} vs {want}");
                }
            }
        }
    }
}

#[test]
fn hc_prefill_matches_decode() {
    let c = ctx();
    let shape = Q4HcShape::qwen4(2048, 4, 256, 1e-6);
    let (d, hc_dim, n_out) = (2048usize, 8192usize, 260usize);
    let ty = QuantType::Q5K;
    let wdn = rand_weights(ty, n_out, hc_dim, 700);
    let wup = rand_weights(ty, hc_dim, 256, 701);
    let nw: Vec<f32> = Rng::new(702).vec(hc_dim, 1.0).iter().map(|v| 1.0 + 0.5 * v).collect();
    let n_tok = 45usize;
    let res = Rng::new(703).vec(n_tok * hc_dim, 3.0);
    let (wdv, wuv, nwv, resv) = (c.bytes(&wdn), c.bytes(&wup), c.f32s(&nw), c.f32s(&res));
    let (li_d, cur_d) = (c.zeros(n_tok * 260 * 4), c.zeros(n_tok * d * 4));
    let (li_p, cur_p, cur_x) = (c.zeros(n_tok * 260 * 4), c.zeros(n_tok * d * 4), c.zeros(n_tok * d * 4));
    let inv = c.zeros(n_tok * 16);
    let wd = Q4Weight::raw(wdv, ty);
    let wu = Q4Weight::raw(wuv, ty);
    c.run(|cmd| {
        c.k.hc_down(cmd, &resv, &nwv, &wd, &li_d, n_out as u32, &shape, n_tok as u32).unwrap();
        c.k.hc_rms(cmd, &resv, &inv, &shape, n_tok as u32).unwrap();
        cmd.memory_barrier_buffers();
        c.k.hc_up_collapse(cmd, &resv, &nwv, &li_d, &wu, &cur_d, d as u32, &shape, n_tok as u32).unwrap();
        c.k.hc_down_prefill(cmd, &resv, &nwv, &inv, &wd, &li_p, n_out as u32, &shape, n_tok as u32).unwrap();
        // Same hc_li input as the decode form, to compare the up kernels alone.
        c.k.hc_up_collapse_prefill(cmd, &resv, &nwv, &inv, &li_d, &wu, &cur_x, d as u32, &shape, n_tok as u32).unwrap();
        cmd.memory_barrier_buffers();
        c.k.hc_up_collapse_prefill(cmd, &resv, &nwv, &inv, &li_p, &wu, &cur_p, d as u32, &shape, n_tok as u32).unwrap();
    });
    let (a, b) = (read_f32(&li_d, n_tok * 260), read_f32(&li_p, n_tok * 260));
    let scale = a.iter().fold(0.0f32, |m, v| m.max(v.abs())) as f64;
    for t in 0..n_tok {
        for r in 0..n_out {
            let (x, y) = (a[t * 260 + r] as f64, b[t * 260 + r] as f64);
            assert!((x - y).abs() <= 2e-5 * scale, "hc_down prefill t{t} r{r}: {y} vs {x}");
        }
    }
    let (cd, cx) = (read_f32(&cur_d, n_tok * d), read_f32(&cur_x, n_tok * d));
    let scale = cd.iter().fold(0.0f32, |m, v| m.max(v.abs())) as f64;
    for (i, (x, y)) in cd.iter().zip(&cx).enumerate() {
        assert!(((x - y) as f64).abs() <= 1e-5 * scale, "hc_up prefill {i}: {y} vs {x}");
    }
    let cp = read_f32(&cur_p, n_tok * d);
    for (i, (x, y)) in cd.iter().zip(&cp).enumerate() {
        assert!(((x - y) as f64).abs() <= 1e-4 * scale, "hc chain prefill {i}: {y} vs {x}");
    }
    // Narrow row tiles give the bits of hc_down_prefill.
    for tm in [8u32, 16] {
        let li_n = c.zeros(n_tok * 260 * 4);
        c.run(|cmd| c.k.hc_down_narrow(cmd, &resv, &nwv, &inv, &wd, &li_n, n_out as u32, &shape, n_tok as u32, tm).unwrap());
        assert_bits_eq(&read_f32(&li_n, n_tok * 260), &b, &format!("hc_down_narrow tm{tm}"));
    }
    // Stream-split prefill matches hc_down / hc_down_prefill closely for n_tok = 40, 128, 512.
    for &(nt, tm) in &[(40usize, 16u32), (128, 32), (512, 32)] {
        let res_nt = Rng::new(710 + nt as u64).vec(nt * hc_dim, 3.0);
        let res_nv = c.f32s(&res_nt);
        let inv_nt = c.zeros(nt * 16);
        let li_pf = c.zeros(nt * 260 * 4);
        let li_sp = c.zeros(nt * 260 * 4);
        let part_sp = c.zeros(4 * nt * 260 * 4);
        c.run(|cmd| {
            c.k.hc_rms(cmd, &res_nv, &inv_nt, &shape, nt as u32).unwrap();
            cmd.memory_barrier_buffers();
            c.k.hc_down_prefill(cmd, &res_nv, &nwv, &inv_nt, &wd, &li_pf, n_out as u32, &shape, nt as u32).unwrap();
            c.k.hc_down_pf_split(cmd, &res_nv, &nwv, &inv_nt, &wd, &part_sp, &li_sp, n_out as u32, &shape, nt as u32, tm).unwrap();
        });
        let (pfb, spb) = (read_f32(&li_pf, nt * 260), read_f32(&li_sp, nt * 260));
        let scale = pfb.iter().fold(0.0f32, |m, v| m.max(v.abs())) as f64;
        for t in 0..nt {
            for r in 0..n_out {
                let (x, y) = (pfb[t * 260 + r] as f64, spb[t * 260 + r] as f64);
                assert!((x - y).abs() <= 2e-5 * scale, "hc_down_pf_split nt={nt} tm={tm} t{t} r{r}: {y} vs {x}");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Router
// ---------------------------------------------------------------------------

#[test]
fn router_topk_matches_cpu() {
    let c = ctx();
    let (d, n_exp) = (2048usize, 256usize);
    let w = rand_weights(QuantType::F32, n_exp, d, 31);
    let wd = dequant(QuantType::F32, &w, n_exp, d);
    let t_max = 16usize;
    let x = Rng::new(32).vec(t_max * d, 1.0);
    let wv = c.bytes(&w);
    let run = |n_tok: usize, xs: &[f32]| -> (Vec<u32>, Vec<f32>) {
        let xv = c.f32s(xs);
        let logits = c.zeros(n_tok * n_exp * 4);
        let ids = c.zeros(n_tok * 8 * 4);
        let ws = c.zeros(n_tok * 8 * 4);
        c.run(|cmd| {
            c.k.router_topk(cmd, &wv, &xv, d as u32, d as u32, n_exp as u32, 8, &logits, &ids, &ws, n_tok as u32).unwrap()
        });
        (read_u32(&ids, n_tok * 8), read_f32(&ws, n_tok * 8))
    };
    let (ids16, w16) = run(t_max, &x);
    for t in 0..t_max {
        let (ids1, w1) = run(1, &x[t * d..(t + 1) * d]);
        assert_eq!(&ids16[t * 8..t * 8 + 8], &ids1[..], "router ids T16 t{t}");
        assert_bits_eq(&w16[t * 8..t * 8 + 8], &w1, &format!("router w T16 t{t}"));
        // f64 reference.
        let logits: Vec<f64> = (0..n_exp).map(|e| dot64(&wd[e * d..(e + 1) * d], &x[t * d..(t + 1) * d]).0).collect();
        let mx = logits.iter().cloned().fold(f64::MIN, f64::max);
        let ex: Vec<f64> = logits.iter().map(|l| (l - mx).exp()).collect();
        let sum: f64 = ex.iter().sum();
        let mut ranked: Vec<(usize, f64)> = ex.iter().map(|e| e / sum).enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let st: f64 = ranked[..8].iter().map(|r| r.1).sum();
        for k in 0..8 {
            if k + 1 < ranked.len() && (ranked[k].1 - ranked[k + 1].1).abs() < 1e-6 * ranked[k].1 {
                continue; // near tie
            }
            assert_eq!(ids16[t * 8 + k] as usize, ranked[k].0, "router t{t} rank {k}");
            let want = ranked[k].1 / st;
            assert!((w16[t * 8 + k] as f64 - want).abs() <= 1e-5 * want + 1e-7, "router w t{t} k{k}");
        }
    }
}

// ---------------------------------------------------------------------------
// MoE
// ---------------------------------------------------------------------------

struct MoeCase {
    gu_ty: QuantType,
    dn_ty: QuantType,
    sh_ty: QuantType,
    d: usize,
    ff: usize,
    n_exp: usize,
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
    sh_gate: Vec<u8>,
    sh_up: Vec<u8>,
    sh_down: Vec<u8>,
    sh_inp: Vec<f32>,
}

impl MoeCase {
    fn new(gu_ty: QuantType, dn_ty: QuantType, sh_ty: QuantType, d: usize, ff: usize, seed: u64) -> Self {
        let n_exp = 256;
        Self {
            gu_ty,
            dn_ty,
            sh_ty,
            d,
            ff,
            n_exp,
            gate: rand_weights(gu_ty, n_exp * ff, d, seed),
            up: rand_weights(gu_ty, n_exp * ff, d, seed + 1),
            down: rand_weights(dn_ty, n_exp * d, ff, seed + 2),
            sh_gate: rand_weights(sh_ty, ff, d, seed + 3),
            sh_up: rand_weights(sh_ty, ff, d, seed + 4),
            sh_down: rand_weights(sh_ty, d, ff, seed + 5),
            sh_inp: Rng::new(seed + 6).vec(d, 0.05),
        }
    }

    fn weights(&self, c: &Ctx) -> Q4MoeWeights {
        Q4MoeWeights {
            gate_exps: c.bytes(&self.gate),
            up_exps: c.bytes(&self.up),
            down_exps: c.bytes(&self.down),
            gu_ty: self.gu_ty,
            down_ty: self.dn_ty,
            sh_gate: c.bytes(&self.sh_gate),
            sh_up: c.bytes(&self.sh_up),
            sh_down: c.bytes(&self.sh_down),
            sh_ty: self.sh_ty,
            sh_inp: c.f32s(&self.sh_inp),
            d: self.d as u32,
            ff: self.ff as u32,
            n_experts: self.n_exp as u32,
            top_k: 8,
            gu_packed: false,
            down_packed: false,
        }
    }

    /// Dequantized rows of expert e (or the shared expert for e == 256) of gate/up/down.
    fn rows(&self, which: u8, e: usize) -> Vec<f32> {
        let (ty, raw, rows, cols) = match which {
            b'g' if e < 256 => (self.gu_ty, &self.gate, self.ff, self.d),
            b'u' if e < 256 => (self.gu_ty, &self.up, self.ff, self.d),
            b'd' if e < 256 => (self.dn_ty, &self.down, self.d, self.ff),
            b'g' => (self.sh_ty, &self.sh_gate, self.ff, self.d),
            b'u' => (self.sh_ty, &self.sh_up, self.ff, self.d),
            _ => (self.sh_ty, &self.sh_down, self.d, self.ff),
        };
        let rb = ty.row_bytes(cols);
        let es = if e < 256 { e * rows * rb } else { 0 };
        dequant(ty, &raw[es..es + rows * rb], rows, cols)
    }
}

fn rand_topk(n_tok: usize, seed: u64) -> (Vec<u32>, Vec<f32>) {
    let mut rng = Rng::new(seed);
    let mut ids = Vec::new();
    let mut ws = Vec::new();
    for _ in 0..n_tok {
        let mut chosen: Vec<u32> = Vec::new();
        while chosen.len() < 8 {
            // Bias toward a few experts so the grouped path sees shared experts across tokens.
            let e = if rng.uniform() < 0.5 { (rng.next() % 12) as u32 } else { (rng.next() % 256) as u32 };
            if !chosen.contains(&e) {
                chosen.push(e);
            }
        }
        ids.extend_from_slice(&chosen);
        let raw: Vec<f32> = (0..8).map(|_| 0.05 + rng.uniform()).collect();
        let s: f32 = raw.iter().sum();
        ws.extend(raw.iter().map(|v| v / s));
    }
    (ids, ws)
}

struct MoeOut {
    inter: Vec<f32>,
    sh_gate: Vec<f32>,
    res: Vec<f32>,
}

#[allow(clippy::too_many_arguments)]
fn run_moe(c: &Ctx, w: &Q4MoeWeights, cur: &[f32], ids: &[u32], tw: &[f32], res0: &[f32], hc_li: &[f32], n_tok: usize, grouped: bool) -> MoeOut {
    run_moe_k(c, &c.k, w, cur, ids, tw, res0, hc_li, n_tok, grouped)
}

#[allow(clippy::too_many_arguments)]
fn run_moe_k(c: &Ctx, k: &Qwen4QuantKernels, w: &Q4MoeWeights, cur: &[f32], ids: &[u32], tw: &[f32], res0: &[f32], hc_li: &[f32], n_tok: usize, grouped: bool) -> MoeOut {
    let (d, ff) = (w.d as usize, w.ff as usize);
    let shape = Q4HcShape::qwen4(d as u32, 4, 256, 1e-6);
    let curv = c.f32s(cur);
    let idv = c.u32s(ids);
    let twv = c.f32s(tw);
    let resv = c.f32s(res0);
    let hv = c.f32s(hc_li);
    let inter = c.zeros(n_tok * 9 * ff * 4);
    let shg = c.zeros(n_tok * 4);
    let plan = c.zeros(Q4Q_PLAN_WORDS * 4);
    let ys = c.zeros(n_tok * 9 * d * 4);
    c.run(|cmd| {
        if grouped {
            k.moe_plan(cmd, &idv, &plan, 8, n_tok as u32).unwrap();
            cmd.memory_barrier_buffers();
            k.moe_gate_up_grouped(cmd, w, &curv, d as u32, &plan, &inter, &shg, n_tok as u32).unwrap();
            cmd.memory_barrier_buffers();
            k.moe_down_grouped(cmd, w, &inter, &plan, &ys, n_tok as u32).unwrap();
            cmd.memory_barrier_buffers();
            k.moe_combine(cmd, w, &ys, &twv, &shg, &resv, &hv, &shape, n_tok as u32).unwrap();
        } else {
            k.moe_gate_up(cmd, w, &curv, d as u32, &idv, &inter, &shg, n_tok as u32).unwrap();
            cmd.memory_barrier_buffers();
            k.moe_down_combine(cmd, w, &inter, &idv, &twv, &shg, &resv, &hv, &shape, n_tok as u32).unwrap();
        }
    });
    MoeOut {
        inter: read_f32(&inter, n_tok * 9 * ff),
        sh_gate: read_f32(&shg, n_tok),
        res: read_f32(&resv, n_tok * 4 * d),
    }
}

fn check_moe(case: &MoeCase, seed: u64) {
    let c = ctx();
    let w = case.weights(&c);
    let (d, ff) = (case.d, case.ff);
    let t_max = 16usize;
    let cur = Rng::new(seed).vec(t_max * d, 1.0);
    let (ids, tw) = rand_topk(t_max, seed + 1);
    let res0 = Rng::new(seed + 2).vec(t_max * 4 * d, 1.0);
    let hc_li = Rng::new(seed + 3).vec(t_max * 260, 2.0);
    let name = format!("moe {:?}/{:?}/{:?}", case.gu_ty, case.dn_ty, case.sh_ty);

    let per_tok = run_moe(&c, &w, &cur, &ids, &tw, &res0, &hc_li, t_max, false);
    // f64 reference for a few tokens (using the GPU inter / sh_gate for the down stage).
    for t in [0usize, 9, 15] {
        let x = &cur[t * d..(t + 1) * d];
        for k in 0..9 {
            let e = if k < 8 { ids[t * 8 + k] as usize } else { 256 };
            let (g_rows, u_rows) = (case.rows(b'g', e), case.rows(b'u', e));
            for r in (0..ff).step_by(5) {
                let (g, ga) = dot64(&g_rows[r * d..(r + 1) * d], x);
                let (u, ua) = dot64(&u_rows[r * d..(r + 1) * d], x);
                let want = g * sigmoid64(g) * u;
                let bound = 1.2 * u.abs() * gemv_tol(ga) + (g * sigmoid64(g)).abs() * gemv_tol(ua) + 1e-6 * want.abs() + 1e-7;
                let got = per_tok.inter[(t * 9 + k) * ff + r] as f64;
                assert!((got - want).abs() <= bound, "{name} inter t{t} k{k} r{r}: {got} vs {want}");
            }
        }
        let (sg, _) = dot64(&case.sh_inp, x);
        let shg = sigmoid64(sg);
        assert!((per_tok.sh_gate[t] as f64 - shg).abs() <= 1e-6, "{name} sh_gate t{t}");
        let mut downs = Vec::new();
        for k in 0..9 {
            let e = if k < 8 { ids[t * 8 + k] as usize } else { 256 };
            downs.push(case.rows(b'd', e));
        }
        for r in (0..d).step_by(11) {
            let mut ffn = 0.0f64;
            let mut bound = 0.0f64;
            for k in 0..9 {
                let inter = &per_tok.inter[(t * 9 + k) * ff..(t * 9 + k + 1) * ff];
                let (y, a) = dot64(&downs[k][r * ff..(r + 1) * ff], inter);
                let wk = if k < 8 { tw[t * 8 + k] as f64 } else { per_tok.sh_gate[t] as f64 };
                ffn += wk * y;
                bound += wk.abs() * gemv_tol(a);
            }
            for s in 0..4 {
                let wgt = 2.0 * sigmoid64(hc_li[t * 260 + 256 + s] as f64);
                let base = res0[(t * 4 + s) * d + r] as f64;
                let want = base + wgt * ffn;
                let got = per_tok.res[(t * 4 + s) * d + r] as f64;
                assert!((got - want).abs() <= 2.0 * bound + 1e-6 * want.abs() + 1e-6, "{name} res t{t} s{s} r{r}: {got} vs {want}");
            }
        }
    }
    // Bitwise: grouped form == per-token form, and token t of T equals T=1.
    for n_tok in [2usize, 5, 16] {
        let g = run_moe(&c, &w, &cur[..n_tok * d], &ids[..n_tok * 8], &tw[..n_tok * 8], &res0[..n_tok * 4 * d], &hc_li[..n_tok * 260], n_tok, true);
        assert_bits_eq(&g.inter, &per_tok.inter[..n_tok * 9 * ff], &format!("{name} grouped inter T{n_tok}"));
        assert_bits_eq(&g.sh_gate, &per_tok.sh_gate[..n_tok], &format!("{name} grouped sh_gate T{n_tok}"));
        assert_bits_eq(&g.res, &per_tok.res[..n_tok * 4 * d], &format!("{name} grouped res T{n_tok}"));
    }
    let t = 6usize;
    let one = run_moe(&c, &w, &cur[t * d..(t + 1) * d], &ids[t * 8..t * 8 + 8], &tw[t * 8..t * 8 + 8], &res0[t * 4 * d..(t + 1) * 4 * d], &hc_li[t * 260..(t + 1) * 260], 1, false);
    assert_bits_eq(&one.res, &per_tok.res[t * 4 * d..(t + 1) * 4 * d], &format!("{name} T1 vs T16"));
    // The experimental kernel variants (LOOPY_Q4_EXP bits) of the per-token form: same bits.
    {
        let exp = 7u32;
        let mut k = c.k.clone();
        k.exp = exp;
        let v = run_moe_k(&c, &k, &w, &cur, &ids, &tw, &res0, &hc_li, t_max, false);
        let vn = format!("{name} exp{exp}");
        assert_bits_eq(&v.inter, &per_tok.inter, &format!("{vn} inter"));
        assert_bits_eq(&v.sh_gate, &per_tok.sh_gate, &format!("{vn} sh_gate"));
        assert_bits_eq(&v.res, &per_tok.res, &format!("{vn} res"));
        // A 2-token window (variants specific to 2-token pipelines).
        let v2 = run_moe_k(&c, &k, &w, &cur[..2 * d], &ids[..16], &tw[..16], &res0[..8 * d], &hc_li[..2 * 260], 2, false);
        let ff = w.ff as usize;
        assert_bits_eq(&v2.inter[..18 * ff], &per_tok.inter[..18 * ff], &format!("{vn} T2 inter"));
        assert_bits_eq(&v2.sh_gate[..2], &per_tok.sh_gate[..2], &format!("{vn} T2 sh_gate"));
        assert_bits_eq(&v2.res[..8 * d], &per_tok.res[..8 * d], &format!("{vn} T2 res"));
    }
}

/// `moe_gate_up_route` (router top-k in the gate/up prologue) against `router_select` followed by
/// `moe_gate_up`: same ids, weights, inter rows and shared gate, bit for bit, for logits with
/// many exact ties, and token t of a window equals a 1-token call.
#[test]
fn moe_gate_up_route_matches_select() {
    let c = ctx();
    let case = MoeCase::new(QuantType::IQ2XS, QuantType::IQ2S, QuantType::Q6K, 512, 256, 940);
    let w = case.weights(&c);
    let (d, ff) = (case.d, case.ff);
    let t_max = 16usize;
    let cur = Rng::new(941).vec(t_max * d, 1.0);
    // Logits on a coarse grid (ties in value and so in probability); tokens 3 and 4 are all equal
    // or nearly so, token 5 has a huge spread (probabilities that underflow to 0).
    let mut lg: Vec<f32> = Rng::new(942).vec(t_max * 256, 3.0).iter().map(|v| (v * 4.0).round() / 4.0).collect();
    for e in 0..256 {
        lg[3 * 256 + e] = 0.5;
        lg[4 * 256 + e] = if e % 7 == 0 { 1.0 } else { 0.25 };
        lg[5 * 256 + e] = (e as f32 - 128.0) * 3.0;
    }
    let run = |n: usize, t0: usize, fused: bool| -> (Vec<u32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let curv = c.f32s(&cur[t0 * d..(t0 + n) * d]);
        let lv = c.f32s(&lg[t0 * 256..(t0 + n) * 256]);
        let ids = c.zeros(n * 8 * 4);
        let tw = c.zeros(n * 8 * 4);
        let inter = c.zeros(n * 9 * ff * 4);
        let shg = c.zeros(n.next_multiple_of(4) * 4);
        c.run(|cmd| {
            if fused {
                c.k.moe_gate_up_route(cmd, &w, &curv, d as u32, &lv, &ids, &tw, &inter, &shg, n as u32).unwrap();
            } else {
                c.k.router_select(cmd, 256, 8, &lv, &ids, &tw, n as u32).unwrap();
                cmd.memory_barrier_buffers();
                c.k.moe_gate_up(cmd, &w, &curv, d as u32, &ids, &inter, &shg, n as u32).unwrap();
            }
        });
        (read_u32(&ids, n * 8), read_f32(&tw, n * 8), read_f32(&inter, n * 9 * ff), read_f32(&shg, n))
    };
    let (ids_a, tw_a, inter_a, shg_a) = run(t_max, 0, false);
    for &(n, t0) in &[(1usize, 0usize), (1, 3), (1, 4), (1, 5), (2, 0), (2, 3), (3, 4), (16, 0)] {
        let (ids, tw, inter, shg) = run(n, t0, true);
        let name = format!("route n={n} t0={t0}");
        assert_eq!(&ids[..], &ids_a[t0 * 8..(t0 + n) * 8], "{name} ids");
        assert_bits_eq(&tw, &tw_a[t0 * 8..(t0 + n) * 8], &format!("{name} tw"));
        assert_bits_eq(&inter, &inter_a[t0 * 9 * ff..(t0 + n) * 9 * ff], &format!("{name} inter"));
        assert_bits_eq(&shg, &shg_a[t0..t0 + n], &format!("{name} sh_gate"));
    }
}

/// Paired 2-token MoE (`moe_gate_up_route_pair` + `moe_down_combine_pair`) against `moe_gate_up_route`
/// + `moe_down_combine(..., n_tok = 2)` across overlapping, all-identical, and disjoint expert sets:
///   must produce bit-identical `topk_ids`, `topk_w`, `inter`, `sh_gate`, and `res`.
#[test]
fn moe_pair_matches_per_token() {
    let c = ctx();
    let cases = [
        MoeCase::new(QuantType::IQ2XS, QuantType::IQ2S, QuantType::Q6K, 512, 256, 950),
        MoeCase::new(QuantType::IQ2S, QuantType::IQ3XXS, QuantType::Q6K, 512, 256, 960),
        MoeCase::new(QuantType::Q4K, QuantType::Q4K, QuantType::Q4K, 512, 256, 970),
    ];
    for (ci, case) in cases.iter().enumerate() {
        let w = case.weights(&c);
        let (d, ff) = (case.d, case.ff);
        let shape = Q4HcShape::qwen4(d as u32, 4, 256, 1e-6);
        let cur = Rng::new(951 + ci as u64).vec(2 * d, 1.0);
        let res0 = Rng::new(952 + ci as u64).vec(2 * 4 * d, 1.0);
        let hc_li = Rng::new(953 + ci as u64).vec(2 * 260, 2.0);
        let scenarios: [(&str, [u32; 8], [u32; 8]); 3] = [
            ("overlap", [3, 17, 42, 88, 120, 155, 200, 250], [17, 42, 99, 120, 180, 201, 222, 250]),
            ("identical", [5, 11, 29, 64, 101, 144, 199, 240], [5, 11, 29, 64, 101, 144, 199, 240]),
            ("disjoint", [1, 2, 3, 4, 5, 6, 7, 8], [100, 101, 102, 103, 104, 105, 106, 107]),
        ];
        for (sname, e0, e1) in scenarios {
            let mut lg = vec![-10.0f32; 2 * 256];
            for k in 0..8 {
                lg[e0[k] as usize] = 10.0 + k as f32;
                lg[256 + e1[k] as usize] = 12.0 - k as f32;
            }
            let curv = c.f32s(&cur);
            let lv = c.f32s(&lg);
            let hv = c.f32s(&hc_li);

            type MoePairOut = (Vec<u32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);
            let run = |pair: bool| -> MoePairOut {
                let ids = c.zeros(2 * 8 * 4);
                let tw = c.zeros(2 * 8 * 4);
                let inter = c.zeros(2 * 9 * ff * 4);
                let shg = c.zeros(4 * 4);
                let resv = c.f32s(&res0);
                c.run(|cmd| {
                    if pair {
                        c.k.moe_gate_up_route_pair(cmd, &w, &curv, d as u32, &lv, &ids, &tw, &inter, &shg, 2).unwrap();
                        cmd.memory_barrier_buffers();
                        c.k.moe_down_combine_pair(cmd, &w, &inter, &ids, &tw, &shg, &resv, &hv, &shape, 2).unwrap();
                    } else {
                        c.k.moe_gate_up_route(cmd, &w, &curv, d as u32, &lv, &ids, &tw, &inter, &shg, 2).unwrap();
                        cmd.memory_barrier_buffers();
                        c.k.moe_down_combine(cmd, &w, &inter, &ids, &tw, &shg, &resv, &hv, &shape, 2).unwrap();
                    }
                });
                (read_u32(&ids, 16), read_f32(&tw, 16), read_f32(&inter, 2 * 9 * ff), read_f32(&shg, 2), read_f32(&resv, 2 * 4 * d))
            };
            let (ids0, tw0, inter0, shg0, res_a) = run(false);
            let (ids1, tw1, inter1, shg1, res_b) = run(true);
            let label = format!("{:?} {sname}", case.gu_ty);
            assert_eq!(ids1, ids0, "{label} topk_ids");
            assert_bits_eq(&tw1, &tw0, &format!("{label} topk_w"));
            assert_bits_eq(&inter1, &inter0, &format!("{label} inter"));
            assert_bits_eq(&shg1, &shg0, &format!("{label} sh_gate"));
            assert_bits_eq(&res_b, &res_a, &format!("{label} res"));
        }
    }
}

#[test]
fn moe_small_iq2xs_iq2s() {
    check_moe(&MoeCase::new(QuantType::IQ2XS, QuantType::IQ2S, QuantType::Q6K, 512, 256, 900), 901);
}

#[test]
fn moe_small_iq2s_iq3xxs() {
    check_moe(&MoeCase::new(QuantType::IQ2S, QuantType::IQ3XXS, QuantType::Q6K, 512, 256, 910), 911);
}

#[test]
fn moe_small_q4k_mtp() {
    check_moe(&MoeCase::new(QuantType::Q4K, QuantType::Q4K, QuantType::Q4K, 512, 256, 920), 921);
}

#[test]
fn moe_real_shape_iq2xs() {
    check_moe(&MoeCase::new(QuantType::IQ2XS, QuantType::IQ2S, QuantType::Q6K, 2048, 512, 930), 931);
}

// ---------------------------------------------------------------------------
// LM head
// ---------------------------------------------------------------------------

#[test]
fn lm_head_argmax_and_logits() {
    let c = ctx();
    let (vocab, d) = (20011usize, 2048usize);
    let ty = QuantType::Q6K;
    let w = rand_weights(ty, vocab, d, 61);
    let wd = dequant(ty, &w, vocab, d);
    let wv = Q4Weight::raw(c.bytes(&w), ty);
    let t_max = 16usize;
    let x = Rng::new(62).vec(t_max * d, 1.0);
    let run = |n_tok: usize, xs: &[f32], n_rows: usize| -> (Vec<u32>, Vec<f32>) {
        let xv = c.f32s(xs);
        let scratch = c.zeros(Qwen4QuantKernels::lm_head_scratch_bytes(n_tok as u32, n_rows as u32));
        let out = c.zeros(n_tok * 4);
        let logits = c.zeros(n_tok * vocab * 4);
        c.run(|cmd| {
            c.k.lm_head_argmax(cmd, &wv, d as u32, &xv, d as u32, &scratch, &out, n_tok as u32, n_rows as u32).unwrap();
            c.k.lm_head_logits(cmd, &wv, d as u32, vocab as u32, &xv, d as u32, &logits, n_tok as u32).unwrap();
        });
        (read_u32(&out, n_tok), read_f32(&logits, n_tok * vocab))
    };
    let (tok16, log16) = run(t_max, &x, vocab);
    for t in 0..t_max {
        let (tok1, log1) = run(1, &x[t * d..(t + 1) * d], vocab);
        assert_eq!(tok16[t], tok1[0], "lm_head argmax T16 vs T1 t{t}");
        assert_bits_eq(&log16[t * vocab..(t + 1) * vocab], &log1, &format!("logits T16 t{t}"));
        // Argmax equals the argmax of the GPU logits (ties to the lower id).
        let lg = &log16[t * vocab..(t + 1) * vocab];
        let mut best = 0usize;
        for v in 1..vocab {
            if lg[v] > lg[best] {
                best = v;
            }
        }
        assert_eq!(tok16[t] as usize, best, "argmax vs logits t{t}");
        let mut best64 = (0usize, f64::MIN);
        for v in 0..vocab {
            let (val, a) = dot64(&wd[v * d..(v + 1) * d], &x[t * d..(t + 1) * d]);
            assert!((lg[v] as f64 - val).abs() <= gemv_tol(a), "logit t{t} v{v}");
            if val > best64.1 {
                best64 = (v, val);
            }
        }
        let gap = best64.1 - lg[tok16[t] as usize] as f64;
        assert!(gap.abs() < 1e-3, "argmax t{t}: gpu {} f64 {}", tok16[t], best64.0);
    }
    // Prefix scan plus rows copied out of the vocabulary (the MTP draft head's context rows):
    // two stage-1 partial sets merged by `q4o_argmax_merge` give the argmax of the GPU logits over
    // the union, with vocabulary ids. The best row past the prefix is always in the copied set, so
    // the copied rows win for some tokens and the id remap is exercised.
    {
        let ops = loopy_metal::qwen4_ops::Qwen4OpsKernels::new(Arc::new(PipelineCache::new(c.dev.clone())));
        let rb = ty.row_bytes(d);
        let n1 = 5000usize;
        let mut copied_wins = 0;
        for t in 0..6 {
            let lg = &log16[t * vocab..(t + 1) * vocab];
            let tail_best = (n1..vocab).fold(n1, |b, v| if lg[v] > lg[b] { v } else { b }) as u32;
            let mut extra: Vec<u32> = (0..36u32).map(|i| 5003 + i * 397).collect();
            if !extra.contains(&tail_best) {
                extra.push(tail_best);
            }
            let mut ew = Vec::with_capacity(extra.len() * rb);
            for &id in &extra {
                ew.extend_from_slice(&w[id as usize * rb..(id as usize + 1) * rb]);
            }
            let ewv = Q4Weight::raw(c.bytes(&ew), ty);
            let ids = c.u32s(&extra);
            let xv = c.f32s(&x[t * d..(t + 1) * d]);
            let part = c.zeros(Qwen4QuantKernels::lm_head_scratch_bytes(1, vocab as u32));
            let out = c.zeros(16);
            c.run(|cmd| {
                let a = c.k.lm_head_argmax_partials(cmd, &wv, d as u32, &xv, &part, n1 as u32).unwrap();
                let p2 = part.slice(a as usize * 8, part.len - a as usize * 8);
                let b = c.k.lm_head_argmax_partials(cmd, &ewv, d as u32, &xv, &p2, extra.len() as u32).unwrap();
                assert_eq!(b, (extra.len() as u32).div_ceil(16));
                cmd.memory_barrier_buffers();
                ops.argmax_merge(cmd, &part, a, b, &ids, &out, None).unwrap();
            });
            let mut best = 0usize;
            for v in (1..n1).chain(extra.iter().map(|&e| e as usize)) {
                if lg[v] > lg[best] || (lg[v] == lg[best] && v < best) {
                    best = v;
                }
            }
            copied_wins += (best >= n1) as usize;
            assert_eq!(read_u32(&out, 1)[0] as usize, best, "prefix + copied rows argmax t{t}");
        }
        assert!(copied_wins > 0, "no token picked a copied row");
    }
    // Prefix scan (shortlist hook).
    let (tokp, _) = run(2, &x[..2 * d], 1000);
    for t in 0..2 {
        let lg = &log16[t * vocab..t * vocab + 1000];
        let mut best = 0usize;
        for v in 1..1000 {
            if lg[v] > lg[best] {
                best = v;
            }
        }
        assert_eq!(tokp[t] as usize, best, "prefix argmax t{t}");
    }
}

// ---------------------------------------------------------------------------
// Prefill
// ---------------------------------------------------------------------------

#[test]
fn gemm_prefill_all_types() {
    let c = ctx();
    for ty in [
        QuantType::Q6K,
        QuantType::Q5K,
        QuantType::Q4K,
        QuantType::BF16,
        QuantType::F32,
        QuantType::IQ2XS,
        QuantType::IQ3XXS,
        QuantType::IQ3S,
        QuantType::IQ4XS,
        QuantType::Q3K,
    ] {
        for (rows, cols, n_tok) in [(40usize, 256usize, 1usize), (96, 512, 33), (260, 1024, 70)] {
            let w = rand_weights(ty, rows, cols, 70 + rows as u64 + ty as u64);
            let wd = dequant(ty, &w, rows, cols);
            let x = Rng::new(71).vec(n_tok * cols, 1.0);
            let (wv, xv, out) = (c.bytes(&w), c.f32s(&x), c.zeros(n_tok * rows * 4));
            let mat = Q4Mat { w: wv, ty, rows: rows as u32, cols: cols as u32, out: out.clone(), out_stride: rows as u32, ilv: false };
            c.run(|cmd| c.k.gemm_prefill(cmd, &mat, &xv, cols as u32, n_tok as u32, &Q4Epilogue::None).unwrap());
            let got = read_f32(&out, n_tok * rows);
            for t in 0..n_tok {
                for r in 0..rows {
                    let (v, a) = dot64(&wd[r * cols..(r + 1) * cols], &x[t * cols..(t + 1) * cols]);
                    assert!((got[t * rows + r] as f64 - v).abs() <= gemv_tol(a), "gemm {ty:?} {rows}x{cols} T{n_tok} t{t} r{r}");
                }
            }
        }
    }
}

/// v2 MoE prefill: with every expert on the MMA classes the result is bitwise the v1 prefill
/// result; with the GEMV class it stays within f32 rounding of it. Routing is skewed so that the
/// counts cover all classes.
#[test]
fn moe2_prefill_matches_v1() {
    let c = ctx();
    for (gu, dn) in [(QuantType::IQ2XS, QuantType::IQ2S), (QuantType::IQ2S, QuantType::IQ3XXS)] {
        let case = MoeCase::new(gu, dn, QuantType::Q6K, 512, 256, 960);
        let w = case.weights(&c);
        let (d, ff) = (case.d, case.ff);
        for n_tok in [5usize, 40, 150, 600] {
            let cur = Rng::new(961).vec(n_tok * d, 1.0);
            let (ids, tw) = rand_topk(n_tok, 962);
            let (curv, idv, twv) = (c.f32s(&cur), c.u32s(&ids), c.f32s(&tw));
            let hc_li = c.f32s(&Rng::new(964).vec(n_tok * 260, 2.0));
            let res0 = Rng::new(963).vec(n_tok * 4 * d, 1.0);
            let shape = Q4HcShape::qwen4(d as u32, 4, 256, 1e-6);
            let nt = n_tok as u32;
            let run = |v2: Option<(u32, u32, bool)>| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
                let inter = c.zeros(n_tok * 9 * ff * 4);
                let shg = c.zeros(n_tok.next_multiple_of(4) * 4);
                let ys = c.zeros(n_tok * 9 * d * 4);
                let resv = c.f32s(&res0);
                match v2 {
                    None => {
                        let plan = c.zeros(Qwen4QuantKernels::moe_prefill_plan_words(nt, 8) * 4);
                        c.run(|cmd| {
                            c.k.moe_prefill_plan(cmd, &idv, &plan, 8, nt).unwrap();
                            cmd.memory_barrier_buffers();
                            c.k.moe_prefill_gate_up(cmd, &w, &curv, d as u32, &plan, &inter, &shg, nt).unwrap();
                            cmd.memory_barrier_buffers();
                            c.k.moe_prefill_down(cmd, &w, &inter, &plan, &ys, nt).unwrap();
                            cmd.memory_barrier_buffers();
                            c.k.moe_combine(cmd, &w, &ys, &twv, &shg, &resv, &hc_li, &shape, nt).unwrap();
                        });
                    }
                    Some((gv, gv_nt, t64)) => {
                        let plan = c.zeros(Qwen4QuantKernels::moe2_plan_words(nt, 8) * 4);
                        c.run(|cmd| {
                            c.k.moe2_plan(cmd, &w, &idv, &plan, nt, gv, t64).unwrap();
                            cmd.memory_barrier_buffers();
                            c.k.moe2_gate_up(cmd, &w, &curv, d as u32, &plan, &inter, &shg, nt, gv_nt).unwrap();
                            cmd.memory_barrier_buffers();
                            c.k.moe2_down(cmd, &w, &inter, &plan, &ys, nt, gv_nt).unwrap();
                            cmd.memory_barrier_buffers();
                            c.k.moe_combine(cmd, &w, &ys, &twv, &shg, &resv, &hc_li, &shape, nt).unwrap();
                        });
                    }
                }
                (read_f32(&inter, n_tok * 9 * ff), read_f32(&shg, n_tok), read_f32(&resv, n_tok * 4 * d))
            };
            let v1 = run(None);
            let name = format!("moe2 {gu:?}/{dn:?} T{n_tok}");
            for t64 in [false, true] {
                let mma = run(Some((0, 1, t64)));
                assert_bits_eq(&mma.0, &v1.0, &format!("{name} inter (MMA only, t64 {t64})"));
                assert_bits_eq(&mma.1, &v1.1, &format!("{name} sh_gate (MMA only, t64 {t64})"));
                assert_bits_eq(&mma.2, &v1.2, &format!("{name} res (MMA only, t64 {t64})"));
            }
            for gv in [3u32, 8, 1000] {
                let g = run(Some((gv, Qwen4QuantKernels::moe2_gv_nt(gv), true)));
                // The token group cap of the GEMV class never changes the bits.
                for cap in [1u32, 2, 4, 8] {
                    let h = run(Some((gv, cap, true)));
                    assert_bits_eq(&h.0, &g.0, &format!("{name} gv{gv} cap{cap} inter"));
                    assert_bits_eq(&h.2, &g.2, &format!("{name} gv{gv} cap{cap} res"));
                }
                assert_bits_eq(&g.1, &v1.1, &format!("{name} gv{gv} sh_gate"));
                let si = v1.0.iter().fold(0.0f32, |m, v| m.max(v.abs())) as f64;
                for (i, (a, b)) in g.0.iter().zip(&v1.0).enumerate() {
                    assert!(((a - b) as f64).abs() <= 1e-5 * si, "{name} gv{gv} inter {i}: {a} vs {b}");
                }
                let sr = v1.2.iter().fold(0.0f32, |m, v| m.max(v.abs())) as f64;
                for (i, (a, b)) in g.2.iter().zip(&v1.2).enumerate() {
                    assert!(((a - b) as f64).abs() <= 1e-5 * sr, "{name} gv{gv} res {i}: {a} vs {b}");
                }
            }
        }
    }
}

/// Every tile of `q4q_gemm_pf` gives the bits of the original 32x32 prefill GEMM.
#[test]
fn gemm_prefill_tiles_bitwise() {
    let c = ctx();
    for ty in [QuantType::Q6K, QuantType::Q5K, QuantType::BF16, QuantType::F32, QuantType::IQ2XS] {
        for (rows, cols, n_tok) in [(40usize, 256usize, 1usize), (200, 512, 97), (64, 1024, 130)] {
            let w = rand_weights(ty, rows, cols, 300 + rows as u64 + ty as u64);
            let x = Rng::new(301).vec(n_tok * cols, 1.0);
            let (wv, xv) = (c.bytes(&w), c.f32s(&x));
            let hc_li = c.f32s(&Rng::new(302).vec(n_tok * 260, 1.0));
            let shape = Q4HcShape::qwen4(rows as u32, 4, 256, 1e-6);
            for hc in [false, true] {
                let n_out = if hc { n_tok * 4 * rows } else { n_tok * rows };
                let stride = if hc { 4 * rows } else { rows };
                let mut outs = Vec::new();
                for tile in [0u32, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11] {
                    let out = c.f32s(&Rng::new(303).vec(n_out, 1.0));
                    let mat = Q4Mat { w: wv.clone(), ty, rows: rows as u32, cols: cols as u32, out: out.clone(), out_stride: stride as u32, ilv: false };
                    let epi = if hc { Q4Epilogue::HcCombine { hc_li: hc_li.clone(), shape } } else { Q4Epilogue::None };
                    c.run(|cmd| c.k.gemm_prefill_tiled(cmd, &mat, &xv, cols as u32, n_tok as u32, &epi, tile).unwrap());
                    outs.push(read_f32(&out, n_out));
                }
                for tile in 1..outs.len() {
                    assert_bits_eq(&outs[tile], &outs[0], &format!("gemm tile {tile} {ty:?} {rows}x{cols} T{n_tok} hc={hc}"));
                }
            }
        }
    }
}

/// The 4, 8 and 16 rows-per-half GEMV against the f64 reference, with ragged row counts.
#[test]
fn gemv_wide_all_types() {
    let c = ctx();
    for ty in [
        QuantType::Q6K,
        QuantType::Q4K,
        QuantType::Q3K,
        QuantType::Q4_0,
        QuantType::F32,
        QuantType::IQ2XS,
        QuantType::IQ2S,
        QuantType::IQ3XXS,
        QuantType::IQ3S,
        QuantType::IQ4XS,
    ] {
        for (rows, cols) in [(37usize, 256usize), (130, 1024), (2050, 2048), (700, 5376)] {
            let w = rand_weights(ty, rows, cols, 950 + rows as u64 + ty as u64);
            let wd = dequant(ty, &w, rows, cols);
            let x = Rng::new(951).vec(cols, 1.0);
            let (wv, xv, out) = (c.bytes(&w), c.f32s(&x), c.zeros(rows * 4));
            // The weight view must outlive the command buffer, so the matrix holds a clone.
            let mat = Q4Mat { w: wv.clone(), ty, rows: rows as u32, cols: cols as u32, out: out.clone(), out_stride: rows as u32, ilv: false };
            for rph in [4u32, 8, 16] {
                c.run(|cmd| c.k.gemv_wide(cmd, std::slice::from_ref(&mat), &xv, cols as u32, rph).unwrap());
                let got = read_f32(&out, rows);
                for r in 0..rows {
                    let (v, a) = dot64(&wd[r * cols..(r + 1) * cols], &x);
                    assert!((got[r] as f64 - v).abs() <= gemv_tol(a), "gemv wide{rph} {ty:?} {rows}x{cols} r{r}: {} vs {v}", got[r]);
                }
            }
        }
    }
}

/// Q8_0 on `mmh_multi` with a column count that is a multiple of 64 and not of 128 or 256 (the
/// 2112 columns of the Gemma 4 26B-A4B MLP down projection): the 64-column tiles take it, the
/// 128-column tiles refuse it.
#[test]
fn mmh_q8_0_odd_columns() {
    let c = ctx();
    let (ty, rows, cols) = (QuantType::Q8_0, 70usize, 2112usize);
    for n_tok in [64usize, 131] {
        let w = rand_weights(ty, rows, cols, 977);
        let wd = dequant(ty, &w, rows, cols);
        let x = Rng::new(978).vec(n_tok * cols, 1.0);
        let (wv, xv) = (c.bytes(&w), c.f32s(&x));
        let xr: Vec<f32> = x.iter().map(|v| f16::from_f32(*v).to_f32()).collect();
        let wr: Vec<f32> = wd.iter().map(|v| f16::from_f32(*v).to_f32()).collect();
        let xh = c.zeros(Qwen4QuantKernels::mmh_halves(cols as u32, n_tok as u32) * 2);
        c.run(|cmd| c.k.to_half(cmd, &xv, &xh, cols as u32, n_tok as u32).unwrap());
        let mut base: Vec<f32> = Vec::new();
        for (rg, ks) in [(1u32, 4u32), (2, 4)] {
            let out = c.zeros(n_tok * rows * 4);
            let mat = Q4Mat { w: wv.clone(), ty, rows: rows as u32, cols: cols as u32, out: out.clone(), out_stride: rows as u32, ilv: false };
            c.run(|cmd| c.k.mmh_multi(cmd, std::slice::from_ref(&mat), &xh, cols as u32, n_tok as u32, rg, ks, 1, None).unwrap());
            let got = read_f32(&out, n_tok * rows);
            for t in 0..n_tok {
                for r in 0..rows {
                    let (v, a) = dot64(&wr[r * cols..(r + 1) * cols], &xr[t * cols..(t + 1) * cols]);
                    assert!((got[t * rows + r] as f64 - v).abs() <= gemv_tol(a), "mmh Q8_0 T{n_tok} rg{rg} t{t} r{r}: {} vs {v}", got[t * rows + r]);
                }
            }
            if base.is_empty() {
                base = got;
            } else {
                assert_bits_eq(&got, &base, "mmh Q8_0 rg2 vs rg1");
            }
        }
        let out = c.zeros(n_tok * rows * 4);
        let mat = Q4Mat { w: wv.clone(), ty, rows: rows as u32, cols: cols as u32, out, out_stride: rows as u32, ilv: false };
        let cmd = CommandBatch::begin_concurrent(&c.dev, None, Some("q4q_test")).unwrap();
        assert!(c.k.mmh_multi(&cmd, std::slice::from_ref(&mat), &xh, cols as u32, n_tok as u32, 1, 8, 2, None).is_err());
        cmd.commit_and_wait().unwrap();
        assert!(!Qwen4QuantKernels::supports(ty) && Qwen4QuantKernels::mmh_supports(ty));
    }
}

/// `mma_multi_tiled` against the f64 reference for every type and tile, with a ragged row count
/// and token windows that leave the last tiles partly empty. A token has the same bits in every
/// window and tile at a fixed K split.
#[test]
fn mmh_all_types() {
    let c = ctx();
    for ty in [QuantType::Q4_0, QuantType::BF16, QuantType::F32, QuantType::IQ2XS, QuantType::IQ2S, QuantType::IQ3XXS, QuantType::IQ3S, QuantType::IQ4XS, QuantType::Q6K, QuantType::Q8_0] {
        for (rows, cols, n_tok) in [(40usize, 256usize, 1usize), (97, 512, 70), (260, 1024, 129)] {
            let w = rand_weights(ty, rows, cols, 940 + rows as u64 + ty as u64);
            let wd = dequant(ty, &w, rows, cols);
            let x = Rng::new(941).vec(n_tok * cols, 1.0);
            let (wv, xv) = (c.bytes(&w), c.f32s(&x));
            // The kernel rounds the inputs to f16, and the weights too unless it stages them as
            // integers (IQ and Q6_K).
            let xr: Vec<f32> = x.iter().map(|v| f16::from_f32(*v).to_f32()).collect();
            let iq = matches!(ty, QuantType::IQ2XS | QuantType::IQ2S | QuantType::IQ3XXS | QuantType::IQ3S | QuantType::IQ4XS | QuantType::Q6K);
            let wr: Vec<f32> = if iq { wd.clone() } else { wd.iter().map(|v| f16::from_f32(*v).to_f32()).collect() };
            let xh = c.zeros(Qwen4QuantKernels::mmh_halves(cols as u32, n_tok as u32) * 2);
            c.run(|cmd| c.k.to_half(cmd, &xv, &xh, cols as u32, n_tok as u32).unwrap());
            let mut base: Vec<f32> = Vec::new();
            for (rg, ks, tt) in [(2u32, 4u32, 1u32), (1, 4, 1), (1, 8, 1), (1, 8, 2)] {
                let out = c.zeros(n_tok * rows * 4 + 64);
                let out2 = c.zeros(n_tok * rows * 4);
                let mat = Q4Mat { w: wv.clone(), ty, rows: rows as u32, cols: cols as u32, out: out.clone(), out_stride: rows as u32, ilv: false };
                let mat2 = Q4Mat { out: out2.clone(), ..mat.clone() };
                c.run(|cmd| c.k.mmh_multi(cmd, &[mat.clone(), mat2], &xh, cols as u32, n_tok as u32, rg, ks, tt, None).unwrap());
                let got = read_f32(&out, n_tok * rows + 16);
                for t in 0..n_tok {
                    for r in 0..rows {
                        // Against the rounded operands the kernel is as exact as the f32 kernels.
                        let (v, a) = dot64(&wr[r * cols..(r + 1) * cols], &xr[t * cols..(t + 1) * cols]);
                        // IQ4_XS and Q6_K integers above 2048 round to even as halves.
                        let tol = if matches!(ty, QuantType::IQ4XS | QuantType::Q6K) { 3e-4 * a + 1e-5 } else { gemv_tol(a) };
                        assert!((got[t * rows + r] as f64 - v).abs() <= tol, "mmh {ty:?} {rows}x{cols} T{n_tok} rg{rg} ks{ks} tt{tt} t{t} r{r}: {} vs {v}", got[t * rows + r]);
                        let (v, a) = dot64(&wd[r * cols..(r + 1) * cols], &x[t * cols..(t + 1) * cols]);
                        assert!((got[t * rows + r] as f64 - v).abs() <= 1e-4 * a + 1e-5, "mmh {ty:?} {rows}x{cols} T{n_tok} rg{rg} ks{ks} tt{tt} t{t} r{r}: {} vs unrounded {v}", got[t * rows + r]);
                    }
                }
                assert!(got[n_tok * rows..].iter().all(|v| *v == 0.0), "mmh {ty:?} wrote past the output");
                assert_bits_eq(&read_f32(&out2, n_tok * rows), &got[..n_tok * rows], &format!("mmh {ty:?} second matrix"));
                // The tile shape does not change the bits.
                if base.is_empty() {
                    base = got[..n_tok * rows].to_vec();
                } else {
                    assert_bits_eq(&got[..n_tok * rows], &base, &format!("mmh {ty:?} rg{rg} ks{ks} tt{tt} vs rg2 ks4"));
                }
            }
            // Column chunks summed by separate threadgroups, into an output with a wider stride.
            for nk in [2u32, 4] {
                let stride = rows + 4;
                let out = c.zeros(n_tok * stride * 4);
                let mat = Q4Mat { w: wv.clone(), ty, rows: rows as u32, cols: cols as u32, out: out.clone(), out_stride: stride as u32, ilv: false };
                if !Qwen4QuantKernels::mmh_can_split(&mat, nk) {
                    continue;
                }
                let parts = c.zeros(Qwen4QuantKernels::mmh_split_bytes(rows as u32, n_tok as u32, nk));
                c.run(|cmd| c.k.mmh_multi(cmd, std::slice::from_ref(&mat), &xh, cols as u32, n_tok as u32, 1, 4, 1, Some((&parts, nk))).unwrap());
                let got = read_f32(&out, n_tok * stride);
                // The wide tile sums the chunks to the same bits.
                let out_w = c.zeros(n_tok * stride * 4);
                let mat_w = Q4Mat { out: out_w.clone(), ..mat.clone() };
                c.run(|cmd| c.k.mmh_multi(cmd, std::slice::from_ref(&mat_w), &xh, cols as u32, n_tok as u32, 1, 8, 2, Some((&parts, nk))).unwrap());
                assert_bits_eq(&read_f32(&out_w, n_tok * stride), &got, &format!("mmh split{nk} {ty:?} tt2"));
                let _ = &got;
                let got = read_f32(&out, n_tok * stride);
                for t in 0..n_tok {
                    for r in 0..rows {
                        let (v, a) = dot64(&wr[r * cols..(r + 1) * cols], &xr[t * cols..(t + 1) * cols]);
                        // IQ4_XS and Q6_K integers above 2048 round to even as halves.
                        let tol = if matches!(ty, QuantType::IQ4XS | QuantType::Q6K) { 3e-4 * a + 1e-5 } else { gemv_tol(a) };
                        assert!((got[t * stride + r] as f64 - v).abs() <= tol, "mmh split{nk} {ty:?} {rows}x{cols} T{n_tok} t{t} r{r}: {} vs {v}", got[t * stride + r]);
                    }
                    assert!(got[t * stride + rows..(t + 1) * stride].iter().all(|v| *v == 0.0), "mmh split{nk} {ty:?} wrote between rows");
                }
            }
        }
    }
}

#[test]
fn mma_all_types() {
    let c = ctx();
    for ty in [
        QuantType::Q6K,
        QuantType::Q5K,
        QuantType::Q4K,
        QuantType::Q3K,
        QuantType::Q4_0,
        QuantType::BF16,
        QuantType::F32,
        QuantType::IQ2XS,
        QuantType::IQ2S,
        QuantType::IQ3XXS,
        QuantType::IQ3S,
        QuantType::IQ4XS,
    ] {
        for (rows, cols, n_tok) in [(40usize, 256usize, 1usize), (97, 512, 5), (260, 1024, 19)] {
            let w = rand_weights(ty, rows, cols, 900 + rows as u64 + ty as u64);
            let wd = dequant(ty, &w, rows, cols);
            let x = Rng::new(901).vec(n_tok * cols, 1.0);
            let (wv, xv) = (c.bytes(&w), c.f32s(&x));
            let run = |n: usize, nr: u32, rt: u32, nsg: u32| -> Vec<f32> {
                let out = c.zeros(n * rows * 4);
                let mat = Q4Mat { w: wv.clone(), ty, rows: rows as u32, cols: cols as u32, out: out.clone(), out_stride: rows as u32, ilv: false };
                c.run(|cmd| c.k.mma_multi_tiled(cmd, &[mat], &xv, cols as u32, n as u32, nr, rt, nsg, false).unwrap());
                read_f32(&out, n * rows)
            };
            for nsg in [1u32, 2, 4] {
                let base = run(n_tok, 1, 1, nsg);
                for t in 0..n_tok {
                    for r in 0..rows {
                        let (v, a) = dot64(&wd[r * cols..(r + 1) * cols], &x[t * cols..(t + 1) * cols]);
                        assert!((base[t * rows + r] as f64 - v).abs() <= gemv_tol(a), "mma {ty:?} {rows}x{cols} T{n_tok} nsg{nsg} t{t} r{r}");
                    }
                }
                for (nr, rt) in [(2u32, 1u32), (4, 1), (1, 2), (4, 2), (2, 4), (1, 8), (4, 8)] {
                    assert_bits_eq(&run(n_tok, nr, rt, nsg), &base, &format!("mma {ty:?} {rows}x{cols} T{n_tok} nsg{nsg} nr{nr} rt{rt}"));
                }
                if n_tok > 1 {
                    let one = run(1, 2, 1, nsg);
                    assert_bits_eq(&one, &base[..rows], &format!("mma {ty:?} {rows}x{cols} window 1 vs {n_tok} nsg{nsg}"));
                }
            }
        }
    }
    // Half matrices: f16 rounding of weights and inputs, f32 sums.
    for ty in [QuantType::IQ2S, QuantType::IQ3XXS, QuantType::IQ3S, QuantType::IQ4XS, QuantType::Q4K, QuantType::F32] {
        let (rows, cols, n_tok) = (130usize, 1024usize, 11usize);
        let w = rand_weights(ty, rows, cols, 930 + ty as u64);
        let wd = dequant(ty, &w, rows, cols);
        let x = Rng::new(931).vec(n_tok * cols, 1.0);
        let (wv, xv) = (c.bytes(&w), c.f32s(&x));
        for (nr, rt) in [(4u32, 1u32), (2, 8)] {
            let out = c.zeros(n_tok * rows * 4);
            let mat = Q4Mat { w: wv.clone(), ty, rows: rows as u32, cols: cols as u32, out: out.clone(), out_stride: rows as u32, ilv: false };
            c.run(|cmd| c.k.mma_multi_tiled(cmd, &[mat], &xv, cols as u32, n_tok as u32, nr, rt, 2, true).unwrap());
            let got = read_f32(&out, n_tok * rows);
            for t in 0..n_tok {
                for r in 0..rows {
                    let (v, a) = dot64(&wd[r * cols..(r + 1) * cols], &x[t * cols..(t + 1) * cols]);
                    assert!((got[t * rows + r] as f64 - v).abs() <= 1e-3 * a + 1e-5, "mma half {ty:?} nr{nr} rt{rt} t{t} r{r}: {} vs {v}", got[t * rows + r]);
                }
            }
        }
    }
    // Two types and four matrices in one dispatch.
    let (cols, n_tok) = (512usize, 6usize);
    let specs = [(QuantType::IQ2S, 100usize), (QuantType::IQ3XXS, 37), (QuantType::IQ2S, 64), (QuantType::IQ3XXS, 9)];
    let x = Rng::new(911).vec(n_tok * cols, 1.0);
    let xv = c.f32s(&x);
    let ws: Vec<Vec<u8>> = specs.iter().enumerate().map(|(i, (ty, rows))| rand_weights(*ty, *rows, cols, 920 + i as u64)).collect();
    let outs: Vec<BufferView> = specs.iter().map(|(_, rows)| c.zeros(n_tok * rows * 4)).collect();
    let mats: Vec<Q4Mat> = specs
        .iter()
        .zip(&ws)
        .zip(&outs)
        .map(|(((ty, rows), w), o)| Q4Mat { w: c.bytes(w), ty: *ty, rows: *rows as u32, cols: cols as u32, out: o.clone(), out_stride: *rows as u32, ilv: false })
        .collect();
    c.run(|cmd| c.k.mma_multi_tiled(cmd, &mats, &xv, cols as u32, n_tok as u32, 2, 1, 2, false).unwrap());
    for (((ty, rows), w), o) in specs.iter().zip(&ws).zip(&outs) {
        let wd = dequant(*ty, w, *rows, cols);
        let got = read_f32(o, n_tok * rows);
        for t in 0..n_tok {
            for r in 0..*rows {
                let (v, a) = dot64(&wd[r * cols..(r + 1) * cols], &x[t * cols..(t + 1) * cols]);
                assert!((got[t * rows + r] as f64 - v).abs() <= gemv_tol(a), "mma multi {ty:?} rows {rows} t{t} r{r}");
            }
        }
    }
}

#[test]
fn gemm_batch_tiles_match_gemv() {
    let c = ctx();
    for ty in [QuantType::Q6K, QuantType::Q5K, QuantType::Q4K, QuantType::BF16, QuantType::F32] {
        for &(rows, cols, n_tok) in &[(256usize, 2048usize, 5usize), (1024, 2048, 8), (512, 2048, 12), (2048, 2048, 16)] {
            let w = rand_weights(ty, rows, cols, 400 + rows as u64 + ty as u64 + n_tok as u64);
            let x = Rng::new(401).vec(n_tok * cols, 1.0);
            let (wv, xv) = (c.bytes(&w), c.f32s(&x));
            let hc_li = c.f32s(&Rng::new(402).vec(n_tok * 260, 1.0));
            let shape = Q4HcShape::qwen4(rows as u32, 4, 256, 1e-6);
            let res0 = Rng::new(403).vec(n_tok * 4 * rows, 0.5);
            for hc in [false, true] {
                let n_out = if hc { n_tok * 4 * rows } else { n_tok * rows };
                let stride = if hc { 4 * rows } else { rows };
                let out_ref = if hc { c.f32s(&res0) } else { c.zeros(n_out * 4) };
                let epi_ref = if hc { Q4Epilogue::HcCombine { hc_li: hc_li.clone(), shape } } else { Q4Epilogue::None };
                let mat_ref = Q4Mat { w: wv.clone(), ty, rows: rows as u32, cols: cols as u32, out: out_ref.clone(), out_stride: stride as u32, ilv: false };
                c.run(|cmd| c.k.gemv_multi(cmd, &[mat_ref], &xv, cols as u32, n_tok as u32, &epi_ref).unwrap());
                let g_ref = read_f32(&out_ref, n_out);

                for tile in [8u32, 9, 10, 11] {
                    let out = if hc { c.f32s(&res0) } else { c.zeros(n_out * 4) };
                    let epi = if hc { Q4Epilogue::HcCombine { hc_li: hc_li.clone(), shape } } else { Q4Epilogue::None };
                    let mat = Q4Mat { w: wv.clone(), ty, rows: rows as u32, cols: cols as u32, out: out.clone(), out_stride: stride as u32, ilv: false };
                    c.run(|cmd| c.k.gemm_prefill_tiled(cmd, &mat, &xv, cols as u32, n_tok as u32, &epi, tile).unwrap());
                    let g = read_f32(&out, n_out);
                    let scale = g_ref.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
                    let worst = g.iter().zip(&g_ref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    assert!(worst / scale < 1e-5, "batch tile {tile} {ty:?} {rows}x{cols} T{n_tok} hc={hc}: rel diff {}", worst / scale);
                }
                let out_b = if hc { c.f32s(&res0) } else { c.zeros(n_out * 4) };
                let epi_b = if hc { Q4Epilogue::HcCombine { hc_li: hc_li.clone(), shape } } else { Q4Epilogue::None };
                let mat_b = Q4Mat { w: wv.clone(), ty, rows: rows as u32, cols: cols as u32, out: out_b.clone(), out_stride: stride as u32, ilv: false };
                c.run(|cmd| c.k.gemm_batch(cmd, &mat_b, &xv, cols as u32, n_tok as u32, &epi_b).unwrap());
                let gb = read_f32(&out_b, n_out);
                let scale = g_ref.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
                let worst = gb.iter().zip(&g_ref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(worst / scale < 1e-5, "gemm_batch {ty:?} {rows}x{cols} T{n_tok} hc={hc}: rel diff {}", worst / scale);
            }
        }
    }
}

#[test]
fn moe_prefill_matches_decode() {
    let c = ctx();
    let case = MoeCase::new(QuantType::IQ2XS, QuantType::IQ2S, QuantType::Q6K, 512, 256, 950);
    let w = case.weights(&c);
    let (d, ff) = (case.d, case.ff);
    let n_tok = 45usize;
    let cur = Rng::new(951).vec(n_tok * d, 1.0);
    let (ids, tw) = rand_topk(n_tok, 952);
    let res0 = Rng::new(953).vec(n_tok * 4 * d, 1.0);
    let hc_li = Rng::new(954).vec(n_tok * 260, 2.0);
    let shape = Q4HcShape::qwen4(d as u32, 4, 256, 1e-6);
    let dec = run_moe(&c, &w, &cur, &ids, &tw, &res0, &hc_li, n_tok, false);
    let (curv, idv, twv, resv, hv) = (c.f32s(&cur), c.u32s(&ids), c.f32s(&tw), c.f32s(&res0), c.f32s(&hc_li));
    let plan = c.zeros(Qwen4QuantKernels::moe_prefill_plan_words(n_tok as u32, 8) * 4);
    let inter = c.zeros(n_tok * 9 * ff * 4);
    let shg = c.zeros(n_tok * 4);
    let ys = c.zeros(n_tok * 9 * d * 4);
    c.run(|cmd| {
        c.k.moe_prefill_plan(cmd, &idv, &plan, 8, n_tok as u32).unwrap();
        cmd.memory_barrier_buffers();
        c.k.moe_prefill_gate_up(cmd, &w, &curv, d as u32, &plan, &inter, &shg, n_tok as u32).unwrap();
        cmd.memory_barrier_buffers();
        c.k.moe_prefill_down(cmd, &w, &inter, &plan, &ys, n_tok as u32).unwrap();
        cmd.memory_barrier_buffers();
        c.k.moe_combine(cmd, &w, &ys, &twv, &shg, &resv, &hv, &shape, n_tok as u32).unwrap();
    });
    let inter_p = read_f32(&inter, n_tok * 9 * ff);
    let res_p = read_f32(&resv, n_tok * 4 * d);
    let shg_p = read_f32(&shg, n_tok);
    assert_bits_eq(&shg_p, &dec.sh_gate, "prefill sh_gate");
    let scale_i = dec.inter.iter().fold(0.0f32, |m, v| m.max(v.abs())) as f64;
    for (i, (a, b)) in inter_p.iter().zip(&dec.inter).enumerate() {
        assert!(((a - b) as f64).abs() <= 1e-4 * scale_i, "prefill inter {i}: {a} vs {b}");
    }
    let scale_r = dec.res.iter().fold(0.0f32, |m, v| m.max(v.abs())) as f64;
    for (i, (a, b)) in res_p.iter().zip(&dec.res).enumerate() {
        assert!(((a - b) as f64).abs() <= 1e-4 * scale_r, "prefill res {i}: {a} vs {b}");
    }
}

#[test]
fn hc_packed_matches_raw_bitwise() {
    let c = ctx();
    let (d, hc_dim) = (2048usize, 8192usize);
    let shape = Q4HcShape::qwen4(d as u32, 4, 256, 1e-6);
    for (ty, n_out) in [(QuantType::Q5K, 260usize), (QuantType::Q6K, 256), (QuantType::Q4K, 256)] {
        let ggml_ty = to_ggml(ty);
        let wdn_raw = rand_weights(ty, n_out, hc_dim, 810 + ty as u64);
        let wup_raw = rand_weights(ty, hc_dim, 256, 820 + ty as u64);
        let stream_rb = ty.row_bytes(d);
        let stream_stride = (n_out * stream_rb).div_ceil(64) * 64;
        let mut wdn_pack = vec![0u8; 4 * stream_stride];
        pack_qwen4_hc_down_stream(ggml_ty, &wdn_raw, n_out, hc_dim, 4, stream_stride, &mut wdn_pack);
        let mut wup_pack = vec![0u8; wup_raw.len()];
        pack_qwen4_hc_up_col_major(ggml_ty, &wup_raw, hc_dim, 256, 4, &mut wup_pack);

        let wd_raw = Q4Weight::raw(c.bytes(&wdn_raw), ty);
        let wu_raw = Q4Weight::raw(c.bytes(&wup_raw), ty);
        let wd_pk = Q4Weight { view: c.bytes(&wdn_pack), ty, packed: true };
        let wu_pk = Q4Weight { view: c.bytes(&wup_pack), ty, packed: true };
        let nw: Vec<f32> = Rng::new(830).vec(hc_dim, 1.0).iter().map(|v| 1.0 + 0.5 * v).collect();
        let nwv = c.f32s(&nw);

        for n_tok in [1usize, 2, 4, 16] {
            let resv = c.f32s(&Rng::new(840 + n_tok as u64).vec(n_tok * hc_dim, 3.0));
            let (li_r, cur_r) = (c.zeros(n_tok * 260 * 4), c.zeros(n_tok * d * 4));
            let (li_p, cur_p) = (c.zeros(n_tok * 260 * 4), c.zeros(n_tok * d * 4));
            c.run(|cmd| {
                c.k.hc_down(cmd, &resv, &nwv, &wd_raw, &li_r, n_out as u32, &shape, n_tok as u32).unwrap();
                c.k.hc_down(cmd, &resv, &nwv, &wd_pk, &li_p, n_out as u32, &shape, n_tok as u32).unwrap();
                cmd.memory_barrier_buffers();
                c.k.hc_up_collapse(cmd, &resv, &nwv, &li_r, &wu_raw, &cur_r, d as u32, &shape, n_tok as u32).unwrap();
                c.k.hc_up_collapse(cmd, &resv, &nwv, &li_p, &wu_pk, &cur_p, d as u32, &shape, n_tok as u32).unwrap();
            });
            assert_bits_eq(&read_f32(&li_p, n_tok * 260), &read_f32(&li_r, n_tok * 260), &format!("hc_down pack {ty:?} T{n_tok}"));
            assert_bits_eq(&read_f32(&cur_p, n_tok * d), &read_f32(&cur_r, n_tok * d), &format!("hc_up pack {ty:?} T{n_tok}"));

            // Hoisted norm path
            let (inv_r, xn_r, lo_r, li_xr, cur_xr) = (
                c.zeros(n_tok * 16), c.zeros(n_tok * hc_dim * 4), c.zeros(n_tok * 256 * 4),
                c.zeros(n_tok * 260 * 4), c.zeros(n_tok * d * 4),
            );
            let (inv_p, xn_p, lo_p, li_xp, cur_xp) = (
                c.zeros(n_tok * 16), c.zeros(n_tok * hc_dim * 4), c.zeros(n_tok * 256 * 4),
                c.zeros(n_tok * 260 * 4), c.zeros(n_tok * d * 4),
            );
            c.run(|cmd| {
                c.k.hc_norm(cmd, &resv, &nwv, &xn_r, &inv_r, &shape, n_tok as u32).unwrap();
                c.k.hc_norm(cmd, &resv, &nwv, &xn_p, &inv_p, &shape, n_tok as u32).unwrap();
                cmd.memory_barrier_buffers();
                c.k.hc_down_xn(cmd, &xn_r, &wd_raw, &li_xr, &lo_r, n_out as u32, &shape, n_tok as u32, 2).unwrap();
                c.k.hc_down_xn(cmd, &xn_p, &wd_pk, &li_xp, &lo_p, n_out as u32, &shape, n_tok as u32, 2).unwrap();
                cmd.memory_barrier_buffers();
                c.k.hc_up_xn(cmd, &xn_r, &lo_r, &wu_raw, &cur_xr, d as u32, &shape, n_tok as u32).unwrap();
                c.k.hc_up_xn(cmd, &xn_p, &lo_p, &wu_pk, &cur_xp, d as u32, &shape, n_tok as u32).unwrap();
            });
            assert_bits_eq(&read_f32(&li_xp, n_tok * 260), &read_f32(&li_xr, n_tok * 260), &format!("hc_down_xn pack {ty:?} T{n_tok}"));
            assert_bits_eq(&read_f32(&cur_xp, n_tok * d), &read_f32(&cur_xr, n_tok * d), &format!("hc_up_xn pack {ty:?} T{n_tok}"));

            // Split-stream hcs_down + hcs_up + hcs_fused + hcs_down_fin + hcs_up_lo
            let (part_r, inv_sr, li_sr, cur_sr) = (c.zeros(n_tok * 4 * 260 * 4), c.zeros(n_tok * 16), c.zeros(n_tok * 260 * 4), c.zeros(n_tok * d * 4));
            let (part_p, inv_sp, li_sp, cur_sp) = (c.zeros(n_tok * 4 * 260 * 4), c.zeros(n_tok * 16), c.zeros(n_tok * 260 * 4), c.zeros(n_tok * d * 4));
            let (sync, lo_f) = (c.zeros(64 * 16), c.zeros(n_tok * 256 * 4));
            let (li_f, cur_f, li_t, cur_t) = (c.zeros(n_tok * 260 * 4), c.zeros(n_tok * d * 4), c.zeros(n_tok * 260 * 4), c.zeros(n_tok * d * 4));
            c.run(|cmd| {
                c.k.hcs_down(cmd, &resv, &nwv, &wd_raw, &part_r, &inv_sr, n_out as u32, &shape, n_tok as u32, 2, 2).unwrap();
                c.k.hcs_down(cmd, &resv, &nwv, &wd_pk, &part_p, &inv_sp, n_out as u32, &shape, n_tok as u32, 2, 2).unwrap();
                cmd.memory_barrier_buffers();
                c.k.hcs_up(cmd, &resv, &nwv, &part_r, &inv_sr, &li_sr, &wu_raw, &cur_sr, d as u32, n_out as u32, &shape, n_tok as u32, 2).unwrap();
                c.k.hcs_up(cmd, &resv, &nwv, &part_p, &inv_sp, &li_sp, &wu_pk, &cur_sp, d as u32, n_out as u32, &shape, n_tok as u32, 2).unwrap();
                cmd.memory_barrier_buffers();
                c.k.hcs_fused(cmd, &resv, &nwv, &wd_pk, &wu_pk, &part_p, &inv_sp, &li_f, &cur_f, d as u32, n_out as u32, &shape, n_tok as u32, 2, 2, 2, Some(&lo_f), &sync, 0, 1 << 24).unwrap();
                cmd.memory_barrier_buffers();
                c.k.hcs_down_fin(cmd, &resv, &nwv, &wd_pk, &part_p, &inv_sp, &lo_f, &li_t, n_out as u32, &shape, n_tok as u32, 2, 2, &sync, 1).unwrap();
                cmd.memory_barrier_buffers();
                c.k.hcs_up_lo(cmd, &resv, &nwv, &lo_f, &inv_sp, &wu_pk, &cur_t, d as u32, &shape, n_tok as u32, 2).unwrap();
            });
            assert_eq!(read_u32(&sync, 64 * 4), vec![0u32; 64 * 4], "hcs pack sync slot not reset");
            assert_bits_eq(&read_f32(&li_sp, n_tok * 260), &read_f32(&li_sr, n_tok * 260), &format!("hcs_down pack {ty:?} T{n_tok}"));
            assert_bits_eq(&read_f32(&cur_sp, n_tok * d), &read_f32(&cur_sr, n_tok * d), &format!("hcs_up pack {ty:?} T{n_tok}"));
            assert_bits_eq(&read_f32(&li_f, n_tok * 260), &read_f32(&li_sr, n_tok * 260), &format!("hcs_fused pack li {ty:?} T{n_tok}"));
            assert_bits_eq(&read_f32(&cur_f, n_tok * d), &read_f32(&cur_sr, n_tok * d), &format!("hcs_fused pack cur {ty:?} T{n_tok}"));
            assert_bits_eq(&read_f32(&li_t, n_tok * 260), &read_f32(&li_sr, n_tok * 260), &format!("hcs_down_fin pack li {ty:?} T{n_tok}"));
            assert_bits_eq(&read_f32(&cur_t, n_tok * d), &read_f32(&cur_sr, n_tok * d), &format!("hcs_up_lo pack cur {ty:?} T{n_tok}"));
        }

        // Prefill paths: hc_down_prefill, hc_down_narrow, hc_down_pf_split, hc_up_collapse_prefill
        let n_tok = 45usize;
        let resv = c.f32s(&Rng::new(860).vec(n_tok * hc_dim, 3.0));
        let inv = c.zeros(n_tok * 16);
        let (li_pr, li_pp, li_nr, li_np, li_sr, li_sp) = (
            c.zeros(n_tok * 260 * 4), c.zeros(n_tok * 260 * 4),
            c.zeros(n_tok * 260 * 4), c.zeros(n_tok * 260 * 4),
            c.zeros(n_tok * 260 * 4), c.zeros(n_tok * 260 * 4),
        );
        let (part_r, part_p, cur_r, cur_p) = (
            c.zeros(4 * n_tok * 260 * 4), c.zeros(4 * n_tok * 260 * 4),
            c.zeros(n_tok * d * 4), c.zeros(n_tok * d * 4),
        );
        c.run(|cmd| {
            c.k.hc_rms(cmd, &resv, &inv, &shape, n_tok as u32).unwrap();
            cmd.memory_barrier_buffers();
            c.k.hc_down_prefill(cmd, &resv, &nwv, &inv, &wd_raw, &li_pr, n_out as u32, &shape, n_tok as u32).unwrap();
            c.k.hc_down_prefill(cmd, &resv, &nwv, &inv, &wd_pk, &li_pp, n_out as u32, &shape, n_tok as u32).unwrap();
            c.k.hc_down_narrow(cmd, &resv, &nwv, &inv, &wd_raw, &li_nr, n_out as u32, &shape, n_tok as u32, 16).unwrap();
            c.k.hc_down_narrow(cmd, &resv, &nwv, &inv, &wd_pk, &li_np, n_out as u32, &shape, n_tok as u32, 16).unwrap();
            c.k.hc_down_pf_split(cmd, &resv, &nwv, &inv, &wd_raw, &part_r, &li_sr, n_out as u32, &shape, n_tok as u32, 16).unwrap();
            c.k.hc_down_pf_split(cmd, &resv, &nwv, &inv, &wd_pk, &part_p, &li_sp, n_out as u32, &shape, n_tok as u32, 16).unwrap();
            cmd.memory_barrier_buffers();
            c.k.hc_up_collapse_prefill(cmd, &resv, &nwv, &inv, &li_pr, &wu_raw, &cur_r, d as u32, &shape, n_tok as u32).unwrap();
            c.k.hc_up_collapse_prefill(cmd, &resv, &nwv, &inv, &li_pp, &wu_pk, &cur_p, d as u32, &shape, n_tok as u32).unwrap();
        });
        assert_bits_eq(&read_f32(&li_pp, n_tok * 260), &read_f32(&li_pr, n_tok * 260), &format!("hc_down_pf pack {ty:?}"));
        assert_bits_eq(&read_f32(&li_np, n_tok * 260), &read_f32(&li_nr, n_tok * 260), &format!("hc_down_narrow pack {ty:?}"));
        assert_bits_eq(&read_f32(&li_sp, n_tok * 260), &read_f32(&li_sr, n_tok * 260), &format!("hc_down_split pack {ty:?}"));
        assert_bits_eq(&read_f32(&cur_p, n_tok * d), &read_f32(&cur_r, n_tok * d), &format!("hc_up_pf pack {ty:?}"));
    }
}

#[test]
fn moe_packed_matches_raw_bitwise() {
    let c = ctx();
    for (ci, (gu_ty, dn_ty)) in [
        (QuantType::IQ2XS, QuantType::IQ2S),
        (QuantType::IQ2S, QuantType::IQ3XXS),
    ]
    .into_iter()
    .enumerate()
    {
        let case = MoeCase::new(gu_ty, dn_ty, QuantType::Q6K, 512, 256, 870 + ci as u64 * 10);
        let (d, ff, n_exp) = (case.d, case.ff, case.n_exp);
        let gu_ggml = to_ggml(gu_ty);
        let dn_ggml = to_ggml(dn_ty);
        let (gu_d_stride, _, gu_exp_stride) = qwen4_moe_gu_packed_layout_params(gu_ggml, ff, d).unwrap();
        let (dn_d_stride, _, dn_exp_stride) = qwen4_moe_down_packed_layout_params(dn_ggml, d, ff).unwrap();
        let raw_gu_exp_bytes = gu_ty.row_bytes(d) * ff;
        let raw_dn_exp_bytes = dn_ty.row_bytes(ff) * d;
        let mut gu_packed = vec![0u8; n_exp * gu_exp_stride];
        let mut dn_packed = vec![0u8; n_exp * dn_exp_stride];
        for e in 0..n_exp {
            pack_qwen4_moe_gate_up_expert(
                gu_ggml,
                &case.gate[e * raw_gu_exp_bytes..(e + 1) * raw_gu_exp_bytes],
                &case.up[e * raw_gu_exp_bytes..(e + 1) * raw_gu_exp_bytes],
                ff,
                d,
                gu_d_stride,
                &mut gu_packed[e * gu_exp_stride..(e + 1) * gu_exp_stride],
            );
            pack_qwen4_moe_down_expert(
                dn_ggml,
                &case.down[e * raw_dn_exp_bytes..(e + 1) * raw_dn_exp_bytes],
                d,
                ff,
                dn_d_stride,
                &mut dn_packed[e * dn_exp_stride..(e + 1) * dn_exp_stride],
            );
        }
        let gu_v = c.bytes(&gu_packed);
        let dn_v = c.bytes(&dn_packed);
        let w_raw = case.weights(&c);
        let w_pk = Q4MoeWeights {
            gate_exps: gu_v.clone(),
            up_exps: gu_v,
            down_exps: dn_v,
            gu_packed: true,
            down_packed: true,
            ..w_raw.clone()
        };

        let shape = Q4HcShape::qwen4(d as u32, 4, 256, 1e-6);
        let t_max = 70usize;
        let cur = Rng::new(880 + ci as u64).vec(t_max * d, 1.0);
        let (ids, tw) = rand_topk(t_max, 881 + ci as u64);
        let res0 = Rng::new(882 + ci as u64).vec(t_max * 4 * d, 1.0);
        let hc_li = Rng::new(883 + ci as u64).vec(t_max * 260, 2.0);
        let (curv, idv, twv, hv) = (c.f32s(&cur), c.u32s(&ids), c.f32s(&tw), c.f32s(&hc_li));

        // 1. Decode/verify per-token + grouped (`T=1`, `T=5`, `T=16`)
        for (n_tok, grouped) in [(1usize, false), (4, false), (5, true), (16, true)] {
            let r_a = run_moe(&c, &w_raw, &cur[..n_tok * d], &ids[..n_tok * 8], &tw[..n_tok * 8], &res0[..n_tok * 4 * d], &hc_li[..n_tok * 260], n_tok, grouped);
            let r_b = run_moe(&c, &w_pk, &cur[..n_tok * d], &ids[..n_tok * 8], &tw[..n_tok * 8], &res0[..n_tok * 4 * d], &hc_li[..n_tok * 260], n_tok, grouped);
            let tag = format!("{gu_ty:?}/{dn_ty:?} g={grouped} T{n_tok}");
            assert_bits_eq(&r_b.inter, &r_a.inter, &format!("{tag} inter"));
            assert_bits_eq(&r_b.sh_gate, &r_a.sh_gate, &format!("{tag} sh_gate"));
            assert_bits_eq(&r_b.res, &r_a.res, &format!("{tag} res"));
        }

        // 2. Route + Pair kernels (`T=2`)
        let lg = Rng::new(884 + ci as u64).vec(2 * 256, 2.0);
        let lv = c.f32s(&lg);
        let run_pair = |w: &Q4MoeWeights| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
            let ids2 = c.zeros(2 * 8 * 4);
            let tw2 = c.zeros(2 * 8 * 4);
            let inter2 = c.zeros(2 * 9 * ff * 4);
            let shg2 = c.zeros(16);
            let res2 = c.f32s(&res0[..2 * 4 * d]);
            c.run(|cmd| {
                c.k.moe_gate_up_route_pair(cmd, w, &curv, d as u32, &lv, &ids2, &tw2, &inter2, &shg2, 2).unwrap();
                cmd.memory_barrier_buffers();
                c.k.moe_down_combine_pair(cmd, w, &inter2, &ids2, &tw2, &shg2, &res2, &hv, &shape, 2).unwrap();
            });
            (read_f32(&inter2, 2 * 9 * ff), read_f32(&shg2, 2), read_f32(&res2, 2 * 4 * d))
        };
        let (pi_r, ps_r, pr_r) = run_pair(&w_raw);
        let (pi_p, ps_p, pr_p) = run_pair(&w_pk);
        assert_bits_eq(&pi_p, &pi_r, &format!("{gu_ty:?} pair inter"));
        assert_bits_eq(&ps_p, &ps_r, &format!("{gu_ty:?} pair sh_gate"));
        assert_bits_eq(&pr_p, &pr_r, &format!("{dn_ty:?} pair res"));

        // 3. Prefill v1 (`moe_prefill_*`)
        let n_pf = 45usize;
        let run_pf = |w: &Q4MoeWeights| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
            let plan = c.zeros(Qwen4QuantKernels::moe_prefill_plan_words(n_pf as u32, 8) * 4);
            let inter = c.zeros(n_pf * 9 * ff * 4);
            let shg = c.zeros(n_pf * 4);
            let ys = c.zeros(n_pf * 9 * d * 4);
            let resv = c.f32s(&res0[..n_pf * 4 * d]);
            c.run(|cmd| {
                c.k.moe_prefill_plan(cmd, &idv, &plan, 8, n_pf as u32).unwrap();
                cmd.memory_barrier_buffers();
                c.k.moe_prefill_gate_up(cmd, w, &curv, d as u32, &plan, &inter, &shg, n_pf as u32).unwrap();
                cmd.memory_barrier_buffers();
                c.k.moe_prefill_down(cmd, w, &inter, &plan, &ys, n_pf as u32).unwrap();
                cmd.memory_barrier_buffers();
                c.k.moe_combine(cmd, w, &ys, &twv, &shg, &resv, &hv, &shape, n_pf as u32).unwrap();
            });
            (read_f32(&inter, n_pf * 9 * ff), read_f32(&ys, n_pf * 9 * d), read_f32(&resv, n_pf * 4 * d))
        };
        let (pfi_r, pfy_r, pfr_r) = run_pf(&w_raw);
        let (pfi_p, pfy_p, pfr_p) = run_pf(&w_pk);
        assert_bits_eq(&pfi_p, &pfi_r, &format!("{gu_ty:?} pf1 inter"));
        assert_bits_eq(&pfy_p, &pfy_r, &format!("{dn_ty:?} pf1 ys"));
        assert_bits_eq(&pfr_p, &pfr_r, &format!("{dn_ty:?} pf1 res"));

        // 4. Prefill v2 (`moe2_*`, exercises GEMV + MMA tiles 8/16/32/64 + shared expert)
        let n_pf2 = t_max;
        let run_pf2 = |w: &Q4MoeWeights| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
            let plan2 = c.zeros(Qwen4QuantKernels::moe2_plan_words(n_pf2 as u32, 8) * 4);
            let inter = c.zeros(n_pf2 * 9 * ff * 4);
            let shg = c.zeros(n_pf2 * 4);
            let ys = c.zeros(n_pf2 * 9 * d * 4);
            let resv = c.f32s(&res0[..n_pf2 * 4 * d]);
            let gv_max = 4u32;
            let gv_nt = Qwen4QuantKernels::moe2_gv_nt(gv_max);
            c.run(|cmd| {
                c.k.moe2_plan(cmd, w, &idv, &plan2, n_pf2 as u32, gv_max, true).unwrap();
                cmd.memory_barrier_buffers();
                c.k.moe2_gate_up(cmd, w, &curv, d as u32, &plan2, &inter, &shg, n_pf2 as u32, gv_nt).unwrap();
                cmd.memory_barrier_buffers();
                c.k.moe2_down(cmd, w, &inter, &plan2, &ys, n_pf2 as u32, gv_nt).unwrap();
                cmd.memory_barrier_buffers();
                c.k.moe_combine(cmd, w, &ys, &twv, &shg, &resv, &hv, &shape, n_pf2 as u32).unwrap();
            });
            (read_f32(&inter, n_pf2 * 9 * ff), read_f32(&ys, n_pf2 * 9 * d), read_f32(&resv, n_pf2 * 4 * d))
        };
        let (p2i_r, p2y_r, p2r_r) = run_pf2(&w_raw);
        let (p2i_p, p2y_p, p2r_p) = run_pf2(&w_pk);
        assert_bits_eq(&p2i_p, &p2i_r, &format!("{gu_ty:?} moe2 inter"));
        assert_bits_eq(&p2y_p, &p2y_r, &format!("{dn_ty:?} moe2 ys"));
        assert_bits_eq(&p2r_p, &p2r_r, &format!("{dn_ty:?} moe2 res"));
    }
}

// ---------------------------------------------------------------------------
// Real model tensors (LOOPY_QWEN4_GGUF)
// ---------------------------------------------------------------------------

#[test]
fn real_tensors_gemv() {
    let Ok(path) = std::env::var("LOOPY_QWEN4_GGUF") else {
        eprintln!("LOOPY_QWEN4_GGUF not set, skipping");
        return;
    };
    let gguf = GgufFile::open(&path).expect("open gguf");
    let c = ctx();
    let names = [
        "blk.3.ffn_gate_exps.weight",
        "blk.0.ffn_gate_exps.weight",
        "blk.0.ffn_down_exps.weight",
        "blk.3.ffn_down_exps.weight",
        "blk.0.hc_attn_down_inject.weight",
        "blk.0.hc_attn_up.weight",
        "blk.0.attn_qkv_gate.weight",
        "blk.0.ffn_gate_inp.weight",
        "output.weight",
        "blk.40.ffn_gate_exps.weight",
        "blk.3.indexer.k_proj.weight",
    ];
    for name in names {
        let Some(info) = gguf.tensors().iter().find(|t| t.name == name) else {
            eprintln!("{name}: not in file, skipping");
            continue;
        };
        let ty = QuantType::try_from(info.ggml_type).expect("type");
        let cols = info.dims[0] as usize;
        let rows = (info.dims[1] as usize).min(1024);
        let rb = ty.row_bytes(cols);
        let off = gguf.data_offset() + info.byte_offset as usize;
        let raw = &gguf.raw_bytes()[off..off + rows * rb];
        let wd = dequant(ty, raw, rows, cols);
        let n_tok = 3usize;
        let x = Rng::new(5).vec(n_tok * cols, 1.0);
        let got = run_gemv(&c, &[(ty, rows, cols, raw.to_vec())], &x, cols, n_tok).remove(0);
        let mut worst = 0.0f64;
        for t in 0..n_tok {
            for r in 0..rows {
                let (v, a) = dot64(&wd[r * cols..(r + 1) * cols], &x[t * cols..(t + 1) * cols]);
                let e = (got[t * rows + r] as f64 - v).abs();
                assert!(e <= gemv_tol(a), "{name} t{t} r{r}: {} vs {v}", got[t * rows + r]);
                worst = worst.max(e / (a + 1e-30));
            }
        }
        // Dequant path exactness on real blocks.
        let out = c.zeros(rows.min(64) * cols * 4);
        let wv = c.bytes(&raw[..rows.min(64) * rb]);
        c.run(|cmd| c.k.dequant_rows(cmd, &Q4Weight::raw(wv.clone(), ty), rows.min(64) as u32, cols as u32, &out).unwrap());
        assert_bits_eq(&read_f32(&out, rows.min(64) * cols), &wd[..rows.min(64) * cols], &format!("{name} dequant"));
        eprintln!("{name} {ty:?} [{cols} x {rows}]: worst |err|/sum|wx| = {worst:.2e}");
    }
}

// ---------------------------------------------------------------------------
// Bandwidth bench at the model's real shapes (LOOPY_Q4Q_BENCH=1)
// ---------------------------------------------------------------------------

fn bench_time(c: &Ctx, iters: usize, f: &dyn Fn(&CommandBatch<'_>)) -> f64 {
    // Serial encoder: dispatches run back to back, so the GPU time / iters is the kernel time.
    // Warm up long enough for the GPU clocks to ramp.
    let warm_start = std::time::Instant::now();
    while warm_start.elapsed().as_millis() < 150 {
        let warm = CommandBatch::begin(&c.dev, None, Some("q4q_bench_warm")).unwrap();
        for _ in 0..iters {
            f(&warm);
        }
        warm.commit_and_wait().unwrap();
    }
    let mut best = f64::MAX;
    for _ in 0..3 {
        let cmd = CommandBatch::begin(&c.dev, None, Some("q4q_bench")).unwrap();
        for _ in 0..iters {
            f(&cmd);
        }
        let (t, _) = cmd.commit_and_wait().unwrap();
        best = best.min(t.gpu_ms / iters as f64);
    }
    best
}

fn report(name: &str, bytes: f64, ms: f64) {
    eprintln!("BENCH {name:<44} {:>8.1} us {:>7.1} GB/s ({:.2} MB)", ms * 1000.0, bytes / (ms * 1e-3) / 1e9, bytes / 1e6);
}

#[test]
fn bench() {
    if std::env::var("LOOPY_Q4Q_BENCH").is_err() {
        eprintln!("set LOOPY_Q4Q_BENCH=1 to run");
        return;
    }
    let c = ctx();
    let iters = 20;
    let x = c.f32s(&Rng::new(1).vec(64 * 8192, 1.0));
    let mk = |ty: QuantType, rows: usize, cols: usize, seed: u64| -> (BufferView, f64) {
        let w = rand_weights(ty, rows, cols, seed);
        let n = w.len() as f64;
        (c.bytes(&w), n)
    };
    // Dense GEMVs.
    let dense = [
        ("qkvz Q6K 12288x2048 + ba 64x2048", vec![(QuantType::Q6K, 12288usize, 2048usize), (QuantType::Q6K, 64, 2048)]),
        ("q+k+v Q6K + idx_k BF16", vec![(QuantType::Q6K, 8192, 2048), (QuantType::Q6K, 512, 2048), (QuantType::Q6K, 512, 2048), (QuantType::BF16, 128, 2048)]),
        ("ssm_out Q6K 2048x4096", vec![(QuantType::Q6K, 2048, 4096)]),
        ("shexp gate Q6K 512x2048", vec![(QuantType::Q6K, 512, 2048)]),
        ("router F32 256x2048", vec![(QuantType::F32, 256, 2048)]),
        ("mtp eh_proj Q4K 2048x4096", vec![(QuantType::Q4K, 2048, 4096)]),
    ];
    for (name, specs) in dense.iter() {
        let mats: Vec<(BufferView, f64, QuantType, usize, usize)> = specs
            .iter()
            .enumerate()
            .map(|(i, (ty, r, cc))| {
                let (v, n) = mk(*ty, *r, *cc, 10 + i as u64);
                (v, n, *ty, *r, *cc)
            })
            .collect();
        let bytes: f64 = mats.iter().map(|m| m.1).sum();
        for n_tok in [1u32, 16] {
            let outs: Vec<BufferView> = mats.iter().map(|m| c.zeros(m.3 * n_tok as usize * 4)).collect();
            let qm: Vec<Q4Mat> = mats
                .iter()
                .zip(&outs)
                .map(|(m, o)| Q4Mat { w: m.0.clone(), ty: m.2, rows: m.3 as u32, cols: m.4 as u32, out: o.clone(), out_stride: m.3 as u32, ilv: false })
                .collect();
            let cols = mats[0].4 as u32;
            let ms = bench_time(&c, iters, &|cmd| c.k.gemv_multi(cmd, &qm, &x, cols, n_tok, &Q4Epilogue::None).unwrap());
            report(&format!("{name} T{n_tok}"), bytes, ms);
        }
    }
    // HC.
    let shape = Q4HcShape::qwen4(2048, 4, 256, 1e-6);
    let res = c.f32s(&Rng::new(3).vec(16 * 8192, 1.0));
    let nw = c.f32s(&vec![1.0f32; 8192]);
    let hc_li = c.f32s(&Rng::new(4).vec(16 * 260, 1.0));
    let cur = c.zeros(16 * 2048 * 4);
    let (wdn, ndn) = mk(QuantType::Q5K, 260, 8192, 20);
    let (wup, nup) = mk(QuantType::Q5K, 8192, 256, 21);
    for n_tok in [1u32, 16] {
        let li = c.zeros(16 * 260 * 4);
        let ms = bench_time(&c, iters, &|cmd| {
            c.k.hc_down(cmd, &res, &nw, &Q4Weight::raw(wdn.clone(), QuantType::Q5K), &li, 260, &shape, n_tok).unwrap()
        });
        report(&format!("hc_down Q5K 260x8192 T{n_tok}"), ndn, ms);
        let ms = bench_time(&c, iters, &|cmd| {
            c.k.hc_up_collapse(cmd, &res, &nw, &hc_li, &Q4Weight::raw(wup.clone(), QuantType::Q5K), &cur, 2048, &shape, n_tok).unwrap()
        });
        report(&format!("hc_up_collapse Q5K 8192x256 T{n_tok}"), nup, ms);
    }
    // MoE at real shapes.
    for (gu, dn) in [(QuantType::IQ2XS, QuantType::IQ2S), (QuantType::IQ2S, QuantType::IQ3XXS)] {
        let case = MoeCase::new(gu, dn, QuantType::Q6K, 2048, 512, 40);
        let w = case.weights(&c);
        let gu_bytes = 2.0 * 8.0 * (gu.row_bytes(2048) * 512) as f64 + 2.0 * (QuantType::Q6K.row_bytes(2048) * 512) as f64;
        let dn_bytes = 8.0 * (dn.row_bytes(512) * 2048) as f64 + (QuantType::Q6K.row_bytes(512) * 2048) as f64;
        for n_tok in [1u32, 4, 16] {
            let (ids, tw) = rand_topk(n_tok as usize, 41);
            let idv = c.u32s(&ids);
            let twv = c.f32s(&tw);
            let inter = c.zeros(n_tok as usize * 9 * 512 * 4);
            let shg = c.zeros(64);
            let plan = c.zeros(Q4Q_PLAN_WORDS * 4);
            let ys = c.zeros(n_tok as usize * 9 * 2048 * 4);
            let resb = c.zeros(n_tok as usize * 8192 * 4);
            let distinct = {
                let mut v = ids.clone();
                v.sort();
                v.dedup();
                v.len() as f64
            };
            if n_tok == 1 {
                let ms = bench_time(&c, iters, &|cmd| c.k.moe_gate_up(cmd, &w, &x, 2048, &idv, &inter, &shg, 1).unwrap());
                report(&format!("moe_gate_up {gu:?}+Q6K T1"), gu_bytes, ms);
                let ms = bench_time(&c, iters, &|cmd| {
                    c.k.moe_down_combine(cmd, &w, &inter, &idv, &twv, &shg, &resb, &hc_li, &shape, 1).unwrap()
                });
                report(&format!("moe_down_combine {dn:?}+Q6K T1"), dn_bytes, ms);
            } else {
                c.run(|cmd| c.k.moe_plan(cmd, &idv, &plan, 8, n_tok).unwrap());
                let gub = gu_bytes / 8.0 * distinct;
                let dnb = dn_bytes / 8.0 * distinct;
                let ms = bench_time(&c, iters, &|cmd| c.k.moe_gate_up_grouped(cmd, &w, &x, 2048, &plan, &inter, &shg, n_tok).unwrap());
                report(&format!("moe_gate_up_grouped {gu:?} T{n_tok} ({distinct} exp)"), gub, ms);
                let ms = bench_time(&c, iters, &|cmd| c.k.moe_down_grouped(cmd, &w, &inter, &plan, &ys, n_tok).unwrap());
                report(&format!("moe_down_grouped {dn:?} T{n_tok} ({distinct} exp)"), dnb, ms);
            }
        }
    }
    // LM head (417 MB).
    let (wlm, nlm) = mk(QuantType::Q6K, 248320, 2048, 50);
    let wlm = Q4Weight::raw(wlm, QuantType::Q6K);
    for n_tok in [1u32, 4, 16] {
        let scratch = c.zeros(Qwen4QuantKernels::lm_head_scratch_bytes(n_tok, 248320));
        let out = c.zeros(64);
        let ms = bench_time(&c, 5, &|cmd| c.k.lm_head_argmax(cmd, &wlm, 2048, &x, 2048, &scratch, &out, n_tok, 248320).unwrap());
        report(&format!("lm_head_argmax Q6K 248320x2048 T{n_tok}"), nlm, ms);
    }
    // Prefill GEMM.
    for (ty, rows, cols) in [(QuantType::Q6K, 12288usize, 2048usize), (QuantType::Q5K, 8192, 256)] {
        let (wv, _) = mk(ty, rows, cols, 60);
        let n_tok = 512u32;
        let xs = c.f32s(&Rng::new(2).vec(n_tok as usize * cols, 1.0));
        let out = c.zeros(n_tok as usize * rows * 4);
        let mat = Q4Mat { w: wv, ty, rows: rows as u32, cols: cols as u32, out, out_stride: rows as u32, ilv: false };
        let ms = bench_time(&c, 3, &|cmd| c.k.gemm_prefill(cmd, &mat, &xs, cols as u32, n_tok, &Q4Epilogue::None).unwrap());
        let flops = 2.0 * rows as f64 * cols as f64 * n_tok as f64;
        eprintln!("BENCH gemm_prefill {ty:?} {rows}x{cols} T{n_tok}: {:.2} ms, {:.0} GFLOP/s", ms, flops / (ms * 1e-3) / 1e9);
    }
}

// ---------------------------------------------------------------------------
// Prefill kernel times at the model's real shapes (LOOPY_Q4Q_BENCH=1, LOOPY_PF_T=40,512,...)
// ---------------------------------------------------------------------------

/// Uniform top-8 routing without the hot-expert bias of `rand_topk`.
fn uniform_topk(n_tok: usize, seed: u64) -> (Vec<u32>, Vec<f32>) {
    let mut rng = Rng::new(seed);
    let mut ids = Vec::new();
    for _ in 0..n_tok {
        let mut chosen: Vec<u32> = Vec::new();
        while chosen.len() < 8 {
            let e = (rng.next() % 256) as u32;
            if !chosen.contains(&e) {
                chosen.push(e);
            }
        }
        ids.extend_from_slice(&chosen);
    }
    (ids, vec![0.125f32; n_tok * 8])
}

#[test]
fn bench_prefill() {
    if std::env::var("LOOPY_Q4Q_BENCH").is_err() {
        eprintln!("set LOOPY_Q4Q_BENCH=1 to run");
        return;
    }
    let c = ctx();
    let ts: Vec<u32> = std::env::var("LOOPY_PF_T").unwrap_or("40,512,2048".into()).split(',').map(|x| x.parse().unwrap()).collect();
    let t_max = *ts.iter().max().unwrap() as usize;
    let mk = |ty: QuantType, rows: usize, cols: usize, seed: u64| c.bytes(&rand_weights(ty, rows, cols, seed));
    let x = c.f32s(&Rng::new(2).vec(t_max * 8192, 1.0));
    let out = c.zeros(t_max * 12288 * 4);
    let shape = Q4HcShape::qwen4(2048, 4, 256, 1e-6);
    let res = c.f32s(&Rng::new(3).vec(t_max * 8192, 1.0));
    let nw = c.f32s(&vec![1.0f32; 8192]);
    let inv = c.zeros(t_max * 4 * 4);
    let hc_li = c.f32s(&Rng::new(4).vec(t_max * 260, 1.0));
    let dense: Vec<(&str, QuantType, usize, usize, f64)> = vec![
        // name, type, rows, cols, uses per prefill
        ("qkvz", QuantType::Q6K, 12288, 2048, 30.0),
        ("ba", QuantType::Q6K, 64, 2048, 30.0),
        ("ssm_out+hc", QuantType::Q6K, 2048, 4096, 30.0),
        ("q", QuantType::Q6K, 8192, 2048, 10.0),
        ("k", QuantType::Q6K, 512, 2048, 20.0),
        ("idx_k", QuantType::BF16, 128, 2048, 10.0),
        ("attn_out+hc", QuantType::Q6K, 2048, 4096, 10.0),
        ("router", QuantType::F32, 256, 2048, 40.0),
    ];
    let wd: Vec<BufferView> = dense.iter().enumerate().map(|(i, d)| mk(d.1, d.2, d.3, 100 + i as u64)).collect();
    let wdn = mk(QuantType::Q5K, 260, 8192, 20);
    let wup = mk(QuantType::Q5K, 8192, 256, 21);
    let moe_cases = [
        (QuantType::IQ2XS, QuantType::IQ2S, 30.0),
        (QuantType::IQ2S, QuantType::IQ3XXS, 10.0),
    ];
    let moe_w: Vec<(Q4MoeWeights, f64)> = moe_cases
        .iter()
        .map(|(gu, dn, uses)| (MoeCase::new(*gu, *dn, QuantType::Q6K, 2048, 512, 40).weights(&c), *uses))
        .collect();
    for &n_tok in &ts {
        let tn = n_tok as usize;
        let mut total = 0.0f64;
        let mut flops_total = 0.0f64;
        let mut line = |name: &str, ms: f64, uses: f64, flops: f64| {
            total += ms * uses;
            flops_total += flops * uses;
            let gf = if flops > 0.0 { format!("{:7.0} GFLOP/s", flops / (ms * 1e-3) / 1e9) } else { String::new() };
            eprintln!("PF T{n_tok:<5} {name:<28} {:9.1} us x{uses:<3} = {:8.2} ms {gf}", ms * 1000.0, ms * uses);
        };
        for (i, (name, ty, rows, cols, uses)) in dense.iter().enumerate() {
            let hc = name.ends_with("+hc");
            let o = if hc { res.clone() } else { out.clone() };
            let mat = Q4Mat { w: wd[i].clone(), ty: *ty, rows: *rows as u32, cols: *cols as u32, out: o, out_stride: if hc { 8192 } else { *rows as u32 }, ilv: false };
            let epi = if hc { Q4Epilogue::HcCombine { hc_li: hc_li.clone(), shape } } else { Q4Epilogue::None };
            let tiles: Vec<u32> = std::env::var("LOOPY_PF_TILES").unwrap_or("0".into()).split(',').map(|x| x.parse().unwrap()).collect();
            for (ti, &tile) in tiles.iter().enumerate() {
                let ms = bench_time(&c, 3, &|cmd| c.k.gemm_prefill_tiled(cmd, &mat, &x, *cols as u32, n_tok, &epi, tile).unwrap());
                let u = if ti + 1 == tiles.len() { *uses } else { 0.0 };
                line(&format!("{name} tile{tile}"), ms, u, 2.0 * (*rows * *cols * tn) as f64);
            }
        }
        let ms = bench_time(&c, 3, &|cmd| c.k.hc_rms(cmd, &res, &inv, &shape, n_tok).unwrap());
        line("hc_rms", ms, 80.0, 0.0);
        let ms = bench_time(&c, 3, &|cmd| {
            c.k.hc_down_prefill(cmd, &res, &nw, &inv, &Q4Weight::raw(wdn.clone(), QuantType::Q5K), &out, 260, &shape, n_tok).unwrap()
        });
        line("hc_down Q5K 260x8192", ms, 80.0, 2.0 * (260 * 8192 * tn) as f64);
        for tm in [8u32, 16] {
            let ms = bench_time(&c, 3, &|cmd| {
                c.k.hc_down_narrow(cmd, &res, &nw, &inv, &Q4Weight::raw(wdn.clone(), QuantType::Q5K), &out, 260, &shape, n_tok, tm).unwrap()
            });
            line(&format!("hc_down_narrow{tm} Q5K"), ms, 0.0, 2.0 * (260 * 8192 * tn) as f64);
        }
        let ms = bench_time(&c, 3, &|cmd| {
            c.k.hc_up_collapse_prefill(cmd, &res, &nw, &inv, &hc_li, &Q4Weight::raw(wup.clone(), QuantType::Q5K), &out, 2048, &shape, n_tok).unwrap()
        });
        line("hc_up Q5K 8192x256", ms, 80.0, 2.0 * (8192 * 256 * tn) as f64);
        for (w, uses) in &moe_w {
            let (ids, tw) = uniform_topk(tn, 41 + n_tok as u64);
            let idv = c.u32s(&ids);
            let twv = c.f32s(&tw);
            let plan = c.zeros(Qwen4QuantKernels::moe_prefill_plan_words(n_tok, 8) * 4);
            let inter = c.zeros(tn * 9 * 512 * 4);
            let shg = c.zeros(tn.next_multiple_of(4) * 4);
            let ys = c.zeros(tn * 9 * 2048 * 4);
            let resb = c.zeros(tn * 8192 * 4);
            let ms = bench_time(&c, 3, &|cmd| c.k.moe_prefill_plan(cmd, &idv, &plan, 8, n_tok).unwrap());
            line(&format!("moe_plan {:?}", w.gu_ty), ms, *uses, 0.0);
            let f_gu = 2.0 * 2.0 * (512 * 2048 * tn * 9) as f64;
            let ms = bench_time(&c, 3, &|cmd| c.k.moe_prefill_gate_up(cmd, w, &x, 2048, &plan, &inter, &shg, n_tok).unwrap());
            line(&format!("moe_gate_up {:?}", w.gu_ty), ms, *uses, f_gu);
            let ms = bench_time(&c, 3, &|cmd| c.k.moe_prefill_down(cmd, w, &inter, &plan, &ys, n_tok).unwrap());
            line(&format!("moe_down {:?}", w.down_ty), ms, *uses, f_gu / 2.0);
            let plan2 = c.zeros(Qwen4QuantKernels::moe2_plan_words(n_tok, 8) * 4);
            let gvs: Vec<u32> = std::env::var("LOOPY_PF_GV").unwrap_or("0,4,8".into()).split(',').map(|x| x.parse().unwrap()).collect();
            for &gv in &gvs {
                let t64 = std::env::var("LOOPY_PF_T64").map_or(true, |v| v != "0");
                let gv_nt = std::env::var("LOOPY_PF_GV_NT").ok().and_then(|v| v.parse().ok()).unwrap_or(Qwen4QuantKernels::moe2_gv_nt(gv));
                let ms = bench_time(&c, 3, &|cmd| c.k.moe2_plan(cmd, w, &idv, &plan2, n_tok, gv, t64).unwrap());
                line(&format!("moe2_plan gv{gv}"), ms, 0.0, 0.0);
                c.run(|cmd| c.k.moe2_plan(cmd, w, &idv, &plan2, n_tok, gv, t64).unwrap());
                let ms = bench_time(&c, 3, &|cmd| c.k.moe2_gate_up(cmd, w, &x, 2048, &plan2, &inter, &shg, n_tok, gv_nt).unwrap());
                line(&format!("moe2_gate_up {:?} gv{gv}", w.gu_ty), ms, 0.0, f_gu);
                let ms = bench_time(&c, 3, &|cmd| c.k.moe2_down(cmd, w, &inter, &plan2, &ys, n_tok, gv_nt).unwrap());
                line(&format!("moe2_down {:?} gv{gv}", w.down_ty), ms, 0.0, f_gu / 2.0);
            }
            let ms = bench_time(&c, 3, &|cmd| c.k.moe_combine(cmd, w, &ys, &twv, &shg, &resb, &hc_li, &shape, n_tok).unwrap());
            line("moe_combine", ms, *uses, 0.0);
        }
        eprintln!(
            "PF T{n_tok:<5} TOTAL quant kernels {:.1} ms = {:.0} tok/s, {:.2} GFLOP/token, {:.0} GFLOP/s",
            total,
            tn as f64 / (total * 1e-3),
            flops_total / tn as f64 / 1e9,
            flops_total / (total * 1e-3) / 1e9
        );
    }
}

/// Bandwidth and GEMM numbers at the gemma-4-31B UD-IQ3_XXS matrix shapes:
/// `LOOPY_Q4Q_BENCH_GEMMA=1 cargo test --release --test qwen4_quant_test bench_gemma31 -- --nocapture`.
/// `LOOPY_PF_T` lists prefill token counts, `LOOPY_PF_TILES` the GEMM tiles to compare.
#[test]
fn bench_gemma31() {
    if std::env::var("LOOPY_Q4Q_BENCH_GEMMA").is_err() {
        eprintln!("set LOOPY_Q4Q_BENCH_GEMMA=1 to run");
        return;
    }
    let c = ctx();
    let (d, ff) = (5376usize, 21504usize);
    let mk = |ty: QuantType, rows: usize, cols: usize, seed: u64| -> (BufferView, f64) {
        let w = rand_weights(ty, rows, cols, seed);
        let n = w.len() as f64;
        (c.bytes(&w), n)
    };
    // (name, matrices of one dispatch, uses per token)
    type BenchGroup<'a> = (&'a str, Vec<(QuantType, usize, usize)>, f64);
    let groups: Vec<BenchGroup<'_>> = vec![
        ("qkv IQ2S+IQ2S+IQ3XXS", vec![(QuantType::IQ2S, 8192, d), (QuantType::IQ2S, 4096, d), (QuantType::IQ3XXS, 4096, d)], 50.0),
        ("qk full IQ2S 16384+2048", vec![(QuantType::IQ2S, 16384, d), (QuantType::IQ2S, 2048, d)], 10.0),
        ("o IQ3S 5376x8192", vec![(QuantType::IQ3S, d, 8192)], 50.0),
        ("o full IQ3S 5376x16384", vec![(QuantType::IQ3S, d, 16384)], 10.0),
        ("gate+up IQ3XXS 21504x5376 x2", vec![(QuantType::IQ3XXS, ff, d), (QuantType::IQ3XXS, ff, d)], 60.0),
        ("down IQ3XXS 5376x21504", vec![(QuantType::IQ3XXS, d, ff)], 54.0),
        ("down IQ4XS 5376x21504", vec![(QuantType::IQ4XS, d, ff)], 6.0),
        // Not in the model: a plain f32 read shows the bandwidth ceiling of the GPU.
        ("raw F32 4096x5376 (ceiling)", vec![(QuantType::F32, 4096, d)], 0.0),
        ("raw Q4_0 21504x5376 (ceiling)", vec![(QuantType::Q4_0, ff, d)], 0.0),
    ];
    // LOOPY_BENCH_EXTRA=1: the o and down shapes with 4x the rows, to separate the cost of few
    // long threadgroups from the cost of the weight type.
    let mut groups = groups;
    if std::env::var("LOOPY_BENCH_EXTRA").is_ok() {
        groups.push(("o x4 rows IQ3S 21504x8192", vec![(QuantType::IQ3S, ff, 8192)], 0.0));
        groups.push(("down x4 rows IQ3XXS 21504x21504", vec![(QuantType::IQ3XXS, ff, ff)], 0.0));
        groups.push(("gate /4 rows IQ3XXS 5376x5376", vec![(QuantType::IQ3XXS, d, d)], 0.0));
    }
    // LOOPY_BENCH_LM=1: only the tied Q3_K LM head of Gemma 4 31B.
    if std::env::var("LOOPY_BENCH_LM").is_ok() {
        groups = vec![("lm head Q3K 262144x5376", vec![(QuantType::Q3K, 262144, d)], 1.0)];
    }
    let t_dec: Vec<u32> = std::env::var("LOOPY_DEC_T").unwrap_or("1,2,4,8".into()).split(',').map(|x| x.parse().unwrap()).collect();
    let ts: Vec<u32> = std::env::var("LOOPY_PF_T").unwrap_or("64,256".into()).split(',').filter(|x| !x.is_empty()).map(|x| x.parse().unwrap()).collect();
    let tiles: Vec<u32> = std::env::var("LOOPY_PF_TILES").unwrap_or("0,3,5,6,7".into()).split(',').map(|x| x.parse().unwrap()).collect();
    // Register-filled MMA: token counts and "nr:rt:nsg" tiles.
    let t_mma: Vec<u32> = std::env::var("LOOPY_MMA_T").unwrap_or_default().split(',').filter(|x| !x.is_empty()).map(|x| x.parse().unwrap()).collect();
    let mma_cfg: Vec<(u32, u32, u32, bool)> = std::env::var("LOOPY_MMA_CFG")
        .unwrap_or("2:1:2".into())
        .split(',')
        .map(|x| {
            let half = x.ends_with('h');
            let v: Vec<u32> = x.trim_end_matches('h').split(':').map(|y| y.parse().unwrap()).collect();
            (v[0], v[1], v[2], half)
        })
        .collect();
    let t_max = ts.iter().chain(t_dec.iter()).chain(t_mma.iter()).copied().max().unwrap() as usize;
    let t_mmh: Vec<u32> = std::env::var("LOOPY_MMH_T").unwrap_or_default().split(',').filter(|x| !x.is_empty()).map(|x| x.parse().unwrap()).collect();
    let t_max = t_max.max(t_mmh.iter().copied().max().unwrap_or(0) as usize).div_ceil(64) * 64;
    let x = c.f32s(&Rng::new(1).vec(t_max * ff, 1.0));
    let xh = c.zeros(t_max.div_ceil(64) * 64 * ff * 2);
    let mut mmh_total = vec![[0.0f64; 3]; t_mmh.len()];
    let mut mma_total = vec![vec![0.0f64; mma_cfg.len()]; t_mma.len()];
    let mut dec_total = vec![0.0f64; t_dec.len()];
    let mut wide_total = [0.0f64; 3];
    let mut pf_total = vec![vec![0.0f64; tiles.len()]; ts.len()];
    for (gi, (name, specs, uses)) in groups.iter().enumerate() {
        let mats: Vec<(BufferView, f64, QuantType, usize, usize)> = specs
            .iter()
            .enumerate()
            .map(|(i, (ty, r, cc))| {
                let (v, n) = mk(*ty, *r, *cc, 700 + 10 * gi as u64 + i as u64);
                (v, n, *ty, *r, *cc)
            })
            .collect();
        let bytes: f64 = mats.iter().map(|m| m.1).sum();
        let cols = mats[0].4 as u32;
        let outs: Vec<BufferView> = mats.iter().map(|m| c.zeros(m.3 * t_max * 4)).collect();
        let qm: Vec<Q4Mat> = mats
            .iter()
            .zip(&outs)
            .map(|(m, o)| Q4Mat { w: m.0.clone(), ty: m.2, rows: m.3 as u32, cols: m.4 as u32, out: o.clone(), out_stride: m.3 as u32, ilv: false })
            .collect();
        for (ti, &n_tok) in t_dec.iter().enumerate() {
            let ms = bench_time(&c, 5, &|cmd| c.k.gemv_multi(cmd, &qm, &x, cols, n_tok, &Q4Epilogue::None).unwrap());
            dec_total[ti] += ms * uses;
            report(&format!("{name} T{n_tok}"), bytes, ms);
        }
        let wides: Vec<u32> = std::env::var("LOOPY_WIDE").unwrap_or("4,8,16".into()).split(',').map(|x| x.parse().unwrap()).collect();
        for (wi, rph) in [4u32, 8, 16].into_iter().enumerate() {
            if !wides.contains(&rph) {
                continue;
            }
            let ms = bench_time(&c, 5, &|cmd| c.k.gemv_wide(cmd, &qm, &x, cols, rph).unwrap());
            wide_total[wi] += ms * uses;
            report(&format!("{name} T1 wide{rph}"), bytes, ms);
        }
        for (si, &n_tok) in t_mma.iter().enumerate() {
            for (ci, &(nr, rt, nsg, half)) in mma_cfg.iter().enumerate() {
                let iters = if n_tok <= 16 { 5 } else { 1 };
                let ms = bench_time(&c, iters, &|cmd| c.k.mma_multi_tiled(cmd, &qm, &x, cols, n_tok, nr, rt, nsg, half).unwrap());
                mma_total[si][ci] += ms * uses;
                eprintln!("MMA T{n_tok:<4} {name:<30} nr{nr} rt{rt} nsg{nsg:<2} half={half} {:9.1} us", ms * 1e3);
            }
        }
        for (si, &n_tok) in t_mmh.iter().enumerate() {
            let th = bench_time(&c, 1, &|cmd| c.k.to_half(cmd, &x, &xh, cols, n_tok).unwrap());
            let flops: f64 = mats.iter().map(|m| 2.0 * (m.3 * m.4) as f64 * n_tok as f64).sum();
            for (ci, (rg, ks)) in [(2u32, 4u32), (1, 4), (1, 8)].into_iter().enumerate() {
                let ms = bench_time(&c, 1, &|cmd| c.k.mmh_multi(cmd, &qm, &xh, cols, n_tok, rg, ks, 1, None).unwrap());
                mmh_total[si][ci] += ms * uses;
                eprintln!("MMH T{n_tok:<4} {name:<30} rg{rg} ks{ks} {:9.1} us {:6.0} GFLOP/s (to_half {:.0} us)", ms * 1e3, flops / (ms * 1e-3) / 1e9, th * 1e3);
            }
            // LOOPY_MMH_SPLIT=2,4,8: single matrices with their columns cut into chunks.
            for nk in std::env::var("LOOPY_MMH_SPLIT").unwrap_or_default().split(',').filter(|x| !x.is_empty()).map(|x| x.parse::<u32>().unwrap()) {
                if qm.len() != 1 || !Qwen4QuantKernels::mmh_can_split(&qm[0], nk) {
                    continue;
                }
                let parts = c.zeros(Qwen4QuantKernels::mmh_split_bytes(qm[0].rows, n_tok, nk));
                let ms = bench_time(&c, 1, &|cmd| c.k.mmh_multi(cmd, &qm, &xh, cols, n_tok, 1, 4, 1, Some((&parts, nk))).unwrap());
                eprintln!("MMH T{n_tok:<4} {name:<30} rg1 ks4 split{nk} {:9.1} us {:6.0} GFLOP/s", ms * 1e3, flops / (ms * 1e-3) / 1e9);
            }
        }
        for (si, &n_tok) in ts.iter().enumerate() {
            for (ti, &tile) in tiles.iter().enumerate() {
                let ms = bench_time(&c, 1, &|cmd| {
                    for m in &qm {
                        c.k.gemm_prefill_tiled(cmd, m, &x, cols, n_tok, &Q4Epilogue::None, tile).unwrap();
                    }
                });
                pf_total[si][ti] += ms * uses;
                let flops: f64 = mats.iter().map(|m| 2.0 * (m.3 * m.4) as f64 * n_tok as f64).sum();
                eprintln!("PF T{n_tok:<4} {name:<30} tile{tile:<2} {:9.2} ms {:6.0} GFLOP/s", ms, flops / (ms * 1e-3) / 1e9);
            }
        }
    }
    for (ti, &n_tok) in t_dec.iter().enumerate() {
        eprintln!("DEC T{n_tok}: weight GEMVs {:.1} ms per pass ({:.1} ms per token)", dec_total[ti], dec_total[ti] / n_tok as f64);
    }
    eprintln!("DEC T1 wide 4/8/16: weight GEMVs {:.1} / {:.1} / {:.1} ms per pass", wide_total[0], wide_total[1], wide_total[2]);
    for (si, &n_tok) in t_mma.iter().enumerate() {
        for (ci, &(nr, rt, nsg, half)) in mma_cfg.iter().enumerate() {
            eprintln!("MMA T{n_tok} nr{nr} rt{rt} nsg{nsg} half={half}: {:.1} ms per pass, {:.1} tok/s from the weights alone", mma_total[si][ci], n_tok as f64 / (mma_total[si][ci] * 1e-3));
        }
    }
    for (si, &n_tok) in t_mmh.iter().enumerate() {
        for (ci, name) in ["rg2 ks4", "rg1 ks4", "rg1 ks8"].into_iter().enumerate() {
            eprintln!("MMH T{n_tok} {name}: {:.1} ms per pass, {:.1} tok/s from the weights alone", mmh_total[si][ci], n_tok as f64 / (mmh_total[si][ci] * 1e-3));
        }
    }
    for (si, &n_tok) in ts.iter().enumerate() {
        for (ti, &tile) in tiles.iter().enumerate() {
            eprintln!("PF T{n_tok} tile{tile}: {:.0} ms per chunk, {:.1} tok/s from the weight GEMMs alone", pf_total[si][ti], n_tok as f64 / (pf_total[si][ti] * 1e-3));
        }
    }
}

/// One-token GEMV at the dense shapes of Gemma 4 26B-A4B on the three kernel families
/// (LOOPY_G26_BENCH=1): the Gemma kernels, the Qwen4 quant kernels and the Inkling 2 kernels.
#[test]
fn bench_gemma_26b_dense() {
    if std::env::var("LOOPY_G26_BENCH").is_err() {
        eprintln!("set LOOPY_G26_BENCH=1 to run");
        return;
    }
    use loopy_metal::inkling2_quant::{Ink2Mat, Ink2ScaleView, Inkling2QuantKernels};
    use loopy_metal::LoopyKernels;
    let dev = MetalDevice::system_default().expect("Metal device");
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    let c = Ctx { k: Qwen4QuantKernels::new(Arc::clone(&cache)), dev };
    let gk = LoopyKernels::new(Arc::clone(&cache), false);
    let ik = Inkling2QuantKernels::new(Arc::clone(&cache)).unwrap();
    let iters = 20;
    let x = c.f32s(&Rng::new(1).vec(8192, 1.0));
    let shapes = [
        ("attn_q Q6K 4096x2816", QuantType::Q6K, 4096usize, 2816usize),
        ("attn_k Q6K 2048x2816", QuantType::Q6K, 2048, 2816),
        ("attn_q full Q6K 8192x2816", QuantType::Q6K, 8192, 2816),
        ("attn_o Q6K 2816x4096", QuantType::Q6K, 2816, 4096),
        ("attn_o full Q6K 2816x8192", QuantType::Q6K, 2816, 8192),
        ("ffn_gate Q6K 2112x2816", QuantType::Q6K, 2112, 2816),
        ("ffn_down Q8_0 2816x2112", QuantType::Q8_0, 2816, 2112),
        // 8 experts of 2 x 704 rows, as one matrix.
        ("expert gate_up IQ2S 11264x2816", QuantType::IQ2S, 11264, 2816),
    ];
    let only = std::env::var("LOOPY_G26_ONLY").ok();
    for (name, ty, rows, cols) in shapes {
        if only.as_ref().is_some_and(|o| !name.contains(o.as_str())) {
            continue;
        }
        let wb = rand_weights(ty, rows, cols, 7);
        let bytes = wb.len() as f64;
        let w = c.bytes(&wb);
        let y = c.zeros(rows * 4);
        if !matches!(ty, QuantType::IQ2S | QuantType::IQ3S) {
            let ms = bench_time(&c, iters, &|cmd| {
                gk.linear_forward(cmd, ty, &w, &x, &y, rows as u32, cols as u32, 1).unwrap();
            });
            report(&format!("gemma {name}"), bytes, ms);
        }
        if Qwen4QuantKernels::supports(ty) && cols % 256 == 0 {
            for rph in [2u32, 4, 8] {
                let m = [Q4Mat { w: w.clone(), ty, rows: rows as u32, cols: cols as u32, out: y.clone(), out_stride: rows as u32, ilv: false }];
                let ms = bench_time(&c, iters, &|cmd| {
                    if rph == 2 {
                        c.k.gemv_multi(cmd, &m, &x, cols as u32, 1, &Q4Epilogue::None).unwrap();
                    } else {
                        c.k.gemv_wide(cmd, &m, &x, cols as u32, rph).unwrap();
                    }
                });
                report(&format!("q4q/{rph} {name}"), bytes, ms);
            }
        }
        let m = [Ink2Mat { w: w.clone(), ty, rows: rows as u32, cols: cols as u32, out: y.clone(), out_stride: rows as u32, scale: Ink2ScaleView::none() }];
        let ms = bench_time(&c, iters, &|cmd| {
            ik.gemv_multi(cmd, &m, &x, cols as u32, 1).unwrap();
        });
        report(&format!("ink2  {name}"), bytes, ms);
    }

    // The fused groups the decode path runs: q + k + v from the normed input, then gate + up.
    for (name, q_rows, kv_rows, k_eq_v) in [("swa", 4096usize, 2048usize, false), ("full", 8192, 1024, true)] {
        let d = 2816usize;
        let ty = QuantType::Q6K;
        let (wq, wk, wv) = (rand_weights(ty, q_rows, d, 3), rand_weights(ty, kv_rows, d, 4), rand_weights(ty, kv_rows, d, 5));
        let bytes = (wq.len() + wk.len() + if k_eq_v { 0 } else { wv.len() }) as f64;
        let (wq, wk, wv) = (c.bytes(&wq), c.bytes(&wk), c.bytes(&wv));
        let (yq, yk, yv) = (c.zeros(q_rows * 4), c.zeros(kv_rows * 4), c.zeros(kv_rows * 4));
        let ms = bench_time(&c, iters, &|cmd| {
            gk.qkv_proj_from_norm(
                cmd, ty, k_eq_v, &x, &wq, &wk, if k_eq_v { None } else { Some(&wv) }, &yq, &yk, &yv,
                d as u32, q_rows as u32, kv_rows as u32, kv_rows as u32, 1, 1e-6,
            )
            .unwrap();
        });
        report(&format!("gemma qkv {name} fused"), bytes, ms);
        let mut m = vec![
            Q4Mat { w: wq.clone(), ty, rows: q_rows as u32, cols: d as u32, out: yq.clone(), out_stride: q_rows as u32, ilv: false },
            Q4Mat { w: wk.clone(), ty, rows: kv_rows as u32, cols: d as u32, out: yk.clone(), out_stride: kv_rows as u32, ilv: false },
        ];
        if !k_eq_v {
            m.push(Q4Mat { w: wv.clone(), ty, rows: kv_rows as u32, cols: d as u32, out: yv.clone(), out_stride: kv_rows as u32, ilv: false });
        }
        for rph in [2u32, 4] {
            let ms = bench_time(&c, iters, &|cmd| {
                if rph == 2 {
                    c.k.gemv_multi(cmd, &m, &x, d as u32, 1, &Q4Epilogue::None).unwrap();
                } else {
                    c.k.gemv_wide(cmd, &m, &x, d as u32, rph).unwrap();
                }
            });
            report(&format!("q4q/{rph} qkv {name} multi"), bytes, ms);
        }
    }
    {
        let (d, ff, ty) = (2816usize, 2112usize, QuantType::Q6K);
        let (wg, wu) = (rand_weights(ty, ff, d, 8), rand_weights(ty, ff, d, 9));
        let bytes = (wg.len() + wu.len()) as f64;
        let (wg, wu) = (c.bytes(&wg), c.bytes(&wu));
        let (yg, yu) = (c.zeros(ff * 4), c.zeros(ff * 4));
        let ms = bench_time(&c, iters, &|cmd| {
            gk.dense_mlp_gate_up_from_norm(cmd, ty, &x, &wg, &wu, &yg, d as u32, ff as u32, 1).unwrap();
        });
        report("gemma mlp gate+up fused", bytes, ms);
        let m = [
            Q4Mat { w: wg.clone(), ty, rows: ff as u32, cols: d as u32, out: yg.clone(), out_stride: ff as u32, ilv: false },
            Q4Mat { w: wu.clone(), ty, rows: ff as u32, cols: d as u32, out: yu.clone(), out_stride: ff as u32, ilv: false },
        ];
        for rph in [2u32, 4] {
            let ms = bench_time(&c, iters, &|cmd| {
                if rph == 2 {
                    c.k.gemv_multi(cmd, &m, &x, d as u32, 1, &Q4Epilogue::None).unwrap();
                } else {
                    c.k.gemv_wide(cmd, &m, &x, d as u32, rph).unwrap();
                }
                c.k.gelu_mul(cmd, &yg, &yu, &yg, ff as u32).unwrap();
            });
            report(&format!("q4q/{rph} mlp gate+up multi + gelu_mul"), bytes, ms);
        }
    }
}

/// Multi-token windows at the dense shapes of Gemma 4 26B-A4B (LOOPY_G26_BENCH=1): the Gemma
/// kernels, the Qwen4 MMA kernel and the Inkling 2 GEMM. Prints time per pass over the weights.
#[test]
fn bench_gemma_26b_windows() {
    if std::env::var("LOOPY_G26_BENCH").is_err() {
        eprintln!("set LOOPY_G26_BENCH=1 to run");
        return;
    }
    use loopy_metal::inkling2_quant::{Ink2Mat, Ink2ScaleView, Inkling2QuantKernels};
    use loopy_metal::LoopyKernels;
    let dev = MetalDevice::system_default().expect("Metal device");
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    let c = Ctx { k: Qwen4QuantKernels::new(Arc::clone(&cache)), dev };
    let gk = LoopyKernels::new(Arc::clone(&cache), false);
    let ik = Inkling2QuantKernels::new(Arc::clone(&cache)).unwrap();
    let x = c.f32s(&Rng::new(1).vec(512 * 8192, 1.0));
    let shapes = [
        ("attn_q Q6K 4096x2816", QuantType::Q6K, 4096usize, 2816usize),
        ("attn_o Q6K 2816x4096", QuantType::Q6K, 2816, 4096),
        ("ffn_gate Q6K 2112x2816", QuantType::Q6K, 2112, 2816),
        ("ffn_down Q8_0 2816x2112", QuantType::Q8_0, 2816, 2112),
        // 8 experts of 2 x 704 rows, as one matrix.
        ("expert gate_up IQ2S 11264x2816", QuantType::IQ2S, 11264, 2816),
    ];
    let only = std::env::var("LOOPY_G26_ONLY").ok();
    for (name, ty, rows, cols) in shapes {
        if only.as_ref().is_some_and(|o| !name.contains(o.as_str())) {
            continue;
        }
        let wb = rand_weights(ty, rows, cols, 7);
        let w = c.bytes(&wb);
        let y = c.zeros(512 * rows * 4);
        for n_tok in [2u32, 4, 8, 16, 128, 512] {
            let iters = if n_tok >= 128 { 2 } else { 10 };
            let flops = 2.0 * rows as f64 * cols as f64 * n_tok as f64;
            let show = |tag: &str, ms: f64| {
                eprintln!("BENCH {tag:<6} {name:<26} n_tok {n_tok:>3} {:>9.1} us {:>6.2} TFLOPS", ms * 1000.0, flops / (ms * 1e-3) / 1e12);
            };
            let ms = bench_time(&c, iters, &|cmd| {
                gk.linear_forward(cmd, ty, &w, &x, &y, rows as u32, cols as u32, n_tok).unwrap();
            });
            show("gemma", ms);
            if Qwen4QuantKernels::supports(ty) && cols % 256 == 0 {
                let m = [Q4Mat { w: w.clone(), ty, rows: rows as u32, cols: cols as u32, out: y.clone(), out_stride: rows as u32, ilv: false }];
                let ms = bench_time(&c, iters, &|cmd| {
                    if n_tok <= 2 {
                        c.k.gemv_multi(cmd, &m, &x, cols as u32, n_tok, &Q4Epilogue::None).unwrap();
                    } else {
                        let (nr, rt) = if n_tok <= 8 { (4, 1) } else if n_tok <= 48 { (4, 2) } else { (2, 8) };
                        c.k.mma_multi_tiled(cmd, &m, &x, cols as u32, n_tok, nr, rt, 4, false).unwrap();
                    }
                });
                show("q4q", ms);
                if n_tok >= 64 && Qwen4QuantKernels::mmh_supports(ty) {
                    let xh = c.zeros(Qwen4QuantKernels::mmh_halves(cols as u32, n_tok) * 2);
                    c.run(|cmd| c.k.to_half(cmd, &x, &xh, cols as u32, n_tok).unwrap());
                    for (rg, ks, tt) in [(1u32, 4u32, 1u32), (2, 4, 1), (1, 8, 1), (1, 8, 2)] {
                        let ms = bench_time(&c, iters, &|cmd| c.k.mmh_multi(cmd, &m, &xh, cols as u32, n_tok, rg, ks, tt, None).unwrap());
                        show(&format!("mmh{rg}{ks}{}", if tt == 2 { "w" } else { "" }), ms);
                    }
                }
            }
            let m = Ink2Mat { w: w.clone(), ty, rows: rows as u32, cols: cols as u32, out: y.clone(), out_stride: rows as u32, scale: Ink2ScaleView::none() };
            let ms = bench_time(&c, iters, &|cmd| {
                if n_tok <= 16 {
                    ik.gemv_multi(cmd, std::slice::from_ref(&m), &x, cols as u32, n_tok).unwrap();
                } else {
                    ik.gemm_prefill(cmd, &m, &x, cols as u32, n_tok, 0.0).unwrap();
                }
            });
            show("ink2", ms);
        }
    }
}

/// Pair counts per expert of one 512-token window of Gemma 4 26B-A4B on a natural prompt, used
/// as sampling weights so the bench routes like the model does: a few experts take hundreds of
/// pairs and a third of the active ones take four or fewer.
const G26_ROUTE_COUNTS: [u32; 104] = [
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 6, 7, 7, 7, 7,
    8, 9, 9, 10, 10, 10, 10, 11, 12, 12, 12, 13, 15, 16, 18, 19, 20, 20, 21, 22, 22, 25, 29, 31, 34, 35, 36, 42, 42, 43, 45, 45, 47, 52, 52,
    54, 58, 60, 61, 63, 66, 75, 96, 101, 112, 118, 132, 139, 146, 146, 173, 239, 254, 255, 361, 406,
];

fn g26_topk(n_tok: usize, seed: u64) -> Vec<u32> {
    let mut rng = Rng::new(seed);
    let w: Vec<f64> = (0..128).map(|e| G26_ROUTE_COUNTS.get(e).map_or(0.3, |&c| c as f64)).collect();
    let total: f64 = w.iter().sum();
    let mut ids = Vec::with_capacity(n_tok * 8);
    for _ in 0..n_tok {
        let mut chosen: Vec<u32> = Vec::new();
        while chosen.len() < 8 {
            let mut r = rng.uniform() as f64 * total;
            let mut e = 127u32;
            for (i, wi) in w.iter().enumerate() {
                if r < *wi {
                    e = i as u32;
                    break;
                }
                r -= wi;
            }
            // Spread the hot experts over the id range.
            let e = (e * 37) % 128;
            if !chosen.contains(&e) {
                chosen.push(e);
            }
        }
        ids.extend_from_slice(&chosen);
    }
    ids
}

/// Expert pass of a prefill window at the shapes of Gemma 4 26B-A4B, step by step
/// (LOOPY_G26_BENCH=1, LOOPY_PF_T=51,128,512, LOOPY_XMOE_GV=4).
#[test]
fn bench_xmoe_26b() {
    if std::env::var("LOOPY_G26_BENCH").is_err() {
        eprintln!("set LOOPY_G26_BENCH=1 to run");
        return;
    }
    use loopy_metal::inkling2_quant::{Inkling2QuantKernels, INK2_MOE_PREFILL_PLAN_BYTES};
    let dev = MetalDevice::system_default().expect("Metal device");
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    let c = Ctx { k: Qwen4QuantKernels::new(Arc::clone(&cache)), dev };
    let ik = Inkling2QuantKernels::new(Arc::clone(&cache)).unwrap();
    let (d, ff, n_exp, top_k) = (2816usize, 704usize, 128usize, 8usize);
    let (gu_ty, dn_ty) = (QuantType::IQ2S, QuantType::IQ4NL);
    let gu_one = rand_weights(gu_ty, 2 * ff, d, 11);
    let dn_one = rand_weights(dn_ty, d, ff, 12);
    let w_gu = c.bytes(&gu_one.repeat(n_exp));
    let w_dn = c.bytes(&dn_one.repeat(n_exp));
    let gv_max: u32 = std::env::var("LOOPY_XMOE_GV").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let toks: Vec<usize> = std::env::var("LOOPY_PF_T")
        .map(|v| v.split(',').filter_map(|t| t.trim().parse().ok()).collect())
        .unwrap_or_else(|_| vec![51, 128, 512]);
    let (gv_gu_y, gv_dn_y) = Inkling2QuantKernels::moe_prefill_gv_tgs(d as u32, ff as u32, gu_ty, dn_ty, top_k as u32);
    for n_tok in toks {
        let pairs = n_tok * top_k;
        let dims = XmoeDims::new(pairs, n_exp);
        let ids = g26_topk(n_tok, 5);
        let exp_ids = c.u32s(&ids);
        let wts = c.f32s(&vec![0.125f32; pairs]);
        let x = c.f32s(&Rng::new(3).vec(n_tok * d, 1.0));
        let iplan = c.zeros(INK2_MOE_PREFILL_PLAN_BYTES);
        let pair_tok = c.zeros(pairs * 4 + 64);
        let pair_kslot = c.zeros(pairs * 4 + 64);
        let xp = c.zeros(dims.plan_bytes());
        let xg = c.zeros(dims.half_bytes(d as u32));
        let ih = c.zeros(dims.half_bytes(ff as u32));
        let inter = c.zeros(pairs * ff * 4);
        let partial = c.zeros(pairs * d * 4);
        let out = c.zeros(n_tok * d * 4);
        let (nt, du, fu, ku) = (n_tok as u32, d as u32, ff as u32, top_k as u32);
        let plan = |cmd: &CommandBatch<'_>| {
            c.k.xmoe_plan(cmd, &exp_ids, &iplan, &pair_tok, &pair_kslot, &xp, dims, nt, n_exp as u32, ku, gv_max, du, fu, gv_gu_y, gv_dn_y).unwrap();
        };
        c.run(plan);
        let st = read_u32(&xp, 40);
        let mut cnt = vec![0u32; n_exp];
        for &e in &ids {
            cnt[e as usize] += 1;
        }
        let gv_pairs: u32 = cnt.iter().filter(|&&v| v <= gv_max).sum();
        eprintln!(
            "BENCH xmoe n_tok {n_tok}: active {} groups {} t64 {} t32 {} t16 {} gv {} ({} pairs), slots {}",
            cnt.iter().filter(|&&v| v > 0).count(), st[32], st[33], st[34], st[35], st[36], gv_pairs,
            64 * st[33] + 32 * st[34] + 16 * st[35]
        );
        let iters = 8;
        // The router writes its own ids into a second buffer, so the plan above stays as it is.
        let gk = loopy_metal::LoopyKernels::new(Arc::clone(&cache), false);
        let w_router = c.f32s(&Rng::new(21).vec(n_exp * d, 0.05));
        let (gi_scale, dn_scale) = (c.f32s(&vec![1.0f32; d]), c.f32s(&vec![1.0f32; n_exp]));
        let (r_ids, r_wts) = (c.zeros(pairs * 4), c.zeros(pairs * 4));
        type BenchStep<'a> = (&'a str, Box<dyn Fn(&CommandBatch<'_>) + 'a>);
        let steps: Vec<BenchStep<'_>> = vec![
            ("route", Box::new(|cmd| {
                gk.moe_prefill_route(
                    cmd, QuantType::F32, &x, &w_router, &gi_scale, &dn_scale, &r_ids.buffer, &r_wts.buffer, &inter.buffer, &partial.buffer,
                    du, fu, n_exp as u32, ku, nt, 1e-6,
                )
                .unwrap()
            })),
            ("plan", Box::new(plan)),
            ("gather", Box::new(|cmd| c.k.xmoe_gather(cmd, &x, &xp, &xg, dims, du, du, ku).unwrap())),
            ("gv gate_up", Box::new(|cmd| ik.moe_prefill_gv_gate_up(cmd, gu_ty, &w_gu, &x, &iplan, &pair_tok, &pair_kslot, &inter, nt, du, fu, ku, du).unwrap())),
            ("tile gate_up", Box::new(|cmd| c.k.xmoe_gate_up(cmd, gu_ty, &w_gu, &xg, &xp, &ih, dims, du, fu, ku).unwrap())),
            ("tile down", Box::new(|cmd| c.k.xmoe_down(cmd, dn_ty, &w_dn, &ih, &xp, &partial, dims, du, fu, ku).unwrap())),
            ("gv down", Box::new(|cmd| ik.moe_prefill_gv_down(cmd, dn_ty, &w_dn, &inter, &iplan, &pair_tok, &pair_kslot, &partial, nt, du, fu, ku).unwrap())),
            ("combine", Box::new(|cmd| c.k.xmoe_combine(cmd, &partial, &wts, &out, nt, du, ku, du).unwrap())),
        ];
        let mut total = 0.0;
        for (name, f) in &steps {
            let ms = bench_time(&c, iters, f.as_ref());
            total += ms;
            eprintln!("BENCH xmoe n_tok {n_tok:>3} {name:<13} {:>8.1} us  x30 {:>6.1} ms", ms * 1000.0, ms * 30.0);
        }
        eprintln!("BENCH xmoe n_tok {n_tok:>3} total         {:>8.1} us  x30 {:>6.1} ms", total * 1000.0, total * 30.0);
    }
}

/// Dense matrices of Gemma 4 26B-A4B in 1 to 8 token windows: the kernels a decode step and a
/// speculative verify window can pick from. Timing only, gated by `LOOPY_G26_BENCH`.
#[test]
fn bench_gemma_26b_verify() {
    if std::env::var("LOOPY_G26_BENCH").is_err() {
        eprintln!("set LOOPY_G26_BENCH=1 to run");
        return;
    }
    use loopy_metal::LoopyKernels;
    let dev = MetalDevice::system_default().expect("Metal device");
    let cache = Arc::new(PipelineCache::new(dev.clone()));
    let c = Ctx { k: Qwen4QuantKernels::new(Arc::clone(&cache)), dev };
    let gk = LoopyKernels::new(Arc::clone(&cache), false);
    let x = c.f32s(&Rng::new(1).vec(8 * 8192, 1.0));
    let shapes = [
        ("attn_q Q6K 4096x2816", QuantType::Q6K, 4096usize, 2816usize),
        ("attn_o Q6K 2816x4096", QuantType::Q6K, 2816, 4096),
        ("ffn_gate Q6K 2112x2816", QuantType::Q6K, 2112, 2816),
        ("ffn_down Q8_0 2816x2112", QuantType::Q8_0, 2816, 2112),
    ];
    let only = std::env::var("LOOPY_G26_ONLY").ok();
    for (name, ty, rows, cols) in shapes {
        if only.as_ref().is_some_and(|o| !name.contains(o.as_str())) {
            continue;
        }
        let w = c.bytes(&rand_weights(ty, rows, cols, 7));
        let y = c.zeros(8 * rows * 4);
        let (ru, cu) = (rows as u32, cols as u32);
        for n_tok in 1u32..=8 {
            let mut line = format!("BENCH verify {name:<24} n_tok {n_tok}:");
            let mut add = |tag: &str, ms: f64| line.push_str(&format!(" {tag} {:.1}", ms * 1000.0));
            add("generic", bench_time(&c, 10, &|cmd| gk.linear_forward(cmd, ty, &w, &x, &y, ru, cu, n_tok).unwrap()));
            if Qwen4QuantKernels::supports(ty) && cols % 256 == 0 {
                let m = [Q4Mat { w: w.clone(), ty, rows: ru, cols: cu, out: y.clone(), out_stride: ru, ilv: false }];
                if n_tok == 1 {
                    add("gemv_wide4", bench_time(&c, 10, &|cmd| c.k.gemv_wide(cmd, &m, &x, cu, 4).unwrap()));
                }
                add("gemv", bench_time(&c, 10, &|cmd| c.k.gemv_multi(cmd, &m, &x, cu, n_tok, &Q4Epilogue::None).unwrap()));
                if n_tok >= 2 {
                    // (8-row tiles per simdgroup, simdgroups per threadgroup)
                    for (nr, nsg) in [(2u32, 4u32), (4, 4), (4, 2)] {
                        let ms = bench_time(&c, 10, &|cmd| c.k.mma_multi_tiled(cmd, &m, &x, cu, n_tok, nr, 1, nsg, false).unwrap());
                        add(&format!("mma{nr}x{nsg}"), ms);
                    }
                }
            }
            eprintln!("{line}");
        }
    }
}

/// Gemma 4 31B dense decode GEMVs at real shapes (`LOOPY_Q4Q_BENCH_GEMMA=1`).
#[test]
fn bench_gemma_dense() {
    if std::env::var("LOOPY_Q4Q_BENCH_GEMMA").is_err() {
        eprintln!("set LOOPY_Q4Q_BENCH_GEMMA=1 to run");
        return;
    }
    let c = ctx();
    let iters = 10;
    let x = c.f32s(&Rng::new(1).vec(4 * 21504, 1.0));
    /// (type, rows, cols) of each matrix in a group.
    type Mats = Vec<(QuantType, usize, usize)>;
    let groups: [(&str, Mats); 7] = [
        ("ref Q4_K 21504x5376", vec![(QuantType::Q4K, 21504, 5376)]),
        ("ref Q6_K 21504x5376", vec![(QuantType::Q6K, 21504, 5376)]),
        ("ref IQ4_XS 21504x5376", vec![(QuantType::IQ4XS, 21504, 5376)]),
        ("ffn gate+up IQ3_XXS 2x21504x5376", vec![(QuantType::IQ3XXS, 21504, 5376), (QuantType::IQ3XXS, 21504, 5376)]),
        ("ffn down IQ3_XXS 5376x21504", vec![(QuantType::IQ3XXS, 5376, 21504)]),
        ("attn_output IQ3_S 5376x8192", vec![(QuantType::IQ3S, 5376, 8192)]),
        ("q+k IQ2_S + v IQ3_XXS", vec![(QuantType::IQ2S, 8192, 5376), (QuantType::IQ2S, 4096, 5376), (QuantType::IQ3XXS, 4096, 5376)]),
    ];
    let rphs: Vec<u32> = std::env::var("LOOPY_Q4Q_BENCH_RPH")
        .ok()
        .map(|v| v.split(',').filter_map(|s| s.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![4]);
    for (name, specs) in groups.iter() {
        let mats: Vec<(BufferView, usize, QuantType, usize, usize)> = specs
            .iter()
            .enumerate()
            .map(|(i, &(ty, r, cc))| {
                let w = rand_weights(ty, r, cc, 10 + i as u64);
                (c.bytes(&w), w.len(), ty, r, cc)
            })
            .collect();
        let bytes: f64 = mats.iter().map(|m| m.1 as f64).sum();
        let outs: Vec<BufferView> = mats.iter().map(|m| c.zeros(m.3 * 4)).collect();
        let qm: Vec<Q4Mat> = mats
            .iter()
            .zip(&outs)
            .map(|(m, o)| Q4Mat { w: m.0.clone(), ty: m.2, rows: m.3 as u32, cols: m.4 as u32, out: o.clone(), out_stride: m.3 as u32, ilv: false })
            .collect();
        let cols = mats[0].4 as u32;
        for &rph in &rphs {
            let ms = bench_time(&c, iters, &|cmd| c.k.gemv_wide(cmd, &qm, &x, cols, rph).unwrap());
            report(&format!("{name} rph{rph}"), bytes, ms);
        }
        if specs.iter().all(|s| ilv_words(s.0).is_some()) {
            let qi: Vec<Q4Mat> = specs
                .iter()
                .enumerate()
                .zip(&outs)
                .map(|((i, &(ty, r, cc)), o)| {
                    let w = rand_weights(ty, r, cc, 10 + i as u64);
                    Q4Mat { w: c.bytes(&ilv_pack(ty, &w, r, cc)), ty, rows: r as u32, cols: cc as u32, out: o.clone(), out_stride: r as u32, ilv: true }
                })
                .collect();
            for &rph in &rphs {
                let ms = bench_time(&c, iters, &|cmd| c.k.gemv_wide(cmd, &qi, &x, cols, rph).unwrap());
                report(&format!("{name} ilv rph{rph}"), bytes, ms);
            }
        }
    }
}

/// GGUF rows in the 4-row interleaved .loopy-pack layout (`FC_ILV`).
fn ilv_pack(ty: QuantType, w: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let words = ilv_words(ty).expect("interleaved type") as usize;
    let n_blocks = cols / 256;
    let block_bytes = ty.row_bytes(256);
    let mut out = vec![0u8; rows / 4 * n_blocks * words * 16];
    loopy_gguf::pack_q4q_ilv4_groups(w, block_bytes, n_blocks, words, rows / 4, &mut out);
    out
}

/// The dense kernels give the same bits on the interleaved layout as on GGUF rows.
#[test]
fn ilv_layout_matches_raw() {
    let c = ctx();
    let types = [QuantType::IQ2XS, QuantType::IQ2S, QuantType::IQ3XXS, QuantType::IQ3S];
    for ty in types {
        for (rows, cols) in [(36usize, 256usize), (132, 1024), (700, 5376)] {
            let w = rand_weights(ty, rows, cols, 1700 + rows as u64 + ty as u64);
            let wi = ilv_pack(ty, &w, rows, cols);
            let (wv, wiv) = (c.bytes(&w), c.bytes(&wi));
            let mat = |ilv: bool, out: &BufferView| Q4Mat {
                w: if ilv { wiv.clone() } else { wv.clone() },
                ty,
                rows: rows as u32,
                cols: cols as u32,
                out: out.clone(),
                out_stride: rows as u32,
                ilv,
            };
            let what = format!("{ty:?} {rows}x{cols}");
            // One-token GEMV.
            let x = Rng::new(1701).vec(130 * cols, 1.0);
            let xv = c.f32s(&x);
            for rph in [4u32, 8, 16] {
                let (a, b) = (c.zeros(rows * 4), c.zeros(rows * 4));
                c.run(|cmd| c.k.gemv_wide(cmd, &[mat(false, &a)], &xv, cols as u32, rph).unwrap());
                c.run(|cmd| c.k.gemv_wide(cmd, &[mat(true, &b)], &xv, cols as u32, rph).unwrap());
                assert_bits_eq(&read_f32(&b, rows), &read_f32(&a, rows), &format!("gemv_wide rph{rph} {what}"));
            }
            for n_tok in [1u32, 2] {
                let n = rows * n_tok as usize;
                let (a, b) = (c.zeros(n * 4), c.zeros(n * 4));
                c.run(|cmd| c.k.gemv_multi(cmd, &[mat(false, &a)], &xv, cols as u32, n_tok, &Q4Epilogue::None).unwrap());
                c.run(|cmd| c.k.gemv_multi(cmd, &[mat(true, &b)], &xv, cols as u32, n_tok, &Q4Epilogue::None).unwrap());
                assert_bits_eq(&read_f32(&b, n), &read_f32(&a, n), &format!("gemv_multi T{n_tok} {what}"));
            }
            // MMA windows.
            for (n_tok, nr, rt, half) in [(3u32, 4u32, 1u32, false), (20, 4, 2, false), (70, 2, 8, false), (9, 4, 2, true)] {
                let n = rows * n_tok as usize;
                let (a, b) = (c.zeros(n * 4), c.zeros(n * 4));
                c.run(|cmd| c.k.mma_multi_tiled(cmd, &[mat(false, &a)], &xv, cols as u32, n_tok, nr, rt, 4, half).unwrap());
                c.run(|cmd| c.k.mma_multi_tiled(cmd, &[mat(true, &b)], &xv, cols as u32, n_tok, nr, rt, 4, half).unwrap());
                assert_bits_eq(&read_f32(&b, n), &read_f32(&a, n), &format!("mma T{n_tok} nr{nr} rt{rt} half{half} {what}"));
            }
            // Half-staged GEMM, with and without column chunks.
            for n_tok in [70u32, 129] {
                let n = rows * n_tok as usize;
                let xh = c.zeros(Qwen4QuantKernels::mmh_halves(cols as u32, n_tok) * 2);
                c.run(|cmd| c.k.to_half(cmd, &xv, &xh, cols as u32, n_tok).unwrap());
                for (rg, ks, tt) in [(2u32, 4u32, 1u32), (1, 8, 2)] {
                    if !Qwen4QuantKernels::mmh_cols_ok(ty, cols as u32, ks) {
                        continue;
                    }
                    let (a, b) = (c.zeros(n * 4), c.zeros(n * 4));
                    c.run(|cmd| c.k.mmh_multi(cmd, &[mat(false, &a)], &xh, cols as u32, n_tok, rg, ks, tt, None).unwrap());
                    c.run(|cmd| c.k.mmh_multi(cmd, &[mat(true, &b)], &xh, cols as u32, n_tok, rg, ks, tt, None).unwrap());
                    assert_bits_eq(&read_f32(&b, n), &read_f32(&a, n), &format!("mmh T{n_tok} rg{rg} ks{ks} tt{tt} {what}"));
                }
                let nk = 2u32;
                if Qwen4QuantKernels::mmh_can_split(&mat(false, &xh), nk) {
                    let parts = c.zeros(Qwen4QuantKernels::mmh_split_bytes(rows as u32, n_tok, nk));
                    let (a, b) = (c.zeros(n * 4), c.zeros(n * 4));
                    c.run(|cmd| c.k.mmh_multi(cmd, &[mat(false, &a)], &xh, cols as u32, n_tok, 1, 4, 1, Some((&parts, nk))).unwrap());
                    c.run(|cmd| c.k.mmh_multi(cmd, &[mat(true, &b)], &xh, cols as u32, n_tok, 1, 4, 1, Some((&parts, nk))).unwrap());
                    assert_bits_eq(&read_f32(&b, n), &read_f32(&a, n), &format!("mmh split{nk} T{n_tok} {what}"));
                }
            }
        }
    }
    // Two interleaved types in one call (Gemma 4 31B q/k IQ2_S + v IQ3_XXS).
    let (rows, cols) = (132usize, 1024usize);
    let x = Rng::new(1702).vec(cols, 1.0);
    let xv = c.f32s(&x);
    let mut raw = Vec::new();
    let mut ilv = Vec::new();
    for (i, ty) in [QuantType::IQ2S, QuantType::IQ2S, QuantType::IQ3XXS].into_iter().enumerate() {
        let w = rand_weights(ty, rows, cols, 1710 + i as u64);
        let wi = ilv_pack(ty, &w, rows, cols);
        let (a, b) = (c.zeros(rows * 4), c.zeros(rows * 4));
        raw.push(Q4Mat { w: c.bytes(&w), ty, rows: rows as u32, cols: cols as u32, out: a, out_stride: rows as u32, ilv: false });
        ilv.push(Q4Mat { w: c.bytes(&wi), ty, rows: rows as u32, cols: cols as u32, out: b, out_stride: rows as u32, ilv: true });
    }
    c.run(|cmd| c.k.gemv_wide(cmd, &raw, &xv, cols as u32, 4).unwrap());
    c.run(|cmd| c.k.gemv_wide(cmd, &ilv, &xv, cols as u32, 4).unwrap());
    for (a, b) in raw.iter().zip(&ilv) {
        assert_bits_eq(&read_f32(&b.out, rows), &read_f32(&a.out, rows), "gemv_wide mixed group");
    }
    // Raw and interleaved matrices do not share a call.
    let mixed = [raw[0].clone(), ilv[1].clone()];
    assert!(c.k.gemv_wide(&CommandBatch::begin_concurrent(&c.dev, None, Some("ilv_mix")).unwrap(), &mixed, &xv, cols as u32, 4).is_err());
}

#[test]
fn mmh_small_and_q4k_match_gemv() {
    let c = ctx();
    let (rows, cols) = (132usize, 1024usize);
    let x = Rng::new(1801).vec(40 * cols, 1.0);
    let xv = c.f32s(&x);

    for ty in [QuantType::Q4K, QuantType::IQ2S, QuantType::IQ3XXS, QuantType::IQ3S] {
        let w = rand_weights(ty, rows, cols, 1810 + ty as u64);
        let wv = c.bytes(&w);
        let can_ilv = matches!(ty, QuantType::IQ2S | QuantType::IQ3XXS | QuantType::IQ3S);
        let wiv = can_ilv.then(|| c.bytes(&ilv_pack(ty, &w, rows, cols)));

        for (n_tok, tile_nt) in [(2u32, 8u32), (7, 8), (8, 8), (15, 16), (16, 16), (24, 32), (32, 32)] {
            let n = rows * n_tok as usize;
            let xh = c.zeros(Qwen4QuantKernels::mmh_halves(cols as u32, n_tok) * 2);
            c.run(|cmd| c.k.to_half(cmd, &xv, &xh, cols as u32, n_tok).unwrap());
            let ref_out = c.zeros(n * 4);
            let small_out = c.zeros(n * 4);
            let m_ref = Q4Mat { w: wv.clone(), ty, rows: rows as u32, cols: cols as u32, out: ref_out.clone(), out_stride: rows as u32, ilv: false };
            let m_sm = Q4Mat { w: wv.clone(), ty, rows: rows as u32, cols: cols as u32, out: small_out.clone(), out_stride: rows as u32, ilv: false };
            c.run(|cmd| c.k.gemv_multi(cmd, &[m_ref], &xv, cols as u32, n_tok, &Q4Epilogue::None).unwrap());
            c.run(|cmd| c.k.mmh_small_multi(cmd, &[m_sm], &xh, cols as u32, n_tok, tile_nt).unwrap());
            let r = read_f32(&ref_out, n);
            let s = read_f32(&small_out, n);
            let mut max_diff = 0.0f32;
            for (&a, &b) in r.iter().zip(&s) {
                max_diff = max_diff.max((a - b).abs());
            }
            assert!(max_diff < 0.05, "{ty:?} T{n_tok} NT{tile_nt}: max_diff={max_diff}");
            if let Some(ref wiv) = wiv {
                let ilv_out = c.zeros(n * 4);
                let m_ilv = Q4Mat { w: wiv.clone(), ty, rows: rows as u32, cols: cols as u32, out: ilv_out.clone(), out_stride: rows as u32, ilv: true };
                c.run(|cmd| c.k.mmh_small_multi(cmd, &[m_ilv], &xh, cols as u32, n_tok, tile_nt).unwrap());
                assert_bits_eq(&read_f32(&ilv_out, n), &s, &format!("mmh_small ilv {ty:?} T{n_tok} NT{tile_nt}"));
            }
        }
    }

    // Also verify Q4_K in regular mmh_multi (prefill tile >= 40 tokens).
    let w = rand_weights(QuantType::Q4K, rows, cols, 1899);
    let wv = c.bytes(&w);
    let n_tok = 40u32;
    let n = rows * n_tok as usize;
    let xh = c.zeros(Qwen4QuantKernels::mmh_halves(cols as u32, n_tok) * 2);
    c.run(|cmd| c.k.to_half(cmd, &xv, &xh, cols as u32, n_tok).unwrap());
    let ref_out = c.zeros(n * 4);
    let mmh_out = c.zeros(n * 4);
    let m_ref = Q4Mat { w: wv.clone(), ty: QuantType::Q4K, rows: rows as u32, cols: cols as u32, out: ref_out.clone(), out_stride: rows as u32, ilv: false };
    let m_mmh = Q4Mat { w: wv.clone(), ty: QuantType::Q4K, rows: rows as u32, cols: cols as u32, out: mmh_out.clone(), out_stride: rows as u32, ilv: false };
    c.run(|cmd| c.k.gemv_multi(cmd, &[m_ref], &xv, cols as u32, n_tok, &Q4Epilogue::None).unwrap());
    c.run(|cmd| c.k.mmh_multi(cmd, &[m_mmh], &xh, cols as u32, n_tok, 1, 4, 1, None).unwrap());
    let mut max_diff = 0.0f32;
    for (&a, b) in read_f32(&ref_out, n).iter().zip(read_f32(&mmh_out, n)) {
        max_diff = max_diff.max((a - b).abs());
    }
    assert!(max_diff < 0.05, "Q4K mmh_multi T40: max_diff={max_diff}");
}

#[test]
fn bench_glimmer_m6() {
    if std::env::var("LOOPY_GLIMMER_BENCH").is_err() {
        return;
    }
    let c = ctx();
    let iters = 15;

    // 1. Target FFN gate+up (20480 x 6656) across IQ3_S, IQ2_S, IQ3_XXS (raw vs ilv) and Q4_K (4096 x 6656).
    let x_big = c.f32s(&Rng::new(71).vec(128 * 20480, 0.5));
    let xh_big = c.zeros(Qwen4QuantKernels::mmh_halves(20480, 128) * 2);

    for (label, ty, rows, cols) in [
        ("ffn_gate_iq3s", QuantType::IQ3S, 20480usize, 6656usize),
        ("ffn_gate_iq2s", QuantType::IQ2S, 20480, 6656),
        ("ffn_gate_iq3xxs", QuantType::IQ3XXS, 20480, 6656),
        ("ffn_down_iq3s", QuantType::IQ3S, 6656, 20480),
        ("attn_q_q4k", QuantType::Q4K, 4096, 6656),
        ("dfl_fc_q40", QuantType::Q4_0, 2560, 33280),
        ("dfl_ffn_q40", QuantType::Q4_0, 10240, 2560),
    ] {
        let wb = rand_weights(ty, rows, cols, 99 + ty as u64);
        let bytes = wb.len() as f64;
        let w_raw = c.bytes(&wb);
        let can_ilv = matches!(ty, QuantType::IQ2S | QuantType::IQ3XXS | QuantType::IQ3S);
        let w_ilv = can_ilv.then(|| c.bytes(&ilv_pack(ty, &wb, rows, cols)));
        let y = c.zeros(rows * 128 * 4);

        let mk = |ilv: bool| {
            [Q4Mat {
                w: if ilv { w_ilv.as_ref().unwrap().clone() } else { w_raw.clone() },
                ty,
                rows: rows as u32,
                cols: cols as u32,
                out: y.clone(),
                out_stride: rows as u32,
                ilv,
            }]
        };

        eprintln!("\n=== {label} ({rows}x{cols}, {:.1} MiB) ===", bytes / 1048576.0);
        // n_tok = 1
        for ilv in [false, true] {
            if ilv && !can_ilv {
                continue;
            }
            let m = mk(ilv);
            let tag = if ilv { "ilv" } else { "raw" };
            let ms_m = bench_time(&c, iters, &|cmd| {
                c.k.gemv_multi(cmd, &m, &x_big, cols as u32, 1, &Q4Epilogue::None).unwrap();
            });
            let ms_w4 = bench_time(&c, iters, &|cmd| {
                c.k.gemv_wide(cmd, &m, &x_big, cols as u32, 4).unwrap();
            });
            let ms_w8 = bench_time(&c, iters, &|cmd| {
                c.k.gemv_wide(cmd, &m, &x_big, cols as u32, 8).unwrap();
            });
            let ms_w16 = bench_time(&c, iters, &|cmd| {
                c.k.gemv_wide(cmd, &m, &x_big, cols as u32, 16).unwrap();
            });
            eprintln!(
                "  T1  {tag}: gemv_multi={ms_m:.3}ms ({:.0} GB/s)  wide4={ms_w4:.3}ms ({:.0})  wide8={ms_w8:.3}ms ({:.0})  wide16={ms_w16:.3}ms ({:.0})",
                bytes / (ms_m * 1e6),
                bytes / (ms_w4 * 1e6),
                bytes / (ms_w8 * 1e6),
                bytes / (ms_w16 * 1e6),
            );
        }

        // n_tok = 8, 16, 24, 32, 64, 128
        for ilv in [false, true] {
            if ilv && !can_ilv {
                continue;
            }
            let m = mk(ilv);
            let tag = if ilv { "ilv" } else { "raw" };
            for n_tok in [8u32, 16, 24, 32, 64, 128] {
                if n_tok > 32 && label.starts_with("dfl_") {
                    continue;
                }
                c.run(|cmd| c.k.to_half(cmd, &x_big, &xh_big, cols as u32, n_tok).unwrap());
                let tile_nt = if n_tok <= 8 { 8 } else if n_tok <= 16 { 16 } else { 32 };
                let ms_sm = if n_tok <= 32 {
                    bench_time(&c, iters, &|cmd| {
                        c.k.mmh_small_multi(cmd, &m, &xh_big, cols as u32, n_tok, tile_nt).unwrap();
                    })
                } else {
                    f64::NAN
                };
                let ms_m14 = bench_time(&c, iters, &|cmd| {
                    c.k.mmh_multi(cmd, &m, &xh_big, cols as u32, n_tok, 1, 4, 1, None).unwrap();
                });
                let ms_m24 = bench_time(&c, iters, &|cmd| {
                    c.k.mmh_multi(cmd, &m, &xh_big, cols as u32, n_tok, 2, 4, 1, None).unwrap();
                });
                let ms_m18 = if Qwen4QuantKernels::mmh_cols_ok(ty, cols as u32, 8) {
                    bench_time(&c, iters, &|cmd| {
                        c.k.mmh_multi(cmd, &m, &xh_big, cols as u32, n_tok, 1, 8, 1, None).unwrap();
                    })
                } else {
                    f64::NAN
                };
                let ms_m182 = if n_tok >= 64 && Qwen4QuantKernels::mmh_cols_ok(ty, cols as u32, 8) {
                    bench_time(&c, iters, &|cmd| {
                        c.k.mmh_multi(cmd, &m, &xh_big, cols as u32, n_tok, 1, 8, 2, None).unwrap();
                    })
                } else {
                    f64::NAN
                };
                eprintln!(
                    "  T{n_tok:<3} {tag}: small({tile_nt})={ms_sm:.3}ms  mmh141={ms_m14:.3}ms  mmh241={ms_m24:.3}ms  mmh181={ms_m18:.3}ms  mmh182={ms_m182:.3}ms"
                );
            }
        }
    }

    // 2. LM Head (202048 x 6656 IQ3_S): full raw/ilv vs 2-stage 1-bit sign coarse + 1024 exact refine!
    let vocab = 202048usize;
    let d = 6656usize;
    let wb = rand_weights(QuantType::IQ3S, vocab, d, 505);
    let bytes = wb.len() as f64;
    let w_ilv = c.bytes(&ilv_pack(QuantType::IQ3S, &wb, vocab, d));
    let w_bits = c.zeros(vocab * (d / 8));
    let rnorm = c.f32s(&vec![1.0f32; vocab]);
    let cand_ids = c.zeros(32 * 1024 * 4);
    let cand_logits = c.zeros(32 * 1024 * 4);
    let out_tok = c.zeros(32 * 16 * 4);
    let out_val = c.zeros(32 * 16 * 4);
    let logits_full = c.zeros(vocab * 16 * 4);
    eprintln!("\n=== lm_head_iq3s ({vocab}x{d}, full={:.1} MiB, 1b={:.1} MiB) ===", bytes / 1048576.0, (vocab * (d / 8)) as f64 / 1048576.0);
    for n_tok in [1u32, 8, 16, 32] {
        let m_ilv = [Q4Mat {
            w: w_ilv.clone(),
            ty: QuantType::IQ3S,
            rows: vocab as u32,
            cols: d as u32,
            out: logits_full.clone(),
            out_stride: vocab as u32,
            ilv: true,
        }];
        let ms_full = if n_tok == 1 {
            bench_time(&c, 10, &|cmd| {
                c.k.gemv_wide(cmd, &m_ilv, &x_big, d as u32, 4).unwrap();
            })
        } else if n_tok <= 16 {
            c.run(|cmd| c.k.to_half(cmd, &x_big, &xh_big, d as u32, n_tok).unwrap());
            let tile_nt = if n_tok <= 8 { 8 } else { 16 };
            bench_time(&c, 10, &|cmd| {
                c.k.mmh_small_multi(cmd, &m_ilv, &xh_big, d as u32, n_tok, tile_nt).unwrap();
            })
        } else {
            f64::NAN
        };
        let ms_2s = bench_time(&c, 10, &|cmd| {
            c.k.head_2stage_1b(
                cmd,
                &m_ilv[0],
                &w_bits,
                &rnorm,
                &x_big,
                &xh_big,
                &cand_ids,
                &cand_logits,
                &out_tok,
                &out_val,
                n_tok,
                d as u32,
                128,
                8,
                1,
                1.0,
                0.0,
            )
            .unwrap();
        });
        eprintln!("  T{n_tok:<2}: full_ilv={ms_full:.3}ms  head_2stage_1b={ms_2s:.3}ms  speedup={:.2}x", ms_full / ms_2s);
    }
}

#[test]
fn bench_glimmer_head_1b() {
    if std::env::var("LOOPY_GLIMMER_HEAD_BENCH").is_err() {
        return;
    }
    let c = ctx();
    let vocab = 202048usize;
    let d = 6656usize;
    let vocab_pad = vocab.next_multiple_of(128);
    let n_steps = d / 64;
    let wb = rand_weights(QuantType::IQ3S, vocab, d, 505);
    let w_ilv = c.bytes(&ilv_pack(QuantType::IQ3S, &wb, vocab, d));
    let w_bits = c.zeros(n_steps * vocab_pad * 8);
    let rnorm = c.f32s(&vec![1.0f32; vocab]);
    let x = c.f32s(&Rng::new(71).vec(32 * d, 0.5));
    let xh = c.zeros(Qwen4QuantKernels::mmh_halves(d as u32, 32) * 2);
    let cand_ids = c.zeros(32 * 1024 * 4);
    let cand_logits = c.zeros(32 * 1024 * 4);
    let out_tok = c.zeros(32 * 16 * 4);
    let out_val = c.zeros(32 * 16 * 4);
    let logits_full = c.zeros(vocab * 16 * 4);

    eprintln!("\n=== M4R head_2stage_1b ({vocab}x{d}, full=551.1 MiB, 1b=160.3 MiB) ===");
    for n_tok in [1u32, 4, 8, 16, 32] {
        let m_ilv = [Q4Mat {
            w: w_ilv.clone(),
            ty: QuantType::IQ3S,
            rows: vocab as u32,
            cols: d as u32,
            out: logits_full.clone(),
            out_stride: vocab as u32,
            ilv: true,
        }];
        let ms_full = if n_tok == 1 {
            bench_time(&c, 12, &|cmd| {
                c.k.gemv_wide(cmd, &m_ilv, &x, d as u32, 8).unwrap();
            })
        } else if n_tok <= 8 {
            bench_time(&c, 12, &|cmd| {
                c.k.mma_multi_tiled(cmd, &m_ilv, &x, d as u32, n_tok, 4, 1, 4, false).unwrap();
            })
        } else if n_tok <= 16 {
            bench_time(&c, 12, &|cmd| {
                c.k.mma_multi_tiled(cmd, &m_ilv, &x, d as u32, n_tok, 4, 2, 4, true).unwrap();
            })
        } else {
            f64::NAN
        };
        let ms_2s = bench_time(&c, 12, &|cmd| {
            c.k.head_2stage_1b(
                cmd,
                &m_ilv[0],
                &w_bits,
                &rnorm,
                &x,
                &xh,
                &cand_ids,
                &cand_logits,
                &out_tok,
                &out_val,
                n_tok,
                d as u32,
                128,
                8,
                1,
                1.0,
                0.0,
            )
            .unwrap();
        });
        eprintln!(
            "  T{n_tok:<2}: full_ilv_opt={ms_full:.3}ms  head_2stage_1b_m4r={ms_2s:.3}ms  speedup={:.2}x",
            ms_full / ms_2s
        );
    }
}

#[test]
fn test_real_glimmer_head_1b_recall() {
    if std::env::var("LOOPY_REAL_HEAD_TEST").is_err() {
        return;
    }
    let home = std::env::var("HOME").unwrap();
    let path = std::path::PathBuf::from(home).join(".cache/loopy/models/Muse-Glimmer-1.5-30B-UD-IQ2_XS.gguf");
    let gguf = GgufFile::open(&path).expect("open real glimmer gguf");
    let out_info = gguf.tensor("output.weight").expect("output.weight").clone();
    let emb_info = gguf.tensor("token_embd.weight").expect("token_embd.weight").clone();
    let vocab = out_info.dims[1] as usize;
    let cols = out_info.dims[0] as usize;
    let row_bytes = out_info.ggml_type.row_byte_size(cols as u64).unwrap();
    let out_off = out_info.byte_offset as usize;
    let raw = &gguf.gguf_data_slice()[out_off..out_off + vocab * row_bytes];
    let n_steps = cols / 64;
    let vocab_pad = vocab.next_multiple_of(128);

    // Pack H1B2 1-bit sign weights + rnorm in parallel.
    let mut rnorm = vec![0.0f32; vocab];
    let mut w_bits = vec![0u32; n_steps * vocab_pad * 2];
    let inv_cols = 1.0f32 / cols as f32;
    let mut tmp = vec![0.0f32; cols];
    for r in 0..vocab {
        loopy_gguf::dequantize_row(out_info.ggml_type, &raw[r * row_bytes..(r + 1) * row_bytes], &mut tmp).unwrap();
        let mut abs_sum = 0.0f32;
        for g in 0..n_steps {
            let mut lo = 0u32;
            let mut hi = 0u32;
            let base = g * 64;
            for b in 0..32 {
                let v0 = tmp[base + b];
                abs_sum += v0.abs();
                if v0 >= 0.0 { lo |= 1u32 << b; }
                let v1 = tmp[base + 32 + b];
                abs_sum += v1.abs();
                if v1 >= 0.0 { hi |= 1u32 << b; }
            }
            let dst = (g * vocab_pad + r) * 2;
            w_bits[dst] = lo;
            w_bits[dst + 1] = hi;
        }
        rnorm[r] = abs_sum * inv_cols;
    }

    // Build 16 realistic RMSNormed test hidden states: mix real output/token_embd rows with realistic noise
    // to simulate peaked LLM hidden states with logit margins ~5..20.
    let n_tok = 16usize;
    let mut x_host = vec![0.0f32; n_tok * cols];
    let emb_rb = emb_info.ggml_type.row_byte_size(cols as u64).unwrap();
    let emb_off = emb_info.byte_offset as usize;
    let emb_raw = &gguf.gguf_data_slice()[emb_off..emb_off + vocab * emb_rb];
    let mut rng = Rng::new(4242);
    for t in 0..n_tok {
        let tok_id = (t * 11371 + 500) % vocab;
        loopy_gguf::dequantize_row(out_info.ggml_type, &raw[tok_id * row_bytes..(tok_id + 1) * row_bytes], &mut tmp).unwrap();
        let mut e2 = vec![0.0f32; cols];
        loopy_gguf::dequantize_row(emb_info.ggml_type, &emb_raw[((tok_id + 77) % vocab) * emb_rb..(((tok_id + 77) % vocab) + 1) * emb_rb], &mut e2).unwrap();
        // Mix signal + distractor + Gaussian-like noise (SNR similar to real hidden states).
        let mut ss = 0.0f32;
        for i in 0..cols {
            let v = tmp[i] * 1.2 + e2[i] * 0.8 + rng.sym(0.08);
            x_host[t * cols + i] = v;
            ss += v * v;
        }
        let inv = 1.0f32 / (ss / cols as f32 + 1e-6).sqrt();
        for i in 0..cols {
            x_host[t * cols + i] *= inv;
        }
    }

    let c = ctx();
    let w_v = c.bytes(raw);
    let wb_v = c.u32s(&w_bits);
    let rn_v = c.f32s(&rnorm);
    let x_v = c.f32s(&x_host);
    let xh_v = c.zeros(Qwen4QuantKernels::mmh_halves(cols as u32, n_tok as u32) * 2);
    let logits_v = c.zeros(vocab * n_tok * 4);
    let cand_ids = c.zeros(n_tok * 1024 * 4);
    let cand_logits = c.zeros(n_tok * 1024 * 4);
    let out_tok = c.zeros(n_tok * 16 * 4);
    let out_val = c.zeros(n_tok * 16 * 4);

    let m = Q4Mat {
        w: w_v,
        ty: QuantType::IQ3S,
        rows: vocab as u32,
        cols: cols as u32,
        out: logits_v.clone(),
        out_stride: vocab as u32,
        ilv: false,
    };
    c.run(|cmd| c.k.gemv_multi(cmd, &[m.clone()], &x_v, cols as u32, n_tok as u32, &Q4Epilogue::None).unwrap());
    let full_logits = read_f32(&logits_v, vocab * n_tok);

    for (tag, k_tg) in [("m_cand=1024", 8u32), ("m_cand=512", 4u32)] {
        c.run(|cmd| {
            c.k.head_2stage_1b(
                cmd, &m, &wb_v, &rn_v, &x_v, &xh_v, &cand_ids, &cand_logits, &out_tok, &out_val,
                n_tok as u32, cols as u32, 128, k_tg, 1, 1.0, 0.0,
            ).unwrap();
        });
        let got_tok = read_u32(&out_tok, n_tok);
        let got_val = read_f32(&out_val, n_tok);
        let mut exact = 0usize;
        for t in 0..n_tok {
            let row = &full_logits[t * vocab..(t + 1) * vocab];
            let (best_i, best_v) = row.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                if v > bv { (i, v) } else { (bi, bv) }
            });
            if got_tok[t] as usize == best_i {
                exact += 1;
            } else {
                eprintln!("  [{tag}] tok {t} MISS: got={} ({:.4}) vs exact={} ({:.4})", got_tok[t], got_val[t], best_i, best_v);
            }
        }
        eprintln!("REAL output.weight [{tag}]: {exact}/{n_tok} EXACT top-1 argmax matches!");
        assert_eq!(exact, n_tok, "real output.weight {tag} missed exact top-1!");
    }
}

#[test]
fn bench_glimmer_m6_small() {
    if std::env::var("LOOPY_GLIMMER_SMALL").is_err() {
        return;
    }
    let c = ctx();
    let iters = 15;
    let x = c.f32s(&Rng::new(77).vec(32 * 20480, 0.5));
    let xh = c.zeros(Qwen4QuantKernels::mmh_halves(20480, 32) * 2);

    for (label, ty, rows, cols, use_ilv) in [
        ("ffn_gate_iq3s_ilv", QuantType::IQ3S, 20480usize, 6656usize, true),
        ("ffn_gate_iq2s_ilv", QuantType::IQ2S, 20480, 6656, true),
        ("attn_q_q4k", QuantType::Q4K, 4096, 6656, false),
        ("dfl_fc_q40", QuantType::Q4_0, 2560, 33280, false),
    ] {
        let wb = rand_weights(ty, rows, cols, 101 + ty as u64);
        let w = if use_ilv { c.bytes(&ilv_pack(ty, &wb, rows, cols)) } else { c.bytes(&wb) };
        let y = c.zeros(rows * 32 * 4);
        let m = [Q4Mat {
            w: w.clone(),
            ty,
            rows: rows as u32,
            cols: cols as u32,
            out: y.clone(),
            out_stride: rows as u32,
            ilv: use_ilv,
        }];
        eprintln!("\n=== {label} ({rows}x{cols}, {:.1} MiB) ===", wb.len() as f64 / 1048576.0);
        for n_tok in [2u32, 4, 6, 8, 12, 16] {
            c.run(|cmd| c.k.to_half(cmd, &x, &xh, cols as u32, n_tok).unwrap());
            let tile_nt = if n_tok <= 8 { 8 } else { 16 };
            let rt = n_tok.div_ceil(8);
            let ms_gm = bench_time(&c, iters, &|cmd| {
                c.k.gemv_multi(cmd, &m, &x, cols as u32, n_tok, &Q4Epilogue::None).unwrap();
            });
            let ms_sm = bench_time(&c, iters, &|cmd| {
                c.k.mmh_small_multi(cmd, &m, &xh, cols as u32, n_tok, tile_nt).unwrap();
            });
            let ms_mf4 = bench_time(&c, iters, &|cmd| {
                c.k.mma_multi_tiled(cmd, &m, &x, cols as u32, n_tok, 4, rt, 4, false).unwrap();
            });
            let ms_mh4 = bench_time(&c, iters, &|cmd| {
                c.k.mma_multi_tiled(cmd, &m, &x, cols as u32, n_tok, 4, rt, 4, true).unwrap();
            });
            let ms_mh2 = bench_time(&c, iters, &|cmd| {
                c.k.mma_multi_tiled(cmd, &m, &x, cols as u32, n_tok, 4, rt, 2, true).unwrap();
            });
            let ms_m2h4 = bench_time(&c, iters, &|cmd| {
                c.k.mma_multi_tiled(cmd, &m, &x, cols as u32, n_tok, 2, rt, 4, true).unwrap();
            });
            eprintln!(
                "  T{n_tok:<2}: gemv={ms_gm:.3}ms  mmh_sm={ms_sm:.3}ms  mma_f32={ms_mf4:.3}ms  mma_h4x4={ms_mh4:.3}ms  mma_h4x2={ms_mh2:.3}ms  mma_h2x4={ms_m2h4:.3}ms"
            );
        }
    }
}
