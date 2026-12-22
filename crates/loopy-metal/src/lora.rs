//! Low-rank LoRA adapter kernels on Metal (`ShaderSuite::Lora`).

use std::sync::Arc;

use loopy_gguf::LoraPair;

use crate::buffer::{BufferView, MetalBuffer};
use crate::command::CommandBatch;
use crate::device::MetalDevice;
use crate::error::MetalError;
use crate::pipeline::{PipelineCache, PipelineKey, ShaderSuite};

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct LoraAParams {
    in_dim: u32,
    rank: u32,
    n_tok: u32,
    x_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct LoraBParams {
    rank: u32,
    out_dim: u32,
    n_tok: u32,
    y_stride: u32,
    scale: f32,
    overwrite: u32,
}

/// GPU-resident F32 weights for one validated LoRA adapter target pair.
#[derive(Clone, Debug)]
pub struct MetalLoraPair {
    a: Arc<MetalBuffer>,
    b: Arc<MetalBuffer>,
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    scale: f32,
}

impl MetalLoraPair {
    pub fn from_pair(device: &MetalDevice, pair: &LoraPair) -> Result<Self, MetalError> {
        if pair.in_dim == 0 || pair.out_dim == 0 || pair.rank == 0 {
            return Err(MetalError::InvalidParams(format!(
                "lora '{}': zero dimension (in={}, rank={}, out={})",
                pair.target, pair.in_dim, pair.rank, pair.out_dim
            )));
        }
        if !pair.scale.is_finite() {
            return Err(MetalError::InvalidParams(format!(
                "lora '{}': non-finite scale {}",
                pair.target, pair.scale
            )));
        }
        let expected_a = pair
            .in_dim
            .checked_mul(pair.rank)
            .ok_or_else(|| MetalError::InvalidParams("lora: A element count overflow".into()))?;
        let expected_b = pair
            .rank
            .checked_mul(pair.out_dim)
            .ok_or_else(|| MetalError::InvalidParams("lora: B element count overflow".into()))?;
        if pair.a_f32.len() != expected_a || pair.b_f32.len() != expected_b {
            return Err(MetalError::InvalidParams(format!(
                "lora '{}': weight length mismatch (A={}, expected {expected_a}; B={}, expected {expected_b})",
                pair.target,
                pair.a_f32.len(),
                pair.b_f32.len()
            )));
        }
        let a = device.alloc_shared_init(&pair.a_f32, Some("lora_a"))?;
        let b = device.alloc_shared_init(&pair.b_f32, Some("lora_b"))?;
        Ok(Self {
            a,
            b,
            in_dim: pair.in_dim,
            out_dim: pair.out_dim,
            rank: pair.rank,
            scale: pair.scale,
        })
    }

    pub fn in_dim(&self) -> usize {
        self.in_dim
    }

    pub fn out_dim(&self) -> usize {
        self.out_dim
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn scale(&self) -> f32 {
        self.scale
    }

    pub fn byte_size(&self) -> usize {
        self.a.len() + self.b.len()
    }
}

fn check_view(op: &str, name: &str, view: &BufferView, need_bytes: usize) -> Result<(), MetalError> {
    if !view.offset.is_multiple_of(4) {
        return Err(MetalError::InvalidParams(format!(
            "{op}: {name} offset {} is not 4-byte aligned",
            view.offset
        )));
    }
    let end = view.offset.checked_add(view.len).ok_or_else(|| {
        MetalError::InvalidParams(format!("{op}: {name} offset+len overflow"))
    })?;
    if end > view.buffer.len() {
        return Err(MetalError::InvalidParams(format!(
            "{op}: {name} range {}..{end} exceeds buffer length {}",
            view.offset,
            view.buffer.len()
        )));
    }
    if view.len < need_bytes {
        return Err(MetalError::InvalidParams(format!(
            "{op}: {name} has {} bytes, needs at least {need_bytes}",
            view.len
        )));
    }
    Ok(())
}

/// Dispatches `y += scale * (B @ (A @ x))` (or `y = scale * ...` when `overwrite` is true).
///
/// The caller must place a buffer memory barrier before reading `x` if it was just written, and
/// after returning before reading `y`. This function places a barrier between the `A` and `B`
/// passes so `h` is visible to `lora_b_add_f32`.
#[allow(clippy::too_many_arguments)]
pub fn encode_lora_apply(
    cache: &PipelineCache,
    cmd: &CommandBatch<'_>,
    pair: &MetalLoraPair,
    x: &BufferView,
    x_stride: usize,
    y: &BufferView,
    y_stride: usize,
    h: &BufferView,
    n_tok: usize,
    overwrite: bool,
) -> Result<(), MetalError> {
    if n_tok == 0 {
        return Ok(());
    }
    if pair.in_dim == 0 || pair.out_dim == 0 || pair.rank == 0 {
        return Err(MetalError::InvalidParams("lora: dimensions must be non-zero".into()));
    }
    if !pair.scale.is_finite() {
        return Err(MetalError::InvalidParams(format!(
            "lora: non-finite scale {}",
            pair.scale
        )));
    }
    let need_a = pair
        .in_dim
        .checked_mul(pair.rank)
        .and_then(|elems| elems.checked_mul(4))
        .ok_or_else(|| MetalError::InvalidParams("lora: A size overflow".into()))?;
    let need_b = pair
        .out_dim
        .checked_mul(pair.rank)
        .and_then(|elems| elems.checked_mul(4))
        .ok_or_else(|| MetalError::InvalidParams("lora: B size overflow".into()))?;
    check_view("lora", "a", &pair.a.full_view(), need_a)?;
    check_view("lora", "b", &pair.b.full_view(), need_b)?;

    if x_stride < pair.in_dim || y_stride < pair.out_dim {
        return Err(MetalError::InvalidParams(format!(
            "lora: stride too small (x_stride={x_stride} < {}, y_stride={y_stride} < {})",
            pair.in_dim, pair.out_dim
        )));
    }
    let need_x = n_tok
        .checked_sub(1)
        .and_then(|t| t.checked_mul(x_stride))
        .and_then(|base| base.checked_add(pair.in_dim))
        .and_then(|elems| elems.checked_mul(4))
        .ok_or_else(|| MetalError::InvalidParams("lora: x size overflow".into()))?;
    let need_y = n_tok
        .checked_sub(1)
        .and_then(|t| t.checked_mul(y_stride))
        .and_then(|base| base.checked_add(pair.out_dim))
        .and_then(|elems| elems.checked_mul(4))
        .ok_or_else(|| MetalError::InvalidParams("lora: y size overflow".into()))?;
    let need_h = n_tok
        .checked_mul(pair.rank)
        .and_then(|elems| elems.checked_mul(4))
        .ok_or_else(|| MetalError::InvalidParams("lora: h size overflow".into()))?;

    check_view("lora", "x", x, need_x)?;
    check_view("lora", "y", y, need_y)?;
    check_view("lora", "h", h, need_h)?;

    let in_dim_u32 = u32::try_from(pair.in_dim)
        .map_err(|_| MetalError::InvalidParams("lora: in_dim exceeds u32".into()))?;
    let out_dim_u32 = u32::try_from(pair.out_dim)
        .map_err(|_| MetalError::InvalidParams("lora: out_dim exceeds u32".into()))?;
    let rank_u32 = u32::try_from(pair.rank)
        .map_err(|_| MetalError::InvalidParams("lora: rank exceeds u32".into()))?;
    let n_tok_u32 = u32::try_from(n_tok)
        .map_err(|_| MetalError::InvalidParams("lora: n_tok exceeds u32".into()))?;
    let x_stride_u32 = u32::try_from(x_stride)
        .map_err(|_| MetalError::InvalidParams("lora: x_stride exceeds u32".into()))?;
    let y_stride_u32 = u32::try_from(y_stride)
        .map_err(|_| MetalError::InvalidParams("lora: y_stride exceeds u32".into()))?;

    let pso_a = cache.get_pipeline(PipelineKey::simple(ShaderSuite::Lora, "lora_a_f32"))?;
    let pa = LoraAParams {
        in_dim: in_dim_u32,
        rank: rank_u32,
        n_tok: n_tok_u32,
        x_stride: x_stride_u32,
    };
    cmd.set_pipeline(&pso_a);
    cmd.set_view(0, x);
    cmd.set_view(1, &pair.a.full_view());
    cmd.set_view(2, h);
    cmd.set_bytes(3, &pa);
    cmd.dispatch_threadgroups([rank_u32, n_tok_u32, 1], [32, 1, 1]);

    cmd.memory_barrier_buffers();

    let pso_b = cache.get_pipeline(PipelineKey::simple(ShaderSuite::Lora, "lora_b_add_f32"))?;
    let pb = LoraBParams {
        rank: rank_u32,
        out_dim: out_dim_u32,
        n_tok: n_tok_u32,
        y_stride: y_stride_u32,
        scale: pair.scale,
        overwrite: u32::from(overwrite),
    };
    cmd.set_pipeline(&pso_b);
    cmd.set_view(0, h);
    cmd.set_view(1, &pair.b.full_view());
    cmd.set_view(2, y);
    cmd.set_bytes(3, &pb);
    cmd.dispatch_threadgroups([out_dim_u32.div_ceil(256), n_tok_u32, 1], [256, 1, 1]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lora_metal_matches_cpu_reference_with_strides_and_overwrite() {
        let device = MetalDevice::system_default().unwrap();
        let cache = PipelineCache::new(device.clone());
        let (in_dim, rank, out_dim, n_tok) = (37usize, 5, 19, 3);
        let (x_stride, y_stride) = (41usize, 23);

        let a_f32: Vec<f32> = (0..rank * in_dim)
            .map(|i| ((i * 7 % 17) as f32 - 8.0) * 0.03)
            .collect();
        let b_f32: Vec<f32> = (0..out_dim * rank)
            .map(|i| ((i * 11 % 13) as f32 - 6.0) * 0.04)
            .collect();
        let pair = MetalLoraPair::from_pair(
            &device,
            &LoraPair {
                target: "blk.0.attn_q.weight".into(),
                in_dim,
                out_dim,
                rank,
                alpha: 10.0,
                scale: 0.75,
                a_f32: a_f32.clone(),
                b_f32: b_f32.clone(),
            },
        )
        .unwrap();

        let x_host: Vec<f32> = (0..n_tok * x_stride)
            .map(|i| ((i * 5 % 19) as f32 - 9.0) * 0.1)
            .collect();
        let y_init: Vec<f32> = (0..n_tok * y_stride).map(|i| (i as f32) * 0.25).collect();

        let x_buf = device.alloc_shared_init(&x_host, Some("x")).unwrap();
        let h_buf = device.alloc_shared(n_tok * rank * 4, Some("h")).unwrap();

        for overwrite in [false, true] {
            let y_buf = device.alloc_shared_init(&y_init, Some("y")).unwrap();
            let cmd = CommandBatch::begin_concurrent(&device, None, Some("lora_test")).unwrap();
            encode_lora_apply(
                &cache,
                &cmd,
                &pair,
                &x_buf.full_view(),
                x_stride,
                &y_buf.full_view(),
                y_stride,
                &h_buf.full_view(),
                n_tok,
                overwrite,
            )
            .unwrap();
            let _ = cmd.commit_and_wait().unwrap();
            let got = y_buf.read_vec::<f32>(n_tok * y_stride);

            for t in 0..n_tok {
                for o in 0..y_stride {
                    let expected = if o >= out_dim {
                        y_init[t * y_stride + o] as f64
                    } else {
                        let mut h_cpu = vec![0.0f64; rank];
                        for (r, hr) in h_cpu.iter_mut().enumerate() {
                            let mut s = 0.0f64;
                            for i in 0..in_dim {
                                s += (x_host[t * x_stride + i] as f64)
                                    * (a_f32[r * in_dim + i] as f64);
                            }
                            *hr = s;
                        }
                        let mut s = 0.0f64;
                        for (r, &hr) in h_cpu.iter().enumerate() {
                            s += hr * (b_f32[o * rank + r] as f64);
                        }
                        let delta = 0.75 * s;
                        if overwrite {
                            delta
                        } else {
                            y_init[t * y_stride + o] as f64 + delta
                        }
                    };
                    let err = (got[t * y_stride + o] as f64 - expected).abs();
                    assert!(err < 1e-5, "overwrite={overwrite} t={t} o={o}: err={err}");
                }
            }
        }
    }

    #[test]
    fn from_pair_rejects_short_or_invalid_weights() {
        let device = MetalDevice::system_default().unwrap();
        let short_a = LoraPair {
            target: "blk.0.attn_q.weight".into(),
            in_dim: 256,
            out_dim: 16,
            rank: 4,
            alpha: 4.0,
            scale: 1.0,
            a_f32: vec![0.0; 1],
            b_f32: vec![0.0; 64],
        };
        assert!(MetalLoraPair::from_pair(&device, &short_a).is_err());

        let bad_scale = LoraPair {
            target: "blk.0.attn_q.weight".into(),
            in_dim: 2,
            out_dim: 2,
            rank: 1,
            alpha: 1.0,
            scale: f32::INFINITY,
            a_f32: vec![0.0; 2],
            b_f32: vec![0.0; 2],
        };
        assert!(MetalLoraPair::from_pair(&device, &bad_scale).is_err());
    }

    #[test]
    fn encode_lora_apply_rejects_forged_and_unaligned_views() {
        let device = MetalDevice::system_default().unwrap();
        let cache = PipelineCache::new(device.clone());
        let pair = MetalLoraPair::from_pair(
            &device,
            &LoraPair {
                target: "blk.0.attn_q.weight".into(),
                in_dim: 2,
                out_dim: 2,
                rank: 2,
                alpha: 2.0,
                scale: 1.0,
                a_f32: vec![0.0; 4],
                b_f32: vec![0.0; 4],
            },
        )
        .unwrap();

        let ok_buf = device.alloc_shared(16, Some("ok")).unwrap();
        let ok_view = ok_buf.full_view();
        let forged_oob = BufferView {
            buffer: device.alloc_shared(16, Some("oob")).unwrap(),
            offset: 4,
            len: 16,
        };
        let unaligned = BufferView {
            buffer: device.alloc_shared(32, Some("unaligned")).unwrap(),
            offset: 2,
            len: 16,
        };

        let cmd = CommandBatch::begin_concurrent(&device, None, Some("lora_bounds")).unwrap();
        for bad in [&forged_oob, &unaligned] {
            assert!(encode_lora_apply(&cache, &cmd, &pair, bad, 2, &ok_view, 2, &ok_view, 1, false).is_err());
            assert!(encode_lora_apply(&cache, &cmd, &pair, &ok_view, 2, bad, 2, &ok_view, 1, false).is_err());
            assert!(encode_lora_apply(&cache, &cmd, &pair, &ok_view, 2, &ok_view, 2, bad, 1, false).is_err());
        }
    }
}
