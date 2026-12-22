use std::path::{Path, PathBuf};
use std::sync::Arc;

use loopy_core::{GemmaConfig, ParamStats};
use loopy_cuda::{
    CudaBuffer, CudaBufferView, CudaDevice, CudaKernels, CudaPackedQ4View, CudaPackedQ6KView,
    CudaQuantType,
};
use loopy_gguf::{GgmlType, GgufFile, LoopyPack, TensorInfo};

use crate::error::{EngineError, Result};

#[derive(Clone, Debug, Default)]
pub struct LoadOptions {
    pub no_pack: bool,
    pub custom_pack_path: Option<PathBuf>,
}

#[derive(Clone)]
pub struct CudaPackedQ4Parts {
    pub qs: CudaBufferView,
    pub scales: CudaBufferView,
    pub n_rows: usize,
    pub n_cols: usize,
    pub byte_size: usize,
}

impl CudaPackedQ4Parts {
    #[inline]
    pub fn as_view(&self) -> CudaPackedQ4View<'_> {
        CudaPackedQ4View {
            qs: &self.qs,
            scales: &self.scales,
            n_rows: self.n_rows as u32,
            n_cols: self.n_cols as u32,
        }
    }

    pub fn row_slice(&self, row_start: usize, n_rows: usize) -> Result<Self> {
        let n_blocks = self.n_cols / 32;
        let qs_off = row_start * n_blocks * 16;
        let qs_len = n_rows * n_blocks * 16;
        let sc_off = row_start * n_blocks * 2;
        let sc_len = n_rows * n_blocks * 2;
        Ok(Self {
            qs: self.qs.slice(qs_off, qs_len)?,
            scales: self.scales.slice(sc_off, sc_len)?,
            n_rows,
            n_cols: self.n_cols,
            byte_size: qs_len + sc_len,
        })
    }
}

#[derive(Clone)]
pub struct CudaPackedQ6KParts {
    pub ql: CudaBufferView,
    pub qh: CudaBufferView,
    pub scales: CudaBufferView,
    pub d: CudaBufferView,
    pub n_rows: usize,
    pub n_cols: usize,
    pub byte_size: usize,
}

impl CudaPackedQ6KParts {
    #[inline]
    pub fn as_view(&self) -> CudaPackedQ6KView<'_> {
        CudaPackedQ6KView {
            ql: &self.ql,
            qh: &self.qh,
            scales: &self.scales,
            d: &self.d,
            n_rows: self.n_rows as u32,
            n_cols: self.n_cols as u32,
        }
    }
}

#[derive(Clone)]
pub struct QuantWeight {
    pub qtype: CudaQuantType,
    pub view: CudaBufferView,
    pub n_cols: usize,
    pub n_rows: usize,
    pub byte_size: usize,
    pub packed_q4: Option<CudaPackedQ4Parts>,
}

#[derive(Clone)]
pub struct PackedMoeLayerParts {
    pub gate_qs: CudaBufferView,
    pub gate_scales: CudaBufferView,
    pub up_qs: CudaBufferView,
    pub up_scales: CudaBufferView,
    pub down_qs: CudaBufferView,
    pub down_scales: CudaBufferView,
    pub n_experts: usize,
    pub hidden_size: usize,
    pub moe_ff: usize,
    pub byte_size: usize,
}

#[derive(Clone)]
pub enum MoeGateUpWeight {
    Fused(QuantWeight),
    Split { gate: QuantWeight, up: QuantWeight },
}

#[derive(Clone)]
pub struct MoeLayerWeights {
    pub gate_inp_scale: CudaBufferView,
    pub gate_inp_f16: Option<CudaBufferView>,
    pub gate_inp_weight: QuantWeight,
    pub pre_ffw_norm_2: CudaBufferView,
    pub gate_up: MoeGateUpWeight,
    pub down_exps: QuantWeight,
    pub down_exps_scale: CudaBufferView,
    pub post_ffw_norm_2: CudaBufferView,
    pub packed_moe: Option<PackedMoeLayerParts>,
}

#[derive(Clone)]
pub struct MainLayerWeights {
    pub attn_norm: CudaBufferView,
    pub attn_qkv_packed: Option<CudaPackedQ4Parts>,
    pub attn_q: QuantWeight,
    pub attn_k: Option<QuantWeight>,
    pub attn_v: Option<QuantWeight>,
    pub attn_q_norm: Option<CudaBufferView>,
    pub attn_k_norm: Option<CudaBufferView>,
    pub attn_output: QuantWeight,
    pub post_attention_norm: CudaBufferView,
    pub ffn_norm: CudaBufferView,
    pub shared_gate_up_packed: Option<CudaPackedQ4Parts>,
    pub ffn_gate: QuantWeight,
    pub ffn_up: QuantWeight,
    pub ffn_down: QuantWeight,
    pub post_ffw_norm_1: Option<CudaBufferView>,
    pub moe: Option<MoeLayerWeights>,
    pub post_ffw_norm: CudaBufferView,
    pub layer_output_scale: f32,
}

/// GPU-resident CUDA weights for Gemma 4 / Gemma 3 models.
pub struct ModelWeights {
    device: CudaDevice,
    gguf: Arc<GgufFile>,
    config: GemmaConfig,
    param_stats: ParamStats,
    owned_bufs: Vec<Arc<CudaBuffer>>,
    packed_mode: bool,
    vram_bytes: u64,
    pub token_embd: QuantWeight,
    pub output_weight: Option<QuantWeight>,
    pub packed_lm_head: Option<CudaPackedQ6KParts>,
    pub packed_embd: Option<CudaPackedQ6KParts>,
    pub output_norm: CudaBufferView,
    pub rope_freqs: Option<CudaBufferView>,
    pub layers: Vec<MainLayerWeights>,
}

struct TensorUploader {
    device: CudaDevice,
    kernels: CudaKernels,
    raw_scratch: Option<Arc<CudaBuffer>>,
    owned_bufs: Vec<Arc<CudaBuffer>>,
    vram_bytes: u64,
}

impl TensorUploader {
    fn new(device: CudaDevice) -> Self {
        Self {
            device,
            kernels: CudaKernels::new(),
            raw_scratch: None,
            owned_bufs: Vec::new(),
            vram_bytes: 0,
        }
    }

    fn alloc_buf(&mut self, bytes: usize, label: &str) -> Result<Arc<CudaBuffer>> {
        let buf = self.device.alloc_uninit(bytes.max(16), Some(label))?;
        self.vram_bytes += buf.len() as u64;
        self.owned_bufs.push(Arc::clone(&buf));
        Ok(buf)
    }

    fn ensure_scratch(&mut self, needed: usize) -> Result<Arc<CudaBuffer>> {
        let realloc = self
            .raw_scratch
            .as_ref()
            .is_none_or(|b| b.len() < needed);
        if realloc {
            self.raw_scratch = Some(self.device.alloc_uninit(needed.max(4096), Some("repack_tmp"))?);
        }
        Ok(Arc::clone(self.raw_scratch.as_ref().unwrap()))
    }

    fn upload_raw(&mut self, info: &TensorInfo, slice: &[u8]) -> Result<QuantWeight> {
        let qtype = CudaQuantType::from_ggml(info.ggml_type)?;
        let buf = self.alloc_buf(slice.len(), &info.name)?;
        self.device.ensure_staging_upload(&buf, slice)?;
        let n_cols = info.dims[0] as usize;
        let n_rows = info.n_elements().checked_div(n_cols).unwrap_or(1);
        Ok(QuantWeight {
            qtype,
            view: buf.full_view(),
            n_cols,
            n_rows,
            byte_size: slice.len(),
            packed_q4: None,
        })
    }

    fn upload_f32(&mut self, gguf: &GgufFile, name: &str) -> Result<CudaBufferView> {
        let v = gguf.dequantize_tensor(name)?;
        let bytes = unsafe {
            std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(&v[..]))
        };
        let buf = self.alloc_buf(bytes.len(), name)?;
        self.device.ensure_staging_upload(&buf, bytes)?;
        Ok(buf.full_view())
    }

    fn upload_f16_from_f32(&mut self, gguf: &GgufFile, name: &str) -> Result<CudaBufferView> {
        let v = gguf.dequantize_tensor(name)?;
        let f16_bytes = loopy_cuda::pack_f32_to_f16_bytes(&v);
        let buf = self.alloc_buf(f16_bytes.len(), name)?;
        self.device.ensure_staging_upload(&buf, &f16_bytes)?;
        Ok(buf.full_view())
    }

    fn upload_packed_q4_parts(&mut self, raw_slices: &[(&[u8], usize)], n_cols: usize, label: &str) -> Result<CudaPackedQ4Parts> {
        let total_rows: usize = raw_slices.iter().map(|(_, r)| *r).sum();
        let n_blocks = n_cols / 32;
        let qs_bytes = total_rows * n_blocks * 16;
        let scales_bytes = total_rows * n_blocks * 2;
        let qs_buf = self.alloc_buf(qs_bytes, &format!("{label}.qs"))?;
        let scales_buf = self.alloc_buf(scales_bytes, &format!("{label}.scales"))?;

        let mut row_off = 0usize;
        for &(slice, n_rows) in raw_slices {
            let tmp = self.ensure_scratch(slice.len())?;
            self.device.ensure_staging_upload(&tmp, slice)?;
            let stream = self.device.default_stream();
            self.kernels.repack_q4_0(
                stream,
                tmp.dev_ptr(),
                qs_buf.dev_ptr(),
                scales_buf.dev_ptr(),
                n_rows as u32,
                n_blocks as u32,
                row_off as u32,
            )?;
            stream.synchronize()?;
            row_off += n_rows;
        }

        Ok(CudaPackedQ4Parts {
            qs: qs_buf.full_view(),
            scales: scales_buf.full_view(),
            n_rows: total_rows,
            n_cols,
            byte_size: qs_bytes + scales_bytes,
        })
    }

    fn upload_packed_q6k(&mut self, info: &TensorInfo, slice: &[u8]) -> Result<CudaPackedQ6KParts> {
        let n_cols = info.dims[0] as usize;
        let n_rows = info.n_elements() / n_cols;
        let n_blocks = n_cols / 256;
        let total_blocks = n_rows * n_blocks;

        let ql_buf = self.alloc_buf(total_blocks * 128, &format!("{}.ql", info.name))?;
        let qh_buf = self.alloc_buf(total_blocks * 64, &format!("{}.qh", info.name))?;
        let sc_buf = self.alloc_buf(total_blocks * 16, &format!("{}.scales", info.name))?;
        let d_buf = self.alloc_buf(total_blocks * 2, &format!("{}.d", info.name))?;

        let tmp = self.ensure_scratch(slice.len())?;
        self.device.ensure_staging_upload(&tmp, slice)?;
        let stream = self.device.default_stream();
        self.kernels.repack_q6_k(
            stream,
            tmp.dev_ptr(),
            ql_buf.dev_ptr(),
            qh_buf.dev_ptr(),
            sc_buf.dev_ptr(),
            d_buf.dev_ptr(),
            n_rows as u32,
            n_blocks as u32,
        )?;
        stream.synchronize()?;

        let byte_size = total_blocks * (128 + 64 + 16 + 2);
        Ok(CudaPackedQ6KParts {
            ql: ql_buf.full_view(),
            qh: qh_buf.full_view(),
            scales: sc_buf.full_view(),
            d: d_buf.full_view(),
            n_rows,
            n_cols,
            byte_size,
        })
    }

    fn upload_packed_q4_weight(&mut self, info: &TensorInfo, slice: &[u8]) -> Result<QuantWeight> {
        let n_cols = info.dims[0] as usize;
        let n_rows = info.n_elements() / n_cols;
        let parts = self.upload_packed_q4_parts(&[(slice, n_rows)], n_cols, &info.name)?;
        let view = parts.qs.clone();
        let byte_size = parts.byte_size;
        Ok(QuantWeight {
            qtype: CudaQuantType::Q4_0,
            view,
            n_cols,
            n_rows,
            byte_size,
            packed_q4: Some(parts),
        })
    }

    fn pack_moe_layer(
        &mut self,
        gguf: &GgufFile,
        data_offset: usize,
        layer_idx: usize,
        n_experts: usize,
        hidden_size: usize,
        moe_ff: usize,
    ) -> Result<PackedMoeLayerParts> {
        let d_blocks = hidden_size / 32;
        let ff_blocks = moe_ff / 32;
        let gu_qs_bytes = n_experts * moe_ff * d_blocks * 16;
        let gu_sc_bytes = n_experts * moe_ff * d_blocks * 2;
        let dn_qs_bytes = n_experts * hidden_size * ff_blocks * 16;
        let dn_sc_bytes = n_experts * hidden_size * ff_blocks * 2;

        let g_qs = self.alloc_buf(gu_qs_bytes, &format!("blk.{layer_idx}.moe.gate.qs"))?;
        let g_sc = self.alloc_buf(gu_sc_bytes, &format!("blk.{layer_idx}.moe.gate.sc"))?;
        let u_qs = self.alloc_buf(gu_qs_bytes, &format!("blk.{layer_idx}.moe.up.qs"))?;
        let u_sc = self.alloc_buf(gu_sc_bytes, &format!("blk.{layer_idx}.moe.up.sc"))?;
        let d_qs = self.alloc_buf(dn_qs_bytes, &format!("blk.{layer_idx}.moe.down.qs"))?;
        let d_sc = self.alloc_buf(dn_sc_bytes, &format!("blk.{layer_idx}.moe.down.sc"))?;

        let raw_all = gguf.gguf_data_slice();

        if let Some(fused_info) = gguf.tensor(&format!("blk.{layer_idx}.ffn_gate_up_exps.weight")) {
            let fused_bytes = tensor_slice(raw_all, data_offset, fused_info)?;
            let exp_single_bytes = moe_ff * d_blocks * 18;
            let exp_fused_bytes = exp_single_bytes * 2;
            let mut gate_cpu = Vec::with_capacity(n_experts * exp_single_bytes);
            let mut up_cpu = Vec::with_capacity(n_experts * exp_single_bytes);
            for e in 0..n_experts {
                let eb = &fused_bytes[e * exp_fused_bytes..(e + 1) * exp_fused_bytes];
                gate_cpu.extend_from_slice(&eb[..exp_single_bytes]);
                up_cpu.extend_from_slice(&eb[exp_single_bytes..]);
            }
            let tmp = self.ensure_scratch(gate_cpu.len())?;
            let stream = self.device.default_stream();
            self.device.ensure_staging_upload(&tmp, &gate_cpu)?;
            self.kernels.repack_q4_0(
                stream,
                tmp.dev_ptr(),
                g_qs.dev_ptr(),
                g_sc.dev_ptr(),
                (n_experts * moe_ff) as u32,
                d_blocks as u32,
                0,
            )?;
            stream.synchronize()?;

            self.device.ensure_staging_upload(&tmp, &up_cpu)?;
            self.kernels.repack_q4_0(
                stream,
                tmp.dev_ptr(),
                u_qs.dev_ptr(),
                u_sc.dev_ptr(),
                (n_experts * moe_ff) as u32,
                d_blocks as u32,
                0,
            )?;
            stream.synchronize()?;
        } else {
            let g_info = gguf.require_tensor(&format!("blk.{layer_idx}.ffn_gate_exps.weight"))?;
            let u_info = gguf.require_tensor(&format!("blk.{layer_idx}.ffn_up_exps.weight"))?;
            let g_bytes = tensor_slice(raw_all, data_offset, g_info)?;
            let u_bytes = tensor_slice(raw_all, data_offset, u_info)?;

            let tmp = self.ensure_scratch(g_bytes.len().max(u_bytes.len()))?;
            let stream = self.device.default_stream();
            self.device.ensure_staging_upload(&tmp, g_bytes)?;
            self.kernels.repack_q4_0(
                stream,
                tmp.dev_ptr(),
                g_qs.dev_ptr(),
                g_sc.dev_ptr(),
                (n_experts * moe_ff) as u32,
                d_blocks as u32,
                0,
            )?;
            stream.synchronize()?;

            self.device.ensure_staging_upload(&tmp, u_bytes)?;
            self.kernels.repack_q4_0(
                stream,
                tmp.dev_ptr(),
                u_qs.dev_ptr(),
                u_sc.dev_ptr(),
                (n_experts * moe_ff) as u32,
                d_blocks as u32,
                0,
            )?;
            stream.synchronize()?;
        }

        let dn_info = gguf.require_tensor(&format!("blk.{layer_idx}.ffn_down_exps.weight"))?;
        let dn_bytes = tensor_slice(raw_all, data_offset, dn_info)?;
        let tmp = self.ensure_scratch(dn_bytes.len())?;
        let stream = self.device.default_stream();
        self.device.ensure_staging_upload(&tmp, dn_bytes)?;
        self.kernels.repack_q4_0(
            stream,
            tmp.dev_ptr(),
            d_qs.dev_ptr(),
            d_sc.dev_ptr(),
            (n_experts * hidden_size) as u32,
            ff_blocks as u32,
            0,
        )?;
        stream.synchronize()?;

        Ok(PackedMoeLayerParts {
            gate_qs: g_qs.full_view(),
            gate_scales: g_sc.full_view(),
            up_qs: u_qs.full_view(),
            up_scales: u_sc.full_view(),
            down_qs: d_qs.full_view(),
            down_scales: d_sc.full_view(),
            n_experts,
            hidden_size,
            moe_ff,
            byte_size: gu_qs_bytes * 2 + gu_sc_bytes * 2 + dn_qs_bytes + dn_sc_bytes,
        })
    }
}

fn tensor_slice<'a>(raw_all: &'a [u8], _data_offset: usize, info: &TensorInfo) -> Result<&'a [u8]> {
    let start = info.byte_offset as usize;
    let end = start + info.byte_size;
    if end > raw_all.len() {
        return Err(EngineError::TensorError {
            name: info.name.clone(),
            reason: format!("tensor range {start}..{end} out of bounds ({})", raw_all.len()),
        });
    }
    Ok(&raw_all[start..end])
}

fn check_2d(name: &str, w: &QuantWeight, expected_cols: usize, expected_rows: usize) -> Result<()> {
    if w.n_cols != expected_cols || w.n_rows != expected_rows {
        return Err(EngineError::TensorError {
            name: name.to_string(),
            reason: format!(
                "expected [{expected_cols}, {expected_rows}], got [{}, {}]",
                w.n_cols, w.n_rows
            ),
        });
    }
    Ok(())
}

impl ModelWeights {
    pub fn open(device: CudaDevice, path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_options(device, path, LoadOptions::default())
    }

    pub fn open_with_options(
        device: CudaDevice,
        path: impl AsRef<Path>,
        options: LoadOptions,
    ) -> Result<Self> {
        let gguf = Arc::new(GgufFile::open(path)?);
        Self::from_gguf_with_options(device, gguf, options)
    }

    pub fn from_gguf(device: CudaDevice, gguf: Arc<GgufFile>) -> Result<Self> {
        Self::from_gguf_with_options(
            device,
            gguf,
            LoadOptions {
                no_pack: true,
                custom_pack_path: None,
            },
        )
    }

    pub fn from_gguf_with_options(
        device: CudaDevice,
        gguf: Arc<GgufFile>,
        options: LoadOptions,
    ) -> Result<Self> {
        if gguf.is_split() {
            return Err(EngineError::Unsupported(
                "split GGUF files are not supported by Gemma CUDA weights".into(),
            ));
        }
        let config = GemmaConfig::from_gguf(&gguf)?;
        if config.is_assistant() {
            return Err(EngineError::InvalidConfig(
                "use AssistantWeights for gemma4-assistant models".into(),
            ));
        }

        let env_no_pack = std::env::var("LOOPY_NO_PACK")
            .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"))
            .unwrap_or(false);
        let allow_pack = !options.no_pack && !env_no_pack;

        let param_stats = config.estimate_params(&gguf);
        let raw_all = gguf.gguf_data_slice();
        let data_offset = gguf.data_offset();
        let mut up = TensorUploader::new(device.clone());
        let mut any_packed = false;

        let embd_info = gguf.require_tensor("token_embd.weight")?;
        let embd_slice = tensor_slice(raw_all, data_offset, embd_info)?;
        let (token_embd, packed_embd) = if allow_pack
            && embd_info.ggml_type == GgmlType::Q6_K
            && (embd_info.dims[0] as usize).is_multiple_of(256)
        {
            let pk = up.upload_packed_q6k(embd_info, embd_slice)?;
            any_packed = true;
            let qw = QuantWeight {
                qtype: CudaQuantType::Q6_K,
                view: pk.ql.clone(),
                n_cols: pk.n_cols,
                n_rows: pk.n_rows,
                byte_size: pk.byte_size,
                packed_q4: None,
            };
            (qw, Some(pk))
        } else {
            (up.upload_raw(embd_info, embd_slice)?, None)
        };
        check_2d(
            "token_embd.weight",
            &token_embd,
            config.hidden_size,
            config.vocab_size,
        )?;

        let (output_weight, packed_lm_head) = if let Some(out_info) = gguf.tensor("output.weight") {
            let out_slice = tensor_slice(raw_all, data_offset, out_info)?;
            if allow_pack
                && out_info.ggml_type == GgmlType::Q6_K
                && (out_info.dims[0] as usize).is_multiple_of(256)
            {
                let pk = up.upload_packed_q6k(out_info, out_slice)?;
                any_packed = true;
                let qw = QuantWeight {
                    qtype: CudaQuantType::Q6_K,
                    view: pk.ql.clone(),
                    n_cols: pk.n_cols,
                    n_rows: pk.n_rows,
                    byte_size: pk.byte_size,
                    packed_q4: None,
                };
                check_2d("output.weight", &qw, config.hidden_size, config.vocab_size)?;
                (Some(qw), Some(pk))
            } else {
                let qw = up.upload_raw(out_info, out_slice)?;
                check_2d("output.weight", &qw, config.hidden_size, config.vocab_size)?;
                (Some(qw), None)
            }
        } else {
            (None, packed_embd.clone())
        };

        let output_norm = up.upload_f32(&gguf, "output_norm.weight")?;
        let rope_freqs = if gguf.tensor("rope_freqs.weight").is_some() {
            Some(up.upload_f32(&gguf, "rope_freqs.weight")?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            let lcfg = &config.layers[i];
            let attn_norm = up.upload_f32(&gguf, &format!("blk.{i}.attn_norm.weight"))?;

            let q_info = gguf.require_tensor(&format!("blk.{i}.attn_q.weight"))?;
            let q_slice = tensor_slice(raw_all, data_offset, q_info)?;
            let attn_q_norm = if gguf.tensor(&format!("blk.{i}.attn_q_norm.weight")).is_some() {
                Some(up.upload_f32(&gguf, &format!("blk.{i}.attn_q_norm.weight"))?)
            } else {
                None
            };

            let (attn_qkv_packed, attn_q, attn_k, attn_v, attn_k_norm) = if lcfg
                .kv_source_layer
                .is_some()
            {
                let q_w = if allow_pack && q_info.ggml_type == GgmlType::Q4_0 {
                    any_packed = true;
                    up.upload_packed_q4_weight(q_info, q_slice)?
                } else {
                    up.upload_raw(q_info, q_slice)?
                };
                (None, q_w, None, None, None)
            } else {
                let k_info = gguf.require_tensor(&format!("blk.{i}.attn_k.weight"))?;
                let k_slice = tensor_slice(raw_all, data_offset, k_info)?;
                let akn = if gguf.tensor(&format!("blk.{i}.attn_k_norm.weight")).is_some() {
                    Some(up.upload_f32(&gguf, &format!("blk.{i}.attn_k_norm.weight"))?)
                } else {
                    None
                };
                let v_info_opt = if lcfg.k_eq_v {
                    None
                } else {
                    Some(gguf.require_tensor(&format!("blk.{i}.attn_v.weight"))?)
                };

                let all_q4 = allow_pack
                    && q_info.ggml_type == GgmlType::Q4_0
                    && k_info.ggml_type == GgmlType::Q4_0
                    && v_info_opt
                        .map(|vi| vi.ggml_type == GgmlType::Q4_0)
                        .unwrap_or(true)
                    && config.hidden_size.is_multiple_of(32);

                if all_q4 {
                    any_packed = true;
                    let q_rows = q_info.n_elements() / config.hidden_size;
                    let k_rows = k_info.n_elements() / config.hidden_size;
                    let mut pieces: Vec<(&[u8], usize)> =
                        vec![(q_slice, q_rows), (k_slice, k_rows)];
                    let v_rows = if let Some(vi) = v_info_opt {
                        let vs = tensor_slice(raw_all, data_offset, vi)?;
                        let vr = vi.n_elements() / config.hidden_size;
                        pieces.push((vs, vr));
                        vr
                    } else {
                        0
                    };
                    let fused = up.upload_packed_q4_parts(
                        &pieces,
                        config.hidden_size,
                        &format!("blk.{i}.attn_qkv"),
                    )?;
                    let q_sub = fused.row_slice(0, q_rows)?;
                    let k_sub = fused.row_slice(q_rows, k_rows)?;
                    let q_w = QuantWeight {
                        qtype: CudaQuantType::Q4_0,
                        view: q_sub.qs.clone(),
                        n_cols: config.hidden_size,
                        n_rows: q_rows,
                        byte_size: q_sub.byte_size,
                        packed_q4: Some(q_sub),
                    };
                    let k_w = QuantWeight {
                        qtype: CudaQuantType::Q4_0,
                        view: k_sub.qs.clone(),
                        n_cols: config.hidden_size,
                        n_rows: k_rows,
                        byte_size: k_sub.byte_size,
                        packed_q4: Some(k_sub),
                    };
                    let v_w = if v_rows > 0 {
                        let v_sub = fused.row_slice(q_rows + k_rows, v_rows)?;
                        Some(QuantWeight {
                            qtype: CudaQuantType::Q4_0,
                            view: v_sub.qs.clone(),
                            n_cols: config.hidden_size,
                            n_rows: v_rows,
                            byte_size: v_sub.byte_size,
                            packed_q4: Some(v_sub),
                        })
                    } else {
                        None
                    };
                    (Some(fused), q_w, Some(k_w), v_w, akn)
                } else {
                    let q_w = up.upload_raw(q_info, q_slice)?;
                    let k_w = up.upload_raw(k_info, k_slice)?;
                    let v_w = if let Some(vi) = v_info_opt {
                        let vs = tensor_slice(raw_all, data_offset, vi)?;
                        Some(up.upload_raw(vi, vs)?)
                    } else {
                        None
                    };
                    (None, q_w, Some(k_w), v_w, akn)
                }
            };

            let o_info = gguf.require_tensor(&format!("blk.{i}.attn_output.weight"))?;
            let o_slice = tensor_slice(raw_all, data_offset, o_info)?;
            let attn_output = if allow_pack && o_info.ggml_type == GgmlType::Q4_0 {
                any_packed = true;
                up.upload_packed_q4_weight(o_info, o_slice)?
            } else {
                up.upload_raw(o_info, o_slice)?
            };
            let post_attention_norm =
                up.upload_f32(&gguf, &format!("blk.{i}.post_attention_norm.weight"))?;

            let ffn_norm = up.upload_f32(&gguf, &format!("blk.{i}.ffn_norm.weight"))?;
            let fg_info = gguf.require_tensor(&format!("blk.{i}.ffn_gate.weight"))?;
            let fu_info = gguf.require_tensor(&format!("blk.{i}.ffn_up.weight"))?;
            let fg_slice = tensor_slice(raw_all, data_offset, fg_info)?;
            let fu_slice = tensor_slice(raw_all, data_offset, fu_info)?;

            let (shared_gate_up_packed, ffn_gate, ffn_up) = if allow_pack
                && fg_info.ggml_type == GgmlType::Q4_0
                && fu_info.ggml_type == GgmlType::Q4_0
                && config.hidden_size.is_multiple_of(32)
            {
                any_packed = true;
                let ff = config.feed_forward_length;
                let fused = up.upload_packed_q4_parts(
                    &[(fg_slice, ff), (fu_slice, ff)],
                    config.hidden_size,
                    &format!("blk.{i}.ffn_gate_up"),
                )?;
                let g_sub = fused.row_slice(0, ff)?;
                let u_sub = fused.row_slice(ff, ff)?;
                let gw = QuantWeight {
                    qtype: CudaQuantType::Q4_0,
                    view: g_sub.qs.clone(),
                    n_cols: config.hidden_size,
                    n_rows: ff,
                    byte_size: g_sub.byte_size,
                    packed_q4: Some(g_sub),
                };
                let uw = QuantWeight {
                    qtype: CudaQuantType::Q4_0,
                    view: u_sub.qs.clone(),
                    n_cols: config.hidden_size,
                    n_rows: ff,
                    byte_size: u_sub.byte_size,
                    packed_q4: Some(u_sub),
                };
                (Some(fused), gw, uw)
            } else {
                (
                    None,
                    up.upload_raw(fg_info, fg_slice)?,
                    up.upload_raw(fu_info, fu_slice)?,
                )
            };

            let fd_info = gguf.require_tensor(&format!("blk.{i}.ffn_down.weight"))?;
            let fd_slice = tensor_slice(raw_all, data_offset, fd_info)?;
            let ffn_down = if allow_pack && fd_info.ggml_type == GgmlType::Q4_0 {
                any_packed = true;
                up.upload_packed_q4_weight(fd_info, fd_slice)?
            } else {
                up.upload_raw(fd_info, fd_slice)?
            };

            let post_ffw_norm_1 = if gguf.tensor(&format!("blk.{i}.post_ffw_norm_1.weight")).is_some()
            {
                Some(up.upload_f32(&gguf, &format!("blk.{i}.post_ffw_norm_1.weight"))?)
            } else {
                None
            };

            let moe = if config.is_moe() {
                let gate_inp_scale =
                    up.upload_f32(&gguf, &format!("blk.{i}.ffn_gate_inp.scale"))?;
                let gi_info = gguf.require_tensor(&format!("blk.{i}.ffn_gate_inp.weight"))?;
                let gi_slice = tensor_slice(raw_all, data_offset, gi_info)?;
                let gate_inp_f16 = if allow_pack && gi_info.ggml_type == GgmlType::F32 {
                    any_packed = true;
                    Some(up.upload_f16_from_f32(&gguf, &gi_info.name)?)
                } else {
                    None
                };
                let gate_inp_weight = up.upload_raw(gi_info, gi_slice)?;
                let pre_ffw_norm_2 =
                    up.upload_f32(&gguf, &format!("blk.{i}.pre_ffw_norm_2.weight"))?;
                let down_exps_scale =
                    up.upload_f32(&gguf, &format!("blk.{i}.ffn_down_exps.scale"))?;
                let post_ffw_norm_2 =
                    up.upload_f32(&gguf, &format!("blk.{i}.post_ffw_norm_2.weight"))?;

                let dn_info = gguf.require_tensor(&format!("blk.{i}.ffn_down_exps.weight"))?;
                let fused_gu_opt = gguf.tensor(&format!("blk.{i}.ffn_gate_up_exps.weight"));
                let moe_q4_packable = allow_pack
                    && config.hidden_size.is_multiple_of(32)
                    && config.expert_feed_forward_length.is_multiple_of(32)
                    && dn_info.ggml_type == GgmlType::Q4_0
                    && if let Some(fg) = fused_gu_opt {
                        fg.ggml_type == GgmlType::Q4_0
                    } else {
                        let g = gguf.require_tensor(&format!("blk.{i}.ffn_gate_exps.weight"))?;
                        let u = gguf.require_tensor(&format!("blk.{i}.ffn_up_exps.weight"))?;
                        g.ggml_type == GgmlType::Q4_0 && u.ggml_type == GgmlType::Q4_0
                    };

                if moe_q4_packable {
                    any_packed = true;
                    let pm = up.pack_moe_layer(
                        &gguf,
                        data_offset,
                        i,
                        config.n_experts,
                        config.hidden_size,
                        config.expert_feed_forward_length,
                    )?;
                    let dummy_gu = QuantWeight {
                        qtype: CudaQuantType::Q4_0,
                        view: pm.gate_qs.clone(),
                        n_cols: config.hidden_size,
                        n_rows: config.n_experts * config.expert_feed_forward_length,
                        byte_size: pm.byte_size,
                        packed_q4: None,
                    };
                    let dummy_dn = QuantWeight {
                        qtype: CudaQuantType::Q4_0,
                        view: pm.down_qs.clone(),
                        n_cols: config.expert_feed_forward_length,
                        n_rows: config.n_experts * config.hidden_size,
                        byte_size: pm.byte_size,
                        packed_q4: None,
                    };
                    Some(MoeLayerWeights {
                        gate_inp_scale,
                        gate_inp_f16,
                        gate_inp_weight,
                        pre_ffw_norm_2,
                        gate_up: MoeGateUpWeight::Fused(dummy_gu),
                        down_exps: dummy_dn,
                        down_exps_scale,
                        post_ffw_norm_2,
                        packed_moe: Some(pm),
                    })
                } else {
                    let gate_up = if let Some(fg) = fused_gu_opt {
                        let sl = tensor_slice(raw_all, data_offset, fg)?;
                        MoeGateUpWeight::Fused(up.upload_raw(fg, sl)?)
                    } else {
                        let gi = gguf.require_tensor(&format!("blk.{i}.ffn_gate_exps.weight"))?;
                        let ui = gguf.require_tensor(&format!("blk.{i}.ffn_up_exps.weight"))?;
                        let gs = tensor_slice(raw_all, data_offset, gi)?;
                        let us = tensor_slice(raw_all, data_offset, ui)?;
                        MoeGateUpWeight::Split {
                            gate: up.upload_raw(gi, gs)?,
                            up: up.upload_raw(ui, us)?,
                        }
                    };
                    let ds = tensor_slice(raw_all, data_offset, dn_info)?;
                    let down_exps = up.upload_raw(dn_info, ds)?;
                    Some(MoeLayerWeights {
                        gate_inp_scale,
                        gate_inp_f16,
                        gate_inp_weight,
                        pre_ffw_norm_2,
                        gate_up,
                        down_exps,
                        down_exps_scale,
                        post_ffw_norm_2,
                        packed_moe: None,
                    })
                }
            } else {
                None
            };

            let post_ffw_norm = up.upload_f32(&gguf, &format!("blk.{i}.post_ffw_norm.weight"))?;
            let layer_output_scale = if let Some(t) =
                gguf.tensor(&format!("blk.{i}.layer_output_scale.weight"))
            {
                let v = gguf.dequantize_tensor(&t.name)?;
                *v.first().unwrap_or(&1.0)
            } else {
                1.0
            };

            layers.push(MainLayerWeights {
                attn_norm,
                attn_qkv_packed,
                attn_q,
                attn_k,
                attn_v,
                attn_q_norm,
                attn_k_norm,
                attn_output,
                post_attention_norm,
                ffn_norm,
                shared_gate_up_packed,
                ffn_gate,
                ffn_up,
                ffn_down,
                post_ffw_norm_1,
                moe,
                post_ffw_norm,
                layer_output_scale,
            });
        }

        Ok(Self {
            device,
            gguf,
            config,
            param_stats,
            owned_bufs: up.owned_bufs,
            packed_mode: any_packed,
            vram_bytes: up.vram_bytes,
            token_embd,
            output_weight,
            packed_lm_head,
            packed_embd,
            output_norm,
            rope_freqs,
            layers,
        })
    }

    pub fn prebuild_pack(
        gguf_path: impl AsRef<Path>,
        custom_pack_path: Option<&Path>,
    ) -> Result<(PathBuf, bool)> {
        let gguf = GgufFile::open(gguf_path)?;
        let (_pack, path, built) = LoopyPack::open_or_build(&gguf, custom_pack_path)?;
        Ok((path, built))
    }

    pub fn device(&self) -> &CudaDevice {
        &self.device
    }

    pub fn gguf(&self) -> &Arc<GgufFile> {
        &self.gguf
    }

    pub fn config(&self) -> &GemmaConfig {
        &self.config
    }

    pub fn param_stats(&self) -> &ParamStats {
        &self.param_stats
    }

    /// The CUDA Gemma 4 path has no IQ dense kernels, so this is always false. The CLI asks
    /// both backends the same question when it picks draft defaults.
    pub fn iq_dense(&self) -> bool {
        false
    }

    /// The CUDA Gemma 4 path has no IQ expert kernels, so this is always false.
    pub fn iq_experts(&self) -> bool {
        false
    }

    pub fn is_packed(&self) -> bool {
        self.packed_mode
    }

    pub fn packed_path(&self) -> Option<&Path> {
        None
    }

    pub fn lm_head(&self) -> &QuantWeight {
        self.output_weight.as_ref().unwrap_or(&self.token_embd)
    }

    pub fn pinned_bytes(&self) -> u64 {
        self.vram_bytes
    }

    pub fn is_zero_copy_mmap(&self) -> bool {
        false
    }

    pub fn backing_buffer_count(&self) -> usize {
        self.owned_bufs.len()
    }
}

#[derive(Clone)]
pub struct AssistantLayerWeights {
    pub attn_norm: CudaBufferView,
    pub attn_q: QuantWeight,
    pub attn_q_norm: CudaBufferView,
    pub attn_output: QuantWeight,
    pub post_attention_norm: CudaBufferView,
    pub ffn_norm: CudaBufferView,
    pub ffn_gate: QuantWeight,
    pub ffn_up: QuantWeight,
    pub ffn_down: QuantWeight,
    pub post_ffw_norm: CudaBufferView,
    pub layer_output_scale: f32,
}

pub struct AssistantWeights {
    device: CudaDevice,
    gguf: Arc<GgufFile>,
    config: GemmaConfig,
    param_stats: ParamStats,
    owned_bufs: Vec<Arc<CudaBuffer>>,
    pub token_embd: QuantWeight,
    pub pre_projection: QuantWeight,
    pub post_projection: QuantWeight,
    pub output_norm: CudaBufferView,
    pub rope_freqs: Option<CudaBufferView>,
    pub layers: Vec<AssistantLayerWeights>,
}

impl AssistantWeights {
    pub fn open(device: CudaDevice, path: impl AsRef<Path>) -> Result<Self> {
        let gguf = Arc::new(GgufFile::open(path)?);
        Self::from_gguf(device, gguf)
    }

    pub fn from_gguf(device: CudaDevice, gguf: Arc<GgufFile>) -> Result<Self> {
        if gguf.is_split() {
            return Err(EngineError::Unsupported(
                "split GGUF files are not supported by Gemma assistant CUDA weights".into(),
            ));
        }
        let config = GemmaConfig::from_gguf(&gguf)?;
        if !config.is_assistant() {
            return Err(EngineError::InvalidConfig(
                "AssistantWeights requires general.architecture = 'gemma4-assistant'".into(),
            ));
        }
        let param_stats = config.estimate_params(&gguf);
        let raw_all = gguf.gguf_data_slice();
        let data_offset = gguf.data_offset();
        let mut up = TensorUploader::new(device.clone());

        fn upload_tensor(
            up: &mut TensorUploader,
            gguf: &GgufFile,
            raw_all: &[u8],
            data_offset: usize,
            name: &str,
        ) -> Result<QuantWeight> {
            let info = gguf.require_tensor(name)?;
            let slice = tensor_slice(raw_all, data_offset, info)?;
            if info.ggml_type == GgmlType::Q4_0 && (info.dims[0] as usize).is_multiple_of(32) {
                up.upload_packed_q4_weight(info, slice)
            } else {
                up.upload_raw(info, slice)
            }
        }

        let token_embd = upload_tensor(&mut up, &gguf, raw_all, data_offset, "token_embd.weight")?;
        check_2d(
            "token_embd.weight",
            &token_embd,
            config.hidden_size,
            config.vocab_size,
        )?;
        let pre_projection = upload_tensor(
            &mut up,
            &gguf,
            raw_all,
            data_offset,
            "nextn.pre_projection.weight",
        )?;
        check_2d(
            "nextn.pre_projection.weight",
            &pre_projection,
            config.hidden_size_out * 2,
            config.hidden_size,
        )?;
        let post_projection = upload_tensor(
            &mut up,
            &gguf,
            raw_all,
            data_offset,
            "nextn.post_projection.weight",
        )?;
        check_2d(
            "nextn.post_projection.weight",
            &post_projection,
            config.hidden_size,
            config.hidden_size_out,
        )?;

        let output_norm = up.upload_f32(&gguf, "output_norm.weight")?;
        let rope_freqs = if gguf.tensor("rope_freqs.weight").is_some() {
            Some(up.upload_f32(&gguf, "rope_freqs.weight")?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            layers.push(AssistantLayerWeights {
                attn_norm: up.upload_f32(&gguf, &format!("blk.{i}.attn_norm.weight"))?,
                attn_q: upload_tensor(&mut up, &gguf, raw_all, data_offset, &format!("blk.{i}.attn_q.weight"))?,
                attn_q_norm: up.upload_f32(&gguf, &format!("blk.{i}.attn_q_norm.weight"))?,
                attn_output: upload_tensor(&mut up, &gguf, raw_all, data_offset, &format!("blk.{i}.attn_output.weight"))?,
                post_attention_norm: up.upload_f32(&gguf, &format!("blk.{i}.post_attention_norm.weight"))?,
                ffn_norm: up.upload_f32(&gguf, &format!("blk.{i}.ffn_norm.weight"))?,
                ffn_gate: upload_tensor(&mut up, &gguf, raw_all, data_offset, &format!("blk.{i}.ffn_gate.weight"))?,
                ffn_up: upload_tensor(&mut up, &gguf, raw_all, data_offset, &format!("blk.{i}.ffn_up.weight"))?,
                ffn_down: upload_tensor(&mut up, &gguf, raw_all, data_offset, &format!("blk.{i}.ffn_down.weight"))?,
                post_ffw_norm: up.upload_f32(&gguf, &format!("blk.{i}.post_ffw_norm.weight"))?,
                layer_output_scale: if let Some(t) =
                    gguf.tensor(&format!("blk.{i}.layer_output_scale.weight"))
                {
                    *gguf.dequantize_tensor(&t.name)?.first().unwrap_or(&1.0)
                } else {
                    1.0
                },
            });
        }

        Ok(Self {
            device,
            gguf,
            config,
            param_stats,
            owned_bufs: up.owned_bufs,
            token_embd,
            pre_projection,
            post_projection,
            output_norm,
            rope_freqs,
            layers,
        })
    }

    pub fn config(&self) -> &GemmaConfig {
        &self.config
    }

    pub fn gguf(&self) -> &Arc<GgufFile> {
        &self.gguf
    }

    pub fn param_stats(&self) -> &ParamStats {
        &self.param_stats
    }

    pub fn is_zero_copy_mmap(&self) -> bool {
        false
    }

    pub fn backing_buffer_count(&self) -> usize {
        self.owned_bufs.len()
    }

    pub fn active_matrix_bytes(&self) -> usize {
        let mut total = self.pre_projection.byte_size + self.post_projection.byte_size;
        for l in &self.layers {
            total += l.attn_q.byte_size
                + l.attn_output.byte_size
                + l.ffn_gate.byte_size
                + l.ffn_up.byte_size
                + l.ffn_down.byte_size;
        }
        total += self.token_embd.byte_size;
        total
    }

    pub fn repack_q8_to_q4_0(&mut self, include_body: bool) -> Result<bool> {
        let stream = self.device.default_stream();
        let kernels = CudaKernels::new();
        let mut repacked_any = false;
        let device = self.device.clone();
        let owned = &mut self.owned_bufs;

        let mut repack_qw = |qw: &mut QuantWeight| -> Result<()> {
            if qw.qtype != CudaQuantType::Q8_0 || !qw.n_cols.is_multiple_of(32) {
                return Ok(());
            }
            let n_blocks = qw.n_cols / 32;
            let qs_bytes = qw.n_rows * n_blocks * 16;
            let sc_bytes = qw.n_rows * n_blocks * 2;
            let qs_buf = device.alloc_uninit(qs_bytes, Some("asst_repack_qs"))?;
            let sc_buf = device.alloc_uninit(sc_bytes, Some("asst_repack_sc"))?;
            kernels.repack_q8_0_to_q4_0(
                stream,
                qw.view.dev_ptr(),
                qs_buf.dev_ptr(),
                sc_buf.dev_ptr(),
                qw.n_rows as u32,
                n_blocks as u32,
            )?;
            stream.synchronize()?;
            owned.push(Arc::clone(&qs_buf));
            owned.push(Arc::clone(&sc_buf));
            let parts = CudaPackedQ4Parts {
                qs: qs_buf.full_view(),
                scales: sc_buf.full_view(),
                n_rows: qw.n_rows,
                n_cols: qw.n_cols,
                byte_size: qs_bytes + sc_bytes,
            };
            qw.qtype = CudaQuantType::Q4_0;
            qw.view = parts.qs.clone();
            qw.byte_size = parts.byte_size;
            qw.packed_q4 = Some(parts);
            repacked_any = true;
            Ok(())
        };

        repack_qw(&mut self.token_embd)?;
        if include_body {
            repack_qw(&mut self.pre_projection)?;
            repack_qw(&mut self.post_projection)?;
            for l in &mut self.layers {
                repack_qw(&mut l.attn_q)?;
                repack_qw(&mut l.attn_output)?;
                repack_qw(&mut l.ffn_gate)?;
                repack_qw(&mut l.ffn_up)?;
                repack_qw(&mut l.ffn_down)?;
            }
        }
        Ok(repacked_any)
    }
}
