use half::{bf16, f16};
use serde::{Deserialize, Serialize};

use crate::error::{GgufError, Result};
use crate::iq_grids::{
    IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL,
};

/// Exact GGML tensor data type discriminants matching `enum ggml_type` in `ggml.h`.
#[allow(non_camel_case_types)]
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    MXFP4 = 39,
    NVFP4 = 40,
    Q1_0 = 41,
    Q2_0 = 42,
    F8_E4M3 = 43,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            9 => Ok(Self::Q8_1),
            10 => Ok(Self::Q2_K),
            11 => Ok(Self::Q3_K),
            12 => Ok(Self::Q4_K),
            13 => Ok(Self::Q5_K),
            14 => Ok(Self::Q6_K),
            15 => Ok(Self::Q8_K),
            16 => Ok(Self::IQ2_XXS),
            17 => Ok(Self::IQ2_XS),
            18 => Ok(Self::IQ3_XXS),
            19 => Ok(Self::IQ1_S),
            20 => Ok(Self::IQ4_NL),
            21 => Ok(Self::IQ3_S),
            22 => Ok(Self::IQ2_S),
            23 => Ok(Self::IQ4_XS),
            24 => Ok(Self::I8),
            25 => Ok(Self::I16),
            26 => Ok(Self::I32),
            27 => Ok(Self::I64),
            28 => Ok(Self::F64),
            29 => Ok(Self::IQ1_M),
            30 => Ok(Self::BF16),
            34 => Ok(Self::TQ1_0),
            35 => Ok(Self::TQ2_0),
            39 => Ok(Self::MXFP4),
            40 => Ok(Self::NVFP4),
            41 => Ok(Self::Q1_0),
            42 => Ok(Self::Q2_0),
            43 => Ok(Self::F8_E4M3),
            _ => Err(GgufError::UnknownGgmlType(v)),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2_K => "Q2_K",
            Self::Q3_K => "Q3_K",
            Self::Q4_K => "Q4_K",
            Self::Q5_K => "Q5_K",
            Self::Q6_K => "Q6_K",
            Self::Q8_K => "Q8_K",
            Self::IQ2_XXS => "IQ2_XXS",
            Self::IQ2_XS => "IQ2_XS",
            Self::IQ3_XXS => "IQ3_XXS",
            Self::IQ1_S => "IQ1_S",
            Self::IQ4_NL => "IQ4_NL",
            Self::IQ3_S => "IQ3_S",
            Self::IQ2_S => "IQ2_S",
            Self::IQ4_XS => "IQ4_XS",
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::F64 => "F64",
            Self::IQ1_M => "IQ1_M",
            Self::BF16 => "BF16",
            Self::TQ1_0 => "TQ1_0",
            Self::TQ2_0 => "TQ2_0",
            Self::MXFP4 => "MXFP4",
            Self::NVFP4 => "NVFP4",
            Self::Q1_0 => "Q1_0",
            Self::Q2_0 => "Q2_0",
            Self::F8_E4M3 => "F8_E4M3",
        }
    }

    /// Number of elements per block (`blck_size` in ggml).
    pub const fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 | Self::I8 | Self::I16 | Self::I32 | Self::I64
            | Self::F64 | Self::F8_E4M3 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::Q8_1
            | Self::IQ4_NL | Self::MXFP4 | Self::Q2_0 => 32,
            Self::NVFP4 => 64,
            Self::Q1_0 => 128,
            Self::Q2_K | Self::Q3_K | Self::Q4_K | Self::Q5_K | Self::Q6_K | Self::Q8_K
            | Self::IQ2_XXS | Self::IQ2_XS | Self::IQ3_XXS | Self::IQ1_S | Self::IQ3_S
            | Self::IQ2_S | Self::IQ4_XS | Self::IQ1_M | Self::TQ1_0 | Self::TQ2_0 => 256,
        }
    }

    /// Byte size per block (`type_size` in ggml).
    pub const fn type_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 | Self::I16 => 2,
            Self::I8 | Self::F8_E4M3 => 1,
            Self::I32 => 4,
            Self::I64 | Self::F64 => 8,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::Q2_K => 84,
            Self::Q3_K => 110,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
            Self::Q8_K => 292,
            Self::IQ2_XXS => 66,
            Self::IQ2_XS => 74,
            Self::IQ3_XXS => 98,
            Self::IQ1_S => 50,
            Self::IQ4_NL => 18,
            Self::IQ3_S => 110,
            Self::IQ2_S => 82,
            Self::IQ4_XS => 136,
            Self::IQ1_M => 56,
            Self::TQ1_0 => 54,
            Self::TQ2_0 => 66,
            Self::MXFP4 => 17,
            Self::NVFP4 => 36,
            Self::Q1_0 => 18,
            Self::Q2_0 => 10,
        }
    }

    pub const fn is_quantized(self) -> bool {
        self.block_size() > 1
    }

    pub const fn is_supported_cpu_dequant(self) -> bool {
        matches!(
            self,
            Self::F32
                | Self::F16
                | Self::Q4_0
                | Self::Q4_1
                | Self::Q5_0
                | Self::Q8_0
                | Self::Q2_K
                | Self::Q3_K
                | Self::Q4_K
                | Self::Q5_K
                | Self::Q6_K
                | Self::IQ2_XXS
                | Self::IQ2_XS
                | Self::IQ2_S
                | Self::IQ3_XXS
                | Self::IQ3_S
                | Self::IQ4_XS
                | Self::IQ4_NL
                | Self::BF16
                | Self::MXFP4
                | Self::NVFP4
                | Self::F8_E4M3
        )
    }

    /// Byte size of a row with `ne0` elements.
    pub fn row_byte_size(self, ne0: u64) -> Result<usize> {
        let bs = self.block_size() as u64;
        if !ne0.is_multiple_of(bs) {
            return Err(GgufError::BufferSizeMismatch(format!(
                "ne0={ne0} is not divisible by block_size={bs} for {self:?}"
            )));
        }
        let n_blocks = usize::try_from(ne0 / bs)
            .map_err(|_| GgufError::BufferSizeMismatch("row block count overflow".into()))?;
        n_blocks
            .checked_mul(self.type_size())
            .ok_or_else(|| GgufError::BufferSizeMismatch("row byte size overflow".into()))
    }

    /// Total byte size of a tensor with 4D GGML shape `[ne0, ne1, ne2, ne3]`.
    pub fn tensor_byte_size(self, dims: &[u64; 4]) -> Result<usize> {
        let row_bytes = self.row_byte_size(dims[0])?;
        let n_rows = dims[1]
            .checked_mul(dims[2])
            .and_then(|v| v.checked_mul(dims[3]))
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| GgufError::BufferSizeMismatch("tensor row count overflow".into()))?;
        row_bytes
            .checked_mul(n_rows)
            .ok_or_else(|| GgufError::BufferSizeMismatch("tensor byte size overflow".into()))
    }
}

/// Doubled OCP FP4 E2M1 table matching ggml `kvalues_mxfp4`.
pub const KVALUES_MXFP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Converts an 8-bit E8M0 exponent byte into `0.5 * 2^(e - 127)` matching `GGML_E8M0_TO_FP32_HALF`.
#[inline]
pub fn e8m0_to_fp32_half(e: u8) -> f32 {
    let bits = if e < 2 {
        0x0020_0000u32 << e
    } else {
        ((e as u32) - 1) << 23
    };
    f32::from_bits(bits)
}

#[inline]
fn validate_row_buffers(ty: GgmlType, src_len: usize, dst_len: usize) -> Result<usize> {
    let bs = ty.block_size();
    let ts = ty.type_size();
    if !dst_len.is_multiple_of(bs) {
        return Err(GgufError::BufferSizeMismatch(format!(
            "dst len {dst_len} not divisible by block_size {bs} for {ty:?}"
        )));
    }
    let nb = dst_len / bs;
    let need = nb * ts;
    if src_len != need {
        return Err(GgufError::BufferSizeMismatch(format!(
            "src len {src_len} != expected {need} for {dst_len} elems of {ty:?}"
        )));
    }
    Ok(nb)
}

pub fn dequantize_row_f32(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let nb = validate_row_buffers(GgmlType::F32, src.len(), dst.len())?;
    for (i, d) in dst.iter_mut().enumerate().take(nb) {
        let off = i * 4;
        *d = f32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]]);
    }
    Ok(())
}

pub fn dequantize_row_f16(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let nb = validate_row_buffers(GgmlType::F16, src.len(), dst.len())?;
    for (i, d) in dst.iter_mut().enumerate().take(nb) {
        let off = i * 2;
        *d = f16::from_le_bytes([src[off], src[off + 1]]).to_f32();
    }
    Ok(())
}

pub fn dequantize_row_bf16(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let nb = validate_row_buffers(GgmlType::BF16, src.len(), dst.len())?;
    for (i, d) in dst.iter_mut().enumerate().take(nb) {
        let off = i * 2;
        *d = bf16::from_le_bytes([src[off], src[off + 1]]).to_f32();
    }
    Ok(())
}

/// Q4_0: 18 bytes / 32 elements = `f16 d` + `u8 qs[16]`.
/// Low nibbles `qs[j] & 0x0F` map to elements `0..16`; high nibbles `qs[j] >> 4` map to `16..32`.
pub fn dequantize_row_q4_0(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let nb = validate_row_buffers(GgmlType::Q4_0, src.len(), dst.len())?;
    for b in 0..nb {
        let blk = &src[b * 18..(b + 1) * 18];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let out = &mut dst[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let byte = blk[2 + j];
            let x0 = (byte & 0x0F) as i32 - 8;
            let x1 = (byte >> 4) as i32 - 8;
            out[j] = (x0 as f32) * d;
            out[j + 16] = (x1 as f32) * d;
        }
    }
    Ok(())
}

/// Q4_1: 20 bytes / 32 elements = `f16 d` + `f16 m` + `u8 qs[16]`.
/// Low nibbles map to elements `0..16`, high nibbles map to `16..32`, with `y = q * d + m`.
pub fn dequantize_row_q4_1(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let nb = validate_row_buffers(GgmlType::Q4_1, src.len(), dst.len())?;
    for b in 0..nb {
        let blk = &src[b * 20..(b + 1) * 20];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let m = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let out = &mut dst[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let byte = blk[4 + j];
            let x0 = (byte & 0x0F) as f32;
            let x1 = (byte >> 4) as f32;
            out[j] = x0 * d + m;
            out[j + 16] = x1 * d + m;
        }
    }
    Ok(())
}

/// Q5_0: 22 bytes / 32 elements = `f16 d` + `u32 qh` + `u8 qs[16]`.
/// Bit `j` of `qh` provides bit 4 of element `j` (`0..16`); bit `j + 16` provides bit 4 of `j + 16`.
pub fn dequantize_row_q5_0(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let nb = validate_row_buffers(GgmlType::Q5_0, src.len(), dst.len())?;
    for b in 0..nb {
        let blk = &src[b * 22..(b + 1) * 22];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        let out = &mut dst[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let byte = blk[6 + j];
            let xh_0 = ((qh >> j) << 4) & 0x10;
            let xh_1 = (qh >> (j + 12)) & 0x10;
            let x0 = (((byte & 0x0F) | (xh_0 as u8)) as i32) - 16;
            let x1 = (((byte >> 4) | (xh_1 as u8)) as i32) - 16;
            out[j] = (x0 as f32) * d;
            out[j + 16] = (x1 as f32) * d;
        }
    }
    Ok(())
}

/// Q8_0: 34 bytes / 32 elements = `f16 d` + `i8 qs[32]`.
pub fn dequantize_row_q8_0(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let nb = validate_row_buffers(GgmlType::Q8_0, src.len(), dst.len())?;
    for b in 0..nb {
        let blk = &src[b * 34..(b + 1) * 34];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let out = &mut dst[b * 32..(b + 1) * 32];
        for j in 0..32 {
            out[j] = (blk[2 + j] as i8 as f32) * d;
        }
    }
    Ok(())
}

#[inline]
pub fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

/// Q4_K: 144 bytes / 256 elements = `f16 d`, `f16 dmin`, `u8 scales[12]`, `u8 qs[128]`.
pub fn dequantize_row_q4_k(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let nb = validate_row_buffers(GgmlType::Q4_K, src.len(), dst.len())?;
    for b in 0..nb {
        let blk = &src[b * 144..(b + 1) * 144];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let out = &mut dst[b * 256..(b + 1) * 256];

        for g in 0..4 {
            let is = g * 2;
            let q_off = g * 32;
            let y_off = g * 64;
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);
            for l in 0..32 {
                let byte = qs[q_off + l];
                out[y_off + l] = d1 * ((byte & 0x0F) as f32) - min1;
                out[y_off + 32 + l] = d2 * ((byte >> 4) as f32) - min2;
            }
        }
    }
    Ok(())
}

/// One Q4_K superblock in "G256" form: the eight sub-block scales are all 1 and the eight
/// sub-block mins share one value `m`, so all 256 weights are `d * q - dmin * m`.
///
/// Checkpoints trained with 4-bit weights and one scale and offset per 256 weights export to
/// Q4_K this way. Their matmuls can then run in integer arithmetic with one multiply-add per
/// group instead of one per 32 weights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Q4kG256Block {
    /// Weight step, the block's `d` (sub-block scale is 1).
    pub scale: f32,
    /// Block `dmin`.
    pub dmin: f32,
    /// Shared sub-block min multiplier.
    pub m: u8,
}

impl Q4kG256Block {
    /// The constant subtracted from every weight of the group, `dmin * m` in f32.
    #[inline]
    pub fn offset(&self) -> f32 {
        self.dmin * (self.m as f32)
    }
}

/// Reads the G256 parameters of one 144-byte Q4_K superblock, or `None` if its sub-block
/// scales are not all 1 or its sub-block mins differ.
pub fn q4_k_g256_block(blk: &[u8]) -> Option<Q4kG256Block> {
    if blk.len() != 144 {
        return None;
    }
    let scales = &blk[4..16];
    let (_, m0) = get_scale_min_k4(0, scales);
    for j in 0..8 {
        let (sc, m) = get_scale_min_k4(j, scales);
        if sc != 1 || m != m0 {
            return None;
        }
    }
    Some(Q4kG256Block {
        scale: f16::from_le_bytes([blk[0], blk[1]]).to_f32(),
        dmin: f16::from_le_bytes([blk[2], blk[3]]).to_f32(),
        m: m0,
    })
}

/// `true` if every superblock of a Q4_K buffer is in G256 form.
pub fn q4_k_is_g256(src: &[u8]) -> bool {
    src.len().is_multiple_of(144) && src.as_chunks::<144>().0.iter().all(|b| q4_k_g256_block(b).is_some())
}

/// Reads the 4-bit codes of one Q4_K superblock in element order.
pub fn q4_k_block_codes(blk: &[u8], out: &mut [u8; 256]) {
    let qs = &blk[16..144];
    for g in 0..4 {
        for l in 0..32 {
            let byte = qs[g * 32 + l];
            out[g * 64 + l] = byte & 0x0F;
            out[g * 64 + 32 + l] = byte >> 4;
        }
    }
}

/// Quantizes to Q4_K in G256 form (see `Q4kG256Block`): one scale and one offset per 256
/// weights, sub-block scales 1, sub-block mins all `m`. `m` must be in `1..=63`.
pub fn quantize_row_q4_k_g256(src: &[f32], m: u8) -> Result<Vec<u8>> {
    if !src.len().is_multiple_of(256) {
        return Err(GgufError::BufferSizeMismatch(
            "Q4_K quantize length must be a multiple of 256".into(),
        ));
    }
    if m == 0 || m > 63 {
        return Err(GgufError::BufferSizeMismatch(
            "Q4_K G256 min multiplier must be in 1..=63".into(),
        ));
    }
    let nb = src.len() / 256;
    let mut out = Vec::with_capacity(nb * 144);
    for b in 0..nb {
        let blk = &src[b * 256..(b + 1) * 256];
        let lo = blk.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = blk.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let d = f16::from_f32(if hi > lo { (hi - lo) / 15.0 } else { 0.0 });
        let dmin = f16::from_f32(-lo / m as f32);
        let df = d.to_f32();
        let off = dmin.to_f32() * m as f32;
        let inv = if df > 0.0 { 1.0 / df } else { 0.0 };

        let mut scales_packed = [0u8; 12];
        for j in 0..4 {
            scales_packed[j] = 1;
            scales_packed[j + 4] = m & 63;
        }
        for j in 4..8 {
            scales_packed[j + 4] = 1 | ((m & 0x0F) << 4);
            scales_packed[j] |= (m >> 4) << 6;
        }
        out.extend_from_slice(&d.to_le_bytes());
        out.extend_from_slice(&dmin.to_le_bytes());
        out.extend_from_slice(&scales_packed);

        let mut qs = [0u8; 128];
        for g in 0..4 {
            for l in 0..32 {
                let q0 = ((blk[g * 64 + l] + off) * inv).round().clamp(0.0, 15.0) as u8;
                let q1 = ((blk[g * 64 + 32 + l] + off) * inv).round().clamp(0.0, 15.0) as u8;
                qs[g * 32 + l] = q0 | (q1 << 4);
            }
        }
        out.extend_from_slice(&qs);
    }
    Ok(out)
}

/// Q6_K: 210 bytes / 256 elements = `u8 ql[128]`, `u8 qh[64]`, `i8 scales[16]`, `f16 d`.
pub fn dequantize_row_q6_k(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let nb = validate_row_buffers(GgmlType::Q6_K, src.len(), dst.len())?;
    for b in 0..nb {
        let blk = &src[b * 210..(b + 1) * 210];
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc = &blk[192..208];
        let d = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
        let out = &mut dst[b * 256..(b + 1) * 256];

        for half_idx in 0..2 {
            let n = half_idx * 128;
            let ql_p = &ql[half_idx * 64..];
            let qh_p = &qh[half_idx * 32..];
            let sc_p = &sc[half_idx * 8..];
            for l in 0..32 {
                let is = l / 16;
                let h = qh_p[l];
                let lo0 = ql_p[l];
                let lo1 = ql_p[l + 32];
                let q1 = (((lo0 & 0x0F) | ((h & 0x03) << 4)) as i32) - 32;
                let q2 = (((lo1 & 0x0F) | (((h >> 2) & 0x03) << 4)) as i32) - 32;
                let q3 = (((lo0 >> 4) | (((h >> 4) & 0x03) << 4)) as i32) - 32;
                let q4 = (((lo1 >> 4) | (((h >> 6) & 0x03) << 4)) as i32) - 32;
                out[n + l] = d * (sc_p[is] as i8 as f32) * (q1 as f32);
                out[n + l + 32] = d * (sc_p[is + 2] as i8 as f32) * (q2 as f32);
                out[n + l + 64] = d * (sc_p[is + 4] as i8 as f32) * (q3 as f32);
                out[n + l + 96] = d * (sc_p[is + 6] as i8 as f32) * (q4 as f32);
            }
        }
    }
    Ok(())
}

/// Q2_K: 84 bytes / 256 elements = `u8 scales[16]`, `u8 qs[64]`, `f16 d`, `f16 dmin`.
pub fn dequantize_row_q2_k(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let nb = validate_row_buffers(GgmlType::Q2_K, src.len(), dst.len())?;
    for b in 0..nb {
        let blk = &src[b * 84..(b + 1) * 84];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16::from_le_bytes([blk[80], blk[81]]).to_f32();
        let dmin = f16::from_le_bytes([blk[82], blk[83]]).to_f32();
        let out = &mut dst[b * 256..(b + 1) * 256];

        for half_idx in 0..2 {
            let q = &qs[half_idx * 32..];
            let y_half = &mut out[half_idx * 128..(half_idx + 1) * 128];
            let mut is = half_idx * 8;
            for g in 0..4 {
                let shift = g * 2;
                let y_grp = &mut y_half[g * 32..(g + 1) * 32];

                let sc0 = scales[is];
                is += 1;
                let dl0 = d * ((sc0 & 0x0F) as f32);
                let ml0 = dmin * ((sc0 >> 4) as f32);
                for l in 0..16 {
                    y_grp[l] = dl0 * (((q[l] >> shift) & 3) as f32) - ml0;
                }

                let sc1 = scales[is];
                is += 1;
                let dl1 = d * ((sc1 & 0x0F) as f32);
                let ml1 = dmin * ((sc1 >> 4) as f32);
                for l in 0..16 {
                    y_grp[16 + l] = dl1 * (((q[16 + l] >> shift) & 3) as f32) - ml1;
                }
            }
        }
    }
    Ok(())
}

#[inline]
fn unpack_q3_k_scales(scales_raw: &[u8]) -> [i32; 16] {
    let a0 = u32::from_le_bytes([scales_raw[0], scales_raw[1], scales_raw[2], scales_raw[3]]);
    let a1 = u32::from_le_bytes([scales_raw[4], scales_raw[5], scales_raw[6], scales_raw[7]]);
    let tmp = u32::from_le_bytes([scales_raw[8], scales_raw[9], scales_raw[10], scales_raw[11]]);
    let words = [
        (a0 & 0x0F0F_0F0F) | ((tmp & 0x0303_0303) << 4),
        (a1 & 0x0F0F_0F0F) | (((tmp >> 2) & 0x0303_0303) << 4),
        ((a0 >> 4) & 0x0F0F_0F0F) | (((tmp >> 4) & 0x0303_0303) << 4),
        ((a1 >> 4) & 0x0F0F_0F0F) | (((tmp >> 6) & 0x0303_0303) << 4),
    ];
    let mut sc = [0i32; 16];
    for (wi, &w) in words.iter().enumerate() {
        let bytes = w.to_le_bytes();
        for (bi, &byte) in bytes.iter().enumerate() {
            sc[wi * 4 + bi] = (byte as i8 as i32) - 32;
        }
    }
    sc
}

/// Q3_K: 110 bytes / 256 elements = `u8 hmask[32]`, `u8 qs[64]`, `u8 scales[12]`, `f16 d`.
pub fn dequantize_row_q3_k(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let nb = validate_row_buffers(GgmlType::Q3_K, src.len(), dst.len())?;
    for b in 0..nb {
        let blk = &src[b * 110..(b + 1) * 110];
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let sc = unpack_q3_k_scales(&blk[96..108]);
        let d_all = f16::from_le_bytes([blk[108], blk[109]]).to_f32();
        let out = &mut dst[b * 256..(b + 1) * 256];

        for half_idx in 0..2 {
            let q = &qs[half_idx * 32..];
            let y_half = &mut out[half_idx * 128..(half_idx + 1) * 128];
            let mut is = half_idx * 8;
            for g in 0..4 {
                let shift = g * 2;
                let m = 1u8 << (half_idx * 4 + g);
                let y_grp = &mut y_half[g * 32..(g + 1) * 32];

                let dl0 = d_all * (sc[is] as f32);
                is += 1;
                for l in 0..16 {
                    let v = ((q[l] >> shift) & 3) as i32 - if (hmask[l] & m) != 0 { 0 } else { 4 };
                    y_grp[l] = dl0 * (v as f32);
                }

                let dl1 = d_all * (sc[is] as f32);
                is += 1;
                for l in 0..16 {
                    let v = ((q[16 + l] >> shift) & 3) as i32
                        - if (hmask[16 + l] & m) != 0 { 0 } else { 4 };
                    y_grp[16 + l] = dl1 * (v as f32);
                }
            }
        }
    }
    Ok(())
}

/// MXFP4: 17 bytes / 32 elements = `u8 e` (E8M0), `u8 qs[16]`.
pub fn dequantize_row_mxfp4(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let nb = validate_row_buffers(GgmlType::MXFP4, src.len(), dst.len())?;
    for b in 0..nb {
        let blk = &src[b * 17..(b + 1) * 17];
        let d = e8m0_to_fp32_half(blk[0]);
        let out = &mut dst[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let byte = blk[1 + j];
            out[j] = (KVALUES_MXFP4[(byte & 0x0F) as usize] as f32) * d;
            out[j + 16] = (KVALUES_MXFP4[(byte >> 4) as usize] as f32) * d;
        }
    }
    Ok(())
}

/// Q5_K: 176 bytes / 256 elements = `f16 d`, `f16 dmin`, `u8 scales[12]`, `u8 qh[32]`, `u8 qs[128]`.
/// Port of ggml `dequantize_row_q5_K`.
pub fn dequantize_row_q5_k(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let nb = validate_row_buffers(GgmlType::Q5_K, src.len(), dst.len())?;
    for b in 0..nb {
        let blk = &src[b * 176..(b + 1) * 176];
        dequantize_block_q5_k(blk, &mut dst[b * 256..(b + 1) * 256]);
    }
    Ok(())
}

#[inline]
fn dequantize_block_q5_k(blk: &[u8], out: &mut [f32]) {
    let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
    let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
    let scales = &blk[4..16];
    let qh = &blk[16..48];
    let qs = &blk[48..176];
    for g in 0..4 {
        let (sc1, m1) = get_scale_min_k4(2 * g, scales);
        let (sc2, m2) = get_scale_min_k4(2 * g + 1, scales);
        let d1 = d * (sc1 as f32);
        let min1 = dmin * (m1 as f32);
        let d2 = d * (sc2 as f32);
        let min2 = dmin * (m2 as f32);
        let u1 = 1u8 << (2 * g);
        let u2 = 2u8 << (2 * g);
        let ql = &qs[g * 32..g * 32 + 32];
        for l in 0..32 {
            let lo = (ql[l] & 0x0F) + if qh[l] & u1 != 0 { 16 } else { 0 };
            let hi = (ql[l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 };
            out[g * 64 + l] = d1 * (lo as f32) - min1;
            out[g * 64 + 32 + l] = d2 * (hi as f32) - min2;
        }
    }
}

#[inline]
fn kmask(j: usize) -> u8 {
    1u8 << j
}

/// IQ2_XS: 74 bytes / 256 elements = `f16 d`, `u16 qs[32]`, `u8 scales[8]`.
/// Each `qs` entry is a 9-bit index into `IQ2XS_GRID` plus a 7-bit index into `KSIGNS_IQ2XS`.
/// Port of ggml `dequantize_row_iq2_xs`.
pub fn dequantize_row_iq2_xs(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let nb = validate_row_buffers(GgmlType::IQ2_XS, src.len(), dst.len())?;
    for b in 0..nb {
        let blk = &src[b * 74..(b + 1) * 74];
        dequantize_block_iq2_xs(blk, &mut dst[b * 256..(b + 1) * 256]);
    }
    Ok(())
}

#[inline]
fn dequantize_block_iq2_xs(blk: &[u8], out: &mut [f32]) {
    let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
    let scales = &blk[66..74];
    for ib32 in 0..8 {
        let db = [
            d * (0.5f32 + (scales[ib32] & 0x0F) as f32) * 0.25f32,
            d * (0.5f32 + (scales[ib32] >> 4) as f32) * 0.25f32,
        ];
        for l in 0..4 {
            let o = 2 + 2 * (4 * ib32 + l);
            let q = u16::from_le_bytes([blk[o], blk[o + 1]]);
            let grid = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
            let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
            let dl = db[l / 2];
            for j in 0..8 {
                let v = dl * grid[j] as f32;
                out[ib32 * 32 + l * 8 + j] = if signs & kmask(j) != 0 { -v } else { v };
            }
        }
    }
}

/// IQ2_S: 82 bytes / 256 elements = `f16 d`, `u8 qs[32]`, `u8 signs[32]`, `u8 qh[8]`,
/// `u8 scales[8]`. Grid index = `qs[l] | (qh bits << 8)` into the 1024-entry `IQ2S_GRID`.
/// Port of ggml `dequantize_row_iq2_s`.
pub fn dequantize_row_iq2_s(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let nb = validate_row_buffers(GgmlType::IQ2_S, src.len(), dst.len())?;
    for b in 0..nb {
        let blk = &src[b * 82..(b + 1) * 82];
        dequantize_block_iq2_s(blk, &mut dst[b * 256..(b + 1) * 256]);
    }
    Ok(())
}

#[inline]
fn dequantize_block_iq2_s(blk: &[u8], out: &mut [f32]) {
    let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
    let qs = &blk[2..34];
    let signs = &blk[34..66];
    let qh = &blk[66..74];
    let scales = &blk[74..82];
    for ib32 in 0..8 {
        let db = [
            d * (0.5f32 + (scales[ib32] & 0x0F) as f32) * 0.25f32,
            d * (0.5f32 + (scales[ib32] >> 4) as f32) * 0.25f32,
        ];
        for l in 0..4 {
            let dl = db[l / 2];
            let idx = qs[4 * ib32 + l] as usize | (((qh[ib32] as usize) << (8 - 2 * l)) & 0x300);
            let grid = IQ2S_GRID[idx].to_le_bytes();
            let s = signs[4 * ib32 + l];
            for j in 0..8 {
                let v = dl * grid[j] as f32;
                out[ib32 * 32 + l * 8 + j] = if s & kmask(j) != 0 { -v } else { v };
            }
        }
    }
}

/// IQ3_XXS: 98 bytes / 256 elements = `f16 d`, `u8 qs[64]` (grid indices),
/// `u32 scales_and_signs[8]` (4-bit scale in the top nibble, four 7-bit sign indices below).
/// Port of ggml `dequantize_row_iq3_xxs`.
pub fn dequantize_row_iq3_xxs(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let nb = validate_row_buffers(GgmlType::IQ3_XXS, src.len(), dst.len())?;
    for b in 0..nb {
        let blk = &src[b * 98..(b + 1) * 98];
        dequantize_block_iq3_xxs(blk, &mut dst[b * 256..(b + 1) * 256]);
    }
    Ok(())
}

#[inline]
fn dequantize_block_iq3_xxs(blk: &[u8], out: &mut [f32]) {
    let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
    let qs = &blk[2..66];
    let ss = &blk[66..98];
    for ib32 in 0..8 {
        let aux = u32::from_le_bytes([
            ss[4 * ib32],
            ss[4 * ib32 + 1],
            ss[4 * ib32 + 2],
            ss[4 * ib32 + 3],
        ]);
        let db = d * (0.5f32 + (aux >> 28) as f32) * 0.5f32;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
            let g1 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l] as usize].to_le_bytes();
            let g2 = IQ3XXS_GRID[qs[8 * ib32 + 2 * l + 1] as usize].to_le_bytes();
            let o = ib32 * 32 + l * 8;
            for j in 0..4 {
                let v1 = db * g1[j] as f32;
                let v2 = db * g2[j] as f32;
                out[o + j] = if signs & kmask(j) != 0 { -v1 } else { v1 };
                out[o + j + 4] = if signs & kmask(j + 4) != 0 { -v2 } else { v2 };
            }
        }
    }
}

/// IQ3_S: 110 bytes / 256 elements = `f16 d`, `u8 qs[64]`, `u8 qh[8]`, `u8 signs[32]`,
/// `u8 scales[4]` (one 4-bit scale per 32 elements). Port of ggml `dequantize_row_iq3_s`.
pub fn dequantize_row_iq3_s(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let nb = validate_row_buffers(GgmlType::IQ3_S, src.len(), dst.len())?;
    for b in 0..nb {
        let blk = &src[b * 110..(b + 1) * 110];
        dequantize_block_iq3_s(blk, &mut dst[b * 256..(b + 1) * 256]);
    }
    Ok(())
}

#[inline]
fn dequantize_block_iq3_s(blk: &[u8], out: &mut [f32]) {
    let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
    let qs = &blk[2..66];
    let qh = &blk[66..74];
    let signs = &blk[74..106];
    let scales = &blk[106..110];
    for ib32 in 0..8 {
        let sc = (scales[ib32 / 2] >> (4 * (ib32 % 2))) & 0x0F;
        let db = d * (1 + 2 * sc as i32) as f32;
        let h = qh[ib32] as usize;
        for l in 0..4 {
            let i1 = qs[8 * ib32 + 2 * l] as usize | ((h << (8 - 2 * l)) & 256);
            let i2 = qs[8 * ib32 + 2 * l + 1] as usize | ((h << (7 - 2 * l)) & 256);
            let g1 = IQ3S_GRID[i1].to_le_bytes();
            let g2 = IQ3S_GRID[i2].to_le_bytes();
            let sg = signs[4 * ib32 + l];
            let o = ib32 * 32 + l * 8;
            for j in 0..4 {
                let v1 = db * g1[j] as f32;
                let v2 = db * g2[j] as f32;
                out[o + j] = if sg & kmask(j) != 0 { -v1 } else { v1 };
                out[o + j + 4] = if sg & kmask(j + 4) != 0 { -v2 } else { v2 };
            }
        }
    }
}

/// IQ4_XS: 136 bytes / 256 elements = `f16 d`, `u16 scales_h`, `u8 scales_l[4]`, `u8 qs[128]`
/// indexed into `KVALUES_IQ4NL`, with one 6-bit scale per 32 elements.
/// Port of ggml `dequantize_row_iq4_xs`.
pub fn dequantize_row_iq4_xs(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let nb = validate_row_buffers(GgmlType::IQ4_XS, src.len(), dst.len())?;
    for b in 0..nb {
        let blk = &src[b * 136..(b + 1) * 136];
        dequantize_block_iq4_xs(blk, &mut dst[b * 256..(b + 1) * 256]);
    }
    Ok(())
}

#[inline]
fn dequantize_block_iq4_xs(blk: &[u8], out: &mut [f32]) {
    let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
    let scales_h = u16::from_le_bytes([blk[2], blk[3]]) as i32;
    let scales_l = &blk[4..8];
    let qs = &blk[8..136];
    for ib in 0..8 {
        let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32
            | (((scales_h >> (2 * ib)) & 3) << 4);
        let dl = d * (ls - 32) as f32;
        for j in 0..16 {
            let byte = qs[16 * ib + j];
            out[32 * ib + j] = dl * KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32;
            out[32 * ib + j + 16] = dl * KVALUES_IQ4NL[(byte >> 4) as usize] as f32;
        }
    }
}

/// IQ2_XXS: 66 bytes / 256 elements = `f16 d`, `u8 qs[64]`.
/// Port of ggml `dequantize_row_iq2_xxs`.
pub fn dequantize_row_iq2_xxs(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let nb = validate_row_buffers(GgmlType::IQ2_XXS, src.len(), dst.len())?;
    for b in 0..nb {
        let blk = &src[b * 66..(b + 1) * 66];
        dequantize_block_iq2_xxs(blk, &mut dst[b * 256..(b + 1) * 256]);
    }
    Ok(())
}

#[inline]
fn dequantize_block_iq2_xxs(blk: &[u8], out: &mut [f32]) {
    let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
    let qs = &blk[2..66];
    for ib32 in 0..8 {
        let aux0 = &qs[8 * ib32..8 * ib32 + 4];
        let aux1 = u32::from_le_bytes([
            qs[8 * ib32 + 4],
            qs[8 * ib32 + 5],
            qs[8 * ib32 + 6],
            qs[8 * ib32 + 7],
        ]);
        let db = d * (0.5f32 + (aux1 >> 28) as f32) * 0.25f32;
        for l in 0..4 {
            let grid = IQ2XXS_GRID[aux0[l] as usize].to_le_bytes();
            let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
            for j in 0..8 {
                let v = db * grid[j] as f32;
                out[ib32 * 32 + l * 8 + j] = if signs & kmask(j) != 0 { -v } else { v };
            }
        }
    }
}

/// IQ4_NL: 18 bytes / 32 elements = `f16 d`, `u8 qs[16]` indexed into `KVALUES_IQ4NL`.
/// Port of ggml `dequantize_row_iq4_nl`.
pub fn dequantize_row_iq4_nl(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let nb = validate_row_buffers(GgmlType::IQ4_NL, src.len(), dst.len())?;
    for b in 0..nb {
        let blk = &src[b * 18..(b + 1) * 18];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let qs = &blk[2..18];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let byte = qs[j];
            out[j] = d * KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32;
            out[j + 16] = d * KVALUES_IQ4NL[(byte >> 4) as usize] as f32;
        }
    }
    Ok(())
}

/// Converts an unsigned E4M3 scale byte (4 exponent bits with bias 7, 3 mantissa bits) into
/// half its value, matching `ggml_ue4m3_to_fp32`. The 0.5 factor pairs with the doubled E2M1
/// table `KVALUES_MXFP4`. Bytes `0x00` and `0x7F` decode to zero and bit 7 is ignored.
#[inline]
pub fn ue4m3_to_fp32_half(x: u8) -> f32 {
    if x == 0 || x == 0x7F {
        return 0.0;
    }
    let exp = ((x >> 3) & 0xF) as i32;
    let man = (x & 0x7) as f32;
    let raw = if exp == 0 {
        man * (1.0 / 512.0)
    } else {
        (1.0 + man / 8.0) * 2.0f32.powi(exp - 7)
    };
    raw * 0.5
}

/// Decodes one OCP FP8 E4M3 byte (sign, 4 exponent bits with bias 7, 3 mantissa bits),
/// matching `ggml_f8_e4m3_to_fp32`. `0x7F` and `0xFF` are NaN.
#[inline]
pub fn f8_e4m3_to_fp32(x: u8) -> f32 {
    let ax = x & 0x7F;
    if ax == 0x7F {
        return f32::NAN;
    }
    let exp = ((ax >> 3) & 0xF) as u32;
    let man = (ax & 0x7) as u32;
    let value = if exp == 0 {
        man as f32 * (1.0 / 512.0)
    } else {
        f32::from_bits(((exp + 120) << 23) | (man << 20))
    };
    f32::from_bits(value.to_bits() | (((x & 0x80) as u32) << 24))
}

/// Elements per NVFP4 block and per scaled sub-block.
pub const NVFP4_BLOCK: usize = 64;
pub const NVFP4_SUB_BLOCK: usize = 16;
pub const NVFP4_BLOCK_BYTES: usize = 36;

/// NVFP4: 36 bytes / 64 elements = `u8 d[4]` (UE4M3, one per 16-element sub-block), `u8 qs[32]`.
/// In sub-block `s`, byte `j` holds element `j` in its low nibble and element `j + 8` in its
/// high nibble. Values come from the doubled E2M1 table shared with MXFP4.
pub fn dequantize_row_nvfp4(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let nb = validate_row_buffers(GgmlType::NVFP4, src.len(), dst.len())?;
    for b in 0..nb {
        let blk = &src[b * NVFP4_BLOCK_BYTES..(b + 1) * NVFP4_BLOCK_BYTES];
        for s in 0..4 {
            let d = ue4m3_to_fp32_half(blk[s]);
            let out = &mut dst[b * 64 + s * 16..b * 64 + (s + 1) * 16];
            for j in 0..8 {
                let byte = blk[4 + s * 8 + j];
                out[j] = (KVALUES_MXFP4[(byte & 0x0F) as usize] as f32) * d;
                out[j + 8] = (KVALUES_MXFP4[(byte >> 4) as usize] as f32) * d;
            }
        }
    }
    Ok(())
}

/// F8_E4M3: one byte per element.
pub fn dequantize_row_f8_e4m3(src: &[u8], dst: &mut [f32]) -> Result<()> {
    validate_row_buffers(GgmlType::F8_E4M3, src.len(), dst.len())?;
    for (o, &b) in dst.iter_mut().zip(src.iter()) {
        *o = f8_e4m3_to_fp32(b);
    }
    Ok(())
}

/// Dequantizes one 256-element block of a type in
/// `{Q5_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS}`.
#[inline]
fn dequantize_block_256(ty: GgmlType, blk: &[u8], out: &mut [f32]) {
    match ty {
        GgmlType::Q5_K => dequantize_block_q5_k(blk, out),
        GgmlType::IQ2_XXS => dequantize_block_iq2_xxs(blk, out),
        GgmlType::IQ2_XS => dequantize_block_iq2_xs(blk, out),
        GgmlType::IQ2_S => dequantize_block_iq2_s(blk, out),
        GgmlType::IQ3_XXS => dequantize_block_iq3_xxs(blk, out),
        GgmlType::IQ3_S => dequantize_block_iq3_s(blk, out),
        GgmlType::IQ4_XS => dequantize_block_iq4_xs(blk, out),
        _ => unreachable!("dequantize_block_256: {ty:?}"),
    }
}

pub fn dequantize_row(ty: GgmlType, src: &[u8], dst: &mut [f32]) -> Result<()> {
    match ty {
        GgmlType::F32 => dequantize_row_f32(src, dst),
        GgmlType::F16 => dequantize_row_f16(src, dst),
        GgmlType::BF16 => dequantize_row_bf16(src, dst),
        GgmlType::Q4_0 => dequantize_row_q4_0(src, dst),
        GgmlType::Q4_1 => dequantize_row_q4_1(src, dst),
        GgmlType::Q5_0 => dequantize_row_q5_0(src, dst),
        GgmlType::Q8_0 => dequantize_row_q8_0(src, dst),
        GgmlType::Q2_K => dequantize_row_q2_k(src, dst),
        GgmlType::Q3_K => dequantize_row_q3_k(src, dst),
        GgmlType::Q4_K => dequantize_row_q4_k(src, dst),
        GgmlType::Q5_K => dequantize_row_q5_k(src, dst),
        GgmlType::Q6_K => dequantize_row_q6_k(src, dst),
        GgmlType::IQ2_XXS => dequantize_row_iq2_xxs(src, dst),
        GgmlType::IQ2_XS => dequantize_row_iq2_xs(src, dst),
        GgmlType::IQ2_S => dequantize_row_iq2_s(src, dst),
        GgmlType::IQ3_XXS => dequantize_row_iq3_xxs(src, dst),
        GgmlType::IQ3_S => dequantize_row_iq3_s(src, dst),
        GgmlType::IQ4_XS => dequantize_row_iq4_xs(src, dst),
        GgmlType::IQ4_NL => dequantize_row_iq4_nl(src, dst),
        GgmlType::MXFP4 => dequantize_row_mxfp4(src, dst),
        GgmlType::NVFP4 => dequantize_row_nvfp4(src, dst),
        GgmlType::F8_E4M3 => dequantize_row_f8_e4m3(src, dst),
        _ => Err(GgufError::UnsupportedQuantType(ty)),
    }
}

pub fn dequantize_tensor_to_f32(ty: GgmlType, src: &[u8], n_elems: usize) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; n_elems];
    dequantize_row(ty, src, &mut out)?;
    Ok(out)
}

/// Computes the FP32 dot product between one quantized weight row and an FP32 activation vector
/// without allocating an intermediate `Vec<f32>`.
pub fn dot_row_f32(ty: GgmlType, weight_row: &[u8], x: &[f32]) -> Result<f32> {
    let nb = validate_row_buffers(ty, weight_row.len(), x.len())?;
    let mut acc = 0.0f32;
    match ty {
        GgmlType::F32 => {
            for (i, &xv) in x.iter().enumerate().take(nb) {
                let off = i * 4;
                let w = f32::from_le_bytes([
                    weight_row[off],
                    weight_row[off + 1],
                    weight_row[off + 2],
                    weight_row[off + 3],
                ]);
                acc += w * xv;
            }
        }
        GgmlType::F16 => {
            for (i, &xv) in x.iter().enumerate().take(nb) {
                let off = i * 2;
                let w = f16::from_le_bytes([weight_row[off], weight_row[off + 1]]).to_f32();
                acc += w * xv;
            }
        }
        GgmlType::BF16 => {
            for (i, &xv) in x.iter().enumerate().take(nb) {
                let off = i * 2;
                let w = bf16::from_le_bytes([weight_row[off], weight_row[off + 1]]).to_f32();
                acc += w * xv;
            }
        }
        GgmlType::Q4_0 => {
            for b in 0..nb {
                let blk = &weight_row[b * 18..(b + 1) * 18];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let xv = &x[b * 32..(b + 1) * 32];
                let mut sum_q = 0.0f32;
                for j in 0..16 {
                    let byte = blk[2 + j];
                    let q0 = ((byte & 0x0F) as i32 - 8) as f32;
                    let q1 = ((byte >> 4) as i32 - 8) as f32;
                    sum_q += q0 * xv[j] + q1 * xv[j + 16];
                }
                acc += d * sum_q;
            }
        }
        GgmlType::Q4_1 => {
            for b in 0..nb {
                let blk = &weight_row[b * 20..(b + 1) * 20];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let m = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
                let xv = &x[b * 32..(b + 1) * 32];
                let mut sum_q = 0.0f32;
                let mut sum_x = 0.0f32;
                for j in 0..16 {
                    let byte = blk[4 + j];
                    let q0 = (byte & 0x0F) as f32;
                    let q1 = (byte >> 4) as f32;
                    let x0 = xv[j];
                    let x1 = xv[j + 16];
                    sum_q += q0 * x0 + q1 * x1;
                    sum_x += x0 + x1;
                }
                acc += d * sum_q + m * sum_x;
            }
        }
        GgmlType::Q5_0 => {
            for b in 0..nb {
                let blk = &weight_row[b * 22..(b + 1) * 22];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                let xv = &x[b * 32..(b + 1) * 32];
                let mut sum_q = 0.0f32;
                for j in 0..16 {
                    let byte = blk[6 + j];
                    let xh_0 = ((qh >> j) << 4) & 0x10;
                    let xh_1 = (qh >> (j + 12)) & 0x10;
                    let q0 = ((((byte & 0x0F) | (xh_0 as u8)) as i32) - 16) as f32;
                    let q1 = ((((byte >> 4) | (xh_1 as u8)) as i32) - 16) as f32;
                    sum_q += q0 * xv[j] + q1 * xv[j + 16];
                }
                acc += d * sum_q;
            }
        }
        GgmlType::Q8_0 => {
            for b in 0..nb {
                let blk = &weight_row[b * 34..(b + 1) * 34];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let xv = &x[b * 32..(b + 1) * 32];
                let mut sum_q = 0.0f32;
                for j in 0..32 {
                    sum_q += (blk[2 + j] as i8 as f32) * xv[j];
                }
                acc += d * sum_q;
            }
        }
        GgmlType::Q2_K => {
            for b in 0..nb {
                let blk = &weight_row[b * 84..(b + 1) * 84];
                let scales = &blk[0..16];
                let qs = &blk[16..80];
                let d = f16::from_le_bytes([blk[80], blk[81]]).to_f32();
                let dmin = f16::from_le_bytes([blk[82], blk[83]]).to_f32();
                let xv = &x[b * 256..(b + 1) * 256];
                for half_idx in 0..2 {
                    let q = &qs[half_idx * 32..];
                    let x_half = &xv[half_idx * 128..(half_idx + 1) * 128];
                    let mut is = half_idx * 8;
                    for g in 0..4 {
                        let shift = g * 2;
                        let x_grp = &x_half[g * 32..(g + 1) * 32];
                        let sc0 = scales[is];
                        is += 1;
                        let dl0 = d * ((sc0 & 0x0F) as f32);
                        let ml0 = dmin * ((sc0 >> 4) as f32);
                        let mut s0 = 0.0f32;
                        let mut sx0 = 0.0f32;
                        for l in 0..16 {
                            s0 += (((q[l] >> shift) & 3) as f32) * x_grp[l];
                            sx0 += x_grp[l];
                        }
                        acc += dl0 * s0 - ml0 * sx0;

                        let sc1 = scales[is];
                        is += 1;
                        let dl1 = d * ((sc1 & 0x0F) as f32);
                        let ml1 = dmin * ((sc1 >> 4) as f32);
                        let mut s1 = 0.0f32;
                        let mut sx1 = 0.0f32;
                        for l in 0..16 {
                            s1 += (((q[16 + l] >> shift) & 3) as f32) * x_grp[16 + l];
                            sx1 += x_grp[16 + l];
                        }
                        acc += dl1 * s1 - ml1 * sx1;
                    }
                }
            }
        }
        GgmlType::Q3_K => {
            for b in 0..nb {
                let blk = &weight_row[b * 110..(b + 1) * 110];
                let hmask = &blk[0..32];
                let qs = &blk[32..96];
                let sc = unpack_q3_k_scales(&blk[96..108]);
                let d_all = f16::from_le_bytes([blk[108], blk[109]]).to_f32();
                let xv = &x[b * 256..(b + 1) * 256];
                let mut sum_b = 0.0f32;
                for half_idx in 0..2 {
                    let q = &qs[half_idx * 32..];
                    let x_half = &xv[half_idx * 128..(half_idx + 1) * 128];
                    let mut is = half_idx * 8;
                    for g in 0..4 {
                        let shift = g * 2;
                        let m = 1u8 << (half_idx * 4 + g);
                        let x_grp = &x_half[g * 32..(g + 1) * 32];

                        let sc0 = sc[is] as f32;
                        is += 1;
                        let mut s0 = 0.0f32;
                        for l in 0..16 {
                            let v = ((q[l] >> shift) & 3) as i32
                                - if (hmask[l] & m) != 0 { 0 } else { 4 };
                            s0 += (v as f32) * x_grp[l];
                        }
                        sum_b += sc0 * s0;

                        let sc1 = sc[is] as f32;
                        is += 1;
                        let mut s1 = 0.0f32;
                        for l in 0..16 {
                            let v = ((q[16 + l] >> shift) & 3) as i32
                                - if (hmask[16 + l] & m) != 0 { 0 } else { 4 };
                            s1 += (v as f32) * x_grp[16 + l];
                        }
                        sum_b += sc1 * s1;
                    }
                }
                acc += d_all * sum_b;
            }
        }
        GgmlType::Q4_K => {
            for b in 0..nb {
                let blk = &weight_row[b * 144..(b + 1) * 144];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let xv = &x[b * 256..(b + 1) * 256];
                for g in 0..4 {
                    let is = g * 2;
                    let q_off = g * 32;
                    let y_off = g * 64;
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    let mut s1 = 0.0f32;
                    let mut x1 = 0.0f32;
                    let mut s2 = 0.0f32;
                    let mut x2 = 0.0f32;
                    for l in 0..32 {
                        let byte = qs[q_off + l];
                        let xv1 = xv[y_off + l];
                        let xv2 = xv[y_off + 32 + l];
                        s1 += ((byte & 0x0F) as f32) * xv1;
                        x1 += xv1;
                        s2 += ((byte >> 4) as f32) * xv2;
                        x2 += xv2;
                    }
                    acc += (d1 * s1 - min1 * x1) + (d2 * s2 - min2 * x2);
                }
            }
        }
        GgmlType::Q6_K => {
            for b in 0..nb {
                let blk = &weight_row[b * 210..(b + 1) * 210];
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
                let xv = &x[b * 256..(b + 1) * 256];
                let mut sum_b = 0.0f32;
                for half_idx in 0..2 {
                    let n = half_idx * 128;
                    let ql_p = &ql[half_idx * 64..];
                    let qh_p = &qh[half_idx * 32..];
                    let sc_p = &sc[half_idx * 8..];
                    for l in 0..32 {
                        let is = l / 16;
                        let h = qh_p[l];
                        let lo0 = ql_p[l];
                        let lo1 = ql_p[l + 32];
                        let q1 = (((lo0 & 0x0F) | ((h & 0x03) << 4)) as i32 - 32) as f32;
                        let q2 = (((lo1 & 0x0F) | (((h >> 2) & 0x03) << 4)) as i32 - 32) as f32;
                        let q3 = (((lo0 >> 4) | (((h >> 4) & 0x03) << 4)) as i32 - 32) as f32;
                        let q4 = (((lo1 >> 4) | (((h >> 6) & 0x03) << 4)) as i32 - 32) as f32;
                        sum_b += (sc_p[is] as i8 as f32) * q1 * xv[n + l]
                            + (sc_p[is + 2] as i8 as f32) * q2 * xv[n + l + 32]
                            + (sc_p[is + 4] as i8 as f32) * q3 * xv[n + l + 64]
                            + (sc_p[is + 6] as i8 as f32) * q4 * xv[n + l + 96];
                    }
                }
                acc += d * sum_b;
            }
        }
        GgmlType::IQ4_NL => {
            for b in 0..nb {
                let blk = &weight_row[b * 18..(b + 1) * 18];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let xv = &x[b * 32..(b + 1) * 32];
                let mut sum_q = 0.0f32;
                for j in 0..16 {
                    let byte = blk[2 + j];
                    let q0 = KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32;
                    let q1 = KVALUES_IQ4NL[(byte >> 4) as usize] as f32;
                    sum_q += q0 * xv[j] + q1 * xv[j + 16];
                }
                acc += d * sum_q;
            }
        }
        GgmlType::MXFP4 => {
            for b in 0..nb {
                let blk = &weight_row[b * 17..(b + 1) * 17];
                let d = e8m0_to_fp32_half(blk[0]);
                let xv = &x[b * 32..(b + 1) * 32];
                let mut sum_q = 0.0f32;
                for j in 0..16 {
                    let byte = blk[1 + j];
                    let q0 = KVALUES_MXFP4[(byte & 0x0F) as usize] as f32;
                    let q1 = KVALUES_MXFP4[(byte >> 4) as usize] as f32;
                    sum_q += q0 * xv[j] + q1 * xv[j + 16];
                }
                acc += d * sum_q;
            }
        }
        GgmlType::NVFP4 => {
            for b in 0..nb {
                let blk = &weight_row[b * NVFP4_BLOCK_BYTES..(b + 1) * NVFP4_BLOCK_BYTES];
                for s in 0..4 {
                    let d = ue4m3_to_fp32_half(blk[s]);
                    let xv = &x[b * 64 + s * 16..b * 64 + (s + 1) * 16];
                    let mut sum_q = 0.0f32;
                    for j in 0..8 {
                        let byte = blk[4 + s * 8 + j];
                        let q0 = KVALUES_MXFP4[(byte & 0x0F) as usize] as f32;
                        let q1 = KVALUES_MXFP4[(byte >> 4) as usize] as f32;
                        sum_q += q0 * xv[j] + q1 * xv[j + 8];
                    }
                    acc += d * sum_q;
                }
            }
        }
        GgmlType::F8_E4M3 => {
            for (&w, &xv) in weight_row.iter().zip(x.iter()) {
                acc += f8_e4m3_to_fp32(w) * xv;
            }
        }
        GgmlType::Q5_K
        | GgmlType::IQ2_XXS
        | GgmlType::IQ2_XS
        | GgmlType::IQ2_S
        | GgmlType::IQ3_XXS
        | GgmlType::IQ3_S
        | GgmlType::IQ4_XS => {
            // Dequantize one block exactly to f32, then dot it with x.
            let ts = ty.type_size();
            let mut w = [0.0f32; 256];
            for b in 0..nb {
                dequantize_block_256(ty, &weight_row[b * ts..(b + 1) * ts], &mut w);
                let xv = &x[b * 256..(b + 1) * 256];
                let mut sum_b = 0.0f32;
                for j in 0..256 {
                    sum_b += w[j] * xv[j];
                }
                acc += sum_b;
            }
        }
        _ => return Err(GgufError::UnsupportedQuantType(ty)),
    }
    Ok(acc)
}

// ============================================================================
// Reference quantizers (used for tests and synthetic GGUF generation)
// ============================================================================

pub fn quantize_row_f16(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 2);
    for &v in src {
        out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
    }
    out
}

pub fn quantize_row_bf16(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 2);
    for &v in src {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

pub fn quantize_row_q4_0(src: &[f32]) -> Result<Vec<u8>> {
    if !src.len().is_multiple_of(32) {
        return Err(GgufError::BufferSizeMismatch(
            "Q4_0 quantize length must be a multiple of 32".into(),
        ));
    }
    let nb = src.len() / 32;
    let mut out = Vec::with_capacity(nb * 18);
    for b in 0..nb {
        let blk = &src[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        let mut max_signed = 0.0f32;
        for &v in blk {
            let av = v.abs();
            if av > amax {
                amax = av;
                max_signed = v;
            }
        }
        let d = max_signed / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        for j in 0..16 {
            let x0 = blk[j] * id;
            let x1 = blk[j + 16] * id;
            let q0 = ((x0 + 8.5).floor() as i32).clamp(0, 15) as u8;
            let q1 = ((x1 + 8.5).floor() as i32).clamp(0, 15) as u8;
            out.push(q0 | (q1 << 4));
        }
    }
    Ok(out)
}

pub fn quantize_row_q4_1(src: &[f32]) -> Result<Vec<u8>> {
    if !src.len().is_multiple_of(32) {
        return Err(GgufError::BufferSizeMismatch(
            "Q4_1 quantize length must be a multiple of 32".into(),
        ));
    }
    let nb = src.len() / 32;
    let mut out = Vec::with_capacity(nb * 20);
    for b in 0..nb {
        let blk = &src[b * 32..(b + 1) * 32];
        let mut min_v = blk[0];
        let mut max_v = blk[0];
        for &v in blk {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        let d = (max_v - min_v) / 15.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        out.extend_from_slice(&f16::from_f32(min_v).to_le_bytes());
        for j in 0..16 {
            let x0 = (blk[j] - min_v) * id;
            let x1 = (blk[j + 16] - min_v) * id;
            let q0 = ((x0 + 0.5).floor() as i32).clamp(0, 15) as u8;
            let q1 = ((x1 + 0.5).floor() as i32).clamp(0, 15) as u8;
            out.push(q0 | (q1 << 4));
        }
    }
    Ok(out)
}

pub fn quantize_row_q5_0(src: &[f32]) -> Result<Vec<u8>> {
    if !src.len().is_multiple_of(32) {
        return Err(GgufError::BufferSizeMismatch(
            "Q5_0 quantize length must be a multiple of 32".into(),
        ));
    }
    let nb = src.len() / 32;
    let mut out = Vec::with_capacity(nb * 22);
    for b in 0..nb {
        let blk = &src[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        let mut max_signed = 0.0f32;
        for &v in blk {
            let av = v.abs();
            if av > amax {
                amax = av;
                max_signed = v;
            }
        }
        let d = max_signed / -16.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        let mut qh = 0u32;
        let mut qs = [0u8; 16];
        for j in 0..16 {
            let x0 = blk[j] * id;
            let x1 = blk[j + 16] * id;
            let q0 = ((x0 + 16.5).floor() as i32).clamp(0, 31) as u8;
            let q1 = ((x1 + 16.5).floor() as i32).clamp(0, 31) as u8;
            qs[j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
            qh |= u32::from((q0 & 0x10) >> 4) << j;
            qh |= u32::from((q1 & 0x10) >> 4) << (j + 16);
        }
        out.extend_from_slice(&qh.to_le_bytes());
        out.extend_from_slice(&qs);
    }
    Ok(out)
}

pub fn quantize_row_q8_0(src: &[f32]) -> Result<Vec<u8>> {
    if !src.len().is_multiple_of(32) {
        return Err(GgufError::BufferSizeMismatch(
            "Q8_0 quantize length must be a multiple of 32".into(),
        ));
    }
    let nb = src.len() / 32;
    let mut out = Vec::with_capacity(nb * 34);
    for b in 0..nb {
        let blk = &src[b * 32..(b + 1) * 32];
        let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        for &v in blk {
            let q = (v * id).round().clamp(-128.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    Ok(out)
}

pub fn quantize_row_q4_k(src: &[f32]) -> Result<Vec<u8>> {
    if !src.len().is_multiple_of(256) {
        return Err(GgufError::BufferSizeMismatch(
            "Q4_K quantize length must be a multiple of 256".into(),
        ));
    }
    let nb = src.len() / 256;
    let mut out = Vec::with_capacity(nb * 144);
    for b in 0..nb {
        let blk = &src[b * 256..(b + 1) * 256];
        let mut sub_scales = [0.0f32; 8];
        let mut sub_mins = [0.0f32; 8];
        for j in 0..8 {
            let sub = &blk[j * 32..(j + 1) * 32];
            let mut min_v = 0.0f32;
            let mut max_v = sub[0];
            for &v in sub {
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
            sub_mins[j] = -min_v;
            sub_scales[j] = if max_v - min_v > 0.0 {
                (max_v - min_v) / 15.0
            } else {
                0.0
            };
        }
        let max_scale = sub_scales.iter().copied().fold(0.0f32, f32::max);
        let max_min = sub_mins.iter().copied().fold(0.0f32, f32::max);
        let d = if max_scale > 0.0 { max_scale / 63.0 } else { 0.0 };
        let dmin = if max_min > 0.0 { max_min / 63.0 } else { 0.0 };
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        let inv_dm = if dmin > 0.0 { 1.0 / dmin } else { 0.0 };

        let mut ls = [0u8; 8];
        let mut lm = [0u8; 8];
        for j in 0..8 {
            ls[j] = (sub_scales[j] * inv_d).round().clamp(0.0, 63.0) as u8;
            lm[j] = (sub_mins[j] * inv_dm).round().clamp(0.0, 63.0) as u8;
        }
        let mut scales_packed = [0u8; 12];
        for j in 0..4 {
            scales_packed[j] = ls[j] & 63;
            scales_packed[j + 4] = lm[j] & 63;
        }
        for j in 4..8 {
            scales_packed[j + 4] = (ls[j] & 0x0F) | ((lm[j] & 0x0F) << 4);
            scales_packed[j - 4] |= (ls[j] >> 4) << 6;
            scales_packed[j] |= (lm[j] >> 4) << 6;
        }

        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        out.extend_from_slice(&f16::from_f32(dmin).to_le_bytes());
        out.extend_from_slice(&scales_packed);

        let mut qs = [0u8; 128];
        for g in 0..4 {
            let is = g * 2;
            let d1 = d * (ls[is] as f32);
            let min1 = dmin * (lm[is] as f32);
            let d2 = d * (ls[is + 1] as f32);
            let min2 = dmin * (lm[is + 1] as f32);
            let id1 = if d1 > 0.0 { 1.0 / d1 } else { 0.0 };
            let id2 = if d2 > 0.0 { 1.0 / d2 } else { 0.0 };
            for l in 0..32 {
                let q0 = ((blk[g * 64 + l] + min1) * id1).round().clamp(0.0, 15.0) as u8;
                let q1 = ((blk[g * 64 + 32 + l] + min2) * id2)
                    .round()
                    .clamp(0.0, 15.0) as u8;
                qs[g * 32 + l] = q0 | (q1 << 4);
            }
        }
        out.extend_from_slice(&qs);
    }
    Ok(out)
}

pub fn quantize_row_q6_k(src: &[f32]) -> Result<Vec<u8>> {
    if !src.len().is_multiple_of(256) {
        return Err(GgufError::BufferSizeMismatch(
            "Q6_K quantize length must be a multiple of 256".into(),
        ));
    }
    let nb = src.len() / 256;
    let mut out = Vec::with_capacity(nb * 210);
    for b in 0..nb {
        let blk = &src[b * 256..(b + 1) * 256];
        let mut sub_scales = [0.0f32; 16];
        let mut max_abs_scale = 0.0f32;
        for s in 0..16 {
            let sub = &blk[s * 16..(s + 1) * 16];
            let amax = sub.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let sc = amax / 31.0;
            sub_scales[s] = sc;
            if sc > max_abs_scale {
                max_abs_scale = sc;
            }
        }
        let d = max_abs_scale / 127.0;
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        let mut sc_i8 = [0i8; 16];
        for (dst_sc, &src_sc) in sc_i8.iter_mut().zip(sub_scales.iter()) {
            *dst_sc = (src_sc * inv_d).round().clamp(-127.0, 127.0) as i8;
        }

        let mut ql = [0u8; 128];
        let mut qh = [0u8; 64];
        let mut q_vals = [0u8; 256];
        for (s, &sc_val) in sc_i8.iter().enumerate() {
            let eff_scale = d * (sc_val as f32);
            let inv_s = if eff_scale != 0.0 {
                1.0 / eff_scale
            } else {
                0.0
            };
            for k in 0..16 {
                let idx = s * 16 + k;
                let q = (blk[idx] * inv_s).round().clamp(-32.0, 31.0) as i32 + 32;
                q_vals[idx] = q as u8;
            }
        }

        for half_idx in 0..2 {
            let n = half_idx * 128;
            let ql_p = &mut ql[half_idx * 64..];
            let qh_p = &mut qh[half_idx * 32..];
            for l in 0..32 {
                let q1 = q_vals[n + l];
                let q2 = q_vals[n + l + 32];
                let q3 = q_vals[n + l + 64];
                let q4 = q_vals[n + l + 96];
                ql_p[l] = (q1 & 0x0F) | ((q3 & 0x0F) << 4);
                ql_p[l + 32] = (q2 & 0x0F) | ((q4 & 0x0F) << 4);
                qh_p[l] = ((q1 >> 4) & 0x03)
                    | (((q2 >> 4) & 0x03) << 2)
                    | (((q3 >> 4) & 0x03) << 4)
                    | (((q4 >> 4) & 0x03) << 6);
            }
        }

        out.extend_from_slice(&ql);
        out.extend_from_slice(&qh);
        for &s in &sc_i8 {
            out.push(s as u8);
        }
        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
    }
    Ok(out)
}

pub fn quantize_row_mxfp4(src: &[f32]) -> Result<Vec<u8>> {
    if !src.len().is_multiple_of(32) {
        return Err(GgufError::BufferSizeMismatch(
            "MXFP4 quantize length must be a multiple of 32".into(),
        ));
    }
    let nb = src.len() / 32;
    let mut out = Vec::with_capacity(nb * 17);
    for b in 0..nb {
        let blk = &src[b * 32..(b + 1) * 32];
        let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let e = if amax <= 0.0 {
            0u8
        } else {
            let exp = (amax / 6.0).log2().ceil() as i32 + 127;
            exp.clamp(0, 254) as u8
        };
        let d = e8m0_to_fp32_half(e);
        out.push(e);
        let best_nibble = |val: f32| -> u8 {
            let mut best_i = 0u8;
            let mut best_err = f32::INFINITY;
            for (idx, &kv) in KVALUES_MXFP4.iter().enumerate() {
                let err = ((kv as f32) * d - val).abs();
                if err < best_err {
                    best_err = err;
                    best_i = idx as u8;
                }
            }
            best_i
        };
        for j in 0..16 {
            let n0 = best_nibble(blk[j]);
            let n1 = best_nibble(blk[j + 16]);
            out.push(n0 | (n1 << 4));
        }
    }
    Ok(out)
}

/// Encodes a positive scale as UE4M3, matching `ggml_fp32_to_ue4m3`.
pub fn fp32_to_ue4m3(x: f32) -> u8 {
    if x <= 0.0 || x.is_nan() {
        return 0;
    }
    let x = x.min(448.0);
    let bits = x.to_bits();
    let fp32_exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let fp32_man = ((bits >> 20) & 0x7) as i32;
    let mut exp = fp32_exp + 7;
    if exp <= 0 {
        let man = ((x * 512.0 + 0.5) as i32).min(7);
        return if man < 1 { 0 } else { man as u8 };
    }
    if exp >= 15 {
        return 0x7E;
    }
    let mut man = fp32_man + ((bits >> 19) & 1) as i32;
    if man > 7 {
        man = 0;
        exp += 1;
        if exp >= 15 {
            return 0x7E;
        }
    }
    ((exp << 3) | man) as u8
}

/// Reference NVFP4 quantizer for tests and synthetic GGUFs. Each 16-element sub-block gets
/// the UE4M3 scale that maps its largest magnitude onto 12, then nearest-value nibbles.
pub fn quantize_row_nvfp4(src: &[f32]) -> Result<Vec<u8>> {
    if !src.len().is_multiple_of(NVFP4_BLOCK) {
        return Err(GgufError::BufferSizeMismatch(
            "NVFP4 quantize length must be a multiple of 64".into(),
        ));
    }
    let nb = src.len() / NVFP4_BLOCK;
    let mut out = Vec::with_capacity(nb * NVFP4_BLOCK_BYTES);
    for b in 0..nb {
        let blk = &src[b * 64..(b + 1) * 64];
        let mut scales = [0u8; 4];
        let mut qs = [0u8; 32];
        for s in 0..4 {
            let sub = &blk[s * 16..(s + 1) * 16];
            let amax = sub.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            // value = kvalue * 0.5 * ue4m3, so the full-range scale is amax / 6.
            let code = fp32_to_ue4m3(amax / 6.0);
            let d = ue4m3_to_fp32_half(code);
            scales[s] = code;
            let best_nibble = |val: f32| -> u8 {
                let mut best_i = 0u8;
                let mut best_err = f32::INFINITY;
                for (idx, &kv) in KVALUES_MXFP4.iter().enumerate() {
                    let err = ((kv as f32) * d - val).abs();
                    if err < best_err {
                        best_err = err;
                        best_i = idx as u8;
                    }
                }
                best_i
            };
            for j in 0..8 {
                qs[s * 8 + j] = best_nibble(sub[j]) | (best_nibble(sub[j + 8]) << 4);
            }
        }
        out.extend_from_slice(&scales);
        out.extend_from_slice(&qs);
    }
    Ok(out)
}

/// Reference IQ4_NL quantizer for tests and synthetic GGUFs.
pub fn quantize_row_iq4_nl(src: &[f32]) -> Result<Vec<u8>> {
    if !src.len().is_multiple_of(32) {
        return Err(GgufError::BufferSizeMismatch(
            "IQ4_NL quantize length must be a multiple of 32".into(),
        ));
    }
    let nb = src.len() / 32;
    let mut out = Vec::with_capacity(nb * 18);
    for b in 0..nb {
        let blk = &src[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        let mut max_signed = 0.0f32;
        for &v in blk {
            let av = v.abs();
            if av > amax {
                amax = av;
                max_signed = v;
            }
        }
        let d = max_signed / -127.0;
        let df = f16::from_f32(d);
        let d_use = df.to_f32();
        out.extend_from_slice(&df.to_le_bytes());
        let best_nibble = |val: f32| -> u8 {
            let mut best_i = 0u8;
            let mut best_err = f32::INFINITY;
            for (idx, &kv) in KVALUES_IQ4NL.iter().enumerate() {
                let err = ((kv as f32) * d_use - val).abs();
                if err < best_err {
                    best_err = err;
                    best_i = idx as u8;
                }
            }
            best_i
        };
        for j in 0..16 {
            out.push(best_nibble(blk[j]) | (best_nibble(blk[j + 16]) << 4));
        }
    }
    Ok(out)
}

/// Reference F8_E4M3 quantizer (nearest representable value, ties to the smaller code).
pub fn quantize_row_f8_e4m3(src: &[f32]) -> Vec<u8> {
    src.iter()
        .map(|&v| {
            let mut best = 0u8;
            let mut best_err = f32::INFINITY;
            for code in 0u8..0x7F {
                let err = (f8_e4m3_to_fp32(code) - v.abs()).abs();
                if err < best_err {
                    best_err = err;
                    best = code;
                }
            }
            if v.is_sign_negative() && best != 0 {
                best | 0x80
            } else {
                best
            }
        })
        .collect()
}

pub fn quantize_row(ty: GgmlType, src: &[f32]) -> Result<Vec<u8>> {
    match ty {
        GgmlType::F32 => {
            let mut out = Vec::with_capacity(src.len() * 4);
            for &v in src {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        GgmlType::F16 => Ok(quantize_row_f16(src)),
        GgmlType::BF16 => Ok(quantize_row_bf16(src)),
        GgmlType::Q4_0 => quantize_row_q4_0(src),
        GgmlType::Q4_1 => quantize_row_q4_1(src),
        GgmlType::Q5_0 => quantize_row_q5_0(src),
        GgmlType::Q8_0 => quantize_row_q8_0(src),
        GgmlType::Q4_K => quantize_row_q4_k(src),
        GgmlType::Q6_K => quantize_row_q6_k(src),
        GgmlType::IQ4_NL => quantize_row_iq4_nl(src),
        GgmlType::MXFP4 => quantize_row_mxfp4(src),
        GgmlType::NVFP4 => quantize_row_nvfp4(src),
        GgmlType::F8_E4M3 => Ok(quantize_row_f8_e4m3(src)),
        _ => Err(GgufError::UnsupportedQuantType(ty)),
    }
}
