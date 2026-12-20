//! Host mirror of the Muse Glimmer device weight layouts (`kernels/glimmer_api.h`). Pure
//! functions, no CUDA, so they build and test on every platform.
//!
//! The INT4 checkpoints store every matmul weight as Q4_K in "G256" form: all eight sub-block
//! scales of a superblock are 1 and the eight sub-block mins are equal, so 256 consecutive
//! weights of a row share one step and one offset, `w = scale * q - offset`. The repack keeps
//! the 4-bit codes and reorders them:
//!
//! * [`pack_g256_tiles`] cuts a matrix into tiles of 16 rows by 256 columns with the codes in
//!   tensor-core operand order, followed by the 16 `(scale, 8 * scale - offset)` pairs.
//! * [`pack_g256_embedding`] stores a row as its `(scale, offset)` pairs followed by the codes
//!   in column order, so one token's row is a single contiguous read.
//!
//! [`g256_matvec_ref`] evaluates a tile matrix with the arithmetic of the GEMM kernel.

use loopy_gguf::q4_k_g256_block;

/// Bytes of one 16 x 256 tile.
pub const GLM_TILE_BYTES: usize = 2176;
/// Bytes of one raw Q4_K superblock (256 weights).
pub const Q4K_BLOCK_BYTES: usize = 144;
const TILE_ROWS: usize = 16;
const GROUP_COLS: usize = 256;

/// Errors of the Glimmer layout helpers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum G256Error {
    /// Rows must be a multiple of 16 and columns a multiple of 256.
    BadShape { rows: usize, cols: usize },
    /// A part's raw length does not match its row count.
    BadLength { part: usize, len: usize, want: usize },
    /// A superblock whose sub-block scales are not all 1 or whose mins differ.
    NotG256 { part: usize, block: usize },
}

impl std::fmt::Display for G256Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadShape { rows, cols } => write!(
                f,
                "{rows} x {cols} matrix: rows must be a multiple of 16 and columns of 256"
            ),
            Self::BadLength { part, len, want } => {
                write!(f, "part {part} has {len} raw bytes, expected {want}")
            }
            Self::NotG256 { part, block } => write!(
                f,
                "Q4_K superblock {block} of part {part} is not in shared-scale (G256) form"
            ),
        }
    }
}

impl std::error::Error for G256Error {}

/// Rows of one matrix: raw Q4_K bytes, row-major, `cols / 256` superblocks per row.
#[derive(Clone, Copy, Debug)]
pub struct G256Part<'a> {
    pub raw: &'a [u8],
    pub rows: usize,
}

/// Bytes of the tile form of a `rows` x `cols` matrix.
pub fn g256_tiles_len(rows: usize, cols: usize) -> usize {
    (rows / TILE_ROWS) * (cols / GROUP_COLS) * GLM_TILE_BYTES
}

/// Bytes of one embedding row.
pub fn g256_embedding_row_bytes(cols: usize) -> usize {
    (cols / GROUP_COLS) * 8 + cols / 2
}

/// The 256 codes of a superblock in column order, four columns per u16 (column `c` in nibble
/// `c % 4` of word `c / 4`).
#[inline]
fn block_nibbles(qs: &[u8], out: &mut [u16; 64]) {
    #[inline(always)]
    fn squeeze(x: u32) -> u16 {
        let x = x & 0x0F0F_0F0F;
        let x = (x | (x >> 4)) & 0x00FF_00FF;
        (x | (x >> 8)) as u16
    }
    // Q4_K keeps 64 weights in 32 bytes: byte l holds weight l low and weight l + 32 high.
    for j in 0..4 {
        for i in 0..8 {
            let at = j * 32 + i * 4;
            let b = u32::from_le_bytes([qs[at], qs[at + 1], qs[at + 2], qs[at + 3]]);
            out[j * 16 + i] = squeeze(b);
            out[j * 16 + 8 + i] = squeeze(b >> 4);
        }
    }
}

fn check_parts(parts: &[G256Part<'_>], cols: usize) -> Result<usize, G256Error> {
    let rows: usize = parts.iter().map(|p| p.rows).sum();
    if rows == 0 || cols == 0 || !rows.is_multiple_of(TILE_ROWS) || !cols.is_multiple_of(GROUP_COLS) {
        return Err(G256Error::BadShape { rows, cols });
    }
    let row_bytes = cols / GROUP_COLS * Q4K_BLOCK_BYTES;
    for (i, p) in parts.iter().enumerate() {
        if p.raw.len() != p.rows * row_bytes {
            return Err(G256Error::BadLength { part: i, len: p.raw.len(), want: p.rows * row_bytes });
        }
    }
    Ok(rows)
}

fn worker_count(units: usize) -> usize {
    let hw = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    hw.min(16).min(units.max(1))
}

/// Interleaves two 4-nibble words (`lo4` for columns +0..+3, `hi4` for columns +16..+19) into
/// one u32 where byte `k` holds `(hi4[k] << 4) | lo4[k]`. In CUDA, unpacking both 4-byte MMA
/// operands takes only `w & 0x0F0F0F0F` and `(w >> 4) & 0x0F0F0F0F` (1.5 ops/word vs 5-op spread4).
#[inline(always)]
fn interleave_nibbles(lo4: u16, hi4: u16) -> u32 {
    #[inline(always)]
    fn spread(x: u16) -> u32 {
        let mut v = x as u32;
        v = (v | (v << 8)) & 0x00FF_00FF;
        (v | (v << 4)) & 0x0F0F_0F0F
    }
    spread(lo4) | (spread(hi4) << 4)
}

/// Packs the rows of `parts`, stacked in order, into tiles. Every part has `cols` columns.
pub fn pack_g256_tiles(parts: &[G256Part<'_>], cols: usize) -> Result<Vec<u8>, G256Error> {
    let rows = check_parts(parts, cols)?;
    let n_groups = cols / GROUP_COLS;
    let n_rt = rows / TILE_ROWS;
    let row_bytes = n_groups * Q4K_BLOCK_BYTES;
    // (part, row slice) of every stacked row.
    let mut row_src: Vec<(usize, usize, &[u8])> = Vec::with_capacity(rows);
    for (pi, p) in parts.iter().enumerate() {
        for r in 0..p.rows {
            row_src.push((pi, r, &p.raw[r * row_bytes..(r + 1) * row_bytes]));
        }
    }
    let mut out = vec![0u8; n_rt * n_groups * GLM_TILE_BYTES];
    let rt_bytes = n_groups * GLM_TILE_BYTES;
    let workers = worker_count(n_rt);
    let per = n_rt.div_ceil(workers);
    let row_src = &row_src;
    let results: Vec<Result<(), G256Error>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for (w, chunk) in out.chunks_mut(per * rt_bytes).enumerate() {
            handles.push(s.spawn(move || {
                let mut nib = [0u16; 64];
                for (i, rt_out) in chunk.chunks_mut(rt_bytes).enumerate() {
                    let rt = w * per + i;
                    for rr in 0..TILE_ROWS {
                        let (part, prow, raw) = row_src[rt * TILE_ROWS + rr];
                        let grp = rr % 8;
                        let half = rr / 8;
                        for g in 0..n_groups {
                            let blk = &raw[g * Q4K_BLOCK_BYTES..(g + 1) * Q4K_BLOCK_BYTES];
                            let info = q4_k_g256_block(blk)
                                .ok_or(G256Error::NotG256 { part, block: prow * n_groups + g })?;
                            block_nibbles(&blk[16..], &mut nib);
                            let tile = &mut rt_out[g * GLM_TILE_BYTES..(g + 1) * GLM_TILE_BYTES];
                            for step in 0..8 {
                                for tig in 0..4 {
                                    let lo4 = nib[step * 8 + tig];
                                    let hi4 = nib[step * 8 + 4 + tig];
                                    let word = interleave_nibbles(lo4, hi4);
                                    let at = (grp * 4 + tig) * 64 + step * 8 + half * 4;
                                    tile[at..at + 4].copy_from_slice(&word.to_le_bytes());
                                }
                            }
                            let scale = info.scale;
                            let c = 8.0f32 * scale - info.offset();
                            let at = 2048 + grp * 16 + half * 8;
                            tile[at..at + 4].copy_from_slice(&scale.to_le_bytes());
                            tile[at + 4..at + 8].copy_from_slice(&c.to_le_bytes());
                        }
                    }
                }
                Ok(())
            }));
        }
        handles.into_iter().map(|h| h.join().expect("tile pack worker panicked")).collect()
    });
    for r in results {
        r?;
    }
    Ok(out)
}

/// Packs a `rows` x `cols` Q4_K matrix into the embedding layout.
pub fn pack_g256_embedding(raw: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>, G256Error> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(GROUP_COLS) {
        return Err(G256Error::BadShape { rows, cols });
    }
    let n_groups = cols / GROUP_COLS;
    let src_row = n_groups * Q4K_BLOCK_BYTES;
    if raw.len() != rows * src_row {
        return Err(G256Error::BadLength { part: 0, len: raw.len(), want: rows * src_row });
    }
    let dst_row = g256_embedding_row_bytes(cols);
    let mut out = vec![0u8; rows * dst_row];
    let workers = worker_count(rows);
    let per = rows.div_ceil(workers);
    let results: Vec<Result<(), G256Error>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for (w, chunk) in out.chunks_mut(per * dst_row).enumerate() {
            handles.push(s.spawn(move || {
                let mut nib = [0u16; 64];
                for (i, dst) in chunk.chunks_mut(dst_row).enumerate() {
                    let r = w * per + i;
                    let src = &raw[r * src_row..(r + 1) * src_row];
                    let (table, codes) = dst.split_at_mut(n_groups * 8);
                    for g in 0..n_groups {
                        let blk = &src[g * Q4K_BLOCK_BYTES..(g + 1) * Q4K_BLOCK_BYTES];
                        let info = q4_k_g256_block(blk)
                            .ok_or(G256Error::NotG256 { part: 0, block: r * n_groups + g })?;
                        table[g * 8..g * 8 + 4].copy_from_slice(&info.scale.to_le_bytes());
                        table[g * 8 + 4..g * 8 + 8].copy_from_slice(&info.offset().to_le_bytes());
                        block_nibbles(&blk[16..], &mut nib);
                        for (u, word) in nib.iter().enumerate() {
                            let at = g * 128 + u * 2;
                            codes[at..at + 2].copy_from_slice(&word.to_le_bytes());
                        }
                    }
                }
                Ok(())
            }));
        }
        handles.into_iter().map(|h| h.join().expect("embedding pack worker panicked")).collect()
    });
    for r in results {
        r?;
    }
    Ok(out)
}

/// Code of (`row`, `col`) in a tile matrix.
/// Interleaved u64 per (lane, step): low u32 = row `grp` (bytes 0..3 hold cols 0..3 in low nibbles
/// and cols 16..19 in high nibbles); high u32 = row `grp + 8` in the same byte-interleaved layout.
pub fn g256_tile_code(tiles: &[u8], cols: usize, row: usize, col: usize) -> u8 {
    let n_groups = cols / GROUP_COLS;
    let tile = &tiles[((row / TILE_ROWS) * n_groups + col / GROUP_COLS) * GLM_TILE_BYTES..];
    let rr = row % TILE_ROWS;
    let c = col % GROUP_COLS;
    let lane = (rr % 8) * 4 + (c % 16) / 4;
    let half = rr / 8;
    let h = (c % 32) / 16;
    let at = lane * 64 + (c / 32) * 8 + half * 4 + (c % 4);
    (tile[at] >> (4 * h)) & 15
}

/// `(scale, c)` of `row` and column group `group` in a tile matrix, `c = 8 * scale - offset`.
pub fn g256_tile_scale(tiles: &[u8], cols: usize, row: usize, group: usize) -> (f32, f32) {
    let n_groups = cols / GROUP_COLS;
    let tile = &tiles[((row / TILE_ROWS) * n_groups + group) * GLM_TILE_BYTES..];
    let rr = row % TILE_ROWS;
    let at = 2048 + (rr % 8) * 16 + (rr / 8) * 8;
    (
        f32::from_le_bytes(tile[at..at + 4].try_into().unwrap()),
        f32::from_le_bytes(tile[at + 4..at + 8].try_into().unwrap()),
    )
}

/// One row of an embedding-layout table, dequantized as the kernel does (`scale * q - offset`).
pub fn g256_embedding_row(table: &[u8], cols: usize, row: usize, out: &mut [f32]) {
    let n_groups = cols / GROUP_COLS;
    let dst_row = g256_embedding_row_bytes(cols);
    let src = &table[row * dst_row..(row + 1) * dst_row];
    let (params, codes) = src.split_at(n_groups * 8);
    for (e, o) in out.iter_mut().enumerate().take(cols) {
        let g = e / GROUP_COLS;
        let scale = f32::from_le_bytes(params[g * 8..g * 8 + 4].try_into().unwrap());
        let offset = f32::from_le_bytes(params[g * 8 + 4..g * 8 + 8].try_into().unwrap());
        let q = (codes[e / 2] >> (4 * (e % 2))) & 15;
        *o = scale * q as f32 - offset;
    }
}

/// `W . codes * act_scale` with the arithmetic of `glm_gemm_kernel`: exact integer sums per 256
/// columns, one fused multiply-add pair per group, `split` partial sums over runs of column
/// groups that are scaled and then added in order.
pub fn g256_matvec_ref(
    tiles: &[u8],
    rows: usize,
    cols: usize,
    codes: &[i32],
    act_scale: f32,
    split: usize,
) -> Vec<f32> {
    assert_eq!(codes.len(), cols);
    let n_groups = cols / GROUP_COLS;
    let split = split.clamp(1, n_groups);
    let sums: Vec<i32> = codes.chunks(GROUP_COLS).map(|c| c.iter().sum()).collect();
    let mut out = vec![0.0f32; rows];
    for (row, o) in out.iter_mut().enumerate() {
        let mut total = 0.0f32;
        for seg in 0..split {
            let g0 = seg * n_groups / split;
            let g1 = (seg + 1) * n_groups / split;
            let mut acc = 0.0f32;
            for g in g0..g1 {
                let mut dot = 0i32;
                for (k, &a) in codes[g * GROUP_COLS..(g + 1) * GROUP_COLS].iter().enumerate() {
                    dot += g256_tile_code(tiles, cols, row, g * GROUP_COLS + k) as i32 * a;
                }
                let (scale, c) = g256_tile_scale(tiles, cols, row, g);
                let s = sums[g];
                acc = scale.mul_add((dot - 8 * s) as f32, c.mul_add(s as f32, acc));
            }
            let part = acc * act_scale;
            total = if seg == 0 { part } else { total + part };
        }
        *o = total;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use loopy_gguf::{dequantize_row, q4_k_block_codes, quantize_row_q4_k_g256, GgmlType};

    fn lcg(state: &mut u64) -> f32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn random_matrix(rows: usize, cols: usize, seed: u64) -> (Vec<u8>, Vec<f32>) {
        let mut st = seed;
        let mut raw = Vec::new();
        let mut deq = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let row: Vec<f32> = (0..cols).map(|_| lcg(&mut st) * 0.07 + 0.01).collect();
            let m = [1u8, 9, 21, 63][r % 4];
            let q = quantize_row_q4_k_g256(&row, m).unwrap();
            dequantize_row(GgmlType::Q4_K, &q, &mut deq[r * cols..(r + 1) * cols]).unwrap();
            raw.extend_from_slice(&q);
        }
        (raw, deq)
    }

    #[test]
    fn tiles_hold_every_code_and_scale() {
        let (rows, cols) = (32usize, 768usize);
        let (raw, _) = random_matrix(rows, cols, 7);
        // Two stacked parts must give the same tiles as one matrix.
        let cut = 16 * (cols / 256) * Q4K_BLOCK_BYTES;
        let whole = pack_g256_tiles(&[G256Part { raw: &raw, rows }], cols).unwrap();
        let parts = pack_g256_tiles(
            &[G256Part { raw: &raw[..cut], rows: 16 }, G256Part { raw: &raw[cut..], rows: 16 }],
            cols,
        )
        .unwrap();
        assert_eq!(whole, parts);
        assert_eq!(whole.len(), g256_tiles_len(rows, cols));

        let mut codes = [0u8; 256];
        for r in 0..rows {
            for g in 0..cols / 256 {
                let blk = &raw[(r * (cols / 256) + g) * 144..][..144];
                q4_k_block_codes(blk, &mut codes);
                let info = q4_k_g256_block(blk).unwrap();
                for (k, &q) in codes.iter().enumerate() {
                    assert_eq!(g256_tile_code(&whole, cols, r, g * 256 + k), q, "row {r} col {}", g * 256 + k);
                }
                let (scale, c) = g256_tile_scale(&whole, cols, r, g);
                assert_eq!(scale.to_bits(), info.scale.to_bits());
                assert_eq!(c.to_bits(), (8.0f32 * info.scale - info.offset()).to_bits());
            }
        }
    }

    #[test]
    fn tile_nibble_order_matches_the_documented_operand_order() {
        // Interleaved u64 of (lane, step): low u32 = row `lane/4`, high u32 = row `lane/4 + 8`.
        // Mask/shift unpack `lo & 0x0F0F0F0F`, `hi & 0x0F0F0F0F`, `(lo>>4) & 0x0F0F0F0F`,
        // `(hi>>4) & 0x0F0F0F0F` directly yields the 4 MMA A-operand registers av[0..4].
        let (rows, cols) = (16usize, 256usize);
        let (raw, _) = random_matrix(rows, cols, 11);
        let tiles = pack_g256_tiles(&[G256Part { raw: &raw, rows }], cols).unwrap();
        let mut codes = [0u8; 256];
        for lane in 0..32 {
            for step in 0..8 {
                let at = lane * 64 + step * 8;
                let lo = u32::from_le_bytes(tiles[at..at + 4].try_into().unwrap());
                let hi = u32::from_le_bytes(tiles[at + 4..at + 8].try_into().unwrap());
                let av = [
                    lo & 0x0F0F_0F0F,
                    hi & 0x0F0F_0F0F,
                    (lo >> 4) & 0x0F0F_0F0F,
                    (hi >> 4) & 0x0F0F_0F0F,
                ];
                for n in 0..16 {
                    let row = lane / 4 + 8 * ((n / 4) & 1);
                    let col = 32 * step + 16 * (n / 8) + 4 * (lane % 4) + (n % 4);
                    q4_k_block_codes(&raw[row * 144..(row + 1) * 144], &mut codes);
                    let got = ((av[n / 4] >> (8 * (n % 4))) & 0xFF) as u8;
                    assert_eq!(got, codes[col], "lane {lane} step {step} n {n}");
                }
            }
        }
    }

    #[test]
    fn embedding_rows_dequantize_bit_exactly() {
        let (rows, cols) = (9usize, 512usize);
        let (raw, deq) = random_matrix(rows, cols, 3);
        let table = pack_g256_embedding(&raw, rows, cols).unwrap();
        assert_eq!(table.len(), rows * g256_embedding_row_bytes(cols));
        let mut row = vec![0.0f32; cols];
        for r in 0..rows {
            g256_embedding_row(&table, cols, r, &mut row);
            for c in 0..cols {
                assert_eq!(row[c].to_bits(), deq[r * cols + c].to_bits(), "row {r} col {c}");
            }
        }
    }

    #[test]
    fn integer_matvec_matches_the_float_form() {
        let (rows, cols) = (48usize, 1024usize);
        let (raw, deq) = random_matrix(rows, cols, 5);
        let tiles = pack_g256_tiles(&[G256Part { raw: &raw, rows }], cols).unwrap();
        let mut st = 99u64;
        for (lim, act_scale) in [(127i32, 0.0123f32), (32639, 4.1e-5)] {
            let codes: Vec<i32> = (0..cols).map(|_| (lcg(&mut st) * lim as f32).round() as i32).collect();
            for split in [1usize, 2, 4] {
                let got = g256_matvec_ref(&tiles, rows, cols, &codes, act_scale, split);
                for r in 0..rows {
                    let mut want = 0.0f64;
                    let mut mag = 0.0f64;
                    for k in 0..cols {
                        let term = deq[r * cols + k] as f64 * (codes[k] as f64 * act_scale as f64);
                        want += term;
                        mag += term.abs();
                    }
                    assert!(
                        (got[r] as f64 - want).abs() <= 2e-5 * mag + 1e-6,
                        "lim {lim} split {split} row {r}: {} vs {want}",
                        got[r]
                    );
                }
            }
        }
    }

    #[test]
    fn rejects_bad_shapes_and_other_q4k() {
        let (raw, _) = random_matrix(16, 256, 1);
        assert!(matches!(
            pack_g256_tiles(&[G256Part { raw: &raw[..8 * 144], rows: 8 }], 256),
            Err(G256Error::BadShape { .. })
        ));
        assert!(matches!(
            pack_g256_tiles(&[G256Part { raw: &raw[..100], rows: 16 }], 256),
            Err(G256Error::BadLength { .. })
        ));
        // A sub-block scale other than 1.
        let mut bad = raw.clone();
        bad[5 * 144 + 4] = (bad[5 * 144 + 4] & 0xC0) | 2;
        assert_eq!(
            pack_g256_tiles(&[G256Part { raw: &bad, rows: 16 }], 256),
            Err(G256Error::NotG256 { part: 0, block: 5 })
        );
        assert_eq!(pack_g256_embedding(&bad, 16, 256), Err(G256Error::NotG256 { part: 0, block: 5 }));
    }
}
