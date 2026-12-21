//! Rust side of the Muse Glimmer engine ABI (`kernels/glimmer_api.h`). The structs mirror the
//! header field for field. Weights are uploaded in the layouts of [`crate::glimmer_layout`].

use crate::error::{CudaError, Result};
use crate::ffi::check_cuda;

pub const GLM_MAX_TOK: usize = 2048;
/// Tokens of a tree pass, the root included (`GLM_MAX_TREE`).
pub const GLM_MAX_TREE: usize = 64;
/// Tokens on a root path of a tree pass, the root included (`GLM_TREE_DEPTH`).
pub const GLM_TREE_DEPTH: usize = 32;
/// Max concurrent sequences in a multi-user batched context (`GLM_MAX_BATCH`).
pub const GLM_MAX_BATCH: usize = 64;
pub const GLM_MAX_TAPS: usize = 8;
pub const GLM_MAX_SPLIT: usize = 8;
pub const GLM_MAX_TOPK: usize = 16;
pub const GLM_MAX_BLOCK: usize = 16;

pub const GLM_MAT_QKVG: u32 = 0;
pub const GLM_MAT_O: u32 = 1;
pub const GLM_MAT_GU: u32 = 2;
pub const GLM_MAT_DOWN: u32 = 3;
pub const GLM_MAT_HEAD: u32 = 4;

pub const GLM_VEC_ATTN_NORM: u32 = 0;
pub const GLM_VEC_POST_ATTN: u32 = 1;
pub const GLM_VEC_FFN_NORM: u32 = 2;
pub const GLM_VEC_POST_FFN: u32 = 3;
pub const GLM_VEC_Q_NORM: u32 = 4;
pub const GLM_VEC_K_NORM: u32 = 5;
pub const GLM_VEC_OUT_NORM: u32 = 6;

pub const GLM_FLAG_GRAPH: u32 = 1;
pub const GLM_FLAG_PDL: u32 = 2;

pub const GLM_DFL_MAT_FC: u32 = 0;
pub const GLM_DFL_MAT_KV_ALL: u32 = 1;
pub const GLM_DFL_MAT_QKV: u32 = 2;
pub const GLM_DFL_MAT_O: u32 = 3;
pub const GLM_DFL_MAT_GU: u32 = 4;
pub const GLM_DFL_MAT_DOWN: u32 = 5;

pub const GLM_DFL_F32_ATTN_NORM: u32 = 0;
pub const GLM_DFL_F32_FFN_NORM: u32 = 1;
pub const GLM_DFL_F32_Q_NORM: u32 = 2;
pub const GLM_DFL_F32_K_NORM: u32 = 3;
pub const GLM_DFL_F32_ATTN_CONV_BASE: u32 = 4;
pub const GLM_DFL_F32_FFN_CONV_BASE: u32 = 5;
pub const GLM_DFL_F32_ENC_NORM: u32 = 6;
pub const GLM_DFL_F32_OUT_NORM: u32 = 7;

pub const GLM_DFL_BF16_SEL_PREV: u32 = 0;
pub const GLM_DFL_BF16_SEL_NEXT: u32 = 1;
pub const GLM_DFL_BF16_SEL_HIDDEN: u32 = 2;
pub const GLM_DFL_BF16_ATTN_CONV_PROJ: u32 = 3;
pub const GLM_DFL_BF16_FFN_CONV_PROJ: u32 = 4;

/// LM head work of a forward pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum GlmHead {
    /// No LM head (prefill passes that are not the last).
    None = 0,
    /// Greedy token after every pass token.
    All = 1,
    /// Greedy token after the last pass token.
    Last = 2,
    /// Run prefill kernels and score every position.
    Score = 3,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmDesc {
    pub n_layers: u32,
    pub d: u32,
    pub ff: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub vocab: u32,
    pub window: u32,
    pub kv_cap: u32,
    pub max_tok: u32,
    pub act16: u32,
    pub n_taps: u32,
    pub tap_layers: [u32; GLM_MAX_TAPS],
    pub split: [u32; 5],
    pub flags: u32,
    pub eps: f32,
    pub post_eps: f32,
    pub rope_theta: f32,
    pub logit_scale: f32,
    pub softcap: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GlmDflDesc {
    pub n_layers: u32,
    pub d: u32,
    pub ff: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub block_size: u32,
    pub conv_kernel: u32,
    pub conv_group: u32,
    pub rank: u32,
    pub top_k: u32,
    pub n_taps: u32,
    pub window: u32,
    pub ctx_cap: u32,
    pub act16: u32,
    pub mask_token: u32,
    pub softcap_post: u32,
    pub split: [u32; 6],
    pub eps: f32,
    pub rope_theta: f32,
    pub logit_scale: f32,
    pub softcap: f32,
}

extern "C" {
    #[allow(dead_code)]
    fn loopy_glm_create(desc: *const GlmDesc, layer_is_swa: *const u8, out_handle: *mut u64) -> i32;
    fn loopy_glm_create_batch(
        desc: *const GlmDesc,
        layer_is_swa: *const u8,
        max_batch: u32,
        out_handle: *mut u64,
    ) -> i32;
    fn loopy_glm_destroy(handle: u64);
    fn loopy_glm_set_embd(handle: u64, rows: *const u8, n_bytes: u64) -> i32;
    fn loopy_glm_set_matrix(
        handle: u64,
        layer: u32,
        slot: u32,
        tiles: *const u8,
        n_bytes: u64,
        n_rows: u32,
        n_cols: u32,
    ) -> i32;
    fn loopy_glm_set_vector(handle: u64, layer: u32, slot: u32, values: *const f32, n: u32) -> i32;
    fn loopy_glm_finalize(handle: u64) -> i32;
    fn loopy_glm_seq_len(handle: u64, out: *mut u32) -> i32;
    fn loopy_glm_seq_len_slot(handle: u64, slot: u32, out: *mut u32) -> i32;
    fn loopy_glm_prefix_page(handle: u64, drafter: u64, pos: u32, data: *mut u16, elements: u64, restore: u32) -> i32;
    fn loopy_glm_truncate(handle: u64, len: u32) -> i32;
    fn loopy_glm_truncate_slot(handle: u64, slot: u32, len: u32) -> i32;
    #[allow(dead_code)]
    fn loopy_glm_forward(
        handle: u64,
        tokens: *const u32,
        n: u32,
        head_mode: u32,
        out_tok: *mut u32,
        out_val: *mut f32,
    ) -> i32;
    fn loopy_glm_forward_slot(
        handle: u64,
        slot: u32,
        tokens: *const u32,
        n: u32,
        head_mode: u32,
        out_tok: *mut u32,
        out_val: *mut f32,
    ) -> i32;
    fn loopy_glm_forward_batch(
        handle: u64,
        slots: *const u32,
        tokens: *const u32,
        n: u32,
        out_tok: *mut u32,
        out_val: *mut f32,
    ) -> i32;
    fn loopy_glm_forward_tree(
        handle: u64,
        tokens: *const u32,
        parent: *const u8,
        n: u32,
        out_tok: *mut u32,
        out_val: *mut f32,
    ) -> i32;
    fn loopy_glm_tree_commit(handle: u64, keep: *const u32, n_keep: u32) -> i32;
    fn loopy_glm_read(handle: u64, what: u32, tok: u32, out: *mut f32, n: u32) -> i32;
    fn loopy_glm_device_bytes(handle: u64, out: *mut u64) -> i32;

    fn loopy_glm_dfl_create(target: u64, desc: *const GlmDflDesc, out_handle: *mut u64) -> i32;
    fn loopy_glm_dfl_destroy(handle: u64);
    fn loopy_glm_dfl_set_matrix(
        handle: u64,
        layer: u32,
        slot: u32,
        tiles: *const u8,
        n_bytes: u64,
        n_rows: u32,
        n_cols: u32,
    ) -> i32;
    fn loopy_glm_dfl_set_f32(handle: u64, layer: u32, slot: u32, values: *const f32, n: u64) -> i32;
    fn loopy_glm_dfl_set_bf16(handle: u64, layer: u32, slot: u32, values: *const u16, n: u64) -> i32;
    fn loopy_glm_dfl_finalize(handle: u64) -> i32;
    fn loopy_glm_dfl_ctx_len(handle: u64, out: *mut u32) -> i32;
    fn loopy_glm_dfl_truncate(handle: u64, len: u32) -> i32;
    fn loopy_glm_dfl_prompt(handle: u64, tokens: *const u32, n: u32) -> i32;
    fn loopy_glm_dfl_inject(handle: u64, n: u32) -> i32;
    fn loopy_glm_dfl_lattice(handle: u64, cand: *mut u32, scores: *mut f32, n_slots: u32) -> i32;
    fn loopy_glm_dfl_last_lse(handle: u64, out: *mut f32, n_slots: u32) -> i32;
    fn loopy_glm_dfl_chain(
        handle: u64,
        anchor: u32,
        n_block: u32,
        p_min: f32,
        out_tok: *mut u32,
        out_conf: *mut f32,
        n_out: *mut u32,
    ) -> i32;
    fn loopy_glm_dfl_draft(
        handle: u64,
        anchor: u32,
        n_block: u32,
        p_min: f32,
        out_tok: *mut u32,
        out_conf: *mut f32,
        n_out: *mut u32,
    ) -> i32;
    fn loopy_glm_dfl_draft_prefix(
        handle: u64,
        prefix: *const u32,
        n_prefix: u32,
        n_block: u32,
        p_min: f32,
        out_tok: *mut u32,
        out_conf: *mut f32,
        n_out: *mut u32,
    ) -> i32;
    fn loopy_glm_dfl_read(handle: u64, what: u32, tok: u32, out: *mut f32, n: u32) -> i32;
    fn loopy_glm_dfl_device_bytes(handle: u64, out: *mut u64) -> i32;
}

fn check(what: &str, err: i32) -> Result<()> {
    check_cuda(err).map_err(|e| match e {
        CudaError::Runtime { code, message } => CudaError::Runtime { code, message: format!("{what}: {message}") },
        other => other,
    })
}

/// Device context of the target model: weights, KV caches, activation buffers and pass graphs.
#[derive(Debug)]
pub struct GlmContext {
    handle: u64,
    desc: GlmDesc,
    max_batch: usize,
}

// The context is only used from one thread at a time; the handle itself may move.
unsafe impl Send for GlmContext {}

impl GlmContext {
    pub fn new(desc: &GlmDesc, layer_is_swa: &[bool]) -> Result<Self> {
        Self::new_batch(desc, layer_is_swa, 1)
    }

    pub fn new_batch(desc: &GlmDesc, layer_is_swa: &[bool], max_batch: usize) -> Result<Self> {
        if layer_is_swa.len() != desc.n_layers as usize {
            return Err(CudaError::InvalidArgument("one sliding-window flag per layer is required".into()));
        }
        if max_batch == 0 || max_batch > GLM_MAX_BATCH {
            return Err(CudaError::InvalidArgument(format!(
                "glimmer max_batch {max_batch} must be in 1..={GLM_MAX_BATCH}"
            )));
        }
        let flags: Vec<u8> = layer_is_swa.iter().map(|&b| b as u8).collect();
        let mut handle = 0u64;
        check("glimmer context", unsafe {
            loopy_glm_create_batch(desc, flags.as_ptr(), max_batch as u32, &mut handle)
        })?;
        Ok(Self { handle, desc: *desc, max_batch })
    }

    pub fn desc(&self) -> &GlmDesc {
        &self.desc
    }

    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    /// Transfer all K/V rows of a 64-token page, including the optional drafter.
    pub fn prefix_page(
        &mut self, drafter: Option<&mut GlmDrafter>, pos: u32, page: &mut Vec<u16>, restore: bool,
    ) -> Result<()> {
        let width = |n: u32, h: u32, d: u32| n as usize * h as usize * d as usize;
        let mut cols = width(self.desc.n_layers, self.desc.n_kv_heads, self.desc.head_dim);
        let handle = drafter.map_or(0, |f| {
            cols += width(f.desc.n_layers, f.desc.n_kv_heads, f.desc.head_dim);
            f.handle
        });
        if !restore {
            page.resize(2 * 64 * cols, 0);
        }
        check("glimmer prefix page", unsafe {
            loopy_glm_prefix_page(self.handle, handle, pos, page.as_mut_ptr(), page.len() as u64, u32::from(restore))
        })
    }

    pub fn raw(&self) -> u64 {
        self.handle
    }

    pub fn set_embd(&mut self, rows: &[u8]) -> Result<()> {
        check("glimmer embedding", unsafe { loopy_glm_set_embd(self.handle, rows.as_ptr(), rows.len() as u64) })
    }

    pub fn set_matrix(&mut self, layer: u32, slot: u32, tiles: &[u8], n_rows: u32, n_cols: u32) -> Result<()> {
        check("glimmer matrix", unsafe {
            loopy_glm_set_matrix(self.handle, layer, slot, tiles.as_ptr(), tiles.len() as u64, n_rows, n_cols)
        })
    }

    pub fn set_vector(&mut self, layer: u32, slot: u32, values: &[f32]) -> Result<()> {
        check("glimmer vector", unsafe {
            loopy_glm_set_vector(self.handle, layer, slot, values.as_ptr(), values.len() as u32)
        })
    }

    pub fn finalize(&mut self) -> Result<()> {
        check("glimmer finalize", unsafe { loopy_glm_finalize(self.handle) })
    }

    pub fn seq_len(&self) -> Result<u32> {
        let mut out = 0u32;
        check("glimmer seq_len", unsafe { loopy_glm_seq_len(self.handle, &mut out) })?;
        Ok(out)
    }

    pub fn seq_len_slot(&self, slot: usize) -> Result<u32> {
        let mut out = 0u32;
        check("glimmer seq_len_slot", unsafe {
            loopy_glm_seq_len_slot(self.handle, slot as u32, &mut out)
        })?;
        Ok(out)
    }

    /// Drops every position at or past `len`.
    pub fn truncate(&mut self, len: u32) -> Result<()> {
        check("glimmer truncate", unsafe { loopy_glm_truncate(self.handle, len) })
    }

    /// Drops every position at or past `len` in KV slot `slot`.
    pub fn truncate_slot(&mut self, slot: usize, len: u32) -> Result<()> {
        check("glimmer truncate_slot", unsafe {
            loopy_glm_truncate_slot(self.handle, slot as u32, len)
        })
    }

    /// Runs `tokens` at the next positions of KV slot 0.
    pub fn forward(&mut self, tokens: &[u32], head: GlmHead, out_tok: &mut [u32], out_val: &mut [f32]) -> Result<usize> {
        self.forward_slot(0, tokens, head, out_tok, out_val)
    }

    /// Runs `tokens` at the next positions of KV slot `slot`.
    pub fn forward_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        head: GlmHead,
        out_tok: &mut [u32],
        out_val: &mut [f32],
    ) -> Result<usize> {
        let n_out = match head {
            GlmHead::None => 0,
            GlmHead::All | GlmHead::Score => tokens.len(),
            GlmHead::Last => 1,
        };
        if slot >= self.max_batch
            || tokens.is_empty()
            || tokens.len() > self.desc.max_tok as usize
            || out_tok.len() < n_out
            || out_val.len() < n_out
        {
            return Err(CudaError::InvalidArgument(format!(
                "glimmer forward_slot({slot}/{}) of {} tokens (max {}) with {} output slots",
                self.max_batch,
                tokens.len(),
                self.desc.max_tok,
                out_tok.len().min(out_val.len())
            )));
        }
        check("glimmer forward_slot", unsafe {
            loopy_glm_forward_slot(
                self.handle,
                slot as u32,
                tokens.as_ptr(),
                tokens.len() as u32,
                head as u32,
                out_tok.as_mut_ptr(),
                out_val.as_mut_ptr(),
            )
        })?;
        Ok(n_out)
    }

    /// Runs 1 decode token per active sequence across `slots.len()` distinct KV slots in one pass.
    pub fn forward_batch(
        &mut self,
        slots: &[u32],
        tokens: &[u32],
        out_tok: &mut [u32],
        out_val: &mut [f32],
    ) -> Result<()> {
        let n = slots.len();
        if n == 0
            || n != tokens.len()
            || n > self.max_batch
            || n > GLM_MAX_BATCH
            || out_tok.len() < n
            || out_val.len() < n
        {
            return Err(CudaError::InvalidArgument(format!(
                "glimmer forward_batch of {n} slots (max {}) with {} tokens and {} output slots",
                self.max_batch,
                tokens.len(),
                out_tok.len().min(out_val.len())
            )));
        }
        check("glimmer forward_batch", unsafe {
            loopy_glm_forward_batch(
                self.handle,
                slots.as_ptr(),
                tokens.as_ptr(),
                n as u32,
                out_tok.as_mut_ptr(),
                out_val.as_mut_ptr(),
            )
        })
    }

    /// Runs a draft tree at the next positions without committing it: `tokens[0]` is the root
    /// and `parent[i] < i` the parent of token `i`. Every token attends to the committed
    /// positions and its own ancestors. Fills the greedy next token and logit of every token.
    pub fn forward_tree(&mut self, tokens: &[u32], parent: &[u8], out_tok: &mut [u32], out_val: &mut [f32]) -> Result<()> {
        let n = tokens.len();
        if n == 0 || n > GLM_MAX_TREE || parent.len() != n || out_tok.len() < n || out_val.len() < n {
            return Err(CudaError::InvalidArgument(format!(
                "glimmer tree pass of {n} tokens (max {GLM_MAX_TREE}) with {} parents and {} output slots",
                parent.len(),
                out_tok.len().min(out_val.len())
            )));
        }
        check("glimmer tree pass", unsafe {
            loopy_glm_forward_tree(
                self.handle,
                tokens.as_ptr(),
                parent.as_ptr(),
                n as u32,
                out_tok.as_mut_ptr(),
                out_val.as_mut_ptr(),
            )
        })
    }

    /// Commits a root path of the last tree pass (`keep[0] == 0`, each entry a child of the one
    /// before): its tokens become the next positions and their tap rows the first rows.
    pub fn tree_commit(&mut self, keep: &[u32]) -> Result<()> {
        check("glimmer tree commit", unsafe { loopy_glm_tree_commit(self.handle, keep.as_ptr(), keep.len() as u32) })
    }

    fn read(&self, what: u32, tok: u32, n: usize) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; n];
        check("glimmer read", unsafe { loopy_glm_read(self.handle, what, tok, out.as_mut_ptr(), n as u32) })?;
        Ok(out)
    }

    /// Logits of pass token `tok` of the last pass, after logit scale and soft cap. Needs a
    /// head column split of 1.
    pub fn logits(&self, tok: u32) -> Result<Vec<f32>> {
        let mut out = self.read(0, tok, self.desc.vocab as usize)?;
        let (scale, cap) = (self.desc.logit_scale, self.desc.softcap);
        for v in &mut out {
            let l = *v * scale;
            *v = if cap > 0.0 { cap * (l / cap).tanh() } else { l };
        }
        Ok(out)
    }

    /// Final normalized hidden state of pass token `tok` of the last pass.
    pub fn hidden(&self, tok: u32) -> Result<Vec<f32>> {
        self.read(1, tok, self.desc.d as usize)
    }

    /// Tap row (`n_taps * d` values) of pass token `tok` of the last pass.
    pub fn taps(&self, tok: u32) -> Result<Vec<f32>> {
        self.read(2, tok, (self.desc.n_taps * self.desc.d) as usize)
    }

    pub fn device_bytes(&self) -> Result<u64> {
        let mut out = 0u64;
        check("glimmer device_bytes", unsafe { loopy_glm_device_bytes(self.handle, &mut out) })?;
        Ok(out)
    }
}

impl Drop for GlmContext {
    fn drop(&mut self) {
        unsafe { loopy_glm_destroy(self.handle) };
    }
}

/// Device context of a DFlash-2 drafter. It uses the target's embeddings, LM head, tap buffer
/// and stream, so it must be dropped before the [`GlmContext`] it was created from.
#[derive(Debug)]
pub struct GlmDrafter {
    handle: u64,
    desc: GlmDflDesc,
}

unsafe impl Send for GlmDrafter {}

impl GlmDrafter {
    pub fn new(target: &GlmContext, desc: &GlmDflDesc) -> Result<Self> {
        let mut handle = 0u64;
        check("glimmer drafter", unsafe { loopy_glm_dfl_create(target.handle, desc, &mut handle) })?;
        Ok(Self { handle, desc: *desc })
    }

    pub fn desc(&self) -> &GlmDflDesc {
        &self.desc
    }

    pub fn set_matrix(&mut self, layer: u32, slot: u32, tiles: &[u8], n_rows: u32, n_cols: u32) -> Result<()> {
        check("drafter matrix", unsafe {
            loopy_glm_dfl_set_matrix(self.handle, layer, slot, tiles.as_ptr(), tiles.len() as u64, n_rows, n_cols)
        })
    }

    pub fn set_f32(&mut self, layer: u32, slot: u32, values: &[f32]) -> Result<()> {
        check("drafter f32 tensor", unsafe {
            loopy_glm_dfl_set_f32(self.handle, layer, slot, values.as_ptr(), values.len() as u64)
        })
    }

    pub fn set_bf16(&mut self, layer: u32, slot: u32, values: &[u16]) -> Result<()> {
        check("drafter bf16 tensor", unsafe {
            loopy_glm_dfl_set_bf16(self.handle, layer, slot, values.as_ptr(), values.len() as u64)
        })
    }

    pub fn finalize(&mut self) -> Result<()> {
        check("drafter finalize", unsafe { loopy_glm_dfl_finalize(self.handle) })
    }

    pub fn ctx_len(&self) -> Result<u32> {
        let mut out = 0u32;
        check("drafter ctx_len", unsafe { loopy_glm_dfl_ctx_len(self.handle, &mut out) })?;
        Ok(out)
    }

    pub fn truncate(&mut self, len: u32) -> Result<()> {
        check("drafter truncate", unsafe { loopy_glm_dfl_truncate(self.handle, len) })
    }

    /// Update the optional prompt portion of the draft head.
    pub fn set_prompt(&mut self, tokens: &[u32]) -> Result<()> {
        check("drafter prompt", unsafe { loopy_glm_dfl_prompt(self.handle, tokens.as_ptr(), tokens.len() as u32) })
    }

    /// Adds the context of the first `n` tokens of the target's last pass.
    pub fn inject(&mut self, n: u32) -> Result<()> {
        check("drafter inject", unsafe { loopy_glm_dfl_inject(self.handle, n) })
    }

    /// Drafts up to `n_block - 1` tokens after `anchor`. Returns how many were written.
    pub fn draft(&mut self, anchor: u32, n_block: u32, p_min: f32, out_tok: &mut [u32], out_conf: &mut [f32]) -> Result<usize> {
        let want = n_block.saturating_sub(1) as usize;
        if n_block < 2 || out_tok.len() < want || out_conf.len() < want {
            return Err(CudaError::InvalidArgument(format!("drafter block of {n_block} with {} output slots", out_tok.len())));
        }
        let mut n_out = 0u32;
        check("drafter draft", unsafe {
            loopy_glm_dfl_draft(
                self.handle,
                anchor,
                n_block,
                p_min,
                out_tok.as_mut_ptr(),
                out_conf.as_mut_ptr(),
                &mut n_out,
            )
        })?;
        Ok(n_out as usize)
    }

    /// Drafts up to `n_block - prefix.len()` tokens conditioned on `prefix` (`[anchor, ...]`
    /// followed by `n_block - prefix.len()` mask slots) at the current context position without
    /// advancing committed context. Selector slot `prefix.len() - 1` is conditioned directly on
    /// `prefix.last()`; subsequent `lattice()` / `last_lse_15()` expose all `n_block - 1` slots.
    pub fn draft_prefix(
        &mut self,
        prefix: &[u32],
        n_block: u32,
        p_min: f32,
        out_tok: &mut [u32],
        out_conf: &mut [f32],
    ) -> Result<usize> {
        let n_prefix = prefix.len();
        let want = (n_block as usize).saturating_sub(n_prefix);
        if n_prefix == 0 || want == 0 || out_tok.len() < want || out_conf.len() < want {
            return Err(CudaError::InvalidArgument(format!(
                "drafter prefix len {n_prefix} in block of {n_block} with {} output slots",
                out_tok.len()
            )));
        }
        let mut n_out = 0u32;
        check("drafter draft_prefix", unsafe {
            loopy_glm_dfl_draft_prefix(
                self.handle,
                prefix.as_ptr(),
                n_prefix as u32,
                n_block,
                p_min,
                out_tok.as_mut_ptr(),
                out_conf.as_mut_ptr(),
                &mut n_out,
            )
        })?;
        Ok(n_out as usize)
    }

    pub fn chain(
        &mut self,
        anchor: u32,
        n_block: u32,
        p_min: f32,
        out_tok: &mut [u32],
        out_conf: &mut [f32],
    ) -> Result<usize> {
        let want = n_block.saturating_sub(1) as usize;
        if n_block < 2 || out_tok.len() < want || out_conf.len() < want {
            return Err(CudaError::InvalidArgument(format!(
                "drafter block of {n_block} with {} output slots",
                out_tok.len()
            )));
        }
        let mut n_out = 0u32;
        check("drafter draft", unsafe {
            loopy_glm_dfl_chain(
                self.handle,
                anchor,
                n_block,
                p_min,
                out_tok.as_mut_ptr(),
                out_conf.as_mut_ptr(),
                &mut n_out,
            )
        })?;
        Ok(n_out as usize)
    }

    fn read(&self, what: u32, tok: u32, n: usize) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; n];
        check("drafter read", unsafe { loopy_glm_dfl_read(self.handle, what, tok, out.as_mut_ptr(), n as u32) })?;
        Ok(out)
    }

    /// Final normalized hidden state of block slot `slot` of the last draft.
    pub fn hidden(&self, slot: u32) -> Result<Vec<f32>> {
        self.read(0, slot, self.desc.d as usize)
    }

    /// Candidate token ids of block slot `slot` (1 or later) of the last draft, best first.
    pub fn candidates(&self, slot: u32) -> Result<Vec<u32>> {
        Ok(self.read(1, slot, self.desc.top_k as usize)?.into_iter().map(|v| v as u32).collect())
    }

    /// Candidates and selector scores of the first `n_slots` slots after the anchor of the last
    /// draft, from the host copy the draft left: `cand[slot * top_k + i]` and
    /// `scores[slot * top_k * top_k + i + top_k * j]` for candidate `i` after candidate `j` of
    /// the slot before (slot 0 follows the anchor, whatever `j`).
    pub fn lattice(&self, n_slots: usize, cand: &mut Vec<u32>, scores: &mut Vec<f32>) -> Result<()> {
        let k = self.desc.top_k as usize;
        cand.resize(n_slots * k, 0);
        scores.resize(n_slots * k * k, 0.0);
        check("drafter lattice", unsafe {
            loopy_glm_dfl_lattice(self.handle, cand.as_mut_ptr(), scores.as_mut_ptr(), n_slots as u32)
        })
    }

    /// Per-slot log-sum-exp over the top-M refined logits of the last draft (in final
    /// scaled/softcapped logit space, from the host copy left by the draft). Returns `Ok(true)`
    /// when all `n_slots` entries are finite (2-stage head active), or `Ok(false)` if any entry
    /// is non-finite (e.g. 2-stage head disabled).
    pub fn last_lse(&self, n_slots: usize, out: &mut [f32]) -> Result<bool> {
        if out.len() < n_slots {
            return Err(CudaError::InvalidArgument(format!(
                "drafter last_lse of {n_slots} slots with {} output slots",
                out.len()
            )));
        }
        check("drafter last_lse", unsafe {
            loopy_glm_dfl_last_lse(self.handle, out.as_mut_ptr(), n_slots as u32)
        })?;
        Ok(out[..n_slots].iter().all(|v| v.is_finite()))
    }

    /// Convenience wrapper returning `[f32; 15]` when the last draft produced finite `lse_topM`
    /// values (pads unused slots beyond `n_slots` with `0.0`).
    pub fn last_lse_15(&self, n_slots: usize) -> Result<Option<[f32; GLM_MAX_BLOCK - 1]>> {
        let mut buf = [0.0f32; GLM_MAX_BLOCK - 1];
        let n = n_slots.min(GLM_MAX_BLOCK - 1);
        if n == 0 {
            return Ok(None);
        }
        if self.last_lse(n, &mut buf[..n])? {
            Ok(Some(buf))
        } else {
            Ok(None)
        }
    }

    /// Selector scores of block slot `slot` (1 or later): `[candidate + top_k * predecessor]`.
    pub fn scores(&self, slot: u32) -> Result<Vec<f32>> {
        self.read(2, slot, (self.desc.top_k * self.desc.top_k) as usize)
    }

    pub fn device_bytes(&self) -> Result<u64> {
        let mut out = 0u64;
        check("drafter device_bytes", unsafe { loopy_glm_dfl_device_bytes(self.handle, &mut out) })?;
        Ok(out)
    }
}

impl Drop for GlmDrafter {
    fn drop(&mut self) {
        unsafe { loopy_glm_dfl_destroy(self.handle) };
    }
}
