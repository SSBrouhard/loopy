// C ABI of the Muse Glimmer CUDA engine (glimmer.cu). Mirrored in crates/loopy-cuda/src/glimmer.rs.
//
// Unlike the Inkling 2 kernels, the engine owns its device memory and launch sequence: the
// caller creates a context, uploads weights already packed in the device layouts below, and then
// calls whole passes (forward, inject, draft). Every function returns a cudaError_t cast to
// int32_t (0 = success). Invalid arguments return cudaErrorInvalidValue (1).
//
// Weight layout "G256" (crates/loopy-cuda/src/glimmer_layout.rs is the host mirror):
//   A matrix with R rows (multiple of 16) and K columns (multiple of 256) whose weights are
//   w = scale * q - offset with a 4-bit q and one (scale, offset) per row and 256 columns. It is
//   cut into tiles of 16 rows by 256 columns, row tiles outermost. One tile is GLM_TILE_BYTES:
//     [32 lanes][8 steps] u64   the codes in tensor-core operand order. Step s covers columns
//                               32 s .. 32 s + 31. In the u64 of lane L, nibble n (bits 4 n ..)
//                               is row (L / 4) + 8 * ((n / 4) & 1), column
//                               32 s + 16 * (n / 8) + 4 * (L % 4) + (n % 4).
//     [8][4] f32                for g = 0..7: scale and c of row g, scale and c of row g + 8,
//                               with c = 8 * scale - offset.
//   A product is then sum_groups scale * sum((q - 8) * a) + c * sum(a) over integer activation
//   codes a, which the kernels evaluate with integer tensor-core products.
//
// Embedding layout: per row, [K / 256][2] f32 (scale, offset) then K / 2 bytes of codes, element
// 2 b in the low nibble of byte b.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GLM_TILE_BYTES 2176u
#define GLM_MAX_TOK 2048u   // tokens per forward pass
#define GLM_MAX_TAPS 8u
#define GLM_MAX_SPLIT 8u
#define GLM_MAX_TOPK 16u
#define GLM_MAX_BLOCK 16u  // drafter block tokens
#define GLM_MAX_TREE 64u   // tokens of a tree pass, the anchor included
#define GLM_TREE_DEPTH 32u // tokens on a root path of a tree pass, the anchor included
#define GLM_MAX_BATCH 64u  // max concurrent sequences in a batched decode context

// Matrix slots of the target (loopy_glm_set_matrix).
#define GLM_MAT_QKVG 0u  // rows: attn_q, attn_k, attn_v, attn_gate. K = d
#define GLM_MAT_O 1u     // attn_output. K = n_heads * head_dim
#define GLM_MAT_GU 2u    // rows: ffn_gate, ffn_up. K = d
#define GLM_MAT_DOWN 3u  // ffn_down. K = ff
#define GLM_MAT_HEAD 4u  // output. K = d (layer ignored)

// Vector slots of the target (loopy_glm_set_vector).
#define GLM_VEC_ATTN_NORM 0u
#define GLM_VEC_POST_ATTN 1u
#define GLM_VEC_FFN_NORM 2u
#define GLM_VEC_POST_FFN 3u
#define GLM_VEC_Q_NORM 4u
#define GLM_VEC_K_NORM 5u
#define GLM_VEC_OUT_NORM 6u  // layer ignored

// LM head modes of loopy_glm_forward.
#define GLM_HEAD_SCORE 3u // prefill with all logits for teacher-forced evaluation
#define GLM_HEAD_NONE 0u
#define GLM_HEAD_ALL 1u   // greedy token after every pass token
#define GLM_HEAD_LAST 2u  // greedy token after the last pass token only, returned in slot 0

// loopy_glm_read selectors.
#define GLM_READ_LOGITS 0u  // raw LM head output row of pass token `tok` (before scale and cap)
#define GLM_READ_HIDDEN 1u  // final normalized hidden state of pass token `tok`
#define GLM_READ_TAPS 2u    // tap row of pass token `tok`: n_taps * d values

#define GLM_FLAG_GRAPH 1u  // replay passes from captured CUDA graphs
#define GLM_FLAG_PDL 2u    // programmatic dependent launch

typedef struct {
    uint32_t n_layers;
    uint32_t d;
    uint32_t ff;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t vocab;
    uint32_t window;     // sliding-window layers see keys at distance < window
    uint32_t kv_cap;     // positions per KV cache
    uint32_t max_tok;    // largest pass, at most GLM_MAX_TOK
    uint32_t act16;      // 0 = int8 activation codes, 1 = int16
    uint32_t n_taps;
    uint32_t tap_layers[GLM_MAX_TAPS]; // residual stream entering these layers (n_layers = final)
    uint32_t split[5];   // column splits per matrix slot, 0 = default
    uint32_t flags;
    float eps;
    float post_eps;
    float rope_theta;
    float logit_scale;
    float softcap;       // 0 = none
} GlmDesc;

// `layer_is_swa` has n_layers bytes.
int32_t loopy_glm_create(const GlmDesc* desc, const uint8_t* layer_is_swa, uint64_t* out_handle);
// Multi-user variant allocating `max_batch` independent KV cache slots (1..=GLM_MAX_BATCH).
int32_t loopy_glm_create_batch(
    const GlmDesc* desc, const uint8_t* layer_is_swa, uint32_t max_batch, uint64_t* out_handle);
void loopy_glm_destroy(uint64_t handle);
int32_t loopy_glm_set_embd(uint64_t handle, const uint8_t* rows, uint64_t n_bytes);
int32_t loopy_glm_set_matrix(
    uint64_t handle, uint32_t layer, uint32_t slot, const uint8_t* tiles, uint64_t n_bytes,
    uint32_t n_rows, uint32_t n_cols);
int32_t loopy_glm_set_vector(
    uint64_t handle, uint32_t layer, uint32_t slot, const float* values, uint32_t n);
// Checks that every weight is set and allocates the activation and KV buffers.
int32_t loopy_glm_finalize(uint64_t handle);
int32_t loopy_glm_seq_len(uint64_t handle, uint32_t* out);
int32_t loopy_glm_seq_len_slot(uint64_t handle, uint32_t slot, uint32_t* out);
// Drops every position at or past `len`.
// Save or append a complete 64-token prefix page (all target and optional drafter layers).
int32_t loopy_glm_prefix_page(uint64_t handle, uint64_t drafter, uint32_t pos,
                              uint16_t* data, uint64_t elements, uint32_t restore);
int32_t loopy_glm_truncate(uint64_t handle, uint32_t len);
int32_t loopy_glm_truncate_slot(uint64_t handle, uint32_t slot, uint32_t len);
// Runs `n` tokens at the next positions. out_tok / out_val receive `n` entries (HEAD_ALL) or one
// (HEAD_LAST): the greedy next token and its logit after scale and soft cap.
int32_t loopy_glm_forward(
    uint64_t handle, const uint32_t* tokens, uint32_t n, uint32_t head_mode, uint32_t* out_tok,
    float* out_val);
// Runs `n` tokens on KV cache slot `slot` (0..max_batch-1), e.g. for per-user prompt prefill.
int32_t loopy_glm_forward_slot(
    uint64_t handle, uint32_t slot, const uint32_t* tokens, uint32_t n, uint32_t head_mode,
    uint32_t* out_tok, float* out_val);
// Runs 1 decode token per active user across `n` distinct KV slots (1..=max_batch) in one pass.
// `slots[i]` selects the KV slot and advances its sequence length by 1; `out_tok[i]` and
// `out_val[i]` receive the greedy next token and logit for user `i`.
int32_t loopy_glm_forward_batch(
    uint64_t handle, const uint32_t* slots, const uint32_t* tokens, uint32_t n, uint32_t* out_tok,
    float* out_val);
// Runs a draft tree at the next positions: token 0 is the root, parent[i] < i names the parent
// of token i (parent[0] is ignored), and token i stands at position seq_len + depth(i). Every
// token attends to the committed positions and to its own ancestors. out_tok / out_val receive
// the greedy next token of every tree token. The pass commits nothing: seq_len stays put until
// loopy_glm_tree_commit.
int32_t loopy_glm_forward_tree(
    uint64_t handle, const uint32_t* tokens, const uint8_t* parent, uint32_t n, uint32_t* out_tok,
    float* out_val);
// Commits a root path of the last tree pass: keep[0] = 0 and keep[j] is a child of keep[j - 1].
// The n_keep tokens become the next positions, and their tap rows move to rows 0 .. n_keep - 1.
int32_t loopy_glm_tree_commit(uint64_t handle, const uint32_t* keep, uint32_t n_keep);
int32_t loopy_glm_read(uint64_t handle, uint32_t what, uint32_t tok, float* out, uint32_t n);
// Total device bytes held by the context.
int32_t loopy_glm_device_bytes(uint64_t handle, uint64_t* out);

// ---- DFlash-2 drafter ----

// Matrix slots of the drafter (loopy_glm_dfl_set_matrix), G256 layout.
#define GLM_DFL_MAT_FC 0u      // fc. K = n_taps * d (layer ignored)
#define GLM_DFL_MAT_KV_ALL 1u  // rows: attn_k, attn_v of layer 0, then of layer 1, ... K = d
#define GLM_DFL_MAT_QKV 2u     // rows: attn_q, attn_k, attn_v. K = d
#define GLM_DFL_MAT_O 3u
#define GLM_DFL_MAT_GU 4u
#define GLM_DFL_MAT_DOWN 5u

// f32 slots of the drafter (loopy_glm_dfl_set_f32).
#define GLM_DFL_F32_ATTN_NORM 0u
#define GLM_DFL_F32_FFN_NORM 1u
#define GLM_DFL_F32_Q_NORM 2u
#define GLM_DFL_F32_K_NORM 3u
#define GLM_DFL_F32_ATTN_CONV_BASE 4u  // [2][kernel][d]
#define GLM_DFL_F32_FFN_CONV_BASE 5u
#define GLM_DFL_F32_ENC_NORM 6u        // layer ignored from here on
#define GLM_DFL_F32_OUT_NORM 7u

// bf16 slots of the drafter (loopy_glm_dfl_set_bf16).
#define GLM_DFL_BF16_SEL_PREV 0u        // [vocab][rank] rows (layer ignored)
#define GLM_DFL_BF16_SEL_NEXT 1u        // [vocab][rank] rows (layer ignored)
#define GLM_DFL_BF16_SEL_HIDDEN 2u      // [rank][d] rows (layer ignored)
#define GLM_DFL_BF16_ATTN_CONV_PROJ 3u  // [2 * kernel * d / group][d] rows
#define GLM_DFL_BF16_FFN_CONV_PROJ 4u

#define GLM_DFL_READ_HIDDEN 0u  // final normalized hidden state of block slot `tok`
#define GLM_DFL_READ_CANDS 1u   // top_k candidate ids of block slot `tok`, as floats
#define GLM_DFL_READ_SCORES 2u  // top_k * top_k selector scores of block slot `tok`

typedef struct {
    uint32_t n_layers;
    uint32_t d;
    uint32_t ff;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t block_size;
    uint32_t conv_kernel;
    uint32_t conv_group;
    uint32_t rank;
    uint32_t top_k;
    uint32_t n_taps;      // must equal the target's
    uint32_t window;      // 0 = none
    uint32_t ctx_cap;     // context positions, block included
    uint32_t act16;
    uint32_t mask_token;
    uint32_t softcap_post;
    uint32_t split[6];
    float eps;
    float rope_theta;
    float logit_scale;    // 0 = none
    float softcap;        // 0 = none
} GlmDflDesc;

// The drafter shares the target's embeddings, LM head, tap buffer and stream.
int32_t loopy_glm_dfl_create(uint64_t target, const GlmDflDesc* desc, uint64_t* out_handle);
void loopy_glm_dfl_destroy(uint64_t handle);
int32_t loopy_glm_dfl_set_matrix(
    uint64_t handle, uint32_t layer, uint32_t slot, const uint8_t* tiles, uint64_t n_bytes,
    uint32_t n_rows, uint32_t n_cols);
int32_t loopy_glm_dfl_set_f32(
    uint64_t handle, uint32_t layer, uint32_t slot, const float* values, uint64_t n);
int32_t loopy_glm_dfl_set_bf16(
    uint64_t handle, uint32_t layer, uint32_t slot, const uint16_t* values, uint64_t n);
int32_t loopy_glm_dfl_finalize(uint64_t handle);
int32_t loopy_glm_dfl_ctx_len(uint64_t handle, uint32_t* out);
int32_t loopy_glm_dfl_truncate(uint64_t handle, uint32_t len);
// Refresh optional prompt-specific draft candidates on the target stream.
int32_t loopy_glm_dfl_prompt(uint64_t handle, const uint32_t* tokens, uint32_t n);
// Injects the context of the first `n` tokens of the target's last pass at the next positions.
int32_t loopy_glm_dfl_inject(uint64_t handle, uint32_t n);
// Runs the block [anchor, <mask> * (n_block - 1)] and walks the selector. Writes up to
// n_block - 1 tokens and their probabilities.
int32_t loopy_glm_dfl_draft(
    uint64_t handle, uint32_t anchor, uint32_t n_block, float p_min, uint32_t* out_tok,
    float* out_conf, uint32_t* n_out);
// Runs the block [prefix[0..n_prefix-1], <mask> * (n_block - n_prefix)] at current n_ctx without
// advancing committed context (n_prefix in [1, n_block - 1]). Selector slot (n_prefix - 1) is
// conditioned directly on prefix[n_prefix - 1]; walks slots (n_prefix - 1) .. (n_block - 2) and
// writes up to (n_block - n_prefix) tokens and probabilities into out_tok/out_conf.
int32_t loopy_glm_dfl_draft_prefix(
    uint64_t handle, const uint32_t* prefix, uint32_t n_prefix, uint32_t n_block, float p_min,
    uint32_t* out_tok, float* out_conf, uint32_t* n_out);
// Continue a complete draft by refreshing temporary KV rows from Block 1's normalized hidden
// states (via enc_norm + kv_all) and drafting a second block anchored at `anchor`. Does not
// advance committed context.
int32_t loopy_glm_dfl_chain(
    uint64_t handle, uint32_t anchor, uint32_t n_block, float p_min, uint32_t* out_tok,
    float* out_conf, uint32_t* n_out);
// Candidates and selector scores of the first n_slots slots of the last draft, without a device
// read: cand[slot * top_k + i] and scores[slot * top_k * top_k + i + top_k * j] for candidate i
// after candidate j of the slot before (j is ignored in slot 0).
int32_t loopy_glm_dfl_lattice(uint64_t handle, uint32_t* cand, float* scores, uint32_t n_slots);
// Per-slot log-sum-exp over the top-M refined logits of the last draft (in final scaled/softcapped
// logit space, from the host copy left by the draft; NaN if the 2-stage head is disabled).
// Writes n_slots floats (up to GLM_MAX_BLOCK - 1 = 15) into `out`.
int32_t loopy_glm_dfl_last_lse(uint64_t handle, float* out, uint32_t n_slots);
int32_t loopy_glm_dfl_read(uint64_t handle, uint32_t what, uint32_t tok, float* out, uint32_t n);
int32_t loopy_glm_dfl_device_bytes(uint64_t handle, uint64_t* out);

#ifdef __cplusplus
}
#endif
