// C ABI of the DSpark drafter kernels (inkling2_dspark.cu). Mirrored in
// crates/loopy-cuda/src/inkling2_dspark.rs.
//
// DSpark is the three-layer block drafter for Inkling 2 Mini. These kernels run its context
// injection (target taps to drafter K/V), the block forward and the shortlist Markov head. The
// math matches loopy_core::CpuDSparkDrafter. Every pointer is a device address passed as
// uint64_t, argument structs are copied by value at launch, and every function returns a
// cudaError_t cast to int32_t (0 = success).
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DS_MAX_TOK 16u     // block slots per draft, positions per injection launch
#define DS_MAX_FEATS 8u    // target taps
#define DS_MAX_SEGS 16u    // GEMV segments per launch, mix outputs per launch
#define DS_MAX_LAYERS 4u
#define DS_MAX_HEAD_DIM 256u
#define DS_MAX_RANK 512u   // Markov rank
#define DS_F_RNN_ROWS 32u  // ring of Markov context rows, row = position % DS_F_RNN_ROWS
#define DS_MARKOV_RPC 64u  // shortlist rows per Markov head CTA

// Weight formats. Q8_0 and F32 use the packed layouts of inkling2_api.h (INK2_FMT_Q8_0 = 1,
// INK2_FMT_F32 = 0), so the target's token_embd and output can be passed as they are.
//   F32    rows of n_cols floats.
//   Q8_0   qs: n_cols int8 per row. scales: n_cols / 32 f16 per row.
//   NVFP4  qs: n_cols / 2 bytes (v2 nibble order). scales: n_cols / 16 sanitized UE4M3 bytes.
//   BF16   qs: n_cols bf16 per row.
#define DS_FMT_F32 0u
#define DS_FMT_Q8_0 1u
#define DS_FMT_NVFP4 2u
#define DS_FMT_BF16 3u

typedef struct {
    uint64_t qs;
    uint64_t scales;
    uint32_t fmt;
    uint32_t n_rows;
    uint32_t n_cols;
    uint32_t pad;
} DsMat;

// Device-side drafter state. Kernels read positions and tokens from here, so captured graphs
// stay valid for every step.
typedef struct {
    uint32_t n_ctx;             // injected context positions, which is the anchor position
    uint32_t anchor;            // last committed token
    uint32_t prev;              // Markov input of the next slot
    uint32_t inj_pos0;          // first position of an injection launch
    uint32_t tok[DS_MAX_TOK];   // tok[i] is the draft of block slot i + 1
    float conf[DS_MAX_TOK];     // its softmax probability over the shortlist
    uint32_t n_short;           // live shortlist rows, at most the launch capacity
    uint32_t pad[3];
} DsStep;

// Block input. Slot 0 is rms(embd[anchor]) * gamma, slot j > 0 is mask row j - 1. Also zeroes
// the RNN state and sets prev = anchor.
typedef struct {
    uint64_t st;
    DsMat embd;         // target token_embd (Q8_0 or F32)
    uint64_t gamma;     // drafter token_embd_norm [d]
    uint64_t mask;      // mask_embd [n_mask][d] f32
    uint64_t out;       // [len][d]
    uint64_t state;     // [rank] RNN state, zeroed
    uint32_t len;       // block slots, anchor included
    uint32_t d;
    uint32_t rank;
    uint32_t pad;
    float eps;
    float emb_scale;    // 0 = none
} DsEmbedArgs;

// out = rms_norm(a + b) * gamma. b is optional. sum_out, when set, receives a + b and may
// alias a.
typedef struct {
    uint64_t a;
    uint64_t b;
    uint64_t sum_out;
    uint64_t gamma;
    uint64_t out;
    uint32_t n_tok;
    uint32_t d;
    float eps;
    uint32_t pad;
} DsNormArgs;

// One row range of a GEMV launch. glu = 1 computes silu(w x) * (w2 x) per row.
typedef struct {
    DsMat w;
    DsMat w2;
    uint64_t x;         // [n_tok][x_stride]
    uint64_t bias;      // optional [n_rows]
    uint64_t out;       // [n_tok][out_stride]
    uint32_t out_stride;
    uint32_t glu;
    uint32_t cta0;      // filled by the launcher
    uint32_t n_cta;     // filled by the launcher
} DsSeg;

typedef struct {
    DsSeg seg[DS_MAX_SEGS];
    uint32_t n_seg;
    uint32_t n_tok;
    uint32_t x_stride;
    uint32_t pad;
} DsGemvArgs;

// Block attention for one drafter layer. Grid (n_kv_heads, len). Q and K get per-head RMS
// norms and NEOX RoPE at n_ctx + slot. Every slot attends to all visible context keys and to
// all block keys. A sliding window hides context key p when n_ctx - p >= window.
typedef struct {
    uint64_t st;
    uint64_t q;         // [len][n_heads * head_dim] raw
    uint64_t k;         // [len][kv_dim] raw
    uint64_t v;         // [len][kv_dim]
    uint64_t q_norm;    // [head_dim]
    uint64_t k_norm;    // [head_dim]
    uint64_t ctx_k;     // f32 [cap][kv_dim], row = position, normed and rotated
    uint64_t ctx_v;     // f32 [cap][kv_dim]
    uint64_t scratch;   // f32 [len][n_heads][scratch_keys]
    uint64_t out;       // [len][n_heads * head_dim]
    uint32_t len;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t rope_dim;
    uint32_t window;    // 0 = full attention
    uint32_t scratch_keys;
    uint32_t pad;
    float eps;
    float scale;
    float theta;
    float pad2;
} DsAttnArgs;

// Context mix: out[o][t] = rms_norm(sum_i mix[o][i] * feats[i][t]) * gamma[o]. Grid (n_out,
// n_tok). One output per drafter layer plus one for the Markov context row.
typedef struct {
    uint64_t feats[DS_MAX_FEATS];  // [n_tok][d] each
    uint64_t mix[DS_MAX_SEGS];     // [n_feats]
    uint64_t gamma[DS_MAX_SEGS];   // [d]
    uint64_t out[DS_MAX_SEGS];     // [n_tok][d]
    uint32_t n_feats;
    uint32_t n_out;
    uint32_t n_tok;
    uint32_t d;
    float eps;
    uint32_t pad[3];
} DsMixArgs;

// Context store at positions inj_pos0 + t: K gets the per-head norm and RoPE, V is copied,
// the Markov context row goes to its ring. Grid (n_layers * n_kv_heads, n_tok).
typedef struct {
    uint64_t st;
    uint64_t k_raw[DS_MAX_LAYERS];   // [n_tok][kv_dim]
    uint64_t v_raw[DS_MAX_LAYERS];
    uint64_t k_norm[DS_MAX_LAYERS];  // [head_dim]
    uint64_t ctx_k[DS_MAX_LAYERS];   // [cap][kv_dim]
    uint64_t ctx_v[DS_MAX_LAYERS];
    uint64_t f_rnn_in;               // [n_tok][d]
    uint64_t f_rnn;                  // [DS_F_RNN_ROWS][d]
    uint32_t n_layers;
    uint32_t n_tok;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t rope_dim;
    uint32_t d;
    uint32_t cap;
    uint32_t pad;
    float eps;
    float theta;
    float pad2[2];
} DsStoreArgs;

// Base logits of the drafted slots over the shortlist: rows [0, n_base) of the target LM head,
// then the rows listed in ids. base[t][r] = out_w[row r] . x[1 + t]. n_short is the capacity
// and the row stride of base; DsStep.n_short says how many rows are live.
typedef struct {
    uint64_t st;
    DsMat out_w;
    uint64_t x;         // [n_tok + 1][d] block hidden, slot 0 is skipped
    uint64_t ids;       // u32 [n_short - n_base]
    uint64_t base;      // [n_tok][n_short]
    uint32_t n_base;
    uint32_t n_short;
    uint32_t n_tok;
    uint32_t d;
} DsBaseArgs;

// RNN head input projection for block slot `slot`:
// out = w [state, w1[prev], h[slot], f_rnn(n_ctx - 1)] + bias.
typedef struct {
    uint64_t st;
    DsMat w;            // [3 rank][2 rank + 2 d]
    uint64_t bias;      // [3 rank]
    DsMat w1;           // [vocab][rank]
    uint64_t state;     // [rank]
    uint64_t h;         // [len][d]
    uint64_t f_rnn;     // [DS_F_RNN_ROWS][d]
    uint64_t out;       // [3 rank]
    uint32_t slot;
    uint32_t rank;
    uint32_t d;
    uint32_t pad;
} DsJointArgs;

// Markov column over the shortlist: col = softcap(base + w2 tanh(m) + b2) with
// (g, c, m) = split(j). Each CTA writes (max, token, sum exp(col - max)) over its rows. CTA 0
// also advances the RNN state: s = tanh(c) + sigmoid(g) (s - tanh(c)).
typedef struct {
    uint64_t st;
    uint64_t j;         // [3 rank]
    uint64_t state;     // [rank]
    DsMat w2;           // [vocab][rank]
    uint64_t b2;        // optional [vocab]
    uint64_t base;      // [n_tok][n_short]
    uint64_t ids;       // u32 [n_short - n_base]
    uint64_t cols;      // optional debug [n_tok][n_short] final columns
    uint64_t part_val;  // [n_cta]
    uint64_t part_idx;  // [n_cta]
    uint64_t part_sum;  // [n_cta]
    uint32_t slot;      // block slot >= 1, base row slot - 1
    uint32_t rank;
    uint32_t n_base;
    uint32_t n_short;
    float softcap;      // 0 = none
    uint32_t pad;
} DsMarkovArgs;

// Merges the Markov head partials of slot `slot`: tok[slot - 1], conf[slot - 1] and prev.
// Ties go to the lower token id.
typedef struct {
    uint64_t st;
    uint64_t part_val;
    uint64_t part_idx;
    uint64_t part_sum;
    uint32_t n_part;
    uint32_t slot;
} DsArgmaxArgs;

// Raw GGML BF16 rows need no repack. Q8_0 uses loopy_cuda_ink2_repack_q8_0.
int32_t loopy_cuda_ds_embed(uint64_t stream, const DsEmbedArgs* args);
int32_t loopy_cuda_ds_norm(uint64_t stream, const DsNormArgs* args);
int32_t loopy_cuda_ds_norm_quant_f4(uint64_t stream, const DsNormArgs* args);
int32_t loopy_cuda_ds_gemv(uint64_t stream, const DsGemvArgs* args);
int32_t loopy_cuda_ds_gemv_preq(uint64_t stream, const DsGemvArgs* args);
int32_t loopy_cuda_ds_gemv_splitk(uint64_t stream, const DsGemvArgs* args, uint64_t scratch, uint32_t split_k);
int32_t loopy_cuda_ds_gemv_splitk_preq(uint64_t stream, const DsGemvArgs* args, uint64_t scratch, uint32_t split_k);
int32_t loopy_cuda_ds_attn(uint64_t stream, const DsAttnArgs* args);
int32_t loopy_cuda_ds_ctx_mix(uint64_t stream, const DsMixArgs* args);
int32_t loopy_cuda_ds_ctx_store(uint64_t stream, const DsStoreArgs* args);
int32_t loopy_cuda_ds_base(uint64_t stream, const DsBaseArgs* args);
int32_t loopy_cuda_ds_base_preq(uint64_t stream, const DsBaseArgs* args);
int32_t loopy_cuda_ds_joint(uint64_t stream, const DsJointArgs* args);
// out_n_cta receives the number of partials (may be null).
int32_t loopy_cuda_ds_markov(uint64_t stream, const DsMarkovArgs* args, uint32_t* out_n_cta);
int32_t loopy_cuda_ds_argmax(uint64_t stream, const DsArgmaxArgs* args);
// Load-time weight repacking helpers (non-PDL). src must have n_cols % 64 == 0 (NVFP4) or 32 (Q8_0).
int32_t loopy_cuda_ds_mat_to_nvfp4(uint64_t stream, const DsMat* src, uint64_t dst_qs, uint64_t dst_scales);
int32_t loopy_cuda_ds_mat_to_q8_0(uint64_t stream, const DsMat* src, uint64_t dst_qs, uint64_t dst_scales);

#ifdef __cplusplus
}
#endif
