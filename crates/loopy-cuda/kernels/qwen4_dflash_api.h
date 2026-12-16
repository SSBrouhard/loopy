// C ABI for Qwen4 DFlash2 block drafter CUDA kernels (qwen4_dflash.cu).
// Mirrored in crates/loopy-cuda/src/qwen4_dflash.rs.
#pragma once

#include "inkling2_dspark_api.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4DF_MAX_LAYERS 8u
#define Q4DF_MAX_TAPS 8u
#define Q4DF_TOP_K 16u
#define Q4DF_TOPK_CTAS 32u
#define Q4DF_SELECTOR_RANK 256u

typedef struct {
    uint64_t st;           // DsStep*
    DsMat embd;            // Target token_embd (Q8_0, BF16, or F32)
    uint64_t out;          // float [len][d]
    uint32_t mask_tok_id;  // 248077
    uint32_t len;          // block_size (8)
    uint32_t d;            // hidden_size (2048)
    uint32_t pad;
} Q4DfEmbedArgs;

typedef struct {
    uint64_t taps[Q4DF_MAX_TAPS];  // float* [tap_tok_off + n_tok][d]
    uint64_t out;                  // float [n_tok][n_taps * d]
    uint32_t n_taps;               // 5
    uint32_t tap_tok_off;          // offset in tokens within each tap buffer
    uint32_t n_tok;                // <= 16
    uint32_t d;                    // 2048
} Q4DfTapConcatArgs;

typedef struct {
    uint32_t inj_pos0;
    uint32_t pad;
    uint64_t k_raw[Q4DF_MAX_LAYERS];   // float [n_tok][n_kv_heads * head_dim]
    uint64_t v_raw[Q4DF_MAX_LAYERS];   // float [n_tok][n_kv_heads * head_dim]
    uint64_t k_norm[Q4DF_MAX_LAYERS];  // float [head_dim]
    uint64_t ctx_k[Q4DF_MAX_LAYERS];   // __half [ring_cap][n_kv_heads * head_dim]
    uint64_t ctx_v[Q4DF_MAX_LAYERS];   // __half [ring_cap][n_kv_heads * head_dim]
    uint32_t n_layers;
    uint32_t n_tok;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t rope_dim;
    uint32_t ring_cap;                 // power of 2 (e.g. 16384)
    float eps;
    float theta;
} Q4DfCtxStoreArgs;

typedef struct {
    uint64_t x;          // float [block_size][d]
    uint64_t delta;      // float [block_size][2 * 2 * num_groups] (512)
    uint64_t base_side;  // float [2][d] (tap 0 then tap 1 for this side)
    uint64_t out;        // float [block_size][d], distinct from x
    uint32_t block_size; // 8
    uint32_t d;          // 2048
    uint32_t num_groups; // 128 (group_size = d / num_groups = 16)
    uint32_t side;       // 0 = input conv, 1 = output conv
} Q4DfConvArgs;

typedef struct {
    uint64_t st;         // DsStep* (uses st->n_ctx)
    uint64_t q;          // float [len][n_heads * head_dim]
    uint64_t k;          // float [len][n_kv_heads * head_dim]
    uint64_t v;          // float [len][n_kv_heads * head_dim]
    uint64_t q_norm;     // float [head_dim]
    uint64_t k_norm;     // float [head_dim]
    uint64_t ctx_k;      // __half [ring_cap][kv_dim]
    uint64_t ctx_v;      // __half [ring_cap][kv_dim]
    uint64_t scratch;    // float [len][n_heads][n_splits][head_dim + 2]
    uint64_t out;        // float [len][n_heads * head_dim]
    uint32_t len;        // 8
    uint32_t n_heads;    // 16
    uint32_t n_kv_heads; // 2
    uint32_t head_dim;   // 128
    uint32_t rope_dim;   // 128
    uint32_t window;     // 2048
    uint32_t ring_cap;   // power of 2 (16384)
    uint32_t n_splits;   // 1..=64 (8 default)
    float eps;
    float scale;         // 1 / sqrt(head_dim)
    float theta;         // 1e7
    float pad;
} Q4DfAttnArgs;

typedef struct {
    uint64_t st;          // DsStep*
    uint64_t base;        // float [n_draft][n_short]
    uint64_t ids;         // uint32_t [n_short - n_base]
    uint64_t g;           // float [n_draft][rank] (hidden_projection @ h_draft)
    uint64_t codebook_a;  // uint16_t bf16 [vocab_size][rank]
    uint64_t codebook_b;  // uint16_t bf16 [vocab_size][rank]
    uint64_t part_vals;   // float [n_draft][n_ctas][16]
    uint64_t part_ids;    // uint32_t [n_draft][n_ctas][16]
    uint64_t dbg_cand;    // optional uint32_t [n_draft][16]
    uint64_t dbg_unary;   // optional float [n_draft][16]
    uint64_t dbg_scores;  // optional float [n_draft][16]
    uint32_t n_base;
    uint32_t n_short;     // capacity / row stride of base
    uint32_t n_draft;     // block_size - 1 (7)
    uint32_t rank;        // 256
    uint32_t top_k;       // 16
    uint32_t n_ctas;      // 128
    uint32_t vocab_size;  // 248320
    uint32_t pad;
} Q4DfSelectArgs;

int32_t loopy_cuda_q4df_embed(uint64_t stream, const Q4DfEmbedArgs* args);
int32_t loopy_cuda_q4df_tap_concat(uint64_t stream, const Q4DfTapConcatArgs* args);
int32_t loopy_cuda_q4df_ctx_kv_store(uint64_t stream, const Q4DfCtxStoreArgs* args);
int32_t loopy_cuda_q4df_grouped_conv(uint64_t stream, const Q4DfConvArgs* args);
int32_t loopy_cuda_q4df_attn(uint64_t stream, const Q4DfAttnArgs* args);
int32_t loopy_cuda_q4df_select(uint64_t stream, const Q4DfSelectArgs* args);

#ifdef __cplusplus
}
#endif
