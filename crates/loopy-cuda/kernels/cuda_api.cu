#include <cuda_profiler_api.h>
#include "cuda_api.h"
#include "common.cuh"

#include <cuda_runtime.h>
#include <string.h>

// Internal extern "C" kernel launchers defined in the other .cu translation units.
extern "C" {
void launch_repack_q4_0_raw_to_cuda(cudaStream_t, const uint8_t*, uint4*, __half*, uint32_t, uint32_t, uint32_t);
void launch_repack_q6_k_raw_to_cuda(cudaStream_t, const uint8_t*, uint8_t*, uint8_t*, int8_t*, __half*, uint32_t, uint32_t);
void launch_repack_q8_0_to_cuda_q4_0(cudaStream_t, const uint8_t*, uint4*, __half*, uint32_t, uint32_t);
void launch_repack_f32_to_f16(cudaStream_t, const float*, __half*, uint32_t);

void launch_embed_lookup_scale_q6k(cudaStream_t, CudaPackedQ6KViewD, const uint32_t*, uint32_t, const DeviceStepState*, uint32_t, int, float, float*);
void launch_embed_lookup_scale_raw(cudaStream_t, int, const uint8_t*, uint32_t, uint32_t, const uint32_t*, uint32_t, const DeviceStepState*, int, float, float*);
void launch_fused_rmsnorm_qkv_q4(cudaStream_t, const float*, const float*, float, CudaPackedQ4ViewD, uint32_t, uint32_t, uint32_t, float*, float*, float*);
void launch_gemv_q4_packed(cudaStream_t, CudaPackedQ4ViewD, const float*, float*);
void launch_gemv_raw(cudaStream_t, int, const uint8_t*, uint32_t, uint32_t, const float*, float*);
void launch_rms_norm(cudaStream_t, const float*, const float*, uint32_t, uint32_t, float, float*);
void launch_fused_post_attn_prep(cudaStream_t, const float*, const float*, const float*, const float*, const float*, const float*, uint32_t, uint32_t, float, int, float*, float*, float*, float*);
void launch_router_f16_softmax_topk(cudaStream_t, const __half*, const float*, const float*, uint32_t, uint32_t, uint32_t, uint32_t, float*, int32_t*, float*);
void launch_router_raw_softmax_topk(cudaStream_t, int, const uint8_t*, const float*, const float*, uint32_t, uint32_t, uint32_t, uint32_t, float*, int32_t*, float*);
void launch_fused_shared_and_moe_gate_up_geglu_q4(cudaStream_t, const float*, const float*, CudaPackedQ4ViewD, uint32_t, const uint4*, const __half*, const uint4*, const __half*, uint32_t, uint32_t, uint32_t, const int32_t*, float*, float*);
void launch_dense_mlp_gate_up_geglu_q4(cudaStream_t, const float*, CudaPackedQ4ViewD, CudaPackedQ4ViewD, uint32_t, uint32_t, float*);
void launch_fused_shared_and_moe_down_q4(cudaStream_t, const float*, const float*, CudaPackedQ4ViewD, const uint4*, const __half*, uint32_t, uint32_t, uint32_t, uint32_t, const int32_t*, const float*, float*, float*);
void launch_fused_post_ffn_combine_scale(cudaStream_t, const float*, const float*, const float*, const float*, const float*, const float*, uint32_t, uint32_t, float, float, int, float*);
void launch_mul_gelu_tanh(cudaStream_t, float*, const float*, uint32_t);
void launch_moe_raw_single_token(cudaStream_t, int, int, const uint8_t*, const uint8_t*, int, const uint8_t*, const float*, uint32_t, uint32_t, uint32_t, const int32_t*, const float*, float*, float*);

void launch_qk_v_norm_rope_kv_write(cudaStream_t, float*, float*, const float*, const float*, const float*, const float*, __half*, __half*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, float, int, int, uint32_t, uint32_t, uint32_t, uint32_t, const DeviceStepState*, int, const uint32_t*, const uint64_t*, const uint64_t*);
void launch_flash_decoding_splitk(cudaStream_t, const float*, const __half*, const __half*, uint32_t, uint32_t, uint32_t, uint32_t, float, float, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const DeviceStepState*, int, uint32_t, const uint32_t*, const uint64_t*, const uint64_t*, float*, float*, float*);
void launch_flash_decoding_splitk_wide(cudaStream_t, const float*, const __half*, const __half*, uint32_t, uint32_t, uint32_t, uint32_t, float, float, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const DeviceStepState*, int, uint32_t, const uint32_t*, const uint64_t*, const uint64_t*, float*, float*, float*);
void launch_flash_decoding_splitk_gated(cudaStream_t, const float*, const __half*, const __half*, uint32_t, uint32_t, uint32_t, uint32_t, float, float, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const DeviceStepState*, int, uint32_t, const uint32_t*, const uint64_t*, const uint64_t*, float*, float*, float*, const float*);
void launch_flash_decoding_splitk_wide_gated(cudaStream_t, const float*, const __half*, const __half*, uint32_t, uint32_t, uint32_t, uint32_t, float, float, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const DeviceStepState*, int, uint32_t, const uint32_t*, const uint64_t*, const uint64_t*, float*, float*, float*, const float*);
void launch_flash_attention_prefill(cudaStream_t, const float*, const __half*, const __half*, uint32_t, uint32_t, const DeviceStepState*, int, uint32_t, uint32_t, uint32_t, uint32_t, float, float, uint32_t, uint32_t, uint64_t, uint64_t, float*);

void launch_gemm_q4_packed(cudaStream_t, CudaPackedQ4ViewD, const float*, uint32_t, uint32_t, uint32_t, uint32_t, int, float*, float*, float*);
void launch_gemm_ntok_gate_up_geglu_q4_packed(cudaStream_t, CudaPackedQ4ViewD, CudaPackedQ4ViewD, const float*, uint32_t, uint32_t, uint32_t, float*);
void launch_gemm_raw(cudaStream_t, int, const uint8_t*, uint32_t, uint32_t, const float*, uint32_t, uint32_t, uint32_t, uint32_t, int, float*, float*, float*);
void launch_moe_grouped_q4_ntok(cudaStream_t, const int32_t*, const float*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const float*, const uint4*, const __half*, const uint4*, const __half*, const uint4*, const __half*, MoeVerifyPlan*, float*, float*, float*);
void launch_prefill_warmup(cudaStream_t);

void launch_lm_head_final_norm(cudaStream_t, const float*, const float*, uint32_t, uint32_t, float, float*);
void launch_lm_head_q6k_argmax(cudaStream_t, CudaPackedQ6KViewD, const float*, uint32_t, float*, uint32_t*, uint32_t*, DeviceStepState*, int);
void launch_lm_head_raw_argmax(cudaStream_t, int, const uint8_t*, uint32_t, uint32_t, const float*, uint32_t, float*, uint32_t*, uint32_t*, DeviceStepState*, int);
void launch_lm_head_q6k_logits(cudaStream_t, CudaPackedQ6KViewD, const float*, uint32_t, float, float*);
void launch_lm_head_raw_logits(cudaStream_t, int, const uint8_t*, uint32_t, uint32_t, const float*, uint32_t, float, float*);

void launch_assistant_concat_embd_and_h(cudaStream_t, int, const uint8_t*, CudaPackedQ4ViewD, int, uint32_t, uint32_t, float, const uint32_t*, uint32_t, const float*, float*);
void launch_scale_add_res(cudaStream_t, const float*, const float*, float, uint32_t, float*);
void launch_assistant_shortlist_argmax_conf(cudaStream_t, int, const uint8_t*, CudaPackedQ4ViewD, int, uint32_t, const uint32_t*, uint32_t, const float*, float*, uint32_t, uint32_t*, float*);

// Qwen4 quantized kernels (`qwen4_quant.cu`)
void launch_repack_q8_0_raw_to_cuda(cudaStream_t, const uint8_t*, uint4*, __half*, uint32_t, uint32_t, uint32_t);
void launch_repack_q4_k_raw_to_cuda(cudaStream_t, const uint8_t*, uint4*, uint32_t*, __half2*, uint32_t, uint32_t, uint32_t);
void launch_qwen4_quant_warmup(cudaStream_t);
void launch_embed_lookup_q8_0(cudaStream_t, const uint4*, const __half*, uint32_t, uint32_t, const uint32_t*, uint32_t, const DeviceStepState*, uint32_t, int, float*);
void launch_lm_head_q8_0_argmax(cudaStream_t, const uint4*, const __half*, uint32_t, uint32_t, const float*, uint32_t, float*, uint32_t*, uint32_t*, DeviceStepState*, int);
void launch_lm_head_q8_0_argmax_fused(cudaStream_t, const uint4*, const __half*, uint32_t, uint32_t, const float*, uint32_t, float*, uint32_t*, uint32_t*, DeviceStepState*, int, unsigned int*);
void launch_qwen4_split_q8_0_bitplane4(cudaStream_t, const uint4*, const __half*, uint32_t, uint32_t, uint32_t*, __half*);
void launch_lm_head_q8_0_argmax_prune4(cudaStream_t, const uint4*, const __half*, const uint32_t*, const __half*, uint32_t, uint32_t, const float*, uint32_t, const uint32_t*, float*, uint32_t*, float*, uint32_t*, uint32_t*, DeviceStepState*, int, unsigned int*);
void launch_lm_head_q8_0_logits(cudaStream_t, const uint4*, const __half*, uint32_t, uint32_t, const float*, uint32_t, float*);
void launch_q8_0_gemm_packed(cudaStream_t, const uint4*, const __half*, uint32_t, uint32_t, const float*, uint32_t, float*);
void launch_q4_k_gemm_packed(cudaStream_t, const uint4*, const uint32_t*, const __half2*, uint32_t, uint32_t, const float*, uint32_t, float*);
void launch_q6_k_gemm_packed(cudaStream_t, CudaPackedQ6KViewD, const float*, uint32_t, float*);
void launch_bf16_gemm(cudaStream_t, const uint16_t*, uint32_t, uint32_t, const float*, uint32_t, float*);
void launch_f32_gemm(cudaStream_t, const float*, uint32_t, uint32_t, const float*, uint32_t, float*);
void launch_qwen4_moe_routed_forward(
    cudaStream_t, const int32_t*, const float*,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const float*,
    int, const void*, const void*, const void*, const void*,
    int, const void*, const void*, const void*, const void*,
    int, const void*, const void*, const void*, const void*,
    void*, float*, float*, float*
);
int launch_qwen4_moe_shexp_fused(
    cudaStream_t, const int32_t*, const float*,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const float*,
    int, const void*, const void*, const void*, const void*,
    int, const void*, const void*, const void*, const void*,
    int, const void*, const void*, const void*, const void*,
    const float*, int, const void*, const void*, const void*, const void*, const void*, const void*,
    uint32_t, float*, float*
);
int launch_qwen4_moe_shexp_fused_d4(
    cudaStream_t, const int32_t*, const float*,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const float*,
    int, const void*, const void*, const void*, const void*,
    int, const void*, const void*, const void*, const void*,
    int, const void*, const void*, const void*, const void*,
    const float*, int, const void*, const void*, const void*, const void*, const void*, const void*,
    uint32_t, float*, float*, void*
);
void launch_qwen4_shexp_swiglu_add(
    cudaStream_t, const float*, const float*,
    int, const void*, const void*, const void*, const void*, const void*, const void*,
    uint32_t, uint32_t, uint32_t, float*, float*
);

// Qwen4 architecture op kernels (`qwen4_ops.cu`)
void launch_qwen4_ple_gather(cudaStream_t, const uint8_t*, int, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const uint64_t*, uint32_t*, const DeviceStepState*, uint32_t, uint32_t, float, float*);
void launch_qwen4_ple_gather_window(cudaStream_t, const uint8_t*, int, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const uint64_t*, uint32_t*, const DeviceStepState*, uint32_t, uint32_t, float, float*, const uint32_t*);
void launch_qwen4_ple_gather_tree3(cudaStream_t, const uint8_t*, int, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const uint64_t*, uint32_t*, const DeviceStepState*, uint32_t, float, float*, const uint32_t*);
void launch_qwen4_ple_gather_batched(cudaStream_t, const uint8_t*, int, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const uint64_t*, uint32_t*, uint64_t, const uint32_t*, const uint32_t*, const uint32_t*, uint32_t, float, float*);
void launch_qwen4_hc_init(cudaStream_t, const float*, uint32_t, uint32_t, uint32_t, float*);
void launch_qwen4_grouped_rmsnorm(cudaStream_t, const float*, const float*, uint32_t, uint32_t, uint32_t, float, float*);
void launch_qwen4_hc_silu_scale_split(cudaStream_t, const float*, uint32_t, uint32_t, uint32_t, float*, float*);
void launch_qwen4_hc_gate_collapse(cudaStream_t, const float*, const float*, uint32_t, uint32_t, uint32_t, float*);
void launch_qwen4_hc_post_combine(cudaStream_t, float*, const float*, const float*, uint32_t, uint32_t, uint32_t);
void launch_qwen4_hc_post_combine_rmsnorm(cudaStream_t, float*, const float*, const float*, const float*, uint32_t, uint32_t, uint32_t, float, float*);
void launch_qwen4_ple_gate_norm(cudaStream_t, const float*, const float*, const float*, const float*, const float*, const float*, uint32_t, uint32_t, uint32_t, float, float*, float*);
void launch_qwen4_ple_dilated_conv1d_add(cudaStream_t, const float*, const float*, const __half*, float*, uint32_t, uint32_t, uint32_t, uint32_t, const uint32_t*, uint64_t, float*);
void launch_qwen4_ple_dilated_conv1d_add_pp(cudaStream_t, const float*, const float*, const __half*, float*, uint32_t, uint32_t, uint32_t, uint32_t, const uint32_t*, uint64_t, float*, float*);
void launch_qwen4_ple_dilated_conv1d_add_pp2(cudaStream_t, const float*, const float*, const __half*, float*, uint32_t, uint32_t, uint32_t, uint32_t, const uint32_t*, uint64_t, float*, float*, float*);
void launch_qwen4_ple_dilated_conv1d_add_dst(cudaStream_t, const float*, const float*, const __half*, float*, uint32_t, uint32_t, uint32_t, uint32_t, const uint32_t*, uint64_t, float*, float*);
void launch_qwen4_gdn_beta_decay(cudaStream_t, const float*, const float*, const float*, const float*, uint32_t, uint32_t, float*, float*);
void launch_qwen4_gdn_conv1d_silu_l2norm(cudaStream_t, const float*, uint32_t, const float*, float*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, const uint32_t*, uint64_t, float*, float*, float*);
void launch_qwen4_gdn_conv1d_silu_l2norm_pp(cudaStream_t, const float*, uint32_t, const float*, float*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, const uint32_t*, uint64_t, float*, float*, float*, float*);
void launch_qwen4_gdn_conv1d_silu_l2norm_pp2(cudaStream_t, const float*, uint32_t, const float*, float*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, const uint32_t*, uint64_t, float*, float*, float*, float*, float*);
void launch_qwen4_gdn_wy_prefill(cudaStream_t, const float*, const float*, const float*, const float*, const float*, float*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float*);
void launch_qwen4_gdn_recurrence(cudaStream_t, const float*, const float*, const float*, const float*, const float*, float*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const uint32_t*, uint64_t, float*);
void launch_qwen4_gdn_recurrence_gated(cudaStream_t, const float*, const float*, const float*, const float*, const float*, float*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const uint32_t*, uint64_t, float*, const float*, uint32_t, uint32_t, const float*, float, unsigned int*);
void launch_qwen4_gdn_recurrence_gated_pp(cudaStream_t, const float*, const float*, const float*, const float*, const float*, float*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const uint32_t*, uint64_t, float*, const float*, uint32_t, uint32_t, const float*, float, unsigned int*, float*);
void launch_qwen4_gdn_recurrence_gated_pp2(cudaStream_t, const float*, const float*, const float*, const float*, const float*, float*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const uint32_t*, uint64_t, float*, const float*, uint32_t, uint32_t, const float*, float, unsigned int*, float*, float*);
void launch_qwen4_gdn_recurrence_gated_dst(cudaStream_t, const float*, const float*, const float*, const float*, const float*, float*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const uint32_t*, uint64_t, float*, const float*, uint32_t, uint32_t, const float*, float, unsigned int*, float*);
void launch_qwen4_gdn_sigmoid_gated_rmsnorm(cudaStream_t, const float*, const float*, uint32_t, uint32_t, const float*, uint32_t, uint32_t, uint32_t, float, float*);
void launch_qwen4_qsa_qknorm_rope_kvwrite(cudaStream_t, const float*, const float*, const float*, const float*, const float*, __half*, __half*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, float, uint32_t, const DeviceStepState*, int, const uint32_t*, const uint64_t*, const uint64_t*, float*, float*);
void launch_qwen4_qsa_qknorm_rope_kvwrite_packed(cudaStream_t, const float*, const float*, const float*, const float*, const float*, __half*, __half*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, float, uint32_t, const DeviceStepState*, int, const uint32_t*, const uint64_t*, const uint64_t*, float*, float*, uint32_t);
void launch_qwen4_qsa_sigmoid_gate(cudaStream_t, float*, const float*, uint32_t);
void launch_qwen4_qsa_indexer_update_pool(cudaStream_t, const float*, const float*, float*, float*, uint32_t, uint32_t, uint32_t, uint32_t, float, float, uint32_t, const DeviceStepState*, int, const uint32_t*, const uint32_t*, uint64_t, uint64_t);
void launch_qwen4_qsa_indexer_topk_and_attn(cudaStream_t, const float*, const float*, const float*, const float*, const __half*, const __half*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, float, float, uint32_t, const DeviceStepState*, int, const uint32_t*, const uint64_t*, const uint64_t*, const uint32_t*, uint64_t, uint32_t, float*, int32_t*, float*);
void launch_qwen4_qsa_indexer_topk_and_attn_gated(cudaStream_t, const float*, const float*, const float*, const float*, const __half*, const __half*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, float, float, uint32_t, const DeviceStepState*, int, const uint32_t*, const uint64_t*, const uint64_t*, const uint32_t*, uint64_t, uint32_t, float*, int32_t*, float*, const float*);
void launch_qwen4_router_softmax_topk(cudaStream_t, const float*, uint32_t, uint32_t, uint32_t, int32_t*, float*);
void launch_qwen4_mtp_eh_concat(cudaStream_t, const float*, const float*, const float*, const float*, uint32_t, uint32_t, uint32_t, float, float*);
}

static inline CudaPackedQ4ViewD to_q4_view(struct LoopyCudaPackedQ4View v) {
    CudaPackedQ4ViewD d;
    d.qs = reinterpret_cast<const uint4*>(static_cast<uintptr_t>(v.qs_ptr));
    d.scales = reinterpret_cast<const __half*>(static_cast<uintptr_t>(v.scales_ptr));
    d.n_rows = v.n_rows;
    d.n_cols = v.n_cols;
    return d;
}

static inline CudaPackedQ6KViewD to_q6_view(struct LoopyCudaPackedQ6KView v) {
    CudaPackedQ6KViewD d;
    d.ql = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(v.ql_ptr));
    d.qh = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(v.qh_ptr));
    d.scales = reinterpret_cast<const int8_t*>(static_cast<uintptr_t>(v.scales_ptr));
    d.d = reinterpret_cast<const __half*>(static_cast<uintptr_t>(v.d_ptr));
    d.n_rows = v.n_rows;
    d.n_cols = v.n_cols;
    return d;
}

template <typename T>
static inline T* ptr_from_u64(uint64_t p) {
    return reinterpret_cast<T*>(static_cast<uintptr_t>(p));
}

static inline cudaStream_t st_from_u64(uint64_t s) {
    return reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(s));
}

extern "C" {

int32_t loopy_cuda_device_count(int32_t* out_count) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    *out_count = static_cast<int32_t>(count);
    return static_cast<int32_t>(err);
}

int32_t loopy_cuda_device_info(int32_t device_id, struct LoopyCudaDeviceInfo* out_info) {
    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, device_id);
    if (err != cudaSuccess) return static_cast<int32_t>(err);
    memset(out_info, 0, sizeof(*out_info));
    out_info->device_id = device_id;
    out_info->major = prop.major;
    out_info->minor = prop.minor;
    out_info->sm_count = prop.multiProcessorCount;
    int mem_clk_khz = 0;
    cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, device_id);
    out_info->memory_clock_khz = mem_clk_khz;
    out_info->memory_bus_width_bits = prop.memoryBusWidth;
    out_info->total_global_mem_bytes = static_cast<uint64_t>(prop.totalGlobalMem);
    out_info->l2_cache_bytes = static_cast<uint64_t>(prop.l2CacheSize);
    strncpy(out_info->name, prop.name, sizeof(out_info->name) - 1);
    return 0;
}

int32_t loopy_cuda_set_device(int32_t device_id) {
    return static_cast<int32_t>(cudaSetDevice(device_id));
}

int32_t loopy_cuda_device_synchronize(void) {
    return static_cast<int32_t>(cudaDeviceSynchronize());
}

int32_t loopy_cuda_profiler_start(void) {
    return static_cast<int32_t>(cudaProfilerStart());
}

int32_t loopy_cuda_profiler_stop(void) {
    return static_cast<int32_t>(cudaProfilerStop());
}

const char* loopy_cuda_error_string(int32_t err) {
    return cudaGetErrorString(static_cast<cudaError_t>(err));
}

int32_t loopy_cuda_stream_create(uint64_t* out_stream) {
    cudaStream_t st = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    *out_stream = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(st));
    return static_cast<int32_t>(err);
}

int32_t loopy_cuda_stream_destroy(uint64_t stream) {
    return static_cast<int32_t>(cudaStreamDestroy(st_from_u64(stream)));
}

int32_t loopy_cuda_stream_synchronize(uint64_t stream) {
    return static_cast<int32_t>(cudaStreamSynchronize(st_from_u64(stream)));
}

int32_t loopy_cuda_ctx_set_l2_persist_limit(uint64_t bytes, uint64_t* applied_bytes_out) {
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return static_cast<int32_t>(err);
    int max_persist = 0;
    err = cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev);
    if (err != cudaSuccess || max_persist <= 0) {
        if (applied_bytes_out != nullptr) *applied_bytes_out = 0;
        return static_cast<int32_t>(err);
    }
    int max_win = 0;
    err = cudaDeviceGetAttribute(&max_win, cudaDevAttrMaxAccessPolicyWindowSize, dev);
    if (err != cudaSuccess || max_win <= 0) {
        if (applied_bytes_out != nullptr) *applied_bytes_out = 0;
        return static_cast<int32_t>(err);
    }
    uint64_t target = bytes < static_cast<uint64_t>(max_persist) ? bytes : static_cast<uint64_t>(max_persist);
    err = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, static_cast<size_t>(target));
    if (err != cudaSuccess) {
        if (applied_bytes_out != nullptr) *applied_bytes_out = 0;
        return static_cast<int32_t>(err);
    }
    uint64_t applied = target < static_cast<uint64_t>(max_win) ? target : static_cast<uint64_t>(max_win);
    if (applied_bytes_out != nullptr) *applied_bytes_out = applied;
    return 0;
}

int32_t loopy_cuda_stream_set_l2_persist(uint64_t stream, uint64_t base_ptr, uint64_t num_bytes, float hit_ratio) {
    cudaStreamAttrValue attr = {};
    if (num_bytes > 0) {
        attr.accessPolicyWindow.base_ptr = ptr_from_u64<void>(base_ptr);
        attr.accessPolicyWindow.num_bytes = static_cast<size_t>(num_bytes);
        attr.accessPolicyWindow.hitRatio = hit_ratio;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
        return static_cast<int32_t>(cudaStreamSetAttribute(
            st_from_u64(stream), cudaStreamAttributeAccessPolicyWindow, &attr
        ));
    } else {
        attr.accessPolicyWindow.base_ptr = nullptr;
        attr.accessPolicyWindow.num_bytes = 0;
        attr.accessPolicyWindow.hitRatio = 0.0f;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
        cudaError_t err = cudaStreamSetAttribute(
            st_from_u64(stream), cudaStreamAttributeAccessPolicyWindow, &attr
        );
        if (err != cudaSuccess) return static_cast<int32_t>(err);
        return static_cast<int32_t>(cudaCtxResetPersistingL2Cache());
    }
}

int32_t loopy_cuda_event_create(uint64_t* out_event) {
    cudaEvent_t ev = nullptr;
    cudaError_t err = cudaEventCreate(&ev);
    *out_event = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ev));
    return static_cast<int32_t>(err);
}

int32_t loopy_cuda_event_destroy(uint64_t event) {
    return static_cast<int32_t>(cudaEventDestroy(reinterpret_cast<cudaEvent_t>(static_cast<uintptr_t>(event))));
}

int32_t loopy_cuda_event_record(uint64_t event, uint64_t stream) {
    return static_cast<int32_t>(cudaEventRecord(
        reinterpret_cast<cudaEvent_t>(static_cast<uintptr_t>(event)),
        st_from_u64(stream)
    ));
}

int32_t loopy_cuda_stream_wait_event(uint64_t stream, uint64_t event) {
    return static_cast<int32_t>(cudaStreamWaitEvent(
        st_from_u64(stream),
        reinterpret_cast<cudaEvent_t>(static_cast<uintptr_t>(event)),
        0
    ));
}

int32_t loopy_cuda_event_synchronize(uint64_t event) {
    return static_cast<int32_t>(cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(event)));
}

int32_t loopy_cuda_event_elapsed_ms(uint64_t start_event, uint64_t end_event, float* out_ms) {
    return static_cast<int32_t>(cudaEventElapsedTime(
        out_ms,
        reinterpret_cast<cudaEvent_t>(static_cast<uintptr_t>(start_event)),
        reinterpret_cast<cudaEvent_t>(static_cast<uintptr_t>(end_event))
    ));
}

int32_t loopy_cuda_malloc(uint64_t bytes, uint64_t* out_ptr) {
    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, static_cast<size_t>(bytes));
    *out_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
    return static_cast<int32_t>(err);
}

int32_t loopy_cuda_free(uint64_t ptr) {
    return static_cast<int32_t>(cudaFree(reinterpret_cast<void*>(static_cast<uintptr_t>(ptr))));
}

int32_t loopy_cuda_malloc_host(uint64_t bytes, uint64_t* out_ptr) {
    void* ptr = nullptr;
    cudaError_t err = cudaMallocHost(&ptr, static_cast<size_t>(bytes));
    *out_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
    return static_cast<int32_t>(err);
}

int32_t loopy_cuda_free_host(uint64_t ptr) {
    return static_cast<int32_t>(cudaFreeHost(reinterpret_cast<void*>(static_cast<uintptr_t>(ptr))));
}

int32_t loopy_cuda_memcpy_h2d(uint64_t dst, const void* src, uint64_t bytes, uint64_t stream) {
    return static_cast<int32_t>(cudaMemcpyAsync(
        ptr_from_u64<void>(dst), src, static_cast<size_t>(bytes), cudaMemcpyHostToDevice, st_from_u64(stream)
    ));
}

int32_t loopy_cuda_memcpy_d2h(void* dst, uint64_t src, uint64_t bytes, uint64_t stream) {
    return static_cast<int32_t>(cudaMemcpyAsync(
        dst, ptr_from_u64<const void>(src), static_cast<size_t>(bytes), cudaMemcpyDeviceToHost, st_from_u64(stream)
    ));
}

int32_t loopy_cuda_memcpy_d2d(uint64_t dst, uint64_t src, uint64_t bytes, uint64_t stream) {
    return static_cast<int32_t>(cudaMemcpyAsync(
        ptr_from_u64<void>(dst), ptr_from_u64<const void>(src), static_cast<size_t>(bytes), cudaMemcpyDeviceToDevice, st_from_u64(stream)
    ));
}

int32_t loopy_cuda_memset_async(uint64_t dst, int32_t val, uint64_t bytes, uint64_t stream) {
    return static_cast<int32_t>(cudaMemsetAsync(
        ptr_from_u64<void>(dst), val, static_cast<size_t>(bytes), st_from_u64(stream)
    ));
}

int32_t loopy_cuda_graph_begin_capture(uint64_t stream) {
    return static_cast<int32_t>(cudaStreamBeginCapture(st_from_u64(stream), cudaStreamCaptureModeThreadLocal));
}

int32_t loopy_cuda_graph_end_capture_instantiate(uint64_t stream, uint64_t* out_graph_exec) {
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(st_from_u64(stream), &graph);
    if (err != cudaSuccess) return static_cast<int32_t>(err);
    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiateWithFlags(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (err == cudaSuccess && exec != nullptr) {
        (void)cudaGraphUpload(exec, st_from_u64(stream));
    }
    *out_graph_exec = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(exec));
    return static_cast<int32_t>(err);
}

int32_t loopy_cuda_graph_launch(uint64_t graph_exec, uint64_t stream) {
    return static_cast<int32_t>(cudaGraphLaunch(
        reinterpret_cast<cudaGraphExec_t>(static_cast<uintptr_t>(graph_exec)),
        st_from_u64(stream)
    ));
}

int32_t loopy_cuda_graph_destroy(uint64_t graph_exec) {
    return static_cast<int32_t>(cudaGraphExecDestroy(
        reinterpret_cast<cudaGraphExec_t>(static_cast<uintptr_t>(graph_exec))
    ));
}

int32_t loopy_cuda_graph_create(uint64_t* out_graph) {
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaGraphCreate(&graph, 0);
    if (out_graph != nullptr) {
        *out_graph = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(graph));
    }
    return static_cast<int32_t>(err);
}

int32_t loopy_cuda_graph_destroy_raw(uint64_t graph) {
    return static_cast<int32_t>(cudaGraphDestroy(
        reinterpret_cast<cudaGraph_t>(static_cast<uintptr_t>(graph))
    ));
}

int32_t loopy_cuda_graph_end_capture_raw(uint64_t stream, uint64_t* out_graph) {
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(st_from_u64(stream), &graph);
    if (out_graph != nullptr) {
        *out_graph = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(graph));
    }
    return static_cast<int32_t>(err);
}

int32_t loopy_cuda_graph_instantiate(uint64_t graph, uint64_t* out_graph_exec) {
    cudaGraphExec_t exec = nullptr;
    cudaError_t err = cudaGraphInstantiateWithFlags(
        &exec,
        reinterpret_cast<cudaGraph_t>(static_cast<uintptr_t>(graph)),
        0
    );
    if (out_graph_exec != nullptr) {
        *out_graph_exec = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(exec));
    }
    return static_cast<int32_t>(err);
}

int32_t loopy_cuda_graph_add_child_node(
    uint64_t graph, uint64_t child_graph, const uint64_t* deps, uint32_t n_deps, uint64_t* out_node
) {
    if (n_deps > 16u) return static_cast<int32_t>(cudaErrorInvalidValue);
    cudaGraphNode_t dep_arr[16];
    for (uint32_t i = 0u; i < n_deps; ++i) {
        dep_arr[i] = reinterpret_cast<cudaGraphNode_t>(static_cast<uintptr_t>(deps[i]));
    }
    cudaGraphNode_t node = nullptr;
    cudaError_t err = cudaGraphAddChildGraphNode(
        &node,
        reinterpret_cast<cudaGraph_t>(static_cast<uintptr_t>(graph)),
        n_deps > 0u ? dep_arr : nullptr,
        static_cast<size_t>(n_deps),
        reinterpret_cast<cudaGraph_t>(static_cast<uintptr_t>(child_graph))
    );
    if (out_node != nullptr) {
        *out_node = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(node));
    }
    return static_cast<int32_t>(err);
}

int32_t loopy_cuda_graph_cond_handle_create(
    uint64_t graph, uint32_t default_val, uint32_t flags, uint64_t* out_handle
) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    cudaGraphConditionalHandle handle = 0;
    cudaError_t err = cudaGraphConditionalHandleCreate(
        &handle,
        reinterpret_cast<cudaGraph_t>(static_cast<uintptr_t>(graph)),
        default_val,
        (flags != 0u) ? cudaGraphCondAssignDefault : 0u
    );
    if (out_handle != nullptr) {
        *out_handle = static_cast<uint64_t>(handle);
    }
    return static_cast<int32_t>(err);
#else
    (void)graph; (void)default_val; (void)flags;
    if (out_handle != nullptr) *out_handle = 0ULL;
    return static_cast<int32_t>(cudaErrorNotSupported);
#endif
}

int32_t loopy_cuda_graph_add_cond_node(
    uint64_t graph, uint64_t cond_handle, int32_t cond_type, uint32_t n_bodies,
    const uint64_t* deps, uint32_t n_deps, uint64_t* out_node, uint64_t* out_body_graphs
) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    if (n_deps > 16u || n_bodies == 0u || out_body_graphs == nullptr) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    cudaGraphConditionalNodeType ctype;
    if (cond_type == 0) {
        ctype = cudaGraphCondTypeIf;
    } else if (cond_type == 1) {
        ctype = cudaGraphCondTypeWhile;
    } else if (cond_type == 2) {
#if CUDART_VERSION >= 12080
        ctype = cudaGraphCondTypeSwitch;
#else
        return static_cast<int32_t>(cudaErrorNotSupported);
#endif
    } else {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    cudaGraphNode_t dep_arr[16];
    for (uint32_t i = 0u; i < n_deps; ++i) {
        dep_arr[i] = reinterpret_cast<cudaGraphNode_t>(static_cast<uintptr_t>(deps[i]));
    }
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = static_cast<cudaGraphConditionalHandle>(cond_handle);
    params.conditional.type = ctype;
    params.conditional.size = n_bodies;
    cudaGraphNode_t node = nullptr;
    const cudaGraphNode_t* dep_ptr = (n_deps > 0u) ? dep_arr : nullptr;
#if CUDART_VERSION >= 13000
    cudaError_t err = cudaGraphAddNode(
        &node,
        reinterpret_cast<cudaGraph_t>(static_cast<uintptr_t>(graph)),
        dep_ptr,
        nullptr,
        static_cast<size_t>(n_deps),
        &params
    );
#else
    cudaError_t err = cudaGraphAddNode(
        &node,
        reinterpret_cast<cudaGraph_t>(static_cast<uintptr_t>(graph)),
        dep_ptr,
        static_cast<size_t>(n_deps),
        &params
    );
#endif
    if (err != cudaSuccess) {
        return static_cast<int32_t>(err);
    }
    if (out_node != nullptr) {
        *out_node = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(node));
    }
    if (params.conditional.phGraph_out != nullptr) {
        for (uint32_t i = 0u; i < n_bodies; ++i) {
            out_body_graphs[i] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(params.conditional.phGraph_out[i]));
        }
    }
    return static_cast<int32_t>(cudaSuccess);
#else
    (void)graph; (void)cond_handle; (void)cond_type; (void)n_bodies;
    (void)deps; (void)n_deps; (void)out_node; (void)out_body_graphs;
    return static_cast<int32_t>(cudaErrorNotSupported);
#endif
}

// Kernel wrappers
int32_t loopy_cuda_repack_q4_0(
    uint64_t stream, uint64_t raw_src, uint64_t dst_qs, uint64_t dst_scales,
    uint32_t n_rows, uint32_t n_blocks, uint32_t dst_row_offset
) {
    launch_repack_q4_0_raw_to_cuda(
        st_from_u64(stream), ptr_from_u64<const uint8_t>(raw_src),
        ptr_from_u64<uint4>(dst_qs), ptr_from_u64<__half>(dst_scales),
        n_rows, n_blocks, dst_row_offset
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_repack_q6_k(
    uint64_t stream, uint64_t raw_src,
    uint64_t dst_ql, uint64_t dst_qh, uint64_t dst_scales, uint64_t dst_d,
    uint32_t n_rows, uint32_t n_blocks
) {
    launch_repack_q6_k_raw_to_cuda(
        st_from_u64(stream), ptr_from_u64<const uint8_t>(raw_src),
        ptr_from_u64<uint8_t>(dst_ql), ptr_from_u64<uint8_t>(dst_qh),
        ptr_from_u64<int8_t>(dst_scales), ptr_from_u64<__half>(dst_d),
        n_rows, n_blocks
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_repack_q8_0_to_q4_0(
    uint64_t stream, uint64_t raw_q8, uint64_t dst_qs, uint64_t dst_scales,
    uint32_t n_rows, uint32_t n_blocks
) {
    launch_repack_q8_0_to_cuda_q4_0(
        st_from_u64(stream), ptr_from_u64<const uint8_t>(raw_q8),
        ptr_from_u64<uint4>(dst_qs), ptr_from_u64<__half>(dst_scales),
        n_rows, n_blocks
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_repack_f32_to_f16(
    uint64_t stream, uint64_t src, uint64_t dst, uint32_t count
) {
    launch_repack_f32_to_f16(st_from_u64(stream), ptr_from_u64<const float>(src), ptr_from_u64<__half>(dst), count);
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_embed_q6k(
    uint64_t stream, struct LoopyCudaPackedQ6KView embd, uint64_t tok_ids_ptr, uint32_t n_tok,
    uint64_t state_ptr, uint32_t imm_tok_id, int32_t indirect, float scale, uint64_t out_ptr
) {
    launch_embed_lookup_scale_q6k(
        st_from_u64(stream), to_q6_view(embd),
        ptr_from_u64<const uint32_t>(tok_ids_ptr), n_tok,
        ptr_from_u64<const DeviceStepState>(state_ptr),
        imm_tok_id, indirect, scale, ptr_from_u64<float>(out_ptr)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_embed_raw(
    uint64_t stream, int32_t qtype, uint64_t raw_embd, uint32_t vocab_size, uint32_t d,
    uint64_t tok_ids_ptr, uint32_t n_tok, uint64_t state_ptr, int32_t indirect, float scale, uint64_t out_ptr
) {
    launch_embed_lookup_scale_raw(
        st_from_u64(stream), qtype, ptr_from_u64<const uint8_t>(raw_embd), vocab_size, d,
        ptr_from_u64<const uint32_t>(tok_ids_ptr), n_tok,
        ptr_from_u64<const DeviceStepState>(state_ptr), indirect, scale, ptr_from_u64<float>(out_ptr)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_fused_rmsnorm_qkv_q4(
    uint64_t stream, uint64_t inp_l, uint64_t attn_norm, float eps,
    struct LoopyCudaPackedQ4View w_qkv, uint32_t q_dim, uint32_t k_dim, uint32_t v_dim,
    uint64_t q_out, uint64_t k_out, uint64_t v_out
) {
    launch_fused_rmsnorm_qkv_q4(
        st_from_u64(stream), ptr_from_u64<const float>(inp_l), ptr_from_u64<const float>(attn_norm),
        eps, to_q4_view(w_qkv), q_dim, k_dim, v_dim,
        ptr_from_u64<float>(q_out), ptr_from_u64<float>(k_out), ptr_from_u64<float>(v_out)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_gemv_q4(
    uint64_t stream, struct LoopyCudaPackedQ4View w, uint64_t x, uint64_t out
) {
    launch_gemv_q4_packed(st_from_u64(stream), to_q4_view(w), ptr_from_u64<const float>(x), ptr_from_u64<float>(out));
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_gemv_raw(
    uint64_t stream, int32_t qtype, uint64_t data, uint32_t rows, uint32_t cols, uint64_t x, uint64_t out
) {
    launch_gemv_raw(st_from_u64(stream), qtype, ptr_from_u64<const uint8_t>(data), rows, cols, ptr_from_u64<const float>(x), ptr_from_u64<float>(out));
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_rms_norm(
    uint64_t stream, uint64_t x, uint64_t weight, uint32_t d, uint32_t n_tok, float eps, uint64_t out
) {
    launch_rms_norm(st_from_u64(stream), ptr_from_u64<const float>(x), ptr_from_u64<const float>(weight), d, n_tok, eps, ptr_from_u64<float>(out));
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_fused_post_attn_prep(
    uint64_t stream, uint64_t attn_proj_out, uint64_t inp_l,
    uint64_t post_attn_norm, uint64_t ffn_norm, uint64_t pre_ffw_norm_2, uint64_t gate_inp_scale,
    uint32_t d, uint32_t n_tok, float eps, int32_t is_moe,
    uint64_t attn_out, uint64_t ffn_in, uint64_t x_moe, uint64_t tmp_router
) {
    launch_fused_post_attn_prep(
        st_from_u64(stream), ptr_from_u64<const float>(attn_proj_out), ptr_from_u64<const float>(inp_l),
        ptr_from_u64<const float>(post_attn_norm), ptr_from_u64<const float>(ffn_norm),
        ptr_from_u64<const float>(pre_ffw_norm_2), ptr_from_u64<const float>(gate_inp_scale),
        d, n_tok, eps, is_moe,
        ptr_from_u64<float>(attn_out), ptr_from_u64<float>(ffn_in),
        ptr_from_u64<float>(x_moe), ptr_from_u64<float>(tmp_router)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_router_f16(
    uint64_t stream, uint64_t gate_inp_f16, uint64_t down_exps_scale, uint64_t tmp_router,
    uint32_t n_experts, uint32_t top_k, uint32_t d, uint32_t n_tok,
    uint64_t router_logits, uint64_t topk_experts, uint64_t topk_weights
) {
    launch_router_f16_softmax_topk(
        st_from_u64(stream), ptr_from_u64<const __half>(gate_inp_f16), ptr_from_u64<const float>(down_exps_scale),
        ptr_from_u64<const float>(tmp_router), n_experts, top_k, d, n_tok,
        ptr_from_u64<float>(router_logits), ptr_from_u64<int32_t>(topk_experts), ptr_from_u64<float>(topk_weights)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_router_raw(
    uint64_t stream, int32_t qtype, uint64_t gate_inp_raw, uint64_t down_exps_scale, uint64_t tmp_router,
    uint32_t n_experts, uint32_t top_k, uint32_t d, uint32_t n_tok,
    uint64_t router_logits, uint64_t topk_experts, uint64_t topk_weights
) {
    launch_router_raw_softmax_topk(
        st_from_u64(stream), qtype, ptr_from_u64<const uint8_t>(gate_inp_raw), ptr_from_u64<const float>(down_exps_scale),
        ptr_from_u64<const float>(tmp_router), n_experts, top_k, d, n_tok,
        ptr_from_u64<float>(router_logits), ptr_from_u64<int32_t>(topk_experts), ptr_from_u64<float>(topk_weights)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_fused_shared_moe_gu_q4(
    uint64_t stream, uint64_t ffn_in, uint64_t x_moe, struct LoopyCudaPackedQ4View shared_gu,
    uint32_t ff, uint64_t moe_g_qs, uint64_t moe_g_sc, uint64_t moe_u_qs, uint64_t moe_u_sc,
    uint32_t moe_ff, uint32_t d, uint32_t top_k, uint64_t topk_experts,
    uint64_t mlp_inter, uint64_t moe_inter
) {
    launch_fused_shared_and_moe_gate_up_geglu_q4(
        st_from_u64(stream), ptr_from_u64<const float>(ffn_in), ptr_from_u64<const float>(x_moe),
        to_q4_view(shared_gu), ff,
        ptr_from_u64<const uint4>(moe_g_qs), ptr_from_u64<const __half>(moe_g_sc),
        ptr_from_u64<const uint4>(moe_u_qs), ptr_from_u64<const __half>(moe_u_sc),
        moe_ff, d, top_k, ptr_from_u64<const int32_t>(topk_experts),
        ptr_from_u64<float>(mlp_inter), ptr_from_u64<float>(moe_inter)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_dense_gu_q4(
    uint64_t stream, uint64_t x, struct LoopyCudaPackedQ4View gate, struct LoopyCudaPackedQ4View up,
    uint32_t ff, uint32_t d, uint64_t out
) {
    launch_dense_mlp_gate_up_geglu_q4(
        st_from_u64(stream), ptr_from_u64<const float>(x), to_q4_view(gate), to_q4_view(up), ff, d, ptr_from_u64<float>(out)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_fused_shared_moe_down_q4(
    uint64_t stream, uint64_t mlp_inter, uint64_t moe_inter, struct LoopyCudaPackedQ4View shared_down,
    uint64_t moe_d_qs, uint64_t moe_d_sc, uint32_t d, uint32_t ff, uint32_t moe_ff, uint32_t top_k,
    uint64_t topk_experts, uint64_t topk_weights, uint64_t mlp_down, uint64_t moe_acc
) {
    launch_fused_shared_and_moe_down_q4(
        st_from_u64(stream), ptr_from_u64<const float>(mlp_inter), ptr_from_u64<const float>(moe_inter),
        to_q4_view(shared_down), ptr_from_u64<const uint4>(moe_d_qs), ptr_from_u64<const __half>(moe_d_sc),
        d, ff, moe_ff, top_k, ptr_from_u64<const int32_t>(topk_experts), ptr_from_u64<const float>(topk_weights),
        ptr_from_u64<float>(mlp_down), ptr_from_u64<float>(moe_acc)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_fused_post_ffn_combine(
    uint64_t stream, uint64_t mlp_down, uint64_t moe_acc, uint64_t attn_out,
    uint64_t p1, uint64_t p2, uint64_t p_final,
    uint32_t d, uint32_t n_tok, float eps, float layer_output_scale, int32_t is_moe, uint64_t inp_l
) {
    launch_fused_post_ffn_combine_scale(
        st_from_u64(stream), ptr_from_u64<const float>(mlp_down), ptr_from_u64<const float>(moe_acc),
        ptr_from_u64<const float>(attn_out), ptr_from_u64<const float>(p1),
        ptr_from_u64<const float>(p2), ptr_from_u64<const float>(p_final),
        d, n_tok, eps, layer_output_scale, is_moe, ptr_from_u64<float>(inp_l)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_mul_gelu_tanh(uint64_t stream, uint64_t gate, uint64_t up, uint32_t count) {
    launch_mul_gelu_tanh(st_from_u64(stream), ptr_from_u64<float>(gate), ptr_from_u64<const float>(up), count);
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_moe_raw_single_token(
    uint64_t stream, int32_t gu_qtype, int32_t dn_qtype,
    uint64_t gate_raw, uint64_t up_raw, int32_t is_fused_gu, uint64_t down_raw,
    uint64_t x_moe, uint32_t d, uint32_t moe_ff, uint32_t top_k,
    uint64_t topk_experts, uint64_t topk_weights, uint64_t moe_inter, uint64_t moe_acc
) {
    launch_moe_raw_single_token(
        st_from_u64(stream), gu_qtype, dn_qtype,
        ptr_from_u64<const uint8_t>(gate_raw), ptr_from_u64<const uint8_t>(up_raw), is_fused_gu,
        ptr_from_u64<const uint8_t>(down_raw), ptr_from_u64<const float>(x_moe),
        d, moe_ff, top_k, ptr_from_u64<const int32_t>(topk_experts),
        ptr_from_u64<const float>(topk_weights), ptr_from_u64<float>(moe_inter), ptr_from_u64<float>(moe_acc)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qk_v_norm_rope_kv_write(
    uint64_t stream, uint64_t q, uint64_t k, uint64_t v,
    uint64_t q_norm, uint64_t k_norm, uint64_t rope_freqs, uint64_t kv_k, uint64_t kv_v,
    uint32_t n_heads, uint32_t n_kv, uint32_t hd, uint32_t vd, uint32_t rope_dim,
    float rope_theta, float eps, int32_t k_eq_v, int32_t skip_kv_write,
    uint32_t swa_cap, uint32_t kv_layer_cap, uint32_t n_tok, uint32_t imm_start_pos,
    uint64_t state_ptr, int32_t indirect_pos,
    uint64_t batch_pos, uint64_t batch_k_offsets, uint64_t batch_v_offsets
) {
    launch_qk_v_norm_rope_kv_write(
        st_from_u64(stream), ptr_from_u64<float>(q), ptr_from_u64<float>(k), ptr_from_u64<const float>(v),
        ptr_from_u64<const float>(q_norm), ptr_from_u64<const float>(k_norm),
        ptr_from_u64<const float>(rope_freqs), ptr_from_u64<__half>(kv_k), ptr_from_u64<__half>(kv_v),
        n_heads, n_kv, hd, vd, rope_dim, rope_theta, eps, k_eq_v, skip_kv_write,
        swa_cap, kv_layer_cap, n_tok, imm_start_pos, ptr_from_u64<const DeviceStepState>(state_ptr),
        indirect_pos, ptr_from_u64<const uint32_t>(batch_pos),
        ptr_from_u64<const uint64_t>(batch_k_offsets), ptr_from_u64<const uint64_t>(batch_v_offsets)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_flash_decoding_splitk(
    uint64_t stream, uint64_t q, uint64_t kv_k, uint64_t kv_v,
    uint32_t n_heads, uint32_t n_kv, uint32_t hd, uint32_t vd,
    float attn_scale, float softcap, uint32_t swa_window, uint32_t swa_cap,
    uint32_t n_splits, uint32_t n_tok, uint32_t imm_pos, uint64_t state_ptr,
    int32_t indirect_pos, uint32_t kv_len_clamp,
    uint64_t batch_pos, uint64_t batch_k_offsets, uint64_t batch_v_offsets,
    uint64_t partial_o, uint64_t partial_ml, uint64_t out
) {
    launch_flash_decoding_splitk(
        st_from_u64(stream), ptr_from_u64<const float>(q),
        ptr_from_u64<const __half>(kv_k), ptr_from_u64<const __half>(kv_v),
        n_heads, n_kv, hd, vd, attn_scale, softcap, swa_window, swa_cap,
        n_splits, n_tok, imm_pos, ptr_from_u64<const DeviceStepState>(state_ptr),
        indirect_pos, kv_len_clamp, ptr_from_u64<const uint32_t>(batch_pos),
        ptr_from_u64<const uint64_t>(batch_k_offsets), ptr_from_u64<const uint64_t>(batch_v_offsets),
        ptr_from_u64<float>(partial_o), ptr_from_u64<float>(partial_ml), ptr_from_u64<float>(out)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_flash_decoding_splitk_wide(
    uint64_t stream, uint64_t q, uint64_t kv_k, uint64_t kv_v,
    uint32_t n_heads, uint32_t n_kv, uint32_t hd, uint32_t vd,
    float attn_scale, float softcap, uint32_t swa_window, uint32_t swa_cap,
    uint32_t n_splits, uint32_t n_tok, uint32_t imm_pos, uint64_t state_ptr,
    int32_t indirect_pos, uint32_t kv_len_clamp,
    uint64_t batch_pos, uint64_t batch_k_offsets, uint64_t batch_v_offsets,
    uint64_t partial_o, uint64_t partial_ml, uint64_t out
) {
    launch_flash_decoding_splitk_wide(
        st_from_u64(stream), ptr_from_u64<const float>(q),
        ptr_from_u64<const __half>(kv_k), ptr_from_u64<const __half>(kv_v),
        n_heads, n_kv, hd, vd, attn_scale, softcap, swa_window, swa_cap,
        n_splits, n_tok, imm_pos, ptr_from_u64<const DeviceStepState>(state_ptr),
        indirect_pos, kv_len_clamp, ptr_from_u64<const uint32_t>(batch_pos),
        ptr_from_u64<const uint64_t>(batch_k_offsets), ptr_from_u64<const uint64_t>(batch_v_offsets),
        ptr_from_u64<float>(partial_o), ptr_from_u64<float>(partial_ml), ptr_from_u64<float>(out)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_flash_decoding_splitk_gated(
    uint64_t stream, uint64_t q, uint64_t kv_k, uint64_t kv_v,
    uint32_t n_heads, uint32_t n_kv, uint32_t hd, uint32_t vd,
    float attn_scale, float softcap, uint32_t swa_window, uint32_t swa_cap,
    uint32_t n_splits, uint32_t n_tok, uint32_t imm_pos, uint64_t state_ptr,
    int32_t indirect_pos, uint32_t kv_len_clamp,
    uint64_t batch_pos, uint64_t batch_k_offsets, uint64_t batch_v_offsets,
    uint64_t partial_o, uint64_t partial_ml, uint64_t out, uint64_t gate
) {
    launch_flash_decoding_splitk_gated(
        st_from_u64(stream), ptr_from_u64<const float>(q),
        ptr_from_u64<const __half>(kv_k), ptr_from_u64<const __half>(kv_v),
        n_heads, n_kv, hd, vd, attn_scale, softcap, swa_window, swa_cap,
        n_splits, n_tok, imm_pos, ptr_from_u64<const DeviceStepState>(state_ptr),
        indirect_pos, kv_len_clamp, ptr_from_u64<const uint32_t>(batch_pos),
        ptr_from_u64<const uint64_t>(batch_k_offsets), ptr_from_u64<const uint64_t>(batch_v_offsets),
        ptr_from_u64<float>(partial_o), ptr_from_u64<float>(partial_ml), ptr_from_u64<float>(out),
        ptr_from_u64<const float>(gate)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_flash_decoding_splitk_wide_gated(
    uint64_t stream, uint64_t q, uint64_t kv_k, uint64_t kv_v,
    uint32_t n_heads, uint32_t n_kv, uint32_t hd, uint32_t vd,
    float attn_scale, float softcap, uint32_t swa_window, uint32_t swa_cap,
    uint32_t n_splits, uint32_t n_tok, uint32_t imm_pos, uint64_t state_ptr,
    int32_t indirect_pos, uint32_t kv_len_clamp,
    uint64_t batch_pos, uint64_t batch_k_offsets, uint64_t batch_v_offsets,
    uint64_t partial_o, uint64_t partial_ml, uint64_t out, uint64_t gate
) {
    launch_flash_decoding_splitk_wide_gated(
        st_from_u64(stream), ptr_from_u64<const float>(q),
        ptr_from_u64<const __half>(kv_k), ptr_from_u64<const __half>(kv_v),
        n_heads, n_kv, hd, vd, attn_scale, softcap, swa_window, swa_cap,
        n_splits, n_tok, imm_pos, ptr_from_u64<const DeviceStepState>(state_ptr),
        indirect_pos, kv_len_clamp, ptr_from_u64<const uint32_t>(batch_pos),
        ptr_from_u64<const uint64_t>(batch_k_offsets), ptr_from_u64<const uint64_t>(batch_v_offsets),
        ptr_from_u64<float>(partial_o), ptr_from_u64<float>(partial_ml), ptr_from_u64<float>(out),
        ptr_from_u64<const float>(gate)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_flash_attention_prefill(
    uint64_t stream, uint64_t q, uint64_t kv_k, uint64_t kv_v,
    uint32_t n_tok, uint32_t imm_start_pos, uint64_t state_ptr, int32_t indirect_pos,
    uint32_t n_heads, uint32_t n_kv,
    uint32_t hd, uint32_t vd, float attn_scale, float softcap,
    uint32_t swa_window, uint32_t swa_cap, uint64_t k_slot_offset, uint64_t v_slot_offset, uint64_t out
) {
    launch_flash_attention_prefill(
        st_from_u64(stream), ptr_from_u64<const float>(q),
        ptr_from_u64<const __half>(kv_k), ptr_from_u64<const __half>(kv_v),
        n_tok, imm_start_pos, ptr_from_u64<const DeviceStepState>(state_ptr), indirect_pos,
        n_heads, n_kv, hd, vd, attn_scale, softcap,
        swa_window, swa_cap, k_slot_offset, v_slot_offset, ptr_from_u64<float>(out)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_gemm_q4(
    uint64_t stream, struct LoopyCudaPackedQ4View w, uint64_t x, uint32_t n_tok,
    uint32_t q_dim, uint32_t k_dim, uint32_t v_dim, int32_t split_qkv,
    uint64_t out0, uint64_t out1, uint64_t out2
) {
    launch_gemm_q4_packed(
        st_from_u64(stream), to_q4_view(w), ptr_from_u64<const float>(x), n_tok,
        q_dim, k_dim, v_dim, split_qkv,
        ptr_from_u64<float>(out0), ptr_from_u64<float>(out1), ptr_from_u64<float>(out2)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_gemm_ntok_gate_up_geglu_q4(
    uint64_t stream, struct LoopyCudaPackedQ4View gate, struct LoopyCudaPackedQ4View up,
    uint64_t x, uint32_t ff, uint32_t cols, uint32_t n_tok, uint64_t out
) {
    launch_gemm_ntok_gate_up_geglu_q4_packed(
        st_from_u64(stream), to_q4_view(gate), to_q4_view(up),
        ptr_from_u64<const float>(x), ff, cols, n_tok, ptr_from_u64<float>(out)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_gemm_raw(
    uint64_t stream, int32_t qtype, uint64_t data, uint32_t rows, uint32_t cols,
    uint64_t x, uint32_t n_tok, uint32_t q_dim, uint32_t k_dim, uint32_t v_dim,
    int32_t split_qkv, uint64_t out0, uint64_t out1, uint64_t out2
) {
    launch_gemm_raw(
        st_from_u64(stream), qtype, ptr_from_u64<const uint8_t>(data), rows, cols,
        ptr_from_u64<const float>(x), n_tok, q_dim, k_dim, v_dim, split_qkv,
        ptr_from_u64<float>(out0), ptr_from_u64<float>(out1), ptr_from_u64<float>(out2)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_moe_grouped_q4_ntok(
    uint64_t stream, uint64_t topk_experts, uint64_t topk_weights,
    uint32_t n_tok, uint32_t top_k, uint32_t n_experts, uint32_t d, uint32_t moe_ff,
    uint64_t x_moe, uint64_t moe_g_qs, uint64_t moe_g_sc,
    uint64_t moe_u_qs, uint64_t moe_u_sc, uint64_t moe_d_qs, uint64_t moe_d_sc,
    uint64_t plan_ptr, uint64_t moe_slot_inter, uint64_t moe_slot_out, uint64_t moe_acc
) {
    launch_moe_grouped_q4_ntok(
        st_from_u64(stream), ptr_from_u64<const int32_t>(topk_experts), ptr_from_u64<const float>(topk_weights),
        n_tok, top_k, n_experts, d, moe_ff, ptr_from_u64<const float>(x_moe),
        ptr_from_u64<const uint4>(moe_g_qs), ptr_from_u64<const __half>(moe_g_sc),
        ptr_from_u64<const uint4>(moe_u_qs), ptr_from_u64<const __half>(moe_u_sc),
        ptr_from_u64<const uint4>(moe_d_qs), ptr_from_u64<const __half>(moe_d_sc),
        ptr_from_u64<MoeVerifyPlan>(plan_ptr), ptr_from_u64<float>(moe_slot_inter),
        ptr_from_u64<float>(moe_slot_out), ptr_from_u64<float>(moe_acc)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_prefill_warmup(uint64_t stream) {
    launch_prefill_warmup(st_from_u64(stream));
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_lm_head_final_norm(
    uint64_t stream, uint64_t inp_l, uint64_t output_norm,
    uint32_t d, uint32_t n_tok, float eps, uint64_t h_final
) {
    launch_lm_head_final_norm(
        st_from_u64(stream), ptr_from_u64<const float>(inp_l),
        ptr_from_u64<const float>(output_norm), d, n_tok, eps, ptr_from_u64<float>(h_final)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_lm_head_q6k_argmax(
    uint64_t stream, struct LoopyCudaPackedQ6KView lm_head, uint64_t h_final, uint32_t n_tok,
    uint64_t partial_vals, uint64_t partial_idxs, uint64_t out_tokens, uint64_t state_ptr, int32_t update_state
) {
    launch_lm_head_q6k_argmax(
        st_from_u64(stream), to_q6_view(lm_head), ptr_from_u64<const float>(h_final), n_tok,
        ptr_from_u64<float>(partial_vals), ptr_from_u64<uint32_t>(partial_idxs),
        ptr_from_u64<uint32_t>(out_tokens), ptr_from_u64<DeviceStepState>(state_ptr), update_state
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_lm_head_raw_argmax(
    uint64_t stream, int32_t qtype, uint64_t data, uint32_t rows, uint32_t cols,
    uint64_t h_final, uint32_t n_tok, uint64_t partial_vals, uint64_t partial_idxs,
    uint64_t out_tokens, uint64_t state_ptr, int32_t update_state
) {
    launch_lm_head_raw_argmax(
        st_from_u64(stream), qtype, ptr_from_u64<const uint8_t>(data), rows, cols,
        ptr_from_u64<const float>(h_final), n_tok,
        ptr_from_u64<float>(partial_vals), ptr_from_u64<uint32_t>(partial_idxs),
        ptr_from_u64<uint32_t>(out_tokens), ptr_from_u64<DeviceStepState>(state_ptr), update_state
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_lm_head_q6k_logits(
    uint64_t stream, struct LoopyCudaPackedQ6KView lm_head, uint64_t h_final,
    uint32_t n_tok, float softcap, uint64_t logits
) {
    launch_lm_head_q6k_logits(
        st_from_u64(stream), to_q6_view(lm_head), ptr_from_u64<const float>(h_final),
        n_tok, softcap, ptr_from_u64<float>(logits)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_lm_head_raw_logits(
    uint64_t stream, int32_t qtype, uint64_t data, uint32_t rows, uint32_t cols,
    uint64_t h_final, uint32_t n_tok, float softcap, uint64_t logits
) {
    launch_lm_head_raw_logits(
        st_from_u64(stream), qtype, ptr_from_u64<const uint8_t>(data), rows, cols,
        ptr_from_u64<const float>(h_final), n_tok, softcap, ptr_from_u64<float>(logits)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_assistant_concat_embd_and_h(
    uint64_t stream, int32_t embd_qtype, uint64_t embd_raw, struct LoopyCudaPackedQ4View embd_q4,
    int32_t embd_is_packed_q4, uint32_t vocab_size, uint32_t d_out, float scale,
    uint64_t draft_tokens, uint32_t step, uint64_t h_prev, uint64_t xh
) {
    launch_assistant_concat_embd_and_h(
        st_from_u64(stream), embd_qtype, ptr_from_u64<const uint8_t>(embd_raw),
        to_q4_view(embd_q4), embd_is_packed_q4, vocab_size, d_out, scale,
        ptr_from_u64<const uint32_t>(draft_tokens), step, ptr_from_u64<const float>(h_prev),
        ptr_from_u64<float>(xh)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_scale_add_res(
    uint64_t stream, uint64_t a, uint64_t res, float scale, uint32_t count, uint64_t out
) {
    launch_scale_add_res(st_from_u64(stream), ptr_from_u64<const float>(a), ptr_from_u64<const float>(res), scale, count, ptr_from_u64<float>(out));
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_assistant_shortlist_argmax_conf(
    uint64_t stream, int32_t embd_qtype, uint64_t embd_raw, struct LoopyCudaPackedQ4View embd_q4,
    int32_t embd_is_packed_q4, uint32_t d, uint64_t shortlist_ids, uint32_t shortlist_len,
    uint64_t out_norm, uint64_t shortlist_logits, uint32_t step, uint64_t draft_tokens, uint64_t draft_probs
) {
    launch_assistant_shortlist_argmax_conf(
        st_from_u64(stream), embd_qtype, ptr_from_u64<const uint8_t>(embd_raw),
        to_q4_view(embd_q4), embd_is_packed_q4, d,
        ptr_from_u64<const uint32_t>(shortlist_ids), shortlist_len,
        ptr_from_u64<const float>(out_norm), ptr_from_u64<float>(shortlist_logits),
        step, ptr_from_u64<uint32_t>(draft_tokens), ptr_from_u64<float>(draft_probs)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

// Qwen4 quantized kernel wrappers
int32_t loopy_cuda_repack_q8_0(
    uint64_t stream, uint64_t raw_src, uint64_t dst_qs, uint64_t dst_scales,
    uint32_t n_rows, uint32_t n_blocks, uint32_t dst_row_offset
) {
    launch_repack_q8_0_raw_to_cuda(
        st_from_u64(stream), ptr_from_u64<const uint8_t>(raw_src),
        ptr_from_u64<uint4>(dst_qs), ptr_from_u64<__half>(dst_scales),
        n_rows, n_blocks, dst_row_offset
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_repack_q4_k(
    uint64_t stream, uint64_t raw_src, uint64_t dst_qs, uint64_t dst_scales, uint64_t dst_dm,
    uint32_t n_rows, uint32_t n_blocks, uint32_t dst_row_offset
) {
    launch_repack_q4_k_raw_to_cuda(
        st_from_u64(stream), ptr_from_u64<const uint8_t>(raw_src),
        ptr_from_u64<uint4>(dst_qs), ptr_from_u64<uint32_t>(dst_scales), ptr_from_u64<__half2>(dst_dm),
        n_rows, n_blocks, dst_row_offset
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_quant_warmup(uint64_t stream) {
    launch_qwen4_quant_warmup(st_from_u64(stream));
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_embed_lookup_q8_0(
    uint64_t stream, uint64_t embd_qs, uint64_t embd_scales, uint32_t vocab_size, uint32_t d,
    uint64_t tok_ids, uint32_t n_tok, uint64_t state_ptr, uint32_t imm_tok_id, int32_t indirect, uint64_t out
) {
    launch_embed_lookup_q8_0(
        st_from_u64(stream), ptr_from_u64<const uint4>(embd_qs), ptr_from_u64<const __half>(embd_scales),
        vocab_size, d, ptr_from_u64<const uint32_t>(tok_ids), n_tok,
        ptr_from_u64<const DeviceStepState>(state_ptr), imm_tok_id, indirect, ptr_from_u64<float>(out)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_lm_head_q8_0_argmax(
    uint64_t stream, uint64_t w_qs, uint64_t w_scales, uint32_t n_rows, uint32_t n_cols,
    uint64_t x, uint32_t n_tok, uint64_t partial_vals, uint64_t partial_idxs,
    uint64_t out_tokens, uint64_t state_ptr, int32_t update_state
) {
    launch_lm_head_q8_0_argmax(
        st_from_u64(stream), ptr_from_u64<const uint4>(w_qs), ptr_from_u64<const __half>(w_scales),
        n_rows, n_cols, ptr_from_u64<const float>(x), n_tok,
        ptr_from_u64<float>(partial_vals), ptr_from_u64<uint32_t>(partial_idxs),
        ptr_from_u64<uint32_t>(out_tokens), ptr_from_u64<DeviceStepState>(state_ptr), update_state
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_lm_head_q8_0_argmax_fused(
    uint64_t stream, uint64_t w_qs, uint64_t w_scales, uint32_t n_rows, uint32_t n_cols,
    uint64_t x, uint32_t n_tok, uint64_t partial_vals, uint64_t partial_idxs,
    uint64_t out_tokens, uint64_t state_ptr, int32_t update_state, uint64_t lmh_done
) {
    launch_lm_head_q8_0_argmax_fused(
        st_from_u64(stream), ptr_from_u64<const uint4>(w_qs), ptr_from_u64<const __half>(w_scales),
        n_rows, n_cols, ptr_from_u64<const float>(x), n_tok,
        ptr_from_u64<float>(partial_vals), ptr_from_u64<uint32_t>(partial_idxs),
        ptr_from_u64<uint32_t>(out_tokens), ptr_from_u64<DeviceStepState>(state_ptr), update_state,
        ptr_from_u64<unsigned int>(lmh_done)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_split_q8_0_bitplane4(
    uint64_t stream, uint64_t w_qs, uint64_t w_scales, uint32_t n_rows, uint32_t n_cols,
    uint64_t w_hi_out, uint64_t r_norm_out
) {
    launch_qwen4_split_q8_0_bitplane4(
        st_from_u64(stream), ptr_from_u64<const uint4>(w_qs), ptr_from_u64<const __half>(w_scales),
        n_rows, n_cols, ptr_from_u64<uint32_t>(w_hi_out), ptr_from_u64<__half>(r_norm_out)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_lm_head_q8_0_argmax_prune4(
    uint64_t stream, uint64_t w_qs, uint64_t w_scales, uint64_t w_hi, uint64_t w_r_norm,
    uint32_t n_rows, uint32_t n_cols, uint64_t x, uint32_t n_tok, uint64_t seed_tok_ids,
    uint64_t x_norm_tmp, uint64_t lb_u32_tmp, uint64_t partial_vals, uint64_t partial_idxs,
    uint64_t out_tokens, uint64_t state_ptr, int32_t update_state, uint64_t lmh_done
) {
    launch_lm_head_q8_0_argmax_prune4(
        st_from_u64(stream), ptr_from_u64<const uint4>(w_qs), ptr_from_u64<const __half>(w_scales),
        ptr_from_u64<const uint32_t>(w_hi), ptr_from_u64<const __half>(w_r_norm),
        n_rows, n_cols, ptr_from_u64<const float>(x), n_tok,
        ptr_from_u64<const uint32_t>(seed_tok_ids),
        ptr_from_u64<float>(x_norm_tmp), ptr_from_u64<uint32_t>(lb_u32_tmp),
        ptr_from_u64<float>(partial_vals), ptr_from_u64<uint32_t>(partial_idxs),
        ptr_from_u64<uint32_t>(out_tokens), ptr_from_u64<DeviceStepState>(state_ptr), update_state,
        ptr_from_u64<unsigned int>(lmh_done)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_lm_head_q8_0_logits(
    uint64_t stream, uint64_t w_qs, uint64_t w_scales, uint32_t n_rows, uint32_t n_cols,
    uint64_t x, uint32_t n_tok, uint64_t logits
) {
    launch_lm_head_q8_0_logits(
        st_from_u64(stream), ptr_from_u64<const uint4>(w_qs), ptr_from_u64<const __half>(w_scales),
        n_rows, n_cols, ptr_from_u64<const float>(x), n_tok, ptr_from_u64<float>(logits)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q8_0_gemm_packed(
    uint64_t stream, uint64_t w_qs, uint64_t w_scales, uint32_t n_rows, uint32_t n_cols,
    uint64_t x, uint32_t n_tok, uint64_t out
) {
    launch_q8_0_gemm_packed(
        st_from_u64(stream), ptr_from_u64<const uint4>(w_qs), ptr_from_u64<const __half>(w_scales),
        n_rows, n_cols, ptr_from_u64<const float>(x), n_tok, ptr_from_u64<float>(out)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q4_k_gemm_packed(
    uint64_t stream, uint64_t w_qs, uint64_t w_scales, uint64_t w_dm, uint32_t n_rows, uint32_t n_cols,
    uint64_t x, uint32_t n_tok, uint64_t out
) {
    launch_q4_k_gemm_packed(
        st_from_u64(stream), ptr_from_u64<const uint4>(w_qs), ptr_from_u64<const uint32_t>(w_scales),
        ptr_from_u64<const __half2>(w_dm), n_rows, n_cols, ptr_from_u64<const float>(x), n_tok,
        ptr_from_u64<float>(out)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_q6_k_gemm_packed(
    uint64_t stream, struct LoopyCudaPackedQ6KView w, uint64_t x, uint32_t n_tok, uint64_t out
) {
    launch_q6_k_gemm_packed(
        st_from_u64(stream), to_q6_view(w), ptr_from_u64<const float>(x), n_tok, ptr_from_u64<float>(out)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_bf16_gemm(
    uint64_t stream, uint64_t w_bf16, uint32_t n_rows, uint32_t n_cols,
    uint64_t x, uint32_t n_tok, uint64_t out
) {
    launch_bf16_gemm(
        st_from_u64(stream), ptr_from_u64<const uint16_t>(w_bf16), n_rows, n_cols,
        ptr_from_u64<const float>(x), n_tok, ptr_from_u64<float>(out)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_f32_gemm(
    uint64_t stream, uint64_t w_f32, uint32_t n_rows, uint32_t n_cols,
    uint64_t x, uint32_t n_tok, uint64_t out
) {
    launch_f32_gemm(
        st_from_u64(stream), ptr_from_u64<const float>(w_f32), n_rows, n_cols,
        ptr_from_u64<const float>(x), n_tok, ptr_from_u64<float>(out)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_moe_routed_forward(
    uint64_t stream, uint64_t topk_experts, uint64_t topk_weights,
    uint32_t n_tok, uint32_t top_k, uint32_t n_experts, uint32_t d, uint32_t moe_ff,
    uint64_t x,
    int32_t gate_qtype, uint64_t gate_p0, uint64_t gate_p1, uint64_t gate_p2, uint64_t gate_p3,
    int32_t up_qtype, uint64_t up_p0, uint64_t up_p1, uint64_t up_p2, uint64_t up_p3,
    int32_t down_qtype, uint64_t down_p0, uint64_t down_p1, uint64_t down_p2, uint64_t down_p3,
    uint64_t plan_buf, uint64_t slot_inter, uint64_t slot_out, uint64_t moe_out
) {
    launch_qwen4_moe_routed_forward(
        st_from_u64(stream), ptr_from_u64<const int32_t>(topk_experts), ptr_from_u64<const float>(topk_weights),
        n_tok, top_k, n_experts, d, moe_ff, ptr_from_u64<const float>(x),
        gate_qtype, ptr_from_u64<const void>(gate_p0), ptr_from_u64<const void>(gate_p1),
        ptr_from_u64<const void>(gate_p2), ptr_from_u64<const void>(gate_p3),
        up_qtype, ptr_from_u64<const void>(up_p0), ptr_from_u64<const void>(up_p1),
        ptr_from_u64<const void>(up_p2), ptr_from_u64<const void>(up_p3),
        down_qtype, ptr_from_u64<const void>(down_p0), ptr_from_u64<const void>(down_p1),
        ptr_from_u64<const void>(down_p2), ptr_from_u64<const void>(down_p3),
        ptr_from_u64<void>(plan_buf), ptr_from_u64<float>(slot_inter),
        ptr_from_u64<float>(slot_out), ptr_from_u64<float>(moe_out)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

// Returns -1 when the fused path does not apply (caller runs MoE + shexp separately).
int32_t loopy_cuda_qwen4_moe_shexp_fused(
    uint64_t stream, uint64_t topk_experts, uint64_t topk_weights,
    uint32_t n_tok, uint32_t top_k, uint32_t n_experts, uint32_t d, uint32_t moe_ff,
    uint64_t x,
    int32_t gate_qtype, uint64_t gate_p0, uint64_t gate_p1, uint64_t gate_p2, uint64_t gate_p3,
    int32_t up_qtype, uint64_t up_p0, uint64_t up_p1, uint64_t up_p2, uint64_t up_p3,
    int32_t down_qtype, uint64_t down_p0, uint64_t down_p1, uint64_t down_p2, uint64_t down_p3,
    uint64_t sh_gate_inp, int32_t sh_qtype,
    uint64_t sh_g_p0, uint64_t sh_g_p1, uint64_t sh_u_p0, uint64_t sh_u_p1, uint64_t sh_d_p0, uint64_t sh_d_p1,
    uint32_t shexp_ff, uint64_t slot_inter, uint64_t moe_out
) {
    const int handled = launch_qwen4_moe_shexp_fused(
        st_from_u64(stream), ptr_from_u64<const int32_t>(topk_experts), ptr_from_u64<const float>(topk_weights),
        n_tok, top_k, n_experts, d, moe_ff, ptr_from_u64<const float>(x),
        gate_qtype, ptr_from_u64<const void>(gate_p0), ptr_from_u64<const void>(gate_p1),
        ptr_from_u64<const void>(gate_p2), ptr_from_u64<const void>(gate_p3),
        up_qtype, ptr_from_u64<const void>(up_p0), ptr_from_u64<const void>(up_p1),
        ptr_from_u64<const void>(up_p2), ptr_from_u64<const void>(up_p3),
        down_qtype, ptr_from_u64<const void>(down_p0), ptr_from_u64<const void>(down_p1),
        ptr_from_u64<const void>(down_p2), ptr_from_u64<const void>(down_p3),
        ptr_from_u64<const float>(sh_gate_inp), sh_qtype,
        ptr_from_u64<const void>(sh_g_p0), ptr_from_u64<const void>(sh_g_p1),
        ptr_from_u64<const void>(sh_u_p0), ptr_from_u64<const void>(sh_u_p1),
        ptr_from_u64<const void>(sh_d_p0), ptr_from_u64<const void>(sh_d_p1),
        shexp_ff, ptr_from_u64<float>(slot_inter), ptr_from_u64<float>(moe_out)
    );
    if (!handled) return -1;
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_moe_shexp_fused_d4(
    uint64_t stream, uint64_t topk_experts, uint64_t topk_weights,
    uint32_t n_tok, uint32_t top_k, uint32_t n_experts, uint32_t d, uint32_t moe_ff,
    uint64_t x,
    int32_t gate_qtype, uint64_t gate_p0, uint64_t gate_p1, uint64_t gate_p2, uint64_t gate_p3,
    int32_t up_qtype, uint64_t up_p0, uint64_t up_p1, uint64_t up_p2, uint64_t up_p3,
    int32_t down_qtype, uint64_t down_p0, uint64_t down_p1, uint64_t down_p2, uint64_t down_p3,
    uint64_t sh_gate_inp, int32_t sh_qtype,
    uint64_t sh_g_p0, uint64_t sh_g_p1, uint64_t sh_u_p0, uint64_t sh_u_p1, uint64_t sh_d_p0, uint64_t sh_d_p1,
    uint32_t shexp_ff, uint64_t slot_inter, uint64_t moe_out, uint64_t d4_scratch
) {
    const int handled = launch_qwen4_moe_shexp_fused_d4(
        st_from_u64(stream), ptr_from_u64<const int32_t>(topk_experts), ptr_from_u64<const float>(topk_weights),
        n_tok, top_k, n_experts, d, moe_ff, ptr_from_u64<const float>(x),
        gate_qtype, ptr_from_u64<const void>(gate_p0), ptr_from_u64<const void>(gate_p1),
        ptr_from_u64<const void>(gate_p2), ptr_from_u64<const void>(gate_p3),
        up_qtype, ptr_from_u64<const void>(up_p0), ptr_from_u64<const void>(up_p1),
        ptr_from_u64<const void>(up_p2), ptr_from_u64<const void>(up_p3),
        down_qtype, ptr_from_u64<const void>(down_p0), ptr_from_u64<const void>(down_p1),
        ptr_from_u64<const void>(down_p2), ptr_from_u64<const void>(down_p3),
        ptr_from_u64<const float>(sh_gate_inp), sh_qtype,
        ptr_from_u64<const void>(sh_g_p0), ptr_from_u64<const void>(sh_g_p1),
        ptr_from_u64<const void>(sh_u_p0), ptr_from_u64<const void>(sh_u_p1),
        ptr_from_u64<const void>(sh_d_p0), ptr_from_u64<const void>(sh_d_p1),
        shexp_ff, ptr_from_u64<float>(slot_inter), ptr_from_u64<float>(moe_out),
        ptr_from_u64<void>(d4_scratch)
    );
    if (!handled) return -1;
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_shexp_swiglu_add(
    uint64_t stream, uint64_t x, uint64_t gate_inp_shexp,
    int32_t qtype, uint64_t g_p0, uint64_t g_p1, uint64_t u_p0, uint64_t u_p1,
    uint64_t d_p0, uint64_t d_p1,
    uint32_t d, uint32_t shexp_ff, uint32_t n_tok, uint64_t shexp_inter, uint64_t out_accum
) {
    launch_qwen4_shexp_swiglu_add(
        st_from_u64(stream), ptr_from_u64<const float>(x), ptr_from_u64<const float>(gate_inp_shexp),
        qtype, ptr_from_u64<const void>(g_p0), ptr_from_u64<const void>(g_p1),
        ptr_from_u64<const void>(u_p0), ptr_from_u64<const void>(u_p1),
        ptr_from_u64<const void>(d_p0), ptr_from_u64<const void>(d_p1),
        d, shexp_ff, n_tok, ptr_from_u64<float>(shexp_inter), ptr_from_u64<float>(out_accum)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_ple_gather(
    uint64_t stream, uint64_t table, int32_t ggml_type, uint64_t row_bytes, uint64_t n_rows,
    uint32_t head_dim, uint32_t n_heads, uint32_t heads_per_ngram, uint32_t ngram_size, uint32_t eos,
    uint64_t params, uint64_t hist, uint64_t state, uint32_t start_pos, uint32_t n_tok, float scale, uint64_t out
) {
    launch_qwen4_ple_gather(
        st_from_u64(stream), ptr_from_u64<const uint8_t>(table), ggml_type, row_bytes, n_rows,
        head_dim, n_heads, heads_per_ngram, ngram_size, eos,
        ptr_from_u64<const uint64_t>(params), ptr_from_u64<uint32_t>(hist),
        ptr_from_u64<const DeviceStepState>(state), start_pos, n_tok, scale, ptr_from_u64<float>(out)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_ple_gather_window(
    uint64_t stream, uint64_t table, int32_t ggml_type, uint64_t row_bytes, uint64_t n_rows,
    uint32_t head_dim, uint32_t n_heads, uint32_t heads_per_ngram, uint32_t ngram_size, uint32_t eos,
    uint64_t params, uint64_t hist, uint64_t state, uint32_t start_pos, uint32_t n_tok, float scale, uint64_t out,
    uint64_t tok_ids
) {
    launch_qwen4_ple_gather_window(
        st_from_u64(stream), ptr_from_u64<const uint8_t>(table), ggml_type, row_bytes, n_rows,
        head_dim, n_heads, heads_per_ngram, ngram_size, eos,
        ptr_from_u64<const uint64_t>(params), ptr_from_u64<uint32_t>(hist),
        ptr_from_u64<const DeviceStepState>(state), start_pos, n_tok, scale, ptr_from_u64<float>(out),
        ptr_from_u64<const uint32_t>(tok_ids)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_ple_gather_tree3(
    uint64_t stream, uint64_t table, int32_t ggml_type, uint64_t row_bytes, uint64_t n_rows,
    uint32_t head_dim, uint32_t n_heads, uint32_t heads_per_ngram, uint32_t ngram_size, uint32_t eos,
    uint64_t params, uint64_t hist, uint64_t state, uint32_t start_pos, float scale, uint64_t out,
    uint64_t tok_ids
) {
    launch_qwen4_ple_gather_tree3(
        st_from_u64(stream), ptr_from_u64<const uint8_t>(table), ggml_type, row_bytes, n_rows,
        head_dim, n_heads, heads_per_ngram, ngram_size, eos,
        ptr_from_u64<const uint64_t>(params), ptr_from_u64<uint32_t>(hist),
        ptr_from_u64<const DeviceStepState>(state), start_pos, scale, ptr_from_u64<float>(out),
        ptr_from_u64<const uint32_t>(tok_ids)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_ple_gather_batched(
    uint64_t stream, uint64_t table, int32_t ggml_type, uint64_t row_bytes, uint64_t n_rows,
    uint32_t head_dim, uint32_t n_heads, uint32_t heads_per_ngram, uint32_t ngram_size, uint32_t eos,
    uint64_t params, uint64_t hist, uint64_t hist_slot_stride,
    uint64_t batch_pos, uint64_t batch_slots, uint64_t tok_ids,
    uint32_t n_tok, float scale, uint64_t out
) {
    launch_qwen4_ple_gather_batched(
        st_from_u64(stream), ptr_from_u64<const uint8_t>(table), ggml_type, row_bytes, n_rows,
        head_dim, n_heads, heads_per_ngram, ngram_size, eos,
        ptr_from_u64<const uint64_t>(params), ptr_from_u64<uint32_t>(hist), hist_slot_stride,
        ptr_from_u64<const uint32_t>(batch_pos), ptr_from_u64<const uint32_t>(batch_slots),
        ptr_from_u64<const uint32_t>(tok_ids), n_tok, scale, ptr_from_u64<float>(out)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

// Page-locks a read-only host range (e.g. an mmap'd GGUF table) and maps it for zero-copy
// device reads. Returns a CUDA error code; on success *out_dev_ptr is the device alias of ptr.
int32_t loopy_cuda_host_register_readonly(const void* ptr, uint64_t bytes, uint64_t* out_dev_ptr) {
    cudaError_t e = cudaHostRegister(const_cast<void*>(ptr), bytes, cudaHostRegisterMapped | cudaHostRegisterReadOnly);
    if (e != cudaSuccess) {
        cudaGetLastError();
        return static_cast<int32_t>(e);
    }
    void* dp = nullptr;
    e = cudaHostGetDevicePointer(&dp, const_cast<void*>(ptr), 0);
    if (e != cudaSuccess) {
        cudaHostUnregister(const_cast<void*>(ptr));
        cudaGetLastError();
        return static_cast<int32_t>(e);
    }
    *out_dev_ptr = reinterpret_cast<uint64_t>(dp);
    return 0;
}

int32_t loopy_cuda_host_unregister(const void* ptr) {
    return static_cast<int32_t>(cudaHostUnregister(const_cast<void*>(ptr)));
}

int32_t loopy_cuda_qwen4_hc_init(
    uint64_t stream, uint64_t embd, uint32_t n_tok, uint32_t hc, uint32_t d, uint64_t res_hc
) {
    launch_qwen4_hc_init(
        st_from_u64(stream), ptr_from_u64<const float>(embd), n_tok, hc, d, ptr_from_u64<float>(res_hc)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_grouped_rmsnorm(
    uint64_t stream, uint64_t x, uint64_t w, uint32_t n_tok, uint32_t hc, uint32_t d, float eps, uint64_t out
) {
    launch_qwen4_grouped_rmsnorm(
        st_from_u64(stream), ptr_from_u64<const float>(x), ptr_from_u64<const float>(w),
        n_tok, hc, d, eps, ptr_from_u64<float>(out)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_hc_silu_scale_split(
    uint64_t stream, uint64_t lo_inject, uint32_t n_tok, uint32_t hc, uint32_t hc_lr,
    uint64_t lo_out, uint64_t inject_out
) {
    launch_qwen4_hc_silu_scale_split(
        st_from_u64(stream), ptr_from_u64<const float>(lo_inject), n_tok, hc, hc_lr,
        ptr_from_u64<float>(lo_out), ptr_from_u64<float>(inject_out)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_hc_gate_collapse(
    uint64_t stream, uint64_t xn, uint64_t gate, uint32_t n_tok, uint32_t hc, uint32_t d, uint64_t cur_out
) {
    launch_qwen4_hc_gate_collapse(
        st_from_u64(stream), ptr_from_u64<const float>(xn), ptr_from_u64<const float>(gate),
        n_tok, hc, d, ptr_from_u64<float>(cur_out)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_hc_post_combine(
    uint64_t stream, uint64_t res_hc, uint64_t block_out, uint64_t inject,
    uint32_t n_tok, uint32_t hc, uint32_t d
) {
    launch_qwen4_hc_post_combine(
        st_from_u64(stream), ptr_from_u64<float>(res_hc), ptr_from_u64<const float>(block_out),
        ptr_from_u64<const float>(inject), n_tok, hc, d
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_hc_post_combine_rmsnorm(
    uint64_t stream, uint64_t res_hc, uint64_t block_out, uint64_t inject, uint64_t w,
    uint32_t n_tok, uint32_t hc, uint32_t d, float eps, uint64_t out
) {
    launch_qwen4_hc_post_combine_rmsnorm(
        st_from_u64(stream), ptr_from_u64<float>(res_hc), ptr_from_u64<const float>(block_out),
        ptr_from_u64<const float>(inject), ptr_from_u64<const float>(w), n_tok, hc, d, eps,
        ptr_from_u64<float>(out)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_ple_gate_norm(
    uint64_t stream, uint64_t key_raw, uint64_t value, uint64_t res_hc,
    uint64_t norm_key, uint64_t norm_query, uint64_t norm_conv,
    uint32_t n_tok, uint32_t hc, uint32_t d, float eps, uint64_t gated_out, uint64_t normed_out
) {
    launch_qwen4_ple_gate_norm(
        st_from_u64(stream), ptr_from_u64<const float>(key_raw), ptr_from_u64<const float>(value),
        ptr_from_u64<const float>(res_hc), ptr_from_u64<const float>(norm_key),
        ptr_from_u64<const float>(norm_query), ptr_from_u64<const float>(norm_conv),
        n_tok, hc, d, eps, ptr_from_u64<float>(gated_out), ptr_from_u64<float>(normed_out)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_ple_dilated_conv1d_add(
    uint64_t stream, uint64_t normed, uint64_t gated, uint64_t conv_w_f16, uint64_t ple_conv_state,
    uint32_t n_tok, uint32_t channels, uint32_t conv_kernel, uint32_t dilation,
    uint64_t batch_slots, uint64_t batch_state_stride, uint64_t res_hc
) {
    launch_qwen4_ple_dilated_conv1d_add(
        st_from_u64(stream), ptr_from_u64<const float>(normed), ptr_from_u64<const float>(gated),
        ptr_from_u64<const __half>(conv_w_f16), ptr_from_u64<float>(ple_conv_state),
        n_tok, channels, conv_kernel, dilation,
        ptr_from_u64<const uint32_t>(batch_slots), batch_state_stride, ptr_from_u64<float>(res_hc)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_ple_dilated_conv1d_add_pp(
    uint64_t stream, uint64_t normed, uint64_t gated, uint64_t conv_w_f16, uint64_t ple_conv_state,
    uint32_t n_tok, uint32_t channels, uint32_t conv_kernel, uint32_t dilation,
    uint64_t batch_slots, uint64_t batch_state_stride, uint64_t res_hc, uint64_t ple_conv_state_mid
) {
    launch_qwen4_ple_dilated_conv1d_add_pp(
        st_from_u64(stream), ptr_from_u64<const float>(normed), ptr_from_u64<const float>(gated),
        ptr_from_u64<const __half>(conv_w_f16), ptr_from_u64<float>(ple_conv_state),
        n_tok, channels, conv_kernel, dilation,
        ptr_from_u64<const uint32_t>(batch_slots), batch_state_stride, ptr_from_u64<float>(res_hc),
        ptr_from_u64<float>(ple_conv_state_mid)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_ple_dilated_conv1d_add_pp2(
    uint64_t stream, uint64_t normed, uint64_t gated, uint64_t conv_w_f16, uint64_t ple_conv_state,
    uint32_t n_tok, uint32_t channels, uint32_t conv_kernel, uint32_t dilation,
    uint64_t batch_slots, uint64_t batch_state_stride, uint64_t res_hc,
    uint64_t ple_conv_state_mid, uint64_t ple_conv_state_mid1
) {
    launch_qwen4_ple_dilated_conv1d_add_pp2(
        st_from_u64(stream), ptr_from_u64<const float>(normed), ptr_from_u64<const float>(gated),
        ptr_from_u64<const __half>(conv_w_f16), ptr_from_u64<float>(ple_conv_state),
        n_tok, channels, conv_kernel, dilation,
        ptr_from_u64<const uint32_t>(batch_slots), batch_state_stride, ptr_from_u64<float>(res_hc),
        ptr_from_u64<float>(ple_conv_state_mid), ptr_from_u64<float>(ple_conv_state_mid1)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_ple_dilated_conv1d_add_dst(
    uint64_t stream, uint64_t normed, uint64_t gated, uint64_t conv_w_f16, uint64_t ple_conv_state,
    uint32_t n_tok, uint32_t channels, uint32_t conv_kernel, uint32_t dilation,
    uint64_t batch_slots, uint64_t batch_state_stride, uint64_t res_hc,
    uint64_t ple_conv_state_dst
) {
    launch_qwen4_ple_dilated_conv1d_add_dst(
        st_from_u64(stream), ptr_from_u64<const float>(normed), ptr_from_u64<const float>(gated),
        ptr_from_u64<const __half>(conv_w_f16), ptr_from_u64<float>(ple_conv_state),
        n_tok, channels, conv_kernel, dilation,
        ptr_from_u64<const uint32_t>(batch_slots), batch_state_stride, ptr_from_u64<float>(res_hc),
        ptr_from_u64<float>(ple_conv_state_dst)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_gdn_beta_decay(
    uint64_t stream, uint64_t ba_or_beta, uint64_t alpha_in, uint64_t dt_bias, uint64_t ssm_a,
    uint32_t n_tok, uint32_t n_v_heads, uint64_t beta_out, uint64_t g_out
) {
    launch_qwen4_gdn_beta_decay(
        st_from_u64(stream), ptr_from_u64<const float>(ba_or_beta), ptr_from_u64<const float>(alpha_in),
        ptr_from_u64<const float>(dt_bias), ptr_from_u64<const float>(ssm_a),
        n_tok, n_v_heads, ptr_from_u64<float>(beta_out), ptr_from_u64<float>(g_out)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_gdn_conv1d_silu_l2norm(
    uint64_t stream, uint64_t qkv_in, uint32_t qkv_stride, uint64_t conv_w, uint64_t conv_state,
    uint32_t n_tok, uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint32_t conv_kernel, float eps, uint64_t batch_slots, uint64_t batch_state_stride,
    uint64_t q_out, uint64_t k_out, uint64_t v_out
) {
    launch_qwen4_gdn_conv1d_silu_l2norm(
        st_from_u64(stream), ptr_from_u64<const float>(qkv_in), qkv_stride,
        ptr_from_u64<const float>(conv_w), ptr_from_u64<float>(conv_state),
        n_tok, h_k, h_v, head_k_dim, head_v_dim, conv_kernel, eps,
        ptr_from_u64<const uint32_t>(batch_slots), batch_state_stride,
        ptr_from_u64<float>(q_out), ptr_from_u64<float>(k_out), ptr_from_u64<float>(v_out)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_gdn_conv1d_silu_l2norm_pp(
    uint64_t stream, uint64_t qkv_in, uint32_t qkv_stride, uint64_t conv_w, uint64_t conv_state,
    uint32_t n_tok, uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint32_t conv_kernel, float eps, uint64_t batch_slots, uint64_t batch_state_stride,
    uint64_t q_out, uint64_t k_out, uint64_t v_out, uint64_t conv_state_mid
) {
    launch_qwen4_gdn_conv1d_silu_l2norm_pp(
        st_from_u64(stream), ptr_from_u64<const float>(qkv_in), qkv_stride,
        ptr_from_u64<const float>(conv_w), ptr_from_u64<float>(conv_state),
        n_tok, h_k, h_v, head_k_dim, head_v_dim, conv_kernel, eps,
        ptr_from_u64<const uint32_t>(batch_slots), batch_state_stride,
        ptr_from_u64<float>(q_out), ptr_from_u64<float>(k_out), ptr_from_u64<float>(v_out),
        ptr_from_u64<float>(conv_state_mid)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_gdn_conv1d_silu_l2norm_pp2(
    uint64_t stream, uint64_t qkv_in, uint32_t qkv_stride, uint64_t conv_w, uint64_t conv_state,
    uint32_t n_tok, uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint32_t conv_kernel, float eps, uint64_t batch_slots, uint64_t batch_state_stride,
    uint64_t q_out, uint64_t k_out, uint64_t v_out, uint64_t conv_state_mid, uint64_t conv_state_mid1
) {
    launch_qwen4_gdn_conv1d_silu_l2norm_pp2(
        st_from_u64(stream), ptr_from_u64<const float>(qkv_in), qkv_stride,
        ptr_from_u64<const float>(conv_w), ptr_from_u64<float>(conv_state),
        n_tok, h_k, h_v, head_k_dim, head_v_dim, conv_kernel, eps,
        ptr_from_u64<const uint32_t>(batch_slots), batch_state_stride,
        ptr_from_u64<float>(q_out), ptr_from_u64<float>(k_out), ptr_from_u64<float>(v_out),
        ptr_from_u64<float>(conv_state_mid), ptr_from_u64<float>(conv_state_mid1)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_gdn_wy_prefill(
    uint64_t stream, uint64_t q, uint64_t k, uint64_t v, uint64_t g, uint64_t beta, uint64_t ssm_state,
    uint32_t n_tok, uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim, uint64_t out
) {
    launch_qwen4_gdn_wy_prefill(
        st_from_u64(stream), ptr_from_u64<const float>(q), ptr_from_u64<const float>(k),
        ptr_from_u64<const float>(v), ptr_from_u64<const float>(g), ptr_from_u64<const float>(beta),
        ptr_from_u64<float>(ssm_state), n_tok, h_k, h_v, head_k_dim, head_v_dim, ptr_from_u64<float>(out)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_gdn_recurrence(
    uint64_t stream, uint64_t q, uint64_t k, uint64_t v, uint64_t g, uint64_t beta, uint64_t ssm_state,
    uint32_t n_tok, uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint64_t batch_slots, uint64_t batch_state_stride, uint64_t out
) {
    launch_qwen4_gdn_recurrence(
        st_from_u64(stream), ptr_from_u64<const float>(q), ptr_from_u64<const float>(k),
        ptr_from_u64<const float>(v), ptr_from_u64<const float>(g), ptr_from_u64<const float>(beta),
        ptr_from_u64<float>(ssm_state), n_tok, h_k, h_v, head_k_dim, head_v_dim,
        ptr_from_u64<const uint32_t>(batch_slots), batch_state_stride, ptr_from_u64<float>(out)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_gdn_recurrence_gated(
    uint64_t stream, uint64_t q, uint64_t k, uint64_t v, uint64_t g, uint64_t beta, uint64_t ssm_state,
    uint32_t n_tok, uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint64_t batch_slots, uint64_t batch_state_stride, uint64_t out,
    uint64_t z, uint32_t z_stride, uint32_t z_offset, uint64_t ssm_norm, float eps, uint64_t gdn_done
) {
    launch_qwen4_gdn_recurrence_gated(
        st_from_u64(stream), ptr_from_u64<const float>(q), ptr_from_u64<const float>(k),
        ptr_from_u64<const float>(v), ptr_from_u64<const float>(g), ptr_from_u64<const float>(beta),
        ptr_from_u64<float>(ssm_state), n_tok, h_k, h_v, head_k_dim, head_v_dim,
        ptr_from_u64<const uint32_t>(batch_slots), batch_state_stride, ptr_from_u64<float>(out),
        ptr_from_u64<const float>(z), z_stride, z_offset,
        ptr_from_u64<const float>(ssm_norm), eps, ptr_from_u64<unsigned int>(gdn_done)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_gdn_recurrence_gated_pp(
    uint64_t stream, uint64_t q, uint64_t k, uint64_t v, uint64_t g, uint64_t beta, uint64_t ssm_state,
    uint32_t n_tok, uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint64_t batch_slots, uint64_t batch_state_stride, uint64_t out,
    uint64_t z, uint32_t z_stride, uint32_t z_offset, uint64_t ssm_norm, float eps, uint64_t gdn_done,
    uint64_t ssm_state_mid
) {
    launch_qwen4_gdn_recurrence_gated_pp(
        st_from_u64(stream), ptr_from_u64<const float>(q), ptr_from_u64<const float>(k),
        ptr_from_u64<const float>(v), ptr_from_u64<const float>(g), ptr_from_u64<const float>(beta),
        ptr_from_u64<float>(ssm_state), n_tok, h_k, h_v, head_k_dim, head_v_dim,
        ptr_from_u64<const uint32_t>(batch_slots), batch_state_stride, ptr_from_u64<float>(out),
        ptr_from_u64<const float>(z), z_stride, z_offset,
        ptr_from_u64<const float>(ssm_norm), eps, ptr_from_u64<unsigned int>(gdn_done),
        ptr_from_u64<float>(ssm_state_mid)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_gdn_recurrence_gated_pp2(
    uint64_t stream, uint64_t q, uint64_t k, uint64_t v, uint64_t g, uint64_t beta, uint64_t ssm_state,
    uint32_t n_tok, uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint64_t batch_slots, uint64_t batch_state_stride, uint64_t out,
    uint64_t z, uint32_t z_stride, uint32_t z_offset, uint64_t ssm_norm, float eps, uint64_t gdn_done,
    uint64_t ssm_state_mid, uint64_t ssm_state_mid1
) {
    launch_qwen4_gdn_recurrence_gated_pp2(
        st_from_u64(stream), ptr_from_u64<const float>(q), ptr_from_u64<const float>(k),
        ptr_from_u64<const float>(v), ptr_from_u64<const float>(g), ptr_from_u64<const float>(beta),
        ptr_from_u64<float>(ssm_state), n_tok, h_k, h_v, head_k_dim, head_v_dim,
        ptr_from_u64<const uint32_t>(batch_slots), batch_state_stride, ptr_from_u64<float>(out),
        ptr_from_u64<const float>(z), z_stride, z_offset,
        ptr_from_u64<const float>(ssm_norm), eps, ptr_from_u64<unsigned int>(gdn_done),
        ptr_from_u64<float>(ssm_state_mid), ptr_from_u64<float>(ssm_state_mid1)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_gdn_recurrence_gated_dst(
    uint64_t stream, uint64_t q, uint64_t k, uint64_t v, uint64_t g, uint64_t beta, uint64_t ssm_state,
    uint32_t n_tok, uint32_t h_k, uint32_t h_v, uint32_t head_k_dim, uint32_t head_v_dim,
    uint64_t batch_slots, uint64_t batch_state_stride, uint64_t out,
    uint64_t z, uint32_t z_stride, uint32_t z_offset, uint64_t ssm_norm, float eps, uint64_t gdn_done,
    uint64_t ssm_state_dst
) {
    launch_qwen4_gdn_recurrence_gated_dst(
        st_from_u64(stream), ptr_from_u64<const float>(q), ptr_from_u64<const float>(k),
        ptr_from_u64<const float>(v), ptr_from_u64<const float>(g), ptr_from_u64<const float>(beta),
        ptr_from_u64<float>(ssm_state), n_tok, h_k, h_v, head_k_dim, head_v_dim,
        ptr_from_u64<const uint32_t>(batch_slots), batch_state_stride, ptr_from_u64<float>(out),
        ptr_from_u64<const float>(z), z_stride, z_offset,
        ptr_from_u64<const float>(ssm_norm), eps, ptr_from_u64<unsigned int>(gdn_done),
        ptr_from_u64<float>(ssm_state_dst)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_gdn_sigmoid_gated_rmsnorm(
    uint64_t stream, uint64_t out, uint64_t z, uint32_t z_stride, uint32_t z_offset, uint64_t ssm_norm,
    uint32_t n_tok, uint32_t h_v, uint32_t head_v_dim, float eps, uint64_t dst
) {
    launch_qwen4_gdn_sigmoid_gated_rmsnorm(
        st_from_u64(stream), ptr_from_u64<const float>(out), ptr_from_u64<const float>(z),
        z_stride, z_offset, ptr_from_u64<const float>(ssm_norm),
        n_tok, h_v, head_v_dim, eps, ptr_from_u64<float>(dst)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_qsa_qknorm_rope_kvwrite(
    uint64_t stream, uint64_t q_full, uint64_t k, uint64_t v, uint64_t q_norm, uint64_t k_norm,
    uint64_t kv_k, uint64_t kv_v, uint32_t n_tok, uint32_t n_heads, uint32_t n_kv,
    uint32_t head_dim, uint32_t rope_dim, float rope_theta, float eps,
    uint32_t imm_start_pos, uint64_t state, int32_t indirect_pos,
    uint64_t batch_pos, uint64_t batch_k_offsets, uint64_t batch_v_offsets,
    uint64_t q_out, uint64_t gate_out
) {
    launch_qwen4_qsa_qknorm_rope_kvwrite(
        st_from_u64(stream), ptr_from_u64<const float>(q_full), ptr_from_u64<const float>(k),
        ptr_from_u64<const float>(v), ptr_from_u64<const float>(q_norm), ptr_from_u64<const float>(k_norm),
        ptr_from_u64<__half>(kv_k), ptr_from_u64<__half>(kv_v),
        n_tok, n_heads, n_kv, head_dim, rope_dim, rope_theta, eps,
        imm_start_pos, ptr_from_u64<const DeviceStepState>(state), indirect_pos,
        ptr_from_u64<const uint32_t>(batch_pos), ptr_from_u64<const uint64_t>(batch_k_offsets),
        ptr_from_u64<const uint64_t>(batch_v_offsets),
        ptr_from_u64<float>(q_out), ptr_from_u64<float>(gate_out)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_qsa_qknorm_rope_kvwrite_packed(
    uint64_t stream, uint64_t q_full, uint64_t k, uint64_t v, uint64_t q_norm, uint64_t k_norm,
    uint64_t kv_k, uint64_t kv_v, uint32_t n_tok, uint32_t n_heads, uint32_t n_kv,
    uint32_t head_dim, uint32_t rope_dim, float rope_theta, float eps,
    uint32_t imm_start_pos, uint64_t state, int32_t indirect_pos,
    uint64_t batch_pos, uint64_t batch_k_offsets, uint64_t batch_v_offsets,
    uint64_t q_out, uint64_t gate_out, uint32_t qkv_stride
) {
    launch_qwen4_qsa_qknorm_rope_kvwrite_packed(
        st_from_u64(stream), ptr_from_u64<const float>(q_full), ptr_from_u64<const float>(k),
        ptr_from_u64<const float>(v), ptr_from_u64<const float>(q_norm), ptr_from_u64<const float>(k_norm),
        ptr_from_u64<__half>(kv_k), ptr_from_u64<__half>(kv_v),
        n_tok, n_heads, n_kv, head_dim, rope_dim, rope_theta, eps,
        imm_start_pos, ptr_from_u64<const DeviceStepState>(state), indirect_pos,
        ptr_from_u64<const uint32_t>(batch_pos), ptr_from_u64<const uint64_t>(batch_k_offsets),
        ptr_from_u64<const uint64_t>(batch_v_offsets),
        ptr_from_u64<float>(q_out), ptr_from_u64<float>(gate_out), qkv_stride
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_qsa_sigmoid_gate(
    uint64_t stream, uint64_t attn_out, uint64_t gate, uint32_t count
) {
    launch_qwen4_qsa_sigmoid_gate(
        st_from_u64(stream), ptr_from_u64<float>(attn_out), ptr_from_u64<const float>(gate), count
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_qsa_indexer_update_pool(
    uint64_t stream, uint64_t k_raw_in, uint64_t indexer_k_norm, uint64_t k_raw_cache, uint64_t k_pool_cache,
    uint32_t n_tok, uint32_t indexer_head_dim, uint32_t kpool, uint32_t rope_dim, float rope_theta, float eps,
    uint32_t imm_start_pos, uint64_t state, int32_t indirect_pos,
    uint64_t batch_pos, uint64_t batch_slots, uint64_t kraw_slot_stride, uint64_t kpool_slot_stride
) {
    launch_qwen4_qsa_indexer_update_pool(
        st_from_u64(stream), ptr_from_u64<const float>(k_raw_in), ptr_from_u64<const float>(indexer_k_norm),
        ptr_from_u64<float>(k_raw_cache), ptr_from_u64<float>(k_pool_cache),
        n_tok, indexer_head_dim, kpool, rope_dim, rope_theta, eps,
        imm_start_pos, ptr_from_u64<const DeviceStepState>(state), indirect_pos,
        ptr_from_u64<const uint32_t>(batch_pos), ptr_from_u64<const uint32_t>(batch_slots),
        kraw_slot_stride, kpool_slot_stride
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_qsa_indexer_topk_and_attn(
    uint64_t stream, uint64_t q_idx_in, uint64_t indexer_q_norm, uint64_t k_pool_cache,
    uint64_t q_attn, uint64_t kv_k, uint64_t kv_v,
    uint32_t n_tok, uint32_t n_heads, uint32_t n_kv, uint32_t head_dim,
    uint32_t indexer_n_heads, uint32_t indexer_head_dim, uint32_t kpool, uint32_t indexer_top_k,
    uint32_t rope_dim, float rope_theta, float eps, float attn_scale,
    uint32_t imm_start_pos, uint64_t state, int32_t indirect_pos,
    uint64_t batch_pos, uint64_t batch_k_offsets, uint64_t batch_v_offsets,
    uint64_t batch_slots, uint64_t kpool_slot_stride,
    uint32_t max_blocks, uint64_t block_scores_scratch, uint64_t top_blocks_scratch, uint64_t attn_out
) {
    launch_qwen4_qsa_indexer_topk_and_attn(
        st_from_u64(stream), ptr_from_u64<const float>(q_idx_in), ptr_from_u64<const float>(indexer_q_norm),
        ptr_from_u64<const float>(k_pool_cache), ptr_from_u64<const float>(q_attn),
        ptr_from_u64<const __half>(kv_k), ptr_from_u64<const __half>(kv_v),
        n_tok, n_heads, n_kv, head_dim, indexer_n_heads, indexer_head_dim, kpool, indexer_top_k,
        rope_dim, rope_theta, eps, attn_scale, imm_start_pos,
        ptr_from_u64<const DeviceStepState>(state), indirect_pos,
        ptr_from_u64<const uint32_t>(batch_pos), ptr_from_u64<const uint64_t>(batch_k_offsets),
        ptr_from_u64<const uint64_t>(batch_v_offsets),
        ptr_from_u64<const uint32_t>(batch_slots), kpool_slot_stride,
        max_blocks, ptr_from_u64<float>(block_scores_scratch), ptr_from_u64<int32_t>(top_blocks_scratch),
        ptr_from_u64<float>(attn_out)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_qsa_indexer_topk_and_attn_gated(
    uint64_t stream, uint64_t q_idx_in, uint64_t indexer_q_norm, uint64_t k_pool_cache,
    uint64_t q_attn, uint64_t kv_k, uint64_t kv_v,
    uint32_t n_tok, uint32_t n_heads, uint32_t n_kv, uint32_t head_dim,
    uint32_t indexer_n_heads, uint32_t indexer_head_dim, uint32_t kpool, uint32_t indexer_top_k,
    uint32_t rope_dim, float rope_theta, float eps, float attn_scale,
    uint32_t imm_start_pos, uint64_t state, int32_t indirect_pos,
    uint64_t batch_pos, uint64_t batch_k_offsets, uint64_t batch_v_offsets,
    uint64_t batch_slots, uint64_t kpool_slot_stride,
    uint32_t max_blocks, uint64_t block_scores_scratch, uint64_t top_blocks_scratch, uint64_t attn_out,
    uint64_t gate
) {
    launch_qwen4_qsa_indexer_topk_and_attn_gated(
        st_from_u64(stream), ptr_from_u64<const float>(q_idx_in), ptr_from_u64<const float>(indexer_q_norm),
        ptr_from_u64<const float>(k_pool_cache), ptr_from_u64<const float>(q_attn),
        ptr_from_u64<const __half>(kv_k), ptr_from_u64<const __half>(kv_v),
        n_tok, n_heads, n_kv, head_dim, indexer_n_heads, indexer_head_dim, kpool, indexer_top_k,
        rope_dim, rope_theta, eps, attn_scale, imm_start_pos,
        ptr_from_u64<const DeviceStepState>(state), indirect_pos,
        ptr_from_u64<const uint32_t>(batch_pos), ptr_from_u64<const uint64_t>(batch_k_offsets),
        ptr_from_u64<const uint64_t>(batch_v_offsets),
        ptr_from_u64<const uint32_t>(batch_slots), kpool_slot_stride,
        max_blocks, ptr_from_u64<float>(block_scores_scratch), ptr_from_u64<int32_t>(top_blocks_scratch),
        ptr_from_u64<float>(attn_out), ptr_from_u64<const float>(gate)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_router_softmax_topk(
    uint64_t stream, uint64_t logits, uint32_t n_tok, uint32_t n_experts, uint32_t top_k,
    uint64_t topk_experts, uint64_t topk_weights
) {
    launch_qwen4_router_softmax_topk(
        st_from_u64(stream), ptr_from_u64<const float>(logits), n_tok, n_experts, top_k,
        ptr_from_u64<int32_t>(topk_experts), ptr_from_u64<float>(topk_weights)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t loopy_cuda_qwen4_mtp_eh_concat(
    uint64_t stream, uint64_t embd, uint64_t h_nextn, uint64_t enorm_w, uint64_t hnorm_w,
    uint32_t n_tok, uint32_t hc, uint32_t d, float eps, uint64_t out_concat
) {
    launch_qwen4_mtp_eh_concat(
        st_from_u64(stream), ptr_from_u64<const float>(embd), ptr_from_u64<const float>(h_nextn),
        ptr_from_u64<const float>(enorm_w), ptr_from_u64<const float>(hnorm_w),
        n_tok, hc, d, eps, ptr_from_u64<float>(out_concat)
    );
    return static_cast<int32_t>(cudaGetLastError());
}

} // extern "C"
