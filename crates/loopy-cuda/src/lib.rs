pub mod error;
pub mod glimmer_layout;
pub mod inkling2_attn;
pub mod inkling2_layout;
pub mod inkling2_prefill_host;
pub mod mmap_advice;
pub mod pack;

#[cfg(feature = "cuda")]
pub mod buffer;
#[cfg(feature = "cuda")]
pub mod device;
#[cfg(feature = "cuda")]
pub mod ffi;
#[cfg(feature = "cuda")]
pub mod glimmer;
#[cfg(feature = "cuda")]
pub mod graph;
#[cfg(feature = "cuda")]
pub mod inkling2;
#[cfg(feature = "cuda")]
pub mod inkling2_batch;
#[cfg(feature = "cuda")]
pub mod inkling2_dspark;
#[cfg(feature = "cuda")]
pub mod inkling2_mega;
#[cfg(feature = "cuda")]
pub mod inkling2_prefill;
#[cfg(feature = "cuda")]
pub mod kernels;
#[cfg(feature = "cuda")]
pub mod qwen4_dflash;
#[cfg(feature = "cuda")]
pub mod qwen4_ref;

pub use error::{CudaError, Result};
pub use mmap_advice::{
    available_host_ram_bytes, evict_file_cache_outside, evict_uploaded_tensor_pages,
    is_file_backed_mmap, optimize_mmap_for_host_table, total_host_ram_bytes, MmapOptimizeReport,
};
pub use pack::{
    dequant_cuda_q4_block_ref, dequant_cuda_q6_k_block_ref, pack_f32_to_f16_bytes,
    pack_q4_0_block_to_cuda, pack_q4_0_matrix_to_cuda, pack_q6_k_matrix_to_cuda,
    pack_q8_0_row_to_cuda_q4_0, unpack_cuda_q4_pair_f16_bits, CudaPackedQ4_0, CudaPackedQ6K,
    CUDA_Q4_BLOCK_BYTES, CUDA_Q6K_BLOCK_SIZE, CUDA_Q6K_D_BYTES, CUDA_Q6K_QH_BYTES,
    CUDA_Q6K_QL_BYTES, CUDA_Q6K_SCALES_BYTES,
};

#[cfg(feature = "cuda")]
pub use buffer::{CudaBuffer, CudaBufferView, HostRegistration, PinnedHostBuffer};
#[cfg(feature = "cuda")]
pub use device::{profiler_start, profiler_stop, CudaDevice, CudaDeviceInfo, CudaEvent, CudaStream};
#[cfg(feature = "cuda")]
pub use qwen4_ref::{gpu_ref_dequant, gpu_ref_math, gpu_ref_matvec, GpuQwen4Ref};
#[cfg(feature = "cuda")]
pub use graph::{CudaCondHandle, CudaCondType, CudaGraph, CudaGraphExec, GraphCapture};
#[cfg(feature = "cuda")]
pub use ffi::{
    Qwen4CondAdaptiveState, Qwen4CondK2State, Qwen4CondLoopState, Qwen4DraftTop2,
    Qwen4QsaCommitDesc, QWEN4_DRAFT_TOP2_PARTIAL_BYTES,
};
#[cfg(feature = "cuda")]
pub use kernels::{
    CudaKernels, CudaMoeVerifyPlan, CudaPackedQ4View, CudaPackedQ6KView, CudaQuantType,
    CudaQwen4MoeWeightView, DeviceStepState, MAX_ATTN_SPLITS, MAX_BATCH_SEQS, MAX_VERIFY_TOKENS,
    MOE_MAX_EXPERTS, MOE_MAX_TOP_K, MOE_PREFILL_MAX_PAIRS, QWEN4_MAX_EXPERTS,
    QWEN4_MOE_PLAN_BYTES,
};
