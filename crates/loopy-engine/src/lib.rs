pub mod error;
pub mod glimmer_spec;
pub mod profiler;
pub mod qwen4_spec_policy;
pub mod speculative;

#[cfg(target_os = "macos")]
pub mod assistant;
#[cfg(target_os = "macos")]
pub mod batch;
#[cfg(target_os = "macos")]
pub mod gemma4;
#[cfg(target_os = "macos")]
pub mod glimmer;
#[cfg(target_os = "macos")]
pub mod glimmer_weights;
#[cfg(target_os = "macos")]
pub mod kv_cache;
#[cfg(target_os = "macos")]
pub mod kv_offload;
#[cfg(target_os = "macos")]
pub mod weights;
#[cfg(target_os = "macos")]
pub mod inkling2;
#[cfg(target_os = "macos")]
pub mod inkling2_batch;
#[cfg(target_os = "macos")]
pub mod inkling2_dspark;
#[cfg(target_os = "macos")]
pub mod inkling2_weights;
#[cfg(target_os = "macos")]
pub mod qwen4;
#[cfg(target_os = "macos")]
pub mod qwen4_batch;
#[cfg(target_os = "macos")]
pub mod qwen4_weights;

#[cfg(not(target_os = "macos"))]
pub mod cuda;

#[cfg(target_os = "macos")]
pub type Device = loopy_metal::MetalDevice;
#[cfg(not(target_os = "macos"))]
pub type Device = loopy_cuda::CudaDevice;

#[cfg(target_os = "macos")]
pub use assistant::{
    Gemma4Assistant, DEFAULT_MTP_DRAFT_CONF, DEFAULT_MTP_K_MAX, MAX_ASSISTANT_DRAFT_LEN,
};
#[cfg(target_os = "macos")]
pub use batch::{
    BatchEngineConfig, BatchGemma4Engine, BatchRunStats, BatchStepOutput, BatchStreamOutput,
    MAX_BATCH_SEQS,
};
#[cfg(target_os = "macos")]
pub use gemma4::{EngineConfig, ForwardWindowOutput, Gemma4Engine, PrefillOutput, SamplingMode};
#[cfg(target_os = "macos")]
pub use glimmer::{GlimmerMetalOptions, HeadMode as GlimmerHeadMode, MetalGlimmerEngine};
#[cfg(target_os = "macos")]
pub use glimmer_weights::{DFlash2Weights, GlimmerWeights};
pub use glimmer_spec::{GlimmerBatchRunStats, GlimmerRunStats, GLM_MAX_BATCH};
#[cfg(target_os = "macos")]
pub use inkling2::MetalInkling2Engine;
#[cfg(target_os = "macos")]
pub use inkling2_batch::BatchInkling2Engine;
#[cfg(target_os = "macos")]
pub use inkling2_dspark::{DSparkWeights, MetalDSparkDrafter};
#[cfg(target_os = "macos")]
pub use inkling2_weights::Inkling2Weights;
#[cfg(target_os = "macos")]
pub use kv_offload::{KvOffloadStats, KvOffloadTarget};
#[cfg(target_os = "macos")]
pub use qwen4::MetalQwen4Engine;
#[cfg(target_os = "macos")]
pub use qwen4_batch::BatchQwen4Engine;
#[cfg(target_os = "macos")]
pub use qwen4_weights::Qwen4Weights;
#[cfg(target_os = "macos")]
pub use kv_cache::{BatchedKvCache, KvCache, DEFAULT_SWA_SLACK};
#[cfg(target_os = "macos")]
pub use weights::{
    AssistantLayerWeights, AssistantWeights, LoadOptions, MainLayerWeights, ModelWeights,
    MoeGateUpWeight, MoeLayerWeights, PackedMoeQ4_0Parts, PackedQ4_0Parts, PackedQ6KParts,
    PleGlobalWeights, PleLayerWeights, QuantWeight,
};

#[cfg(not(target_os = "macos"))]
pub use cuda::{
    dspark_policy_from_env, dspark_policy_from_env_with, generate_dspark, generate_dspark_with,
    generate_qwen4_dflash2, glimmer_draft_tree, glimmer_lookup_continuation, warmup_dspark,
    warmup_qwen4_dflash2, AssistantWeights, BatchEngineConfig, BatchGemma4Engine,
    BatchInkling2Engine, BatchQwen4Engine, BatchRunStats, BatchStepOutput, BatchStreamOutput,
    BatchedKvCache, CudaDSparkDrafter, CudaGlimmerEngine, CudaInkling2Engine,
    CudaQwen4DFlash2Drafter, CudaQwen4Engine, DSparkCudaOptions, DSparkRunStats, EngineConfig,
    ForwardWindowOutput, Gemma4Assistant, Gemma4Engine, GlimmerCudaOptions,
    Inkling2RepackMode, Inkling2Weights, KvCache, LoadOptions, ModelWeights, PrefillOutput,
    Q4DFlashDebugOut, Q4DFlashOptions, Q4DFlashRunStats, Qwen4Weights, SamplingMode,
    UnifiedMtpStepResult, DEFAULT_MTP_DRAFT_CONF, DEFAULT_MTP_K_MAX, DEFAULT_SWA_SLACK,
    INKLING2_MAX_BATCH_SEQS, INKLING2_MAX_WINDOW, MAX_ASSISTANT_DRAFT_LEN, MAX_BATCH_SEQS,
};

pub use error::{EngineError, Result};
pub use profiler::{EngineProfile, StageProfile};
pub use speculative::{
    generate_with_callback, GenerateConfig, GenerationOutput, SpecMode, SpecStats,
    SpeculativeSession, StepTokens, StopReason,
};
