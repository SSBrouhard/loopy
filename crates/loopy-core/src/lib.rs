pub mod config;
pub mod cpu_ref;
pub mod dflash2_config;
pub mod dflash2_cpu_ref;
pub mod dspark_config;
pub mod dspark_cpu_ref;
pub mod error;
pub mod glimmer_config;
pub mod glimmer_cpu_ref;
pub mod inkling2_config;
pub mod inkling2_cpu_ref;
pub mod kv_cache;
pub mod ops;
pub mod qwen4_config;
pub mod qwen4_cpu_ref;
pub mod sampling;
pub mod shortlist;
pub mod suffix;

pub use config::{
    GemmaConfig, GemmaFamily, GemmaVariant, LayerAttentionConfig, ParamStats, SamplingDefaults,
};
pub use cpu_ref::{AssistantStepOutput, CpuGemma4Assistant, CpuGemma4Model, ForwardOutput};
pub use dflash2_config::DFlash2Config;
pub use dflash2_cpu_ref::{
    generate_greedy_dflash2, generate_greedy_dflash2_with, CpuDFlash2Drafter, CpuDFlash2State,
    DFlash2Block, DFlash2Draft,
};
pub use dspark_config::DSparkConfig;
pub use dspark_cpu_ref::{
    generate_greedy_dspark, generate_greedy_dspark_with, CpuDSparkDrafter, CpuDSparkState,
    DSparkDraft, DSparkPolicy, DSparkPolicyConfig, DSparkSpecStats, DSparkTimingModel,
    DSPARK_DEFAULT_FIRST_GATE, DSPARK_DEFAULT_GATE,
};
pub use error::{CoreError, Result};
pub use glimmer_config::{
    glimmer_fake_quant, glimmer_quantize_act_i16, glimmer_quantize_act_i8, GlimmerActQuant,
    GlimmerConfig, GLIMMER_ACT16_MAX, GLIMMER_ACT_SCALE_MIN, GLIMMER_POST_NORM_EPS,
};
pub use glimmer_cpu_ref::{glimmer_rope_inplace, CpuGlimmerModel, CpuGlimmerState, GlimmerTaps};
pub use inkling2_config::{
    Inkling2Config, Inkling2Visit, INKLING2_CTRL_COUNT, INKLING2_CTRL_FFN, INKLING2_CTRL_K,
    INKLING2_CTRL_NAMES, INKLING2_CTRL_Q, INKLING2_CTRL_V, INKLING2_ROUTER_NORM_EPS,
};
pub use inkling2_cpu_ref::{
    CpuInkling2Model, CpuInkling2Snapshot, CpuInkling2State, Inkling2SlotState,
};
pub use kv_cache::CpuKvCache;
pub use ops::{
    dot_f32_f64acc, gelu_tanh, matvec_quant, ref_f64_accum, ref_threads, rms_norm,
    rope_neox_inplace, set_ref_compute, softmax_inplace,
};
pub use qwen4_config::{
    detect_architecture, ModelArch, PleHasher, Qwen4Config, Qwen4LayerConfig,
};
pub use qwen4_cpu_ref::{
    CpuQwen4Model, CpuQwen4Snapshot, CpuQwen4State, GdnLayerState, QsaLayerCache,
};
pub use sampling::{greedy_argmax, Sampler, SamplingParams};
pub use shortlist::{DraftShortlist, DEFAULT_SHORTLIST_SIZE};
pub use suffix::{SuffixDrafter, SuffixDrafterConfig};
