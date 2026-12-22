use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Mutex, OnceLock};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLCompileOptions, MTLComputePipelineState, MTLDataType, MTLDevice, MTLFunctionConstantValues,
    MTLLanguageVersion, MTLLibrary, MTLMathFloatingPointFunctions, MTLMathMode,
};

use crate::device::MetalDevice;
use crate::error::MetalError;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 8,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    IQ2XXS = 16,
    IQ2XS = 17,
    IQ3XXS = 18,
    IQ4NL = 20,
    IQ3S = 21,
    IQ2S = 22,
    IQ4XS = 23,
    BF16 = 30,
    NVFP4 = 40,
}

impl QuantType {
    pub fn from_ggml_id(id: u32) -> Result<Self, MetalError> {
        match id {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            8 => Ok(Self::Q8_0),
            10 => Ok(Self::Q2K),
            11 => Ok(Self::Q3K),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            16 => Ok(Self::IQ2XXS),
            17 => Ok(Self::IQ2XS),
            18 => Ok(Self::IQ3XXS),
            20 => Ok(Self::IQ4NL),
            21 => Ok(Self::IQ3S),
            22 => Ok(Self::IQ2S),
            23 => Ok(Self::IQ4XS),
            30 => Ok(Self::BF16),
            40 => Ok(Self::NVFP4),
            other => Err(MetalError::UnsupportedQuantType(other)),
        }
    }

    pub fn block_elems(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q8_0 | Self::IQ4NL => 32,
            Self::NVFP4 => 64,
            Self::Q2K
            | Self::Q3K
            | Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::IQ2XXS
            | Self::IQ2XS
            | Self::IQ3XXS
            | Self::IQ3S
            | Self::IQ2S
            | Self::IQ4XS => 256,
        }
    }

    pub fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => 18,
            Self::Q8_0 => 34,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::IQ2XXS => 66,
            Self::IQ2XS => 74,
            Self::IQ3XXS => 98,
            Self::IQ4NL => 18,
            Self::IQ2S => 82,
            Self::IQ3S => 110,
            Self::IQ4XS => 136,
            Self::NVFP4 => 36,
        }
    }

    pub fn row_bytes(self, n_cols: usize) -> usize {
        let be = self.block_elems();
        assert!(n_cols.is_multiple_of(be), "n_cols={n_cols} not divisible by block_elems={be}");
        (n_cols / be) * self.block_bytes()
    }
}

impl TryFrom<loopy_gguf::GgmlType> for QuantType {
    type Error = MetalError;

    fn try_from(ty: loopy_gguf::GgmlType) -> Result<Self, Self::Error> {
        Self::from_ggml_id(ty as u32)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShaderSuite {
    Quant,
    GemvFused,
    Attention,
    Moe,
    LmHead,
    Prefill,
    Assistant,
    QuantPacked,
    /// Qwen4 weight kernels (agent QUANT): `shaders/qwen4_quant.metal`, `src/qwen4_quant.rs`.
    Qwen4Quant,
    /// Qwen4 non-weight kernels (agent OPS): `shaders/qwen4_ops.metal`, `src/qwen4_ops.rs`.
    Qwen4Ops,
    /// Inkling 2 weight kernels: `shaders/inkling2_quant.metal`, `src/inkling2_quant.rs`.
    Inkling2Quant,
    /// Inkling 2 non-weight kernels: `shaders/inkling2_ops.metal`, `src/inkling2_ops.rs`.
    Inkling2Ops,
    /// Inkling 2 DSpark speculative drafter kernels: `shaders/inkling2_dspark.metal`, `src/inkling2_dspark.rs`.
    Inkling2DSpark,
    /// Muse Glimmer 1.5 target non-weight kernels: `shaders/glimmer_ops.metal`, `src/glimmer_ops.rs`.
    GlimmerOps,
    /// Muse Glimmer 1.5 DFlash-2 drafter kernels: `shaders/glimmer_dflash2.metal`, `src/glimmer_dflash2.rs`.
    GlimmerDFlash2,
    /// Gemma 4 Edge per-layer embedding helper kernels: `shaders/ple.metal`.
    Ple,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PipelineKey {
    pub suite: ShaderSuite,
    pub fn_name: &'static str,
    pub quant_type: QuantType,
    pub quant_type_2: QuantType,
    pub k_eq_v: bool,
    pub fp16_acc: bool,
    pub is_swa: bool,
    pub n_tok: u32,
    pub separate_gu: bool,
    pub use_softcap: bool,
    pub indirect_pos: bool,
    /// Function constant 9 (`FC_ILV`): dense Qwen4 quant weights in the 4-row interleaved layout.
    pub ilv: bool,
}

impl Default for PipelineKey {
    fn default() -> Self {
        Self {
            suite: ShaderSuite::Quant,
            fn_name: "",
            quant_type: QuantType::F32,
            quant_type_2: QuantType::F32,
            k_eq_v: false,
            fp16_acc: false,
            is_swa: false,
            n_tok: 1,
            separate_gu: false,
            use_softcap: false,
            indirect_pos: false,
            ilv: false,
        }
    }
}

impl PipelineKey {
    pub fn simple(suite: ShaderSuite, fn_name: &'static str) -> Self {
        Self {
            suite,
            fn_name,
            ..Default::default()
        }
    }

    pub fn with_quant(suite: ShaderSuite, fn_name: &'static str, quant_type: QuantType) -> Self {
        Self {
            suite,
            fn_name,
            quant_type,
            ..Default::default()
        }
    }
}

static SRC_COMMON: &str = include_str!("../shaders/common.metal");
static SRC_QUANT: &str = include_str!("../shaders/quant.metal");
static SRC_GEMV_FUSED: &str = include_str!("../shaders/gemv_fused.metal");
static SRC_ATTENTION: &str = include_str!("../shaders/attention.metal");
static SRC_MOE: &str = include_str!("../shaders/moe.metal");
static SRC_LM_HEAD: &str = include_str!("../shaders/lm_head.metal");
static SRC_PREFILL: &str = include_str!("../shaders/prefill.metal");
static SRC_ASSISTANT: &str = include_str!("../shaders/assistant.metal");
static SRC_QUANT_PACKED: &str = include_str!("../shaders/quant_packed.metal");
static SRC_QWEN4_QUANT: &str = include_str!("../shaders/qwen4_quant.metal");
static SRC_QWEN4_OPS: &str = include_str!("../shaders/qwen4_ops.metal");
static SRC_INKLING2_QUANT: &str = include_str!("../shaders/inkling2_quant.metal");
static SRC_INKLING2_OPS: &str = include_str!("../shaders/inkling2_ops.metal");
static SRC_INKLING2_DSPARK: &str = include_str!("../shaders/inkling2_dspark.metal");
static SRC_GLIMMER_OPS: &str = include_str!("../shaders/glimmer_ops.metal");
static SRC_GLIMMER_DFLASH2: &str = include_str!("../shaders/glimmer_dflash2.metal");
static SRC_PLE: &str = include_str!("../shaders/ple.metal");

const N_SUITES: usize = 16;

pub struct PipelineCache {
    device: MetalDevice,
    libs: [OnceLock<Retained<ProtocolObject<dyn MTLLibrary>>>; N_SUITES],
    pipelines: Mutex<HashMap<PipelineKey, Retained<ProtocolObject<dyn MTLComputePipelineState>>>>,
}

unsafe impl Send for PipelineCache {}
unsafe impl Sync for PipelineCache {}

impl std::fmt::Debug for PipelineCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PipelineCache")
            .field("device", &self.device.name())
            .finish()
    }
}

impl PipelineCache {
    pub fn new(device: MetalDevice) -> Self {
        Self {
            device,
            libs: Default::default(),
            pipelines: Mutex::new(HashMap::new()),
        }
    }

    pub fn device(&self) -> &MetalDevice {
        &self.device
    }

    fn suite_index(suite: ShaderSuite) -> usize {
        match suite {
            ShaderSuite::Quant => 0,
            ShaderSuite::GemvFused => 1,
            ShaderSuite::Attention => 2,
            ShaderSuite::Moe => 3,
            ShaderSuite::LmHead => 4,
            ShaderSuite::Prefill => 5,
            ShaderSuite::Assistant => 6,
            ShaderSuite::QuantPacked => 7,
            ShaderSuite::Qwen4Quant => 8,
            ShaderSuite::Qwen4Ops => 9,
            ShaderSuite::Inkling2Quant => 10,
            ShaderSuite::Inkling2Ops => 11,
            ShaderSuite::Inkling2DSpark => 12,
            ShaderSuite::GlimmerOps => 13,
            ShaderSuite::GlimmerDFlash2 => 14,
            ShaderSuite::Ple => 15,
        }
    }

    fn suite_name(suite: ShaderSuite) -> &'static str {
        match suite {
            ShaderSuite::Quant => "quant.metal",
            ShaderSuite::GemvFused => "gemv_fused.metal",
            ShaderSuite::Attention => "attention.metal",
            ShaderSuite::Moe => "moe.metal",
            ShaderSuite::LmHead => "lm_head.metal",
            ShaderSuite::Prefill => "prefill.metal",
            ShaderSuite::Assistant => "assistant.metal",
            ShaderSuite::QuantPacked => "quant_packed.metal",
            ShaderSuite::Qwen4Quant => "qwen4_quant.metal",
            ShaderSuite::Qwen4Ops => "qwen4_ops.metal",
            ShaderSuite::Inkling2Quant => "inkling2_quant.metal",
            ShaderSuite::Inkling2Ops => "inkling2_ops.metal",
            ShaderSuite::Inkling2DSpark => "inkling2_dspark.metal",
            ShaderSuite::GlimmerOps => "glimmer_ops.metal",
            ShaderSuite::GlimmerDFlash2 => "glimmer_dflash2.metal",
            ShaderSuite::Ple => "ple.metal",
        }
    }

    fn suite_source(suite: ShaderSuite) -> String {
        match suite {
            ShaderSuite::Quant => format!("{SRC_COMMON}\n{SRC_QUANT}"),
            ShaderSuite::GemvFused => format!("{SRC_COMMON}\n{SRC_QUANT}\n{SRC_GEMV_FUSED}"),
            ShaderSuite::Attention => format!("{SRC_COMMON}\n{SRC_ATTENTION}"),
            ShaderSuite::Moe => format!("{SRC_COMMON}\n{SRC_QUANT}\n{SRC_MOE}"),
            ShaderSuite::LmHead => format!("{SRC_COMMON}\n{SRC_QUANT}\n{SRC_LM_HEAD}"),
            ShaderSuite::Prefill => format!("{SRC_COMMON}\n{SRC_QUANT}\n{SRC_PREFILL}"),
            ShaderSuite::Assistant => format!("{SRC_COMMON}\n{SRC_QUANT}\n{SRC_ASSISTANT}"),
            ShaderSuite::QuantPacked => format!("{SRC_COMMON}\n{SRC_QUANT}\n{SRC_QUANT_PACKED}"),
            ShaderSuite::Qwen4Quant => {
                let coherent = std::env::var("LOOPY_QWEN4_HC_COHERENT").is_ok_and(|v| v.trim() == "1");
                if coherent {
                    format!("#define LOOPY_COHERENT 1\n{SRC_COMMON}\n{SRC_QWEN4_QUANT}")
                } else {
                    format!("{SRC_COMMON}\n{SRC_QWEN4_QUANT}")
                }
            }
            ShaderSuite::Qwen4Ops => format!("{SRC_COMMON}\n{SRC_QWEN4_OPS}"),
            ShaderSuite::Inkling2Quant => format!("{SRC_COMMON}\n{SRC_INKLING2_QUANT}"),
            ShaderSuite::Inkling2Ops => format!("{SRC_COMMON}\n{SRC_INKLING2_OPS}"),
            ShaderSuite::Inkling2DSpark => format!("{SRC_COMMON}\n{SRC_INKLING2_DSPARK}"),
            ShaderSuite::GlimmerOps => format!("{SRC_COMMON}\n{SRC_GLIMMER_OPS}"),
            ShaderSuite::GlimmerDFlash2 => format!("{SRC_COMMON}\n{SRC_GLIMMER_DFLASH2}"),
            ShaderSuite::Ple => format!("{SRC_COMMON}\n{SRC_PLE}"),
        }
    }

    /// Qwen4 suites compile without fast math by default (`LOOPY_QWEN4_FAST_MATH=0`): no
    /// reassociation or implicit FMA contraction and precise transcendentals, so decode, verify
    /// and the CPU reference agree closely and the 1-token and n-token variants produce the same
    /// bits. `LOOPY_QWEN4_FAST_MATH` values:
    /// - `0` (default): `(Safe, Precise)` on both
    /// - `1`: `(Safe, Fast)` on both
    /// - `2`: `(Fast, Fast)` on both
    /// - `ops1`: `(Safe, Fast)` on `Qwen4Ops` only
    /// - `ops2`: `(Fast, Fast)` on `Qwen4Ops` only
    /// - `quant1`: `(Safe, Fast)` on `Qwen4Quant` only
    fn suite_math_opts(suite: ShaderSuite) -> (MTLMathMode, MTLMathFloatingPointFunctions) {
        if matches!(
            suite,
            ShaderSuite::Inkling2Quant | ShaderSuite::Inkling2Ops | ShaderSuite::Inkling2DSpark
        ) {
            let fm = std::env::var("LOOPY_INKLING2_FAST_MATH").unwrap_or_default();
            return match (suite, fm.trim()) {
                (_, "1") => (MTLMathMode::Safe, MTLMathFloatingPointFunctions::Fast),
                (_, "2") => (MTLMathMode::Fast, MTLMathFloatingPointFunctions::Fast),
                (ShaderSuite::Inkling2Ops | ShaderSuite::Inkling2DSpark, "ops1") => {
                    (MTLMathMode::Safe, MTLMathFloatingPointFunctions::Fast)
                }
                (ShaderSuite::Inkling2Ops | ShaderSuite::Inkling2DSpark, "ops2") => {
                    (MTLMathMode::Fast, MTLMathFloatingPointFunctions::Fast)
                }
                (ShaderSuite::Inkling2Quant, "quant1") => {
                    (MTLMathMode::Safe, MTLMathFloatingPointFunctions::Fast)
                }
                _ => (MTLMathMode::Safe, MTLMathFloatingPointFunctions::Precise),
            };
        }
        if matches!(suite, ShaderSuite::Ple) {
            return (MTLMathMode::Safe, MTLMathFloatingPointFunctions::Precise);
        }
        if !matches!(suite, ShaderSuite::Qwen4Quant | ShaderSuite::Qwen4Ops) {
            return (MTLMathMode::Fast, MTLMathFloatingPointFunctions::Fast);
        }
        let fm = std::env::var("LOOPY_QWEN4_FAST_MATH").unwrap_or_default();
        match (suite, fm.trim()) {
            (_, "1") => (MTLMathMode::Safe, MTLMathFloatingPointFunctions::Fast),
            (_, "2") => (MTLMathMode::Fast, MTLMathFloatingPointFunctions::Fast),
            (ShaderSuite::Qwen4Ops, "ops1") => (MTLMathMode::Safe, MTLMathFloatingPointFunctions::Fast),
            (ShaderSuite::Qwen4Ops, "ops2") => (MTLMathMode::Fast, MTLMathFloatingPointFunctions::Fast),
            (ShaderSuite::Qwen4Quant, "quant1") => (MTLMathMode::Safe, MTLMathFloatingPointFunctions::Fast),
            _ => (MTLMathMode::Safe, MTLMathFloatingPointFunctions::Precise),
        }
    }

    fn get_or_compile_library(
        &self,
        suite: ShaderSuite,
    ) -> Result<&Retained<ProtocolObject<dyn MTLLibrary>>, MetalError> {
        let idx = Self::suite_index(suite);
        if let Some(lib) = self.libs[idx].get() {
            return Ok(lib);
        }
        let src = Self::suite_source(suite);
        let ns_src = NSString::from_str(&src);
        let opts = MTLCompileOptions::new();
        let (math_mode, fp_funcs) = Self::suite_math_opts(suite);
        opts.setMathMode(math_mode);
        opts.setMathFloatingPointFunctions(fp_funcs);
        if matches!(suite, ShaderSuite::Qwen4Quant | ShaderSuite::Qwen4Ops)
            && std::env::var("LOOPY_QWEN4_HC_COHERENT").is_ok_and(|v| v.trim() == "1")
        {
            opts.setLanguageVersion(MTLLanguageVersion::Version3_2);
        }
        let lib = self
            .device
            .raw()
            .newLibraryWithSource_options_error(&ns_src, Some(&opts))
            .map_err(|e| MetalError::ShaderCompile {
                library: Self::suite_name(suite),
                message: e.localizedDescription().to_string(),
            })?;
        let _ = self.libs[idx].set(lib);
        Ok(self.libs[idx].get().unwrap())
    }

    /// Precompile all MSL shader libraries eagerly (optional warm-up at model load).
    pub fn precompile_all(&self) -> Result<(), MetalError> {
        for suite in [
            ShaderSuite::Quant,
            ShaderSuite::GemvFused,
            ShaderSuite::Attention,
            ShaderSuite::Moe,
            ShaderSuite::LmHead,
            ShaderSuite::Prefill,
            ShaderSuite::Assistant,
            ShaderSuite::QuantPacked,
            ShaderSuite::Qwen4Quant,
            ShaderSuite::Qwen4Ops,
            ShaderSuite::Inkling2Quant,
            ShaderSuite::Inkling2Ops,
            ShaderSuite::Inkling2DSpark,
        ] {
            self.get_or_compile_library(suite)?;
        }
        Ok(())
    }

    pub fn get_pipeline(
        &self,
        key: PipelineKey,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, MetalError> {
        {
            let guard = self.pipelines.lock().unwrap();
            if let Some(pso) = guard.get(&key) {
                return Ok(pso.clone());
            }
        }

        let lib = self.get_or_compile_library(key.suite)?;
        let fc = MTLFunctionConstantValues::new();
        let qt1 = key.quant_type as u32;
        let qt2 = key.quant_type_2 as u32;
        let k_eq_v = key.k_eq_v;
        let fp16_acc = key.fp16_acc;
        let is_swa = key.is_swa;
        let n_tok = key.n_tok;
        let sep_gu = key.separate_gu;
        let softcap = key.use_softcap;
        let indirect_pos = key.indirect_pos;
        let ilv = key.ilv;

        unsafe {
            fc.setConstantValue_type_atIndex(
                NonNull::from(&qt1).cast::<c_void>(),
                MTLDataType::UInt,
                0,
            );
            fc.setConstantValue_type_atIndex(
                NonNull::from(&k_eq_v).cast::<c_void>(),
                MTLDataType::Bool,
                1,
            );
            fc.setConstantValue_type_atIndex(
                NonNull::from(&fp16_acc).cast::<c_void>(),
                MTLDataType::Bool,
                2,
            );
            fc.setConstantValue_type_atIndex(
                NonNull::from(&is_swa).cast::<c_void>(),
                MTLDataType::Bool,
                3,
            );
            fc.setConstantValue_type_atIndex(
                NonNull::from(&n_tok).cast::<c_void>(),
                MTLDataType::UInt,
                4,
            );
            fc.setConstantValue_type_atIndex(
                NonNull::from(&qt2).cast::<c_void>(),
                MTLDataType::UInt,
                5,
            );
            fc.setConstantValue_type_atIndex(
                NonNull::from(&sep_gu).cast::<c_void>(),
                MTLDataType::Bool,
                6,
            );
            fc.setConstantValue_type_atIndex(
                NonNull::from(&softcap).cast::<c_void>(),
                MTLDataType::Bool,
                7,
            );
            fc.setConstantValue_type_atIndex(
                NonNull::from(&indirect_pos).cast::<c_void>(),
                MTLDataType::Bool,
                8,
            );
            fc.setConstantValue_type_atIndex(
                NonNull::from(&ilv).cast::<c_void>(),
                MTLDataType::Bool,
                9,
            );
        }

        let ns_name = NSString::from_str(key.fn_name);
        let func = lib
            .newFunctionWithName_constantValues_error(&ns_name, &fc)
            .map_err(|e| MetalError::FunctionLookup {
                name: key.fn_name.to_string(),
                message: e.localizedDescription().to_string(),
            })?;

        let pso = self
            .device
            .raw()
            .newComputePipelineStateWithFunction_error(&func)
            .map_err(|e| MetalError::PipelineCreation {
                name: key.fn_name.to_string(),
                message: format!("{} {:?}", e.localizedDescription(), e.userInfo()),
            })?;

        let mut guard = self.pipelines.lock().unwrap();
        let entry = guard.entry(key).or_insert(pso);
        Ok(entry.clone())
    }
}
