use crate::quant::GgmlType;

pub type Result<T> = std::result::Result<T, GgufError>;

#[derive(Debug, thiserror::Error)]
pub enum GgufError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("invalid GGUF magic: {0:?}")]
    InvalidMagic([u8; 4]),

    #[error("unsupported GGUF version: {0} (expected 3)")]
    UnsupportedVersion(u32),

    #[error("unexpected EOF at byte offset {offset} (needed {need} bytes)")]
    UnexpectedEof { offset: usize, need: usize },

    #[error("invalid UTF-8 string: {0}")]
    InvalidUtf8(#[from] std::str::Utf8Error),

    #[error("GGUF {what} {count} at byte offset {offset} is larger than the file can hold (at most {max})")]
    CountTooLarge {
        what: &'static str,
        count: u64,
        max: usize,
        offset: usize,
    },

    #[error("GGUF metadata arrays are nested deeper than {max} levels at byte offset {offset}")]
    ArrayTooDeep { max: usize, offset: usize },

    #[error("unknown GGUF metadata value type: {0}")]
    UnknownMetadataType(u32),

    #[error("unknown GGML tensor type: {0}")]
    UnknownGgmlType(u32),

    #[error("unsupported GGML quant type for CPU operation: {0:?}")]
    UnsupportedQuantType(GgmlType),

    #[error("duplicate tensor name in GGUF: {0}")]
    DuplicateTensor(String),

    #[error("missing required metadata key: {0}")]
    MissingMetadata(String),

    #[error("metadata key '{key}' has unexpected type (expected {expected})")]
    MetadataTypeMismatch {
        key: String,
        expected: &'static str,
    },

    #[error("missing tensor: {0}")]
    MissingTensor(String),

    #[error("invalid tensor shape or byte size for '{name}': {reason}")]
    InvalidTensorShape { name: String, reason: String },

    #[error("invalid GGUF alignment: {0}")]
    InvalidAlignment(usize),

    #[error("quantization buffer size mismatch: {0}")]
    BufferSizeMismatch(String),

    #[error("tokenizer error: {0}")]
    TokenizerError(String),

    #[error("no pack cache directory: set LOOPY_PACK_DIR, or HOME for ~/.cache/loopy/packs")]
    NoPackCacheDir,

    #[error("safetensors error: {0}")]
    SafetensorsError(String),

    #[error("invalid LoRA adapter: {0}")]
    InvalidLora(String),
}
