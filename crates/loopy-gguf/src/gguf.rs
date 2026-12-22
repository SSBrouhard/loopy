use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;

use crate::error::{GgufError, Result};
use crate::quant::{dequantize_tensor_to_f32, GgmlType};

pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
pub const GGUF_DEFAULT_ALIGNMENT: usize = 32;

/// Deepest allowed nesting of metadata arrays. An array stored directly in a key has depth 1.
const MAX_ARRAY_DEPTH: usize = 16;
/// Upper bound on shards accepted in a split GGUF file set.
const MAX_SPLIT_SHARDS: usize = 256;
/// Smallest metadata entry: key length (8), value type (4), one value byte.
const MIN_KV_BYTES: usize = 13;
/// Smallest tensor entry: name length (8), ndims (4), one dim (8), type (4), offset (8).
const MIN_TENSOR_BYTES: usize = 32;
/// Most entries reserved up front for containers whose in-memory entry is larger than its
/// smallest encoding in the file. Larger containers grow as entries are read.
const MAX_PREALLOC_ENTRIES: usize = 1 << 16;

#[derive(Clone, Debug, PartialEq)]
pub enum GgufArray {
    U8(Vec<u8>),
    I8(Vec<i8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    F32(Vec<f32>),
    Bool(Vec<bool>),
    String(Vec<String>),
    U64(Vec<u64>),
    I64(Vec<i64>),
    F64(Vec<f64>),
    Nested(Vec<GgufArray>),
}

impl GgufArray {
    pub fn len(&self) -> usize {
        match self {
            Self::U8(v) => v.len(),
            Self::I8(v) => v.len(),
            Self::U16(v) => v.len(),
            Self::I16(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::F32(v) => v.len(),
            Self::Bool(v) => v.len(),
            Self::String(v) => v.len(),
            Self::U64(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::F64(v) => v.len(),
            Self::Nested(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(GgufArray),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v as u64),
            Self::U16(v) => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::U64(v) => Some(v),
            Self::I8(v) if v >= 0 => Some(v as u64),
            Self::I16(v) if v >= 0 => Some(v as u64),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::U8(v) => Some(v as i64),
            Self::U16(v) => Some(v as i64),
            Self::U32(v) => Some(v as i64),
            Self::U64(v) => i64::try_from(v).ok(),
            Self::I8(v) => Some(v as i64),
            Self::I16(v) => Some(v as i64),
            Self::I32(v) => Some(v as i64),
            Self::I64(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        self.as_u64().and_then(|v| u32::try_from(v).ok())
    }

    pub fn as_i32(&self) -> Option<i32> {
        self.as_i64().and_then(|v| i32::try_from(v).ok())
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().and_then(|v| usize::try_from(v).ok())
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::F32(v) => Some(v as f64),
            Self::F64(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&GgufArray> {
        match self {
            Self::Array(arr) => Some(arr),
            _ => None,
        }
    }

    pub fn as_str_slice(&self) -> Option<&[String]> {
        match self {
            Self::Array(GgufArray::String(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        match self {
            Self::Array(GgufArray::F32(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_i32_vec(&self) -> Option<Vec<i32>> {
        match self {
            Self::Array(GgufArray::I32(v)) => Some(v.clone()),
            Self::Array(GgufArray::U32(v)) => {
                v.iter().map(|&x| i32::try_from(x).ok()).collect()
            }
            _ => None,
        }
    }

    pub fn as_usize_vec(&self) -> Option<Vec<usize>> {
        match self {
            Self::Array(GgufArray::U32(v)) => Some(v.iter().map(|&x| x as usize).collect()),
            Self::Array(GgufArray::I32(v)) => v.iter().map(|&x| usize::try_from(x).ok()).collect(),
            Self::Array(GgufArray::U64(v)) => v.iter().map(|&x| usize::try_from(x).ok()).collect(),
            Self::Array(GgufArray::I64(v)) => v.iter().map(|&x| usize::try_from(x).ok()).collect(),
            _ => None,
        }
    }

    pub fn as_bool_vec(&self) -> Option<Vec<bool>> {
        match self {
            Self::Array(GgufArray::Bool(v)) => Some(v.clone()),
            Self::Array(GgufArray::U8(v)) => Some(v.iter().map(|&x| x != 0).collect()),
            Self::Array(GgufArray::I32(v)) => Some(v.iter().map(|&x| x != 0).collect()),
            Self::Array(GgufArray::U32(v)) => Some(v.iter().map(|&x| x != 0).collect()),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub dims: [u64; 4],
    pub ndims: u32,
    pub ggml_type: GgmlType,
    /// Index of the shard holding this tensor (0 for single-file GGUFs).
    pub shard_index: usize,
    /// Offset relative to `GgufFile::shard_data_offset(self.shard_index)`.
    pub byte_offset: u64,
    pub byte_size: usize,
}

impl TensorInfo {
    pub fn n_elements(&self) -> usize {
        (self.dims[0] * self.dims[1] * self.dims[2] * self.dims[3]) as usize
    }

    pub fn dims_slice(&self) -> &[u64] {
        &self.dims[..(self.ndims as usize).min(4)]
    }

    pub fn abs_offset(&self, data_offset: usize) -> usize {
        data_offset + self.byte_offset as usize
    }
}

enum Backing {
    Mmap(Mmap),
    Owned(Vec<u8>),
}

impl Backing {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m.as_ref(),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

struct Shard {
    backing: Backing,
    file: Option<File>,
    alignment: usize,
    data_offset: usize,
}

struct ParsedShard {
    shard: Shard,
    version: u32,
    metadata: HashMap<String, GgufValue>,
    tensors: Vec<TensorInfo>,
}

struct SplitMeta {
    no: usize,
    count: usize,
    total_tensors: usize,
}

struct SplitFilename {
    prefix: String,
    index: usize,
    total: usize,
    width: usize,
}

/// Parses `<prefix>-NNNNN-of-MMMMM.gguf` (llama.cpp split convention: matching digit width >= 5).
fn parse_split_filename(path: &Path) -> Result<SplitFilename> {
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| {
            GgufError::InvalidSplit(format!("split shard filename must be valid UTF-8: {}", path.display()))
        })?;
    let stem = file_name.strip_suffix(".gguf").ok_or_else(|| {
        GgufError::InvalidSplit(format!("split shard filename must end with '.gguf': {file_name}"))
    })?;
    let (prefix_and_idx, total_str) = stem.rsplit_once("-of-").ok_or_else(|| {
        GgufError::InvalidSplit(format!(
            "split shard filename must match '<prefix>-NNNNN-of-MMMMM.gguf': {file_name}"
        ))
    })?;
    let (prefix, index_str) = prefix_and_idx.rsplit_once('-').ok_or_else(|| {
        GgufError::InvalidSplit(format!(
            "split shard filename must match '<prefix>-NNNNN-of-MMMMM.gguf': {file_name}"
        ))
    })?;
    if prefix.is_empty() {
        return Err(GgufError::InvalidSplit(format!(
            "split shard filename has empty prefix: {file_name}"
        )));
    }
    let width = total_str.len();
    if width < 5
        || index_str.len() != width
        || !index_str.bytes().all(|b| b.is_ascii_digit())
        || !total_str.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(GgufError::InvalidSplit(format!(
            "split shard filename indices must be matching >=5-digit numbers: {file_name}"
        )));
    }
    let index = index_str.parse::<usize>().map_err(|_| {
        GgufError::InvalidSplit(format!("invalid split shard index in filename: {file_name}"))
    })?;
    let total = total_str.parse::<usize>().map_err(|_| {
        GgufError::InvalidSplit(format!("invalid split shard count in filename: {file_name}"))
    })?;
    if !(2..=MAX_SPLIT_SHARDS).contains(&total) {
        return Err(GgufError::InvalidSplit(format!(
            "split shard count {total} in filename {file_name} is out of range 2..={MAX_SPLIT_SHARDS}"
        )));
    }
    if index == 0 || index > total {
        return Err(GgufError::InvalidSplit(format!(
            "split shard index {index} in filename {file_name} is out of range 1..={total}"
        )));
    }
    Ok(SplitFilename {
        prefix: prefix.to_string(),
        index,
        total,
        width,
    })
}

fn read_split_meta(
    metadata: &HashMap<String, GgufValue>,
    shard_tensor_count: usize,
) -> Result<Option<SplitMeta>> {
    let raw_no = metadata.get("split.no");
    let raw_count = metadata.get("split.count");
    let raw_total = metadata.get("split.tensors.count");
    if raw_no.is_none() && raw_count.is_none() && raw_total.is_none() {
        return Ok(None);
    }

    let total_tensors = match raw_total {
        Some(v) => {
            let n = v.as_u64().ok_or_else(|| {
                GgufError::InvalidSplit("split.tensors.count must be a non-negative integer".into())
            })?;
            Some(usize::try_from(n).map_err(|_| {
                GgufError::InvalidSplit(format!("split.tensors.count {n} overflows usize"))
            })?)
        }
        None => None,
    };

    let no = match raw_no {
        Some(v) => Some(v.as_u64().ok_or_else(|| {
            GgufError::InvalidSplit("split.no must be a non-negative integer".into())
        })?),
        None => None,
    };

    let count = match raw_count {
        Some(v) => v.as_u64().ok_or_else(|| {
            GgufError::InvalidSplit("split.count must be a non-negative integer".into())
        })?,
        None => {
            if no.is_some() {
                return Err(GgufError::InvalidSplit(
                    "split.no is present without split.count".into(),
                ));
            }
            1
        }
    };

    if count == 0 {
        // llama.cpp's gguf-split --merge writes split.count=0 with split.no=0 and
        // split.tensors.count equal to the merged tensor count.
        if no == Some(0) && total_tensors == Some(shard_tensor_count) {
            return Ok(None);
        }
        return Err(GgufError::InvalidSplit(
            "split.count=0 is only valid for a merged single file with split.no=0 and matching split.tensors.count".into(),
        ));
    }

    if count == 1 {
        if let Some(n) = no {
            if n != 0 {
                return Err(GgufError::InvalidSplit(format!(
                    "split.no {n} is out of range for split.count 1"
                )));
            }
        }
        if let Some(tc) = total_tensors {
            if tc != shard_tensor_count {
                return Err(GgufError::InvalidSplit(format!(
                    "split.tensors.count {tc} != tensor count {shard_tensor_count}"
                )));
            }
        }
        return Ok(None);
    }

    if count > MAX_SPLIT_SHARDS as u64 {
        return Err(GgufError::InvalidSplit(format!(
            "split.count {count} exceeds maximum {MAX_SPLIT_SHARDS}"
        )));
    }
    let no = no.ok_or_else(|| {
        GgufError::InvalidSplit("split.count > 1 requires split.no metadata".into())
    })?;
    if no >= count {
        return Err(GgufError::InvalidSplit(format!(
            "split.no {no} is out of range for split.count {count}"
        )));
    }
    let total_tensors = total_tensors.ok_or_else(|| {
        GgufError::InvalidSplit("split.count > 1 requires split.tensors.count metadata".into())
    })?;
    if shard_tensor_count > total_tensors {
        return Err(GgufError::InvalidSplit(format!(
            "shard {no} has {shard_tensor_count} tensors, exceeding split.tensors.count {total_tensors}"
        )));
    }

    Ok(Some(SplitMeta {
        no: no as usize,
        count: count as usize,
        total_tensors,
    }))
}

fn open_shard(path: &Path) -> Result<ParsedShard> {
    let file = File::open(path)?;
    // Safety: GGUF files are opened read-only and treated as immutable backing storage.
    let mmap = unsafe { Mmap::map(&file)? };
    GgufFile::parse_shard(Backing::Mmap(mmap), Some(file))
}

/// Zero-copy GGUF v3 reader backed by `memmap2::Mmap` or an owned byte buffer.
pub struct GgufFile {
    shards: Vec<Shard>,
    version: u32,
    alignment: usize,
    metadata: HashMap<String, GgufValue>,
    tensors: Vec<TensorInfo>,
    tensor_index: HashMap<String, usize>,
}

impl GgufFile {
    /// Opens a single-file GGUF or split shard set. Sibling shards are resolved relative to
    /// `path`'s parent directory (preserving symlinked snapshot layouts such as Hugging Face).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let initial = open_shard(path)?;
        let Some(split) = read_split_meta(&initial.metadata, initial.tensors.len())? else {
            return Self::from_single_shard(initial);
        };

        let fname = parse_split_filename(path)?;
        if fname.total != split.count {
            return Err(GgufError::InvalidSplit(format!(
                "filename split count {} != metadata split.count {}",
                fname.total, split.count
            )));
        }
        if fname.index - 1 != split.no {
            return Err(GgufError::InvalidSplit(format!(
                "filename split index {} (0-based {}) != metadata split.no {}",
                fname.index,
                fname.index - 1,
                split.no
            )));
        }

        let parent = path.parent().unwrap_or_else(|| Path::new(""));
        let mut initial_slot = Some(initial);
        let mut parsed_shards = Vec::with_capacity(split.count);
        for idx in 1..=split.count {
            let shard_idx = idx - 1;
            let parsed = if shard_idx == split.no {
                initial_slot.take().expect("initial shard taken once")
            } else {
                let sibling_name = format!(
                    "{}-{idx:0width$}-of-{total:0width$}.gguf",
                    fname.prefix,
                    width = fname.width,
                    total = fname.total,
                );
                let sibling_path = parent.join(&sibling_name);
                let parsed = open_shard(&sibling_path).map_err(|e| match e {
                    GgufError::Io(io) => GgufError::InvalidSplit(format!(
                        "failed to open shard {}: {io}",
                        sibling_path.display()
                    )),
                    other => other,
                })?;
                let sibling_split = read_split_meta(&parsed.metadata, parsed.tensors.len())?
                    .ok_or_else(|| {
                        GgufError::InvalidSplit(format!(
                            "shard {} is missing split metadata (expected split.no={shard_idx}, split.count={})",
                            sibling_path.display(),
                            split.count
                        ))
                    })?;
                if sibling_split.count != split.count {
                    return Err(GgufError::InvalidSplit(format!(
                        "shard {} has split.count {} != expected {}",
                        sibling_path.display(),
                        sibling_split.count,
                        split.count
                    )));
                }
                if sibling_split.no != shard_idx {
                    return Err(GgufError::InvalidSplit(format!(
                        "shard {} has split.no {} != expected {}",
                        sibling_path.display(),
                        sibling_split.no,
                        shard_idx
                    )));
                }
                if sibling_split.total_tensors != split.total_tensors {
                    return Err(GgufError::InvalidSplit(format!(
                        "shard {} has split.tensors.count {} != expected {}",
                        sibling_path.display(),
                        sibling_split.total_tensors,
                        split.total_tensors
                    )));
                }
                parsed
            };
            parsed_shards.push(parsed);
        }

        let mut shards = Vec::with_capacity(split.count);
        let mut tensors = Vec::with_capacity(split.total_tensors.min(MAX_PREALLOC_ENTRIES));
        let mut tensor_index = HashMap::with_capacity(split.total_tensors.min(MAX_PREALLOC_ENTRIES));
        let mut version = 0u32;
        let mut alignment = GGUF_DEFAULT_ALIGNMENT;
        let mut metadata = HashMap::new();

        for (shard_idx, parsed) in parsed_shards.into_iter().enumerate() {
            if shard_idx == 0 {
                version = parsed.version;
                alignment = parsed.shard.alignment;
                metadata = parsed.metadata;
            }
            shards.push(parsed.shard);
            for mut t in parsed.tensors {
                t.shard_index = shard_idx;
                let global_idx = tensors.len();
                if tensor_index.insert(t.name.clone(), global_idx).is_some() {
                    return Err(GgufError::DuplicateTensor(t.name));
                }
                tensors.push(t);
            }
        }

        if tensors.len() != split.total_tensors {
            return Err(GgufError::InvalidSplit(format!(
                "merged tensor count {} != split.tensors.count {}",
                tensors.len(),
                split.total_tensors
            )));
        }

        Ok(Self {
            shards,
            version,
            alignment,
            metadata,
            tensors,
            tensor_index,
        })
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        let parsed = Self::parse_shard(Backing::Owned(bytes), None)?;
        if let Some(split) = read_split_meta(&parsed.metadata, parsed.tensors.len())? {
            return Err(GgufError::InvalidSplit(format!(
                "in-memory GGUF shard (split.no={}, split.count={}) requires GgufFile::open",
                split.no, split.count
            )));
        }
        Self::from_single_shard(parsed)
    }

    fn from_single_shard(parsed: ParsedShard) -> Result<Self> {
        let mut tensor_index = HashMap::with_capacity(parsed.tensors.len());
        for (i, t) in parsed.tensors.iter().enumerate() {
            tensor_index.insert(t.name.clone(), i);
        }
        let alignment = parsed.shard.alignment;
        Ok(Self {
            shards: vec![parsed.shard],
            version: parsed.version,
            alignment,
            metadata: parsed.metadata,
            tensors: parsed.tensors,
            tensor_index,
        })
    }

    fn parse_shard(backing: Backing, file: Option<File>) -> Result<ParsedShard> {
        let data = backing.as_slice();
        let mut cursor = Cursor::new(data);

        let magic = cursor.read_exact_array::<4>()?;
        if magic != GGUF_MAGIC {
            return Err(GgufError::InvalidMagic(magic));
        }

        let version = cursor.read_u32()?;
        if version != 3 {
            return Err(GgufError::UnsupportedVersion(version));
        }

        // The counts come from the file. Check them against the bytes that are left
        // before they size any allocation.
        let raw_tensor_count = cursor.read_u64()?;
        let raw_kv_count = cursor.read_u64()?;
        let tensor_count =
            cursor.check_count("tensor count", raw_tensor_count, MIN_TENSOR_BYTES)?;
        let kv_count = cursor.check_count("metadata count", raw_kv_count, MIN_KV_BYTES)?;

        let mut metadata = HashMap::with_capacity(kv_count.min(MAX_PREALLOC_ENTRIES));
        for _ in 0..kv_count {
            let key = cursor.read_string()?;
            let val_type = cursor.read_u32()?;
            let val = read_gguf_value(&mut cursor, val_type)?;
            if matches!(
                key.as_str(),
                "split.no" | "split.count" | "split.tensors.count"
            ) && metadata.contains_key(&key)
            {
                return Err(GgufError::InvalidSplit(format!(
                    "duplicate split metadata key '{key}'"
                )));
            }
            metadata.insert(key, val);
        }
        // The metadata is consumed, so the bound on the tensor table is tighter now.
        cursor.check_count("tensor count", raw_tensor_count, MIN_TENSOR_BYTES)?;

        let alignment = match metadata.get("general.alignment") {
            Some(v) => {
                let a = v.as_usize().ok_or_else(|| GgufError::MetadataTypeMismatch {
                    key: "general.alignment".into(),
                    expected: "integer",
                })?;
                if a == 0 || !a.is_power_of_two() {
                    return Err(GgufError::InvalidAlignment(a));
                }
                a
            }
            None => GGUF_DEFAULT_ALIGNMENT,
        };

        let mut tensors = Vec::with_capacity(tensor_count.min(MAX_PREALLOC_ENTRIES));
        let mut tensor_index = HashMap::with_capacity(tensor_count.min(MAX_PREALLOC_ENTRIES));
        for i in 0..tensor_count {
            let name = cursor.read_string()?;
            let ndims = cursor.read_u32()?;
            if ndims == 0 || ndims > 4 {
                return Err(GgufError::InvalidTensorShape {
                    name,
                    reason: format!("unsupported ndims={ndims}"),
                });
            }
            let mut dims = [1u64; 4];
            for (d, slot) in dims.iter_mut().enumerate().take(ndims as usize) {
                let dim = cursor.read_u64()?;
                if dim == 0 {
                    return Err(GgufError::InvalidTensorShape {
                        name,
                        reason: format!("zero dimension at axis {d}"),
                    });
                }
                *slot = dim;
            }
            let raw_type = cursor.read_u32()?;
            let ggml_type = GgmlType::from_u32(raw_type)?;
            let byte_offset = cursor.read_u64()?;
            let byte_size = ggml_type.tensor_byte_size(&dims)?;

            if tensor_index.insert(name.clone(), i).is_some() {
                return Err(GgufError::DuplicateTensor(name));
            }
            tensors.push(TensorInfo {
                name,
                dims,
                ndims,
                ggml_type,
                shard_index: 0,
                byte_offset,
                byte_size,
            });
        }

        let data_offset = if tensor_count == 0 {
            cursor.pos
        } else {
            let rem = cursor.pos % alignment;
            if rem == 0 {
                cursor.pos
            } else {
                cursor.pos + (alignment - rem)
            }
        };

        if data_offset > data.len() {
            return Err(GgufError::UnexpectedEof {
                offset: cursor.pos,
                need: data_offset - cursor.pos,
            });
        }

        let mut spans = Vec::with_capacity(tensors.len());
        let align_u64 = alignment as u64;
        for t in &tensors {
            if t.byte_offset % align_u64 != 0 {
                return Err(GgufError::InvalidTensorShape {
                    name: t.name.clone(),
                    reason: format!(
                        "tensor offset {} is not aligned to {alignment}",
                        t.byte_offset
                    ),
                });
            }
            let start = data_offset
                .checked_add(usize::try_from(t.byte_offset).map_err(|_| {
                    GgufError::InvalidTensorShape {
                        name: t.name.clone(),
                        reason: "tensor offset overflow".into(),
                    }
                })?)
                .ok_or_else(|| GgufError::InvalidTensorShape {
                    name: t.name.clone(),
                    reason: "tensor offset overflow".into(),
                })?;
            let end = start.checked_add(t.byte_size).ok_or_else(|| {
                GgufError::InvalidTensorShape {
                    name: t.name.clone(),
                    reason: "tensor end offset overflow".into(),
                }
            })?;
            if end > data.len() {
                return Err(GgufError::UnexpectedEof {
                    offset: start,
                    need: t.byte_size,
                });
            }
            spans.push((start, end, t.name.as_str()));
        }
        spans.sort_unstable_by_key(|&(start, end, _)| (start, end));
        for pair in spans.windows(2) {
            let (prev_start, prev_end, prev_name) = pair[0];
            let (cur_start, cur_end, cur_name) = pair[1];
            if prev_end > cur_start {
                return Err(GgufError::InvalidTensorShape {
                    name: cur_name.to_string(),
                    reason: format!(
                        "tensor range [{cur_start}, {cur_end}) overlaps '{prev_name}' [{prev_start}, {prev_end})"
                    ),
                });
            }
        }

        Ok(ParsedShard {
            shard: Shard {
                backing,
                file,
                alignment,
                data_offset,
            },
            version,
            metadata,
            tensors,
        })
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn alignment(&self) -> usize {
        self.alignment
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    pub fn is_split(&self) -> bool {
        self.shards.len() > 1
    }

    pub fn shard_data_offset(&self, shard: usize) -> usize {
        self.shards[shard].data_offset
    }

    pub fn shard_file_len(&self, shard: usize) -> usize {
        self.shards[shard].backing.as_slice().len()
    }

    pub fn shard_raw_bytes(&self, shard: usize) -> &[u8] {
        self.shards[shard].backing.as_slice()
    }

    pub fn shard_backing_file(&self, shard: usize) -> Option<&File> {
        self.shards[shard].file.as_ref()
    }

    pub fn shard_data_slice(&self, shard: usize) -> &[u8] {
        let s = &self.shards[shard];
        &s.backing.as_slice()[s.data_offset..]
    }

    /// Data offset of shard 0. Prefer `shard_data_offset` when handling split GGUFs.
    pub fn data_offset(&self) -> usize {
        self.shard_data_offset(0)
    }

    /// Total byte length summed across all shards.
    pub fn file_len(&self) -> usize {
        self.shards
            .iter()
            .fold(0usize, |acc, s| acc.saturating_add(s.backing.as_slice().len()))
    }

    /// Raw bytes of shard 0 only. Prefer `shard_raw_bytes` when handling split GGUFs.
    pub fn raw_bytes(&self) -> &[u8] {
        self.shard_raw_bytes(0)
    }

    /// Underlying read-only file handle for shard 0 when opened from disk via `GgufFile::open`.
    pub fn backing_file(&self) -> Option<&File> {
        self.shard_backing_file(0)
    }

    /// Tensor data region of shard 0 only. Prefer `shard_data_slice` or `tensor_data`.
    pub fn gguf_data_slice(&self) -> &[u8] {
        self.shard_data_slice(0)
    }

    /// Pointer to the tensor data region of shard 0 only.
    pub fn data_ptr(&self) -> *const u8 {
        self.gguf_data_slice().as_ptr()
    }

    pub fn metadata(&self) -> &HashMap<String, GgufValue> {
        &self.metadata
    }

    pub fn get_metadata(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(GgufValue::as_str)
    }

    pub fn get_u32(&self, key: &str) -> Option<u32> {
        self.metadata.get(key).and_then(GgufValue::as_u32)
    }

    pub fn get_i32(&self, key: &str) -> Option<i32> {
        self.metadata.get(key).and_then(GgufValue::as_i32)
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.metadata.get(key).and_then(GgufValue::as_u64)
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(GgufValue::as_f32)
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.metadata.get(key).and_then(GgufValue::as_bool)
    }

    pub fn require_metadata(&self, key: &str) -> Result<&GgufValue> {
        self.metadata
            .get(key)
            .ok_or_else(|| GgufError::MissingMetadata(key.to_string()))
    }

    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index.get(name).map(|&idx| &self.tensors[idx])
    }

    pub fn require_tensor(&self, name: &str) -> Result<&TensorInfo> {
        self.tensor(name)
            .ok_or_else(|| GgufError::MissingTensor(name.to_string()))
    }

    pub fn tensor_data(&self, info: &TensorInfo) -> &[u8] {
        let start = info.byte_offset as usize;
        &self.shard_data_slice(info.shard_index)[start..start + info.byte_size]
    }

    pub fn tensor_bytes_by_name(&self, name: &str) -> Result<&[u8]> {
        let info = self.require_tensor(name)?;
        Ok(self.tensor_data(info))
    }

    pub fn dequantize_tensor(&self, name: &str) -> Result<Vec<f32>> {
        let info = self.require_tensor(name)?;
        let bytes = self.tensor_data(info);
        dequantize_tensor_to_f32(info.ggml_type, bytes, info.n_elements())
    }

    pub fn total_tensor_bytes(&self) -> usize {
        self.tensors.iter().map(|t| t.byte_size).sum()
    }

    /// Summary `(ggml_type, tensor_count, total_bytes)` sorted by descending byte footprint.
    pub fn quant_type_counts(&self) -> Vec<(GgmlType, usize, usize)> {
        let mut counts: HashMap<GgmlType, (usize, usize)> = HashMap::new();
        for t in &self.tensors {
            let entry = counts.entry(t.ggml_type).or_insert((0, 0));
            entry.0 += 1;
            entry.1 += t.byte_size;
        }
        let mut out: Vec<(GgmlType, usize, usize)> = counts
            .into_iter()
            .map(|(ty, (cnt, bytes))| (ty, cnt, bytes))
            .collect();
        out.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.name().cmp(b.0.name())));
        out
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_slice(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or(GgufError::UnexpectedEof {
                offset: self.pos,
                need: len,
            })?;
        if end > self.data.len() {
            return Err(GgufError::UnexpectedEof {
                offset: self.pos,
                need: len,
            });
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    /// Returns `count` as `usize` if the rest of the file can hold that many elements of
    /// at least `min_elem_bytes` each.
    fn check_count(&self, what: &'static str, count: u64, min_elem_bytes: usize) -> Result<usize> {
        let max = self.remaining() / min_elem_bytes;
        match usize::try_from(count) {
            Ok(n) if n <= max => Ok(n),
            _ => Err(GgufError::CountTooLarge {
                what,
                count,
                max,
                offset: self.pos,
            }),
        }
    }

    fn read_exact_array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let s = self.read_slice(N)?;
        let mut arr = [0u8; N];
        arr.copy_from_slice(s);
        Ok(arr)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_slice(1)?[0])
    }

    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.read_exact_array::<2>()?))
    }

    fn read_i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.read_exact_array::<2>()?))
    }

    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_exact_array::<4>()?))
    }

    fn read_i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.read_exact_array::<4>()?))
    }

    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_exact_array::<8>()?))
    }

    fn read_i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.read_exact_array::<8>()?))
    }

    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.read_exact_array::<4>()?))
    }

    fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.read_exact_array::<8>()?))
    }

    fn read_bool(&mut self) -> Result<bool> {
        Ok(self.read_u8()? != 0)
    }

    fn read_string(&mut self) -> Result<String> {
        let len = usize::try_from(self.read_u64()?).map_err(|_| GgufError::UnexpectedEof {
            offset: self.pos,
            need: 0,
        })?;
        let bytes = self.read_slice(len)?;
        let s = std::str::from_utf8(bytes)?;
        Ok(s.to_owned())
    }
}

fn read_gguf_value(c: &mut Cursor<'_>, val_type: u32) -> Result<GgufValue> {
    match val_type {
        0 => Ok(GgufValue::U8(c.read_u8()?)),
        1 => Ok(GgufValue::I8(c.read_i8()?)),
        2 => Ok(GgufValue::U16(c.read_u16()?)),
        3 => Ok(GgufValue::I16(c.read_i16()?)),
        4 => Ok(GgufValue::U32(c.read_u32()?)),
        5 => Ok(GgufValue::I32(c.read_i32()?)),
        6 => Ok(GgufValue::F32(c.read_f32()?)),
        7 => Ok(GgufValue::Bool(c.read_bool()?)),
        8 => Ok(GgufValue::String(c.read_string()?)),
        9 => Ok(GgufValue::Array(read_gguf_array(c, 1)?)),
        10 => Ok(GgufValue::U64(c.read_u64()?)),
        11 => Ok(GgufValue::I64(c.read_i64()?)),
        12 => Ok(GgufValue::F64(c.read_f64()?)),
        _ => Err(GgufError::UnknownMetadataType(val_type)),
    }
}

/// Smallest encoding of one array element of GGUF type `elem_type`, in bytes.
fn min_array_elem_bytes(elem_type: u32) -> Option<usize> {
    match elem_type {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        // A string is at least its u64 length.
        8 => Some(8),
        // A nested array is at least its element type (4) and count (8).
        9 => Some(12),
        10..=12 => Some(8),
        _ => None,
    }
}

fn read_gguf_array(c: &mut Cursor<'_>, depth: usize) -> Result<GgufArray> {
    if depth > MAX_ARRAY_DEPTH {
        return Err(GgufError::ArrayTooDeep {
            max: MAX_ARRAY_DEPTH,
            offset: c.pos,
        });
    }
    let elem_type = c.read_u32()?;
    let raw_count = c.read_u64()?;
    let elem_bytes =
        min_array_elem_bytes(elem_type).ok_or(GgufError::UnknownMetadataType(elem_type))?;
    let count = c.check_count("array length", raw_count, elem_bytes)?;
    match elem_type {
        0 => {
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                v.push(c.read_u8()?);
            }
            Ok(GgufArray::U8(v))
        }
        1 => {
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                v.push(c.read_i8()?);
            }
            Ok(GgufArray::I8(v))
        }
        2 => {
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                v.push(c.read_u16()?);
            }
            Ok(GgufArray::U16(v))
        }
        3 => {
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                v.push(c.read_i16()?);
            }
            Ok(GgufArray::I16(v))
        }
        4 => {
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                v.push(c.read_u32()?);
            }
            Ok(GgufArray::U32(v))
        }
        5 => {
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                v.push(c.read_i32()?);
            }
            Ok(GgufArray::I32(v))
        }
        6 => {
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                v.push(c.read_f32()?);
            }
            Ok(GgufArray::F32(v))
        }
        7 => {
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                v.push(c.read_bool()?);
            }
            Ok(GgufArray::Bool(v))
        }
        8 => {
            let mut v = Vec::with_capacity(count.min(MAX_PREALLOC_ENTRIES));
            for _ in 0..count {
                v.push(c.read_string()?);
            }
            Ok(GgufArray::String(v))
        }
        9 => {
            let mut v = Vec::with_capacity(count.min(MAX_PREALLOC_ENTRIES));
            for _ in 0..count {
                v.push(read_gguf_array(c, depth + 1)?);
            }
            Ok(GgufArray::Nested(v))
        }
        10 => {
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                v.push(c.read_u64()?);
            }
            Ok(GgufArray::U64(v))
        }
        11 => {
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                v.push(c.read_i64()?);
            }
            Ok(GgufArray::I64(v))
        }
        12 => {
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                v.push(c.read_f64()?);
            }
            Ok(GgufArray::F64(v))
        }
        _ => Err(GgufError::UnknownMetadataType(elem_type)),
    }
}

#[cfg(test)]
mod header_limit_tests {
    use super::*;

    fn header(tensor_count: u64, kv_count: u64) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&GGUF_MAGIC);
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&tensor_count.to_le_bytes());
        b.extend_from_slice(&kv_count.to_le_bytes());
        b
    }

    fn push_key(b: &mut Vec<u8>, key: &str) {
        b.extend_from_slice(&(key.len() as u64).to_le_bytes());
        b.extend_from_slice(key.as_bytes());
    }

    /// One metadata entry holding arrays nested `depth` levels deep. The innermost array
    /// is an empty `u8` array.
    fn nested_array_file(depth: usize) -> Vec<u8> {
        let mut b = header(0, 1);
        push_key(&mut b, "k");
        b.extend_from_slice(&9u32.to_le_bytes());
        for _ in 1..depth {
            b.extend_from_slice(&9u32.to_le_bytes());
            b.extend_from_slice(&1u64.to_le_bytes());
        }
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b
    }

    fn open_err(bytes: Vec<u8>) -> GgufError {
        match GgufFile::from_bytes(bytes) {
            Ok(_) => panic!("file parsed"),
            Err(e) => e,
        }
    }

    #[test]
    fn huge_header_counts_are_errors() {
        for (tensors, kvs) in [
            (u64::MAX, 0),
            (0, u64::MAX),
            (u64::MAX, u64::MAX),
            (1 << 40, 0),
            (0, 1 << 40),
            (1 << 62, 1 << 62),
            (1, 0),
            (0, 1),
        ] {
            let bytes = header(tensors, kvs);
            assert_eq!(bytes.len(), 24);
            let err = open_err(bytes);
            assert!(
                matches!(err, GgufError::CountTooLarge { .. }),
                "tensors={tensors} kvs={kvs}: {err}"
            );
        }
        assert!(GgufFile::from_bytes(header(0, 0)).is_ok());
    }

    #[test]
    fn tensor_count_is_checked_again_after_metadata() {
        // 64 bytes follow the header, so the first check allows two tensors. The metadata
        // entry uses most of them and leaves room for one.
        let mut b = header(2, 1);
        push_key(&mut b, "k");
        b.extend_from_slice(&8u32.to_le_bytes());
        b.extend_from_slice(&7u64.to_le_bytes());
        b.extend_from_slice(b"padding");
        b.resize(24 + 64, 0);
        let err = open_err(b);
        assert!(
            matches!(err, GgufError::CountTooLarge { what: "tensor count", count: 2, max: 1, .. }),
            "{err}"
        );
    }

    #[test]
    fn huge_array_lengths_are_errors() {
        for elem_type in 0u32..=12 {
            for count in [u64::MAX, 1 << 40, 1 << 61, 3] {
                let mut b = header(0, 1);
                push_key(&mut b, "k");
                b.extend_from_slice(&9u32.to_le_bytes());
                b.extend_from_slice(&elem_type.to_le_bytes());
                b.extend_from_slice(&count.to_le_bytes());
                // Two spare bytes. Three elements of any type need more.
                b.extend_from_slice(&[0, 0]);
                let err = open_err(b);
                assert!(
                    matches!(err, GgufError::CountTooLarge { what: "array length", .. }),
                    "elem_type={elem_type} count={count}: {err}"
                );
            }
        }
    }

    #[test]
    fn array_that_fills_the_file_exactly_still_parses() {
        let mut b = header(0, 1);
        push_key(&mut b, "k");
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&3u64.to_le_bytes());
        for v in [7u32, 8, 9] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        let g = GgufFile::from_bytes(b).unwrap();
        assert_eq!(
            g.get_metadata("k"),
            Some(&GgufValue::Array(GgufArray::U32(vec![7, 8, 9])))
        );
    }

    #[test]
    fn nested_arrays_parse_up_to_the_depth_limit() {
        let g = GgufFile::from_bytes(nested_array_file(MAX_ARRAY_DEPTH)).unwrap();
        let mut arr = g.get_metadata("k").and_then(GgufValue::as_array).unwrap();
        let mut depth = 1;
        while let GgufArray::Nested(inner) = arr {
            assert_eq!(inner.len(), 1);
            arr = &inner[0];
            depth += 1;
        }
        assert_eq!(depth, MAX_ARRAY_DEPTH);
        assert_eq!(arr, &GgufArray::U8(Vec::new()));

        let err = open_err(nested_array_file(MAX_ARRAY_DEPTH + 1));
        assert!(matches!(err, GgufError::ArrayTooDeep { max: MAX_ARRAY_DEPTH, .. }), "{err}");
    }

    #[test]
    fn deeply_nested_array_is_an_error_not_a_stack_overflow() {
        // Without the depth limit this recursed 200,000 frames deep and overflowed the stack.
        let err = open_err(nested_array_file(200_000));
        assert!(matches!(err, GgufError::ArrayTooDeep { .. }), "{err}");
    }
}
