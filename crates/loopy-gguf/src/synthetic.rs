use crate::gguf::{GgufArray, GgufValue, GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC};
use crate::quant::{quantize_row, quantize_row_q4_k_g256, GgmlType};
use crate::tokenizer::gpt2_byte_to_char;

pub struct GgufBuilder {
    alignment: usize,
    kv: Vec<(String, GgufValue)>,
    tensors: Vec<PendingTensor>,
}

struct PendingTensor {
    name: String,
    dims: Vec<u64>,
    ggml_type: GgmlType,
    data: Vec<u8>,
}

impl GgufBuilder {
    pub fn new() -> Self {
        Self {
            alignment: GGUF_DEFAULT_ALIGNMENT,
            kv: Vec::new(),
            tensors: Vec::new(),
        }
    }

    pub fn kv_str(mut self, k: impl Into<String>, v: impl Into<String>) -> Self {
        self.kv.push((k.into(), GgufValue::String(v.into())));
        self
    }

    pub fn kv_u32(mut self, k: impl Into<String>, v: u32) -> Self {
        self.kv.push((k.into(), GgufValue::U32(v)));
        self
    }

    pub fn kv_i32(mut self, k: impl Into<String>, v: i32) -> Self {
        self.kv.push((k.into(), GgufValue::I32(v)));
        self
    }

    pub fn kv_f32(mut self, k: impl Into<String>, v: f32) -> Self {
        self.kv.push((k.into(), GgufValue::F32(v)));
        self
    }

    pub fn kv_bool(mut self, k: impl Into<String>, v: bool) -> Self {
        self.kv.push((k.into(), GgufValue::Bool(v)));
        self
    }

    pub fn kv_array(mut self, k: impl Into<String>, arr: GgufArray) -> Self {
        self.kv.push((k.into(), GgufValue::Array(arr)));
        self
    }

    pub fn add_f32_tensor(&mut self, name: impl Into<String>, dims: &[u64], values: &[f32]) {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.tensors.push(PendingTensor {
            name: name.into(),
            dims: dims.to_vec(),
            ggml_type: GgmlType::F32,
            data: bytes,
        });
    }

    pub fn add_quantized_tensor(
        &mut self,
        name: impl Into<String>,
        dims: &[u64],
        ggml_type: GgmlType,
        values: &[f32],
    ) {
        let ne0 = dims[0] as usize;
        let n_rows: usize = dims[1..].iter().map(|&d| d as usize).product::<usize>().max(1);
        assert_eq!(values.len(), ne0 * n_rows);
        let mut bytes = Vec::new();
        for r in 0..n_rows {
            let row = &values[r * ne0..(r + 1) * ne0];
            let q = quantize_row(ggml_type, row).expect("valid row size for quantize_row");
            bytes.extend_from_slice(&q);
        }
        self.tensors.push(PendingTensor {
            name: name.into(),
            dims: dims.to_vec(),
            ggml_type,
            data: bytes,
        });
    }

    pub fn add_raw_tensor(
        &mut self,
        name: impl Into<String>,
        dims: &[u64],
        ggml_type: GgmlType,
        data: Vec<u8>,
    ) {
        self.tensors.push(PendingTensor {
            name: name.into(),
            dims: dims.to_vec(),
            ggml_type,
            data,
        });
    }

    pub fn build(self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&GGUF_MAGIC);
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kv.len() as u64).to_le_bytes());

        for (k, v) in &self.kv {
            write_str(&mut out, k);
            write_value(&mut out, v);
        }

        let mut cur_offset = 0u64;
        for t in &self.tensors {
            let rem = (cur_offset as usize) % self.alignment;
            if rem != 0 {
                cur_offset += (self.alignment - rem) as u64;
            }
            write_str(&mut out, &t.name);
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&(t.ggml_type as u32).to_le_bytes());
            out.extend_from_slice(&cur_offset.to_le_bytes());
            cur_offset += t.data.len() as u64;
        }

        if !self.tensors.is_empty() {
            let rem = out.len() % self.alignment;
            if rem != 0 {
                out.resize(out.len() + (self.alignment - rem), 0);
            }
        }
        let data_start = out.len();
        let mut written_off = 0usize;
        for t in &self.tensors {
            let rem = written_off % self.alignment;
            if rem != 0 {
                let pad = self.alignment - rem;
                out.resize(out.len() + pad, 0);
                written_off += pad;
            }
            out.extend_from_slice(&t.data);
            written_off += t.data.len();
        }
        debug_assert_eq!(out.len(), data_start + written_off);
        out
    }
}

impl Default for GgufBuilder {
    fn default() -> Self {
        Self::new()
    }
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn gguf_val_type(v: &GgufValue) -> u32 {
    match v {
        GgufValue::U8(_) => 0,
        GgufValue::I8(_) => 1,
        GgufValue::U16(_) => 2,
        GgufValue::I16(_) => 3,
        GgufValue::U32(_) => 4,
        GgufValue::I32(_) => 5,
        GgufValue::F32(_) => 6,
        GgufValue::Bool(_) => 7,
        GgufValue::String(_) => 8,
        GgufValue::Array(_) => 9,
        GgufValue::U64(_) => 10,
        GgufValue::I64(_) => 11,
        GgufValue::F64(_) => 12,
    }
}

fn write_value(out: &mut Vec<u8>, v: &GgufValue) {
    out.extend_from_slice(&gguf_val_type(v).to_le_bytes());
    write_value_body(out, v);
}

fn write_value_body(out: &mut Vec<u8>, v: &GgufValue) {
    match v {
        GgufValue::U8(x) => out.push(*x),
        GgufValue::I8(x) => out.push(*x as u8),
        GgufValue::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::Bool(x) => out.push(u8::from(*x)),
        GgufValue::String(s) => write_str(out, s),
        GgufValue::Array(arr) => write_array_body(out, arr),
        GgufValue::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
    }
}

fn write_array_body(out: &mut Vec<u8>, arr: &GgufArray) {
    match arr {
        GgufArray::U8(v) => {
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            out.extend_from_slice(v);
        }
        GgufArray::I8(v) => {
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for &x in v {
                out.push(x as u8);
            }
        }
        GgufArray::U16(v) => {
            out.extend_from_slice(&2u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::I16(v) => {
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::U32(v) => {
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::I32(v) => {
            out.extend_from_slice(&5u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::F32(v) => {
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::Bool(v) => {
            out.extend_from_slice(&7u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for &x in v {
                out.push(u8::from(x));
            }
        }
        GgufArray::String(v) => {
            out.extend_from_slice(&8u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for s in v {
                write_str(out, s);
            }
        }
        GgufArray::U64(v) => {
            out.extend_from_slice(&10u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::I64(v) => {
            out.extend_from_slice(&11u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::F64(v) => {
            out.extend_from_slice(&12u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        GgufArray::Nested(v) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for item in v {
                write_array_body(out, item);
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct MiniGemma4MoeSpec {
    pub hidden_size: usize,
    pub feed_forward_length: usize,
    pub expert_feed_forward_length: usize,
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub n_heads: usize,
    pub n_kv_swa: usize,
    pub head_dim_swa: usize,
    pub n_kv_full: usize,
    pub head_dim_full: usize,
    pub is_swa: Vec<bool>,
    pub vocab_size: usize,
    pub sliding_window: usize,
    pub context_length: usize,
    pub token_embd_type: GgmlType,
    pub weight_type: GgmlType,
    pub seed: u64,
}

impl Default for MiniGemma4MoeSpec {
    /// Default spec uses `hidden_size = 256` so `token_embd.weight` is valid `Q6_K` (`ne0 % 256 == 0`).
    fn default() -> Self {
        Self {
            hidden_size: 256,
            feed_forward_length: 128,
            expert_feed_forward_length: 64,
            n_experts: 8,
            n_experts_used: 2,
            n_heads: 4,
            n_kv_swa: 2,
            head_dim_swa: 32,
            n_kv_full: 1,
            head_dim_full: 64,
            is_swa: vec![true, false],
            vocab_size: 256,
            sliding_window: 1024,
            context_length: 4096,
            token_embd_type: GgmlType::Q6_K,
            weight_type: GgmlType::Q4_0,
            seed: 0x6E_6D_4A_42,
        }
    }
}

impl MiniGemma4MoeSpec {
    /// Compact `d=128` spec using `Q8_0` for `token_embd` (since `Q6_K` requires `ne0 % 256 == 0`).
    pub fn d128_q8_embd() -> Self {
        Self {
            hidden_size: 128,
            token_embd_type: GgmlType::Q8_0,
            ..Self::default()
        }
    }
}

#[derive(Clone, Debug)]
pub struct MiniGemma4AssistantSpec {
    pub hidden_size: usize,
    pub hidden_size_out: usize,
    pub feed_forward_length: usize,
    pub n_heads: usize,
    pub n_kv_swa: usize,
    pub head_dim_swa: usize,
    pub n_kv_full: usize,
    pub head_dim_full: usize,
    pub is_swa: Vec<bool>,
    pub vocab_size: usize,
    pub sliding_window: usize,
    pub context_length: usize,
    pub weight_type: GgmlType,
    pub seed: u64,
}

impl Default for MiniGemma4AssistantSpec {
    fn default() -> Self {
        Self {
            hidden_size: 64,
            hidden_size_out: 256,
            feed_forward_length: 128,
            n_heads: 4,
            n_kv_swa: 2,
            head_dim_swa: 32,
            n_kv_full: 1,
            head_dim_full: 64,
            is_swa: vec![true, false],
            vocab_size: 256,
            sliding_window: 1024,
            context_length: 4096,
            weight_type: GgmlType::Q8_0,
            seed: 0x41_53_53_54,
        }
    }
}

impl MiniGemma4AssistantSpec {
    pub fn for_main(main: &MiniGemma4MoeSpec) -> Self {
        Self {
            hidden_size_out: main.hidden_size,
            n_heads: main.n_heads,
            n_kv_swa: main.n_kv_swa,
            head_dim_swa: main.head_dim_swa,
            n_kv_full: main.n_kv_full,
            head_dim_full: main.head_dim_full,
            vocab_size: main.vocab_size,
            sliding_window: main.sliding_window,
            context_length: main.context_length,
            ..Self::default()
        }
    }
}

struct DetRng(u64);

impl DetRng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_sym(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }

    fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_sym(scale)).collect()
    }

    fn norm_vec(&mut self, len: usize) -> Vec<f32> {
        (0..len).map(|_| 0.9 + self.next_sym(0.15)).collect()
    }
}

fn synthetic_vocab(vocab_size: usize) -> (Vec<String>, Vec<f32>, Vec<i32>, Vec<String>) {
    assert!(vocab_size >= 256);
    let mut tokens = vec![String::new(); vocab_size];
    let mut scores = vec![-1.0f32; vocab_size];
    let mut ttypes = vec![1i32; vocab_size];

    for (i, tok) in tokens.iter_mut().enumerate() {
        *tok = format!("<unused{i}>");
    }

    let mut set_tok = |id: usize, s: &str, ty: i32, sc: f32| {
        tokens[id] = s.to_string();
        ttypes[id] = ty;
        scores[id] = sc;
    };

    set_tok(0, "<pad>", 3, -1000.0);
    set_tok(1, "<eos>", 3, -1000.0);
    set_tok(2, "<bos>", 3, -1000.0);
    set_tok(3, "<unk>", 3, -1000.0);
    set_tok(4, "<mask>", 3, -1000.0);
    set_tok(98, "<|think|>", 3, -1000.0);
    set_tok(100, "<|channel>", 4, -1000.0);
    set_tok(101, "<channel|>", 4, -1000.0);
    set_tok(105, "<|turn>", 3, -1000.0);
    set_tok(106, "<turn|>", 3, -1000.0);
    set_tok(107, "\n", 1, -1.0);
    set_tok(108, "\n\n", 1, -0.5);
    set_tok(109, "\t", 1, -1.0);
    set_tok(110, "▁", 1, -1.0);
    set_tok(111, "▁▁", 1, -0.5);

    // Printable ASCII single characters in slots 120..215 (95 chars: 0x20..=0x7E, skip space mapped to ▁)
    let mut next_id = 120usize;
    for byte in 0x21u8..=0x7Eu8 {
        if next_id < 250 {
            let ch = byte as char;
            if ch != ' ' {
                set_tok(next_id, &ch.to_string(), 1, -1.0);
                next_id += 1;
            }
        }
    }

    // Common subwords + merges in remaining slots up to 255
    let merges = vec![
        "▁ ▁".to_string(),
        "\n \n".to_string(),
        "h e".to_string(),
        "l l".to_string(),
        "ll o".to_string(),
        "he llo".to_string(),
        "▁ h".to_string(),
        "▁h e".to_string(),
        "t h".to_string(),
        "th e".to_string(),
        "▁ t".to_string(),
        "▁t he".to_string(),
    ];
    let merged_pieces = ["he", "ll", "llo", "hello", "▁h", "▁he", "th", "the", "▁t", "▁the"];
    for piece in merged_pieces {
        if next_id < vocab_size {
            set_tok(next_id, piece, 1, -0.2);
            next_id += 1;
        }
    }

    (tokens, scores, ttypes, merges)
}

fn add_tokenizer_kv(mut b: GgufBuilder, vocab_size: usize) -> GgufBuilder {
    let (tokens, scores, ttypes, merges) = synthetic_vocab(vocab_size);
    b = b
        .kv_str("tokenizer.ggml.model", "gemma4")
        .kv_array("tokenizer.ggml.tokens", GgufArray::String(tokens))
        .kv_array("tokenizer.ggml.scores", GgufArray::F32(scores))
        .kv_array("tokenizer.ggml.token_type", GgufArray::I32(ttypes))
        .kv_array("tokenizer.ggml.merges", GgufArray::String(merges))
        .kv_u32("tokenizer.ggml.bos_token_id", 2)
        .kv_u32("tokenizer.ggml.eos_token_id", 1)
        .kv_u32("tokenizer.ggml.unknown_token_id", 3)
        .kv_u32("tokenizer.ggml.padding_token_id", 0)
        .kv_u32("tokenizer.ggml.mask_token_id", 4)
        .kv_bool("tokenizer.ggml.add_space_prefix", false)
        .kv_bool("tokenizer.ggml.add_bos_token", true);
    b
}

pub fn build_mini_gemma4_moe_gguf(spec: &MiniGemma4MoeSpec) -> Vec<u8> {
    let n_layers = spec.is_swa.len();
    let head_counts_kv: Vec<i32> = spec
        .is_swa
        .iter()
        .map(|&s| if s { spec.n_kv_swa as i32 } else { spec.n_kv_full as i32 })
        .collect();

    let mut b = GgufBuilder::new()
        .kv_str("general.architecture", "gemma4")
        .kv_str("general.name", "mini-gemma4-moe")
        .kv_u32("gemma4.block_count", n_layers as u32)
        .kv_u32("gemma4.context_length", spec.context_length as u32)
        .kv_u32("gemma4.embedding_length", spec.hidden_size as u32)
        .kv_u32("gemma4.feed_forward_length", spec.feed_forward_length as u32)
        .kv_u32(
            "gemma4.expert_feed_forward_length",
            spec.expert_feed_forward_length as u32,
        )
        .kv_u32("gemma4.expert_count", spec.n_experts as u32)
        .kv_u32("gemma4.expert_used_count", spec.n_experts_used as u32)
        .kv_u32("gemma4.attention.head_count", spec.n_heads as u32)
        .kv_array("gemma4.attention.head_count_kv", GgufArray::I32(head_counts_kv))
        .kv_u32("gemma4.attention.key_length", spec.head_dim_full as u32)
        .kv_u32("gemma4.attention.value_length", spec.head_dim_full as u32)
        .kv_u32("gemma4.attention.key_length_swa", spec.head_dim_swa as u32)
        .kv_u32("gemma4.attention.value_length_swa", spec.head_dim_swa as u32)
        .kv_u32("gemma4.rope.dimension_count", spec.head_dim_full as u32)
        .kv_u32("gemma4.rope.dimension_count_swa", spec.head_dim_swa as u32)
        .kv_f32("gemma4.rope.freq_base", 1_000_000.0)
        .kv_f32("gemma4.rope.freq_base_swa", 10_000.0)
        .kv_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6)
        .kv_f32("gemma4.final_logit_softcapping", 30.0)
        .kv_u32("gemma4.attention.sliding_window", spec.sliding_window as u32)
        .kv_u32("gemma4.attention.shared_kv_layers", 0)
        .kv_u32("gemma4.embedding_length_per_layer_input", 0)
        .kv_array(
            "gemma4.attention.sliding_window_pattern",
            GgufArray::Bool(spec.is_swa.clone()),
        );
    b = add_tokenizer_kv(b, spec.vocab_size);

    let mut rng = DetRng(spec.seed);
    let d = spec.hidden_size;
    let ff = spec.feed_forward_length;
    let moe_ff = spec.expert_feed_forward_length;
    let n_exp = spec.n_experts;

    let output_norm = rng.norm_vec(d);
    b.add_f32_tensor("output_norm.weight", &[d as u64], &output_norm);

    let rope_len = spec.head_dim_full / 2;
    let rot_pairs = (rope_len / 4).max(1);
    let rope_freqs: Vec<f32> = (0..rope_len)
        .map(|i| if i < rot_pairs { 1.0 } else { 1.0e30 })
        .collect();
    b.add_f32_tensor("rope_freqs.weight", &[rope_len as u64], &rope_freqs);

    let tok_embd = rng.vec(d * spec.vocab_size, 0.25);
    b.add_quantized_tensor(
        "token_embd.weight",
        &[d as u64, spec.vocab_size as u64],
        spec.token_embd_type,
        &tok_embd,
    );

    for (i, &is_swa) in spec.is_swa.iter().enumerate() {
        let hd = if is_swa { spec.head_dim_swa } else { spec.head_dim_full };
        let n_kv = if is_swa { spec.n_kv_swa } else { spec.n_kv_full };
        let q_out = spec.n_heads * hd;
        let kv_out = n_kv * hd;
        let wty = spec.weight_type;

        let attn_norm = rng.norm_vec(d);
        b.add_f32_tensor(format!("blk.{i}.attn_norm.weight"), &[d as u64], &attn_norm);

        let wq = rng.vec(d * q_out, 0.12);
        b.add_quantized_tensor(
            format!("blk.{i}.attn_q.weight"),
            &[d as u64, q_out as u64],
            wty,
            &wq,
        );
        let q_norm = rng.norm_vec(hd);
        b.add_f32_tensor(format!("blk.{i}.attn_q_norm.weight"), &[hd as u64], &q_norm);

        let wk = rng.vec(d * kv_out, 0.12);
        b.add_quantized_tensor(
            format!("blk.{i}.attn_k.weight"),
            &[d as u64, kv_out as u64],
            wty,
            &wk,
        );
        let k_norm = rng.norm_vec(hd);
        b.add_f32_tensor(format!("blk.{i}.attn_k_norm.weight"), &[hd as u64], &k_norm);

        if is_swa {
            let wv = rng.vec(d * kv_out, 0.12);
            b.add_quantized_tensor(
                format!("blk.{i}.attn_v.weight"),
                &[d as u64, kv_out as u64],
                wty,
                &wv,
            );
        }

        let wo = rng.vec(q_out * d, 0.12);
        b.add_quantized_tensor(
            format!("blk.{i}.attn_output.weight"),
            &[q_out as u64, d as u64],
            wty,
            &wo,
        );
        let post_attn_norm = rng.norm_vec(d);
        b.add_f32_tensor(
            format!("blk.{i}.post_attention_norm.weight"),
            &[d as u64],
            &post_attn_norm,
        );

        let ffn_norm = rng.norm_vec(d);
        b.add_f32_tensor(format!("blk.{i}.ffn_norm.weight"), &[d as u64], &ffn_norm);
        let ffn_gate = rng.vec(d * ff, 0.12);
        b.add_quantized_tensor(
            format!("blk.{i}.ffn_gate.weight"),
            &[d as u64, ff as u64],
            wty,
            &ffn_gate,
        );
        let ffn_up = rng.vec(d * ff, 0.12);
        b.add_quantized_tensor(
            format!("blk.{i}.ffn_up.weight"),
            &[d as u64, ff as u64],
            wty,
            &ffn_up,
        );
        let ffn_down = rng.vec(ff * d, 0.12);
        b.add_quantized_tensor(
            format!("blk.{i}.ffn_down.weight"),
            &[ff as u64, d as u64],
            wty,
            &ffn_down,
        );
        let post_ffw_1 = rng.norm_vec(d);
        b.add_f32_tensor(
            format!("blk.{i}.post_ffw_norm_1.weight"),
            &[d as u64],
            &post_ffw_1,
        );

        let gate_inp_scale = rng.norm_vec(d);
        b.add_f32_tensor(
            format!("blk.{i}.ffn_gate_inp.scale"),
            &[d as u64],
            &gate_inp_scale,
        );
        let gate_inp_w = rng.vec(d * n_exp, 0.2);
        b.add_f32_tensor(
            format!("blk.{i}.ffn_gate_inp.weight"),
            &[d as u64, n_exp as u64],
            &gate_inp_w,
        );

        let pre_ffw_2 = rng.norm_vec(d);
        b.add_f32_tensor(
            format!("blk.{i}.pre_ffw_norm_2.weight"),
            &[d as u64],
            &pre_ffw_2,
        );
        let gu_exps = rng.vec(d * (2 * moe_ff) * n_exp, 0.12);
        b.add_quantized_tensor(
            format!("blk.{i}.ffn_gate_up_exps.weight"),
            &[d as u64, (2 * moe_ff) as u64, n_exp as u64],
            wty,
            &gu_exps,
        );
        let down_exps = rng.vec(moe_ff * d * n_exp, 0.12);
        b.add_quantized_tensor(
            format!("blk.{i}.ffn_down_exps.weight"),
            &[moe_ff as u64, d as u64, n_exp as u64],
            wty,
            &down_exps,
        );
        let down_scales: Vec<f32> = (0..n_exp).map(|_| 0.8 + rng.next_sym(0.2)).collect();
        b.add_f32_tensor(
            format!("blk.{i}.ffn_down_exps.scale"),
            &[n_exp as u64],
            &down_scales,
        );
        let post_ffw_2 = rng.norm_vec(d);
        b.add_f32_tensor(
            format!("blk.{i}.post_ffw_norm_2.weight"),
            &[d as u64],
            &post_ffw_2,
        );

        let post_ffw = rng.norm_vec(d);
        b.add_f32_tensor(
            format!("blk.{i}.post_ffw_norm.weight"),
            &[d as u64],
            &post_ffw,
        );
        b.add_f32_tensor(
            format!("blk.{i}.layer_output_scale.weight"),
            &[1],
            &[0.5 + rng.next_sym(0.1)],
        );
    }

    b.build()
}

pub fn build_mini_gemma4_assistant_gguf(spec: &MiniGemma4AssistantSpec) -> Vec<u8> {
    let n_layers = spec.is_swa.len();
    let head_counts_kv: Vec<i32> = spec
        .is_swa
        .iter()
        .map(|&s| if s { spec.n_kv_swa as i32 } else { spec.n_kv_full as i32 })
        .collect();

    let mut b = GgufBuilder::new()
        .kv_str("general.architecture", "gemma4-assistant")
        .kv_str("general.name", "mini-gemma4-assistant")
        .kv_u32("gemma4-assistant.block_count", n_layers as u32)
        .kv_u32("gemma4-assistant.context_length", spec.context_length as u32)
        .kv_u32("gemma4-assistant.embedding_length", spec.hidden_size as u32)
        .kv_u32(
            "gemma4-assistant.embedding_length_out",
            spec.hidden_size_out as u32,
        )
        .kv_u32(
            "gemma4-assistant.feed_forward_length",
            spec.feed_forward_length as u32,
        )
        .kv_u32("gemma4-assistant.attention.head_count", spec.n_heads as u32)
        .kv_array(
            "gemma4-assistant.attention.head_count_kv",
            GgufArray::I32(head_counts_kv),
        )
        .kv_u32("gemma4-assistant.attention.key_length", spec.head_dim_full as u32)
        .kv_u32(
            "gemma4-assistant.attention.value_length",
            spec.head_dim_full as u32,
        )
        .kv_u32(
            "gemma4-assistant.attention.key_length_swa",
            spec.head_dim_swa as u32,
        )
        .kv_u32(
            "gemma4-assistant.attention.value_length_swa",
            spec.head_dim_swa as u32,
        )
        .kv_u32("gemma4-assistant.rope.dimension_count", spec.head_dim_full as u32)
        .kv_u32(
            "gemma4-assistant.rope.dimension_count_swa",
            spec.head_dim_swa as u32,
        )
        .kv_f32("gemma4-assistant.rope.freq_base", 1_000_000.0)
        .kv_f32("gemma4-assistant.rope.freq_base_swa", 10_000.0)
        .kv_f32("gemma4-assistant.attention.layer_norm_rms_epsilon", 1e-6)
        .kv_u32(
            "gemma4-assistant.attention.sliding_window",
            spec.sliding_window as u32,
        )
        .kv_u32("gemma4-assistant.attention.shared_kv_layers", n_layers as u32)
        .kv_u32("gemma4-assistant.nextn_predict_layers", n_layers as u32)
        .kv_u32("gemma4-assistant.embedding_length_per_layer_input", 0)
        .kv_array(
            "gemma4-assistant.attention.sliding_window_pattern",
            GgufArray::Bool(spec.is_swa.clone()),
        );
    b = add_tokenizer_kv(b, spec.vocab_size);

    let mut rng = DetRng(spec.seed);
    let d = spec.hidden_size;
    let d_out = spec.hidden_size_out;
    let ff = spec.feed_forward_length;
    let wty = spec.weight_type;

    let rope_len = spec.head_dim_full / 2;
    let rot_pairs = (rope_len / 4).max(1);
    let rope_freqs: Vec<f32> = (0..rope_len)
        .map(|i| if i < rot_pairs { 1.0 } else { 1.0e30 })
        .collect();
    b.add_f32_tensor("rope_freqs.weight", &[rope_len as u64], &rope_freqs);

    let tok_embd = rng.vec(d * spec.vocab_size, 0.25);
    b.add_quantized_tensor(
        "token_embd.weight",
        &[d as u64, spec.vocab_size as u64],
        wty,
        &tok_embd,
    );

    for (i, &is_swa) in spec.is_swa.iter().enumerate() {
        let hd = if is_swa { spec.head_dim_swa } else { spec.head_dim_full };
        let q_out = spec.n_heads * hd;

        let attn_norm = rng.norm_vec(d);
        b.add_f32_tensor(format!("blk.{i}.attn_norm.weight"), &[d as u64], &attn_norm);

        let wq = rng.vec(d * q_out, 0.12);
        b.add_quantized_tensor(
            format!("blk.{i}.attn_q.weight"),
            &[d as u64, q_out as u64],
            wty,
            &wq,
        );
        let q_norm = rng.norm_vec(hd);
        b.add_f32_tensor(format!("blk.{i}.attn_q_norm.weight"), &[hd as u64], &q_norm);

        let wo = rng.vec(q_out * d, 0.12);
        b.add_quantized_tensor(
            format!("blk.{i}.attn_output.weight"),
            &[q_out as u64, d as u64],
            wty,
            &wo,
        );
        let post_attn_norm = rng.norm_vec(d);
        b.add_f32_tensor(
            format!("blk.{i}.post_attention_norm.weight"),
            &[d as u64],
            &post_attn_norm,
        );

        let ffn_norm = rng.norm_vec(d);
        b.add_f32_tensor(format!("blk.{i}.ffn_norm.weight"), &[d as u64], &ffn_norm);
        let ffn_gate = rng.vec(d * ff, 0.12);
        b.add_quantized_tensor(
            format!("blk.{i}.ffn_gate.weight"),
            &[d as u64, ff as u64],
            wty,
            &ffn_gate,
        );
        let ffn_up = rng.vec(d * ff, 0.12);
        b.add_quantized_tensor(
            format!("blk.{i}.ffn_up.weight"),
            &[d as u64, ff as u64],
            wty,
            &ffn_up,
        );
        let ffn_down = rng.vec(ff * d, 0.12);
        b.add_quantized_tensor(
            format!("blk.{i}.ffn_down.weight"),
            &[ff as u64, d as u64],
            wty,
            &ffn_down,
        );
        let post_ffw = rng.norm_vec(d);
        b.add_f32_tensor(
            format!("blk.{i}.post_ffw_norm.weight"),
            &[d as u64],
            &post_ffw,
        );
        b.add_f32_tensor(
            format!("blk.{i}.layer_output_scale.weight"),
            &[1],
            &[0.5 + rng.next_sym(0.1)],
        );
    }

    let output_norm = rng.norm_vec(d);
    b.add_f32_tensor("output_norm.weight", &[d as u64], &output_norm);

    let pre_proj = rng.vec((2 * d_out) * d, 0.12);
    b.add_quantized_tensor(
        "nextn.pre_projection.weight",
        &[(2 * d_out) as u64, d as u64],
        wty,
        &pre_proj,
    );
    let post_proj = rng.vec(d * d_out, 0.12);
    b.add_quantized_tensor(
        "nextn.post_projection.weight",
        &[d as u64, d_out as u64],
        wty,
        &post_proj,
    );

    b.build()
}

/// Configurable synthetic specification for building an in-memory `qwen4exp` GGUF.
#[derive(Clone, Debug)]
pub struct MiniQwen4Spec {
    pub n_trunk_layers: usize,
    pub nextn_predict_layers: usize,
    pub is_recurrent: Vec<bool>,
    pub compress_ratios: Vec<u32>,
    pub full_attention_interval: usize,
    pub hidden_size: usize,
    pub hc_count: usize,
    pub hc_low_rank: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub ssm_conv_kernel: usize,
    pub ssm_state_size: usize,
    pub ssm_group_count: usize,
    pub ssm_time_step_rank: usize,
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub expert_ff: usize,
    pub shared_expert_ff: usize,
    pub indexer_n_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_top_k: usize,
    pub ple_layers: Vec<u32>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_conv_kernel: usize,
    pub ple_head_dim: usize,
    pub ple_head_vocab_sizes: Vec<u64>,
    pub vocab_size: usize,
    pub context_length: usize,
    pub ple_weight_type: GgmlType,
    pub seed: u64,
}

impl Default for MiniQwen4Spec {
    /// Default synthetic Qwen4 spec (`d=256`, `expert_ff=256`, `ple_head_dim=64`) exercises every
    /// quant type in `Qwen4-35B-A3B-Q4_K_M.gguf` (`Q5_0` PLE, `Q4_K`/`Q6_K`/`Q8_0`/`Q4_0` MoE,
    /// `Q8_0` dense/LM-head, `Q4_0` built-in MTP `blk.4`, `BF16` indexer & final HC, `F16` PLE conv,
    /// `F32` norms/routers), with `indexer_top_k = 8` so prompts `<= 11` tokens test dense QSA and
    /// prompts `>= 12` tokens test Lightning Indexer sparse QSA.
    fn default() -> Self {
        Self {
            n_trunk_layers: 4,
            nextn_predict_layers: 1,
            is_recurrent: vec![true, true, true, false, false],
            compress_ratios: vec![0, 0, 0, 4, 4],
            full_attention_interval: 4,
            hidden_size: 256,
            hc_count: 4,
            hc_low_rank: 32,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 32,
            rope_dim: 16,
            rope_theta: 10_000_000.0,
            rms_norm_eps: 1e-6,
            ssm_conv_kernel: 4,
            ssm_state_size: 32,
            ssm_group_count: 2,
            ssm_time_step_rank: 4,
            n_experts: 8,
            n_experts_used: 2,
            expert_ff: 256,
            shared_expert_ff: 64,
            indexer_n_heads: 2,
            indexer_head_dim: 32,
            indexer_top_k: 8,
            ple_layers: vec![1],
            ple_ngram_size: 3,
            ple_heads_per_ngram: 2,
            ple_conv_kernel: 4,
            ple_head_dim: 64,
            ple_head_vocab_sizes: vec![37, 41, 43, 47],
            vocab_size: 288,
            context_length: 4096,
            ple_weight_type: GgmlType::Q5_0,
            seed: 0x51_57_45_4E_34,
        }
    }
}

impl MiniQwen4Spec {
    /// Smaller `d=128` spec with `ple_head_dim=32` (`Q5_0` PLE still exact) for ultra-fast CPU tests.
    pub fn compact_d128() -> Self {
        Self {
            hidden_size: 128,
            expert_ff: 64,
            shared_expert_ff: 32,
            ple_head_dim: 32,
            ..Self::default()
        }
    }
}

fn select_quant_for_ne0(preferred: GgmlType, ne0: usize) -> GgmlType {
    if ne0.is_multiple_of(preferred.block_size()) {
        preferred
    } else if ne0.is_multiple_of(32) {
        GgmlType::Q8_0
    } else {
        GgmlType::F32
    }
}

/// Builds a synthetic Qwen4 GPT-2 byte-level BPE vocabulary (`model="gpt2"`, `pre="qwen4"`).
/// Returns `(tokens, token_types, merges, eos_id, pad_id, image_pad_id)`.
fn synthetic_qwen4_vocab(vocab_size: usize) -> (Vec<String>, Vec<i32>, Vec<String>, u32, u32, u32) {
    assert!(vocab_size >= 256);
    let mut tokens = vec![String::new(); vocab_size];
    let mut ttypes = vec![1i32; vocab_size];

    let (eos_id, pad_id, im_start_id, think_start_id, think_end_id, image_pad_id, mut next_id) =
        if vocab_size >= 272 {
            // Full 256 GPT-2 byte-level tokens at 0..256 for lossless UTF-8 round-trip.
            for (b, slot) in tokens.iter_mut().enumerate().take(256) {
                *slot = gpt2_byte_to_char(b as u8).to_string();
                ttypes[b] = 1;
            }
            (258u32, 256u32, 257u32, 259u32, 260u32, 261u32, 262usize)
        } else {
            // Compact 256-slot layout: printable ASCII + whitespace + special tokens.
            for (i, slot) in tokens.iter_mut().enumerate() {
                *slot = format!("<unused{i}>");
            }
            let mut cursor = 0usize;
            for b in *b"\t\n\r " {
                tokens[cursor] = gpt2_byte_to_char(b).to_string();
                cursor += 1;
            }
            for b in 0x21u8..=0x7Eu8 {
                tokens[cursor] = gpt2_byte_to_char(b).to_string();
                cursor += 1;
            }
            (246u32, 244u32, 245u32, 247u32, 248u32, 249u32, cursor)
        };

    for (i, slot) in tokens.iter_mut().enumerate().skip(next_id) {
        if slot.is_empty() {
            *slot = format!("<unused{i}>");
        }
    }

    let mut set_special = |id: u32, s: &str, ty: i32| {
        tokens[id as usize] = s.to_string();
        ttypes[id as usize] = ty;
    };
    set_special(pad_id, "<|endoftext|>", 3);
    set_special(im_start_id, "<|im_start|>", 3);
    set_special(eos_id, "<|im_end|>", 3);
    set_special(think_start_id, "<think>", 4);
    set_special(think_end_id, "</think>", 4);
    set_special(image_pad_id, "<|image_pad|>", 3);

    // Common merges + subwords using GPT-2 space ('Ġ')
    let merge_pairs: &[(&str, &str)] = &[
        ("h", "e"),
        ("l", "l"),
        ("ll", "o"),
        ("he", "llo"),
        ("Ġ", "h"),
        ("Ġh", "e"),
        ("Ġhe", "llo"),
        ("t", "h"),
        ("th", "e"),
        ("Ġ", "t"),
        ("Ġt", "he"),
        ("w", "o"),
        ("wo", "r"),
        ("wor", "l"),
        ("worl", "d"),
        ("Ġ", "w"),
        ("Ġw", "orld"),
        ("'", "s"),
        ("'", "t"),
    ];
    let mut merges = Vec::new();
    for &(l, r) in merge_pairs {
        while next_id < vocab_size && ttypes[next_id] != 1 {
            next_id += 1;
        }
        if next_id >= vocab_size || next_id >= pad_id as usize && vocab_size < 272 {
            break;
        }
        let combined = format!("{l}{r}");
        tokens[next_id] = combined;
        ttypes[next_id] = 1;
        merges.push(format!("{l} {r}"));
        next_id += 1;
    }

    (tokens, ttypes, merges, eos_id, pad_id, image_pad_id)
}

/// Builds a valid in-memory `qwen4exp` GGUF matching `docs/qwen4_35b_a3b_spec.md` §2–§3.
pub fn build_mini_qwen4_gguf(spec: &MiniQwen4Spec) -> Vec<u8> {
    build_mini_qwen4_gguf_inner(spec, false)
}

/// Builds a synthetic `qwen4exp` GGUF compatible with the Metal Qwen4 kernels (uniform `gate`/`up`
/// expert quant types per layer, `Q4_0` embeddings, and `Q4_K`/`Q6_K`/`Q4_0`/`BF16` weights).
pub fn build_mini_qwen4_gguf_metal(spec: &MiniQwen4Spec) -> Vec<u8> {
    build_mini_qwen4_gguf_inner(spec, true)
}

fn build_mini_qwen4_gguf_inner(spec: &MiniQwen4Spec, metal_compat: bool) -> Vec<u8> {
    let n_trunk = spec.n_trunk_layers;
    let n_nextn = spec.nextn_predict_layers;
    let block_count = n_trunk + n_nextn;
    assert!(block_count > 0);
    assert!(spec.rope_dim <= spec.head_dim && spec.rope_dim.is_multiple_of(2));
    assert!(spec.rope_dim <= spec.indexer_head_dim);
    assert!(spec.ple_ngram_size >= 2);

    let mut is_recurrent = spec.is_recurrent.clone();
    while is_recurrent.len() < block_count {
        let idx = is_recurrent.len();
        is_recurrent.push(idx < n_trunk && !(idx + 1).is_multiple_of(spec.full_attention_interval));
    }
    is_recurrent.truncate(block_count);

    let mut compress_ratios = spec.compress_ratios.clone();
    while compress_ratios.len() < block_count {
        let idx = compress_ratios.len();
        compress_ratios.push(if is_recurrent[idx] { 0 } else { 4 });
    }
    compress_ratios.truncate(block_count);

    let ple_n_heads = (spec.ple_ngram_size - 1) * spec.ple_heads_per_ngram;
    assert_eq!(
        spec.ple_head_vocab_sizes.len(),
        ple_n_heads,
        "ple_head_vocab_sizes length must equal (ple_ngram_size - 1) * ple_heads_per_ngram"
    );
    let mut ple_head_offsets = Vec::with_capacity(ple_n_heads);
    let mut total_ple_rows = 0u64;
    for &sz in &spec.ple_head_vocab_sizes {
        ple_head_offsets.push(total_ple_rows);
        total_ple_rows += sz;
    }

    let (tokens, ttypes, merges, eos_id, pad_id, image_pad_id) =
        synthetic_qwen4_vocab(spec.vocab_size);

    let d = spec.hidden_size;
    let hc = spec.hc_count;
    let hc_dim = d * hc;
    let hc_lr = spec.hc_low_rank;
    let ssm_inner = spec.ssm_state_size * spec.ssm_time_step_rank;
    let rope_pairs = (spec.rope_dim / 2) as i32;
    let s0 = (rope_pairs + 2) / 3;
    let s1 = (rope_pairs - s0 + 1) / 2;
    let s2 = rope_pairs - s0 - s1;
    let ple_multipliers = vec![23_703_573_157_769u64, 20_109_073_645_365u64, 8_052_911_324_071u64];

    let mut b = GgufBuilder::new()
        .kv_str("general.architecture", "qwen4exp")
        .kv_str("general.name", "mini-qwen4-35b-a3b")
        .kv_u32("qwen4exp.block_count", block_count as u32)
        .kv_u32("qwen4exp.nextn_predict_layers", n_nextn as u32)
        .kv_u32("qwen4exp.context_length", spec.context_length as u32)
        .kv_u32("qwen4exp.embedding_length", d as u32)
        .kv_u32("qwen4exp.attention.head_count", spec.n_heads as u32)
        .kv_u32("qwen4exp.attention.head_count_kv", spec.n_kv_heads as u32)
        .kv_u32("qwen4exp.attention.key_length", spec.head_dim as u32)
        .kv_u32("qwen4exp.attention.value_length", spec.head_dim as u32)
        .kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", spec.rms_norm_eps)
        .kv_array(
            "qwen4exp.attention.recurrent_layers",
            GgufArray::Bool(is_recurrent.clone()),
        )
        .kv_u32(
            "qwen4exp.full_attention_interval",
            spec.full_attention_interval as u32,
        )
        .kv_u32("qwen4exp.rope.dimension_count", spec.rope_dim as u32)
        .kv_f32("qwen4exp.rope.freq_base", spec.rope_theta)
        .kv_array(
            "qwen4exp.rope.dimension_sections",
            GgufArray::I32(vec![s0, s1, s2, 0]),
        )
        .kv_u32("qwen4exp.expert_count", spec.n_experts as u32)
        .kv_u32("qwen4exp.expert_used_count", spec.n_experts_used as u32)
        .kv_u32("qwen4exp.expert_feed_forward_length", spec.expert_ff as u32)
        .kv_u32(
            "qwen4exp.expert_shared_feed_forward_length",
            spec.shared_expert_ff as u32,
        )
        .kv_u32("qwen4exp.ssm.conv_kernel", spec.ssm_conv_kernel as u32)
        .kv_u32("qwen4exp.ssm.state_size", spec.ssm_state_size as u32)
        .kv_u32("qwen4exp.ssm.group_count", spec.ssm_group_count as u32)
        .kv_u32(
            "qwen4exp.ssm.time_step_rank",
            spec.ssm_time_step_rank as u32,
        )
        .kv_u32("qwen4exp.ssm.inner_size", ssm_inner as u32)
        .kv_u32("qwen4exp.hyper_connection.count", hc as u32)
        .kv_u32("qwen4exp.hyper_connection.low_rank", hc_lr as u32)
        .kv_u32(
            "qwen4exp.attention.indexer.head_count",
            spec.indexer_n_heads as u32,
        )
        .kv_u32(
            "qwen4exp.attention.indexer.key_length",
            spec.indexer_head_dim as u32,
        )
        .kv_u32("qwen4exp.attention.indexer.top_k", spec.indexer_top_k as u32)
        .kv_array(
            "qwen4exp.attention.compress_ratios",
            GgufArray::U32(compress_ratios),
        )
        .kv_array("qwen4exp.ple.layers", GgufArray::U32(spec.ple_layers.clone()))
        .kv_u32("qwen4exp.ple.ngram_size", spec.ple_ngram_size as u32)
        .kv_u32(
            "qwen4exp.ple.heads_per_ngram",
            spec.ple_heads_per_ngram as u32,
        )
        .kv_u32("qwen4exp.ple.conv_kernel", spec.ple_conv_kernel as u32)
        .kv_u32("qwen4exp.ple.eos_token_id", pad_id)
        .kv_u32("qwen4exp.ple.image_token_id", image_pad_id)
        .kv_u32(
            "qwen4exp.embedding_length_per_layer_input",
            spec.ple_head_dim as u32,
        )
        .kv_array(
            "qwen4exp.ple.layer_multipliers",
            GgufArray::U64(ple_multipliers),
        )
        .kv_array("qwen4exp.ple.head_offsets", GgufArray::U64(ple_head_offsets))
        .kv_array(
            "qwen4exp.ple.head_vocab_sizes",
            GgufArray::U64(spec.ple_head_vocab_sizes.clone()),
        )
        .kv_f32("general.sampling.temp", 1.0)
        .kv_u32("general.sampling.top_k", 20)
        .kv_f32("general.sampling.top_p", 0.95)
        .kv_str("tokenizer.ggml.model", "gpt2")
        .kv_str("tokenizer.ggml.pre", "qwen4")
        .kv_array("tokenizer.ggml.tokens", GgufArray::String(tokens))
        .kv_array("tokenizer.ggml.token_type", GgufArray::I32(ttypes))
        .kv_array("tokenizer.ggml.merges", GgufArray::String(merges))
        .kv_u32("tokenizer.ggml.eos_token_id", eos_id)
        .kv_u32("tokenizer.ggml.padding_token_id", pad_id)
        .kv_bool("tokenizer.ggml.add_bos_token", false)
        .kv_bool("tokenizer.ggml.add_eos_token", false)
        .kv_bool("tokenizer.ggml.clean_spaces", false);

    let mut rng = DetRng(spec.seed);

    // Global tensors (Metal embed shader decodes Q4_0 only).
    let embd_ty = select_quant_for_ne0(if metal_compat { GgmlType::Q4_0 } else { GgmlType::Q8_0 }, d);
    let tok_embd = rng.vec(d * spec.vocab_size, 0.25);
    b.add_quantized_tensor(
        "token_embd.weight",
        &[d as u64, spec.vocab_size as u64],
        embd_ty,
        &tok_embd,
    );

    let ple_ty = select_quant_for_ne0(spec.ple_weight_type, spec.ple_head_dim);
    let ple_embd = rng.vec(spec.ple_head_dim * (total_ple_rows as usize), 0.20);
    b.add_quantized_tensor(
        "per_layer_token_embd.weight",
        &[spec.ple_head_dim as u64, total_ple_rows],
        ple_ty,
        &ple_embd,
    );

    let out_hc_norm = rng.norm_vec(hc_dim);
    b.add_f32_tensor("output_hc_norm.weight", &[hc_dim as u64], &out_hc_norm);
    let out_hc_down = rng.vec(hc_dim * hc_lr, 0.10);
    b.add_quantized_tensor(
        "output_hc_down.weight",
        &[hc_dim as u64, hc_lr as u64],
        GgmlType::BF16,
        &out_hc_down,
    );
    let out_hc_up = rng.vec(hc_lr * hc_dim, 0.10);
    b.add_quantized_tensor(
        "output_hc_up.weight",
        &[hc_lr as u64, hc_dim as u64],
        GgmlType::BF16,
        &out_hc_up,
    );

    let out_w = rng.vec(d * spec.vocab_size, 0.12);
    b.add_quantized_tensor(
        "output.weight",
        &[d as u64, spec.vocab_size as u64],
        embd_ty,
        &out_w,
    );

    let ple_emb_dim = ple_n_heads * spec.ple_head_dim;

    for (il, &recurrent) in is_recurrent.iter().enumerate() {
        let is_mtp = il >= n_trunk;
        let dense_pref = if is_mtp {
            GgmlType::Q4_0
        } else if metal_compat {
            GgmlType::Q4_K
        } else {
            GgmlType::Q8_0
        };
        let dense_d = select_quant_for_ne0(dense_pref, d);
        let dense_hc = select_quant_for_ne0(dense_pref, hc_dim);
        let dense_lr = select_quant_for_ne0(dense_pref, hc_lr);
        let dense_shexp_down = select_quant_for_ne0(dense_pref, spec.shared_expert_ff);

        // PLE fusion tensors on configured layers (default: blk.1)
        if spec.ple_layers.contains(&(il as u32)) {
            let ple_k_ty = select_quant_for_ne0(
                if metal_compat { GgmlType::Q4_K } else { GgmlType::Q8_0 },
                ple_emb_dim,
            );
            let ple_key = rng.vec(ple_emb_dim * hc_dim, 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.ple_key.weight"),
                &[ple_emb_dim as u64, hc_dim as u64],
                ple_k_ty,
                &ple_key,
            );
            let ple_val = rng.vec(ple_emb_dim * d, 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.ple_value.weight"),
                &[ple_emb_dim as u64, d as u64],
                ple_k_ty,
                &ple_val,
            );
            let ple_nk = rng.norm_vec(hc_dim);
            b.add_f32_tensor(format!("blk.{il}.ple_norm_key.weight"), &[hc_dim as u64], &ple_nk);
            let ple_nq = rng.norm_vec(hc_dim);
            b.add_f32_tensor(
                format!("blk.{il}.ple_norm_query.weight"),
                &[hc_dim as u64],
                &ple_nq,
            );
            let ple_nc = rng.norm_vec(hc_dim);
            b.add_f32_tensor(
                format!("blk.{il}.ple_norm_conv.weight"),
                &[hc_dim as u64],
                &ple_nc,
            );
            let ple_conv = rng.vec(spec.ple_conv_kernel * hc_dim, 0.20);
            b.add_quantized_tensor(
                format!("blk.{il}.ple_conv1d.weight"),
                &[spec.ple_conv_kernel as u64, hc_dim as u64],
                GgmlType::F16,
                &ple_conv,
            );
        }

        // Hyper-connection attn & ffn tensors
        for prefix in ["hc_attn", "hc_ffn"] {
            let norm = rng.norm_vec(hc_dim);
            b.add_f32_tensor(format!("blk.{il}.{prefix}_norm.weight"), &[hc_dim as u64], &norm);
            let down_inj = rng.vec(hc_dim * (hc_lr + hc), 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.{prefix}_down_inject.weight"),
                &[hc_dim as u64, (hc_lr + hc) as u64],
                dense_hc,
                &down_inj,
            );
            let up = rng.vec(hc_lr * hc_dim, 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.{prefix}_up.weight"),
                &[hc_lr as u64, hc_dim as u64],
                dense_lr,
                &up,
            );
        }

        if recurrent {
            // Gated DeltaNet layer
            let key_dim = spec.ssm_group_count * spec.ssm_state_size;
            let val_dim = spec.ssm_time_step_rank * spec.ssm_state_size;
            let conv_ch = key_dim * 2 + val_dim;
            let qkvz_out = conv_ch + val_dim;

            let qkv_gate = rng.vec(d * qkvz_out, 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.attn_qkv_gate.weight"),
                &[d as u64, qkvz_out as u64],
                dense_d,
                &qkv_gate,
            );
            let ba = rng.vec(d * (2 * spec.ssm_time_step_rank), 0.10);
            b.add_f32_tensor(
                format!("blk.{il}.ssm_beta_alpha.weight"),
                &[d as u64, (2 * spec.ssm_time_step_rank) as u64],
                &ba,
            );
            let conv1d = rng.vec(spec.ssm_conv_kernel * conv_ch, 0.20);
            b.add_f32_tensor(
                format!("blk.{il}.ssm_conv1d.weight"),
                &[spec.ssm_conv_kernel as u64, conv_ch as u64],
                &conv1d,
            );
            let dt_bias = rng.vec(spec.ssm_time_step_rank, 0.30);
            b.add_f32_tensor(
                format!("blk.{il}.ssm_dt.bias"),
                &[spec.ssm_time_step_rank as u64],
                &dt_bias,
            );
            // Pre-negated -exp(A_log) < 0
            let ssm_a: Vec<f32> = (0..spec.ssm_time_step_rank)
                .map(|_| -0.65 + rng.next_sym(0.35))
                .collect();
            b.add_f32_tensor(
                format!("blk.{il}.ssm_a"),
                &[spec.ssm_time_step_rank as u64],
                &ssm_a,
            );
            let ssm_norm = rng.norm_vec(spec.ssm_state_size);
            b.add_f32_tensor(
                format!("blk.{il}.ssm_norm.weight"),
                &[spec.ssm_state_size as u64],
                &ssm_norm,
            );
            let ssm_out_ty = select_quant_for_ne0(dense_pref, val_dim);
            let ssm_out = rng.vec(val_dim * d, 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.ssm_out.weight"),
                &[val_dim as u64, d as u64],
                ssm_out_ty,
                &ssm_out,
            );
        } else {
            // QSA full attention layer (trunk or MTP)
            let q_out = spec.n_heads * spec.head_dim;
            let q_gate_out = q_out * 2;
            let kv_out = spec.n_kv_heads * spec.head_dim;
            let idx_q_out = spec.indexer_n_heads * spec.indexer_head_dim;

            let wq = rng.vec(d * q_gate_out, 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.attn_q.weight"),
                &[d as u64, q_gate_out as u64],
                dense_d,
                &wq,
            );
            let wk = rng.vec(d * kv_out, 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.attn_k.weight"),
                &[d as u64, kv_out as u64],
                dense_d,
                &wk,
            );
            let wv = rng.vec(d * kv_out, 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.attn_v.weight"),
                &[d as u64, kv_out as u64],
                dense_d,
                &wv,
            );
            let q_norm = rng.norm_vec(spec.head_dim);
            b.add_f32_tensor(
                format!("blk.{il}.attn_q_norm.weight"),
                &[spec.head_dim as u64],
                &q_norm,
            );
            let k_norm = rng.norm_vec(spec.head_dim);
            b.add_f32_tensor(
                format!("blk.{il}.attn_k_norm.weight"),
                &[spec.head_dim as u64],
                &k_norm,
            );
            let o_ty = select_quant_for_ne0(dense_pref, q_out);
            let wo = rng.vec(q_out * d, 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.attn_output.weight"),
                &[q_out as u64, d as u64],
                o_ty,
                &wo,
            );

            let idx_q = rng.vec(d * idx_q_out, 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.indexer.q_proj.weight"),
                &[d as u64, idx_q_out as u64],
                GgmlType::BF16,
                &idx_q,
            );
            let idx_k = rng.vec(d * spec.indexer_head_dim, 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.indexer.k_proj.weight"),
                &[d as u64, spec.indexer_head_dim as u64],
                GgmlType::BF16,
                &idx_k,
            );
            let idx_qn = rng.norm_vec(spec.indexer_head_dim);
            b.add_f32_tensor(
                format!("blk.{il}.indexer.q_norm.weight"),
                &[spec.indexer_head_dim as u64],
                &idx_qn,
            );
            let idx_kn = rng.norm_vec(spec.indexer_head_dim);
            b.add_f32_tensor(
                format!("blk.{il}.indexer.k_norm.weight"),
                &[spec.indexer_head_dim as u64],
                &idx_kn,
            );
        }

        // MoE router + routed experts + shared expert
        let router = rng.vec(d * spec.n_experts, 0.15);
        b.add_f32_tensor(
            format!("blk.{il}.ffn_gate_inp.weight"),
            &[d as u64, spec.n_experts as u64],
            &router,
        );

        let (gate_pref, up_pref, down_pref) = if is_mtp {
            (GgmlType::Q4_0, GgmlType::Q4_0, GgmlType::Q4_0)
        } else if metal_compat {
            match il % 4 {
                0 | 1 => (GgmlType::Q4_K, GgmlType::Q4_K, GgmlType::Q4_K),
                2 => (GgmlType::Q6_K, GgmlType::Q6_K, GgmlType::Q6_K),
                _ => (GgmlType::Q4_0, GgmlType::Q4_0, GgmlType::Q4_0),
            }
        } else {
            match il % 4 {
                0 => (GgmlType::Q4_K, GgmlType::Q4_K, GgmlType::Q4_K),
                1 => (GgmlType::Q4_K, GgmlType::Q6_K, GgmlType::Q4_K),
                2 => (GgmlType::Q6_K, GgmlType::Q4_K, GgmlType::Q6_K),
                _ => (GgmlType::Q4_K, GgmlType::Q8_0, GgmlType::Q8_0),
            }
        };
        let gate_ty = select_quant_for_ne0(gate_pref, d);
        let up_ty = select_quant_for_ne0(up_pref, d);
        let down_ty = select_quant_for_ne0(down_pref, spec.expert_ff);

        let gate_exps = rng.vec(d * spec.expert_ff * spec.n_experts, 0.10);
        b.add_quantized_tensor(
            format!("blk.{il}.ffn_gate_exps.weight"),
            &[d as u64, spec.expert_ff as u64, spec.n_experts as u64],
            gate_ty,
            &gate_exps,
        );
        let up_exps = rng.vec(d * spec.expert_ff * spec.n_experts, 0.10);
        b.add_quantized_tensor(
            format!("blk.{il}.ffn_up_exps.weight"),
            &[d as u64, spec.expert_ff as u64, spec.n_experts as u64],
            up_ty,
            &up_exps,
        );
        let down_exps = rng.vec(spec.expert_ff * d * spec.n_experts, 0.10);
        b.add_quantized_tensor(
            format!("blk.{il}.ffn_down_exps.weight"),
            &[spec.expert_ff as u64, d as u64, spec.n_experts as u64],
            down_ty,
            &down_exps,
        );

        let shexp_gate_inp = rng.vec(d, 0.10);
        b.add_f32_tensor(
            format!("blk.{il}.ffn_gate_inp_shexp.weight"),
            &[d as u64],
            &shexp_gate_inp,
        );
        let shexp_g = rng.vec(d * spec.shared_expert_ff, 0.10);
        b.add_quantized_tensor(
            format!("blk.{il}.ffn_gate_shexp.weight"),
            &[d as u64, spec.shared_expert_ff as u64],
            dense_d,
            &shexp_g,
        );
        let shexp_u = rng.vec(d * spec.shared_expert_ff, 0.10);
        b.add_quantized_tensor(
            format!("blk.{il}.ffn_up_shexp.weight"),
            &[d as u64, spec.shared_expert_ff as u64],
            dense_d,
            &shexp_u,
        );
        let shexp_dn = rng.vec(spec.shared_expert_ff * d, 0.10);
        b.add_quantized_tensor(
            format!("blk.{il}.ffn_down_shexp.weight"),
            &[spec.shared_expert_ff as u64, d as u64],
            dense_shexp_down,
            &shexp_dn,
        );

        // Built-in MTP extra tensors
        if is_mtp {
            let enorm = rng.norm_vec(d);
            b.add_f32_tensor(format!("blk.{il}.nextn.enorm.weight"), &[d as u64], &enorm);
            let hnorm = rng.norm_vec(hc_dim);
            b.add_f32_tensor(
                format!("blk.{il}.nextn.hnorm.weight"),
                &[hc_dim as u64],
                &hnorm,
            );
            let eh_ty = select_quant_for_ne0(GgmlType::Q4_0, 2 * d);
            let eh_proj = rng.vec((2 * d) * d, 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.nextn.eh_proj.weight"),
                &[(2 * d) as u64, d as u64],
                eh_ty,
                &eh_proj,
            );
            let hc_head_norm = rng.norm_vec(hc_dim);
            b.add_f32_tensor(
                format!("blk.{il}.nextn.hc_head_norm.weight"),
                &[hc_dim as u64],
                &hc_head_norm,
            );
            let hc_head_down = rng.vec(hc_dim * hc_lr, 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.nextn.hc_head_down.weight"),
                &[hc_dim as u64, hc_lr as u64],
                dense_hc,
                &hc_head_down,
            );
            let hc_head_up = rng.vec(hc_lr * hc_dim, 0.10);
            b.add_quantized_tensor(
                format!("blk.{il}.nextn.hc_head_up.weight"),
                &[hc_lr as u64, hc_dim as u64],
                dense_lr,
                &hc_head_up,
            );
        }
    }

    b.build()
}

/// Shape and quant choices for `build_mini_inkling2_gguf`.
#[derive(Clone, Debug)]
pub struct MiniInkling2Spec {
    pub seed: u64,
    /// `true` writes `inkling2_loop` with loop keys and controller tensors, `false` writes
    /// plain `inkling2`.
    pub looped: bool,
    pub hidden_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub n_layers: usize,
    pub attn_res_block_size: usize,
    pub loop_start: usize,
    pub loop_end: usize,
    pub loop_count: usize,
    pub loop_gate_rank: usize,
    /// Per physical layer, `true` = sliding window. Must have `n_layers` entries.
    pub layer_is_swa: Vec<bool>,
    pub n_experts: usize,
    pub n_experts_used: usize,
    /// Expert hidden width. Use a multiple of 64 so `ffn_down_exps` can be NVFP4.
    pub expert_ff: usize,
    pub rel_dim: usize,
    pub rel_extent: usize,
    pub sliding_window: usize,
    pub conv_kernel: usize,
    /// Padded vocabulary (rows of `token_embd` and `output`).
    pub vocab_size: usize,
    /// Tokenizer vocabulary. Must be at least 256.
    pub vocab_size_unpadded: usize,
    pub context_length: usize,
    pub rms_norm_eps: f32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_scale_floor: usize,
    pub log_scale_alpha: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    /// `0.0` leaves the key out.
    pub expert_weights_scale: f32,
    /// `0.0` leaves the key out.
    pub final_logit_softcap: f32,
    /// Layers below this index store NVFP4 experts, the rest Q8_0.
    pub nvfp4_expert_layers: usize,
    /// Quant type for dense matmul weights whose row length allows it.
    pub dense_type: GgmlType,
    /// Adds `.scale` tensors of every shape the loader accepts, one `.input_scale` and one
    /// F8_E4M3 weight.
    pub with_scales: bool,
    /// Adds `exp_probs_b.bias` on odd layers.
    pub with_exp_probs_b: bool,
}

impl Default for MiniInkling2Spec {
    fn default() -> Self {
        Self {
            seed: 0x1A2B_3C4D_5E6F_7081,
            looped: true,
            hidden_size: 64,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 16,
            n_layers: 8,
            attn_res_block_size: 2,
            loop_start: 2,
            loop_end: 6,
            loop_count: 3,
            loop_gate_rank: 4,
            // Full attention in the prelude (1), the loop core (3) and the coda (6).
            layer_is_swa: vec![true, false, true, false, true, true, false, true],
            n_experts: 8,
            n_experts_used: 2,
            expert_ff: 64,
            rel_dim: 4,
            rel_extent: 10,
            sliding_window: 8,
            conv_kernel: 4,
            vocab_size: 320,
            vocab_size_unpadded: 300,
            context_length: 256,
            rms_norm_eps: 1e-6,
            qk_clip: 2.0,
            rel_clip: 1.0,
            log_scale_floor: 4,
            log_scale_alpha: 0.1,
            situ_beta: 4.0,
            situ_linear_beta: 25.0,
            expert_weights_scale: 2.0,
            final_logit_softcap: 30.0,
            nvfp4_expert_layers: 5,
            dense_type: GgmlType::Q8_0,
            with_scales: true,
            with_exp_probs_b: true,
        }
    }
}

impl MiniInkling2Spec {
    /// The same model without the loop: 8 layers run once each.
    pub fn no_loop() -> Self {
        Self {
            looped: false,
            ..Self::default()
        }
    }
}

/// Builds a small in-memory `inkling2` or `inkling2_loop` GGUF with every tensor and metadata
/// key of the real model.
pub fn build_mini_inkling2_gguf(spec: &MiniInkling2Spec) -> Vec<u8> {
    let arch = if spec.looped { "inkling2_loop" } else { "inkling2" };
    let d = spec.hidden_size;
    let hd = spec.head_dim;
    let nh = spec.n_heads;
    let n_kv = spec.n_kv_heads;
    let q_dim = nh * hd;
    let kv_dim = n_kv * hd;
    let nc = spec.conv_kernel;
    let ff = spec.expert_ff;
    let n_exp = spec.n_experts;
    assert_eq!(spec.layer_is_swa.len(), spec.n_layers);
    assert!(spec.vocab_size_unpadded >= 256 && spec.vocab_size_unpadded <= spec.vocab_size);
    assert!(nh.is_multiple_of(n_kv));

    let (tokens, ttypes, merges, eos_id, pad_id, _) = synthetic_qwen4_vocab(spec.vocab_size_unpadded);

    let key = |s: &str| format!("{arch}.{s}");
    let mut b = GgufBuilder::new()
        .kv_str("general.architecture", arch)
        .kv_str("general.name", "mini-inkling-2")
        .kv_u32(key("block_count"), spec.n_layers as u32)
        .kv_u32(key("context_length"), spec.context_length as u32)
        .kv_u32(key("embedding_length"), d as u32)
        // The real GGUF stores both head counts as per-layer arrays.
        .kv_array(
            key("attention.head_count"),
            GgufArray::I32(vec![nh as i32; spec.n_layers]),
        )
        .kv_array(
            key("attention.head_count_kv"),
            GgufArray::I32(vec![n_kv as i32; spec.n_layers]),
        )
        .kv_u32(key("attention.key_length"), hd as u32)
        .kv_u32(key("attention.value_length"), hd as u32)
        .kv_f32(key("attention.layer_norm_rms_epsilon"), spec.rms_norm_eps)
        .kv_f32(key("attention.qk_clip"), spec.qk_clip)
        .kv_u32(key("attn_res.block_size"), spec.attn_res_block_size as u32)
        .kv_u32(key("shortconv.l_cache"), nc as u32)
        .kv_u32(key("attention.relative_length"), spec.rel_dim as u32)
        .kv_u32(key("attention.relative_extent"), spec.rel_extent as u32)
        .kv_f32(key("attention.relative_clip"), spec.rel_clip)
        .kv_u32(key("attention.log_scale_floor"), spec.log_scale_floor as u32)
        .kv_f32(key("attention.log_scale_alpha"), spec.log_scale_alpha)
        .kv_u32(key("vocab_size"), spec.vocab_size as u32)
        .kv_u32(key("vocab_size_unpadded"), spec.vocab_size_unpadded as u32)
        .kv_u32(key("expert_count"), n_exp as u32)
        .kv_u32(key("expert_used_count"), spec.n_experts_used as u32)
        .kv_u32(key("expert_feed_forward_length"), ff as u32)
        .kv_f32(key("activation.situ_beta"), spec.situ_beta)
        .kv_f32(key("activation.situ_linear_beta"), spec.situ_linear_beta)
        .kv_u32(key("attention.sliding_window"), spec.sliding_window as u32)
        .kv_array(
            key("attention.sliding_window_pattern"),
            GgufArray::Bool(spec.layer_is_swa.clone()),
        );
    if spec.expert_weights_scale != 0.0 {
        b = b.kv_f32(key("expert_weights_scale"), spec.expert_weights_scale);
    }
    if spec.final_logit_softcap != 0.0 {
        b = b.kv_f32(key("final_logit_softcapping"), spec.final_logit_softcap);
    }
    if spec.looped {
        b = b
            .kv_u32(key("loop.start"), spec.loop_start as u32)
            .kv_u32(key("loop.end"), spec.loop_end as u32)
            .kv_u32(key("loop.count"), spec.loop_count as u32)
            .kv_u32(key("loop.gate_rank"), spec.loop_gate_rank as u32);
    }
    let mut b = b
        .kv_str("tokenizer.ggml.model", "gpt2")
        .kv_str("tokenizer.ggml.pre", "inkling2")
        .kv_array("tokenizer.ggml.tokens", GgufArray::String(tokens))
        .kv_array("tokenizer.ggml.token_type", GgufArray::I32(ttypes))
        .kv_array("tokenizer.ggml.merges", GgufArray::String(merges))
        .kv_u32("tokenizer.ggml.eos_token_id", eos_id)
        .kv_u32("tokenizer.ggml.padding_token_id", pad_id)
        .kv_bool("tokenizer.ggml.add_bos_token", false)
        .kv_bool("tokenizer.ggml.add_eos_token", false)
        .kv_bool("tokenizer.ggml.clean_spaces", false);

    let mut rng = DetRng(spec.seed);
    let dense = |ne0: usize| select_quant_for_ne0(spec.dense_type, ne0);

    b.add_quantized_tensor(
        "token_embd.weight",
        &[d as u64, spec.vocab_size as u64],
        dense(d),
        &rng.vec(d * spec.vocab_size, 0.25),
    );
    b.add_f32_tensor("token_embd_norm.weight", &[d as u64], &rng.norm_vec(d));
    b.add_quantized_tensor(
        "output.weight",
        &[d as u64, spec.vocab_size as u64],
        dense(d),
        &rng.vec(d * spec.vocab_size, 0.12),
    );
    b.add_f32_tensor("output_norm.weight", &[d as u64], &rng.norm_vec(d));
    b.add_f32_tensor("output_res_query.weight", &[d as u64], &rng.vec(d, 1.0));

    for il in 0..spec.n_layers {
        let p = format!("blk.{il}");
        let is_swa = spec.layer_is_swa[il];
        let ext = if is_swa { spec.sliding_window } else { spec.rel_extent };

        // Attention projections.
        for (name, cols, rows) in [
            ("attn_q", d, q_dim),
            ("attn_k", d, kv_dim),
            ("attn_v", d, kv_dim),
            ("attn_output", q_dim, d),
        ] {
            b.add_quantized_tensor(
                format!("{p}.{name}.weight"),
                &[cols as u64, rows as u64],
                dense(cols),
                &rng.vec(cols * rows, 0.2),
            );
        }
        // One F8_E4M3 weight, which llama.cpp only accepts together with a scale.
        let gate_vals = rng.vec(d * q_dim, 0.2);
        if spec.with_scales && il == spec.n_layers - 1 {
            b.add_quantized_tensor(
                format!("{p}.attn_gate.weight"),
                &[d as u64, q_dim as u64],
                GgmlType::F8_E4M3,
                &gate_vals,
            );
            b.add_f32_tensor(format!("{p}.attn_gate.scale"), &[1], &[0.75]);
        } else {
            b.add_quantized_tensor(
                format!("{p}.attn_gate.weight"),
                &[d as u64, q_dim as u64],
                dense(d),
                &gate_vals,
            );
        }
        if spec.with_scales {
            if il == 0 {
                // per tensor
                b.add_f32_tensor(format!("{p}.attn_q.scale"), &[1], &[1.25]);
                b.add_f32_tensor(format!("{p}.attn_q.input_scale"), &[1], &[0.5]);
            }
            if il == 1 {
                // per output row
                let s: Vec<f32> = (0..d).map(|_| 1.0 + rng.next_sym(0.3)).collect();
                b.add_f32_tensor(format!("{p}.attn_output.scale"), &[d as u64], &s);
            }
        }

        b.add_f32_tensor(
            format!("{p}.attn_q_clip.weight"),
            &[hd as u64, nh as u64],
            &rng.norm_vec(hd * nh),
        );
        b.add_quantized_tensor(
            format!("{p}.attn_sink_proj.weight"),
            &[d as u64, nh as u64],
            dense(d),
            &rng.vec(d * nh, 0.1),
        );
        b.add_quantized_tensor(
            format!("{p}.attn_rel.weight"),
            &[d as u64, (spec.rel_dim * nh) as u64],
            dense(d),
            &rng.vec(d * spec.rel_dim * nh, 0.2),
        );
        b.add_f32_tensor(
            format!("{p}.attn_rel_bias.weight"),
            &[spec.rel_dim as u64, ext as u64],
            &rng.vec(spec.rel_dim * ext, 0.5),
        );
        b.add_f32_tensor(
            format!("{p}.attn_rel_clip.weight"),
            &[spec.rel_dim as u64, nh as u64],
            &rng.norm_vec(spec.rel_dim * nh),
        );
        for (name, ch) in [
            ("attn_k_conv", kv_dim),
            ("attn_v_conv", kv_dim),
            ("attn_post_conv", d),
            ("ffn_post_conv", d),
        ] {
            b.add_f32_tensor(
                format!("{p}.{name}.weight"),
                &[nc as u64, ch as u64],
                &rng.vec(nc * ch, 0.5),
            );
        }
        if is_swa {
            b.add_f32_tensor(format!("{p}.attn_norm.weight"), &[d as u64], &rng.norm_vec(d));
        } else {
            for name in ["attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm"] {
                b.add_f32_tensor(format!("{p}.{name}.weight"), &[d as u64], &rng.norm_vec(d));
            }
            for name in ["attn_k_conv_proj", "attn_v_conv_proj"] {
                b.add_quantized_tensor(
                    format!("{p}.{name}.weight"),
                    &[d as u64, (nc * n_kv) as u64],
                    dense(d),
                    &rng.vec(d * nc * n_kv, 0.1),
                );
            }
        }
        if il > 0 {
            let nq = if is_swa { 1 } else { 3 };
            b.add_f32_tensor(
                format!("{p}.attn_res_query.weight"),
                &[d as u64, nq as u64],
                &rng.vec(d * nq, 1.0),
            );
        }
        b.add_f32_tensor(format!("{p}.ffn_res_query.weight"), &[d as u64], &rng.vec(d, 1.0));

        // MoE.
        b.add_f32_tensor(format!("{p}.ffn_norm.weight"), &[d as u64], &rng.norm_vec(d));
        b.add_f32_tensor(
            format!("{p}.ffn_gate_inp.weight"),
            &[d as u64, n_exp as u64],
            &rng.vec(d * n_exp, 0.3),
        );
        if spec.with_exp_probs_b && il % 2 == 1 {
            b.add_f32_tensor(format!("{p}.exp_probs_b.bias"), &[n_exp as u64], &rng.vec(n_exp, 0.2));
        }
        let exp_pref = if il < spec.nvfp4_expert_layers {
            GgmlType::NVFP4
        } else {
            GgmlType::Q8_0
        };
        b.add_quantized_tensor(
            format!("{p}.ffn_gate_up_exps.weight"),
            &[d as u64, (2 * ff) as u64, n_exp as u64],
            select_quant_for_ne0(exp_pref, d),
            &rng.vec(d * 2 * ff * n_exp, 0.2),
        );
        b.add_quantized_tensor(
            format!("{p}.ffn_down_exps.weight"),
            &[ff as u64, d as u64, n_exp as u64],
            select_quant_for_ne0(exp_pref, ff),
            &rng.vec(ff * d * n_exp, 0.2),
        );
        if spec.with_scales {
            match il {
                // per tensor
                2 => b.add_f32_tensor(format!("{p}.ffn_gate_up_exps.scale"), &[1], &[0.8]),
                // per expert
                3 => {
                    let s: Vec<f32> = (0..n_exp).map(|_| 1.0 + rng.next_sym(0.3)).collect();
                    b.add_f32_tensor(format!("{p}.ffn_down_exps.scale"), &[n_exp as u64], &s);
                }
                // per output row and expert
                4 => {
                    let s: Vec<f32> = (0..2 * ff * n_exp).map(|_| 1.0 + rng.next_sym(0.3)).collect();
                    b.add_f32_tensor(
                        format!("{p}.ffn_gate_up_exps.scale"),
                        &[(2 * ff) as u64, n_exp as u64],
                        &s,
                    );
                }
                _ => {}
            }
        }

        // Loop controllers on the core layers.
        if spec.looped && il >= spec.loop_start && il < spec.loop_end {
            let rank = spec.loop_gate_rank;
            b.add_f32_tensor(
                format!("{p}.loop_msg_query.weight"),
                &[d as u64, 4],
                &rng.vec(d * 4, 1.0),
            );
            for c in ["q", "k", "v", "ffn"] {
                b.add_f32_tensor(
                    format!("{p}.loop_{c}_ctrl_down.weight"),
                    &[(2 * d) as u64, rank as u64],
                    &rng.vec(2 * d * rank, 0.2),
                );
                b.add_f32_tensor(
                    format!("{p}.loop_{c}_ctrl_gain.weight"),
                    &[rank as u64, d as u64],
                    &rng.vec(rank * d, 0.3),
                );
                b.add_f32_tensor(
                    format!("{p}.loop_{c}_ctrl_forget.weight"),
                    &[rank as u64, d as u64],
                    &rng.vec(rank * d, 0.3),
                );
            }
        }
    }

    b.build()
}

/// Shape and quant choices for `build_mini_glimmer_gguf`.
#[derive(Clone, Debug)]
pub struct MiniGlimmerSpec {
    pub seed: u64,
    /// Must be a multiple of 256 (Q4_K row length).
    pub hidden_size: usize,
    /// Must be a multiple of 256.
    pub ff_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    /// `n_heads * head_dim` must be a multiple of 256.
    pub head_dim: usize,
    pub n_layers: usize,
    /// Per layer, `true` = sliding window with RoPE. Must have `n_layers` entries.
    pub layer_is_swa: Vec<bool>,
    pub sliding_window: usize,
    /// At least 272.
    pub vocab_size: usize,
    pub context_length: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub logit_scale: f32,
    /// `0.0` leaves the key out.
    pub final_logit_softcap: f32,
    /// `true` stores every matrix as Q4_K in G256 form (one scale and offset per 256 weights),
    /// like the real INT4 file. `false` stores ordinary Q4_K.
    pub g256: bool,
}

impl Default for MiniGlimmerSpec {
    fn default() -> Self {
        Self {
            seed: 0x61B3_3E12_0015_3000,
            hidden_size: 256,
            ff_dim: 512,
            // The GPU attention kernels need a head dim that is a multiple of 64.
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 64,
            n_layers: 8,
            layer_is_swa: vec![true, true, true, false, true, true, true, false],
            sliding_window: 6,
            vocab_size: 320,
            context_length: 512,
            rms_norm_eps: 1e-5,
            rope_theta: 500_000.0,
            logit_scale: 0.35,
            final_logit_softcap: 20.0,
            g256: true,
        }
    }
}

/// Special token ids of the mini Glimmer vocabulary.
pub const MINI_GLIMMER_PAD: u32 = 256;
pub const MINI_GLIMMER_BOS: u32 = 257;
pub const MINI_GLIMMER_EOS: u32 = 258;
pub const MINI_GLIMMER_EOT: u32 = 259;
pub const MINI_GLIMMER_EOM: u32 = 260;
pub const MINI_GLIMMER_START: u32 = 261;

/// `(tokens, token_types, merges)` of the mini Glimmer tokenizer: 256 byte tokens, the
/// special tokens above, `<|message|>` as the last id and a mask token before it.
fn synthetic_glimmer_vocab(vocab_size: usize) -> (Vec<String>, Vec<i32>, Vec<String>) {
    assert!(vocab_size >= 272);
    let (mut tokens, mut ttypes, merges, _, _, _) = synthetic_qwen4_vocab(vocab_size);
    let mut set = |id: usize, s: &str| {
        tokens[id] = s.to_string();
        ttypes[id] = 3;
    };
    set(MINI_GLIMMER_PAD as usize, "<|finetune_right_pad|>");
    set(MINI_GLIMMER_BOS as usize, "<|begin_of_text|>");
    set(MINI_GLIMMER_EOS as usize, "<|end_of_text|>");
    set(MINI_GLIMMER_EOT as usize, "<|eot|>");
    set(MINI_GLIMMER_EOM as usize, "<|eom|>");
    set(MINI_GLIMMER_START as usize, "<|start|>");
    set(vocab_size - 2, "<|reserved_special_token_mask|>");
    set(vocab_size - 1, "<|message|>");
    (tokens, ttypes, merges)
}

fn add_glimmer_tokenizer_kv(b: GgufBuilder, vocab_size: usize, pre: &str) -> GgufBuilder {
    let (tokens, ttypes, merges) = synthetic_glimmer_vocab(vocab_size);
    b.kv_str("tokenizer.ggml.model", "gpt2")
        .kv_str("tokenizer.ggml.pre", pre)
        .kv_array("tokenizer.ggml.tokens", GgufArray::String(tokens))
        .kv_array("tokenizer.ggml.token_type", GgufArray::I32(ttypes))
        .kv_array("tokenizer.ggml.merges", GgufArray::String(merges))
        .kv_u32("tokenizer.ggml.bos_token_id", MINI_GLIMMER_BOS)
        .kv_u32("tokenizer.ggml.eos_token_id", MINI_GLIMMER_EOS)
        .kv_u32("tokenizer.ggml.padding_token_id", MINI_GLIMMER_PAD)
        .kv_u32("tokenizer.ggml.eot_token_id", MINI_GLIMMER_EOT)
        .kv_bool("tokenizer.ggml.add_bos_token", true)
        .kv_bool("tokenizer.ggml.add_sep_token", false)
        .kv_bool("tokenizer.ggml.add_eos_token", false)
}

/// Adds a `[cols, rows]` matrix as Q4_K, in G256 form when `g256` is set. The G256 min
/// multiplier varies by row so loaders cannot assume one value.
fn add_q4k_matrix(
    b: &mut GgufBuilder,
    name: String,
    cols: usize,
    rows: usize,
    values: &[f32],
    g256: bool,
) {
    assert!(cols.is_multiple_of(256), "{name}: Q4_K needs a row length that is a multiple of 256");
    if !g256 {
        b.add_quantized_tensor(name, &[cols as u64, rows as u64], GgmlType::Q4_K, values);
        return;
    }
    let mut bytes = Vec::with_capacity(rows * cols / 256 * 144);
    for r in 0..rows {
        let m = [21u8, 9, 63, 1][r % 4];
        bytes.extend_from_slice(
            &quantize_row_q4_k_g256(&values[r * cols..(r + 1) * cols], m).expect("valid G256 row"),
        );
    }
    b.add_raw_tensor(name, &[cols as u64, rows as u64], GgmlType::Q4_K, bytes);
}

/// Builds a small in-memory `muse-glimmer` GGUF with every tensor and metadata key of the real
/// INT4 file.
pub fn build_mini_glimmer_gguf(spec: &MiniGlimmerSpec) -> Vec<u8> {
    let arch = "muse-glimmer";
    let d = spec.hidden_size;
    let hd = spec.head_dim;
    let q_dim = spec.n_heads * hd;
    let kv_dim = spec.n_kv_heads * hd;
    let ff = spec.ff_dim;
    assert_eq!(spec.layer_is_swa.len(), spec.n_layers);
    assert!(spec.n_heads.is_multiple_of(spec.n_kv_heads));
    assert!(hd.is_multiple_of(2));

    let key = |s: &str| format!("{arch}.{s}");
    let mut b = GgufBuilder::new()
        .kv_str("general.architecture", arch)
        .kv_str("general.name", "mini-glimmer")
        .kv_u32(key("block_count"), spec.n_layers as u32)
        .kv_u32(key("context_length"), spec.context_length as u32)
        .kv_u32(key("embedding_length"), d as u32)
        .kv_u32(key("feed_forward_length"), ff as u32)
        .kv_u32(key("attention.head_count"), spec.n_heads as u32)
        .kv_u32(key("attention.head_count_kv"), spec.n_kv_heads as u32)
        .kv_u32(key("attention.key_length"), hd as u32)
        .kv_u32(key("attention.value_length"), hd as u32)
        .kv_f32(key("attention.layer_norm_rms_epsilon"), spec.rms_norm_eps)
        .kv_f32(key("rope.freq_base"), spec.rope_theta)
        .kv_f32(key("rope.freq_base_swa"), spec.rope_theta)
        .kv_u32(key("rope.dimension_count"), hd as u32)
        .kv_u32(key("attention.sliding_window"), spec.sliding_window as u32)
        .kv_array(
            key("attention.sliding_window_pattern"),
            GgufArray::Bool(spec.layer_is_swa.clone()),
        )
        .kv_f32(key("logit_scale"), spec.logit_scale)
        .kv_u32(key("vocab_size"), spec.vocab_size as u32);
    if spec.final_logit_softcap != 0.0 {
        b = b.kv_f32(key("final_logit_softcapping"), spec.final_logit_softcap);
    }
    let mut b = add_glimmer_tokenizer_kv(b, spec.vocab_size, "inkling2");

    let mut rng = DetRng(spec.seed);
    let v = spec.vocab_size;
    add_q4k_matrix(&mut b, "token_embd.weight".into(), d, v, &rng.vec(d * v, 0.25), spec.g256);
    add_q4k_matrix(&mut b, "output.weight".into(), d, v, &rng.vec(d * v, 0.5), spec.g256);
    b.add_f32_tensor("output_norm.weight", &[d as u64], &rng.norm_vec(d));

    for il in 0..spec.n_layers {
        let p = format!("blk.{il}");
        for (name, cols, rows) in [
            ("attn_q", d, q_dim),
            ("attn_k", d, kv_dim),
            ("attn_v", d, kv_dim),
            ("attn_gate", d, q_dim),
            ("attn_output", q_dim, d),
            ("ffn_gate", d, ff),
            ("ffn_up", d, ff),
            ("ffn_down", ff, d),
        ] {
            let vals = rng.vec(cols * rows, 0.2);
            add_q4k_matrix(&mut b, format!("{p}.{name}.weight"), cols, rows, &vals, spec.g256);
        }
        for name in ["attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"] {
            b.add_f32_tensor(format!("{p}.{name}.weight"), &[d as u64], &rng.norm_vec(d));
        }
        // The real file stores a constant `qk_scale_factor` in `attn_q_norm` and ones in
        // `attn_k_norm`. Use varied values so a swapped or skipped weight shows up.
        let qn: Vec<f32> = (0..hd).map(|_| 2.0 + rng.next_sym(0.5)).collect();
        b.add_f32_tensor(format!("{p}.attn_q_norm.weight"), &[hd as u64], &qn);
        b.add_f32_tensor(format!("{p}.attn_k_norm.weight"), &[hd as u64], &rng.norm_vec(hd));
    }

    b.build()
}

/// Shape choices for `build_mini_dflash2_gguf`, a DFlash-2 drafter for the mini Glimmer model
/// of `MiniGlimmerSpec::default()`.
#[derive(Clone, Debug)]
pub struct MiniDFlash2Spec {
    pub seed: u64,
    /// Must equal the target's width.
    pub hidden_size: usize,
    pub ff_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub block_size: usize,
    pub conv_kernel: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    /// Target layers whose input is tapped.
    pub target_layers: Vec<usize>,
    /// Vocabulary of the target.
    pub vocab_size: usize,
    /// `0` leaves the sliding-window keys out.
    pub sliding_window: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    /// Stores the 4-bit matrices in G256 form, like the real file.
    pub g256: bool,
}

impl Default for MiniDFlash2Spec {
    fn default() -> Self {
        Self {
            seed: 0xDF1A_5402_0000_0001,
            hidden_size: 256,
            ff_dim: 512,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 64,
            block_size: 6,
            conv_kernel: 2,
            conv_group_size: 16,
            selector_rank: 8,
            selector_top_k: 4,
            target_layers: vec![1, 4, 7],
            vocab_size: 320,
            sliding_window: 6,
            rms_norm_eps: 1e-5,
            rope_theta: 500_000.0,
            g256: true,
        }
    }
}

/// Builds a small in-memory DFlash-2 drafter GGUF with every tensor and metadata key of
/// `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`. Like the real file it has no `token_embd` or
/// `output`.
pub fn build_mini_dflash2_gguf(spec: &MiniDFlash2Spec) -> Vec<u8> {
    let d = spec.hidden_size;
    let hd = spec.head_dim;
    let q_dim = spec.n_heads * hd;
    let kv_dim = spec.n_kv_heads * hd;
    let ff = spec.ff_dim;
    let rank = spec.selector_rank;
    let v = spec.vocab_size;
    let nf = spec.target_layers.len();
    let groups = d / spec.conv_group_size;
    let proj = 2 * spec.conv_kernel * groups;
    assert!(spec.n_heads.is_multiple_of(spec.n_kv_heads));
    assert!(d.is_multiple_of(spec.conv_group_size));

    let key = |s: &str| format!("dflash.{s}");
    let mut b = GgufBuilder::new()
        .kv_str("general.architecture", "dflash")
        .kv_str("general.name", "mini-dflash2")
        .kv_u32(key("block_count"), spec.n_layers as u32)
        .kv_u32(key("context_length"), 4096)
        .kv_u32(key("embedding_length"), d as u32)
        .kv_u32(key("feed_forward_length"), ff as u32)
        .kv_u32(key("attention.head_count"), spec.n_heads as u32)
        .kv_u32(key("attention.head_count_kv"), spec.n_kv_heads as u32)
        .kv_bool(key("attention.causal"), false)
        .kv_f32(key("rope.freq_base"), spec.rope_theta)
        .kv_f32(key("attention.layer_norm_rms_epsilon"), spec.rms_norm_eps)
        .kv_u32(key("attention.key_length"), hd as u32)
        .kv_u32(key("attention.value_length"), hd as u32)
        .kv_u32(key("block_size"), spec.block_size as u32)
        .kv_u32(key("conv_kernel_size"), spec.conv_kernel as u32)
        .kv_u32(key("conv_group_size"), spec.conv_group_size as u32)
        .kv_u32(key("selector_rank"), rank as u32)
        .kv_u32(key("selector_top_k"), spec.selector_top_k as u32)
        .kv_array(
            key("target_layers"),
            GgufArray::I32(spec.target_layers.iter().map(|&l| l as i32).collect()),
        );
    if spec.sliding_window > 0 {
        b = b
            .kv_u32(key("attention.sliding_window"), spec.sliding_window as u32)
            .kv_array(
                key("attention.sliding_window_pattern"),
                GgufArray::Bool(vec![true; spec.n_layers]),
            );
    }
    let mut b = add_glimmer_tokenizer_kv(b, v, "llama4")
        .kv_u32("tokenizer.ggml.mask_token_id", (v - 2) as u32);

    let mut rng = DetRng(spec.seed);
    b.add_quantized_tensor(
        "selector_hidden.weight",
        &[d as u64, rank as u64],
        GgmlType::BF16,
        &rng.vec(d * rank, 0.3),
    );
    for name in ["selector_predecessor.weight", "selector_successor.weight"] {
        b.add_quantized_tensor(name, &[rank as u64, v as u64], GgmlType::BF16, &rng.vec(rank * v, 1.0));
    }
    add_q4k_matrix(&mut b, "fc.weight".into(), nf * d, d, &rng.vec(nf * d * d, 0.2), spec.g256);
    b.add_f32_tensor("enc.output_norm.weight", &[d as u64], &rng.norm_vec(d));

    for il in 0..spec.n_layers {
        let p = format!("blk.{il}");
        for conv in ["attn", "ffn"] {
            // Base near an identity on the current tap, plus a smaller previous-slot tap.
            let mut base = Vec::with_capacity(d * spec.conv_kernel * 2);
            for _side in 0..2 {
                for tap in 0..spec.conv_kernel {
                    for _ in 0..d {
                        base.push(if tap == 0 { 1.0 } else { 0.0 } + rng.next_sym(0.3));
                    }
                }
            }
            b.add_f32_tensor(
                format!("{p}.{conv}_conv_base"),
                &[d as u64, spec.conv_kernel as u64, 2],
                &base,
            );
            b.add_quantized_tensor(
                format!("{p}.{conv}_conv_proj.weight"),
                &[d as u64, proj as u64],
                GgmlType::BF16,
                &rng.vec(d * proj, 0.05),
            );
        }
        for (name, cols, rows) in [
            ("attn_q", d, q_dim),
            ("attn_k", d, kv_dim),
            ("attn_v", d, kv_dim),
            ("attn_output", q_dim, d),
            ("ffn_gate", d, ff),
            ("ffn_up", d, ff),
            ("ffn_down", ff, d),
        ] {
            let vals = rng.vec(cols * rows, 0.2);
            add_q4k_matrix(&mut b, format!("{p}.{name}.weight"), cols, rows, &vals, spec.g256);
        }
        b.add_f32_tensor(format!("{p}.attn_norm.weight"), &[d as u64], &rng.norm_vec(d));
        b.add_f32_tensor(format!("{p}.ffn_norm.weight"), &[d as u64], &rng.norm_vec(d));
        let qn: Vec<f32> = (0..hd).map(|_| 2.0 + rng.next_sym(0.5)).collect();
        b.add_f32_tensor(format!("{p}.attn_q_norm.weight"), &[hd as u64], &qn);
        b.add_f32_tensor(format!("{p}.attn_k_norm.weight"), &[hd as u64], &rng.norm_vec(hd));
    }
    b.add_f32_tensor("output_norm.weight", &[d as u64], &rng.norm_vec(d));

    b.build()
}

#[cfg(test)]
mod inkling2_synthetic_tests {
    use super::*;
    use crate::gguf::GgufFile;
    use crate::tokenizer::Tokenizer;

    #[test]
    fn synthetic_inkling2_loop_gguf_parses() {
        let spec = MiniInkling2Spec::default();
        let bytes = build_mini_inkling2_gguf(&spec);
        assert_eq!(bytes, build_mini_inkling2_gguf(&spec), "builder must be deterministic");
        let g = GgufFile::from_bytes(bytes).unwrap();
        assert_eq!(g.get_str("general.architecture"), Some("inkling2_loop"));
        assert_eq!(g.get_u32("inkling2_loop.loop.count"), Some(3));
        assert_eq!(g.get_str("tokenizer.ggml.pre"), Some("inkling2"));

        // NVFP4 experts: 36 bytes per 64 weights.
        let gu = g.tensor("blk.0.ffn_gate_up_exps.weight").unwrap();
        assert_eq!(gu.ggml_type, GgmlType::NVFP4);
        assert_eq!(gu.dims[..3], [64, 128, 8]);
        assert_eq!(gu.byte_size, 64 * 128 * 8 / 64 * 36);
        let down = g.tensor("blk.0.ffn_down_exps.weight").unwrap();
        assert_eq!(down.ggml_type, GgmlType::NVFP4);
        assert_eq!(down.dims[..3], [64, 64, 8]);
        // Later layers keep Q8_0 experts, loop controllers stay F32.
        assert_eq!(
            g.tensor("blk.5.ffn_down_exps.weight").unwrap().ggml_type,
            GgmlType::Q8_0
        );
        assert_eq!(
            g.tensor("blk.2.loop_ffn_ctrl_gain.weight").unwrap().ggml_type,
            GgmlType::F32
        );
        // The NVFP4 tensor dequantizes to finite values of the right magnitude.
        let w = g.dequantize_tensor("blk.0.ffn_gate_up_exps.weight").unwrap();
        assert!(w.iter().all(|v| v.is_finite() && v.abs() <= 0.25));
        assert!(w.iter().any(|v| v.abs() > 0.1));

        // Padded embedding rows, unpadded tokenizer.
        assert_eq!(g.tensor("token_embd.weight").unwrap().dims[1], 320);
        let tok = Tokenizer::from_gguf(&g).unwrap();
        assert_eq!(tok.vocab_size(), 300);
    }

    #[test]
    fn synthetic_inkling2_no_loop_gguf_has_no_loop_tensors() {
        let g = GgufFile::from_bytes(build_mini_inkling2_gguf(&MiniInkling2Spec::no_loop())).unwrap();
        assert_eq!(g.get_str("general.architecture"), Some("inkling2"));
        assert!(g.get_u32("inkling2.loop.count").is_none());
        assert!(g.tensors().iter().all(|t| !t.name.contains(".loop_")));
        assert!(g.tensor("blk.7.ffn_post_conv.weight").is_some());
    }
}

/// Shape choices for `build_mini_dspark_gguf`, a DSpark drafter (`dflash` with the RNN Markov
/// head) for the mini Inkling 2 model of `MiniInkling2Spec::default()`.
#[derive(Clone, Debug)]
pub struct MiniDSparkSpec {
    pub seed: u64,
    /// Must equal the target's width.
    pub hidden_size: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub ff_dim: usize,
    pub block_size: usize,
    /// Target visit indexes, the last one usually the target's visit count (final norm).
    pub target_layers: Vec<usize>,
    pub markov_rank: usize,
    /// Tokenizer vocabulary of the target (`vocab_size_unpadded`).
    pub vocab_size: usize,
    /// llama.cpp `n_swa`.
    pub sliding_window: usize,
    pub layer_is_swa: Vec<bool>,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub final_logit_softcap: f32,
    /// Layer matmuls. The real file uses Q8_0.
    pub dense_type: GgmlType,
    /// `joint_proj`, `markov_w1`, `markov_w2`. The real file uses BF16.
    pub markov_type: GgmlType,
    pub eos_token_id: u32,
}

impl Default for MiniDSparkSpec {
    fn default() -> Self {
        Self {
            seed: 0x05BA_4C0D_D5BA_4C01,
            hidden_size: 64,
            n_layers: 3,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 16,
            ff_dim: 128,
            block_size: 8,
            // The mini target runs 16 visits: prelude 0-1, three core passes 2-13, coda 14-15.
            // Visit 6 restarts the second pass from the prelude output.
            target_layers: vec![1, 6, 11, 16],
            markov_rank: 8,
            vocab_size: 300,
            sliding_window: 6,
            layer_is_swa: vec![true, false, true],
            rms_norm_eps: 1e-6,
            rope_theta: 1.0e6,
            final_logit_softcap: 30.0,
            dense_type: GgmlType::Q8_0,
            markov_type: GgmlType::BF16,
            eos_token_id: 1,
        }
    }
}

/// Builds a small in-memory DSpark drafter GGUF with every tensor and metadata key of
/// `dspark-Inkling-2-Mini-Q8_0.gguf`. Like the real file it has no `token_embd` or `output`.
pub fn build_mini_dspark_gguf(spec: &MiniDSparkSpec) -> Vec<u8> {
    let d = spec.hidden_size;
    let hd = spec.head_dim;
    let q_dim = spec.n_heads * hd;
    let kv_dim = spec.n_kv_heads * hd;
    let ff = spec.ff_dim;
    let r = spec.markov_rank;
    let v = spec.vocab_size;
    let nf = spec.target_layers.len();
    assert_eq!(spec.layer_is_swa.len(), spec.n_layers);
    assert!(spec.n_heads.is_multiple_of(spec.n_kv_heads));

    let key = |s: &str| format!("dflash.{s}");
    let mut b = GgufBuilder::new()
        .kv_str("general.architecture", "dflash")
        .kv_str("general.name", "mini-dspark")
        .kv_u32(key("block_count"), spec.n_layers as u32)
        .kv_u32(key("context_length"), 4096)
        .kv_u32(key("embedding_length"), d as u32)
        .kv_u32(key("feed_forward_length"), ff as u32)
        .kv_u32(key("attention.head_count"), spec.n_heads as u32)
        .kv_u32(key("attention.head_count_kv"), spec.n_kv_heads as u32)
        .kv_u32(key("attention.key_length"), hd as u32)
        .kv_u32(key("attention.value_length"), hd as u32)
        .kv_u32(key("rope.dimension_count"), hd as u32)
        .kv_f32(key("rope.freq_base"), spec.rope_theta)
        .kv_f32(key("attention.layer_norm_rms_epsilon"), spec.rms_norm_eps)
        .kv_u32(key("attention.sliding_window"), spec.sliding_window as u32)
        .kv_array(
            key("attention.sliding_window_pattern"),
            GgufArray::Bool(spec.layer_is_swa.clone()),
        )
        .kv_f32(key("final_logit_softcapping"), spec.final_logit_softcap)
        .kv_u32(key("block_size"), spec.block_size as u32)
        .kv_array(
            key("target_layers"),
            GgufArray::I32(spec.target_layers.iter().map(|&l| l as i32).collect()),
        )
        .kv_bool(key("sample_from_anchor"), false)
        .kv_bool(key("has_confidence_head"), false)
        .kv_bool(key("has_markov_context"), true)
        .kv_str("tokenizer.ggml.model", "gpt2")
        .kv_str("tokenizer.ggml.pre", "inkling2")
        .kv_u32("tokenizer.ggml.eos_token_id", spec.eos_token_id)
        .kv_u32("tokenizer.ggml.mask_token_id", 0)
        .kv_bool("tokenizer.ggml.add_bos_token", false);

    let mut rng = DetRng(spec.seed);
    let dense = |ne0: usize| select_quant_for_ne0(spec.dense_type, ne0);

    let joint_dim = 2 * r + 2 * d;
    b.add_f32_tensor("joint_proj.bias", &[(3 * r) as u64], &rng.vec(3 * r, 0.3));
    b.add_quantized_tensor(
        "joint_proj.weight",
        &[joint_dim as u64, (3 * r) as u64],
        spec.markov_type,
        &rng.vec(joint_dim * 3 * r, 0.3),
    );
    // Real values are small and not normalized. Keep them away from zero so every tap matters.
    let mix: Vec<f32> = (0..nf).map(|_| 0.6 + rng.next_sym(0.4)).collect();
    b.add_f32_tensor("markov_ctx_mix.weight", &[nf as u64], &mix);
    b.add_f32_tensor("markov_ctx_norm.weight", &[d as u64], &rng.norm_vec(d));
    b.add_quantized_tensor(
        "markov_w1.weight",
        &[r as u64, v as u64],
        spec.markov_type,
        &rng.vec(r * v, 1.0),
    );
    b.add_quantized_tensor(
        "markov_w2.weight",
        &[r as u64, v as u64],
        spec.markov_type,
        &rng.vec(r * v, 1.0),
    );
    b.add_f32_tensor("markov_w2.bias", &[v as u64], &rng.vec(v, 0.5));
    b.add_f32_tensor(
        "mask_embd.weight",
        &[d as u64, (spec.block_size - 1) as u64],
        &rng.vec(d * (spec.block_size - 1), 1.0),
    );
    b.add_f32_tensor("output_norm.weight", &[d as u64], &rng.norm_vec(d));
    b.add_f32_tensor("token_embd_norm.weight", &[d as u64], &rng.norm_vec(d));

    for il in 0..spec.n_layers {
        let p = format!("blk.{il}");
        for (name, cols, rows) in [
            ("attn_q", d, q_dim),
            ("attn_k", d, kv_dim),
            ("attn_v", d, kv_dim),
            ("attn_output", q_dim, d),
            ("attn_k_ctx", d, kv_dim),
            ("attn_v_ctx", d, kv_dim),
            ("ffn_gate", d, ff),
            ("ffn_up", d, ff),
            ("ffn_down", ff, d),
        ] {
            b.add_quantized_tensor(
                format!("{p}.{name}.weight"),
                &[cols as u64, rows as u64],
                dense(cols),
                &rng.vec(cols * rows, 0.25),
            );
        }
        b.add_f32_tensor(format!("{p}.attn_norm.weight"), &[d as u64], &rng.norm_vec(d));
        for name in ["attn_q_norm", "attn_k_norm", "attn_k_ctx_norm"] {
            b.add_f32_tensor(format!("{p}.{name}.weight"), &[hd as u64], &rng.norm_vec(hd));
        }
        let mix: Vec<f32> = (0..nf).map(|_| 0.6 + rng.next_sym(0.4)).collect();
        b.add_f32_tensor(format!("{p}.ctx_mix.weight"), &[nf as u64], &mix);
        b.add_f32_tensor(format!("{p}.ctx_norm.weight"), &[d as u64], &rng.norm_vec(d));
        b.add_f32_tensor(format!("{p}.ffn_norm.weight"), &[d as u64], &rng.norm_vec(d));
    }

    b.build()
}
