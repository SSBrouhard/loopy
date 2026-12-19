use std::collections::HashMap;
use std::path::PathBuf;

use clap::Args;
use loopy_core::{detect_architecture, GemmaConfig, Inkling2Config, ModelArch, Qwen4Config};
use loopy_gguf::{GgmlType, GgufFile};
use serde::Serialize;

use crate::sys::{
    format_bytes, M1_MAX_BANDWIDTH_GB_S, M1_MAX_GPU_CORES, RTX_5090_BANDWIDTH_GB_S, RTX_5090_SMS,
};

/// Inspect GGUF metadata, tensor quantization breakdown, active params, and M1 Max estimates.
#[derive(Debug, Args)]
pub struct InspectArgs {
    /// Built-in name, cached filename or local GGUF path.
    pub model: PathBuf,

    /// Emit JSON instead of a human-readable summary.
    #[arg(long)]
    pub json: bool,

    /// Context length used for KV cache RAM estimation.
    #[arg(long, default_value_t = 4096)]
    pub ctx_len: usize,
}

#[derive(Debug, Serialize)]
pub struct QuantStat {
    pub quant_type: String,
    pub tensor_count: usize,
    pub elements: u64,
    pub bytes: u64,
}

/// Inkling 2 details that the shared report fields cannot express.
#[derive(Debug, Serialize)]
pub struct Inkling2Inspect {
    /// Layer visits per token, which is also the cache slot count.
    pub visits_per_token: usize,
    pub swa_visits: usize,
    pub full_visits: usize,
    pub loop_start: usize,
    pub loop_end: usize,
    pub loop_count: usize,
    pub loop_gate_rank: usize,
    pub vocab_size_unpadded: usize,
    pub rel_dim: usize,
    pub rel_extent: usize,
    pub conv_kernel: usize,
    /// FP16 K and V of all sliding-window slots at the report context length.
    pub kv_bytes_swa_slots: u64,
    /// FP16 K and V of all full-attention slots at the report context length.
    pub kv_bytes_full_slots: u64,
    /// FP32 short-conv history of all slots.
    pub conv_state_bytes: u64,
    /// Bytes one decoded token reads from the LM head.
    pub lm_head_bytes: u64,
    /// Bytes one decoded token reads from the loop controllers.
    pub loop_controller_bytes_per_token: u64,
    /// Bytes one decoded token reads from the selected experts.
    pub expert_bytes_per_token: u64,
}

#[derive(Debug, Serialize)]
pub struct InspectReport {
    pub path: String,
    pub model_name: Option<String>,
    pub architecture: String,
    pub gemma_variant: String,
    pub file_size_bytes: u64,
    pub n_layers: usize,
    pub swa_layers: usize,
    pub full_layers: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub context_length: usize,
    pub n_heads: usize,
    pub n_kv_heads_swa: usize,
    pub n_kv_heads_full: usize,
    pub head_dim_swa: usize,
    pub head_dim_full: usize,
    pub sliding_window: usize,
    pub n_experts: usize,
    pub active_experts: usize,
    pub quant_counts: Vec<QuantStat>,
    pub total_params: u64,
    pub active_params: u64,
    pub total_weight_bytes: u64,
    pub active_weight_bytes: u64,
    pub m1_max_bandwidth_gb_s: f64,
    pub theoretical_m1_max_tok_s: f64,
    pub rtx_5090_bandwidth_gb_s: f64,
    pub theoretical_rtx_5090_tok_s: f64,
    pub kv_cache_ctx_len: usize,
    pub kv_cache_bytes: u64,
    pub estimated_ram_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inkling2: Option<Inkling2Inspect>,
}

/// Builds an inspection report from a parsed `GgufFile` (Gemma 4 or Qwen4).
pub fn build_report(path: String, gguf: &GgufFile, ctx_len: usize) -> anyhow::Result<InspectReport> {
    match detect_architecture(gguf)? {
        ModelArch::Gemma4 => build_gemma4_report(path, gguf, ctx_len),
        ModelArch::Qwen4 => build_qwen4_report(path, gguf, ctx_len),
        ModelArch::Inkling2 => build_inkling2_report(path, gguf, ctx_len),
        ModelArch::Glimmer => build_glimmer_report(path, gguf, ctx_len),
    }
}

/// Muse Glimmer: one dense stack, so every layer tensor and the LM head are read per token.
fn build_glimmer_report(path: String, gguf: &GgufFile, ctx_len: usize) -> anyhow::Result<InspectReport> {
    let cfg = loopy_core::GlimmerConfig::from_gguf(gguf)?;
    let stats = cfg.estimate_params(gguf);
    let swa_layers = cfg.n_swa_layers();
    // FP16 K and V per cached position and layer; the engine keeps every position.
    let kv_cache_bytes = (cfg.n_layers * ctx_len * cfg.kv_dim() * 2 * 2) as u64;
    let active_weight_bytes = stats.active_bytes_per_token as u64;
    let ceiling = |gb_s: f64| {
        if active_weight_bytes > 0 {
            (gb_s * 1e9) / (active_weight_bytes as f64)
        } else {
            0.0
        }
    };
    Ok(InspectReport {
        path,
        model_name: cfg.model_name.clone(),
        architecture: cfg.arch.clone(),
        gemma_variant: "MuseGlimmer".to_string(),
        file_size_bytes: gguf.file_len() as u64,
        n_layers: cfg.n_layers,
        swa_layers,
        full_layers: cfg.n_layers - swa_layers,
        hidden_size: cfg.hidden_size,
        vocab_size: cfg.vocab_size,
        context_length: cfg.context_length,
        n_heads: cfg.n_heads,
        n_kv_heads_swa: cfg.n_kv_heads,
        n_kv_heads_full: cfg.n_kv_heads,
        head_dim_swa: cfg.head_dim,
        head_dim_full: cfg.head_dim,
        sliding_window: cfg.sliding_window,
        n_experts: 0,
        active_experts: 0,
        quant_counts: collect_quant_counts(gguf),
        total_params: stats.total_params,
        active_params: stats.active_params,
        total_weight_bytes: stats.total_tensor_bytes as u64,
        active_weight_bytes,
        m1_max_bandwidth_gb_s: M1_MAX_BANDWIDTH_GB_S,
        theoretical_m1_max_tok_s: ceiling(M1_MAX_BANDWIDTH_GB_S),
        rtx_5090_bandwidth_gb_s: RTX_5090_BANDWIDTH_GB_S,
        theoretical_rtx_5090_tok_s: ceiling(RTX_5090_BANDWIDTH_GB_S),
        kv_cache_ctx_len: ctx_len,
        kv_cache_bytes,
        estimated_ram_bytes: stats.total_tensor_bytes as u64 + kv_cache_bytes + 256 * 1024 * 1024,
        inkling2: None,
    })
}

fn collect_quant_counts(gguf: &GgufFile) -> Vec<QuantStat> {
    let mut by_type: HashMap<GgmlType, (usize, u64, u64)> = HashMap::new();
    for t in gguf.tensors() {
        let entry = by_type.entry(t.ggml_type).or_insert((0, 0, 0));
        entry.0 += 1;
        entry.1 += t.n_elements() as u64;
        entry.2 += t.byte_size as u64;
    }
    let mut quant_counts: Vec<QuantStat> = by_type
        .into_iter()
        .map(|(ty, (tensor_count, elements, bytes))| QuantStat {
            quant_type: ty.name().to_string(),
            tensor_count,
            elements,
            bytes,
        })
        .collect();
    quant_counts.sort_by(|a, b| {
        b.bytes
            .cmp(&a.bytes)
            .then_with(|| a.quant_type.cmp(&b.quant_type))
    });
    quant_counts
}

fn build_qwen4_report(
    path: String,
    gguf: &GgufFile,
    ctx_len: usize,
) -> anyhow::Result<InspectReport> {
    let cfg = Qwen4Config::from_gguf(gguf)?;
    let stats = cfg.estimate_params(gguf);
    let quant_counts = collect_quant_counts(gguf);

    let gdn_layers = cfg.gdn_layer_count();
    let qsa_layers = cfg.qsa_layer_count();
    let total_qsa_with_mtp = qsa_layers + usize::from(cfg.has_mtp());

    let qsa_kv_bytes: u64 = (total_qsa_with_mtp as u64)
        * ((ctx_len as u64)
            * (cfg.n_kv_heads as u64)
            * ((cfg.head_dim + cfg.value_dim) as u64)
            * 2
            + (ctx_len as u64) * (cfg.indexer_head_dim as u64) * 4
            + ((ctx_len / 4).max(1) as u64) * (cfg.indexer_head_dim as u64) * 4);
    let gdn_state_bytes: u64 = (gdn_layers as u64)
        * ((cfg.ssm_conv_history() * cfg.ssm_conv_channels() * 4) as u64
            + (cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size * 4) as u64);
    let ple_state_bytes: u64 = if cfg.has_ple() {
        (cfg.ple_layers.len() * cfg.ple_conv_history() * cfg.hc_dim() * 4) as u64
    } else {
        0
    };
    let kv_cache_bytes = qsa_kv_bytes + gdn_state_bytes + ple_state_bytes;

    // Exclude host-mmap'd PLE table from VRAM weight estimate.
    let ple_table_bytes = gguf
        .tensor("per_layer_token_embd.weight")
        .map(|t| t.byte_size as u64)
        .unwrap_or(0);
    let file_size_bytes = gguf.file_len() as u64;
    let vram_weight_bytes = (stats.total_tensor_bytes as u64).saturating_sub(ple_table_bytes);
    let runtime_overhead_bytes: u64 = 256 * 1024 * 1024;
    let estimated_ram_bytes = vram_weight_bytes + kv_cache_bytes + runtime_overhead_bytes;

    let active_weight_bytes = stats.active_bytes_per_token as u64;
    let theoretical_m1_max_tok_s = if active_weight_bytes > 0 {
        (M1_MAX_BANDWIDTH_GB_S * 1e9) / (active_weight_bytes as f64)
    } else {
        0.0
    };
    let theoretical_rtx_5090_tok_s = if active_weight_bytes > 0 {
        (RTX_5090_BANDWIDTH_GB_S * 1e9) / (active_weight_bytes as f64)
    } else {
        0.0
    };

    let variant_label = if cfg.has_mtp() {
        format!("Qwen4MoE+MTP({})", cfg.nextn_predict_layers)
    } else {
        "Qwen4MoE".to_string()
    };

    Ok(InspectReport {
        path,
        model_name: cfg.model_name.clone(),
        architecture: cfg.arch.clone(),
        gemma_variant: variant_label,
        file_size_bytes,
        n_layers: cfg.n_trunk_layers,
        swa_layers: gdn_layers,
        full_layers: qsa_layers,
        hidden_size: cfg.hidden_size,
        vocab_size: cfg.vocab_size,
        context_length: cfg.context_length,
        n_heads: cfg.n_heads,
        n_kv_heads_swa: cfg.ssm_group_count,
        n_kv_heads_full: cfg.n_kv_heads,
        head_dim_swa: cfg.ssm_state_size,
        head_dim_full: cfg.head_dim,
        sliding_window: cfg.indexer_top_k,
        n_experts: cfg.n_experts,
        active_experts: cfg.n_experts_used,
        quant_counts,
        total_params: stats.total_params,
        active_params: stats.active_params,
        total_weight_bytes: stats.total_tensor_bytes as u64,
        active_weight_bytes,
        m1_max_bandwidth_gb_s: M1_MAX_BANDWIDTH_GB_S,
        theoretical_m1_max_tok_s,
        rtx_5090_bandwidth_gb_s: RTX_5090_BANDWIDTH_GB_S,
        theoretical_rtx_5090_tok_s,
        kv_cache_ctx_len: ctx_len,
        kv_cache_bytes,
        estimated_ram_bytes,
        inkling2: None,
    })
}

fn build_inkling2_report(
    path: String,
    gguf: &GgufFile,
    ctx_len: usize,
) -> anyhow::Result<InspectReport> {
    let cfg = Inkling2Config::from_gguf(gguf)?;
    let stats = cfg.estimate_params(gguf);
    let quant_counts = collect_quant_counts(gguf);
    let schedule = cfg.visit_schedule();

    let swa_visits = schedule.iter().filter(|v| v.is_swa).count();
    let full_visits = schedule.len() - swa_visits;
    // FP16 K and V per cached position. Sliding-window slots keep at most one window.
    let kv_row_bytes = (cfg.kv_dim() * 2 * 2) as u64;
    let kv_bytes_swa_slots =
        swa_visits as u64 * ctx_len.min(cfg.sliding_window) as u64 * kv_row_bytes;
    let kv_bytes_full_slots = full_visits as u64 * ctx_len as u64 * kv_row_bytes;
    let conv_state_bytes =
        (cfg.n_slots() * cfg.conv_channels() * cfg.conv_history() * 4) as u64;
    let kv_cache_bytes = kv_bytes_swa_slots + kv_bytes_full_slots + conv_state_bytes;

    // Per-token traffic split by tensor group.
    let mut visits_per_layer = vec![0u64; cfg.n_phys_layers];
    let mut ctrl_visits_per_layer = vec![0u64; cfg.n_phys_layers];
    for v in &schedule {
        visits_per_layer[v.phys] += 1;
        if v.has_messages {
            ctrl_visits_per_layer[v.phys] += 1;
        }
    }
    let mut loop_controller_bytes_per_token = 0u64;
    let mut expert_bytes_per_token = 0u64;
    for t in gguf.tensors() {
        let layer = t
            .name
            .strip_prefix("blk.")
            .and_then(|r| r.split('.').next())
            .and_then(|l| l.parse::<usize>().ok())
            .filter(|&l| l < cfg.n_phys_layers);
        let Some(l) = layer else { continue };
        if t.name.contains(".loop_") {
            loop_controller_bytes_per_token += t.byte_size as u64 * ctrl_visits_per_layer[l];
        } else if t.name.contains("_exps.weight") {
            expert_bytes_per_token += t.byte_size as u64 * cfg.n_experts_used as u64
                / cfg.n_experts as u64
                * visits_per_layer[l];
        }
    }
    let lm_head_bytes = gguf
        .tensor("output.weight")
        .map(|t| t.byte_size as u64)
        .unwrap_or(0);

    let file_size_bytes = gguf.file_len() as u64;
    let runtime_overhead_bytes: u64 = 256 * 1024 * 1024;
    let estimated_ram_bytes =
        stats.total_tensor_bytes as u64 + kv_cache_bytes + runtime_overhead_bytes;

    let active_weight_bytes = stats.active_bytes_per_token as u64;
    let ceiling = |gb_s: f64| {
        if active_weight_bytes > 0 {
            (gb_s * 1e9) / (active_weight_bytes as f64)
        } else {
            0.0
        }
    };

    let variant_label = if cfg.has_loop() {
        format!(
            "Inkling2Loop(layers {}..{} x{})",
            cfg.loop_start, cfg.loop_end, cfg.loop_count
        )
    } else {
        "Inkling2".to_string()
    };
    let phys_swa = cfg.layer_is_swa.iter().filter(|&&s| s).count();

    Ok(InspectReport {
        path,
        model_name: cfg.model_name.clone(),
        architecture: cfg.arch.clone(),
        gemma_variant: variant_label,
        file_size_bytes,
        n_layers: cfg.n_phys_layers,
        swa_layers: phys_swa,
        full_layers: cfg.n_phys_layers - phys_swa,
        hidden_size: cfg.hidden_size,
        vocab_size: cfg.vocab_size,
        context_length: cfg.context_length,
        n_heads: cfg.n_heads,
        n_kv_heads_swa: cfg.n_kv_heads,
        n_kv_heads_full: cfg.n_kv_heads,
        head_dim_swa: cfg.head_dim,
        head_dim_full: cfg.head_dim,
        sliding_window: cfg.sliding_window,
        n_experts: cfg.n_experts,
        active_experts: cfg.n_experts_used,
        quant_counts,
        total_params: stats.total_params,
        active_params: stats.active_params,
        total_weight_bytes: stats.total_tensor_bytes as u64,
        active_weight_bytes,
        m1_max_bandwidth_gb_s: M1_MAX_BANDWIDTH_GB_S,
        theoretical_m1_max_tok_s: ceiling(M1_MAX_BANDWIDTH_GB_S),
        rtx_5090_bandwidth_gb_s: RTX_5090_BANDWIDTH_GB_S,
        theoretical_rtx_5090_tok_s: ceiling(RTX_5090_BANDWIDTH_GB_S),
        kv_cache_ctx_len: ctx_len,
        kv_cache_bytes,
        estimated_ram_bytes,
        inkling2: Some(Inkling2Inspect {
            visits_per_token: schedule.len(),
            swa_visits,
            full_visits,
            loop_start: cfg.loop_start,
            loop_end: cfg.loop_end,
            loop_count: cfg.loop_count,
            loop_gate_rank: cfg.loop_gate_rank,
            vocab_size_unpadded: cfg.vocab_size_unpadded,
            rel_dim: cfg.rel_dim,
            rel_extent: cfg.rel_extent,
            conv_kernel: cfg.conv_kernel,
            kv_bytes_swa_slots,
            kv_bytes_full_slots,
            conv_state_bytes,
            lm_head_bytes,
            loop_controller_bytes_per_token,
            expert_bytes_per_token,
        }),
    })
}

fn build_gemma4_report(
    path: String,
    gguf: &GgufFile,
    ctx_len: usize,
) -> anyhow::Result<InspectReport> {
    let cfg = GemmaConfig::from_gguf(gguf)?;
    let stats = cfg.estimate_params(gguf);
    let quant_counts = collect_quant_counts(gguf);

    let n_kv_heads_swa = cfg
        .layers
        .iter()
        .find(|l| l.is_swa)
        .map(|l| l.n_kv_heads)
        .unwrap_or(0);
    let n_kv_heads_full = cfg
        .layers
        .iter()
        .find(|l| !l.is_swa)
        .map(|l| l.n_kv_heads)
        .unwrap_or(0);

    let kv_cache_bytes: u64 = if cfg.is_assistant() {
        0
    } else {
        cfg.layers
            .iter()
            .filter(|l| l.kv_source_layer.is_none())
            .map(|l| {
                let cap = match l.sliding_window {
                    Some(w) => ctx_len.min(w),
                    None => ctx_len,
                };
                // FP16 K and V buffers: 2 bytes per element.
                (cap as u64)
                    * (l.n_kv_heads as u64)
                    * ((l.head_dim + l.value_dim) as u64)
                    * 2
            })
            .sum()
    };

    let file_size_bytes = gguf.file_len() as u64;
    let runtime_overhead_bytes: u64 = 128 * 1024 * 1024;
    let estimated_ram_bytes = file_size_bytes + kv_cache_bytes + runtime_overhead_bytes;

    let active_weight_bytes = stats.active_bytes_per_token as u64;
    let theoretical_m1_max_tok_s = if active_weight_bytes > 0 {
        (M1_MAX_BANDWIDTH_GB_S * 1e9) / (active_weight_bytes as f64)
    } else {
        0.0
    };
    let theoretical_rtx_5090_tok_s = if active_weight_bytes > 0 {
        (RTX_5090_BANDWIDTH_GB_S * 1e9) / (active_weight_bytes as f64)
    } else {
        0.0
    };

    Ok(InspectReport {
        path,
        model_name: cfg.model_name.clone(),
        architecture: cfg.arch.clone(),
        gemma_variant: cfg.variant.name().to_string(),
        file_size_bytes,
        n_layers: cfg.n_layers,
        swa_layers: cfg.swa_layer_count(),
        full_layers: cfg.full_layer_count(),
        hidden_size: cfg.hidden_size,
        vocab_size: cfg.vocab_size,
        context_length: cfg.context_length,
        n_heads: cfg.n_heads,
        n_kv_heads_swa,
        n_kv_heads_full,
        head_dim_swa: cfg.head_dim_swa,
        head_dim_full: cfg.head_dim_full,
        sliding_window: cfg.sliding_window,
        n_experts: cfg.n_experts,
        active_experts: cfg.n_experts_used,
        quant_counts,
        total_params: stats.total_params,
        active_params: stats.active_params,
        total_weight_bytes: stats.total_tensor_bytes as u64,
        active_weight_bytes,
        m1_max_bandwidth_gb_s: M1_MAX_BANDWIDTH_GB_S,
        theoretical_m1_max_tok_s,
        rtx_5090_bandwidth_gb_s: RTX_5090_BANDWIDTH_GB_S,
        theoretical_rtx_5090_tok_s,
        kv_cache_ctx_len: ctx_len,
        kv_cache_bytes,
        estimated_ram_bytes,
        inkling2: None,
    })
}

pub fn print_report(report: &InspectReport) {
    println!("Model:            {}", report.path);
    if let Some(ref name) = report.model_name {
        println!("Name:             {name}");
    }
    println!("Architecture:     {}", report.architecture);
    if let Some(ink) = &report.inkling2 {
        println!("Model variant:    {}", report.gemma_variant);
        println!(
            "Layers:           {} physical ({} SWA w={}, {} full), {} visits per token ({} SWA, {} full)",
            report.n_layers,
            report.swa_layers,
            report.sliding_window,
            report.full_layers,
            ink.visits_per_token,
            ink.swa_visits,
            ink.full_visits
        );
        println!(
            "Dimensions:       hidden={}, heads={}, kv_heads={} (d={}), vocab={} (padded {}), max_ctx={}",
            report.hidden_size,
            report.n_heads,
            report.n_kv_heads_full,
            report.head_dim_full,
            ink.vocab_size_unpadded,
            report.vocab_size,
            report.context_length
        );
        println!(
            "Attention extras: rel bias {} features over {} distances, short conv kernel {}, loop gate rank {}",
            ink.rel_dim, ink.rel_extent, ink.conv_kernel, ink.loop_gate_rank
        );
        println!(
            "Token traffic:    experts {}, LM head {}, loop controllers {}, rest dense attention and router",
            format_bytes(ink.expert_bytes_per_token),
            format_bytes(ink.lm_head_bytes),
            format_bytes(ink.loop_controller_bytes_per_token)
        );
        println!(
            "Sequence state:   FP16 KV@{} {} in SWA slots + {} in full slots, FP32 conv history {}",
            report.kv_cache_ctx_len,
            format_bytes(ink.kv_bytes_swa_slots),
            format_bytes(ink.kv_bytes_full_slots),
            format_bytes(ink.conv_state_bytes)
        );
    } else if report.architecture == "qwen4exp" {
        println!("Model variant:    {}", report.gemma_variant);
        println!(
            "Layers:           {} trunk ({} GDN recurrent, {} QSA top_k={})",
            report.n_layers, report.swa_layers, report.full_layers, report.sliding_window
        );
        println!(
            "Dimensions:       hidden={}, heads={}, kv_qsa={} (d={}), ssm_hk={} (d={}), vocab={}, max_ctx={}",
            report.hidden_size,
            report.n_heads,
            report.n_kv_heads_full,
            report.head_dim_full,
            report.n_kv_heads_swa,
            report.head_dim_swa,
            report.vocab_size,
            report.context_length
        );
    } else {
        println!("Gemma variant:    {}", report.gemma_variant);
        println!(
            "Layers:           {} total ({} SWA w={}, {} Full)",
            report.n_layers, report.swa_layers, report.sliding_window, report.full_layers
        );
        println!(
            "Dimensions:       hidden={}, heads={}, kv_swa={} (d={}), kv_full={} (d={}), vocab={}, max_ctx={}",
            report.hidden_size,
            report.n_heads,
            report.n_kv_heads_swa,
            report.head_dim_swa,
            report.n_kv_heads_full,
            report.head_dim_full,
            report.vocab_size,
            report.context_length
        );
    }
    if report.n_experts > 0 {
        println!(
            "MoE routing:      {} experts, {} active per token",
            report.n_experts, report.active_experts
        );
    }
    println!(
        "Parameters:       {:.3}B total, {:.3}B active per token",
        report.total_params as f64 / 1e9,
        report.active_params as f64 / 1e9
    );
    println!(
        "Weight traffic:   {} total, {} active per token",
        format_bytes(report.total_weight_bytes),
        format_bytes(report.active_weight_bytes)
    );
    println!(
        "M1 Max ceiling:   {:.1} tok/s (at {:.0} GB/s unified memory bandwidth, {} GPU cores)",
        report.theoretical_m1_max_tok_s, report.m1_max_bandwidth_gb_s, M1_MAX_GPU_CORES
    );
    println!(
        "RTX 5090 ceiling: {:.1} tok/s (at {:.0} GB/s GDDR7 memory bandwidth, {} SMs)",
        report.theoretical_rtx_5090_tok_s, report.rtx_5090_bandwidth_gb_s, RTX_5090_SMS
    );
    println!(
        "Estimated RAM:    {} (file {} + FP16 KV@{} {} + ~128 MiB scratch)",
        format_bytes(report.estimated_ram_bytes),
        format_bytes(report.file_size_bytes),
        report.kv_cache_ctx_len,
        format_bytes(report.kv_cache_bytes)
    );
    println!("\nQuantization breakdown:");
    println!(
        "  {:<10} {:>8} {:>14} {:>12}",
        "Type", "Tensors", "Elements", "Size"
    );
    for q in &report.quant_counts {
        println!(
            "  {:<10} {:>8} {:>14} {:>12}",
            q.quant_type,
            q.tensor_count,
            q.elements,
            format_bytes(q.bytes)
        );
    }
}

pub fn execute(mut args: InspectArgs) -> anyhow::Result<()> {
    args.model = crate::models::resolve_model_arg(&args.model)?;
    let gguf = GgufFile::open(&args.model)?;
    let report = build_report(args.model.display().to_string(), &gguf, args.ctx_len)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print_report(&report);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use loopy_gguf::{
        build_mini_gemma4_moe_gguf, build_mini_inkling2_gguf, build_mini_qwen4_gguf,
        MiniGemma4MoeSpec, MiniInkling2Spec, MiniQwen4Spec,
    };

    #[test]
    fn builds_report_from_synthetic_inkling2_gguf() {
        let spec = MiniInkling2Spec::default();
        let gguf = GgufFile::from_bytes(build_mini_inkling2_gguf(&spec)).unwrap();
        let ctx = 64;
        let report = build_report("mini_inkling2.gguf".to_string(), &gguf, ctx).unwrap();
        assert_eq!(report.architecture, "inkling2_loop");
        assert!(report.gemma_variant.starts_with("Inkling2Loop"));
        assert_eq!(report.n_layers, spec.n_layers);
        assert_eq!(report.n_experts, spec.n_experts);
        assert_eq!(report.active_experts, spec.n_experts_used);
        let ink = report.inkling2.as_ref().unwrap();
        // 8 physical layers plus two extra passes over the 4 core layers.
        assert_eq!(ink.visits_per_token, 16);
        // Core layers 2..6 are SWA, full, SWA, SWA. Physical SWA count is 5 of 8.
        assert_eq!(ink.swa_visits, 5 + 2 * 3);
        assert_eq!(ink.full_visits, 3 + 2);
        let kv_dim = (spec.n_kv_heads * spec.head_dim) as u64;
        assert_eq!(ink.kv_bytes_swa_slots, 11 * spec.sliding_window as u64 * kv_dim * 4);
        assert_eq!(ink.kv_bytes_full_slots, 5 * ctx as u64 * kv_dim * 4);
        assert_eq!(
            ink.conv_state_bytes,
            16 * (2 * kv_dim + 2 * spec.hidden_size as u64) * 3 * 4
        );
        // Looping makes one token read more weights than one copy of every dense tensor.
        assert!(ink.loop_controller_bytes_per_token > 0);
        assert!(ink.expert_bytes_per_token > 0);
        assert!(ink.lm_head_bytes > 0);
        assert!(report.active_weight_bytes > ink.expert_bytes_per_token + ink.lm_head_bytes);
        assert!(report.theoretical_rtx_5090_tok_s > 0.0);
        print_report(&report);
        let json = serde_json::to_string(&report).unwrap();
        assert!(json.contains("inkling2_loop") && json.contains("visits_per_token"));
    }

    #[test]
    fn builds_report_from_synthetic_qwen4_gguf() {
        let spec = MiniQwen4Spec::default();
        let bytes = build_mini_qwen4_gguf(&spec);
        let gguf = GgufFile::from_bytes(bytes).unwrap();
        let report = build_report("mini_qwen4.gguf".to_string(), &gguf, 4096).unwrap();
        assert_eq!(report.architecture, "qwen4exp");
        assert!(report.gemma_variant.starts_with("Qwen4MoE"));
        assert_eq!(report.n_layers, spec.n_trunk_layers);
        assert_eq!(report.n_experts, spec.n_experts);
        assert_eq!(report.active_experts, spec.n_experts_used);
        assert!(report.active_params < report.total_params);
        assert!(report.theoretical_rtx_5090_tok_s > 0.0);
        print_report(&report);
        let json = serde_json::to_string(&report).unwrap();
        assert!(json.contains("qwen4exp"));
    }

    #[test]
    fn builds_report_from_synthetic_moe_gguf() {
        let spec = MiniGemma4MoeSpec::default();
        let bytes = build_mini_gemma4_moe_gguf(&spec);
        let gguf = GgufFile::from_bytes(bytes).unwrap();
        let report = build_report("mini_moe.gguf".to_string(), &gguf, 4096).unwrap();
        assert_eq!(report.architecture, "gemma4");
        assert_eq!(report.gemma_variant, "Gemma4MoE");
        assert_eq!(report.n_layers, spec.is_swa.len());
        assert_eq!(report.n_experts, spec.n_experts);
        assert_eq!(report.active_experts, spec.n_experts_used);
        assert!(report.active_params < report.total_params);
        assert!(report.theoretical_m1_max_tok_s > 0.0);
        assert!(!report.quant_counts.is_empty());
        print_report(&report);
        let json = serde_json::to_string(&report).unwrap();
        assert!(json.contains("Gemma4MoE"));
    }
}
