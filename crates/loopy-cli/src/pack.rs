use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use clap::Args;
use loopy_gguf::{GgufFile, LoopyPack, PackedLayout};
use serde::Serialize;

use crate::sys::format_bytes;

/// Prebuild or inspect a 16 KiB page-aligned `.loopy-pack` weight cache for a GGUF file.
#[derive(Debug, Args)]
pub struct PackArgs {
    /// Model name or GGUF path. With --inspect, also accepts a .lpack file.
    pub model: PathBuf,

    /// Optional explicit output path for the `.lpack` file (defaults to ~/.cache/loopy/packs/<hash>.lpack).
    #[arg(short = 'o', long)]
    pub output: Option<PathBuf>,

    /// Rebuild the `.lpack` file even if a valid cached pack already exists.
    #[arg(long)]
    pub force: bool,

    /// Inspect pack metadata only without building if missing.
    #[arg(long)]
    pub inspect: bool,

    /// Emit JSON summary to stdout.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Serialize)]
pub struct PackLayoutStat {
    pub layout: String,
    pub entries: usize,
    pub bytes: u64,
}

#[derive(Debug, Serialize)]
pub struct PackSummary {
    pub source_gguf: String,
    pub pack_path: String,
    pub fingerprint: String,
    pub data_offset: usize,
    pub data_bytes: u64,
    pub pack_bytes: u64,
    pub entry_count: usize,
    pub layouts: Vec<PackLayoutStat>,
    pub rebuilt: bool,
    pub elapsed_ms: f64,
}

fn layout_kind_name(layout: &PackedLayout) -> &'static str {
    match layout {
        PackedLayout::LoopyQ4_0 { .. } => "LoopyQ4_0",
        PackedLayout::LoopyMoeQ4_0 { .. } => "LoopyMoeQ4_0",
        PackedLayout::LoopyQ6_K { .. } => "LoopyQ6_K",
        PackedLayout::RouterF16 { .. } => "RouterF16",
        PackedLayout::Qwen4HcDownStream { .. } => "Qwen4HcDownStream",
        PackedLayout::Qwen4HcUpColMajor { .. } => "Qwen4HcUpColMajor",
        PackedLayout::Qwen4MoeGateUpPair { .. } => "Qwen4MoeGateUpPair",
        PackedLayout::Qwen4MoeDownPacked { .. } => "Qwen4MoeDownPacked",
        PackedLayout::Inkling2Bf16Mat { .. } => "Inkling2Bf16Mat",
        PackedLayout::Inkling2MoeGateUpPair { .. } => "Inkling2MoeGateUpPair",
        PackedLayout::Inkling2MoeDownNvfp4 { .. } => "Inkling2MoeDownNvfp4",
        PackedLayout::Inkling2MoeDownIq4Nl { .. } => "Inkling2MoeDownIq4Nl",
        PackedLayout::Q4qIlv4 { .. } => "Q4qIlv4",
        PackedLayout::Raw { .. } => "Raw",
    }
}

pub fn summarize_pack(
    source_gguf: String,
    pack_path: String,
    pack: &LoopyPack,
    rebuilt: bool,
    elapsed_ms: f64,
) -> PackSummary {
    let mut by_kind: BTreeMap<&'static str, (usize, u64)> = BTreeMap::new();
    for entry in pack.entries() {
        let kind = layout_kind_name(&entry.layout);
        let stat = by_kind.entry(kind).or_insert((0, 0));
        stat.0 += 1;
        stat.1 += entry.layout.total_bytes() as u64;
    }

    let mut layouts: Vec<PackLayoutStat> = by_kind
        .into_iter()
        .map(|(k, (entries, bytes))| PackLayoutStat {
            layout: k.to_string(),
            entries,
            bytes,
        })
        .collect();
    layouts.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.layout.cmp(&b.layout)));

    PackSummary {
        source_gguf,
        pack_path,
        fingerprint: LoopyPack::fingerprint_hex(&pack.source_fingerprint()),
        data_offset: pack.data_offset(),
        data_bytes: pack.data_len() as u64,
        pack_bytes: pack.file_len() as u64,
        entry_count: pack.entries().len(),
        layouts,
        rebuilt,
        elapsed_ms,
    }
}

fn print_summary(s: &PackSummary) {
    println!("Source GGUF:  {}", s.source_gguf);
    println!("Pack file:    {}", s.pack_path);
    println!("Fingerprint:  {}", s.fingerprint);
    println!(
        "Pack status:  {} ({:.1} ms)",
        if s.rebuilt { "built" } else { "cached" },
        s.elapsed_ms
    );
    println!(
        "Pack size:    {} (data {} @ page offset {} B, {} entries)",
        format_bytes(s.pack_bytes),
        format_bytes(s.data_bytes),
        s.data_offset,
        s.entry_count
    );
    println!("\nPacked layout breakdown:");
    println!("  {:<14} {:>8} {:>12}", "Layout", "Entries", "Size");
    for l in &s.layouts {
        println!(
            "  {:<14} {:>8} {:>12}",
            l.layout,
            l.entries,
            format_bytes(l.bytes)
        );
    }
}

pub fn execute(mut args: PackArgs) -> anyhow::Result<()> {
    args.model = crate::models::resolve_model_arg(&args.model)?;

    let t0 = Instant::now();
    let is_lpack_input = args.model.extension().and_then(|e| e.to_str()) == Some("lpack");

    let summary = if is_lpack_input {
        let pack = LoopyPack::open(&args.model)?;
        let path_str = args.model.display().to_string();
        summarize_pack(
            path_str.clone(),
            path_str,
            &pack,
            false,
            t0.elapsed().as_secs_f64() * 1000.0,
        )
    } else {
        let gguf = GgufFile::open(&args.model)?;
        let target_path = match args.output.clone() {
            Some(path) => path,
            None => LoopyPack::default_cache_path(&gguf)?,
        };

        let (pack, rebuilt) = if args.inspect {
            if !target_path.exists() {
                anyhow::bail!(
                    "No .loopy-pack file found at {} (run without --inspect to build it)",
                    target_path.display()
                );
            }
            let pack = LoopyPack::open(&target_path)?;
            let expected_fp = LoopyPack::fingerprint_gguf(&gguf);
            if pack.source_fingerprint() != expected_fp {
                anyhow::bail!(
                    "Pack fingerprint mismatch at {} (run with --force to rebuild)",
                    target_path.display()
                );
            }
            (pack, false)
        } else if args.force {
            LoopyPack::build_to_path(&gguf, &target_path)?;
            let pack = LoopyPack::open(&target_path)?;
            (pack, true)
        } else {
            let (pack, _path, built) = LoopyPack::open_or_build(&gguf, Some(&target_path))?;
            (pack, built)
        };

        summarize_pack(
            args.model.display().to_string(),
            target_path.display().to_string(),
            &pack,
            rebuilt,
            t0.elapsed().as_secs_f64() * 1000.0,
        )
    };

    if args.json {
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else {
        print_summary(&summary);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use loopy_gguf::{build_mini_gemma4_moe_gguf, MiniGemma4MoeSpec};

    #[test]
    fn builds_and_summarizes_pack_from_synthetic_moe_gguf() {
        let spec = MiniGemma4MoeSpec::default();
        let bytes = build_mini_gemma4_moe_gguf(&spec);
        let gguf = GgufFile::from_bytes(bytes).unwrap();
        let packed_bytes = LoopyPack::build_to_bytes(&gguf).unwrap();
        let pack = LoopyPack::from_bytes(packed_bytes).unwrap();
        let summary = summarize_pack(
            "mini_moe.gguf".to_string(),
            "mini_moe.lpack".to_string(),
            &pack,
            true,
            10.0,
        );
        assert_eq!(summary.data_offset, loopy_gguf::LOOPY_PACK_PAGE_ALIGN);
        assert!(!summary.layouts.is_empty());
        assert!(summary.layouts.iter().any(|l| l.layout == "LoopyMoeQ4_0"));
        assert!(summary.layouts.iter().any(|l| l.layout == "LoopyQ4_0"));
        assert!(summary.layouts.iter().any(|l| l.layout == "LoopyQ6_K"));
        assert!(summary.layouts.iter().any(|l| l.layout == "RouterF16"));
        print_summary(&summary);
        assert!(serde_json::to_string(&summary).unwrap().contains("LoopyMoeQ4_0"));
    }
}
