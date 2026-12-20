use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::SystemTime;

fn find_nvcc() -> PathBuf {
    for var in ["CUDA_HOME", "CUDA_PATH"] {
        if let Ok(base) = env::var(var) {
            let p = PathBuf::from(base).join("bin/nvcc");
            if p.exists() {
                return p;
            }
        }
    }
    let std_path = PathBuf::from("/usr/local/cuda/bin/nvcc");
    if std_path.exists() {
        return std_path;
    }
    PathBuf::from("nvcc")
}

fn parse_cuda_version(nvcc: &Path) -> Option<(u32, u32)> {
    let out = Command::new(nvcc).arg("--version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    // Looks for "release 12.8," or "release 13.0,"
    let marker = "release ";
    let pos = text.find(marker)?;
    let rest = &text[pos + marker.len()..];
    let ver_str: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    let mut parts = ver_str.split('.');
    let major: u32 = parts.next()?.parse().ok()?;
    let minor: u32 = parts.next()?.parse().ok()?;
    Some((major, minor))
}

fn gencode_flags(nvcc: &Path) -> Vec<String> {
    if let Ok(archs) = env::var("LOOPY_CUDA_ARCHS") {
        let mut parsed: Vec<(u32, String)> = archs
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .filter_map(|s| {
                let digits = s.strip_suffix('a').unwrap_or(s);
                digits.parse::<u32>().ok().map(|n| (n, s.to_string()))
            })
            .collect();
        if !parsed.is_empty() {
            parsed.sort_by_key(|(n, s)| (*n, !s.ends_with('a')));
            parsed.dedup_by_key(|(n, _)| *n);
            let mut flags = Vec::with_capacity(parsed.len() * 2 + 2);
            for (_, arch) in &parsed {
                flags.push("-gencode".into());
                flags.push(format!("arch=compute_{arch},code=sm_{arch}"));
            }
            if let Some((_, highest)) = parsed.last() {
                let ptx_arch = highest.strip_suffix('a').unwrap_or(highest);
                flags.push("-gencode".into());
                flags.push(format!("arch=compute_{ptx_arch},code=compute_{ptx_arch}"));
            }
            return flags;
        }
    }
    if let Ok(arch) = env::var("LOOPY_CUDA_ARCH") {
        let trimmed = arch.trim();
        if !trimmed.is_empty() {
            let ptx_arch = trimmed.strip_suffix('a').unwrap_or(trimmed);
            return vec![
                "-gencode".into(),
                format!("arch=compute_{trimmed},code=sm_{trimmed}"),
                "-gencode".into(),
                format!("arch=compute_{ptx_arch},code=compute_{ptx_arch}"),
            ];
        }
    }
    let supports_sm120 = matches!(parse_cuda_version(nvcc), Some((maj, min)) if maj > 12 || (maj == 12 && min >= 8));
    if supports_sm120 {
        // sm_120a SASS for the RTX 5090, so kernels can use the arch-specific instructions
        // (cvt e2m1x2, block-scaled MMA) behind __CUDA_ARCH_FEAT_SM120_ALL, plus portable
        // compute_120 PTX, compiled without those features, for anything else.
        vec![
            "-gencode".into(),
            "arch=compute_120a,code=sm_120a".into(),
            "-gencode".into(),
            "arch=compute_120,code=compute_120".into(),
        ]
    } else {
        // Fallback to sm_89 + PTX so CUDA < 12.8 still builds and PTX JITs on RTX 5090.
        vec![
            "-gencode".into(),
            "arch=compute_89,code=sm_89".into(),
            "-gencode".into(),
            "arch=compute_89,code=compute_89".into(),
        ]
    }
}

fn main() {
    println!("cargo:rerun-if-changed=kernels/");
    println!("cargo:rerun-if-env-changed=LOOPY_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=LOOPY_CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=LOOPY_NVCC_THREADS");
    println!("cargo:rerun-if-env-changed=LOOPY_CUDA_INKLING2_FMAD");
    println!("cargo:rerun-if-env-changed=LOOPY_CUDA_INKLING2_TRIG_RUNTIME");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");

    if env::var("CARGO_FEATURE_CUDA").is_err() {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let kernels_dir = manifest_dir.join("kernels");
    let nvcc = find_nvcc();
    let gencodes = gencode_flags(&nvcc);

    let cu_files = [
        "pack_kernels.cu",
        "gemv_decode.cu",
        "attention.cu",
        "gemm_mma.cu",
        "lm_head.cu",
        "assistant.cu",
        "qwen4_quant.cu",
        "qwen4_ops.cu",
        "qwen4_spec.cu",
        "qwen4_dflash.cu",
        "cuda_api.cu",
        "qwen4_ref_f64.cu",
        "inkling2.cu",
        "inkling2_attn.cu",
        "inkling2_prefill.cu",
        "inkling2_prefill_attn.cu",
        "inkling2_dspark.cu",
        "inkling2_mega.cu",
        "inkling2_batch.cu",
        "glimmer.cu",
    ];
    println!("cargo:rerun-if-env-changed=LOOPY_CUDA_GLIMMER_NO_FMAD");
    let glm_no_fmad = !env::var("LOOPY_CUDA_GLIMMER_NO_FMAD").is_ok_and(|v| v.trim() == "0");
    let ink2_fmad = env::var("LOOPY_CUDA_INKLING2_FMAD").is_ok_and(|v| v.trim() == "1");
    let ink2_trig_rt = env::var("LOOPY_CUDA_INKLING2_TRIG_RUNTIME").is_ok_and(|v| v.trim() == "1");
    let nvcc_threads_env = env::var("LOOPY_NVCC_THREADS")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty());

    let flags_sig = format!(
        "gencodes={};glm_no_fmad={glm_no_fmad};ink2_fmad={ink2_fmad};ink2_trig_rt={ink2_trig_rt}",
        gencodes.join(",")
    );
    let flags_stamp = out_dir.join(".nvcc_flags.stamp");
    let prev_flags = fs::read_to_string(&flags_stamp).ok();
    if prev_flags.as_deref() != Some(flags_sig.as_str()) {
        fs::write(&flags_stamp, &flags_sig).expect("failed to write nvcc flags stamp");
    }

    let max_dep_mtime = |dir: &Path| -> SystemTime {
        let mut newest = SystemTime::UNIX_EPOCH;
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if let Some(ext) = p.extension().and_then(|s| s.to_str()) {
                    if matches!(ext, "h" | "cuh") {
                        if let Ok(m) = fs::metadata(&p).and_then(|md| md.modified()) {
                            newest = newest.max(m);
                        }
                    }
                }
            }
        }
        if let Ok(m) = fs::metadata(manifest_dir.join("build.rs")).and_then(|md| md.modified()) {
            newest = newest.max(m);
        }
        if let Ok(m) = fs::metadata(&flags_stamp).and_then(|md| md.modified()) {
            newest = newest.max(m);
        }
        newest
    };
    let shared_mtime = max_dep_mtime(&kernels_dir);

    let mut objs = Vec::with_capacity(cu_files.len());
    let mut stale: Vec<(&str, PathBuf, PathBuf)> = Vec::new();
    for &file in &cu_files {
        let src = kernels_dir.join(file);
        let obj = out_dir.join(format!("{file}.o"));
        let src_mtime = fs::metadata(&src)
            .and_then(|md| md.modified())
            .unwrap_or(SystemTime::UNIX_EPOCH);
        let obj_mtime = fs::metadata(&obj).and_then(|md| md.modified()).ok();
        let up_to_date = obj_mtime.is_some_and(|om| om > src_mtime && om > shared_mtime);
        if !up_to_date {
            stale.push((file, src, obj.clone()));
        }
        objs.push(obj);
    }

    let archive = out_dir.join("libloopy_cuda_kernels.a");
    let any_rebuilt = !stale.is_empty();
    if any_rebuilt {
        let nvcc_threads = nvcc_threads_env.unwrap_or_else(|| {
            if stale.len() <= 2 {
                "4".to_string()
            } else {
                "2".to_string()
            }
        });
        let workers = stale.len().min(4);
        let next_idx = AtomicUsize::new(0);
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                handles.push(s.spawn(|| {
                    while let Some((file, src, obj)) = {
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        stale.get(idx)
                    } {
                        let mut cmd = Command::new(&nvcc);
                        cmd.arg("-c")
                            .arg("-O3")
                            .arg("-std=c++17")
                            .arg("--generate-line-info")
                            .arg("--threads")
                            .arg(&nvcc_threads)
                            .arg("-Xcompiler")
                            .arg("-fPIC")
                            .arg(format!("-I{}", kernels_dir.display()));
                        for g in &gencodes {
                            cmd.arg(g);
                        }
                        let no_fmad = match *file {
                            "qwen4_ref_f64.cu" | "inkling2_attn.cu" => true,
                            "glimmer.cu" => glm_no_fmad,
                            "inkling2.cu" => !ink2_fmad,
                            _ => false,
                        };
                        if no_fmad {
                            // The f64 reference kernels and Inkling 2 kernels require explicit fmaf rounding without contraction.
                            cmd.arg("--fmad=false");
                        }
                        if *file == "inkling2.cu" && ink2_trig_rt {
                            cmd.arg("-DINK2_TRIG_RUNTIME");
                        }
                        cmd.arg(src).arg("-o").arg(obj);
                        let status = cmd
                            .status()
                            .unwrap_or_else(|e| panic!("failed to spawn nvcc ({}): {e}", nvcc.display()));
                        assert!(
                            status.success(),
                            "nvcc failed compiling {} with status {status}",
                            src.display()
                        );
                    }
                }));
            }
            for h in handles {
                h.join().expect("nvcc worker panicked");
            }
        });
    }

    if any_rebuilt || !archive.exists() {
        let _ = fs::remove_file(&archive);
        let mut ar_cmd = Command::new("ar");
        ar_cmd.arg("rcs").arg(&archive);
        for obj in &objs {
            ar_cmd.arg(obj);
        }
        let ar_status = ar_cmd.status().expect("failed to invoke ar");
        assert!(ar_status.success(), "ar failed archiving CUDA objects");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    for var in ["CUDA_HOME", "CUDA_PATH"] {
        if let Ok(base) = env::var(var) {
            let lib64 = PathBuf::from(&base).join("lib64");
            if lib64.exists() {
                println!("cargo:rustc-link-search=native={}", lib64.display());
            }
            let lib64_stubs = lib64.join("stubs");
            if lib64_stubs.exists() {
                println!("cargo:rustc-link-search=native={}", lib64_stubs.display());
            }
        }
    }
    for sys_lib in ["/usr/local/cuda/lib64", "/usr/local/cuda/targets/x86_64-linux/lib"] {
        if Path::new(sys_lib).exists() {
            println!("cargo:rustc-link-search=native={sys_lib}");
        }
    }
    println!("cargo:rustc-link-lib=static=loopy_cuda_kernels");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
