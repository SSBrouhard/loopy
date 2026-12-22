//! Production OpenAI-, Anthropic-, and Web-UI-enabled HTTP server.

pub mod engine_pool;
pub mod parser;
pub mod protocol;
pub mod web;

use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{header, HeaderName, HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use clap::Args;
use loopy_core::ModelArch;
#[cfg(not(target_os = "macos"))]
use loopy_engine::CudaQwen4Engine as Qwen4ServeEngine;
#[cfg(not(target_os = "macos"))]
use loopy_engine::{
    warmup_dspark, BatchInkling2Engine, BatchQwen4Engine, CudaDSparkDrafter, CudaInkling2Engine,
    DSparkCudaOptions, EngineConfig, Inkling2Weights, INKLING2_MAX_BATCH_SEQS,
};
use loopy_engine::{BatchEngineConfig, BatchGemma4Engine, Device, Qwen4Weights, MAX_BATCH_SEQS};
#[cfg(not(target_os = "macos"))]
use loopy_gguf::GgufFile;
use loopy_gguf::{ReasoningEffort, Tokenizer};
use tokio::sync::Mutex;

#[cfg(not(target_os = "macos"))]
use crate::common::{resolve_inkling2_repack, resolve_spec_mode_for_arch};
use crate::common::{detect_model_arch, open_weights, LoadedRuntime, RuntimeOpts};
use crate::models::{lookup_builtin_spec, resolve_model_arg};
use crate::SpecArg;

#[cfg(not(target_os = "macos"))]
use self::engine_pool::{spawn_inkling2_hybrid_worker, spawn_qwen4_hybrid_worker};
#[cfg(target_os = "macos")]
use self::engine_pool::spawn_qwen4_metal_worker;
use self::engine_pool::{spawn_gemma_batch_worker, ServeBackend, ServerMetrics};

/// Serve the web UI and API. On macOS, serving supports Gemma, Qwen4, and Glimmer.
#[derive(Debug, Args)]
pub struct ServeArgs {
    #[command(flatten)]
    pub model: crate::models::ModelInput,

    /// Gemma MTP, Inkling 2 DSpark or Glimmer DFlash-2 assistant name or GGUF path.
    #[arg(long)]
    pub assistant: Option<PathBuf>,

    /// IP address to listen on. Set LOOPY_API_KEY before exposing the server.
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,

    /// Bind TCP port.
    #[arg(long, default_value_t = 8080)]
    pub port: u16,

    /// Speculative decoding strategy (single-user path).
    #[arg(long, value_enum, default_value_t = SpecArg::Auto)]
    pub spec: SpecArg,

    /// Draft length K for speculative decoding.
    #[arg(long)]
    pub draft_len: Option<usize>,

    /// Default max tokens when omitted by the client.
    #[arg(long, default_value_t = 2048)]
    pub max_tokens: usize,

    /// Enable FP16 accumulation paths where supported.
    #[arg(long)]
    pub fp16_acc: bool,

    /// Maximum concurrent request slots for continuous batching (defaults to 8 for Gemma and CUDA Qwen4, 1 for macOS Qwen4, Glimmer, or with --assistant).
    #[arg(long, alias = "batch")]
    pub parallel: Option<usize>,

    /// Model ID for /v1/models and responses. Defaults to the filename without .gguf.
    #[arg(long)]
    pub model_alias: Option<String>,

    /// Maximum total prompt + completion token budget per request.
    #[arg(long, default_value_t = 16384)]
    pub ctx_size: usize,

    /// Require Bearer or `x-api-key` authentication on `/v1/*` and `/metrics` (also reads `LOOPY_API_KEY`).
    #[arg(long)]
    pub api_key: Option<String>,

    /// Allow browser requests from this origin. The built-in UI needs no CORS flag.
    #[arg(long, value_name = "ORIGIN")]
    pub cors_origin: Option<String>,

    /// Maximum queued requests waiting for slots before returning HTTP 429.
    #[arg(long, default_value_t = 64)]
    pub max_queue: usize,

    /// Per-request generation timeout in seconds.
    #[arg(long, default_value_t = 300)]
    pub timeout_secs: u64,

    /// Default reasoning mode when the client omits `reasoning_effort` (`off`, `low`, `high`, `xhigh`).
    #[arg(long, default_value = "off")]
    pub default_reasoning_effort: String,

    /// Serve only the API and monitoring endpoints.
    #[arg(long)]
    pub no_ui: bool,

    #[command(flatten, next_help_heading = "Runtime tuning")]
    pub runtime_opts: RuntimeOpts,
}

#[derive(Clone)]
pub struct AppState {
    pub model_id: String,
    pub model_aliases: Vec<String>,
    pub assistant_id: Option<String>,
    pub arch: ModelArch,
    pub spec_name: String,
    pub max_batch: usize,
    pub default_max_tokens: usize,
    pub ctx_size: usize,
    pub max_queue: usize,
    pub timeout_secs: u64,
    pub default_reasoning_effort: ReasoningEffort,
    pub api_key: Option<String>,
    /// `Access-Control-Allow-Origin` value. `None` sends no CORS headers.
    pub cors_origin: Option<String>,
    /// Most input bytes one token can cover, see `protocol::max_token_bytes`.
    pub max_token_bytes: usize,
    pub no_ui: bool,
    pub created_unix: u64,
    pub req_counter: Arc<AtomicU64>,
    pub metrics: Arc<ServerMetrics>,
    pub tokenizer: Arc<Tokenizer>,
    pub backend: ServeBackend,
}

impl AppState {
    fn greedy_only(&self) -> bool {
        self.arch == ModelArch::Glimmer || matches!(self.backend, ServeBackend::Batch { .. })
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn extract_client_api_key(req: &Request) -> Option<String> {
    if let Some(auth_val) = req.headers().get(header::AUTHORIZATION) {
        if let Ok(s) = auth_val.to_str() {
            let trimmed = s.trim();
            if trimmed.len() >= 7 && trimmed[..7].eq_ignore_ascii_case("bearer ") {
                return Some(trimmed[7..].trim().to_string());
            }
        }
    }
    if let Some(xkey) = req.headers().get("x-api-key") {
        if let Ok(s) = xkey.to_str() {
            return Some(s.trim().to_string());
        }
    }
    None
}

/// Adds the request id, and the CORS headers when `--cors-origin` is set. Without the
/// flag the response carries no CORS header at all, and browsers block cross-origin reads.
fn apply_cors_and_req_id(resp: &mut Response, cors_origin: Option<&str>, req_id: &str) {
    let headers = resp.headers_mut();
    let origin = cors_origin
        .map(str::trim)
        .filter(|o| !o.is_empty())
        .and_then(|o| HeaderValue::from_str(o).ok());
    if let Some(origin) = origin {
        headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, origin);
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_METHODS,
            HeaderValue::from_static("GET, POST, OPTIONS"),
        );
        headers.insert(
            header::ACCESS_CONTROL_ALLOW_HEADERS,
            HeaderValue::from_static("Authorization, Content-Type, X-Api-Key, Anthropic-Version, X-Request-Id"),
        );
        headers.insert(
            header::ACCESS_CONTROL_EXPOSE_HEADERS,
            HeaderValue::from_static("X-Request-Id, Request-Id, X-Loopy-TTFT-Ms, X-Loopy-Decode-Tok-S"),
        );
        headers.insert(header::VARY, HeaderValue::from_static("Origin"));
    }
    if let Ok(val) = HeaderValue::from_str(req_id) {
        headers.insert(HeaderName::from_static("request-id"), val.clone());
        headers.insert(HeaderName::from_static("x-request-id"), val);
    }
}

#[derive(Clone)]
pub struct RequestId(String);

async fn request_middleware(
    State(state): State<AppState>,
    mut req: Request,
    next: Next,
) -> Response {
    let req_id = req
        .headers()
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty() && s.len() <= 128 && s.is_ascii())
        .map(|s| s.to_string())
        .unwrap_or_else(|| {
            let n = state.req_counter.fetch_add(1, Ordering::Relaxed);
            format!("req_loopy_{n}")
        });

    // A preflight gets 204 either way. Without `--cors-origin` it has no allow-origin
    // header, so the browser refuses the cross-origin request that would follow.
    if req.method() == Method::OPTIONS {
        let mut resp = StatusCode::NO_CONTENT.into_response();
        apply_cors_and_req_id(&mut resp, state.cors_origin.as_deref(), &req_id);
        return resp;
    }

    req.extensions_mut().insert(RequestId(req_id.clone()));
    let path = req.uri().path();
    let protected = path.starts_with("/v1/") || path == "/metrics";
    if protected {
        if let Some(ref expected) = state.api_key {
            if !expected.is_empty() {
                let authorized = extract_client_api_key(&req)
                    .map(|tok| constant_time_eq(tok.as_bytes(), expected.as_bytes()))
                    .unwrap_or(false);
                if !authorized {
                    let mut resp = if path == "/v1/messages" {
                        protocol::anthropic_error(
                            &req_id,
                            StatusCode::UNAUTHORIZED,
                            "authentication_error",
                            "Invalid or missing API key.",
                        )
                    } else {
                        protocol::openai_error(
                            StatusCode::UNAUTHORIZED,
                            "authentication_error",
                            "invalid_api_key",
                            "Invalid or missing Bearer token or x-api-key header.",
                        )
                    };
                    apply_cors_and_req_id(&mut resp, state.cors_origin.as_deref(), &req_id);
                    return resp;
                }
            }
        }
    }

    let messages = path == "/v1/messages";
    let mut resp = next.run(req).await;
    // Axum supplies an empty body for an unknown route or method.
    if protected && !resp.headers().contains_key(header::CONTENT_TYPE) {
        let status = resp.status();
        let detail = match status {
            StatusCode::NOT_FOUND => Some(("endpoint_not_found", "Unknown API endpoint.")),
            StatusCode::METHOD_NOT_ALLOWED => Some(("method_not_allowed", "Method not allowed for this endpoint.")),
            _ => None,
        };
        if let Some((code, message)) = detail {
            let allow = resp.headers().get(header::ALLOW).cloned();
            resp = if messages {
                protocol::anthropic_error(&req_id, status, "invalid_request_error", message)
            } else {
                protocol::openai_error(status, "invalid_request_error", code, message)
            };
            if let Some(allow) = allow {
                resp.headers_mut().insert(header::ALLOW, allow);
            }
        }
    }
    apply_cors_and_req_id(&mut resp, state.cors_origin.as_deref(), &req_id);
    resp
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/", get(web::serve_index))
        .route("/assets/{name}", get(web::serve_asset))
        .route("/health", get(protocol::health))
        .route("/ready", get(protocol::ready))
        .route("/metrics", get(protocol::metrics_prom))
        .route("/v1/status", get(protocol::status_json))
        .route("/v1/models", get(protocol::list_models))
        .route("/v1/models/{*id}", get(protocol::get_model))
        .route("/v1/chat/completions", post(protocol::chat_completions))
        .route("/v1/completions", post(protocol::completions))
        .route("/v1/messages", post(protocol::anthropic_messages))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            request_middleware,
        ))
        .layer(DefaultBodyLimit::max(16 * 1024 * 1024))
        .with_state(state)
}

async fn shutdown_signal(metrics: Arc<ServerMetrics>) {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut sigterm = signal(SignalKind::terminate()).ok();
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = async {
                if let Some(ref mut s) = sigterm {
                    let _ = s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
    metrics.ready.store(false, Ordering::Relaxed);
}

/// Warning text for a server that other machines can reach without a key. `None` when
/// the bind address is loopback or a key is set.
fn open_network_warning(ip: IpAddr, auth_enabled: bool) -> Option<String> {
    if auth_enabled || ip.is_loopback() {
        return None;
    }
    Some(format!(
        "warning: the server is bound to {ip}, so other machines on the network can reach it, and no API key is set. Anyone who can connect can use the model. Set a key with --api-key or LOOPY_API_KEY."
    ))
}

fn build_model_ids(
    args: &ServeArgs,
    raw_input: &std::path::Path,
    resolved_path: &std::path::Path,
) -> (String, Vec<String>) {
    let file_stem = resolved_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("loopy-model")
        .to_string();
    let file_name = resolved_path
        .file_name()
        .and_then(|s| s.to_str())
        .map(str::to_string);

    let mut aliases = Vec::new();
    let push_alias = |aliases: &mut Vec<String>, primary: &str, candidate: &str| {
        if !candidate.is_empty() && candidate != primary && !aliases.iter().any(|a| a == candidate) {
            aliases.push(candidate.to_string());
        }
    };

    let primary = if let Some(ref custom) = args.model_alias {
        let p = custom.trim().to_string();
        if !p.is_empty() { p } else { file_stem.clone() }
    } else {
        file_stem.clone()
    };

    push_alias(&mut aliases, &primary, &file_stem);
    if let Some(ref fname) = file_name {
        push_alias(&mut aliases, &primary, fname);
        if let Some(spec) = lookup_builtin_spec(fname) {
            push_alias(&mut aliases, &primary, spec.name);
        }
    }
    let raw_s = raw_input.to_string_lossy();
    if let Some(spec) = lookup_builtin_spec(&raw_s) {
        push_alias(&mut aliases, &primary, spec.name);
        push_alias(&mut aliases, &primary, &raw_s);
    }

    (primary, aliases)
}

#[tokio::main]
pub async fn execute(mut args: ServeArgs) -> anyhow::Result<()> {
    let default_effort = ReasoningEffort::from_str_opt(&args.default_reasoning_effort)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Invalid --default-reasoning-effort '{}'. Expected one of: off, low, high, xhigh.",
                args.default_reasoning_effort
            )
        })?;

    args.ctx_size = args.ctx_size.max(256);
    let raw_model = args.model.raw();
    let model_path = resolve_model_arg(raw_model)?;
    args.assistant = crate::models::resolve_assistant(args.assistant.as_deref())?;
    let (model_id, model_aliases) = build_model_ids(&args, raw_model, &model_path);
    let arch = detect_model_arch(&model_path)?;
    if arch == ModelArch::Glimmer {
        let parallel = args.parallel.unwrap_or(1);
        anyhow::ensure!(
            (1..=64).contains(&parallel),
            "Glimmer --parallel must be in 1..=64 (got {parallel})"
        );
        if parallel == 1 {
            args.assistant = crate::glimmer::resolve_drafter(&model_path, args.assistant.as_deref());
            if matches!(args.spec, SpecArg::Off) {
                args.assistant = None;
            }
        } else {
            args.assistant = None;
        }
    }
    let assistant_id = args
        .assistant
        .as_ref()
        .and_then(|p| p.file_stem())
        .and_then(|s| s.to_str())
        .map(|s| s.to_string());

    args.runtime_opts.reject_kv_offload("the server")?;
    eprintln!("Loading {model_id}...");
    let metrics = Arc::new(ServerMetrics::new());

    let (tokenizer, backend, max_batch, spec_name): (Arc<Tokenizer>, ServeBackend, usize, String) =
        match arch {
            ModelArch::Inkling2 => {
                #[cfg(not(target_os = "macos"))]
                {
                    let repack_mode = resolve_inkling2_repack(&args.runtime_opts);
                    let device = Device::system_default()?;
                    let weights = Arc::new(Inkling2Weights::load_from_gguf_with_repack(
                        device,
                        &model_path,
                        repack_mode,
                    )?);
                    let tokenizer = Arc::new(Tokenizer::from_gguf(weights.gguf())?);
                    let mut single_engine = CudaInkling2Engine::new(
                        Arc::clone(&weights),
                        EngineConfig {
                            fp16_acc: args.fp16_acc,
                            profile: false,
                            ..EngineConfig::default()
                        },
                    )?;
                    single_engine.warmup()?;
                    let dspark = match args.assistant.as_deref() {
                        Some(path) => {
                            let gguf = Arc::new(GgufFile::open(path)?);
                            let dopts = DSparkCudaOptions::for_engine(
                                &single_engine,
                                args.runtime_opts
                                    .draft_shortlist_or(crate::common::DEFAULT_INKLING2_DSPARK_SHORTLIST),
                            );
                            let mut drafter = CudaDSparkDrafter::load(&single_engine, gguf, &dopts)?;
                            warmup_dspark(&mut single_engine, &mut drafter)?;
                            Some(drafter)
                        }
                        None => None,
                    };
                    let (spec_mode, draft_len) = resolve_spec_mode_for_arch(
                        ModelArch::Inkling2,
                        args.spec,
                        args.draft_len,
                        dspark.is_some(),
                    )?;
                    let req_parallel = args
                        .parallel
                        .unwrap_or(if dspark.is_some() { 1 } else { 8 })
                        .clamp(1, INKLING2_MAX_BATCH_SEQS);
                    let batch_engine = if req_parallel > 1 {
                        let mut be = BatchInkling2Engine::from_weights(
                            Arc::clone(&weights),
                            BatchEngineConfig {
                                max_batch: req_parallel,
                                initial_full_kv_capacity: 2048.min(args.ctx_size),
                                fp16_acc: args.fp16_acc,
                                ..BatchEngineConfig::default()
                            },
                        )?;
                        be.warmup()?;
                        Some(be)
                    } else {
                        None
                    };
                    let eff_batch = batch_engine
                        .as_ref()
                        .map(|b| b.max_batch())
                        .unwrap_or(1);
                    let spec_label = if eff_batch > 1 {
                        format!("{}+batch", spec_mode.name())
                    } else {
                        spec_mode.name().to_string()
                    };
                    // A request can switch between the single and batch engines.
                    args.ctx_size = args.ctx_size.min(single_engine.max_context());
                    if let Some(batch) = &batch_engine {
                        args.ctx_size = args.ctx_size.min(batch.max_context());
                    }
                    let tx = spawn_inkling2_hybrid_worker(
                        single_engine,
                        dspark,
                        batch_engine,
                        Arc::clone(&tokenizer),
                        spec_mode,
                        draft_len,
                        args.runtime_opts.clone(),
                        Arc::clone(&metrics),
                    );
                    (
                        tokenizer,
                        ServeBackend::Inkling2Hybrid { tx },
                        eff_batch,
                        spec_label,
                    )
                }
                #[cfg(target_os = "macos")]
                {
                    let _ = &metrics;
                    anyhow::bail!("Inkling 2 serving requires CUDA. On macOS, use `loopy run inkling2-mini --chat` or serve Gemma instead.");
                }
            }
            ModelArch::Qwen4 => {
                if args.assistant.is_some() {
                    anyhow::bail!(
                        "Qwen4 uses its built-in MTP head automatically; omit --assistant."
                    );
                }
                let default_parallel = if cfg!(target_os = "macos") { 1 } else { 8 };
                let req_parallel = args.parallel.unwrap_or(default_parallel).clamp(1, MAX_BATCH_SEQS);
                let device = Device::system_default()?;
                let weights = Arc::new(Qwen4Weights::load_from_gguf(device, &model_path)?);
                let tokenizer = Arc::new(Tokenizer::from_gguf(weights.gguf())?);
                #[cfg(not(target_os = "macos"))]
                let (eff_batch, spec_label, tx) = {
                    let single_engine = Qwen4ServeEngine::new(
                        Arc::clone(&weights),
                        EngineConfig {
                            fp16_acc: args.fp16_acc,
                            profile: false,
                            ..EngineConfig::default()
                        },
                    )?;
                    let (spec_mode, draft_len) = resolve_spec_mode_for_arch(
                        ModelArch::Qwen4,
                        args.spec,
                        args.draft_len,
                        single_engine.has_mtp(),
                    )?;
                    let batch_engine = if req_parallel > 1 {
                        Some(BatchQwen4Engine::from_weights(
                            Arc::clone(&weights),
                            BatchEngineConfig {
                                max_batch: req_parallel,
                                initial_full_kv_capacity: 2048.min(args.ctx_size),
                                fp16_acc: args.fp16_acc,
                                ..BatchEngineConfig::default()
                            },
                        )?)
                    } else {
                        None
                    };
                    let eff_batch = batch_engine
                        .as_ref()
                        .map(|b| b.max_batch())
                        .unwrap_or(1);
                    let spec_label = if eff_batch > 1 {
                        format!("{}+batch", spec_mode.name())
                    } else {
                        spec_mode.name().to_string()
                    };
                    let tx = spawn_qwen4_hybrid_worker(
                        single_engine,
                        batch_engine,
                        Arc::clone(&tokenizer),
                        spec_mode,
                        draft_len,
                        args.runtime_opts.clone(),
                        Arc::clone(&metrics),
                    );
                    (eff_batch, spec_label, tx)
                };
                #[cfg(target_os = "macos")]
                let (eff_batch, spec_label, tx) = {
                    let (tx, eff_batch, spec_mode, _) = spawn_qwen4_metal_worker(
                        weights,
                        args.ctx_size,
                        req_parallel,
                        args.fp16_acc,
                        args.spec,
                        args.draft_len,
                        Arc::clone(&tokenizer),
                        args.runtime_opts.clone(),
                        Arc::clone(&metrics),
                    )?;
                    let spec_label = if eff_batch > 1 {
                        format!("{}+batch", spec_mode.name())
                    } else {
                        spec_mode.name().to_string()
                    };
                    (eff_batch, spec_label, tx)
                };
                (
                    tokenizer,
                    ServeBackend::Qwen4Hybrid { tx },
                    eff_batch,
                    spec_label,
                )
            }
            ModelArch::Glimmer => {
                let parallel = args.parallel.unwrap_or(1).clamp(1, 64);
                if parallel > 1 {
                    let rt = crate::glimmer::backend::load_batch(
                        &model_path, Some(args.ctx_size), parallel,
                    )?;
                    let tokenizer = Arc::new(rt.tokenizer);
                    let tx = engine_pool::spawn_glimmer_batch_worker(
                        rt.engine, Arc::clone(&tokenizer), rt.stop_ids, Arc::clone(&metrics),
                    );
                    (tokenizer, ServeBackend::Glimmer { tx }, parallel, "off".to_string())
                } else {
                    let (spec, draft_len) = crate::glimmer::resolve_glimmer_spec(
                        args.spec, args.draft_len, args.assistant.is_some(),
                    )?;
                    let rt = crate::glimmer::backend::load(
                        &model_path, args.assistant.as_deref().filter(|_| spec), Some(args.ctx_size),
                    )?;
                    let tokenizer = Arc::new(rt.tokenizer);
                    let tx = engine_pool::spawn_glimmer_worker(
                        rt.engine, Arc::clone(&tokenizer), rt.stop_ids, draft_len, Arc::clone(&metrics),
                    );
                    let label = if spec { "dflash2" } else { "off" };
                    (tokenizer, ServeBackend::Glimmer { tx }, 1, label.to_string())
                }
            }
            ModelArch::Gemma4 => {
                let parallel = args
                    .parallel
                    .unwrap_or(if args.assistant.is_some() { 1 } else { 8 })
                    .clamp(1, MAX_BATCH_SEQS);

                if parallel > 1 && args.assistant.is_none() {
                    let lw = open_weights(&model_path, args.runtime_opts.no_pack)?;
                    let batch_engine = BatchGemma4Engine::from_weights(
                        lw.weights,
                        BatchEngineConfig {
                            max_batch: parallel,
                            fp16_acc: args.fp16_acc,
                            ..BatchEngineConfig::default()
                        },
                    )?;
                    let max_batch = batch_engine.max_batch();
                    let tokenizer = Arc::new(lw.tokenizer);
                    let tx = spawn_gemma_batch_worker(
                        batch_engine,
                        Arc::clone(&tokenizer),
                        Arc::clone(&metrics),
                    );
                    (
                        tokenizer,
                        ServeBackend::Batch { tx },
                        max_batch,
                        "batch".to_string(),
                    )
                } else {
                    if args.parallel.unwrap_or(1) > 1 && args.assistant.is_some() {
                        eprintln!(
                            "[serve] --assistant provided; running single-stream MTP (max_batch=1)"
                        );
                    }
                    let rt = LoadedRuntime::load(
                        &model_path,
                        args.assistant.as_deref(),
                        args.fp16_acc,
                        false,
                        None,
                        &args.runtime_opts,
                    )?;
                    let (spec_mode, draft_len) = rt.resolve_spec(args.spec, args.draft_len)?;
                    let tok = Arc::new(Tokenizer::from_gguf(rt.engine.weights().gguf())?);
                    let spec_label = spec_mode.name().to_string();
                    (
                        tok,
                        ServeBackend::Single {
                            runtime: Arc::new(Mutex::new(rt)),
                            spec_mode,
                            draft_len,
                        },
                        1,
                        spec_label,
                    )
                }
            }
        };

    let api_key = args
        .api_key
        .or_else(|| std::env::var("LOOPY_API_KEY").ok())
        .filter(|k| !k.trim().is_empty());
    let auth_enabled = api_key.is_some();

    let state = AppState {
        model_id: model_id.clone(),
        model_aliases,
        assistant_id,
        arch,
        spec_name: spec_name.clone(),
        max_batch,
        default_max_tokens: args.max_tokens.max(1),
        ctx_size: args.ctx_size,
        max_queue: args.max_queue.max(1),
        timeout_secs: args.timeout_secs.max(1),
        default_reasoning_effort: default_effort,
        api_key,
        cors_origin: args.cors_origin.filter(|o| !o.trim().is_empty()),
        max_token_bytes: protocol::max_token_bytes(&tokenizer),
        no_ui: args.no_ui,
        created_unix: protocol::unix_timestamp(),
        req_counter: Arc::new(AtomicU64::new(1)),
        metrics: Arc::clone(&metrics),
        tokenizer,
        backend,
    };

    let addr: SocketAddr = format!("{}:{}", args.host, args.port).parse()?;
    let listener = tokio::net::TcpListener::bind(addr).await.map_err(|err| {
        if err.kind() == std::io::ErrorKind::AddrInUse {
            anyhow::anyhow!("{addr} is already in use. Choose another port with --port.")
        } else {
            anyhow::anyhow!("Could not listen on {addr}: {err}")
        }
    })?;
    let addr = listener.local_addr()?;
    let app = build_router(state);

    eprintln!(
        "loopy server ready on http://{addr}\n  model:   {model_id}\n  backend: {} (arch={}, spec={}, max_batch={}, ctx_size={})\n  auth:    {}\n  ui:      {}",
        protocol::backend_name(),
        protocol::arch_name(arch),
        spec_name,
        max_batch,
        args.ctx_size,
        if auth_enabled { "Bearer / x-api-key enabled" } else { "open (set --api-key or LOOPY_API_KEY to lock)" },
        if args.no_ui { "disabled".to_string() } else { format!("http://{addr}/") }
    );
    if let Some(warning) = open_network_warning(addr.ip(), auth_enabled) {
        eprintln!("{warning}");
    }

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal(metrics))
        .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_os = "macos")]
    use loopy_engine::EngineConfig;
    use loopy_engine::{Gemma4Engine, ModelWeights, SpecMode};
    #[cfg(not(target_os = "macos"))]
    use loopy_gguf::build_mini_qwen4_gguf;
    #[cfg(target_os = "macos")]
    use loopy_gguf::build_mini_qwen4_gguf_metal;
    use loopy_gguf::{build_mini_gemma4_moe_gguf, GgufFile, MiniGemma4MoeSpec, MiniQwen4Spec};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    fn test_single_state(api_key: Option<&str>) -> AppState {
        let spec = MiniGemma4MoeSpec::default();
        let bytes = build_mini_gemma4_moe_gguf(&spec);
        let gguf = Arc::new(GgufFile::from_bytes(bytes).unwrap());
        let tokenizer = Arc::new(Tokenizer::from_gguf(&gguf).unwrap());
        let rt_tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
        let device = Device::system_default().unwrap();
        let weights = ModelWeights::from_gguf(device, Arc::clone(&gguf)).unwrap();
        let engine = Gemma4Engine::from_weights(weights, EngineConfig::default()).unwrap();
        let runtime = LoadedRuntime {
            engine,
            assistant: None,
            tokenizer: rt_tokenizer,
            model_load_ms: 0.0,
            runtime_opts: RuntimeOpts::default(),
            default_draft_len: None,
        };
        AppState {
            model_id: "gemma-4-mini".to_string(),
            model_aliases: vec!["gemma4-mini-alias".to_string()],
            assistant_id: None,
            arch: ModelArch::Gemma4,
            spec_name: "off".to_string(),
            max_batch: 1,
            default_max_tokens: 8,
            ctx_size: 256,
            max_queue: 16,
            timeout_secs: 30,
            default_reasoning_effort: ReasoningEffort::Off,
            api_key: api_key.map(|s| s.to_string()),
            cors_origin: None,
            max_token_bytes: protocol::max_token_bytes(&tokenizer),
            no_ui: false,
            created_unix: 1_700_000_000,
            req_counter: Arc::new(AtomicU64::new(1)),
            metrics: Arc::new(ServerMetrics::new()),
            tokenizer,
            backend: ServeBackend::Single {
                runtime: Arc::new(Mutex::new(runtime)),
                spec_mode: SpecMode::Off,
                draft_len: 0,
            },
        }
    }

    fn test_batch_state(max_batch: usize) -> AppState {
        let spec = MiniGemma4MoeSpec::default();
        let bytes = build_mini_gemma4_moe_gguf(&spec);
        let gguf = Arc::new(GgufFile::from_bytes(bytes).unwrap());
        let device = Device::system_default().unwrap();
        let weights = ModelWeights::from_gguf(device, Arc::clone(&gguf)).unwrap();
        let tokenizer = Arc::new(Tokenizer::from_gguf(&gguf).unwrap());
        let metrics = Arc::new(ServerMetrics::new());
        let batch_engine = BatchGemma4Engine::from_weights(
            weights,
            BatchEngineConfig {
                max_batch,
                ..BatchEngineConfig::default()
            },
        )
        .unwrap();
        let tx = spawn_gemma_batch_worker(
            batch_engine,
            Arc::clone(&tokenizer),
            Arc::clone(&metrics),
        );
        AppState {
            model_id: "gemma-4-mini-batch".to_string(),
            model_aliases: vec![],
            assistant_id: None,
            arch: ModelArch::Gemma4,
            spec_name: "batch".to_string(),
            max_batch,
            default_max_tokens: 8,
            ctx_size: 256,
            max_queue: 16,
            timeout_secs: 30,
            default_reasoning_effort: ReasoningEffort::Off,
            api_key: None,
            cors_origin: None,
            max_token_bytes: protocol::max_token_bytes(&tokenizer),
            no_ui: false,
            created_unix: 1_700_000_000,
            req_counter: Arc::new(AtomicU64::new(1)),
            metrics,
            tokenizer,
            backend: ServeBackend::Batch { tx },
        }
    }

    async fn send_http_with_headers(
        addr: SocketAddr,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: Option<&str>,
    ) -> String {
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let mut req = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\n");
        for (k, v) in headers {
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        if let Some(b) = body {
            if !headers.iter().any(|(name, _)| name.eq_ignore_ascii_case("content-type")) {
                req.push_str("Content-Type: application/json\r\n");
            }
            req.push_str(&format!("Content-Length: {}\r\n", b.len()));
        }
        req.push_str("Connection: close\r\n\r\n");
        if let Some(b) = body {
            req.push_str(b);
        }
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).await.unwrap();
        resp
    }

    async fn send_http(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> String {
        send_http_with_headers(addr, method, path, &[], body).await
    }

    #[tokio::test]
    async fn request_contracts_reject_invalid_input_before_inference() {
        let mut state = test_single_state(None);
        let metrics = state.metrics.clone();
        state.model_aliases.push("org/model".into());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, build_router(state)).await.unwrap();
        });

        for endpoint in ["/v1/messages", "/v1/chat/completions", "/v1/completions"] {
            let anthropic = endpoint == "/v1/messages";
            for (body, status) in [
                ("{", 400),
                (r#"{"max_tokens":-1}"#, 400),
                (r#"{"model":"unknown"}"#, 404),
                (r#"{"prompt":"hi","messages":[{"role":"user","content":"hi"}],"max_tokens":0}"#, 400),
                (r#"{"prompt":"hi","messages":[{"role":"user","content":"hi"}],"top_p":2}"#, 400),
            ] {
                let resp = send_http_with_headers(addr, "POST", endpoint,
                    &[("X-Request-ID", "contract-test")], Some(body)).await;
                assert!(resp.starts_with(&format!("HTTP/1.1 {status} ")), "{resp}");
                let (headers, data) = resp.split_once("\r\n\r\n").unwrap();
                assert!(headers.contains("application/json") && headers.contains("request-id: contract-test"));
                let json: serde_json::Value = serde_json::from_str(data).unwrap();
                assert!(json["error"]["message"].is_string());
                if anthropic {
                    assert_eq!(json["type"], "error");
                    assert_eq!(json["request_id"], "contract-test");
                } else {
                    assert!(json["error"]["code"].is_string());
                }
            }
            let resp = send_http(addr, "POST", endpoint, None).await;
            assert!(resp.contains("415 Unsupported Media Type") && resp.contains("application/json"), "{resp}");
            let resp = send_http(addr, "GET", endpoint, None).await;
            assert!(resp.contains("405 Method Not Allowed") && resp.contains("allow: POST")
                && resp.contains("application/json"), "{resp}");
        }

        let chat = "/v1/chat/completions";
        for (endpoint, body, field) in [
            (chat, r#"{"messages":[{"role":"usre","content":"hello"}]}"#, "messages"),
            (chat, r#"{"messages":[{"role":"user","content":[{"type":"image_url"}]}]}"#, "messages"),
            (chat, r#"{"messages":[{"role":"user","content":"hi"}],"tool_choice":"required"}"#, "tool_choice"),
            (chat, r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":2,"max_completion_tokens":3}"#, "max_tokens"),
            (chat, r#"{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"typo"}"#, "reasoning_effort"),
            ("/v1/completions", r#"{"prompt":["one","two"]}"#, "prompt"),
            ("/v1/completions", r#"{"prompt":"hi","stop":""}"#, "stop"),
        ] {
            let resp = send_http(addr, "POST", endpoint, Some(body)).await;
            assert!(resp.contains("400 Bad Request") && resp.contains(&format!(r#""param":"{field}""#)), "{resp}");
        }
        for body in [
            r#"{"messages":[{"role":"system","content":"hi"}]}"#,
            r#"{"messages":[{"role":"user","content":[{"type":"image"}]}]}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"typo"}}"#,
        ] {
            let resp = send_http(addr, "POST", "/v1/messages", Some(body)).await;
            assert!(resp.contains("400 Bad Request") && resp.contains("invalid_request_error"), "{resp}");
        }
        assert_eq!(metrics.total_requests.load(Ordering::Relaxed), 0);
        let missing = send_http(addr, "GET", "/v1/no-such-route", None).await;
        assert!(missing.contains("404 Not Found") && missing.contains("endpoint_not_found"), "{missing}");
        let nested = send_http(addr, "GET", "/v1/models/org/model", None).await;
        assert!(nested.contains("200 OK"), "{nested}");
        for (body, model) in [
            (r#"{"prompt":["one"],"max_tokens":1}"#, "gemma-4-mini"),
            (r#"{"prompt":"one","model":"gemma4-mini-alias","max_tokens":1}"#, "gemma4-mini-alias"),
        ] {
            let resp = send_http(addr, "POST", "/v1/completions", Some(body)).await;
            assert!(resp.contains("200 OK") && resp.contains(&format!(r#""model":"{model}""#)), "{resp}");
        }
        server.abort();
    }

    #[tokio::test]
    async fn cancelling_a_queued_single_request_releases_capacity_before_unlock() {
        let state = test_single_state(None);
        let ServeBackend::Single { runtime, .. } = &state.backend else { unreachable!() };
        let _lock = runtime.lock().await;
        let enqueue = || {
            let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
            let job = engine_pool::InferenceJob {
                prompt_tokens: vec![2],
                max_tokens: 1,
                sampling: loopy_core::SamplingParams::greedy(),
                stop_sequences: vec![],
                preserve_special_tags: false,
                tx,
            };
            engine_pool::dispatch_job(&state.backend, &state.metrics, job, 1).map(|_| rx)
        };
        let first = enqueue().ok().unwrap();
        assert!(matches!(enqueue(), Err(engine_pool::DispatchError::Full)));
        drop(first);
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while state.metrics.queued_requests.load(Ordering::Acquire) != 0 {
                tokio::task::yield_now().await;
            }
        }).await.unwrap();
        assert_eq!(state.metrics.active_requests.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn server_routes_streaming_ui_and_metrics_work_end_to_end() {
        let state = test_single_state(None);
        let app = build_router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let ui = send_http(addr, "GET", "/", None).await;
        assert!(ui.contains("200 OK") && ui.contains("<title>loopy</title>"), "{ui}");

        let asset = send_http(addr, "GET", "/assets/markdown.js", None).await;
        assert!(asset.contains("200 OK") && asset.contains("LoopyMarkdown"), "{asset}");

        // No `--cors-origin`: a preflight and a normal response carry no CORS headers.
        let opt = send_http(addr, "OPTIONS", "/v1/chat/completions", None).await;
        assert!(opt.contains("204 No Content"), "{opt}");
        assert!(!opt.to_ascii_lowercase().contains("access-control-"), "{opt}");
        assert!(opt.to_ascii_lowercase().contains("x-request-id:"), "{opt}");
        let ui_from_other_origin =
            send_http_with_headers(addr, "GET", "/health", &[("Origin", "https://evil.example")], None)
                .await;
        assert!(ui_from_other_origin.contains("200 OK"), "{ui_from_other_origin}");
        assert!(
            !ui_from_other_origin.to_ascii_lowercase().contains("access-control-"),
            "{ui_from_other_origin}"
        );

        let health = send_http(addr, "GET", "/health", None).await;
        assert!(health.contains("200 OK") && health.contains("gemma-4-mini"), "{health}");

        let ready = send_http(addr, "GET", "/ready", None).await;
        assert!(ready.contains("200 OK") && ready.contains("\"ready\":true"), "{ready}");

        let models = send_http(addr, "GET", "/v1/models", None).await;
        assert!(models.contains("200 OK") && models.contains("gemma4-mini-alias"), "{models}");

        let one_model = send_http(addr, "GET", "/v1/models/gemma4-mini-alias", None).await;
        assert!(one_model.contains("200 OK") && one_model.contains("max_context_length"), "{one_model}");

        let missing_model = send_http(addr, "GET", "/v1/models/does-not-exist", None).await;
        assert!(missing_model.contains("404 Not Found") && missing_model.contains("model_not_found"));

        let oai_body = r#"{"model":"gemma-4-mini","messages":[{"role":"user","content":"hello"}],"max_tokens":4,"temperature":0.0,"stream":false}"#;
        let oai_resp = send_http(addr, "POST", "/v1/chat/completions", Some(oai_body)).await;
        assert!(oai_resp.contains("200 OK") && oai_resp.contains("chat.completion"), "{oai_resp}");
        assert!(oai_resp.to_ascii_lowercase().contains("x-loopy-ttft-ms"), "{oai_resp}");

        let oai_stream_body = r#"{"model":"gemma-4-mini","messages":[{"role":"user","content":"hello"},{"role":"assistant","content":"ok"},{"role":"user","content":"next"}],"max_tokens":4,"temperature":0.0,"stream":true,"stream_options":{"include_usage":true}}"#;
        let oai_stream = send_http(addr, "POST", "/v1/chat/completions", Some(oai_stream_body)).await;
        assert!(oai_stream.contains("200 OK") && oai_stream.contains("chat.completion.chunk"), "{oai_stream}");
        assert!(oai_stream.contains("[DONE]"), "{oai_stream}");

        let cmpl_body = r#"{"model":"gemma-4-mini","prompt":"Once upon a time","max_tokens":4,"stream":false}"#;
        let cmpl_resp = send_http(addr, "POST", "/v1/completions", Some(cmpl_body)).await;
        assert!(cmpl_resp.contains("200 OK") && cmpl_resp.contains("text_completion"), "{cmpl_resp}");

        let cmpl_stream_body = r#"{"model":"gemma-4-mini","prompt":"Hello","max_tokens":4,"stream":true,"stream_options":{"include_usage":true}}"#;
        let cmpl_stream = send_http(addr, "POST", "/v1/completions", Some(cmpl_stream_body)).await;
        assert!(cmpl_stream.contains("200 OK") && cmpl_stream.contains("[DONE]"), "{cmpl_stream}");

        let ant_body = r#"{"model":"gemma-4-mini","system":"concise","messages":[{"role":"user","content":"hello"}],"max_tokens":4,"temperature":0.0,"stream":false}"#;
        let ant_resp = send_http(addr, "POST", "/v1/messages", Some(ant_body)).await;
        assert!(ant_resp.contains("200 OK") && ant_resp.contains("\"type\":\"message\""), "{ant_resp}");

        let ant_stream_body = r#"{"model":"gemma-4-mini","messages":[{"role":"user","content":"hello"}],"max_tokens":4,"temperature":0.0,"stream":true}"#;
        let ant_stream = send_http(addr, "POST", "/v1/messages", Some(ant_stream_body)).await;
        assert!(ant_stream.contains("200 OK"), "{ant_stream}");
        assert!(ant_stream.contains("event: message_start"), "{ant_stream}");
        assert!(ant_stream.contains("event: content_block_start"), "{ant_stream}");
        assert!(ant_stream.contains("event: content_block_stop"), "{ant_stream}");
        assert!(ant_stream.contains("event: message_delta"), "{ant_stream}");
        assert!(ant_stream.contains("event: message_stop"), "{ant_stream}");

        let status_resp = send_http(addr, "GET", "/v1/status", None).await;
        assert!(status_resp.contains("200 OK") && status_resp.contains("\"total_requests\":"), "{status_resp}");

        let metrics_resp = send_http(addr, "GET", "/metrics", None).await;
        assert!(metrics_resp.contains("200 OK") && metrics_resp.contains("loopy_requests_total"), "{metrics_resp}");

        server.abort();
    }

    #[tokio::test]
    async fn server_enforces_api_key_auth_context_and_queue_limits() {
        let mut state = test_single_state(Some("secret-token-123"));
        state.ctx_size = 64;
        let metrics = Arc::clone(&state.metrics);
        let app = build_router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // Public endpoints remain reachable without auth.
        assert!(send_http(addr, "GET", "/health", None).await.contains("200 OK"));
        assert!(send_http(addr, "GET", "/ready", None).await.contains("200 OK"));
        assert!(send_http(addr, "GET", "/", None).await.contains("200 OK"));

        // Protected endpoints reject missing/wrong tokens.
        assert!(send_http(addr, "GET", "/v1/models", None).await.contains("401 Unauthorized"));
        assert!(send_http(addr, "GET", "/metrics", None).await.contains("401 Unauthorized"));
        let bad = send_http_with_headers(
            addr,
            "GET",
            "/v1/models",
            &[("Authorization", "Bearer wrong")],
            None,
        )
        .await;
        assert!(bad.contains("401 Unauthorized"), "{bad}");

        // Valid Bearer and x-api-key succeed.
        let good_bearer = send_http_with_headers(
            addr,
            "GET",
            "/v1/models",
            &[("Authorization", "Bearer secret-token-123")],
            None,
        )
        .await;
        assert!(good_bearer.contains("200 OK"), "{good_bearer}");

        let good_xkey = send_http_with_headers(
            addr,
            "GET",
            "/metrics",
            &[("x-api-key", "secret-token-123")],
            None,
        )
        .await;
        assert!(good_xkey.contains("200 OK"), "{good_xkey}");

        // Context length overflow returns 400 context_length_exceeded.
        let long_text = "word ".repeat(64);
        let long_body = serde_json::json!({
            "model": "gemma-4-mini",
            "messages": [{"role": "user", "content": long_text}],
            "max_tokens": 4
        })
        .to_string();
        let ctx_err = send_http_with_headers(
            addr,
            "POST",
            "/v1/chat/completions",
            &[("Authorization", "Bearer secret-token-123")],
            Some(&long_body),
        )
        .await;
        assert!(
            ctx_err.contains("400 Bad Request") && ctx_err.contains("context_length_exceeded"),
            "{ctx_err}"
        );

        // A prompt too large for the context in bytes is rejected before tokenizing.
        let huge_text = "word ".repeat(40_000);
        for (path, body) in [
            (
                "/v1/chat/completions",
                serde_json::json!({
                    "model": "gemma-4-mini",
                    "messages": [{"role": "user", "content": huge_text}],
                    "max_tokens": 4
                }),
            ),
            (
                "/v1/completions",
                serde_json::json!({ "model": "gemma-4-mini", "prompt": huge_text, "max_tokens": 4 }),
            ),
            (
                "/v1/messages",
                serde_json::json!({
                    "model": "gemma-4-mini",
                    "messages": [{"role": "user", "content": huge_text}],
                    "max_tokens": 4
                }),
            ),
        ] {
            let resp = send_http_with_headers(
                addr,
                "POST",
                path,
                &[("Authorization", "Bearer secret-token-123")],
                Some(&body.to_string()),
            )
            .await;
            assert!(resp.contains("400 Bad Request"), "{path}: {resp}");
            assert!(resp.contains("bytes, which cannot fit in --ctx-size=64"), "{path}: {resp}");
            if path != "/v1/messages" {
                assert!(resp.contains("context_length_exceeded"), "{path}: {resp}");
            }
        }

        // Stop lists are capped in count and in length per entry.
        let many_stops: Vec<String> =
            (0..parser::MAX_STOP_SEQUENCES + 1).map(|i| format!("stop{i}")).collect();
        let ok_stops: Vec<String> =
            (0..parser::MAX_STOP_SEQUENCES).map(|i| format!("stop{i}")).collect();
        let long_stop = vec!["x".repeat(parser::MAX_STOP_SEQUENCE_BYTES + 1)];
        for (path, key) in [
            ("/v1/chat/completions", "stop"),
            ("/v1/completions", "stop"),
            ("/v1/messages", "stop_sequences"),
        ] {
            let body_with = |stops: &[String]| {
                let mut body = if path == "/v1/completions" {
                    serde_json::json!({ "model": "gemma-4-mini", "prompt": "hi", "max_tokens": 2 })
                } else {
                    serde_json::json!({
                        "model": "gemma-4-mini",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 2
                    })
                };
                body[key] = serde_json::json!(stops);
                body.to_string()
            };
            let auth = [("Authorization", "Bearer secret-token-123")];
            let too_many =
                send_http_with_headers(addr, "POST", path, &auth, Some(&body_with(&many_stops))).await;
            assert!(
                too_many.contains("400 Bad Request") && too_many.contains("Too many stop sequences"),
                "{path}: {too_many}"
            );
            let too_long =
                send_http_with_headers(addr, "POST", path, &auth, Some(&body_with(&long_stop))).await;
            assert!(
                too_long.contains("400 Bad Request") && too_long.contains("Stop sequence too long"),
                "{path}: {too_long}"
            );
            let at_limit =
                send_http_with_headers(addr, "POST", path, &auth, Some(&body_with(&ok_stops))).await;
            assert!(at_limit.contains("200 OK"), "{path}: {at_limit}");
        }

        // Queue limit returns 429 rate_limit_exceeded.
        metrics.queued_requests.store(16, Ordering::Relaxed);
        let ok_body = r#"{"model":"gemma-4-mini","messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#;
        let busy = send_http_with_headers(
            addr,
            "POST",
            "/v1/chat/completions",
            &[("Authorization", "Bearer secret-token-123")],
            Some(ok_body),
        )
        .await;
        assert!(busy.contains("429 Too Many Requests") && busy.contains("rate_limit_exceeded"), "{busy}");

        server.abort();
    }

    #[test]
    fn cors_headers_need_the_flag() {
        let header_names = |cors: Option<&str>| {
            let mut resp = StatusCode::NO_CONTENT.into_response();
            apply_cors_and_req_id(&mut resp, cors, "req_1");
            let mut names: Vec<String> =
                resp.headers().keys().map(|k| k.as_str().to_string()).collect();
            names.sort();
            (names, resp)
        };

        // Unset, empty and blank all mean no CORS headers.
        for cors in [None, Some(""), Some("  ")] {
            let (names, _) = header_names(cors);
            assert_eq!(names, vec!["request-id".to_string(), "x-request-id".to_string()], "{cors:?}");
        }

        for origin in ["*", "https://app.example"] {
            let (names, resp) = header_names(Some(origin));
            assert_eq!(resp.headers()[header::ACCESS_CONTROL_ALLOW_ORIGIN], origin);
            assert_eq!(
                names,
                vec![
                    "access-control-allow-headers".to_string(),
                    "access-control-allow-methods".to_string(),
                    "access-control-allow-origin".to_string(),
                    "access-control-expose-headers".to_string(),
                    "request-id".to_string(),
                    "vary".to_string(),
                    "x-request-id".to_string(),
                ]
            );
        }
    }

    #[test]
    fn open_network_warning_fires_only_without_a_key_off_loopback() {
        let ip = |s: &str| s.parse::<IpAddr>().unwrap();
        for addr in ["127.0.0.1", "127.8.9.10", "::1"] {
            assert_eq!(open_network_warning(ip(addr), false), None, "{addr}");
            assert_eq!(open_network_warning(ip(addr), true), None, "{addr}");
        }
        for addr in ["0.0.0.0", "192.168.1.20", "10.0.0.5", "::", "2001:db8::1"] {
            assert_eq!(open_network_warning(ip(addr), true), None, "{addr}");
            let msg = open_network_warning(ip(addr), false).unwrap();
            assert!(msg.contains("--api-key") && msg.contains("LOOPY_API_KEY"), "{msg}");
            assert!(msg.contains(addr), "{msg}");
        }
    }

    #[tokio::test]
    async fn server_continuous_batch_handles_concurrent_requests() {
        let state = test_batch_state(4);
        let app = build_router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let health = send_http(addr, "GET", "/health", None).await;
        assert!(health.contains("\"max_batch\":4"), "{health}");
        assert!(health.contains("\"greedy_only\":true"), "{health}");
        let sampling = r#"{"prompt":"hi","temperature":0.5}"#;
        let unsupported = send_http(addr, "POST", "/v1/completions", Some(sampling)).await;
        assert!(unsupported.contains("400 Bad Request") && unsupported.contains("--parallel 1"));

        let body1 = r#"{"model":"gemma-4-mini-batch","messages":[{"role":"user","content":"alpha"}],"max_tokens":5,"temperature":0.0,"stream":false}"#;
        let body2 = r#"{"model":"gemma-4-mini-batch","messages":[{"role":"user","content":"beta"}],"max_tokens":5,"temperature":0.0,"stream":true}"#;
        let body3 = r#"{"model":"gemma-4-mini-batch","messages":[{"role":"user","content":"gamma"}],"max_tokens":5,"temperature":0.0,"stream":false}"#;
        let body4 = r#"{"model":"gemma-4-mini-batch","messages":[{"role":"user","content":"delta"}],"max_tokens":5,"temperature":0.0,"stream":false}"#;

        let (r1, r2, r3, r4) = tokio::join!(
            send_http(addr, "POST", "/v1/chat/completions", Some(body1)),
            send_http(addr, "POST", "/v1/chat/completions", Some(body2)),
            send_http(addr, "POST", "/v1/messages", Some(body3)),
            send_http(addr, "POST", "/v1/chat/completions", Some(body4)),
        );
        assert!(r1.contains("200 OK") && r1.contains("chat.completion"), "{r1}");
        assert!(r2.contains("200 OK") && r2.contains("[DONE]"), "{r2}");
        assert!(r3.contains("200 OK") && r3.contains("\"type\":\"message\""), "{r3}");
        assert!(r4.contains("200 OK") && r4.contains("chat.completion"), "{r4}");

        let followup = r#"{"model":"gemma-4-mini-batch","messages":[{"role":"user","content":"alpha"},{"role":"assistant","content":"hi"},{"role":"user","content":"again"}],"max_tokens":4,"temperature":0.0,"stream":false}"#;
        let rf = send_http(addr, "POST", "/v1/chat/completions", Some(followup)).await;
        assert!(rf.contains("200 OK") && rf.contains("chat.completion"), "{rf}");

        server.abort();
    }

    #[cfg(target_os = "macos")]
    fn mini_qwen4_metal_spec() -> MiniQwen4Spec {
        MiniQwen4Spec {
            hidden_size: 256,
            hc_low_rank: 256,
            n_heads: 8,
            n_kv_heads: 1,
            head_dim: 256,
            rope_dim: 64,
            ssm_state_size: 128,
            ssm_group_count: 1,
            ssm_time_step_rank: 2,
            n_experts: 256,
            n_experts_used: 8,
            expert_ff: 256,
            shared_expert_ff: 256,
            indexer_n_heads: 2,
            indexer_head_dim: 128,
            ple_layers: vec![],
            ple_head_dim: 64,
            ..MiniQwen4Spec::default()
        }
    }

    fn test_qwen4_state(max_batch: usize, ctx_size: usize) -> AppState {
        #[cfg(target_os = "macos")]
        let bytes = build_mini_qwen4_gguf_metal(&mini_qwen4_metal_spec());
        #[cfg(not(target_os = "macos"))]
        let bytes = build_mini_qwen4_gguf(&MiniQwen4Spec::default());
        let gguf = Arc::new(GgufFile::from_bytes(bytes).unwrap());
        let tokenizer = Arc::new(Tokenizer::from_gguf(&gguf).unwrap());
        let device = Device::system_default().unwrap();
        let weights = Arc::new(Qwen4Weights::load_from_gguf_file(device, gguf).unwrap());
        let metrics = Arc::new(ServerMetrics::new());
        #[cfg(target_os = "macos")]
        let (tx, eff_batch, spec_mode) = {
            let (tx, eff_batch, spec_mode, _) = spawn_qwen4_metal_worker(
                weights,
                ctx_size,
                max_batch,
                false,
                SpecArg::Auto,
                None,
                Arc::clone(&tokenizer),
                RuntimeOpts::default(),
                Arc::clone(&metrics),
            )
            .unwrap();
            (tx, eff_batch, spec_mode)
        };
        #[cfg(not(target_os = "macos"))]
        let (tx, eff_batch, spec_mode) = {
            let single_engine = Qwen4ServeEngine::new(
                Arc::clone(&weights),
                EngineConfig {
                    initial_full_kv_capacity: ctx_size,
                    ..EngineConfig::default()
                },
            )
            .unwrap();
            let (spec_mode, draft_len) = resolve_spec_mode_for_arch(
                ModelArch::Qwen4,
                SpecArg::Auto,
                None,
                single_engine.has_mtp(),
            )
            .unwrap();
            let batch_engine = if max_batch > 1 {
                Some(
                    BatchQwen4Engine::from_weights(
                        Arc::clone(&weights),
                        BatchEngineConfig {
                            max_batch,
                            initial_full_kv_capacity: ctx_size,
                            ..BatchEngineConfig::default()
                        },
                    )
                    .unwrap(),
                )
            } else {
                None
            };
            let eff_batch = batch_engine.as_ref().map(|b| b.max_batch()).unwrap_or(1);
            let tx = spawn_qwen4_hybrid_worker(
                single_engine,
                batch_engine,
                Arc::clone(&tokenizer),
                spec_mode,
                draft_len,
                RuntimeOpts::default(),
                Arc::clone(&metrics),
            );
            (tx, eff_batch, spec_mode)
        };
        let spec_label = if eff_batch > 1 {
            format!("{}+batch", spec_mode.name())
        } else {
            spec_mode.name().to_string()
        };
        AppState {
            model_id: "qwen4-mini".to_string(),
            model_aliases: vec![],
            assistant_id: None,
            arch: ModelArch::Qwen4,
            spec_name: spec_label,
            max_batch: eff_batch,
            default_max_tokens: 8,
            ctx_size,
            max_queue: 16,
            timeout_secs: 30,
            default_reasoning_effort: ReasoningEffort::Off,
            api_key: None,
            cors_origin: None,
            max_token_bytes: protocol::max_token_bytes(&tokenizer),
            no_ui: false,
            created_unix: 1_700_000_000,
            req_counter: Arc::new(AtomicU64::new(1)),
            metrics,
            tokenizer,
            backend: ServeBackend::Qwen4Hybrid { tx },
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn qwen4_metal_fixture_produces_finite_logits() {
        use loopy_engine::{MetalQwen4Engine, SamplingMode};
        let bytes = build_mini_qwen4_gguf_metal(&mini_qwen4_metal_spec());
        let gguf = Arc::new(GgufFile::from_bytes(bytes).unwrap());
        let device = Device::system_default().unwrap();
        let weights = Arc::new(Qwen4Weights::load_from_gguf_file(device, gguf).unwrap());
        let mut engine = MetalQwen4Engine::new(
            weights,
            EngineConfig {
                initial_full_kv_capacity: 512,
                ..EngineConfig::default()
            },
        )
        .unwrap();
        let pf = engine.prefill(&[1, 2, 3, 4], SamplingMode::Logits).unwrap();
        let logits = pf.logits.as_ref().expect("logits requested");
        assert!(logits.iter().all(|v| v.is_finite()), "prefill produced non-finite logits");
        let mut tok = pf.next_token_id;
        for step in 0..8 {
            let out = engine.forward_window(&[tok], SamplingMode::Logits).unwrap();
            let step_logits = out.logits.as_ref().expect("step logits requested");
            assert!(
                step_logits.iter().all(|v| v.is_finite()),
                "decode step {step} produced non-finite logits"
            );
            tok = out.token_ids[0];
        }
    }

    #[tokio::test]
    async fn qwen4_single_serve_handles_openai_anthropic_and_sampling() {
        let state = test_qwen4_state(1, 512);
        let metrics = Arc::clone(&state.metrics);
        let app = build_router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let health = send_http(addr, "GET", "/health", None).await;
        assert!(health.contains("200 OK"), "{health}");
        assert!(health.contains("\"arch\":\"qwen4exp\""), "{health}");
        assert!(
            health.contains(&format!("\"backend\":\"{}\"", protocol::backend_name())),
            "{health}"
        );
        assert!(health.contains("\"max_batch\":1"), "{health}");
        assert!(health.contains("\"greedy_only\":false"), "{health}");

        let oai_resp = send_http(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"model":"qwen4-mini","messages":[{"role":"user","content":"hello"}],"max_tokens":4,"temperature":0.0,"stream":false}"#),
        )
        .await;
        assert!(oai_resp.contains("200 OK") && oai_resp.contains("chat.completion"), "{oai_resp}");

        let oai_stream = send_http(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"model":"qwen4-mini","messages":[{"role":"user","content":"hello"}],"max_tokens":4,"temperature":0.7,"presence_penalty":0.5,"stream":true,"stream_options":{"include_usage":true}}"#),
        )
        .await;
        assert!(
            oai_stream.contains("200 OK")
                && oai_stream.contains("chat.completion.chunk")
                && oai_stream.contains("[DONE]"),
            "{oai_stream}"
        );

        let cmpl_resp = send_http(
            addr,
            "POST",
            "/v1/completions",
            Some(r#"{"model":"qwen4-mini","prompt":"hello","max_tokens":4,"stream":false}"#),
        )
        .await;
        assert!(cmpl_resp.contains("200 OK") && cmpl_resp.contains("text_completion"), "{cmpl_resp}");

        let ant_resp = send_http(
            addr,
            "POST",
            "/v1/messages",
            Some(r#"{"model":"qwen4-mini","messages":[{"role":"user","content":"hello"}],"max_tokens":4,"temperature":0.0,"stream":false}"#),
        )
        .await;
        assert!(ant_resp.contains("200 OK") && ant_resp.contains("\"type\":\"message\""), "{ant_resp}");

        let ant_stream = send_http(
            addr,
            "POST",
            "/v1/messages",
            Some(r#"{"model":"qwen4-mini","messages":[{"role":"user","content":"hello"}],"max_tokens":4,"temperature":0.0,"stream":true}"#),
        )
        .await;
        assert!(
            ant_stream.contains("200 OK")
                && ant_stream.contains("event: message_start")
                && ant_stream.contains("event: message_stop"),
            "{ant_stream}"
        );

        let ui = send_http(addr, "GET", "/", None).await;
        assert!(ui.contains("200 OK") && ui.contains("<title>loopy</title>"), "{ui}");

        assert_eq!(metrics.queued_requests.load(Ordering::Acquire), 0);
        assert_eq!(metrics.active_requests.load(Ordering::Acquire), 0);
        assert_eq!(metrics.total_errors.load(Ordering::Relaxed), 0);

        server.abort();
    }

    #[tokio::test]
    async fn qwen4_hybrid_batch_handles_concurrent_mixed_sampling_and_kv_growth() {
        let state = test_qwen4_state(4, 512);
        let metrics = Arc::clone(&state.metrics);
        let app = build_router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let health = send_http(addr, "GET", "/health", None).await;
        assert!(health.contains("\"max_batch\":4"), "{health}");
        assert!(health.contains("\"greedy_only\":false"), "{health}");

        // Exercise concurrent greedy OpenAI, streaming OpenAI, Anthropic, and non-greedy sampling.
        let r_greedy_1 = r#"{"model":"qwen4-mini","messages":[{"role":"user","content":"alpha"}],"max_tokens":5,"temperature":0.0,"stream":false}"#;
        let r_greedy_2 = r#"{"model":"qwen4-mini","messages":[{"role":"user","content":"beta"}],"max_tokens":5,"temperature":0.0,"stream":true}"#;
        let r_ant = r#"{"model":"qwen4-mini","messages":[{"role":"user","content":"gamma"}],"max_tokens":5,"temperature":0.0,"stream":false}"#;
        let r_sampled = r#"{"model":"qwen4-mini","messages":[{"role":"user","content":"delta"}],"max_tokens":4,"temperature":0.8,"stream":false}"#;

        let (r1, r2, r3, r4) = tokio::join!(
            send_http(addr, "POST", "/v1/chat/completions", Some(r_greedy_1)),
            send_http(addr, "POST", "/v1/chat/completions", Some(r_greedy_2)),
            send_http(addr, "POST", "/v1/messages", Some(r_ant)),
            send_http(addr, "POST", "/v1/chat/completions", Some(r_sampled)),
        );
        assert!(r1.contains("200 OK") && r1.contains("chat.completion"), "{r1}");
        assert!(r2.contains("200 OK") && r2.contains("[DONE]"), "{r2}");
        assert!(r3.contains("200 OK") && r3.contains("\"type\":\"message\""), "{r3}");
        assert!(r4.contains("200 OK") && r4.contains("chat.completion"), "{r4}");

        // Use prompts exceeding 256 tokens so Metal batch slots must grow beyond initial 256-pos KV
        // regardless of whether early EOS stops generation.
        let long_prompt = "a ".repeat(140);
        let grow_a = serde_json::json!({
            "model": "qwen4-mini",
            "prompt": long_prompt,
            "max_tokens": 2,
            "temperature": 0.0,
            "stream": false
        })
        .to_string();
        let grow_b = serde_json::json!({
            "model": "qwen4-mini",
            "prompt": format!("b {long_prompt}"),
            "max_tokens": 2,
            "temperature": 0.0,
            "stream": false
        })
        .to_string();
        let (ga, gb) = tokio::join!(
            send_http(addr, "POST", "/v1/completions", Some(&grow_a)),
            send_http(addr, "POST", "/v1/completions", Some(&grow_b)),
        );
        assert!(ga.contains("200 OK") && ga.contains("text_completion"), "{ga}");
        assert!(gb.contains("200 OK") && gb.contains("text_completion"), "{gb}");

        assert_eq!(metrics.queued_requests.load(Ordering::Acquire), 0);
        assert_eq!(metrics.active_requests.load(Ordering::Acquire), 0);
        assert_eq!(metrics.total_errors.load(Ordering::Relaxed), 0);

        server.abort();
    }

    #[tokio::test]
    async fn qwen4_queued_cancellation_releases_capacity_immediately() {
        let mut state = test_qwen4_state(1, 512);
        state.max_queue = 1;
        let metrics = Arc::clone(&state.metrics);
        let app = build_router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let enqueue = |max_tokens: usize| async move {
            let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
            let body = serde_json::json!({
                "model": "qwen4-mini",
                "prompt": "a ".repeat(20),
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": true
            })
            .to_string();
            let req = format!(
                "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(req.as_bytes()).await.unwrap();
            stream
        };

        // Keep the single engine busy while queuing and then disconnecting a second request.
        let active_stream = enqueue(200).await;
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while metrics.active_requests.load(Ordering::Acquire) == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();

        let queued_stream = enqueue(4).await;
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while metrics.queued_requests.load(Ordering::Acquire) == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();

        drop(queued_stream);
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while metrics.queued_requests.load(Ordering::Acquire) != 0 {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();

        // Replacement must be accepted (not HTTP 429) while the first request is still running.
        let replacement_task = tokio::spawn(async move {
            send_http(
                addr,
                "POST",
                "/v1/completions",
                Some(r#"{"model":"qwen4-mini","prompt":"ok","max_tokens":2,"stream":false}"#),
            )
            .await
        });
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while metrics.queued_requests.load(Ordering::Acquire) == 0 {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        drop(active_stream);
        let replacement = replacement_task.await.unwrap();
        assert!(
            replacement.contains("200 OK") && replacement.contains("text_completion"),
            "{replacement}"
        );

        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while metrics.active_requests.load(Ordering::Acquire) != 0
                || metrics.queued_requests.load(Ordering::Acquire) != 0
            {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(metrics.total_errors.load(Ordering::Relaxed), 0);

        server.abort();
    }
}
