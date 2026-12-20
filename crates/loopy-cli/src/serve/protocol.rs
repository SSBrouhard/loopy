//! OpenAI, Anthropic, operational health/readiness, status, and Prometheus handlers.

use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::atomic::Ordering;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::extract::{rejection::JsonRejection, Path, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use loopy_core::{ModelArch, SamplingParams};
use loopy_engine::StopReason;
use loopy_gguf::{
    format_gemma4_openai_chat, format_inkling2_chat_with_effort, format_qwen4_openai_chat,
    ChatMessage, ChatRole, ChatToolCall, ChatToolDef, OpenAiChatFormatOptions, ReasoningEffort,
    RichChatMessage,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::sys::peak_rss_bytes;

use super::engine_pool::{dispatch_job, DispatchError, InferenceJob, StreamEvent};
use super::parser::{check_stop_sequences, AssistantOutputParser, ParsedEvent, ParsedToolCall};
use super::{AppState, RequestId};

mod validation;
use validation::Problem;

pub fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn backend_name() -> &'static str {
    #[cfg(not(target_os = "macos"))]
    {
        "cuda"
    }
    #[cfg(target_os = "macos")]
    {
        "metal"
    }
}

pub fn arch_name(arch: ModelArch) -> &'static str {
    match arch {
        ModelArch::Qwen4 => "qwen4exp",
        ModelArch::Gemma4 => "gemma4",
        ModelArch::Inkling2 => "inkling2",
        ModelArch::Glimmer => "glimmer",
    }
}

pub fn openai_error(
    status: StatusCode,
    err_type: &str,
    code: &str,
    message: impl Into<String>,
) -> Response {
    let body = json!({
        "error": {
            "message": message.into(),
            "type": err_type,
            "param": null,
            "code": code,
        }
    });
    (status, Json(body)).into_response()
}

pub fn anthropic_error(request_id: &str, status: StatusCode, err_type: &str, message: impl Into<String>) -> Response {
    let body = json!({
        "type": "error",
        "request_id": request_id,
        "error": {
            "type": err_type,
            "message": message.into(),
        }
    });
    (status, Json(body)).into_response()
}

// ---------------------------------------------------------------------------
// Health, Readiness, Status, Metrics, Models
// ---------------------------------------------------------------------------

pub async fn health(State(state): State<AppState>) -> Json<Value> {
    let ready = state.metrics.ready.load(Ordering::Relaxed);
    Json(json!({
        "status": if ready { "ok" } else { "draining" },
        "ready": ready,
        "model": state.model_id,
        "aliases": state.model_aliases,
        "assistant": state.assistant_id,
        "backend": backend_name(),
        "arch": arch_name(state.arch),
        "spec_mode": state.spec_name,
        "max_batch": state.max_batch,
        "greedy_only": state.greedy_only(),
        "ctx_size": state.ctx_size,
    }))
}

pub async fn ready(State(state): State<AppState>) -> Response {
    let is_ready = state.metrics.ready.load(Ordering::Relaxed);
    let status = if is_ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (status, Json(json!({ "ready": is_ready }))).into_response()
}

pub async fn status_json(State(state): State<AppState>) -> Json<Value> {
    let m = &state.metrics;
    Json(json!({
        "model": state.model_id,
        "aliases": state.model_aliases,
        "backend": backend_name(),
        "arch": arch_name(state.arch),
        "spec_mode": state.spec_name,
        "active_requests": m.active_requests.load(Ordering::Relaxed),
        "max_batch": state.max_batch,
        "greedy_only": state.greedy_only(),
        "queued_requests": m.queued_requests.load(Ordering::Relaxed),
        "total_requests": m.total_requests.load(Ordering::Relaxed),
        "total_errors": m.total_errors.load(Ordering::Relaxed),
        "total_prompt_tokens": m.total_prompt_tokens.load(Ordering::Relaxed),
        "total_completion_tokens": m.total_completion_tokens.load(Ordering::Relaxed),
        "avg_decode_tok_s": m.avg_decode_tok_s(),
        "avg_ttft_ms": m.avg_ttft_ms(),
        "ctx_size": state.ctx_size,
        "default_max_tokens": state.default_max_tokens,
        "max_queue": state.max_queue,
        "timeout_secs": state.timeout_secs,
        "peak_rss_bytes": peak_rss_bytes(),
        "uptime_secs": m.uptime_secs(),
    }))
}

pub async fn metrics_prom(State(state): State<AppState>) -> Response {
    let body =
        state
            .metrics
            .render_prometheus(&state.model_id, backend_name(), state.max_batch);
    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
        .into_response()
}

fn model_card(id: &str, state: &AppState) -> Value {
    json!({
        "id": id,
        "object": "model",
        "created": state.created_unix,
        "owned_by": "loopy",
        "max_context_length": state.ctx_size,
    })
}

pub async fn list_models(State(state): State<AppState>) -> Json<Value> {
    let mut ids = vec![state.model_id.clone()];
    for alias in &state.model_aliases {
        if !ids.contains(alias) {
            ids.push(alias.clone());
        }
    }
    let data: Vec<Value> = ids.iter().map(|id| model_card(id, &state)).collect();
    Json(json!({
        "object": "list",
        "data": data,
    }))
}

pub async fn get_model(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    match validation::model(&state, &id) {
        Ok(()) => Json(model_card(&id, &state)).into_response(),
        Err(problem) => Api::OpenAi.error(problem),
    }
}

// ---------------------------------------------------------------------------
// Shared request parsing / prompt helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum StopParam {
    Single(String),
    Many(Vec<String>),
}

impl StopParam {
    fn into_vec(self) -> Vec<String> {
        match self {
            StopParam::Single(s) => vec![s],
            StopParam::Many(v) => v,
        }
    }
}

/// Longest stretch of input text, in bytes, that one token of `tokenizer` can cover.
///
/// A prompt of more than `ctx_size * max_token_bytes` bytes needs more than `ctx_size`
/// tokens, so the handlers reject it before they tokenize it. Text with no vocabulary
/// entry falls back to at least one token per character, and a character is at most 4 bytes.
pub fn max_token_bytes(tokenizer: &loopy_gguf::Tokenizer) -> usize {
    (0..tokenizer.vocab_size() as u32)
        .map(|id| tokenizer.token_to_bytes(id, false).len())
        .max()
        .unwrap_or(0)
        .max(4)
}

/// True when `text` has more bytes than `ctx_size` tokens can cover.
fn prompt_cannot_fit(state: &AppState, text: &str) -> bool {
    text.len() > state.ctx_size.saturating_mul(state.max_token_bytes)
}

fn prompt_bytes_error_message(state: &AppState, text: &str) -> String {
    format!(
        "Prompt has {} bytes, which cannot fit in --ctx-size={} tokens.",
        text.len(),
        state.ctx_size
    )
}

#[derive(Clone, Copy)]
enum Api<'a> {
    OpenAi,
    Messages(&'a str),
}

impl Api<'_> {
    fn error(self, problem: Problem) -> Response {
        let Problem { status, code, param, message } = problem;
        match self {
            Self::OpenAi => {
                let kind = match status {
                    StatusCode::TOO_MANY_REQUESTS => "server_busy",
                    StatusCode::GATEWAY_TIMEOUT => "timeout_error",
                    _ if status.is_server_error() => "server_error",
                    _ => "invalid_request_error",
                };
                (status, Json(json!({
                    "error": { "type": kind, "code": code, "param": param, "message": message }
                }))).into_response()
            }
            Self::Messages(id) => {
                let kind = match status {
                    StatusCode::NOT_FOUND => "not_found_error",
                    StatusCode::PAYLOAD_TOO_LARGE => "request_too_large",
                    StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
                    StatusCode::SERVICE_UNAVAILABLE => "overloaded_error",
                    _ if status.is_server_error() => "api_error",
                    _ => "invalid_request_error",
                };
                anthropic_error(id, status, kind, message)
            }
        }
    }

    fn rejected(self, rejection: JsonRejection) -> Response {
        let problem = match rejection.status() {
            StatusCode::PAYLOAD_TOO_LARGE => Problem::new(
                StatusCode::PAYLOAD_TOO_LARGE, "request_too_large", "Request exceeds 16 MiB."),
            StatusCode::UNSUPPORTED_MEDIA_TYPE => Problem::new(
                StatusCode::UNSUPPORTED_MEDIA_TYPE, "invalid_content_type", "Set Content-Type to application/json."),
            _ => Problem::new(StatusCode::BAD_REQUEST, "invalid_json", rejection.body_text()),
        };
        self.error(problem)
    }
}

struct Generation {
    prompt: String,
    limit: Option<usize>,
    sampling: SamplingParams,
    stops: Vec<String>,
    chat: bool,
}

struct Submitted {
    rx: UnboundedReceiver<StreamEvent>,
    prompt_len: usize,
}

fn submit(state: &AppState, request: Generation) -> Result<Submitted, Problem> {
    let Generation { prompt, limit, sampling, stops, chat } = request;
    if state.greedy_only() && !sampling.is_greedy() {
        let message = if state.arch == ModelArch::Glimmer {
            "Glimmer uses greedy decoding. Set temperature to 0 and omit penalties."
        } else {
            "Gemma batch mode uses greedy decoding. Set temperature to 0 and omit penalties, or restart with --parallel 1."
        };
        return Err(Problem::new(StatusCode::BAD_REQUEST, "unsupported_sampling", message));
    }
    if limit == Some(0) {
        return Err(Problem::field("max_tokens", "invalid_value", "max_tokens must be positive."));
    }
    if prompt_cannot_fit(state, &prompt) {
        return Err(Problem::new(StatusCode::BAD_REQUEST, "context_length_exceeded",
            prompt_bytes_error_message(state, &prompt)));
    }
    let prompt_tokens = state.tokenizer.encode(&prompt, state.tokenizer.add_bos_token())
        .map_err(|e| Problem::new(StatusCode::BAD_REQUEST, "tokenize_error", e.to_string()))?;
    let prompt_len = prompt_tokens.len();
    if prompt_len == 0 {
        return Err(Problem::new(StatusCode::BAD_REQUEST, "empty_prompt", "The prompt produced no tokens."));
    }
    if prompt_len >= state.ctx_size {
        return Err(Problem::new(StatusCode::BAD_REQUEST, "context_length_exceeded",
            format!("Prompt has {prompt_len} tokens. Leave space for a reply within --ctx-size={}.", state.ctx_size)));
    }
    let max_tokens = limit.unwrap_or(state.default_max_tokens).min(state.ctx_size - prompt_len);
    let (tx, rx) = unbounded_channel();
    dispatch_job(&state.backend, &state.metrics, InferenceJob {
        prompt_tokens,
        max_tokens,
        sampling,
        stop_sequences: stops,
        preserve_special_tags: chat,
        tx,
    }, state.max_queue).map_err(|err| match err {
        DispatchError::Full => Problem::new(StatusCode::TOO_MANY_REQUESTS, "rate_limit_exceeded",
            format!("Server queue full (--max-queue={}).", state.max_queue)),
        DispatchError::Unavailable(msg) =>
            Problem::new(StatusCode::SERVICE_UNAVAILABLE, "backend_unavailable", msg),
    })?;
    Ok(Submitted { rx, prompt_len })
}

const WORKER_CLOSED: &str = "Inference worker closed before the result was complete.";

/// What a streaming response does next.
enum StreamStep {
    Event(StreamEvent),
    TimedOut,
    /// The SSE receiver is gone, which is how a client disconnect shows up here.
    ClientGone,
}

/// Waits for the next engine event of a streaming response.
///
/// On `ClientGone` and `TimedOut` the caller must return. That drops `rx`, the worker
/// sees its sender closed, stops generating and frees the slot.
async fn next_stream_step(
    rx: &mut UnboundedReceiver<StreamEvent>,
    sse_tx: &UnboundedSender<Result<Event, Infallible>>,
    deadline: tokio::time::Instant,
) -> StreamStep {
    tokio::select! {
        biased;
        _ = sse_tx.closed() => StreamStep::ClientGone,
        next = tokio::time::timeout_at(deadline, rx.recv()) => match next {
            Ok(Some(ev)) => StreamStep::Event(ev),
            Ok(None) => StreamStep::Event(StreamEvent::Error(WORKER_CLOSED.into())),
            Err(_) => StreamStep::TimedOut,
        },
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum PromptParam {
    Single(String),
    Many(Vec<String>),
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct StreamOptions {
    pub include_usage: bool,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct ChatTemplateKwargs {
    pub enable_thinking: Option<bool>,
    pub preserve_thinking: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct ResponseFormat {
    #[serde(rename = "type")]
    pub kind: Option<String>,
    pub json_schema: Option<Value>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct OpenAiFunctionCallInput {
    pub name: String,
    pub arguments: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct OpenAiToolCallInput {
    pub id: Option<String>,
    pub function: OpenAiFunctionCallInput,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct OpenAiMessageInput {
    pub role: String,
    pub content: Option<Value>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Option<Vec<OpenAiToolCallInput>>,
    pub tool_call_id: Option<String>,
    pub name: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct OpenAiToolFunctionDef {
    pub name: String,
    pub description: Option<String>,
    pub parameters: Option<Value>,
    pub strict: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct OpenAiToolInput {
    #[serde(rename = "type")]
    pub kind: Option<String>,
    pub function: Option<OpenAiToolFunctionDef>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct ChatCompletionRequest {
    pub model: Option<String>,
    pub messages: Vec<OpenAiMessageInput>,
    pub logprobs: Option<bool>,
    pub top_logprobs: Option<usize>,
    pub tools: Option<Vec<OpenAiToolInput>>,
    pub tool_choice: Option<Value>,
    pub max_tokens: Option<usize>,
    pub max_completion_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub seed: Option<u64>,
    pub stop: Option<StopParam>,
    pub stream: Option<bool>,
    pub stream_options: Option<StreamOptions>,
    pub reasoning_effort: Option<String>,
    pub enable_thinking: Option<bool>,
    pub chat_template_kwargs: Option<ChatTemplateKwargs>,
    pub response_format: Option<ResponseFormat>,
    pub n: Option<usize>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct CompletionRequest {
    pub model: Option<String>,
    pub prompt: Option<PromptParam>,
    pub echo: Option<bool>,
    pub best_of: Option<usize>,
    pub suffix: Option<String>,
    pub logprobs: Option<usize>,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub seed: Option<u64>,
    pub stop: Option<StopParam>,
    pub stream: Option<bool>,
    pub stream_options: Option<StreamOptions>,
    pub n: Option<usize>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct AnthropicThinkingConfig {
    #[serde(rename = "type")]
    pub kind: Option<String>,
    pub budget_tokens: Option<usize>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct AnthropicToolDef {
    pub name: String,
    pub description: Option<String>,
    pub input_schema: Option<Value>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct AnthropicMessageInput {
    pub role: String,
    pub content: Value,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct AnthropicMessagesRequest {
    pub model: Option<String>,
    pub system: Option<Value>,
    pub messages: Vec<AnthropicMessageInput>,
    pub tools: Option<Vec<AnthropicToolDef>>,
    pub tool_choice: Option<Value>,
    pub thinking: Option<AnthropicThinkingConfig>,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub stop_sequences: Option<Vec<String>>,
    pub stream: Option<bool>,
}

fn extract_text_from_value(val: Option<&Value>) -> String {
    match val {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                if let Some(s) = p.as_str() {
                    out.push_str(s);
                } else if p.get("type").and_then(|v| v.as_str()) == Some("text")
                    || p.get("type").and_then(|v| v.as_str()) == Some("input_text")
                {
                    if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                        out.push_str(t);
                    }
                }
            }
            out
        }
        Some(other) => other.to_string(),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_sampling(
    temperature: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    min_p: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    repetition_penalty: Option<f32>,
    seed: Option<u64>,
    max_temperature: f32,
) -> Result<SamplingParams, Problem> {
    for (name, value, min, max) in [
        ("temperature", temperature, 0.0, max_temperature),
        ("top_p", top_p, 0.0, 1.0),
        ("min_p", min_p, 0.0, 1.0),
        ("presence_penalty", presence_penalty, -2.0, 2.0),
        ("frequency_penalty", frequency_penalty, -2.0, 2.0),
        ("repetition_penalty", repetition_penalty, 0.1, 10.0),
    ] {
        if value.is_some_and(|v| !(min..=max).contains(&v)) {
            return Err(Problem::field(name, "invalid_value", format!("{name} must be between {min} and {max}.")));
        }
    }
    Ok(SamplingParams {
        temperature: temperature.unwrap_or(0.0),
        top_k: top_k.unwrap_or(64),
        top_p: top_p.unwrap_or(0.95),
        min_p: min_p.unwrap_or(0.0),
        presence_penalty: presence_penalty.unwrap_or(0.0),
        frequency_penalty: frequency_penalty.unwrap_or(0.0),
        repetition_penalty: repetition_penalty.unwrap_or(1.0),
        seed: seed.unwrap_or(0x9E37_79B9_7F4A_7C15),
    })
}

fn format_for_arch(
    arch: ModelArch,
    messages: &[RichChatMessage],
    opts: &OpenAiChatFormatOptions,
) -> String {
    match arch {
        ModelArch::Qwen4 => format_qwen4_openai_chat(messages, opts),
        ModelArch::Gemma4 => format_gemma4_openai_chat(messages, opts),
        ModelArch::Inkling2 => {
            let simple: Vec<ChatMessage> = messages
                .iter()
                .map(|m| ChatMessage::new(m.role, m.content.clone()))
                .collect();
            let effort = match opts.reasoning_effort {
                ReasoningEffort::Off => 0.0,
                ReasoningEffort::Low => 0.3,
                ReasoningEffort::High => 0.7,
                ReasoningEffort::XHigh => 1.0,
            };
            format_inkling2_chat_with_effort(&simple, effort)
        }
        ModelArch::Glimmer => {
            let simple: Vec<ChatMessage> = messages
                .iter()
                .map(|m| ChatMessage::new(m.role, m.content.clone()))
                .collect();
            let strength = match opts.reasoning_effort {
                ReasoningEffort::Off | ReasoningEffort::Low => 8,
                ReasoningEffort::High => 256,
                ReasoningEffort::XHigh => 512,
            };
            loopy_gguf::format_glimmer_chat_with(
                &simple,
                loopy_gguf::ChatFormatOptions::default(),
                strength,
                Some(&crate::glimmer::utc_date_today()),
            )
        }
    }
}

fn openai_finish_reason(reason: StopReason, has_tools: bool) -> &'static str {
    if has_tools && reason != StopReason::Length {
        "tool_calls"
    } else {
        match reason {
            StopReason::Length => "length",
            StopReason::Eos | StopReason::Stop => "stop",
        }
    }
}

fn anthropic_stop_reason(
    reason: StopReason,
    has_tools: bool,
    has_stop_seq: bool,
) -> &'static str {
    if has_tools && reason != StopReason::Length {
        "tool_use"
    } else if has_stop_seq {
        "stop_sequence"
    } else {
        match reason {
            StopReason::Length => "max_tokens",
            StopReason::Eos | StopReason::Stop => "end_turn",
        }
    }
}

fn tool_schemas_map(tools: &[ChatToolDef]) -> HashMap<String, Value> {
    let mut map = HashMap::new();
    for t in tools {
        if let Some(ref params) = t.parameters {
            map.insert(t.name.clone(), params.clone());
        }
    }
    map
}

fn resolve_openai_tools_and_choice(
    tools_in: Option<Vec<OpenAiToolInput>>,
    tool_choice: Option<&Value>,
) -> (Vec<ChatToolDef>, Option<String>) {
    let choice_none = tool_choice
        .and_then(|v| v.as_str())
        .map(|s| s.eq_ignore_ascii_case("none"))
        .unwrap_or(false);
    if choice_none {
        return (Vec::new(), None);
    }

    let mut tools = Vec::new();
    if let Some(items) = tools_in {
        for item in items {
            let is_fn = item
                .kind
                .as_deref()
                .map(|k| k == "function")
                .unwrap_or(true);
            if !is_fn {
                continue;
            }
            if let Some(fn_def) = item.function {
                if !fn_def.name.is_empty() {
                    tools.push(ChatToolDef {
                        name: fn_def.name,
                        description: fn_def.description,
                        parameters: fn_def.parameters,
                        strict: fn_def.strict,
                    });
                }
            }
        }
    }

    let instruction = if tools.is_empty() {
        None
    } else {
        match tool_choice {
            Some(Value::String(s)) if s.eq_ignore_ascii_case("required") => Some(
                "You must invoke one of the declared tools using `<tool_call>` instead of answering directly."
                    .to_string(),
            ),
            Some(Value::Object(obj)) => obj
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
                .map(|name| {
                    format!(
                        "You must invoke the `{name}` tool using `<tool_call>` with JSON arguments matching its schema."
                    )
                }),
            _ => None,
        }
    };

    (tools, instruction)
}

fn resolve_response_format_instruction(rf: Option<&ResponseFormat>) -> Option<String> {
    let rf = rf?;
    match rf.kind.as_deref() {
        Some("json_object") => Some(
            "Respond with valid JSON only. Do not emit markdown code fences or prose around the JSON."
                .to_string(),
        ),
        Some("json_schema") => {
            if let Some(ref schema) = rf.json_schema {
                Some(format!(
                    "Respond with valid JSON conforming strictly to this JSON Schema (no markdown fences): {}",
                    serde_json::to_string(schema).unwrap_or_default()
                ))
            } else {
                Some("Respond with valid JSON only.".to_string())
            }
        }
        _ => None,
    }
}

fn resolve_reasoning_effort(
    state: &AppState,
    reasoning_effort: Option<&str>,
    enable_thinking: Option<bool>,
    kwargs: Option<&ChatTemplateKwargs>,
) -> ReasoningEffort {
    if let Some(raw) = reasoning_effort {
        if let Some(eff) = ReasoningEffort::from_str_opt(raw) {
            return eff;
        }
    }
    if let Some(flag) = enable_thinking.or_else(|| kwargs.and_then(|k| k.enable_thinking)) {
        return if flag {
            ReasoningEffort::Low
        } else {
            ReasoningEffort::Off
        };
    }
    state.default_reasoning_effort
}

fn with_telemetry_headers(
    mut resp: Response,
    ttft_ms: f64,
    decode_tok_s: f64,
) -> Response {
    if let Ok(v) = HeaderValue::from_str(&format!("{ttft_ms:.2}")) {
        resp.headers_mut().insert("x-loopy-ttft-ms", v);
    }
    if let Ok(v) = HeaderValue::from_str(&format!("{decode_tok_s:.2}")) {
        resp.headers_mut().insert("x-loopy-decode-tok-s", v);
    }
    resp
}

// ---------------------------------------------------------------------------
// POST /v1/chat/completions
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct OpenAiToolCallOut {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    function: OpenAiToolCallFnOut,
}

#[derive(Serialize)]
struct OpenAiToolCallFnOut {
    name: String,
    arguments: String,
}

fn to_openai_tool_call(tc: ParsedToolCall) -> OpenAiToolCallOut {
    OpenAiToolCallOut {
        id: tc.id,
        kind: "function",
        function: OpenAiToolCallFnOut {
            name: tc.name,
            arguments: tc.arguments_json,
        },
    }
}

pub async fn chat_completions(
    State(state): State<AppState>,
    body: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Response {
    let api = Api::OpenAi;
    let Json(req) = match body {
        Ok(req) => req,
        Err(rejection) => return api.rejected(rejection),
    };
    if let Some(ref id) = req.model {
        if let Err(problem) = validation::model(&state, id) {
            return api.error(problem);
        }
    }
    if req.n.unwrap_or(1) != 1 {
        return api.error(Problem::field("n", "unsupported_n", "Only n=1 is supported."));
    }
    if req.messages.is_empty() {
        return api.error(Problem::field("messages", "empty_messages", "messages cannot be empty."));
    }
    if let Err(problem) = validation::chat(&req, state.arch) {
        return api.error(problem);
    }
    let stops = req.stop.map(StopParam::into_vec).unwrap_or_default();
    if let Err(msg) = check_stop_sequences(&stops) {
        return api.error(Problem::field("stop", "invalid_stop", msg));
    }
    let sampling = match build_sampling(
        req.temperature,
        req.top_k,
        req.top_p,
        req.min_p,
        req.presence_penalty,
        req.frequency_penalty,
        req.repetition_penalty,
        req.seed,
        2.0,
    ) {
        Ok(params) => params,
        Err(problem) => return api.error(problem),
    };

    let effort = resolve_reasoning_effort(
        &state,
        req.reasoning_effort.as_deref(),
        req.enable_thinking,
        req.chat_template_kwargs.as_ref(),
    );
    let preserve_thinking = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|k| k.preserve_thinking)
        .unwrap_or(true);
    let (tools, tool_choice_instruction) =
        resolve_openai_tools_and_choice(req.tools, req.tool_choice.as_ref());
    let json_instruction = resolve_response_format_instruction(req.response_format.as_ref());

    let rich_messages: Vec<RichChatMessage> = req
        .messages
        .into_iter()
        .map(|m| RichChatMessage {
            role: ChatRole::from_str_lossy(&m.role),
            content: extract_text_from_value(m.content.as_ref()),
            reasoning_content: m.reasoning_content,
            tool_calls: m
                .tool_calls
                .unwrap_or_default()
                .into_iter()
                .map(|tc| ChatToolCall {
                    id: tc.id,
                    name: tc.function.name,
                    arguments: tc.function.arguments.unwrap_or_default(),
                })
                .collect(),
            tool_call_id: m.tool_call_id,
            name: m.name,
        })
        .collect();

    let tool_schemas = tool_schemas_map(&tools);
    let opts = OpenAiChatFormatOptions {
        add_generation_prompt: true,
        reasoning_effort: effort,
        preserve_thinking,
        tools,
        tool_choice_instruction,
        json_instruction,
    };
    let prompt_text = format_for_arch(state.arch, &rich_messages, &opts);
    let submitted = submit(&state, Generation {
        prompt: prompt_text,
        limit: req.max_completion_tokens.or(req.max_tokens),
        sampling,
        stops,
        chat: true,
    });
    let Submitted { rx, .. } = match submitted {
        Ok(job) => job,
        Err(problem) => return api.error(problem),
    };
    let req_model = req.model.unwrap_or_else(|| state.model_id.clone());
    let stream = req.stream.unwrap_or(false);
    let include_usage = req.stream_options.map(|s| s.include_usage).unwrap_or(false);
    let initially_thinking = state.arch == ModelArch::Qwen4 && effort.is_enabled();

    let req_seq = state.req_counter.fetch_add(1, Ordering::Relaxed);
    let completion_id = format!("chatcmpl-loopy-{req_seq}");
    let created = unix_timestamp();

    let timeout = Duration::from_secs(state.timeout_secs);
    let parser = AssistantOutputParser::new(initially_thinking, tool_schemas);

    if stream {
        let sse = stream_openai_chat_sse(
            rx,
            completion_id,
            created,
            req_model,
            include_usage,
            timeout,
            parser,
        );
        return sse.into_response();
    }

    collect_openai_chat_json(rx, completion_id, created, req_model, timeout, parser).await
}

async fn collect_openai_chat_json(
    mut rx: UnboundedReceiver<StreamEvent>,
    id: String,
    created: u64,
    model: String,
    timeout: Duration,
    mut parser: AssistantOutputParser,
) -> Response {
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls: Vec<OpenAiToolCallOut> = Vec::new();
    let prompt_tokens;
    let completion_tokens;
    let finish_reason;
    let ttft_ms;
    let decode_tok_s;

    let deadline = tokio::time::Instant::now() + timeout;

    loop {
        let ev = match tokio::time::timeout_at(deadline, rx.recv()).await {
            Ok(Some(ev)) => ev,
            Ok(None) => StreamEvent::Error(WORKER_CLOSED.into()),
            Err(_) => {
                return openai_error(
                    StatusCode::GATEWAY_TIMEOUT,
                    "timeout_error",
                    "request_timeout",
                    "Inference request timed out.",
                );
            }
        };

        match ev {
            StreamEvent::Delta(piece) => {
                for pe in parser.push(&piece) {
                    match pe {
                        ParsedEvent::ReasoningDelta(s) => reasoning.push_str(&s),
                        ParsedEvent::ContentDelta(s) => content.push_str(&s),
                        ParsedEvent::ToolCall(tc) => tool_calls.push(to_openai_tool_call(tc)),
                    }
                }
            }
            StreamEvent::Done {
                finish_reason: fr,
                prompt_tokens: pt,
                completion_tokens: ct,
                ttft_ms: t,
                decode_tok_s: d,
                stop_sequence: _,
            } => {
                for pe in parser.finish() {
                    match pe {
                        ParsedEvent::ReasoningDelta(s) => reasoning.push_str(&s),
                        ParsedEvent::ContentDelta(s) => content.push_str(&s),
                        ParsedEvent::ToolCall(tc) => tool_calls.push(to_openai_tool_call(tc)),
                    }
                }
                finish_reason = fr;
                prompt_tokens = pt;
                completion_tokens = ct;
                ttft_ms = t;
                decode_tok_s = d;
                break;
            }
            StreamEvent::Error(e) => {
                return openai_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    "engine_error",
                    e,
                );
            }
        }
    }

    let reason_str = openai_finish_reason(finish_reason, !tool_calls.is_empty());
    let content_val: Value = if content.is_empty() && !tool_calls.is_empty() {
        Value::Null
    } else {
        Value::String(content)
    };

    let mut msg = serde_json::Map::new();
    msg.insert("role".to_string(), json!("assistant"));
    msg.insert("content".to_string(), content_val);
    if !reasoning.is_empty() {
        msg.insert("reasoning_content".to_string(), json!(reasoning));
    }
    if !tool_calls.is_empty() {
        msg.insert(
            "tool_calls".to_string(),
            serde_json::to_value(&tool_calls).unwrap_or(Value::Null),
        );
    }

    let payload = json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": Value::Object(msg),
            "finish_reason": reason_str,
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
    });

    with_telemetry_headers((StatusCode::OK, Json(payload)).into_response(), ttft_ms, decode_tok_s)
}

fn stream_openai_chat_sse(
    mut rx: UnboundedReceiver<StreamEvent>,
    id: String,
    created: u64,
    model: String,
    include_usage: bool,
    timeout: Duration,
    mut parser: AssistantOutputParser,
) -> Response {
    let (sse_tx, sse_rx) = unbounded_channel::<Result<Event, Infallible>>();

    tokio::spawn(async move {
        let send_json = |mut v: Value| {
            if include_usage && v.get("choices").is_some() && v.get("usage").is_none() {
                v["usage"] = Value::Null;
            }
            let _ = sse_tx.send(Ok(Event::default().data(v.to_string())));
        };

        send_json(json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": { "role": "assistant" },
                "finish_reason": null,
            }]
        }));

        let mut tool_idx = 0usize;
        let emit_events = |events: Vec<ParsedEvent>, tool_idx: &mut usize| {
            for ev in events {
                let delta = match ev {
                    ParsedEvent::ReasoningDelta(s) => json!({ "reasoning_content": s }),
                    ParsedEvent::ContentDelta(s) => json!({ "content": s }),
                    ParsedEvent::ToolCall(tc) => {
                        let idx = *tool_idx;
                        *tool_idx += 1;
                        json!({
                            "tool_calls": [{
                                "index": idx,
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": tc.arguments_json,
                                }
                            }]
                        })
                    }
                };
                send_json(json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": delta,
                        "finish_reason": null,
                    }]
                }));
            }
        };

        let finish_reason;
        let prompt_tokens;
        let completion_tokens;
        let deadline = tokio::time::Instant::now() + timeout;

        loop {
            let ev = match next_stream_step(&mut rx, &sse_tx, deadline).await {
                StreamStep::Event(ev) => ev,
                StreamStep::ClientGone => return,
                StreamStep::TimedOut => {
                    send_json(json!({
                        "error": {
                            "message": "Inference request timed out.",
                            "type": "timeout_error",
                            "code": "request_timeout",
                        }
                    }));
                    let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                    return;
                }
            };

            match ev {
                StreamEvent::Delta(piece) => {
                    emit_events(parser.push(&piece), &mut tool_idx);
                }
                StreamEvent::Done {
                    finish_reason: fr,
                    prompt_tokens: pt,
                    completion_tokens: ct,
                    ttft_ms: _,
                    decode_tok_s: _,
                    stop_sequence: _,
                } => {
                    emit_events(parser.finish(), &mut tool_idx);
                    finish_reason = fr;
                    prompt_tokens = pt;
                    completion_tokens = ct;
                    break;
                }
                StreamEvent::Error(e) => {
                    send_json(json!({
                        "error": {
                            "message": e,
                            "type": "server_error",
                            "code": "engine_error",
                        }
                    }));
                    let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                    return;
                }
            }
        }


        let reason_str = openai_finish_reason(finish_reason, tool_idx > 0);
        send_json(json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": reason_str,
            }]
        }));

        if include_usage {
            send_json(json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                }
            }));
        }

        let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
    });

    Sse::new(UnboundedReceiverStream::new(sse_rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

// ---------------------------------------------------------------------------
// POST /v1/completions
// ---------------------------------------------------------------------------

fn stream_completions_sse(
    mut rx: UnboundedReceiver<StreamEvent>,
    id: String,
    created: u64,
    model: String,
    include_usage: bool,
    timeout: Duration,
) -> Response {
    let (sse_tx, sse_rx) = unbounded_channel::<Result<Event, Infallible>>();
    tokio::spawn(async move {
        let send_json = |mut v: Value| {
            if include_usage && v.get("choices").is_some() && v.get("usage").is_none() {
                v["usage"] = Value::Null;
            }
            let _ = sse_tx.send(Ok(Event::default().data(v.to_string())));
        };
        let deadline = tokio::time::Instant::now() + timeout;
        let prompt_tokens;
        let completion_tokens;
        let finish_reason;

        loop {
            let ev = match next_stream_step(&mut rx, &sse_tx, deadline).await {
                StreamStep::Event(ev) => ev,
                StreamStep::ClientGone => return,
                StreamStep::TimedOut => {
                    send_json(json!({ "error": { "message": "Inference request timed out.", "type": "timeout_error", "code": "request_timeout" } }));
                    let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                    return;
                }
            };
            match ev {
                StreamEvent::Delta(piece) => {
                    send_json(json!({
                        "id": id,
                        "object": "text_completion",
                        "created": created,
                        "model": model,
                        "choices": [{ "text": piece, "index": 0, "finish_reason": null }]
                    }));
                }
                StreamEvent::Done {
                    finish_reason: fr,
                    prompt_tokens: pt,
                    completion_tokens: ct,
                    ..
                } => {
                    finish_reason = fr;
                    prompt_tokens = pt;
                    completion_tokens = ct;
                    break;
                }
                StreamEvent::Error(e) => {
                    send_json(json!({ "error": { "message": e, "type": "server_error", "code": "engine_error" } }));
                    let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                    return;
                }
            }
        }

        let reason_str = openai_finish_reason(finish_reason, false);
        send_json(json!({
            "id": id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{ "text": "", "index": 0, "finish_reason": reason_str }]
        }));
        if include_usage {
            send_json(json!({
                "id": id,
                "object": "text_completion",
                "created": created,
                "model": model,
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                }
            }));
        }
        let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
    });
    Sse::new(UnboundedReceiverStream::new(sse_rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

pub async fn completions(
    State(state): State<AppState>,
    body: Result<Json<CompletionRequest>, JsonRejection>,
) -> Response {
    let api = Api::OpenAi;
    let Json(req) = match body {
        Ok(req) => req,
        Err(rejection) => return api.rejected(rejection),
    };
    if let Some(ref id) = req.model {
        if let Err(problem) = validation::model(&state, id) {
            return api.error(problem);
        }
    }
    if req.n.unwrap_or(1) != 1 {
        return api.error(Problem::field("n", "unsupported_n", "Only n=1 is supported."));
    }
    for (param, requested) in [
        ("echo", req.echo == Some(true)),
        ("best_of", req.best_of.is_some_and(|n| n != 1)),
        ("suffix", req.suffix.as_ref().is_some_and(|s| !s.is_empty())),
        ("logprobs", req.logprobs.is_some()),
    ] {
        if requested {
            return api.error(Problem::field(param, "unsupported_parameter",
                format!("This endpoint does not support the requested {param} setting.")));
        }
    }
    let raw_prompt = match req.prompt {
        Some(PromptParam::Single(s)) => s,
        Some(PromptParam::Many(mut v)) if v.len() == 1 => v.remove(0),
        Some(PromptParam::Many(v)) if v.len() > 1 => {
            return api.error(Problem::field("prompt", "unsupported_batch", "Send one prompt per request."));
        }
        _ => return api.error(Problem::field("prompt", "missing_prompt", "Send a non-empty prompt.")),
    };
    if raw_prompt.is_empty() {
        return api.error(Problem::field("prompt", "empty_prompt", "prompt cannot be empty."));
    }
    let stops = req.stop.map(StopParam::into_vec).unwrap_or_default();
    if let Err(msg) = check_stop_sequences(&stops) {
        return api.error(Problem::field("stop", "invalid_stop", msg));
    }
    let sampling = match build_sampling(
        req.temperature,
        req.top_k,
        req.top_p,
        req.min_p,
        req.presence_penalty,
        req.frequency_penalty,
        req.repetition_penalty,
        req.seed,
        2.0,
    ) {
        Ok(params) => params,
        Err(problem) => return api.error(problem),
    };

    let submitted = submit(&state, Generation {
        prompt: raw_prompt,
        limit: req.max_tokens,
        sampling,
        stops,
        chat: false,
    });
    let Submitted { mut rx, .. } = match submitted {
        Ok(job) => job,
        Err(problem) => return api.error(problem),
    };
    let req_model = req.model.unwrap_or_else(|| state.model_id.clone());
    let stream = req.stream.unwrap_or(false);
    let include_usage = req.stream_options.map(|s| s.include_usage).unwrap_or(false);

    let req_seq = state.req_counter.fetch_add(1, Ordering::Relaxed);
    let id = format!("cmpl-loopy-{req_seq}");
    let created = unix_timestamp();

    let timeout = Duration::from_secs(state.timeout_secs);

    if stream {
        return stream_completions_sse(rx, id, created, req_model, include_usage, timeout);
    }

    let deadline = tokio::time::Instant::now() + timeout;
    let mut text = String::new();
    let prompt_tokens;
    let completion_tokens;
    let finish_reason;
    let ttft_ms;
    let decode_tok_s;

    loop {
        let ev = match tokio::time::timeout_at(deadline, rx.recv()).await {
            Ok(Some(ev)) => ev,
            Ok(None) => StreamEvent::Error(WORKER_CLOSED.into()),
            Err(_) => {
                return openai_error(
                    StatusCode::GATEWAY_TIMEOUT,
                    "timeout_error",
                    "request_timeout",
                    "Inference request timed out.",
                );
            }
        };
        match ev {
            StreamEvent::Delta(piece) => text.push_str(&piece),
            StreamEvent::Done {
                finish_reason: fr,
                prompt_tokens: pt,
                completion_tokens: ct,
                ttft_ms: t,
                decode_tok_s: d,
                ..
            } => {
                finish_reason = fr;
                prompt_tokens = pt;
                completion_tokens = ct;
                ttft_ms = t;
                decode_tok_s = d;
                break;
            }
            StreamEvent::Error(e) => {
                return openai_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    "engine_error",
                    e,
                );
            }
        }
    }

    let payload = json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": req_model,
        "choices": [{
            "text": text,
            "index": 0,
            "finish_reason": openai_finish_reason(finish_reason, false),
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
    });
    with_telemetry_headers((StatusCode::OK, Json(payload)).into_response(), ttft_ms, decode_tok_s)
}

// ---------------------------------------------------------------------------
// POST /v1/messages (Anthropic Messages API)
// ---------------------------------------------------------------------------

fn convert_anthropic_messages(
    system: Option<&Value>,
    messages: Vec<AnthropicMessageInput>,
) -> Vec<RichChatMessage> {
    let mut out = Vec::new();
    let sys_text = extract_text_from_value(system);
    if !sys_text.trim().is_empty() {
        out.push(RichChatMessage::simple(ChatRole::System, sys_text));
    }

    for msg in messages {
        let role = ChatRole::from_str_lossy(&msg.role);
        match msg.content {
            Value::String(s) => out.push(RichChatMessage::simple(role, s)),
            Value::Array(blocks) => {
                if role == ChatRole::User {
                    let mut text_parts = Vec::new();
                    let mut tool_results = Vec::new();
                    for blk in blocks {
                        match blk.get("type").and_then(|v| v.as_str()) {
                            Some("tool_result") => {
                                let id = blk
                                    .get("tool_use_id")
                                    .and_then(|v| v.as_str())
                                    .map(|s| s.to_string());
                                let content = extract_text_from_value(blk.get("content"));
                                tool_results.push(RichChatMessage {
                                    role: ChatRole::Tool,
                                    content,
                                    reasoning_content: None,
                                    tool_calls: Vec::new(),
                                    tool_call_id: id,
                                    name: None,
                                });
                            }
                            _ => {
                                if let Some(t) = blk.get("text").and_then(|v| v.as_str()) {
                                    text_parts.push(t.to_string());
                                }
                            }
                        }
                    }
                    out.extend(tool_results);
                    let joined = text_parts.join("\n");
                    if !joined.is_empty() {
                        out.push(RichChatMessage::simple(ChatRole::User, joined));
                    }
                } else {
                    let mut text_parts = Vec::new();
                    let mut thinking_parts = Vec::new();
                    let mut tool_calls = Vec::new();
                    for blk in blocks {
                        match blk.get("type").and_then(|v| v.as_str()) {
                            Some("thinking") => {
                                if let Some(t) = blk.get("thinking").and_then(|v| v.as_str()) {
                                    thinking_parts.push(t.to_string());
                                }
                            }
                            Some("tool_use") => {
                                let name = blk
                                    .get("name")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("")
                                    .to_string();
                                let id = blk
                                    .get("id")
                                    .and_then(|v| v.as_str())
                                    .map(|s| s.to_string());
                                let input = blk.get("input").cloned().unwrap_or_else(|| json!({}));
                                let arguments = serde_json::to_string(&input).unwrap_or_else(|_| "{}".to_string());
                                tool_calls.push(ChatToolCall { id, name, arguments });
                            }
                            _ => {
                                if let Some(t) = blk.get("text").and_then(|v| v.as_str()) {
                                    text_parts.push(t.to_string());
                                }
                            }
                        }
                    }
                    let reasoning = (!thinking_parts.is_empty()).then(|| thinking_parts.join("\n"));
                    out.push(RichChatMessage {
                        role,
                        content: text_parts.join(""),
                        reasoning_content: reasoning,
                        tool_calls,
                        tool_call_id: None,
                        name: None,
                    });
                }
            }
            other => out.push(RichChatMessage::simple(role, other.to_string())),
        }
    }
    out
}

pub async fn anthropic_messages(
    State(state): State<AppState>,
    Extension(RequestId(request_id)): Extension<RequestId>,
    body: Result<Json<AnthropicMessagesRequest>, JsonRejection>,
) -> Response {
    let api = Api::Messages(&request_id);
    let Json(req) = match body {
        Ok(req) => req,
        Err(rejection) => return api.rejected(rejection),
    };
    if let Some(ref id) = req.model {
        if let Err(problem) = validation::model(&state, id) {
            return api.error(problem);
        }
    }
    if req.messages.is_empty() {
        return api.error(Problem::field("messages", "empty_messages", "messages cannot be empty."));
    }
    if let Err(problem) = validation::messages(&req, state.arch) {
        return api.error(problem);
    }
    let stops = req.stop_sequences.unwrap_or_default();
    if let Err(msg) = check_stop_sequences(&stops) {
        return api.error(Problem::field("stop_sequences", "invalid_stop", msg));
    }
    let sampling = match build_sampling(
        req.temperature,
        req.top_k,
        req.top_p,
        None,
        None,
        None,
        None,
        None,
        1.0,
    ) {
        Ok(params) => params,
        Err(problem) => return api.error(problem),
    };

    let effort = match req
        .thinking
        .as_ref()
        .and_then(|t| t.kind.as_deref())
    {
        Some("enabled") => ReasoningEffort::High,
        Some("disabled") => ReasoningEffort::Off,
        _ => state.default_reasoning_effort,
    };

    let choice_none = req
        .tool_choice
        .as_ref()
        .and_then(|v| v.get("type").and_then(|t| t.as_str()))
        .map(|s| s == "none")
        .unwrap_or(false);
    let mut tools = Vec::new();
    if !choice_none {
        if let Some(items) = req.tools {
            for t in items {
                if !t.name.is_empty() {
                    tools.push(ChatToolDef {
                        name: t.name,
                        description: t.description,
                        parameters: t.input_schema,
                        strict: None,
                    });
                }
            }
        }
    }
    let tool_choice_instruction = if tools.is_empty() {
        None
    } else {
        match req
            .tool_choice
            .as_ref()
            .and_then(|v| v.get("type").and_then(|t| t.as_str()))
        {
            Some("any") => Some(
                "You must invoke one of the declared tools using `<tool_call>`.".to_string(),
            ),
            Some("tool") => req
                .tool_choice
                .as_ref()
                .and_then(|v| v.get("name").and_then(|n| n.as_str()))
                .map(|name| format!("You must invoke the `{name}` tool using `<tool_call>`.")),
            _ => None,
        }
    };

    let rich_messages = convert_anthropic_messages(req.system.as_ref(), req.messages);
    let tool_schemas = tool_schemas_map(&tools);
    let opts = OpenAiChatFormatOptions {
        add_generation_prompt: true,
        reasoning_effort: effort,
        preserve_thinking: true,
        tools,
        tool_choice_instruction,
        json_instruction: None,
    };
    let prompt_text = format_for_arch(state.arch, &rich_messages, &opts);
    let submitted = submit(&state, Generation {
        prompt: prompt_text,
        limit: req.max_tokens,
        sampling,
        stops,
        chat: true,
    });
    let Submitted { rx, prompt_len } = match submitted {
        Ok(job) => job,
        Err(problem) => return api.error(problem),
    };
    let req_model = req.model.unwrap_or_else(|| state.model_id.clone());
    let stream = req.stream.unwrap_or(false);
    let initially_thinking = state.arch == ModelArch::Qwen4 && effort.is_enabled();

    let req_seq = state.req_counter.fetch_add(1, Ordering::Relaxed);
    let msg_id = format!("msg_loopy_{req_seq}");

    let timeout = Duration::from_secs(state.timeout_secs);
    let parser = AssistantOutputParser::new(initially_thinking, tool_schemas);

    if stream {
        return stream_anthropic_sse(rx, msg_id, req_model, timeout, parser, prompt_len).into_response();
    }

    collect_anthropic_json(rx, msg_id, req_model, timeout, parser, &request_id).await
}

async fn collect_anthropic_json(
    mut rx: UnboundedReceiver<StreamEvent>,
    id: String,
    model: String,
    timeout: Duration,
    mut parser: AssistantOutputParser,
    request_id: &str,
) -> Response {
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls: Vec<ParsedToolCall> = Vec::new();
    let prompt_tokens;
    let completion_tokens;
    let finish_reason;
    let stop_sequence;
    let ttft_ms;
    let decode_tok_s;

    let deadline = tokio::time::Instant::now() + timeout;

    loop {
        let ev = match tokio::time::timeout_at(deadline, rx.recv()).await {
            Ok(Some(ev)) => ev,
            Ok(None) => StreamEvent::Error(WORKER_CLOSED.into()),
            Err(_) => {
                return anthropic_error(
                    request_id,
                    StatusCode::GATEWAY_TIMEOUT,
                    "api_error",
                    "Inference request timed out.",
                );
            }
        };
        match ev {
            StreamEvent::Delta(piece) => {
                for pe in parser.push(&piece) {
                    match pe {
                        ParsedEvent::ReasoningDelta(s) => reasoning.push_str(&s),
                        ParsedEvent::ContentDelta(s) => content.push_str(&s),
                        ParsedEvent::ToolCall(tc) => tool_calls.push(tc),
                    }
                }
            }
            StreamEvent::Done {
                finish_reason: fr,
                prompt_tokens: pt,
                completion_tokens: ct,
                ttft_ms: t,
                decode_tok_s: d,
                stop_sequence: ss,
            } => {
                for pe in parser.finish() {
                    match pe {
                        ParsedEvent::ReasoningDelta(s) => reasoning.push_str(&s),
                        ParsedEvent::ContentDelta(s) => content.push_str(&s),
                        ParsedEvent::ToolCall(tc) => tool_calls.push(tc),
                    }
                }
                finish_reason = fr;
                prompt_tokens = pt;
                completion_tokens = ct;
                ttft_ms = t;
                decode_tok_s = d;
                stop_sequence = ss;
                break;
            }
            StreamEvent::Error(e) => {
                return anthropic_error(request_id, StatusCode::INTERNAL_SERVER_ERROR, "api_error", e);
            }
        }
    }

    let mut blocks = Vec::new();
    if !reasoning.is_empty() {
        blocks.push(json!({ "type": "thinking", "thinking": reasoning }));
    }
    if !content.is_empty() || tool_calls.is_empty() {
        blocks.push(json!({ "type": "text", "text": content }));
    }
    for tc in &tool_calls {
        let input: Value = serde_json::from_str(&tc.arguments_json).unwrap_or_else(|_| json!({}));
        blocks.push(json!({
            "type": "tool_use",
            "id": tc.id,
            "name": tc.name,
            "input": input,
        }));
    }

    let stop_reason =
        anthropic_stop_reason(finish_reason, !tool_calls.is_empty(), stop_sequence.is_some());
    let payload = json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": stop_sequence,
        "usage": {
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
        }
    });
    with_telemetry_headers((StatusCode::OK, Json(payload)).into_response(), ttft_ms, decode_tok_s)
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum OpenAnthropicBlock {
    Thinking,
    Text,
}

fn stream_anthropic_sse(
    mut rx: UnboundedReceiver<StreamEvent>,
    id: String,
    model: String,
    timeout: Duration,
    mut parser: AssistantOutputParser,
    prompt_len: usize,
) -> Response {
    let (sse_tx, sse_rx) = unbounded_channel::<Result<Event, Infallible>>();

    tokio::spawn(async move {
        let send_ev = |name: &str, data: Value| {
            let _ = sse_tx.send(Ok(Event::default().event(name).data(data.to_string())));
        };

        send_ev(
            "message_start",
            json!({
                "type": "message_start",
                "message": {
                    "id": id,
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": null,
                    "stop_sequence": null,
                    "usage": { "input_tokens": prompt_len, "output_tokens": 0 }
                }
            }),
        );

        let mut next_index = 0usize;
        let mut open_block: Option<(usize, OpenAnthropicBlock)> = None;
        let mut emitted_tool_calls = false;

        let close_open = |open: &mut Option<(usize, OpenAnthropicBlock)>| {
            if let Some((idx, _)) = open.take() {
                send_ev(
                    "content_block_stop",
                    json!({ "type": "content_block_stop", "index": idx }),
                );
            }
        };

        let mut emit_parsed = |events: Vec<ParsedEvent>| {
            for pe in events {
                match pe {
                    ParsedEvent::ReasoningDelta(s) => {
                        if open_block.map(|(_, k)| k) != Some(OpenAnthropicBlock::Thinking) {
                            close_open(&mut open_block);
                            let idx = next_index;
                            next_index += 1;
                            send_ev(
                                "content_block_start",
                                json!({
                                    "type": "content_block_start",
                                    "index": idx,
                                    "content_block": { "type": "thinking", "thinking": "" }
                                }),
                            );
                            open_block = Some((idx, OpenAnthropicBlock::Thinking));
                        }
                        let idx = open_block.unwrap().0;
                        send_ev(
                            "content_block_delta",
                            json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": { "type": "thinking_delta", "thinking": s }
                            }),
                        );
                    }
                    ParsedEvent::ContentDelta(s) => {
                        if open_block.map(|(_, k)| k) != Some(OpenAnthropicBlock::Text) {
                            close_open(&mut open_block);
                            let idx = next_index;
                            next_index += 1;
                            send_ev(
                                "content_block_start",
                                json!({
                                    "type": "content_block_start",
                                    "index": idx,
                                    "content_block": { "type": "text", "text": "" }
                                }),
                            );
                            open_block = Some((idx, OpenAnthropicBlock::Text));
                        }
                        let idx = open_block.unwrap().0;
                        send_ev(
                            "content_block_delta",
                            json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": { "type": "text_delta", "text": s }
                            }),
                        );
                    }
                    ParsedEvent::ToolCall(tc) => {
                        close_open(&mut open_block);
                        emitted_tool_calls = true;
                        let idx = next_index;
                        next_index += 1;
                        send_ev(
                            "content_block_start",
                            json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": tc.id,
                                    "name": tc.name,
                                    "input": {}
                                }
                            }),
                        );
                        send_ev(
                            "content_block_delta",
                            json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": {
                                    "type": "input_json_delta",
                                    "partial_json": tc.arguments_json
                                }
                            }),
                        );
                        send_ev(
                            "content_block_stop",
                            json!({ "type": "content_block_stop", "index": idx }),
                        );
                    }
                }
            }
        };

        let finish_reason;
        let completion_tokens;
        let stop_sequence;
        let deadline = tokio::time::Instant::now() + timeout;

        loop {
            let ev = match next_stream_step(&mut rx, &sse_tx, deadline).await {
                StreamStep::Event(ev) => ev,
                StreamStep::ClientGone => return,
                StreamStep::TimedOut => {
                    close_open(&mut open_block);
                    send_ev(
                        "error",
                        json!({
                            "type": "error",
                            "error": { "type": "api_error", "message": "Inference request timed out." }
                        }),
                    );
                    return;
                }
            };
            match ev {
                StreamEvent::Delta(piece) => emit_parsed(parser.push(&piece)),
                StreamEvent::Done {
                    finish_reason: fr,
                    completion_tokens: ct,
                    stop_sequence: ss,
                    ..
                } => {
                    emit_parsed(parser.finish());
                    finish_reason = fr;
                    completion_tokens = ct;
                    stop_sequence = ss;
                    break;
                }
                StreamEvent::Error(e) => {
                    close_open(&mut open_block);
                    send_ev(
                        "error",
                        json!({
                            "type": "error",
                            "error": { "type": "api_error", "message": e }
                        }),
                    );
                    return;
                }
            }
        }

        close_open(&mut open_block);

        if next_index == 0 {
            send_ev(
                "content_block_start",
                json!({
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": { "type": "text", "text": "" }
                }),
            );
            send_ev(
                "content_block_stop",
                json!({ "type": "content_block_stop", "index": 0 }),
            );
        }

        let stop_reason =
            anthropic_stop_reason(finish_reason, emitted_tool_calls, stop_sequence.is_some());
        send_ev(
            "message_delta",
            json!({
                "type": "message_delta",
                "delta": {
                    "stop_reason": stop_reason,
                    "stop_sequence": stop_sequence,
                },
                "usage": { "output_tokens": completion_tokens }
            }),
        );
        send_ev("message_stop", json!({ "type": "message_stop" }));
    });

    Sse::new(UnboundedReceiverStream::new(sse_rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::sync::mpsc::UnboundedSender;

    type Job = (UnboundedSender<StreamEvent>, Response);

    fn parser() -> AssistantOutputParser {
        AssistantOutputParser::new(false, HashMap::new())
    }

    /// One streaming response of each kind, with the sender the worker would hold.
    fn streaming_responses(timeout: Duration) -> Vec<(&'static str, Job)> {
        let (chat_tx, chat_rx) = unbounded_channel();
        let chat = stream_openai_chat_sse(
            chat_rx,
            "chatcmpl-1".into(),
            0,
            "m".into(),
            true,
            timeout,
            parser(),
        );
        let (cmpl_tx, cmpl_rx) = unbounded_channel();
        let cmpl = stream_completions_sse(cmpl_rx, "cmpl-1".into(), 0, "m".into(), true, timeout);
        let (ant_tx, ant_rx) = unbounded_channel();
        let ant = stream_anthropic_sse(ant_rx, "msg_1".into(), "m".into(), timeout, parser(), 3);
        vec![
            ("chat", (chat_tx, chat)),
            ("completions", (cmpl_tx, cmpl)),
            ("anthropic", (ant_tx, ant)),
        ]
    }

    fn done_event() -> StreamEvent {
        StreamEvent::Done {
            finish_reason: StopReason::Stop,
            prompt_tokens: 3,
            completion_tokens: 2,
            ttft_ms: 1.0,
            decode_tok_s: 1.0,
            stop_sequence: None,
        }
    }

    /// The worker checks `tx.is_closed()` to decide whether to keep generating. This waits
    /// for that to turn true.
    async fn assert_job_cancelled(name: &str, tx: &UnboundedSender<StreamEvent>) {
        let closed = tokio::time::timeout(Duration::from_secs(5), tx.closed()).await;
        assert!(closed.is_ok(), "{name}: the job was not cancelled");
        assert!(tx.is_closed(), "{name}");
    }

    #[tokio::test]
    async fn dropped_stream_cancels_the_job_while_idle() {
        // The request timeout is far away, so only the disconnect can end the job.
        for (name, (tx, resp)) in streaming_responses(Duration::from_secs(3600)) {
            tokio::task::yield_now().await;
            assert!(!tx.is_closed(), "{name}: cancelled before the client left");
            // No event is in flight. The client goes away during prefill.
            drop(resp);
            assert_job_cancelled(name, &tx).await;
        }
    }

    #[tokio::test]
    async fn dropped_stream_cancels_the_job_mid_generation() {
        for (name, (tx, resp)) in streaming_responses(Duration::from_secs(3600)) {
            tx.send(StreamEvent::Delta("hello".into())).unwrap();
            tokio::task::yield_now().await;
            assert!(!tx.is_closed(), "{name}: cancelled before the client left");
            drop(resp);
            // More tokens arrive after the client is gone.
            let _ = tx.send(StreamEvent::Delta(" world".into()));
            assert_job_cancelled(name, &tx).await;
        }
    }

    #[tokio::test]
    async fn timed_out_stream_cancels_the_job() {
        for (name, (tx, resp)) in streaming_responses(Duration::from_millis(50)) {
            assert_job_cancelled(name, &tx).await;
            let body = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
            let text = String::from_utf8_lossy(&body);
            assert!(text.contains("timed out"), "{name}: {text}");
        }
    }

    #[tokio::test]
    async fn interrupted_workers_never_report_success() {
        for (name, (tx, resp)) in streaming_responses(Duration::from_secs(2)) {
            tx.send(StreamEvent::Delta("partial".into())).unwrap();
            drop(tx);
            let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
            let text = String::from_utf8_lossy(&bytes);
            assert!(text.contains(WORKER_CLOSED), "{name}: {text}");
            assert!(!text.contains("message_stop") && !text.contains(r#""finish_reason":"stop""#));
        }
        let (tx, rx) = unbounded_channel();
        drop(tx);
        let resp = collect_openai_chat_json(rx, "id".into(), 0, "model".into(),
            Duration::from_secs(2), parser()).await;
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let (tx, rx) = unbounded_channel();
        drop(tx);
        let resp = collect_anthropic_json(rx, "id".into(), "model".into(),
            Duration::from_secs(2), parser(), "req").await;
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    }

    #[tokio::test]
    async fn stream_usage_matches_the_protocol() {
        for (name, (tx, resp)) in streaming_responses(Duration::from_secs(2)) {
            tx.send(StreamEvent::Delta("hi".into())).unwrap();
            tx.send(done_event()).unwrap();
            let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
            let text = String::from_utf8_lossy(&bytes);
            let frames: Vec<Value> = text.lines()
                .filter_map(|l| l.strip_prefix("data: "))
                .filter(|s| *s != "[DONE]")
                .map(|s| serde_json::from_str(s).unwrap()).collect();
            if name == "anthropic" {
                assert_eq!(frames[0]["message"]["usage"]["input_tokens"], 3);
                assert_eq!(frames[frames.len()-2]["usage"]["output_tokens"], 2);
                assert_eq!(frames.last().unwrap()["type"], "message_stop");
            } else {
                let (usage, rest) = frames.split_last().unwrap();
                assert!(rest.iter().all(|frame| frame.get("usage") == Some(&Value::Null)));
                assert_eq!(rest.last().unwrap()["choices"][0]["finish_reason"], "stop");
                assert_eq!(usage["choices"], json!([]));
                assert_eq!(usage["usage"]["total_tokens"], 5);
                assert!(text.trim_end().ends_with("data: [DONE]"));
            }
        }
    }

    #[tokio::test]
    async fn stream_with_a_live_client_runs_to_the_end() {
        for (name, (tx, resp)) in streaming_responses(Duration::from_secs(3600)) {
            tx.send(StreamEvent::Delta("hello".into())).unwrap();
            tx.send(StreamEvent::Delta(" world".into())).unwrap();
            tx.send(done_event()).unwrap();
            let body = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
            let text = String::from_utf8_lossy(&body);
            assert!(text.contains("hello") && text.contains(" world"), "{name}: {text}");
            let end = if name == "anthropic" { "message_stop" } else { "[DONE]" };
            assert!(text.contains(end), "{name}: {text}");
        }
    }

    #[tokio::test]
    async fn closing_the_tcp_connection_cancels_the_job() {
        use axum::routing::get;

        // Each request hands the test the sender a worker would hold.
        let (job_tx, mut job_rx) = unbounded_channel::<UnboundedSender<StreamEvent>>();
        let app = axum::Router::new().route(
            "/stream",
            get(move || {
                let job_tx = job_tx.clone();
                async move {
                    let (tx, rx) = unbounded_channel();
                    tx.send(StreamEvent::Delta("first".into())).unwrap();
                    job_tx.send(tx).unwrap();
                    stream_openai_chat_sse(
                        rx,
                        "chatcmpl-1".into(),
                        0,
                        "m".into(),
                        false,
                        Duration::from_secs(3600),
                        parser(),
                    )
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        stream
            .write_all(b"GET /stream HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .await
            .unwrap();
        // Read until the first token arrives, so the response is streaming.
        let mut seen = String::new();
        let mut buf = [0u8; 1024];
        while !seen.contains("first") {
            let n = tokio::time::timeout(Duration::from_secs(5), stream.read(&mut buf))
                .await
                .expect("no data from the server")
                .unwrap();
            assert!(n > 0, "server closed the stream early: {seen}");
            seen.push_str(&String::from_utf8_lossy(&buf[..n]));
        }
        let tx = job_rx.recv().await.unwrap();
        assert!(!tx.is_closed());

        // The client hangs up without reading the rest.
        drop(stream);
        assert_job_cancelled("tcp", &tx).await;
        server.abort();
    }

    #[test]
    fn stop_sequence_limits() {
        let n = |count: usize| (0..count).map(|i| format!("s{i}")).collect::<Vec<_>>();
        assert!(check_stop_sequences(&[]).is_ok());
        assert!(check_stop_sequences(&n(super::super::parser::MAX_STOP_SEQUENCES)).is_ok());
        assert!(check_stop_sequences(&n(super::super::parser::MAX_STOP_SEQUENCES + 1)).is_err());
        assert!(check_stop_sequences(&n(100_000)).is_err());
        let max = super::super::parser::MAX_STOP_SEQUENCE_BYTES;
        assert!(check_stop_sequences(&["x".repeat(max)]).is_ok());
        assert!(check_stop_sequences(&["x".repeat(max + 1)]).is_err());
    }
}
