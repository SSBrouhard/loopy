//! Inference scheduling backends for single-request and batched engines.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex as StdMutex};
use std::time::{Duration, Instant};

#[cfg(not(target_os = "macos"))]
use loopy_core::{greedy_argmax, Sampler};
use loopy_core::{SamplingParams, DEFAULT_SHORTLIST_SIZE};
#[cfg(target_os = "macos")]
use loopy_engine::MetalQwen4Engine as Qwen4ServeEngine;
#[cfg(target_os = "macos")]
use loopy_engine::{BatchEngineConfig, EngineConfig, Qwen4Weights};
use loopy_engine::{
    speculative::generate_until, BatchGemma4Engine, BatchQwen4Engine, GenerateConfig,
    SamplingMode, SpecMode, StopReason,
};
#[cfg(not(target_os = "macos"))]
use loopy_engine::CudaQwen4Engine as Qwen4ServeEngine;
#[cfg(not(target_os = "macos"))]
use loopy_engine::{BatchInkling2Engine, CudaDSparkDrafter, CudaInkling2Engine, DSparkRunStats};
use loopy_gguf::{TokenStreamDecoder, Tokenizer};
use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::{Mutex, Notify};

#[cfg(not(target_os = "macos"))]
use crate::common::inkling2_generate;
#[cfg(target_os = "macos")]
use crate::common::resolve_spec_mode_for_arch;
use crate::common::{prepare_prefix_cache_safe, LoadedRuntime, RuntimeOpts};
use crate::sys::peak_rss_bytes;
#[cfg(target_os = "macos")]
use crate::SpecArg;

use super::parser::StopBuffer;

/// GGUF special control tags that must survive token-to-text decoding in chat/messages endpoints
/// so `AssistantOutputParser` can parse `<think>...</think>`, `<|channel>thought...<channel|>`,
/// and `<tool_call>...</tool_call>` blocks incrementally.
pub const PRESERVED_SPECIAL_TAGS: &[&str] = &[
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<|channel>",
    "<channel|>",
];

#[derive(Debug, Clone)]
pub enum StreamEvent {
    Delta(String),
    Done {
        finish_reason: StopReason,
        prompt_tokens: usize,
        completion_tokens: usize,
        ttft_ms: f64,
        decode_tok_s: f64,
        stop_sequence: Option<String>,
    },
    Error(String),
}

pub struct InferenceJob {
    pub prompt_tokens: Vec<u32>,
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    pub stop_sequences: Vec<String>,
    pub preserve_special_tags: bool,
    pub tx: UnboundedSender<StreamEvent>,
}

/// Live operational telemetry exposed via `/v1/status` and `/metrics`.
pub struct ServerMetrics {
    pub active_requests: AtomicUsize,
    pub queued_requests: AtomicUsize,
    pub total_requests: AtomicU64,
    pub total_errors: AtomicU64,
    pub total_prompt_tokens: AtomicU64,
    pub total_completion_tokens: AtomicU64,
    pub total_ttft_us: AtomicU64,
    pub ttft_samples: AtomicU64,
    pub total_decode_mtps: AtomicU64,
    pub decode_samples: AtomicU64,
    pub ready: AtomicBool,
    pub started_at: Instant,
}

impl ServerMetrics {
    pub fn new() -> Self {
        Self {
            active_requests: AtomicUsize::new(0),
            queued_requests: AtomicUsize::new(0),
            total_requests: AtomicU64::new(0),
            total_errors: AtomicU64::new(0),
            total_prompt_tokens: AtomicU64::new(0),
            total_completion_tokens: AtomicU64::new(0),
            total_ttft_us: AtomicU64::new(0),
            ttft_samples: AtomicU64::new(0),
            total_decode_mtps: AtomicU64::new(0),
            decode_samples: AtomicU64::new(0),
            ready: AtomicBool::new(true),
            started_at: Instant::now(),
        }
    }

    pub fn record_completion(
        &self,
        prompt_tokens: usize,
        completion_tokens: usize,
        ttft_ms: f64,
        decode_tok_s: f64,
    ) {
        self.total_prompt_tokens
            .fetch_add(prompt_tokens as u64, Ordering::Relaxed);
        self.total_completion_tokens
            .fetch_add(completion_tokens as u64, Ordering::Relaxed);
        if ttft_ms.is_finite() && ttft_ms > 0.0 {
            self.total_ttft_us
                .fetch_add((ttft_ms * 1000.0) as u64, Ordering::Relaxed);
            self.ttft_samples.fetch_add(1, Ordering::Relaxed);
        }
        if decode_tok_s.is_finite() && decode_tok_s > 0.0 {
            self.total_decode_mtps
                .fetch_add((decode_tok_s * 1000.0) as u64, Ordering::Relaxed);
            self.decode_samples.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn avg_ttft_ms(&self) -> f64 {
        let samples = self.ttft_samples.load(Ordering::Relaxed);
        if samples == 0 {
            return 0.0;
        }
        (self.total_ttft_us.load(Ordering::Relaxed) as f64 / 1000.0) / (samples as f64)
    }

    pub fn avg_decode_tok_s(&self) -> f64 {
        let samples = self.decode_samples.load(Ordering::Relaxed);
        if samples == 0 {
            return 0.0;
        }
        (self.total_decode_mtps.load(Ordering::Relaxed) as f64 / 1000.0) / (samples as f64)
    }

    pub fn uptime_secs(&self) -> u64 {
        self.started_at.elapsed().as_secs()
    }

    pub fn render_prometheus(&self, model: &str, backend: &str, max_batch: usize) -> String {
        let m = escape_prom_label(model);
        let b = escape_prom_label(backend);
        format!(
            "# HELP loopy_requests_total Total inference requests accepted.\n\
             # TYPE loopy_requests_total counter\n\
             loopy_requests_total{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_request_errors_total Total failed or rejected inference requests.\n\
             # TYPE loopy_request_errors_total counter\n\
             loopy_request_errors_total{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_prompt_tokens_total Total prompt tokens processed.\n\
             # TYPE loopy_prompt_tokens_total counter\n\
             loopy_prompt_tokens_total{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_completion_tokens_total Total completion tokens generated.\n\
             # TYPE loopy_completion_tokens_total counter\n\
             loopy_completion_tokens_total{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_active_requests Requests currently executing on engine slots.\n\
             # TYPE loopy_active_requests gauge\n\
             loopy_active_requests{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_queued_requests Requests waiting for engine admission.\n\
             # TYPE loopy_queued_requests gauge\n\
             loopy_queued_requests{{model=\"{m}\",backend=\"{b}\"}} {}\n\
             # HELP loopy_max_batch Configured maximum concurrent slots.\n\
             # TYPE loopy_max_batch gauge\n\
             loopy_max_batch{{model=\"{m}\",backend=\"{b}\"}} {max_batch}\n\
             # HELP loopy_avg_ttft_ms Mean time to first token in milliseconds.\n\
             # TYPE loopy_avg_ttft_ms gauge\n\
             loopy_avg_ttft_ms{{model=\"{m}\",backend=\"{b}\"}} {:.3}\n\
             # HELP loopy_avg_decode_tok_s Mean decode speed in tokens per second.\n\
             # TYPE loopy_avg_decode_tok_s gauge\n\
             loopy_avg_decode_tok_s{{model=\"{m}\",backend=\"{b}\"}} {:.3}\n\
             # HELP loopy_peak_rss_bytes Process peak resident set size in bytes.\n\
             # TYPE loopy_peak_rss_bytes gauge\n\
             loopy_peak_rss_bytes {}\n\
             # HELP loopy_uptime_seconds Server uptime in seconds.\n\
             # TYPE loopy_uptime_seconds gauge\n\
             loopy_uptime_seconds {}\n",
            self.total_requests.load(Ordering::Relaxed),
            self.total_errors.load(Ordering::Relaxed),
            self.total_prompt_tokens.load(Ordering::Relaxed),
            self.total_completion_tokens.load(Ordering::Relaxed),
            self.active_requests.load(Ordering::Relaxed),
            self.queued_requests.load(Ordering::Relaxed),
            self.avg_ttft_ms(),
            self.avg_decode_tok_s(),
            peak_rss_bytes(),
            self.uptime_secs(),
        )
    }
}

impl Default for ServerMetrics {
    fn default() -> Self {
        Self::new()
    }
}

fn escape_prom_label(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

#[derive(Clone)]
pub enum ServeBackend {
    Single {
        runtime: Arc<Mutex<LoadedRuntime>>,
        spec_mode: SpecMode,
        draft_len: usize,
    },
    Batch {
        tx: mpsc::Sender<InferenceJob>,
    },
    Glimmer { tx: mpsc::Sender<InferenceJob> },
    Qwen4Hybrid {
        tx: Qwen4QueueSender,
    },
    #[cfg(not(target_os = "macos"))]
    Inkling2Hybrid {
        tx: mpsc::Sender<InferenceJob>,
    },
}

fn make_decoder(tokenizer: &Tokenizer, preserve_special_tags: bool) -> TokenStreamDecoder<'_> {
    if preserve_special_tags {
        tokenizer.stream_decoder_preserving(PRESERVED_SPECIAL_TAGS)
    } else {
        tokenizer.stream_decoder(true)
    }
}

struct ActiveMetricGuard {
    metrics: Arc<ServerMetrics>,
}

impl ActiveMetricGuard {
    fn acquire_from_queue(metrics: &Arc<ServerMetrics>) -> Self {
        metrics.queued_requests.fetch_sub(1, Ordering::AcqRel);
        metrics.active_requests.fetch_add(1, Ordering::AcqRel);
        Self {
            metrics: Arc::clone(metrics),
        }
    }
}

impl Drop for ActiveMetricGuard {
    fn drop(&mut self) {
        self.metrics.active_requests.fetch_sub(1, Ordering::AcqRel);
    }
}

const QUEUE_STATE_QUEUED: u8 = 0;
const QUEUE_STATE_ACTIVE: u8 = 1;
const QUEUE_STATE_CANCELED: u8 = 2;

struct QueueReservation {
    metrics: Arc<ServerMetrics>,
    state: AtomicU8,
    settled: Notify,
}

impl QueueReservation {
    fn new(metrics: Arc<ServerMetrics>) -> Self {
        Self {
            metrics,
            state: AtomicU8::new(QUEUE_STATE_QUEUED),
            settled: Notify::new(),
        }
    }

    fn is_queued(&self) -> bool {
        self.state.load(Ordering::Acquire) == QUEUE_STATE_QUEUED
    }

    fn cancel_if_queued(&self) {
        if self
            .state
            .compare_exchange(
                QUEUE_STATE_QUEUED,
                QUEUE_STATE_CANCELED,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            self.metrics.queued_requests.fetch_sub(1, Ordering::AcqRel);
            self.settled.notify_waiters();
        }
    }

    fn claim_active(&self) -> Option<ActiveMetricGuard> {
        if self
            .state
            .compare_exchange(
                QUEUE_STATE_QUEUED,
                QUEUE_STATE_ACTIVE,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            let guard = ActiveMetricGuard::acquire_from_queue(&self.metrics);
            self.settled.notify_waiters();
            Some(guard)
        } else {
            self.settled.notify_waiters();
            None
        }
    }
}

struct QueueTicket {
    res: Arc<QueueReservation>,
}

impl QueueTicket {
    fn new(metrics: Arc<ServerMetrics>) -> Self {
        Self {
            res: Arc::new(QueueReservation::new(metrics)),
        }
    }

    fn claim_active(&self) -> Option<ActiveMetricGuard> {
        self.res.claim_active()
    }
}

impl Drop for QueueTicket {
    fn drop(&mut self) {
        self.res.cancel_if_queued();
    }
}

#[cfg(test)]
struct LiveJobToken(Arc<AtomicUsize>);

#[cfg(test)]
impl Drop for LiveJobToken {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

struct QueuedQwen4Job {
    id: u64,
    job: InferenceJob,
    ticket: QueueTicket,
    #[cfg(test)]
    _live_token: LiveJobToken,
}

struct Qwen4QueueInner {
    pending: VecDeque<QueuedQwen4Job>,
    next_id: u64,
    senders: usize,
    closed: bool,
}

struct Qwen4Queue {
    inner: StdMutex<Qwen4QueueInner>,
    wake: Condvar,
    #[cfg(test)]
    live_jobs: Arc<AtomicUsize>,
}

struct Qwen4WorkerCloseGuard(Arc<Qwen4Queue>);

impl Drop for Qwen4WorkerCloseGuard {
    fn drop(&mut self) {
        let drained: Vec<QueuedQwen4Job> = {
            let mut inner = self.0.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.closed = true;
            self.0.wake.notify_all();
            inner.pending.drain(..).collect()
        };
        drop(drained);
    }
}

impl Qwen4Queue {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: StdMutex::new(Qwen4QueueInner {
                pending: VecDeque::new(),
                next_id: 1,
                senders: 1,
                closed: false,
            }),
            wake: Condvar::new(),
            #[cfg(test)]
            live_jobs: Arc::new(AtomicUsize::new(0)),
        })
    }

    fn drain_closed(inner: &mut Qwen4QueueInner) -> Vec<QueuedQwen4Job> {
        let mut dropped = Vec::new();
        while let Some(pos) = inner.pending.iter().position(|qj| qj.job.tx.is_closed()) {
            if let Some(qj) = inner.pending.remove(pos) {
                dropped.push(qj);
            }
        }
        dropped
    }

    fn push(&self, job: InferenceJob, ticket: QueueTicket) -> Result<u64, ()> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.closed {
            return Err(());
        }
        let id = inner.next_id;
        inner.next_id = inner.next_id.wrapping_add(1);
        #[cfg(test)]
        self.live_jobs.fetch_add(1, Ordering::AcqRel);
        inner.pending.push_back(QueuedQwen4Job {
            id,
            job,
            ticket,
            #[cfg(test)]
            _live_token: LiveJobToken(Arc::clone(&self.live_jobs)),
        });
        self.wake.notify_one();
        Ok(id)
    }

    fn cancel(&self, id: u64, res: &QueueReservation) {
        let removed = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner
                .pending
                .iter()
                .position(|qj| qj.id == id)
                .and_then(|idx| inner.pending.remove(idx))
        };
        if let Some(qj) = removed {
            drop(qj);
        } else {
            res.cancel_if_queued();
        }
    }

    /// Waits for at least one live queued job. When `coalesce_for_batch` is true, waits up to
    /// 2 ms for a second live arrival so concurrent requests coalesce into a batched step.
    /// Returns `None` once all senders are dropped and no live jobs remain.
    fn next_batch_decision(&self, coalesce_for_batch: bool) -> Option<bool> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let dropped = Self::drain_closed(&mut inner);
            if !dropped.is_empty() {
                drop(inner);
                drop(dropped);
                inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                continue;
            }
            if inner.pending.is_empty() {
                if inner.closed {
                    return None;
                }
                inner = self.wake.wait(inner).unwrap_or_else(|e| e.into_inner());
                continue;
            }

            if coalesce_for_batch && inner.pending.len() < 2 && !inner.closed {
                let deadline = Instant::now() + Duration::from_millis(2);
                let mut saw_closed = false;
                loop {
                    let dropped = Self::drain_closed(&mut inner);
                    if !dropped.is_empty() {
                        drop(inner);
                        drop(dropped);
                        inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                        saw_closed = true;
                        break;
                    }
                    if inner.pending.len() >= 2 || inner.closed {
                        break;
                    }
                    let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                        break;
                    };
                    if rem.is_zero() {
                        break;
                    }
                    let (next_inner, timeout) = self
                        .wake
                        .wait_timeout(inner, rem)
                        .unwrap_or_else(|e| e.into_inner());
                    inner = next_inner;
                    if timeout.timed_out() {
                        break;
                    }
                }
                if saw_closed {
                    continue;
                }
                let dropped = Self::drain_closed(&mut inner);
                if !dropped.is_empty() {
                    drop(inner);
                    drop(dropped);
                    inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                    continue;
                }
            }

            if !inner.pending.is_empty() {
                let use_batch = coalesce_for_batch
                    && inner.pending.len() >= 2
                    && (cfg!(not(target_os = "macos"))
                        || inner
                            .pending
                            .iter()
                            .take(2)
                            .all(|qj| qj.job.sampling.is_greedy()));
                return Some(use_batch);
            }
            if inner.closed {
                return None;
            }
        }
    }

    /// Pops the next live job. When `greedy_only_front` is true, returns `None` without popping
    /// if the head live job is non-greedy so active batch slots can drain and return control.
    fn pop_next_live(&self, greedy_only_front: bool) -> Option<QueuedQwen4Job> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let dropped = Self::drain_closed(&mut inner);
        let popped = if greedy_only_front
            && inner
                .pending
                .front()
                .is_some_and(|qj| !qj.job.sampling.is_greedy())
        {
            None
        } else {
            inner.pending.pop_front()
        };
        drop(inner);
        drop(dropped);
        popped
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).pending.len()
    }
}

pub struct Qwen4QueueSender(Arc<Qwen4Queue>);

impl Clone for Qwen4QueueSender {
    fn clone(&self) -> Self {
        let mut inner = self.0.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.senders += 1;
        drop(inner);
        Self(Arc::clone(&self.0))
    }
}

impl Drop for Qwen4QueueSender {
    fn drop(&mut self) {
        let mut inner = self.0.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.senders -= 1;
        if inner.senders == 0 {
            inner.closed = true;
            self.0.wake.notify_all();
        }
    }
}

pub enum DispatchError {
    Full,
    Unavailable(&'static str),
}

pub fn dispatch_job(
    backend: &ServeBackend,
    metrics: &Arc<ServerMetrics>,
    job: InferenceJob,
    max_queue: usize,
) -> Result<(), DispatchError> {
    // Reserve a place atomically so simultaneous requests cannot bypass --max-queue.
    #[allow(deprecated, reason = "The replacement try_update is unstable on Rust 1.88")]
    let reserved = metrics.queued_requests.fetch_update(
        Ordering::AcqRel,
        Ordering::Acquire,
        |n| (n < max_queue).then(|| n + 1),
    );
    if reserved.is_err() {
        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
        return Err(DispatchError::Full);
    }
    metrics.total_requests.fetch_add(1, Ordering::Relaxed);

    match backend {
        ServeBackend::Batch { tx } => {
            if tx.send(job).is_err() {
                metrics.queued_requests.fetch_sub(1, Ordering::AcqRel);
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                return Err(DispatchError::Unavailable("batch inference worker unavailable"));
            }
            Ok(())
        }
        ServeBackend::Glimmer { tx } => {
            if tx.send(job).is_err() {
                metrics.queued_requests.fetch_sub(1, Ordering::AcqRel);
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                return Err(DispatchError::Unavailable("glimmer inference worker unavailable"));
            }
            Ok(())
        }
        ServeBackend::Qwen4Hybrid { tx } => {
            let ticket = QueueTicket::new(Arc::clone(metrics));
            let res_watch = Arc::clone(&ticket.res);
            let tx_watch = job.tx.clone();
            let queue = Arc::clone(&tx.0);
            let Ok(id) = queue.push(job, ticket) else {
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                return Err(DispatchError::Unavailable("qwen4 inference worker unavailable"));
            };
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn(async move {
                    let notified = res_watch.settled.notified();
                    tokio::pin!(notified);
                    if !res_watch.is_queued() {
                        return;
                    }
                    tokio::select! {
                        _ = tx_watch.closed() => {
                            queue.cancel(id, &res_watch);
                        }
                        _ = notified => {}
                    }
                });
            }
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        ServeBackend::Inkling2Hybrid { tx } => {
            if tx.send(job).is_err() {
                metrics.queued_requests.fetch_sub(1, Ordering::AcqRel);
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                return Err(DispatchError::Unavailable("inkling2 inference worker unavailable"));
            }
            Ok(())
        }
        ServeBackend::Single {
            runtime,
            spec_mode,
            draft_len,
        } => {
            let runtime = Arc::clone(runtime);
            let spec_mode = *spec_mode;
            let draft_len = *draft_len;
            let metrics = Arc::clone(metrics);
            tokio::spawn(async move {
                let guard_rt = tokio::select! {
                    _ = job.tx.closed() => {
                        metrics.queued_requests.fetch_sub(1, Ordering::AcqRel);
                        return;
                    }
                    guard = runtime.lock_owned() => guard,
                };
                let _active = ActiveMetricGuard::acquire_from_queue(&metrics);
                let _ = tokio::task::spawn_blocking(move || {
                    let mut rt = guard_rt;
                    run_gemma_single_job(&mut rt, spec_mode, draft_len, &metrics, job);
                })
                .await;
            });
            Ok(())
        }
    }
}

fn run_gemma_single_job(
    rt: &mut LoadedRuntime,
    spec_mode: SpecMode,
    draft_len: usize,
    metrics: &ServerMetrics,
    job: InferenceJob,
) {
    if job.tx.is_closed() {
        return;
    }

    prepare_prefix_cache_safe(&mut rt.engine, &job.prompt_tokens);
    let cfg = rt.generate_config(
        job.max_tokens.max(1),
        job.sampling,
        spec_mode,
        draft_len,
        true,
    );

    let eog_ids = rt.tokenizer.eog_token_ids().to_vec();
    let mut decoder = make_decoder(&rt.tokenizer, job.preserve_special_tags);
    let mut stop_buf = StopBuffer::new(job.stop_sequences.clone());
    let mut stopped_early: Option<String> = None;
    let mut emitted_tokens = 0usize;

    let res = generate_until(
        &mut rt.engine,
        rt.assistant.as_mut(),
        &job.prompt_tokens,
        cfg,
        |toks| {
            if job.tx.is_closed() {
                return false;
            }
            for &tok in toks {
                if eog_ids.contains(&tok) {
                    continue;
                }
                emitted_tokens += 1;
                let piece = decoder.push(tok);
                if !piece.is_empty() {
                    let (emit, hit) = stop_buf.push(&piece);
                    if !emit.is_empty() {
                        let _ = job.tx.send(StreamEvent::Delta(emit));
                    }
                    if let Some(matched) = hit {
                        stopped_early = Some(matched);
                        break;
                    }
                }
            }
            stopped_early.is_none() && !job.tx.is_closed()
        },
    );

    match res {
        Ok(out) => {
            if stopped_early.is_none() && !job.tx.is_closed() {
                let tail = decoder.finish();
                if !tail.is_empty() {
                    let (emit, hit) = stop_buf.push(&tail);
                    if !emit.is_empty() {
                        let _ = job.tx.send(StreamEvent::Delta(emit));
                    }
                    if let Some(matched) = hit {
                        stopped_early = Some(matched);
                    }
                }
                if stopped_early.is_none() {
                    let rem = stop_buf.finish();
                    if !rem.is_empty() {
                        let _ = job.tx.send(StreamEvent::Delta(rem));
                    }
                }
            }
            let finish_reason = if stopped_early.is_some() {
                StopReason::Stop
            } else {
                out.stop_reason
            };
            metrics.record_completion(
                job.prompt_tokens.len(),
                emitted_tokens,
                out.ttft_ms,
                out.decode_tok_s,
            );
            let _ = job.tx.send(StreamEvent::Done {
                finish_reason,
                prompt_tokens: job.prompt_tokens.len(),
                completion_tokens: emitted_tokens,
                ttft_ms: out.ttft_ms,
                decode_tok_s: out.decode_tok_s,
                stop_sequence: stopped_early,
            });
        }
        Err(err) => {
            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
            let _ = job.tx.send(StreamEvent::Error(err.to_string()));
        }
    }
}

// ---------------------------------------------------------------------------
// Gemma 4 continuous batching worker
// ---------------------------------------------------------------------------

struct ActiveGemmaSlot<'a> {
    tx: UnboundedSender<StreamEvent>,
    prompt_tokens: usize,
    max_tokens: usize,
    next_tok: u32,
    emitted: usize,
    decoder: TokenStreamDecoder<'a>,
    stop_buf: StopBuffer,
    ttft_ms: f64,
    decode_start: Instant,
    _guard: ActiveMetricGuard,
}

pub fn spawn_gemma_batch_worker(
    mut engine: BatchGemma4Engine,
    tokenizer: Arc<Tokenizer>,
    metrics: Arc<ServerMetrics>,
) -> mpsc::Sender<InferenceJob> {
    let (tx, rx) = mpsc::channel::<InferenceJob>();
    std::thread::spawn(move || {
        let max_batch = engine.max_batch();
        let eog_ids = tokenizer.eog_token_ids().to_vec();
        let swa_window = engine.weights().config().sliding_window;
        let mut slot_histories: Vec<Vec<u32>> = vec![Vec::new(); max_batch];
        let mut slots: Vec<Option<ActiveGemmaSlot<'_>>> = (0..max_batch).map(|_| None).collect();
        let mut pending: VecDeque<InferenceJob> = VecDeque::new();

        'outer: loop {
            if slots.iter().all(Option::is_none) && pending.is_empty() {
                match rx.recv() {
                    Ok(job) => pending.push_back(job),
                    Err(_) => break 'outer,
                }
            }

            while let Ok(job) = rx.try_recv() {
                pending.push_back(job);
            }

            // Fill empty slots from pending queue.
            for slot_idx in 0..max_batch {
                if slots[slot_idx].is_some() {
                    continue;
                }
                let Some(job) = pending.pop_front() else {
                    break;
                };
                let guard = ActiveMetricGuard::acquire_from_queue(&metrics);
                if job.tx.is_closed() {
                    continue;
                }
                if job.prompt_tokens.is_empty() {
                    metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                    let _ = job
                        .tx
                        .send(StreamEvent::Error("prompt cannot be empty".to_string()));
                    continue;
                }

                let t_req = Instant::now();
                let lcp = common_prefix_len(&slot_histories[slot_idx], &job.prompt_tokens)
                    .min(job.prompt_tokens.len().saturating_sub(1));
                let cur_len = engine.slot_len(slot_idx);
                let can_reuse =
                    lcp > 0 && lcp <= cur_len && cur_len.saturating_sub(lcp) <= (swa_window / 2).max(16);

                let prefill_res = if can_reuse {
                    engine.prefill_slot_at(
                        slot_idx,
                        &job.prompt_tokens[lcp..],
                        lcp,
                        512,
                        SamplingMode::Greedy,
                    )
                } else {
                    if let Err(err) = engine.reset_slot(slot_idx) {
                        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                        let _ = job.tx.send(StreamEvent::Error(err.to_string()));
                        continue;
                    }
                    engine.prefill_slot_at(
                        slot_idx,
                        &job.prompt_tokens,
                        0,
                        512,
                        SamplingMode::Greedy,
                    )
                };

                match prefill_res {
                    Ok(out) => {
                        slot_histories[slot_idx] = job.prompt_tokens.clone();
                        let ttft_ms = t_req.elapsed().as_secs_f64() * 1000.0;
                        let first_tok = out.next_token_id;
                        let mut decoder = make_decoder(&tokenizer, job.preserve_special_tags);
                        let mut stop_buf = StopBuffer::new(job.stop_sequences);

                        if job.max_tokens == 0 || eog_ids.contains(&first_tok) {
                            let reason = if eog_ids.contains(&first_tok) {
                                StopReason::Eos
                            } else {
                                StopReason::Length
                            };
                            metrics.record_completion(job.prompt_tokens.len(), 0, ttft_ms, 0.0);
                            let _ = job.tx.send(StreamEvent::Done {
                                finish_reason: reason,
                                prompt_tokens: job.prompt_tokens.len(),
                                completion_tokens: 0,
                                ttft_ms,
                                decode_tok_s: 0.0,
                                stop_sequence: None,
                            });
                            continue;
                        }

                        slot_histories[slot_idx].push(first_tok);
                        let piece = decoder.push(first_tok);
                        let mut stopped: Option<String> = None;
                        if !piece.is_empty() {
                            let (emit, hit) = stop_buf.push(&piece);
                            if !emit.is_empty() {
                                let _ = job.tx.send(StreamEvent::Delta(emit));
                            }
                            stopped = hit;
                        }

                        if job.max_tokens <= 1 || stopped.is_some() {
                            if stopped.is_none() {
                                let tail = decoder.finish();
                                if !tail.is_empty() {
                                    let (emit, hit) = stop_buf.push(&tail);
                                    if !emit.is_empty() {
                                        let _ = job.tx.send(StreamEvent::Delta(emit));
                                    }
                                    stopped = hit;
                                }
                                if stopped.is_none() {
                                    let rem = stop_buf.finish();
                                    if !rem.is_empty() {
                                        let _ = job.tx.send(StreamEvent::Delta(rem));
                                    }
                                }
                            }
                            let reason = if stopped.is_some() {
                                StopReason::Stop
                            } else {
                                StopReason::Length
                            };
                            metrics.record_completion(job.prompt_tokens.len(), 1, ttft_ms, 0.0);
                            let _ = job.tx.send(StreamEvent::Done {
                                finish_reason: reason,
                                prompt_tokens: job.prompt_tokens.len(),
                                completion_tokens: 1,
                                ttft_ms,
                                decode_tok_s: 0.0,
                                stop_sequence: stopped,
                            });
                            continue;
                        }

                        slots[slot_idx] = Some(ActiveGemmaSlot {
                            tx: job.tx,
                            prompt_tokens: job.prompt_tokens.len(),
                            max_tokens: job.max_tokens,
                            next_tok: first_tok,
                            emitted: 1,
                            decoder,
                            stop_buf,
                            ttft_ms,
                            decode_start: Instant::now(),
                            _guard: guard,
                        });
                    }
                    Err(err) => {
                        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                        let _ = job.tx.send(StreamEvent::Error(err.to_string()));
                    }
                }
            }

            let mut active_pairs = Vec::with_capacity(max_batch);
            for (slot_idx, slot_opt) in slots.iter_mut().enumerate() {
                if let Some(s) = slot_opt {
                    if s.tx.is_closed() {
                        *slot_opt = None;
                        continue;
                    }
                    active_pairs.push((slot_idx, s.next_tok));
                }
            }

            if active_pairs.is_empty() {
                continue;
            }

            match engine.step_batch(&active_pairs) {
                Ok(step) => {
                    for (slot_idx, tok) in step.slot_tokens {
                        let Some(mut s) = slots[slot_idx].take() else {
                            continue;
                        };
                        if eog_ids.contains(&tok) {
                            let mut tail = s.decoder.finish();
                            let (emit, mut hit) = s.stop_buf.push(&std::mem::take(&mut tail));
                            if !emit.is_empty() {
                                let _ = s.tx.send(StreamEvent::Delta(emit));
                            }
                            if hit.is_none() {
                                let rem = s.stop_buf.finish();
                                if !rem.is_empty() {
                                    let _ = s.tx.send(StreamEvent::Delta(rem));
                                }
                            }
                            let decode_secs = s.decode_start.elapsed().as_secs_f64();
                            let decode_tok_s = if decode_secs > 0.0 && s.emitted > 1 {
                                ((s.emitted - 1) as f64) / decode_secs
                            } else {
                                0.0
                            };
                            let reason = if hit.is_some() {
                                StopReason::Stop
                            } else {
                                StopReason::Eos
                            };
                            metrics.record_completion(
                                s.prompt_tokens,
                                s.emitted,
                                s.ttft_ms,
                                decode_tok_s,
                            );
                            let _ = s.tx.send(StreamEvent::Done {
                                finish_reason: reason,
                                prompt_tokens: s.prompt_tokens,
                                completion_tokens: s.emitted,
                                ttft_ms: s.ttft_ms,
                                decode_tok_s,
                                stop_sequence: hit.take(),
                            });
                            continue;
                        }

                        s.emitted += 1;
                        s.next_tok = tok;
                        slot_histories[slot_idx].push(tok);

                        let piece = s.decoder.push(tok);
                        let mut stopped: Option<String> = None;
                        if !piece.is_empty() {
                            let (emit, hit) = s.stop_buf.push(&piece);
                            if !emit.is_empty() {
                                let _ = s.tx.send(StreamEvent::Delta(emit));
                            }
                            stopped = hit;
                        }

                        if s.emitted >= s.max_tokens || stopped.is_some() || s.tx.is_closed() {
                            if stopped.is_none() && !s.tx.is_closed() {
                                let tail = s.decoder.finish();
                                if !tail.is_empty() {
                                    let (emit, hit) = s.stop_buf.push(&tail);
                                    if !emit.is_empty() {
                                        let _ = s.tx.send(StreamEvent::Delta(emit));
                                    }
                                    stopped = hit;
                                }
                                if stopped.is_none() {
                                    let rem = s.stop_buf.finish();
                                    if !rem.is_empty() {
                                        let _ = s.tx.send(StreamEvent::Delta(rem));
                                    }
                                }
                            }
                            let decode_secs = s.decode_start.elapsed().as_secs_f64();
                            let decode_tok_s = if decode_secs > 0.0 && s.emitted > 1 {
                                ((s.emitted - 1) as f64) / decode_secs
                            } else {
                                0.0
                            };
                            let reason = if stopped.is_some() {
                                StopReason::Stop
                            } else {
                                StopReason::Length
                            };
                            metrics.record_completion(
                                s.prompt_tokens,
                                s.emitted,
                                s.ttft_ms,
                                decode_tok_s,
                            );
                            let _ = s.tx.send(StreamEvent::Done {
                                finish_reason: reason,
                                prompt_tokens: s.prompt_tokens,
                                completion_tokens: s.emitted,
                                ttft_ms: s.ttft_ms,
                                decode_tok_s,
                                stop_sequence: stopped,
                            });
                        } else {
                            slots[slot_idx] = Some(s);
                        }
                    }
                }
                Err(err) => {
                    for slot_opt in &mut slots {
                        if let Some(s) = slot_opt.take() {
                            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                            let _ = s.tx.send(StreamEvent::Error(err.to_string()));
                        }
                    }
                }
            }
        }
    });
    tx
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

// ---------------------------------------------------------------------------
// Qwen4 hybrid scheduler: MTP single-stream (con=1) + Continuous Batch (con>=2)
// ---------------------------------------------------------------------------

struct ActiveQwen4Slot<'a> {
    tx: UnboundedSender<StreamEvent>,
    prompt_tokens: usize,
    max_tokens: usize,
    #[cfg(not(target_os = "macos"))]
    sampling: SamplingParams,
    #[cfg(not(target_os = "macos"))]
    sampler: Sampler,
    #[cfg(not(target_os = "macos"))]
    generated_tokens: Vec<u32>,
    next_tok: u32,
    emitted: usize,
    decoder: TokenStreamDecoder<'a>,
    stop_buf: StopBuffer,
    ttft_ms: f64,
    decode_start: Instant,
    _guard: ActiveMetricGuard,
}

#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
pub fn spawn_qwen4_hybrid_worker(
    single_engine: Qwen4ServeEngine,
    batch_engine: Option<BatchQwen4Engine>,
    tokenizer: Arc<Tokenizer>,
    spec_mode: SpecMode,
    draft_len: usize,
    runtime_opts: RuntimeOpts,
    metrics: Arc<ServerMetrics>,
) -> Qwen4QueueSender {
    let queue = Qwen4Queue::new();
    let worker_queue = Arc::clone(&queue);
    std::thread::spawn(move || {
        run_qwen4_hybrid_loop(
            single_engine,
            batch_engine,
            worker_queue,
            tokenizer,
            spec_mode,
            draft_len,
            runtime_opts,
            metrics,
        );
    });
    Qwen4QueueSender(queue)
}

/// Constructs `MetalQwen4Engine` (and optional `BatchQwen4Engine`) directly on the worker
/// thread so unretained Metal command buffers never cross thread boundaries.
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
pub fn spawn_qwen4_metal_worker(
    weights: Arc<Qwen4Weights>,
    ctx_size: usize,
    req_parallel: usize,
    fp16_acc: bool,
    spec: SpecArg,
    draft_len: Option<usize>,
    tokenizer: Arc<Tokenizer>,
    runtime_opts: RuntimeOpts,
    metrics: Arc<ServerMetrics>,
) -> anyhow::Result<(Qwen4QueueSender, usize, SpecMode, usize)> {
    let queue = Qwen4Queue::new();
    let worker_queue = Arc::clone(&queue);
    let (init_tx, init_rx) =
        mpsc::sync_channel::<anyhow::Result<(usize, SpecMode, usize)>>(1);
    std::thread::spawn(move || {
        let init = (|| -> anyhow::Result<_> {
            let single_engine = Qwen4ServeEngine::new(
                Arc::clone(&weights),
                EngineConfig {
                    fp16_acc,
                    profile: false,
                    initial_full_kv_capacity: ctx_size,
                    ..EngineConfig::default()
                },
            )?;
            let (spec_mode, eff_draft_len) = resolve_spec_mode_for_arch(
                loopy_core::ModelArch::Qwen4,
                spec,
                draft_len,
                single_engine.has_mtp(),
            )?;
            let batch_engine = if req_parallel > 1 {
                Some(BatchQwen4Engine::from_weights(
                    Arc::clone(&weights),
                    BatchEngineConfig {
                        max_batch: req_parallel,
                        initial_full_kv_capacity: ctx_size,
                        fp16_acc,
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
            Ok((single_engine, batch_engine, eff_batch, spec_mode, eff_draft_len))
        })();
        let (single_engine, batch_engine, spec_mode, eff_draft_len) = match init {
            Ok((single_engine, batch_engine, eff_batch, spec_mode, eff_draft_len)) => {
                let _ = init_tx.send(Ok((eff_batch, spec_mode, eff_draft_len)));
                (single_engine, batch_engine, spec_mode, eff_draft_len)
            }
            Err(err) => {
                let _ = init_tx.send(Err(err));
                return;
            }
        };
        run_qwen4_hybrid_loop(
            single_engine,
            batch_engine,
            worker_queue,
            tokenizer,
            spec_mode,
            eff_draft_len,
            runtime_opts,
            metrics,
        );
    });
    let (eff_batch, spec_mode, eff_draft_len) = init_rx
        .recv()
        .map_err(|_| anyhow::anyhow!("qwen4 worker exited during initialization"))??;
    Ok((Qwen4QueueSender(queue), eff_batch, spec_mode, eff_draft_len))
}

#[allow(clippy::too_many_arguments)]
fn run_qwen4_hybrid_loop(
    mut single_engine: Qwen4ServeEngine,
    mut batch_engine: Option<BatchQwen4Engine>,
    queue: Arc<Qwen4Queue>,
    tokenizer: Arc<Tokenizer>,
    spec_mode: SpecMode,
    draft_len: usize,
    runtime_opts: RuntimeOpts,
    metrics: Arc<ServerMetrics>,
) {
    let eog_ids = tokenizer.eog_token_ids().to_vec();
    let _close_guard = Qwen4WorkerCloseGuard(Arc::clone(&queue));

    while let Some(use_batch) = queue.next_batch_decision(batch_engine.is_some()) {
        if use_batch {
            if let Some(ref mut b_eng) = batch_engine {
                run_qwen4_batch_drain(b_eng, &queue, &tokenizer, &eog_ids, &metrics);
            }
        } else if let Some(qj) = queue.pop_next_live(false) {
            let Some(guard) = qj.ticket.claim_active() else {
                continue;
            };
            run_qwen4_single_job(
                &mut single_engine,
                &tokenizer,
                &eog_ids,
                spec_mode,
                draft_len,
                &runtime_opts,
                &metrics,
                qj.job,
            );
            drop(guard);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_qwen4_single_job(
    engine: &mut Qwen4ServeEngine,
    tokenizer: &Tokenizer,
    eog_ids: &[u32],
    spec_mode: SpecMode,
    draft_len: usize,
    runtime_opts: &RuntimeOpts,
    metrics: &ServerMetrics,
    job: InferenceJob,
) {
    if job.tx.is_closed() {
        return;
    }
    if job.prompt_tokens.is_empty() {
        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
        let _ = job
            .tx
            .send(StreamEvent::Error("prompt cannot be empty".to_string()));
        return;
    }

    let (eff_spec, eff_draft) = if job.sampling.is_greedy() {
        (spec_mode, draft_len)
    } else {
        // Non-greedy / penalized sampling falls back to standard decode with full logits + history.
        (SpecMode::Off, 0)
    };

    let cfg = GenerateConfig {
        max_tokens: job.max_tokens.max(1),
        sampling: job.sampling,
        spec_mode: eff_spec,
        auto_mtp_draft_len: eff_draft,
        draft_conf: runtime_opts.draft_conf,
        draft_shortlist: runtime_opts.draft_shortlist_or(DEFAULT_SHORTLIST_SIZE),
        chunk_size: engine.config().default_chunk_size,
        stop_token_ids: eog_ids.to_vec(),
        eos_token_id: Some(tokenizer.eos_token_id()),
        prefix_cache: false,
    };

    let mut decoder = make_decoder(tokenizer, job.preserve_special_tags);
    let mut stop_buf = StopBuffer::new(job.stop_sequences.clone());
    let mut stopped_early: Option<String> = None;
    let mut emitted_tokens = 0usize;

    let res = engine.generate_with_callback(&job.prompt_tokens, &cfg, |toks| {
        if job.tx.is_closed() || stopped_early.is_some() {
            return false;
        }
        for &tok in toks {
            if eog_ids.contains(&tok) {
                continue;
            }
            emitted_tokens += 1;
            let piece = decoder.push(tok);
            if !piece.is_empty() {
                let (emit, hit) = stop_buf.push(&piece);
                if !emit.is_empty() && job.tx.send(StreamEvent::Delta(emit)).is_err() {
                    return false;
                }
                if let Some(matched) = hit {
                    stopped_early = Some(matched);
                    return false;
                }
            }
        }
        !job.tx.is_closed()
    });

    match res {
        Ok(out) => {
            if stopped_early.is_none() && !job.tx.is_closed() {
                let tail = decoder.finish();
                if !tail.is_empty() {
                    let (emit, hit) = stop_buf.push(&tail);
                    if !emit.is_empty() {
                        let _ = job.tx.send(StreamEvent::Delta(emit));
                    }
                    stopped_early = hit;
                }
                if stopped_early.is_none() {
                    let rem = stop_buf.finish();
                    if !rem.is_empty() {
                        let _ = job.tx.send(StreamEvent::Delta(rem));
                    }
                }
            }
            let finish_reason = if stopped_early.is_some() {
                StopReason::Stop
            } else {
                out.stop_reason
            };
            metrics.record_completion(
                job.prompt_tokens.len(),
                emitted_tokens,
                out.ttft_ms,
                out.decode_tok_s,
            );
            let _ = job.tx.send(StreamEvent::Done {
                finish_reason,
                prompt_tokens: job.prompt_tokens.len(),
                completion_tokens: emitted_tokens,
                ttft_ms: out.ttft_ms,
                decode_tok_s: out.decode_tok_s,
                stop_sequence: stopped_early,
            });
        }
        Err(err) => {
            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
            let _ = job.tx.send(StreamEvent::Error(err.to_string()));
        }
    }
}

fn run_qwen4_batch_drain(
    engine: &mut BatchQwen4Engine,
    queue: &Arc<Qwen4Queue>,
    tokenizer: &Tokenizer,
    eog_ids: &[u32],
    metrics: &Arc<ServerMetrics>,
) {
    let max_batch = engine.max_batch();
    let mut slots: Vec<Option<ActiveQwen4Slot<'_>>> = (0..max_batch).map(|_| None).collect();

    loop {
        // Admit pending jobs into free slots. On macOS, BatchQwen4Engine only emits argmax
        // tokens in step_batch, so leave non-greedy head jobs for single_engine.
        for (slot_idx, slot_opt) in slots.iter_mut().enumerate() {
            if slot_opt.is_some() {
                continue;
            }
            let Some(qj) = queue.pop_next_live(cfg!(target_os = "macos")) else {
                break;
            };
            let Some(guard) = qj.ticket.claim_active() else {
                continue;
            };
            let job = qj.job;
            if job.tx.is_closed() {
                continue;
            }
            if job.prompt_tokens.is_empty() {
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                let _ = job
                    .tx
                    .send(StreamEvent::Error("prompt cannot be empty".to_string()));
                continue;
            }

            let t_req = Instant::now();
            let s_mode = if job.sampling.is_greedy() {
                SamplingMode::Greedy
            } else {
                SamplingMode::Logits
            };

            #[cfg(not(target_os = "macos"))]
            let prefill_res = engine.prefill_slot(slot_idx, &job.prompt_tokens, 1024, s_mode);
            #[cfg(target_os = "macos")]
            let prefill_res = engine
                .ensure_slot_capacity(
                    slot_idx,
                    job.prompt_tokens
                        .len()
                        .saturating_add(job.max_tokens.max(1)),
                )
                .and_then(|()| engine.prefill_slot(slot_idx, &job.prompt_tokens, 1024, s_mode));

            match prefill_res {
                Ok(out) => {
                    let ttft_ms = t_req.elapsed().as_secs_f64() * 1000.0;
                    #[cfg(not(target_os = "macos"))]
                    let (mut sampler, first_tok) = {
                        let mut sampler = Sampler::new(job.sampling);
                        let tok = if job.sampling.is_greedy() {
                            out.next_token_id
                        } else if let Some(ref logits) = out.logits {
                            sampler.sample_with_history(logits, &[])
                        } else {
                            out.next_token_id
                        };
                        (sampler, tok)
                    };
                    #[cfg(target_os = "macos")]
                    let first_tok = out.next_token_id;
                    #[cfg(not(target_os = "macos"))]
                    let _ = &mut sampler;

                    if job.max_tokens == 0 || eog_ids.contains(&first_tok) {
                        let reason = if eog_ids.contains(&first_tok) {
                            StopReason::Eos
                        } else {
                            StopReason::Length
                        };
                        metrics.record_completion(job.prompt_tokens.len(), 0, ttft_ms, 0.0);
                        let _ = job.tx.send(StreamEvent::Done {
                            finish_reason: reason,
                            prompt_tokens: job.prompt_tokens.len(),
                            completion_tokens: 0,
                            ttft_ms,
                            decode_tok_s: 0.0,
                            stop_sequence: None,
                        });
                        let _ = engine.reset_slot(slot_idx);
                        continue;
                    }

                    let mut decoder = make_decoder(tokenizer, job.preserve_special_tags);
                    let mut stop_buf = StopBuffer::new(job.stop_sequences);
                    let piece = decoder.push(first_tok);
                    let mut stopped: Option<String> = None;
                    if !piece.is_empty() {
                        let (emit, hit) = stop_buf.push(&piece);
                        if !emit.is_empty() {
                            let _ = job.tx.send(StreamEvent::Delta(emit));
                        }
                        stopped = hit;
                    }

                    if job.max_tokens <= 1 || stopped.is_some() {
                        if stopped.is_none() {
                            let tail = decoder.finish();
                            if !tail.is_empty() {
                                let (emit, hit) = stop_buf.push(&tail);
                                if !emit.is_empty() {
                                    let _ = job.tx.send(StreamEvent::Delta(emit));
                                }
                                stopped = hit;
                            }
                            if stopped.is_none() {
                                let rem = stop_buf.finish();
                                if !rem.is_empty() {
                                    let _ = job.tx.send(StreamEvent::Delta(rem));
                                }
                            }
                        }
                        let reason = if stopped.is_some() {
                            StopReason::Stop
                        } else {
                            StopReason::Length
                        };
                        metrics.record_completion(job.prompt_tokens.len(), 1, ttft_ms, 0.0);
                        let _ = job.tx.send(StreamEvent::Done {
                            finish_reason: reason,
                            prompt_tokens: job.prompt_tokens.len(),
                            completion_tokens: 1,
                            ttft_ms,
                            decode_tok_s: 0.0,
                            stop_sequence: stopped,
                        });
                        let _ = engine.reset_slot(slot_idx);
                        continue;
                    }

                    *slot_opt = Some(ActiveQwen4Slot {
                        tx: job.tx,
                        prompt_tokens: job.prompt_tokens.len(),
                        max_tokens: job.max_tokens,
                        #[cfg(not(target_os = "macos"))]
                        sampling: job.sampling,
                        #[cfg(not(target_os = "macos"))]
                        sampler,
                        #[cfg(not(target_os = "macos"))]
                        generated_tokens: vec![first_tok],
                        next_tok: first_tok,
                        emitted: 1,
                        decoder,
                        stop_buf,
                        ttft_ms,
                        decode_start: Instant::now(),
                        _guard: guard,
                    });
                }
                Err(err) => {
                    metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                    let _ = job.tx.send(StreamEvent::Error(err.to_string()));
                    let _ = engine.reset_slot(slot_idx);
                }
            }
        }

        let mut active_pairs = Vec::with_capacity(max_batch);
        #[cfg(not(target_os = "macos"))]
        let mut all_greedy = true;
        for (slot_idx, slot_opt) in slots.iter_mut().enumerate() {
            if let Some(s) = slot_opt {
                if s.tx.is_closed() {
                    *slot_opt = None;
                    let _ = engine.reset_slot(slot_idx);
                    continue;
                }
                #[cfg(not(target_os = "macos"))]
                if !s.sampling.is_greedy() {
                    all_greedy = false;
                }
                active_pairs.push((slot_idx, s.next_tok));
            }
        }

        if active_pairs.is_empty() {
            break;
        }

        #[cfg(not(target_os = "macos"))]
        let step_tokens: Result<Vec<(usize, u32)>, String> = if all_greedy {
            engine
                .step_batch(&active_pairs)
                .map(|o| o.slot_tokens)
                .map_err(|e| e.to_string())
        } else {
            engine
                .step_batch_logits(&active_pairs)
                .map(|(logits_list, _, _)| {
                    logits_list
                        .into_iter()
                        .map(|(slot_idx, logits)| {
                            let s = slots[slot_idx].as_mut().unwrap();
                            let tok = if s.sampling.is_greedy() {
                                greedy_argmax(&logits)
                            } else {
                                s.sampler.sample_with_history(&logits, &s.generated_tokens)
                            };
                            (slot_idx, tok)
                        })
                        .collect()
                })
                .map_err(|e| e.to_string())
        };
        #[cfg(target_os = "macos")]
        let step_tokens: Result<Vec<(usize, u32)>, String> = engine
            .step_batch(&active_pairs)
            .map(|o| o.slot_tokens)
            .map_err(|e| e.to_string());

        match step_tokens {
            Ok(pairs) => {
                for (slot_idx, tok) in pairs {
                    let Some(mut s) = slots[slot_idx].take() else {
                        continue;
                    };

                    if eog_ids.contains(&tok) {
                        let tail = s.decoder.finish();
                        let mut stopped: Option<String> = None;
                        if !tail.is_empty() {
                            let (emit, hit) = s.stop_buf.push(&tail);
                            if !emit.is_empty() {
                                let _ = s.tx.send(StreamEvent::Delta(emit));
                            }
                            stopped = hit;
                        }
                        if stopped.is_none() {
                            let rem = s.stop_buf.finish();
                            if !rem.is_empty() {
                                let _ = s.tx.send(StreamEvent::Delta(rem));
                            }
                        }
                        let decode_secs = s.decode_start.elapsed().as_secs_f64();
                        let decode_tok_s = if decode_secs > 0.0 && s.emitted > 1 {
                            ((s.emitted - 1) as f64) / decode_secs
                        } else {
                            0.0
                        };
                        let reason = if stopped.is_some() {
                            StopReason::Stop
                        } else {
                            StopReason::Eos
                        };
                        metrics.record_completion(
                            s.prompt_tokens,
                            s.emitted,
                            s.ttft_ms,
                            decode_tok_s,
                        );
                        let _ = s.tx.send(StreamEvent::Done {
                            finish_reason: reason,
                            prompt_tokens: s.prompt_tokens,
                            completion_tokens: s.emitted,
                            ttft_ms: s.ttft_ms,
                            decode_tok_s,
                            stop_sequence: stopped,
                        });
                        let _ = engine.reset_slot(slot_idx);
                        continue;
                    }

                    s.emitted += 1;
                    #[cfg(not(target_os = "macos"))]
                    s.generated_tokens.push(tok);
                    s.next_tok = tok;
                    let piece = s.decoder.push(tok);
                    let mut stopped: Option<String> = None;
                    if !piece.is_empty() {
                        let (emit, hit) = s.stop_buf.push(&piece);
                        if !emit.is_empty() {
                            let _ = s.tx.send(StreamEvent::Delta(emit));
                        }
                        stopped = hit;
                    }

                    if s.emitted >= s.max_tokens || stopped.is_some() || s.tx.is_closed() {
                        if stopped.is_none() && !s.tx.is_closed() {
                            let tail = s.decoder.finish();
                            if !tail.is_empty() {
                                let (emit, hit) = s.stop_buf.push(&tail);
                                if !emit.is_empty() {
                                    let _ = s.tx.send(StreamEvent::Delta(emit));
                                }
                                stopped = hit;
                            }
                            if stopped.is_none() {
                                let rem = s.stop_buf.finish();
                                if !rem.is_empty() {
                                    let _ = s.tx.send(StreamEvent::Delta(rem));
                                }
                            }
                        }
                        let decode_secs = s.decode_start.elapsed().as_secs_f64();
                        let decode_tok_s = if decode_secs > 0.0 && s.emitted > 1 {
                            ((s.emitted - 1) as f64) / decode_secs
                        } else {
                            0.0
                        };
                        let reason = if stopped.is_some() {
                            StopReason::Stop
                        } else {
                            StopReason::Length
                        };
                        metrics.record_completion(
                            s.prompt_tokens,
                            s.emitted,
                            s.ttft_ms,
                            decode_tok_s,
                        );
                        let _ = s.tx.send(StreamEvent::Done {
                            finish_reason: reason,
                            prompt_tokens: s.prompt_tokens,
                            completion_tokens: s.emitted,
                            ttft_ms: s.ttft_ms,
                            decode_tok_s,
                            stop_sequence: stopped,
                        });
                        let _ = engine.reset_slot(slot_idx);
                    } else {
                        slots[slot_idx] = Some(s);
                    }
                }
            }
            Err(err) => {
                for (slot_idx, slot_opt) in slots.iter_mut().enumerate() {
                    if let Some(s) = slot_opt.take() {
                        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                        let _ = s.tx.send(StreamEvent::Error(err.clone()));
                        let _ = engine.reset_slot(slot_idx);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Inkling 2 hybrid scheduler: DSpark/plain single-stream + Continuous Batch
// ---------------------------------------------------------------------------

#[cfg(not(target_os = "macos"))]
fn finish_stream_text(
    tx: &UnboundedSender<StreamEvent>,
    decoder: &mut TokenStreamDecoder<'_>,
    stop_buf: &mut StopBuffer,
    mut stopped: Option<String>,
) -> Option<String> {
    if stopped.is_none() && !tx.is_closed() {
        let tail = decoder.finish();
        if !tail.is_empty() {
            let (emit, hit) = stop_buf.push(&tail);
            if !emit.is_empty() {
                let _ = tx.send(StreamEvent::Delta(emit));
            }
            stopped = hit;
        }
        if stopped.is_none() {
            let rem = stop_buf.finish();
            if !rem.is_empty() {
                let _ = tx.send(StreamEvent::Delta(rem));
            }
        }
    }
    stopped
}

#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
pub fn spawn_inkling2_hybrid_worker(
    mut single_engine: CudaInkling2Engine,
    mut dspark: Option<CudaDSparkDrafter>,
    mut batch_engine: Option<BatchInkling2Engine>,
    tokenizer: Arc<Tokenizer>,
    spec_mode: SpecMode,
    draft_len: usize,
    runtime_opts: RuntimeOpts,
    metrics: Arc<ServerMetrics>,
) -> mpsc::Sender<InferenceJob> {
    let (tx, rx) = mpsc::channel::<InferenceJob>();
    std::thread::spawn(move || {
        let mut pending: VecDeque<InferenceJob> = VecDeque::new();
        let eog_ids = tokenizer.eog_token_ids().to_vec();
        let mut last_dspark: Option<DSparkRunStats> = None;

        loop {
            if pending.is_empty() {
                match rx.recv() {
                    Ok(first) => pending.push_back(first),
                    Err(_) => break,
                }
                if batch_engine.is_some() {
                    if let Ok(second) = rx.recv_timeout(Duration::from_millis(2)) {
                        pending.push_back(second);
                    }
                    while let Ok(more) = rx.try_recv() {
                        pending.push_back(more);
                    }
                }
            }

            let use_batch = batch_engine.is_some()
                && pending.len() >= 2
                && pending.iter().take(2).all(|j| j.sampling.is_greedy());
            if use_batch {
                if let Some(ref mut b_eng) = batch_engine {
                    run_inkling2_batch_drain(b_eng, &mut pending, &rx, &tokenizer, &eog_ids, &metrics);
                }
            } else if let Some(job) = pending.pop_front() {
                let guard = ActiveMetricGuard::acquire_from_queue(&metrics);
                run_inkling2_single_job(
                    &mut single_engine,
                    &mut dspark,
                    &mut last_dspark,
                    &tokenizer,
                    &eog_ids,
                    spec_mode,
                    draft_len,
                    &runtime_opts,
                    &metrics,
                    job,
                );
                drop(guard);
                while let Ok(more) = rx.try_recv() {
                    pending.push_back(more);
                }
            }
        }
    });
    tx
}

#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
fn run_inkling2_single_job(
    engine: &mut CudaInkling2Engine,
    dspark: &mut Option<CudaDSparkDrafter>,
    last_dspark: &mut Option<DSparkRunStats>,
    tokenizer: &Tokenizer,
    eog_ids: &[u32],
    spec_mode: SpecMode,
    draft_len: usize,
    runtime_opts: &RuntimeOpts,
    metrics: &ServerMetrics,
    job: InferenceJob,
) {
    if job.tx.is_closed() {
        return;
    }
    if job.prompt_tokens.is_empty() {
        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
        let _ = job
            .tx
            .send(StreamEvent::Error("prompt cannot be empty".to_string()));
        return;
    }
    let max_context = engine.max_context();
    let prompt_len = job.prompt_tokens.len();
    if prompt_len >= max_context {
        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
        let _ = job.tx.send(StreamEvent::Error(format!(
            "prompt is {prompt_len} tokens but engine context is {max_context}; raise LOOPY_INKLING2_CTX"
        )));
        return;
    }
    let eff_max_tokens = job.max_tokens.max(1).min(max_context - prompt_len);

    let (eff_spec, eff_draft) = if job.sampling.is_greedy() {
        (spec_mode, draft_len)
    } else {
        (SpecMode::Off, 0)
    };

    let cfg = GenerateConfig {
        max_tokens: eff_max_tokens,
        sampling: job.sampling,
        spec_mode: eff_spec,
        auto_mtp_draft_len: eff_draft,
        draft_conf: runtime_opts.draft_conf,
        draft_shortlist: runtime_opts
            .draft_shortlist_or(crate::common::DEFAULT_INKLING2_DSPARK_SHORTLIST),
        chunk_size: engine.config().default_chunk_size,
        stop_token_ids: eog_ids.to_vec(),
        eos_token_id: Some(tokenizer.eos_token_id()),
        prefix_cache: false,
    };

    let mut decoder = make_decoder(tokenizer, job.preserve_special_tags);
    let mut stop_buf = StopBuffer::new(job.stop_sequences.clone());
    let mut stopped_early: Option<String> = None;
    let mut emitted_tokens = 0usize;

    let res = inkling2_generate(engine, dspark, last_dspark, &job.prompt_tokens, &cfg, |toks| {
        if job.tx.is_closed() || stopped_early.is_some() {
            return false;
        }
        for &tok in toks {
            if eog_ids.contains(&tok) {
                continue;
            }
            emitted_tokens += 1;
            let piece = decoder.push(tok);
            if !piece.is_empty() {
                let (emit, hit) = stop_buf.push(&piece);
                if !emit.is_empty() && job.tx.send(StreamEvent::Delta(emit)).is_err() {
                    return false;
                }
                if let Some(matched) = hit {
                    stopped_early = Some(matched);
                    return false;
                }
            }
        }
        !job.tx.is_closed()
    });

    match res {
        Ok(out) => {
            if stopped_early.is_none() && !job.tx.is_closed() {
                let tail = decoder.finish();
                if !tail.is_empty() {
                    let (emit, hit) = stop_buf.push(&tail);
                    if !emit.is_empty() {
                        let _ = job.tx.send(StreamEvent::Delta(emit));
                    }
                    stopped_early = hit;
                }
                if stopped_early.is_none() {
                    let rem = stop_buf.finish();
                    if !rem.is_empty() {
                        let _ = job.tx.send(StreamEvent::Delta(rem));
                    }
                }
            }
            let finish_reason = if stopped_early.is_some() {
                StopReason::Stop
            } else {
                out.stop_reason
            };
            metrics.record_completion(prompt_len, emitted_tokens, out.ttft_ms, out.decode_tok_s);
            let _ = job.tx.send(StreamEvent::Done {
                finish_reason,
                prompt_tokens: prompt_len,
                completion_tokens: emitted_tokens,
                ttft_ms: out.ttft_ms,
                decode_tok_s: out.decode_tok_s,
                stop_sequence: stopped_early,
            });
        }
        Err(err) => {
            metrics.total_errors.fetch_add(1, Ordering::Relaxed);
            let _ = job.tx.send(StreamEvent::Error(err.to_string()));
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn run_inkling2_batch_drain(
    engine: &mut BatchInkling2Engine,
    pending: &mut VecDeque<InferenceJob>,
    rx: &mpsc::Receiver<InferenceJob>,
    tokenizer: &Tokenizer,
    eog_ids: &[u32],
    metrics: &Arc<ServerMetrics>,
) {
    let max_batch = engine.max_batch();
    let max_context = engine.max_context();
    let mut slots: Vec<Option<ActiveQwen4Slot<'_>>> = (0..max_batch).map(|_| None).collect();

    loop {
        while let Ok(job) = rx.try_recv() {
            pending.push_back(job);
        }

        // BatchInkling2Engine only emits argmax tokens in step_batch, so leave non-greedy jobs
        // for single_engine once currently active greedy slots finish.
        for (slot_idx, slot_opt) in slots.iter_mut().enumerate() {
            if slot_opt.is_some() {
                continue;
            }
            if pending.front().is_some_and(|j| !j.sampling.is_greedy()) {
                break;
            }
            let Some(job) = pending.pop_front() else {
                break;
            };
            let guard = ActiveMetricGuard::acquire_from_queue(metrics);
            if job.tx.is_closed() {
                continue;
            }
            if job.prompt_tokens.is_empty() {
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                let _ = job
                    .tx
                    .send(StreamEvent::Error("prompt cannot be empty".to_string()));
                continue;
            }
            let prompt_len = job.prompt_tokens.len();
            if prompt_len >= max_context {
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                let _ = job.tx.send(StreamEvent::Error(format!(
                    "prompt is {prompt_len} tokens but engine context is {max_context}; raise LOOPY_INKLING2_CTX"
                )));
                continue;
            }
            let eff_max_tokens = job.max_tokens.max(1).min(max_context - prompt_len);

            let t_req = Instant::now();
            match engine.prefill_slot(slot_idx, &job.prompt_tokens, 1024, SamplingMode::Greedy) {
                Ok(out) => {
                    let ttft_ms = t_req.elapsed().as_secs_f64() * 1000.0;
                    let first_tok = out.next_token_id;
                    if eog_ids.contains(&first_tok) {
                        metrics.record_completion(prompt_len, 0, ttft_ms, 0.0);
                        let _ = job.tx.send(StreamEvent::Done {
                            finish_reason: StopReason::Eos,
                            prompt_tokens: prompt_len,
                            completion_tokens: 0,
                            ttft_ms,
                            decode_tok_s: 0.0,
                            stop_sequence: None,
                        });
                        let _ = engine.reset_slot(slot_idx);
                        continue;
                    }

                    let mut decoder = make_decoder(tokenizer, job.preserve_special_tags);
                    let mut stop_buf = StopBuffer::new(job.stop_sequences);
                    let piece = decoder.push(first_tok);
                    let mut stopped: Option<String> = None;
                    if !piece.is_empty() {
                        let (emit, hit) = stop_buf.push(&piece);
                        if !emit.is_empty() {
                            let _ = job.tx.send(StreamEvent::Delta(emit));
                        }
                        stopped = hit;
                    }

                    if eff_max_tokens <= 1 || stopped.is_some() {
                        let stopped =
                            finish_stream_text(&job.tx, &mut decoder, &mut stop_buf, stopped);
                        let reason = if stopped.is_some() {
                            StopReason::Stop
                        } else {
                            StopReason::Length
                        };
                        metrics.record_completion(prompt_len, 1, ttft_ms, 0.0);
                        let _ = job.tx.send(StreamEvent::Done {
                            finish_reason: reason,
                            prompt_tokens: prompt_len,
                            completion_tokens: 1,
                            ttft_ms,
                            decode_tok_s: 0.0,
                            stop_sequence: stopped,
                        });
                        let _ = engine.reset_slot(slot_idx);
                        continue;
                    }

                    *slot_opt = Some(ActiveQwen4Slot {
                        tx: job.tx,
                        prompt_tokens: prompt_len,
                        max_tokens: eff_max_tokens,
                        sampling: job.sampling,
                        sampler: Sampler::new(job.sampling),
                        generated_tokens: vec![first_tok],
                        next_tok: first_tok,
                        emitted: 1,
                        decoder,
                        stop_buf,
                        ttft_ms,
                        decode_start: Instant::now(),
                        _guard: guard,
                    });
                }
                Err(err) => {
                    metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                    let _ = job.tx.send(StreamEvent::Error(err.to_string()));
                    let _ = engine.reset_slot(slot_idx);
                }
            }
        }

        let mut active_pairs = Vec::with_capacity(max_batch);
        for (slot_idx, slot_opt) in slots.iter_mut().enumerate() {
            if let Some(s) = slot_opt {
                if s.tx.is_closed() {
                    *slot_opt = None;
                    let _ = engine.reset_slot(slot_idx);
                    continue;
                }
                active_pairs.push((slot_idx, s.next_tok));
            }
        }

        if active_pairs.is_empty() {
            break;
        }

        match engine.step_batch(&active_pairs) {
            Ok(step_out) => {
                for (slot_idx, tok) in step_out.slot_tokens {
                    let Some(mut s) = slots[slot_idx].take() else {
                        continue;
                    };

                    if eog_ids.contains(&tok) {
                        let stopped =
                            finish_stream_text(&s.tx, &mut s.decoder, &mut s.stop_buf, None);
                        let decode_secs = s.decode_start.elapsed().as_secs_f64();
                        let decode_tok_s = if decode_secs > 0.0 && s.emitted > 1 {
                            ((s.emitted - 1) as f64) / decode_secs
                        } else {
                            0.0
                        };
                        let reason = if stopped.is_some() {
                            StopReason::Stop
                        } else {
                            StopReason::Eos
                        };
                        metrics.record_completion(
                            s.prompt_tokens,
                            s.emitted,
                            s.ttft_ms,
                            decode_tok_s,
                        );
                        let _ = s.tx.send(StreamEvent::Done {
                            finish_reason: reason,
                            prompt_tokens: s.prompt_tokens,
                            completion_tokens: s.emitted,
                            ttft_ms: s.ttft_ms,
                            decode_tok_s,
                            stop_sequence: stopped,
                        });
                        let _ = engine.reset_slot(slot_idx);
                        continue;
                    }

                    s.emitted += 1;
                    s.generated_tokens.push(tok);
                    s.next_tok = tok;
                    let piece = s.decoder.push(tok);
                    let mut stopped: Option<String> = None;
                    if !piece.is_empty() {
                        let (emit, hit) = s.stop_buf.push(&piece);
                        if !emit.is_empty() {
                            let _ = s.tx.send(StreamEvent::Delta(emit));
                        }
                        stopped = hit;
                    }

                    if s.emitted >= s.max_tokens || stopped.is_some() || s.tx.is_closed() {
                        let stopped =
                            finish_stream_text(&s.tx, &mut s.decoder, &mut s.stop_buf, stopped);
                        let decode_secs = s.decode_start.elapsed().as_secs_f64();
                        let decode_tok_s = if decode_secs > 0.0 && s.emitted > 1 {
                            ((s.emitted - 1) as f64) / decode_secs
                        } else {
                            0.0
                        };
                        let reason = if stopped.is_some() {
                            StopReason::Stop
                        } else {
                            StopReason::Length
                        };
                        metrics.record_completion(
                            s.prompt_tokens,
                            s.emitted,
                            s.ttft_ms,
                            decode_tok_s,
                        );
                        let _ = s.tx.send(StreamEvent::Done {
                            finish_reason: reason,
                            prompt_tokens: s.prompt_tokens,
                            completion_tokens: s.emitted,
                            ttft_ms: s.ttft_ms,
                            decode_tok_s,
                            stop_sequence: stopped,
                        });
                        let _ = engine.reset_slot(slot_idx);
                    } else {
                        slots[slot_idx] = Some(s);
                    }
                }
            }
            Err(err) => {
                let err_msg = err.to_string();
                for (slot_idx, slot_opt) in slots.iter_mut().enumerate() {
                    if let Some(s) = slot_opt.take() {
                        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                        let _ = s.tx.send(StreamEvent::Error(err_msg.clone()));
                        let _ = engine.reset_slot(slot_idx);
                    }
                }
            }
        }
    }
}

#[cfg(not(target_os = "macos"))]
type GlimmerServeEngine = loopy_engine::CudaGlimmerEngine;
#[cfg(target_os = "macos")]
type GlimmerServeEngine = loopy_engine::MetalGlimmerEngine;

/// A single engine owns the live prefix and its bounded host cache. Request
/// cancellation is checked on every emitted token, including inside a tree.
pub fn spawn_glimmer_worker(
    mut engine: GlimmerServeEngine,
    tokenizer: Arc<Tokenizer>,
    stop_ids: Vec<u32>,
    draft_len: usize,
    metrics: Arc<ServerMetrics>,
) -> mpsc::Sender<InferenceJob> {
    let (tx, rx) = mpsc::channel::<InferenceJob>();
    std::thread::spawn(move || {
        for job in rx {
            let _guard = ActiveMetricGuard::acquire_from_queue(&metrics);
            if job.tx.is_closed() {
                continue;
            }
            let start = Instant::now();
            let mut decoder = make_decoder(&tokenizer, job.preserve_special_tags);
            let mut stops = StopBuffer::new(job.stop_sequences);
            let mut matched = None;
            let mut ttft_ms = None;
            let mut emitted = 0;
            let mut push = |piece: &str| {
                let (delta, hit) = stops.push(piece);
                matched = hit;
                (delta.is_empty() || job.tx.send(StreamEvent::Delta(delta)).is_ok()) && matched.is_none()
            };
            let result = crate::glimmer::backend::start_prompt(&mut engine, &job.prompt_tokens).and_then(|cached| {
                if cached > 0 && std::env::var("LOOPY_GLIMMER_CACHE_TRACE").as_deref() == Ok("1") {
                    eprintln!("[glimmer] reused {cached} tokens");
                }
                Ok(engine.generate_until(
                    &job.prompt_tokens[cached..], job.max_tokens, &stop_ids, draft_len, |tok| {
                        ttft_ms.get_or_insert_with(|| start.elapsed().as_secs_f64() * 1000.);
                        if job.tx.is_closed() || stop_ids.contains(&tok) {
                            return false;
                        }
                        emitted += 1;
                        let piece = decoder.push(tok);
                        piece.is_empty() || push(&piece)
                    },
                )?)
            });
            let (tokens, stats) = match result {
                Ok(out) => out,
                Err(err) => {
                    let _ = engine.reset();
                    metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                    let _ = job.tx.send(StreamEvent::Error(err.to_string()));
                    continue;
                }
            };
            if job.tx.is_closed() {
                continue;
            }
            if matched.is_none() {
                let (mut tail, hit) = stops.push(&decoder.finish());
                matched = hit;
                if matched.is_none() {
                    tail.push_str(&stops.finish());
                }
                if !tail.is_empty() {
                    let _ = job.tx.send(StreamEvent::Delta(tail));
                }
            }
            let reason = if matched.is_some() {
                StopReason::Stop
            } else if tokens.last().is_some_and(|t| stop_ids.contains(t)) {
                StopReason::Eos
            } else {
                StopReason::Length
            };
            let ttft_ms = ttft_ms.unwrap_or_default();
            let rate = stats.decode_tok_per_sec();
            metrics.record_completion(job.prompt_tokens.len(), emitted, ttft_ms, rate);
            let _ = job.tx.send(StreamEvent::Done {
                finish_reason: reason,
                prompt_tokens: job.prompt_tokens.len(),
                completion_tokens: emitted,
                ttft_ms,
                decode_tok_s: rate,
                stop_sequence: matched,
            });
        }
    });
    tx
}

/// Continuous-batching worker for Muse Glimmer (`--parallel 2..=64`).
/// Admits new requests into free KV slots, prefills each arrival via `prefill_slot`,
/// steps all active slots together in one CUDA-graph `step_batch` pass, and frees
/// finished or cancelled slots immediately.
pub fn spawn_glimmer_batch_worker(
    mut engine: GlimmerServeEngine,
    tokenizer: Arc<Tokenizer>,
    stop_ids: Vec<u32>,
    metrics: Arc<ServerMetrics>,
) -> mpsc::Sender<InferenceJob> {
    let (tx, rx) = mpsc::channel::<InferenceJob>();
    std::thread::spawn(move || {
        struct ActiveSlot<'a> {
            slot: usize,
            job: InferenceJob,
            _guard: ActiveMetricGuard,
            decoder: TokenStreamDecoder<'a>,
            stops: StopBuffer,
            next_tok: u32,
            emitted: usize,
            ttft_ms: f64,
            decode_start: Instant,
        }

        let max_batch = engine.max_batch();
        let ctx_len = engine.options().ctx_len;
        let mut free_slots: Vec<usize> = (0..max_batch).rev().collect();
        let mut active: Vec<ActiveSlot<'_>> = Vec::with_capacity(max_batch);

        fn finish_slot(
            mut s: ActiveSlot<'_>,
            reason: StopReason,
            matched: Option<String>,
            engine: &mut GlimmerServeEngine,
            free_slots: &mut Vec<usize>,
            metrics: &Arc<ServerMetrics>,
        ) {
            let _ = engine.reset_slot(s.slot);
            free_slots.push(s.slot);
            if s.job.tx.is_closed() {
                return;
            }
            let mut hit = matched;
            if hit.is_none() {
                let (mut tail, h) = s.stops.push(&s.decoder.finish());
                hit = h;
                if hit.is_none() {
                    tail.push_str(&s.stops.finish());
                }
                if !tail.is_empty() {
                    let _ = s.job.tx.send(StreamEvent::Delta(tail));
                }
            }
            let dec_secs = s.decode_start.elapsed().as_secs_f64();
            let rate = if dec_secs > 0.0 && s.emitted > 1 {
                (s.emitted - 1) as f64 / dec_secs
            } else {
                0.0
            };
            metrics.record_completion(s.job.prompt_tokens.len(), s.emitted, s.ttft_ms, rate);
            let _ = s.job.tx.send(StreamEvent::Done {
                finish_reason: if hit.is_some() { StopReason::Stop } else { reason },
                prompt_tokens: s.job.prompt_tokens.len(),
                completion_tokens: s.emitted,
                ttft_ms: s.ttft_ms,
                decode_tok_s: rate,
                stop_sequence: hit,
            });
        }

        fn admit<'a>(
            job: InferenceJob,
            engine: &mut GlimmerServeEngine,
            free_slots: &mut Vec<usize>,
            active: &mut Vec<ActiveSlot<'a>>,
            tokenizer: &'a Tokenizer,
            stop_ids: &[u32],
            ctx_len: usize,
            metrics: &Arc<ServerMetrics>,
        ) {
            let guard = ActiveMetricGuard::acquire_from_queue(metrics);
            if job.tx.is_closed() {
                return;
            }
            let Some(slot) = free_slots.pop() else {
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                let _ = job.tx.send(StreamEvent::Error("no free KV slot".to_string()));
                return;
            };
            if job.prompt_tokens.is_empty() || job.prompt_tokens.len() + job.max_tokens > ctx_len {
                free_slots.push(slot);
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                let _ = job.tx.send(StreamEvent::Error(format!(
                    "prompt ({}) + max_tokens ({}) exceeds ctx_size ({ctx_len})",
                    job.prompt_tokens.len(),
                    job.max_tokens
                )));
                return;
            }
            let start = Instant::now();
            if let Err(err) = engine.reset_slot(slot) {
                free_slots.push(slot);
                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                let _ = job.tx.send(StreamEvent::Error(err.to_string()));
                return;
            }
            let first = match engine.prefill_slot(slot, &job.prompt_tokens) {
                Ok(tok) => tok,
                Err(err) => {
                    let _ = engine.reset_slot(slot);
                    free_slots.push(slot);
                    metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                    let _ = job.tx.send(StreamEvent::Error(err.to_string()));
                    return;
                }
            };
            let ttft_ms = start.elapsed().as_secs_f64() * 1000.0;
            let decoder = make_decoder(tokenizer, job.preserve_special_tags);
            let stops = StopBuffer::new(job.stop_sequences.clone());
            let mut st = ActiveSlot {
                slot,
                job,
                _guard: guard,
                decoder,
                stops,
                next_tok: first,
                emitted: 0,
                ttft_ms,
                decode_start: Instant::now(),
            };
            if st.job.max_tokens == 0 || stop_ids.contains(&first) {
                let reason = if st.job.max_tokens == 0 { StopReason::Length } else { StopReason::Eos };
                finish_slot(st, reason, None, engine, free_slots, metrics);
                return;
            }
            st.emitted = 1;
            let piece = st.decoder.push(first);
            let (delta, hit) = st.stops.push(&piece);
            let send_ok = delta.is_empty() || st.job.tx.send(StreamEvent::Delta(delta)).is_ok();
            if !send_ok || hit.is_some() || st.emitted >= st.job.max_tokens {
                let reason = if hit.is_some() { StopReason::Stop } else { StopReason::Length };
                finish_slot(st, reason, hit, engine, free_slots, metrics);
                return;
            }
            active.push(st);
        }

        loop {
            if active.is_empty() {
                match rx.recv() {
                    Ok(job) => admit(job, &mut engine, &mut free_slots, &mut active, &tokenizer, &stop_ids, ctx_len, &metrics),
                    Err(_) => break,
                }
            }
            while !free_slots.is_empty() {
                match rx.try_recv() {
                    Ok(job) => admit(job, &mut engine, &mut free_slots, &mut active, &tokenizer, &stop_ids, ctx_len, &metrics),
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => break,
                }
            }
            if active.is_empty() {
                continue;
            }
            // Drop any cancelled streams before launching a decode step.
            let mut i = 0;
            while i < active.len() {
                if active[i].job.tx.is_closed() {
                    let s = active.swap_remove(i);
                    finish_slot(s, StopReason::Length, None, &mut engine, &mut free_slots, &metrics);
                } else {
                    i += 1;
                }
            }
            if active.is_empty() {
                continue;
            }
            let pairs: Vec<(usize, u32)> = active.iter().map(|s| (s.slot, s.next_tok)).collect();
            let results = match engine.step_batch(&pairs) {
                Ok(r) => r,
                Err(err) => {
                    let msg = err.to_string();
                    for s in active.drain(..) {
                        let _ = engine.reset_slot(s.slot);
                        free_slots.push(s.slot);
                        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                        let _ = s.job.tx.send(StreamEvent::Error(msg.clone()));
                    }
                    continue;
                }
            };
            let mut next_active = Vec::with_capacity(active.len());
            for (mut s, (_, tok)) in active.drain(..).zip(results.into_iter()) {
                if s.job.tx.is_closed() {
                    finish_slot(s, StopReason::Length, None, &mut engine, &mut free_slots, &metrics);
                    continue;
                }
                if stop_ids.contains(&tok) {
                    finish_slot(s, StopReason::Eos, None, &mut engine, &mut free_slots, &metrics);
                    continue;
                }
                s.next_tok = tok;
                s.emitted += 1;
                let piece = s.decoder.push(tok);
                let (delta, hit) = s.stops.push(&piece);
                let send_ok = delta.is_empty() || s.job.tx.send(StreamEvent::Delta(delta)).is_ok();
                if !send_ok || hit.is_some() || s.emitted >= s.job.max_tokens {
                    let reason = if hit.is_some() { StopReason::Stop } else { StopReason::Length };
                    finish_slot(s, reason, hit, &mut engine, &mut free_slots, &metrics);
                    continue;
                }
                next_active.push(s);
            }
            active = next_active;
        }
    });
    tx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn qwen4_canceled_jobs_are_removed_without_unbounded_retention() {
        let queue = Qwen4Queue::new();
        let worker_queue = Arc::clone(&queue);
        let worker = std::thread::spawn(move || {
            let _close_guard = Qwen4WorkerCloseGuard(Arc::clone(&worker_queue));
            while let Some(_use_batch) = worker_queue.next_batch_decision(true) {
                let _ = worker_queue.pop_next_live(false);
            }
        });

        let sender = Qwen4QueueSender(Arc::clone(&queue));
        let backend = ServeBackend::Qwen4Hybrid { tx: sender };
        let metrics = Arc::new(ServerMetrics::new());

        for _ in 0..512 {
            let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
            let job = InferenceJob {
                prompt_tokens: vec![1; 16 * 1024],
                max_tokens: 1,
                sampling: SamplingParams::greedy(),
                stop_sequences: vec![],
                preserve_special_tags: false,
                tx,
            };
            dispatch_job(&backend, &metrics, job, 1).ok().unwrap();
            drop(rx);
            tokio::time::timeout(Duration::from_secs(2), async {
                while metrics.queued_requests.load(Ordering::Acquire) != 0
                    || queue.live_jobs.load(Ordering::Acquire) != 0
                {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();
        }

        assert_eq!(metrics.queued_requests.load(Ordering::Acquire), 0);
        assert_eq!(queue.live_jobs.load(Ordering::Acquire), 0);
        assert_eq!(queue.len(), 0);
        assert_eq!(metrics.total_errors.load(Ordering::Relaxed), 0);

        drop(backend);
        worker.join().unwrap();
    }
}
