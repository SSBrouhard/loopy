use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::time::Instant;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBarrierScope, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLDispatchType, MTLSize,
};

use crate::buffer::{BufferView, MetalBuffer};
use crate::device::{MetalDevice, ResidencySet};
use crate::error::MetalError;

#[derive(Debug, Clone, Copy, Default)]
pub struct CommandTiming {
    pub gpu_ms: f64,
    pub kernel_ms: f64,
    pub wall_ms: f64,
}

#[derive(Debug, Clone, Default)]
pub struct StageStats {
    pub gpu_ms: f64,
    pub wall_ms: f64,
    pub calls: usize,
}

#[derive(Debug, Clone, Default)]
pub struct ProfileReport {
    pub stages: BTreeMap<String, StageStats>,
}

impl ProfileReport {
    pub fn total_gpu_ms(&self) -> f64 {
        self.stages.values().map(|s| s.gpu_ms).sum()
    }
}

pub struct CommandBatch<'a> {
    device: &'a MetalDevice,
    residency_set: Option<&'a ResidencySet>,
    extra_residency: Option<&'a ResidencySet>,
    cb: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    enc: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    start_instant: Instant,
    profile_stages: bool,
    concurrent: bool,
    profile: ProfileReport,
    suppress: std::cell::Cell<bool>,
}

impl<'a> CommandBatch<'a> {
    pub fn begin(
        device: &'a MetalDevice,
        residency_set: Option<&'a ResidencySet>,
        label: Option<&str>,
    ) -> Result<Self, MetalError> {
        Self::begin_with_mode(device, residency_set, label, false, false)
    }

    pub fn begin_profiled(
        device: &'a MetalDevice,
        residency_set: Option<&'a ResidencySet>,
        label: Option<&str>,
    ) -> Result<Self, MetalError> {
        Self::begin_with_mode(device, residency_set, label, true, false)
    }

    /// Begin a command batch backed by a concurrent compute command encoder (`MTLDispatchType::Concurrent`).
    /// Dispatches execute concurrently unless separated by `memory_barrier_buffers()`.
    pub fn begin_concurrent(
        device: &'a MetalDevice,
        residency_set: Option<&'a ResidencySet>,
        label: Option<&str>,
    ) -> Result<Self, MetalError> {
        Self::begin_with_mode(device, residency_set, label, false, true)
    }

    #[inline]
    pub fn add_residency_set(&mut self, set: &'a ResidencySet) {
        self.extra_residency = Some(set);
        if let Some(ref cb) = self.cb {
            if let Some(raw) = set.raw() {
                cb.useResidencySet(raw);
            }
        }
    }

    #[inline]
    pub fn is_concurrent(&self) -> bool {
        self.concurrent
    }

    fn begin_with_mode(
        device: &'a MetalDevice,
        residency_set: Option<&'a ResidencySet>,
        label: Option<&str>,
        profile_stages: bool,
        concurrent: bool,
    ) -> Result<Self, MetalError> {
        let (cb, enc) = Self::new_cb_and_encoder(device, residency_set, label, concurrent)?;
        Ok(Self {
            device,
            residency_set,
            extra_residency: None,
            cb: Some(cb),
            enc: Some(enc),
            start_instant: Instant::now(),
            profile_stages,
            concurrent,
            profile: ProfileReport::default(),
            suppress: std::cell::Cell::new(false),
        })
    }

    #[allow(clippy::type_complexity)]
    fn new_cb_and_encoder(
        device: &MetalDevice,
        residency_set: Option<&ResidencySet>,
        label: Option<&str>,
        concurrent: bool,
    ) -> Result<
        (
            Retained<ProtocolObject<dyn MTLCommandBuffer>>,
            Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
        ),
        MetalError,
    > {
        let cb = device
            .queue()
            .commandBufferWithUnretainedReferences()
            .or_else(|| device.queue().commandBuffer())
            .ok_or(MetalError::CommandBufferCreation)?;
        if let Some(l) = label {
            let s = NSString::from_str(l);
            cb.setLabel(Some(&s));
        }
        if let Some(rs) = residency_set {
            if let Some(raw) = rs.raw() {
                cb.useResidencySet(raw);
            }
        }
        let enc = if concurrent {
            cb.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
        } else {
            cb.computeCommandEncoder()
        }
        .ok_or(MetalError::ComputeEncoderCreation)?;
        Ok((cb, enc))
    }

    #[inline]
    fn encoder(&self) -> &ProtocolObject<dyn MTLComputeCommandEncoder> {
        self.enc.as_ref().expect("encoder active")
    }

    #[inline]
    pub fn set_pipeline(&self, pso: &ProtocolObject<dyn MTLComputePipelineState>) {
        self.encoder().setComputePipelineState(pso);
    }

    #[inline]
    pub fn set_buffer(&self, index: usize, buffer: &MetalBuffer, offset: usize) {
        unsafe {
            self.encoder()
                .setBuffer_offset_atIndex(Some(buffer.raw()), offset, index);
        }
    }

    #[inline]
    pub fn set_view(&self, index: usize, view: &BufferView) {
        unsafe {
            self.encoder()
                .setBuffer_offset_atIndex(Some(view.buffer.raw()), view.offset, index);
        }
    }

    #[inline]
    pub fn set_null_buffer(&self, index: usize) {
        unsafe {
            self.encoder().setBuffer_offset_atIndex(None, 0, index);
        }
    }

    #[inline]
    pub fn set_bytes<T: Copy>(&self, index: usize, value: &T) {
        let len = std::mem::size_of::<T>();
        let ptr = NonNull::from(value).cast::<c_void>();
        unsafe {
            self.encoder().setBytes_length_atIndex(ptr, len, index);
        }
    }

    #[inline]
    pub fn set_threadgroup_memory(&self, index: usize, length_bytes: usize) {
        unsafe {
            self.encoder()
                .setThreadgroupMemoryLength_atIndex(length_bytes, index);
        }
    }

    /// Timing experiments only: while set, dispatches are dropped (results become garbage).
    #[inline]
    pub fn set_suppress(&self, on: bool) {
        self.suppress.set(on);
    }

    #[inline]
    pub fn dispatch_threadgroups(&self, grid: [u32; 3], threads_per_tg: [u32; 3]) {
        if self.suppress.get() {
            return;
        }
        let g = MTLSize {
            width: grid[0] as usize,
            height: grid[1] as usize,
            depth: grid[2] as usize,
        };
        let t = MTLSize {
            width: threads_per_tg[0] as usize,
            height: threads_per_tg[1] as usize,
            depth: threads_per_tg[2] as usize,
        };
        self.encoder()
            .dispatchThreadgroups_threadsPerThreadgroup(g, t);
    }

    #[inline]
    pub fn dispatch_indirect(
        &self,
        indirect_buffer: &MetalBuffer,
        offset: usize,
        threads_per_tg: [u32; 3],
    ) {
        if self.suppress.get() {
            return;
        }
        let t = MTLSize {
            width: threads_per_tg[0] as usize,
            height: threads_per_tg[1] as usize,
            depth: threads_per_tg[2] as usize,
        };
        unsafe {
            self.encoder()
                .dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                    indirect_buffer.raw(),
                    offset,
                    t,
                );
        }
    }

    /// Record a buffer-scope memory barrier when backed by a concurrent encoder; no-op on serial encoders.
    #[inline]
    pub fn memory_barrier_buffers(&self) {
        if self.concurrent {
            self.encoder()
                .memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
    }

    /// Ends the current compute encoder and starts a new one (same dispatch type) in the same
    /// command buffer. Metal orders encoders by the hazards of the tracked buffers they touch, so
    /// work in the new encoder that shares no written buffer with the previous one may overlap it.
    pub fn split_encoder(&mut self) -> Result<(), MetalError> {
        if let Some(enc) = self.enc.take() {
            enc.endEncoding();
        }
        let cb = self.cb.as_ref().expect("command buffer active");
        let enc = if self.concurrent {
            cb.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
        } else {
            cb.computeCommandEncoder()
        }
        .ok_or(MetalError::ComputeEncoderCreation)?;
        self.enc = Some(enc);
        Ok(())
    }

    /// Record a stage timing boundary when profiling is enabled; zero-cost no-op otherwise.
    pub fn end_stage(&mut self, stage_name: &str) -> Result<(), MetalError> {
        if !self.profile_stages {
            return Ok(());
        }
        let wall_t0 = self.start_instant;
        if let Some(enc) = self.enc.take() {
            enc.endEncoding();
        }
        if let Some(cb) = self.cb.take() {
            cb.commit();
            cb.waitUntilCompleted();
            Self::check_cb_status(&cb)?;
            let gpu_ms = (cb.GPUEndTime() - cb.GPUStartTime()).max(0.0) * 1000.0;
            let wall_ms = wall_t0.elapsed().as_secs_f64() * 1000.0;
            let entry = self.profile.stages.entry(stage_name.to_string()).or_default();
            entry.gpu_ms += gpu_ms;
            entry.wall_ms += wall_ms;
            entry.calls += 1;
        }
        let (cb, enc) = Self::new_cb_and_encoder(
            self.device,
            self.residency_set,
            Some(stage_name),
            self.concurrent,
        )?;
        if let Some(extra) = self.extra_residency {
            if let Some(raw) = extra.raw() {
                cb.useResidencySet(raw);
            }
        }
        self.cb = Some(cb);
        self.enc = Some(enc);
        self.start_instant = Instant::now();
        Ok(())
    }

    /// Commits what is encoded so far, waits for the GPU and starts a new command buffer, so the
    /// CPU can read or write buffers in the middle of a batch. The caller sees one batch.
    /// `spin` polls the status for up to 5 ms before sleeping, which skips the wake-up delay of
    /// `waitUntilCompleted` when the wait is short.
    pub fn sync_point(&mut self, label: &str, spin: bool) -> Result<(), MetalError> {
        if let Some(enc) = self.enc.take() {
            enc.endEncoding();
        }
        if let Some(cb) = self.cb.take() {
            cb.commit();
            if spin {
                let t0 = Instant::now();
                while cb.status().0 < MTLCommandBufferStatus::Completed.0 && t0.elapsed().as_micros() < 5000 {
                    std::hint::spin_loop();
                }
            }
            cb.waitUntilCompleted();
            Self::check_cb_status(&cb)?;
        }
        let (cb, enc) = Self::new_cb_and_encoder(self.device, self.residency_set, Some(label), self.concurrent)?;
        if let Some(extra) = self.extra_residency {
            if let Some(raw) = extra.raw() {
                cb.useResidencySet(raw);
            }
        }
        self.cb = Some(cb);
        self.enc = Some(enc);
        Ok(())
    }

    fn check_cb_status(cb: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<(), MetalError> {
        let st = cb.status();
        if st != MTLCommandBufferStatus::Completed {
            let msg = cb
                .error()
                .map(|e| e.localizedDescription().to_string())
                .unwrap_or_else(|| "unknown Metal command buffer error".to_string());
            let label = cb.label().map(|l| l.to_string()).unwrap_or_default();
            let gpu_ms = (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3;
            let msg = format!("{msg} [command buffer '{label}', gpu {gpu_ms:.0} ms]");
            return Err(MetalError::CommandExecution {
                status: st.0,
                message: msg,
            });
        }
        Ok(())
    }

    /// Finish encoding commands without committing yet, returning a `PreparedCommandBatch` that can
    /// be committed later with near-zero CPU overhead.
    pub fn finish_encoding(mut self) -> PreparedCommandBatch {
        if let Some(enc) = self.enc.take() {
            enc.endEncoding();
        }
        let cb = self.cb.take().expect("command buffer active");
        PreparedCommandBatch {
            cb,
            profile: std::mem::take(&mut self.profile),
        }
    }

    /// Submit the command batch asynchronously without blocking the CPU.
    /// Call `PendingCommandBatch::wait()` later to await GPU completion and read timings.
    pub fn commit_async(mut self) -> Result<PendingCommandBatch, MetalError> {
        if let Some(enc) = self.enc.take() {
            enc.endEncoding();
        }
        let cb = self.cb.take().expect("command buffer active");
        cb.commit();
        Ok(PendingCommandBatch {
            cb,
            start_instant: self.start_instant,
            profile: std::mem::take(&mut self.profile),
        })
    }

    pub fn commit_and_wait(self) -> Result<(CommandTiming, ProfileReport), MetalError> {
        self.commit_async()?.wait()
    }
}

/// Pre-encoded Metal command buffer created via `CommandBatch::finish_encoding` and ready for
/// immediate submission via `commit_async`.
pub struct PreparedCommandBatch {
    cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    profile: ProfileReport,
}

impl PreparedCommandBatch {
    pub fn commit_async(self) -> Result<PendingCommandBatch, MetalError> {
        let start_instant = Instant::now();
        self.cb.commit();
        Ok(PendingCommandBatch {
            cb: self.cb,
            start_instant,
            profile: self.profile,
        })
    }
}

impl Drop for CommandBatch<'_> {
    fn drop(&mut self) {
        if let Some(enc) = self.enc.take() {
            enc.endEncoding();
        }
    }
}

/// In-flight Metal command buffer submitted via `CommandBatch::commit_async`.
pub struct PendingCommandBatch {
    cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    start_instant: Instant,
    profile: ProfileReport,
}

impl PendingCommandBatch {
    #[inline]
    pub fn is_completed(&self) -> bool {
        self.cb.status() == MTLCommandBufferStatus::Completed
    }

    pub fn wait(self) -> Result<(CommandTiming, ProfileReport), MetalError> {
        self.cb.waitUntilCompleted();
        CommandBatch::check_cb_status(&self.cb)?;
        let gpu_ms = (self.cb.GPUEndTime() - self.cb.GPUStartTime()).max(0.0) * 1000.0;
        let kernel_ms = (self.cb.kernelEndTime() - self.cb.kernelStartTime()).max(0.0) * 1000.0;
        let wall_ms = self.start_instant.elapsed().as_secs_f64() * 1000.0;
        Ok((
            CommandTiming {
                gpu_ms,
                kernel_ms,
                wall_ms,
            },
            self.profile,
        ))
    }
}
