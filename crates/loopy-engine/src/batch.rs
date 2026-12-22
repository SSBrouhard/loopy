use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use loopy_metal::{
    CommandBatch, LoopyKernels, MetalBuffer, MetalDevice, PipelineCache, ResidencySet,
    MOE_MAX_EXPERTS, MOE_MAX_TOP_K, MOE_MAX_VERIFY_TOKENS, MOE_PREFILL_MAX_PAIRS,
};

use crate::error::{EngineError, Result};
use crate::gemma4::{
    add_stage_bytes, encode_embed_and_layers, encode_lm_head_greedy, estimate_model_step_bytes,
    run_prefill, warm_batched_pipelines, warm_model_pipelines, AttentionKvMode, KvTargetMut,
    LastLayerRows, PrefillOutput, SamplingMode, ScratchBuffers,
};
use crate::kv_cache::{BatchedKvCache, DEFAULT_SWA_SLACK};
use crate::profiler::EngineProfile;
use crate::speculative::StopReason;
use crate::weights::ModelWeights;

pub const MAX_BATCH_SEQS: usize = 16;

#[derive(Clone, Debug)]
pub struct BatchEngineConfig {
    pub max_batch: usize,
    pub fp16_acc: bool,
    pub initial_full_kv_capacity: usize,
    pub swa_slack: usize,
    pub max_prefill_chunk: usize,
    pub precompile_shaders: bool,
    pub profile: bool,
}

impl Default for BatchEngineConfig {
    fn default() -> Self {
        Self {
            max_batch: 8,
            fp16_acc: false,
            initial_full_kv_capacity: 2048,
            swa_slack: DEFAULT_SWA_SLACK,
            max_prefill_chunk: 512,
            precompile_shaders: true,
            profile: EngineProfile::from_env().enabled,
        }
    }
}

#[derive(Clone, Debug)]
pub struct BatchStepOutput {
    pub slot_tokens: Vec<(usize, u32)>,
    pub gpu_ms: f64,
    pub wall_ms: f64,
}

#[derive(Clone, Debug)]
pub struct BatchStreamOutput {
    pub request_index: usize,
    pub slot: usize,
    pub prompt_tokens: usize,
    pub generated: Vec<u32>,
    pub ttft_ms: f64,
    pub finished: bool,
    pub stop_reason: StopReason,
}

#[derive(Clone, Debug)]
pub struct BatchRunStats {
    pub streams: Vec<BatchStreamOutput>,
    pub prefill_wall_ms: f64,
    pub decode_wall_ms: f64,
    pub decode_gpu_ms: f64,
    pub total_generated: usize,
    pub decode_tokens: usize,
    pub agg_decode_tok_per_sec: f64,
}

/// Multi-sequence batched Gemma 4 engine executing `1..=MAX_BATCH_SEQS` concurrent sequences
/// in a single command buffer per decode step via `qk_v_norm_rope_kv_write_batched` and
/// `attn_decode_batched`.
pub struct BatchGemma4Engine {
    device: MetalDevice,
    cache: Arc<PipelineCache>,
    kernels: LoopyKernels,
    weights: ModelWeights,
    kv: BatchedKvCache,
    scratch: ScratchBuffers,
    swa_slot_base_buf: Arc<MetalBuffer>,
    full_slot_base_buf: Arc<MetalBuffer>,
    seq_pos_buf: Arc<MetalBuffer>,
    meta_residency: ResidencySet,
    config: BatchEngineConfig,
    profile: EngineProfile,
}

impl Drop for BatchGemma4Engine {
    fn drop(&mut self) {
        self.meta_residency.end_residency();
        self.device.detach_residency_set(&self.meta_residency);
        self.scratch.residency.end_residency();
        self.device.detach_residency_set(&self.scratch.residency);
    }
}

impl BatchGemma4Engine {
    pub fn from_weights(weights: ModelWeights, config: BatchEngineConfig) -> Result<Self> {
        let gcfg = weights.config();
        if gcfg.has_ple() {
            if gcfg.is_moe() {
                return Err(EngineError::Unsupported(
                    "Gemma4EdgePle with MoE layers is not yet supported in BatchGemma4Engine".into(),
                ));
            }
            if weights.ple_global.is_none() || weights.layers.iter().any(|l| l.ple.is_none()) {
                return Err(EngineError::InvalidConfig(
                    "Gemma4EdgePle model is missing required PLE weights".into(),
                ));
            }
        }
        // The MoE shaders index fixed arrays by expert id and by top-k slot.
        gcfg.check_moe_limits("Metal", MOE_MAX_EXPERTS, MOE_MAX_TOP_K)?;
        let max_hd = gcfg.head_dim_swa.max(gcfg.head_dim_full);
        if max_hd < 32 || !max_hd.is_multiple_of(32) || max_hd > 512 {
            return Err(EngineError::InvalidConfig(format!(
                "unsupported head_dim={max_hd} (expected multiple of 32 in 32..=512)"
            )));
        }

        let max_batch = config.max_batch.clamp(1, MAX_BATCH_SEQS);
        let device = weights.device().clone();
        let cache = Arc::new(PipelineCache::new(device.clone()));
        let uses_q4q = weights.uses_q4q();
        if config.precompile_shaders {
            cache.precompile_all()?;
            if !uses_q4q {
                warm_model_pipelines(&cache, &weights, config.fp16_acc)?;
                warm_batched_pipelines(&cache, &weights, max_batch, config.fp16_acc)?;
            }
        }
        let kernels = LoopyKernels::new(Arc::clone(&cache), config.fp16_acc);

        let top_k = gcfg.n_experts_used.max(1);
        let max_moe_batch = if gcfg.is_moe() {
            MOE_PREFILL_MAX_PAIRS / top_k
        } else {
            config.max_prefill_chunk.max(max_batch)
        };
        let max_prefill_chunk = config
            .max_prefill_chunk
            .max(max_batch)
            .clamp(MOE_MAX_VERIFY_TOKENS, 512)
            .min(max_moe_batch.max(max_batch).max(MOE_MAX_VERIFY_TOKENS));
        let swa_slack = config.swa_slack.max(max_prefill_chunk);

        let kv = BatchedKvCache::new(
            device.clone(),
            gcfg,
            max_batch,
            config.initial_full_kv_capacity,
            swa_slack,
        )?;
        let max_decode_batch = max_batch.max(MOE_MAX_VERIFY_TOKENS);
        let mut scratch = ScratchBuffers::new(&device, gcfg, max_prefill_chunk, max_decode_batch)?;
        if uses_q4q {
            scratch.alloc_mlp_up(&device, gcfg)?;
        }

        let meta_bytes = max_batch * std::mem::size_of::<u32>();
        let swa_slot_base_buf = device.alloc_shared_zeroed(meta_bytes, Some("b_swa_base"))?;
        let full_slot_base_buf = device.alloc_shared_zeroed(meta_bytes, Some("b_full_base"))?;
        let seq_pos_buf = device.alloc_shared_zeroed(meta_bytes, Some("b_seq_pos"))?;
        let meta_residency = device.new_residency_set_or_null(4, Some("loopy_batch_meta"));
        meta_residency.add_buffers([&*swa_slot_base_buf, &*full_slot_base_buf, &*seq_pos_buf]);
        meta_residency.commit_and_pin();
        device.attach_residency_set(&meta_residency);

        let profile = EngineProfile::new(config.profile);
        Ok(Self {
            device,
            cache,
            kernels,
            weights,
            kv,
            scratch,
            swa_slot_base_buf,
            full_slot_base_buf,
            seq_pos_buf,
            meta_residency,
            config: BatchEngineConfig {
                max_batch,
                max_prefill_chunk,
                swa_slack,
                ..config
            },
            profile,
        })
    }

    pub fn max_batch(&self) -> usize {
        self.kv.max_batch()
    }

    pub fn device(&self) -> &MetalDevice {
        &self.device
    }

    pub fn pipeline_cache(&self) -> &Arc<PipelineCache> {
        &self.cache
    }

    pub fn weights(&self) -> &ModelWeights {
        &self.weights
    }

    pub fn kv(&self) -> &BatchedKvCache {
        &self.kv
    }

    pub fn profile(&self) -> &EngineProfile {
        &self.profile
    }

    pub fn clear_profile(&mut self) {
        self.profile.clear();
    }

    pub fn slot_len(&self, slot: usize) -> usize {
        self.kv.slot_len(slot)
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<()> {
        if slot >= self.kv.max_batch() {
            return Err(EngineError::InvalidArgument(format!(
                "slot {slot} out of range (max_batch={})",
                self.kv.max_batch()
            )));
        }
        self.kv.reset_slot(slot);
        Ok(())
    }

    pub fn clear(&mut self) {
        self.kv.clear();
    }

    pub fn prefill_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        chunk_size: usize,
        sampling_mode: SamplingMode,
    ) -> Result<PrefillOutput> {
        self.reset_slot(slot)?;
        self.prefill_slot_at(slot, tokens, 0, chunk_size, sampling_mode)
    }

    pub fn prefill_slot_at(
        &mut self,
        slot: usize,
        tokens: &[u32],
        start_pos: usize,
        chunk_size: usize,
        sampling_mode: SamplingMode,
    ) -> Result<PrefillOutput> {
        if slot >= self.kv.max_batch() {
            return Err(EngineError::InvalidArgument(format!(
                "slot {slot} out of range (max_batch={})",
                self.kv.max_batch()
            )));
        }
        let cur_len = self.kv.slot_len(slot);
        if start_pos > cur_len {
            return Err(EngineError::InvalidArgument(format!(
                "prefill start_pos={start_pos} exceeds slot {slot} kv_len={cur_len}"
            )));
        }
        if start_pos < cur_len {
            self.kv.set_slot_len(slot, start_pos);
        }
        run_prefill(
            &self.device,
            &self.kernels,
            &self.weights,
            &mut self.scratch,
            &mut self.profile,
            &mut KvTargetMut::Slot {
                kv: &mut self.kv,
                slot,
            },
            self.config.max_prefill_chunk,
            tokens,
            start_pos,
            chunk_size,
            sampling_mode,
        )
    }

    /// Runs ONE synchronous batched greedy decode step across all `(slot, input_token)` entries
    /// in `active` (`1 <= active.len() <= max_batch`).
    pub fn step_batch(&mut self, active: &[(usize, u32)]) -> Result<BatchStepOutput> {
        let n_tok = active.len();
        let max_batch = self.kv.max_batch();
        if n_tok == 0 || n_tok > max_batch {
            return Err(EngineError::InvalidArgument(format!(
                "step_batch requires 1..={max_batch} active slots, got {n_tok}"
            )));
        }

        let vocab = self.weights.config().vocab_size;
        let mut seen_mask = 0u32;
        let mut tokens = Vec::with_capacity(n_tok);
        let mut positions = Vec::with_capacity(n_tok);
        let mut max_pos = 0usize;

        for &(slot, tok) in active {
            if slot >= max_batch {
                return Err(EngineError::InvalidArgument(format!(
                    "slot {slot} out of range (max_batch={max_batch})"
                )));
            }
            let bit = 1u32 << slot;
            if (seen_mask & bit) != 0 {
                return Err(EngineError::InvalidArgument(format!(
                    "duplicate slot {slot} in step_batch"
                )));
            }
            seen_mask |= bit;
            if (tok as usize) >= vocab {
                return Err(EngineError::InvalidArgument(format!(
                    "token id {tok} out of vocab range ({vocab})"
                )));
            }
            let pos = self.kv.slot_len(slot);
            max_pos = max_pos.max(pos);
            positions.push(pos);
            tokens.push(tok);
        }

        self.kv.ensure_slot_capacity(max_pos + 1)?;
        let swa_cap = self.kv.swa_slot_capacity() as u32;
        let full_cap = self.kv.full_slot_capacity() as u32;

        let mut swa_bases = Vec::with_capacity(n_tok);
        let mut full_bases = Vec::with_capacity(n_tok);
        let mut seq_pos_u32 = Vec::with_capacity(n_tok);
        for (&(slot, _), &pos) in active.iter().zip(positions.iter()) {
            swa_bases.push((slot as u32) * swa_cap);
            full_bases.push((slot as u32) * full_cap);
            seq_pos_u32.push(pos as u32);
        }

        self.scratch.token_ids.write_slice(0, &tokens);
        self.swa_slot_base_buf.write_slice(0, &swa_bases);
        self.full_slot_base_buf.write_slice(0, &full_bases);
        self.seq_pos_buf.write_slice(0, &seq_pos_u32);

        let gcfg = self.weights.config();
        let d = gcfg.hidden_size;
        let eps = gcfg.rms_norm_eps;
        let profiling = self.profile.enabled;
        let mut stage_bytes = BTreeMap::new();
        let mut total_bytes = 0u64;

        let mut cmd = if profiling {
            CommandBatch::begin_profiled(
                &self.device,
                Some(self.weights.residency_set()),
                Some("loopy_batch_step"),
            )?
        } else {
            CommandBatch::begin_concurrent(
                &self.device,
                Some(self.weights.residency_set()),
                Some("loopy_batch_step"),
            )?
        };

        let h_final_view = self.scratch.h_final.view(0, n_tok * d * 4);
        let fuse_final = (!profiling).then_some(&h_final_view);
        let fused_final_norm = encode_embed_and_layers(
            &self.kernels,
            &self.weights,
            &self.scratch,
            AttentionKvMode::Batched {
                kv: &self.kv,
                swa_slot_base: &self.swa_slot_base_buf,
                full_slot_base: &self.full_slot_base_buf,
                seq_pos: &self.seq_pos_buf,
                active_positions: &positions,
            },
            &mut cmd,
            n_tok,
            profiling,
            fuse_final,
            LastLayerRows::All,
            &mut stage_bytes,
            &mut total_bytes,
        )?;

        let inp_view = self.scratch.inp_l.view(0, n_tok * d * 4);
        if !fused_final_norm {
            self.kernels.rmsnorm_simple(
                &cmd,
                &inp_view,
                Some(&self.weights.output_norm),
                &h_final_view,
                d as u32,
                n_tok as u32,
                eps,
            )?;
            cmd.memory_barrier_buffers();
        }

        let lm_bytes = encode_lm_head_greedy(
            &self.device,
            &self.kernels,
            &self.weights,
            &mut self.scratch,
            &cmd,
            &h_final_view,
            n_tok,
        )?;
        add_stage_bytes(&mut stage_bytes, &mut total_bytes, "LM Head", lm_bytes, profiling);
        if profiling {
            cmd.end_stage("LM Head")?;
        }

        let (timing, report) = cmd.commit_and_wait()?;
        for &(slot, _) in active {
            let p = self.kv.slot_len(slot);
            self.kv.set_slot_len(slot, p + 1);
        }

        self.profile
            .record_batch(timing, &report, &stage_bytes, total_bytes, n_tok);

        let next_toks = self.scratch.out_tokens.read_vec::<u32>(n_tok);
        let slot_tokens = active
            .iter()
            .zip(next_toks)
            .map(|(&(slot, _), tok)| (slot, tok))
            .collect();

        let (gpu_ms, wall_ms) = if profiling && !report.stages.is_empty() {
            (
                report.stages.values().map(|s| s.gpu_ms).sum(),
                report.stages.values().map(|s| s.wall_ms).sum(),
            )
        } else {
            (timing.gpu_ms, timing.wall_ms)
        };

        Ok(BatchStepOutput {
            slot_tokens,
            gpu_ms,
            wall_ms,
        })
    }

    pub fn estimate_batch_step_bytes(&self, positions: &[usize], include_lm_head: bool) -> u64 {
        let mut total = 0u64;
        for &pos in positions {
            total += estimate_model_step_bytes(&self.weights, 1, pos, false);
        }
        if include_lm_head {
            total += self.weights.lm_head().byte_size as u64;
        }
        total
    }

    /// Executes `prompts` with continuous batch scheduling across up to `max_batch` KV slots.
    /// When `prompts.len() > max_batch`, finished slots are immediately reused for queued prompts.
    pub fn generate_batch_greedy(
        &mut self,
        prompts: &[&[u32]],
        max_tokens: usize,
        eos_token_id: Option<u32>,
        stop_token_ids: &[u32],
        chunk_size: usize,
    ) -> Result<BatchRunStats> {
        if max_tokens == 0 {
            return Err(EngineError::InvalidArgument(
                "generate_batch_greedy requires max_tokens >= 1".to_string(),
            ));
        }
        for (i, p) in prompts.iter().enumerate() {
            if p.is_empty() {
                return Err(EngineError::InvalidArgument(format!(
                    "prompt {i} cannot be empty"
                )));
            }
        }
        if prompts.is_empty() {
            return Ok(BatchRunStats {
                streams: Vec::new(),
                prefill_wall_ms: 0.0,
                decode_wall_ms: 0.0,
                decode_gpu_ms: 0.0,
                total_generated: 0,
                decode_tokens: 0,
                agg_decode_tok_per_sec: 0.0,
            });
        }

        self.clear();
        let max_batch = self.kv.max_batch();
        let eff_chunk = if chunk_size == 0 {
            self.config.max_prefill_chunk
        } else {
            chunk_size.min(self.config.max_prefill_chunk)
        };

        struct ActiveSlot {
            request_index: usize,
            pending_tok: u32,
            generated: Vec<u32>,
            ttft_ms: f64,
            prompt_tokens: usize,
        }

        let mut slot_state: Vec<Option<ActiveSlot>> = (0..max_batch).map(|_| None).collect();
        let mut completed: Vec<Option<BatchStreamOutput>> = (0..prompts.len()).map(|_| None).collect();
        let mut next_req = 0usize;
        let t_batch_start = Instant::now();
        let mut prefill_wall_ms = 0.0f64;
        let mut decode_wall_ms = 0.0f64;
        let mut decode_gpu_ms = 0.0f64;
        let mut decode_tokens = 0usize;

        let check_stop = |tok: u32| -> Option<StopReason> {
            if eos_token_id == Some(tok) {
                Some(StopReason::Eos)
            } else if stop_token_ids.contains(&tok) {
                Some(StopReason::Stop)
            } else {
                None
            }
        };

        loop {
            for (slot, entry) in slot_state.iter_mut().enumerate() {
                while entry.is_none() && next_req < prompts.len() {
                    let req_idx = next_req;
                    next_req += 1;
                    let prompt = prompts[req_idx];
                    let t0 = Instant::now();
                    let out = self.prefill_slot(slot, prompt, eff_chunk, SamplingMode::Greedy)?;
                    let pf_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let ttft_ms = t_batch_start.elapsed().as_secs_f64() * 1000.0;
                    prefill_wall_ms += pf_ms;

                    let first_tok = out.next_token_id;
                    let stop_hit = check_stop(first_tok);
                    if stop_hit.is_some() || max_tokens == 1 {
                        completed[req_idx] = Some(BatchStreamOutput {
                            request_index: req_idx,
                            slot,
                            prompt_tokens: prompt.len(),
                            generated: vec![first_tok],
                            ttft_ms,
                            finished: true,
                            stop_reason: stop_hit.unwrap_or(StopReason::Length),
                        });
                        self.reset_slot(slot)?;
                    } else {
                        *entry = Some(ActiveSlot {
                            request_index: req_idx,
                            pending_tok: first_tok,
                            generated: vec![first_tok],
                            ttft_ms,
                            prompt_tokens: prompt.len(),
                        });
                    }
                }
            }

            let active: Vec<(usize, u32)> = slot_state
                .iter()
                .enumerate()
                .filter_map(|(slot, s)| s.as_ref().map(|a| (slot, a.pending_tok)))
                .collect();
            if active.is_empty() {
                break;
            }

            let t_dec = Instant::now();
            let step = self.step_batch(&active)?;
            decode_wall_ms += t_dec.elapsed().as_secs_f64() * 1000.0;
            decode_gpu_ms += step.gpu_ms;
            decode_tokens += step.slot_tokens.len();

            for (slot, next_tok) in step.slot_tokens {
                let finish_reason = {
                    let st = slot_state[slot].as_mut().expect("active slot present");
                    st.generated.push(next_tok);
                    st.pending_tok = next_tok;
                    if let Some(sr) = check_stop(next_tok) {
                        Some(sr)
                    } else if st.generated.len() >= max_tokens {
                        Some(StopReason::Length)
                    } else {
                        None
                    }
                };
                if let Some(reason) = finish_reason {
                    let st = slot_state[slot].take().expect("active slot present");
                    completed[st.request_index] = Some(BatchStreamOutput {
                        request_index: st.request_index,
                        slot,
                        prompt_tokens: st.prompt_tokens,
                        generated: st.generated,
                        ttft_ms: st.ttft_ms,
                        finished: true,
                        stop_reason: reason,
                    });
                    self.reset_slot(slot)?;
                }
            }
        }

        let streams: Vec<BatchStreamOutput> = completed
            .into_iter()
            .enumerate()
            .map(|(i, s)| s.unwrap_or_else(|| panic!("missing completed stream {i}")))
            .collect();
        let total_generated = streams.iter().map(|s| s.generated.len()).sum();
        let agg_decode_tok_per_sec = if decode_wall_ms > 0.0 {
            (decode_tokens as f64) / (decode_wall_ms * 1e-3)
        } else {
            0.0
        };

        Ok(BatchRunStats {
            streams,
            prefill_wall_ms,
            decode_wall_ms,
            decode_gpu_ms,
            total_generated,
            decode_tokens,
            agg_decode_tok_per_sec,
        })
    }
}
