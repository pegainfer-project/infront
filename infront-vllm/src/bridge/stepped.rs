//! The vLLM EngineCore bridge for step-driven engines.
//!
//! Translates each [`StepOutputs`] message into `EngineCoreOutputs` (one batch
//! when every sample logprobs payload shares a width, split by width when a
//! step mixes widths, since the wire packs a batch's sample logprobs into one
//! 2D array): the scheduler already batched the step, and each
//! [`RequestUpdate`] is already the per-request fold. Wall-clock timestamps
//! for the wire are rendered from the contract's monotonic `Instant`s against
//! a per-bridge anchor.

use std::collections::BTreeSet;
use std::collections::HashMap;
use std::time::Duration;
use std::time::Instant;

use anyhow::Context;
use anyhow::Result;
use anyhow::bail;
use infront_engine::KvCapacity;
use infront_engine::Request;
use infront_engine::RequestControl;
use infront_engine::RequestId;
use infront_engine::RequestUpdate;
use infront_engine::SchedulerHandle;
use infront_engine::StepOutputs;
use infront_engine::Terminal;
use log::debug;
use log::info;
use log::warn;
use tokio_util::sync::CancellationToken;
use vllm_engine_core_client::protocol::logprobs::Logprobs;
use vllm_engine_core_client::protocol::logprobs::MaybeWireLogprobs;
use vllm_engine_core_client::protocol::logprobs::PositionLogprobs;
use vllm_engine_core_client::protocol::output::EngineCoreEvent;
use vllm_engine_core_client::protocol::output::EngineCoreEventType;
use vllm_engine_core_client::protocol::output::EngineCoreFinishReason;
use vllm_engine_core_client::protocol::output::EngineCoreOutput;
use vllm_engine_core_client::protocol::output::RequestBatchOutputs;
use vllm_engine_core_client::protocol::output::StopReason;
use vllm_engine_core_client::protocol::request::EngineCoreRequest;
use vllm_engine_core_client::protocol::request::EngineCoreRequestType;
use vllm_engine_core_client::protocol::sampling::EngineCoreSamplingParams;
use vllm_engine_core_client::protocol::stats::PrefillStats;
use vllm_engine_core_client::protocol::stats::SchedulerStats;
use vllm_engine_core_client::protocol::tensor::WireNdArray;
use vllm_engine_core_client::protocol::utility::UtilityCallId;
use zeromq::ZmqMessage;
use zeromq::prelude::SocketRecv;

use super::BridgeLink;
use super::StatsTracker;
use super::connect_link;
use super::engine_output;
use super::now_secs_f64;
use super::send_outputs;
use super::send_refusal;
use super::send_utility_response;
use crate::history::GENERATION_PROMPT_TOKENS;
use crate::history::HISTORY_MARKS;
use crate::wire::convert_sampling;
use crate::wire::convert_stop_policy;
use crate::wire::requested_logprobs;
use crate::wire::requested_prompt_logprobs;
use crate::wire::to_wire_position_logprobs;
use crate::wire::to_wire_prompt_logprobs;
use crate::wire::wire_finish;

const OUTPUT_DRAIN_TIMEOUT: Duration = Duration::from_secs(1);

pub(crate) struct SteppedEngineBridge {
    pub(crate) input_address: String,
    pub(crate) output_address: String,
    pub(crate) scheduler: SchedulerHandle,
    pub(crate) kv_capacity: Option<KvCapacity>,
    pub(crate) max_model_len: u32,
    pub(crate) engine_index: u32,
    pub(crate) data_parallel_size: u32,
}

impl SteppedEngineBridge {
    pub(crate) async fn run(mut self, shutdown: CancellationToken) -> Result<()> {
        let engine_dead = CancellationToken::new();
        let mut steps = self
            .scheduler
            .take_steps()
            .context("partition step stream already taken")?;
        let mut tracker = StatsTracker::default();
        let Some(BridgeLink {
            mut input,
            output_tx,
            mut child_tasks,
        }) = connect_link(
            &self.input_address,
            &self.output_address,
            self.engine_index,
            self.data_parallel_size,
            self.max_model_len,
            self.kv_capacity,
            Some(engine_dead.clone()),
            &shutdown,
        )
        .await?
        else {
            return Ok(());
        };
        send_outputs(
            &output_tx,
            RequestBatchOutputs {
                engine_index: self.engine_index,
                scheduler_stats: Some(Box::new(self.stats(&mut tracker))),
                timestamp: now_secs_f64(),
                ..Default::default()
            }
            .into(),
        )?;

        let anchor = UnixAnchor::now();
        let mut streams: HashMap<RequestId, SteppedStream> = HashMap::new();
        let mut names: HashMap<String, RequestId> = HashMap::new();

        info!(
            "local vLLM engine {} stepped bridge connected: input={}, output={}, max_model_len={}",
            self.engine_index, self.input_address, self.output_address, self.max_model_len
        );

        let run_result = loop {
            tokio::select! {
                biased;
                () = shutdown.cancelled() => break Ok(()),
                joined = child_tasks.join_next(), if !child_tasks.is_empty() => {
                    if shutdown.is_cancelled() {
                        break Ok(());
                    }
                    break match joined {
                        Some(Ok((name, Ok(())))) => {
                            Err(anyhow::anyhow!("local engine {name} exited unexpectedly"))
                        }
                        Some(Ok((name, Err(error)))) => {
                            Err(error).with_context(|| format!("local engine {name} failed"))
                        }
                        Some(Err(error)) => {
                            Err(anyhow::anyhow!("local engine child task panicked: {error}"))
                        }
                        None => Err(anyhow::anyhow!("local engine child task set became empty")),
                    };
                }
                Some(step) = steps.recv() => {
                    if let Err(error) = self.dispatch_step(
                        step,
                        &anchor,
                        &mut streams,
                        &mut names,
                        &mut tracker,
                        &output_tx,
                    ) {
                        break Err(error).context("failed to dispatch local engine step");
                    }
                }
                () = self.scheduler.exited() => {
                    // Dispatch what the driver committed before it exited first.
                    if !steps.is_empty() {
                        continue;
                    }
                    break Err(anyhow::anyhow!("scheduler exited"));
                }
                recv = input.recv() => {
                    let message = match recv.context("failed to receive local engine request") {
                        Ok(message) => message,
                        Err(error) => break Err(error),
                    };
                    if let Err(error) = self.handle_message(
                        message,
                        &mut streams,
                        &mut names,
                        &output_tx,
                    ) {
                        break Err(error).context("failed to handle local engine request");
                    }
                }
            }
        };

        // Flip every in-flight request's abort flag so the scheduler retires
        // them on its next touch; dropping the partition handle afterwards
        // disconnects the submission channel and lets the driver drain out.
        for state in streams.values() {
            state.control.abort();
        }
        if run_result.is_err() {
            engine_dead.cancel();
        }
        drop(output_tx);
        // Deliver what is already queued, and after a failure the dead engine
        // notice, before stopping the link.
        if tokio::time::timeout(OUTPUT_DRAIN_TIMEOUT, async {
            while child_tasks.join_next().await.is_some() {}
        })
        .await
        .is_err()
        {
            warn!(
                "local engine {} output did not drain in time",
                self.engine_index
            );
        }
        child_tasks.abort_all();
        while child_tasks.join_next().await.is_some() {}

        run_result
    }

    /// Stats for an outgoing batch; the counter deltas run from the last
    /// batch stamped, not the last step run.
    fn stats(&self, tracker: &mut StatsTracker) -> SchedulerStats {
        tracker.stats(&self.scheduler.metrics())
    }

    fn dispatch_step(
        &self,
        step: StepOutputs,
        anchor: &UnixAnchor,
        streams: &mut HashMap<RequestId, SteppedStream>,
        names: &mut HashMap<String, RequestId>,
        tracker: &mut StatsTracker,
        output_tx: &tokio::sync::mpsc::UnboundedSender<
            vllm_engine_core_client::protocol::output::EngineCoreOutputs,
        >,
    ) -> Result<()> {
        let mut batches: Vec<(Option<usize>, Vec<EngineCoreOutput>, BTreeSet<String>)> = Vec::new();
        for update in step.updates {
            // No stream entry means the request was aborted or already
            // finished; late updates (including retire-window drop bombs) are
            // dropped.
            let Some(state) = streams.get_mut(&update.id) else {
                continue;
            };
            let id = update.id;
            let (output, terminated) = reduce_update(state, update, anchor);
            let finished = terminated.then(|| {
                let state = streams.remove(&id).expect("terminated stream present");
                names.remove(&state.request_id);
                state.request_id
            });
            let Some(output) = output else {
                debug_assert!(
                    finished.is_none(),
                    "terminated update always emits an output"
                );
                continue;
            };
            let width = sample_logprobs_width(&output);
            // Upstream packs a batch's sample logprobs into one rectangular
            // array, so outputs with different widths travel in separate
            // batches; outputs without sample logprobs ride in the first.
            let slot = match width {
                None => batches.first_mut(),
                Some(w) => batches
                    .iter_mut()
                    .find(|(batch_width, _, _)| *batch_width == Some(w) || batch_width.is_none()),
            };
            if let Some((batch_width, outputs, finished_requests)) = slot {
                if batch_width.is_none() {
                    *batch_width = width;
                }
                outputs.push(output);
                if let Some(request_id) = finished {
                    finished_requests.insert(request_id);
                }
            } else {
                batches.push((width, vec![output], finished.into_iter().collect()));
            }
        }

        let timestamp = now_secs_f64();
        let mut stats = Some(Box::new(self.stats(tracker)));
        if batches.is_empty() {
            return send_outputs(
                output_tx,
                RequestBatchOutputs {
                    engine_index: self.engine_index,
                    scheduler_stats: stats,
                    timestamp,
                    ..Default::default()
                }
                .into(),
            );
        }
        for (_, outputs, finished_requests) in batches {
            send_outputs(
                output_tx,
                RequestBatchOutputs {
                    engine_index: self.engine_index,
                    outputs,
                    finished_requests: (!finished_requests.is_empty()).then_some(finished_requests),
                    scheduler_stats: stats.take(),
                    timestamp,
                    weight_version: None,
                }
                .into(),
            )?;
        }
        Ok(())
    }

    fn handle_message(
        &self,
        message: ZmqMessage,
        streams: &mut HashMap<RequestId, SteppedStream>,
        names: &mut HashMap<String, RequestId>,
        output_tx: &tokio::sync::mpsc::UnboundedSender<
            vllm_engine_core_client::protocol::output::EngineCoreOutputs,
        >,
    ) -> Result<()> {
        let frames = message.into_vec();
        if frames.len() < 2 {
            bail!(
                "expected at least 2 local engine request frames, got {}",
                frames.len()
            );
        }

        match frames[0].as_ref() {
            ty if ty == EngineCoreRequestType::Add.to_frame().as_ref() => {
                let request = EngineCoreRequest::from_frames(&frames[1..])?;
                self.start_request(request, streams, names, output_tx)
            }
            ty if ty == EngineCoreRequestType::Abort.to_frame().as_ref() => {
                if frames.len() != 2 {
                    bail!("expected 2 local engine abort frames, got {}", frames.len());
                }
                let request_ids: Vec<String> =
                    vllm_engine_core_client::protocol::decode_msgpack(&frames[1])?;
                for request_id in request_ids {
                    // Drop our state first, then flip the abort flag (whose
                    // `Release` store orders after the removal); the
                    // scheduler's next touch retires the request, and any
                    // update already in flight finds no stream entry.
                    let Some(id) = names.remove(&request_id) else {
                        continue;
                    };
                    if let Some(state) = streams.remove(&id) {
                        state.control.abort();
                    }
                }
                Ok(())
            }
            ty if ty == EngineCoreRequestType::Utility.to_frame().as_ref() => {
                if frames.len() != 2 {
                    bail!(
                        "expected 2 local engine utility frames, got {}",
                        frames.len()
                    );
                }
                let (_client_index, call_id, method_name, _args): (
                    u32,
                    UtilityCallId,
                    String,
                    rmpv::Value,
                ) = rmp_serde::from_slice(&frames[1])?;
                send_utility_response(self.engine_index, output_tx, call_id, &method_name)
            }
            other => bail!("unsupported local engine request type frame: {other:?}"),
        }
    }

    fn start_request(
        &self,
        request: EngineCoreRequest,
        streams: &mut HashMap<RequestId, SteppedStream>,
        names: &mut HashMap<String, RequestId>,
        output_tx: &tokio::sync::mpsc::UnboundedSender<
            vllm_engine_core_client::protocol::output::EngineCoreOutputs,
        >,
    ) -> Result<()> {
        let EngineCoreRequest {
            request_id,
            prompt_token_ids,
            sampling_params,
            ..
        } = request;
        let (prompt_tokens, sampling_params) = match admissible(prompt_token_ids, sampling_params) {
            Ok(admitted) => admitted,
            Err(reason) => return send_refusal(self.engine_index, output_tx, request_id, reason),
        };

        let extra_arg = |key: &str| {
            sampling_params
                .extra_args
                .as_ref()
                .and_then(|args| args.get(key))
        };
        // The chat layer measured the generation prompt's token count at the
        // tail of a prompt only it saw as text; a count the prompt cannot hold
        // is no boundary.
        let history_tokens = extra_arg(GENERATION_PROMPT_TOKENS)
            .and_then(serde_json::Value::as_u64)
            .and_then(|tail| prompt_tokens.len().checked_sub(tail as usize));
        // The earlier turns' ends the chat layer measured, kept where they
        // fall inside this turn's history.
        let history_marks = extra_arg(HISTORY_MARKS)
            .and_then(serde_json::Value::as_array)
            .map(|marks| {
                marks
                    .iter()
                    .filter_map(serde_json::Value::as_u64)
                    .map(|m| m as usize)
                    .filter(|&m| m > 0 && history_tokens.is_some_and(|h| m < h))
                    .collect()
            })
            .unwrap_or_default();
        let control = self.scheduler.submit(Request {
            prompt_tokens,
            params: convert_sampling(&sampling_params),
            history_tokens,
            history_marks,
            stop_policy: convert_stop_policy(&sampling_params),
            max_tokens: sampling_params.max_tokens as usize,
            min_tokens: sampling_params.min_tokens as usize,
            logprobs: requested_logprobs(&sampling_params),
            prompt_logprobs: requested_prompt_logprobs(&sampling_params),
        });

        debug!("request {request_id} submitted as {}", control.id());
        names.insert(request_id.clone(), control.id());
        streams.insert(control.id(), SteppedStream::new(request_id, control));
        Ok(())
    }
}

/// Column width of an output's sample logprobs, when it carries rows.
fn sample_logprobs_width(output: &EngineCoreOutput) -> Option<usize> {
    match output.new_logprobs.as_ref()? {
        MaybeWireLogprobs::Direct(logprobs) => logprobs
            .positions
            .first()
            .map(|position| position.entries.len()),
        MaybeWireLogprobs::Wire(wire) => (wire.token_ranks.shape.first().copied().unwrap_or(0) > 0)
            .then(|| wire.logprob_token_ids.shape.get(1).copied())
            .flatten(),
    }
}

/// The request's prompt and sampling parameters, or why the contract cannot
/// serve it.
fn admissible(
    prompt: Option<WireNdArray>,
    params: Option<EngineCoreSamplingParams>,
) -> Result<(Vec<u32>, EngineCoreSamplingParams), String> {
    let prompt = prompt
        .ok_or("missing prompt_token_ids")?
        .to_u32_vec()
        .ok_or("invalid prompt_token_ids")?;
    let params = params.ok_or("missing sampling_params")?;
    match crate::wire::unsupported_request_params(&params) {
        Some(reason) => Err(reason),
        None => Ok((prompt, params)),
    }
}

/// Per-request demux state, keyed by the contract's [`RequestId`]; `names`
/// maps the vLLM wire's string request id back to it for aborts.
struct SteppedStream {
    request_id: String,
    control: RequestControl,
    /// Queued/Scheduled wire events, held until the request's first shipped
    /// output (a scheduled-only update produces no request output).
    first_token_events: Option<Vec<EngineCoreEvent>>,
    /// Set by `Scheduled`; a request refused or failed while still queued
    /// never prefilled and reports no prefill stats.
    prompt_tokens: Option<usize>,
    cached_tokens: usize,
    prefill_stats_sent: bool,
}

impl SteppedStream {
    fn new(request_id: String, control: RequestControl) -> Self {
        Self {
            request_id,
            control,
            first_token_events: None,
            prompt_tokens: None,
            cached_tokens: 0,
            prefill_stats_sent: false,
        }
    }

    fn fail_prompt(&mut self, error: &anyhow::Error) -> (Option<EngineCoreOutput>, bool) {
        warn!("request {} failed: {error:#}", self.request_id);
        self.control.abort();
        let output = engine_output(
            self.request_id.clone(),
            Vec::new(),
            None,
            Some(EngineCoreFinishReason::Error),
            Some(StopReason::Text(error.to_string())),
            self.first_token_events.take(),
            self.take_prefill_stats(),
        );
        (Some(output), true)
    }

    /// Prefill stats for the request's first shipped output. Built lazily so
    /// a `cached_tokens` fact arriving after `Scheduled` (chunked prefill
    /// reports it with the first chunk) still lands in the stats. Upstream
    /// invariant: computed + cached == prompt. `None` for a request that
    /// never reached `Scheduled`.
    fn take_prefill_stats(&mut self) -> Option<PrefillStats> {
        if self.prefill_stats_sent {
            return None;
        }
        let prompt_tokens = self.prompt_tokens?;
        self.prefill_stats_sent = true;
        Some(PrefillStats {
            num_prompt_tokens: prompt_tokens as u32,
            num_computed_tokens: prompt_tokens.saturating_sub(self.cached_tokens) as u32,
            num_cached_tokens: self.cached_tokens as u32,
            num_local_cached_tokens: self.cached_tokens as u32,
            num_external_cached_tokens: 0,
            num_cache_creation_tokens: 0,
        })
    }
}

/// Translate one request's step record into at most one wire output. A
/// record carrying only metadata (scheduled, cached) ships
/// nothing; its facts wait in `state` for the first real output. Returns
/// `(output, terminated)`.
fn reduce_update(
    state: &mut SteppedStream,
    update: RequestUpdate,
    anchor: &UnixAnchor,
) -> (Option<EngineCoreOutput>, bool) {
    if let Some(scheduled) = update.scheduled {
        state.first_token_events = Some(vec![
            EngineCoreEvent {
                r#type: EngineCoreEventType::Queued,
                timestamp: anchor.unix(scheduled.queued_at),
            },
            EngineCoreEvent {
                r#type: EngineCoreEventType::Scheduled,
                timestamp: anchor.unix(scheduled.scheduled_at),
            },
        ]);
        state.prompt_tokens = Some(scheduled.prompt_tokens);
    }
    if let Some(cached) = update.cached_tokens {
        state.cached_tokens = cached;
    }
    let prompt_logprobs = match update.prompt_echo.map(to_wire_prompt_logprobs).transpose() {
        Ok(payload) => payload.flatten(),
        Err(error) => return state.fail_prompt(&error),
    };

    let token_ids = update.tokens;
    let logprobs = update.logprobs.iter().any(Option::is_some).then(|| {
        MaybeWireLogprobs::Direct(Logprobs {
            positions: token_ids
                .iter()
                .zip(update.logprobs)
                .map(|(&id, logprob)| {
                    to_wire_position_logprobs(id, logprob).unwrap_or(PositionLogprobs {
                        entries: Vec::new(),
                    })
                })
                .collect(),
        })
    });

    let (finish_reason, stop_reason) = match update.terminal {
        None => (None, None),
        Some(Terminal::Finished { reason, .. }) => {
            let (finish, stop) = wire_finish(reason);
            (Some(finish), stop)
        }
        Some(Terminal::Rejected { reason, .. }) => {
            // The vLLM wire only carries a string; typed classification stops
            // here and the rendered message is what reaches the client.
            let message = reason.to_string();
            warn!("request {} rejected: {message}", state.request_id);
            (
                Some(EngineCoreFinishReason::Error),
                Some(StopReason::Text(message)),
            )
        }
        Some(Terminal::Failed { message, .. }) => {
            warn!("request {} failed: {message}", state.request_id);
            (
                Some(EngineCoreFinishReason::Error),
                Some(StopReason::Text(message)),
            )
        }
    };
    let terminated = finish_reason.is_some();

    if token_ids.is_empty() && prompt_logprobs.is_none() && !terminated {
        return (None, false);
    }

    let mut output = engine_output(
        state.request_id.clone(),
        token_ids,
        logprobs,
        finish_reason,
        stop_reason,
        state.first_token_events.take(),
        state.take_prefill_stats(),
    );
    output.new_prompt_logprobs_tensors = prompt_logprobs;
    (Some(output), terminated)
}

/// Renders the contract's monotonic timestamps as wall-clock floats for the
/// vLLM wire. One anchor per bridge: both readings taken together at startup,
/// so every rendered timestamp shares one clock base.
struct UnixAnchor {
    sys: f64,
    instant: Instant,
}

impl UnixAnchor {
    fn now() -> Self {
        Self {
            sys: now_secs_f64(),
            instant: Instant::now(),
        }
    }

    fn unix(&self, t: Instant) -> f64 {
        if t >= self.instant {
            self.sys + (t - self.instant).as_secs_f64()
        } else {
            self.sys - (self.instant - t).as_secs_f64()
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    use infront_engine::FinishReason;
    use infront_engine::PromptEcho;
    use infront_engine::RejectReason;
    use infront_engine::ScheduledInfo;
    use infront_engine::StopCause;
    use infront_engine::StopPolicy;
    use infront_engine::TokenLogprob;
    use infront_engine::scheduler_pair;
    use vllm_engine_core_client::protocol::output::EngineCoreOutputs;

    use super::*;

    fn request() -> Request {
        Request {
            prompt_tokens: vec![1, 2],
            params: infront_engine::SamplingParams::default(),
            history_tokens: None,
            history_marks: Vec::new(),
            stop_policy: StopPolicy::default(),
            max_tokens: 1,
            min_tokens: 0,
            logprobs: None,
            prompt_logprobs: None,
        }
    }

    #[test]
    fn unsupported_rejection_is_rendered_for_vllm() {
        let (handle, _backend) = scheduler_pair();
        let control = handle.submit(request());
        let mut stream = SteppedStream::new("unsupported".into(), control);
        let mut update = infront_engine::testing::empty_update(stream.control.id());
        update.terminal = Some(Terminal::Rejected {
            reason: RejectReason::Unsupported {
                feature: "kv_transfer".into(),
            },
            prompt_tokens: 2,
        });

        let (output, terminated) = reduce_update(&mut stream, update, &UnixAnchor::now());
        let output = output.expect("rejection produces a wire output");
        assert!(terminated);
        assert_eq!(output.finish_reason, Some(EngineCoreFinishReason::Error));
        assert_eq!(
            output.stop_reason,
            Some(StopReason::Text(
                "this engine does not support kv_transfer".into()
            ))
        );
        assert!(
            output.prefill_stats.is_none(),
            "a request refused while queued did no prefill"
        );
    }

    fn bridge(scheduler: SchedulerHandle) -> SteppedEngineBridge {
        SteppedEngineBridge {
            input_address: String::new(),
            output_address: String::new(),
            scheduler,
            kv_capacity: None,
            max_model_len: 128,
            engine_index: 0,
            data_parallel_size: 1,
        }
    }

    #[test]
    fn scheduled_and_metrics_only_steps_publish_load_without_request_outputs() {
        let (handle, backend) = scheduler_pair();
        let control = handle.submit(request());
        let mut scheduled = infront_engine::testing::empty_update(control.id());
        let now = Instant::now();
        scheduled.scheduled = Some(ScheduledInfo {
            queued_at: now,
            scheduled_at: now,
            prompt_tokens: 2,
        });
        let mut streams = HashMap::from([(
            control.id(),
            SteppedStream::new("scheduled".into(), control),
        )]);
        let bridge = bridge(handle);
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut tracker = StatsTracker::default();
        for (running, updates) in [(1, vec![scheduled]), (0, Vec::new())] {
            backend.publish_metrics(&infront_engine::SchedulerMetrics {
                num_running_reqs: running,
                ..Default::default()
            });
            bridge
                .dispatch_step(
                    StepOutputs { updates },
                    &UnixAnchor::now(),
                    &mut streams,
                    &mut HashMap::new(),
                    &mut tracker,
                    &tx,
                )
                .unwrap();
            let EngineCoreOutputs::RequestBatch(batch) = rx.try_recv().expect("load batch") else {
                panic!("expected scheduler stats");
            };
            assert!(batch.outputs.is_empty());
            let stats = batch.scheduler_stats.expect("scheduler stats");
            assert_eq!(stats.num_running_reqs, running);
        }
        assert!(rx.try_recv().is_err());
    }

    fn wire_request(completion: Option<i32>, prompt: Option<i32>) -> EngineCoreRequest {
        let mut params = EngineCoreSamplingParams::for_test();
        params.logprobs = completion;
        params.prompt_logprobs = prompt;
        EngineCoreRequest {
            request_id: "logprobs".into(),
            prompt_token_ids: Some(vec![9, 8].into()),
            sampling_params: Some(params),
            ..Default::default()
        }
    }

    #[test]
    fn negative_engine_core_logprob_counts_are_rejected_before_submission() {
        for (completion, prompt) in [(Some(-2), None), (None, Some(-2))] {
            let (handle, backend) = scheduler_pair();
            let bridge = bridge(handle);
            let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
            let mut streams = HashMap::new();
            bridge
                .start_request(
                    wire_request(completion, prompt),
                    &mut streams,
                    &mut HashMap::new(),
                    &tx,
                )
                .unwrap();
            assert!(streams.is_empty());
            assert!(!backend.has_pending_submission());
            let EngineCoreOutputs::RequestBatch(batch) = rx.try_recv().unwrap() else {
                panic!("expected a terminal request batch");
            };
            assert_eq!(batch.outputs.len(), 1);
            assert_eq!(batch.outputs[0].request_id, "logprobs");
            assert_eq!(
                batch.outputs[0].finish_reason,
                Some(EngineCoreFinishReason::Error)
            );
            assert!(
                matches!(
                    &batch.outputs[0].stop_reason,
                    Some(StopReason::Text(reason)) if reason.contains("negative logprob")
                ),
                "the refusal carries its reason: {:?}",
                batch.outputs[0].stop_reason
            );
        }
    }

    #[test]
    fn min_tokens_reaches_the_scheduler() {
        let (handle, mut backend) = scheduler_pair();
        let bridge = bridge(handle);
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let mut request = wire_request(None, None);
        let params = request.sampling_params.as_mut().expect("sampling params");
        (params.min_tokens, params.max_tokens) = (1, 1);
        bridge
            .start_request(request, &mut HashMap::new(), &mut HashMap::new(), &tx)
            .unwrap();
        let queued = backend.register_next().expect("submitted, not refused");
        assert_eq!(
            (queued.request.min_tokens, queued.request.max_tokens),
            (1, 1)
        );
    }

    fn prompt_update(id: RequestId, score: Option<TokenLogprob>) -> RequestUpdate {
        let mut update = infront_engine::testing::empty_update(id);
        update.prompt_echo = Some(PromptEcho {
            ids: vec![9, 8],
            logprobs: vec![None, score],
        });
        update
    }

    #[test]
    fn prompt_only_flushes_and_malformed_prompt_aborts_its_request() {
        let (handle, mut backend) = scheduler_pair();
        let bridge = bridge(handle);
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let mut streams = HashMap::new();
        bridge
            .start_request(
                wire_request(Some(0), Some(2)),
                &mut streams,
                &mut HashMap::new(),
                &tx,
            )
            .unwrap();
        let queued = backend.register_next().unwrap();
        assert_eq!(queued.request.logprobs, Some(0));
        assert_eq!(queued.request.prompt_logprobs, Some(2));
        let state = streams.get_mut(&queued.id).unwrap();
        let update = prompt_update(
            queued.id,
            Some(TokenLogprob {
                rank: 1,
                logprob: -0.5,
                top_logprobs: Vec::new(),
            }),
        );
        let (output, terminated) = reduce_update(state, update, &UnixAnchor::now());
        assert!(!terminated);
        let output = output.expect("prompt-only output must flush");
        assert!(output.new_token_ids.is_empty());
        assert!(output.new_prompt_logprobs_tensors.is_some());
        let malformed = prompt_update(queued.id, None);
        let (output, terminated) = reduce_update(state, malformed, &UnixAnchor::now());
        assert!(terminated);
        assert_eq!(
            output.unwrap().finish_reason,
            Some(EngineCoreFinishReason::Error)
        );
        assert!(backend.ledger().is_aborted(queued.id));
    }

    #[test]
    fn request_stop_maps_the_actual_token_and_preserves_its_logprob() {
        let id = RequestId::new(7);
        let control =
            infront_engine::testing::request_control(id, Arc::new(AtomicBool::new(false)));
        let mut state = SteppedStream::new("request-7".to_string(), control);

        let mut update = infront_engine::testing::empty_update(id);
        update.tokens = vec![11, 43];
        update.logprobs = vec![
            None,
            Some(TokenLogprob {
                rank: 1,
                logprob: -0.25,
                top_logprobs: vec![(43, -0.25), (44, -1.0)],
            }),
        ];
        update.terminal = Some(Terminal::Finished {
            reason: FinishReason::Stop(StopCause::Token(43)),
            prompt_tokens: 16,
            completion_tokens: 2,
        });

        let (output, terminated) = reduce_update(&mut state, update, &UnixAnchor::now());
        let output = output.expect("terminal output");

        assert!(terminated);
        assert_eq!(output.new_token_ids, vec![11, 43]);
        assert_eq!(output.finish_reason, Some(EngineCoreFinishReason::Stop));
        assert_eq!(output.stop_reason, Some(StopReason::TokenId(43)));

        let direct = match output.new_logprobs.expect("stop-token logprob") {
            MaybeWireLogprobs::Direct(direct) => direct,
            MaybeWireLogprobs::Wire(_) => panic!("expected direct logprobs"),
        };

        assert_eq!(direct.positions.len(), 2);
        assert_eq!(direct.positions[1].entries[0].token_id, 43);
        assert!((direct.positions[1].entries[0].logprob + 0.25).abs() < f32::EPSILON);
    }

    #[test]
    fn model_eos_has_no_wire_stop_reason() {
        let id = RequestId::new(8);
        let control =
            infront_engine::testing::request_control(id, Arc::new(AtomicBool::new(false)));
        let mut state = SteppedStream::new("request-8".to_string(), control);

        let mut update = infront_engine::testing::empty_update(id);
        update.tokens = vec![2];
        update.logprobs = vec![None];
        update.terminal = Some(Terminal::Finished {
            reason: FinishReason::Stop(StopCause::Eos(2)),
            prompt_tokens: 16,
            completion_tokens: 1,
        });

        let (output, terminated) = reduce_update(&mut state, update, &UnixAnchor::now());
        let output = output.expect("terminal output");

        assert!(terminated);
        assert_eq!(output.new_token_ids, vec![2]);
        assert_eq!(output.finish_reason, Some(EngineCoreFinishReason::Stop));
        assert_eq!(output.stop_reason, None);
    }

    #[test]
    fn mixed_sample_logprob_widths_split_into_encodable_batches() {
        let (handle, _backend) = scheduler_pair();
        let plain = handle.submit(request());
        let narrow = handle.submit(request());
        let wide = handle.submit(request());
        let mut streams = HashMap::from([
            (plain.id(), SteppedStream::new("plain".into(), plain)),
            (narrow.id(), SteppedStream::new("narrow".into(), narrow)),
            (wide.id(), SteppedStream::new("wide".into(), wide)),
        ]);
        let mut names: HashMap<String, RequestId> = streams
            .iter()
            .map(|(&id, stream)| (stream.request_id.clone(), id))
            .collect();

        let update_for = |name: &str, token: u32, logprob: Option<TokenLogprob>| {
            let id = names[name];
            let mut update = infront_engine::testing::empty_update(id);
            update.tokens = vec![token];
            update.logprobs = vec![logprob];
            update.terminal = Some(Terminal::Finished {
                reason: FinishReason::Length,
                prompt_tokens: 2,
                completion_tokens: 1,
            });
            update
        };
        let step = StepOutputs {
            updates: vec![
                update_for("plain", 1, None),
                update_for(
                    "narrow",
                    2,
                    Some(TokenLogprob {
                        rank: 1,
                        logprob: -0.1,
                        top_logprobs: Vec::new(),
                    }),
                ),
                update_for(
                    "wide",
                    3,
                    Some(TokenLogprob {
                        rank: 1,
                        logprob: -0.2,
                        top_logprobs: vec![(4, -0.5), (5, -1.0)],
                    }),
                ),
            ],
        };

        let bridge = bridge(handle);
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut tracker = StatsTracker::default();
        bridge
            .dispatch_step(
                step,
                &UnixAnchor::now(),
                &mut streams,
                &mut names,
                &mut tracker,
                &tx,
            )
            .unwrap();

        let mut decoded_ids = Vec::new();
        let mut stats_batches = 0;
        while let Ok(batch) = rx.try_recv() {
            let frames = batch
                .into_frames(usize::MAX)
                .expect("every split batch encodes packed_logprobs");
            let EngineCoreOutputs::RequestBatch(roundtripped) =
                EngineCoreOutputs::from_frames(&frames).expect("every split batch decodes")
            else {
                panic!("expected a request batch");
            };
            if roundtripped.scheduler_stats.is_some() {
                stats_batches += 1;
            }
            let finished = roundtripped.finished_requests.unwrap_or_default();
            for output in roundtripped.outputs {
                assert!(finished.contains(&output.request_id));
                decoded_ids.push(output.request_id);
            }
        }
        assert_eq!(stats_batches, 1, "scheduler stats are published once");
        assert_eq!(decoded_ids, vec!["plain", "narrow", "wide"]);
    }
}
