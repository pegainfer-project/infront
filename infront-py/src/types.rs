use std::num::NonZeroUsize;

use infront_engine::EosPolicy;
use infront_engine::FinishReason;
use infront_engine::KvCapacity;
use infront_engine::MAX_SPEC_TOKENS;
use infront_engine::PrefixCacheCounters;
use infront_engine::QueuedRequest;
use infront_engine::RejectReason;
use infront_engine::SamplingParams;
use infront_engine::SchedulerMetrics;
use infront_engine::SpecDecodeCounters;
use infront_engine::StopCause;
use infront_engine::StopPolicy;
use infront_engine::TokenLogprob;
use infront_vllm::Capabilities;
use infront_vllm::History;
use infront_vllm::ParserSelection;
use pyo3::exceptions::PyTypeError;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Sampling parameters carried on a [`PyRequest`].
#[pyclass(name = "SamplingParams", module = "infront._infront", from_py_object)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct PySamplingParams {
    pub(crate) inner: SamplingParams,
}

#[pymethods]
impl PySamplingParams {
    #[new]
    #[pyo3(signature = (temperature=0.0, top_k=-1, top_p=1.0, min_p=0.0, seed=None))]
    fn new(temperature: f32, top_k: i32, top_p: f32, min_p: f32, seed: Option<u64>) -> Self {
        Self {
            inner: SamplingParams {
                temperature,
                top_k,
                top_p,
                min_p,
                seed,
            },
        }
    }

    #[getter]
    fn temperature(&self) -> f32 {
        self.inner.temperature
    }

    #[getter]
    fn top_k(&self) -> i32 {
        self.inner.top_k
    }

    #[getter]
    fn top_p(&self) -> f32 {
        self.inner.top_p
    }

    #[getter]
    fn min_p(&self) -> f32 {
        self.inner.min_p
    }

    #[getter]
    fn seed(&self) -> Option<u64> {
        self.inner.seed
    }

    #[getter]
    fn is_greedy(&self) -> bool {
        self.inner.is_greedy()
    }

    fn __repr__(&self) -> String {
        let p = &self.inner;
        format!(
            "SamplingParams(temperature={}, top_k={}, top_p={}, min_p={}, seed={:?})",
            p.temperature, p.top_k, p.top_p, p.min_p, p.seed
        )
    }
}

/// Token-level cause of a normal stop finish.
#[pyclass(name = "StopCause", module = "infront._infront", from_py_object)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct PyStopCause {
    pub(crate) inner: StopCause,
}

#[pymethods]
#[allow(clippy::trivially_copy_pass_by_ref)]
impl PyStopCause {
    /// A primary or model-default EOS token.
    #[staticmethod]
    fn eos(token_id: u32) -> Self {
        Self {
            inner: StopCause::Eos(token_id),
        }
    }

    /// A token from the request's explicit stop-token set.
    #[staticmethod]
    fn token(token_id: u32) -> Self {
        Self {
            inner: StopCause::Token(token_id),
        }
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            StopCause::Eos(_) => "eos",
            StopCause::Token(_) => "token",
        }
    }

    #[getter]
    fn token_id(&self) -> u32 {
        match self.inner {
            StopCause::Eos(id) | StopCause::Token(id) => id,
        }
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        match self.inner {
            StopCause::Eos(id) => format!("StopCause.eos({id})"),
            StopCause::Token(id) => format!("StopCause.token({id})"),
        }
    }
}

/// Request-scoped token stopping policy.
#[pyclass(name = "StopPolicy", module = "infront._infront", from_py_object)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct PyStopPolicy {
    pub(crate) inner: StopPolicy,
}

#[pymethods]
impl PyStopPolicy {
    #[new]
    #[pyo3(signature = (eos_mode="model_default", eos_token_id=None, token_ids=Vec::new()))]
    fn new(eos_mode: &str, eos_token_id: Option<u32>, token_ids: Vec<u32>) -> PyResult<Self> {
        let eos = match (eos_mode, eos_token_id) {
            ("ignore", None) => EosPolicy::Ignore,
            ("ignore", Some(_)) => {
                return Err(PyValueError::new_err(
                    "eos_token_id must be None when eos_mode is 'ignore'",
                ));
            }
            ("model_default", None) => EosPolicy::ModelDefault,
            ("model_default", Some(_)) => {
                return Err(PyValueError::new_err(
                    "eos_token_id must be None when eos_mode is 'model_default'",
                ));
            }
            ("token", Some(id)) => EosPolicy::Token(id),
            ("token", None) => {
                return Err(PyValueError::new_err(
                    "eos_token_id is required when eos_mode is 'token'",
                ));
            }
            (other, _) => {
                return Err(PyValueError::new_err(format!(
                    "unknown eos_mode {other:?}; expected 'ignore', 'model_default', or 'token'"
                )));
            }
        };
        Ok(Self {
            inner: StopPolicy::new(eos, token_ids),
        })
    }

    #[getter]
    fn eos_mode(&self) -> &'static str {
        match self.inner.eos() {
            EosPolicy::Ignore => "ignore",
            EosPolicy::ModelDefault => "model_default",
            EosPolicy::Token(_) => "token",
        }
    }

    #[getter]
    fn eos_token_id(&self) -> Option<u32> {
        match self.inner.eos() {
            EosPolicy::Token(id) => Some(id),
            EosPolicy::Ignore | EosPolicy::ModelDefault => None,
        }
    }

    #[getter]
    fn token_ids(&self) -> Vec<u32> {
        self.inner.token_ids().to_vec()
    }

    /// Classify a token using vLLM's priority: EOS first, then explicit stop tokens.
    ///
    /// `model_eos` is consulted only when `eos_mode == "model_default"`. It may be
    /// `None` (no model EOS), a callable `(int) -> bool`, or any container supporting
    /// `token_id in model_eos` (such as a `set[int]`).
    #[pyo3(signature = (token_id, model_eos=None))]
    fn classify(
        &self,
        token_id: u32,
        model_eos: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Option<PyStopCause>> {
        let mut callback_err: Option<PyErr> = None;
        let cause = self.inner.classify(token_id, |id| {
            let Some(checker) = model_eos else {
                return false;
            };
            let result = if checker.is_callable() {
                checker.call1((id,)).and_then(|value| value.is_truthy())
            } else {
                checker.contains(id)
            };
            match result {
                Ok(matched) => matched,
                Err(err) => {
                    callback_err = Some(err);
                    false
                }
            }
        });
        if let Some(err) = callback_err {
            return Err(err);
        }
        Ok(cause.map(|inner| PyStopCause { inner }))
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!(
            "StopPolicy(eos_mode={:?}, eos_token_id={:?}, token_ids={:?})",
            self.eos_mode(),
            self.eos_token_id(),
            self.inner.token_ids(),
        )
    }
}

/// How a request ended normally.
#[pyclass(name = "FinishReason", module = "infront._infront", from_py_object)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct PyFinishReason {
    pub(crate) inner: FinishReason,
}

#[pymethods]
#[allow(clippy::trivially_copy_pass_by_ref)]
impl PyFinishReason {
    /// Reached `max_tokens`.
    #[staticmethod]
    fn length() -> Self {
        Self {
            inner: FinishReason::Length,
        }
    }

    /// Emitted a token matching a [`StopCause`].
    #[staticmethod]
    fn stop(cause: PyStopCause) -> Self {
        Self {
            inner: FinishReason::Stop(cause.inner),
        }
    }

    /// Shorthand for `FinishReason.stop(StopCause.eos(token_id))`.
    #[staticmethod]
    fn stop_eos(token_id: u32) -> Self {
        Self {
            inner: FinishReason::Stop(StopCause::Eos(token_id)),
        }
    }

    /// Shorthand for `FinishReason.stop(StopCause.token(token_id))`.
    #[staticmethod]
    fn stop_token(token_id: u32) -> Self {
        Self {
            inner: FinishReason::Stop(StopCause::Token(token_id)),
        }
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            FinishReason::Length => "length",
            FinishReason::Stop(_) => "stop",
        }
    }

    #[getter]
    fn cause(&self) -> Option<PyStopCause> {
        match self.inner {
            FinishReason::Length => None,
            FinishReason::Stop(inner) => Some(PyStopCause { inner }),
        }
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        match self.inner {
            FinishReason::Length => "FinishReason.length()".to_string(),
            FinishReason::Stop(StopCause::Eos(id)) => format!("FinishReason.stop_eos({id})"),
            FinishReason::Stop(StopCause::Token(id)) => format!("FinishReason.stop_token({id})"),
        }
    }
}

/// Why a request was refused at admission.
#[pyclass(name = "RejectReason", module = "infront._infront", from_py_object)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct PyRejectReason {
    pub(crate) inner: RejectReason,
}

#[pymethods]
impl PyRejectReason {
    #[staticmethod]
    fn context_length(prompt_tokens: usize, max_tokens: usize, limit: usize) -> Self {
        Self {
            inner: RejectReason::ContextLength {
                prompt_tokens,
                max_tokens,
                limit,
            },
        }
    }

    #[staticmethod]
    fn prefill_step_budget(prompt_tokens: usize, limit: usize) -> Self {
        Self {
            inner: RejectReason::PrefillStepBudget {
                prompt_tokens,
                limit,
            },
        }
    }

    #[staticmethod]
    fn echo_prefill_tokens(prompt_tokens: usize, limit: usize) -> Self {
        Self {
            inner: RejectReason::EchoPrefillTokens {
                prompt_tokens,
                limit,
            },
        }
    }

    #[staticmethod]
    fn kv_budget(prompt_tokens: usize, worst_case_tokens: usize) -> Self {
        Self {
            inner: RejectReason::KvBudget {
                prompt_tokens,
                worst_case_tokens,
            },
        }
    }

    #[staticmethod]
    fn unsupported(feature: String) -> Self {
        Self {
            inner: RejectReason::Unsupported { feature },
        }
    }

    fn __str__(&self) -> String {
        self.inner.to_string()
    }

    fn __repr__(&self) -> String {
        format!("RejectReason({:?})", self.inner.to_string())
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }
}

/// Per-token log-probability and top-k alternatives.
#[pyclass(name = "TokenLogprob", module = "infront._infront", from_py_object)]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PyTokenLogprob {
    pub(crate) inner: TokenLogprob,
}

#[pymethods]
impl PyTokenLogprob {
    #[new]
    #[pyo3(signature = (logprob, rank, top_logprobs=Vec::new()))]
    fn new(logprob: f32, rank: u32, top_logprobs: Vec<(u32, f32)>) -> Self {
        Self {
            inner: TokenLogprob {
                logprob,
                rank,
                top_logprobs,
            },
        }
    }

    #[getter]
    fn logprob(&self) -> f32 {
        self.inner.logprob
    }

    #[getter]
    fn rank(&self) -> u32 {
        self.inner.rank
    }

    #[getter]
    fn top_logprobs(&self) -> Vec<(u32, f32)> {
        self.inner.top_logprobs.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "TokenLogprob(logprob={}, rank={}, top_logprobs={:?})",
            self.inner.logprob, self.inner.rank, self.inner.top_logprobs
        )
    }
}

/// One submitted request handed to `Scheduler.submit(request)`.
#[pyclass(name = "Request", module = "infront._infront")]
pub(crate) struct PyRequest {
    id: u64,
    prompt_tokens: Vec<u32>,
    params: SamplingParams,
    history_tokens: Option<usize>,
    history_marks: Vec<usize>,
    stop_policy: StopPolicy,
    max_tokens: usize,
    min_tokens: usize,
    logprobs: Option<usize>,
    prompt_logprobs: Option<usize>,
}

impl From<QueuedRequest> for PyRequest {
    fn from(queued: QueuedRequest) -> Self {
        let r = queued.request;
        Self {
            id: queued.id.raw(),
            prompt_tokens: r.prompt_tokens,
            params: r.params,
            history_tokens: r.history_tokens,
            history_marks: r.history_marks,
            stop_policy: r.stop_policy,
            max_tokens: r.max_tokens,
            min_tokens: r.min_tokens,
            logprobs: r.logprobs,
            prompt_logprobs: r.prompt_logprobs,
        }
    }
}

#[pymethods]
impl PyRequest {
    #[getter]
    fn id(&self) -> u64 {
        self.id
    }

    #[getter]
    fn prompt_tokens(&self) -> Vec<u32> {
        self.prompt_tokens.clone()
    }

    #[getter]
    fn params(&self) -> PySamplingParams {
        PySamplingParams { inner: self.params }
    }

    #[getter]
    fn history_tokens(&self) -> Option<usize> {
        self.history_tokens
    }

    #[getter]
    fn history_marks(&self) -> Vec<usize> {
        self.history_marks.clone()
    }

    #[getter]
    fn stop_policy(&self) -> PyStopPolicy {
        PyStopPolicy {
            inner: self.stop_policy.clone(),
        }
    }

    #[getter]
    fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    #[getter]
    fn min_tokens(&self) -> usize {
        self.min_tokens
    }

    #[getter]
    fn logprobs(&self) -> Option<usize> {
        self.logprobs
    }

    #[getter]
    fn prompt_logprobs(&self) -> Option<usize> {
        self.prompt_logprobs
    }

    fn __repr__(&self) -> String {
        format!(
            "Request(id={}, prompt_len={}, max_tokens={}, min_tokens={})",
            self.id,
            self.prompt_tokens.len(),
            self.max_tokens,
            self.min_tokens,
        )
    }
}

/// Cumulative prefix-cache counters in prompt tokens.
#[pyclass(
    name = "PrefixCacheCounters",
    module = "infront._infront",
    from_py_object
)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct PyPrefixCacheCounters {
    pub(crate) inner: PrefixCacheCounters,
}

#[pymethods]
impl PyPrefixCacheCounters {
    #[new]
    #[pyo3(signature = (queries=0, hits=0, host_queries=0, host_hits=0, external_unspecified_hits=0))]
    fn new(
        queries: u64,
        hits: u64,
        host_queries: u64,
        host_hits: u64,
        external_unspecified_hits: u64,
    ) -> Self {
        Self {
            inner: PrefixCacheCounters {
                queries,
                hits,
                host_queries,
                host_hits,
                external_unspecified_hits,
            },
        }
    }

    #[getter]
    fn queries(&self) -> u64 {
        self.inner.queries
    }

    #[getter]
    fn hits(&self) -> u64 {
        self.inner.hits
    }

    #[getter]
    fn host_queries(&self) -> u64 {
        self.inner.host_queries
    }

    #[getter]
    fn host_hits(&self) -> u64 {
        self.inner.host_hits
    }

    #[getter]
    fn external_unspecified_hits(&self) -> u64 {
        self.inner.external_unspecified_hits
    }

    fn __repr__(&self) -> String {
        let c = &self.inner;
        format!(
            "PrefixCacheCounters(queries={}, hits={}, host_queries={}, host_hits={}, external_unspecified_hits={})",
            c.queries, c.hits, c.host_queries, c.host_hits, c.external_unspecified_hits
        )
    }
}

/// Cumulative speculative-decode acceptance counters.
#[pyclass(
    name = "SpecDecodeCounters",
    module = "infront._infront",
    from_py_object
)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct PySpecDecodeCounters {
    pub(crate) inner: SpecDecodeCounters,
}

#[pymethods]
impl PySpecDecodeCounters {
    #[new]
    #[pyo3(signature = (
        num_spec_tokens=0,
        num_drafts=0,
        num_draft_tokens=0,
        num_accepted_tokens=0,
        num_accepted_tokens_per_pos=None,
    ))]
    fn new(
        num_spec_tokens: usize,
        num_drafts: u64,
        num_draft_tokens: u64,
        num_accepted_tokens: u64,
        num_accepted_tokens_per_pos: Option<Vec<u64>>,
    ) -> PyResult<Self> {
        let mut inner = SpecDecodeCounters::new(num_spec_tokens)
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        inner.num_drafts = num_drafts;
        inner.num_draft_tokens = num_draft_tokens;
        inner.num_accepted_tokens = num_accepted_tokens;
        if let Some(per_pos) = num_accepted_tokens_per_pos {
            if per_pos.len() > MAX_SPEC_TOKENS {
                return Err(PyValueError::new_err(format!(
                    "num_accepted_tokens_per_pos length {} exceeds MAX_SPEC_TOKENS ({MAX_SPEC_TOKENS})",
                    per_pos.len()
                )));
            }
            for (dst, src) in inner.num_accepted_tokens_per_pos.iter_mut().zip(per_pos) {
                *dst = src;
            }
        }
        Ok(Self { inner })
    }

    /// Record one verify step's draft proposal and acceptance count.
    fn observe_draft(&mut self, num_draft_tokens: usize, num_accepted: usize) {
        self.inner.observe_draft(num_draft_tokens, num_accepted);
    }

    #[getter]
    fn num_spec_tokens(&self) -> u64 {
        self.inner.num_spec_tokens
    }

    #[getter]
    fn num_drafts(&self) -> u64 {
        self.inner.num_drafts
    }

    #[getter]
    fn num_draft_tokens(&self) -> u64 {
        self.inner.num_draft_tokens
    }

    #[getter]
    fn num_accepted_tokens(&self) -> u64 {
        self.inner.num_accepted_tokens
    }

    #[getter]
    fn num_accepted_tokens_per_pos(&self) -> Vec<u64> {
        let len = (self.inner.num_spec_tokens as usize).min(MAX_SPEC_TOKENS);
        self.inner.num_accepted_tokens_per_pos[..len].to_vec()
    }

    fn __repr__(&self) -> String {
        let c = &self.inner;
        format!(
            "SpecDecodeCounters(num_spec_tokens={}, num_drafts={}, num_draft_tokens={}, num_accepted_tokens={})",
            c.num_spec_tokens, c.num_drafts, c.num_draft_tokens, c.num_accepted_tokens
        )
    }
}

/// Metrics snapshot returned by `Scheduler.metrics()`.
#[pyclass(name = "SchedulerMetrics", module = "infront._infront", from_py_object)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct PySchedulerMetrics {
    pub(crate) inner: SchedulerMetrics,
}

#[pymethods]
impl PySchedulerMetrics {
    #[new]
    #[pyo3(signature = (
        kv_used_blocks=0,
        kv_total_blocks=0,
        num_running_reqs=0,
        num_waiting_reqs=0,
        spec_decode=None,
        prefix_cache=None,
    ))]
    #[allow(clippy::needless_pass_by_value)]
    fn new(
        kv_used_blocks: u64,
        kv_total_blocks: u64,
        num_running_reqs: u64,
        num_waiting_reqs: u64,
        spec_decode: Option<PyRef<'_, PySpecDecodeCounters>>,
        prefix_cache: Option<PyPrefixCacheCounters>,
    ) -> Self {
        Self {
            inner: SchedulerMetrics {
                kv_used_blocks,
                kv_total_blocks,
                num_running_reqs,
                num_waiting_reqs,
                spec_decode: spec_decode.map(|c| c.inner),
                prefix_cache: prefix_cache.map(|c| c.inner),
            },
        }
    }

    #[getter]
    fn kv_used_blocks(&self) -> u64 {
        self.inner.kv_used_blocks
    }

    #[getter]
    fn kv_total_blocks(&self) -> u64 {
        self.inner.kv_total_blocks
    }

    #[getter]
    fn num_running_reqs(&self) -> u64 {
        self.inner.num_running_reqs
    }

    #[getter]
    fn num_waiting_reqs(&self) -> u64 {
        self.inner.num_waiting_reqs
    }

    #[getter]
    fn spec_decode(&self) -> Option<PySpecDecodeCounters> {
        self.inner
            .spec_decode
            .map(|inner| PySpecDecodeCounters { inner })
    }

    #[getter]
    fn prefix_cache(&self) -> Option<PyPrefixCacheCounters> {
        self.inner
            .prefix_cache
            .map(|inner| PyPrefixCacheCounters { inner })
    }

    fn __repr__(&self) -> String {
        let m = &self.inner;
        format!(
            "SchedulerMetrics(kv_used_blocks={}, kv_total_blocks={}, num_running_reqs={}, num_waiting_reqs={})",
            m.kv_used_blocks, m.kv_total_blocks, m.num_running_reqs, m.num_waiting_reqs
        )
    }
}

/// KV pool capacity expressed as whole blocks of `block_size` tokens.
#[pyclass(name = "KvCapacity", module = "infront._infront", from_py_object)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct PyKvCapacity {
    pub(crate) inner: KvCapacity,
}

#[pymethods]
impl PyKvCapacity {
    #[new]
    fn new(total_blocks: usize, block_size: usize) -> PyResult<Self> {
        let block_size = NonZeroUsize::new(block_size)
            .ok_or_else(|| PyValueError::new_err("block_size must be at least 1"))?;
        Ok(Self {
            inner: KvCapacity {
                total_blocks,
                block_size,
            },
        })
    }

    #[getter]
    fn total_blocks(&self) -> usize {
        self.inner.total_blocks
    }

    #[getter]
    fn block_size(&self) -> usize {
        self.inner.block_size.get()
    }

    fn total_tokens(&self) -> usize {
        self.inner.total_tokens()
    }

    fn blocks_for(&self, tokens: usize) -> usize {
        self.inner.blocks_for(tokens)
    }

    fn __repr__(&self) -> String {
        format!(
            "KvCapacity(total_blocks={}, block_size={})",
            self.inner.total_blocks,
            self.inner.block_size.get()
        )
    }
}

/// Engine-wide capacity facts advertised to the frontend.
#[pyclass(name = "EngineInfo", module = "infront._infront", from_py_object)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PyEngineInfo {
    pub(crate) kv_capacity: Option<KvCapacity>,
    pub(crate) servable_len: Option<u32>,
}

#[pymethods]
impl PyEngineInfo {
    #[new]
    #[pyo3(signature = (kv_capacity=None, servable_len=None))]
    fn new(kv_capacity: Option<PyKvCapacity>, servable_len: Option<u32>) -> Self {
        Self {
            kv_capacity: kv_capacity.map(|c| c.inner),
            servable_len,
        }
    }

    #[getter]
    fn kv_capacity(&self) -> Option<PyKvCapacity> {
        self.kv_capacity.map(|inner| PyKvCapacity { inner })
    }

    #[getter]
    fn servable_len(&self) -> Option<u32> {
        self.servable_len
    }

    fn __repr__(&self) -> String {
        format!(
            "EngineInfo(kv_capacity={:?}, servable_len={:?})",
            self.kv_capacity, self.servable_len
        )
    }
}

/// What the engine serves beyond greedy generation.
#[pyclass(name = "Capabilities", module = "infront._infront", from_py_object)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct PyCapabilities {
    pub(crate) inner: Capabilities,
}

#[pymethods]
#[allow(clippy::trivially_copy_pass_by_ref)]
impl PyCapabilities {
    #[new]
    #[pyo3(signature = (logprobs=true, sampling=true))]
    fn new(logprobs: bool, sampling: bool) -> Self {
        Self {
            inner: Capabilities { logprobs, sampling },
        }
    }

    #[getter]
    fn logprobs(&self) -> bool {
        self.inner.logprobs
    }

    #[getter]
    fn sampling(&self) -> bool {
        self.inner.sampling
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!(
            "Capabilities(logprobs={}, sampling={})",
            self.inner.logprobs, self.inner.sampling
        )
    }
}

pub(crate) fn parse_history(value: &str) -> PyResult<History> {
    match value {
        "unmeasured" => Ok(History::Unmeasured),
        "boundary" => Ok(History::Boundary),
        "marks" => Ok(History::Marks),
        other => Err(PyValueError::new_err(format!(
            "unknown history mode {other:?}; expected 'unmeasured', 'boundary', or 'marks'"
        ))),
    }
}

pub(crate) fn parse_parser_selection(value: Option<&str>) -> PyResult<ParserSelection> {
    match value {
        None | Some("none") => Ok(ParserSelection::None),
        Some("auto") => Ok(ParserSelection::Auto),
        Some("") => Err(PyValueError::new_err(
            "tool_call_parser cannot be empty; use 'auto', 'none', or a parser name",
        )),
        Some(name) => Ok(ParserSelection::Explicit(name.to_string())),
    }
}

pub(crate) fn extract_path_or_str(obj: &Bound<'_, PyAny>) -> PyResult<String> {
    if let Ok(text) = obj.extract::<String>() {
        return Ok(text);
    }
    let os_module = obj.py().import("os")?;
    let path_obj = os_module.call_method1("fspath", (obj,))?;
    if let Ok(text) = path_obj.extract::<String>() {
        return Ok(text);
    }
    Err(PyTypeError::new_err(
        "model must be a str or os.PathLike[str]",
    ))
}
