use std::ptr::NonNull;
use std::sync::Mutex;
use std::thread::ThreadId;

use infront_engine::PromptEcho;
use infront_engine::RequestId;
use infront_engine::RequestLedger;
use infront_engine::TokenLogprob;
use pyo3::exceptions::PyRuntimeError;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::types::PyFinishReason;
use crate::types::PyRejectReason;
use crate::types::PyTokenLogprob;

struct ScopedLedger {
    ptr: NonNull<RequestLedger>,
    owner_thread: ThreadId,
}

// SAFETY: `ScopedLedger` is only ever dereferenced on `owner_thread` while the
// owning `PyScheduler::step` borrow is alive (guarded by `LedgerGuard`), and
// the outer `Mutex` serializes access. Storing it behind `Mutex<Option<_>>`
// lets Python GC safely drop a stashed `RequestLedger` on any thread after
// `step()` returns without panicking.
unsafe impl Send for ScopedLedger {}

/// Scoped handle to the step's [`RequestLedger`].
///
/// Valid only for the duration of a single `Scheduler.step(ledger)` call on
/// the scheduler's thread. Retaining this object and calling methods after
/// `step()` returns raises `RuntimeError`.
#[pyclass(name = "RequestLedger", module = "infront._infront")]
pub(crate) struct PyRequestLedger {
    inner: Mutex<Option<ScopedLedger>>,
}

impl PyRequestLedger {
    pub(crate) fn new(ledger: &mut RequestLedger) -> Self {
        Self {
            inner: Mutex::new(Some(ScopedLedger {
                ptr: NonNull::from(ledger),
                owner_thread: std::thread::current().id(),
            })),
        }
    }

    pub(crate) fn invalidate(&self) {
        *self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    fn with_ref<T>(&self, f: impl FnOnce(&RequestLedger) -> T) -> PyResult<T> {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let scoped = guard.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err("RequestLedger cannot be used outside Scheduler.step()")
        })?;
        if std::thread::current().id() != scoped.owner_thread {
            return Err(PyRuntimeError::new_err(
                "RequestLedger cannot be used from another thread",
            ));
        }
        // SAFETY: `scoped.ptr` is live for the duration of `PyScheduler::step`,
        // cleared by `LedgerGuard::drop` before `step` returns, we are on
        // `owner_thread`, hold the mutex, and `f` never re-enters Python.
        let ledger = unsafe { scoped.ptr.as_ref() };
        Ok(f(ledger))
    }

    fn with_mut<T>(&self, f: impl FnOnce(&mut RequestLedger) -> T) -> PyResult<T> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let scoped = guard.as_mut().ok_or_else(|| {
            PyRuntimeError::new_err("RequestLedger cannot be used outside Scheduler.step()")
        })?;
        if std::thread::current().id() != scoped.owner_thread {
            return Err(PyRuntimeError::new_err(
                "RequestLedger cannot be used from another thread",
            ));
        }
        // SAFETY: Same invariants as `with_ref`; exclusive access is enforced
        // by holding `guard` while `f` executes without re-entering Python.
        let ledger = unsafe { scoped.ptr.as_mut() };
        Ok(f(ledger))
    }
}

/// Clears [`PyRequestLedger`]'s pointer on scope exit (normal return, Python
/// exception, or Rust unwind).
pub(crate) struct LedgerGuard<'py> {
    pub(crate) obj: Bound<'py, PyRequestLedger>,
}

impl Drop for LedgerGuard<'_> {
    fn drop(&mut self) {
        self.obj.borrow().invalidate();
    }
}

fn convert_logprobs(logprobs: Option<Vec<Option<PyTokenLogprob>>>) -> Vec<Option<TokenLogprob>> {
    logprobs
        .unwrap_or_default()
        .into_iter()
        .map(|entry| entry.map(|lp| lp.inner))
        .collect()
}

#[pymethods]
impl PyRequestLedger {
    /// Whether the frontend aborted this request.
    fn is_aborted(&self, req_id: u64) -> PyResult<bool> {
        self.with_ref(|ledger| ledger.is_aborted(RequestId::new(req_id)))
    }

    /// Whether the request account is open and admitted.
    fn is_active(&self, req_id: u64) -> PyResult<bool> {
        self.with_ref(|ledger| ledger.is_active(RequestId::new(req_id)))
    }

    /// Tokens shipped for this request so far, from the ledger's own tally.
    fn completion_tokens(&self, req_id: u64) -> PyResult<usize> {
        self.with_ref(|ledger| ledger.completion_tokens(RequestId::new(req_id)))
    }

    /// Admit a queued request.
    fn admit(&self, req_id: u64) -> PyResult<()> {
        self.with_mut(|ledger| ledger.admit(RequestId::new(req_id)))
    }

    /// Refuse a queued request at admission.
    fn reject(&self, req_id: u64, reason: PyRejectReason) -> PyResult<()> {
        let reason = reason.inner;
        self.with_mut(|ledger| ledger.reject(RequestId::new(req_id), reason))
    }

    /// Append committed tokens for an admitted request.
    ///
    /// `logprobs` may be omitted (`None`), empty, or parallel to `tokens`.
    #[pyo3(signature = (req_id, tokens, logprobs=None))]
    #[allow(clippy::needless_pass_by_value)]
    fn push_tokens(
        &self,
        req_id: u64,
        tokens: Vec<u32>,
        logprobs: Option<Vec<Option<PyTokenLogprob>>>,
    ) -> PyResult<()> {
        let logprobs = convert_logprobs(logprobs);
        if !logprobs.is_empty() && logprobs.len() != tokens.len() {
            return Err(PyValueError::new_err(format!(
                "logprobs length {} does not match tokens length {}",
                logprobs.len(),
                tokens.len()
            )));
        }
        self.with_mut(|ledger| ledger.push_tokens(RequestId::new(req_id), &tokens, &logprobs))
    }

    /// Report prompt tokens served from a prefix cache.
    fn set_cached_tokens(&self, req_id: u64, cached_tokens: usize) -> PyResult<()> {
        self.with_mut(|ledger| ledger.set_cached_tokens(RequestId::new(req_id), cached_tokens))
    }

    /// Echo the prompt back (echo mode) when prefill completes.
    #[pyo3(signature = (req_id, ids, logprobs=None))]
    fn echo_prompt(
        &self,
        req_id: u64,
        ids: Vec<u32>,
        logprobs: Option<Vec<Option<PyTokenLogprob>>>,
    ) -> PyResult<()> {
        let logprobs = match logprobs {
            Some(items) => {
                if items.len() != ids.len() {
                    return Err(PyValueError::new_err(format!(
                        "logprobs length {} does not match ids length {}",
                        items.len(),
                        ids.len()
                    )));
                }
                items
                    .into_iter()
                    .map(|entry| entry.map(|lp| lp.inner))
                    .collect()
            }
            None => vec![None; ids.len()],
        };
        let echo = PromptEcho { ids, logprobs };
        self.with_mut(|ledger| ledger.echo_prompt(RequestId::new(req_id), echo))
    }

    /// Finish an admitted request normally.
    fn finish(&self, req_id: u64, reason: PyFinishReason) -> PyResult<()> {
        self.with_mut(|ledger| ledger.finish(RequestId::new(req_id), reason.inner))
    }

    /// Fail a request (queued or admitted) with an engine-side error message.
    fn fail(&self, req_id: u64, message: &str) -> PyResult<()> {
        self.with_mut(|ledger| ledger.fail(RequestId::new(req_id), message))
    }

    /// Close an aborted request silently and discard buffered updates.
    fn retire(&self, req_id: u64) -> PyResult<()> {
        self.with_mut(|ledger| ledger.retire(RequestId::new(req_id)))
    }
}
