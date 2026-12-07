use std::sync::Arc;
use std::sync::Mutex;

use anyhow::Context;
use anyhow::Result;
use anyhow::anyhow;
use infront_engine::Engine;
use infront_engine::EngineInfo;
use infront_engine::LiveScheduler;
use infront_engine::QueuedRequest;
use infront_engine::RequestLedger;
use infront_engine::Scheduler;
use infront_engine::SchedulerMetrics;
use infront_engine::drive;
use infront_engine::scheduler_pair;
use pyo3::exceptions::PyTypeError;
use pyo3::exceptions::PyValueError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::PyList;
use pyo3::types::PyTuple;
use pyo3::types::PyType;
use tokio::sync::oneshot;

use crate::ledger::LedgerGuard;
use crate::ledger::PyRequestLedger;
use crate::types::PyEngineInfo;
use crate::types::PyRequest;
use crate::types::PySchedulerMetrics;

/// Either a pre-built Python scheduler object or a zero-argument factory to
/// invoke on the dedicated scheduler OS thread.
pub(crate) enum SchedulerSource {
    Instance(Py<PyAny>),
    Factory(Py<PyAny>),
}

/// Extract one or more scheduler sources from Python.
pub(crate) fn extract_sources(obj: &Bound<'_, PyAny>) -> PyResult<Vec<SchedulerSource>> {
    if let Ok(list) = obj.cast::<PyList>() {
        if list.is_empty() {
            return Err(PyValueError::new_err("scheduler list must not be empty"));
        }
        return list.iter().map(|item| classify_source(&item)).collect();
    }
    if let Ok(tuple) = obj.cast::<PyTuple>() {
        if tuple.is_empty() {
            return Err(PyValueError::new_err("scheduler tuple must not be empty"));
        }
        return tuple.iter().map(|item| classify_source(&item)).collect();
    }
    Ok(vec![classify_source(obj)?])
}

fn classify_source(obj: &Bound<'_, PyAny>) -> PyResult<SchedulerSource> {
    // A class (`isinstance(obj, type)`) carries unbound `submit`/`step`
    // functions on itself, so treat classes as zero-argument factories.
    if obj.is_instance_of::<PyType>() {
        return Ok(SchedulerSource::Factory(obj.clone().unbind()));
    }
    if obj.hasattr("submit")? && obj.hasattr("step")? {
        validate_scheduler(obj)?;
        return Ok(SchedulerSource::Instance(obj.clone().unbind()));
    }
    if obj.is_callable() {
        return Ok(SchedulerSource::Factory(obj.clone().unbind()));
    }
    Err(PyTypeError::new_err(
        "expected a scheduler object (with submit, step, and metrics methods) or a zero-argument factory",
    ))
}

fn validate_scheduler(obj: &Bound<'_, PyAny>) -> PyResult<()> {
    if obj.is_instance_of::<PyType>() {
        return Err(PyTypeError::new_err(
            "scheduler factory returned a class instead of a scheduler instance",
        ));
    }
    for method in ["submit", "step", "metrics"] {
        let attr = obj.getattr(method).map_err(|_| {
            PyTypeError::new_err(format!(
                "scheduler object is missing required method `{method}`"
            ))
        })?;
        if !attr.is_callable() {
            return Err(PyTypeError::new_err(format!(
                "scheduler attribute `{method}` must be callable"
            )));
        }
    }
    Ok(())
}

fn extract_engine_info(obj: &Bound<'_, PyAny>) -> PyResult<Option<PyEngineInfo>> {
    if !obj.hasattr("engine_info")? {
        return Ok(None);
    }
    let attr = obj.getattr("engine_info")?;
    if attr.is_none() {
        return Ok(None);
    }
    let value = if attr.is_callable() {
        attr.call0()?
    } else {
        attr
    };
    if value.is_none() {
        return Ok(None);
    }
    value.extract::<PyEngineInfo>().map(Some).map_err(|_| {
        PyTypeError::new_err("scheduler `engine_info` must return an EngineInfo or None")
    })
}

fn format_py_err(py: Python<'_>, err: &PyErr) -> anyhow::Error {
    let traceback = err
        .traceback(py)
        .and_then(|tb| tb.format().ok())
        .unwrap_or_default();
    if traceback.is_empty() {
        anyhow!("{err}")
    } else {
        anyhow!("{traceback}{err}")
    }
}

/// Rust [`Scheduler`] adapter forwarding to a Python object on its dedicated
/// driver thread.
struct PyScheduler {
    obj: Option<Py<PyAny>>,
    pending_error: Mutex<Option<anyhow::Error>>,
}

impl PyScheduler {
    fn new(obj: Py<PyAny>) -> Self {
        Self {
            obj: Some(obj),
            pending_error: Mutex::new(None),
        }
    }

    fn record_error(&self, err: anyhow::Error) {
        let mut slot = self
            .pending_error
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if slot.is_none() {
            *slot = Some(err);
        }
    }

    fn take_error(&self) -> Option<anyhow::Error> {
        self.pending_error
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
    }
}

impl Drop for PyScheduler {
    fn drop(&mut self) {
        if let Some(obj) = self.obj.take() {
            // Release the Python object on the scheduler's own thread so
            // thread-affine `__del__` hooks (e.g. CUDA resources) run here.
            Python::attach(|_| drop(obj));
        }
    }
}

impl Scheduler for PyScheduler {
    fn submit(&mut self, request: QueuedRequest) {
        if self
            .pending_error
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some()
        {
            return;
        }
        let Some(obj) = self.obj.as_ref() else {
            return;
        };
        let result = Python::attach(|py| -> Result<()> {
            let py_req =
                Bound::new(py, PyRequest::from(request)).map_err(|err| format_py_err(py, &err))?;
            obj.bind(py)
                .call_method1(intern!(py, "submit"), (py_req,))
                .map_err(|err| format_py_err(py, &err))?;
            Ok(())
        });
        if let Err(err) = result {
            self.record_error(err.context("Python scheduler submit() raised an exception"));
        }
    }

    fn step(&mut self, ledger: &mut RequestLedger) -> Result<()> {
        if let Some(err) = self.take_error() {
            return Err(err);
        }
        let Some(obj) = self.obj.as_ref() else {
            anyhow::bail!("Python scheduler was dropped");
        };
        Python::attach(|py| {
            let py_ledger = Bound::new(py, PyRequestLedger::new(ledger))
                .map_err(|err| format_py_err(py, &err))?;
            let guard = LedgerGuard { obj: py_ledger };
            let call_result = obj
                .bind(py)
                .call_method1(intern!(py, "step"), (&guard.obj,))
                .map_err(|err| format_py_err(py, &err));
            drop(guard);
            call_result.context("Python scheduler step() raised an exception")?;
            Ok(())
        })
    }

    fn metrics(&self) -> SchedulerMetrics {
        let Some(obj) = self.obj.as_ref() else {
            return SchedulerMetrics::default();
        };
        let result = Python::attach(|py| -> Result<SchedulerMetrics> {
            let value = obj
                .bind(py)
                .call_method0(intern!(py, "metrics"))
                .map_err(|err| format_py_err(py, &err))?;
            let metrics: PySchedulerMetrics = value
                .extract()
                .map_err(|err| format_py_err(py, &PyErr::from(err)))
                .context("Scheduler.metrics() must return a SchedulerMetrics instance")?;
            Ok(metrics.inner)
        });
        match result {
            Ok(metrics) => metrics,
            Err(err) => {
                log::error!("Python scheduler metrics() failed: {err:#}");
                self.record_error(err.context("Python scheduler metrics() raised an exception"));
                SchedulerMetrics::default()
            }
        }
    }
}

/// Spawn one dedicated OS thread per scheduler source, run factories on those
/// threads, and assemble the [`Engine`] once all are ready.
pub(crate) async fn build_engine(
    sources: Vec<SchedulerSource>,
    name: String,
    explicit_info: PyEngineInfo,
    startup_err: Arc<Mutex<Option<PyErr>>>,
) -> Result<Engine> {
    let count = sources.len();
    let mut pending = Vec::with_capacity(count);

    for (index, source) in sources.into_iter().enumerate() {
        let (handle, backend) = scheduler_pair();
        let (ready_tx, ready_rx) =
            oneshot::channel::<std::result::Result<Option<PyEngineInfo>, PyErr>>();
        let thread_name = if count == 1 {
            name.clone()
        } else {
            format!("{name}-{index}")
        };
        let join = std::thread::Builder::new()
            .name(thread_name)
            .spawn(move || {
                let init = Python::attach(|py| -> PyResult<(PyScheduler, Option<PyEngineInfo>)> {
                    let obj = match source {
                        SchedulerSource::Instance(instance) => instance,
                        SchedulerSource::Factory(factory) => {
                            let created = factory.bind(py).call0()?;
                            validate_scheduler(&created)?;
                            created.unbind()
                        }
                    };
                    let info = extract_engine_info(obj.bind(py))?;
                    Ok((PyScheduler::new(obj), info))
                });
                match init {
                    Ok((scheduler, info)) => {
                        if ready_tx.send(Ok(info)).is_err() {
                            return;
                        }
                        drive(scheduler, backend);
                    }
                    Err(err) => {
                        let _ = ready_tx.send(Err(err));
                    }
                }
            })
            .context("failed to spawn Python scheduler thread")?;
        pending.push((handle, join, ready_rx));
    }

    let mut schedulers = Vec::with_capacity(count);
    let mut reported_info = PyEngineInfo::default();
    let mut first_error: Option<anyhow::Error> = None;

    for (handle, join, ready_rx) in pending {
        match ready_rx.await {
            Ok(Ok(info)) => {
                if let Some(info) = info {
                    if reported_info.kv_capacity.is_none() {
                        reported_info.kv_capacity = info.kv_capacity;
                    }
                    if reported_info.servable_len.is_none() {
                        reported_info.servable_len = info.servable_len;
                    }
                }
                schedulers.push(LiveScheduler { handle, join });
            }
            Ok(Err(py_err)) => {
                let message = Python::attach(|py| format_py_err(py, &py_err));
                let mut slot = startup_err
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if slot.is_none() {
                    *slot = Some(py_err);
                }
                if first_error.is_none() {
                    first_error = Some(message);
                }
                let _ = join.join();
            }
            Err(_) => {
                if first_error.is_none() {
                    first_error = Some(anyhow!(
                        "scheduler thread exited before reporting readiness"
                    ));
                }
                let _ = join.join();
            }
        }
    }

    if let Some(err) = first_error {
        // Drop handles first so any already-started sibling threads see a
        // disconnected submission channel and exit promptly.
        let joins: Vec<_> = schedulers.into_iter().map(|live| live.join).collect();
        for join in joins {
            let _ = join.join();
        }
        return Err(err);
    }

    let info = EngineInfo {
        kv_capacity: explicit_info.kv_capacity.or(reported_info.kv_capacity),
        servable_len: explicit_info.servable_len.or(reported_info.servable_len),
    };
    Ok(Engine { schedulers, info })
}
