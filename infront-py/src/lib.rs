//! Python bindings for `infront`: serve a Python `Scheduler` behind vLLM's
//! Rust OpenAI-compatible frontend.

mod bridge;
mod ledger;
mod types;

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::Mutex;

use infront_vllm::ServeOptions;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use tokio_util::sync::CancellationToken;

use crate::bridge::build_engine;
use crate::bridge::extract_sources;
use crate::ledger::PyRequestLedger;
use crate::types::PyCapabilities;
use crate::types::PyEngineInfo;
use crate::types::PyFinishReason;
use crate::types::PyKvCapacity;
use crate::types::PyPrefixCacheCounters;
use crate::types::PyRejectReason;
use crate::types::PyRequest;
use crate::types::PySamplingParams;
use crate::types::PySchedulerMetrics;
use crate::types::PySpecDecodeCounters;
use crate::types::PyStopCause;
use crate::types::PyStopPolicy;
use crate::types::PyTokenLogprob;
use crate::types::extract_path_or_str;
use crate::types::parse_history;
use crate::types::parse_parser_selection;

/// Cooperative shutdown token for [`serve`].
///
/// Pass an instance to `serve(..., shutdown=token)` and call `token.cancel()`
/// from another thread to wind the server down gracefully.
#[pyclass(name = "ShutdownToken", module = "infront._infront", from_py_object)]
#[derive(Clone, Default)]
struct PyShutdownToken {
    inner: CancellationToken,
}

#[pymethods]
impl PyShutdownToken {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    /// Signal the server to shut down gracefully.
    fn cancel(&self) {
        self.inner.cancel();
    }

    /// Whether `cancel()` has been called.
    #[getter]
    fn is_cancelled(&self) -> bool {
        self.inner.is_cancelled()
    }

    fn __repr__(&self) -> String {
        format!("ShutdownToken(is_cancelled={})", self.inner.is_cancelled())
    }
}

/// Serve one or more Python schedulers behind vLLM's Rust OpenAI frontend.
///
/// Blocks the calling thread (with the GIL released) until `shutdown` is
/// cancelled, Ctrl-C is received (when `handle_ctrl_c=True`), or the server
/// exits with an error.
#[pyfunction]
#[pyo3(signature = (
    scheduler,
    *,
    model,
    served_model_names=None,
    host="0.0.0.0",
    port=8000,
    max_model_len=None,
    capabilities=None,
    history="unmeasured",
    tool_call_parser=Some("auto"),
    kv_capacity=None,
    servable_len=None,
    name="infront-py",
    shutdown=None,
    handle_ctrl_c=true,
))]
#[allow(clippy::needless_pass_by_value)]
fn serve(
    py: Python<'_>,
    scheduler: &Bound<'_, PyAny>,
    model: &Bound<'_, PyAny>,
    served_model_names: Option<Vec<String>>,
    host: &str,
    port: u16,
    max_model_len: Option<u32>,
    capabilities: Option<PyCapabilities>,
    history: &str,
    tool_call_parser: Option<&str>,
    kv_capacity: Option<PyKvCapacity>,
    servable_len: Option<u32>,
    name: &str,
    shutdown: Option<PyShutdownToken>,
    handle_ctrl_c: bool,
) -> PyResult<()> {
    let sources = extract_sources(scheduler)?;
    let engine_count = NonZeroUsize::new(sources.len()).expect("extract_sources is non-empty");
    let model = extract_path_or_str(model)?;
    let history = parse_history(history)?;
    let tool_call_parser = parse_parser_selection(tool_call_parser)?;

    let mut options = ServeOptions::new(model);
    if let Some(names) = served_model_names {
        options.served_model_names = names;
    }
    options.host = host.to_string();
    options.port = port;
    options.max_model_len = max_model_len;
    options.engine_count = engine_count;
    options.capabilities = capabilities.map_or_else(Default::default, |c| c.inner);
    options.history = history;
    options.tool_call_parser = tool_call_parser;

    let explicit_info = PyEngineInfo {
        kv_capacity: kv_capacity.map(|c| c.inner),
        servable_len,
    };
    let name = name.to_string();
    let token = shutdown.map_or_else(CancellationToken::new, |t| t.inner);
    let startup_err: Arc<Mutex<Option<PyErr>>> = Arc::new(Mutex::new(None));
    let startup_err_for_engine = Arc::clone(&startup_err);

    let result = py.detach(move || {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()?;
        rt.block_on(async move {
            if handle_ctrl_c {
                infront_vllm::cancel_token_on_ctrl_c(&token);
            }
            let engine = build_engine(sources, name, explicit_info, startup_err_for_engine);
            infront_vllm::serve(engine, options, token).await
        })
    });

    match result {
        Ok(()) => Ok(()),
        Err(err) => {
            if let Some(py_err) = startup_err
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
            {
                return Err(py_err);
            }
            Err(PyRuntimeError::new_err(format!("{err:#}")))
        }
    }
}

#[pymodule]
fn _infront(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRequest>()?;
    m.add_class::<PySamplingParams>()?;
    m.add_class::<PyStopPolicy>()?;
    m.add_class::<PyStopCause>()?;
    m.add_class::<PyFinishReason>()?;
    m.add_class::<PyRejectReason>()?;
    m.add_class::<PyTokenLogprob>()?;
    m.add_class::<PyRequestLedger>()?;
    m.add_class::<PyPrefixCacheCounters>()?;
    m.add_class::<PySpecDecodeCounters>()?;
    m.add_class::<PySchedulerMetrics>()?;
    m.add_class::<PyKvCapacity>()?;
    m.add_class::<PyEngineInfo>()?;
    m.add_class::<PyCapabilities>()?;
    m.add_class::<PyShutdownToken>()?;
    m.add_function(wrap_pyfunction!(serve, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
