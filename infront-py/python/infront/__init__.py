"""Serve a Python Scheduler behind vLLM's Rust OpenAI-compatible frontend."""

from __future__ import annotations

from enum import Enum
from typing import NewType, Protocol, runtime_checkable

from ._infront import (
    Capabilities,
    EngineInfo,
    FinishReason,
    KvCapacity,
    PrefixCacheCounters,
    RejectReason,
    Request,
    RequestLedger,
    SamplingParams,
    SchedulerMetrics,
    ShutdownToken,
    SpecDecodeCounters,
    StopCause,
    StopPolicy,
    TokenLogprob,
    __version__,
    serve,
)

RequestId = NewType("RequestId", int)


class History(str, Enum):
    """What the frontend measures of each chat prompt's history."""

    UNMEASURED = "unmeasured"
    BOUNDARY = "boundary"
    MARKS = "marks"


@runtime_checkable
class Scheduler(Protocol):
    """The three-method contract a Python engine implements for `infront.serve`."""

    def submit(self, request: Request) -> None:
        """Take ownership of one submitted request."""
        ...

    def step(self, ledger: RequestLedger) -> None:
        """Advance one step: admission, execution, and per-request ledger writes."""
        ...

    def metrics(self) -> SchedulerMetrics:
        """Return a snapshot of occupancy gauges and cumulative counters."""
        ...


__all__ = [
    "Capabilities",
    "EngineInfo",
    "FinishReason",
    "History",
    "KvCapacity",
    "PrefixCacheCounters",
    "RejectReason",
    "Request",
    "RequestId",
    "RequestLedger",
    "SamplingParams",
    "Scheduler",
    "SchedulerMetrics",
    "ShutdownToken",
    "SpecDecodeCounters",
    "StopCause",
    "StopPolicy",
    "TokenLogprob",
    "__version__",
    "serve",
]
