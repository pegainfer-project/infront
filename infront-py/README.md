# infront

Implement one Python `Scheduler`, get an OpenAI-compatible inference server.

`infront` wires a Python scheduler behind vLLM's Rust frontend — HTTP/SSE
(`/v1/completions`, `/v1/chat/completions`, `/v1/models`), Jinja chat templates,
tokenization, reasoning and tool-call parsing, stop policies, abort propagation,
and `vllm:*` Prometheus metrics — all running in Rust outside the GIL.

## Install

```bash
pip install infront
```

Linux x86_64 and aarch64, Python 3.10 or newer (`abi3`, manylinux 2.28).

## Quick start

Implement three methods — `submit`, `step`, `metrics` — and pass your scheduler
(or a zero-arg factory) to `infront.serve`:

```python
import infront


class EchoScheduler:
    def __init__(self) -> None:
        self.queued: list[infront.Request] = []
        self.running: list[tuple[infront.Request, list[int]]] = []

    def submit(self, request: infront.Request) -> None:
        self.queued.append(request)

    def step(self, ledger: infront.RequestLedger) -> None:
        for req in self.queued:
            if ledger.is_aborted(req.id):
                ledger.retire(req.id)
                continue
            script = list(req.prompt_tokens)
            if req.stop_policy.eos_token_id is not None:
                script.append(req.stop_policy.eos_token_id)
            script.reverse()
            ledger.admit(req.id)
            self.running.append((req, script))
        self.queued.clear()

        still_running = []
        for req, script in self.running:
            if ledger.is_aborted(req.id):
                ledger.retire(req.id)
                continue
            if not script:
                ledger.finish(req.id, infront.FinishReason.length())
                continue
            token = script.pop()
            stops_allowed = ledger.completion_tokens(req.id) >= req.min_tokens
            ledger.push_tokens(req.id, [token])
            cause = req.stop_policy.classify(token) if stops_allowed else None
            if cause is not None:
                ledger.finish(req.id, infront.FinishReason.stop(cause))
            elif ledger.completion_tokens(req.id) >= req.max_tokens:
                ledger.finish(req.id, infront.FinishReason.length())
            else:
                still_running.append((req, script))
        self.running = still_running

    def metrics(self) -> infront.SchedulerMetrics:
        return infront.SchedulerMetrics(
            num_running_reqs=len(self.running),
            num_waiting_reqs=len(self.queued),
        )


infront.serve(
    EchoScheduler,
    model="/path/to/checkpoint",
    served_model_names=["echo"],
    port=8000,
    capabilities=infront.Capabilities(logprobs=False, sampling=False),
)
```

### Thread affinity and parallel startup

Passing a callable factory (`infront.serve(lambda: MyScheduler(...), ...)`) runs
the factory on the scheduler's own dedicated OS thread while the Rust frontend
loads the tokenizer and chat templates in parallel. Any thread-affine GPU state
(CUDA contexts, CUDA graphs, `kern.Runtime`) stays on the exact thread that
drives `submit`, `step`, and `metrics`.

Pass a list of schedulers or factories to run multiple data-parallel schedulers
behind one HTTP frontend.

## License

Apache-2.0.
