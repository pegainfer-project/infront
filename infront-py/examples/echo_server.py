"""Echo server in Python: the full infront serving stack over a 50-line scheduler.

Mirrors `infront-vllm/examples/echo-server.rs` with no GPU or weights:

    python3 infront-py/examples/echo_server.py --port 8000

    curl http://127.0.0.1:8000/v1/completions \
      -H 'content-type: application/json' \
      -d '{"model": "echo", "prompt": "hello, infront", "max_tokens": 64}'
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import infront

FIXTURE_MODEL_DIR = Path(__file__).resolve().parents[2] / "infront-vllm" / "examples" / "echo-model"


@dataclass
class RunningRequest:
    req_id: int
    script: list[int]
    stop_policy: infront.StopPolicy
    max_tokens: int
    min_tokens: int


class EchoScheduler:
    """Answers each request with its own prompt tokens, one per step, then EOS."""

    def __init__(self) -> None:
        self.queued: list[infront.Request] = []
        self.running: list[RunningRequest] = []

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
            self.running.append(
                RunningRequest(
                    req_id=req.id,
                    script=script,
                    stop_policy=req.stop_policy,
                    max_tokens=req.max_tokens,
                    min_tokens=req.min_tokens,
                )
            )
        self.queued.clear()

        still_running: list[RunningRequest] = []
        for item in self.running:
            req_id = item.req_id
            if ledger.is_aborted(req_id):
                ledger.retire(req_id)
                continue
            if not item.script:
                ledger.finish(req_id, infront.FinishReason.length())
                continue
            token = item.script.pop()
            stops_allowed = ledger.completion_tokens(req_id) >= item.min_tokens
            ledger.push_tokens(req_id, [token])
            cause = item.stop_policy.classify(token) if stops_allowed else None
            if cause is not None:
                ledger.finish(req_id, infront.FinishReason.stop(cause))
            elif ledger.completion_tokens(req_id) >= item.max_tokens:
                ledger.finish(req_id, infront.FinishReason.length())
            else:
                still_running.append(item)
        self.running = still_running

    def metrics(self) -> infront.SchedulerMetrics:
        return infront.SchedulerMetrics(
            num_running_reqs=len(self.running),
            num_waiting_reqs=len(self.queued),
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="infront Python echo server (no GPU, no weights)")
    parser.add_argument("--model-path", type=Path, default=FIXTURE_MODEL_DIR)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--served-model-name", default="echo")
    args = parser.parse_args(argv)

    print(
        f"serving the echo model on http://{args.host}:{args.port} "
        f"(model={args.served_model_name!r}); Ctrl-C to stop",
        file=sys.stderr,
    )
    infront.serve(
        EchoScheduler,
        model=args.model_path,
        served_model_names=[args.served_model_name],
        host=args.host,
        port=args.port,
        capabilities=infront.Capabilities(logprobs=False, sampling=False),
        name="echo",
    )


if __name__ == "__main__":
    main()
