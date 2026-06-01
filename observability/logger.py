"""
Observability logger — records per-message metrics.
Tracks: timestamp, model, latency_ms, prompt_tokens, completion_tokens, cost_usd.
"""
import json
import time
from pathlib import Path
from typing import Optional

LOG_PATH = Path(__file__).parent.parent / "evaluation" / "results" / "usage_log.jsonl"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

# Cost per 1M tokens (USD) — update as pricing changes
COST_TABLE = {
    "gpt-4.1": {"input": 2.00, "output": 8.00},           # OpenAI GPT-4.1
    "Qwen/Qwen2.5-7B-Instruct": {"input": 0.0, "output": 0.0},  # HF free tier
}


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    rates = COST_TABLE.get(model, {"input": 0.0, "output": 0.0})
    return (prompt_tokens / 1_000_000 * rates["input"]) + (
        completion_tokens / 1_000_000 * rates["output"]
    )


class LatencyTimer:
    """Context manager that measures wall-clock latency."""
    def __init__(self):
        self.latency_ms: float = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.latency_ms = (time.perf_counter() - self._start) * 1000


def log_turn(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    latency_ms: float,
    session_id: Optional[str] = None,
) -> dict:
    cost = estimate_cost(model, prompt_tokens, completion_tokens)
    entry = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": model,
        "session_id": session_id,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "latency_ms": round(latency_ms, 1),
        "cost_usd": round(cost, 6),
    }
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry
