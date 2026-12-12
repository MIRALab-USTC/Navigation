from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


class NavigationMetrics:
    def __init__(self):
        self.status_counts = Counter()
        self.llm_calls = []

    def record(self, status: str):
        self.status_counts[status] += 1

    def record_llm(self, stage, latency_ms, usage, success, error=None, prompt_chars=None,
                   response_chars=None, raw_response_chars=None, finish_reason=None):
        if isinstance(usage, dict):
            prompt_tokens = usage.get("prompt_tokens")
            completion_tokens = usage.get("completion_tokens")
            total_tokens = usage.get("total_tokens")
        else:
            prompt_tokens = getattr(usage, "prompt_tokens", None)
            completion_tokens = getattr(usage, "completion_tokens", None)
            total_tokens = getattr(usage, "total_tokens", None)
        self.llm_calls.append({"stage": stage, "latency_ms": latency_ms,
            "success": success, "error": error, "prompt_chars": prompt_chars,
            "response_chars": response_chars, "raw_response_chars": raw_response_chars,
            "finish_reason": finish_reason,
            "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            "total_tokens": total_tokens})

    def summary(self):
        return {"status_counts": dict(self.status_counts),
            "llm_call_count": len(self.llm_calls),
            "llm_successful_calls": sum(call["success"] for call in self.llm_calls),
            "llm_failed_calls": sum(not call["success"] for call in self.llm_calls),
            "llm_prompt_tokens": sum(call["prompt_tokens"] or 0 for call in self.llm_calls),
            "llm_completion_tokens": sum(call["completion_tokens"] or 0 for call in self.llm_calls)}

    def save(self, output_dir: str | Path, extra=None):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        summary = self.summary()
        summary.update(extra or {})
        (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (output_dir / "llm_calls.jsonl").write_text("".join(
            json.dumps(call) + "\n" for call in self.llm_calls), encoding="utf-8")
        return summary
