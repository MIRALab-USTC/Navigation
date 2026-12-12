from __future__ import annotations

import json
import logging
import re
import time
from .config import LLMConfig
from .evaluation import extract_strategyqa_answer
from .prompts import (GENERATION_TURN2, GENERATION_RETRY_SUFFIX,
                      TRUE_FALSE_GENERATION_TURN1)
from .template_cleanup import parse_turn2
from .schemas import NavigationExample, NavigationTemplate

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)


def _content_to_text(content) -> str:
    if isinstance(content, list):
        return "".join(str(part.get("text", "")) if isinstance(part, dict) else str(part)
                       for part in content)
    return str(content or "")


def _mapping_response_text(response: dict) -> str:
    choices = response.get("choices")
    if not choices:
        return _content_to_text(response.get("content", response.get("text", "")))
    choice = choices[0]
    message = choice.get("message") or {}
    delta = choice.get("delta") or {}
    content = message.get("content")
    if content is None:
        content = delta.get("content")
    if content is None:
        content = choice.get("text", "")
    return _content_to_text(content)


def _sse_response_text(response: str) -> str | None:
    """Aggregate providers returning text/event-stream despite a non-stream request."""
    if not re.search(r"^\s*data\s*:", response, flags=re.MULTILINE):
        return None
    parts = []
    for line in response.splitlines():
        match = re.match(r"^\s*data\s*:\s*(.*?)\s*$", line)
        if not match:
            continue
        payload = match.group(1)
        if payload == "[DONE]":
            continue
        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            parts.append(payload)
            continue
        if isinstance(event, dict):
            parts.append(_mapping_response_text(event))
    return "".join(parts).strip()


def _clean_response_text(text: str) -> str:
    """Remove inline reasoning wrappers and keep the final public response."""
    return re.split(r"</think\s*>", text, flags=re.IGNORECASE)[-1].strip()


def extract_response_usage(response):
    """Read usage from normal OpenAI objects, mappings, JSON strings or SSE."""
    if isinstance(response, str):
        for line in reversed(response.splitlines()):
            match = re.match(r"^\s*data\s*:\s*(.*?)\s*$", line)
            if not match or match.group(1) == "[DONE]":
                continue
            try:
                event = json.loads(match.group(1))
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict) and event.get("usage"):
                return event["usage"]
        try:
            response = json.loads(response)
        except json.JSONDecodeError:
            return None
    if isinstance(response, dict):
        return response.get("usage")
    return getattr(response, "usage", None)


def extract_response_finish_reason(response):
    """Read finish reason from an OpenAI object, mapping, JSON string or SSE."""
    if isinstance(response, str):
        for line in reversed(response.splitlines()):
            match = re.match(r"^\s*data\s*:\s*(.*?)\s*$", line)
            if not match or match.group(1) == "[DONE]":
                continue
            try:
                event = json.loads(match.group(1))
            except json.JSONDecodeError:
                continue
            choices = event.get("choices") or [] if isinstance(event, dict) else []
            if choices and choices[0].get("finish_reason"):
                return choices[0]["finish_reason"]
        try:
            response = json.loads(response)
        except json.JSONDecodeError:
            return None
    if isinstance(response, dict):
        choices = response.get("choices") or []
        if choices:
            return choices[0].get("finish_reason")
        return None
    choices = getattr(response, "choices", None) or []
    return choices[0].finish_reason if choices else None


def extract_response_text(response) -> str:
    """Accept OpenAI objects, mappings, JSON strings, plain text and SSE payloads."""
    if isinstance(response, str):
        sse_text = _sse_response_text(response)
        if sse_text is not None:
            return _clean_response_text(sse_text)
        try:
            decoded = json.loads(response)
        except json.JSONDecodeError:
            return _clean_response_text(response)
        if isinstance(decoded, str):
            return _clean_response_text(decoded)
        response = decoded
    if isinstance(response, list):
        return _clean_response_text("".join(_mapping_response_text(item) for item in response
                                            if isinstance(item, dict)))
    if isinstance(response, dict):
        return _clean_response_text(_mapping_response_text(response))
    if hasattr(response, "choices"):
        content = response.choices[0].message.content
        return _clean_response_text(str(content or ""))
    raise TypeError(f"Unsupported LLM response type: {type(response).__name__}")

def limit_turn1_for_turn2(text: str, max_chars: int) -> tuple[str, bool]:
    """Protect turn 2 from abnormal provider output while preserving both ends."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text, False
    half = max_chars // 2
    marker = "\n\n[...abnormally long Turn 1 response truncated for Turn 2...]\n\n"
    return text[:half] + marker + text[-half:], True


class LLMOutputLengthError(ValueError):
    """The model response was truncated or exceeded the accepted text limit."""


class NavigationGenerator:
    def __init__(self, config: LLMConfig, metrics, progress_callback=None):
        self.config = config
        self.metrics = metrics
        self.client = None
        self.progress_callback = progress_callback

    def _notify(self, message):
        if self.progress_callback:
            self.progress_callback(message)

    def _response_char_limit(self, stage: str) -> int:
        if stage.startswith("generation_turn2"):
            return self.config.turn2_max_response_chars
        return self.config.turn1_max_response_chars

    def _call(self, prompt: str, stage: str) -> str:
        if self.client is None:
            import os
            from openai import OpenAI
            api_key = os.environ.get(self.config.api_key_env)
            if not api_key:
                raise RuntimeError(f"Missing API key in {self.config.api_key_env}")
            self.client = OpenAI(api_key=api_key, base_url=self.config.base_url,
                                 timeout=self.config.timeout)
        last_error = None
        for attempt in range(self.config.max_retries + 1):
            started = time.perf_counter()
            response = None
            usage = None
            text = None
            finish_reason = None
            try:
                response = self.client.chat.completions.create(model=self.config.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=self.config.temperature, max_tokens=self.config.max_tokens)
                text = extract_response_text(response)
                if not text:
                    raise ValueError("LLM returned empty or unparseable content")
                usage = extract_response_usage(response)
                finish_reason = extract_response_finish_reason(response)
                limit = self._response_char_limit(stage)
                reasons = []
                if finish_reason == "length":
                    reasons.append(f"finish_reason=length (max_tokens={self.config.max_tokens})")
                if limit > 0 and len(text) > limit:
                    reasons.append(f"response_chars={len(text)} exceeds limit={limit}")
                if reasons:
                    raise LLMOutputLengthError("; ".join(reasons))
                self.metrics.record_llm(stage, (time.perf_counter() - started) * 1000,
                    usage, True, prompt_chars=len(prompt), response_chars=len(text),
                    raw_response_chars=len(response) if isinstance(response, str) else None,
                    finish_reason=finish_reason)
                return text
            except LLMOutputLengthError as error:
                self.metrics.record_llm(stage, (time.perf_counter() - started) * 1000,
                    usage, False, str(error), prompt_chars=len(prompt),
                    response_chars=len(text) if text is not None else None,
                    raw_response_chars=len(response) if isinstance(response, str) else None,
                    finish_reason=finish_reason)
                raise
            except Exception as error:
                last_error = error
                self._notify(f"LLM call failed: {stage}; {error}")
                self.metrics.record_llm(stage, (time.perf_counter() - started) * 1000, None,
                    False, str(error), prompt_chars=len(prompt))
        raise RuntimeError(f"LLM {stage} failed after retries: {last_error}")

    def _call_with_generation_retry(self, prompt: str, stage: str, validator=None):
        """Try once, then retry at most max_retries times for content/validation errors.

        Network/API errors are already retried inside _call and are not wrapped again.
        A validator such as parse_turn2 participates in the same retry budget.
        """
        for generation_attempt in range(self.config.max_retries + 1):
            attempt_stage = (stage if generation_attempt == 0 else
                             f"{stage}_retry_{generation_attempt}")
            attempt_prompt = (prompt if generation_attempt == 0 else
                              prompt + GENERATION_RETRY_SUFFIX)
            try:
                text = self._call(attempt_prompt, attempt_stage)
                parsed = validator(text) if validator is not None else None
                return text, parsed
            except (LLMOutputLengthError, ValueError) as error:
                if generation_attempt >= self.config.max_retries:
                    print(f"Warning: {stage} failed after {self.config.max_retries} retries: "
                          f"{error}")
                    raise
                print(f"Warning: {stage} attempt {generation_attempt + 1} failed: {error}; "
                      f"retry {generation_attempt + 1}/{self.config.max_retries}")

    def generate(self, example: NavigationExample, template_id: str) -> NavigationTemplate:
        turn1, _ = self._call_with_generation_retry(TRUE_FALSE_GENERATION_TURN1.format(
            context=example.context, question=example.question), "generation_turn1")
        turn2_input, truncated = limit_turn1_for_turn2(
            turn1, self.config.turn2_max_input_chars)
        if truncated:
            print(f"Warning: Turn 1 response has {len(turn1)} chars; "
                  f"truncating Turn 2 input to {self.config.turn2_max_input_chars} chars")
        turn2, (category, guidance) = self._call_with_generation_retry(
            GENERATION_TURN2.format(turn1_response=turn2_input), "generation_turn2",
            validator=parse_turn2)
        return NavigationTemplate(template_id=template_id, task_category=category,
            task_scenario={"context": example.context, "question": example.question,
                           "choices": example.choices}, task_guidance=guidance,
            source={"example_id": example.example_id, "llm_model": self.config.model,
                    "teacher_answer": extract_strategyqa_answer(turn1),
                    "turn1_chars": len(turn1), "turn2_input_truncated": truncated})

