"""Pluggable execution targets for evalgate (AI gateway, Gemini, CLI, HTTP, fixture)."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

# Approximate USD per 1M tokens (input, output) for lightweight CI cost tracking.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "claude-sonnet": (3.00, 15.00),
    "claude-opus": (15.00, 75.00),
}

RETRYABLE_HTTP_CODES = frozenset({429, 500, 502, 503, 504})


def estimate_cost_usd(
    model: str | None,
    input_tokens: int | None,
    output_tokens: int | None,
) -> float | None:
    """Estimate call cost in USD from token counts and known model pricing."""
    if not model or input_tokens is None or output_tokens is None:
        return None
    lowered = model.lower()
    rates: tuple[float, float] | None = None
    for prefix, pricing in MODEL_PRICING_PER_1M.items():
        if prefix in lowered:
            rates = pricing
            break
    if rates is None:
        return None
    in_rate, out_rate = rates
    return round((input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0, 6)


@dataclass(frozen=True)
class TargetResult:
    """Normalized response from any eval target."""

    output: str
    latency_ms: int
    input_tokens: int | None = None
    output_tokens: int | None = None
    error: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    cost_usd: float | None = None


def _build_prompt(case: dict[str, Any], system_prompt: str | None = None) -> str:
    prompt = str(case.get("prompt", "")).strip()
    case_input = case.get("input")
    body = f"{prompt}\n\nInput:\n{case_input}" if case_input else prompt
    if system_prompt:
        return f"System:\n{system_prompt.strip()}\n\n{body}"
    return body


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_s: float,
    max_retries: int = 2,
    backoff_base_s: float = 0.5,
) -> tuple[dict[str, Any], int]:
    body = json.dumps(payload).encode("utf-8")
    attempt = 0
    while True:
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json", **headers},
            method="POST",
        )
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8")
            latency_ms = int((time.perf_counter() - start) * 1000)
            return json.loads(raw), latency_ms
        except urllib.error.HTTPError as exc:
            if exc.code in RETRYABLE_HTTP_CODES and attempt < max_retries:
                time.sleep(backoff_base_s * (2**attempt))
                attempt += 1
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            if attempt < max_retries:
                time.sleep(backoff_base_s * (2**attempt))
                attempt += 1
                continue
            raise


def run_fixture_target(case: dict[str, Any]) -> TargetResult:
    """Offline target using pre-recorded candidate_output from the suite file."""
    raw_tools = case.get("candidate_tool_calls")
    tools = raw_tools if isinstance(raw_tools, list) else None
    cost = case.get("cost_usd")
    return TargetResult(
        output=str(case.get("candidate_output", "")),
        latency_ms=int(case.get("latency_ms", 0)),
        input_tokens=case.get("input_tokens"),
        output_tokens=case.get("output_tokens"),
        tool_calls=tools,
        cost_usd=float(cost) if cost is not None else None,
    )


def run_cmd_target(
    case: dict[str, Any],
    cmd: str,
    timeout_s: float = 60.0,
    system_prompt: str | None = None,
) -> TargetResult:
    """Pipe the prompt to any local CLI/script and capture stdout."""
    full_prompt = _build_prompt(case, system_prompt=system_prompt)
    argv = shlex.split(cmd)
    start = time.perf_counter()
    try:
        proc = subprocess.run(
            argv,
            input=full_prompt,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return TargetResult(
            output="",
            latency_ms=int((time.perf_counter() - start) * 1000),
            error=f"command timed out after {timeout_s}s",
        )
    latency_ms = int((time.perf_counter() - start) * 1000)
    if proc.returncode != 0:
        err = proc.stderr.strip() or f"exit code {proc.returncode}"
        return TargetResult(output=proc.stdout.strip(), latency_ms=latency_ms, error=err)
    return TargetResult(output=proc.stdout.strip(), latency_ms=latency_ms)


def run_gateway_target(
    case: dict[str, Any],
    model: str,
    base_url: str | None = None,
    api_key: str | None = None,
    extra_headers: dict[str, str] | None = None,
    timeout_s: float = 60.0,
    system_prompt: str | None = None,
    max_retries: int = 2,
) -> TargetResult:
    """Call an OpenAI-compatible AI gateway (or OpenAI/OpenRouter/vLLM/LiteLLM)."""
    resolved_base = (
        base_url
        or os.environ.get("EVALGATE_GATEWAY_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or "https://api.openai.com/v1"
    ).rstrip("/")
    resolved_key = (
        api_key
        or os.environ.get("EVALGATE_API_KEY")
        or os.environ.get("AI_GATEWAY_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
    )
    if not resolved_key:
        return TargetResult(
            output="",
            latency_ms=0,
            error="missing API key (set EVALGATE_API_KEY, AI_GATEWAY_API_KEY, or OPENAI_API_KEY)",
        )

    url = (
        resolved_base
        if resolved_base.endswith("/chat/completions")
        else f"{resolved_base}/chat/completions"
    )
    headers = {"Authorization": f"Bearer {resolved_key}", **(extra_headers or {})}
    messages: list[dict[str, str]] = []
    effective_sys = system_prompt or case.get("system_prompt")
    if effective_sys:
        messages.append({"role": "system", "content": str(effective_sys)})
    messages.append({"role": "user", "content": _build_prompt(case)})
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0,
    }
    try:
        data, latency_ms = _http_post_json(
            url, payload, headers, timeout_s, max_retries=max_retries
        )
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return TargetResult(output="", latency_ms=0, error=f"gateway error: {exc}")

    choices = data.get("choices") or []
    text = ""
    tool_calls: list[dict[str, Any]] | None = None
    if choices:
        msg = choices[0].get("message", {}) or {}
        text = str(msg.get("content") or "").strip()
        raw_tc = msg.get("tool_calls")
        if isinstance(raw_tc, list):
            tool_calls = [
                {
                    "name": tc.get("function", {}).get("name", tc.get("name", "")),
                    "arguments": tc.get("function", {}).get("arguments", tc.get("arguments")),
                }
                for tc in raw_tc
                if isinstance(tc, dict)
            ]
    usage = data.get("usage") or {}
    in_tok = usage.get("prompt_tokens")
    out_tok = usage.get("completion_tokens")
    return TargetResult(
        output=text,
        latency_ms=latency_ms,
        input_tokens=in_tok,
        output_tokens=out_tok,
        tool_calls=tool_calls,
        cost_usd=estimate_cost_usd(model, in_tok, out_tok),
    )


def run_gemini_target(
    case: dict[str, Any],
    model: str = "gemini-2.5-flash",
    api_key: str | None = None,
    timeout_s: float = 60.0,
    system_prompt: str | None = None,
    max_retries: int = 2,
) -> TargetResult:
    """Call the Gemini REST API directly via GEMINI_API_KEY."""
    resolved_key = api_key or os.environ.get("GEMINI_API_KEY")
    if not resolved_key:
        return TargetResult(
            output="",
            latency_ms=0,
            error="missing GEMINI_API_KEY environment variable",
        )
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={resolved_key}"
    )
    payload: dict[str, Any] = {
        "contents": [{"parts": [{"text": _build_prompt(case)}]}],
        "generationConfig": {"temperature": 0},
    }
    effective_sys = system_prompt or case.get("system_prompt")
    if effective_sys:
        payload["systemInstruction"] = {"parts": [{"text": str(effective_sys)}]}
    try:
        data, latency_ms = _http_post_json(
            url, payload, {}, timeout_s, max_retries=max_retries
        )
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return TargetResult(output="", latency_ms=0, error=f"gemini error: {exc}")

    candidates = data.get("candidates") or []
    parts = (
        candidates[0].get("content", {}).get("parts", []) if candidates else []
    )
    text = "".join(str(p.get("text", "")) for p in parts if "text" in p).strip()
    fc_list = [
        {"name": p["functionCall"].get("name", ""), "arguments": p["functionCall"].get("args")}
        for p in parts
        if isinstance(p, dict) and isinstance(p.get("functionCall"), dict)
    ]
    usage = data.get("usageMetadata") or {}
    in_tok = usage.get("promptTokenCount")
    out_tok = usage.get("candidatesTokenCount")
    return TargetResult(
        output=text,
        latency_ms=latency_ms,
        input_tokens=in_tok,
        output_tokens=out_tok,
        tool_calls=fc_list or None,
        cost_usd=estimate_cost_usd(model, in_tok, out_tok),
    )


def run_http_target(
    case: dict[str, Any],
    url: str,
    response_key: str = "output",
    extra_headers: dict[str, str] | None = None,
    timeout_s: float = 60.0,
    system_prompt: str | None = None,
    max_retries: int = 2,
) -> TargetResult:
    """POST prompt + input JSON to a custom HTTP agent endpoint."""
    payload: dict[str, Any] = {
        "id": case.get("id"),
        "prompt": case.get("prompt", ""),
        "input": case.get("input", ""),
    }
    if system_prompt:
        payload["system_prompt"] = system_prompt
    try:
        data, latency_ms = _http_post_json(
            url, payload, extra_headers or {}, timeout_s, max_retries=max_retries
        )
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return TargetResult(output="", latency_ms=0, error=f"http error: {exc}")

    output = data.get(response_key)
    if output is None:
        return TargetResult(
            output="",
            latency_ms=latency_ms,
            error=f"response missing key '{response_key}'",
        )
    raw_tc = data.get("tool_calls")
    cost = data.get("cost_usd")
    return TargetResult(
        output=output if isinstance(output, str) else json.dumps(output),
        latency_ms=latency_ms,
        input_tokens=data.get("input_tokens"),
        output_tokens=data.get("output_tokens"),
        tool_calls=raw_tc if isinstance(raw_tc, list) else None,
        cost_usd=float(cost) if cost is not None else None,
    )


def execute_target(
    target_type: str,
    case: dict[str, Any],
    *,
    model: str = "gemini-2.5-flash",
    cmd: str | None = None,
    base_url: str | None = None,
    url: str | None = None,
    response_key: str = "output",
    headers: dict[str, str] | None = None,
    timeout_s: float = 60.0,
    system_prompt: str | None = None,
    max_retries: int = 2,
) -> TargetResult:
    """Dispatch a test case to the configured target adapter."""
    if target_type == "fixture":
        return run_fixture_target(case)
    if target_type == "cmd":
        if not cmd:
            return TargetResult(output="", latency_ms=0, error="--cmd is required for target 'cmd'")
        return run_cmd_target(case, cmd=cmd, timeout_s=timeout_s, system_prompt=system_prompt)
    if target_type in ("gateway", "openai"):
        return run_gateway_target(
            case,
            model=model,
            base_url=base_url,
            extra_headers=headers,
            timeout_s=timeout_s,
            system_prompt=system_prompt,
            max_retries=max_retries,
        )
    if target_type == "gemini":
        return run_gemini_target(
            case,
            model=model,
            timeout_s=timeout_s,
            system_prompt=system_prompt,
            max_retries=max_retries,
        )
    if target_type == "http":
        if not url:
            return TargetResult(output="", latency_ms=0, error="--url is required for target 'http'")
        return run_http_target(
            case,
            url=url,
            response_key=response_key,
            extra_headers=headers,
            timeout_s=timeout_s,
            system_prompt=system_prompt,
            max_retries=max_retries,
        )
    return TargetResult(output="", latency_ms=0, error=f"unknown target: {target_type}")
