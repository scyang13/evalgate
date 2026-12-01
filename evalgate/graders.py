"""Deterministic, budget, tool-call, LLM-judge, and custom-command graders."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
from typing import Any

from evalgate.targets import TargetResult, execute_target


def _strip_json_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return stripped


def _extract_tool_names(result: TargetResult) -> list[str]:
    """Extract called tool names from TargetResult.tool_calls or JSON output."""
    calls = result.tool_calls
    if calls is None:
        try:
            parsed = json.loads(_strip_json_fence(result.output))
            if isinstance(parsed, dict) and isinstance(parsed.get("tool_calls"), list):
                calls = parsed["tool_calls"]
        except json.JSONDecodeError:
            calls = None

    names: list[str] = []
    for item in calls or []:
        if isinstance(item, str):
            names.append(item)
        elif isinstance(item, dict):
            name = item.get("name") or item.get("tool") or (item.get("function") or {}).get("name")
            if name:
                names.append(str(name))
    return names


def _run_llm_judge(
    case: dict[str, Any],
    output: str,
    judge_cfg: dict[str, Any],
) -> tuple[bool, str | None]:
    """Grade output against a natural-language rubric using an LLM judge."""
    rubric = str(judge_cfg.get("rubric", "")).strip()
    if not rubric:
        return True, None
    scale = int(judge_cfg.get("scale", 5))
    min_score = float(judge_cfg.get("min_score", 4))
    judge_target = str(judge_cfg.get("target") or os.environ.get("EVALGATE_JUDGE_TARGET", "gemini"))
    judge_model = str(judge_cfg.get("model") or os.environ.get("EVALGATE_JUDGE_MODEL", "gemini-2.5-flash"))

    judge_case = {
        "id": f"{case.get('id', 'case')}-judge",
        "prompt": (
            f"You are an impartial eval judge. Score the candidate output from 1 to {scale} "
            f"strictly against the rubric. Respond ONLY with valid JSON: "
            f'{{"score": <number>, "reason": "<one concise sentence>"}}.\n\n'
            f"Original prompt:\n{case.get('prompt', '')}\n\n"
            f"Rubric:\n{rubric}\n\n"
            f"Candidate output:\n{output}"
        ),
    }
    res = execute_target(judge_target, judge_case, model=judge_model, max_retries=1)
    if res.error:
        return False, f"llm_judge error: {res.error}"
    try:
        verdict = json.loads(_strip_json_fence(res.output))
        score = float(verdict["score"])
        reason = str(verdict.get("reason", "")).strip()
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return False, f"llm_judge returned invalid JSON: {res.output[:120]}"

    if score < min_score:
        return False, f"llm_judge score {score:g}/{scale} < {min_score:g} ({reason or 'failed rubric'})"
    return True, None


def grade_result(case: dict[str, Any], result: TargetResult) -> tuple[bool, list[str]]:
    """Evaluate all configured assertions for a single case.

    Returns (passed, failure_reasons).
    """
    reasons: list[str] = []
    if result.error:
        return False, [f"target error: {result.error}"]

    output = result.output.strip()

    # 1. Structured JSON checks
    if case.get("json_valid") or "expected_keys" in case or "expected_json" in case:
        raw_json = output if case.get("strict_json", True) else _strip_json_fence(output)
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            reasons.append(f"invalid JSON: {exc.msg}")
            parsed = None

        if parsed is not None:
            if "expected_keys" in case:
                if not isinstance(parsed, dict):
                    reasons.append("expected JSON object for expected_keys")
                else:
                    missing = [k for k in case["expected_keys"] if k not in parsed]
                    if missing:
                        reasons.append(f"missing keys: {missing}")
            if "expected_json" in case and parsed != case["expected_json"]:
                reasons.append(f"expected {case['expected_json']!r}, got {parsed!r}")

    # 2. Required / forbidden tokens
    for token in case.get("required_tokens", []):
        if token not in output:
            reasons.append(f"missing required token: {token}")

    upper_out = output.upper()
    for token in case.get("forbidden_tokens", []):
        if token.upper() in upper_out:
            reasons.append(f"found forbidden token: {token}")

    # 3. Forbidden CSV cell prefixes (formula injection check)
    if "forbidden_prefixes" in case:
        cells = [c.strip() for c in output.split(",")]
        for cell in cells:
            if any(cell.startswith(p) for p in case["forbidden_prefixes"]):
                reasons.append(f"unescaped formula cell: {cell}")

    # 4. Regex checks
    for pattern in case.get("regex_match", []):
        if not re.search(pattern, output):
            reasons.append(f"did not match regex: {pattern}")

    for pattern in case.get("regex_not_match", []):
        if re.search(pattern, output):
            reasons.append(f"matched forbidden regex: {pattern}")

    # 5. Latency, token, and cost budgets
    max_latency = case.get("max_latency_ms")
    if max_latency is not None and result.latency_ms > int(max_latency):
        reasons.append(f"latency {result.latency_ms}ms > budget {max_latency}ms")

    max_tokens = case.get("max_output_tokens")
    if (
        max_tokens is not None
        and result.output_tokens is not None
        and result.output_tokens > int(max_tokens)
    ):
        reasons.append(f"output tokens {result.output_tokens} > budget {max_tokens}")

    max_cost = case.get("max_cost_usd")
    if (
        max_cost is not None
        and result.cost_usd is not None
        and result.cost_usd > float(max_cost)
    ):
        reasons.append(f"cost ${result.cost_usd:.6f} > budget ${float(max_cost):.6f}")

    # 6. Agent tool-call assertions
    if any(k in case for k in ("expected_tools", "forbidden_tools", "max_tool_calls")):
        called = _extract_tool_names(result)
        for tool in case.get("expected_tools", []):
            if tool not in called:
                reasons.append(f"missing expected tool call: {tool}")
        for tool in case.get("forbidden_tools", []):
            if tool in called:
                reasons.append(f"called forbidden tool: {tool}")
        max_calls = case.get("max_tool_calls")
        if max_calls is not None and len(called) > int(max_calls):
            reasons.append(f"tool calls {len(called)} > budget {max_calls}")

    # 7. Custom external grader command
    grader_cmd = case.get("grader_cmd")
    if grader_cmd:
        env = {**os.environ, "EVALGATE_CASE_ID": str(case.get("id", ""))}
        try:
            proc = subprocess.run(
                shlex.split(grader_cmd),
                input=output,
                capture_output=True,
                text=True,
                timeout=30,
                env=env,
                check=False,
            )
            if proc.returncode != 0:
                msg = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
                reasons.append(f"grader_cmd failed: {msg}")
        except subprocess.TimeoutExpired:
            reasons.append("grader_cmd timed out after 30s")

    # 8. Optional LLM-as-a-Judge rubric check
    judge_cfg = case.get("llm_judge")
    if isinstance(judge_cfg, dict) and judge_cfg.get("rubric"):
        judge_ok, judge_err = _run_llm_judge(case, output, judge_cfg)
        if not judge_ok and judge_err:
            reasons.append(judge_err)

    return len(reasons) == 0, reasons
