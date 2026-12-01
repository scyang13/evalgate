"""Parallel eval runner, multi-trial reliability, baseline diff, JUnit, upload, and CLI."""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import os
import statistics
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from evalgate.graders import grade_result
from evalgate.storage import convert_yardstiq_report, open_run_store
from evalgate.targets import execute_target


def _percentile(values: list[int], pct: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def _parse_headers(raw_headers: list[str] | None) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in raw_headers or []:
        if ":" not in item:
            raise ValueError(f"invalid header '{item}'; expected 'Key: Value'")
        key, val = item.split(":", 1)
        parsed[key.strip()] = val.strip()
    return parsed


def _detect_git_metadata() -> tuple[str | None, str | None]:
    sha = os.environ.get("GITHUB_SHA", "")[:12] or None
    branch = os.environ.get("GITHUB_REF_NAME") or None
    if not sha:
        try:
            proc = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                sha = proc.stdout.strip()
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
    if not branch:
        try:
            proc = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                branch = proc.stdout.strip()
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
    return sha, branch


def diff_runs(
    candidate: dict[str, Any], baseline: dict[str, Any]
) -> dict[str, Any]:
    """Compare a candidate run summary against a baseline summary."""
    base_cases = baseline.get("cases", {})
    if isinstance(base_cases, list):
        base_map = {c["id"]: c for c in base_cases}
    else:
        base_map = base_cases

    regressions: list[str] = []
    improvements: list[str] = []
    for case in candidate.get("cases", []):
        prev = base_map.get(case["id"])
        if prev:
            if prev.get("passed") and not case.get("passed"):
                case["regressed"] = True
                regressions.append(case["id"])
            elif not prev.get("passed") and case.get("passed"):
                case["improved"] = True
                improvements.append(case["id"])

    cost_delta: float | None = None
    if candidate.get("total_cost_usd") is not None and baseline.get("total_cost_usd") is not None:
        cost_delta = round(
            float(candidate["total_cost_usd"]) - float(baseline["total_cost_usd"]), 6
        )

    out: dict[str, Any] = {
        "baseline_run_id": baseline.get("run_id"),
        "pass_rate_delta": round(
            float(candidate.get("pass_rate", 0.0))
            - float(baseline.get("pass_rate", 0.0)),
            4,
        ),
        "p50_latency_delta_ms": int(candidate.get("p50_latency_ms", 0))
        - int(baseline.get("p50_latency_ms", 0)),
        "regressions": regressions,
        "improvements": improvements,
    }
    if cost_delta is not None:
        out["cost_delta_usd"] = cost_delta
    return out


def run_suite(
    suite_path: Path,
    *,
    target_type: str = "fixture",
    model: str = "gemini-2.5-flash",
    cmd: str | None = None,
    base_url: str | None = None,
    url: str | None = None,
    response_key: str = "output",
    headers: dict[str, str] | None = None,
    baseline_path: Path | None = None,
    concurrency: int = 4,
    timeout_s: float = 60.0,
    runs_per_case: int = 1,
    system_prompt: str | None = None,
    prompt_sha: str | None = None,
    tag: str | None = None,
    max_retries: int = 2,
) -> dict[str, Any]:
    """Run all cases in suite_path concurrently (with optional multi-trial reliability)."""
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    baseline = (
        json.loads(baseline_path.read_text(encoding="utf-8"))
        if baseline_path and baseline_path.exists()
        else None
    )
    trials = max(1, int(runs_per_case))

    def _eval_one(case: dict[str, Any]) -> dict[str, Any]:
        trial_latencies: list[int] = []
        trial_passed = 0
        last_output = ""
        last_reasons: list[str] = []
        last_in_tok: int | None = None
        last_out_tok: int | None = None
        last_tool_calls: list[dict[str, Any]] | None = None
        total_case_cost = 0.0
        has_cost = False

        for _ in range(trials):
            target_res = execute_target(
                target_type,
                case,
                model=model,
                cmd=cmd,
                base_url=base_url,
                url=url,
                response_key=response_key,
                headers=headers,
                timeout_s=timeout_s,
                system_prompt=system_prompt,
                max_retries=max_retries,
            )
            passed, reasons = grade_result(case, target_res)
            trial_latencies.append(target_res.latency_ms)
            if passed:
                trial_passed += 1
            else:
                last_reasons = reasons
            last_output = target_res.output
            last_in_tok = target_res.input_tokens
            last_out_tok = target_res.output_tokens
            last_tool_calls = target_res.tool_calls
            if target_res.cost_usd is not None:
                total_case_cost += target_res.cost_usd
                has_cost = True

        pass_at_k = trial_passed >= 1
        pass_power_k = trial_passed == trials
        flaky = 0 < trial_passed < trials
        reason_str = (
            "ok"
            if pass_power_k
            else (
                f"flaky ({trial_passed}/{trials} passed): " + "; ".join(last_reasons)
                if flaky
                else "; ".join(last_reasons) or "failed"
            )
        )
        entry: dict[str, Any] = {
            "id": case["id"],
            "category": case.get("category", "general"),
            "passed": pass_power_k,
            "reason": reason_str,
            "latency_ms": int(statistics.median(trial_latencies)) if trial_latencies else 0,
            "input_tokens": last_in_tok,
            "output_tokens": last_out_tok,
            "regressed": False,
            "improved": False,
            "output": last_output,
        }
        if has_cost:
            entry["cost_usd"] = round(total_case_cost, 6)
        if last_tool_calls is not None:
            entry["tool_calls"] = last_tool_calls
        if trials > 1:
            entry["trials"] = trials
            entry["trials_passed"] = trial_passed
            entry["pass_at_k"] = pass_at_k
            entry["pass_power_k"] = pass_power_k
            entry["flaky"] = flaky
        return entry

    cases = suite.get("cases", [])
    max_workers = max(1, min(concurrency, len(cases) or 1))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(_eval_one, cases))

    latencies = [r["latency_ms"] for r in results]
    passed_count = sum(1 for r in results if r["passed"])
    total = len(results)
    pass_rate = round(passed_count / total, 4) if total else 0.0
    total_cost = round(sum(float(r.get("cost_usd") or 0.0) for r in results), 6)
    git_sha, git_branch = _detect_git_metadata()

    now = dt.datetime.now(dt.timezone.utc)
    summary: dict[str, Any] = {
        "run_id": now.strftime("run-%Y%m%d-%H%M%S"),
        "timestamp_utc": now.isoformat(),
        "suite_name": suite.get("suite_name", suite_path.stem),
        "target": target_type,
        "model": model if target_type in ("gateway", "openai", "gemini") else None,
        "git_sha": git_sha,
        "git_branch": git_branch,
        "tag": tag,
        "prompt_sha": prompt_sha,
        "runs_per_case": trials,
        "passed": passed_count,
        "total": total,
        "pass_rate": pass_rate,
        "p50_latency_ms": int(statistics.median(latencies)) if latencies else 0,
        "p95_latency_ms": _percentile(latencies, 95),
        "total_cost_usd": total_cost,
        "regressions": [],
        "improvements": [],
        "cases": results,
    }

    if trials > 1 and total:
        summary["pass_at_k_rate"] = round(
            sum(1 for r in results if r.get("pass_at_k")) / total, 4
        )
        summary["pass_power_k_rate"] = round(
            sum(1 for r in results if r.get("pass_power_k")) / total, 4
        )
        summary["flaky_cases"] = [r["id"] for r in results if r.get("flaky")]

    if baseline:
        summary.update(diff_runs(summary, baseline))

    return summary


def render_markdown(summary: dict[str, Any]) -> str:
    """Render a GitHub-flavored Markdown regression table."""
    lines = [
        f"## Evalgate Report: `{summary['suite_name']}` (`{summary['run_id']}`)",
        "",
        f"- **Target:** `{summary.get('target', 'unknown')}`"
        + (f" (`{summary['model']}`)" if summary.get("model") else ""),
        f"- **Pass rate:** **{summary['passed']}/{summary['total']}** ({summary['pass_rate'] * 100:.1f}%)",
        f"- **Latency:** p50 `{summary['p50_latency_ms']} ms` | p95 `{summary.get('p95_latency_ms', 0)} ms`",
    ]
    if summary.get("runs_per_case", 1) > 1:
        lines.append(
            f"- **Reliability ({summary['runs_per_case']} trials/case):** "
            f"pass@k `{summary.get('pass_at_k_rate', 0) * 100:.1f}%` | "
            f"pass^k `{summary.get('pass_power_k_rate', 0) * 100:.1f}%`"
        )
    if summary.get("total_cost_usd"):
        lines.append(f"- **Estimated cost:** `${summary['total_cost_usd']:.6f}`")
    if summary.get("git_sha") or summary.get("tag"):
        meta = [
            f"commit `{summary['git_sha']}`" if summary.get("git_sha") else "",
            f"branch `{summary['git_branch']}`" if summary.get("git_branch") else "",
            f"tag `{summary['tag']}`" if summary.get("tag") else "",
        ]
        lines.append(f"- **Metadata:** {', '.join(m for m in meta if m)}")
    if summary.get("baseline_run_id"):
        lines.append(
            f"- **Delta vs `{summary['baseline_run_id']}`:** "
            f"`{summary['pass_rate_delta'] * 100:+.1f}%` pass rate, "
            f"`{summary['p50_latency_delta_ms']:+d} ms` p50 latency"
        )
    regressions = summary.get("regressions") or []
    lines.append(
        f"- **Regressions:** {', '.join(f'`{r}`' for r in regressions) if regressions else 'none'}"
    )
    lines.extend(
        [
            "",
            "| Case | Category | Status | Latency (ms) | Notes |",
            "| :--- | :--- | :--- | ---: | :--- |",
        ]
    )
    for c in summary.get("cases", []):
        if c.get("regressed"):
            status = "REGRESSION"
        elif c.get("flaky"):
            status = f"FLAKY ({c.get('trials_passed')}/{c.get('trials')})"
        elif c.get("improved"):
            status = "FIXED"
        elif c.get("passed"):
            status = "PASS"
        else:
            status = "FAIL"
        notes = str(c.get("reason", "ok")).replace("|", "\\|")
        lines.append(
            f"| `{c['id']}` | {c.get('category', 'general')} | {status} | {c.get('latency_ms', 0)} | {notes} |"
        )
    return "\n".join(lines) + "\n"


def render_junit_xml(summary: dict[str, Any]) -> str:
    """Render a JUnit XML test report for GitHub Checks / GitLab / Jenkins."""
    cases = summary.get("cases", [])
    failures = sum(1 for c in cases if not c.get("passed"))
    total_time_s = sum(int(c.get("latency_ms", 0)) for c in cases) / 1000.0
    suite_el = ET.Element(
        "testsuite",
        attrib={
            "name": str(summary.get("suite_name", "evalgate")),
            "tests": str(len(cases)),
            "failures": str(failures),
            "time": f"{total_time_s:.3f}",
        },
    )
    for c in cases:
        tc = ET.SubElement(
            suite_el,
            "testcase",
            attrib={
                "classname": str(c.get("category", "general")),
                "name": str(c["id"]),
                "time": f"{int(c.get('latency_ms', 0)) / 1000.0:.3f}",
            },
        )
        if not c.get("passed"):
            fail = ET.SubElement(
                tc,
                "failure",
                attrib={
                    "type": "REGRESSION" if c.get("regressed") else "AssertionError",
                    "message": str(c.get("reason", "failed")),
                },
            )
            fail.text = str(c.get("output", ""))
    return ET.tostring(suite_el, encoding="unicode", xml_declaration=True) + "\n"


def _cmd_run(args: argparse.Namespace) -> int:
    headers = _parse_headers(args.header)
    system_prompt: str | None = None
    prompt_sha: str | None = None
    if args.system_prompt_file:
        system_prompt = args.system_prompt_file.read_text(encoding="utf-8")
        prompt_sha = hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()[:12]

    summary = run_suite(
        args.suite,
        target_type=args.target,
        model=args.model,
        cmd=args.cmd,
        base_url=args.base_url,
        url=args.url,
        response_key=args.response_key,
        headers=headers,
        baseline_path=args.baseline,
        concurrency=args.concurrency,
        timeout_s=args.timeout,
        runs_per_case=args.runs,
        system_prompt=system_prompt,
        prompt_sha=prompt_sha,
        tag=args.tag,
        max_retries=args.retries,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    md = render_markdown(summary)
    args.out.write_text(md, encoding="utf-8")

    json_out = args.out.with_suffix(".json")
    json_payload = json.dumps(summary, indent=2) + "\n"
    json_out.write_text(json_payload, encoding="utf-8")

    history_dir = args.out.parent / "history"
    history_dir.mkdir(parents=True, exist_ok=True)
    (history_dir / f"{summary['run_id']}.json").write_text(
        json_payload, encoding="utf-8"
    )

    if args.junit:
        args.junit.parent.mkdir(parents=True, exist_ok=True)
        args.junit.write_text(render_junit_xml(summary), encoding="utf-8")

    if args.storage:
        dest = open_run_store(args.storage).save_run(summary)
        print(f"Uploaded run to {dest}")

    print(
        f"evalgate: {summary['passed']}/{summary['total']} passed "
        f"({summary['pass_rate'] * 100:.1f}%), "
        f"{len(summary['regressions'])} regressions, "
        f"p50={summary['p50_latency_ms']}ms"
    )
    print(f"Reports: {args.out} | {json_out}")

    if args.fail_on_regression and summary["regressions"]:
        print(
            f"FAIL: regressions detected: {', '.join(summary['regressions'])}",
            file=sys.stderr,
        )
        return 1
    if args.min_pass_rate is not None and summary["pass_rate"] < args.min_pass_rate:
        print(
            f"FAIL: pass rate {summary['pass_rate']:.2%} < min {args.min_pass_rate:.2%}",
            file=sys.stderr,
        )
        return 1
    if args.max_cost_usd is not None and summary.get("total_cost_usd", 0.0) > args.max_cost_usd:
        print(
            f"FAIL: cost ${summary['total_cost_usd']:.6f} > max ${args.max_cost_usd:.6f}",
            file=sys.stderr,
        )
        return 1
    return 0


def _cmd_baseline(args: argparse.Namespace) -> int:
    run_data = json.loads(args.source.read_text(encoding="utf-8"))
    baseline = {
        "run_id": run_data.get("run_id"),
        "suite_name": run_data.get("suite_name"),
        "pass_rate": run_data.get("pass_rate"),
        "passed": run_data.get("passed"),
        "total": run_data.get("total"),
        "p50_latency_ms": run_data.get("p50_latency_ms"),
        "total_cost_usd": run_data.get("total_cost_usd", 0.0),
        "cases": {
            c["id"]: {"passed": c["passed"], "latency_ms": c.get("latency_ms", 0)}
            for c in run_data.get("cases", [])
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
    print(f"Updated baseline {args.out} from {run_data.get('run_id')}")
    return 0


def _cmd_diff(args: argparse.Namespace) -> int:
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    candidate.update(diff_runs(candidate, baseline))
    print(render_markdown(candidate))
    return 1 if (args.fail_on_regression and candidate.get("regressions")) else 0


def _cmd_upload(args: argparse.Namespace) -> int:
    store = open_run_store(args.to)
    raw = json.loads(args.source.read_text(encoding="utf-8"))
    runs = (
        convert_yardstiq_report(raw, tag=args.tag)
        if args.from_yardstiq
        else [raw]
    )
    for run in runs:
        if args.tag and not run.get("tag"):
            run["tag"] = args.tag
        dest = store.save_run(run)
        print(f"Uploaded {run.get('run_id')} -> {dest}")
    return 0


def _cmd_init(args: argparse.Namespace) -> int:
    root = args.dir
    suite_path = root / "cases" / "suite.json"
    baseline_path = root / "cases" / "baseline.json"
    workflow_path = root / ".github" / "workflows" / "eval.yml"

    starter_suite = {
        "suite_name": f"{root.resolve().name}-checks-v1",
        "cases": [
            {
                "id": "json-output-valid",
                "category": "structured_output",
                "prompt": "Return strict JSON with keys status and summary.",
                "json_valid": True,
                "expected_keys": ["status", "summary"],
                "max_latency_ms": 2000,
                "candidate_output": '{"status": "ok", "summary": "ready"}',
                "latency_ms": 120,
            }
        ],
    }
    starter_baseline = {
        "run_id": "baseline-init",
        "suite_name": starter_suite["suite_name"],
        "pass_rate": 1.0,
        "passed": 1,
        "total": 1,
        "p50_latency_ms": 120,
        "cases": {"json-output-valid": {"passed": True, "latency_ms": 120}},
    }
    starter_workflow = (
        "name: Evalgate\n"
        "on: [pull_request, workflow_dispatch]\n"
        "jobs:\n"
        "  eval:\n"
        "    runs-on: ubuntu-latest\n"
        "    steps:\n"
        "      - uses: actions/checkout@v4\n"
        "      - uses: actions/setup-python@v5\n"
        "        with:\n"
        "          python-version: '3.12'\n"
        "      - run: pip install evalgate\n"
        "      - run: evalgate run --target fixture --junit reports/junit.xml --fail-on-regression\n"
    )

    for path, content in (
        (suite_path, json.dumps(starter_suite, indent=2) + "\n"),
        (baseline_path, json.dumps(starter_baseline, indent=2) + "\n"),
        (workflow_path, starter_workflow),
    ):
        if path.exists() and not args.force:
            print(f"Skipped existing {path} (use --force to overwrite)")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        print(f"Created {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evalgate",
        description="Zero-dependency CI/CD prompt & agent regression gate.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_run = sub.add_parser("run", help="Run an eval suite and compare to baseline.")
    p_run.add_argument("--suite", type=Path, default=Path("cases/suite.json"))
    p_run.add_argument("--baseline", type=Path, default=Path("cases/baseline.json"))
    p_run.add_argument("--out", type=Path, default=Path("reports/latest.md"))
    p_run.add_argument("--junit", type=Path, default=None, help="Write JUnit XML report")
    p_run.add_argument(
        "--target",
        choices=["gateway", "openai", "gemini", "cmd", "http", "fixture"],
        default="fixture",
    )
    p_run.add_argument("--model", default="gemini-2.5-flash")
    p_run.add_argument("--base-url", help="AI gateway or OpenAI-compatible base URL")
    p_run.add_argument("--cmd", help="Shell command for --target cmd")
    p_run.add_argument("--url", help="Endpoint URL for --target http")
    p_run.add_argument("--response-key", default="output")
    p_run.add_argument("--header", action="append", help="Extra HTTP header 'Key: Value'")
    p_run.add_argument("--system-prompt-file", type=Path, default=None)
    p_run.add_argument("--tag", default=None, help="Label for this run (e.g. prompt-v3)")
    p_run.add_argument("--runs", type=int, default=1, help="Trials per case for pass@k / pass^k")
    p_run.add_argument("--retries", type=int, default=2, help="HTTP retries on 429/5xx")
    p_run.add_argument("--concurrency", type=int, default=4)
    p_run.add_argument("--timeout", type=float, default=60.0)
    p_run.add_argument("--storage", default=None, help="Optional gs://bucket/prefix or local dir to push run JSON")
    p_run.add_argument("--fail-on-regression", action="store_true")
    p_run.add_argument("--min-pass-rate", type=float, default=None)
    p_run.add_argument("--max-cost-usd", type=float, default=None)
    p_run.set_defaults(func=_cmd_run)

    p_base = sub.add_parser("baseline", help="Promote a run JSON to baseline.json.")
    p_base.add_argument("--from", dest="source", type=Path, default=Path("reports/latest.json"))
    p_base.add_argument("--out", type=Path, default=Path("cases/baseline.json"))
    p_base.set_defaults(func=_cmd_baseline)

    p_diff = sub.add_parser("diff", help="Compare two run JSON files.")
    p_diff.add_argument("--baseline", type=Path, required=True)
    p_diff.add_argument("--candidate", type=Path, required=True)
    p_diff.add_argument("--fail-on-regression", action="store_true")
    p_diff.set_defaults(func=_cmd_diff)

    p_up = sub.add_parser("upload", help="Upload a run JSON (or yardstiq export) to GCS or local store.")
    p_up.add_argument("--from", dest="source", type=Path, required=True)
    p_up.add_argument("--to", required=True, help="Destination gs://bucket/prefix or local directory")
    p_up.add_argument("--from-yardstiq", action="store_true", help="Convert yardstiq JSON export before uploading")
    p_up.add_argument("--tag", default=None)
    p_up.set_defaults(func=_cmd_upload)

    p_init = sub.add_parser("init", help="Scaffold starter suite, baseline, and GitHub Actions workflow.")
    p_init.add_argument("--dir", type=Path, default=Path("."))
    p_init.add_argument("--force", action="store_true")
    p_init.set_defaults(func=_cmd_init)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
