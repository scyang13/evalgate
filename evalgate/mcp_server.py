"""Read-only Streamable HTTP MCP server exposing live evalgate run history."""

from __future__ import annotations

import argparse
import os
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from evalgate.runner import diff_runs
from evalgate.storage import open_run_store


def load_runs(reports_dir: Path | str | None = None) -> list[dict[str, Any]]:
    """Load run JSON files from local reports/ or live GCS (EVALGATE_STORAGE_URI)."""
    return open_run_store(reports_dir).list_runs()


def list_eval_runs(
    limit: int = 10,
    branch: str | None = None,
    tag: str | None = None,
    reports_dir: Path | str | None = None,
) -> list[dict[str, Any]]:
    """List recent eval runs with pass rate, latency, cost, commit, and regressions."""
    runs = load_runs(reports_dir)
    if branch:
        runs = [r for r in runs if r.get("git_branch") == branch]
    if tag:
        runs = [r for r in runs if r.get("tag") == tag]
    runs = runs[-max(1, limit) :]
    return [
        {
            "run_id": r.get("run_id"),
            "timestamp_utc": r.get("timestamp_utc"),
            "suite_name": r.get("suite_name"),
            "target": r.get("target"),
            "model": r.get("model"),
            "git_sha": r.get("git_sha"),
            "git_branch": r.get("git_branch"),
            "tag": r.get("tag"),
            "passed": r.get("passed"),
            "total": r.get("total"),
            "pass_rate": r.get("pass_rate"),
            "p50_latency_ms": r.get("p50_latency_ms"),
            "p95_latency_ms": r.get("p95_latency_ms"),
            "total_cost_usd": r.get("total_cost_usd"),
            "regressions": r.get("regressions", []),
        }
        for r in runs
    ]


def _find_run(run_id: str, reports_dir: Path | str | None = None) -> dict[str, Any] | None:
    runs = load_runs(reports_dir)
    if not runs:
        return None
    if run_id == "latest":
        return runs[-1]
    return next((r for r in runs if r.get("run_id") == run_id), None)


def get_regression_diff(
    run_id: str = "latest",
    baseline_id: str | None = None,
    reports_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Compare an eval run against its baseline (or another run_id) and return deltas."""
    target = _find_run(run_id, reports_dir)
    if not target:
        return {"error": f"run_id '{run_id}' not found"}

    if baseline_id:
        base = _find_run(baseline_id, reports_dir)
        if not base:
            return {"error": f"baseline_id '{baseline_id}' not found"}
        # Copy cases so diff_runs doesn't mutate caller state
        target_copy = {**target, "cases": [dict(c) for c in target.get("cases", [])]}
        delta = diff_runs(target_copy, base)
        return {
            "run_id": target.get("run_id"),
            "model": target.get("model"),
            "git_sha": target.get("git_sha"),
            "tag": target.get("tag"),
            "pass_rate": target.get("pass_rate"),
            "p50_latency_ms": target.get("p50_latency_ms"),
            **delta,
        }

    return {
        "run_id": target.get("run_id"),
        "model": target.get("model"),
        "git_sha": target.get("git_sha"),
        "tag": target.get("tag"),
        "baseline_run_id": target.get("baseline_run_id"),
        "pass_rate": target.get("pass_rate"),
        "pass_rate_delta": target.get("pass_rate_delta"),
        "p50_latency_ms": target.get("p50_latency_ms"),
        "p50_latency_delta_ms": target.get("p50_latency_delta_ms"),
        "total_cost_usd": target.get("total_cost_usd"),
        "regressions": target.get("regressions", []),
        "improvements": target.get("improvements", []),
    }


def get_failing_cases(
    run_id: str = "latest", reports_dir: Path | str | None = None
) -> list[dict[str, Any]]:
    """Return failing or regressed cases with failure reasons and outputs."""
    target = _find_run(run_id, reports_dir)
    if not target:
        return [{"error": f"run_id '{run_id}' not found"}]
    return [c for c in target.get("cases", []) if not c.get("passed")]


def get_flaky_cases(
    window: int = 10, reports_dir: Path | str | None = None
) -> list[dict[str, Any]]:
    """Find cases that flip between pass and fail across the last N runs."""
    runs = load_runs(reports_dir)[-max(1, window) :]
    history: dict[str, list[bool]] = defaultdict(list)
    for run in runs:
        for case in run.get("cases", []):
            history[case["id"]].append(bool(case.get("passed")))

    flaky: list[dict[str, Any]] = []
    for case_id, outcomes in sorted(history.items()):
        flips = sum(1 for a, b in zip(outcomes, outcomes[1:]) if a != b)
        if flips > 0:
            flaky.append(
                {
                    "id": case_id,
                    "runs_checked": len(outcomes),
                    "passes": sum(outcomes),
                    "fails": len(outcomes) - sum(outcomes),
                    "flips": flips,
                    "pass_rate": round(sum(outcomes) / len(outcomes), 4),
                }
            )
    return sorted(flaky, key=lambda item: item["flips"], reverse=True)


def compare_models(
    suite_name: str | None = None, reports_dir: Path | str | None = None
) -> list[dict[str, Any]]:
    """Aggregate pass rate, latency, and cost across models in eval history."""
    runs = load_runs(reports_dir)
    if suite_name:
        runs = [r for r in runs if r.get("suite_name") == suite_name]

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        label = str(run.get("model") or run.get("target") or "unknown")
        grouped[label].append(run)

    leaderboard: list[dict[str, Any]] = []
    for model_name, model_runs in grouped.items():
        pass_rates = [float(r.get("pass_rate", 0.0)) for r in model_runs]
        latencies = [int(r.get("p50_latency_ms", 0)) for r in model_runs]
        costs = [float(r.get("total_cost_usd") or 0.0) for r in model_runs]
        latest = model_runs[-1]
        leaderboard.append(
            {
                "model": model_name,
                "runs": len(model_runs),
                "latest_run_id": latest.get("run_id"),
                "latest_pass_rate": latest.get("pass_rate"),
                "avg_pass_rate": round(statistics.mean(pass_rates), 4),
                "median_p50_latency_ms": int(statistics.median(latencies)),
                "avg_cost_usd": round(statistics.mean(costs), 6),
                "latest_regressions": latest.get("regressions", []),
            }
        )
    return sorted(leaderboard, key=lambda x: (-x["latest_pass_rate"], x["median_p50_latency_ms"]))


def search_case_history(
    case_id: str, limit: int = 10, reports_dir: Path | str | None = None
) -> list[dict[str, Any]]:
    """Trace a single test case across recent runs/commits to pinpoint when it broke."""
    runs = load_runs(reports_dir)
    timeline: list[dict[str, Any]] = []
    for run in runs:
        match = next((c for c in run.get("cases", []) if c.get("id") == case_id), None)
        if not match:
            continue
        timeline.append(
            {
                "run_id": run.get("run_id"),
                "timestamp_utc": run.get("timestamp_utc"),
                "model": run.get("model"),
                "git_sha": run.get("git_sha"),
                "git_branch": run.get("git_branch"),
                "tag": run.get("tag"),
                "passed": match.get("passed"),
                "regressed": match.get("regressed", False),
                "latency_ms": match.get("latency_ms"),
                "reason": match.get("reason"),
            }
        )
    return timeline[-max(1, limit) :]


def create_mcp_server(host: str = "0.0.0.0", port: int = 8080) -> Any:
    """Create and configure the FastMCP server (requires optional [mcp] extra)."""
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations

    read_only = ToolAnnotations(readOnlyHint=True)
    mcp = FastMCP(
        "evalgate",
        host=host,
        port=port,
        stateless_http=True,
        json_response=True,
    )

    @mcp.tool(name="list_eval_runs", annotations=read_only)
    def _list_eval_runs(
        limit: int = 10,
        branch: str | None = None,
        tag: str | None = None,
    ) -> list[dict[str, Any]]:
        """List recent eval runs with pass rate, latency, cost, commit SHA, and regressions."""
        return list_eval_runs(limit=limit, branch=branch, tag=tag)

    @mcp.tool(name="get_regression_diff", annotations=read_only)
    def _get_regression_diff(
        run_id: str = "latest",
        baseline_id: str | None = None,
    ) -> dict[str, Any]:
        """Compare an eval run against its baseline (or another run_id) and return deltas."""
        return get_regression_diff(run_id=run_id, baseline_id=baseline_id)

    @mcp.tool(name="get_failing_cases", annotations=read_only)
    def _get_failing_cases(run_id: str = "latest") -> list[dict[str, Any]]:
        """Return failing or regressed cases with failure reasons and raw outputs."""
        return get_failing_cases(run_id=run_id)

    @mcp.tool(name="get_flaky_cases", annotations=read_only)
    def _get_flaky_cases(window: int = 10) -> list[dict[str, Any]]:
        """Find cases that flip between pass and fail across the last N runs."""
        return get_flaky_cases(window=window)

    @mcp.tool(name="compare_models", annotations=read_only)
    def _compare_models(suite_name: str | None = None) -> list[dict[str, Any]]:
        """Compare models across eval history by pass rate, median latency, and cost."""
        return compare_models(suite_name=suite_name)

    @mcp.tool(name="search_case_history", annotations=read_only)
    def _search_case_history(case_id: str, limit: int = 10) -> list[dict[str, Any]]:
        """Trace one test case across commits and runs to pinpoint when it broke or recovered."""
        return search_case_history(case_id=case_id, limit=limit)

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Start evalgate MCP server.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8080")))
    args = parser.parse_args()

    mcp = create_mcp_server(host=args.host, port=args.port)
    mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()
