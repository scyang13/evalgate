"""Unit tests for evalgate v0.2 features (GCS store, pass@k, tool_calls, judge, MCP)."""

import io
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from evalgate.graders import grade_result
from evalgate.mcp_server import (
    compare_models,
    get_regression_diff,
    list_eval_runs,
    search_case_history,
)
from evalgate.runner import main, render_junit_xml
from evalgate.storage import GCSRunStore, convert_yardstiq_report, parse_gcs_uri
from evalgate.targets import TargetResult, estimate_cost_usd, run_http_target


class _FakeHTTPResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *_: object) -> None:
        return None


class TestV02Features(unittest.TestCase):
    def test_tool_call_and_cost_assertions(self) -> None:
        case = {
            "expected_tools": ["search_docs"],
            "forbidden_tools": ["delete_db"],
            "max_tool_calls": 2,
            "max_cost_usd": 0.005,
        }
        ok_res = TargetResult(
            output="done",
            latency_ms=100,
            tool_calls=[{"name": "search_docs", "arguments": {"q": "mcp"}}],
            cost_usd=0.001,
        )
        passed, reasons = grade_result(case, ok_res)
        self.assertTrue(passed, reasons)

        bad_res = TargetResult(
            output="done",
            latency_ms=100,
            tool_calls=[
                {"name": "delete_db"},
                {"name": "a"},
                {"name": "b"},
            ],
            cost_usd=0.02,
        )
        passed, reasons = grade_result(case, bad_res)
        self.assertFalse(passed)
        self.assertEqual(len(reasons), 4)

    def test_llm_judge_grader_mocked(self) -> None:
        case = {
            "id": "helpful-answer",
            "prompt": "Explain exponential backoff.",
            "llm_judge": {
                "rubric": "Accurate and concise explanation.",
                "min_score": 4,
                "target": "gemini",
            },
        }
        with mock.patch(
            "evalgate.graders.execute_target",
            return_value=TargetResult('{"score": 5, "reason": "clear and accurate"}', 120),
        ):
            passed, reasons = grade_result(case, TargetResult("Backoff doubles delay.", 50))
            self.assertTrue(passed, reasons)

        with mock.patch(
            "evalgate.graders.execute_target",
            return_value=TargetResult('{"score": 2, "reason": "vague"}', 120),
        ):
            passed, reasons = grade_result(case, TargetResult("Wait a bit.", 50))
            self.assertFalse(passed)
            self.assertIn("llm_judge score 2/5", reasons[0])

    def test_http_retry_on_429(self) -> None:
        calls = {"n": 0}

        def _fake_urlopen(req: object, timeout: float = 60.0) -> _FakeHTTPResponse:
            calls["n"] += 1
            if calls["n"] == 1:
                raise urllib.error.HTTPError(
                    "https://agent.test/run", 429, "Too Many Requests", {}, io.BytesIO(b"")
                )
            return _FakeHTTPResponse(b'{"output": "recovered"}')

        with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen), mock.patch(
            "time.sleep"
        ):
            res = run_http_target({"id": "c1", "prompt": "hi"}, url="https://agent.test/run")
            self.assertIsNone(res.error)
            self.assertEqual(res.output, "recovered")
            self.assertEqual(calls["n"], 2)

    def test_estimate_cost_usd(self) -> None:
        cost = estimate_cost_usd("gemini-2.5-flash", 1000, 500)
        self.assertIsNotNone(cost)
        self.assertAlmostEqual(cost or 0.0, 0.00045, places=6)

    def test_multi_trial_flakiness_and_junit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            counter_file = tmp_path / "count.txt"
            # Flaky script: passes on odd calls, fails on even calls
            flaky_script = tmp_path / "flaky.py"
            flaky_script.write_text(
                f"from pathlib import Path\n"
                f"p = Path({str(counter_file)!r})\n"
                f"n = int(p.read_text()) + 1 if p.exists() else 1\n"
                f"p.write_text(str(n))\n"
                f"print('PASS_TOKEN' if n % 2 == 1 else 'FAIL_TOKEN')\n",
                encoding="utf-8",
            )
            suite = tmp_path / "suite.json"
            suite.write_text(
                json.dumps(
                    {
                        "suite_name": "flaky-suite",
                        "cases": [
                            {
                                "id": "flaky-case",
                                "prompt": "go",
                                "required_tokens": ["PASS_TOKEN"],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            out_md = tmp_path / "latest.md"
            junit_xml = tmp_path / "junit.xml"
            code = main(
                [
                    "run",
                    "--target",
                    "cmd",
                    "--cmd",
                    f"{sys.executable} {flaky_script}",
                    "--suite",
                    str(suite),
                    "--baseline",
                    str(tmp_path / "nonexistent.json"),
                    "--out",
                    str(out_md),
                    "--junit",
                    str(junit_xml),
                    "--runs",
                    "3",
                    "--tag",
                    "pr-99",
                ]
            )
            self.assertEqual(code, 0)
            data = json.loads(out_md.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(data["runs_per_case"], 3)
            self.assertEqual(data["pass_at_k_rate"], 1.0)
            self.assertEqual(data["pass_power_k_rate"], 0.0)
            self.assertEqual(data["flaky_cases"], ["flaky-case"])
            self.assertEqual(data["tag"], "pr-99")
            self.assertIn("<failure", junit_xml.read_text(encoding="utf-8"))

    def test_init_and_yardstiq_upload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            self.assertEqual(main(["init", "--dir", str(tmp_path / "proj")]), 0)
            self.assertTrue((tmp_path / "proj/cases/suite.json").exists())
            self.assertTrue((tmp_path / "proj/.github/workflows/eval.yml").exists())

            yardstiq_export = tmp_path / "yardstiq.json"
            yardstiq_export.write_text(
                json.dumps(
                    {
                        "suite": "coding-bench",
                        "results": [
                            {
                                "name": "quicksort",
                                "responses": [
                                    {"model": "gemini-2.5-flash", "content": "ok", "latencyMs": 310, "cost": 0.0004},
                                    {"model": "claude-sonnet", "content": "ok", "latencyMs": 620, "cost": 0.0021},
                                ],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            runs = convert_yardstiq_report(json.loads(yardstiq_export.read_text(encoding="utf-8")))
            self.assertEqual(len(runs), 2)

            store_dir = tmp_path / "store"
            self.assertEqual(
                main(
                    [
                        "upload",
                        "--from",
                        str(yardstiq_export),
                        "--to",
                        str(store_dir),
                        "--from-yardstiq",
                        "--tag",
                        "bench-v1",
                    ]
                ),
                0,
            )
            listed = list_eval_runs(reports_dir=store_dir)
            self.assertEqual(len(listed), 2)
            board = compare_models(reports_dir=store_dir)
            self.assertEqual(len(board), 2)
            self.assertEqual(board[0]["model"], "gemini-2.5-flash")

    def test_gcs_store_mocked_and_mcp_new_tools(self) -> None:
        bucket, prefix = parse_gcs_uri("gs://demo-bucket/history/")
        self.assertEqual((bucket, prefix), ("demo-bucket", "history"))

        run_a = {
            "run_id": "run-a",
            "timestamp_utc": "2026-12-01T10:00:00+00:00",
            "suite_name": "core",
            "model": "gemini-2.5-flash",
            "git_sha": "aaa111",
            "git_branch": "main",
            "tag": "v1",
            "passed": 2,
            "total": 2,
            "pass_rate": 1.0,
            "p50_latency_ms": 200,
            "total_cost_usd": 0.001,
            "regressions": [],
            "cases": [
                {"id": "c1", "passed": True, "latency_ms": 180, "reason": "ok"},
                {"id": "c2", "passed": True, "latency_ms": 220, "reason": "ok"},
            ],
        }
        run_b = {
            "run_id": "run-b",
            "timestamp_utc": "2026-12-01T11:00:00+00:00",
            "suite_name": "core",
            "model": "gemini-2.5-pro",
            "git_sha": "bbb222",
            "git_branch": "feat/prompt-v2",
            "tag": "v2",
            "passed": 1,
            "total": 2,
            "pass_rate": 0.5,
            "p50_latency_ms": 420,
            "total_cost_usd": 0.008,
            "regressions": ["c2"],
            "cases": [
                {"id": "c1", "passed": True, "latency_ms": 380, "reason": "ok"},
                {"id": "c2", "passed": False, "regressed": True, "latency_ms": 460, "reason": "missing token"},
            ],
        }

        def _fake_gcs(req: object, timeout: float = 20.0) -> _FakeHTTPResponse:
            url = req.full_url  # type: ignore[attr-defined]
            if "uploadType=media" in url:
                return _FakeHTTPResponse(b'{"name": "history/run-b.json"}')
            if "alt=media" not in url:
                return _FakeHTTPResponse(
                    json.dumps(
                        {"items": [{"name": "history/run-a.json"}, {"name": "history/run-b.json"}]}
                    ).encode()
                )
            if "run-a.json" in url:
                return _FakeHTTPResponse(json.dumps(run_a).encode())
            return _FakeHTTPResponse(json.dumps(run_b).encode())

        with mock.patch("evalgate.storage.get_gcs_access_token", return_value="tok"), mock.patch(
            "urllib.request.urlopen", side_effect=_fake_gcs
        ):
            store = GCSRunStore("gs://demo-bucket/history")
            self.assertTrue(store.save_run(run_b).startswith("gs://demo-bucket/history/"))
            runs = store.list_runs()
            self.assertEqual([r["run_id"] for r in runs], ["run-a", "run-b"])

            # Verify new MCP tools directly against mocked GCS URI
            diff = get_regression_diff("run-b", baseline_id="run-a", reports_dir="gs://demo-bucket/history")
            self.assertEqual(diff["regressions"], ["c2"])
            self.assertEqual(diff["pass_rate_delta"], -0.5)

            history = search_case_history("c2", reports_dir="gs://demo-bucket/history")
            self.assertEqual(len(history), 2)
            self.assertEqual(history[-1]["git_sha"], "bbb222")
            self.assertFalse(history[-1]["passed"])

            board = compare_models(reports_dir="gs://demo-bucket/history")
            self.assertEqual(board[0]["model"], "gemini-2.5-flash")
            self.assertEqual(board[1]["model"], "gemini-2.5-pro")

            xml = render_junit_xml(run_b)
            self.assertIn('failures="1"', xml)


if __name__ == "__main__":
    unittest.main()
