# evalgate

A zero-dependency CI/CD reliability gate for prompts, models, and AI agents — plus a live GCS-backed read-only Streamable HTTP MCP server for querying eval history from Gemini, Antigravity, or any MCP client.

Point `evalgate` at an AI gateway, Gemini API, local CLI, or HTTP endpoint. It runs your suite in parallel (with retries and multi-trial `pass@k` / `pass^k` reliability stats), grades outputs against deterministic assertions, tool-call checks, cost/latency budgets, and optional LLM-as-a-Judge rubrics, diffs against `baseline.json`, exports Markdown + JUnit XML, uploads runs to GCS, and exits `1` on regressions.

## Quick start

Zero pip dependencies required for the core CLI (Python 3.10+ stdlib only):

```bash
# Scaffold starter suite, baseline, and GitHub Actions workflow in a new repo
python3 -m evalgate init

# Offline smoke test using bundled fixtures
python3 -m evalgate run \
  --target fixture \
  --suite cases/suite.json \
  --baseline cases/baseline.json \
  --out reports/latest.md \
  --junit reports/junit.xml \
  --fail-on-regression
```

### Run against Gemini or any AI gateway (with reliability stats & GCS upload)

```bash
export GEMINI_API_KEY="your-key"

python3 -m evalgate run \
  --target gemini \
  --model gemini-2.5-flash \
  --system-prompt-file prompts/system.md \
  --runs 3 \
  --tag prompt-v2 \
  --max-cost-usd 0.05 \
  --storage gs://your-eval-bucket/history \
  --fail-on-regression
```

### Other targets & commands

```bash
# OpenAI-compatible AI gateway (LiteLLM, OpenRouter, Cloudflare AI Gateway, vLLM)
export EVALGATE_GATEWAY_URL="https://your-ai-gateway.example.com/v1"
export EVALGATE_API_KEY="your-key"
python3 -m evalgate run --target gateway --model gemini-2.5-flash --fail-on-regression

# Any local CLI / script (pipes prompt to stdin, grades stdout)
python3 -m evalgate run --target cmd --cmd "python3 my_agent.py" --fail-on-regression

# Any custom HTTP agent endpoint (supports tool_calls + cost_usd fields)
python3 -m evalgate run --target http --url https://agent.example.com/run --response-key answer

# Promote a baseline, diff two runs, or upload a run / yardstiq JSON export to GCS
python3 -m evalgate baseline --from reports/latest.json --out cases/baseline.json
python3 -m evalgate diff --baseline cases/baseline.json --candidate reports/latest.json
python3 -m evalgate upload --from reports/latest.json --to gs://your-eval-bucket/history
python3 -m evalgate upload --from yardstiq-bench.json --to gs://your-eval-bucket/history --from-yardstiq
```

## Supported assertions

Each case in `cases/suite.json` supports any combination of:
- **Structured JSON:** `json_valid`, `expected_keys`, `expected_json`, `strict_json`
- **Text & safety:** `required_tokens`, `forbidden_tokens`, `forbidden_prefixes` (CSV formula injection), `regex_match`, `regex_not_match`
- **Agent tool calls:** `expected_tools`, `forbidden_tools`, `max_tool_calls`
- **Budgets:** `max_latency_ms`, `max_output_tokens`, `max_cost_usd`
- **Custom & LLM graders:** `grader_cmd` (pipes output to any shell/Python command; exit `0` = pass) and `llm_judge` (`{"rubric": "...", "min_score": 4, "scale": 5}`)

## GitHub Actions

A ready-to-use workflow lives at `.github/workflows/eval.yml`. On every pull request it runs `evalgate`, posts/updates a sticky PR comment with the per-case regression table, and fails the check if any case regresses.

## Live Remote MCP server (Cloud Run + GCS)

Expose live eval history to Gemini or any MCP-compatible agent over Streamable HTTP:

```bash
pip install -e ".[mcp]"
export EVALGATE_STORAGE_URI="gs://your-eval-bucket/history"  # or local "reports"
python3 -m evalgate.mcp_server --port 8080
```

Read-only tools exposed:
- `list_eval_runs(limit=10, branch=None, tag=None)` — recent runs with pass rate, latency, cost, commit SHA, and regressions
- `get_regression_diff(run_id="latest", baseline_id=None)` — pass-rate, latency, and cost deltas against baseline or any prior run
- `get_failing_cases(run_id="latest")` — failing/regressed cases with exact assertion reasons and outputs
- `get_flaky_cases(window=10)` — cases that oscillate between pass and fail across the last `N` runs
- `compare_models(suite_name=None)` — model leaderboard ranked by latest pass rate, median p50 latency, and average cost
- `search_case_history(case_id, limit=10)` — trace a single case across commits and tags to pinpoint when it broke

Deploy to Cloud Run backed by a live GCS bucket (new CI runs appear immediately with zero redeploy):

```bash
gcloud run deploy evalgate-mcp \
  --source . \
  --region us-central1 \
  --set-env-vars EVALGATE_STORAGE_URI=gs://your-eval-bucket/history \
  --no-allow-unauthenticated
```

## Tests

```bash
python3 -m unittest discover -s tests -v
```

## License

MIT
