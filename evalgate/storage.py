"""Zero-dependency local and Google Cloud Storage (GCS) run store + yardstiq importer."""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import json
import os
import statistics
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


def is_gcs_uri(value: str | Path | None) -> bool:
    return isinstance(value, str) and value.startswith("gs://")


def parse_gcs_uri(uri: str) -> tuple[str, str]:
    """Parse 'gs://bucket/optional/prefix' into (bucket, prefix)."""
    if not uri.startswith("gs://"):
        raise ValueError(f"not a GCS URI: {uri}")
    remainder = uri[5:].strip("/")
    if not remainder:
        raise ValueError(f"missing bucket name in GCS URI: {uri}")
    parts = remainder.split("/", 1)
    bucket = parts[0]
    prefix = parts[1].strip("/") if len(parts) > 1 else ""
    return bucket, prefix


def get_gcs_access_token(timeout_s: float = 2.0) -> str:
    """Resolve a GCP OAuth2 access token using env, Cloud Run metadata, or gcloud."""
    env_token = os.environ.get("EVALGATE_GCS_TOKEN") or os.environ.get(
        "GOOGLE_OAUTH_ACCESS_TOKEN"
    )
    if env_token:
        return env_token.strip()

    # 1. Cloud Run / GCE metadata server (automatic in Cloud Run)
    meta_url = (
        "http://metadata.google.internal/computeMetadata/v1/"
        "instance/service-accounts/default/token"
    )
    try:
        req = urllib.request.Request(
            meta_url, headers={"Metadata-Flavor": "Google"}
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            if payload.get("access_token"):
                return str(payload["access_token"])
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        pass

    # 2. Local gcloud CLI fallback (works on Cloudtop, laptops, and CI)
    for cmd in (
        ["gcloud", "auth", "print-access-token"],
        ["gcloud", "auth", "application-default", "print-access-token"],
    ):
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=10, check=False
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
        except (FileNotFoundError, subprocess.TimeoutExpired):
            continue

    raise RuntimeError(
        "Unable to obtain GCP access token for GCS. "
        "Run 'gcloud auth login' or set EVALGATE_GCS_TOKEN, "
        "or run inside Cloud Run / GCE with a service account."
    )


class LocalRunStore:
    """Filesystem run store backed by <root>/history/*.json (plus latest.json fallback)."""

    def __init__(self, root: Path | str = "reports") -> None:
        self.root = Path(root)

    def list_runs(self) -> list[dict[str, Any]]:
        history_dir = self.root / "history"
        paths: list[Path] = []
        if history_dir.exists():
            paths.extend(sorted(history_dir.glob("*.json")))
        latest = self.root / "latest.json"
        if latest.exists() and not paths:
            paths.append(latest)

        runs: list[dict[str, Any]] = []
        for path in paths:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    data["_file"] = path.name
                    runs.append(data)
            except (OSError, json.JSONDecodeError):
                continue
        runs.sort(key=lambda r: (str(r.get("timestamp_utc") or ""), str(r.get("run_id") or "")))
        return runs

    def save_run(self, summary: dict[str, Any]) -> str:
        history_dir = self.root / "history"
        history_dir.mkdir(parents=True, exist_ok=True)
        run_id = str(summary.get("run_id") or "run-unknown")
        dest = history_dir / f"{run_id}.json"
        payload = json.dumps(summary, indent=2) + "\n"
        dest.write_text(payload, encoding="utf-8")
        return str(dest)


class GCSRunStore:
    """Zero-dependency Google Cloud Storage run store via GCS JSON API."""

    def __init__(self, uri: str, timeout_s: float = 20.0) -> None:
        self.uri = uri
        self.bucket, self.prefix = parse_gcs_uri(uri)
        self.timeout_s = timeout_s

    def _object_name(self, filename: str) -> str:
        return f"{self.prefix}/{filename}" if self.prefix else filename

    def _request_json(self, url: str, token: str) -> Any:
        req = urllib.request.Request(
            url, headers={"Authorization": f"Bearer {token}"}
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def list_runs(self) -> list[dict[str, Any]]:
        token = get_gcs_access_token()
        params: dict[str, str] = {"fields": "items(name,updated),nextPageToken"}
        if self.prefix:
            params["prefix"] = self.prefix.rstrip("/") + "/"

        object_names: list[str] = []
        page_token: str | None = None
        while True:
            q = dict(params)
            if page_token:
                q["pageToken"] = page_token
            list_url = (
                f"https://storage.googleapis.com/storage/v1/b/"
                f"{urllib.parse.quote(self.bucket, safe='')}/o?"
                f"{urllib.parse.urlencode(q)}"
            )
            listing = self._request_json(list_url, token)
            for item in listing.get("items", []):
                name = str(item.get("name", ""))
                if name.endswith(".json"):
                    object_names.append(name)
            page_token = listing.get("nextPageToken")
            if not page_token:
                break

        if not object_names:
            return []

        def _fetch(obj_name: str) -> dict[str, Any] | None:
            encoded = urllib.parse.quote(obj_name, safe="")
            dl_url = (
                f"https://storage.googleapis.com/storage/v1/b/"
                f"{urllib.parse.quote(self.bucket, safe='')}/o/{encoded}?alt=media"
            )
            try:
                data = self._request_json(dl_url, token)
                if isinstance(data, dict):
                    data["_file"] = obj_name.rsplit("/", 1)[-1]
                    return data
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                return None
            return None

        max_workers = min(8, len(object_names))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            fetched = [r for r in pool.map(_fetch, sorted(object_names)) if r is not None]

        fetched.sort(key=lambda r: (str(r.get("timestamp_utc") or ""), str(r.get("run_id") or "")))
        return fetched

    def save_run(self, summary: dict[str, Any]) -> str:
        token = get_gcs_access_token()
        run_id = str(summary.get("run_id") or "run-unknown")
        obj_name = self._object_name(f"{run_id}.json")
        upload_url = (
            f"https://storage.googleapis.com/upload/storage/v1/b/"
            f"{urllib.parse.quote(self.bucket, safe='')}/o?"
            f"{urllib.parse.urlencode({'uploadType': 'media', 'name': obj_name})}"
        )
        body = (json.dumps(summary, indent=2) + "\n").encode("utf-8")
        req = urllib.request.Request(
            upload_url,
            data=body,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            resp.read()
        return f"gs://{self.bucket}/{obj_name}"


def open_run_store(location: Path | str | None = None) -> LocalRunStore | GCSRunStore:
    """Open either a GCSRunStore ('gs://...') or LocalRunStore."""
    resolved = location or os.environ.get("EVALGATE_STORAGE_URI") or os.environ.get(
        "EVALGATE_REPORTS_DIR", "reports"
    )
    if is_gcs_uri(resolved):
        return GCSRunStore(str(resolved))
    return LocalRunStore(resolved)


def convert_yardstiq_report(
    data: dict[str, Any], *, tag: str | None = None
) -> list[dict[str, Any]]:
    """Convert a yardstiq JSON export (comparison or benchmark) into evalgate run JSON(s)."""
    now = dt.datetime.now(dt.timezone.utc)
    ts = str(data.get("timestamp") or now.isoformat())
    suite_name = str(data.get("suite") or data.get("name") or "yardstiq-import")

    # Format A: yardstiq benchmark JSON with 'results' list of per-prompt comparisons
    results_list = data.get("results")
    if isinstance(results_list, list) and results_list:
        by_model: dict[str, list[dict[str, Any]]] = {}
        for idx, item in enumerate(results_list):
            case_id = str(item.get("name") or item.get("promptName") or f"prompt-{idx + 1}")
            responses = item.get("responses") or item.get("models") or []
            for resp in responses:
                model_name = str(resp.get("model") or resp.get("modelId") or "unknown")
                error = resp.get("error")
                latency_ms = int(resp.get("latencyMs") or resp.get("durationMs") or resp.get("timeMs") or 0)
                cost = float(resp.get("cost") or resp.get("costUsd") or 0.0)
                passed = error is None and bool(resp.get("passed", True))
                by_model.setdefault(model_name, []).append(
                    {
                        "id": case_id,
                        "category": "yardstiq",
                        "passed": passed,
                        "reason": str(error) if error else "ok",
                        "latency_ms": latency_ms,
                        "input_tokens": resp.get("inputTokens"),
                        "output_tokens": resp.get("outputTokens"),
                        "cost_usd": round(cost, 6),
                        "regressed": False,
                        "improved": False,
                        "output": str(resp.get("content") or resp.get("output") or ""),
                    }
                )

        runs: list[dict[str, Any]] = []
        for model_name, cases in by_model.items():
            latencies = [c["latency_ms"] for c in cases]
            passed_count = sum(1 for c in cases if c["passed"])
            total = len(cases)
            safe_model = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in model_name)
            total_cost = round(sum(float(c.get("cost_usd") or 0.0) for c in cases), 6)
            runs.append(
                {
                    "run_id": f"{now.strftime('run-%Y%m%d-%H%M%S')}-{safe_model}",
                    "timestamp_utc": ts,
                    "suite_name": suite_name,
                    "target": "yardstiq",
                    "model": model_name,
                    "tag": tag or "yardstiq-import",
                    "passed": passed_count,
                    "total": total,
                    "pass_rate": round(passed_count / total, 4) if total else 0.0,
                    "p50_latency_ms": int(statistics.median(latencies)) if latencies else 0,
                    "p95_latency_ms": max(latencies) if latencies else 0,
                    "total_cost_usd": total_cost,
                    "regressions": [],
                    "improvements": [],
                    "cases": cases,
                }
            )
        return runs

    # Format B: single yardstiq comparison JSON with 'responses'
    responses = data.get("responses")
    if isinstance(responses, list) and responses:
        prompt_label = str(data.get("prompt") or "comparison")[:40].strip()
        return convert_yardstiq_report(
            {
                "suite": suite_name,
                "timestamp": ts,
                "results": [{"name": prompt_label or "prompt-1", "responses": responses}],
            },
            tag=tag,
        )

    raise ValueError("Unrecognized yardstiq JSON format (expected 'results' or 'responses').")
