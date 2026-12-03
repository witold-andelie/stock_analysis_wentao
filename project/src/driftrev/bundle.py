"""Serving-bundle sync (R5.1): copy the newest daily Run Artifact of each market into its artifact directory.

A read-only host (Render free web service, no disk) computes nothing. GitHub Actions runs the pipeline daily and
uploads a Run Artifact (zip, 30-day expiry) holding `artifacts/*.parquet`, `artifacts/metrics.json` and
`artifacts/run_log.jsonl`. This module finds the newest unexpired one per market on `main`, downloads it and writes
only those files into `artifacts.market_artifacts_dir(code)`, one atomic `os.replace` per file.

The token (`DRIFTREV_GITHUB_TOKEN`: fine-grained, this repository only, permission Actions: read) is sent to
api.github.com only. The zip itself is fetched from the signed redirect URL without it, and the token is never
logged. Nothing is written outside the market artifact directories.

    python -m driftrev.bundle sync [--market us|de|all] [--force]
"""

from __future__ import annotations

import argparse
import fnmatch
import io
import json
import logging
import os
import tempfile
import threading
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

from . import artifacts, config

log = logging.getLogger(__name__)

API = "https://api.github.com"
STATE = "bundle.json"
ALLOWED = ("*.parquet", "metrics.json", "run_log.jsonl")
_THREAD: threading.Thread | None = None
_LOCK = threading.Lock()
_INITIAL = threading.Event()  # set when the first sync after startup has finished, whatever its outcome


def initial_sync_done() -> bool:
    return _INITIAL.is_set()


def wait_for_initial_sync(timeout: float) -> bool:
    """Block up to `timeout` seconds for the first sync; True if it finished."""
    return _INITIAL.wait(timeout)


def _settings() -> config.Serving:
    return config.SETTINGS.serving


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "driftrev-bundle"}


def latest_artifact(prefix: str, *, token: str, repo: str | None = None, session=None) -> dict | None:
    """Newest unexpired artifact on the bundle branch whose name starts with `prefix`, or None."""
    s = _settings()
    sess = session or requests.Session()
    repo = repo or s.github_repo
    found: list[dict] = []
    for page in range(1, s.bundle_list_pages + 1):
        resp = sess.get(f"{API}/repos/{repo}/actions/artifacts", params={"per_page": 100, "page": page},
                        headers=_headers(token), timeout=s.bundle_timeout_s)
        if resp.status_code != 200:
            raise RuntimeError(f"GitHub artifacts list HTTP {resp.status_code}")
        items = resp.json().get("artifacts", [])
        found += [a for a in items if str(a.get("name", "")).startswith(prefix) and not a.get("expired")
                  and (a.get("workflow_run") or {}).get("head_branch") == s.bundle_branch]
        if len(items) < 100:
            break
    return max(found, key=lambda a: a.get("created_at", "")) if found else None


def _read_limited(resp, limit: int) -> bytes:
    buf, total = io.BytesIO(), 0
    for chunk in resp.iter_content(chunk_size=1 << 20):
        total += len(chunk)
        if total > limit:
            raise ValueError(f"bundle larger than {limit} bytes")
        buf.write(chunk)
    return buf.getvalue()


def download_artifact(artifact: dict, *, token: str, session=None) -> bytes:
    """Zip bytes of an artifact. The API answers with a redirect to signed storage, fetched without the token."""
    s = _settings()
    sess = session or requests.Session()
    resp = sess.get(artifact["archive_download_url"], headers=_headers(token), allow_redirects=False,
                    stream=True, timeout=s.bundle_timeout_s)
    if resp.status_code in (301, 302, 303, 307, 308):
        location = resp.headers.get("Location", "")
        resp = sess.get(location, headers={"User-Agent": "driftrev-bundle"}, stream=True, timeout=s.bundle_timeout_s)
    if not 200 <= resp.status_code < 300:
        raise RuntimeError(f"artifact download HTTP {resp.status_code}")
    return _read_limited(resp, s.bundle_max_bytes)


def _allowed(member: str) -> str | None:
    """`artifacts/<name>` with a plain allow-listed file name, else None."""
    head, sep, name = member.partition("/")
    if head != "artifacts" or not sep or not name or "/" in name or "\\" in name or ".." in name:
        return None
    return name if any(fnmatch.fnmatch(name, pat) for pat in ALLOWED) else None


def extract_bundle(zip_bytes: bytes, dest: Path) -> list[str]:
    """Write the allow-listed `artifacts/*` members into `dest` (atomic per file); return the names written."""
    dest.mkdir(parents=True, exist_ok=True)
    written = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for info in zf.infolist():
            name = None if info.is_dir() else _allowed(info.filename)
            if name is None:
                continue
            fd, tmp = tempfile.mkstemp(dir=dest, prefix=f".{name}.")
            try:
                with os.fdopen(fd, "wb") as fh, zf.open(info) as src:
                    fh.write(src.read())
                os.replace(tmp, dest / name)
            except BaseException:
                Path(tmp).unlink(missing_ok=True)
                raise
            written.append(name)
    return sorted(written)


def _state(dest: Path) -> dict:
    try:
        return json.loads((dest / STATE).read_text())
    except (OSError, ValueError):
        return {}


def sync_market(code: str, *, force: bool = False, token: str | None = None, session=None) -> dict[str, Any]:
    """Bring one market's artifact directory up to its newest Run Artifact."""
    token = token or os.environ.get("DRIFTREV_GITHUB_TOKEN", "")
    if not token:
        return {"market": code, "error": "DRIFTREV_GITHUB_TOKEN not set"}
    prefix = dict(_settings().bundle_prefixes)[code]
    dest = artifacts.market_artifacts_dir(code)
    art = latest_artifact(prefix, token=token, session=session)
    if art is None:
        return {"market": code, "error": "no artifact"}
    if not force and _state(dest).get("artifact_id") == art.get("id"):
        return {"market": code, "skipped": True, "name": art.get("name")}
    data = download_artifact(art, token=token, session=session)
    files = extract_bundle(data, dest)
    state = {"artifact_id": art.get("id"), "name": art.get("name"), "created_at": art.get("created_at"),
             "synced_at": datetime.now(UTC).isoformat()}
    (dest / STATE).write_text(json.dumps(state, indent=2))
    return {"market": code, "name": art.get("name"), "files": len(files), "bytes": len(data)}


def sync_all(markets: tuple[str, ...] = ("us", "de"), **kw) -> list[dict[str, Any]]:
    """One report per market; failures become error reports (never raises)."""
    reports = []
    for code in markets:
        try:
            reports.append(sync_market(code, **kw))
        except Exception as e:  # noqa: BLE001 - a host must keep serving whatever it has
            log.warning("bundle sync failed for %s: %s", code, type(e).__name__)
            reports.append({"market": code, "error": f"{type(e).__name__}: {e}"})
    return reports


def start_background_sync(interval_hours: float | None = None) -> threading.Thread:
    """Daemon thread: sync now, then every `interval_hours` (default Serving.bundle_refresh_hours)."""
    global _THREAD
    hours = interval_hours if interval_hours is not None else _settings().bundle_refresh_hours
    with _LOCK:
        if _THREAD is not None and _THREAD.is_alive():
            return _THREAD

        def loop() -> None:
            while True:
                try:
                    for rep in sync_all():
                        log.info("bundle sync: %s", rep)  # reports never contain the token
                finally:
                    _INITIAL.set()
                time.sleep(max(hours, 0.01) * 3600)

        _THREAD = threading.Thread(target=loop, name="driftrev-bundle-sync", daemon=True)
        _THREAD.start()
        return _THREAD


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Sync the newest Run Artifact of each market (R5.1 read-only hosting)")
    ap.add_argument("command", choices=["sync"])
    ap.add_argument("--market", default="all", choices=["us", "de", "all"])
    ap.add_argument("--force", action="store_true", help="download even if the newest artifact is already synced")
    a = ap.parse_args()
    markets = ("us", "de") if a.market == "all" else (a.market,)
    print(json.dumps(sync_all(markets, force=a.force), indent=2))


if __name__ == "__main__":
    main()
