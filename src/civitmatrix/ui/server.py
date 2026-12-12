#!/usr/bin/env python3
"""Local Win95 batch UI server (127.0.0.1 only) for civitmatrix."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import subprocess
import sys
import stat
import tempfile
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

from dotenv import load_dotenv

from civitmatrix.browse_dir import browse_directory
from civitmatrix.cancel_control import request_cancel_cli
from civitmatrix.catalog import iter_filtered_models
from civitmatrix.client import CivitClient
from civitmatrix.directories_config import (
    load_directories,
    path_for_type,
    save_directories,
)
from civitmatrix.filter_presets import (
    PRESET_KEYS,
    FilterPresetError,
    list_filter_presets,
    load_filter_preset,
    save_filter_preset,
)
from civitmatrix.logging_io import (
    latest_failures as _stream_latest_failures,
    retryable_failures as _retryable_from_rows,
)
from civitmatrix.model_filters import is_all_filter, parse_csv_list, parse_selection, summarize_model_for_ui
from civitmatrix.pause_control import request_pause_cli, request_resume_cli
from civitmatrix.status_control import _read_json, build_status_snapshot

MAX_BODY_BYTES = 2 * 1024 * 1024
SESSION_HEADER = "X-CivitMatrix-Token"
MUTATING_POST = {
    "/api/populate",
    "/api/run",
    "/api/cancel",
    "/api/pause",
    "/api/resume",
    "/api/retry-failed",
    "/api/heal",
    "/api/categorize",
    "/api/directories",
    "/api/browse-dir",
    "/api/filter-presets",
}

_run_lock = threading.RLock()
_run_proc: subprocess.Popen[str] | None = None
_session_token: str | None = None
_fail_count_cache: tuple[float, int, int] | None = None  # mtime, size, count
_enums_cache: tuple[float, dict[str, Any]] | None = None
_enums_lock = threading.Lock()


class BodyTooLarge(Exception):
    pass


def _cwd_root() -> Path:
    return Path.cwd()


def _static_dir() -> Path:
    here = Path(__file__).resolve().parent / "static"
    if here.is_dir():
        return here
    try:
        root = resources.files("civitmatrix.ui")
        return Path(str(root)) / "static"
    except Exception:  # noqa: BLE001
        return here


def _paths() -> dict[str, Path]:
    root = _cwd_root()
    logs = root / "logs"
    return {
        "root": root,
        "logs": logs,
        "job": logs / "job.json",
        "failed": logs / "failed.jsonl",
        "events": logs / "events.jsonl",
        "dirs": logs / "directories.json",
        "manifest": logs / "ui_job_manifest.json",
        "session": logs / ".ui-session",
        "static": _static_dir(),
    }


def ensure_ui_session(logs: Path) -> str:
    """Create/rotate UI session token under logs/.ui-session (mode 0600)."""
    global _session_token
    logs.mkdir(parents=True, exist_ok=True)
    path = logs / ".ui-session"
    token = secrets.token_urlsafe(32)
    path.write_text(token + "\n", encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    _session_token = token
    return token


def current_session_token(session_path: Path) -> str | None:
    global _session_token
    if _session_token:
        return _session_token
    if not session_path.is_file():
        return None
    try:
        tok = session_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    _session_token = tok or None
    return _session_token


def token_ok(handler: BaseHTTPRequestHandler, session_path: Path) -> bool:
    # No session token means no authentication, even if the header is also empty.
    # Localhost is an address, not a fucking permission slip.
    expected = current_session_token(session_path)
    if not expected:
        return False
    got = handler.headers.get(SESSION_HEADER) or ""
    if not got:
        return False
    try:
        return secrets.compare_digest(got.strip(), expected)
    except (TypeError, ValueError):
        return False


def _json_response(handler: BaseHTTPRequestHandler, code: int, payload: Any) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(code)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)


def _read_body(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
    length = int(handler.headers.get("Content-Length") or 0)
    if length <= 0:
        return {}
    if length > MAX_BODY_BYTES:
        raise BodyTooLarge(length)
    raw = handler.rfile.read(length)
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _retryable_failure_count(failed_path: Path) -> int:
    """Cached count for status polls — invalidate on mtime/size change."""
    global _fail_count_cache
    if not failed_path.exists():
        _fail_count_cache = None
        return 0
    st = failed_path.stat()
    key = (st.st_mtime, st.st_size)
    if _fail_count_cache and _fail_count_cache[0] == key[0] and _fail_count_cache[1] == key[1]:
        return _fail_count_cache[2]
    count = len(_retryable_from_rows(_stream_latest_failures(failed_path)))
    _fail_count_cache = (key[0], key[1], count)
    return count


def _events_after(events_path: Path, after: int, limit: int = 200) -> dict[str, Any]:
    """Stream lines; never load the whole file into memory."""
    if not events_path.exists():
        return {"after": 0, "lines": [], "next": 0}
    start = max(0, int(after))
    parsed: list[Any] = []
    idx = 0
    with events_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if idx < start:
                idx += 1
                continue
            if len(parsed) >= limit:
                break
            line = line.rstrip("\n")
            try:
                parsed.append(json.loads(line))
            except json.JSONDecodeError:
                parsed.append({"raw": line})
            idx += 1
    return {"after": start, "lines": parsed, "next": start + len(parsed)}


def _trusted_base_url(dirs: dict[str, Any]) -> str:
    """API host from env / saved directories only — never from request body."""
    return str(
        dirs.get("baseUrl") or os.environ.get("CIVITAI_BASE_URL", "https://civitai.red")
    ).rstrip("/")


def _fetch_enums(dirs_path: Path) -> dict[str, Any]:
    """Proxy GET /api/v1/enums (cached ~10 min) for BaseModel dropdown etc."""
    global _enums_cache
    now = time.monotonic()
    with _enums_lock:
        if _enums_cache is not None and now - _enums_cache[0] < 600:
            return _enums_cache[1]
    api_key = os.environ.get("CIVITAI_API_KEY", "").strip()
    if not api_key:
        return {"error": "CIVITAI_API_KEY missing", "BaseModel": ["Anima"]}
    dirs = load_directories(dirs_path)
    client = CivitClient(_trusted_base_url(dirs), api_key)
    data = client.get_json(f"{client.base_url}/api/v1/enums")
    if not isinstance(data, dict):
        return {"error": "unexpected enums payload", "BaseModel": ["Anima"]}
    with _enums_lock:
        _enums_cache = (now, data)
    return data


def _parse_optional_int(raw: Any) -> int | None:
    if raw is None or raw == "":
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _populate(body: dict[str, Any], dirs_path: Path) -> dict[str, Any]:
    api_key = os.environ.get("CIVITAI_API_KEY", "").strip()
    if not api_key:
        return {"error": "CIVITAI_API_KEY missing", "items": [], "count": 0}
    dirs = load_directories(dirs_path)
    base_url = _trusted_base_url(dirs)
    model_type = str(body.get("type") or "All")
    base_model = str(body.get("baseModel") or "All")
    nsfw = bool(body.get("nsfw", True))
    sort = str(body.get("sort") or "Highest Rated")
    checkpoint_type = str(body.get("checkpointType") or "All")
    updated_from = str(body.get("updatedFrom") or "").strip()
    updated_to = str(body.get("updatedTo") or "").strip()
    max_results = int(body.get("maxResults") if body.get("maxResults") is not None else 500)
    if max_results <= 0:
        max_results = 50_000
    else:
        max_results = max(1, min(max_results, 50_000))
    tag_include = parse_csv_list(body.get("tagInclude"))
    tag_exclude = parse_csv_list(body.get("tagExclude"))
    category = body.get("category") or None
    users = parse_csv_list(body.get("users"))
    users_deny = parse_csv_list(body.get("usersDeny"))
    file_format = body.get("format") or None
    try:
        min_downloads = max(0, int(body.get("minDownloads") or 0))
    except (TypeError, ValueError):
        min_downloads = 0
    try:
        min_likes = max(0, int(body.get("minLikes") or 0))
    except (TypeError, ValueError):
        min_likes = 0
    base_only = bool(body.get("baseOnly"))
    max_nsfw_level = _parse_optional_int(body.get("maxNsfwLevel"))

    client = CivitClient(base_url, api_key)
    items: list[dict[str, Any]] = []
    scanned = 0
    summarize_base = None if is_all_filter(base_model) else base_model
    for model in iter_filtered_models(
        client,
        base_model=base_model,
        match_base_version=summarize_base is not None,
        model_type=model_type,
        nsfw=nsfw,
        sort=sort,
        tag_include=tag_include,
        tag_exclude=tag_exclude,
        category=category,
        users=users,
        users_deny=users_deny,
        file_format=file_format,
        checkpoint_type=checkpoint_type,
        updated_from=updated_from or None,
        updated_to=updated_to or None,
        min_downloads=min_downloads,
        min_likes=min_likes,
        base_only=base_only,
        max_nsfw_level=max_nsfw_level,
    ):
        scanned += 1
        row = summarize_model_for_ui(model, base_model=summarize_base, file_format=file_format)
        if row['versions']:
            items.append(row)
        if len(items) >= max_results:
            break
        if scanned >= max_results * 20:
            break
    return {
        "items": items,
        "count": len(items),
        "scanned": scanned,
        "truncated": len(items) >= max_results,
    }


def _tail_ui_run_log(path: Path, *, max_lines: int = 40) -> str:
    if not path.is_file():
        return ""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-max_lines:]).strip()



def _cli_has_option(flag: str) -> bool:
    """True if current CLI argparse exposes *flag* (e.g. --categorize)."""
    from civitmatrix.cli import build_parser

    for action in build_parser()._actions:
        if flag in (action.option_strings or ()):
            return True
    return False


def _swarm_args(options: dict[str, Any]) -> list[str]:
    # Omitted inherits WRITE_SWARM; unchecked explicitly beats it.
    if "writeSwarm" not in options:
        return []
    return ["--write-swarm" if options["writeSwarm"] is True else "--no-write-swarm"]


def _write_manifest(logs: Path, manifest: dict[str, Any]) -> tuple[Path, bytes]:
    data = json.dumps(manifest, indent=2).encode("utf-8")
    logs.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="ui-job-", suffix=".json", dir=logs)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)
    return Path(name), hashlib.sha256(data).digest()


def _retry_options(p: dict[str, Path], body: dict[str, Any], previous_exit: int | None) -> dict[str, Any]:
    from civitmatrix.cli import _env_bool, _retry_disk_floor

    # A later CLI run can share all four headline fields. Matching labels
    # aren't a run ID, no matter how hard my lazy ass squints at them.
    legacy = False
    try:
        saved = json.loads(p["job"].read_text(encoding="utf-8"))
    except FileNotFoundError:
        # Legacy defaults are for no child at all. A successful maintenance
        # command says precisely squat about the batch's destination.
        legacy = _run_proc is None
        if legacy:
            saved = {}
        else:
            # A failed child may never have held a lease. Its manifest proves
            # a click, not admission, however pretty the damn JSON looks.
            path = getattr(_run_proc, "_civitmatrix_manifest", None)
            if previous_exit != 0 or not isinstance(path, Path) or path.parent != p["logs"]:
                raise ValueError("No successful batch manifest for previous child")
            # A partial rewrite can still parse just fine, minus dryRun.
            data = path.read_bytes()
            if hashlib.sha256(data).digest() != getattr(_run_proc, "_civitmatrix_digest", None):
                raise ValueError("Batch manifest changed")
            saved = json.loads(data)
    if not legacy:
        # JobState publishes 'starting' before batch metadata. A lock path
        # alone is no destination, even if startup has since failed.
        out = saved.get("outDir") if isinstance(saved, dict) else None
        if not isinstance(out, str) or not out.strip() or "\0" in out:
            raise ValueError("Missing batch destination")
    # Heal publishes its own output directory but doesn't own batch failures.
    if not isinstance(saved, dict) or saved.get("mode") not in (None, "batch"):
        raise ValueError("Invalid batch retry context")
    # Only the failure journal selects work. Copy filters into a private
    # snapshot; never hand the child a mutable job.json or old selections.
    keys = (*PRESET_KEYS, "outDir", "matchBaseVersion", "updateOnly", "dryRun", "writeSwarm")
    options = {key: saved[key] for key in keys if key in saved}
    options["retryOnly"] = True
    options["diskFloorGib"] = _retry_disk_floor(saved.get("diskFloorGib"))
    if saved.get("modelType"):
        options["type"] = saved["modelType"]
    if "writeSwarm" in body:
        options["writeSwarm"] = body["writeSwarm"]
    options["keepOldVersions"] = bool(saved.get("keepOldVersions") or body.get("keepOldVersions"))
    # Retry verifies, but opting back into hashes must not opt back into cleanup.
    options["libraryCleanup"] = (
        saved.get("libraryCleanup") is True and not saved.get("skipVerify")
        and body.get("libraryCleanup", True) is True and not _env_bool("SKIP_VERIFY", False)
    )
    return options


def _batch_flags(options: dict[str, Any]) -> list[str]:
    argv = _swarm_args(options)
    if options.get("dryRun"):
        argv.append("--dry-run")
    if options.get("updateOnly"):
        argv.append("--update-only")
    if options.get("keepOldVersions"):
        argv.append("--keep-old-versions")
    if "matchBaseVersion" in options:
        argv.append("--match-base-version" if options["matchBaseVersion"] else "--no-match-base-version")
    return argv


def _spawn_run(
    argv: list[str], root: Path, *, manifest: tuple[Path, bytes] | None = None,
    before_spawn: Callable[[int | None], tuple[Path, bytes]] | None = None,
) -> dict[str, Any]:
    global _run_proc
    # Keep admission and spawn in one critical section, including the callback.
    # Locking only the check invites a two-process shitshow. Nice try, click goblin.
    with _run_lock:
        previous_exit = _run_proc.poll() if _run_proc is not None else None
        if _run_proc is not None and previous_exit is None:
            return {"ok": False, "error": "a run is already active", "pid": _run_proc.pid}
        if before_spawn is not None:
            manifest = before_spawn(previous_exit)
        logs = root / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        categorize = "--categorize" in argv
        previous = (_read_json(logs / "job.json") or {}).get("runId") if categorize else None
        run_log_path = logs / "ui-run.log"
        with run_log_path.open("a", encoding="utf-8") as run_log:
            run_log.write(f"\n--- spawn {' '.join(argv)} ---\n")
            run_log.flush()
            _run_proc = subprocess.Popen(
                [sys.executable, "-m", "civitmatrix", *argv],
                cwd=str(root),
                env=os.environ.copy(),
                stdout=run_log,
                stderr=subprocess.STDOUT,
            )
            # Keep the admitted immutable input with its child, never in LORA_DIR.
            _run_proc._civitmatrix_manifest = manifest[0] if manifest else None  # type: ignore[attr-defined]
            _run_proc._civitmatrix_digest = manifest[1] if manifest else None  # type: ignore[attr-defined]
            # Categorize never writes job.json. Keep the actual exit attached
            # to its child, not the last batch's shiny but irrelevant DONE.
            _run_proc._civitmatrix_categorize = (  # type: ignore[attr-defined]
                ("--apply" in argv, previous) if categorize else None
            )
        # Catch immediate CLI crashes (import/argparse) so the UI can show them.
        time.sleep(0.35)
        code = _run_proc.poll()
        if code is not None:
            pid = _run_proc.pid
            if code == 0 or categorize:
                result = {"ok": code == 0, "pid": pid, "exitCode": code}
                if code:
                    result["error"] = f"categorize failed (exit {code})"
                return result
            tail = _tail_ui_run_log(run_log_path)
            err = f"run exited immediately (exit {code})"
            if "Traceback" in tail or "Error" in tail:
                last = [ln for ln in tail.splitlines() if ln.strip()][-1:]
                if last:
                    err = f"{err}: {last[0]}"
            return {"ok": False, "error": err, "pid": pid, "exitCode": code, "logTail": tail}
        return {"ok": True, "pid": _run_proc.pid, "argv": argv}


class Handler(BaseHTTPRequestHandler):
    server_version = "CivitMatrixUI/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        try:
            msg = fmt % args
        except Exception:  # noqa: BLE001
            msg = fmt
        if any(
            s in msg
            for s in ("/api/status", "/api/events", "/api/session", "/favicon.ico", "code 404")
        ):
            return
        sys.stderr.write("%s - %s\n" % (self.address_string(), msg))

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        if parsed.path.startswith("/api/"):
            self._api_get(parsed.path, parse_qs(parsed.query))
            return
        self._static(parsed.path)

    def do_POST(self) -> None:  # noqa: N802
        p = _paths()
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY_BYTES:
            _json_response(self, 413, {"error": "request body too large"})
            return
        if path in MUTATING_POST and not token_ok(self, p["session"]):
            _json_response(self, 401, {"error": "missing or invalid UI session token"})
            return
        try:
            body = _read_body(self)
        except BodyTooLarge:
            _json_response(self, 413, {"error": "request body too large"})
            return
        if path == "/api/populate":
            try:
                _json_response(self, 200, _populate(body, p["dirs"]))
            except Exception as e:  # noqa: BLE001
                _json_response(self, 500, {"error": str(e), "items": [], "count": 0})
            return
        if path == "/api/run":
            _json_response(self, 200, self._start_run(body, p))
            return
        if path == "/api/cancel":
            _json_response(self, 200, {"exitCode": request_cancel_cli(p["logs"], p["job"])})
            return
        if path == "/api/pause":
            code = request_pause_cli(p["logs"], p["job"])
            phase = None
            try:
                phase = json.loads(p["job"].read_text(encoding="utf-8")).get("phase")
            except (OSError, json.JSONDecodeError):
                pass
            msg = (
                f"Pause requested (job was {phase})."
                if (p["logs"] / "pause.request").exists()
                else f"Nothing to pause (job phase={phase or '—'})."
            )
            _json_response(self, 200, {"exitCode": code, "message": msg})
            return
        if path == "/api/resume":
            had_pause = (p["logs"] / "pause.request").exists()
            code = request_resume_cli(p["logs"], p["job"])
            phase = None
            try:
                phase = json.loads(p["job"].read_text(encoding="utf-8")).get("phase")
            except (OSError, json.JSONDecodeError):
                pass
            msg = (
                "Resume requested (pause cleared)."
                if had_pause
                else f"Nothing to resume (job phase={phase or '—'}; not paused)."
            )
            _json_response(self, 200, {"exitCode": code, "message": msg})
            return
        if path == "/api/retry-failed":
            from civitmatrix.logging_io import RunLogger

            n = sum(map(len, RunLogger(p["logs"]).load_failed_selection().values()))
            if n <= 0:
                _json_response(
                    self,
                    200,
                    {
                        "ok": False,
                        "error": "No retryable failures in logs/failed.jsonl (nothing to retry).",
                    },
                )
                return
            argv = ["--cli", "--retry-failed", "--resume-partials", "--no-skip-verify", "--concurrency", "2"]

            def prepare_retry(previous_exit: int | None) -> tuple[Path, bytes]:
                # Only the child clears stale controls, after acquiring both leases.
                options = _retry_options(p, body, previous_exit)
                manifest = _write_manifest(p["logs"], options)
                argv.extend(["--job-manifest", str(manifest[0])])
                argv.extend(_batch_flags(options))
                return manifest

            try:
                out = _spawn_run(argv, p["root"], before_spawn=prepare_retry)
            except (OSError, ValueError, RecursionError):
                out = {"ok": False, "error": "Cannot recover batch settings or start retry. Check the last job."}
            if out.get("ok") is not False and out.get("exitCode") is None:
                out["message"] = f"Retrying {n} failed selection(s)."
            _json_response(self, 200, out)
            return
        if path == "/api/heal":
            out = self._start_heal(body if isinstance(body, dict) else {}, p)
            _json_response(self, 200 if out.get("ok") else 409, out)
            return
        if path == "/api/categorize":
            out = self._start_categorize(body if isinstance(body, dict) else {}, p)
            code = 200 if out.get("ok") else (404 if out.get("missingCli") else 409)
            _json_response(self, code, out)
            return
        if path == "/api/directories":
            saved = save_directories(p["dirs"], body)
            key = body.get("apiKey")
            key_s = (
                key.strip()
                if isinstance(key, str) and key.strip() and not key.strip().startswith("•")
                else ""
            )
            self._write_env_settings(
                p["root"],
                api_key=key_s or None,
                base_url=body.get("baseUrl"),
                disk_floor=body.get("diskFloorGib"),
                dirs=saved,
            )
            saved = load_directories(p["dirs"])
            _json_response(self, 200, saved)
            return
        if path == "/api/browse-dir":
            start = body.get("start")
            start_s = str(start).strip() if isinstance(start, str) and start.strip() else None
            _json_response(self, 200, browse_directory(start_s))
            return
        if path == "/api/filter-presets":
            name = str(body.get("name") or "").strip()
            try:
                saved = save_filter_preset(p["logs"], name, body)
            except FilterPresetError as e:
                _json_response(self, 400, {"error": str(e)})
                return
            _json_response(self, 200, {"ok": True, "preset": saved})
            return
        _json_response(self, 404, {"error": "not found"})

    def _write_env_settings(
        self,
        root: Path,
        *,
        api_key: str | None,
        base_url: Any,
        disk_floor: Any,
        dirs: dict[str, Any],
    ) -> None:
        env_path = root / ".env"
        lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
        kv: dict[str, str] = {}
        if api_key:
            kv["CIVITAI_API_KEY"] = api_key
        if base_url:
            kv["CIVITAI_BASE_URL"] = str(base_url).rstrip("/")
        if disk_floor is not None and str(disk_floor) != "":
            kv["DISK_FLOOR_GIB"] = str(disk_floor)
        lora = (dirs.get("paths") or {}).get("LORA")
        if lora:
            kv["LORA_DIR"] = str(lora)
        mroot = dirs.get("modelsRoot")
        if mroot:
            kv["MODELS_ROOT"] = str(mroot)
        if not kv:
            return
        seen: set[str] = set()
        out: list[str] = []
        for line in lines:
            if "=" in line and not line.strip().startswith("#"):
                k = line.split("=", 1)[0].strip()
                if k in kv:
                    out.append(f"{k}={kv[k]}")
                    seen.add(k)
                    continue
            out.append(line)
        for k, v in kv.items():
            if k not in seen:
                out.append(f"{k}={v}")
        mode = 0o600
        if env_path.exists():
            mode &= stat.S_IMODE(env_path.stat().st_mode)
        fd, name = tempfile.mkstemp(prefix=".env.", suffix=".tmp", dir=root)
        tmp = Path(name)
        try:
            # Prepare the complete restricted replacement before swapping it in.
            # Secrets deserve a changing room, not a half-written wardrobe malfunction.
            os.chmod(tmp, mode)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write("\n".join(out) + "\n")
            tmp.replace(env_path)
        finally:
            tmp.unlink(missing_ok=True)
        os.environ.update(kv)

    def _start_run(self, body: dict[str, Any], p: dict[str, Path]) -> dict[str, Any]:
        from civitmatrix.cli import _env_bool, _env_disk_floor

        with _run_lock:
            if _run_proc is not None and _run_proc.poll() is None:
                return {"ok": False, "error": "a run is already active", "pid": _run_proc.pid}
            if body.get("updateOnly") and not _cli_has_option("--update-only"):
                return {
                    "ok": False,
                    "missingCli": True,
                    "error": "CLI --update-only is not available in this build yet.",
                }
            try:
                download_all = parse_selection(body) is None
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            dirs = load_directories(p["dirs"])
            model_type = str(body.get("type") or "All")
            out_dir = path_for_type(dirs, model_type)
            selection = [] if download_all else body["selection"]
            manifest = {
                "type": model_type,
                "baseModel": body.get("baseModel") or "All",
                "sort": body.get("sort") or "Highest Rated",
                "nsfw": bool(body.get("nsfw", True)),
                "tagInclude": parse_csv_list(body.get("tagInclude")),
                "tagExclude": parse_csv_list(body.get("tagExclude")),
                "category": body.get("category"),
                "users": parse_csv_list(body.get("users")),
                "usersDeny": parse_csv_list(body.get("usersDeny")),
                "format": body.get("format"),
                "checkpointType": body.get("checkpointType") or "All",
                "updatedFrom": body.get("updatedFrom") or "",
                "updatedTo": body.get("updatedTo") or "",
                "minDownloads": int(body.get("minDownloads") or 0),
                "minLikes": int(body.get("minLikes") or 0),
                "baseOnly": bool(body.get("baseOnly")),
                "maxNsfwLevel": _parse_optional_int(body.get("maxNsfwLevel")),
                "outDir": str(out_dir),
                "selection": selection,
                "downloadAll": download_all,
                # The fallback must remember the child's guardrails, not
                # tomorrow's environment or a browser's creative suggestions.
                "diskFloorGib": _env_disk_floor(),
                "skipVerify": _env_bool("SKIP_VERIFY", False),
                "libraryCleanup": body.get("libraryCleanup", True) is True,
                "keepOldVersions": bool(body.get("keepOldVersions", False)),
                "updateOnly": bool(body.get("updateOnly")),
                "dryRun": bool(body.get("dryRun")),
                # Pin Populate's base despite contrary shell defaults.
                "matchBaseVersion": not is_all_filter(body.get("baseModel")),
            }
            if "writeSwarm" in body:
                manifest["writeSwarm"] = body["writeSwarm"] is True
            snapshot = _write_manifest(p["logs"], manifest)
            argv = [
                "--cli",
                "--job-manifest",
                str(snapshot[0]),
                "--concurrency",
                str(body.get("concurrency") or 2),
                "--disk-floor-gib",
                str(manifest["diskFloorGib"]),
                "--skip-verify" if manifest["skipVerify"] else "--no-skip-verify",
                "--out",
                str(out_dir),
            ]
            argv.extend(_batch_flags(manifest))
            return _spawn_run(argv, p["root"], manifest=snapshot)

    def _start_categorize(self, body: dict[str, Any], p: dict[str, Path]) -> dict[str, Any]:
        if not _cli_has_option("--categorize"):
            return {
                "ok": False,
                "missingCli": True,
                "error": "CLI --categorize is not available in this build yet.",
            }
        dirs = load_directories(p["dirs"])
        model_type = str(body.get("type") or "LORA")
        out_dir = path_for_type(dirs, model_type)
        argv = ["--cli", "--categorize", "--out", str(out_dir)]
        # CLI defaults to dry-run plan; --apply performs moves.
        if body.get("apply") is True:
            argv.append("--apply")
        return _spawn_run(argv, p["root"])

    def _start_heal(self, body: dict[str, Any], p: dict[str, Path]) -> dict[str, Any]:
        dirs = load_directories(p["dirs"])
        model_type = str(body.get("type") or "LORA")
        out_dir = path_for_type(dirs, model_type)
        argv = ["--cli", "--heal", "--out", str(out_dir)]
        if body.get("refreshSidecars"):
            argv.append("--refresh-sidecars")
        argv.extend(_swarm_args(body))
        if body.get("libraryCleanup", True) is not True:
            argv.append("--no-library-cleanup")
        if body.get("keepOldVersions"):
            argv.append("--keep-old-versions")
        if body.get("purgeOrphans"):
            argv.append("--purge-orphans")
        if body.get("dryRun"):
            argv.append("--dry-run")
        return _spawn_run(argv, p["root"])

    def _api_get(self, path: str, qs: dict[str, list[str]]) -> None:
        p = _paths()
        if path == "/api/session":
            tok = current_session_token(p["session"])
            if not tok:
                tok = ensure_ui_session(p["logs"])
            _json_response(self, 200, {"token": tok})
            return
        if path == "/api/status":
            snap = build_status_snapshot(p["logs"], p["job"])
            with _run_lock:
                code = _run_proc.poll() if _run_proc is not None else None
                alive = _run_proc is not None and code is None
                pid = _run_proc.pid if alive and _run_proc else None
                context = getattr(_run_proc, "_civitmatrix_categorize", None)
                categorize = None
                if _run_proc is not None and isinstance(context, tuple):
                    apply, previous = context
                    # Yield the status panel to a newer CLI job after exit.
                    if alive or (snap or {}).get("runId") == previous:
                        categorize = {"pid": _run_proc.pid, "apply": apply, "exitCode": code}
            _json_response(
                self,
                200,
                {
                    "job": snap,
                    "categorize": categorize,
                    "uiRunAlive": alive,
                    "uiRunPid": pid,
                    "retryableFailures": _retryable_failure_count(p["failed"]),
                },
            )
            return
        if path == "/api/events":
            after = int((qs.get("after") or ["0"])[0] or 0)
            _json_response(self, 200, _events_after(p["events"], after))
            return
        if path == "/api/failures":
            rows = _stream_latest_failures(p["failed"])
            _json_response(
                self,
                200,
                {"all": rows, "retryable": _retryable_from_rows(rows)},
            )
            return
        if path == "/api/directories":
            _json_response(self, 200, load_directories(p["dirs"]))
            return
        if path == "/api/enums":
            try:
                _json_response(self, 200, _fetch_enums(p["dirs"]))
            except Exception as e:  # noqa: BLE001
                _json_response(self, 500, {"error": str(e), "BaseModel": ["Anima"]})
            return
        if path == "/api/filter-presets":
            name = (qs.get("name") or [""])[0].strip()
            if name:
                try:
                    _json_response(self, 200, load_filter_preset(p["logs"], name))
                except FilterPresetError as e:
                    _json_response(self, 404, {"error": str(e)})
                return
            _json_response(self, 200, {"presets": list_filter_presets(p["logs"])})
            return
        _json_response(self, 404, {"error": "not found"})

    def _static(self, path: str) -> None:
        static = _paths()["static"]
        if path in {"", "/"}:
            path = "/index.html"
        try:
            file_path = (static / path.lstrip("/")).resolve()
            file_path.relative_to(static.resolve())
        except (ValueError, OSError):
            self.send_error(404)
            return
        if not file_path.is_file():
            self.send_error(404)
            return
        data = file_path.read_bytes()
        ctype = "text/plain"
        if file_path.suffix == ".html":
            ctype = "text/html; charset=utf-8"
        elif file_path.suffix == ".css":
            ctype = "text/css; charset=utf-8"
        elif file_path.suffix == ".js":
            ctype = "application/javascript; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def run_ui(*, open_browser: bool = True, port: int | None = None) -> int:
    load_dotenv(_cwd_root() / ".env")
    p = _paths()
    p["logs"].mkdir(parents=True, exist_ok=True)
    ensure_ui_session(p["logs"])
    if not p["dirs"].exists():
        save_directories(p["dirs"], load_directories(p["dirs"]))
    host = "127.0.0.1"
    port = int(port or os.environ.get("CIVITMATRIX_UI_PORT", "7860"))
    httpd = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}/"
    print(f"CivitMatrix UI at {url}", flush=True)
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nUI stopped.", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(argv or sys.argv[1:])
    open_browser = "--no-open" not in argv
    return run_ui(open_browser=open_browser)


if __name__ == "__main__":
    raise SystemExit(main())
