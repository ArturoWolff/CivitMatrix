from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from civitmatrix.indexer import positive_id

if TYPE_CHECKING:
    from civitmatrix.job_state import JobState

_print_lock = threading.Lock()
_log_lock = threading.Lock()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def latest_failures(path: Path) -> list[dict[str, Any]]:
    """Last valid row per upload, including old model-only failures."""
    if not path.exists():
        return []
    latest: dict[tuple[int, int | None], dict[str, Any]] = {}
    with path.open('rb') as stream:
        for line in stream:
            try:
                row = json.loads(line.decode('utf-8'))
            except (ValueError, RecursionError):
                continue
            if not isinstance(row, dict) or not isinstance(row.get('retryable', True), bool):
                continue
            if not isinstance(row.get('reason', ''), str):
                continue
            mid = positive_id(row.get('modelId'))
            vid = positive_id(row.get('versionId'))
            # The old writer emitted null for model-only failures. Garbage
            # isn't null: don't upgrade a busted ID to the latest damn release.
            if mid is None or (row.get('versionId') is not None and vid is None):
                continue
            latest[mid, vid] = row
    return list(latest.values())


def retryable_failures(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    skip = {'forbidden_or_early_access', 'not_found', 'no_matching_base_version', 'no_files'}
    return [row for row in rows if row.get('retryable', True) and row.get('reason') not in skip]


class RunLogger:
    def __init__(self, log_dir: Path) -> None:
        self.log_dir = log_dir
        self.failed_path = log_dir / "failed.jsonl"
        self.manifest_path = log_dir / "manifest.jsonl"
        self.run_log_path = log_dir / "run.log"
        self.job_path = log_dir / "job.json"
        self.events_path = log_dir / "events.jsonl"
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def log(self, msg: str) -> None:
        from civitmatrix.download_progress import clear_progress_line

        clear_progress_line()
        line = f"[{utc_now()}] {msg}"
        with _print_lock:
            print(line, flush=True)
        with _log_lock:
            with self.run_log_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    def append_jsonl(self, path: Path, row: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _log_lock:
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def record_failure(
        self,
        model: dict[str, Any] | None,
        reason: str,
        *,
        retryable: bool = True,
        version: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
        event_id: str | None = None,
    ) -> str:
        eid = event_id or str(uuid.uuid4())
        row: dict[str, Any] = {
            "ts": utc_now(),
            "eventId": eid,
            "reason": reason,
            "retryable": retryable,
            "modelId": (model or {}).get("id"),
            "modelName": (model or {}).get("name"),
            "versionId": (version or {}).get("id"),
            "baseModel": (version or {}).get("baseModel"),
            "tags": [
                t if isinstance(t, str) else t.get("name")
                for t in ((model or {}).get("tags") or [])
            ],
            "nsfw": (model or {}).get("nsfw"),
            "nsfwLevel": (model or {}).get("nsfwLevel"),
            "creator": ((model or {}).get("creator") or {}).get("username"),
        }
        if extra:
            row.update(extra)
        row["eventId"] = eid  # win over accidental extra overwrite
        self.append_jsonl(self.failed_path, row)
        self.log(f"FAIL model={row.get('modelId')} {row.get('modelName')!r}: {reason}")
        return eid

    def fail_with_event(
        self,
        job: JobState | None,
        model: dict[str, Any] | None,
        reason: str,
        *,
        retryable: bool = True,
        version: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
        event_name: str = "fail",
        **event_fields: Any,
    ) -> str:
        """Record failed.jsonl and emit control-plane event with the same eventId."""
        eid = str(uuid.uuid4())
        self.record_failure(
            model,
            reason,
            retryable=retryable,
            version=version,
            extra=extra,
            event_id=eid,
        )
        if job:
            job.emit(
                event_name,
                eventId=eid,
                reason=reason,
                retryable=retryable,
                **event_fields,
            )
        return eid

    def load_failed_selection(self) -> dict[int, list]:
        picks: dict[int, list] = {}
        for row in retryable_failures(latest_failures(self.failed_path)):
            picks.setdefault(int(row['modelId']), []).append(positive_id(row.get('versionId')) or 'latest')
        return picks

    def load_failed_model_ids(self) -> list[int]:
        return list(self.load_failed_selection())
