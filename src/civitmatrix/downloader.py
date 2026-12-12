from __future__ import annotations

import json
import functools
import os
import signal
import threading
import time
import uuid
from contextlib import ExitStack, contextmanager, suppress
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Callable, Iterator

from civitmatrix.cancel_control import CancelGate
from civitmatrix.catalog import iter_filtered_models
from civitmatrix.client import (
    CivitClient,
    FetchControlError,
    FetchStopped,
    ListingFetchError,
    controlled_fetch,
)
from civitmatrix.disk_guard import (
    below_floor,
    disk_status,
    floor_bytes_from_gib,
    format_bytes,
)
from civitmatrix.download_one import (
    _index_lock,
    _model_fields,
    _resolve_versions,
    process_one,
)
from civitmatrix.heal_library import heal_library
from civitmatrix.library_cleanup import cleanup_working_library
from civitmatrix.index_health import format_index_log_line, index_diagnostics
from civitmatrix.indexer import (
    load_local_index, load_local_install_identities, load_local_model_max_versions, positive_id,
    version_inventory, version_references_match,
)
from civitmatrix.job_state import JobState
from civitmatrix.listing_cache import (
    ListingCacheWriter,
    cache_paths,
    iter_cached_models,
    make_cache_key,
    probe_cache,
)
from civitmatrix.logging_io import RunLogger, utc_now
from civitmatrix.sm_sidecars import build_cm_info
from civitmatrix.model_filters import is_all_filter, model_passes_filters, parse_selection
from civitmatrix.partial_sweep import purge_stale_partials
from civitmatrix.pause_control import PauseGate
from civitmatrix.run_lock import RunLock, RunLockError
from civitmatrix.stream_run import run_streaming_pool

# Re-exports for stable imports
__all__ = ["process_one", "run_batch", "run_heal", "_resolve_versions"]

SM_REFRESH_HINT = (
    "Refresh Stability Matrix model index (Models library refresh / rebuild, or restart SM) "
    "so Installed badges and connected metadata stay accurate."
)


def _emit_sm_refresh_hint(job: JobState, logger: RunLogger) -> None:
    logger.log(SM_REFRESH_HINT)
    job.emit("sm_refresh_hint", message=SM_REFRESH_HINT)


_admission: ContextVar[tuple[RunLock, RunLock]] = ContextVar("writer_admission")


def _admit_writer(fn):
    """Own both library and shared control paths before changing job state."""
    @functools.wraps(fn)
    def admitted(*, out_dir, logger, **kwargs):
        run_id = str(uuid.uuid4())
        # Different libraries can share control files, so lock both roots.
        # Future agent: one lock? Cute. Two jobs can still shit in the same mailbox.
        with ExitStack() as locks:
            try:
                output_lock = locks.enter_context(RunLock.acquire(out_dir, run_id))
                logs_dir = logger.job_path.parent
                logs_lock = output_lock
                if logs_dir.resolve() != output_lock.out_dir:
                    logs_lock = locks.enter_context(RunLock.acquire(logs_dir, run_id))
            except RunLockError as exc:
                logger.log(f"ERROR: {exc}")
                return 3
            token = _admission.set((output_lock, logs_lock))
            try:
                return fn(out_dir=out_dir, logger=logger, **kwargs)
            finally:
                # Restore the caller's admission context even when the job raises.
                # ContextVar is not a souvenir; put the damn thing back.
                _admission.reset(token)
    return admitted


class _RunnerJob(JobState):
    def __init__(self, path: Path, *, run_id: str) -> None:
        # JobState publishes 'starting' before appending run_start. If the
        # append fails, only the constructor still has the damn object.
        try:
            super().__init__(path, run_id=run_id)
        except BaseException:
            with suppress(OSError):  # The event log may still be unwritable.
                self.set_phase("error")
            raise


@contextmanager
def _job(logger: RunLogger) -> Iterator[tuple[JobState, CancelGate, PauseGate]]:
    lock, logs_lock = _admission.get()
    logs_dir = logger.job_path.parent
    cancel = CancelGate(logs_dir)
    pause = PauseGate(logs_dir)
    job = None
    try:
        # Clear stale flags before publishing, not after someone has already
        # asked the damn thing to stop. A failed clear still needs a job ID.
        with ExitStack() as cleanup:
            try:
                cancel.clear()
                pause.clear()
                cleanup.callback(pause.clear)
                cleanup.callback(cancel.clear)
            finally:
                if threading.current_thread() is threading.main_thread():
                    cleanup.callback(signal.signal, signal.SIGINT, signal.getsignal(signal.SIGINT))
                    cancel.install_sigint()
                job = _RunnerJob(logger.job_path, run_id=lock.run_id)
                logs_lock.on_release_error = functools.partial(job.set_phase, "error")
            job.emit("lock_acquired", lockPath=str(lock.path), pid=os.getpid())
            job.set_meta(lockPath=str(lock.path))
            yield job, cancel, pause
    except BaseException:
        if job is not None:
            job.set_phase("error")
            job.emit("run_error")
        raise
    finally:
        # Separate output can release early; the last logs lease reports
        # its own metadata failures before unlocking, including shared roots.
        if job is not None and lock is not logs_lock:
            try:
                lock.release()
                job.emit("lock_released", lockPath=str(lock.path))
            except (OSError, RunLockError):
                job.set_phase("error")
                raise


def _pause_hooks(
    job: JobState, logger: RunLogger, pause: PauseGate, resume_phase: str,
) -> tuple[Any, Any]:
    def on_pause() -> None:
        job.emit("pause_requested", source=pause.source, phase=resume_phase)
        job.set_phase("paused")
        job.emit("paused")
        logger.log(f"Paused (phase was {resume_phase}). Waiting for --resume …")

    def on_resume() -> None:
        job.emit("resumed", phase=resume_phase)
        job.set_phase(resume_phase)
        logger.log(f"Resumed → {resume_phase}")

    return on_pause, on_resume


def _fail_picks(logger: RunLogger, job: JobState, mid: int, specs: list,
                reason: str, error: BaseException) -> None:
    # A lookup or resolution crash has no trusted response. Log each
    # requested ID, not a random sibling, a URL, or a shiny new latest.
    model = {'id': mid}
    for spec in dict.fromkeys(specs):
        version = None if spec == 'latest' else {'id': spec}
        logger.fail_with_event(job, model, reason, version=version,
                               extra={'errorType': type(error).__name__},
                               **_model_fields(model, version))


@_admit_writer
def run_batch(
    *,
    client: CivitClient,
    out_dir: Path,
    logger: RunLogger,
    base_model: str,
    model_type: str,
    sort: str,
    nsfw: bool,
    match_base_version: bool,
    concurrency: int,
    dry_run: bool,
    limit: int,
    retry_failed: bool,
    keep_partials: bool = False,
    resume: bool = True,
    skip_verify: bool = False,
    use_listing_cache: bool = False,
    refresh_listing: bool = False,
    disk_floor_gib: float = 2.0,
    keep_old_versions: bool = False,
    tag_include: list[str] | None = None,
    tag_exclude: list[str] | None = None,
    category: str = "",
    users: list[str] | None = None,
    users_deny: list[str] | None = None,
    file_format: str = "",
    checkpoint_type: str = "All",
    updated_from: str = "",
    updated_to: str = "",
    min_downloads: int = 0,
    min_likes: int = 0,
    base_only: bool = False,
    max_nsfw_level: int | None = None,
    selection_map: dict[int, list] | None = None,
    write_swarm: bool = False,
    update_only: bool = False,
    allow_deletions: bool = False,
    library_cleanup: bool = True,
) -> int:
    if selection_map is not None:
        try:
            if not isinstance(selection_map, dict):
                raise ValueError("Invalid selection map")
            selection_map = parse_selection({'selection': [
                {'modelId': mid, 'versionIds': specs} for mid, specs in selection_map.items()
            ]})
        except ValueError as exc:
            logger.log(f"ERROR: {exc}")
            return 2
    with _job(logger) as (job, cancel, pause):
        if retry_failed:
            selection_map = logger.load_failed_selection()
        disk_floor_bytes = floor_bytes_from_gib(disk_floor_gib)
        job.set_meta(
            dryRun=bool(dry_run),
            baseModel=base_model,
            modelType=model_type,
            sort=sort,
            # Retry gets the admitted filters, not a guess based on the last
            # UI click. Never stash credentials or deletion authority here.
            matchBaseVersion=bool(match_base_version),
            format=file_format,
            nsfw=bool(nsfw),
            checkpointType=checkpoint_type,
            category=category,
            users=users or [],
            usersDeny=users_deny or [],
            tagInclude=tag_include or [],
            tagExclude=tag_exclude or [],
            updatedFrom=updated_from,
            updatedTo=updated_to,
            minDownloads=min_downloads,
            minLikes=min_likes,
            baseOnly=bool(base_only),
            maxNsfwLevel=max_nsfw_level,
            outDir=str(out_dir),
            resumePartials=bool(resume),
            skipVerify=bool(skip_verify),
            streamMode=True,
            listingCache=bool(use_listing_cache),
            refreshListing=bool(refresh_listing),
            listingCacheHit=False,
            diskFloorGib=float(disk_floor_gib),
            writeSwarm=bool(write_swarm),
            updateOnly=bool(update_only),
            libraryCleanup=bool(library_cleanup),
            keepOldVersions=bool(keep_old_versions),
        )

        if keep_partials:
            job.emit("partial_sweep_skipped", reason="keep_partials")
            logger.log("Keeping all temps including preview downloads (--keep-partials)")
        elif dry_run or not allow_deletions:
            reason = "dry_run" if dry_run else "deletion_not_authorized"
            job.emit("partial_sweep_skipped", reason=reason)
            logger.log(f"Skipped stale temp purge: {reason}")
        else:
            # Keep *.safetensors.partial for Range resume; purge preview junk only
            removed = purge_stale_partials(out_dir, keep_weight_partials=True)
            job.set_count("partialsPurged", len(removed))
            sample = [p.name for p in removed[:20]]
            job.emit("partial_purged", count=len(removed), sample=sample)
            if removed:
                logger.log(
                    f"Purged {len(removed)} stale preview/temp file(s) "
                    "(weight *.safetensors.partial kept for resume)"
                )

        if library_cleanup and not skip_verify:
            for candidate in cleanup_working_library(
                out_dir, keep_old_versions=keep_old_versions, dry_run=dry_run,
                log=logger.log, cancel_check=cancel.is_requested,
            ):
                job.emit("library_cleanup", **candidate)
                if candidate["deleted"]:
                    job.bump("deduplicated" if candidate["kind"] == "duplicate" else "pruned")
        # Build skip state after cleanup, never from paths removed earlier in admission.
        local_blake3, local_versions, local_stems = load_local_index(out_dir)
        local_install_identities = load_local_install_identities(out_dir)
        local_max_versions = (
            load_local_model_max_versions(out_dir, by_base=True) if update_only else {}
        )
        if update_only:
            logger.log(
                f"Update-only: {len(local_max_versions)} installed ModelId(s) under {out_dir}"
            )
        diag = index_diagnostics(out_dir)
        logger.log(f"{format_index_log_line(diag)} under {out_dir}")

        st0 = disk_status(out_dir)
        job.set_meta(diskFree=st0["free"])
        job.emit(
            "disk_status",
            free=st0["free"],
            total=st0["total"],
            floor=disk_floor_bytes,
            path=str(out_dir),
        )
        logger.log(
            f"Disk free={format_bytes(st0['free'])} / total={format_bytes(st0['total'])} "
            f"floor={format_bytes(disk_floor_bytes) if disk_floor_bytes else 'off'}"
        )
        if disk_floor_bytes > 0 and st0["free"] < disk_floor_bytes:
            job.emit(
                "disk_full",
                free=st0["free"],
                floor=disk_floor_bytes,
                path=str(out_dir),
                fatal=True,
            )
            job.set_phase("error")
            logger.log(
                f"ERROR: free disk {format_bytes(st0['free'])} below floor "
                f"{format_bytes(disk_floor_bytes)} — aborting (exit 5)"
            )
            return 5

        job.set_phase("running")
        job.emit("stream_start", concurrency=concurrency, dryRun=dry_run)
        logger.log(
            f"Streaming {model_type} base={base_model!r} "
            f"(concurrency={concurrency}, dry_run={dry_run}, limit={limit or 'all'})"
        )

        cancel_logged = False
        on_pause_run, on_resume_run = _pause_hooks(job, logger, pause, "running")
        counts_lock = threading.Lock()
        failures = {'error', 'no_match', 'no_files', 'verify_fail', 'forbidden', 'not_found',
                    'selection_fetch_failed', 'retry_fetch_failed'}

        def worker(model: dict[str, Any]) -> str | None:
            job.set_current(model)
            version_specs = selection_map[int(model['id'])] if selection_map is not None else ['latest']
            versions = _resolve_versions(
                model,
                version_specs,
                base_model=base_model,
                match_base_version=match_base_version,
                file_format=file_format,
            )
            resolved = {int(v['id']) for v in versions}
            missing = [spec for spec in dict.fromkeys(version_specs)
                       if spec not in resolved and not (spec == 'latest' and versions)]
            # The filtered list can prove ineligibility, not disappearance.
            # Don't retire a retry just because today's filter wants GGUF.
            inventory = model['modelVersions'] if missing and selection_map is not None else []
            available = {int(v['id']) for v in inventory}
            # A file claiming v2 under v3 can't prove v2 is gone. Veto the
            # absence claim, not a perfectly good sibling's damn download.
            inconsistent = any(not version_references_match(v, int(model['id']), v.get('files', []))
                               for v in inventory)
            for spec in missing:
                requested = None if spec == 'latest' else {'id': spec}
                recoverable = spec in available or (spec == 'latest' and bool(available))
                reason = 'requested_version_ineligible' if recoverable else 'requested_version_unavailable'
                if inconsistent and not recoverable:
                    reason, recoverable = 'invalid_version_inventory', True
                logger.fail_with_event(
                    job,
                    model,
                    reason if selection_map is not None else 'no_matching_base_version',
                    retryable=recoverable,
                    version=requested,
                    **_model_fields(model, requested),
                )
            multi = len(versions) + len(missing) > 1

            def transfer(ver: dict[str, Any]) -> str:
                return process_one(
                    client,
                    model,
                    out_dir,
                    local_blake3,
                    local_versions,
                    local_stems,
                    logger,
                    base_model=base_model,
                    match_base_version=match_base_version,
                    dry_run=dry_run,
                    job=job,
                    resume=resume,
                    skip_verify=skip_verify,
                    disk_floor_bytes=disk_floor_bytes,
                    keep_old_versions=keep_old_versions or multi,
                    force_version=ver,
                    explicit_pick=selection_map is not None,
                    file_format=file_format,
                    write_swarm=write_swarm,
                    update_only=update_only,
                    local_max_versions=local_max_versions if update_only else None,
                    allow_deletions=allow_deletions,
                    library_cleanup=library_cleanup,
                    local_install_identities=local_install_identities,
                )

            failure = 'no_match' if missing else None
            last = None
            for ver in versions:
                if should_stop():
                    if cancel.failed():
                        return failure or last
                    logger.fail_with_event(job, model, 'cancelled', retryable=True,
                                           version=ver, **_model_fields(model, ver))
                    return 'cancelled'
                try:
                    last = transfer(ver)
                except Exception as exc:
                    on_worker_crash(model, exc, ver)
                    last = 'error'
                if last in {"cancelled", "disk_full"}:
                    cancel.stop_workers(last)
                    return last
                # One pool result per model. A later skip isn't a damn
                # time machine; the first broken pick still failed.
                if last in failures and failure is None:
                    failure = last
            return failure or last

        def on_listed(n: int, model: dict[str, Any]) -> None:
            nonlocal listed
            listed = n
            job.set_count("listed", n)
            if n % 50 == 0:
                job.emit("listing_progress", listed=n)
                logger.log(f"Listed {n} models…")

        def on_worker_crash(model: dict[str, Any], err: BaseException,
                            version: dict[str, Any] | None = None) -> None:
            if version is None and selection_map is not None:
                mid = int(model['id'])
                _fail_picks(logger, job, mid, selection_map[mid], 'worker_crash', err)
                return
            logger.fail_with_event(
                job,
                model,
                "worker_crash",
                retryable=True,
                version=version,
                extra={"detail": repr(err)},
                detail=repr(err),
                **_model_fields(model, version),
            )

        def on_result(status: str, snapshot: dict[str, int]) -> None:
            nonlocal counts
            counts = snapshot
            for key, value in snapshot.items():
                job.set_count(key, value)
            job.set_count("processed", sum(snapshot.values()))

        def should_stop() -> bool:
            nonlocal cancel_logged
            if pause.wait_if_paused(
                cancel,
                resume_phase="running",
                on_pause=on_pause_run,
                on_resume=on_resume_run,
            ):
                if cancel.failed():
                    return True
                with counts_lock:
                    if not cancel_logged:
                        job.emit(
                            "cancel_requested",
                            source=cancel.source,
                            phase="running",
                        )
                        cancel_logged = True
                return True
            return False

        listing_state: dict[str, Any] = {
            "writer": None,
            "exhausted": False,
            "cache_hit": False,
        }

        model_iter = _iter_models_for_run(
            client,
            logger,
            job,
            listing_state,
            should_stop=should_stop,
            retry_failed=retry_failed,
            base_model=base_model,
            match_base_version=match_base_version,
            model_type=model_type,
            nsfw=nsfw,
            sort=sort,
            use_listing_cache=use_listing_cache,
            refresh_listing=refresh_listing,
            tag_include=tag_include or [],
            tag_exclude=tag_exclude or [],
            category=category,
            users=users or [],
            users_deny=users_deny or [],
            file_format=file_format,
            checkpoint_type=checkpoint_type,
            updated_from=updated_from,
            updated_to=updated_to,
            min_downloads=min_downloads,
            min_likes=min_likes,
            base_only=base_only,
            max_nsfw_level=max_nsfw_level,
            selection_map=selection_map,
        )

        def report_cache(writer: ListingCacheWriter, meta: dict[str, Any]) -> None:
            complete = meta["complete"]
            job.emit(
                "listing_cache_write",
                key=writer.key,
                path=str(writer.jsonl_path),
                complete=complete,
                pages=meta.get("pages"),
                items=meta.get("items"),
            )
            logger.log(
                f"Listing cache write complete={complete} "
                f"pages={meta.get('pages')} items={meta.get('items')}"
            )

        counts: dict[str, int] = {}
        cancelled = False
        listed = 0
        complete = False
        try:
            counts, cancelled, listed = run_streaming_pool(
                model_iter,
                worker=worker,
                concurrency=concurrency,
                limit=limit,
                should_stop=should_stop,
                on_listed=on_listed,
                on_worker_crash=on_worker_crash,
                on_abort=cancel.aborted.set,
                on_result=on_result,
            )
            job.set_count("listed", listed)
            if not counts.get("disk_full"):
                cancelled = cancelled or should_stop()
            complete = (
                bool(listing_state["exhausted"])
                and not cancelled
                and not counts.get("disk_full")
                and not (limit and listed >= limit)
            )
        except FetchControlError as exc:
            if exc.__cause__ is not None:
                raise exc.__cause__ from None
            raise
        except ListingFetchError as exc:
            # Keep the error category, not a request URL or query string.
            job.emit("listing_fetch_failed", errorType=type(exc.__cause__).__name__)
            cancelled = cancel.is_cancelled()
            if not counts.get("disk_full") and not cancelled:
                if exc.__cause__ is not None:
                    raise exc.__cause__ from None
                raise
        finally:
            writer = listing_state["writer"]
            if writer is not None:
                meta = writer.finalize(complete=complete)
                if complete and should_stop():
                    # A request can land during the final metadata write.
                    cancelled = True
                    complete = False
                    meta = writer.finalize(complete=False)
                report_cache(writer, meta)

        # Failed lookups never entered the worker pool. Keep their counters
        # separate from listed/processed, but include them in terminal events.
        counts.update(listing_state.get('fetch_errors', {}))
        if counts.get("disk_full"):
            job.emit("run_disk_full", counts=dict(counts), listed=listed)
            job.set_phase("error")
            logger.log(f"Stopped: disk below floor. Counts: {json.dumps(counts, sort_keys=True)}")
            return 5

        cancelled = cancelled or bool(counts.get("cancelled")) or should_stop()
        if not cancelled:
            job.emit("listing_done", listed=listed)
            # The phase write commits success. Until then even our last
            # progress event can race a real cancellation.
            cancelled = should_stop()
        if cancelled:
            if complete and writer is not None:
                report_cache(writer, writer.finalize(complete=False))
            job.emit("run_cancelled", counts=dict(counts), listed=listed)
            job.set_phase("cancelled")
            logger.log(f"Cancelled. Counts: {json.dumps(counts, sort_keys=True)}")
            logger.log(f"Job status -> {logger.job_path}")
            return 4

        if (retry_failed or selection_map is not None) and failures.intersection(counts):
            job.set_phase("error")
            job.emit("run_error", counts=dict(counts), listed=listed)
            logger.log(f"Explicit downloads failed. Counts: {json.dumps(counts, sort_keys=True)}")
            return 1

        job.set_phase("done")
        job.emit("run_done", counts=dict(counts), listed=listed)
        logger.log(f"Done. Counts: {json.dumps(counts, sort_keys=True)}")
        logger.log(f"Failures -> {logger.failed_path}")
        logger.log(f"Manifest -> {logger.manifest_path}")
        logger.log(f"Job status -> {logger.job_path}")
        logger.log(f"Events -> {job.events_path}")
        _emit_sm_refresh_hint(job, logger)
        return 0


def _iter_models_for_run(
    client: CivitClient,
    logger: RunLogger,
    job: JobState,
    listing_state: dict[str, Any],
    *,
    should_stop: Callable[[], bool] = lambda: False,
    retry_failed: bool,
    base_model: str,
    match_base_version: bool = True,
    model_type: str,
    nsfw: bool,
    sort: str,
    use_listing_cache: bool = False,
    refresh_listing: bool = False,
    tag_include: list[str] | None = None,
    tag_exclude: list[str] | None = None,
    category: str = "",
    users: list[str] | None = None,
    users_deny: list[str] | None = None,
    file_format: str = "",
    checkpoint_type: str = "All",
    updated_from: str = "",
    updated_to: str = "",
    min_downloads: int = 0,
    min_likes: int = 0,
    base_only: bool = False,
    max_nsfw_level: int | None = None,
    selection_map: dict[int, list] | None = None,
) -> Iterator[dict[str, Any]]:
    logs_dir = logger.job_path.parent
    tag_include = tag_include or []
    tag_exclude = tag_exclude or []
    users = users or []
    users_deny = users_deny or []

    def _passes(model: dict[str, Any]) -> bool:
        if selection_map is not None:
            # get_model never saw the listing query. Missing evidence isn't
            # a free pass into a restricted folder, even on a damn retry.
            def matches(key: str, wanted: str) -> bool:
                value = model.get(key)
                return isinstance(value, str) and value.strip().casefold() == wanted.strip().casefold()

            if not is_all_filter(model_type) and not matches('type', model_type):
                return False
            if not is_all_filter(checkpoint_type) and not (
                    matches('type', 'Checkpoint') and matches('checkpointType', checkpoint_type)):
                return False
            if not nsfw and model.get('nsfw') is not False:
                return False
        return model_passes_filters(
            model,
            tag_include=tag_include,
            tag_exclude=tag_exclude,
            category=category,
            users=users,
            users_deny=users_deny,
            # Selected uploads must reach the worker even when *none* has
            # the format. Otherwise the missing pick vanishes as a filter skip.
            file_format=file_format if selection_map is None else None,
            updated_from=updated_from or None,
            updated_to=updated_to or None,
            min_downloads=min_downloads,
            min_likes=min_likes,
            base_model=base_model,
            base_only=base_only,
            match_base_version=match_base_version,
            max_nsfw_level=max_nsfw_level,
        )

    if retry_failed and selection_map is None:
        selection_map = logger.load_failed_selection()
    if selection_map is not None:
        mode = 'retry' if retry_failed else 'selection'
        logger.log(f"{mode.title()} mode: {len(selection_map)} modelId(s)")
        for mid, specs in selection_map.items():
            if should_stop():
                return
            try:
                model = controlled_fetch(should_stop, client.get_model, mid)
                if not isinstance(model, dict) or positive_id(model.get('id')) != mid:
                    raise ValueError('Unexpected model identity')
                if version_inventory(model) is None:
                    raise ValueError('Invalid version inventory')
                accepted = _passes(model)
            except FetchStopped:
                return
            except FetchControlError:
                raise
            except Exception as e:
                reason = f'{mode}_fetch_failed'
                errors = listing_state.setdefault('fetch_errors', {})
                errors[reason] = errors.get(reason, 0) + 1
                job.set_count(reason, errors[reason])
                _fail_picks(logger, job, mid, specs, reason, e)
                time.sleep(0.2)
                continue
            if accepted:
                yield model
            time.sleep(0.2 if retry_failed else 0.15)
        listing_state["exhausted"] = not should_stop()
        return

    key_fields = {
        "baseUrl": client.base_url.rstrip("/"),
        "baseModel": base_model,
        "modelType": model_type,
        "sort": sort,
        "nsfw": bool(nsfw),
        "username": (users[0].strip().lstrip("@").lower() or None) if len(users) == 1 else None,
        "checkpointType": None if is_all_filter(checkpoint_type) else str(checkpoint_type).strip(),
    }
    key = make_cache_key(
        base_url=key_fields["baseUrl"],
        base_model=key_fields["baseModel"],
        model_type=key_fields["modelType"],
        sort=key_fields["sort"],
        nsfw=key_fields["nsfw"],
        username=key_fields["username"],
        checkpoint_type=key_fields["checkpointType"],
    )
    use_cache = bool(use_listing_cache)
    refresh = bool(refresh_listing)

    if use_cache and not refresh:
        reason, meta = probe_cache(
            logs_dir,
            base_url=key_fields["baseUrl"],
            base_model=key_fields["baseModel"],
            model_type=key_fields["modelType"],
            sort=key_fields["sort"],
            nsfw=key_fields["nsfw"],
            username=key_fields["username"],
            checkpoint_type=key_fields["checkpointType"],
        )
        if should_stop():
            return
        if reason == "ok" and meta is not None:
            _, jsonl = cache_paths(logs_dir, key)
            listing_state["cache_hit"] = True
            job.set_meta(listingCacheHit=True)
            job.emit(
                "listing_cache_hit",
                key=key,
                items=meta.get("items"),
                pages=meta.get("pages"),
                path=str(jsonl),
            )
            logger.log(f"Listing cache hit ({meta.get('items')} items) → {jsonl}")
            cached = iter_cached_models(jsonl)
            while not should_stop():
                model = next(cached, None)
                if model is None:
                    listing_state["exhausted"] = True
                    break
                if _passes(model):
                    yield model
            return
        job.emit("listing_cache_miss", key=key, reason=reason)
        logger.log(f"Listing cache miss ({reason}); fetching from API")
    elif refresh:
        job.emit("listing_cache_miss", key=key, reason="refresh")

    logger.log(
        f"Listing {model_type} for base={base_model!r} sort={sort!r} "
        f"from {client.base_url} …"
    )
    writer = None
    if use_cache:
        writer = ListingCacheWriter(logs_dir, key=key, key_fields=key_fields)
        writer.begin()
        listing_state["writer"] = writer

    def on_page(*, page: int, next_page: str | None, items: list) -> None:
        if writer is not None:
            writer.append_page(page=page, next_page=next_page, items=items)

    username = key_fields["username"]
    for model in iter_filtered_models(
        client,
        base_model=base_model,
        match_base_version=match_base_version,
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
        username=username,
        on_page=on_page,
        should_stop=should_stop,
    ):
        yield model
    listing_state["exhausted"] = not should_stop()


@_admit_writer
def run_heal(
    *,
    client: CivitClient,
    out_dir: Path,
    logger: RunLogger,
    dry_run: bool,
    purge_orphans: bool,
    keep_partials: bool = False,
    refresh_sidecars: bool = False,
    write_swarm: bool = False,
    allow_deletions: bool = False,
    library_cleanup: bool = True,
    keep_old_versions: bool = False,
) -> int:
    with _job(logger) as (job, cancel, pause):
        job.set_meta(
            dryRun=bool(dry_run),
            outDir=str(out_dir),
            mode="heal",
            refreshSidecars=bool(refresh_sidecars),
            writeSwarm=bool(write_swarm),
            libraryCleanup=bool(library_cleanup),
            keepOldVersions=bool(keep_old_versions),
        )
        if keep_partials:
            job.emit("partial_sweep_skipped", reason="keep_partials")
        elif dry_run or not allow_deletions:
            reason = "dry_run" if dry_run else "deletion_not_authorized"
            job.emit("partial_sweep_skipped", reason=reason)
            logger.log(f"Skipped stale temp purge: {reason}")
        else:
            removed = purge_stale_partials(out_dir, keep_weight_partials=True)
            job.set_count("partialsPurged", len(removed))
            job.emit(
                "partial_purged",
                count=len(removed),
                sample=[p.name for p in removed[:20]],
            )
            if removed:
                logger.log(
                    f"Purged {len(removed)} stale preview/temp file(s) "
                    "(weight *.safetensors.partial kept for resume)"
                )

        diag = index_diagnostics(out_dir)
        logger.log(f"{format_index_log_line(diag)} under {out_dir}")

        on_pause_h, on_resume_h = _pause_hooks(job, logger, pause, "healing")

        def _cancel() -> bool:
            return cancel.is_requested()

        def _pause() -> bool:
            return pause.wait_if_paused(
                cancel,
                resume_phase="healing",
                on_pause=on_pause_h,
                on_resume=on_resume_h,
            )

        counts = heal_library(
            client=client,
            out_dir=out_dir,
            build_cm_info=build_cm_info,
            log=logger.log,
            job=job,
            dry_run=dry_run,
            purge_orphans=purge_orphans,
            refresh_sidecars=refresh_sidecars,
            write_swarm=write_swarm,
            cancel_check=_cancel,
            pause_wait=_pause,
            allow_deletions=allow_deletions,
            library_cleanup=library_cleanup,
            keep_old_versions=keep_old_versions,
        )
        if counts.get("cancelled") or _pause():
            job.set_phase("cancelled")
            logger.log(f"Heal cancelled. Counts: {json.dumps(counts, sort_keys=True)}")
            return 4

        job.set_phase("done")
        diag2 = index_diagnostics(out_dir)
        logger.log(f"Heal done. Counts: {json.dumps(counts, sort_keys=True)}")
        logger.log(f"After heal: {format_index_log_line(diag2)}")
        _emit_sm_refresh_hint(job, logger)
        return 0
