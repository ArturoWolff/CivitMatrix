"""Consolidate local model folder: complete sidecars, purge orphans, fix bad weights."""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from civitmatrix.hash_blake3 import file_blake3_hex
from civitmatrix.index_health import index_diagnostics
from civitmatrix.indexer import (
    FileBinding,
    file_binding,
    file_matches_version,
    is_indexed_weight_name,
    iter_cm_info_paths,
    iter_weight_paths,
    load_cm_info,
    positive_id,
    valid_cm_fields,
    relative_pair_stem,
    weight_path_for_stem,
    weight_suffix_from_name,
)
from civitmatrix.preview_media import (
    find_preview_path,
    iter_preview_paths,
    pick_preview_url,
    sniff_preview_suffix,
)
from civitmatrix.verify_blake3 import remote_blake3_from_file_info, verify_weight_blake3
from civitmatrix.library_cleanup import cleanup_working_library

LogFn = Callable[[str], None]
BuildCmFn = Callable[..., dict[str, Any]]


def _preserve_accepted_payload(
    out_dir: Path, stem: str, payload: dict[str, Any],
    file_info: dict[str, Any] | None,
) -> dict[str, Any]:
    """Carry a stale-API receipt only across a revalidated exact file binding."""
    from civitmatrix.download_one import _existing_verified_bundle
    from civitmatrix.indexer import cm_install_identity

    identity = cm_install_identity(payload)
    advertised = remote_blake3_from_file_info(file_info)
    if identity is None or not advertised:
        return payload
    path = out_dir / f"{stem}.cm-info.json"
    cached = load_cm_info(path)
    receipt = (cached or {}).get('CivitMatrixAcceptance')
    if (not isinstance(receipt, dict)
            or receipt.get('advertisedBlake3') != str(advertised).upper()):
        return payload
    verified = _existing_verified_bundle(out_dir, {'path': path, 'stem': stem},
                                         identity, advertised, selected=payload)
    if verified is None:
        return payload
    cached, actual = verified
    receipt = cached.get('CivitMatrixAcceptance')
    if (not isinstance(receipt, dict) or str(actual).upper() == str(advertised).upper()
            or receipt.get('advertisedBlake3') != str(advertised).upper()):
        return payload
    return {**payload, 'Hashes': {**(payload.get('Hashes') or {}), 'BLAKE3': actual},
            'CivitMatrixAcceptance': dict(receipt)}


def _sidecar_incomplete(cm: dict[str, Any] | None) -> bool:
    if cm is None:
        return True
    if cm.get("ModelId") is None or cm.get("VersionId") is None:
        return True
    if not (cm.get("Hashes") or {}).get("BLAKE3"):
        return True
    # SourceUrl is required for Swarm/SM “Installed” links; fill via heal.
    if not cm.get("SourceUrl"):
        return True
    return False


def _remote_unavailable(cm: dict[str, Any] | None) -> bool:
    if not cm:
        return False
    meta = cm.get("CivitMatrix")
    return isinstance(meta, dict) and bool(meta.get("remoteUnavailable"))


def _hash_unresolved(cm: dict[str, Any] | None) -> bool:
    if not cm:
        return False
    meta = cm.get("CivitMatrix")
    return isinstance(meta, dict) and bool(meta.get("hashUnresolved"))


def _mark_hash_unresolved(
    out_dir: Path,
    stem: str,
    cm: dict[str, Any] | None,
    *,
    local_blake3: str | None,
    dry_run: bool,
) -> None:
    """Record that by-hash lookup failed so later heals skip this weight."""
    from civitmatrix.logging_io import utc_now

    if dry_run:
        return
    info_path = out_dir / f"{stem}.cm-info.json"
    payload: dict[str, Any] = dict(cm) if isinstance(cm, dict) else {}
    if local_blake3:
        hashes = dict(payload.get("Hashes") or {})
        hashes["BLAKE3"] = str(local_blake3).upper()
        payload["Hashes"] = hashes
    meta = dict(payload.get("CivitMatrix") or {})
    meta["hashUnresolved"] = True
    meta["hashUnresolvedReason"] = "hash not on CivitAI"
    meta["hashUnresolvedAt"] = utc_now()
    payload["CivitMatrix"] = meta
    _write_sidecar(info_path, payload, dry_run=False)


def _hash_mismatch_kept(cm: dict[str, Any] | None) -> bool:
    """CDN download works but bytes never match published BLAKE3 — stop redownload thrash."""
    if not cm:
        return False
    meta = cm.get("CivitMatrix")
    return isinstance(meta, dict) and bool(meta.get("hashMismatchKept"))


_FALLBACK_FIELDS = ("VersionName", "VersionDescription", "TrainedWords", "BaseModel", "AuthorUsername")


def _prepare_cm(model, version, local_file, stem, out_dir, cm, build_cm_info, base_url,
                *, model_unavailable=False) -> dict[str, Any]:
    """Build the exact sidecar against staged/local bytes, before publishing anything."""
    from civitmatrix.sm_sidecars import preserve_cached_publisher

    payload = build_cm_info(model, version, local_file, stem, out_dir, base_url=base_url)
    payload = preserve_cached_publisher(payload, [cm] if cm else [])
    if model_unavailable and cm and any(cm.get(k) and cm[k] != payload.get(k) for k in _FALLBACK_FIELDS):
        raise ValueError('Fallback rebuild would lose version metadata')
    known = (cm or {}).get('AuthorUsername')
    if known and known.strip().casefold() != str(payload.get('AuthorUsername') or '').strip().casefold():
        raise ValueError('Rebuild would lose publisher credit')
    return payload


def _mark_hash_mismatch_kept(
    out_dir: Path,
    stem: str,
    cm: dict[str, Any] | None,
    *,
    model: dict[str, Any] | None,
    version: dict[str, Any] | None,
    file_info: dict[str, Any] | None,
    build_cm_info: BuildCmFn,
    base_url: str,
    local_blake3: str,
    published_blake3: str | None,
    dry_run: bool,
    write_swarm: bool,
    log: LogFn,
    prepared: dict[str, Any] | None = None,
    accepted: dict[str, Any] | None = None,
    expected_info: FileBinding | None = None,
) -> None:
    """Keep weight; record stale-remote-meta so heal does not redownload forever."""
    from civitmatrix.logging_io import utc_now
    from civitmatrix.sm_sidecars import civit_model_source_url

    if dry_run:
        return
    info_path = out_dir / f"{stem}.cm-info.json"
    fi = dict(file_info) if isinstance(file_info, dict) else {}
    published = dict(fi.get("hashes") or {})
    if prepared is None and model is not None and version is not None and file_info is not None:
        local_file = {**fi, 'hashes': {**published, 'BLAKE3': str(local_blake3).upper()}}
        prepared = _prepare_cm(model, version, local_file, stem, out_dir, cm, build_cm_info, base_url)
    # Our own old CM is not a second witness to the selected variant. No
    # successful rebuild, no damn receipt, even when all the IDs match.
    payload = dict(prepared if prepared is not None else cm or {})
    payload.pop('CivitMatrixAcceptance', None)
    if accepted is not None:
        payload['CivitMatrixAcceptance'] = accepted
    elif prepared is not None and expected_info is None:
        payload = _preserve_accepted_payload(out_dir, stem, payload, file_info)
    if model is not None and payload.get("AuthorUsername") and not (model.get("creator") or {}).get("username"):
        model = {**model, "creator": {**(model.get("creator") or {}),
                                     "username": payload["AuthorUsername"]}}
    mid = payload.get("ModelId") or (model or {}).get("id")
    vid = payload.get("VersionId") or (version or {}).get("id")
    if not payload.get("SourceUrl"):
        payload["SourceUrl"] = civit_model_source_url(base_url, mid, vid)
    # Local hash is authoritative for the file on disk.
    h = dict(payload.get("Hashes") or {})
    h["BLAKE3"] = str(local_blake3).upper()
    payload["Hashes"] = h
    weight = weight_path_for_stem(out_dir, stem)
    meta = dict(payload.get("CivitMatrix") or {})
    # Record the CDN discrepancy either way, but don't mark independently
    # accepted, freshly rehashed bytes as an unresolved download.
    if 'CivitMatrixAcceptance' not in payload:
        meta["hashMismatchKept"] = True
        meta["staleRemoteMeta"] = True
    meta["localBlake3"] = str(local_blake3).upper()
    meta["publishedBlake3"] = (
        str(published_blake3).upper() if published_blake3 else None
    )
    meta["publishedHashes"] = {
        k: published.get(k) for k in ("BLAKE3", "SHA256", "CRC32", "AutoV2")
    }
    meta["hashMismatchKeptAt"] = utc_now()
    meta["hashMismatchKeptReason"] = (
        "CDN download bytes do not match API-published BLAKE3; "
        "version API is live; kept complete downloaded weight"
    )
    if weight is not None and weight.is_file():
        meta["downloadSizeBytes"] = weight.stat().st_size
    if fi.get("sizeKB") is not None:
        meta["apiSizeKB"] = fi.get("sizeKB")
    payload["CivitMatrix"] = meta
    from civitmatrix.sm_sidecars import write_cm_info

    write_cm_info(info_path, payload, expected=expected_info)
    if write_swarm and model is not None and version is not None:
        from civitmatrix.sm_sidecars import build_swarm_json

        swarm = build_swarm_json(model, version, base_url=base_url)
        if swarm is not None:
            _write_sidecar(out_dir / f"{stem}.swarm.json", swarm, dry_run=False)


def _mark_remote_unavailable(
    out_dir: Path,
    stem: str,
    cm: dict[str, Any] | None,
    *,
    model: dict[str, Any] | None,
    version: dict[str, Any] | None,
    file_info: dict[str, Any] | None,
    build_cm_info: BuildCmFn,
    base_url: str,
    reason: str,
    dry_run: bool,
    write_swarm: bool,
    log: LogFn,
) -> None:
    """Keep the weight; write SourceUrl + flag so heal stops retrying forever."""
    from civitmatrix.logging_io import utc_now
    from civitmatrix.sm_sidecars import civit_model_source_url, preserve_cached_publisher

    if dry_run:
        return
    info_path = out_dir / f"{stem}.cm-info.json"
    payload: dict[str, Any] = dict(cm) if isinstance(cm, dict) else {}
    if model is not None and version is not None and file_info is not None:
        try:
            payload = build_cm_info(
                model, version, file_info, stem, out_dir, base_url=base_url
            )
        except Exception as e:
            log(f"HEAL remote-gone sidecar rebuild failed stem={stem}: {e!r}")
    payload = preserve_cached_publisher(payload, [cm] if cm else [])
    payload = _preserve_accepted_payload(out_dir, stem, payload, file_info)
    if model is not None and payload.get("AuthorUsername") and not (model.get("creator") or {}).get("username"):
        model = {**model, "creator": {**(model.get("creator") or {}),
                                     "username": payload["AuthorUsername"]}}
    mid = payload.get("ModelId") or (model or {}).get("id")
    vid = payload.get("VersionId") or (version or {}).get("id")
    if not payload.get("SourceUrl"):
        payload["SourceUrl"] = civit_model_source_url(base_url, mid, vid)
    meta = dict(payload.get("CivitMatrix") or {})
    meta["remoteUnavailable"] = True
    meta["remoteUnavailableReason"] = reason
    meta["remoteUnavailableAt"] = utc_now()
    payload["CivitMatrix"] = meta
    _write_sidecar(info_path, payload, dry_run=False)
    if write_swarm and model is not None and version is not None:
        from civitmatrix.sm_sidecars import build_swarm_json

        swarm = build_swarm_json(model, version, base_url=base_url)
        if swarm is not None:
            _write_sidecar(out_dir / f"{stem}.swarm.json", swarm, dry_run=False)


def _bump_redownload_result(bump: Callable[[str], None], status: str) -> None:
    if status == "ok":
        bump("heal_redownloaded")
    elif status == "gated":
        bump("heal_gated")
    elif status == "gone":
        bump("heal_remote_gone")
    elif status == "replacement_requires_authorization":
        bump("heal_replacement_proposed")
    elif status == "hash_mismatch_kept":
        bump("heal_hash_mismatch_kept")
    else:
        bump("heal_redownload_failed")


def _matches_recorded_file(
    version: dict[str, Any], file_info: dict[str, Any], cm: dict[str, Any] | None,
) -> bool:
    """A content lookup cannot override known publisher/version/file identity."""
    # Older receipts omit type. An explicit non-model role, though, vetoes
    # even a matching file ID and a very convincing .safetensors costume.
    if file_info.get("type") not in (None, "Model") or not file_matches_version(file_info, version):
        return False
    if not cm:
        return True
    if any(cm.get(k) not in (None, "Model") for k in ("RemoteFileType", "FileType")):
        return False
    actual_model_id = version.get("modelId") or (version.get("model") or {}).get("id")
    for known, actual in ((cm.get("ModelId"), actual_model_id),
                          (cm.get("VersionId"), version.get("id")),
                          (cm.get("RemoteFileId"), file_info.get("id"))):
        if known is not None and (positive_id(known) is None or positive_id(known) != positive_id(actual)):
            return False
    if cm.get("BaseModel") and version.get("baseModel") and cm["BaseModel"] != version["baseModel"]:
        return False
    old = cm.get("FileMetadata") or {}
    new = file_info.get("metadata") or {}
    if not isinstance(old, dict) or not isinstance(new, dict):
        return False
    # Enrichment is fine. Erasing Q4 because a different endpoint went
    # quiet isn't a repair; it's variant roulette with somebody else's disk.
    for key, value in old.items():
        if (key in ("format", "fp", "size") and value is None) or (key == "isRequired" and value is False):
            continue
        if key not in new or json.dumps(value, sort_keys=True) != json.dumps(new[key], sort_keys=True):
            return False
    name = cm.get("RemoteFileName")
    return not name or name == file_info.get("name")


def _matches_recorded_model(model: Any, model_id: Any, cm: dict[str, Any] | None,
                            version: dict, file_info: dict, base_url: str) -> bool:
    if not isinstance(model, dict) or (model_id and str(model.get("id")) != str(model_id)):
        return False
    creator = model.get("creator") or {}
    if not isinstance(creator, dict):
        return False
    if not cm:
        return True
    from civitmatrix.indexer import compatible_sources
    from civitmatrix.sm_sidecars import cm_remote_fields, preserve_cached_publisher

    probe = cm_remote_fields(model, version, file_info, base_url)
    if not compatible_sources(cm, probe):
        return False
    if cm.get("BaseModel") and not version.get("baseModel"):
        return False
    if cm.get("ModelType") and cm["ModelType"] != model.get("type"):
        return False
    known = cm.get("AuthorUsername")
    actual = creator.get("username")
    if known and not actual:
        # Prove the same credit fallback the writer will use *before* any
        # preview, Swarm or weight can escape. No guessed author or format.
        probe['Hashes'] = file_info.get('hashes')
        actual = preserve_cached_publisher(probe, [cm]).get('AuthorUsername')
    return not known or known.strip().casefold() == str(actual or '').strip().casefold()


def _pick_file_for_hash(
    version: dict[str, Any], blake3: str, existing_cm: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if not isinstance(version, dict):
        return None
    files = version.get("files") or []
    matches = [f for f in files if isinstance(f, dict) and isinstance(f.get("hashes"), dict)
               and str(f["hashes"].get("BLAKE3")).upper() == blake3.upper()
               and _matches_recorded_file(version, f, existing_cm)]
    if len(matches) == 1:
        return matches[0]
    # A by-hash response can reference a version whose files do not include
    # this weight (for example a VAE associated with a checkpoint). Never
    # substitute its primary file: that can replace a different model.
    return None


def _model_from_version_payload(
    version: dict[str, Any], cm: dict[str, Any] | None,
) -> dict[str, Any] | None:
    nested = version.get("model") or {}
    model_id = version.get("modelId") or nested.get("id")
    # A failed lookup isn't a publisher requesting a blank title. Reuse only
    # model display fields for this same release; credit has a stricter gate.
    cached = cm if (cm and model_id and version.get("id")
                    and str(cm.get("ModelId")) == str(model_id)
                    and str(cm.get("VersionId")) == str(version.get("id"))) else {}
    if cm and not cached and any(cm.get(k) is not None for k in (
        "ModelName", "ModelDescription", "Tags", "Nsfw", "ModelType", "AuthorUsername", "Stats"
    )):
        return None
    model = {
        "id": model_id,
        "name": cached.get("ModelName") or nested.get("name"),
        "description": cached.get("ModelDescription") or nested.get("description"),
        "nsfw": cached.get("Nsfw", nested.get("nsfw")),
        "type": cached.get("ModelType") or nested.get("type"),
        "tags": cached.get("Tags") or nested.get("tags") or [],
        "creator": nested.get("creator") or {},
        "stats": cached.get("Stats") or nested.get("stats") or {},
    }
    # Matching IDs don't prove credit. Check protected fields against the
    # one actual build in _prepare_cm, not another API-hash rehearsal.
    if cm and not cached and any(cm.get(k) for k in _FALLBACK_FIELDS):
        return None
    return model


def _write_sidecar(path: Path, payload: dict[str, Any], *, dry_run: bool) -> None:
    if dry_run:
        return
    if path.name.endswith(".cm-info.json"):
        from civitmatrix.sm_sidecars import write_cm_info

        write_cm_info(path, payload)
        return
    from civitmatrix.sm_sidecars import write_sidecar_json

    write_sidecar_json(path, payload, file_binding(path))


def _write_cm_and_swarm(
    out_dir: Path,
    stem: str,
    model: dict[str, Any],
    version: dict[str, Any],
    file_info: dict[str, Any],
    *,
    build_cm_info: BuildCmFn,
    base_url: str,
    preview: Path | None,
    dry_run: bool,
    write_swarm: bool = False,
    refreshing: bool = False,
    model_unavailable: bool = False,
    cached: dict[str, Any] | None = None,
    prepared: dict[str, Any] | None = None,
) -> bool:
    """Return whether a write was needed (or would be needed in a dry run)."""
    from civitmatrix.sm_sidecars import build_swarm_json

    # Public heal carries the already-bound CM and checked payload. Standalone
    # callers still get a fresh read; an I/O failure isn't a missing author.
    if prepared is None:
        path = out_dir / f"{stem}.cm-info.json"
        if cached is None and file_binding(path):
            cached = load_cm_info(path, strict_io=True)
        prepared = _prepare_cm(model, version, file_info, stem, out_dir, cached, build_cm_info, base_url)
    payload = dict(prepared)
    if cached and 'CivitMatrixAcceptance' in cached:
        payload = _preserve_accepted_payload(out_dir, stem, payload, file_info)
    if payload.get("AuthorUsername") and not (model.get("creator") or {}).get("username"):
        model = {**model, "creator": {**(model.get("creator") or {}),
                                     "username": payload["AuthorUsername"]}}
    if preview is not None:
        payload["ThumbnailImageUrl"] = str(preview)
    # ImportedAt would otherwise make every refresh look productive. Nice try,
    # clock. Local settings are merged at save time, not compared to API nulls.
    ignored = {"ImportedAt", "User", "UserTitle", "InferenceDefaults"}
    changed = not refreshing or (not model_unavailable and any(
        (cached or {}).get(k) != v for k, v in payload.items() if k not in ignored
    ))
    if changed:
        _write_sidecar(out_dir / f"{stem}.cm-info.json", payload, dry_run=dry_run)
    if not write_swarm:
        return changed
    swarm = build_swarm_json(model, version, base_url=base_url)
    if swarm is None:
        return changed
    path = out_dir / f"{stem}.swarm.json"
    if refreshing and file_binding(path):
        if model_unavailable:
            return changed
        current = json.loads(path.read_text(encoding="utf-8-sig"))
        if not version.get("publishedAt") and current.get("modelspec.date"):
            swarm["modelspec.date"] = current["modelspec.date"]
        if current == swarm:
            return changed
    _write_sidecar(path, swarm, dry_run=dry_run)
    return True


def _ensure_preview(
    client: Any,
    version: dict[str, Any],
    out_dir: Path,
    stem: str,
    *,
    expected: BundleBinding,
    dry_run: bool,
    log: LogFn,
) -> Path | None:
    existing = find_preview_path(out_dir, stem)
    if existing is not None:
        return existing
    url = pick_preview_url(version.get("images") or [])
    if not url:
        return None
    if dry_run:
        return None
    try:
        if _repair_binding(out_dir, stem) != expected:
            return None
        # The client opens dest.partial, not dest. Isolate both names so a
        # stale link can't volunteer somebody else's file for a damn rewrite.
        parent = (out_dir / f"{stem}.cm-info.json").parent
        with tempfile.TemporaryDirectory(dir=parent, prefix=".heal-preview-") as tmp:
            staged = Path(tmp) / "preview.download"
            client.download(url, staged, resume=False, cli_progress=False)
            if not file_binding(staged):
                return None
            with staged.open("rb") as stream:
                suffix = sniff_preview_suffix(stream.read(64))
            existing = find_preview_path(out_dir, stem)
            if existing is not None:
                return existing
            final = out_dir / f"{stem}{suffix}"
            if _repair_binding(out_dir, stem) != expected:
                return None
            final.hardlink_to(staged)  # Exclusive create, never replace a late arrival.
            return final
    except Exception as e:
        log(f"WARN heal preview failed stem={stem}: {e}")
        return None


BundleBinding = tuple[Path | None, FileBinding | None, FileBinding | None]


def _repair_binding(out_dir: Path, stem: str) -> BundleBinding:
    # The index prefers one suffix. Before a destructive repair count *all*
    # variants, even .GGUF. Same stem isn't a damn disposal permit.
    info = out_dir / f"{stem}.cm-info.json"
    name = info.name.removesuffix(".cm-info.json")
    # Refresh rechecks this directory across I/O. Filter names before building
    # Path objects for thousands of unrelated siblings on every pass.
    with os.scandir(info.parent) as entries:
        weights = [Path(entry.path) for entry in entries
                   if entry.name.rpartition(".")[0] == name and is_indexed_weight_name(entry.name)]
    if len(weights) > 1:
        raise OSError(f"Ambiguous weight stem: {stem}")
    weight = weights[0] if weights else None
    return weight, file_binding(weight) if weight else None, file_binding(info)


def _purge_orphan(out_dir: Path, stem: str, expected: BundleBinding, *, dry_run: bool) -> list[str]:
    """Only orphan companions are eligible, never a payload or resumable download."""
    removed: list[str] = []
    candidates = [
        out_dir / f"{stem}.cm-info.json",
        out_dir / f"{stem}.swarm.json",
        out_dir / f"{stem}.preview.download",
        out_dir / f"{stem}.preview.download.partial",
        *iter_preview_paths(out_dir, stem),
    ]
    present = [p for p in candidates if file_binding(p) is not None]
    if expected[0] is not None or _repair_binding(out_dir, stem) != expected:
        return []
    for p in present:
        removed.append(p.name)
        if not dry_run:
            p.unlink(missing_ok=True)
    return removed


def heal_library(
    *,
    client: Any,
    out_dir: Path,
    build_cm_info: BuildCmFn,
    log: LogFn,
    job: Any | None = None,
    dry_run: bool = False,
    purge_orphans: bool = False,
    refresh_sidecars: bool = False,
    write_swarm: bool = False,
    cancel_check: Callable[[], bool] | None = None,
    pause_wait: Callable[[], bool] | None = None,
    allow_deletions: bool = False,
    library_cleanup: bool = True,
    keep_old_versions: bool = False,
) -> dict[str, int]:
    counts: dict[str, int] = {}
    diag = index_diagnostics(out_dir)
    if job:
        job.set_phase("healing")
        job.emit(
            "heal_start",
            dryRun=dry_run,
            purgeOrphans=purge_orphans,
            refreshSidecars=refresh_sidecars,
            writeSwarm=write_swarm,
            diagnostics={
                k: (len(v) if isinstance(v, list) else v) for k, v in diag.items()
            },
        )

    def bump(key: str) -> None:
        counts[key] = counts.get(key, 0) + 1
        if job:
            job.set_count(key, counts[key])
            job.set_count("processed", sum(counts.values()))

    cleanup = cleanup_working_library(
        out_dir, keep_old_versions=keep_old_versions, dry_run=dry_run,
        log=log, cancel_check=cancel_check,
    ) if library_cleanup else []
    for cand in cleanup:
        extra = str(cand.get("stem"))
        keep = cand.get("keepStem")
        deleted = bool(cand.get("deleted"))
        superseded = cand["kind"] == "superseded"
        action = ("pruned old revision" if superseded else "collapsed") if deleted else "proposed cleanup"
        event = ("heal_pruned_old_version" if superseded else "heal_collapsed_duplicate") if deleted else (
            "heal_superseded_proposed" if superseded else "heal_duplicate_proposed")
        log(f"HEAL {action} stem={extra} keep={keep}")
        bump(event)
        if job:
            job.emit(
                event,
                stem=extra,
                keepStem=keep,
                versionId=cand.get("versionId"),
                dryRun=dry_run,
            )

    # Recursive so SM category subfolders heal; keys are relative pair stems.
    weights = {
        relative_pair_stem(out_dir, p): p
        for p in iter_weight_paths(out_dir, recursive=True)
    }
    infos = {
        relative_pair_stem(out_dir, p, cm_info=True): p
        for p in iter_cm_info_paths(out_dir, recursive=True)
    }
    stems = sorted(set(weights) | set(infos))

    for stem in stems:
        if cancel_check and cancel_check():
            bump("cancelled")
            break
        if pause_wait and pause_wait():
            bump("cancelled")
            break

        if job:
            job.set_current({"id": None, "name": stem})

        weight = weights.get(stem)
        info_path = infos.get(stem)
        try:
            weight_state = file_binding(weight) if weight else None
            info_state = file_binding(out_dir / f"{stem}.cm-info.json")
            if (weight and not weight_state) or bool(info_path) != bool(info_state):
                raise OSError("bundle changed since scan")
        except OSError as e:
            log(f"HEAL unsafe bundle stem={stem}: {e}")
            bump("heal_unresolved")
            continue
        binding = (weight, weight_state, info_state)
        cm = load_cm_info(info_path) if info_path else None
        if info_path and cm is None:
            # A broken receipt isn't a missing receipt. Don't overwrite the
            # user's only copy just because our parser couldn't read it.
            log(f"HEAL malformed or unreadable sidecar stem={stem}; preserving")
            bump("heal_unresolved")
            continue

        if weight_state is not None and weight_state.size <= 0:
            log(f"HEAL bad weight (empty) stem={stem}")
            version_id = cm.get("VersionId") if cm else None
            bump("heal_bad_weight")
            if job:
                job.emit("heal_bad_weight", stem=stem, removed=[])
            if version_id and not dry_run:
                status = _redownload_version(
                    client, out_dir, stem, int(version_id), build_cm_info=build_cm_info,
                    log=log, dry_run=dry_run, write_swarm=write_swarm, existing_cm=cm,
                    expected=binding, allow_deletions=allow_deletions,
                )
                _bump_redownload_result(bump, status)
            continue

        if (
            weight is not None
            and _hash_unresolved(cm)
            and not refresh_sidecars
        ):
            bump("heal_unresolved_kept")
            continue

        if weight is None and info_path is not None:
            if _remote_unavailable(cm):
                bump("heal_remote_gone_kept")
                continue
            if _hash_unresolved(cm):
                bump("heal_unresolved_kept")
                continue
            if _hash_mismatch_kept(cm):
                bump("heal_hash_mismatch_kept")
                continue
            version_id = cm.get("VersionId") if cm else None
            if purge_orphans and not version_id:
                bump("heal_orphan_unresolved")
                continue
            if purge_orphans and not allow_deletions:
                log(f"HEAL orphan deletion requires authorization stem={stem}")
                bump("heal_orphan_delete_proposed")
                continue
            if purge_orphans:
                log(f"HEAL purge orphan sidecar stem={stem}")
                try:
                    removed = _purge_orphan(out_dir, stem, binding, dry_run=dry_run)
                except OSError as e:
                    log(f"HEAL orphan purge failed stem={stem}: {e}")
                    removed = []
                if not removed:
                    bump("heal_orphan_unresolved")
                    continue
                bump("heal_purged_orphan")
                if job:
                    job.emit("heal_purged_orphan", stem=stem, removed=removed)
                continue
            if version_id:
                log(f"HEAL re-download missing weight stem={stem} ver={version_id}")
                if dry_run:
                    bump("heal_would_redownload")
                else:
                    status = _redownload_version(
                        client,
                        out_dir,
                        stem,
                        int(version_id),
                        build_cm_info=build_cm_info,
                        log=log,
                        dry_run=dry_run,
                        write_swarm=write_swarm,
                        existing_cm=cm,
                        expected=binding,
                        allow_deletions=allow_deletions,
                    )
                    _bump_redownload_result(bump, status)
                continue
            log(f"HEAL orphan sidecar (no VersionId) stem={stem}")
            bump("heal_orphan_unresolved")
            if job:
                job.emit("heal_orphan_unresolved", stem=stem)
            continue

        assert weight is not None
        incomplete = _sidecar_incomplete(cm)
        refreshing = bool(
            refresh_sidecars
            and not incomplete
            and cm
            and cm.get("ModelId") is not None
            and cm.get("VersionId") is not None
        )
        if not incomplete and not refreshing:
            bump("heal_ok")
            continue

        # The index deliberately picks a preferred suffix. A shared receipt
        # can't tell us which of two same-stem formats its owner intended.
        try:
            if _repair_binding(out_dir, stem) != binding:
                raise OSError("bundle changed since scan")
        except OSError as e:
            log(f"HEAL cannot bind stem={stem}: {e}")
            bump("heal_unresolved")
            continue

        try:
            local_hash = file_blake3_hex(weight)
        except OSError as e:
            log(f"HEAL hash failed stem={stem}: {e}")
            bump("heal_hash_failed")
            continue

        recorded = ((cm or {}).get("Hashes") or {}).get("BLAKE3")
        if recorded and str(recorded).upper() != str(local_hash).upper():
            version_id = cm.get("VersionId") if cm else None
            if _remote_unavailable(cm):
                log(
                    f"HEAL hash mismatch stem={stem} — remote unavailable; keeping local"
                )
                bump("heal_remote_gone_kept")
                if job:
                    job.emit(
                        "heal_remote_gone_kept",
                        stem=stem,
                        recorded=str(recorded).upper(),
                        local=str(local_hash).upper(),
                    )
                continue
            if _hash_mismatch_kept(cm):
                log(
                    f"HEAL hash mismatch stem={stem} — stale remote meta; "
                    "keeping local (hashMismatchKept)"
                )
                bump("heal_hash_mismatch_kept")
                if job:
                    job.emit(
                        "heal_hash_mismatch_kept",
                        stem=stem,
                        recorded=str(recorded).upper(),
                        local=str(local_hash).upper(),
                    )
                continue
            log(f"HEAL hash mismatch stem={stem} — re-downloading to fix")
            bump("heal_hash_mismatch")
            if job:
                job.emit(
                    "heal_hash_mismatch",
                    stem=stem,
                    recorded=str(recorded).upper(),
                    local=str(local_hash).upper(),
                )
            if not version_id:
                bump("heal_hash_mismatch_unresolved")
                continue
            if dry_run:
                bump("heal_would_redownload")
                continue
            status = _redownload_version(
                client,
                out_dir,
                stem,
                int(version_id),
                build_cm_info=build_cm_info,
                log=log,
                dry_run=dry_run,
                write_swarm=write_swarm,
                existing_cm=cm,
                expected=binding,
                allow_deletions=allow_deletions,
            )
            _bump_redownload_result(bump, status)
            continue

        lookup_error = False
        version: dict[str, Any] | None = None
        if refreshing and cm and cm.get("VersionId") is not None:
            try:
                version = client.get_json(
                    f"{client.base_url}/api/v1/model-versions/{int(cm['VersionId'])}"
                )
                time.sleep(0.15)
            except Exception as e:
                log(f"HEAL refresh version fetch failed stem={stem}: {e}")
                lookup_error = True
        if version is None:
            try:
                version = client.get_version_by_hash(local_hash)
                lookup_error = False
            except Exception as e:
                log(f"HEAL by-hash error stem={stem}: {e}")
                lookup_error = True

        if version is None and cm and cm.get("VersionId") is not None:
            try:
                version = client.get_json(
                    f"{client.base_url}/api/v1/model-versions/{int(cm['VersionId'])}"
                )
                time.sleep(0.15)
                lookup_error = False
                log(f"HEAL fallback VersionId={cm.get('VersionId')} stem={stem}")
            except Exception as e:
                log(f"HEAL version fallback failed stem={stem}: {e}")
                lookup_error = True

        if version is None:
            if lookup_error:
                log(f"HEAL lookup failed stem={stem} (not marking hashUnresolved)")
                bump("heal_lookup_failed")
                continue
            log(f"HEAL unresolved (hash not on CivitAI) stem={stem}")
            try:
                if _repair_binding(out_dir, stem) != binding:
                    raise OSError("bundle changed during hash lookup")
                _mark_hash_unresolved(out_dir, stem, cm, local_blake3=local_hash, dry_run=dry_run)
            except (OSError, ValueError) as e:
                log(f"HEAL cannot mark unresolved stem={stem}: {e}")
                bump("heal_sidecar_failed")
                continue
            bump("heal_unresolved")
            if job:
                job.emit("heal_unresolved", stem=stem, blake3=local_hash)
            continue

        file_info = _pick_file_for_hash(version, local_hash, cm)
        if (file_info is None or not isinstance(file_info.get("name"), str)
                or Path(file_info["name"]).suffix.lower() != weight.suffix.lower()):
            bump("heal_unresolved")
            continue

        model_id = version.get("modelId") or (cm or {}).get("ModelId")
        model: dict[str, Any] | None = None
        if model_id is not None:
            try:
                model = client.get_model(int(model_id))
                time.sleep(0.15)
            except Exception as e:
                log(f"WARN heal get_model failed id={model_id}: {e}")
        model_unavailable = model is None
        if model is None:
            model = _model_from_version_payload(version, cm)
        if model is None or not _matches_recorded_model(
                model, model_id, cm, version, file_info, client.base_url):
            bump("heal_unresolved")
            continue

        hashes = dict(file_info.get("hashes") or {})
        # The lookup matched this digest. Write the canonical local spelling.
        hashes["BLAKE3"] = local_hash
        file_info = {**file_info, "hashes": hashes}

        try:
            prepared = _prepare_cm(model, version, file_info, stem, out_dir, cm, build_cm_info,
                                   client.base_url, model_unavailable=model_unavailable)
        except Exception as e:
            log(f"HEAL cannot prepare metadata stem={stem}: {type(e).__name__}")
            bump("heal_unresolved")
            continue

        preview_missing = refreshing and find_preview_path(out_dir, stem) is None and bool(
            pick_preview_url(version.get("images") or [])
        )
        preview = _ensure_preview(
            client, version, out_dir, stem, expected=binding, dry_run=dry_run, log=log
        )
        try:
            if _repair_binding(out_dir, stem) != binding:
                raise OSError("bundle changed during metadata lookup")
            changed = _write_cm_and_swarm(
                out_dir,
                stem,
                model,
                version,
                file_info,
                build_cm_info=build_cm_info,
                base_url=client.base_url,
                preview=preview,
                dry_run=dry_run,
                write_swarm=write_swarm,
                refreshing=refreshing,
                model_unavailable=model_unavailable, cached=cm, prepared=prepared,
            )
        except Exception as e:
            log(f"HEAL sidecar write failed stem={stem} (keeping weight): {e!r}")
            bump("heal_sidecar_failed")
            continue
        if refreshing and not changed and not (preview_missing and (preview or dry_run)):
            if model_unavailable:
                bump("heal_lookup_failed")
            elif preview_missing:
                bump("heal_sidecar_failed")
            else:
                bump("heal_sidecars_fresh")
            continue
        if refreshing:
            log(
                f"HEAL refreshed sidecars stem={stem} model={model.get('id')} "
                f"ver={version.get('id')}"
                + (" (dry-run)" if dry_run else "")
            )
            bump("heal_sidecars_refreshed")
            if job:
                job.emit(
                    "heal_sidecars_refreshed",
                    stem=stem,
                    modelId=model.get("id"),
                    versionId=version.get("id"),
                    blake3=local_hash,
                    writeSwarm=write_swarm,
                    dryRun=dry_run,
                )
        else:
            log(
                f"HEAL repaired stem={stem} model={model.get('id')} ver={version.get('id')}"
                + (" (dry-run)" if dry_run else "")
            )
            bump("heal_repaired")
            if job:
                job.emit(
                    "heal_repaired",
                    stem=stem,
                    modelId=model.get("id"),
                    versionId=version.get("id"),
                    blake3=local_hash,
                    dryRun=dry_run,
                )
        time.sleep(0.1)

    if job:
        job.emit("heal_done", counts=dict(counts), dryRun=dry_run)
    return counts


def _pick_redownload_file(
    version: dict[str, Any],
    existing_cm: dict[str, Any] | None,
    out_dir: Path,
    stem: str,
) -> dict[str, Any] | None:
    """Pick a known weight file; never jpeg/zip fallbacks."""
    files = [f for f in (version.get("files") or [])
             if isinstance(f, dict) and _matches_recorded_file(version, f, existing_cm)]
    cm = existing_cm or {}
    recorded = (cm.get("Hashes") or {}).get("BLAKE3")
    if cm.get("RemoteFileId") is None and not cm.get("RemoteFileName") and recorded:
        files = [f for f in files if (remote_blake3_from_file_info(f) or "").upper() == recorded.upper()]
    # A primary or extension fallback can silently switch quantization.
    return files[0] if len(files) == 1 else None


def _disqualify_orphan(info, expected, prepared, staged, local_hash, remote_h):
    from civitmatrix.download_one import _usable_stale_receipt
    from civitmatrix.indexer import cm_file_variant, cm_install_identity, compatible_sources
    from civitmatrix.sm_sidecars import write_cm_info

    original = load_cm_info(info, strict_io=True)
    if original is None:
        raise OSError('Orphan metadata unavailable')
    # Only the exact receipt for these freshly hashed bytes can survive the
    # final rebuild. Never let a new Q8 borrow yesterday's Q4 alibi.
    accepted = None
    if (_usable_stale_receipt(original, remote_h, staged.size)
            and original['CivitMatrixAcceptance']['actualBlake3'] == local_hash.upper()
            and cm_install_identity(original) == cm_install_identity(prepared)
            and cm_file_variant(original) == cm_file_variant(prepared)
            and compatible_sources(original, prepared)):
        accepted = original['CivitMatrixAcceptance']

    # Disarm the old receipt BEFORE linking. If unlink, preview or the final
    # save fails, cleanup still sees a veto. An absent weight can retry heal.
    pending = dict(original, CivitMatrix={**(original.get('CivitMatrix') or {}), 'staleRemoteMeta': True})
    pending.pop('CivitMatrixAcceptance', None)
    saved = write_cm_info(info, pending, expected=expected)
    stamp = file_binding(info)
    if not stamp or load_cm_info(info, strict_io=True) != saved or not saved['CivitMatrix']['staleRemoteMeta']:
        raise OSError('Orphan marker changed during save')
    return stamp, accepted


def _redownload_version(
    client: Any,
    out_dir: Path,
    stem: str,
    version_id: int,
    *,
    build_cm_info: BuildCmFn,
    log: LogFn,
    dry_run: bool,
    write_swarm: bool = False,
    existing_cm: dict[str, Any] | None = None,
    expected: BundleBinding | None = None,
    allow_deletions: bool = False,
) -> str:
    """
    Re-download a version into ``stem``. Returns status:
    ``ok`` | ``gated`` | ``gone`` | ``hash_mismatch_kept`` | ``failed``.
    Never deletes an existing weight on failure.
    """
    if existing_cm is not None and not valid_cm_fields(existing_cm):
        return "failed"
    try:
        before = _repair_binding(out_dir, stem)
        if expected is not None and before != expected:
            return "failed"
        if existing_cm is None and before[2] is not None:
            # Omitting the argument doesn't make the artist disappear. Bind
            # the disk copy before we even pick a damn file to download.
            existing_cm = load_cm_info(out_dir / f"{stem}.cm-info.json", strict_io=True)
            if existing_cm is None or _repair_binding(out_dir, stem) != before:
                return "failed"
    except OSError as e:
        log(f"HEAL cannot bind stem={stem}: {e}")
        return "failed"
    existing = before[0]
    if existing is not None and not allow_deletions:
        log(f"HEAL replacement requires authorization stem={stem}")
        return "replacement_requires_authorization"

    from civitmatrix.redact import redact_secrets

    try:
        version = client.get_json(f"{client.base_url}/api/v1/model-versions/{version_id}")
    except Exception as e:
        msg = redact_secrets(str(e))
        log(f"HEAL redownload version fetch failed ver={version_id}: {msg}")
        if "404" not in msg:
            return "failed"
        try:
            if _repair_binding(out_dir, stem) != before:
                return "failed"
            _mark_remote_unavailable(
                out_dir, stem, existing_cm, model=None, version=None, file_info=None,
                build_cm_info=build_cm_info, base_url=client.base_url, reason="version_404",
                dry_run=dry_run, write_swarm=False, log=log,
            )
            return "gone"
        except (OSError, ValueError) as err:
            log(f"HEAL cannot mark unavailable stem={stem}: {err}")
            return "failed"

    if not isinstance(version, dict) or str(version.get("id")) != str(version_id):
        return "failed"
    file_info = _pick_redownload_file(version, existing_cm, out_dir, stem)
    if file_info is None:
        return "failed"

    # An ID match does not make the release-primary endpoint address this file.
    # Missing per-file URLs must preserve the existing variant, even if the API
    # also omits its hash and verification would otherwise be skipped.
    download_url = file_info.get("downloadUrl")
    if not isinstance(download_url, str) or not download_url.strip():
        log(f"HEAL exact file download URL unavailable stem={stem}; preserving local")
        return "failed"
    ext = weight_suffix_from_name(file_info["name"])
    if existing is not None and (existing.suffix.lower() != ext or before[1] is None):
        return "failed"
    weight_path = existing or out_dir / f"{stem}{ext}"
    if dry_run:
        return "ok"

    try:
        # A private same-volume stage owns its .partial too. Never resume or
        # unlink some other writer's leftovers, even when verification throws.
        with tempfile.TemporaryDirectory(dir=weight_path.parent, prefix=".heal-new-") as tmp:
            staging = Path(tmp) / "weight.heal-new"
            # Version lookup can outlive the bundle. A local stat failure
            # isn't a damn CDN 404 or access gate, so keep it outside the try below.
            if _repair_binding(out_dir, stem) != before:
                return "failed"
            try:
                client.download(download_url, staging, resume=False)
            except PermissionError as e:
                log(f"HEAL redownload gated stem={stem}: {redact_secrets(str(e))}")
                return "gated"
            except FileNotFoundError as e:
                log(f"HEAL redownload gone stem={stem}: {redact_secrets(str(e))}")
                if _repair_binding(out_dir, stem) != before:
                    return "failed"
                _mark_remote_unavailable(
                    out_dir, stem, existing_cm, model=None, version=None, file_info=None,
                    build_cm_info=build_cm_info, base_url=client.base_url, reason="download_404",
                    dry_run=False, write_swarm=False, log=log,
                )
                return "gone"

            staged = file_binding(staging)
            if not staged or not staged.size:
                return "failed"
            remote_h = remote_blake3_from_file_info(file_info)
            status, local_hash, reason = verify_weight_blake3(staging, remote_h, skip=False)
            if not local_hash or not remote_h or not re.fullmatch(r"[0-9a-fA-F]{64}", remote_h):
                log(f"HEAL cannot verify stem={stem}: {reason}")
                return "failed"
            mismatch = status == "fail" and reason == "mismatch" and existing is None
            if mismatch:
                # Only an absent weight gets the legacy stale-CDN marker. Zero
                # bytes on disk is still a file, not permission to overwrite it.
                size_kb = file_info.get("sizeKB")
                if size_kb is not None:
                    size = int(float(size_kb) * 1024)
                    if size <= 0 or abs(staged.size - size) > max(4096, size * 0.01):
                        return "failed"
            elif status != "ok" or local_hash.upper() != remote_h.upper():
                return "failed"

            model_id = version.get("modelId")
            try:
                model = client.get_model(int(model_id)) if model_id is not None else None
            except Exception:
                model = None
            model_unavailable = model is None
            if model is None:
                model = _model_from_version_payload(version, existing_cm)
            local_file = {**file_info, 'hashes': {**file_info['hashes'], 'BLAKE3': local_hash}}
            if model is None or not _matches_recorded_model(
                    model, model_id, existing_cm, version, local_file, client.base_url):
                return "failed"

            prepared = _prepare_cm(model, version, local_file, stem, out_dir, existing_cm,
                                   build_cm_info, client.base_url, model_unavailable=model_unavailable)
            if file_binding(staging) != staged or _repair_binding(out_dir, stem) != before:
                log(f"HEAL bundle changed during repair stem={stem}")
                return "failed"
            accepted = None
            if mismatch and before[2] is not None:
                stamp, accepted = _disqualify_orphan(out_dir / f'{stem}.cm-info.json', before[2], prepared,
                                                      staged, local_hash, remote_h)
                before = (None, None, stamp)
                if file_binding(staging) != staged or _repair_binding(out_dir, stem) != before:
                    return "failed"
            if existing is None:
                # A second exists() check still races. Link creates the name or
                # fails; no replace fallback on filesystems without hard links.
                weight_path.hardlink_to(staging)
                staging.unlink()
            else:
                staging.replace(weight_path)
    except Exception as e:
        log(f"HEAL redownload failed stem={stem}: {redact_secrets(str(e))}")
        return "failed"

    try:
        # Linking/renaming can change ctime. Bind the published inode again
        # across preview I/O before attaching a receipt to the damn thing.
        published = file_binding(weight_path)
        if not published or published[:4] != staged[:4]:
            return "failed"
        binding = (weight_path, published, before[2])
        preview = _ensure_preview(client, version, out_dir, stem, expected=binding, dry_run=False, log=log)
        # A hardlink changes ctime, so even matching stats can't vouch for
        # the published bytes. Rehash before restoring any acceptance.
        if accepted is not None:
            if _repair_binding(out_dir, stem) != binding or file_blake3_hex(weight_path).upper() != local_hash.upper():
                return "failed"
        if _repair_binding(out_dir, stem) != binding:
            return "failed"
        if mismatch:
            if preview is not None:
                prepared['ThumbnailImageUrl'] = str(preview)
            _mark_hash_mismatch_kept(
                out_dir, stem, existing_cm, model=model, version=version, file_info=file_info,
                build_cm_info=build_cm_info, base_url=client.base_url, local_blake3=local_hash,
                published_blake3=remote_h, dry_run=False, write_swarm=write_swarm, log=log, prepared=prepared,
                accepted=accepted, expected_info=before[2],
            )
            return "hash_mismatch_kept"
        _write_cm_and_swarm(
            out_dir,
            stem,
            model,
            version,
            file_info,
            build_cm_info=build_cm_info,
            base_url=client.base_url,
            preview=preview,
            dry_run=False,
            write_swarm=write_swarm, cached=existing_cm, prepared=prepared,
        )
    except Exception as e:
        # Never delete a published payload because its sidecar write failed.
        log(f"HEAL sidecar write failed stem={stem} (keeping weight): {e!r}")
        return "failed"
    return "ok"
