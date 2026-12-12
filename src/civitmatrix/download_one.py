from __future__ import annotations

import json
import hashlib
import re
import stat
import functools
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from civitmatrix.client import CivitClient
from civitmatrix.disk_guard import (
    below_floor,
    disk_status,
    file_size_bytes,
    format_bytes,
)
from civitmatrix.indexer import (
    FileBinding,
    LocalInstallIdentities,
    file_binding,
    weight_path_for_stem,
    cm_file_variant,
    cm_install_identity,
    cm_source_record,
    compatible_sources,
    load_local_install_identities,
    matching_versions,
    positive_id,
    pick_matching_version,
    pick_primary_file,
    stem_bundle,
    unique_stem,
    update_only_skip_reason,
    is_indexed_weight_name,
    valid_cm_fields,
    version_inventory,
    weight_suffix_from_name,
)
from civitmatrix.job_state import JobState
from civitmatrix.logging_io import RunLogger, utc_now
from civitmatrix.preview_media import PREVIEW_SUFFIXES, finalize_preview_file, pick_preview_url
from civitmatrix.sm_sidecars import (
    build_cm_info, build_swarm_json, cm_remote_fields, sort_hints_from_tags, write_cm_info, write_sidecar_json,
)
from civitmatrix.verify_blake3 import (
    remote_blake3_from_file_info,
    verify_weight_blake3,
    file_identity_matches_hash_lookup,
)
from civitmatrix.version_prune import cleanup_conflict, collapse_stem_collisions, prune_old_versions

_index_lock = threading.Lock()
_STALE_RECEIPT_TTL_SECONDS = 24 * 60 * 60

# Serialize one model's installs without treating an in-flight reservation as
# an installed file. Different models can still download concurrently.
_model_locks_guard = threading.Lock()
_model_locks: dict[tuple[str, str], tuple[threading.RLock, int]] = {}


def _serialize_model_install(fn):
    @functools.wraps(fn)
    def serialized(client, model, out_dir, *args, **kwargs):
        key = (str(out_dir.resolve()), str(model.get("id")))
        with _model_locks_guard:
            lock, users = _model_locks.get(key, (threading.RLock(), 0))
            _model_locks[key] = (lock, users + 1)
        try:
            with lock:
                return fn(client, model, out_dir, *args, **kwargs)
        finally:
            with _model_locks_guard:
                _, users = _model_locks[key]
                if users == 1:
                    del _model_locks[key]
                else:
                    _model_locks[key] = (lock, users - 1)
    return serialized


def _resolve_versions(
    model: dict[str, Any],
    version_ids: list[Any] | None,
    *,
    base_model: str,
    match_base_version: bool,
    file_format: str | None = None,
) -> list[dict[str, Any]]:
    eligible = matching_versions(model, base_model if match_base_version else None, file_format)
    by_id = {int(v['id']): v for v in eligible}
    latest = next(iter(by_id), None)
    picks = {}
    for spec in ['latest'] if version_ids is None else version_ids:
        vid = latest if spec in ('latest', 'Latest') else positive_id(spec)
        if vid in by_id:
            picks[vid] = by_id[vid]
    return list(picks.values())


def _model_fields(model: dict[str, Any], version: dict[str, Any] | None = None) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "modelId": model.get("id"),
        "modelName": model.get("name"),
    }
    if version is not None:
        fields["versionId"] = version.get("id")
        fields["baseModel"] = version.get("baseModel")
    return fields


def _remote_validator(client, url):
    """Bounded, credential-safe HEAD probe; only strong validators are usable."""
    try:
        resolved = client._download_url(url)
        if not isinstance(resolved, str):
            resolved = url
        timeout = client.timeout if isinstance(client.timeout, (int, float)) else 10
        with client.download_session.head(resolved, timeout=min(timeout, 10),
                allow_redirects=True, headers={'Accept-Encoding': 'identity'}) as response:
            if response.status_code != 200:
                return None
            etag = response.headers.get('ETag')
            size = response.headers.get('Content-Length')
            if (not isinstance(etag, str) or len(etag) < 2 or not etag.startswith('"')
                    or not etag.endswith('"') or not isinstance(size, str) or not size.isdigit()):
                return None
            return {'etag': etag, 'size': int(size)}
    except Exception:
        return None


def _acceptance_receipt(identity, advertised, actual, variant=''):
    return {'schema': 1, 'identity': list(identity),
            **({'variant': variant} if variant else {}),
            'advertisedBlake3': str(advertised).upper(),
            'actualBlake3': str(actual).upper(), 'verifiedAt': time.time()}


def _full_digest(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None


def _usable_stale_receipt(data, advertised, weight_size):
    receipt = data.get('CivitMatrixAcceptance')
    if (not isinstance(receipt, dict) or cleanup_conflict(data, weight_size=weight_size)
            or receipt['advertisedBlake3'] != str(advertised).upper()):
        return False
    # Without an observable validator, an immediate silent remote change
    # is impossible to detect. Bound stale-API trust to 24h; expiry forces
    # a fresh download and full payload verification.
    return (receipt.get('remoteValidator') is not None
            or time.time() - receipt['verifiedAt'] < _STALE_RECEIPT_TTL_SECONDS)


def _existing_verified_bundle(out_dir, row, identity, advertised, *, verify_bytes=True, selected=None,
                              fresh_receipt=None):
    """Validate only the selected bundle, never every weight in the library."""
    try:
        path = row['path']
        data = json.loads(path.read_text(encoding='utf-8'))
        if cm_install_identity(data) != identity:
            return None
        if selected is not None and (cm_file_variant(data) != cm_file_variant(selected)
                                     or not compatible_sources(data, selected)):
            return None
        actual = (data.get('Hashes') or {}).get('BLAKE3')
        if not _full_digest(actual) or not _full_digest(advertised):
            return None
        actual = str(actual).upper()
        receipt = data.get('CivitMatrixAcceptance')
        weight = weight_path_for_stem(out_dir, row['stem'])
        if (weight is None or weight.is_symlink() or path.is_symlink()
                or weight.suffix.lower() != identity[-1] or weight.stat().st_size <= 0):
            return None
        bundle = stem_bundle(weight.parent, weight.stem)
        if weight not in bundle or path not in bundle:
            return None
        # A matching ETag can't make nine local bytes into 101 remote bytes.
        # Bind the validator to the very same file we'll rehash and recheck.
        stale = actual != str(advertised).upper()
        if stale:
            if not _usable_stale_receipt(data, advertised, bundle[weight].size):
                return None
        elif (fresh_receipt is None and isinstance(receipt, dict) and 'remoteValidator' in receipt
              and cleanup_conflict(data, weight_size=bundle[weight].size)):
            return None
        if not verify_bytes and actual == str(advertised).upper():
            return data, actual
        status, digest, _ = verify_weight_blake3(weight, actual)
        if (status != 'ok' or json.loads(path.read_text()) != data
                or stem_bundle(weight.parent, weight.stem) != bundle):
            return None
        return data, digest
    except (OSError, ValueError, TypeError):
        return None


def _verified_source_candidate(out_dir, row, key, hashes, *, selected=None):
    """Fresh dual-digest proof, not an anonymous acceptance receipt."""
    from civitmatrix.hash_blake3 import file_blake3_hex

    try:
        if not isinstance(hashes, dict) or any(
                not isinstance(hashes.get(k), str) or not re.fullmatch(r'[a-fA-F0-9]{64}', hashes[k])
                for k in ('SHA256', 'BLAKE3')):
            return False
        info = row['path']
        weight = weight_path_for_stem(out_dir, row['stem'])
        if weight is None:
            return False
        bundle = stem_bundle(weight.parent, weight.stem)
        if weight not in bundle or info not in bundle:
            return False
        # Refuse hardlinks and symlinked parents too. Alias goblin: nice fucking try.
        for path in (info, weight):
            if path.resolve() != path.absolute() or not path.is_relative_to(out_dir):
                return False
            binding = path.lstat()
            if not stat.S_ISREG(binding.st_mode) or binding.st_nlink != 1:
                return False
        weight_before, info_before = weight.stat(), info.stat()
        data = json.loads(info.read_text(encoding='utf-8'))
        if (cm_source_record(data) != key or data.get('AuthorUsername') is not None
                or (selected is not None and not compatible_sources(data, selected))
                or weight_before.st_size <= 0 or weight.suffix.lower() != Path(key[3]).suffix.lower()):
            return False
        b3 = file_blake3_hex(weight)
        with weight.open('rb') as stream:
            sha = hashlib.file_digest(stream, 'sha256').hexdigest()
        return (b3.upper() == hashes['BLAKE3'].upper()
                and sha.upper() == hashes['SHA256'].upper()
                and stem_bundle(weight.parent, weight.stem) == bundle
                and weight.stat() == weight_before and info.stat() == info_before
                and weight.lstat() == weight_before and info.lstat() == info_before
                and all(path.resolve() == path.absolute() and path.stat().st_nlink == 1
                        for path in (weight, info)))
    except (OSError, ValueError, TypeError, KeyError):
        return False


def maybe_prune_old_versions(
    *,
    enabled: bool,
    dry_run: bool,
    out_dir: Path,
    model: dict[str, Any],
    version: dict[str, Any],
    version_id: int,
    local_blake3: set[str],
    local_versions: set[int],
    local_stems: set[str],
    logger: RunLogger,
    job: JobState | None,
    keep_stem: str = "",
    allow_deletions: bool = False,
    local_install_identities: LocalInstallIdentities | dict[tuple[Any, ...], Any] | None = None,
    library_cleanup: bool = True,
    selected: dict | None = None,
) -> int:
    if dry_run or not library_cleanup:
        return 0
    mid = model.get("id")
    if mid is None:
        return 0
    try:
        model_id = int(mid)
    except (TypeError, ValueError):
        return 0
    # A verified survivor is mandatory even when callers request cleanup.
    try:
        info = out_dir / f'{keep_stem}.cm-info.json'
        data = json.loads(info.read_text(encoding='utf-8'))
        survivor_identity = cm_install_identity(data)
        digest = (data.get('Hashes') or {}).get('BLAKE3')
        if not keep_stem or survivor_identity is None or survivor_identity[:2] != (model_id, version_id):
            return 0
        # A hash hit doesn't refresh the sidecar. Don't let last week's copy
        # overrule a warning from today's listing.
        if any(incoming and incoming != data.get(key) for key, incoming in (
                ('ModelName', model.get('name')),
                ('ModelDescription', model.get('description')),
                ('VersionDescription', version.get('description')),
                ('VersionName', version.get('name')))):
            return 0
    except (OSError, ValueError, TypeError):
        return 0
    indexed = (local_install_identities if isinstance(local_install_identities, LocalInstallIdentities)
               else load_local_install_identities(out_dir))
    # Metadata-only opportunity filter: no second weight means no cleanup scan.
    with _index_lock:
        others = [row for ident, rows in indexed.records.items()
                  if ident[0] == model_id and ident[2:5] == survivor_identity[2:5]
                  for row in rows if row['stem'] != keep_stem]
    if not others or not _existing_verified_bundle(
            out_dir, {'path': info, 'stem': keep_stem}, survivor_identity, digest, selected=selected):
        return 0
    n = 0
    if enabled:
        pruned = prune_old_versions(
            out_dir,
            model_id,
            version_id,
            local_blake3=local_blake3,
            local_versions=local_versions,
            local_stems=local_stems,
            index_lock=_index_lock,
            allow_delete=True,
            base_model=version.get("baseModel"),
            keep_stem=keep_stem or None, selected=selected,
        )
        for cand in pruned:
            logger.log(
                f"PRUNE old version model={model_id} ver={cand.get('versionId')} "
                f"stem={cand.get('stem')} keep={version_id}"
            )
            if job:
                job.emit(
                    "prune_old_version",
                    localStem=cand.get("stem"),
                    oldVersionId=cand.get("versionId"),
                    keepVersionId=version_id,
                    **_model_fields(model, version),
                )
                job.bump("pruned")
        n += len(pruned)
        if pruned and local_install_identities is not None:
            remaining = load_local_install_identities(out_dir)
            with _index_lock:
                for identity in list(local_install_identities):
                    if identity[0] == model_id and identity not in remaining:
                        del local_install_identities[identity]
    collapsed = collapse_stem_collisions(
        out_dir,
        model_id,
        local_blake3=local_blake3,
        local_versions=local_versions,
        local_stems=local_stems,
        index_lock=_index_lock,
        keep_stem=keep_stem or None, selected=selected,
        allow_delete=True,
    )
    for cand in collapsed:
        logger.log(
            f"PRUNE duplicate stem model={model_id} ver={cand.get('versionId')} "
            f"stem={cand.get('stem')} keep={cand.get('keepStem')}"
        )
        if job:
            job.emit(
                "prune_duplicate_stem",
                localStem=cand.get("stem"),
                keepStem=cand.get("keepStem"),
                oldVersionId=cand.get("versionId"),
                keepVersionId=version_id,
                **_model_fields(model, version),
            )
            job.bump("pruned")
        n += 1
    if n and isinstance(local_install_identities, LocalInstallIdentities):
        remaining = load_local_install_identities(out_dir)
        with _index_lock:
            # The scan can predate another model's completion. Same-model
            # installs are serialized; replace only this model's snapshot.
            for identity in list(local_install_identities):
                if identity[0] == model_id:
                    del local_install_identities[identity]
            for identity in list(local_install_identities.records):
                if identity[0] == model_id:
                    del local_install_identities.records[identity]
            for key in list(local_install_identities.source_records):
                if key[0] == model_id:
                    del local_install_identities.source_records[key]
            for key, rows in remaining.source_records.items():
                if key[0] == model_id:
                    local_install_identities.source_records[key] = rows
            for identity, digests in remaining.items():
                if identity[0] == model_id:
                    local_install_identities[identity] = digests
                    local_install_identities.records[identity] = remaining.records[identity]
    return n


def _finish_new_link(staged: Path, dest: Path, expected: FileBinding, *, provisional: bool) -> FileBinding:
    """Finish or unwind an exclusive hardlink we just created."""
    def snapshot(path: Path) -> tuple[FileBinding, int]:
        # Link/unlink changes ctime, not size or mtime. Between those two
        # syscalls even ctime must match; a filename alone proves damn little.
        st = path.lstat()
        binding = FileBinding(st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        if not stat.S_ISREG(st.st_mode) or binding[:4] != expected[:4]:
            raise OSError(f"File changed during publication: {path}")
        return binding, st.st_nlink

    linked = None
    try:
        linked = snapshot(dest)
        if linked[1] != 2 or snapshot(staged) != linked:
            raise OSError(f"Link changed during publication: {dest}")
        staged.unlink()
        current = file_binding(dest)
        if not current or current[:4] != expected[:4]:
            raise OSError(f"File changed during publication: {dest}")
        return current
    except OSError:
        try:
            # A swapped stage leaves one link. If our first stat blew up,
            # only the full pair can vouch for us, not some stranger's alias.
            candidate = linked if linked and linked[1] == 1 else snapshot(dest)
            pair = (candidate[1] == 2 and (linked is None or candidate == linked)
                    and candidate == snapshot(staged))
            if provisional:
                single = linked is not None and candidate[1] == 1
                if (single or pair) and snapshot(dest) == candidate:
                    dest.unlink()
            elif pair and snapshot(dest) == candidate == snapshot(staged):
                # Keep the verified payload, not a second damn name for it.
                staged.unlink()
        except OSError:
            pass  # Changed or inaccessible: preserve it and the original error.
        raise


@_serialize_model_install
def process_one(
    client: CivitClient,
    model: dict[str, Any],
    out_dir: Path,
    local_blake3: set[str],
    local_versions: set[int],
    local_stems: set[str],
    logger: RunLogger,
    *,
    base_model: str,
    match_base_version: bool,
    dry_run: bool,
    job: JobState | None = None,
    resume: bool = True,
    skip_verify: bool = False,
    disk_floor_bytes: int = 0,
    keep_old_versions: bool = False,
    library_cleanup: bool = True,
    force_version: dict[str, Any] | None = None,
    explicit_pick: bool | None = None,
    file_format: str | None = None,
    write_swarm: bool = False,
    update_only: bool = False,
    local_max_versions: dict[Any, int] | None = None,
    allow_deletions: bool = False,
    local_install_identities: LocalInstallIdentities | dict[tuple[Any, ...], Any] | None = None,
) -> str:
    if explicit_pick is None:
        explicit_pick = force_version is not None
    if version_inventory(model) is None:
        logger.fail_with_event(job, model, 'invalid_version_inventory', retryable=True,
                               version=force_version, **_model_fields(model, force_version))
        return 'error'
    version = pick_matching_version(
        model if force_version is None else {'id': model.get('id'), 'modelVersions': [force_version]},
        base_model, match_base_version=match_base_version, file_format=file_format,
    )
    if not version:
        logger.fail_with_event(
            job,
            model,
            "requested_version_ineligible" if explicit_pick else "no_matching_base_version",
            retryable=explicit_pick,
            version=force_version,
            extra={"wantedBaseModel": base_model},
            **_model_fields(model, force_version),
        )
        return "no_match"

    file_info = pick_primary_file(version, file_format, model_id=positive_id(model.get('id')))
    if not file_info:
        logger.fail_with_event(
            job,
            model,
            "requested_file_unavailable" if explicit_pick else "no_files",
            retryable=explicit_pick,
            version=version,
            **_model_fields(model, version),
        )
        return "no_files"

    remote_name = file_info['name']
    blake3 = (file_info.get("hashes") or {}).get("BLAKE3")
    advertised_blake3 = blake3
    # A filename isn't a payload identity. Without a full digest check,
    # yesterday's prefix and today's tail could pass as one happy download.
    resume = resume and not skip_verify and _full_digest(blake3)
    version_id = int(version["id"])
    skip_reason: str | None = None
    stem = ""
    candidate = cm_remote_fields(model, version, file_info, client.base_url)
    identity = cm_install_identity(candidate)
    source_key = cm_source_record(candidate)
    installed = (local_install_identities if isinstance(local_install_identities, LocalInstallIdentities)
                 else load_local_install_identities(out_dir))
    publisher_recovered = False
    publisher_cache_present = False
    if identity is None and not skip_verify:
        from civitmatrix.sm_sidecars import preserve_cached_publisher

        with _index_lock:
            sources = [row['data'] for rows in installed.records.values() for row in rows]
        publisher_cache_present = any(
            cm_install_identity({**candidate, 'AuthorUsername': data.get('AuthorUsername')})
            == cm_install_identity(data) for data in sources)
        recovered = preserve_cached_publisher(candidate, sources)
        recovered_identity = cm_install_identity(recovered)
        if recovered_identity is not None:
            with _index_lock:
                rows = list(installed.records.get(recovered_identity, []))
            for row in rows:
                digest = (row['data'].get('Hashes') or {}).get('BLAKE3')
                verified = _existing_verified_bundle(out_dir, row, recovered_identity, digest, selected=recovered)
                if verified is not None and not cleanup_conflict(verified[0]):
                    identity = recovered_identity
                    publisher_recovered = True
                    model = {**model, 'creator': {**(model.get('creator') or {}),
                                                 'username': recovered['AuthorUsername']}}
                    break

    def cleanup_survivor(keep_stem):
        if not skip_verify and library_cleanup and not dry_run:
            maybe_prune_old_versions(
                enabled=not keep_old_versions, dry_run=False, out_dir=out_dir,
                model=model, version=version, version_id=version_id, selected=candidate,
                local_blake3=local_blake3, local_versions=local_versions,
                local_stems=local_stems, logger=logger, job=job,
                keep_stem=keep_stem, allow_deletions=allow_deletions,
                library_cleanup=library_cleanup, local_install_identities=installed)

    mid_raw = model.get("id")
    try:
        model_id_int: int | None = int(mid_raw) if mid_raw is not None else None
    except (TypeError, ValueError):
        model_id_int = None

    if update_only:
        max_map = local_max_versions if local_max_versions is not None else {}
        uo_skip = update_only_skip_reason(model_id_int, version_id, max_map,
                                         base_model=version.get("baseModel"))
        if uo_skip:
            if job:
                fields = dict(_model_fields(model, version))
                if uo_skip == "skip_uptodate" and model_id_int is not None:
                    fields["localVersionId"] = max_map.get((model_id_int, version.get("baseModel")))
                job.emit(uo_skip, **fields)
            return uo_skip

    existing_row = None
    if (identity is None and not skip_verify and not publisher_cache_present
            and source_key is not None and candidate.get('AuthorUsername') is None):
        with _index_lock:
            source_rows = list(installed.source_records.get(source_key, []))
        # Any named/malformed publisher blocks anonymous fallback, including an
        # ambiguous cache. We don't fix author roulette by hiding the damn wheel.
        if source_rows and all(row['data'].get('AuthorUsername') is None for row in source_rows):
            for row in source_rows:
                if _verified_source_candidate(out_dir, row, source_key, file_info.get('hashes'), selected=candidate):
                    if job:
                        job.emit('skip_source', **_model_fields(model, version))
                    return 'skip_source'
    if identity is not None and not skip_verify:
        for row in installed.records.get(identity, []):
            actual = str((row['data'].get('Hashes') or {}).get('BLAKE3') or '').upper()
            proof = row['data'].get('CivitMatrixAcceptance') or {}
            validator = proof.get('remoteValidator') if isinstance(proof, dict) else None
            if validator is not None and validator != _remote_validator(client, file_info.get('downloadUrl')):
                continue
            # Normal advertised-hash skips retain their cheap metadata path.
            # Stale acceptance receipts always rehash the selected payload.
            if _existing_verified_bundle(out_dir, row, identity, blake3, selected=candidate,
                                         verify_bytes=publisher_recovered or actual != str(blake3).upper()):
                existing_row = row
                skip_reason = 'skip_hash'
                break
    with _index_lock:
        if not skip_reason:
            preferred = Path(remote_name).stem
            stem = unique_stem(preferred, version_id, local_stems)
            # The startup index reserves weights and CM, not orphan previews
            # or Swarm. Those files get a vote too, even dangling links.
            occupied = local_stems.copy() if dry_run else local_stems
            while any(os.path.lexists(out_dir / f"{stem}{suffix}")
                      for suffix in (*PREVIEW_SUFFIXES, ".swarm.json")):
                occupied.add(stem.lower())
                stem = unique_stem(preferred, version_id, occupied)
            if not dry_run:
                local_stems.add(stem.lower())

    if skip_reason and existing_row is not None:
        cleanup_survivor(existing_row['stem'])
        if job:
            fields = dict(_model_fields(model, version))
            if skip_reason == "skip_hash" and blake3:
                fields["blake3"] = blake3
            job.emit(skip_reason, **fields)
        return skip_reason

    # The version endpoint selects the release primary, which can differ from
    # our preferred SafeTensor or an explicitly identified file variant.
    download_url = file_info.get("downloadUrl")
    if not isinstance(download_url, str) or not download_url.strip():
        if not dry_run:
            _release_reservation(
                local_blake3, local_versions, local_stems, blake3, version_id, stem
            )
        logger.fail_with_event(
            job, model, "missing_file_download_url", retryable=explicit_pick,
            version=version, **_model_fields(model, version),
        )
        return "no_files"

    ext = weight_suffix_from_name(str(remote_name))
    weight_path = out_dir / f"{stem}{ext}"
    info_path = out_dir / f"{stem}.cm-info.json"
    preview_path: Path | None = None

    preview_url = pick_preview_url(version.get("images") or [])

    tags = [
        t if isinstance(t, str) else t.get("name") for t in (model.get("tags") or [])
    ]

    if dry_run:
        logger.log(
            f"DRY-RUN would download model={model['id']} ver={version_id} -> {weight_path.name}"
        )
        if job:
            job.emit(
                "dry_run",
                localStem=stem,
                remoteFileName=remote_name,
                **_model_fields(model, version),
            )
        return "dry_run"

    # Mid-run disk floor
    if disk_floor_bytes > 0 and below_floor(out_dir, disk_floor_bytes):
        st = disk_status(out_dir)
        if job:
            job.emit(
                "disk_full",
                free=st["free"],
                floor=disk_floor_bytes,
                path=str(out_dir),
                **_model_fields(model, version),
            )
            job.set_meta(diskFree=st["free"])
        logger.fail_with_event(
            job,
            model,
            "disk_full",
            retryable=True,
            version=version,
            extra={"free": st["free"], "floor": disk_floor_bytes},
            event_name="fail",
            **_model_fields(model, version),
        )
        _release_reservation(
            local_blake3, local_versions, local_stems, blake3, version_id, stem
        )
        return "disk_full"

    need = file_size_bytes(file_info)
    if need is not None:
        free = disk_status(out_dir)["free"]
        if need > free and (disk_floor_bytes <= 0 or free >= disk_floor_bytes):
            if job:
                job.emit(
                    "disk_warn",
                    free=free,
                    estimate=need,
                    floor=disk_floor_bytes,
                    **_model_fields(model, version),
                )
            logger.log(
                f"WARN disk: need ~{format_bytes(need)} free={format_bytes(free)} "
                f"for model={model['id']}"
            )

    staged_weight = weight_path.with_suffix(ext + ".partial")
    download_binding = None
    weight_committed = False
    bundle_committed = False
    # Only paths published by *this* reservation can transition from
    # absent to owned. A fresh stat at save time isn't proof of ownership.
    expected: dict[Path, FileBinding | None] = {
        out_dir / f"{stem}{suffix}": None
        for suffix in (ext, *PREVIEW_SUFFIXES, ".cm-info.json", ".swarm.json")
    }
    try:
        logger.log(f"DOWNLOAD model={model['id']} ver={version_id} -> {weight_path.name}")
        if job:
            job.emit(
                "download_start",
                localStem=stem,
                remoteFileName=remote_name,
                resume=resume,
                **_model_fields(model, version),
            )

        def _dl_event(event: str, fields: dict[str, Any]) -> None:
            if event == "download_resume":
                logger.log(
                    f"RESUME model={model['id']} ver={version_id} "
                    f"offset={fields.get('offset')} -> {weight_path.name}"
                )
            if event == "download_progress" and job:
                job.update_current_progress(
                    bytes_done=fields.get("bytes"),
                    total=fields.get("total"),
                    pct=fields.get("pct"),
                )
            if job:
                # Merge model fields first so progress keys win; avoid duplicate kwargs.
                job.emit(
                    event,
                    **{
                        **_model_fields(model, version),
                        **fields,
                        "localStem": stem,
                    },
                )

        stem_key = os.path.normcase(stem)

        def check_bundle():
            # The index folds suffixes: a late .GGUF can steal our damn CM.
            # Check names only at bundle boundaries, never in the chunk loop.
            with os.scandir(out_dir) as entries:
                for entry in entries:
                    if os.path.normcase(entry.name.rpartition(".")[0]) != stem_key:
                        continue
                    if is_indexed_weight_name(entry.name) and Path(entry.path) != weight_path:
                        raise OSError(f"Ambiguous weight stem: {stem}")
            for path, binding in expected.items():
                if file_binding(path) != binding:
                    raise OSError(f"Install target changed: {path}")

        def publish(staged: Path, dest: Path, binding: FileBinding | None = None, *, provisional=True):
            nonlocal download_binding
            if binding is None:
                binding = file_binding(staged)
            if not binding:
                raise OSError(f"Missing staged file: {staged}")
            check_bundle()
            if file_binding(staged) != binding:
                raise OSError(f"Staged file changed: {staged}")
            # No rollback authority until *our* exclusive link succeeds.
            dest.hardlink_to(staged)
            if not provisional:
                # A swapped destination can leave the stage as the only verified
                # copy. Retire the pre-link cleanup receipt even on coarse clocks.
                download_binding = None
            expected[dest] = _finish_new_link(staged, dest, binding, provisional=provisional)
            return expected[dest]

        def download_weight(can_resume: bool):
            check_bundle()
            before = file_binding(staged_weight)
            transferred = client.download(download_url, staged_weight, resume=can_resume,
                                          on_event=_dl_event, stage_only=True)
            binding = file_binding(staged_weight)
            # A legacy writer can create a new stage, but resuming an old
            # one requires a receipt for the bytes it actually finished.
            require_match = before is not None or isinstance(transferred, FileBinding)
            if binding is None or (require_match and transferred != binding):
                raise OSError("Downloaded partial changed before verification")
            if not binding.size:
                if file_binding(staged_weight) == binding:
                    staged_weight.unlink()
                raise ValueError("Empty downloaded weight")
            return binding

        def discard_failed_weight():
            # A verification failure condemns these bytes, not whoever
            # happens to own the name after a slow lookup or log call.
            if file_binding(staged_weight) != download_binding:
                raise OSError("Downloaded weight changed during verification")
            staged_weight.unlink()

        remote_before = _remote_validator(client, download_url) if identity is not None else None
        download_binding = download_weight(resume)

        remote_b3 = remote_blake3_from_file_info(file_info) or blake3
        v_status, local_hash, v_reason = verify_weight_blake3(
            staged_weight, remote_b3, skip=skip_verify
        )

        # CivitAI sometimes publishes stale BLAKE3/SHA256 while CDN serves the
        # current file; by-hash(local) still resolves to this versionId.
        stale_meta_ok = False
        if v_status not in ("ok", "skipped") and local_hash and not skip_verify:
            try:
                by_hash = client.get_version_by_hash(local_hash)
            except Exception:
                by_hash = None
            if _full_digest(advertised_blake3) and file_identity_matches_hash_lookup(
                    by_hash, identity, local_hash, variant=cm_file_variant(candidate)):
                stale_meta_ok = True
                v_status = "ok"
                v_reason = "stale_remote_meta"
                blake3 = str(local_hash).upper()
                hashes = dict(file_info.get("hashes") or {})
                hashes["BLAKE3"] = blake3
                file_info = {**file_info, "hashes": hashes}

        if v_status not in ("ok", "skipped") and not skip_verify:
            logger.log(
                f"VERIFY FAIL model={model['id']} ver={version_id} "
                f"stem={stem} reason={v_reason} — retrying download once"
            )
            if job:
                job.emit(
                    "verify_retry",
                    localStem=stem,
                    reason=v_reason,
                    localBlake3=local_hash,
                    remoteBlake3=blake3,
                    **_model_fields(model, version),
                )
            discard_failed_weight()
            download_binding = download_weight(False)
            v_status, local_hash, v_reason = verify_weight_blake3(
                staged_weight, remote_b3, skip=False
            )

        if v_status == "ok":
            publish(staged_weight, weight_path, download_binding, provisional=False)
            weight_committed = True
            if stale_meta_ok:
                logger.log(
                    f"VERIFY OK (stale API hash) model={model['id']} ver={version_id} "
                    f"stem={stem} local={local_hash}"
                )
                check_bundle()
                if job:
                    job.emit(
                        "verify_ok_stale_meta",
                        localStem=stem,
                        reason="stale_remote_meta",
                        localBlake3=local_hash,
                        remoteBlake3=advertised_blake3,
                        **_model_fields(model, version),
                    )
            elif job:
                job.emit(
                    "verify_ok",
                    localStem=stem,
                    blake3=local_hash,
                    **_model_fields(model, version),
                )
        elif v_status == "skipped":
            # CM's BLAKE3 is skip authority on the next scan. An unverified
            # advertisement isn't a receipt for the bytes we just installed.
            blake3 = None
            file_info = {**file_info, "hashes": {**(file_info.get("hashes") or {}), "BLAKE3": None}}
            if job:
                job.emit(
                    "verify_skipped",
                    localStem=stem,
                    reason=v_reason,
                    **_model_fields(model, version),
                )
        else:
            logger.log(
                f"VERIFY FAIL model={model['id']} ver={version_id} "
                f"stem={stem} reason={v_reason} local={local_hash}"
            )
            discard_failed_weight()
            logger.fail_with_event(
                job,
                model,
                "verify_fail",
                retryable=True,
                version=version,
                extra={
                    "detail": v_reason,
                    "localBlake3": local_hash,
                    "remoteBlake3": blake3,
                    "localStem": stem,
                },
                event_name="verify_fail",
                localStem=stem,
                localBlake3=local_hash,
                remoteBlake3=blake3,
                **_model_fields(model, version),
            )
            return "verify_fail"

        check_bundle()
        remote_after = _remote_validator(client, download_url) if stale_meta_ok else None
        receipt = (_acceptance_receipt(identity, advertised_blake3, local_hash, cm_file_variant(candidate))
                   if stale_meta_ok and identity is not None else None)
        if (receipt is not None and remote_before is not None and remote_after is not None
                and remote_after == remote_before
                and remote_after['size'] == weight_path.stat().st_size):
            receipt['remoteValidator'] = remote_after

        # A successful retry must not commit an identical new clone. Establish
        # the acceptance binding on the rehashed existing complete survivor.
        if v_status == 'ok' and identity is not None and local_hash:
            for row in installed.records.get(identity, []):
                survivor_weight = weight_path_for_stem(out_dir, row['stem'])
                if survivor_weight is None:
                    continue
                try:
                    survivor_binding = file_binding(survivor_weight)
                    sidecar_binding = file_binding(row['path'])
                except OSError:
                    continue
                if not survivor_binding or not sidecar_binding:
                    continue
                survivor = _existing_verified_bundle(out_dir, row, identity, local_hash,
                                                     selected=candidate, fresh_receipt=receipt)
                if survivor is None or survivor[1] != str(local_hash).upper():
                    continue
                # Fresh stale-API proof can replace a broken timestamp/schema;
                # it cannot clear a heal rejection or bless different bytes.
                checked = dict(survivor[0])
                if receipt is not None:
                    checked['CivitMatrixAcceptance'] = receipt
                if cleanup_conflict(checked, weight_size=survivor_binding.size):
                    continue

                def check_survivor(weight: Path = survivor_weight):
                    current = stem_bundle(weight.parent, weight.stem)
                    if (current.get(weight) != survivor_binding
                            or current.get(row['path']) != sidecar_binding):
                        raise OSError("Duplicate survivor changed during verification")

                # Recheck both partners after hashing and receipt I/O. A stale
                # receipt is fixable; deleting somebody else's bytes isn't.
                check_bundle()
                check_survivor()
                data, _ = survivor
                if stale_meta_ok:
                    data['CivitMatrixAcceptance'] = receipt
                    # This is the complete bound CM (including user fields).
                    # Don't let a new read grant permission to update a stranger.
                    write_sidecar_json(row['path'], data, sidecar_binding)
                    sidecar_binding = file_binding(row['path'])
                    if not sidecar_binding or json.loads(row['path'].read_text(encoding="utf-8")) != data:
                        raise OSError("Duplicate receipt changed during publication")
                with _index_lock:
                    check_survivor()
                    check_bundle()
                    weight_path.unlink()
                    installed.add_bundle(identity, str(local_hash).upper(), row['path'], row['stem'], data)
                _release_reservation(local_blake3, local_versions, local_stems, blake3, version_id, stem)
                check_survivor()
                cleanup_survivor(row['stem'])
                return 'ok'

        # Stage companions outside the final namespace. Authorized refresh
        # may replace previews; a new install has no such damn permission.
        with tempfile.TemporaryDirectory(dir=out_dir, prefix=".batch-") as tmp:
            private = Path(tmp)
            if preview_url:
                staged = private / "preview.download"
                try:
                    client.download(preview_url, staged, resume=False, cli_progress=False)
                    staged = finalize_preview_file(staged, private, stem)
                except Exception as e:
                    logger.log(f"WARN preview failed model={model['id']}: {e}")
                else:
                    preview_path = out_dir / staged.name
                    publish(staged, preview_path)

            check_bundle()
            cm = build_cm_info(model, version, file_info, stem, out_dir, base_url=client.base_url)
            # A warm index mustn't cash a check tomorrow's cold scan rejects.
            if (not valid_cm_fields(cm) or (cm.get('Hashes') or {}).get('BLAKE3') != blake3
                    or any(cm.get(k) != v for k, v in cm_remote_fields(model, version, file_info, client.base_url).items())):
                raise ValueError('Invalid generated install metadata')
            if stale_meta_ok and identity is not None:
                cm['CivitMatrixAcceptance'] = receipt
            if preview_path is not None:
                cm["ThumbnailImageUrl"] = str(preview_path)
            # CM makes this an indexed install. Publish it last, after any
            # optional Swarm companion and a fresh check of the actual payload.
            if write_swarm:
                swarm = build_swarm_json(model, version, base_url=client.base_url)
                if swarm is not None:
                    staged = private / "swarm.json"
                    write_sidecar_json(staged, swarm, None)
                    publish(staged, out_dir / f"{stem}.swarm.json")
            staged = private / "info.json"
            cm = write_cm_info(staged, cm)
            # No proof? Keep the payload partial through preview and metadata
            # I/O. Even after publication it's provisional until reporting succeeds.
            if v_status == "skipped":
                publish(staged_weight, weight_path, download_binding)
                download_binding = None
            publish(staged, info_path)

        verified = v_status == "ok" and _full_digest(blake3)
        reported = False
        try:
            if job:
                check_bundle()
                job.emit(
                    "download_ok",
                    localStem=stem,
                    blake3=blake3,
                    weightPath=str(weight_path),
                    previewPath=str(preview_path) if preview_path is not None else None,
                    **_model_fields(model, version),
                )
            check_bundle()
            logger.append_jsonl(
                logger.manifest_path,
                {
                    "ts": utc_now(),
                    "status": "ok",
                    "modelId": model.get("id"),
                    "modelName": model.get("name"),
                    "versionId": version_id,
                    "versionName": version.get("name"),
                    "baseModel": version.get("baseModel"),
                    "blake3": blake3,
                    "remoteFileName": remote_name,
                    "localStem": stem,
                    "weightPath": str(weight_path),
                    "infoPath": str(info_path),
                    "previewPath": str(preview_path) if preview_path is not None else None,
                    "tags": [t for t in tags if t],
                    "nsfw": model.get("nsfw"),
                    "nsfwLevel": model.get("nsfwLevel"),
                    "creator": (model.get("creator") or {}).get("username"),
                    "sortHints": sort_hints_from_tags(model.get("tags") or []),
                },
            )
            reported = True
        finally:
            # A busted log doesn't uninstall a verified bundle. Recheck even
            # when the callback raises; it may have changed the files too.
            with _index_lock:
                check_bundle()
                if verified or reported:
                    installed.add_source_bundle(info_path, stem, cm)
                    bundle_committed = True
                # Match a cold scan: source candidates still need a rehash.
                # An unchecked v3 mustn't make a perfectly good v2 look obsolete.
                if verified:
                    local_versions.add(version_id)
                    local_blake3.add(str(blake3).upper())
                    if identity is not None:
                        installed.add_bundle(identity, str(blake3).upper(), info_path, stem, cm)
                    base = version.get("baseModel")
                    if (local_max_versions is not None and model_id_int is not None
                            and isinstance(base, str) and base.strip()):
                        key = (model_id_int, base.strip())
                        prev = local_max_versions.get(key)
                        if prev is None or version_id > prev:
                            local_max_versions[key] = version_id
        if verified:
            cleanup_survivor(stem)
        return "ok"
    except PermissionError as e:
        logger.fail_with_event(
            job,
            model,
            "forbidden_or_early_access",
            retryable=False,
            version=version,
            extra={"detail": str(e), "downloadUrl": download_url},
            detail=str(e),
            **_model_fields(model, version),
        )
        if weight_committed:
            logger.log(
                f"WARN keeping verified weight after forbidden error stem={stem}: {e}"
            )
        return "forbidden"
    except FileNotFoundError as e:
        logger.fail_with_event(
            job,
            model,
            "not_found",
            retryable=False,
            version=version,
            extra={"detail": str(e)},
            detail=str(e),
            **_model_fields(model, version),
        )
        if weight_committed:
            logger.log(
                f"WARN keeping verified weight after not_found error stem={stem}: {e}"
            )
        return "not_found"
    except Exception as e:
        logger.fail_with_event(
            job,
            model,
            "download_error",
            retryable=True,
            version=version,
            extra={"detail": repr(e), "downloadUrl": download_url},
            detail=repr(e),
            **_model_fields(model, version),
        )
        if weight_committed:
            logger.log(
                f"WARN keeping verified weight after error stem={stem}: {e!r}"
            )
        return "error"
    finally:
        # The reservation protects a name, not ownership of pre-existing
        # files. Never unlink by guesswork in the exception handlers.
        if not bundle_committed:
            # A verified weight can stay. Its CM can't vouch for whatever
            # else just showed up under the same damn stem.
            if weight_committed:
                expected[weight_path] = None
            else:
                expected[staged_weight] = download_binding
            for path, binding in expected.items():
                if binding is None:
                    continue
                try:
                    if file_binding(path) == binding:
                        path.unlink()
                except OSError:
                    continue  # An inaccessible or linked file isn't safe to remove.
        if not bundle_committed and not weight_committed:
            _release_reservation(
                local_blake3, local_versions, local_stems, blake3, version_id, stem
            )


def _release_reservation(
    local_blake3: set[str],
    local_versions: set[int],
    local_stems: set[str],
    blake3: str | None,
    version_id: int,
    stem: str,
) -> None:
    with _index_lock:
        local_stems.discard(stem.lower())


