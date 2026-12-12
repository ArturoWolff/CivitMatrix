"""Prune older local versions of the same ModelId (latest-only library)."""

from __future__ import annotations

import json
import re
import stat
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Iterator

from civitmatrix.hash_blake3 import file_blake3_hex
from civitmatrix.indexer import (
    WEIGHT_EXTENSIONS,
    cm_file_variant,
    cm_info_basename_stem,
    cm_install_identity,
    compatible_sources,
    file_binding,
    iter_cm_info_paths,
    load_cm_info,
    load_local_index,
    positive_id,
    read_cm_object,
    relative_pair_stem,
    stem_bundle,
    valid_cm_fields,
    weight_path_for_stem,
)
from civitmatrix.preview_media import iter_preview_paths
from civitmatrix.release_policy import proven_supersession_reason


def iter_model_sidecars(
    out_dir: Path, *, recursive: bool = True, census: dict | None = None
) -> Iterator[tuple[Path, dict[str, Any]]]:
    if not out_dir.is_dir():
        return
    for info_path in iter_cm_info_paths(out_dir, recursive=recursive):
        if census is None:
            data = load_cm_info(info_path)
        else:
            # A stat isn't a read. Never give an unread warning a damn pass:
            # leave it unstamped so the deletion boundary must retry it.
            try:
                stamp = _stamp(info_path)
                data = read_cm_object(info_path, strict_io=True)
            except OSError:
                continue
            census[info_path] = stamp
            if data is not None and not valid_cm_fields(data):
                # Broken digest, legible warning. Keep only the IDs: enough
                # to veto that publication, never enough to bless a damn file.
                data = {key: data.get(key) for key in ('ModelId', 'VersionId', 'RemoteFileId')}
        if data is None:
            continue
        yield info_path, data


def _stamp(path: Path) -> tuple[int, ...]:
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _publication(data):
    return tuple(positive_id(data.get(k)) for k in ('ModelId', 'VersionId', 'RemoteFileId'))


def _clone_conflict(path: Path, data: dict[str, Any]) -> bool:
    # A sibling can't lend a clean receipt to a contradictory copy. Stat
    # validators here; only actual deletion candidates need a full rehash.
    receipt = data.get('CivitMatrixAcceptance')
    size = None
    if isinstance(receipt, dict) and 'remoteValidator' in receipt:
        try:
            weight = weight_path_for_stem(path.parent, cm_info_basename_stem(path))
            binding = file_binding(weight) if weight else None
        except OSError:
            return True
        if not binding:
            return True
        size = binding.size
    return cleanup_conflict(data, weight_size=size)


def uncontested_sidecars(rows: Iterable[tuple[Path, dict[str, Any]]], *,
                         duplicates: bool = False) -> list[tuple[Path, dict[str, Any]]]:
    """Keep a contested publication out of BOTH cleanup passes, in either order."""
    groups: dict[tuple[Any, ...], list[tuple[Path, dict[str, Any]]]] = {}
    for path, data in rows:
        # IDs alone can raise a conflict, never establish deletion authority.
        key = _publication(data)
        if None not in key:
            groups.setdefault(key, []).append((path, data))

    # Ranking by shortest name mustn't launder a publisher's warning through
    # a cleaner-looking clone. And no, we don't get to merge the user's shit.
    fields = ('User', 'UserTitle', 'InferenceDefaults', 'ModelDescription', 'VersionDescription',
              'ModelName', 'VersionName', 'CivitMatrix')
    result = []
    for group in groups.values():
        if len(group) > 1:
            identities = {cm_install_identity(d) for _, d in group}
            if None in identities or len(identities) != 1 or any(_clone_conflict(p, d) for p, d in group):
                continue
            evidence = {(cm_file_variant(d), json.dumps([d.get(k) for k in fields], sort_keys=True))
                        for _, d in group}
            if len(evidence) != 1 or not compatible_sources(*(d for _, d in group)):
                continue
            # Only clone cleanup can resolve a mixed group: keep the explicit
            # origin. A hostless copy can't volunteer for cross-host pruning.
            if not duplicates and len({bool(d.get('SourceUrl')) for _, d in group}) > 1:
                continue
        result.extend(group)
    return result


def collision_base_name(stem: str, version_id: int) -> str:
    """
    Basename with unique_stem suffixes stripped.

    ``foo``, ``foo-v123``, and ``foo-v123-2`` all map to ``foo`` when
    ``version_id`` is 123. Distinct filenames of the same version stay distinct.
    """
    name = Path(stem).name
    vid = int(version_id)
    numbered = re.fullmatch(rf"(.+)-v{vid}-(\d+)$", name)
    if numbered:
        return numbered.group(1)
    plain = re.fullmatch(rf"(.+)-v{vid}$", name)
    if plain:
        return plain.group(1)
    return name


def _stem_parent_key(stem: str) -> str:
    parent = Path(stem).parent
    if parent == Path("."):
        return "."
    return parent.as_posix()


def _keep_collision_rank(
    item: dict[str, Any], *, version_id: int, keep_stem: str | None
) -> tuple[Any, ...]:
    stem = str(item["stem"])
    name = Path(stem).name
    canonical = collision_base_name(stem, version_id) == name
    return (
        0 if item.get("hasWeight") else 1,
        0 if item['data'].get('SourceUrl') else 1,
        0 if keep_stem and stem == keep_stem else 1,
        0 if canonical else 1,
        len(name),
        stem,
    )


def cleanup_conflict(data: dict[str, Any], *, weight_size: int | None = None) -> bool:
    # Heal records the *local* digest even for a rejected download. Matching
    # our own damn notes is not evidence that the publisher sent this file.
    flags = data.get('CivitMatrix') or {}
    if not isinstance(flags, dict) or any(flags.get(key) for key in (
            'hashMismatchKept', 'hashUnresolved', 'remoteUnavailable', 'staleRemoteMeta')):
        return True
    if 'CivitMatrixAcceptance' not in data:
        return False
    receipt = data['CivitMatrixAcceptance']
    identity = cm_install_identity(data)
    hashes = data.get('Hashes')
    actual = hashes.get('BLAKE3') if isinstance(hashes, dict) else None
    if not isinstance(receipt, dict) or identity is None:
        return True
    advertised = receipt.get('advertisedBlake3')
    if (not isinstance(actual, str) or not isinstance(advertised, str)
            or not all(re.fullmatch('[0-9A-Fa-f]{64}', h) for h in (actual, advertised))):
        return True
    # Expiry limits remote reuse, not the integrity of already checked bytes.
    # Compare typed JSON: Python would happily accept True as file ID 1.
    variant = cm_file_variant(data)
    expected = {'schema': 1, 'identity': list(identity), 'actualBlake3': actual.upper(),
                'advertisedBlake3': advertised.upper(), **({'variant': variant} if variant else {})}
    binding = {k: v for k, v in receipt.items() if k not in ('verifiedAt', 'remoteValidator')}
    if json.dumps(binding, sort_keys=True) != json.dumps(expected, sort_keys=True):
        return True
    if 'remoteValidator' in receipt:
        validator = receipt['remoteValidator']
        if (not isinstance(validator, dict) or set(validator) != {'etag', 'size'}
                or not isinstance(validator['etag'], str) or not re.fullmatch(r'".*"', validator['etag'])
                or type(validator['size']) is not int or validator['size'] <= 0
                or (weight_size is not None and validator['size'] != weight_size)):
            return True
    stamp = receipt.get('verifiedAt')
    return not isinstance(stamp, (float, int)) or isinstance(stamp, bool) or not 0 <= stamp <= time.time()


def _verified_identity(out_dir: Path, stem: str, data: dict[str, Any]):
    """Complete publisher/file identity backed by the actual local payload."""
    try:
        if any(part.casefold() in {'my loras', 'myloras'}
               for part in (out_dir / stem).resolve().parts):
            return None
        info_path = out_dir / f"{stem}.cm-info.json"
        info_stat = info_path.lstat()
        if not stat.S_ISREG(info_stat.st_mode) or info_stat.st_nlink != 1:
            return None
        info_bytes = info_path.read_bytes()
        current = json.loads(info_bytes)
        identity = cm_install_identity(data)
        if (identity is None or not valid_cm_fields(current) or current != data or cm_install_identity(current) != identity
                or not compatible_sources(current)):
            return None
        hashes = data.get("Hashes")
        recorded = hashes.get("BLAKE3") if isinstance(hashes, dict) else None
        wp = weight_path_for_stem(out_dir, stem)
        if (not recorded or wp is None or wp.is_symlink()
                or (out_dir / f"{stem}.cm-info.json").is_symlink()
                or wp.stat().st_size <= 0):
            return None
        before = stem_bundle(wp.parent, wp.stem)
        if wp not in before or cleanup_conflict(current, weight_size=before[wp].size):
            return None
        weight_stat = wp.lstat()
        if not stat.S_ISREG(weight_stat.st_mode) or weight_stat.st_nlink != 1:
            return None
        actual = file_blake3_hex(wp).upper()
        def unchanged(before, after):
            return (before.st_dev, before.st_ino, before.st_mode, before.st_size,
                    before.st_mtime_ns, before.st_ctime_ns) == (
                    after.st_dev, after.st_ino, after.st_mode, after.st_size,
                    after.st_mtime_ns, after.st_ctime_ns)
        # Hashing can take minutes. Publisher metadata and payload must both
        # remain the same objects with the same contents throughout the read.
        # Replacement goblin: "Same path though." That is not ID, you little shit.
        if (before != stem_bundle(wp.parent, wp.stem)
                or not unchanged(weight_stat, wp.lstat())
                or not unchanged(info_stat, info_path.lstat())
                or info_path.read_bytes() != info_bytes
                or not unchanged(info_stat, info_path.lstat())):
            return None
        if actual != str(recorded).upper():
            return None
        if wp.suffix.lower() != identity[-1]:
            return None
        return identity, actual
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        return None


def _verified_current_bundle(out_dir: Path, stem: str):
    try:
        data = json.loads((out_dir / f"{stem}.cm-info.json").read_bytes())
        if not isinstance(data, dict):
            return None
        return _verified_identity(out_dir, stem, data)
    except (OSError, ValueError, TypeError):
        return None


def _verified_pair_unchanged(out_dir: Path, first, second, census: dict) -> bool:
    """Bind BOTH bundles across both hash reads, including all weight variants.

    Rehashing one bundle can take long enough for the already-checked partner
    to change. Independent successful reads are not a stable deletion boundary.
    """
    def binding(stem):
        base = out_dir / stem
        return stem_bundle(base.parent, base.name)
    try:
        bundles = (first, second)
        before = [binding(stem) for stem, _, _ in bundles]
        if any(expected is None or _verified_identity(out_dir, stem, data) != expected
               for stem, data, expected in bundles):
            return False
        # A third copy can turn up while we hash. Reopen only new/changed
        # metadata; unrelated payloads stay the hell out of this read loop.
        affected = {_publication(data) for _, data, _ in bundles}
        for path in iter_cm_info_paths(out_dir, recursive=True, strict_io=True):
            if census.get(path) != _stamp(path):
                current = load_cm_info(path, strict_io=True)
                # A new half-written CM could be the very warning we need.
                # Stable malformed files already have a census stamp above.
                if current is None or _publication(current) in affected:
                    return False
        return before == [binding(stem) for stem, _, _ in bundles]
    except (OSError, ValueError, TypeError):
        return False


def collapse_stem_collisions(
    out_dir: Path,
    model_id: int | None = None,
    version_id: int | None = None,
    *,
    local_blake3: set[str] | None = None,
    local_versions: set[int] | None = None,
    local_stems: set[str] | None = None,
    index_lock: threading.Lock | None = None,
    keep_stem: str | None = None,
    dry_run: bool = False,
    allow_delete: bool = False,
    census: dict | None = None,
    selected: dict | None = None,
    sidecars: Iterable[tuple[Path, dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Propose exact duplicate bundles; deleting needs explicit authorization.

    Different versions, authors, bases, formats or remote files never qualify.
    Unknown identity or bytes inconsistent with metadata means preserve.
    """
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    if census is None:
        census = {}
    if sidecars is None:
        sidecars = iter_model_sidecars(out_dir, census=census)
    rows = uncontested_sidecars(sidecars, duplicates=True)
    for info_path, data in rows:
        stem = relative_pair_stem(out_dir, info_path, cm_info=True)
        # Only hash candidate collision groups, not every unrelated large model.
        identity = cm_install_identity(data)
        if identity is None:
            continue
        mid, vid = identity[:2]
        if selected is not None and not compatible_sources(data, selected):
            continue
        if model_id is not None and mid != int(model_id):
            continue
        if version_id is not None and vid != int(version_id):
            continue
        key = (identity, cm_file_variant(data))
        groups.setdefault(key, []).append({"stem": stem, "modelId": mid,
            "versionId": vid, "infoPath": info_path, "data": data, "hasWeight": True})
    candidates: list[dict[str, Any]] = []
    for (identity, _), items in groups.items():
        vid = identity[1]
        if len(items) < 2:
            continue
        verified: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        for item in items:
            result = _verified_identity(out_dir, item["stem"], item["data"])
            if result is not None:
                identity, actual = result
                item["blake3"] = actual
                verified.setdefault((identity, actual), []).append(item)
        for expected, same in verified.items():
            keep = min(same, key=lambda it: _keep_collision_rank(it, version_id=vid, keep_stem=keep_stem))
            for item in same:
                if item is keep:
                    continue
                candidate = {k: v for k, v in item.items() if k != "data"}
                candidate.update(keepStem=keep["stem"], deleted=False)
                if allow_delete and not dry_run:
                    # Recheck survivor immediately before any destructive operation.
                    if not _verified_pair_unchanged(out_dir,
                            (keep['stem'], keep['data'], expected),
                            (item['stem'], item['data'], expected), census):
                        continue
                    delete_stem_bundle(out_dir, item["stem"], preserve_temps=True)
                    if (out_dir / f'{item["stem"]}.cm-info.json').exists():
                        continue
                    candidate["deleted"] = True
                    if index_lock is not None and local_stems is not None:
                        with index_lock:
                            local_stems.discard(Path(item["stem"]).name.lower())
                candidates.append(candidate)
    return candidates


def find_prune_candidates(
    out_dir: Path,
    model_id: int,
    keep_version_id: int,
    *,
    base_model: str | None = None,
    keep_stem: str | None = None,
    selected: dict | None = None,
    census: dict | None = None,
) -> list[dict[str, Any]]:
    """Plan genuinely older releases in a verified survivor's publisher/base scope."""
    if census is None:
        census = {}
    rows = uncontested_sidecars(iter_model_sidecars(out_dir, census=census))
    survivors = []
    for path, data in rows:
        if data.get("ModelId") != model_id or data.get("VersionId") != keep_version_id:
            continue
        stem = relative_pair_stem(out_dir, path, cm_info=True)
        if keep_stem and stem != keep_stem:
            continue
        if base_model and data.get("BaseModel") != base_model:
            continue
        verified = _verified_identity(out_dir, stem, data)
        if verified is not None:
            survivors.append((stem, verified, data))
    # An unscoped mixed-base survivor set does not authorize a cleanup.
    scopes = {(v[0], v[2], v[3], v[4], v[7], v[10])
              for _, (v, _), _ in survivors}
    if len(scopes) != 1:
        return []
    scope = next(iter(scopes))
    candidates = []
    for path, data in rows:
        vid = positive_id(data.get("VersionId"))
        if positive_id(data.get("ModelId")) != model_id or vid is None or vid >= keep_version_id:
            continue
        stem = relative_pair_stem(out_dir, path, cm_info=True)
        matches = [(keep, result, keep_data, reason)
                   for keep, result, keep_data in survivors
                   if (selected is None or compatible_sources(data, keep_data, selected))
                   and (reason := proven_supersession_reason(data, keep_data))]
        if not matches:
            continue
        verified = _verified_identity(out_dir, stem, data)
        if verified is None:
            continue
        identity, actual = verified
        if (identity[0], identity[2], identity[3], identity[4], identity[7], identity[10]) != scope:
            continue
        keep_stem_name, (keep_identity, keep_hash), keep_data, reason = matches[0]
        candidates.append({"stem": stem, "versionId": identity[1], "blake3": actual,
                           "infoPath": path, "identity": identity,
                           "keepStem": keep_stem_name, "keepIdentity": keep_identity,
                           "keepBlake3": keep_hash, "reason": reason,
                           "data": data, "keepData": keep_data})
    return candidates


def delete_stem_bundle(out_dir: Path, stem: str, *, preserve_temps: bool = False) -> list[Path]:
    """Delete bundle; automatic cleanup preserves all in-progress download files."""
    removed: list[Path] = []
    weights = [out_dir / f"{stem}{ext}" for ext in WEIGHT_EXTENSIONS]
    # Removing metadata first can orphan a weight when its unlink is denied.
    # No companion is touched until all actual weight paths were removed.
    # Metadata is the receipt. Do not shred it while the weight is still here.
    paths: list[Path] = list(weights)
    paths.extend([out_dir / f"{stem}.cm-info.json", out_dir / f"{stem}.swarm.json"])
    for ext in WEIGHT_EXTENSIONS:
        if not preserve_temps:
            paths.append(out_dir / f"{stem}{ext}.partial")
            paths.append(out_dir / f"{stem}{ext}.heal-new")
            paths.append(out_dir / f"{stem}{ext}.heal-new.partial")
    if not preserve_temps:
        paths.extend([out_dir / f"{stem}.preview.download",
                      out_dir / f"{stem}.preview.download.partial"])
    wp = weight_path_for_stem(out_dir, stem)
    if wp is not None and wp not in paths:
        paths.append(wp)
    for p in iter_preview_paths(out_dir, stem):
        if p not in paths:
            paths.append(p)
    for p in paths:
        try:
            if p.exists() or p.is_symlink():
                p.unlink(missing_ok=True)
                removed.append(p)
        except OSError:
            if p in weights:
                return removed
            continue
    return removed


def prune_old_versions(
    out_dir: Path,
    model_id: int,
    keep_version_id: int,
    *,
    local_blake3: set[str],
    local_versions: set[int],
    local_stems: set[str],
    index_lock: threading.Lock,
    allow_delete: bool = False,
    base_model: str | None = None,
    keep_stem: str | None = None,
    selected: dict | None = None,
) -> list[dict[str, Any]]:
    """
    Delete older ModelId stems and drop them from the in-memory index.
    Returns the candidate dicts that were pruned (best-effort deletes).
    """
    if not allow_delete:
        return []
    census = {}
    candidates = find_prune_candidates(out_dir, model_id, keep_version_id, census=census,
                                     base_model=base_model, keep_stem=keep_stem, selected=selected)
    pruned: list[dict[str, Any]] = []
    for cand in candidates:
        stem = str(cand["stem"])
        if not _verified_pair_unchanged(out_dir,
                (stem, cand['data'], (cand['identity'], cand['blake3'])),
                (cand['keepStem'], cand['keepData'], (cand['keepIdentity'], cand['keepBlake3'])), census):
            continue
        delete_stem_bundle(out_dir, stem, preserve_temps=True)
        info = out_dir / f"{stem}.cm-info.json"
        if info.exists():
            continue
        pruned.append(cand)
    if pruned:
        remaining_hashes, remaining_versions, remaining_stems = load_local_index(out_dir)
        with index_lock:
            # A hash or basename may still be owned by another retained bundle.
            # Cleanup goblin: delete one bundle, not the whole family's alibi.
            for cand in pruned:
                stem = Path(str(cand["stem"])).name.lower()
                if stem not in remaining_stems:
                    local_stems.discard(stem)
                if cand["versionId"] not in remaining_versions:
                    local_versions.discard(cand["versionId"])
                if cand.get("blake3") not in remaining_hashes:
                    local_blake3.discard(str(cand.get("blake3")).upper())
    return pruned
