"""Auto-sort library weights into category bucket folders."""

from __future__ import annotations

from collections import Counter
import json
import stat
from pathlib import Path
from typing import Any

from civitmatrix.indexer import CM_INFO_SUFFIX, FileBinding, file_binding, iter_weight_paths, stem_bundle, stem_paths
from civitmatrix.sm_sidecars import sort_hints_from_tags

BUCKETS = ("characters", "styles", "concepts", "clothes", "uncategorized")

# Priority: character > clothing > style > concept > uncategorized
_BUCKET_RULES: tuple[tuple[frozenset[str], str, str], ...] = (
    (frozenset({"character", "characters"}), "characters", "character"),
    (frozenset({"clothing", "clothes", "costume"}), "clothes", "clothing"),
    (frozenset({"style", "styles"}), "styles", "style"),
    (frozenset({"concept", "concepts"}), "concepts", "concept"),
)


def bucket_from_tags(tags: list[Any]) -> tuple[str, str]:
    """
    Resolve ``(bucket_dir_name, reason)`` from cm-info / Civit tags.

    Uses ``sort_hints_from_tags`` suggested buckets plus raw tag names.
    """
    hints = sort_hints_from_tags(tags or [])
    suggested = {
        str(t).lower()
        for t in (hints.get("suggestedBuckets") or [])
        if isinstance(t, str) and t
    }
    # Also accept any tag name that matches category vocabulary.
    for t in tags or []:
        name = t if isinstance(t, str) else (t.get("name") if isinstance(t, dict) else None)
        if isinstance(name, str) and name:
            suggested.add(name.lower())
    for tokens, bucket, reason in _BUCKET_RULES:
        if suggested & tokens:
            return bucket, reason
    return "uncategorized", "uncategorized"


def _read_tags(info_path: Path | None) -> list[Any]:
    if info_path is None or not info_path.is_file():
        return []
    try:
        data = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError):
        return []
    if not isinstance(data, dict):
        return []
    tags = data.get("Tags")
    return tags if isinstance(tags, list) else []


def _rel_dir(out_dir: Path, path: Path) -> str:
    """Posix relative parent of ``path`` under ``out_dir`` (``.`` for root)."""
    rel = path.parent.relative_to(out_dir)
    if rel == Path("."):
        return "."
    return rel.as_posix()


def plan_categorize(out_dir: Path) -> list[dict[str, Any]]:
    """
    Build a move plan for weights under ``out_dir``.

    Each entry: ``{stem, fromDir, toDir, reason, paths, bindings}``.
    ``stem`` is the basename stem; destination is ``out_dir / toDir / {basename}``.
    Skips installs already sitting directly in the correct bucket folder.
    """
    out_dir = out_dir.resolve()
    plan: list[dict[str, Any]] = []
    if not out_dir.is_dir():
        return plan

    for weight in iter_weight_paths(out_dir, recursive=True):
        stem = weight.stem
        try:
            bundle = stem_bundle(weight.parent, stem)
        except OSError:
            continue
        if weight not in bundle:
            continue
        info = weight.parent / f"{stem}{CM_INFO_SUFFIX}"
        tags = _read_tags(info if info in bundle else None)
        to_dir, reason = bucket_from_tags(tags)
        from_dir = _rel_dir(out_dir, weight)
        if from_dir == to_dir:
            continue
        plan.append(
            {
                "stem": stem,
                "fromDir": from_dir,
                "toDir": to_dir,
                "reason": reason,
                "paths": [str(p) for p in bundle],
                "bindings": [list(b) for b in bundle.values()],
            }
        )
    return plan


def _owned_link(path: Path, binding: FileBinding) -> bool:
    try:
        s = path.lstat()
    except FileNotFoundError:
        return False
    return (stat.S_ISREG(s.st_mode) and s.st_nlink == 2
            and (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns) == binding[:4])


def _release(path: Path, other: Path, binding: FileBinding) -> None:
    if not (_owned_link(other, binding) and _owned_link(path, binding)):
        raise OSError('Bundle link changed during move')
    path.unlink()


def _claimed(source: Path, stem: str, expected: set[Path]) -> bool:
    for path in stem_paths(source, stem, allow_multiple=True):
        if path not in expected:
            try:
                path.lstat()
            except FileNotFoundError:
                continue
            return True
    return False


def _recover(source: Path, stem: str, files: dict[Path, FileBinding],
             journal: dict[Path, FileBinding]) -> bool:
    # Preflight the whole namespace. Restoring just a CM beside somebody
    # else's new weight would be a hell of a way to "recover" it.
    for _ in range(2):
        try:
            missing = []
            paired = []
            for dest, binding in journal.items():
                src = source / dest.name
                if _owned_link(dest, binding) and _owned_link(src, binding):
                    paired.append((src, dest, binding))
                else:
                    # An atomic replacement broke our link. If the original
                    # source survived, leave that foreign destination alone
                    # and unwind the other links instead of stranding them.
                    restored = file_binding(src)
                    if restored and restored[:4] == binding[:4]:
                        continue
                    owned = file_binding(dest)
                    if not owned or owned[:4] != binding[:4]:
                        return False
                    missing.append((src, dest, binding))
            expected = set(files) - {src for src, _, _ in missing}
            complete_destination = len(paired) + len(missing) == len(files)
            blocked = _claimed(source, stem, expected)
            if not blocked:
                for src, dest, binding in missing:
                    src.hardlink_to(dest)
                    paired.append((src, dest, binding))
                # A claim can arrive during the inverse links too. Don't release
                # a single destination until all our restored names still match.
                blocked = _claimed(source, stem, set(files))
            if not all(_owned_link(src, b) and _owned_link(dest, b) for src, dest, b in paired):
                raise OSError('Recovery ownership changed')
            if blocked:
                if complete_destination:
                    for src, dest, binding in paired:
                        _release(src, dest, binding)
                return False
            for src, dest, binding in paired:
                _release(dest, src, binding)
            restored_files = stem_bundle(source, stem)
            return (files.keys() == restored_files.keys()
                    and all(restored_files[p][:4] == b[:4] for p, b in files.items()))
        except OSError:
            # One transient inverse stat/link failure gets a fresh preflight.
            continue
    return False


def apply_categorize(
    out_dir: Path,
    plan: list[dict[str, Any]],
    *,
    dry_run: bool = True,
) -> dict[str, int]:
    """
    Apply a categorize plan. Default ``dry_run=True`` (no filesystem writes).

    Moves each listed path into ``out_dir / toDir / <basename>`` (flat bucket).
    """
    out_dir = out_dir.resolve()
    counts = {
        "planned": len(plan),
        "moved": 0,
        "skipped": 0,
        "errors": 0,
        "recovery_incomplete": 0,
        "files": 0,
    }
    # Two installs can target different filenames but the very same sidecar.
    # Reject both claims before the first mover wins that shitty lottery.
    claims = Counter((str(entry.get(key)), str(entry.get('stem')).casefold())
                     for entry in plan for key in ('fromDir', 'toDir'))
    for entry in plan:
        to_name = str(entry.get("toDir") or "")
        from_name = str(entry.get('fromDir') or '')
        stem = str(entry.get('stem') or '')
        if (to_name not in BUCKETS or not stem or Path(stem).name != stem
                or any(claims[(folder, stem.casefold())] != 1 for folder in (from_name, to_name))):
            counts["errors"] += 1
            continue
        dest_dir = out_dir / to_name
        path_strs = entry.get("paths") or []
        if not isinstance(path_strs, list) or not path_strs:
            counts["skipped"] += 1
            continue
        try:
            source = out_dir / from_name
            if (not source.is_relative_to(out_dir) or source.resolve() != source
                    or dest_dir.resolve() != dest_dir or (dest_dir.exists() and stem_bundle(dest_dir, stem))):
                raise OSError('Unsafe or occupied destination')
            src_files = stem_bundle(source, stem)
            if ([str(p) for p in src_files] != path_strs
                    or [list(b) for b in src_files.values()] != entry.get('bindings')):
                raise OSError('Source bundle changed')
            if dry_run:
                counts['moved'] += 1
                counts['files'] += len(src_files)
                continue
            dest_dir.mkdir(parents=True, exist_ok=True)
            moved: dict[Path, FileBinding] = {}
            try:
                for src, binding in src_files.items():
                    dest = dest_dir / src.name
                    # Link the whole bundle exclusively before removing any
                    # source name. Keep inode proof even if rebinding fails.
                    if file_binding(src) != binding:
                        raise OSError('Source changed before move')
                    dest.hardlink_to(src)
                    moved[dest] = binding
                # Check the whole set before unlinking even the first weight.
                # A foreign CM plus our payload is a particularly shitty pair.
                if not all(_owned_link(dest, b) and _owned_link(source / dest.name, b)
                           for dest, b in moved.items()):
                    raise OSError('Bundle link changed before transfer')
                for dest, binding in moved.items():
                    _release(source / dest.name, dest, binding)
                    # Linking changes ctime. Rebind only our original inode.
                    published = file_binding(dest)
                    if not published or published[:4] != binding[:4]:
                        raise OSError('Destination changed during move')
                    moved[dest] = published
                if stem_bundle(source, stem) or stem_bundle(dest_dir, stem) != moved:
                    raise OSError('Bundle changed during move')
            except OSError:
                if not _recover(source, stem, src_files, moved):
                    counts['recovery_incomplete'] += 1
                raise
            counts['files'] += len(moved)
            counts["moved"] += 1
        except OSError:
            counts["errors"] += 1
    return counts
