from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path
from typing import Any, Iterable, NamedTuple
from urllib.parse import parse_qs, urlsplit

SAFE_NAME_RE = re.compile(r"[^\w.\-@()+\[\] ]+", re.UNICODE)
WS_RE = re.compile(r"\s+")
CM_INFO_SUFFIX = ".cm-info.json"

# Indexed / resolvable weight extensions (order = preference for lookup).
WEIGHT_EXTENSIONS = (".safetensors", ".gguf", ".sft")
KNOWN_WEIGHT_SUFFIXES = frozenset(WEIGHT_EXTENSIONS)


class FileBinding(NamedTuple):
    device: int
    inode: int
    size: int
    modified_ns: int
    changed_ns: int


def file_binding(path: Path) -> FileBinding | None:
    """Snapshot a private regular file. Only ENOENT means a free name."""
    try:
        current = path.stat(follow_symlinks=False)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(current.st_mode) or current.st_nlink != 1:
        raise OSError(f"Refusing linked or non-regular file: {path}")
    return FileBinding(current.st_dev, current.st_ino, current.st_size,
                       current.st_mtime_ns, current.st_ctime_ns)


def sanitize_stem(name: str, max_len: int = 120) -> str:
    name = name.strip()
    lower = name.lower()
    for suf in WEIGHT_EXTENSIONS:
        if lower.endswith(suf):
            name = name[: -len(suf)]
            break
    name = SAFE_NAME_RE.sub("_", name)
    name = WS_RE.sub(" ", name).strip(" ._")
    if not name:
        name = "model"
    return name[:max_len]


def is_indexed_weight_name(remote_name: str) -> bool:
    """True when the remote file uses a suffix ``iter_weight_paths`` can see."""
    suffix = Path(remote_name or "").suffix.lower()
    return suffix in KNOWN_WEIGHT_SUFFIXES


def weight_suffix_from_name(remote_name: str) -> str:
    """
    Destination extension from a remote file name.

    Prefer known weight suffixes; otherwise keep a short alphanumeric suffix
    that looks like an extension; default ``.safetensors``.
    """
    suffix = Path(remote_name or "").suffix
    if not suffix:
        return ".safetensors"
    lower = suffix.lower()
    if lower in KNOWN_WEIGHT_SUFFIXES:
        return lower
    body = suffix[1:] if suffix.startswith(".") else suffix
    if body and len(suffix) <= 12 and body.replace("_", "").isalnum():
        return lower if suffix.startswith(".") else f".{lower}"
    return ".safetensors"


def weight_path_for_stem(out_dir: Path, stem: str) -> Path | None:
    """
    Resolve the weight file beside ``stem`` (may be nested, e.g. ``char/foo``).

    Prefers ``.safetensors``, then ``.gguf``, then ``.sft``.
    """
    for ext in WEIGHT_EXTENSIONS:
        p = out_dir / f"{stem}{ext}"
        if p.is_file():
            return p
    return None


def stem_paths(directory: Path, stem: str, *, allow_multiple: bool = False) -> list[Path]:
    """Actual weights and possible companions, not the index's preferred weight."""
    from civitmatrix.preview_media import PREVIEW_SUFFIXES

    # Check the extension case-insensitively; a .GGUF isn't invisible just
    # because it shouts. Filter names before statting a whole damn library.
    key = os.path.normcase(stem)
    with os.scandir(directory) as entries:
        weights = [Path(e.path) for e in entries if os.path.normcase(e.name.rpartition('.')[0]) == key
                   and is_indexed_weight_name(e.name)]
    if not allow_multiple and len(weights) > 1:
        raise OSError(f'Ambiguous weight stem: {stem}')
    companions = [directory / f'{stem}{suffix}'
                  for suffix in (CM_INFO_SUFFIX, '.swarm.json', *PREVIEW_SUFFIXES)]
    return [*weights, *companions]


def stem_bundle(directory: Path, stem: str) -> dict[Path, FileBinding]:
    return {p: binding for p in stem_paths(directory, stem) if (binding := file_binding(p))}


def _is_under(out_dir: Path, path: Path) -> bool:
    """True when path's parent chain is under out_dir (no escaping via ..)."""
    try:
        path.relative_to(out_dir)
        return True
    except ValueError:
        return False


def cm_info_basename_stem(path: Path) -> str:
    """Basename stem for ``*.cm-info.json`` (not Path.stem, which keeps ``.cm-info``)."""
    return path.name[: -len(CM_INFO_SUFFIX)]


def relative_pair_stem(out_dir: Path, path: Path, *, cm_info: bool = False) -> str:
    """
    Unique pairing key relative to ``out_dir`` (posix).

    Flat: ``foo``. Nested: ``character/foo``. Use with
    ``weight_path_for_stem`` / ``.cm-info.json``.
    """
    name = cm_info_basename_stem(path) if cm_info else path.stem
    rel_parent = path.parent.relative_to(out_dir)
    if rel_parent == Path("."):
        return name
    return f"{rel_parent.as_posix()}/{name}"


def iter_library_files(out_dir: Path, *, recursive: bool = False, strict_io: bool = False):
    """Walk physical directories once, following aliases without following cycles.

    Keep paths relative to the requested root so sibling weight/sidecar pairing
    works for an external directory reached through a library symlink.
    """
    seen: set[tuple[int, int]] = set()
    pending = [out_dir]
    while pending:
        directory = pending.pop()
        try:
            stat = directory.stat()
            identity = (stat.st_dev, stat.st_ino)
            # Deduplicate physical directories, not aliases; symlinks can loop.
            # Symlink goblin: "One more lap?" Maintainer: fuck no.
            if identity in seen:
                continue
            seen.add(identity)
            with os.scandir(directory) as scan:
                entries = sorted(scan, key=lambda e: e.name.lower())
        except OSError:
            if strict_io:
                raise
            continue
        children = []
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=True):
                    if recursive:
                        children.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=True):
                    yield Path(entry.path)
            except OSError:
                if strict_io:
                    raise
                continue
        pending.extend(reversed(children))


def iter_weight_paths(out_dir: Path, *, recursive: bool = False) -> list[Path]:
    """List known weight files under ``out_dir`` (flat or recursive).

    Scans ``WEIGHT_EXTENSIONS`` (``.safetensors``, ``.gguf``, ``.sft``). When
    several extensions share a stem, the earlier extension wins so skip/heal
    pairing matches ``weight_path_for_stem``.
    """
    if not out_dir.is_dir():
        return []
    by_key: dict[tuple[Path, str], Path] = {}
    files = list(iter_library_files(out_dir, recursive=recursive))
    for ext in WEIGHT_EXTENSIONS:
        for p in files:
            if not p.is_file() or not _is_under(out_dir, p):
                continue
            if p.suffix.lower() != ext:
                continue
            key = (p.parent, p.stem)
            if key not in by_key:
                by_key[key] = p
    return sorted(by_key.values(), key=lambda p: str(p).lower())


def iter_cm_info_paths(out_dir: Path, *, recursive: bool = False, strict_io: bool = False) -> list[Path]:
    """List ``*.cm-info.json`` under ``out_dir`` (flat glob or recursive rglob)."""
    if not strict_io and not out_dir.is_dir():
        return []
    # DirEntry already established file type. Path.is_file() can silently
    # turn an I/O error into a missing sidecar on the destructive pass.
    paths = iter_library_files(out_dir, recursive=recursive, strict_io=strict_io)
    return sorted(p for p in paths if p.name.endswith(CM_INFO_SUFFIX)
                  and (strict_io or p.is_file()) and _is_under(out_dir, p))


def positive_id(value: Any) -> int | None:
    # int(True) == 1. That's a hell of a way to hand model #1 somebody
    # else's installation credit (or worse, authorize duplicate cleanup).
    if type(value) is int:
        return value if value > 0 else None
    if isinstance(value, str) and re.fullmatch(r"[1-9][0-9]*", value):
        try:
            return int(value)
        except ValueError:  # interpreter digit limit
            pass
    return None


def valid_cm_fields(data: Any) -> bool:
    """Missing fields can be healed. Malformed evidence must not be acted on."""
    if not isinstance(data, dict):
        return False
    for key in ("ModelId", "VersionId", "RemoteFileId"):
        if data.get(key) is not None and positive_id(data[key]) is None:
            return False
    for key in ("Hashes", "CivitMatrix", "FileMetadata"):
        if data.get(key) is not None and not isinstance(data[key], dict):
            return False
    for key in ("BaseModel", "ModelType", "AuthorUsername", "SourceUrl"):
        if data.get(key) is not None and not isinstance(data[key], str):
            return False
    for key in ("RemoteFileType", "FileType", "RemoteFileName"):
        value = data.get(key)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            return False
    meta = data.get("FileMetadata") or {}
    if any(meta.get(k) is not None and not isinstance(meta[k], str) for k in ("format", "fp", "size")):
        return False
    tags = data.get("Tags")
    if tags is not None and (not isinstance(tags, list) or any(
        not isinstance(tag, (str, dict)) for tag in tags
    )):
        return False
    digest = (data.get("Hashes") or {}).get("BLAKE3")
    return digest is None or (
        isinstance(digest, str) and re.fullmatch(r"[0-9a-fA-F]{64}", digest) is not None
    )


def read_cm_object(path: Path, *, strict_io: bool = False) -> dict[str, Any] | None:
    """Decode a sidecar (including SM's optional BOM), without granting install authority."""
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except OSError:
        if strict_io:
            raise
        return None
    except (ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def load_cm_info(path: Path, *, strict_io: bool = False) -> dict[str, Any] | None:
    data = read_cm_object(path, strict_io=strict_io)
    return data if valid_cm_fields(data) else None


def load_local_index(
    out_dir: Path, *, recursive: bool = True
) -> tuple[set[str], set[int], set[str]]:
    """
    Return (blake3_upper, version_ids, existing_stems_lower).

    Skip sets only include *complete* installs: non-empty weight
    (``.safetensors`` / ``.gguf`` / ``.sft``) plus a matching ``*.cm-info.json`` that has
    both VersionId and Hashes.BLAKE3.
    Orphan info/weight (or incomplete sidecars) still reserve stems for naming
    but never count as already-installed — so the next run will re-fetch/heal
    instead of faking Stability Matrix Installed.

    Default ``recursive=True`` so weight + sidecar pairs in subfolders (SM-style
    category layouts) still skip downloads. Flat mode only scans ``out_dir``
    itself. Recursive mode pairs each weight with ``*.cm-info.json`` beside it
    (same directory, same basename stem). The stems set always uses lowercased
    **basename** stems for naming conflicts, same as before.
    """
    blake3s: set[str] = set()
    version_ids: set[int] = set()
    stems: set[str] = set()
    if not out_dir.is_dir():
        return blake3s, version_ids, stems

    # Pair by (parent dir, basename stem) so nested same-name files stay distinct.
    # "Same filename, same model" is filesystem astrology. Keep the directory.
    weights: dict[tuple[Path, str], Path] = {}
    for wp in iter_weight_paths(out_dir, recursive=recursive):
        stem = wp.stem
        stems.add(stem.lower())
        weights[(wp.parent, stem)] = wp

    for p in iter_cm_info_paths(out_dir, recursive=recursive):
        stem = cm_info_basename_stem(p)
        stems.add(stem.lower())
        wp = weights.get((p.parent, stem))
        if wp is None:
            continue
        try:
            if wp.stat().st_size <= 0:
                continue
        except OSError:
            continue
        data = load_cm_info(p)
        if data is None:
            continue
        # A nonempty payload still needs these sidecar fields to count as installed.
        # Installed badges are not participation trophies for lonely JSON files.
        h = (data.get("Hashes") or {}).get("BLAKE3")
        vid = data.get("VersionId")
        if not h or vid is None:
            continue
        version_ids.add(int(vid))
        blake3s.add(str(h).upper())
    return blake3s, version_ids, stems


def cm_install_identity(data: dict[str, Any]) -> tuple[Any, ...] | None:
    """Publisher/file identity for non-destructive skip decisions.

    This deliberately does not infer an author or a file variant from a hash.
    Deletion callers additionally verify the actual payload before cleanup.
    """
    identity = cm_credit_identity(data)
    return identity if identity and isinstance(identity[7], str) else None


def cm_credit_identity(data: dict[str, Any]) -> tuple[Any, ...] | None:
    """Display credit only. Two missing formats also require identical full hashes."""
    try:
        mid, vid, fid = (positive_id(data[k]) for k in ("ModelId", "VersionId", "RemoteFileId"))
        if None in (mid, vid, fid):
            return None
        author, base, kind, name = (data.get(k) for k in
            ("AuthorUsername", "BaseModel", "ModelType", "RemoteFileName"))
        if any(not isinstance(v, str) or not v.strip() for v in (author, base, kind, name)):
            return None
        for field in ('RemoteFileType', 'FileType'):
            value = data.get(field)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                return None
        metadata = data.get("FileMetadata")
        if (not isinstance(metadata, dict)
                or any(metadata.get(k) is not None and not isinstance(metadata[k], str)
                       for k in ("fp", "size"))):
            return None
        fmt = metadata.get('format')
        if fmt is None:
            hashes = data.get('Hashes')
            digest = hashes.get('BLAKE3') if isinstance(hashes, dict) else None
            if not isinstance(digest, str) or not re.fullmatch(r'[a-fA-F0-9]{64}', digest):
                return None
            fmt = (None, digest.upper())  # Not a string, never an install key.
        elif isinstance(fmt, str) and fmt.strip():
            fmt = fmt.casefold()
        else:
            return None
        return (mid, vid, author.strip().casefold(), base.strip(), kind.strip(),
                fid, name, fmt,
                metadata.get("fp"), metadata.get("size"), Path(name).suffix.lower())
    except (KeyError, TypeError, ValueError):
        return None


def cm_file_variant(data: dict[str, Any]) -> str:
    """Evidence outside the stable 11-field install/receipt identity."""
    # The endpoint adds isRequired=False; fp/size already occupy identity slots.
    # Keep unknown fields (even null), and don't let Python call True and 1 twins.
    extra = {k: v for k, v in data['FileMetadata'].items()
             if k not in ('format', 'fp', 'size') and not (k == 'isRequired' and v is False)}
    roles = {k: data[k] for k in ('RemoteFileType', 'FileType') if data.get(k) not in (None, 'Model')}
    return json.dumps([roles, extra], sort_keys=True) if roles or extra else ''


def compatible_sources(*records: dict[str, Any]) -> bool:
    """Legacy sidecars may omit provenance, but explicit sources must agree."""
    origins = set()
    for data in records:
        source = data.get('Source', 0)
        if type(source) is not int or source != 0:
            return False
        url = data.get('SourceUrl')
        if url is None:
            continue
        if not isinstance(url, str) or not url or any(c.isspace() for c in url):
            return False
        try:
            parts = urlsplit(url)
            if parts.scheme not in ('http', 'https') or not parts.hostname or parts.username is not None:
                return False
            origins.add((parts.scheme, parts.hostname, parts.port))
            model = re.search(r'/models/([^/]+)', parts.path)
            versions = parse_qs(parts.query, keep_blank_values=True).get('modelVersionId', [])
            if ((model and model[1] != str(data.get('ModelId')))
                    or any(v != str(data.get('VersionId')) for v in versions)):
                return False
        except ValueError:
            return False
    return len(origins) <= 1


def cm_source_record(data: dict[str, Any]) -> tuple[Any, ...] | None:
    """Exact publication candidate key, never installed/deletion authority."""
    if not isinstance(data, dict) or type(data.get('Source')) is not int or data['Source'] != 0:
        return None
    # Optional type evidence may be absent/null, but never training data in a
    # model-shaped trench coat. Validate before any candidate dictionary lookup.
    for field in ('RemoteFileType', 'FileType'):
        value = data.get(field)
        if value is not None and (not isinstance(value, str) or value != 'Model'):
            return None
    ids = []
    for field in ('ModelId', 'VersionId', 'RemoteFileId'):
        value = positive_id(data.get(field))
        if value is None:
            return None
        ids.append(value)
    fields = [data.get(k) for k in ('RemoteFileName', 'BaseModel', 'ModelType')]
    meta = data.get('FileMetadata')
    # Unknown variant knobs are not decoration; same bytes are no damn proof
    # that a different publication was requested. Only the API's literal False
    # endpoint default is inert; 0 and "false" don't get a fake moustache.
    if not isinstance(meta, dict) or set(meta) - {'format', 'fp', 'size', 'isRequired'}:
        return None
    if 'isRequired' in meta and meta['isRequired'] is not False:
        return None
    fields.append(meta.get('format'))
    if any(not isinstance(v, str) or not v.strip() for v in fields):
        return None
    # Missing/null optional variant evidence stays unknown, not a guessed bf16.
    # Keep the slots: unknown versus known must still be different damn keys.
    optional = [meta.get(k) for k in ('fp', 'size')]
    if any(v is not None and (not isinstance(v, str) or not v.strip()) for v in optional):
        return None
    fields.extend(optional)
    name = str(fields[0])
    if Path(name).name != name or '/' in name or '\\' in name or not is_indexed_weight_name(name):
        return None
    return (*ids, *fields)


class LocalInstallIdentities(dict):
    """All payload revisions and their cheaply indexed complete bundle records."""

    def __init__(self):
        super().__init__()
        self.records: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        # Candidates are not receipts. No publisher-shaped fake moustache here.
        self.source_records: dict[tuple[Any, ...], list[dict[str, Any]]] = {}

    def add_source_bundle(self, path, stem, data):
        key = cm_source_record(data)
        if key is not None:
            rows = self.source_records.setdefault(key, [])
            rows[:] = [row for row in rows if row['path'] != path]
            rows.append({'path': path, 'stem': stem, 'data': data})

    def add_bundle(self, identity, digest, path, stem, data):
        self.setdefault(identity, set()).add(digest)
        rows = self.records.setdefault(identity, [])
        rows[:] = [row for row in rows if row['path'] != path]
        rows.append({'path': path, 'stem': stem, 'data': data})


def load_local_install_identities(out_dir: Path) -> LocalInstallIdentities:
    """Index every complete revision without hashing payloads at startup."""
    identities = LocalInstallIdentities()
    for path in iter_cm_info_paths(out_dir, recursive=True):
        stem = relative_pair_stem(out_dir, path, cm_info=True)
        weight = weight_path_for_stem(out_dir, stem)
        try:
            if weight is None or weight.stat().st_size <= 0:
                continue
            data = load_cm_info(path)
            if data is None:
                continue
            identities.add_source_bundle(path, stem, data)
            identity = cm_install_identity(data)
            hashes = data.get("Hashes")
            digest = hashes.get("BLAKE3") if isinstance(hashes, dict) else None
            if identity is not None and digest:
                identities.add_bundle(identity, str(digest).upper(), path, stem, data)
        except (OSError, ValueError, TypeError):
            continue
    return identities


def load_local_model_max_versions(
    out_dir: Path, *, recursive: bool = True, by_base: bool = False
) -> dict[Any, int]:
    """
    Return ModelId → max local VersionId from complete weight + cm-info pairs.

    Same completeness rules as ``load_local_index`` (non-empty weight beside a
    sidecar with both VersionId and Hashes.BLAKE3). Used by ``--update-only``.
    """
    # The unscoped form is retained for consumers displaying legacy summaries.
    # Download decisions always request by_base=True, including "All" runs.
    max_by_model: dict[Any, int] = {}
    if not out_dir.is_dir():
        return max_by_model

    weights: dict[tuple[Path, str], Path] = {}
    for wp in iter_weight_paths(out_dir, recursive=recursive):
        weights[(wp.parent, wp.stem)] = wp

    for p in iter_cm_info_paths(out_dir, recursive=recursive):
        stem = cm_info_basename_stem(p)
        wp = weights.get((p.parent, stem))
        if wp is None:
            continue
        try:
            if wp.stat().st_size <= 0:
                continue
        except OSError:
            continue
        data = load_cm_info(p)
        if data is None:
            continue
        h = (data.get("Hashes") or {}).get("BLAKE3")
        mid = data.get("ModelId")
        vid = data.get("VersionId")
        if not h or mid is None or vid is None:
            continue
        model_id = int(mid)
        version_id = int(vid)
        base = data.get("BaseModel")
        if by_base and (not isinstance(base, str) or not base.strip()):
            continue
        key = (model_id, base.strip()) if by_base else model_id
        prev = max_by_model.get(key)
        if prev is None or version_id > prev:
            max_by_model[key] = version_id
    return max_by_model


def update_only_skip_reason(
    model_id: int | None,
    remote_version_id: int,
    local_max_versions: dict[Any, int],
    *,
    base_model: str | None = None,
) -> str | None:
    """
    Decide whether ``--update-only`` should skip this model/version.

    Returns ``skip_not_installed``, ``skip_uptodate``, or None to proceed.
    """
    if model_id is None:
        return "skip_not_installed"
    key = (int(model_id), base_model.strip()) if base_model else int(model_id)
    local_max = local_max_versions.get(key)
    if local_max is None:
        return "skip_not_installed"
    if int(remote_version_id) <= int(local_max):
        return "skip_uptodate"
    return None


def unique_stem(preferred: str, version_id: int, existing: set[str]) -> str:
    base = sanitize_stem(preferred)
    candidate = base
    if candidate.lower() not in existing:
        return candidate
    candidate = f"{base}-v{version_id}"
    if candidate.lower() not in existing:
        return candidate
    n = 2
    while f"{candidate}-{n}".lower() in existing:
        n += 1
    return f"{candidate}-{n}"


def version_references_match(version: dict[str, Any], model_id: int | None,
                             files: Iterable[dict[str, Any]]) -> bool:
    """Check supplied IDs, independent of file role, format and download eligibility."""
    nested = version.get('model') or {}
    if not isinstance(nested, dict):
        return False
    mid = model_id or positive_id(version.get('modelId')) or positive_id(nested.get('id'))
    vid = positive_id(version.get('id'))

    def matches(row, key, parent):
        return key not in row or (parent is not None and positive_id(row[key]) == parent)

    # Omitted ID? Legacy file. True pretending to be #1? Nice try, Python.
    return (matches(version, 'modelId', mid) and matches(nested, 'id', mid)
            and all(matches(f, 'modelId', mid) and matches(f, 'modelVersionId', vid)
                    and ('id' not in f or positive_id(f['id']) is not None) for f in files))


def file_matches_version(file: dict[str, Any], version: dict[str, Any], *,
                         model_id: int | None = None, file_format: str | None = None) -> bool:
    """One file gate for selection, by-hash verification and repair."""
    from civitmatrix.model_filters import file_matches_format

    return (version_references_match(version, model_id, (file,))
            and valid_cm_fields({'RemoteFileType': file.get('type'), 'FileMetadata': file.get('metadata')})
            and file_matches_format(file, file_format))


def pick_primary_file(version: dict[str, Any], file_format: str | None = None,
                      *, model_id: int | None = None) -> dict[str, Any] | None:
    # Preference breaks ties *inside* the request. My SafeTensor habit
    # doesn't get to second-guess a perfectly good damn GGUF.
    files = [f for f in version.get('files') or []
             if isinstance(f, dict) and file_matches_version(f, version, model_id=model_id, file_format=file_format)]
    safetensors = [
        f
        for f in files
        if str(f.get("name", "")).lower().endswith(".safetensors")
        or (f.get("metadata") or {}).get("format") == "SafeTensor"
    ]
    pool = safetensors or files
    if not pool:
        return None
    for f in pool:
        if f.get("primary"):
            return f
    return pool[0]


def version_inventory(model: dict[str, Any]) -> list[dict[str, Any]] | None:
    # An empty list can confirm a missing upload. A busted reply can't
    # tell us a damn thing, especially not that it's safe to stop retrying.
    versions = model.get('modelVersions')
    if not isinstance(versions, list):
        return None
    seen: set[int] = set()
    for version in versions:
        # Check before filtering: hiding one of two rows for ID 2 doesn't
        # magically make the other one authoritative. Nice try, past me.
        vid = positive_id(version.get('id')) if isinstance(version, dict) else None
        if vid is None or vid in seen:
            return None
        seen.add(vid)
        files = version.get('files', [])
        if not isinstance(files, list) or not all(isinstance(f, dict) for f in files):
            return None
    return versions


def matching_versions(
    model: dict[str, Any],
    base_model: str | None,
    file_format: str | None,
) -> list[dict[str, Any]]:
    from civitmatrix.model_filters import is_all_filter

    want = (base_model or "").strip()
    mid = positive_id(model.get('id'))
    if mid is None:
        return []
    # Populate calls the first row "latest". Sort a fresh list, not the
    # cached API response somebody else may still need for a different base.
    candidates = [v for v in version_inventory(model) or []
                  if ('modelId' not in v or positive_id(v['modelId']) == mid)
                  and (is_all_filter(want) or v.get('baseModel') == want)]
    candidates.sort(key=lambda v: int(v['id']), reverse=True)
    eligible = [v for v in candidates if pick_primary_file(v, file_format, model_id=mid)]
    # With no format request, keep a version for the no_files diagnostic
    # only if *none* is usable. Never let it displace a real latest pick.
    return candidates if not eligible and is_all_filter(file_format) else eligible


def pick_matching_version(
    model: dict[str, Any],
    base_model: str,
    *,
    match_base_version: bool = True,
    file_format: str | None = None,
) -> dict[str, Any] | None:
    versions = matching_versions(model, base_model if match_base_version else None, file_format)
    return versions[0] if versions else None
