"""Client-side model filter helpers (tags, category, users, stats, base-only, NSFW, format, dates)."""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any, Iterable

from civitmatrix.indexer import is_indexed_weight_name, matching_versions, pick_primary_file, positive_id


def parse_selection(body: dict[str, Any], *, legacy_batch: bool = False) -> dict[int, list] | None:
    """None means catalog. An invalid shopping list never means the whole damn store."""
    if not isinstance(body, dict):
        raise ValueError("Expected a job object")
    if legacy_batch and 'downloadAll' not in body and 'selection' not in body:
        return None
    all_models = body.get('downloadAll', False)
    rows = body.get('selection', [])
    if not isinstance(all_models, bool) or not isinstance(rows, list):
        raise ValueError("Expected boolean downloadAll and a selection list")
    if not rows and not all_models:
        raise ValueError("Select models or enable downloadAll")
    picks: dict[int, list] = {}
    for row in rows:
        if not isinstance(row, dict) or (mid := positive_id(row.get('modelId'))) is None:
            raise ValueError("Invalid selection modelId")
        # Only an old model-only row means latest. A misspelled versionIds,
        # explicit null or empty pick has no business choosing a release.
        specs = ['latest'] if row.keys() == {'modelId'} else row.get('versionIds')
        if not isinstance(specs, list) or not specs:
            raise ValueError("Expected a non-empty versionIds list")
        for spec in specs:
            vid = 'latest' if spec in ('latest', 'Latest') else positive_id(spec)
            if vid is None:
                raise ValueError("Invalid selection versionId")
            picks.setdefault(mid, []).append(vid)
    return None if all_models else picks


def is_all_filter(value: Any) -> bool:
    """True when the filter means 'no constraint' (show everything)."""
    if value is None:
        return True
    s = str(value).strip().lower()
    return s in {"", "all", "*", "any"}


def model_tag_names(model: dict[str, Any]) -> list[str]:
    tags = model.get("tags") or []
    out: list[str] = []
    for t in tags:
        if isinstance(t, str):
            name = t
        else:
            name = (t or {}).get("name") if isinstance(t, dict) else None
        if name:
            out.append(str(name))
    return out


def model_tag_set_lower(model: dict[str, Any]) -> set[str]:
    return {t.lower() for t in model_tag_names(model)}


def parse_csv_list(raw: str | None) -> list[str]:
    if not raw or not str(raw).strip():
        return []
    return [p.strip() for p in str(raw).split(",") if p.strip()]


def matches_tag_filters(
    model: dict[str, Any],
    *,
    tag_include: Iterable[str] | None = None,
    tag_exclude: Iterable[str] | None = None,
) -> bool:
    """
    empty include → no include constraint
    empty exclude → no exclude constraint
    include set → model must have at least one include tag (case-insensitive)
    exclude set → model must have none of the exclude tags
    """
    include = [t.lower() for t in (tag_include or []) if t]
    exclude = [t.lower() for t in (tag_exclude or []) if t]
    tags = model_tag_set_lower(model)
    if include and not any(t in tags for t in include):
        return False
    if exclude and any(t in tags for t in exclude):
        return False
    return True


def matches_category(model: dict[str, Any], category: str | None) -> bool:
    """Category is a dedicated dim (not tags). Match against model.category or tags."""
    if is_all_filter(category):
        return True
    want = str(category).strip().lower()
    cat = model.get("category") or model.get("modelCategory")
    if cat and str(cat).strip().lower() == want:
        return True
    # CivitAI often encodes category-like labels as tags
    return want in model_tag_set_lower(model)


def _creator_username(model: dict[str, Any]) -> str:
    creator = (model.get("creator") or {}).get("username") or ""
    return str(creator).lstrip("@").lower()


def matches_users(model: dict[str, Any], users: Iterable[str] | None) -> bool:
    """Empty users → any creator. Non-empty → creator username in list (case-insensitive)."""
    allow = [str(u).lstrip("@").lower() for u in (users or []) if u]
    if not allow:
        return True
    return _creator_username(model) in allow


def matches_users_deny(model: dict[str, Any], users_deny: Iterable[str] | None) -> bool:
    """Empty deny → pass. Non-empty → fail if creator username is in the deny list."""
    deny = [str(u).lstrip("@").lower() for u in (users_deny or []) if u]
    if not deny:
        return True
    return _creator_username(model) not in deny


def matches_min_stats(
    model: dict[str, Any],
    *,
    min_downloads: int = 0,
    min_likes: int = 0,
) -> bool:
    """Require stats.downloadCount / thumbsUpCount (likeCount fallback) floors. 0 = no floor."""
    stats = model.get("stats") if isinstance(model.get("stats"), dict) else {}
    downloads = int(stats.get("downloadCount") or 0)
    likes_raw = stats.get("thumbsUpCount")
    if likes_raw is None:
        likes_raw = stats.get("likeCount")
    likes = int(likes_raw or 0)
    if min_downloads and downloads < int(min_downloads):
        return False
    if min_likes and likes < int(min_likes):
        return False
    return True


def matches_base_only(
    model: dict[str, Any],
    base_model: str | None,
    *,
    enabled: bool = False,
) -> bool:
    """
    When enabled and base_model is not All: every modelVersion must have that baseModel
    (drop multi-base / mismatched versions). Empty versions fail closed when enabled.
    """
    if not enabled or is_all_filter(base_model):
        return True
    want = str(base_model).strip()
    versions = model.get("modelVersions") or []
    if not versions:
        return False
    for ver in versions:
        if (ver.get("baseModel") or "") != want:
            return False
    return True


def matches_max_nsfw_level(model: dict[str, Any], max_level: int | None = None) -> bool:
    """If max_level is an int, model.nsfwLevel must be <= max_level. Missing level fails closed."""
    if max_level is None:
        return True
    raw = model.get("nsfwLevel")
    if raw is None:
        return False
    try:
        return int(raw) <= int(max_level)
    except (TypeError, ValueError):
        return False


_FORMAT_EXTS: dict[str, tuple[str, ...]] = {
    "safetensor": (".safetensors", ".sft"),
    "gguf": (".gguf",),
}


def _normalize_format_key(fmt: str) -> str:
    s = str(fmt).strip().lower().replace("_", " ")
    s = " ".join(s.split())
    if s in {"safe tensor", "safe tensors", "safetensors"}:
        return "safetensor"
    return s


def file_matches_format(file: dict[str, Any], fmt: str | None) -> bool:
    # No inventing a .safetensors suffix. That's a hell of a disguise
    # for an unsupported weight, not evidence of its format.
    name = file.get('name')
    if not isinstance(name, str) or not is_indexed_weight_name(name):
        return False
    meta = file.get('metadata') or {}
    if not isinstance(meta, dict):
        return False
    declared = {_normalize_format_key(row['format']) for row in (meta, file)
                if row.get('format') is not None}
    declared.discard('')
    # All drops the user's preference, not the damn suffix check.
    if any(not name.lower().endswith(_FORMAT_EXTS.get(key, ())) for key in declared):
        return False
    if is_all_filter(fmt):
        return True
    want = _normalize_format_key(str(fmt))
    return name.lower().endswith(_FORMAT_EXTS.get(want, ())) and (not declared or want in declared)


def matches_format(model: dict[str, Any], fmt: str | None, base_model: str | None = None) -> bool:
    """An explicit format must have an installable weight. Empty/All → no format filter."""
    return is_all_filter(fmt) or bool(matching_versions(model, base_model, fmt))


def _parse_iso_date(raw: Any) -> date | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, date) and not isinstance(raw, datetime):
        return raw
    s = str(raw).strip()
    if not s:
        return None
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).date()
    except ValueError:
        try:
            return date.fromisoformat(s[:10])
        except ValueError:
            return None


def model_last_updated_date(model: dict[str, Any]) -> date | None:
    """Best-effort last-updated day from model / newest version timestamps."""
    candidates: list[date] = []
    for key in ("lastVersionAt", "updatedAt", "publishedAt", "createdAt"):
        d = _parse_iso_date(model.get(key))
        if d:
            candidates.append(d)
    for ver in model.get("modelVersions") or []:
        for key in ("publishedAt", "updatedAt", "createdAt"):
            d = _parse_iso_date(ver.get(key))
            if d:
                candidates.append(d)
    return max(candidates) if candidates else None


def matches_updated_range(
    model: dict[str, Any],
    *,
    updated_from: str | date | None = None,
    updated_to: str | date | None = None,
) -> bool:
    """Inclusive From/To on last-updated day. Empty bounds → no constraint."""
    start = _parse_iso_date(updated_from)
    end = _parse_iso_date(updated_to)
    if start is None and end is None:
        return True
    got = model_last_updated_date(model)
    if got is None:
        return False
    if start is not None and got < start:
        return False
    if end is not None and got > end:
        return False
    return True


def model_passes_filters(
    model: dict[str, Any],
    *,
    tag_include: Iterable[str] | None = None,
    tag_exclude: Iterable[str] | None = None,
    category: str | None = None,
    users: Iterable[str] | None = None,
    users_deny: Iterable[str] | None = None,
    file_format: str | None = None,
    updated_from: str | date | None = None,
    updated_to: str | date | None = None,
    min_downloads: int = 0,
    min_likes: int = 0,
    base_model: str | None = None,
    base_only: bool = False,
    match_base_version: bool = True,
    max_nsfw_level: int | None = None,
) -> bool:
    return (
        matches_tag_filters(model, tag_include=tag_include, tag_exclude=tag_exclude)
        and matches_category(model, category)
        and matches_users(model, users)
        and matches_users_deny(model, users_deny)
        and matches_format(model, file_format, base_model if match_base_version else None)
        and matches_updated_range(model, updated_from=updated_from, updated_to=updated_to)
        and matches_min_stats(model, min_downloads=min_downloads, min_likes=min_likes)
        and matches_base_only(model, base_model, enabled=base_only)
        and matches_max_nsfw_level(model, max_nsfw_level)
    )


def summarize_model_for_ui(model: dict[str, Any], *, base_model: str | None = None,
                           file_format: str | None = None) -> dict[str, Any]:
    """Compact row for Populate table."""
    versions_out: list[dict[str, Any]] = []
    for ver in matching_versions(model, base_model, file_format):
        primary = pick_primary_file(ver, file_format, model_id=positive_id(model.get('id')))
        if not primary:
            continue
        size_kb = primary.get("sizeKB")
        versions_out.append(
            {
                "id": ver.get("id"),
                "name": ver.get("name"),
                "baseModel": ver.get("baseModel"),
                "sizeKB": size_kb,
            }
        )

    creator = (model.get("creator") or {}).get("username")
    return {
        "id": model.get("id"),
        "name": model.get("name"),
        "creator": creator,
        "tags": model_tag_names(model)[:20],
        "nsfw": bool(model.get("nsfw")),
        "versions": versions_out,
    }
