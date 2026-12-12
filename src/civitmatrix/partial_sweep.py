"""Purge stale download temps in an output directory before a run."""

from __future__ import annotations

from pathlib import Path

from civitmatrix.indexer import WEIGHT_EXTENSIONS


def iter_stale_partials(
    out_dir: Path,
    *,
    keep_weight_partials: bool = True,
) -> list[Path]:
    """
    Temps under ``out_dir`` (recursive).

    By default keeps weight ``*.partial`` temps (``.safetensors.partial``,
    ``.gguf.partial``, ``.sft.partial``) for HTTP Range resume; still collects
    preview download temps and other ``*.partial`` junk including
    ``*.heal-new.partial``.
    """
    if not out_dir.is_dir():
        return []
    weight_partials = tuple(ext + ".partial" for ext in WEIGHT_EXTENSIONS)
    found: list[Path] = []
    for p in out_dir.rglob("*"):
        if not p.is_file():
            continue
        try:
            p.relative_to(out_dir)
        except ValueError:
            continue
        name = p.name
        if keep_weight_partials and name.lower().endswith(weight_partials):
            continue
        # A stem can contain .preview.download. Substring matching would
        # helpfully purge the whole damn install along with its temp.
        if name.endswith((".preview.download", ".partial")):
            found.append(p)
    return sorted(found)


def purge_stale_partials(
    out_dir: Path,
    *,
    keep_weight_partials: bool = True,
) -> list[Path]:
    """Delete stale temps; return paths that were removed."""
    removed: list[Path] = []
    for p in iter_stale_partials(out_dir, keep_weight_partials=keep_weight_partials):
        try:
            p.unlink()
            removed.append(p)
        except OSError:
            continue
    return removed
