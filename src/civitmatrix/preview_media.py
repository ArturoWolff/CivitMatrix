"""Detect preview media type from magic bytes and pick a correct .preview.* name."""

from __future__ import annotations

from pathlib import Path

from civitmatrix.indexer import file_binding


def sniff_preview_suffix(data: bytes) -> str:
    """Return filename suffix including leading dot, e.g. '.preview.mp4'."""
    if len(data) >= 12 and data[4:8] == b"ftyp":
        # ISO BMFF: MP4 / MOV / etc.
        return ".preview.mp4"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".preview.png"
    if data.startswith(b"RIFF") and len(data) >= 12 and data[8:12] == b"WEBP":
        return ".preview.webp"
    if data.startswith(b"\xff\xd8\xff"):
        return ".preview.jpeg"
    if data.startswith(b"GIF87a") or data.startswith(b"GIF89a"):
        return ".preview.gif"
    # WebM / Matroska
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        return ".preview.webm"
    return ".preview.bin"


def pick_preview_url(images: list[dict]) -> str | None:
    """Prefer a still image URL; fall back to first available media URL."""
    if not images:
        return None
    for img in images:
        if (img.get("type") or "image").lower() == "image" and img.get("url"):
            return str(img["url"])
    for img in images:
        if img.get("url"):
            return str(img["url"])
    return None


# Exact preview names we write/read. Never glob ``{stem}.preview.*`` — that
# matches another install named ``{stem}.preview.safetensors``.
PREVIEW_SUFFIXES = (
    ".preview.jpeg",
    ".preview.jpg",
    ".preview.png",
    ".preview.webp",
    ".preview.gif",
    ".preview.mp4",
    ".preview.webm",
    ".preview.bin",
)


def iter_preview_paths(out_dir: Path, stem: str) -> list[Path]:
    """List known ``{stem}.preview.<ext>`` files (literal stem, incl. ``[]``)."""
    found: list[Path] = []
    for suffix in PREVIEW_SUFFIXES:
        p = out_dir / f"{stem}{suffix}"
        if p.is_file():
            found.append(p)
    return sorted(found)


def find_preview_path(out_dir: Path, stem: str) -> Path | None:
    matches = iter_preview_paths(out_dir, stem)
    return matches[0] if matches else None


def finalize_preview_file(tmp_path: Path, out_dir: Path, stem: str) -> Path:
    """
    Move a downloaded preview temp file to `{stem}.preview.<ext>` based on content.
    Removes any other `{stem}.preview.*` siblings so stale wrong extensions don't linger.
    """
    before = file_binding(tmp_path)
    with tmp_path.open("rb") as stream:
        suffix = sniff_preview_suffix(stream.read(12))
    if before is None or file_binding(tmp_path) != before:
        raise OSError("Preview changed during inspection")
    final = out_dir / f"{stem}{suffix}"
    # Publish first. If replace fails, the previous preview is still useful;
    # my brilliant unlink-first plan left a whole lot of fuck-all instead.
    tmp_path.replace(final)
    for other in PREVIEW_SUFFIXES:
        old = out_dir / f"{stem}{other}"
        if old != final and not old.is_symlink() and old.is_file():
            old.unlink(missing_ok=True)
    return final
