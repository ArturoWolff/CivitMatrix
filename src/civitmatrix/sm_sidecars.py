from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from civitmatrix.logging_io import utc_now
from civitmatrix.preview_media import find_preview_path

# Strip embedded data:image / base64 blobs from HTML descriptions (never write into sidecars).
_DATA_IMG_TAG_RE = re.compile(
    r"""<img\b[^>]*\bsrc\s*=\s*["']?data:image[^"'>\s]*["']?[^>]*/?\s*>""",
    re.IGNORECASE,
)
_DATA_IMAGE_URI_RE = re.compile(r"data:image[^\s\"'>]+", re.IGNORECASE)


def strip_data_images_from_html(text: str) -> str:
    """Remove data:image URIs and <img> tags that use them; keep normal HTML text/links."""
    if not text:
        return text
    out = _DATA_IMG_TAG_RE.sub("", text)
    return _DATA_IMAGE_URI_RE.sub("", out)


def civit_model_source_url(
    base_url: str, model_id: Any, version_id: Any
) -> str | None:
    if model_id is None or version_id is None:
        return None
    base = (base_url or "").rstrip("/")
    if not base:
        return None
    return f"{base}/models/{model_id}?modelVersionId={version_id}"


def _swarm_adapter_suffix(model_type: str | None) -> str | None:
    """Return Swarm adapter path segment, or None for full checkpoints."""
    # Default missing type to LORA (matches build_cm_info / typical CivitMatrix installs).
    t = (model_type if model_type is not None else "LORA").strip().lower()
    if not t or t in {"checkpoint", "checkpoints"}:
        return None
    if t in {"lora", "locon", "dora", "lycoris", "loha", "lokr"}:
        return "lora"
    if t in {"controlnet", "control net", "control-net"}:
        return "controlnet"
    if t in {"textualinversion", "textual inversion", "embedding", "embeddings"}:
        return "textual-inversion"
    return None


def _swarm_base_architecture_id(base_model: str | None) -> str | None:
    """Map Civit BaseModel string to Swarm base architecture id (no adapter)."""
    if not base_model or not str(base_model).strip():
        return None
    raw = str(base_model).strip()
    key = raw.lower().replace("_", " ")
    compact = key.replace(" ", "").replace(".", "").replace("-", "")

    if (
        key == "anima"
        or key.startswith("anima ")
        or key.startswith("anima-")
        or key in {"anima preview", "anima-preview"}
    ):
        return "anima"

    if (
        key in {"sd 1.5", "sd1", "sd1.5", "stable diffusion 1.5", "stable diffusion v1"}
        or compact in {"sd15", "sd1", "stablediffusion15", "stablediffusionv1"}
        or key.startswith("sd 1.5")
    ):
        return "stable-diffusion-v1"

    # SDXL family (Pony / Illustrious / NoobAI train on SDXL)
    if any(
        x in key
        for x in (
            "sdxl",
            "pony",
            "illustrious",
            "noobai",
            "noob ai",
        )
    ):
        return "stable-diffusion-xl-v1-base"

    # Flux — Schnell vs Dev for checkpoints; LoRA remaps Schnell→dev/lora at suffix stage
    if "flux" in key:
        if "2" in key and ("klein" in key or "flux.2" in key or "flux 2" in key):
            return None
        if (
            "schnell" in key
            or key in {"flux.1 s", "flux 1 s", "flux1 s"}
            or compact in {"flux1s", "fluxs"}
            or key.endswith(" s")
        ):
            return "Flux.1-schnell"
        return "Flux.1-dev"

    # SD 3 / 3.5 — only clear variants
    if "3.5" in key or compact.startswith("sd35"):
        if "large" in key:
            return "stable-diffusion-v3.5-large"
        if "medium" in key:
            return "stable-diffusion-v3.5-medium"
        return None
    if key in {"sd 3", "sd3", "stable diffusion 3"} or compact == "sd3":
        return "stable-diffusion-v3-medium"

    return None


def swarm_architecture_for(
    base_model: str | None, model_type: str | None
) -> str | None:
    """
    Map Civit ``BaseModel`` + ``ModelType`` to a SwarmUI ``modelspec.architecture`` id.

    Returns None when the base is unknown (do not invent).
    """
    base_id = _swarm_base_architecture_id(base_model)
    if base_id is None:
        return None

    # Flux Schnell LoRAs remap to Flux.1-dev/lora in Swarm; write canonical remapped id.
    suffix = _swarm_adapter_suffix(model_type)
    if base_id == "Flux.1-schnell" and suffix == "lora":
        return "Flux.1-dev/lora"
    if base_id == "Flux.1-schnell" and suffix == "controlnet":
        return "Flux.1-dev/controlnet"

    if suffix:
        # textual-inversion only for arches Swarm registers (SD1/SDXL mainly)
        if suffix == "textual-inversion" and base_id not in {
            "stable-diffusion-v1",
            "stable-diffusion-xl-v1-base",
        }:
            return None
        return f"{base_id}/{suffix}"
    return base_id


def preserve_cached_publisher(
    candidate: dict[str, Any], sources: list[dict[str, Any]],
) -> dict[str, Any]:
    """Recover only an omitted author, using every existing install-identity slot."""
    from civitmatrix.indexer import cm_install_identity

    author = candidate.get("AuthorUsername")
    if author is not None and (not isinstance(author, str) or author.strip()):
        return candidate
    # Reuse cached credit only when every install-identity field agrees.
    # Metadata detective: "same vibe" is not a fucking primary key.
    matches: dict[str, str] = {}
    for source in sources:
        identity = cm_install_identity(source)
        if identity is None:
            continue
        probe = {**candidate, "AuthorUsername": source["AuthorUsername"]}
        if cm_install_identity(probe) == identity:
            matches[identity[2]] = source["AuthorUsername"]
    # Ambiguous credit stays unresolved; we are not playing author roulette.
    if len(matches) != 1:
        return candidate
    return {**candidate, "AuthorUsername": next(iter(matches.values()))}


def write_cm_info(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Save remote metadata without replacing Stability Matrix's user-owned block."""
    try:
        current = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        # Keep the existing ability to rebuild missing or unreadable JSON.
        current = None
    result = dict(payload)
    if isinstance(current, dict):
        # SM 2.17 stores categories and scan opt-out here. Read the whole block
        # at save time, not from an earlier API lookup's snapshot. It's the
        # user's damn data, including fields we don't understand yet.
        if "User" in current:
            result["User"] = current["User"]
        else:
            result.pop("User", None)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def build_cm_info(
    model: dict[str, Any],
    version: dict[str, Any],
    file_info: dict[str, Any],
    local_stem: str,
    out_dir: Path,
    *,
    base_url: str = "",
) -> dict[str, Any]:
    """Build a Stability Matrix–compatible .cm-info.json payload."""
    creator = model.get("creator") or {}
    stats = model.get("stats") or {}
    hashes = file_info.get("hashes") or {}
    meta = file_info.get("metadata") or {}
    tags = model.get("tags") or []
    tag_names = [t if isinstance(t, str) else t.get("name") for t in tags]
    tag_names = [t for t in tag_names if t]

    preview = find_preview_path(out_dir, local_stem)
    source_url = civit_model_source_url(base_url, model.get("id"), version.get("id"))
    return {
        "ModelId": model.get("id"),
        "ModelName": model.get("name"),
        "ModelDescription": model.get("description"),
        "Nsfw": bool(model.get("nsfw")),
        "Tags": tag_names,
        "ModelType": model.get("type") or "LORA",
        "VersionId": version.get("id"),
        "VersionName": version.get("name"),
        "VersionDescription": version.get("description"),
        "AuthorUsername": creator.get("username"),
        "BaseModel": version.get("baseModel"),
        "RemoteFileName": file_info.get("name"),
        "RemoteFileId": file_info.get("id"),
        "FileMetadata": {
            "fp": meta.get("fp"),
            "size": meta.get("size"),
            "format": meta.get("format") or "SafeTensor",
        },
        "ImportedAt": utc_now(),
        "Hashes": {
            "SHA256": hashes.get("SHA256"),
            "CRC32": hashes.get("CRC32"),
            "BLAKE3": hashes.get("BLAKE3"),
            "AutoV2": hashes.get("AutoV2"),
        },
        "TrainedWords": version.get("trainedWords") or [],
        "Stats": {
            "favoriteCount": stats.get("favoriteCount", 0),
            "commentCount": stats.get("commentCount", 0),
            "thumbsUpCount": stats.get("thumbsUpCount", 0),
            "downloadCount": stats.get("downloadCount", 0),
            "ratingCount": stats.get("ratingCount", 0),
            "rating": stats.get("rating", 0),
        },
        "UserTitle": None,
        "ThumbnailImageUrl": str(preview) if preview is not None else None,
        "InferenceDefaults": None,
        "Source": 0,
        "SourceUrl": source_url,
    }


def build_swarm_json(
    model: dict[str, Any],
    version: dict[str, Any],
    *,
    base_url: str,
) -> dict[str, Any] | None:
    """Build SwarmUI ModelSpec sidecar. Returns None if URL cannot be built."""
    url = civit_model_source_url(base_url, model.get("id"), version.get("id"))
    if url is None:
        return None

    model_name = (model.get("name") or "").strip()
    version_name = (version.get("name") or "").strip()
    title = f"{model_name} - {version_name}" if version_name else model_name

    desc_parts: list[str] = [
        f'From <a href="{url}" target="_blank">{url}</a>\n',
    ]
    v_desc = strip_data_images_from_html(version.get("description") or "")
    m_desc = strip_data_images_from_html(model.get("description") or "")
    # Prefer version description; append model description when both exist and differ
    if v_desc:
        desc_parts.append(v_desc if v_desc.endswith("\n") else v_desc + "\n")
    if m_desc and m_desc != v_desc:
        desc_parts.append(m_desc if m_desc.endswith("\n") else m_desc + "\n")

    creator = model.get("creator") or {}
    trained = version.get("trainedWords") or []
    trigger = ", ".join(str(t) for t in trained if t)

    tags = model.get("tags") or []
    tag_names = [t if isinstance(t, str) else t.get("name") for t in tags]
    tag_names = [t for t in tag_names if t]
    tags_joined = ", ".join(str(t) for t in tag_names)

    date = version.get("publishedAt") or utc_now()

    payload: dict[str, Any] = {
        "modelspec.title": title,
        "modelspec.description": "".join(desc_parts),
        "modelspec.date": date,
        "modelspec.author": creator.get("username") or "",
        "modelspec.trigger_phrase": trigger,
        "modelspec.tags": tags_joined,
    }
    arch = swarm_architecture_for(version.get("baseModel"), model.get("type"))
    if arch:
        payload["modelspec.architecture"] = arch
    return payload


CATEGORY_TAGS = {
    "character",
    "characters",
    "style",
    "styles",
    "concept",
    "concepts",
    "clothing",
    "clothes",
    "costume",
}


def sort_hints_from_tags(tags: list[Any]) -> dict[str, Any]:
    names = [t if isinstance(t, str) else t.get("name") for t in tags]
    names = [t for t in names if t]
    return {
        "tagSet": names,
        "suggestedBuckets": [
            t for t in names if isinstance(t, str) and t.lower() in CATEGORY_TAGS
        ],
    }
