"""Safe, content-addressed local media archive with path-traversal protection and SHA-256 deduplication."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import tempfile
from typing import Any

_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9_-]+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")
_MAX_SEGMENT_LEN = 64

_CONTENT_TYPE_EXTENSIONS: dict[str, str] = {
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/heic": ".heic",
    "image/heif": ".heif",
    "image/tiff": ".tiff",
    "application/pdf": ".pdf",
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "audio/mpeg": ".mp3",
    "audio/ogg": ".ogg",
    "audio/wav": ".wav",
    "text/plain": ".txt",
}


def _sanitize_segment(raw: str, *, default: str) -> str:
    """Convert an untrusted label into a single safe directory component without traversal characters."""
    cleaned = _SAFE_SEGMENT_RE.sub("_", raw.strip())
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned).strip("_")
    if not cleaned or cleaned in {".", ".."}:
        return default
    return cleaned[:_MAX_SEGMENT_LEN].lower()


def _extension_for_content_type(content_type: str) -> str:
    mime = content_type.split(";", 1)[0].strip().lower()
    return _CONTENT_TYPE_EXTENSIONS.get(mime, ".bin")


def save_media_bytes(
    root_dir: str | Path,
    data: bytes,
    content_type: str,
    address_key: str = "",
    job_reference: str = "",
) -> dict[str, Any]:
    """Persist media bytes under ``root_dir`` with safe path sanitization and idempotent SHA-256 deduplication.

    Returns a dictionary with keys: ``sha256``, ``relative_path``, ``size_bytes``, and ``deduplicated``.
    """
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("data must be bytes")
    payload = bytes(data)

    root = Path(root_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)

    sha256 = hashlib.sha256(payload).hexdigest()
    size_bytes = len(payload)

    # Idempotent deduplication by content hash across the archive root.
    for existing in root.rglob(f"{sha256}.*"):
        resolved_existing = existing.resolve()
        if resolved_existing.is_file() and resolved_existing.is_relative_to(root):
            return {
                "sha256": sha256,
                "relative_path": resolved_existing.relative_to(root).as_posix(),
                "size_bytes": size_bytes,
                "deduplicated": True,
            }

    addr_seg = _sanitize_segment(address_key, default="unassigned")
    job_seg = _sanitize_segment(job_reference, default="general")
    ext = _extension_for_content_type(content_type)
    target = (root / addr_seg / job_seg / f"{sha256}{ext}").resolve()

    if not target.is_relative_to(root):
        raise ValueError("Resolved media path escapes root_dir")

    target.parent.mkdir(parents=True, exist_ok=True)

    # Atomic write via temporary file in the target directory.
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_media_", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    return {
        "sha256": sha256,
        "relative_path": target.relative_to(root).as_posix(),
        "size_bytes": size_bytes,
        "deduplicated": False,
    }


__all__ = ["save_media_bytes"]
