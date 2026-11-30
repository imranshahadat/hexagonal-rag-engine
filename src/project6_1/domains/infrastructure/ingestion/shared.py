"""Small helpers shared across ingestion adapters."""

from __future__ import annotations

import hashlib
import re
import unicodedata
import uuid
from pathlib import Path
from typing import Any

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
_SLUG = re.compile(r"-{2,}")


def document_id(
    source: str,
    content: Any,
    *extra: Any,
    identity: str | None = None,
) -> str:
    """Deterministic document/chunk ID: stable across re-ingestion of the same file.

    A pure hash (not a random UUID) means re-uploading an unchanged file
    produces the same IDs, so vector-store upserts overwrite cleanly
    instead of duplicating.

    ``identity`` should be the staged file's content fingerprint
    (:func:`file_fingerprint`). Without it two *different* files that share
    a filename and one identical text block also share an ID — and the
    vector store silently overwrites one with the other. With it, IDs are
    unique per file *content* while re-uploads of the same bytes stay
    overwrite-safe.
    """
    parts: tuple[Any, ...] = (source, *extra, content)
    if identity is not None:
        parts = (*parts, identity)
    digest = hashlib.sha1(  # noqa: S324 - identity, not security
        "|".join(str(part) for part in parts).encode("utf-8")
    ).hexdigest()
    return digest[:32]


def file_fingerprint(path: str | Path) -> str:
    """Return a stable, content-derived fingerprint for a staged file.

    First 16 hex chars of the file's SHA-256. Stable across re-uploads of
    identical bytes (re-ingestion stays overwrite-safe) and different for
    different files, even when their names and some text blocks coincide.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def point_id_from(raw: str) -> str:
    """Convert a chunk/document ID into a dashed UUID (vector-store point ID).

    Vector stores such as Qdrant require point IDs to be UUIDs or integers.
    Accepts what the pipeline actually produces:

    * 32-hex strings from :func:`document_id` (no dashes) — packed as-is;
    * UUIDs that already contain dashes (``uuid.UUID(hex=...)`` crashes on
      those, so parsing is tried in tolerant forms first);
    * anything else (custom caller IDs) — folded into a deterministic
      UUIDv5, so the same input always maps to the same point ID and
      re-ingestion stays overwrite-safe.
    """
    text = raw.strip()
    try:
        return str(uuid.UUID(text))  # dashed / braced / urn forms
    except ValueError:
        pass
    try:
        return str(uuid.UUID(hex=text.replace("-", "").lower()))  # bare 32-hex
    except ValueError:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, text))


def suffix_of(filename: str) -> str:
    """Return the lowercased extension of ``filename`` without the dot.

    Compound extensions used by real-world documents (``.tar.gz`` is not
    one of them, but ``report.PDF`` is) are normalized to lowercase.
    Files with no extension map to an empty string.
    """
    suffix = Path(filename).suffix.lower()
    return suffix[1:] if suffix.startswith(".") else suffix


def rows_to_markdown(rows: list[list[str]]) -> str:
    """Render table rows as a GitHub-flavored markdown table.

    The first row is treated as the header. Empty tables return "".
    Cell values have newlines flattened so each row is one line.
    """
    cleaned = [[str(cell).replace("\n", " ").strip() for cell in row] for row in rows if row]
    if not cleaned:
        return ""
    width = max(len(row) for row in cleaned)
    cleaned = [row + [""] * (width - len(row)) for row in cleaned]

    def _line(cells: list[str]) -> str:
        return "| " + " | ".join(cells) + " |"

    header = _line(cleaned[0])
    divider = "| " + " | ".join(["---"] * width) + " |"
    body = [_line(row) for row in cleaned[1:]]
    return "\n".join([header, divider, *body])


def sanitize_filename(filename: str, target_dir: Path) -> str:
    """Return a safe, unique filename inside ``target_dir``.

    Strips directory components, unicode-normalizes, replaces unsafe
    characters, and adds a short numeric suffix if the name already
    exists (``report.pdf`` -> ``report-1.pdf``) so staged uploads never
    overwrite each other.
    """
    stem = Path(filename.replace("\\", "/")).name
    stem = unicodedata.normalize("NFKC", stem).strip()
    cleaned = _SLUG.sub("-", _SAFE_NAME.sub("-", stem)) or "upload"

    # Keep the extension; collapse runs of dashes in the stem only.
    path = Path(cleaned)
    ext = path.suffix.lower()
    stem_part = path.stem.strip("-") or "upload"

    candidate = f"{stem_part}{ext}"
    counter = 1
    while (target_dir / candidate).exists():
        candidate = f"{stem_part}-{counter}{ext}"
        counter += 1
    return candidate
