"""Upload staging: validate and stage files into the ingest upload directory.

Staging is the first ingestion stage. Whatever the caller hands over — a
local path, a directory, raw bytes, or a URL — it ends up as a
:class:`~project6_1.domains.interfaces.ingestion.SourceFile` inside the
configured upload directory, ready for a loader. Only extensions with a
registered loader are accepted; see the factory's ``LOADER_REGISTRY``.

Two security controls apply to every staged file:

* filenames are sanitized (directory components stripped, unsafe
  characters replaced) so a hostile name like ``../../etc/cron.d/x`` can
  never write outside the upload directory;
* binary formats with a fixed file signature (PDF, OOXML zip) have their
  magic bytes verified, so an ``.exe`` renamed to ``.pdf`` is rejected
  instead of trusting the spoofable extension alone;
* URL sources are only fetched over https from public hosts (every
  redirect hop re-checked), so the upload path cannot be pointed at
  internal services or cloud metadata endpoints.
"""

from __future__ import annotations

import ipaddress
import shutil
import socket
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from ....core.config.settings import AppSettings, get_settings
from ....core.exceptions.ingestion import (
    FileTooLargeError,
    UnsupportedFileTypeError,
    UploadStagingError,
)
from ....core.logging.setup import get_logger
from ...interfaces.ingestion.base import SourceFile
from .factory import LOADER_REGISTRY
from .shared import sanitize_filename, suffix_of

_log = get_logger().bind(component="upload")

# First bytes that identify binary formats with a fixed signature. Formats
# with no meaningful signature (txt, md, csv, json, html) are validated by
# their loaders instead.
_MAGIC_SIGNATURES: dict[str, tuple[bytes, ...]] = {
    "pdf": (b"%PDF-",),
    "docx": (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"),  # OOXML = zip local header
}

_MAGIC_HEAD_BYTES = max(len(sig) for sigs in _MAGIC_SIGNATURES.values() for sig in sigs)


def _check_magic_bytes(file_type: str, head: bytes, name: str) -> None:
    """Reject files whose content doesn't match their claimed binary format.

    Extension checks are spoofable (``payload.exe`` renamed to
    ``report.pdf``); this verifies the actual file signature for formats
    that have one. Text-like formats have no fixed signature and pass.
    """
    signatures = _MAGIC_SIGNATURES.get(file_type)
    if signatures is None:
        return
    if not any(head.startswith(sig) for sig in signatures):
        raise UnsupportedFileTypeError(
            f"{name}: content does not match a {file_type} file "
            f"(file signature check failed); the extension may be spoofed"
        )


def stage_upload(
    source: str | Path | bytes,
    *,
    filename: str | None = None,
    settings: AppSettings | None = None,
) -> list[SourceFile]:
    """Validate and stage one or more files, returning what was staged.

    Accepted inputs:

    - ``str``/``Path`` pointing to a file or a directory (directories are
      walked recursively and every supported file inside is staged).
    - ``str`` starting with ``http://`` or ``https://`` — the file is
      downloaded into the upload directory.
    - ``bytes`` — raw file content; ``filename`` must name its extension
      (e.g. ``"report.pdf"``).

    Files are copied into ``settings.ingest_upload_dir`` (created on
    demand), so the caller's originals are never touched. Size, emptiness
    and extension are validated here — loaders can trust staged files.
    """
    s = settings or get_settings()
    upload_dir = Path(s.ingest_upload_dir).resolve()
    upload_dir.mkdir(parents=True, exist_ok=True)

    max_bytes = max(s.ingest_max_file_mb, 0) * 1024 * 1024

    if isinstance(source, bytes):
        return _stage_bytes(source, filename, upload_dir, max_bytes)
    return _stage_path(Path(source), filename, upload_dir, max_bytes)


def _stage_path(
    source: Path,
    filename: str | None,
    upload_dir: Path,
    max_bytes: int,
) -> list[SourceFile]:
    """Stage a file or every supported file inside a directory."""
    text = str(source)

    if text.startswith(("http://", "https://")):
        return [_stage_url(text, filename, upload_dir, max_bytes)]

    if not source.exists():
        raise UploadStagingError(f"Upload source does not exist: {source}")

    if source.is_dir():
        staged: list[SourceFile] = []
        for child in sorted(source.rglob("*")):
            if child.is_file() and suffix_of(child.name) in LOADER_REGISTRY:
                staged.extend(_stage_file(child, None, upload_dir, max_bytes))
        if not staged:
            raise UnsupportedFileTypeError(
                f"Directory {source} contains no files with a supported "
                f"extension; supported: {sorted(LOADER_REGISTRY)}"
            )
        return staged

    return _stage_file(source, filename, upload_dir, max_bytes)


def _stage_file(
    path: Path,
    filename: str | None,
    upload_dir: Path,
    max_bytes: int,
) -> list[SourceFile]:
    """Stage a single on-disk file."""
    original = filename or path.name
    file_type = suffix_of(original)

    if file_type not in LOADER_REGISTRY:
        raise UnsupportedFileTypeError(
            f"No loader handles file type {file_type!r} ({original}); "
            f"supported: {sorted(LOADER_REGISTRY)}"
        )
    if not path.is_file():
        raise UploadStagingError(f"Upload source is not a regular file: {path}")

    size = path.stat().st_size
    if size == 0:
        raise UploadStagingError(f"Upload source is empty: {path}")
    _check_size(size, original, max_bytes)
    with path.open("rb") as handle:
        _check_magic_bytes(file_type, handle.read(_MAGIC_HEAD_BYTES), original)

    target = upload_dir / sanitize_filename(original, upload_dir)
    if target.parent.resolve() != upload_dir.resolve():  # defense in depth
        raise UploadStagingError(f"Staged path escaped the upload directory: {target}")
    if path.resolve() != target.resolve():
        shutil.copy2(path, target)

    staged: SourceFile = {
        "path": str(target),
        "filename": target.name,
        "file_type": file_type,
        "size_bytes": size,
    }
    _log.info("file_staged", filename=target.name, size_bytes=size)
    return [staged]


def _stage_bytes(
    data: bytes,
    filename: str | None,
    upload_dir: Path,
    max_bytes: int,
) -> list[SourceFile]:
    """Stage raw bytes under the given (or a generated) filename."""
    if not data:
        raise UploadStagingError("Uploaded bytes are empty")

    original = filename or f"upload-{uuid.uuid4().hex[:8]}.bin"
    file_type = suffix_of(original)
    if file_type not in LOADER_REGISTRY:
        raise UnsupportedFileTypeError(
            f"No loader handles file type {file_type!r} ({original}); "
            f"supported: {sorted(LOADER_REGISTRY)}"
        )
    _check_size(len(data), original, max_bytes)
    _check_magic_bytes(file_type, data[:_MAGIC_HEAD_BYTES], original)

    target = upload_dir / sanitize_filename(original, upload_dir)
    if target.parent.resolve() != upload_dir.resolve():  # defense in depth
        raise UploadStagingError(f"Staged path escaped the upload directory: {target}")
    target.write_bytes(data)

    staged: SourceFile = {
        "path": str(target),
        "filename": target.name,
        "file_type": file_type,
        "size_bytes": len(data),
    }
    _log.info("file_staged", filename=target.name, size_bytes=len(data))
    return [staged]


def _stage_url(
    url: str,
    filename: str | None,
    upload_dir: Path,
    max_bytes: int,
) -> SourceFile:
    """Download a URL into the upload directory and stage it.

    Only https URLs on public hosts are fetched — see
    :func:`validate_url_safety` for the exact rules.
    """
    name = filename or Path(urlparse(url).path).name or "download.bin"
    file_type = suffix_of(name)
    if file_type not in LOADER_REGISTRY:
        raise UnsupportedFileTypeError(
            f"No loader handles file type {file_type!r} ({name}); "
            f"supported: {sorted(LOADER_REGISTRY)}"
        )

    validate_url_safety(url)
    request = Request(url, headers={"User-Agent": "project6-1-ingest/0.1"})  # noqa: S310
    try:
        with _OPENER.open(request, timeout=30) as response:
            data = response.read(max_bytes + 1 if max_bytes else None)
    except OSError as error:
        raise UploadStagingError(f"Could not download {url}: {error}") from error

    return _stage_bytes(data, name, upload_dir, max_bytes)[0]


# Host names that must never be fetched even though they technically
# resolve: internal service naming conventions and the cloud metadata
# endpoints (AWS/GCP/Oracle). A request here would return internal
# content, which is exactly what an SSRF probe wants.
_LOCAL_HOST_NAMES = frozenset({"localhost"})
_LOCAL_HOST_SUFFIXES = (".localhost", ".local", ".internal")


def validate_url_safety(url: str) -> None:
    """Raise :class:`UploadStagingError` unless ``url`` is safe to fetch.

    The rules: https only, no embedded ``user:pass@`` credentials, and a
    public host — private/reserved IP literals are rejected outright, and
    DNS names must resolve to public addresses too, so a friendly-looking
    name cannot mask an internal target. Redirects get the same treatment
    via :class:`_RedirectGuard`; a single check on the entry URL would be
    too easy to bypass with one hop.
    """
    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise UploadStagingError(f"Only https URLs can be fetched, got scheme {parsed.scheme!r}")
    if parsed.username or parsed.password:
        raise UploadStagingError(f"URL must not embed credentials: {url}")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise UploadStagingError(f"URL has no host to validate: {url}")
    if not _is_public_host(host):
        raise UploadStagingError(f"Refusing to fetch a non-public host: {host}")


def _is_public_host(host: str) -> bool:
    """True when ``host`` is a public DNS name or a public IP literal."""
    if host in _LOCAL_HOST_NAMES or host.endswith(_LOCAL_HOST_SUFFIXES):
        return False
    try:
        addresses = [ipaddress.ip_address(host)]  # IP literal, no DNS needed
    except ValueError:
        try:
            addresses = [
                ipaddress.ip_address(info[4][0]) for info in socket.getaddrinfo(host, None)
            ]
        except (OSError, ValueError):
            return False  # unresolvable host: fail closed
    return bool(addresses) and all(address.is_global for address in addresses)


class _RedirectGuard(HTTPRedirectHandler):
    """Redirect handler that re-runs :func:`validate_url_safety` on every hop."""

    def redirect_request(  # stdlib signature, don't slim it down
        self,
        req: Request,
        fp: Any,
        code: Any,
        msg: Any,
        headers: Any,
        newurl: str,
    ) -> Request | None:
        validate_url_safety(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = build_opener(_RedirectGuard())


def _check_size(size: int, name: str, max_bytes: int) -> None:
    """Raise when ``size`` exceeds the configured limit."""
    if max_bytes and size > max_bytes:
        raise FileTooLargeError(
            f"{name} is {size} bytes; the limit is {max_bytes} bytes (INGEST_MAX_FILE_MB)"
        )
