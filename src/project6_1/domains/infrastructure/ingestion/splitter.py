"""Table-aware recursive character splitter.

Plain text is split on a hierarchy of natural boundaries (paragraphs,
lines, sentences, words) down to character level, with character overlap
between consecutive chunks. Markdown tables are kept semantically
intact: small tables stay whole, large ones are split by rows with the
header block repeated on every chunk so no chunk loses its columns.
"""

from __future__ import annotations

import re

from ....core.config.settings import AppSettings
from ....core.logging.setup import get_logger
from ...interfaces.ingestion.base import BaseSplitter, Chunk, Document
from .shared import document_id

_SEPARATORS = ("\n\n", "\n", ". ", " ", "")

# Matches common document section headings: Markdown (# Title), Roman numerals
# (I. Introduction), lettered subsections (A. Recruitment and use), or
# standalone top-level labels like "Summary".
_SECTION_HEADING_RE = re.compile(
    r"^(?:"
    r"#{1,6}\s+(?P<md>.+)"
    r"|(?P<roman>[IVXLC]+\.\s+[A-Z][^\n]{2,110})"
    r"|(?P<letter>[A-Z]\.\s+[A-Z][^\n]{2,110})"
    r"|(?P<standalone>Summary|Abstract|Introduction|Conclusion|Conclusions|Recommendations)"
    r")$"
)

# Minimum target chunk length (~128 tokens at ~4 chars/token) before folding a
# trailing orphan tail into its predecessor when overlap is enabled.
_MIN_TAIL_CHARS = 520
# Hard cap (~460 tokens) so folding a trailing tail never pushes dense chunks
# over 512 tokens.
_MAX_MERGED_TAIL_CHARS = 1850


def _detect_section_heading(text: str) -> str | None:
    """Return the last section heading line found in ``text``, if any."""
    found: str | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or len(line) > 120:
            continue
        match = _SECTION_HEADING_RE.match(line)
        if match:
            heading = (
                match.group("md")
                or match.group("roman")
                or match.group("letter")
                or match.group("standalone")
            )
            if heading:
                found = heading.strip()
    return found


def _trailing_overlap_snippet(text: str, overlap_chars: int) -> str:
    """Return the last ~``overlap_chars`` of ``text`` snapped to a word boundary."""
    if overlap_chars <= 0 or not text:
        return ""
    if len(text) <= overlap_chars:
        return text.strip()
    snippet = text[-overlap_chars:]
    # Snap forward to the first whitespace so we never start mid-word.
    first_space = snippet.find(" ")
    if 0 < first_space < len(snippet) // 2:
        snippet = snippet[first_space + 1 :]
    return snippet.strip()


class RecursiveSplitter(BaseSplitter):
    """Recursive character splitter with table header repetition."""

    def __init__(self, settings: AppSettings) -> None:
        self._size = max(settings.ingest_chunk_size, 50)
        self._overlap = min(settings.ingest_chunk_overlap, self._size // 2)
        self._log = get_logger().bind(splitter="recursive")

    def split(self, documents: list[Document]) -> list[Chunk]:
        """Split documents into chunks, preserving and enriching metadata."""
        chunks: list[Chunk] = []
        # Track previous page tail and active section per source so multi-page
        # PDFs keep overlap across page breaks and inherit section headings.
        prev_page_by_source: dict[str, tuple[int, str]] = {}
        active_section_by_source: dict[str, str] = {}

        for document in documents:
            doc_meta = document["metadata"]
            source_name = str(doc_meta.get("source", ""))
            kind = str(doc_meta.get("kind", "text"))
            page = doc_meta.get("page")

            cross_page_prefix = ""
            if (
                self._overlap > 0
                and kind == "text"
                and isinstance(page, int)
                and not isinstance(page, bool)
                and source_name in prev_page_by_source
            ):
                prev_page, prev_tail = prev_page_by_source[source_name]
                if page == prev_page + 1 and prev_tail:
                    cross_page_prefix = prev_tail

            pieces = self._pieces_for(document, prefix=cross_page_prefix)
            if not pieces:
                continue

            # Remember the end of this page for the next sequential page.
            if kind == "text" and isinstance(page, int) and not isinstance(page, bool):
                prev_page_by_source[source_name] = (
                    page,
                    _trailing_overlap_snippet(pieces[-1], self._overlap),
                )

            current_section = active_section_by_source.get(source_name)
            for index, text in enumerate(pieces):
                detected = _detect_section_heading(text)
                if detected is not None:
                    current_section = detected
                    active_section_by_source[source_name] = detected

                metadata = {
                    **doc_meta,
                    "parent_document_id": document["id"],
                    "chunk_index": index,
                    "chunk_count": len(pieces),
                }
                if current_section is not None:
                    metadata["section"] = current_section
                elif isinstance(page, int) and page == 1:
                    metadata["section"] = "Document Header"

                chunks.append(
                    Chunk(
                        id=document_id(document["id"], index, text),
                        text=text,
                        metadata=metadata,
                    )
                )
        self._log.info("split_documents", documents=len(documents), chunks=len(chunks))
        return chunks

    # ---- dispatch -----------------------------------------------------------

    def _pieces_for(self, document: Document, *, prefix: str = "") -> list[str]:
        """Choose the splitting strategy for one document."""
        content = document["content"].strip()
        if not content:
            return []
        if document["metadata"].get("kind") == "table":
            return self._split_table(content)
        if prefix:
            content = f"{prefix}\n\n{content}"
        return self._split_text(content)

    # ---- plain text ---------------------------------------------------------

    def _split_text(self, text: str, separators: tuple[str, ...] = _SEPARATORS) -> list[str]:
        """Recursively break ``text`` into size-bounded units, then merge once with overlap."""
        separator, remaining = self._pick_separator(text, separators)
        units = self._atomic_units(text, separator, remaining)
        if not units:
            return []
        joiner = separator if separator else ""
        return self._merge(units, joiner)

    def _atomic_units(
        self,
        text: str,
        separator: str,
        remaining: tuple[str, ...],
    ) -> list[str]:
        """Break ``text`` into natural units each <= ``self._size`` characters."""
        splits = text.split(separator) if separator else list(text)
        units: list[str] = []
        for index, raw_part in enumerate(splits):
            part = raw_part.strip()
            if not part:
                continue
            # Preserve sentence periods when splitting on ". ".
            if separator == ". " and index < len(splits) - 1 and not part.endswith("."):
                part = f"{part}."
            if len(part) <= self._size:
                units.append(part)
                continue
            next_seps = remaining or _SEPARATORS[1:]
            next_sep, next_rem = self._pick_separator(part, next_seps)
            if next_sep == "" and not next_rem:
                for start in range(0, len(part), self._size):
                    units.append(part[start : start + self._size])
            else:
                units.extend(self._atomic_units(part, next_sep, next_rem))
        return units

    def _pick_separator(
        self, text: str, separators: tuple[str, ...]
    ) -> tuple[str, tuple[str, ...]]:
        """Return the first separator that occurs in ``text`` plus the rest."""
        for index, separator in enumerate(separators):
            if separator == "":
                return "", ()
            if separator in text:
                return separator, separators[index + 1 :]
        return "", ()

    def _merge(self, pieces: list[str], separator: str) -> list[str]:
        """Join small pieces into chunks up to the size limit, with bounded overlap.

        Every piece fits ``self._size`` already (larger ones were split
        recursively before reaching here), so a chunk always assembles
        complete pieces — text is never cut mid-word at this stage.
        """
        chunks: list[str] = []
        current: list[str] = []
        current_len = 0
        joiner = separator if separator else ""
        sep_len = len(joiner)

        for piece in pieces:
            extra = len(piece) + (sep_len if current else 0)
            if current and current_len + extra > self._size:
                chunks.append(joiner.join(current).strip())
                current, current_len = self._overlap_tail(current, joiner)
                # If overlap + next piece still overflows, trim overlap so chunk fits.
                while current and current_len + sep_len + len(piece) > self._size:
                    if len(current) == 1:
                        budget = self._size - len(piece) - sep_len
                        if budget >= 20:
                            trimmed = _trailing_overlap_snippet(current[0], budget)
                            current = [trimmed] if trimmed else []
                            current_len = len(trimmed)
                        else:
                            current, current_len = [], 0
                        break
                    removed = current.pop(0)
                    current_len = max(0, current_len - len(removed) - sep_len)
            current.append(piece)
            current_len += len(piece) + (sep_len if len(current) > 1 else 0)

        if current:
            chunks.append(joiner.join(current).strip())
        chunks = [chunk for chunk in chunks if chunk]
        if self._overlap > 0 and len(chunks) >= 2:
            chunks = self._fold_tiny_tail(chunks, joiner)
        return chunks

    def _fold_tiny_tail(self, chunks: list[str], separator: str) -> list[str]:
        """Merge an undersized final tail chunk into its predecessor when safe.

        Prevents tiny trailing fragments (<128 tokens) from becoming context-poor
        orphan chunks, while keeping the merged chunk safely below 512 tokens.
        """
        min_tail = min(_MIN_TAIL_CHARS, self._size // 2)
        last = chunks[-1]
        if len(last) >= min_tail:
            return chunks

        prev = chunks[-2]
        # Strip any overlapping prefix already present at the end of ``prev``.
        overlap_len = 0
        max_k = min(len(prev), len(last))
        for k in range(max_k, 0, -1):
            if prev.endswith(last[:k]):
                overlap_len = k
                break
        novel = last[overlap_len:].lstrip()
        if not novel:
            return chunks[:-1]

        max_merged = min(int(self._size * 1.35), _MAX_MERGED_TAIL_CHARS)
        joiner = separator if separator else ""
        candidate = f"{prev}{joiner}{novel}".strip() if joiner else f"{prev} {novel}".strip()
        if len(candidate) <= max_merged:
            return [*chunks[:-2], candidate]
        return chunks

    def _overlap_tail(self, pieces: list[str], separator: str) -> tuple[list[str], int]:
        """Take trailing context bounded by ``self._overlap`` chars."""
        if self._overlap <= 0 or not pieces:
            return [], 0
        tail: list[str] = []
        total = 0
        for piece in reversed(pieces):
            candidate = len(piece) + (len(separator) if tail else 0)
            if total + candidate > self._overlap:
                if not tail:
                    snippet = _trailing_overlap_snippet(piece, self._overlap)
                    if snippet:
                        return [snippet], len(snippet)
                break
            tail.insert(0, piece)
            total += candidate
        return tail, total

    # ---- markdown tables ----------------------------------------------------

    def _split_table(self, content: str) -> list[str]:
        """Split a markdown table by rows, repeating the header on each chunk."""
        lines = content.splitlines()
        if len(lines) < 2:
            return [content] if content.strip() else []

        if len(content) <= self._size:
            return [content]

        header_block = "\n".join(lines[:2])  # header row + |---| divider
        if len(header_block) + 2 > self._size:
            # Degenerate table (huge header): fall back to text splitting.
            return self._split_text(content)

        chunks: list[str] = []
        rows: list[str] = []
        rows_len = 0
        for line in lines[2:]:
            if rows and rows_len + len(line) + 1 + len(header_block) > self._size:
                chunks.append("\n".join([header_block, *rows]))
                rows, rows_len = [], 0
            rows.append(line)
            rows_len += len(line) + 1
        if rows:
            chunks.append("\n".join([header_block, *rows]))
        return [chunk for chunk in chunks if chunk.strip()]
