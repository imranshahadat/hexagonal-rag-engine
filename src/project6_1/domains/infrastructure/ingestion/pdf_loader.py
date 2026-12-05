"""PDF loader: text and table extraction with pymupdf, optional OCR.

Strategy per page (document order is preserved):

1. **Tables** — ``page.find_tables()`` detects ruled and borderless
   tables; each becomes a markdown :class:`Document` (``kind="table"``).
2. **Text** — text blocks lying inside a table bbox are skipped (they
   are table cell text); the rest are joined in reading order
   (``kind="text"``).
3. **Image-only pages** — a page with no text layer and no tables (a
   scan) is rasterized and OCR'd when ``INGEST_ENABLE_OCR`` is true
   (``kind="ocr"``). Without OCR (or when the ``tesseract`` binary is
   missing) the page yields nothing and is logged.

OCR needs the ``tesseract`` executable on PATH (``pytesseract`` only
drives it); its language packs must cover ``INGEST_OCR_LANGUAGE``.
"""

from __future__ import annotations

import io
import re
from collections import Counter
from typing import Any

import pymupdf

from ....core.config.settings import AppSettings, get_settings
from ....core.exceptions.ingestion import DocumentLoadError
from ....core.logging.setup import get_logger
from ...interfaces.ingestion.base import BaseLoader, Document, SourceFile
from .shared import document_id, file_fingerprint

# A text block overlapping a table bbox by this share of its area counts
# as table content (bboxes can undershoot the drawn grid slightly).
_TABLE_OVERLAP_SHARE = 0.5

# Table bboxes are grown by this many points per side before overlap tests.
_TABLE_BBOX_PAD = 6.0

# Cap on how many unreadable page numbers are listed in one log record.
_MAX_UNREADABLE_PAGES_LOGGED = 20

# Top / bottom fractional page margins scanned for repeating running headers/footers.
_TOP_MARGIN_RATIO = 0.085
_BOTTOM_MARGIN_RATIO = 0.93
_MIN_PAGES_FOR_BOILERPLATE = 3

# Decorative horizontal rules (e.g., footnote separator "__________________").
_RULE_LINE_RE = re.compile(r"^[_\-─━=]{5,}$")
# Barcode/control markers like "*2613343*" found in bottom PDF margins.
_BARCODE_LINE_RE = re.compile(r"^\*[A-Za-z0-9\-]+\*$")
# Structural line starts that should keep a newline rather than being unwrapped.
_STRUCTURAL_START_RE = re.compile(
    r"^(?:"
    r"\d{1,3}\.\s+"  # numbered paragraphs / items
    r"|\d{1,3}\s{2,}\S"  # numbered footnotes ("1  The Haqqani...")
    r"|[IVXLC]+\.\s+"  # Roman-numeral headings ("I. Introduction")
    r"|[A-Z]\.\s+"  # lettered subheadings ("A. Recruitment and use")
    r"|[•\-*]\s+"  # bullet items
    r")"
)


def _margin_signature(line: str) -> str:
    """Normalize digits in a margin line so running page numbers match across pages."""
    return re.sub(r"\d+", "#", " ".join(line.split()))


def _unwrap_block_lines(raw_text: str) -> str:
    """Unwrap visual PDF line wraps inside a text block while preserving structure."""
    lines = [line.strip() for line in raw_text.splitlines()]
    kept = [line for line in lines if line and not _RULE_LINE_RE.fullmatch(line)]
    if not kept:
        return ""

    merged: list[str] = [kept[0]]
    for line in kept[1:]:
        prev = merged[-1]
        # Keep intentional breaks for structural items, headings, or key-value labels.
        if (
            _STRUCTURAL_START_RE.match(line)
            or prev.endswith(":")
            or (len(prev) <= 45 and not prev.endswith((",", ";", "-")) and prev[0].isupper() and line[0].isupper() and not prev.endswith("."))
        ):
            merged.append(line)
        elif prev.endswith("-") and len(prev) >= 2 and prev[-2].isalpha() and line[0].isalpha():
            # Preserve compound hyphens across line wraps (e.g., "south-\neastern" -> "south-eastern").
            merged[-1] = prev + line
        else:
            merged[-1] = f"{prev} {line}"
    return "\n".join(merged)


class PdfLoader(BaseLoader):
    """Loads text and tables from PDFs; OCRs scanned pages when enabled."""

    supported_extensions = ("pdf",)

    def __init__(self, settings: AppSettings | None = None) -> None:
        self._settings = settings or get_settings()
        self._log = get_logger().bind(loader="pdf")

    def load(self, source: SourceFile) -> list[Document]:
        """Parse a staged PDF into page-ordered text/table documents."""
        documents: list[Document] = []
        # Pages that produced no document at all (no text, no tables, and
        # either OCR off or OCR empty). A high count means the document is
        # likely a scan or unreadable — surfaced to the caller below.
        empty_pages: list[int] = []
        # Per-load content fingerprint: makes document IDs unique per file
        # even when two files share a name and identical text blocks.
        # Loaders are built per file (see the ingestion factory), so this
        # instance attribute is always set fresh by load().
        self._identity = file_fingerprint(source["path"])

        # pymupdf ships only partial type stubs; objects are kept as Any
        # at this boundary so the strict checker sees our types.
        pdf_doc: Any = None
        total_pages = 0
        try:
            pdf_doc = pymupdf.open(source["path"])
            total_pages = int(pdf_doc.page_count)
            boilerplate = self._detect_repeating_margin_lines(pdf_doc, total_pages)
            for page_number in range(1, total_pages + 1):
                page: Any = pdf_doc[page_number - 1]
                page_documents = self._load_page(page, page_number, source, boilerplate)
                if not page_documents:
                    empty_pages.append(page_number)
                documents.extend(page_documents)
        except DocumentLoadError:
            raise
        except Exception as error:  # pymupdf raises RuntimeError/ValueError on bad files
            raise DocumentLoadError(f"Could not parse PDF {source['filename']}: {error}") from error
        finally:
            if pdf_doc is not None:
                pdf_doc.close()

        self._log.info(
            "pdf_loaded",
            filename=source["filename"],
            documents=len(documents),
        )
        if empty_pages:
            # Users ingest "blank" documents and then wonder why search
            # returns nothing — say so, loudly, with which pages.
            self._log.warning(
                "pdf_pages_unreadable",
                filename=source["filename"],
                empty_pages=empty_pages[:_MAX_UNREADABLE_PAGES_LOGGED],
                empty_page_count=len(empty_pages),
                total_pages=total_pages,
                hint="pages had no extractable text/tables (scan? hidden layer?); "
                "enable INGEST_ENABLE_OCR or expect incomplete search results",
            )
        return documents

    def _detect_repeating_margin_lines(
        self, pdf_doc: Any, total_pages: int
    ) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
        """Detect running header/footer signatures repeated across >= 3 pages.

        Returns ``(header_sigs, footer_sigs, footer_tokens)``. Page 1 top margin
        is excluded from header stripping so cover/title metadata stays intact.
        """
        if total_pages < _MIN_PAGES_FOR_BOILERPLATE:
            return frozenset(), frozenset(), frozenset()

        header_counts: Counter[str] = Counter()
        footer_counts: Counter[str] = Counter()
        footer_token_counts: Counter[str] = Counter()

        for page_index in range(total_pages):
            page: Any = pdf_doc[page_index]
            page_height = float(page.rect.height) or 1.0
            seen_header: set[str] = set()
            seen_footer: set[str] = set()
            seen_tokens: set[str] = set()

            for block in page.get_text("blocks"):
                y0 = float(block[1])
                y1 = float(block[3])
                raw = str(block[4]).strip()
                if not raw:
                    continue
                lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
                if page_index >= 1 and y1 / page_height <= _TOP_MARGIN_RATIO:
                    for ln in lines:
                        seen_header.add(_margin_signature(ln))
                elif y0 / page_height >= _BOTTOM_MARGIN_RATIO:
                    for ln in lines:
                        seen_footer.add(_margin_signature(ln))
                        for token in ln.split():
                            if any(ch.isdigit() for ch in token) and len(token) >= 5:
                                seen_tokens.add(token)

            header_counts.update(seen_header)
            footer_counts.update(seen_footer)
            footer_token_counts.update(seen_tokens)

        threshold = max(_MIN_PAGES_FOR_BOILERPLATE, total_pages // 2)
        header_sigs = frozenset(sig for sig, count in header_counts.items() if count >= threshold)
        footer_sigs = frozenset(sig for sig, count in footer_counts.items() if count >= threshold)
        footer_tokens = frozenset(
            tok for tok, count in footer_token_counts.items() if count >= threshold
        )
        return header_sigs, footer_sigs, footer_tokens

    # ---- per-page extraction ------------------------------------------------

    def _load_page(
        self,
        page: Any,
        page_number: int,
        source: SourceFile,
        boilerplate: tuple[frozenset[str], frozenset[str], frozenset[str]] = (
            frozenset(),
            frozenset(),
            frozenset(),
        ),
    ) -> list[Document]:
        """Extract tables and text from one page, in document order."""
        meta = self._page_meta(source, page_number)
        documents: list[Document] = []

        tables: Any = page.find_tables()
        table_bboxes: list[Any] = [pymupdf.Rect(table.bbox) for table in tables.tables]

        for index, table in enumerate(tables.tables):
            markdown = str(table.to_markdown(clean=False))
            if markdown.strip():
                documents.append(
                    self._document(
                        markdown.strip(),
                        {
                            **meta,
                            "kind": "table",
                            "element_index": index,
                            "rows": int(table.row_count),
                            "cols": int(table.col_count),
                        },
                    )
                )

        documents.extend(self._extract_text(page, table_bboxes, meta, boilerplate))

        if not documents:
            # No text layer and no tables -> a scan or purely visual page.
            # OCR it when enabled; otherwise log and skip.
            documents.extend(self._ocr_page(page, meta, source, page_number))

        return documents

    def _ocr_page(
        self,
        page: Any,
        meta: dict[str, Any],
        source: SourceFile,
        page_number: int,
    ) -> list[Document]:
        """Rasterize an image-only page and OCR it, if OCR is enabled.

        Degrades gracefully: a missing ``pytesseract`` package or
        ``tesseract`` binary logs a warning and yields no documents
        instead of failing the whole ingestion.
        """
        if not self._settings.ingest_enable_ocr:
            self._log.warning(
                "page_skipped_no_text",
                filename=source["filename"],
                page=page_number,
            )
            return []

        try:
            import pytesseract
            from PIL import Image

            pixmap: Any = page.get_pixmap(dpi=self._settings.ingest_ocr_dpi)
            image = Image.open(io.BytesIO(pixmap.tobytes("png")))
            # pytesseract ships no type stubs; the default STRING output is
            # always text — normalize with str() so the rest is typed.
            ocr_text = str(
                pytesseract.image_to_string(  # pyright: ignore[reportUnknownMemberType]
                    image,
                    lang=self._settings.ingest_ocr_language,
                )
            )
        except Exception as error:
            self._log.warning(
                "ocr_unavailable",
                filename=source["filename"],
                page=page_number,
                error=f"{type(error).__name__}: {error}",
            )
            return []

        text = ocr_text.strip()
        if not text:
            self._log.info(
                "page_ocr_empty",
                filename=source["filename"],
                page=page_number,
            )
            return []

        self._log.info(
            "page_ocr_done",
            filename=source["filename"],
            page=page_number,
            chars=len(text),
        )
        return [self._document(text, {**meta, "kind": "ocr"})]

    def _extract_text(
        self,
        page: Any,
        table_bboxes: list[Any],
        meta: dict[str, Any],
        boilerplate: tuple[frozenset[str], frozenset[str], frozenset[str]] = (
            frozenset(),
            frozenset(),
            frozenset(),
        ),
    ) -> list[Document]:
        """Join non-table text blocks into one reading-order document."""
        header_sigs, footer_sigs, footer_tokens = boilerplate
        page_number = int(meta.get("page", 1))
        page_height = float(page.rect.height) or 1.0
        blocks: Any = page.get_text("blocks")
        kept: list[tuple[float, float, str]] = []
        for block in blocks:
            x0, y0, x1, y1, text = (
                float(block[0]),
                float(block[1]),
                float(block[2]),
                float(block[3]),
                str(block[4]),
            )
            if not text.strip():
                continue
            if _inside_any_table((x0, y0, x1, y1), table_bboxes):
                continue

            # Strip repeating running headers (pages 2+) and footers / barcodes.
            in_top_margin = page_number >= 2 and (y1 / page_height) <= _TOP_MARGIN_RATIO
            in_bottom_margin = (y0 / page_height) >= _BOTTOM_MARGIN_RATIO
            if in_top_margin or in_bottom_margin:
                filtered_lines: list[str] = []
                for raw_line in text.splitlines():
                    ln = raw_line.strip()
                    if not ln:
                        continue
                    sig = _margin_signature(ln)
                    if in_top_margin and sig in header_sigs:
                        continue
                    if in_bottom_margin and (
                        sig in footer_sigs
                        or _BARCODE_LINE_RE.fullmatch(ln)
                        or any(tok in ln for tok in footer_tokens)
                    ):
                        continue
                    filtered_lines.append(ln)
                text = "\n".join(filtered_lines)
                if not text.strip():
                    continue

            cleaned = _unwrap_block_lines(text)
            if not cleaned:
                continue
            kept.append((y0, x0, cleaned))

        if not kept:
            if blocks:
                # The page HAS a text layer, but every block was whitespace
                # or sat inside a table bbox — likely a hidden/empty layer.
                # Without this, the page silently contributes nothing.
                self._log.warning(
                    "page_text_whitespace_only",
                    filename=meta["source"],
                    page=meta["page"],
                    blocks=len(blocks),
                )
            return []

        kept.sort(key=lambda item: (round(item[0], 1), item[1]))
        content = "\n\n".join(text for _y, _x, text in kept)
        return [self._document(content, {**meta, "kind": "text"})]

    # ---- helpers ------------------------------------------------------------

    def _page_meta(self, source: SourceFile, page_number: int) -> dict[str, Any]:
        """Standard metadata keys every document on a page carries."""
        return {
            "source": source["filename"],
            "file_type": source["file_type"],
            "page": page_number,
        }

    def _document(self, content: str, metadata: dict[str, Any]) -> Document:
        """Build one Document with a deterministic, re-ingest-safe ID."""
        return Document(
            id=document_id(
                metadata["source"],
                content,
                metadata.get("page"),
                identity=getattr(self, "_identity", None),
            ),
            content=content,
            metadata=metadata,
        )


def _inside_any_table(
    block: tuple[float, float, float, float],
    table_bboxes: list[Any],
) -> bool:
    """True when a text block lies mostly inside a table bbox."""
    block_rect: Any = pymupdf.Rect(*block)
    block_area = float(block_rect.width) * float(block_rect.height)
    if block_area <= 0:
        return False
    for bbox in table_bboxes:
        padded = _pad(bbox, _TABLE_BBOX_PAD)
        intersection: Any = block_rect & padded  # empty rect when disjoint
        if intersection.is_empty:
            continue
        overlap = float(intersection.width) * float(intersection.height)
        if overlap / block_area >= _TABLE_OVERLAP_SHARE:
            return True
    return False


def _pad(rect: Any, margin: float) -> Any:
    """Grow a rect by ``margin`` points on every side."""
    return pymupdf.Rect(
        rect.x0 - margin,
        rect.y0 - margin,
        rect.x1 + margin,
        rect.y1 + margin,
    )
