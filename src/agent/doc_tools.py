"""Read-only reference document catalog and LangChain tools for dfdl_agent_author.

Supports indexing one or more ``--docs-dir`` folders containing format
specifications (``.pdf``, ``.docx``, ``.html``, ``.htm``, ``.md``, ``.txt``,
``.csv``, ``.json``, ``.xml``, ``.xsd``) with enforced size/count/read limits,
``pdfplumber`` + ``pypdf`` PDF table/text extraction, and zero-dependency BM25
search so DeepAgent pulls exact spec sections on demand without flooding context.
"""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import re
from typing import Any, Sequence

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Guardrail Limits (User-configured defaults)
# ---------------------------------------------------------------------------

DEFAULT_ALLOWED_EXTENSIONS: tuple[str, ...] = (
    ".pdf",
    ".docx",
    ".html",
    ".htm",
    ".md",
    ".txt",
    ".csv",
    ".json",
    ".xml",
    ".xsd",
)


class DocLimits(BaseModel):
    """Hard safety and context-budget limits for reference document ingestion."""

    max_file_bytes: int = 50 * 1024 * 1024  # 50 MB per file (supports large ICDs/PDFs)
    max_files: int = 300  # max indexed files across all --docs-dir folders
    max_read_chars: int = 8_000  # max characters returned per read_reference_doc call
    max_pdf_pages_per_call: int = 5  # max PDF pages returned in a single page-range read
    max_total_extracted_bytes: int = 10 * 1024 * 1024  # 10 MB total extracted text cap
    chunk_chars: int = 1_600  # target BM25 chunk size
    chunk_overlap: int = 200
    allowed_extensions: tuple[str, ...] = DEFAULT_ALLOWED_EXTENSIONS


class DocChunk(BaseModel):
    """Normalized searchable chunk extracted from a reference document."""

    doc_id: str  # POSIX relative key exposed to tools (e.g. 'icd/header.pdf')
    locator: str  # e.g. 'page 3' or 'section 1'
    page_number: int | None = None
    text: str


class DocEntry(BaseModel):
    """Metadata and extracted page/section content for a single indexed document."""

    doc_id: str
    root_dir: str
    absolute_path: str
    extension: str
    size_bytes: int
    unit_label: str  # 'page' for PDF, 'section' for text/HTML/DOCX
    pages: list[str] = Field(default_factory=list)
    extractor: str = "text"
    truncated: bool = False
    error: str | None = None

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def extracted_chars(self) -> int:
        return sum(len(p) for p in self.pages)


# ---------------------------------------------------------------------------
# Helpers: Tokenization, Markdown tables, Chunking
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


def _rows_to_markdown(rows: Sequence[Sequence[Any]]) -> str:
    """Render extracted table rows as a compact Markdown pipe table."""
    cleaned_rows: list[list[str]] = []
    max_cols = 0
    for row in rows:
        cells = [
            re.sub(r"\s+", " ", str(c or "")).replace("|", "\\|").strip()
            for c in row
        ]
        if any(cells):
            cleaned_rows.append(cells)
            max_cols = max(max_cols, len(cells))
    if not cleaned_rows or max_cols == 0:
        return ""
    padded = [r + [""] * (max_cols - len(r)) for r in cleaned_rows]
    header = "| " + " | ".join(padded[0]) + " |"
    sep = "| " + " | ".join(["---"] * max_cols) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, sep, *body])


def _chunk_text(text: str, *, chunk_chars: int, chunk_overlap: int) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= chunk_chars:
        return [stripped]
    chunks: list[str] = []
    step = max(1, chunk_chars - chunk_overlap)
    start = 0
    while start < len(stripped):
        end = start + chunk_chars
        piece = stripped[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(stripped):
            break
        start += step
    return chunks


# ---------------------------------------------------------------------------
# Format Extractors (pdfplumber + pypdf, python-docx, BeautifulSoup, UTF-8)
# ---------------------------------------------------------------------------


def _extract_pdf(path: Path) -> tuple[list[str], str]:
    """Extract PDF pages using ``pdfplumber`` (text + tables) with ``pypdf`` fallback."""
    pages: list[str] = []
    used_plumber = False
    used_pypdf = False

    plumber_pages: list[str] | None = None
    try:
        import pdfplumber  # type: ignore[import-not-found]

        with pdfplumber.open(str(path)) as pdf:
            plumber_pages = []
            for page in pdf.pages:
                parts: list[str] = []
                text = (page.extract_text() or "").strip()
                if text:
                    parts.append(text)
                for table in page.extract_tables() or []:
                    md = _rows_to_markdown(table)
                    if md:
                        parts.append(md)
                plumber_pages.append("\n\n".join(parts))
            used_plumber = True
    except Exception:
        plumber_pages = None

    pypdf_pages: list[str] | None = None
    need_pypdf = plumber_pages is None or any(not p.strip() for p in plumber_pages)
    if need_pypdf:
        try:
            from pypdf import PdfReader  # type: ignore[import-not-found]

            reader = PdfReader(str(path))
            pypdf_pages = [(p.extract_text() or "").strip() for p in reader.pages]
            used_pypdf = True
        except Exception:
            pypdf_pages = None

    if plumber_pages is None and pypdf_pages is None:
        raise RuntimeError(
            "Unable to extract PDF: install 'pdfplumber' and 'pypdf' in the environment."
        )

    if plumber_pages is not None:
        for idx, text in enumerate(plumber_pages):
            if text.strip():
                pages.append(text)
            elif pypdf_pages is not None and idx < len(pypdf_pages):
                pages.append(pypdf_pages[idx])
            else:
                pages.append("")
    elif pypdf_pages is not None:
        pages = pypdf_pages

    if used_plumber and used_pypdf:
        mode = "pdfplumber+pypdf"
    elif used_plumber:
        mode = "pdfplumber"
    else:
        mode = "pypdf"
    return pages, mode


def _extract_docx(path: Path) -> tuple[list[str], str]:
    """Extract paragraphs and Markdown-formatted tables from a ``.docx`` file."""
    from docx import Document  # type: ignore[import-not-found]

    doc = Document(str(path))
    blocks: list[str] = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if "heading" in style_name:
            blocks.append(f"## {text}")
        else:
            blocks.append(text)

    for table in doc.tables:
        rows = [[cell.text for cell in row.cells] for row in table.rows]
        md = _rows_to_markdown(rows)
        if md:
            blocks.append(md)

    combined = "\n\n".join(blocks)
    return ([combined] if combined else [""]), "python-docx"


def _extract_html(path: Path) -> tuple[list[str], str]:
    """Extract clean prose and Markdown tables from an ``.html``/``.htm`` file."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    from bs4 import BeautifulSoup  # type: ignore[import-not-found]

    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer"]):
        tag.decompose()

    # Convert HTML tables inline into Markdown tables before flattening text
    for table in soup.find_all("table"):
        rows: list[list[str]] = []
        for tr in table.find_all("tr"):
            cells = [td.get_text(" ", strip=True) for td in tr.find_all(["th", "td"])]
            if cells:
                rows.append(cells)
        md = _rows_to_markdown(rows)
        table.replace_with(soup.new_string(f"\n\n{md}\n\n" if md else ""))

    text = soup.get_text("\n")
    cleaned = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    return ([cleaned] if cleaned else [""]), "beautifulsoup4"


def _extract_plain_text(path: Path) -> tuple[list[str], str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    return [text], "text"


def _extract_document(path: Path, ext: str) -> tuple[list[str], str, str]:
    if ext == ".pdf":
        pages, mode = _extract_pdf(path)
        return pages, mode, "page"
    if ext == ".docx":
        pages, mode = _extract_docx(path)
        return pages, mode, "section"
    if ext in (".html", ".htm"):
        pages, mode = _extract_html(path)
        return pages, mode, "section"
    pages, mode = _extract_plain_text(path)
    return pages, mode, "section"


# ---------------------------------------------------------------------------
# Zero-Dependency BM25 Index over Reference Document Chunks
# ---------------------------------------------------------------------------


class _SimpleBM25:
    def __init__(self, texts: list[str], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        df: Counter[str] = Counter()

        for text in texts:
            tokens = _tokenize(text)
            counts = Counter(tokens)
            self.doc_freqs.append(counts)
            self.doc_lens.append(len(tokens))
            for tok in counts:
                df[tok] += 1

        self.num_docs = len(texts)
        self.avg_dl = (sum(self.doc_lens) / self.num_docs) if self.num_docs else 1.0
        self.idf: dict[str, float] = {
            tok: math.log(1.0 + (self.num_docs - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }

    def score_all(self, query: str) -> list[float]:
        q_tokens = _tokenize(query)
        if not q_tokens or self.num_docs == 0:
            return [0.0] * self.num_docs
        scores: list[float] = []
        for counts, dl in zip(self.doc_freqs, self.doc_lens):
            total = 0.0
            norm = self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
            for tok in q_tokens:
                tf = counts.get(tok, 0)
                if tf == 0:
                    continue
                total += self.idf.get(tok, 0.0) * (tf * (self.k1 + 1.0)) / (tf + norm)
            scores.append(total)
        return scores


# ---------------------------------------------------------------------------
# DocCatalog
# ---------------------------------------------------------------------------


class DocCatalog:
    """Read-only catalog of reference specification documents with enforced limits."""

    def __init__(
        self,
        entries: list[DocEntry],
        chunks: list[DocChunk],
        *,
        limits: DocLimits | None = None,
        skipped: list[str] | None = None,
    ) -> None:
        self.limits = limits or DocLimits()
        self.entries: list[DocEntry] = entries
        self._by_id: dict[str, DocEntry] = {e.doc_id: e for e in entries}
        self.chunks: list[DocChunk] = chunks
        self.skipped: list[str] = list(skipped or [])
        self._bm25 = _SimpleBM25([f"{c.doc_id} {c.locator}\n{c.text}" for c in chunks])

    @classmethod
    def from_dirs(
        cls,
        docs_dirs: Sequence[Path | str],
        *,
        limits: DocLimits | None = None,
    ) -> "DocCatalog":
        cfg = limits or DocLimits()
        allowed = {ext.lower() for ext in cfg.allowed_extensions}
        entries: list[DocEntry] = []
        chunks: list[DocChunk] = []
        skipped: list[str] = []
        seen_ids: set[str] = set()
        total_bytes = 0

        for raw_dir in docs_dirs:
            root = Path(raw_dir).expanduser().resolve()
            if not root.is_dir():
                raise FileNotFoundError(f"Reference docs directory not found: {root}")

            for candidate in sorted(root.rglob("*")):
                if len(entries) >= cfg.max_files:
                    skipped.append(
                        f"Reached max_files limit ({cfg.max_files}); remaining files ignored."
                    )
                    break

                if not candidate.is_file():
                    continue
                resolved = candidate.resolve()
                if root not in resolved.parents:
                    skipped.append(f"{candidate.name}: symlink escapes docs_dir")
                    continue

                rel = candidate.relative_to(root)
                if any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
                    continue

                ext = candidate.suffix.lower()
                if ext not in allowed:
                    continue

                size_bytes = candidate.stat().st_size
                if size_bytes > cfg.max_file_bytes:
                    skipped.append(
                        f"{rel.as_posix()}: exceeds max_file_bytes "
                        f"({size_bytes} > {cfg.max_file_bytes})"
                    )
                    continue

                doc_id = rel.as_posix()
                if len(docs_dirs) > 1 or doc_id in seen_ids:
                    doc_id = f"{root.name}/{rel.as_posix()}"
                counter = 2
                base_id = doc_id
                while doc_id in seen_ids:
                    doc_id = f"{base_id}#{counter}"
                    counter += 1
                seen_ids.add(doc_id)

                if total_bytes >= cfg.max_total_extracted_bytes:
                    skipped.append(
                        f"{doc_id}: total extracted text cap reached "
                        f"({cfg.max_total_extracted_bytes} bytes)"
                    )
                    continue

                try:
                    pages, extractor, unit_label = _extract_document(resolved, ext)
                except Exception as exc:  # noqa: BLE001 - isolate bad files per doc
                    entries.append(
                        DocEntry(
                            doc_id=doc_id,
                            root_dir=str(root),
                            absolute_path=str(resolved),
                            extension=ext,
                            size_bytes=size_bytes,
                            unit_label="page" if ext == ".pdf" else "section",
                            pages=[],
                            extractor="error",
                            error=f"{type(exc).__name__}: {exc}",
                        )
                    )
                    continue

                # Apply remaining total extracted text budget
                remaining = cfg.max_total_extracted_bytes - total_bytes
                kept_pages: list[str] = []
                truncated = False
                for p_text in pages:
                    encoded_len = len(p_text.encode("utf-8"))
                    if remaining <= 0:
                        truncated = True
                        break
                    if encoded_len > remaining:
                        kept_pages.append(p_text[:remaining])
                        total_bytes += remaining
                        remaining = 0
                        truncated = True
                        break
                    kept_pages.append(p_text)
                    total_bytes += encoded_len
                    remaining -= encoded_len

                entry = DocEntry(
                    doc_id=doc_id,
                    root_dir=str(root),
                    absolute_path=str(resolved),
                    extension=ext,
                    size_bytes=size_bytes,
                    unit_label=unit_label,
                    pages=kept_pages,
                    extractor=extractor,
                    truncated=truncated,
                )
                entries.append(entry)

                for idx, p_text in enumerate(kept_pages, start=1):
                    locator = f"{unit_label} {idx}"
                    for piece in _chunk_text(
                        p_text,
                        chunk_chars=cfg.chunk_chars,
                        chunk_overlap=cfg.chunk_overlap,
                    ):
                        chunks.append(
                            DocChunk(
                                doc_id=doc_id,
                                locator=locator,
                                page_number=idx,
                                text=piece,
                            )
                        )

        return cls(entries, chunks, limits=cfg, skipped=skipped)

    def get(self, relative_path: str) -> DocEntry | None:
        normalized = relative_path.strip().lstrip("/").replace("\\", "/")
        return self._by_id.get(normalized)

    def list_summary(self) -> str:
        if not self.entries:
            return "(no reference documents indexed)"
        lines: list[str] = []
        for e in self.entries:
            size_kb = max(1, round(e.size_bytes / 1024))
            status = f"error={e.error}" if e.error else (
                f"{e.page_count} {e.unit_label}(s), {e.extracted_chars} chars, "
                f"extractor={e.extractor}"
            )
            trunc = " [truncated]" if e.truncated else ""
            lines.append(f"- {e.doc_id} ({e.extension}, {size_kb} KB): {status}{trunc}")
        if self.skipped:
            lines.append(f"Skipped ({len(self.skipped)}): " + "; ".join(self.skipped[:5]))
        return "\n".join(lines)

    def manifest_summary(self, max_items: int = 25) -> str:
        if not self.entries:
            return ""
        lines = [
            f"- {e.doc_id} ({e.page_count} {e.unit_label}(s), {e.extractor})"
            for e in self.entries[:max_items]
        ]
        if len(self.entries) > max_items:
            lines.append(f"- ... and {len(self.entries) - max_items} more (use list_reference_docs)")
        return "\n".join(lines)

    def search(self, query: str, *, k: int = 5) -> list[tuple[DocChunk, float]]:
        if not self.chunks or not query.strip():
            return []
        scores = self._bm25.score_all(query)
        ranked = sorted(
            zip(self.chunks, scores),
            key=lambda pair: pair[1],
            reverse=True,
        )
        return [(chunk, score) for chunk, score in ranked[: max(1, k)] if score > 0.0]

    def read(
        self,
        relative_path: str,
        *,
        page: int | None = None,
        num_pages: int | None = None,
        offset: int = 0,
        limit_chars: int | None = None,
    ) -> str:
        entry = self.get(relative_path)
        if entry is None:
            return f"Reference document not found: {relative_path}"
        if entry.error:
            return f"Failed to read {entry.doc_id}: {entry.error}"
        if not entry.pages:
            return f"{entry.doc_id}: (empty document)"

        cap = min(
            int(limit_chars if limit_chars is not None else self.limits.max_read_chars),
            self.limits.max_read_chars,
        )
        cap = max(1, cap)
        start_offset = max(0, offset)

        if page is not None:
            if page < 1 or page > entry.page_count:
                return (
                    f"{entry.doc_id}: page {page} out of range (1..{entry.page_count})"
                )
            span = max(1, min(num_pages or 1, self.limits.max_pdf_pages_per_call))
            end_page = min(entry.page_count, page + span - 1)
            blocks = [
                f"=== {entry.doc_id} [{entry.unit_label} {p}/{entry.page_count}] ===\n"
                f"{entry.pages[p - 1]}"
                for p in range(page, end_page + 1)
            ]
            combined = "\n\n".join(blocks)
        else:
            combined = "\n\n".join(
                f"=== {entry.doc_id} [{entry.unit_label} {idx}/{entry.page_count}] ===\n{text}"
                if entry.page_count > 1
                else text
                for idx, text in enumerate(entry.pages, start=1)
            )

        total_len = len(combined)
        sliced = combined[start_offset : start_offset + cap]
        next_offset = start_offset + len(sliced)
        has_more = next_offset < total_len

        header = (
            f"[doc={entry.doc_id} chars={start_offset}..{next_offset}/{total_len}"
            f"{' more=true next_offset=' + str(next_offset) if has_more else ' more=false'}]"
        )
        return f"{header}\n{sliced}"


# ---------------------------------------------------------------------------
# LangChain Tool Factory
# ---------------------------------------------------------------------------


class _SearchDocsInput(BaseModel):
    query: str = Field(description="Keywords or field names to search across reference docs.")
    k: int = Field(default=5, ge=1, le=15, description="Maximum number of chunks to return.")


class _ReadDocInput(BaseModel):
    relative_path: str = Field(
        description="Document id returned by list_reference_docs or search_reference_docs."
    )
    page: int | None = Field(
        default=None,
        description="Optional 1-indexed starting page/section number.",
    )
    num_pages: int | None = Field(
        default=None,
        description="Optional number of pages to read (capped by max_pdf_pages_per_call=5).",
    )
    offset: int = Field(
        default=0,
        ge=0,
        description="Character offset for paging through long sections.",
    )
    limit_chars: int = Field(
        default=8_000,
        ge=1,
        le=8_000,
        description="Maximum characters to return (hard-capped at 8,000).",
    )


def create_reference_doc_tools(catalog: DocCatalog) -> list[BaseTool]:
    """Create read-only LangChain tools over a ``DocCatalog``."""

    def _list_reference_docs() -> str:
        return catalog.list_summary()

    def _search_reference_docs(query: str, k: int = 5) -> str:
        hits = catalog.search(query, k=k)
        if not hits:
            return f"No matching reference doc excerpts found for query: {query!r}"
        lines: list[str] = []
        for idx, (chunk, score) in enumerate(hits, start=1):
            preview = chunk.text[:600].strip()
            lines.append(
                f"[{idx}] {chunk.doc_id} ({chunk.locator}, score={score:.2f})\n{preview}"
            )
        return "\n\n---\n\n".join(lines)

    def _read_reference_doc(
        relative_path: str,
        page: int | None = None,
        num_pages: int | None = None,
        offset: int = 0,
        limit_chars: int = 8_000,
    ) -> str:
        return catalog.read(
            relative_path,
            page=page,
            num_pages=num_pages,
            offset=offset,
            limit_chars=limit_chars,
        )

    return [
        StructuredTool.from_function(
            func=_list_reference_docs,
            name="list_reference_docs",
            description=(
                "List all indexed read-only reference specification documents "
                "(PDF, DOCX, HTML, MD, TXT, CSV, JSON, XML) with page/section counts."
            ),
        ),
        StructuredTool.from_function(
            func=_search_reference_docs,
            name="search_reference_docs",
            description=(
                "Search across all indexed reference documents using BM25 to locate "
                "field tables, bit offsets, enumerations, or protocol rules."
            ),
            args_schema=_SearchDocsInput,
        ),
        StructuredTool.from_function(
            func=_read_reference_doc,
            name="read_reference_doc",
            description=(
                "Read a bounded slice (up to 8,000 chars / 5 PDF pages) of a single "
                "reference document by its doc_id from list_reference_docs."
            ),
            args_schema=_ReadDocInput,
        ),
    ]