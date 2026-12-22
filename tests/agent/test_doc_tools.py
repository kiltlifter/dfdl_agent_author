"""Unit tests for src/agent/doc_tools.py (DocCatalog limits, extractors, BM25, tools)."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from agent import doc_tools as dt_mod


def test_default_limits_match_spec() -> None:
    limits = dt_mod.DocLimits()
    assert limits.max_file_bytes == 50 * 1024 * 1024
    assert limits.max_files == 100
    assert limits.max_read_chars == 8_000
    assert limits.max_pdf_pages_per_call == 5


def test_html_and_markdown_extraction_bm25_and_paging(tmp_path: Path) -> None:
    docs = tmp_path / "specs"
    docs.mkdir()

    (docs / "header.html").write_text(
        """
        <html><head><style>body{color:red}</style><script>alert(1)</script></head>
        <body>
          <nav>Home | Docs</nav>
          <h1>PacketHeader Layout</h1>
          <table>
            <tr><th>Field</th><th>Bits</th><th>Type</th></tr>
            <tr><td>syncWord</td><td>16</td><td>xs:unsignedShort</td></tr>
            <tr><td>payloadLen</td><td>32</td><td>xs:unsignedInt</td></tr>
          </table>
        </body></html>
        """,
        encoding="utf-8",
    )
    (docs / "notes.md").write_text("A" * 10_500 + "\nTAIL_MARKER", encoding="utf-8")
    (docs / ".secret.md").write_text("should be ignored", encoding="utf-8")
    (docs / "binary.exe").write_bytes(b"\x00\x01\x02")

    catalog = dt_mod.DocCatalog.from_dirs([docs])
    tools = {t.name: t for t in dt_mod.create_reference_doc_tools(catalog)}

    listing = tools["list_reference_docs"].invoke({})
    assert "header.html" in listing
    assert "notes.md" in listing
    assert ".secret.md" not in listing
    assert "binary.exe" not in listing

    hits = tools["search_reference_docs"].invoke({"query": "syncWord unsignedShort", "k": 3})
    assert "header.html" in hits
    assert "syncWord" in hits
    assert "alert(1)" not in hits

    page1 = tools["read_reference_doc"].invoke({"relative_path": "notes.md", "limit_chars": 8_000})
    assert "more=true" in page1
    assert "next_offset=8000" in page1
    assert "TAIL_MARKER" not in page1

    page2 = tools["read_reference_doc"].invoke(
        {"relative_path": "notes.md", "offset": 8_000, "limit_chars": 8_000}
    )
    assert "more=false" in page2
    assert "TAIL_MARKER" in page2


def test_max_file_bytes_and_max_files_limits_enforced(tmp_path: Path) -> None:
    docs = tmp_path / "limited"
    docs.mkdir()
    for i in range(5):
        (docs / f"doc_{i}.txt").write_text(f"Content {i}" * 20, encoding="utf-8")

    # Enforce small file count limit
    cat_count = dt_mod.DocCatalog.from_dirs([docs], limits=dt_mod.DocLimits(max_files=2))
    assert len(cat_count.entries) == 2
    assert any("max_files" in s for s in cat_count.skipped)

    # Enforce small file size limit
    cat_size = dt_mod.DocCatalog.from_dirs([docs], limits=dt_mod.DocLimits(max_file_bytes=50))
    assert len(cat_size.entries) == 0
    assert any("max_file_bytes" in s for s in cat_size.skipped)


def test_pdf_extraction_uses_pdfplumber_with_pypdf_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs = tmp_path / "pdfs"
    docs.mkdir()
    pdf_path = docs / "icd.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 fake")

    class _FakePlumberPage:
        def __init__(self, text: str, tables: list[Any]) -> None:
            self._text = text
            self._tables = tables

        def extract_text(self) -> str:
            return self._text

        def extract_tables(self) -> list[Any]:
            return self._tables

    class _FakePlumberPDF:
        def __init__(self) -> None:
            self.pages = [
                _FakePlumberPage(
                    "Page 1 intro",
                    [[["Field", "Bytes"], ["magic", "4"]]],
                ),
                _FakePlumberPage("", []),  # triggers pypdf fallback for page 2
            ]

        def __enter__(self) -> "_FakePlumberPDF":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    fake_pdfplumber = SimpleNamespace(open=lambda _path: _FakePlumberPDF())

    class _FakePypdfPage:
        def __init__(self, text: str) -> None:
            self._text = text

        def extract_text(self) -> str:
            return self._text

    class _FakePdfReader:
        def __init__(self, _path: str) -> None:
            self.pages = [_FakePypdfPage("fallback p1"), _FakePypdfPage("PyPDF recovered page 2")]

    fake_pypdf = SimpleNamespace(PdfReader=_FakePdfReader)
    monkeypatch.setitem(sys.modules, "pdfplumber", fake_pdfplumber)
    monkeypatch.setitem(sys.modules, "pypdf", fake_pypdf)

    catalog = dt_mod.DocCatalog.from_dirs([docs])
    entry = catalog.get("icd.pdf")
    assert entry is not None
    assert entry.extractor == "pdfplumber+pypdf"
    assert entry.page_count == 2
    assert "| magic | 4 |" in entry.pages[0]
    assert "PyPDF recovered page 2" in entry.pages[1]

    out = catalog.read("icd.pdf", page=2, num_pages=1)
    assert "PyPDF recovered page 2" in out


def test_missing_docs_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        dt_mod.DocCatalog.from_dirs([tmp_path / "does_not_exist"])