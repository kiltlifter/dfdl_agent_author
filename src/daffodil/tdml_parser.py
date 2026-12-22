"""TDML corpus extractor and deterministic 80/20 splitter for dfdl_agent_author.

Parses Apache Daffodil ``.tdml`` files from the ``data/raw/daffodil`` git
submodule using ``lxml.etree``, extracts embedded/external schema references
along with tagged positive and negative test cases, and writes leak-free
``rag_corpus.jsonl`` and ``eval_heldout.jsonl`` files.

Usage:
    PYTHONPATH=src python -m daffodil.tdml_parser \
        --daffodil-dir data/raw/daffodil \
        --out-dir data/processed \
        --eval-ratio 0.2
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import Iterable, Literal

from lxml import etree
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Structured Pydantic v2 Models
# ---------------------------------------------------------------------------


class DocumentPart(BaseModel):
    """Single ``<tdml:documentPart>`` element inside a TDML test case."""

    part_type: Literal["text", "byte", "bits", "file"] = "text"
    content: str = ""
    replace_dfdl_entities: bool = False
    byte_order: str | None = None
    bit_order: str | None = None


class EmbeddedSchema(BaseModel):
    """Inline ``<tdml:defineSchema>`` block extracted from a TDML suite."""

    name: str
    element_form_default: str | None = None
    xml: str


class TDMLTestCase(BaseModel):
    """Normalized positive or negative TDML parser/unparser test case."""

    name: str
    case_type: Literal["parser", "unparser"]
    root: str | None = None
    model: str | None = None
    description: str = ""
    round_trip: str = "onePass"
    ignore_unexpected_warnings: bool | None = None
    ignore_unexpected_validation_errors: bool | None = None
    polarity: Literal["positive", "negative"]
    is_sde_test: bool = False
    document_parts: list[DocumentPart] = Field(default_factory=list)
    expected_infoset_xml: str | None = None
    expected_errors: list[str] = Field(default_factory=list)
    expected_warnings: list[str] = Field(default_factory=list)
    expected_validation_errors: list[str] = Field(default_factory=list)
    representations: list[str] = Field(default_factory=list)


class TDMLSuiteRecord(BaseModel):
    """Parsed representation of a single ``.tdml`` file."""

    suite_id: str
    source_path: str
    suite_name: str = ""
    description: str = ""
    spec_section: str = "other"
    default_round_trip: str = "onePass"
    embedded_schemas: list[EmbeddedSchema] = Field(default_factory=list)
    external_models: list[str] = Field(default_factory=list)
    test_cases: list[TDMLTestCase] = Field(default_factory=list)
    positive_count: int = 0
    negative_count: int = 0
    sde_test_count: int = 0
    corpus_role: Literal["idiom_and_format", "sde_antipattern", "mixed"] = "mixed"


class ParseSummary(BaseModel):
    """Aggregate stats emitted after building the RAG and held-out splits."""

    files_discovered: int = 0
    suites_parsed: int = 0
    files_failed: int = 0
    failed_paths: list[str] = Field(default_factory=list)
    rag_suites: int = 0
    eval_suites: int = 0
    total_cases: int = 0
    positive_cases: int = 0
    negative_cases: int = 0
    sde_cases: int = 0


# ---------------------------------------------------------------------------
# XML Helpers (namespace-agnostic via localname)
# ---------------------------------------------------------------------------

_SECTION_RE = re.compile(r"(section\d{2}|layers|usertests)", re.IGNORECASE)
_SDE_HINT_RE = re.compile(r"\b(schema\s+definition\s+error|sde)\b", re.IGNORECASE)


def _localname(elem: etree._Element) -> str:
    if not isinstance(elem.tag, str):
        return ""
    return etree.QName(elem.tag).localname


def _iter_children(elem: etree._Element, local: str) -> Iterable[etree._Element]:
    for child in elem:
        if isinstance(child.tag, str) and _localname(child) == local:
            yield child


def _first_child(elem: etree._Element, local: str) -> etree._Element | None:
    for child in _iter_children(elem, local):
        return child
    return None


def _parse_bool_attr(val: str | None) -> bool | None:
    if val is None:
        return None
    low = val.strip().lower()
    if low == "true":
        return True
    if low == "false":
        return False
    return None


def _extract_error_messages(case_elem: etree._Element, container_local: str) -> list[str]:
    """Extract text from ``<tdml:errors>``, ``<tdml:warnings>``, or ``<tdml:validationErrors>``."""
    messages: list[str] = []
    for container in _iter_children(case_elem, container_local):
        # Match="none" asserts that these diagnostics must NOT occur; skip as expected failure text.
        if (container.get("match") or "").strip().lower() == "none":
            continue
        for child in container:
            if not isinstance(child.tag, str):
                continue
            text = "".join(child.itertext()).strip()
            if text:
                messages.append(text)
    return messages


def _extract_document_parts(case_elem: etree._Element) -> list[DocumentPart]:
    doc_elem = _first_child(case_elem, "document")
    if doc_elem is None:
        return []

    parts: list[DocumentPart] = []
    part_elems = list(_iter_children(doc_elem, "documentPart"))
    if part_elems:
        for p in part_elems:
            raw_type = (p.get("type") or "text").strip().lower()
            part_type: Literal["text", "byte", "bits", "file"] = (
                raw_type if raw_type in ("text", "byte", "bits", "file") else "text"  # type: ignore[assignment]
            )
            parts.append(
                DocumentPart(
                    part_type=part_type,
                    content="".join(p.itertext()),
                    replace_dfdl_entities=(p.get("replaceDFDLEntities") or "").lower() == "true",
                    byte_order=p.get("byteOrder"),
                    bit_order=p.get("bitOrder"),
                )
            )
    else:
        # Shorthand <tdml:document>inline text</tdml:document>
        inline_text = "".join(doc_elem.itertext())
        if inline_text:
            parts.append(DocumentPart(part_type="text", content=inline_text))

    return parts


def _extract_infoset_xml(case_elem: etree._Element) -> str | None:
    infoset = _first_child(case_elem, "infoset")
    if infoset is None:
        return None
    dfdl_infoset = _first_child(infoset, "dfdlInfoset")
    target = dfdl_infoset if dfdl_infoset is not None else infoset
    return etree.tostring(target, encoding="unicode", pretty_print=True).strip()


def _infer_spec_section(rel_path: str) -> str:
    match = _SECTION_RE.search(rel_path)
    return match.group(1).lower() if match else "other"


def _infer_representations(parts: list[DocumentPart]) -> list[str]:
    reps: set[str] = set()
    for part in parts:
        if part.part_type in ("byte", "bits"):
            reps.add("binary")
            if part.part_type == "bits":
                reps.add("bits")
        elif part.part_type == "text":
            reps.add("text")
        elif part.part_type == "file":
            reps.add("file")
    return sorted(reps)


# ---------------------------------------------------------------------------
# Core Parser & Deterministic Splitter
# ---------------------------------------------------------------------------


def parse_tdml_file(
    tdml_path: Path | str,
    *,
    root_dir: Path | str | None = None,
) -> TDMLSuiteRecord:
    """Parse a single ``.tdml`` file into a structured ``TDMLSuiteRecord``."""
    path = Path(tdml_path).resolve()
    if root_dir is not None:
        try:
            suite_id = path.relative_to(Path(root_dir).resolve()).as_posix()
        except ValueError:
            suite_id = path.name
    else:
        suite_id = path.name

    parser = etree.XMLParser(
        remove_comments=False,
        resolve_entities=False,
        huge_tree=True,
    )
    tree = etree.parse(str(path), parser)
    root = tree.getroot()

    suite_name = (root.get("suiteName") or path.stem).strip()
    suite_desc = (root.get("description") or "").strip()
    default_round_trip = (root.get("defaultRoundTrip") or "onePass").strip()

    embedded_schemas: list[EmbeddedSchema] = []
    embedded_names: set[str] = set()
    for schema_elem in _iter_children(root, "defineSchema"):
        name = (schema_elem.get("name") or "").strip()
        if name:
            embedded_names.add(name)
        embedded_schemas.append(
            EmbeddedSchema(
                name=name,
                element_form_default=schema_elem.get("elementFormDefault"),
                xml=etree.tostring(schema_elem, encoding="unicode", pretty_print=True).strip(),
            )
        )

    cases: list[TDMLTestCase] = []
    external_models: set[str] = set()

    for child in root:
        if not isinstance(child.tag, str):
            continue
        local = _localname(child)
        if local not in ("parserTestCase", "unparserTestCase"):
            continue

        case_type: Literal["parser", "unparser"] = (
            "parser" if local == "parserTestCase" else "unparser"
        )
        model = (child.get("model") or "").strip() or None
        if model and model not in embedded_names:
            external_models.add(model)

        doc_parts = _extract_document_parts(child)
        infoset_xml = _extract_infoset_xml(child)
        expected_errors = _extract_error_messages(child, "errors")
        expected_warnings = _extract_error_messages(child, "warnings")
        expected_val_errors = _extract_error_messages(child, "validationErrors")

        has_error_block = _first_child(child, "errors") is not None and bool(expected_errors)
        has_val_error_block = _first_child(child, "validationErrors") is not None and bool(
            expected_val_errors
        )
        polarity: Literal["positive", "negative"] = (
            "negative" if (has_error_block or has_val_error_block) else "positive"
        )
        is_sde = polarity == "negative" and any(
            _SDE_HINT_RE.search(msg) for msg in expected_errors
        )

        cases.append(
            TDMLTestCase(
                name=(child.get("name") or "").strip(),
                case_type=case_type,
                root=(child.get("root") or "").strip() or None,
                model=model,
                description=(child.get("description") or "").strip(),
                round_trip=(child.get("roundTrip") or default_round_trip).strip(),
                ignore_unexpected_warnings=_parse_bool_attr(
                    child.get("ignoreUnexpectedWarnings")
                ),
                ignore_unexpected_validation_errors=_parse_bool_attr(
                    child.get("ignoreUnexpectedValidationErrors")
                ),
                polarity=polarity,
                is_sde_test=is_sde,
                document_parts=doc_parts,
                expected_infoset_xml=infoset_xml,
                expected_errors=expected_errors,
                expected_warnings=expected_warnings,
                expected_validation_errors=expected_val_errors,
                representations=_infer_representations(doc_parts),
            )
        )

    pos_count = sum(1 for c in cases if c.polarity == "positive")
    neg_count = sum(1 for c in cases if c.polarity == "negative")
    sde_count = sum(1 for c in cases if c.is_sde_test)

    if pos_count == 0 and sde_count > 0:
        role: Literal["idiom_and_format", "sde_antipattern", "mixed"] = "sde_antipattern"
    elif pos_count > 0 and sde_count == 0:
        role = "idiom_and_format"
    else:
        role = "mixed"

    return TDMLSuiteRecord(
        suite_id=suite_id,
        source_path=str(path),
        suite_name=suite_name,
        description=suite_desc,
        spec_section=_infer_spec_section(suite_id),
        default_round_trip=default_round_trip,
        embedded_schemas=embedded_schemas,
        external_models=sorted(external_models),
        test_cases=cases,
        positive_count=pos_count,
        negative_count=neg_count,
        sde_test_count=sde_count,
        corpus_role=role,
    )


def _deterministic_bucket(suite_id: str, seed: str) -> float:
    """Map ``suite_id`` deterministically into ``[0.0, 1.0)`` using SHA-256."""
    digest = hashlib.sha256(f"{seed}:{suite_id}".encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big")
    return value / float(1 << 64)


def split_suites(
    suites: list[TDMLSuiteRecord],
    *,
    eval_ratio: float = 0.2,
    seed: str = "dfdl_agent_author_v1",
    require_positive_for_eval: bool = True,
) -> tuple[list[TDMLSuiteRecord], list[TDMLSuiteRecord]]:
    """Deterministically split suites at the file level into (rag, eval_heldout).

    Guarantees zero ``suite_id`` overlap between RAG and held-out eval sets.
    When ``require_positive_for_eval=True``, pure SDE-only / zero-positive
    suites are routed to ``rag`` as compiler anti-patterns.
    """
    if not 0.0 <= eval_ratio <= 1.0:
        raise ValueError(f"eval_ratio must be in [0.0, 1.0], got {eval_ratio}")

    rag: list[TDMLSuiteRecord] = []
    heldout: list[TDMLSuiteRecord] = []

    for suite in sorted(suites, key=lambda s: s.suite_id):
        if require_positive_for_eval and suite.positive_count == 0:
            rag.append(suite)
            continue

        if _deterministic_bucket(suite.suite_id, seed) < eval_ratio:
            heldout.append(suite)
        else:
            rag.append(suite)

    return rag, heldout


def write_jsonl(records: list[TDMLSuiteRecord], output_path: Path | str) -> None:
    """Write ``TDMLSuiteRecord`` objects to a newline-delimited JSONL file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.model_dump(mode="json"), ensure_ascii=False) + "\n")


def discover_tdml_files(daffodil_dir: Path | str) -> tuple[Path, list[Path]]:
    """Locate ``.tdml`` files inside the ``data/raw/daffodil`` submodule."""
    base = Path(daffodil_dir).resolve()
    test_resources = (
        base / "daffodil-test" / "src" / "test" / "resources" / "org" / "apache" / "daffodil"
    )
    search_root = test_resources if test_resources.is_dir() else base
    files = sorted(search_root.rglob("*.tdml"))
    return search_root, files


def build_corpus_splits(
    daffodil_dir: Path | str,
    out_dir: Path | str,
    *,
    eval_ratio: float = 0.2,
    seed: str = "dfdl_agent_author_v1",
    require_positive_for_eval: bool = True,
) -> ParseSummary:
    """End-to-end crawl, parse, split, and JSONL export."""
    search_root, tdml_files = discover_tdml_files(daffodil_dir)
    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    suites: list[TDMLSuiteRecord] = []
    failed_paths: list[str] = []

    for tdml_file in tdml_files:
        try:
            record = parse_tdml_file(tdml_file, root_dir=search_root)
            if record.test_cases:
                suites.append(record)
        except Exception as exc:  # noqa: BLE001 - intentionally skip malformed/exotic XML tests
            failed_paths.append(f"{tdml_file}: {exc}")

    rag_suites, eval_suites = split_suites(
        suites,
        eval_ratio=eval_ratio,
        seed=seed,
        require_positive_for_eval=require_positive_for_eval,
    )

    write_jsonl(rag_suites, out_path / "rag_corpus.jsonl")
    write_jsonl(eval_suites, out_path / "eval_heldout.jsonl")

    return ParseSummary(
        files_discovered=len(tdml_files),
        suites_parsed=len(suites),
        files_failed=len(failed_paths),
        failed_paths=failed_paths,
        rag_suites=len(rag_suites),
        eval_suites=len(eval_suites),
        total_cases=sum(len(s.test_cases) for s in suites),
        positive_cases=sum(s.positive_count for s in suites),
        negative_cases=sum(s.negative_count for s in suites),
        sde_cases=sum(s.sde_test_count for s in suites),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Parse Apache Daffodil .tdml files into RAG and held-out eval JSONL splits."
    )
    parser.add_argument(
        "--daffodil-dir",
        type=Path,
        default=Path("data/raw/daffodil"),
        help="Path to the apache/daffodil git submodule (default: data/raw/daffodil).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/processed"),
        help="Output directory for rag_corpus.jsonl and eval_heldout.jsonl.",
    )
    parser.add_argument(
        "--eval-ratio",
        type=float,
        default=0.2,
        help="Fraction of eligible suites routed to eval_heldout.jsonl (default: 0.2).",
    )
    parser.add_argument(
        "--seed",
        type=str,
        default="dfdl_agent_author_v1",
        help="Deterministic hash seed for file-level splitting.",
    )
    args = parser.parse_args(argv)

    summary = build_corpus_splits(
        args.daffodil_dir,
        args.out_dir,
        eval_ratio=args.eval_ratio,
        seed=args.seed,
    )
    print(summary.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())