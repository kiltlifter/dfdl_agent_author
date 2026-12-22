"""Unit tests for src/daffodil/rag.py (dfdl_agent_author).

Covers idiom vs. SDE document separation, metadata filtering, Reciprocal Rank
Fusion (RRF) and hybrid vector+BM25 search, save/load persistence, CLI build/query,
and LangChain StructuredTool invocation.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from langchain_core.documents import Document
import pytest

from daffodil.rag import (
    DFDLKnowledgeBase,
    build_documents,
    create_rag_tools,
    load_rag_corpus,
    main,
    rrf_merge,
)
from daffodil.tdml_parser import (
    DocumentPart,
    EmbeddedSchema,
    TDMLSuiteRecord,
    TDMLTestCase,
    write_jsonl,
)


# ---------------------------------------------------------------------------
# Fixtures / Helpers
# ---------------------------------------------------------------------------


def _sample_suites() -> list[TDMLSuiteRecord]:
    return [
        TDMLSuiteRecord(
            suite_id="section05/binary_header.tdml",
            source_path="/fake/section05/binary_header.tdml",
            suite_name="BinaryHeader",
            spec_section="section05",
            embedded_schemas=[
                EmbeddedSchema(
                    name="hdrSchema",
                    element_form_default="unqualified",
                    xml=(
                        '<tdml:defineSchema name="hdrSchema">'
                        '<xs:element name="Len" type="xs:int" '
                        'dfdl:lengthKind="explicit" dfdl:length="4"/>'
                        "</tdml:defineSchema>"
                    ),
                )
            ],
            test_cases=[
                TDMLTestCase(
                    name="pos_explicit_binary",
                    case_type="parser",
                    root="Len",
                    model="hdrSchema",
                    description="Valid 4-byte big-endian integer",
                    polarity="positive",
                    is_sde_test=False,
                    document_parts=[DocumentPart(part_type="byte", content="00 00 00 2A")],
                    expected_infoset_xml="<Len>42</Len>",
                    representations=["binary"],
                ),
                TDMLTestCase(
                    name="neg_truncated_binary",
                    case_type="parser",
                    root="Len",
                    model="hdrSchema",
                    description="Truncated 2-byte input",
                    polarity="negative",
                    is_sde_test=False,
                    document_parts=[DocumentPart(part_type="byte", content="00 01")],
                    expected_errors=["Parse Error", "Insufficient bits"],
                    representations=["binary"],
                ),
            ],
            positive_count=1,
            negative_count=1,
            sde_test_count=0,
            corpus_role="idiom_and_format",
        ),
        TDMLSuiteRecord(
            suite_id="section07/text_csv.tdml",
            source_path="/fake/section07/text_csv.tdml",
            suite_name="TextCSV",
            spec_section="section07",
            external_models=["csv/common.dfdl.xsd"],
            test_cases=[
                TDMLTestCase(
                    name="pos_delimited_text",
                    case_type="parser",
                    root="Row",
                    model="csv/common.dfdl.xsd",
                    description="Comma separated text row with initiator",
                    polarity="positive",
                    is_sde_test=False,
                    document_parts=[DocumentPart(part_type="text", content="a,b,c")],
                    expected_infoset_xml="<Row><c1>a</c1></Row>",
                    representations=["text"],
                ),
                TDMLTestCase(
                    name="neg_sde_missing_lengthKind",
                    case_type="parser",
                    root="Row",
                    model="csv/common.dfdl.xsd",
                    description="Invalid schema missing lengthKind",
                    polarity="negative",
                    is_sde_test=True,
                    document_parts=[DocumentPart(part_type="text", content="x")],
                    expected_errors=["Schema Definition Error: Property lengthKind is not defined"],
                    representations=["text"],
                ),
            ],
            positive_count=1,
            negative_count=1,
            sde_test_count=1,
            corpus_role="mixed",
        ),
        TDMLSuiteRecord(
            suite_id="layers/sde_layer.tdml",
            source_path="/fake/layers/sde_layer.tdml",
            suite_name="SdeLayer",
            spec_section="layers",
            test_cases=[
                TDMLTestCase(
                    name="neg_sde_unknown_layer",
                    case_type="parser",
                    root="Payload",
                    model="layers/bad.dfdl.xsd",
                    polarity="negative",
                    is_sde_test=True,
                    expected_errors=["SDE: Unknown layer transform 'bogus'"],
                    representations=["binary"],
                )
            ],
            positive_count=0,
            negative_count=1,
            sde_test_count=1,
            corpus_role="sde_antipattern",
        ),
    ]


# ---------------------------------------------------------------------------
# 1. Idiom vs. SDE separation & document formatting
# ---------------------------------------------------------------------------


class TestBuildDocuments:
    def test_separates_idioms_and_sde_antipatterns(self) -> None:
        idiom_docs, sde_docs = build_documents(_sample_suites())

        assert [d.metadata["case_name"] for d in idiom_docs] == [
            "pos_explicit_binary",
            "neg_truncated_binary",
            "pos_delimited_text",
        ]
        assert [d.metadata["case_name"] for d in sde_docs] == [
            "neg_sde_missing_lengthKind",
            "neg_sde_unknown_layer",
        ]
        assert all(d.metadata["collection"] == "idiom_example" for d in idiom_docs)
        assert all(d.metadata["collection"] == "sde_antipattern" for d in sde_docs)

        # Embedded vs external schema metadata and content
        pos_bin = idiom_docs[0]
        assert pos_bin.metadata["has_embedded_schema"] is True
        assert "Embedded Schema (hdrSchema):" in pos_bin.page_content
        assert "<Len>42</Len>" in pos_bin.page_content

        pos_txt = idiom_docs[2]
        assert pos_txt.metadata["has_embedded_schema"] is False
        assert "External Schema Model: csv/common.dfdl.xsd" in pos_txt.page_content

    def test_truncates_oversized_embedded_schema(self) -> None:
        long_xml = "<tdml:defineSchema name='big'>" + ("A" * 500) + "</tdml:defineSchema>"
        suite = TDMLSuiteRecord(
            suite_id="section05/big.tdml",
            source_path="/fake/big.tdml",
            spec_section="section05",
            embedded_schemas=[EmbeddedSchema(name="big", xml=long_xml)],
            test_cases=[
                TDMLTestCase(
                    name="pos_big",
                    case_type="parser",
                    model="big",
                    polarity="positive",
                )
            ],
            positive_count=1,
        )

        idiom_docs, _ = build_documents([suite], max_schema_chars=120)
        assert "... [truncated]" in idiom_docs[0].page_content


# ---------------------------------------------------------------------------
# 2. Metadata filtering & collection isolation
# ---------------------------------------------------------------------------


class TestFilteringAndIsolation:
    def test_filters_by_spec_section_representation_and_polarity(
        self, tmp_path: Path
    ) -> None:
        corpus = tmp_path / "rag_corpus.jsonl"
        write_jsonl(_sample_suites(), corpus)
        kb = DFDLKnowledgeBase.from_corpus(corpus, embeddings=None)

        # Filter by representation + polarity
        pos_bin = kb.search_idioms(
            "binary lengthKind explicit",
            representation="binary",
            polarity="positive",
        )
        assert [d.metadata["case_name"] for d in pos_bin] == ["pos_explicit_binary"]

        neg_bin = kb.search_idioms(
            "Insufficient bits binary",
            representation="binary",
            polarity="negative",
        )
        assert [d.metadata["case_name"] for d in neg_bin] == ["neg_truncated_binary"]

        # Spec section filter (case-insensitive)
        sec07 = kb.search_idioms("Comma separated initiator", spec_section="SECTION07")
        assert [d.metadata["case_name"] for d in sec07] == ["pos_delimited_text"]

        # Non-matching filter excludes results
        assert kb.search_idioms("lengthKind", spec_section="layers") == []

    def test_zero_bleed_between_idiom_and_sde_collections(self, tmp_path: Path) -> None:
        corpus = tmp_path / "rag_corpus.jsonl"
        write_jsonl(_sample_suites(), corpus)
        kb = DFDLKnowledgeBase.from_corpus(corpus, embeddings=None)

        # Querying SDEs ranks the exact lengthKind SDE first and never returns idiom docs
        sde_hits = kb.search_sde_antipatterns("Schema Definition Error lengthKind")
        assert len(sde_hits) >= 1
        assert sde_hits[0].metadata["case_name"] == "neg_sde_missing_lengthKind"
        assert all(d.metadata["collection"] == "sde_antipattern" for d in sde_hits)

        # Querying idioms for an SDE-only layer error returns nothing
        assert kb.search_idioms("Unknown layer transform bogus") == []


# ---------------------------------------------------------------------------
# 3. RRF merge & hybrid (FAISS + BM25) fusion
# ---------------------------------------------------------------------------


class TestRRFAndHybridSearch:
    def test_rrf_merge_boosts_consensus_documents_and_deduplicates(self) -> None:
        d1 = Document(page_content="doc1", metadata={"doc_id": "a::1"})
        d2 = Document(page_content="doc2", metadata={"doc_id": "a::2"})
        d3 = Document(page_content="doc3", metadata={"doc_id": "a::3"})

        # d2 is rank 2 in list1 and rank 1 in list2 -> highest combined RRF score
        merged = rrf_merge([[d1, d2], [d2, d3]], k=2)
        assert [d.metadata["doc_id"] for d in merged] == ["a::2", "a::1"]

    def test_hybrid_search_fuses_bm25_and_filtered_vector_hits(self) -> None:
        idiom_docs, sde_docs = build_documents(_sample_suites())
        # Mock vectorstore returning both a matching binary doc and a text doc
        mock_vs = MagicMock()
        mock_vs.similarity_search.return_value = [idiom_docs[2], idiom_docs[1], idiom_docs[0]]

        kb = DFDLKnowledgeBase(idiom_docs, sde_docs, idiom_vs=mock_vs)
        results = kb.search_idioms(
            "binary header",
            k=2,
            representation="binary",
        )

        mock_vs.similarity_search.assert_called_once()
        # Text doc (idiom_docs[2]) must be filtered out; both binary docs fused cleanly
        returned_names = {d.metadata["case_name"] for d in results}
        assert "pos_delimited_text" not in returned_names
        assert returned_names == {"pos_explicit_binary", "neg_truncated_binary"}


# ---------------------------------------------------------------------------
# 4. Save/load persistence & CLI
# ---------------------------------------------------------------------------


class TestPersistenceAndCLI:
    def test_save_and_load_roundtrip(self, tmp_path: Path) -> None:
        corpus = tmp_path / "rag_corpus.jsonl"
        index_dir = tmp_path / "index"
        write_jsonl(_sample_suites(), corpus)

        loaded_suites = load_rag_corpus(corpus)
        assert len(loaded_suites) == 3

        kb = DFDLKnowledgeBase.from_corpus(corpus, embeddings=None)
        kb.save(index_dir)

        assert (index_dir / "idiom_example_docs.jsonl").is_file()
        assert (index_dir / "sde_antipattern_docs.jsonl").is_file()

        reloaded = DFDLKnowledgeBase.load(index_dir, embeddings=None)
        assert len(reloaded.idiom_docs) == len(kb.idiom_docs)
        assert len(reloaded.sde_docs) == len(kb.sde_docs)

        hits = reloaded.search_sde_antipatterns("Unknown layer transform bogus")
        assert len(hits) == 1
        assert hits[0].metadata["case_name"] == "neg_sde_unknown_layer"

    def test_load_missing_directory_returns_empty_kb(self, tmp_path: Path) -> None:
        kb = DFDLKnowledgeBase.load(tmp_path / "does_not_exist", embeddings=None)
        assert kb.idiom_docs == []
        assert kb.sde_docs == []
        assert kb.search_idioms("anything") == []

    def test_cli_build_and_query(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        corpus = tmp_path / "rag_corpus.jsonl"
        index_dir = tmp_path / "index"
        write_jsonl(_sample_suites(), corpus)

        rc_build = main(["build", "--corpus", str(corpus), "--index-dir", str(index_dir)])
        assert rc_build == 0
        build_out = json.loads(capsys.readouterr().out)
        assert build_out["idiom_docs"] == 3
        assert build_out["sde_antipattern_docs"] == 2

        rc_query = main(
            [
                "query",
                "Unknown layer transform",
                "--collection",
                "sde_antipattern",
                "--index-dir",
                str(index_dir),
                "-k",
                "2",
            ]
        )
        assert rc_query == 0
        query_out = capsys.readouterr().out
        assert "neg_sde_unknown_layer" in query_out


# ---------------------------------------------------------------------------
# 5. LangChain StructuredTool invocation
# ---------------------------------------------------------------------------


class TestRAGTools:
    def test_create_rag_tools_invoke_matches_and_empty_fallbacks(
        self, tmp_path: Path
    ) -> None:
        corpus = tmp_path / "rag_corpus.jsonl"
        write_jsonl(_sample_suites(), corpus)
        kb = DFDLKnowledgeBase.from_corpus(corpus, embeddings=None)

        tools = create_rag_tools(kb)
        by_name = {t.name: t for t in tools}
        assert set(by_name.keys()) == {"search_dfdl_idioms", "search_sde_antipatterns"}

        idiom_out = by_name["search_dfdl_idioms"].invoke(
            {"query": "explicit lengthKind", "representation": "binary", "k": 2}
        )
        assert "--- Match 1 (" in idiom_out
        assert "pos_explicit_binary" in idiom_out

        idiom_empty = by_name["search_dfdl_idioms"].invoke(
            {"query": "nonexistent_dfdl_property_xyz"}
        )
        assert idiom_empty == "No matching DFDL idiom examples found."

        sde_out = by_name["search_sde_antipatterns"].invoke(
            {"error_query": "Property lengthKind is not defined", "spec_section": "section07"}
        )
        assert "--- Match 1 (" in sde_out
        assert "neg_sde_missing_lengthKind" in sde_out

        sde_empty = by_name["search_sde_antipatterns"].invoke(
            {"error_query": "nonexistent_sde_xyz"}
        )
        assert sde_empty == "No matching Daffodil SDE anti-patterns found."