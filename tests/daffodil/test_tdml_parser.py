"""Unit tests for src/daffodil/tdml_parser.py (dfdl_agent_author).

Covers positive/negative polarity tagging, SDE classification and routing,
embedded vs. external schema extraction, documentPart/representation parsing,
malformed-XML resilience, and deterministic zero-overlap 80/20 splitting.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from daffodil.tdml_parser import (
    TDMLSuiteRecord,
    build_corpus_splits,
    main,
    parse_tdml_file,
    split_suites,
)


# ---------------------------------------------------------------------------
# Sample TDML fixtures
# ---------------------------------------------------------------------------

MIXED_EMBEDDED_TDML = """<?xml version="1.0" encoding="UTF-8"?>
<tdml:testSuite suiteName="PacketSuite" description="Packet parsing and unparsing"
  xmlns:tdml="http://www.ibm.com/xmlns/dfdl/testData"
  xmlns:xs="http://www.w3.org/2001/XMLSchema"
  defaultRoundTrip="twoPass">

  <tdml:defineSchema name="packetSchema" elementFormDefault="unqualified">
    <xs:element name="Packet" type="xs:int"/>
  </tdml:defineSchema>

  <tdml:parserTestCase name="pos_binary_bits" root="Packet" model="packetSchema"
    description="Valid binary and bitfield input"
    roundTrip="onePass"
    ignoreUnexpectedWarnings="false"
    ignoreUnexpectedValidationErrors="false">
    <tdml:document>
      <tdml:documentPart type="byte" byteOrder="bigEndian">00 0A</tdml:documentPart>
      <tdml:documentPart type="bits" bitOrder="mostSignificantBitFirst">1010 0101</tdml:documentPart>
    </tdml:document>
    <tdml:infoset>
      <tdml:dfdlInfoset><Packet>42</Packet></tdml:dfdlInfoset>
    </tdml:infoset>
    <tdml:warnings match="none">
      <tdml:warning>Deprecated</tdml:warning>
    </tdml:warnings>
  </tdml:parserTestCase>

  <tdml:unparserTestCase name="pos_unparse_text" root="Packet" model="external/shared.dfdl.xsd"
    description="Unparse text with DFDL entity">
    <tdml:document>
      <tdml:documentPart type="text" replaceDFDLEntities="true">OK%NUL;</tdml:documentPart>
    </tdml:document>
    <tdml:infoset>
      <tdml:dfdlInfoset><Packet>1</Packet></tdml:dfdlInfoset>
    </tdml:infoset>
  </tdml:unparserTestCase>

  <tdml:parserTestCase name="neg_parse_error" root="Packet" model="packetSchema"
    description="Truncated bytes">
    <tdml:document>
      <tdml:documentPart type="file">data/truncated.bin</tdml:documentPart>
    </tdml:document>
    <tdml:errors>
      <tdml:error>Parse Error</tdml:error>
      <tdml:error>Insufficient bits</tdml:error>
    </tdml:errors>
  </tdml:parserTestCase>

  <tdml:parserTestCase name="neg_validation_error" root="Packet" model="external/shared.dfdl.xsd"
    description="Invalid enum facet">
    <tdml:document>BAD</tdml:document>
    <tdml:validationErrors>
      <tdml:error>cvc-enumeration-valid</tdml:error>
    </tdml:validationErrors>
  </tdml:parserTestCase>
</tdml:testSuite>
"""

SDE_ONLY_TDML = """<?xml version="1.0" encoding="UTF-8"?>
<testSuite suiteName="SdeChecks" xmlns="http://www.ibm.com/xmlns/dfdl/testData">
  <parserTestCase name="neg_sde_missing_length" root="Bad" model="broken/a.dfdl.xsd">
    <document>abc</document>
    <errors>
      <error>Schema Definition Error</error>
      <error>lengthKind</error>
    </errors>
  </parserTestCase>
  <parserTestCase name="neg_sde_abbrev" root="Bad" model="broken/b.dfdl.xsd">
    <document>xyz</document>
    <errors>
      <error>SDE: invalid property</error>
    </errors>
  </parserTestCase>
</testSuite>
"""

POSITIVE_AND_SDE_TDML = """<?xml version="1.0" encoding="UTF-8"?>
<tdml:testSuite suiteName="MixedSde" xmlns:tdml="http://www.ibm.com/xmlns/dfdl/testData">
  <tdml:parserTestCase name="pos_case" root="Ok" model="ok.dfdl.xsd">
    <tdml:document>123</tdml:document>
    <tdml:infoset><tdml:dfdlInfoset><Ok>123</Ok></tdml:dfdlInfoset></tdml:infoset>
  </tdml:parserTestCase>
  <tdml:parserTestCase name="neg_sde" root="Ok" model="ok.dfdl.xsd">
    <tdml:document>123</tdml:document>
    <tdml:errors><tdml:error>Schema Definition Error</tdml:error></tdml:errors>
  </tdml:parserTestCase>
</tdml:testSuite>
"""


# ---------------------------------------------------------------------------
# 1. Positive / Negative tagging & schema extraction
# ---------------------------------------------------------------------------


class TestParseTDMLFile:
    def test_extracts_positive_negative_embedded_and_external_models(
        self, tmp_path: Path
    ) -> None:
        suite_path = tmp_path / "section05" / "simple_types" / "packet.tdml"
        suite_path.parent.mkdir(parents=True)
        suite_path.write_text(MIXED_EMBEDDED_TDML, encoding="utf-8")

        rec = parse_tdml_file(suite_path, root_dir=tmp_path)

        assert rec.suite_id == "section05/simple_types/packet.tdml"
        assert rec.suite_name == "PacketSuite"
        assert rec.spec_section == "section05"
        assert rec.default_round_trip == "twoPass"
        assert rec.positive_count == 2
        assert rec.negative_count == 2
        assert rec.sde_test_count == 0
        assert rec.corpus_role == "idiom_and_format"

        # Embedded schema captured; only non-embedded models listed as external
        assert len(rec.embedded_schemas) == 1
        assert rec.embedded_schemas[0].name == "packetSchema"
        assert rec.embedded_schemas[0].element_form_default == "unqualified"
        assert rec.external_models == ["external/shared.dfdl.xsd"]

        by_name = {c.name: c for c in rec.test_cases}

        # Positive parser case with byte + bits and match="none" warning ignored
        pos_bin = by_name["pos_binary_bits"]
        assert pos_bin.case_type == "parser"
        assert pos_bin.polarity == "positive"
        assert pos_bin.round_trip == "onePass"
        assert pos_bin.ignore_unexpected_warnings is False
        assert pos_bin.ignore_unexpected_validation_errors is False
        assert pos_bin.representations == ["binary", "bits"]
        assert pos_bin.expected_warnings == []
        assert pos_bin.expected_infoset_xml is not None
        assert "<Packet>42</Packet>" in pos_bin.expected_infoset_xml

        # Positive unparser case inherits suite defaultRoundTrip
        pos_unparse = by_name["pos_unparse_text"]
        assert pos_unparse.case_type == "unparser"
        assert pos_unparse.polarity == "positive"
        assert pos_unparse.round_trip == "twoPass"
        assert pos_unparse.document_parts[0].replace_dfdl_entities is True
        assert pos_unparse.representations == ["text"]

        # Negative parse error case (not SDE)
        neg_parse = by_name["neg_parse_error"]
        assert neg_parse.polarity == "negative"
        assert neg_parse.is_sde_test is False
        assert neg_parse.expected_errors == ["Parse Error", "Insufficient bits"]
        assert neg_parse.representations == ["file"]

        # Negative validation error case with shorthand inline <tdml:document>
        neg_val = by_name["neg_validation_error"]
        assert neg_val.polarity == "negative"
        assert neg_val.is_sde_test is False
        assert neg_val.expected_validation_errors == ["cvc-enumeration-valid"]
        assert neg_val.document_parts[0].content == "BAD"

    def test_sde_only_suite_without_namespace_prefix(self, tmp_path: Path) -> None:
        suite_path = tmp_path / "layers" / "sde_only.tdml"
        suite_path.parent.mkdir(parents=True)
        suite_path.write_text(SDE_ONLY_TDML, encoding="utf-8")

        rec = parse_tdml_file(suite_path, root_dir=tmp_path)

        assert rec.spec_section == "layers"
        assert rec.positive_count == 0
        assert rec.negative_count == 2
        assert rec.sde_test_count == 2
        assert rec.corpus_role == "sde_antipattern"
        assert rec.external_models == ["broken/a.dfdl.xsd", "broken/b.dfdl.xsd"]
        assert all(c.is_sde_test for c in rec.test_cases)

    def test_mixed_positive_and_sde_sets_mixed_role(self, tmp_path: Path) -> None:
        suite_path = tmp_path / "custom_dir" / "mixed.tdml"
        suite_path.parent.mkdir(parents=True)
        suite_path.write_text(POSITIVE_AND_SDE_TDML, encoding="utf-8")

        rec = parse_tdml_file(suite_path, root_dir=tmp_path)

        assert rec.spec_section == "other"
        assert rec.positive_count == 1
        assert rec.negative_count == 1
        assert rec.sde_test_count == 1
        assert rec.corpus_role == "mixed"


# ---------------------------------------------------------------------------
# 2. Deterministic zero-overlap splitting & SDE routing
# ---------------------------------------------------------------------------


def _make_stub_suite(suite_id: str, *, positive_count: int = 1, sde_count: int = 0) -> TDMLSuiteRecord:
    return TDMLSuiteRecord(
        suite_id=suite_id,
        source_path=f"/fake/{suite_id}",
        positive_count=positive_count,
        negative_count=sde_count,
        sde_test_count=sde_count,
        corpus_role="sde_antipattern" if positive_count == 0 and sde_count > 0 else "idiom_and_format",
    )


class TestSplitSuites:
    def test_deterministic_zero_overlap_and_order_independent(self) -> None:
        suites = [_make_stub_suite(f"section05/suite_{i:03d}.tdml") for i in range(50)]

        rag_a, eval_a = split_suites(suites, eval_ratio=0.2, seed="seed_v1")
        rag_b, eval_b = split_suites(list(reversed(suites)), eval_ratio=0.2, seed="seed_v1")

        rag_ids_a = [s.suite_id for s in rag_a]
        eval_ids_a = [s.suite_id for s in eval_a]

        assert rag_ids_a == [s.suite_id for s in rag_b]
        assert eval_ids_a == [s.suite_id for s in eval_b]
        assert set(rag_ids_a).isdisjoint(set(eval_ids_a))
        assert len(rag_ids_a) + len(eval_ids_a) == 50
        assert len(eval_ids_a) > 0 and len(rag_ids_a) > 0

        # Changing the seed changes the partition
        _, eval_c = split_suites(suites, eval_ratio=0.2, seed="different_seed")
        assert eval_ids_a != [s.suite_id for s in eval_c]

    def test_routes_sde_only_suites_to_rag_when_require_positive_enabled(self) -> None:
        suites = [
            _make_stub_suite("section07/sde_only.tdml", positive_count=0, sde_count=3),
            _make_stub_suite("section05/valid_fmt.tdml", positive_count=2, sde_count=0),
        ]

        # Even with eval_ratio=1.0, SDE-only stays in RAG when require_positive_for_eval=True
        rag, heldout = split_suites(suites, eval_ratio=1.0, require_positive_for_eval=True)
        assert [s.suite_id for s in rag] == ["section07/sde_only.tdml"]
        assert [s.suite_id for s in heldout] == ["section05/valid_fmt.tdml"]

        # When disabled, eval_ratio=1.0 routes both to heldout
        rag2, heldout2 = split_suites(suites, eval_ratio=1.0, require_positive_for_eval=False)
        assert rag2 == []
        assert len(heldout2) == 2

    def test_invalid_eval_ratio_raises(self) -> None:
        with pytest.raises(ValueError, match="eval_ratio"):
            split_suites([], eval_ratio=1.5)
        with pytest.raises(ValueError, match="eval_ratio"):
            split_suites([], eval_ratio=-0.1)


# ---------------------------------------------------------------------------
# 3. End-to-end build_corpus_splits, malformed XML resilience & CLI
# ---------------------------------------------------------------------------


class TestBuildCorpusSplitsAndCLI:
    def test_skips_malformed_and_empty_tdml_files_and_writes_jsonl(
        self, tmp_path: Path
    ) -> None:
        daffodil_dir = tmp_path / "daffodil"
        res_dir = (
            daffodil_dir
            / "daffodil-test"
            / "src"
            / "test"
            / "resources"
            / "org"
            / "apache"
            / "daffodil"
        )
        (res_dir / "section05").mkdir(parents=True)
        (res_dir / "usertests").mkdir(parents=True)

        (res_dir / "section05" / "good.tdml").write_text(MIXED_EMBEDDED_TDML, encoding="utf-8")
        (res_dir / "usertests" / "sde.tdml").write_text(SDE_ONLY_TDML, encoding="utf-8")
        (res_dir / "usertests" / "empty.tdml").write_text(
            '<tdml:testSuite xmlns:tdml="http://www.ibm.com/xmlns/dfdl/testData"/>',
            encoding="utf-8",
        )
        (res_dir / "usertests" / "corrupt.tdml").write_text(
            "<tdml:testSuite><unclosed>", encoding="utf-8"
        )

        out_dir = tmp_path / "processed"
        summary = build_corpus_splits(daffodil_dir, out_dir, eval_ratio=0.5, seed="e2e")

        assert summary.files_discovered == 4
        assert summary.suites_parsed == 2  # good + sde (empty skipped, corrupt failed)
        assert summary.files_failed == 1
        assert len(summary.failed_paths) == 1
        assert "corrupt.tdml" in summary.failed_paths[0]
        assert summary.positive_cases == 2
        assert summary.negative_cases == 4
        assert summary.sde_cases == 2

        rag_records = [
            json.loads(line)
            for line in (out_dir / "rag_corpus.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        eval_records = [
            json.loads(line)
            for line in (out_dir / "eval_heldout.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        rag_ids = {r["suite_id"] for r in rag_records}
        eval_ids = {r["suite_id"] for r in eval_records}
        assert rag_ids.isdisjoint(eval_ids)
        assert "usertests/sde.tdml" in rag_ids

    def test_cli_main_emits_valid_summary_json(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        (raw_dir / "sample.tdml").write_text(MIXED_EMBEDDED_TDML, encoding="utf-8")
        out_dir = tmp_path / "out"

        rc = main(
            [
                "--daffodil-dir",
                str(raw_dir),
                "--out-dir",
                str(out_dir),
                "--eval-ratio",
                "0.2",
            ]
        )

        assert rc == 0
        captured = capsys.readouterr()
        payload = json.loads(captured.out)
        assert payload["suites_parsed"] == 1
        assert (out_dir / "rag_corpus.jsonl").exists()
        assert (out_dir / "eval_heldout.jsonl").exists()