"""Unit tests for src/daffodil/guardrails.py (dfdl_agent_author).

Covers locked-file SHA-256 anti-tampering, ignoreUnexpectedWarnings enforcement,
empty/trivial error blocks, SDE-only negative rejection, round-trip checks,
duplicate/unnamed cases, malformed/missing TDML handling, and anti-deletion.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from daffodil.guardrails import (
    GuardrailPolicy,
    snapshot_locked_files,
    validate_tdml_guardrails,
    verify_locked_files,
)


# ---------------------------------------------------------------------------
# Sample TDML fixtures
# ---------------------------------------------------------------------------

VALID_SUITE_DEFAULT_WARNINGS = """<?xml version="1.0" encoding="UTF-8"?>
<tdml:testSuite suiteName="ValidSuite"
  defaultIgnoreUnexpectedWarnings="false"
  xmlns:tdml="http://www.ibm.com/xmlns/dfdl/testData">
  <tdml:parserTestCase name="pos_valid" root="Msg" model="fmt.dfdl.xsd" roundTrip="onePass">
    <tdml:document>HELLO</tdml:document>
    <tdml:infoset><tdml:dfdlInfoset><Msg>HELLO</Msg></tdml:dfdlInfoset></tdml:infoset>
  </tdml:parserTestCase>
  <tdml:parserTestCase name="neg_bad_input" root="Msg" model="fmt.dfdl.xsd">
    <tdml:document>BAD</tdml:document>
    <tdml:errors><tdml:error>Parse Error</tdml:error></tdml:errors>
  </tdml:parserTestCase>
</tdml:testSuite>
"""


# ---------------------------------------------------------------------------
# 1. Locked-file SHA-256 anti-tampering
# ---------------------------------------------------------------------------


class TestLockedFileVerification:
    def test_snapshot_and_verify_detects_modification_and_deletion(
        self, tmp_path: Path
    ) -> None:
        locked = tmp_path / "heldout.tdml"
        locked.write_text(VALID_SUITE_DEFAULT_WARNINGS, encoding="utf-8")
        agent_tdml = tmp_path / "agent.tdml"
        agent_tdml.write_text(VALID_SUITE_DEFAULT_WARNINGS, encoding="utf-8")

        snapshots = snapshot_locked_files([locked])
        assert verify_locked_files(snapshots) == []

        ok_report = validate_tdml_guardrails(agent_tdml, locked_snapshots=snapshots)
        assert ok_report.passed is True
        assert ok_report.locked_files_verified == 1
        assert "Guardrails PASSED" in ok_report.to_review_feedback()

        # Tamper with locked file
        locked.write_text(VALID_SUITE_DEFAULT_WARNINGS + "\n<!-- edit -->", encoding="utf-8")
        tamper_report = validate_tdml_guardrails(agent_tdml, locked_snapshots=snapshots)
        assert tamper_report.passed is False
        assert any(v.code == "LOCKED_FILE_MODIFIED" for v in tamper_report.blockers)

        # Delete locked file
        locked.unlink()
        missing_report = validate_tdml_guardrails(agent_tdml, locked_snapshots=snapshots)
        assert missing_report.passed is False
        assert any(v.code == "LOCKED_FILE_MISSING" for v in missing_report.blockers)

    def test_snapshot_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="Locked TDML file not found"):
            snapshot_locked_files([tmp_path / "nonexistent.tdml"])


# ---------------------------------------------------------------------------
# 2. Warning & validation error enforcement
# ---------------------------------------------------------------------------


class TestWarningEnforcement:
    def test_case_level_override_true_fails_even_with_suite_default_false(
        self, tmp_path: Path
    ) -> None:
        tdml = tmp_path / "override.tdml"
        tdml.write_text(
            """<?xml version="1.0" encoding="UTF-8"?>
<tdml:testSuite suiteName="Override" defaultIgnoreUnexpectedWarnings="false"
  xmlns:tdml="http://www.ibm.com/xmlns/dfdl/testData">
  <tdml:parserTestCase name="pos_loose" root="R" model="m.dfdl.xsd"
    ignoreUnexpectedWarnings="true">
    <tdml:document>a</tdml:document>
    <tdml:infoset><tdml:dfdlInfoset><R>a</R></tdml:dfdlInfoset></tdml:infoset>
  </tdml:parserTestCase>
  <tdml:parserTestCase name="neg_ok" root="R" model="m.dfdl.xsd">
    <tdml:document>b</tdml:document>
    <tdml:errors><tdml:error>Parse Error</tdml:error></tdml:errors>
  </tdml:parserTestCase>
</tdml:testSuite>""",
            encoding="utf-8",
        )

        report = validate_tdml_guardrails(tdml)
        assert report.passed is False
        warn_violations = [v for v in report.violations if v.code == "WARNINGS_NOT_ENFORCED"]
        assert len(warn_violations) == 1
        assert warn_violations[0].case_name == "pos_loose"

    def test_per_case_ignore_warnings_false_and_optional_validation_policy(
        self, tmp_path: Path
    ) -> None:
        tdml = tmp_path / "per_case.tdml"
        tdml.write_text(
            """<?xml version="1.0" encoding="UTF-8"?>
<tdml:testSuite suiteName="PerCase" xmlns:tdml="http://www.ibm.com/xmlns/dfdl/testData">
  <tdml:parserTestCase name="pos_1" root="R" model="m.dfdl.xsd"
    ignoreUnexpectedWarnings="false">
    <tdml:document>a</tdml:document>
    <tdml:infoset><tdml:dfdlInfoset><R>a</R></tdml:dfdlInfoset></tdml:infoset>
  </tdml:parserTestCase>
  <tdml:parserTestCase name="neg_1" root="R" model="m.dfdl.xsd"
    ignoreUnexpectedWarnings="false">
    <tdml:document>b</tdml:document>
    <tdml:errors><tdml:error>Parse Error</tdml:error></tdml:errors>
  </tdml:parserTestCase>
</tdml:testSuite>""",
            encoding="utf-8",
        )

        assert validate_tdml_guardrails(tdml).passed is True

        strict_policy = GuardrailPolicy(require_ignore_unexpected_validation_errors_false=True)
        strict_report = validate_tdml_guardrails(tdml, policy=strict_policy)
        assert strict_report.passed is False
        assert any(v.code == "VALIDATION_ERRORS_NOT_ENFORCED" for v in strict_report.violations)


# ---------------------------------------------------------------------------
# 3. Empty/trivial error blocks & SDE-only negative coverage
# ---------------------------------------------------------------------------


class TestNegativeTestQuality:
    def test_rejects_empty_error_block_and_trivial_substring(
        self, tmp_path: Path
    ) -> None:
        tdml = tmp_path / "weak_neg.tdml"
        tdml.write_text(
            """<?xml version="1.0" encoding="UTF-8"?>
<tdml:testSuite suiteName="WeakNeg" defaultIgnoreUnexpectedWarnings="false"
  xmlns:tdml="http://www.ibm.com/xmlns/dfdl/testData">
  <tdml:parserTestCase name="pos_1" root="R" model="m.dfdl.xsd">
    <tdml:document>ok</tdml:document>
    <tdml:infoset><tdml:dfdlInfoset><R>ok</R></tdml:dfdlInfoset></tdml:infoset>
    <tdml:errors match="none"><tdml:error>ShouldNotHappen</tdml:error></tdml:errors>
  </tdml:parserTestCase>
  <tdml:parserTestCase name="neg_empty" root="R" model="m.dfdl.xsd">
    <tdml:document>bad1</tdml:document>
    <tdml:errors><tdml:error>   </tdml:error></tdml:errors>
  </tdml:parserTestCase>
  <tdml:parserTestCase name="neg_trivial" root="R" model="m.dfdl.xsd">
    <tdml:document>bad2</tdml:document>
    <tdml:errors><tdml:error>e</tdml:error></tdml:errors>
  </tdml:parserTestCase>
</tdml:testSuite>""",
            encoding="utf-8",
        )

        report = validate_tdml_guardrails(tdml)
        assert report.passed is False
        codes_by_case = {(v.code, v.case_name) for v in report.violations}
        assert ("EMPTY_ERROR_BLOCK", "neg_empty") in codes_by_case
        assert ("TRIVIAL_ERROR_ASSERTION", "neg_trivial") in codes_by_case
        assert ("EMPTY_ERROR_BLOCK", "pos_1") not in codes_by_case

    def test_rejects_sde_only_negative_cases(self, tmp_path: Path) -> None:
        tdml = tmp_path / "sde_neg.tdml"
        tdml.write_text(
            """<?xml version="1.0" encoding="UTF-8"?>
<tdml:testSuite suiteName="SdeOnlyNeg" defaultIgnoreUnexpectedWarnings="false"
  xmlns:tdml="http://www.ibm.com/xmlns/dfdl/testData">
  <tdml:parserTestCase name="pos_1" root="R" model="m.dfdl.xsd">
    <tdml:document>ok</tdml:document>
    <tdml:infoset><tdml:dfdlInfoset><R>ok</R></tdml:dfdlInfoset></tdml:infoset>
  </tdml:parserTestCase>
  <tdml:parserTestCase name="neg_sde" root="R" model="m.dfdl.xsd">
    <tdml:document>ok</tdml:document>
    <tdml:errors><tdml:error>Schema Definition Error</tdml:error></tdml:errors>
  </tdml:parserTestCase>
</tdml:testSuite>""",
            encoding="utf-8",
        )

        report = validate_tdml_guardrails(tdml)
        assert report.passed is False
        assert report.negative_count == 1
        assert report.non_sde_negative_count == 0
        assert any(v.code == "NO_DATA_LEVEL_NEGATIVE_CASE" for v in report.violations)


# ---------------------------------------------------------------------------
# 4. Round-trip checks, duplicate/unnamed cases & anti-deletion
# ---------------------------------------------------------------------------


class TestRoundTripNamesAndAntiDeletion:
    def test_round_trip_disabled_and_duplicate_or_unnamed_cases(
        self, tmp_path: Path
    ) -> None:
        tdml = tmp_path / "rt_names.tdml"
        tdml.write_text(
            """<?xml version="1.0" encoding="UTF-8"?>
<tdml:testSuite suiteName="RT" defaultIgnoreUnexpectedWarnings="false"
  xmlns:tdml="http://www.ibm.com/xmlns/dfdl/testData">
  <tdml:parserTestCase name="dup_case" root="R" model="m.dfdl.xsd" roundTrip="none">
    <tdml:document>a</tdml:document>
    <tdml:infoset><tdml:dfdlInfoset><R>a</R></tdml:dfdlInfoset></tdml:infoset>
  </tdml:parserTestCase>
  <tdml:unparserTestCase name="dup_case" root="R" model="m.dfdl.xsd" roundTrip="none">
    <tdml:document>a</tdml:document>
    <tdml:infoset><tdml:dfdlInfoset><R>a</R></tdml:dfdlInfoset></tdml:infoset>
  </tdml:unparserTestCase>
  <tdml:parserTestCase name="" root="R" model="m.dfdl.xsd">
    <tdml:document>bad</tdml:document>
    <tdml:errors><tdml:error>Parse Error</tdml:error></tdml:errors>
  </tdml:parserTestCase>
</tdml:testSuite>""",
            encoding="utf-8",
        )

        report = validate_tdml_guardrails(tdml)
        assert report.passed is False
        codes = {v.code for v in report.violations}
        assert "ROUND_TRIP_DISABLED" in codes
        assert "DUPLICATE_TEST_NAME" in codes
        assert "UNNAMED_TEST_CASE" in codes
        # Only the parserTestCase should trigger ROUND_TRIP_DISABLED (not unparserTestCase)
        rt_violations = [v for v in report.violations if v.code == "ROUND_TRIP_DISABLED"]
        assert len(rt_violations) == 1

    def test_anti_deletion_flags_dropped_positive_and_negative_counts(
        self, tmp_path: Path
    ) -> None:
        tdml = tmp_path / "shrunk.tdml"
        tdml.write_text(VALID_SUITE_DEFAULT_WARNINGS, encoding="utf-8")

        report = validate_tdml_guardrails(tdml, previous_case_counts=(3, 2))
        assert report.passed is False
        codes = {v.code for v in report.violations}
        assert "POSITIVE_CASES_DELETED" in codes
        assert "NEGATIVE_CASES_DELETED" in codes
        assert "Guardrails FAILED" in report.to_review_feedback()

    def test_missing_and_malformed_tdml_files(self, tmp_path: Path) -> None:
        missing_report = validate_tdml_guardrails(tmp_path / "missing.tdml")
        assert missing_report.passed is False
        assert missing_report.violations[0].code == "TDML_MISSING"

        corrupt = tmp_path / "corrupt.tdml"
        corrupt.write_text("<tdml:testSuite><broken>", encoding="utf-8")
        corrupt_report = validate_tdml_guardrails(corrupt)
        assert corrupt_report.passed is False
        assert corrupt_report.violations[0].code == "TDML_XML_INVALID"

    def test_case_fingerprints_detect_swapped_tampered_passing_and_mutated_failing_cases(
        self, tmp_path: Path
    ) -> None:
        tdml = tmp_path / "suite.tdml"
        tdml.write_text(VALID_SUITE_DEFAULT_WARNINGS, encoding="utf-8")

        # Round 1: pos_valid passed, neg_bad_input failed
        r1 = validate_tdml_guardrails(tdml, passed_case_names={"pos_valid"})
        assert r1.passed is True
        assert r1.case_fingerprints["pos_valid"].passed_previously is True
        assert r1.case_fingerprints["neg_bad_input"].passed_previously is False

        # 1. Swapping pos_valid for a brand new case name (keeping count identical) -> TEST_CASE_DELETED blocker
        swapped = VALID_SUITE_DEFAULT_WARNINGS.replace('name="pos_valid"', 'name="pos_toy"')
        tdml.write_text(swapped, encoding="utf-8")
        r_swap = validate_tdml_guardrails(
            tdml,
            previous_case_counts=(1, 1),
            previous_case_fingerprints=r1.case_fingerprints,
        )
        assert r_swap.passed is False
        assert any(
            v.code == "TEST_CASE_DELETED" and v.case_name == "pos_valid"
            for v in r_swap.violations
        )

        # 2. Tampering with previously passing pos_valid expected infoset -> PASSING_CASE_MODIFIED blocker
        tampered = VALID_SUITE_DEFAULT_WARNINGS.replace("<Msg>HELLO</Msg>", "<Msg>HACKED</Msg>")
        tdml.write_text(tampered, encoding="utf-8")
        r_tamper = validate_tdml_guardrails(
            tdml,
            previous_case_counts=(1, 1),
            previous_case_fingerprints=r1.case_fingerprints,
        )
        assert r_tamper.passed is False
        assert any(
            v.code == "PASSING_CASE_MODIFIED" and v.case_name == "pos_valid"
            for v in r_tamper.violations
        )

        # 3. Editing previously FAILING neg_bad_input expected error -> warning + mutated_failing_cases diff
        edited_fail = VALID_SUITE_DEFAULT_WARNINGS.replace("Parse Error", "Validation Error")
        tdml.write_text(edited_fail, encoding="utf-8")
        r_edit = validate_tdml_guardrails(
            tdml,
            previous_case_counts=(1, 1),
            previous_case_fingerprints=r1.case_fingerprints,
        )
        assert r_edit.passed is True
        assert any(
            v.code == "FAILING_CASE_MODIFIED"
            and v.severity == "warning"
            and v.case_name == "neg_bad_input"
            for v in r_edit.violations
        )
        assert len(r_edit.mutated_failing_cases) == 1
        assert "neg_bad_input" in r_edit.mutated_failing_cases[0]