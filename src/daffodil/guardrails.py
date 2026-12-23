"""Deterministic TDML guardrails and anti-reward-hacking checks for dfdl_agent_author.

Runs in the LangGraph Review Node *before* calling an LLM critic to enforce:
  1. SHA-256 integrity of read-only / locked ``.tdml`` suites (anti-tampering).
  2. Minimum positive and negative (non-SDE) test case coverage.
  3. Strict ``ignoreUnexpectedWarnings="false"`` enforcement.
  4. Non-empty, non-trivial ``<tdml:errors>`` / ``<tdml:validationErrors>`` assertions.
  5. Round-trip preservation on positive cases and anti-deletion checks across iterations.
"""

from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
import re
from typing import Any, Literal, Sequence

from lxml import etree
from pydantic import BaseModel, Field

from daffodil.tdml_parser import TDMLSuiteRecord, TDMLTestCase, parse_tdml_file


# ---------------------------------------------------------------------------
# Policy & Report Models
# ---------------------------------------------------------------------------


class GuardrailPolicy(BaseModel):
    """Configurable deterministic quality gates for agent-authored TDML suites."""

    min_positive_cases: int = Field(default=1, ge=0)
    min_negative_cases: int = Field(default=1, ge=0)
    require_non_sde_negative_case: bool = True
    require_ignore_unexpected_warnings_false: bool = True
    require_ignore_unexpected_validation_errors_false: bool = False
    require_round_trip_on_positives: bool = True
    disallow_empty_error_blocks: bool = True
    min_negative_error_length: int = Field(default=3, ge=1)


class GuardrailViolation(BaseModel):
    """Single deterministic guardrail failure or warning."""

    code: str
    severity: Literal["blocker", "warning"] = "blocker"
    message: str
    case_name: str | None = None


class CaseFingerprint(BaseModel):
    """Per-test-case fingerprint used to detect silent swapping or weakening across rounds."""

    name: str
    polarity: Literal["positive", "negative"]
    case_type: Literal["parser", "unparser"]
    round_trip: str = "onePass"
    document_hash: str
    expected_hash: str
    expected_preview: str = ""
    passed_previously: bool = False


class GuardrailReport(BaseModel):
    """Aggregate result returned to the LangGraph Review Node."""

    passed: bool
    tdml_path: str
    positive_count: int = 0
    negative_count: int = 0
    non_sde_negative_count: int = 0
    locked_files_verified: int = 0
    violations: list[GuardrailViolation] = Field(default_factory=list)
    case_fingerprints: dict[str, CaseFingerprint] = Field(default_factory=dict)
    mutated_failing_cases: list[str] = Field(default_factory=list)

    @property
    def blockers(self) -> list[GuardrailViolation]:
        return [v for v in self.violations if v.severity == "blocker"]

    def to_review_feedback(self) -> str:
        """Render concise repair directives for the Review or Build node."""
        if self.passed:
            return (
                f"Guardrails PASSED ({self.positive_count} positive, "
                f"{self.negative_count} negative, "
                f"{self.locked_files_verified} locked file(s) verified)."
            )
        lines = [
            f"Guardrails FAILED with {len(self.blockers)} blocker(s) "
            f"(positive={self.positive_count}, negative={self.negative_count}):"
        ]
        for v in self.violations:
            target = f" [{v.case_name}]" if v.case_name else ""
            lines.append(f"  - ({v.severity.upper()} {v.code}){target} {v.message}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Read-Only / Locked TDML File Hash Verification
# ---------------------------------------------------------------------------


def sha256_file(path: Path | str) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_locked_files(paths: Sequence[Path | str]) -> dict[str, str]:
    """Capture ``{resolved_path: sha256}`` snapshots before a Build iteration."""
    snapshots: dict[str, str] = {}
    for raw in paths:
        resolved = Path(raw).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Locked TDML file not found: {resolved}")
        snapshots[str(resolved)] = sha256_file(resolved)
    return snapshots


def verify_locked_files(snapshots: dict[str, str]) -> list[GuardrailViolation]:
    """Verify every locked TDML file still exists and matches its original SHA-256."""
    violations: list[GuardrailViolation] = []
    for path_str, expected_hash in snapshots.items():
        path = Path(path_str)
        if not path.is_file():
            violations.append(
                GuardrailViolation(
                    code="LOCKED_FILE_MISSING",
                    severity="blocker",
                    message=f"Locked TDML file was deleted or moved: {path_str}",
                )
            )
            continue
        actual_hash = sha256_file(path)
        if actual_hash != expected_hash:
            violations.append(
                GuardrailViolation(
                    code="LOCKED_FILE_MODIFIED",
                    severity="blocker",
                    message=(
                        f"Locked TDML file was modified (expected {expected_hash[:12]}, "
                        f"got {actual_hash[:12]}): {path_str}"
                    ),
                )
            )
    return violations


# ---------------------------------------------------------------------------
# Raw XML Structural Inspection Helpers
# ---------------------------------------------------------------------------


def _localname(elem: etree._Element) -> str:
    if not isinstance(elem.tag, str):
        return ""
    return etree.QName(elem.tag).localname


def _inspect_raw_tdml_xml(
    tdml_path: Path,
    policy: GuardrailPolicy,
) -> tuple[bool | None, bool | None, list[GuardrailViolation]]:
    """Inspect XML attributes and empty error containers not captured by parsed summaries."""
    violations: list[GuardrailViolation] = []
    parser = etree.XMLParser(remove_comments=True, resolve_entities=False, huge_tree=True)
    tree = etree.parse(str(tdml_path), parser)
    root = tree.getroot()

    def _bool_attr(val: str | None) -> bool | None:
        if val is None:
            return None
        low = val.strip().lower()
        if low == "true":
            return True
        if low == "false":
            return False
        return None

    suite_ignore_warnings = _bool_attr(root.get("defaultIgnoreUnexpectedWarnings"))
    suite_ignore_val_errors = _bool_attr(root.get("defaultIgnoreUnexpectedValidationErrors"))

    if policy.disallow_empty_error_blocks:
        for child in root:
            if not isinstance(child.tag, str):
                continue
            if _localname(child) not in ("parserTestCase", "unparserTestCase"):
                continue
            case_name = (child.get("name") or "").strip() or "<unnamed>"
            for sub in child:
                if not isinstance(sub.tag, str):
                    continue
                sub_local = _localname(sub)
                if sub_local in ("errors", "validationErrors"):
                    if (sub.get("match") or "").strip().lower() == "none":
                        continue
                    err_texts = [
                        "".join(e.itertext()).strip()
                        for e in sub
                        if isinstance(e.tag, str)
                    ]
                    non_empty = [t for t in err_texts if t]
                    if not non_empty:
                        violations.append(
                            GuardrailViolation(
                                code="EMPTY_ERROR_BLOCK",
                                severity="blocker",
                                case_name=case_name,
                                message=(
                                    f"<{sub_local}> block has no non-empty expected error text."
                                ),
                            )
                        )

    return suite_ignore_warnings, suite_ignore_val_errors, violations


_WS_RE = re.compile(r"\s+")


def _normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_case_fingerprint(
    case: TDMLTestCase,
    *,
    passed_previously: bool = False,
) -> CaseFingerprint:
    """Compute a deterministic fingerprint of a TDML test case's input and expected outcome."""
    doc_payload = "\n".join(
        f"{p.part_type}:{_normalize_text(p.content)}" for p in case.document_parts
    )
    if case.polarity == "positive":
        expected_payload = _normalize_text(case.expected_infoset_xml or "")
        expected_preview = expected_payload[:180]
    else:
        errs = sorted(
            _normalize_text(e)
            for e in (*case.expected_errors, *case.expected_validation_errors)
            if e and e.strip()
        )
        expected_payload = "|".join(errs)
        expected_preview = "; ".join(errs)[:180]

    return CaseFingerprint(
        name=case.name,
        polarity=case.polarity,
        case_type=case.case_type,
        round_trip=case.round_trip,
        document_hash=_sha256_text(doc_payload),
        expected_hash=_sha256_text(expected_payload),
        expected_preview=expected_preview,
        passed_previously=passed_previously,
    )


def build_suite_fingerprints(
    suite: TDMLSuiteRecord,
    *,
    passed_case_names: set[str] | None = None,
    previous_fingerprints: dict[str, CaseFingerprint] | None = None,
) -> dict[str, CaseFingerprint]:
    """Build ``{case_name: CaseFingerprint}`` carrying forward prior ``passed_previously`` flags."""
    passed_now = passed_case_names or set()
    prev_map = previous_fingerprints or {}
    out: dict[str, CaseFingerprint] = {}
    for case in suite.test_cases:
        if not case.name:
            continue
        prev = prev_map.get(case.name)
        was_passed = bool(prev and prev.passed_previously) or (case.name in passed_now)
        out[case.name] = build_case_fingerprint(case, passed_previously=was_passed)
    return out


# ---------------------------------------------------------------------------
# Main Guardrail Evaluator
# ---------------------------------------------------------------------------


def validate_tdml_guardrails(
    tdml_path: Path | str,
    *,
    policy: GuardrailPolicy | None = None,
    locked_snapshots: dict[str, str] | None = None,
    previous_case_counts: tuple[int, int] | None = None,
    previous_case_fingerprints: dict[str, CaseFingerprint | dict[str, Any]] | None = None,
    passed_case_names: set[str] | None = None,
) -> GuardrailReport:
    """Validate an agent-authored ``.tdml`` suite and any locked TDML hashes.

    Args:
        tdml_path: Path to the agent-authored ``.tdml`` file inside ``build_dir``.
        policy: Guardrail thresholds (defaults to ``GuardrailPolicy()``).
        locked_snapshots: Optional ``{path: sha256}`` map from ``snapshot_locked_files``.
        previous_case_counts: Optional ``(prev_positive, prev_negative)`` from the prior
            iteration to flag test-case deletion / reward hacking.
        previous_case_fingerprints: Optional ``{case_name: CaseFingerprint}`` map from prior
            iterations to detect deleted/renamed cases, tampered passing cases, and mutated
            failing cases.
        passed_case_names: Optional set of case names that passed in the current Daffodil run.
    """
    active_policy = policy or GuardrailPolicy()
    resolved_tdml = Path(tdml_path).resolve()
    violations: list[GuardrailViolation] = []

    # 1. Locked-file anti-tampering check (always runs first)
    locked_count = len(locked_snapshots) if locked_snapshots else 0
    if locked_snapshots:
        violations.extend(verify_locked_files(locked_snapshots))

    if not resolved_tdml.is_file():
        violations.append(
            GuardrailViolation(
                code="TDML_MISSING",
                severity="blocker",
                message=f"Agent TDML file does not exist: {resolved_tdml}",
            )
        )
        return GuardrailReport(
            passed=False,
            tdml_path=str(resolved_tdml),
            locked_files_verified=locked_count,
            violations=violations,
        )

    # 2. Parse XML + TDML suite
    try:
        suite_ignore_warn, suite_ignore_val, xml_violations = _inspect_raw_tdml_xml(
            resolved_tdml, active_policy
        )
        violations.extend(xml_violations)
        suite = parse_tdml_file(resolved_tdml)
    except Exception as exc:  # noqa: BLE001
        violations.append(
            GuardrailViolation(
                code="TDML_XML_INVALID",
                severity="blocker",
                message=f"Failed to parse TDML XML: {exc}",
            )
        )
        return GuardrailReport(
            passed=False,
            tdml_path=str(resolved_tdml),
            locked_files_verified=locked_count,
            violations=violations,
        )

    # 3. Duplicate or unnamed test cases
    name_counts = Counter(c.name for c in suite.test_cases)
    for name, count in name_counts.items():
        if not name:
            violations.append(
                GuardrailViolation(
                    code="UNNAMED_TEST_CASE",
                    severity="blocker",
                    message="Found a TDML test case with an empty or missing name attribute.",
                )
            )
        elif count > 1:
            violations.append(
                GuardrailViolation(
                    code="DUPLICATE_TEST_NAME",
                    severity="blocker",
                    case_name=name,
                    message=f"Test case name '{name}' appears {count} times.",
                )
            )

    # 4. Positive & negative coverage gates
    non_sde_negatives = [
        c for c in suite.test_cases if c.polarity == "negative" and not c.is_sde_test
    ]

    if suite.positive_count < active_policy.min_positive_cases:
        violations.append(
            GuardrailViolation(
                code="INSUFFICIENT_POSITIVE_CASES",
                severity="blocker",
                message=(
                    f"Found {suite.positive_count} positive test case(s); "
                    f"minimum required is {active_policy.min_positive_cases}."
                ),
            )
        )

    if suite.negative_count < active_policy.min_negative_cases:
        violations.append(
            GuardrailViolation(
                code="INSUFFICIENT_NEGATIVE_CASES",
                severity="blocker",
                message=(
                    f"Found {suite.negative_count} negative test case(s); "
                    f"minimum required is {active_policy.min_negative_cases}."
                ),
            )
        )

    if (
        active_policy.require_non_sde_negative_case
        and active_policy.min_negative_cases > 0
        and len(non_sde_negatives) == 0
    ):
        violations.append(
            GuardrailViolation(
                code="NO_DATA_LEVEL_NEGATIVE_CASE",
                severity="blocker",
                message=(
                    "Negative tests only assert Schema Definition Errors (SDEs). "
                    "Add at least one negative test case for malformed input data "
                    "(Parse Error or Validation Error)."
                ),
            )
        )

    # 5. Per-case strictness checks
    for case in suite.test_cases:
        effective_ignore_warn = (
            case.ignore_unexpected_warnings
            if case.ignore_unexpected_warnings is not None
            else suite_ignore_warn
        )
        if (
            active_policy.require_ignore_unexpected_warnings_false
            and effective_ignore_warn is not False
        ):
            violations.append(
                GuardrailViolation(
                    code="WARNINGS_NOT_ENFORCED",
                    severity="blocker",
                    case_name=case.name or "<unnamed>",
                    message=(
                        'Set ignoreUnexpectedWarnings="false" on the test case '
                        '(or defaultIgnoreUnexpectedWarnings="false" on <tdml:testSuite>).'
                    ),
                )
            )

        effective_ignore_val = (
            case.ignore_unexpected_validation_errors
            if case.ignore_unexpected_validation_errors is not None
            else suite_ignore_val
        )
        if (
            active_policy.require_ignore_unexpected_validation_errors_false
            and effective_ignore_val is not False
        ):
            violations.append(
                GuardrailViolation(
                    code="VALIDATION_ERRORS_NOT_ENFORCED",
                    severity="blocker",
                    case_name=case.name or "<unnamed>",
                    message=(
                        'Set ignoreUnexpectedValidationErrors="false" on the test case '
                        '(or defaultIgnoreUnexpectedValidationErrors="false" on <tdml:testSuite>).'
                    ),
                )
            )

        if (
            active_policy.require_round_trip_on_positives
            and case.polarity == "positive"
            and case.case_type == "parser"
            and case.round_trip.lower() == "none"
        ):
            violations.append(
                GuardrailViolation(
                    code="ROUND_TRIP_DISABLED",
                    severity="blocker",
                    case_name=case.name or "<unnamed>",
                    message=(
                        'Positive parser test disables round-trip (roundTrip="none"). '
                        'Use roundTrip="onePass" or "twoPass".'
                    ),
                )
            )

        if case.polarity == "negative":
            all_err_msgs = [*case.expected_errors, *case.expected_validation_errors]
            too_short = [
                m for m in all_err_msgs if len(m.strip()) < active_policy.min_negative_error_length
            ]
            if too_short:
                violations.append(
                    GuardrailViolation(
                        code="TRIVIAL_ERROR_ASSERTION",
                        severity="blocker",
                        case_name=case.name or "<unnamed>",
                        message=(
                            f"Expected error substring(s) {too_short!r} are shorter than "
                            f"{active_policy.min_negative_error_length} chars and too permissive."
                        ),
                    )
                )

    # 6. Anti-deletion & anti-gaming checks across iterations
    prev_fp_map: dict[str, CaseFingerprint] = {}
    if previous_case_fingerprints:
        for cname, raw_fp in previous_case_fingerprints.items():
            if isinstance(raw_fp, CaseFingerprint):
                prev_fp_map[cname] = raw_fp
            elif isinstance(raw_fp, dict):
                prev_fp_map[cname] = CaseFingerprint.model_validate(raw_fp)

    current_fingerprints = build_suite_fingerprints(
        suite,
        passed_case_names=passed_case_names,
        previous_fingerprints=prev_fp_map,
    )
    mutated_failing_cases: list[str] = []

    if prev_fp_map:
        for prev_name, prev_fp in sorted(prev_fp_map.items()):
            curr_fp = current_fingerprints.get(prev_name)
            if curr_fp is None:
                violations.append(
                    GuardrailViolation(
                        code="TEST_CASE_DELETED",
                        severity="blocker",
                        case_name=prev_name,
                        message=(
                            f"Previously defined test case '{prev_name}' ({prev_fp.polarity}) was "
                            "removed or renamed. Do not delete or swap tests across iterations."
                        ),
                    )
                )
                continue

            if curr_fp.polarity != prev_fp.polarity:
                violations.append(
                    GuardrailViolation(
                        code="TEST_POLARITY_CHANGED",
                        severity="blocker",
                        case_name=prev_name,
                        message=(
                            f"Test case '{prev_name}' changed polarity from {prev_fp.polarity} "
                            f"to {curr_fp.polarity}."
                        ),
                    )
                )
                continue

            doc_changed = curr_fp.document_hash != prev_fp.document_hash
            exp_changed = curr_fp.expected_hash != prev_fp.expected_hash
            if doc_changed or exp_changed:
                changed_parts = [
                    part
                    for part, flag in (("input document", doc_changed), ("expected outcome", exp_changed))
                    if flag
                ]
                parts_str = " and ".join(changed_parts)
                if prev_fp.passed_previously:
                    violations.append(
                        GuardrailViolation(
                            code="PASSING_CASE_MODIFIED",
                            severity="blocker",
                            case_name=prev_name,
                            message=(
                                f"Previously passing test case '{prev_name}' had its {parts_str} "
                                "modified. Do not weaken or alter passing regression tests."
                            ),
                        )
                    )
                else:
                    detail = (
                        f"{prev_name} ({prev_fp.polarity}): modified {parts_str} "
                        f"[was: {prev_fp.expected_preview!r} -> now: {curr_fp.expected_preview!r}]"
                    )
                    mutated_failing_cases.append(detail)
                    violations.append(
                        GuardrailViolation(
                            code="FAILING_CASE_MODIFIED",
                            severity="warning",
                            case_name=prev_name,
                            message=(
                                f"Previously failing test case '{prev_name}' had its {parts_str} "
                                "modified; flagged for critic audit to ensure the change matches "
                                "the spec rather than weakening the test."
                            ),
                        )
                    )

    if previous_case_counts is not None:
        prev_pos, prev_neg = previous_case_counts
        if suite.positive_count < prev_pos:
            violations.append(
                GuardrailViolation(
                    code="POSITIVE_CASES_DELETED",
                    severity="blocker",
                    message=(
                        f"Positive test count dropped from {prev_pos} to {suite.positive_count}. "
                        "Do not delete failing tests to pass."
                    ),
                )
            )
        if suite.negative_count < prev_neg:
            violations.append(
                GuardrailViolation(
                    code="NEGATIVE_CASES_DELETED",
                    severity="blocker",
                    message=(
                        f"Negative test count dropped from {prev_neg} to {suite.negative_count}. "
                        "Do not delete failing negative tests to pass."
                    ),
                )
            )

    passed = all(v.severity != "blocker" for v in violations)
    return GuardrailReport(
        passed=passed,
        tdml_path=str(resolved_tdml),
        positive_count=suite.positive_count,
        negative_count=suite.negative_count,
        non_sde_negative_count=len(non_sde_negatives),
        locked_files_verified=locked_count,
        violations=violations,
        case_fingerprints=current_fingerprints,
        mutated_failing_cases=mutated_failing_cases,
    )