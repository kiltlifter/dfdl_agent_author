"""Unit tests for src/evals/ (dataset_builder, oracle materialization, run_evals, LangSmith)."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

from lxml import etree
import pytest

from daffodil.runner import (
    CompileResult,
    Diagnostic,
    DiagnosticCategory,
    TDMLTestResult,
    TestCaseResult,
)
from daffodil.tdml_parser import DocumentPart, EmbeddedSchema, TDMLSuiteRecord, TDMLTestCase
from evals import dataset_builder as db_mod
from evals import run_evals as re_mod


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------

RAW_HELDOUT_TDML = """<?xml version="1.0" encoding="UTF-8"?>
<tdml:testSuite suiteName="HeaderSuite"
    xmlns:tdml="http://www.ibm.com/xmlns/dfdl/testData"
    xmlns:xs="http://www.w3.org/2001/XMLSchema"
    xmlns:dfdl="http://www.ogf.org/dfdl/dfdl-1.0/">

  <tdml:defineSchema name="secretGroundTruthSchema">
    <xs:element name="Header" type="xs:string" dfdl:lengthKind="explicit" dfdl:length="4"/>
  </tdml:defineSchema>

  <tdml:parserTestCase name="pos_valid_1" root="Header" model="secretGroundTruthSchema" roundTrip="onePass">
    <tdml:document><tdml:documentPart type="text">ABCD</tdml:documentPart></tdml:document>
    <tdml:infoset><tdml:dfdlInfoset><Header>ABCD</Header></tdml:dfdlInfoset></tdml:infoset>
  </tdml:parserTestCase>

  <tdml:parserTestCase name="neg_truncated" root="Header" model="secretGroundTruthSchema">
    <tdml:document><tdml:documentPart type="text">AB</tdml:documentPart></tdml:document>
    <tdml:errors><tdml:error>Parse Error: insufficient bits</tdml:error></tdml:errors>
  </tdml:parserTestCase>

  <tdml:parserTestCase name="sde_only_case" root="Header" model="secretGroundTruthSchema">
    <tdml:document><tdml:documentPart type="text">XXXX</tdml:documentPart></tdml:document>
    <tdml:errors><tdml:error>Schema Definition Error: invalid property</tdml:error></tdml:errors>
  </tdml:parserTestCase>
</tdml:testSuite>
"""


def _make_suite_record(
    source_tdml: Path,
    *,
    include_positive: bool = True,
    include_negative: bool = True,
) -> TDMLSuiteRecord:
    cases: list[TDMLTestCase] = []
    if include_positive:
        cases.append(
            TDMLTestCase(
                name="pos_valid_1",
                case_type="parser",
                polarity="positive",
                is_sde_test=False,
                root="Header",
                model="secretGroundTruthSchema",
                round_trip="onePass",
                description="Valid 4-byte ASCII header",
                representations=["text"],
                document_parts=[DocumentPart(part_type="text", content="ABCD")],
                expected_infoset_xml="<Header>ABCD</Header>",
            )
        )
    if include_negative:
        cases.append(
            TDMLTestCase(
                name="neg_truncated",
                case_type="parser",
                polarity="negative",
                is_sde_test=False,
                root="Header",
                model="secretGroundTruthSchema",
                description="Truncated 2-byte header must fail",
                expected_errors=["Parse Error: insufficient bits"],
            )
        )
    # SDE-only negative case should be excluded from heldout_negative_cases
    cases.append(
        TDMLTestCase(
            name="sde_only_case",
            case_type="parser",
            polarity="negative",
            is_sde_test=True,
            root="Header",
            model="secretGroundTruthSchema",
            expected_errors=["Schema Definition Error: invalid property"],
        )
    )
    return TDMLSuiteRecord(
        suite_id="section05/HeaderSuite.tdml",
        suite_name="HeaderSuite",
        source_path=str(source_tdml),
        spec_section="section05/simple_types",
        description="Fixed-width 4-byte ASCII header",
        embedded_schemas=[
            EmbeddedSchema(
                name="secretGroundTruthSchema",
                xml="<xs:element name='Header' dfdl:length='4'/>",
            )
        ],
        test_cases=cases,
    )


def _make_fake_runner_factory(
    *,
    compile_success: bool = True,
    warnings: list[Diagnostic] | None = None,
    case_statuses: dict[str, str] | None = None,
) -> Any:
    statuses = case_statuses or {}
    warns = warnings or []

    class _FakeRunner:
        def __init__(self, build_dir: Any, **kwargs: Any) -> None:
            self.build_dir = Path(build_dir)

        def save_parser(self, schema_path: Any, **kwargs: Any) -> CompileResult:
            return CompileResult(
                success=compile_success,
                schema_path=str(schema_path),
                parser_path=str(self.build_dir / "parser.bin") if compile_success else None,
                return_code=0 if compile_success else 1,
                duration_ms=10,
                warnings=warns,
            )

        def run_tdml(self, tdml_path: Any, test_names: Any = None, **kwargs: Any) -> TDMLTestResult:
            names = list(test_names or statuses.keys())
            cases = [TestCaseResult(name=n, status=statuses.get(n, "fail")) for n in names]
            passed = sum(1 for c in cases if c.status == "pass")
            failed = len(cases) - passed
            return TDMLTestResult(
                success=(failed == 0 and len(cases) > 0),
                tdml_path=str(tdml_path),
                return_code=0 if failed == 0 else 1,
                duration_ms=15,
                total=len(cases),
                passed=passed,
                failed=failed,
                cases=cases,
            )

    return _FakeRunner


# ---------------------------------------------------------------------------
# 1. dataset_builder.py
# ---------------------------------------------------------------------------


def test_build_eval_task_strips_schema_and_excludes_sde_negatives(tmp_path: Path) -> None:
    tdml_file = tmp_path / "HeaderSuite.tdml"
    tdml_file.write_text(RAW_HELDOUT_TDML, encoding="utf-8")

    suite = _make_suite_record(tdml_file)
    task = db_mod.build_eval_task(suite)

    assert task is not None
    assert task.task_id == "section05__HeaderSuite"
    assert task.root_element == "Header"
    assert task.heldout_positive_cases == ["pos_valid_1"]
    assert task.heldout_negative_cases == ["neg_truncated"]
    assert task.roundtrip_cases == ["pos_valid_1"]
    assert "secretGroundTruthSchema" not in task.spec_prompt
    assert "dfdl:length" not in task.spec_prompt
    assert "Header" in task.spec_prompt


def test_build_eval_task_returns_none_without_positives(tmp_path: Path) -> None:
    tdml_file = tmp_path / "NegOnly.tdml"
    tdml_file.write_text(RAW_HELDOUT_TDML, encoding="utf-8")
    suite = _make_suite_record(tdml_file, include_positive=False, include_negative=True)
    assert db_mod.build_eval_task(suite) is None


def test_build_eval_dataset_filters_and_roundtrips_jsonl(tmp_path: Path) -> None:
    tdml_file = tmp_path / "HeaderSuite.tdml"
    tdml_file.write_text(RAW_HELDOUT_TDML, encoding="utf-8")

    s_with_neg = _make_suite_record(tdml_file, include_positive=True, include_negative=True)
    s_no_neg = _make_suite_record(tdml_file, include_positive=True, include_negative=False)
    s_no_neg.suite_id = "section05/PosOnlySuite.tdml"

    heldout_jsonl = tmp_path / "eval_heldout.jsonl"
    heldout_jsonl.write_text(
        s_with_neg.model_dump_json() + "\n" + s_no_neg.model_dump_json() + "\n",
        encoding="utf-8",
    )

    all_tasks = db_mod.build_eval_dataset(heldout_jsonl)
    assert len(all_tasks) == 2

    neg_only = db_mod.build_eval_dataset(heldout_jsonl, require_negatives=True)
    assert len(neg_only) == 1
    assert neg_only[0].suite_id == "section05/HeaderSuite.tdml"

    limited = db_mod.build_eval_dataset(heldout_jsonl, limit=1)
    assert len(limited) == 1

    out_jsonl = tmp_path / "eval_tasks.jsonl"
    db_mod.write_eval_tasks(all_tasks, out_jsonl)
    reloaded = db_mod.load_eval_tasks(out_jsonl)
    assert [t.task_id for t in reloaded] == [t.task_id for t in all_tasks]


def test_materialize_oracle_tdml_strips_define_schema_sde_and_rewrites_model(
    tmp_path: Path,
) -> None:
    tdml_file = tmp_path / "HeaderSuite.tdml"
    tdml_file.write_text(RAW_HELDOUT_TDML, encoding="utf-8")
    suite = _make_suite_record(tdml_file)
    task = db_mod.build_eval_task(suite)
    assert task is not None

    agent_schema = tmp_path / "build" / "schema.dfdl.xsd"
    agent_schema.parent.mkdir(parents=True)
    agent_schema.write_text("<xs:schema/>", encoding="utf-8")

    oracle_out = tmp_path / "build" / "_oracle_eval.tdml"
    result_path = db_mod.materialize_oracle_tdml(task, agent_schema, oracle_out)
    assert result_path.is_file()

    root = etree.parse(str(result_path)).getroot()
    local_tags = [etree.QName(c.tag).localname for c in root if isinstance(c.tag, str)]
    assert "defineSchema" not in local_tags

    remaining_cases = [
        c for c in root if isinstance(c.tag, str) and etree.QName(c.tag).localname == "parserTestCase"
    ]
    names = [c.get("name") for c in remaining_cases]
    assert names == ["pos_valid_1", "neg_truncated"]
    assert "sde_only_case" not in names
    assert all(c.get("model") == str(agent_schema.resolve()) for c in remaining_cases)


# ---------------------------------------------------------------------------
# 2. run_evals.py — Deterministic Scoring & Local Suite Execution
# ---------------------------------------------------------------------------


def test_score_task_artifacts_missing_schema(tmp_path: Path) -> None:
    tdml_file = tmp_path / "HeaderSuite.tdml"
    tdml_file.write_text(RAW_HELDOUT_TDML, encoding="utf-8")
    task = db_mod.build_eval_task(_make_suite_record(tdml_file))
    assert task is not None

    bdir = tmp_path / "build" / "missing_schema"
    bdir.mkdir(parents=True)
    score = re_mod.score_task_artifacts(task, bdir)

    assert score.schema_generated is False
    assert score.zero_warning_compile is False
    assert score.fully_passed is False
    assert score.negative_rejection_rate == 0.0
    assert score.roundtrip_rate == 0.0
    assert score.failed_oracle_cases == ["pos_valid_1", "neg_truncated"]
    assert score.error and "Schema file not generated" in score.error


def test_score_task_artifacts_passes_and_detects_warnings(tmp_path: Path) -> None:
    tdml_file = tmp_path / "HeaderSuite.tdml"
    tdml_file.write_text(RAW_HELDOUT_TDML, encoding="utf-8")
    task = db_mod.build_eval_task(_make_suite_record(tdml_file))
    assert task is not None

    bdir = tmp_path / "build" / "scored"
    bdir.mkdir(parents=True)
    (bdir / "schema.dfdl.xsd").write_text("<xs:schema/>", encoding="utf-8")

    passing_score = re_mod.score_task_artifacts(
        task,
        bdir,
        runner_factory=_make_fake_runner_factory(
            compile_success=True,
            case_statuses={"pos_valid_1": "pass", "neg_truncated": "pass"},
        ),
    )
    assert passing_score.fully_passed is True
    assert passing_score.positive_parse_rate == 1.0
    assert passing_score.negative_rejection_rate == 1.0
    assert passing_score.roundtrip_rate == 1.0
    assert passing_score.failed_oracle_cases == []

    sdw_diag = Diagnostic(
        category=DiagnosticCategory.SCHEMA_DEFINITION_WARNING,
        severity="warning",
        message="unused property",
        raw_line="[warning] Schema Definition Warning: unused property",
    )
    warn_score = re_mod.score_task_artifacts(
        task,
        bdir,
        runner_factory=_make_fake_runner_factory(
            compile_success=True,
            warnings=[sdw_diag],
            case_statuses={"pos_valid_1": "pass", "neg_truncated": "fail"},
        ),
    )
    assert warn_score.zero_warning_compile is False
    assert warn_score.fully_passed is False
    assert warn_score.negative_rejection_rate == 0.0
    assert warn_score.failed_oracle_cases == ["neg_truncated"]


def test_run_eval_suite_cleans_passing_builds_and_keeps_failures(tmp_path: Path) -> None:
    tdml_file = tmp_path / "HeaderSuite.tdml"
    tdml_file.write_text(RAW_HELDOUT_TDML, encoding="utf-8")

    s1 = _make_suite_record(tdml_file)
    s1.suite_id = "section05/PassSuite.tdml"
    s2 = _make_suite_record(tdml_file)
    s2.suite_id = "section05/FailSuite.tdml"
    t1 = db_mod.build_eval_task(s1)
    t2 = db_mod.build_eval_task(s2)
    assert t1 is not None and t2 is not None

    class _FakeGraph:
        def invoke(self, state: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
            bdir = Path(state["build_dir"])
            if config["metadata"]["task_id"] == t1.task_id:
                (bdir / "schema.dfdl.xsd").write_text("<xs:schema/>", encoding="utf-8")
                return {"status": "approved", "iteration": 2}
            raise RuntimeError("simulated model timeout")

    report = re_mod.run_eval_suite(
        [t1, t2],
        graph=_FakeGraph(),
        build_root=tmp_path / "build",
        run_id="eval_unit_1",
        keep_passed_builds=False,
        env_file=tmp_path / "nonexistent.env",
        runner_factory=_make_fake_runner_factory(
            compile_success=True,
            case_statuses={"pos_valid_1": "pass", "neg_truncated": "pass"},
        ),
    )

    eval_root = tmp_path / "build" / "eval_unit_1"
    assert report.tasks_evaluated == 2
    assert report.tasks_fully_passed == 1
    assert report.avg_positive_parse_rate == 0.5
    assert report.zero_warning_rate == 0.5
    assert (eval_root / "eval_report.json").is_file()
    # Passing build dir cleaned up; failing build dir preserved for debugging
    assert not (eval_root / t1.task_id).exists()
    assert (eval_root / t2.task_id).is_dir()
    assert report.task_scores[1].error and "RuntimeError: simulated model timeout" in report.task_scores[1].error


# ---------------------------------------------------------------------------
# 3. run_evals.py — LangSmith Dataset Sync & Experiment Runner
# ---------------------------------------------------------------------------


def test_sync_tasks_to_langsmith_dataset_is_idempotent(tmp_path: Path) -> None:
    tdml_file = tmp_path / "HeaderSuite.tdml"
    tdml_file.write_text(RAW_HELDOUT_TDML, encoding="utf-8")
    t1 = db_mod.build_eval_task(_make_suite_record(tdml_file))
    assert t1 is not None

    created_examples: list[dict[str, Any]] = []

    class _FakeLSClient:
        def __init__(self) -> None:
            self.datasets: dict[str, Any] = {}

        def has_dataset(self, *, dataset_name: str) -> bool:
            return dataset_name in self.datasets

        def read_dataset(self, *, dataset_name: str) -> Any:
            return self.datasets[dataset_name]

        def create_dataset(self, *, dataset_name: str, description: str) -> Any:
            ds = SimpleNamespace(id="ds-001", name=dataset_name, description=description)
            self.datasets[dataset_name] = ds
            return ds

        def list_examples(self, *, dataset_id: str) -> list[Any]:
            return [SimpleNamespace(inputs=ex["inputs"]) for ex in created_examples]

        def create_example(self, **kwargs: Any) -> None:
            created_examples.append(kwargs)

    client = _FakeLSClient()
    ds_id_1 = re_mod.sync_tasks_to_langsmith_dataset(
        [t1], dataset_name="dfdl-heldout-test", env_file=tmp_path / "none.env", client=client
    )
    ds_id_2 = re_mod.sync_tasks_to_langsmith_dataset(
        [t1], dataset_name="dfdl-heldout-test", env_file=tmp_path / "none.env", client=client
    )

    assert ds_id_1 == "ds-001"
    assert ds_id_2 == "ds-001"
    assert len(created_examples) == 1
    assert created_examples[0]["inputs"]["task_id"] == t1.task_id


def test_run_langsmith_eval_invokes_target_and_oracle_evaluator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tdml_file = tmp_path / "HeaderSuite.tdml"
    tdml_file.write_text(RAW_HELDOUT_TDML, encoding="utf-8")
    task = db_mod.build_eval_task(_make_suite_record(tdml_file))
    assert task is not None

    class _FakeGraph:
        def invoke(self, state: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
            Path(state["build_dir"], "schema.dfdl.xsd").write_text("<xs:schema/>", encoding="utf-8")
            return {"status": "approved", "iteration": 1}

    captured: dict[str, Any] = {}

    def _fake_evaluate(target: Any, *, data: str, evaluators: list[Any], **kwargs: Any) -> dict[str, Any]:
        outputs = target({"task_id": task.task_id, "task": task.model_dump(mode="json")})
        metrics = evaluators[0](outputs)
        captured["data"] = data
        captured["outputs"] = outputs
        captured["metrics"] = metrics
        return {"data": data, "metrics": metrics}

    monkeypatch.setitem(
        sys.modules,
        "langsmith.evaluation",
        SimpleNamespace(evaluate=_fake_evaluate),
    )

    res = re_mod.run_langsmith_eval(
        "dfdl-heldout-test",
        graph=_FakeGraph(),
        build_root=tmp_path / "build",
        env_file=tmp_path / "none.env",
        runner_factory=_make_fake_runner_factory(
            compile_success=True,
            case_statuses={"pos_valid_1": "pass", "neg_truncated": "pass"},
        ),
    )

    assert res["data"] == "dfdl-heldout-test"
    by_key = {m["key"]: m["score"] for m in captured["metrics"]}
    assert by_key == {
        "positive_parse_rate": 1.0,
        "zero_warning_compile": 1.0,
        "fully_passed": 1.0,
        "negative_rejection_rate": 1.0,
        "roundtrip_rate": 1.0,
    }