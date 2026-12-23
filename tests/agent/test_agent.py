"""Unit tests for src/agent/ (config, nodes, graph, cli, --skill import, LangSmith)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from agent import cli as cli_mod
from agent import config as config_mod
from agent import graph as graph_mod
from agent import nodes as nodes_mod
from agent.state import ReviewDecision
from daffodil.guardrails import GuardrailPolicy
from daffodil.rag import DFDLKnowledgeBase
from daffodil.runner import (
    CompileResult,
    DaffodilRunReport,
    Diagnostic,
    DiagnosticCategory,
    TDMLTestResult,
    TestCaseResult,
)


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------

VALID_TDML = """<?xml version="1.0" encoding="UTF-8"?>
<tdml:testSuite suiteName="TestSuite"
    defaultIgnoreUnexpectedWarnings="false"
    xmlns:tdml="http://www.ibm.com/xmlns/dfdl/testData">
  <tdml:parserTestCase name="pos_1" root="root" model="schema.dfdl.xsd" roundTrip="onePass">
    <tdml:document><tdml:documentPart type="text">hello</tdml:documentPart></tdml:document>
    <tdml:infoset><tdml:dfdlInfoset><root>hello</root></tdml:dfdlInfoset></tdml:infoset>
  </tdml:parserTestCase>
  <tdml:parserTestCase name="neg_1" root="root" model="schema.dfdl.xsd">
    <tdml:document><tdml:documentPart type="text">!!!</tdml:documentPart></tdml:document>
    <tdml:errors><tdml:error>Parse Error: invalid header magic</tdml:error></tdml:errors>
  </tdml:parserTestCase>
</tdml:testSuite>
"""

INVALID_GUARDRAIL_TDML = """<?xml version="1.0" encoding="UTF-8"?>
<tdml:testSuite suiteName="WeakSuite"
    defaultIgnoreUnexpectedWarnings="true"
    xmlns:tdml="http://www.ibm.com/xmlns/dfdl/testData">
  <tdml:parserTestCase name="pos_only" root="root" model="schema.dfdl.xsd" roundTrip="none">
    <tdml:document><tdml:documentPart type="text">hello</tdml:documentPart></tdml:document>
    <tdml:infoset><tdml:dfdlInfoset><root>hello</root></tdml:dfdlInfoset></tdml:infoset>
  </tdml:parserTestCase>
</tdml:testSuite>
"""


def _clear_env_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "LANGSMITH_TRACING",
        "LANGCHAIN_TRACING_V2",
        "LANGSMITH_API_KEY",
        "LANGCHAIN_API_KEY",
        "LANGSMITH_PROJECT",
        "LANGCHAIN_PROJECT",
        "LANGSMITH_ENDPOINT",
        "LANGCHAIN_ENDPOINT",
        "DFDL_BUILDER_MODEL",
        "DFDL_CRITIC_MODEL",
        "DFDL_BASE_URL",
        "DFDL_CRITIC_BASE_URL",
        "OPENAI_BASE_URL",
        "DAFFODIL_BIN",
        "DFDL_SKILLS",
    ):
        monkeypatch.delenv(key, raising=False)


def _make_skill_dir(base: Path, name: str, body: str = "# Skill\nUse DFDL.") -> Path:
    sdir = base / name
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "SKILL.md").write_text(body, encoding="utf-8")
    return sdir


# ---------------------------------------------------------------------------
# 1. Config & LangSmith (.env loading + precedence + RunnableConfig)
# ---------------------------------------------------------------------------


def test_configure_environment_loads_dotenv_and_skills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_env_keys(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "LANGSMITH_TRACING=true",
                "LANGSMITH_API_KEY=ls_test_key_123",
                "LANGSMITH_PROJECT=my-dfdl-proj",
                "DFDL_BUILDER_MODEL=qwen2.5-coder-32b",
                "DFDL_CRITIC_MODEL=gpt-4.1-mini",
                "DFDL_BASE_URL=http://localhost:8080/v1",
                "DAFFODIL_BIN=/opt/daffodil/bin/daffodil",
                f"DFDL_SKILLS=./skills/a, ./skills/b{os.pathsep}./skills/c",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    settings = config_mod.configure_environment(env_file=env_file)

    assert settings.env_file_loaded == str(env_file.resolve())
    assert settings.langsmith_tracing is True
    assert settings.langsmith_api_key_set is True
    assert settings.langsmith_project == "my-dfdl-proj"
    assert settings.builder_model == "qwen2.5-coder-32b"
    assert settings.critic_model == "gpt-4.1-mini"
    assert settings.base_url == "http://localhost:8080/v1"
    assert settings.daffodil_bin == "/opt/daffodil/bin/daffodil"
    assert settings.skill_paths == ["./skills/a", "./skills/b", "./skills/c"]
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGCHAIN_TRACING_V2"] == "true"
    assert os.environ["LANGSMITH_PROJECT"] == "my-dfdl-proj"


def test_configure_environment_precedence_and_disable_tracing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_env_keys(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LANGSMITH_TRACING=true\nLANGSMITH_PROJECT=from-dotenv\nLANGCHAIN_API_KEY=legacy_key\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LANGSMITH_PROJECT", "from-shell")

    settings = config_mod.configure_environment(
        env_file=env_file,
        langsmith_project="from-cli-arg",
        enable_tracing=False,
    )

    assert settings.langsmith_project == "from-cli-arg"
    assert settings.langsmith_tracing is False
    assert settings.langsmith_api_key_set is True
    assert os.environ["LANGSMITH_TRACING"] == "false"
    assert os.environ["LANGCHAIN_TRACING_V2"] == "false"
    assert os.environ["LANGSMITH_API_KEY"] == "legacy_key"


def test_build_run_config_deduplicates_tags() -> None:
    cfg = config_mod.build_run_config(
        thread_id="run_42",
        run_name="dfdl_author:Header",
        tags=["cli", "dfdl_agent_author", "cli"],
        metadata={"skills": ["./skills/dfdl"]},
    )
    assert cfg["configurable"] == {"thread_id": "run_42"}
    assert cfg["run_name"] == "dfdl_author:Header"
    assert cfg["tags"] == ["dfdl_agent_author", "cli"]
    assert cfg["metadata"] == {"skills": ["./skills/dfdl"]}


# ---------------------------------------------------------------------------
# 2. Skill Discovery & StateBackend Virtual Mounting
# ---------------------------------------------------------------------------


def test_discover_skill_dirs_supports_file_dir_and_parent_with_dedup(tmp_path: Path) -> None:
    parent = tmp_path / "skills_root"
    s_alpha = _make_skill_dir(parent, "alpha")
    s_beta = _make_skill_dir(parent, "beta")
    standalone = _make_skill_dir(tmp_path, "gamma")

    discovered = nodes_mod._discover_skill_dirs(
        [
            parent,  # parent folder containing alpha & beta
            s_alpha,  # duplicate single skill dir
            standalone / "SKILL.md",  # direct SKILL.md path
        ]
    )
    assert discovered == [s_alpha.resolve(), s_beta.resolve(), standalone.resolve()]


def test_discover_skill_dirs_errors_on_invalid_paths(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        nodes_mod._discover_skill_dirs([tmp_path / "missing"])

    bad_file = tmp_path / "README.md"
    bad_file.write_text("not a skill", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected a SKILL.md"):
        nodes_mod._discover_skill_dirs([bad_file])

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="No SKILL.md found"):
        nodes_mod._discover_skill_dirs([empty_dir])


def test_load_skill_files_mounts_under_virtual_skills_and_skips_hidden_and_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sdir = _make_skill_dir(tmp_path, "dfdl-binary", "---\nname: dfdl-binary\n---\n# Guide\n")
    ref_dir = sdir / "references"
    ref_dir.mkdir()
    (ref_dir / "idioms.md").write_text("lengthKind='explicit'", encoding="utf-8")
    (sdir / ".hidden.md").write_text("secret", encoding="utf-8")
    pycache = sdir / "__pycache__"
    pycache.mkdir()
    (pycache / "mod.pyc").write_bytes(b"\xff\xfe\x00\x01")
    (sdir / "image.bin").write_bytes(b"\x80\x81\x82\xff")

    fake_utils = SimpleNamespace(create_file_data=lambda content: {"content": content.splitlines()})
    monkeypatch.setitem(sys.modules, "deepagents.backends.utils", fake_utils)

    sources, files = nodes_mod.load_skill_files([sdir])
    assert sources == ["/skills/"]
    assert set(files.keys()) == {
        "/skills/dfdl-binary/SKILL.md",
        "/skills/dfdl-binary/references/idioms.md",
    }
    assert files["/skills/dfdl-binary/references/idioms.md"]["content"] == [
        "lengthKind='explicit'"
    ]


def test_load_skill_files_empty_returns_empty() -> None:
    assert nodes_mod.load_skill_files(None) == ([], {})
    assert nodes_mod.load_skill_files([]) == ([], {})


# ---------------------------------------------------------------------------
# 3. Scoped build_dir & Daffodil CLI Tools
# ---------------------------------------------------------------------------


def test_build_dir_tools_roundtrip_and_traversal_block(tmp_path: Path) -> None:
    bdir = tmp_path / "build" / "run_1"
    tools = {t.name: t for t in nodes_mod.create_build_dir_tools(bdir)}

    assert tools["list_build_files"].invoke({}) == "(empty build_dir)"
    msg = tools["write_build_file"].invoke(
        {"relative_path": "sub/schema.dfdl.xsd", "content": "<xs:schema/>"}
    )
    assert "12 bytes" in msg
    assert tools["read_build_file"].invoke({"relative_path": "sub/schema.dfdl.xsd"}) == "<xs:schema/>"
    assert tools["list_build_files"].invoke({}) == "sub/schema.dfdl.xsd"
    assert "File not found" in tools["read_build_file"].invoke({"relative_path": "nope.xsd"})

    # Direct helper still enforces ValueError for internal callers
    with pytest.raises(ValueError, match="escapes build_dir"):
        nodes_mod._resolve_within(bdir, "../escape.txt")

    # Tool wrappers return recoverable error strings instead of crashing the agent
    write_err = tools["write_build_file"].invoke(
        {"relative_path": "../escape.txt", "content": "bad"}
    )
    assert "escapes build_dir" in write_err
    assert "relative to build_dir" in write_err
    assert not (tmp_path / "build" / "escape.txt").exists()

    read_err = tools["read_build_file"].invoke({"relative_path": "../escape.txt"})
    assert "escapes build_dir" in read_err
    assert "relative to build_dir" in read_err


def test_build_dir_tools_handle_binary_files_safely(tmp_path: Path) -> None:
    bdir = tmp_path / "build" / "run_bin"
    bdir.mkdir(parents=True)
    (bdir / "schema.dfdl.bin").write_bytes(b"\x00\x01\x02\x03\xe2\xff")
    (bdir / "opaque.raw").write_bytes(b"header\xe2\x28invalid")
    (bdir / "schema.dfdl.xsd").write_text("<xs:schema/>", encoding="utf-8")

    tools = {t.name: t for t in nodes_mod.create_build_dir_tools(bdir)}

    listing = tools["list_build_files"].invoke({})
    assert "schema.dfdl.bin [binary, 6 bytes]" in listing
    assert "schema.dfdl.xsd" in listing

    bin_msg = tools["read_build_file"].invoke({"relative_path": "schema.dfdl.bin"})
    assert "Cannot read binary file" in bin_msg
    assert "6 bytes" in bin_msg

    raw_msg = tools["read_build_file"].invoke({"relative_path": "opaque.raw"})
    assert "non-UTF-8" in raw_msg


def test_daffodil_tools_use_user_binary_and_surface_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bdir = tmp_path / "build" / "run_daffodil"
    bdir.mkdir(parents=True)
    (bdir / "schema.dfdl.xsd").write_text("<xs:schema/>", encoding="utf-8")
    (bdir / "agent_tests.tdml").write_text(VALID_TDML, encoding="utf-8")

    captured_init: dict[str, Any] = {}

    class _FakeRunner:
        def __init__(self, build_dir: Any, **kwargs: Any) -> None:
            captured_init["build_dir"] = Path(build_dir)
            captured_init.update(kwargs)

        def save_parser(self, schema_path: Any, **kwargs: Any) -> CompileResult:
            return CompileResult(
                success=False,
                schema_path=str(schema_path),
                return_code=1,
                duration_ms=12,
                sde_errors=[
                    Diagnostic(
                        category=DiagnosticCategory.SCHEMA_DEFINITION_ERROR,
                        severity="error",
                        message="Property lengthKind is required",
                        raw_line="[error] Schema Definition Error: Property lengthKind is required",
                    )
                ],
            )

        def run_tdml(self, tdml_path: Any, **kwargs: Any) -> TDMLTestResult:
            return TDMLTestResult(
                success=False,
                tdml_path=str(tdml_path),
                return_code=1,
                duration_ms=18,
                total=2,
                passed=1,
                failed=1,
                cases=[
                    TestCaseResult(name="pos_1", status="pass"),
                    TestCaseResult(name="neg_1", status="fail", details="Left over data at byte 4"),
                ],
                leftover_data_errors=[
                    Diagnostic(
                        category=DiagnosticCategory.LEFT_OVER_DATA,
                        severity="error",
                        message="Left over data. Consumed 32 bit(s)",
                        raw_line="Left over data. Consumed 32 bit(s)",
                    )
                ],
                trace_tail="parser trace line 1" if kwargs.get("trace") else None,
            )

        def compile_and_test(self, schema_path: Any, tdml_path: Any, **kwargs: Any) -> DaffodilRunReport:
            return DaffodilRunReport(
                build_dir=str(bdir),
                overall_success=False,
                compile_result=self.save_parser(schema_path),
            )

    monkeypatch.setattr(nodes_mod, "DaffodilRunner", _FakeRunner)

    tools = {
        t.name: t
        for t in nodes_mod.create_daffodil_tools(
            bdir,
            daffodil_bin="/opt/custom/bin/daffodil",
        )
    }

    assert captured_init["daffodil_bin"] == "/opt/custom/bin/daffodil"

    compile_out = tools["compile_dfdl_schema"].invoke({"schema_relative_path": "schema.dfdl.xsd"})
    assert "compile_success=False" in compile_out
    assert "[SDE] Property lengthKind is required" in compile_out

    tdml_out = tools["run_tdml_tests"].invoke(
        {"tdml_relative_path": "agent_tests.tdml", "trace": True}
    )
    assert "tdml_success=False" in tdml_out
    assert "[FAIL] neg_1" in tdml_out
    assert "[LEFT_OVER_DATA]" in tdml_out
    assert "parser trace line 1" in tdml_out

    combined_out = tools["compile_and_test_dfdl"].invoke(
        {"schema_relative_path": "schema.dfdl.xsd", "tdml_relative_path": "agent_tests.tdml"}
    )
    assert "overall_success=False" in combined_out

    # Path escapes return recoverable error strings across all Daffodil tools
    compile_err = tools["compile_dfdl_schema"].invoke(
        {"schema_relative_path": "../outside.dfdl.xsd"}
    )
    assert "escapes build_dir" in compile_err
    assert "relative to build_dir" in compile_err

    tdml_err = tools["run_tdml_tests"].invoke({"tdml_relative_path": "../outside.tdml"})
    assert "escapes build_dir" in tdml_err

    combined_err = tools["compile_and_test_dfdl"].invoke(
        {"schema_relative_path": "../outside.dfdl.xsd", "tdml_relative_path": "agent_tests.tdml"}
    )
    assert "escapes build_dir" in combined_err


# ---------------------------------------------------------------------------
# 4. Graph Nodes (build_node, test_node, review_node, hitl_node) & Routing
# ---------------------------------------------------------------------------


def test_make_build_node_passes_skills_daffodil_tools_and_snapshots_locked_tdml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    skill_dir = _make_skill_dir(tmp_path, "dfdl-tips", "# Tips")
    locked = tmp_path / "locked.tdml"
    locked.write_text(VALID_TDML, encoding="utf-8")

    fake_utils = SimpleNamespace(create_file_data=lambda text: {"content": text.splitlines()})
    monkeypatch.setitem(sys.modules, "deepagents.backends.utils", fake_utils)

    captured_create: dict[str, Any] = {}
    captured_invoke: dict[str, Any] = {}

    class _FakeDeepAgent:
        def invoke(self, payload: dict[str, Any]) -> dict[str, Any]:
            captured_invoke.update(payload)
            return {"messages": []}

    def _fake_create_deep_agent(**kwargs: Any) -> _FakeDeepAgent:
        captured_create.update(kwargs)
        return _FakeDeepAgent()

    monkeypatch.setattr(nodes_mod, "create_deep_agent", _fake_create_deep_agent)

    kb = DFDLKnowledgeBase([], [])
    build_node = nodes_mod.make_build_node(
        "fake-model",
        kb,
        skill_paths=[skill_dir],
        daffodil_bin="/opt/custom/bin/daffodil",
    )
    state = graph_mod.make_initial_state(
        spec_text="Parse a 4-byte header",
        build_dir=tmp_path / "build" / "r1",
        root_element="Header",
        locked_tdml_paths=[locked],
    )

    out = build_node(state)

    tool_names = {t.name for t in captured_create["tools"]}
    assert {"compile_dfdl_schema", "run_tdml_tests", "compile_and_test_dfdl"} <= tool_names
    assert captured_create["skills"] == ["/skills/"]
    assert "/skills/dfdl-tips/SKILL.md" in captured_invoke["files"]
    assert out["iteration"] == 1
    assert out["status"] == "running"
    assert str(locked.resolve()) in out["locked_snapshots"]


def test_make_test_node_runs_compile_repeat_trace_and_locked_suites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bdir = tmp_path / "build" / "r2"
    bdir.mkdir(parents=True)
    locked = tmp_path / "locked.tdml"
    locked.write_text(VALID_TDML, encoding="utf-8")

    compile_ok = CompileResult(
        success=True,
        schema_path=str(bdir / "schema.dfdl.xsd"),
        parser_path=str(bdir / "p.bin"),
        return_code=0,
        duration_ms=25,
    )
    tdml_fail = TDMLTestResult(
        success=False,
        tdml_path=str(bdir / "agent_tests.tdml"),
        return_code=1,
        duration_ms=30,
        total=1,
        passed=0,
        failed=1,
        cases=[TestCaseResult(name="case_a", status="fail")],
    )
    trace_res = TDMLTestResult(
        success=False,
        tdml_path=str(bdir / "agent_tests.tdml"),
        return_code=1,
        duration_ms=15,
        total=1,
        passed=0,
        failed=1,
        trace_tail="trace line",
    )
    locked_ok = TDMLTestResult(
        success=True,
        tdml_path=str(locked),
        return_code=0,
        duration_ms=20,
        total=1,
        passed=1,
        failed=0,
    )

    calls: list[tuple[str, Any]] = []

    class _FakeRunner:
        def __init__(self, build_dir: Any, **kwargs: Any) -> None:
            calls.append(("init", str(build_dir)))

        def compile_and_test(self, *args: Any, **kwargs: Any) -> DaffodilRunReport:
            calls.append(("compile_and_test", kwargs))
            return DaffodilRunReport(
                build_dir=str(bdir),
                overall_success=False,
                compile_result=compile_ok,
                test_result=tdml_fail,
                focused_trace=None,
            )

        def run_tdml(self, tdml_path: Any, **kwargs: Any) -> TDMLTestResult:
            calls.append(("run_tdml", (str(tdml_path), kwargs)))
            if kwargs.get("trace"):
                return trace_res
            return locked_ok

    monkeypatch.setattr(nodes_mod, "DaffodilRunner", _FakeRunner)

    test_node = nodes_mod.make_test_node()
    state = graph_mod.make_initial_state(
        spec_text="spec",
        build_dir=bdir,
        locked_tdml_paths=[locked],
    )
    state["schema_path"] = str(bdir / "schema.dfdl.xsd")
    state["tdml_path"] = str(bdir / "agent_tests.tdml")
    state["last_failed_cases"] = ["case_a"]  # triggers repeat-failure trace

    out = test_node(state)

    assert out["last_failed_cases"] == ["case_a"]
    assert out["last_run_report"]["focused_trace"]["trace_tail"] == "trace line"
    assert len(out["locked_run_reports"]) == 1
    assert out["locked_run_reports"][0]["success"] is True


def test_review_node_short_circuits_on_guardrail_failure_without_llm_call(
    tmp_path: Path,
) -> None:
    bdir = tmp_path / "build" / "r3"
    bdir.mkdir(parents=True)
    tdml_path = bdir / "agent_tests.tdml"
    tdml_path.write_text(INVALID_GUARDRAIL_TDML, encoding="utf-8")

    structured_mock = MagicMock()
    critic_mock = MagicMock()
    critic_mock.with_structured_output.return_value = structured_mock

    review_node = nodes_mod.make_review_node(critic_mock, DFDLKnowledgeBase([], []))
    state = graph_mod.make_initial_state(spec_text="spec", build_dir=bdir)
    state["schema_path"] = str(bdir / "schema.dfdl.xsd")
    state["tdml_path"] = str(tdml_path)
    state["iteration"] = 1
    state["last_run_report"] = {"overall_success": True}

    out = review_node(state)

    assert out["status"] == "running"
    assert out["review_decision"]["approved"] is False
    assert "guardrails failed" in out["review_decision"]["root_cause"].lower()
    structured_mock.invoke.assert_not_called()


def test_review_node_blocks_approval_when_daffodil_tests_failed(tmp_path: Path) -> None:
    bdir = tmp_path / "build" / "r4"
    bdir.mkdir(parents=True)
    schema_path = bdir / "schema.dfdl.xsd"
    schema_path.write_text("<xs:schema/>", encoding="utf-8")
    tdml_path = bdir / "agent_tests.tdml"
    tdml_path.write_text(VALID_TDML, encoding="utf-8")

    # Critic mistakenly attempts to approve despite failing test report
    structured_mock = MagicMock()
    structured_mock.invoke.return_value = ReviewDecision(approved=True)
    critic_mock = MagicMock()
    critic_mock.with_structured_output.return_value = structured_mock

    review_node = nodes_mod.make_review_node(
        critic_mock,
        DFDLKnowledgeBase([], []),
        policy=GuardrailPolicy(min_positive_cases=1, min_negative_cases=1),
    )
    state = graph_mod.make_initial_state(spec_text="spec", build_dir=bdir)
    state["schema_path"] = str(schema_path)
    state["tdml_path"] = str(tdml_path)
    state["iteration"] = 1
    sde_diag = Diagnostic(
        category=DiagnosticCategory.SCHEMA_DEFINITION_ERROR,
        severity="error",
        message="missing length",
        raw_line="[error] Schema Definition Error: missing length",
    )
    state["last_run_report"] = {
        "overall_success": False,
        "compile_result": {"sde_errors": [sde_diag.model_dump()]},
    }

    out = review_node(state)

    structured_mock.invoke.assert_called_once()
    assert out["status"] == "running"
    assert out["review_decision"]["approved"] is False
    assert "did not pass" in out["review_decision"]["root_cause"].lower()


def test_hitl_node_handles_approve_retry_and_abort(monkeypatch: pytest.MonkeyPatch) -> None:
    state = graph_mod.make_initial_state(spec_text="spec", build_dir="build/r", max_iterations=3)
    state["iteration"] = 3

    monkeypatch.setattr(
        nodes_mod,
        "interrupt",
        lambda payload: {"action": "approve", "override_reason": "bad sample capture"},
    )
    assert nodes_mod.hitl_node(state) == {
        "status": "approved_with_override",
        "human_override": True,
        "override_reason": "bad sample capture",
    }

    monkeypatch.setattr(
        nodes_mod,
        "interrupt",
        lambda payload: {"action": "retry", "guidance": "use explicit length", "extra_iterations": 2},
    )
    retry_out = nodes_mod.hitl_node(state)
    assert retry_out["status"] == "running"
    assert retry_out["human_guidance"] == "use explicit length"
    assert retry_out["max_iterations"] == 5

    monkeypatch.setattr(nodes_mod, "interrupt", lambda payload: {"action": "abort"})
    assert nodes_mod.hitl_node(state) == {"status": "aborted"}


def test_graph_routing_functions() -> None:
    assert graph_mod.route_after_review({"status": "approved", "iteration": 1, "max_iterations": 5}) == "__end__"
    assert graph_mod.route_after_review({"status": "aborted", "iteration": 1, "max_iterations": 5}) == "__end__"
    assert graph_mod.route_after_review({"status": "running", "iteration": 2, "max_iterations": 5}) == "build"
    assert graph_mod.route_after_review({"status": "running", "iteration": 5, "max_iterations": 5}) == "hitl"
    assert (
        graph_mod.route_after_review(
            {"status": "running", "iteration": 5, "max_iterations": 5, "allow_hitl": False}
        )
        == "__end__"
    )
    assert graph_mod.route_after_hitl({"status": "running"}) == "build"
    assert graph_mod.route_after_hitl({"status": "aborted"}) == "__end__"


def test_review_node_includes_multifile_schemas_tdml_doc_manifest_and_spec_gaps(
    tmp_path: Path,
) -> None:
    from agent.doc_tools import DocCatalog

    bdir = tmp_path / "build" / "r_multi"
    bdir.mkdir(parents=True)
    schema_path = bdir / "schema.dfdl.xsd"
    schema_path.write_text("<xs:schema id='primary'/>", encoding="utf-8")
    (bdir / "companion_records.dfdl.xsd").write_text(
        "<xs:schema id='companion'/>", encoding="utf-8"
    )
    smoke_dir = bdir / "_smoke"
    smoke_dir.mkdir()
    (smoke_dir / "ignored.dfdl.xsd").write_text("<xs:schema id='smoke_only'/>", encoding="utf-8")
    tdml_path = bdir / "agent_tests.tdml"
    tdml_path.write_text(VALID_TDML, encoding="utf-8")

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "packet_icd.md").write_text("# Packet ICD\n4-byte header\n", encoding="utf-8")
    catalog = DocCatalog.from_dirs([docs_dir])

    captured_messages: list[Any] = []
    structured_mock = MagicMock()

    def _fake_invoke(msgs: list[Any]) -> ReviewDecision:
        captured_messages.extend(msgs)
        return ReviewDecision(
            approved=False,
            root_cause="Missing bit alignment on header flags.",
            spec_gaps=["Flags field should be 4-bit unsigned int, not xs:string."],
            repair_instructions=["Update flags element in companion_records.dfdl.xsd."],
        )

    structured_mock.invoke.side_effect = _fake_invoke
    critic_mock = MagicMock()
    critic_mock.with_structured_output.return_value = structured_mock

    review_node = nodes_mod.make_review_node(
        critic_mock,
        DFDLKnowledgeBase([], []),
        policy=GuardrailPolicy(min_positive_cases=1, min_negative_cases=1),
        doc_catalog=catalog,
    )
    state = graph_mod.make_initial_state(spec_text="4-byte header spec", build_dir=bdir)
    state["schema_path"] = str(schema_path)
    state["tdml_path"] = str(tdml_path)
    state["iteration"] = 1
    state["last_run_report"] = {
        "overall_success": True,
        "compile_result": {
            "success": True,
            "return_code": 0,
            "sde_errors": [],
            "warnings": [],
            "raw_stdout": "NOISY_STDOUT_BLOB_SHOULD_NOT_BE_DUMPED",
        },
        "test_result": {
            "success": True,
            "total": 2,
            "passed": 2,
            "failed": 0,
            "not_found": 0,
            "cases": [],
            "raw_stdout": "ANOTHER_NOISY_BLOB",
        },
    }

    out = review_node(state)

    human_prompt = captured_messages[1].content
    assert "schema.dfdl.xsd" in human_prompt
    assert "companion_records.dfdl.xsd" in human_prompt
    assert "<xs:schema id='companion'/>" in human_prompt
    assert "smoke_only" not in human_prompt
    assert "agent_tests.tdml" in human_prompt
    assert "pos_1" in human_prompt
    assert "packet_icd.md" in human_prompt
    assert "NOISY_STDOUT_BLOB_SHOULD_NOT_BE_DUMPED" not in human_prompt
    assert "ANOTHER_NOISY_BLOB" not in human_prompt

    assert out["status"] == "running"
    assert out["review_decision"]["spec_gaps"] == [
        "Flags field should be 4-bit unsigned int, not xs:string."
    ]
    assert "Spec gaps:" in out["review_feedback"]
    assert "Flags field should be 4-bit unsigned int" in out["review_feedback"]


def test_review_node_budget_hitl_expand_continue_abort_and_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bdir = tmp_path / "build" / "r_budget"
    bdir.mkdir(parents=True)
    schema_body = "<xs:schema>" + ("A" * 120) + "</xs:schema>"
    schema_path = bdir / "schema.dfdl.xsd"
    schema_path.write_text(schema_body, encoding="utf-8")
    tdml_path = bdir / "agent_tests.tdml"
    tdml_path.write_text(VALID_TDML, encoding="utf-8")

    seen_prompts: list[str] = []
    structured_mock = MagicMock()

    def _invoke(msgs: list[Any]) -> ReviewDecision:
        seen_prompts.append(msgs[1].content)
        return ReviewDecision(approved=True)

    structured_mock.invoke.side_effect = _invoke
    critic_mock = MagicMock()
    critic_mock.with_structured_output.return_value = structured_mock

    review_node = nodes_mod.make_review_node(
        critic_mock,
        DFDLKnowledgeBase([], []),
        policy=GuardrailPolicy(min_positive_cases=1, min_negative_cases=1),
        max_schema_chars=40,
        max_tdml_chars=5_000,
    )

    def _base_state(**overrides: Any) -> dict[str, Any]:
        st = graph_mod.make_initial_state(
            spec_text="spec",
            build_dir=bdir,
            review_max_schema_chars=40,
            review_max_tdml_chars=5_000,
            **overrides,
        )
        st["schema_path"] = str(schema_path)
        st["tdml_path"] = str(tdml_path)
        st["iteration"] = 1
        st["last_run_report"] = {"overall_success": True}
        return st

    # 1. Expand raises budget and delivers full non-truncated schema to critic
    captured_payloads: list[dict[str, Any]] = []

    def _expand(payload: dict[str, Any]) -> dict[str, Any]:
        captured_payloads.append(payload)
        return {"action": "expand"}

    monkeypatch.setattr(nodes_mod, "interrupt", _expand)
    out_expand = review_node(_base_state())
    assert captured_payloads[0]["kind"] == "budget_exceeded"
    assert captured_payloads[0]["actual_schema_chars"] == len(schema_body)
    assert out_expand["status"] == "approved"
    assert out_expand["review_max_schema_chars"] == len(schema_body)
    assert schema_body in seen_prompts[-1]
    assert "truncated at" not in seen_prompts[-1]

    # 2. Continue remembers approved truncated size so next call does not re-prompt
    interrupt_calls = 0

    def _continue(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal interrupt_calls
        interrupt_calls += 1
        return {"action": "continue"}

    monkeypatch.setattr(nodes_mod, "interrupt", _continue)
    st_cont = _base_state()
    out_cont = review_node(st_cont)
    assert interrupt_calls == 1
    assert "truncated at 40 chars" in seen_prompts[-1]
    assert out_cont["review_truncation_approved_sizes"] == (len(schema_body), len(VALID_TDML))

    st_cont["review_truncation_approved_sizes"] = out_cont["review_truncation_approved_sizes"]
    review_node(st_cont)
    assert interrupt_calls == 1  # not prompted again for same sizes

    # 3. Abort terminates cleanly without calling critic
    structured_mock.invoke.reset_mock()
    monkeypatch.setattr(nodes_mod, "interrupt", lambda payload: {"action": "abort"})
    out_abort = review_node(_base_state())
    assert out_abort["status"] == "aborted"
    structured_mock.invoke.assert_not_called()

    # 4. allow_budget_hitl=False skips interrupt entirely (e.g. headless evals)
    monkeypatch.setattr(
        nodes_mod, "interrupt", MagicMock(side_effect=AssertionError("should not interrupt"))
    )
    out_disabled = review_node(_base_state(allow_budget_hitl=False))
    assert out_disabled["status"] == "approved"


# ---------------------------------------------------------------------------
# 5. CLI (--skill merging, --no-tracing, non-interactive HITL, exit codes)
# ---------------------------------------------------------------------------


def test_cli_merges_env_and_flag_skills_and_handles_non_interactive_hitl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_env_keys(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LANGSMITH_TRACING=true\n"
        "LANGSMITH_PROJECT=env-project\n"
        "DFDL_BUILDER_MODEL=local-coder\n"
        "DFDL_SKILLS=/skills/env_a,/skills/shared\n",
        encoding="utf-8",
    )

    captured_graph_kwargs: dict[str, Any] = {}
    invoke_calls: list[tuple[Any, dict[str, Any]]] = []

    class _FakeGraph:
        def invoke(self, inp: Any, config: dict[str, Any]) -> dict[str, Any]:
            invoke_calls.append((inp, config))
            if len(invoke_calls) == 1:
                return {"__interrupt__": [SimpleNamespace(value={"message": "Paused"})]}
            return {
                "status": "aborted",
                "iteration": 1,
                "build_dir": str(tmp_path / "build" / "cli_run"),
                "schema_path": str(tmp_path / "build" / "cli_run" / "schema.dfdl.xsd"),
                "tdml_path": str(tmp_path / "build" / "cli_run" / "agent_tests.tdml"),
                "last_failed_cases": ["case_1"],
                "review_feedback": "Aborted",
            }

    def _fake_build_graph(**kwargs: Any) -> _FakeGraph:
        captured_graph_kwargs.update(kwargs)
        return _FakeGraph()

    monkeypatch.setattr(cli_mod, "create_chat_model", lambda *a, **kw: MagicMock())
    monkeypatch.setattr(cli_mod, "load_knowledge_base", lambda *a, **kw: DFDLKnowledgeBase([], []))
    monkeypatch.setattr(cli_mod, "build_dfdl_graph", _fake_build_graph)

    rc = cli_mod.main(
        [
            "--spec",
            "4-byte big-endian int",
            "--env-file",
            str(env_file),
            "--skill",
            "/skills/shared",
            "--skill",
            "/skills/cli_b",
            "--build-dir",
            str(tmp_path / "build" / "cli_run"),
            "--no-tracing",
            "--non-interactive",
        ]
    )

    assert rc == 1  # aborted -> exit 1
    assert captured_graph_kwargs["skill_paths"] == [
        "/skills/env_a",
        "/skills/shared",
        "/skills/cli_b",
    ]
    assert invoke_calls[0][1]["metadata"]["skills"] == [
        "/skills/env_a",
        "/skills/shared",
        "/skills/cli_b",
    ]

    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "aborted"
    assert summary["skills_loaded"] == ["/skills/env_a", "/skills/shared", "/skills/cli_b"]
    assert summary["langsmith_project"] is None  # disabled by --no-tracing


def test_cli_mixed_provider_routing_and_missing_google_genai_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_env_keys(monkeypatch)
    assert cli_mod._has_provider_prefix("google_genai:gemini-2.5-pro") is True
    assert cli_mod._has_provider_prefix("anthropic:claude-sonnet-4-20250514") is True
    assert cli_mod._has_provider_prefix("qwen2.5-coder:32b") is False
    assert cli_mod._has_provider_prefix("qwen2.5-coder-32b") is False

    # Missing langchain-google-genai raises a clear uv add hint
    monkeypatch.setattr(cli_mod.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(SystemExit, match="uv add langchain-google-genai"):
        cli_mod.create_chat_model("google_genai:gemini-2.5-pro")

    # Local Ollama-tagged builder + cloud Gemini critic: critic must NOT inherit base_url/api_key
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DFDL_BUILDER_MODEL=qwen2.5-coder:32b\n"
        "DFDL_BASE_URL=http://localhost:11434/v1\n"
        "DFDL_CRITIC_MODEL=google_genai:gemini-2.5-pro\n",
        encoding="utf-8",
    )

    model_calls: list[tuple[str, dict[str, Any]]] = []

    def _fake_create_model(model_name: str, **kwargs: Any) -> MagicMock:
        model_calls.append((model_name, kwargs))
        return MagicMock()

    class _ApprovedGraph:
        def invoke(self, inp: Any, config: dict[str, Any]) -> dict[str, Any]:
            return {"status": "approved", "iteration": 1, "build_dir": str(tmp_path / "b")}

    monkeypatch.setattr(cli_mod, "create_chat_model", _fake_create_model)
    monkeypatch.setattr(cli_mod, "load_knowledge_base", lambda *a, **kw: DFDLKnowledgeBase([], []))
    monkeypatch.setattr(cli_mod, "build_dfdl_graph", lambda **kw: _ApprovedGraph())

    rc = cli_mod.main(
        [
            "--spec",
            "4-byte int",
            "--env-file",
            str(env_file),
            "--api-key",
            "local-key",
            "--build-dir",
            str(tmp_path / "b"),
            "--no-tracing",
        ]
    )
    assert rc == 0
    assert model_calls[0] == (
        "qwen2.5-coder:32b",
        {
            "base_url": "http://localhost:11434/v1",
            "api_key": "local-key",
            "temperature": 0.0,
        },
    )
    assert model_calls[1] == (
        "google_genai:gemini-2.5-pro",
        {
            "base_url": None,
            "api_key": None,
            "temperature": 0.0,
        },
    )

    # Explicit --critic-base-url routes critic to its own OpenAI-compatible server
    model_calls.clear()
    rc2 = cli_mod.main(
        [
            "--spec",
            "4-byte int",
            "--env-file",
            str(env_file),
            "--critic-model",
            "critic-local",
            "--critic-base-url",
            "http://localhost:8081/v1",
            "--critic-api-key",
            "critic-key",
            "--build-dir",
            str(tmp_path / "b2"),
            "--no-tracing",
        ]
    )
    assert rc2 == 0
    assert model_calls[1] == (
        "critic-local",
        {
            "base_url": "http://localhost:8081/v1",
            "api_key": "critic-key",
            "temperature": 0.0,
        },
    )


def test_cli_budget_exceeded_interrupt_interactive_and_non_interactive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_env_keys(monkeypatch)

    # Interactive prompt helper returns expanded budgets on 'e'
    monkeypatch.setattr("builtins.input", lambda prompt: "e")
    decision = cli_mod._prompt_hitl_decision(
        {
            "kind": "budget_exceeded",
            "message": "Budget exceeded.",
            "schema_files": ["schema.dfdl.xsd", "records.dfdl.xsd"],
            "actual_schema_chars": 45_000,
            "review_max_schema_chars": 30_000,
            "actual_tdml_chars": 10_000,
            "review_max_tdml_chars": 15_000,
        }
    )
    assert decision == {
        "action": "expand",
        "review_max_schema_chars": 45_000,
        "review_max_tdml_chars": 15_000,
    }

    # Non-interactive mode continues truncated on budget_exceeded instead of aborting
    resumed_commands: list[Any] = []

    class _BudgetGraph:
        def invoke(self, inp: Any, config: dict[str, Any]) -> dict[str, Any]:
            resumed_commands.append(inp)
            if len(resumed_commands) == 1:
                return {
                    "__interrupt__": [
                        SimpleNamespace(
                            value={
                                "kind": "budget_exceeded",
                                "actual_schema_chars": 45_000,
                                "review_max_schema_chars": 30_000,
                                "actual_tdml_chars": 10_000,
                                "review_max_tdml_chars": 15_000,
                            }
                        )
                    ]
                }
            return {"status": "approved", "iteration": 1, "build_dir": str(tmp_path / "b3")}

    monkeypatch.setattr(cli_mod, "create_chat_model", lambda *a, **kw: MagicMock())
    monkeypatch.setattr(cli_mod, "load_knowledge_base", lambda *a, **kw: DFDLKnowledgeBase([], []))
    monkeypatch.setattr(cli_mod, "build_dfdl_graph", lambda **kw: _BudgetGraph())

    rc = cli_mod.main(
        [
            "--spec",
            "4-byte int",
            "--builder-model",
            "local-coder",
            "--build-dir",
            str(tmp_path / "b3"),
            "--no-tracing",
            "--non-interactive",
        ]
    )
    assert rc == 0
    assert getattr(resumed_commands[1], "resume", None) == {"action": "continue"}
    err = capsys.readouterr().err
    assert "Review artifact budget exceeded" in err


def test_patch_build_file_and_line_sliced_read_build_file(tmp_path: Path) -> None:
    bdir = tmp_path / "build" / "patch_run"
    tools = {t.name: t for t in nodes_mod.create_build_dir_tools(bdir)}

    tools["write_build_file"].invoke(
        {
            "relative_path": "schema.dfdl.xsd",
            "content": "line1\n<xs:element name='a'/>\n<xs:element name='b'/>\nline4\n",
        }
    )

    # Line-sliced read returns numbered lines
    sliced = tools["read_build_file"].invoke(
        {"relative_path": "schema.dfdl.xsd", "start_line": 2, "end_line": 3}
    )
    assert "Showing lines 2-3 of 4" in sliced
    assert "2: <xs:element name='a'/>" in sliced
    assert "3: <xs:element name='b'/>" in sliced

    # Unique patch succeeds
    res = tools["patch_build_file"].invoke(
        {
            "relative_path": "schema.dfdl.xsd",
            "old_text": "<xs:element name='b'/>",
            "new_text": "<xs:element name='b'/>\n<xs:element name='c'/>",
        }
    )
    assert "1 replacement(s)" in res
    assert "<xs:element name='c'/>" in (bdir / "schema.dfdl.xsd").read_text(encoding="utf-8")

    # Ambiguous match fails unless replace_all=True
    amb = tools["patch_build_file"].invoke(
        {
            "relative_path": "schema.dfdl.xsd",
            "old_text": "<xs:element",
            "new_text": "<xsd:element",
        }
    )
    assert "matched 3 times" in amb

    res_all = tools["patch_build_file"].invoke(
        {
            "relative_path": "schema.dfdl.xsd",
            "old_text": "<xs:element",
            "new_text": "<xsd:element",
            "replace_all": True,
        }
    )
    assert "3 replacement(s)" in res_all

    # Missing match and path escape are cleanly rejected
    assert "not found" in tools["patch_build_file"].invoke(
        {"relative_path": "schema.dfdl.xsd", "old_text": "NONEXISTENT", "new_text": "x"}
    ).lower()
    assert "escapes build_dir" in tools["patch_build_file"].invoke(
        {"relative_path": "../escape.xsd", "old_text": "a", "new_text": "b"}
    )


def test_build_node_detects_existing_workspace_and_seeds_tdml_case_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bdir = tmp_path / "build" / "resumed"
    bdir.mkdir(parents=True)
    (bdir / "schema.dfdl.xsd").write_text("<xs:schema/>", encoding="utf-8")
    (bdir / "dis_pdus.dfdl.xsd").write_text("<xs:schema id='pdus'/>", encoding="utf-8")
    (bdir / "schema.dfdl.bin").write_bytes(b"\x00\x01\x02")
    (bdir / "agent_tests.tdml").write_text(VALID_TDML, encoding="utf-8")

    captured_prompt: list[str] = []

    class _FakeAgent:
        def invoke(self, payload: dict[str, Any]) -> dict[str, Any]:
            captured_prompt.append(payload["messages"][0].content)
            return {}

    monkeypatch.setattr(nodes_mod, "create_deep_agent", lambda **kw: _FakeAgent())

    build_node = nodes_mod.make_build_node(MagicMock(), DFDLKnowledgeBase([], []))
    state = graph_mod.make_initial_state(spec_text="DIS spec", build_dir=bdir)
    out = build_node(state)

    assert len(captured_prompt) == 1
    assert "Existing Files Already Present in build_dir" in captured_prompt[0]
    assert "dis_pdus.dfdl.xsd" in captured_prompt[0]
    assert "patch_build_file" in captured_prompt[0]
    assert "schema.dfdl.bin" not in captured_prompt[0]
    assert "1 positive, 1 negative cases" in captured_prompt[0]
    assert out["previous_case_counts"] == (1, 1)


def test_review_node_and_sample_conflict_hitl_flow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bdir = tmp_path / "build" / "r_conflict"
    bdir.mkdir(parents=True)
    schema_path = bdir / "schema.dfdl.xsd"
    schema_path.write_text("<xs:schema/>", encoding="utf-8")
    tdml_path = bdir / "agent_tests.tdml"
    tdml_path.write_text(VALID_TDML, encoding="utf-8")
    bad_sample = str(tmp_path / "samples" / "capture_v7.bin")

    seen_prompts: list[str] = []
    structured_mock = MagicMock()

    def _invoke(msgs: list[Any]) -> ReviewDecision:
        seen_prompts.append(msgs[1].content)
        return ReviewDecision(
            approved=False,
            root_cause="Raw sample has unexpected 4-byte framing prefix.",
            suspected_sample_mismatch=True,
            sample_mismatch_reason="Capture starts with 0xdeadbeef framing not in ICD.",
            mismatched_sample_paths=[bad_sample],
            repair_instructions=["Verify whether capture includes transport framing."],
        )

    structured_mock.invoke.side_effect = _invoke
    critic_mock = MagicMock()
    critic_mock.with_structured_output.return_value = structured_mock

    review_node = nodes_mod.make_review_node(
        critic_mock,
        DFDLKnowledgeBase([], []),
        policy=GuardrailPolicy(min_positive_cases=1, min_negative_cases=1),
    )

    state = graph_mod.make_initial_state(spec_text="DIS v6 ICD", build_dir=bdir)
    state["schema_path"] = str(schema_path)
    state["tdml_path"] = str(tdml_path)
    state["iteration"] = 1
    state["last_run_report"] = {"overall_success": True}
    state["sample_smoke_reports"] = [
        {
            "input_path": bad_sample,
            "parse_success": False,
            "roundtrip_checked": False,
            "size_bytes": 16,
            "failure_byte_offset": 0,
            "error": "Parse Error: Assertion failed for protocolVersion == 6",
            "hex_preview": "Header bytes 0..15 (of 16 total):\n  00000000: de ad be ef",
            "parse_result": {
                "diagnostics": [{"message": "Assertion failed for protocolVersion == 6"}]
            },
        }
    ]

    out = review_node(state)
    # Critic prompt must include the sample error, diagnostics, and hex preview
    assert "[SAMPLE_ERROR] Parse Error: Assertion failed for protocolVersion == 6" in seen_prompts[0]
    assert "[SAMPLE_HEX]" in seen_prompts[0]
    assert "de ad be ef" in seen_prompts[0]
    # review_node sets status='sample_conflict' -> routes to sample_conflict_hitl
    assert out["status"] == "sample_conflict"
    assert graph_mod.route_after_review({**state, **out}) == "sample_conflict_hitl"

    # 1. User chooses 'ignore' on an otherwise passing schema -> fast-retest ('test')
    conflict_state = {**state, **out}
    captured_payload: list[dict[str, Any]] = []

    def _ignore(payload: dict[str, Any]) -> dict[str, Any]:
        captured_payload.append(payload)
        return {"action": "ignore"}

    monkeypatch.setattr(nodes_mod, "interrupt", _ignore)
    res_ignore = nodes_mod.sample_conflict_hitl_node(conflict_state)
    assert captured_payload[0]["kind"] == "spec_sample_conflict"
    assert res_ignore["ignored_sample_paths"] == [bad_sample]
    assert res_ignore["status"] == "retest"
    assert graph_mod.route_after_sample_conflict({**conflict_state, **res_ignore}) == "test"

    # 2. User chooses 'guidance' -> dismisses conflict path and routes to 'build'
    monkeypatch.setattr(
        nodes_mod,
        "interrupt",
        lambda payload: {"action": "guidance", "guidance": "Strip 4-byte transport prefix"},
    )
    res_guidance = nodes_mod.sample_conflict_hitl_node(conflict_state)
    assert res_guidance["status"] == "running"
    assert res_guidance["human_guidance"] == "Strip 4-byte transport prefix"
    assert bad_sample in res_guidance["sample_conflict_dismissed_paths"]
    assert graph_mod.route_after_sample_conflict({**conflict_state, **res_guidance}) == "build"

    # Dismissed conflict does NOT re-trigger sample_conflict on next review
    dismissed_state = {**state, "sample_conflict_dismissed_paths": [bad_sample]}
    out_after_dismiss = review_node(dismissed_state)
    assert out_after_dismiss["status"] == "running"

    # 3. User chooses 'abort' -> routes to '__end__'
    monkeypatch.setattr(nodes_mod, "interrupt", lambda payload: {"action": "abort"})
    res_abort = nodes_mod.sample_conflict_hitl_node(conflict_state)
    assert res_abort["status"] == "aborted"
    assert graph_mod.route_after_sample_conflict({**conflict_state, **res_abort}) == "__end__"


def test_cli_spec_sample_conflict_interactive_and_non_interactive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_env_keys(monkeypatch)

    # Interactive prompt returns ignore with flagged paths
    monkeypatch.setattr("builtins.input", lambda prompt: "i")
    decision = cli_mod._prompt_hitl_decision(
        {
            "kind": "spec_sample_conflict",
            "message": "Conflict detected.",
            "sample_mismatch_reason": "Capture has UDP header.",
            "flagged_paths": ["/samples/bad.bin"],
            "failing_samples": [
                {
                    "input_path": "/samples/bad.bin",
                    "size_bytes": 64,
                    "error": "Left over data",
                    "hex_preview": "  00000000: de ad be ef",
                }
            ],
        }
    )
    assert decision == {"action": "ignore", "paths": ["/samples/bad.bin"]}

    # Non-interactive mode warns and resumes with retry (does not hang or abort immediately)
    resumed: list[Any] = []

    class _ConflictGraph:
        def invoke(self, inp: Any, config: dict[str, Any]) -> dict[str, Any]:
            resumed.append(inp)
            if len(resumed) == 1:
                return {
                    "__interrupt__": [
                        SimpleNamespace(
                            value={
                                "kind": "spec_sample_conflict",
                                "flagged_paths": ["/samples/bad.bin"],
                                "sample_mismatch_reason": "Capture has UDP header.",
                            }
                        )
                    ]
                }
            return {"status": "approved", "iteration": 1, "build_dir": str(tmp_path / "b_c")}

    monkeypatch.setattr(cli_mod, "create_chat_model", lambda *a, **kw: MagicMock())
    monkeypatch.setattr(cli_mod, "load_knowledge_base", lambda *a, **kw: DFDLKnowledgeBase([], []))
    monkeypatch.setattr(cli_mod, "build_dfdl_graph", lambda **kw: _ConflictGraph())

    rc = cli_mod.main(
        [
            "--spec",
            "4-byte int",
            "--builder-model",
            "local-coder",
            "--build-dir",
            str(tmp_path / "b_c"),
            "--no-tracing",
            "--non-interactive",
        ]
    )
    assert rc == 0
    assert getattr(resumed[1], "resume", None) == {"action": "retry"}
    err = capsys.readouterr().err
    assert "Suspected spec-vs-sample conflict" in err


def test_build_node_restricts_builtin_fs_tools_keeps_task_and_handles_model_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from deepagents import FilesystemMiddleware
    from langchain_core.exceptions import ModelRefusalError
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    class _BindableFakeModel(FakeListChatModel):
        def bind_tools(self, tools: Any, **kwargs: Any) -> "_BindableFakeModel":
            return self

    # 1. Verify real create_deep_agent wiring: keeps task + ls + read_file, strips write/edit/glob/grep/execute
    real_agent_holder: list[Any] = []
    orig_create = nodes_mod.create_deep_agent

    def _spy_create(**kwargs: Any) -> Any:
        mw = kwargs.get("middleware") or []
        assert any(isinstance(m, FilesystemMiddleware) for m in mw)
        agent = orig_create(**kwargs)
        real_agent_holder.append(agent)
        return agent

    monkeypatch.setattr(nodes_mod, "create_deep_agent", _spy_create)
    build_node = nodes_mod.make_build_node(
        _BindableFakeModel(responses=["done"]),
        DFDLKnowledgeBase([], []),
    )
    state = graph_mod.make_initial_state(spec_text="4-byte int", build_dir=tmp_path / "build" / "fs")
    build_node(state)

    main_tools = set(real_agent_holder[0].nodes["tools"].bound.tools_by_name.keys())
    assert {"ls", "read_file", "task", "write_build_file", "patch_build_file"} <= main_tools
    assert not ({"write_file", "edit_file", "glob", "grep", "execute"} & main_tools)

    # Verify general-purpose subagent behind `task` also excludes write/edit/glob/grep/execute
    task_tool = real_agent_holder[0].nodes["tools"].bound.tools_by_name["task"]
    sub_tools: set[str] | None = None
    for cell in task_tool.func.__closure__ or ():
        val = cell.cell_contents
        if isinstance(val, dict) and "general-purpose" in val:
            sub_tools = set(val["general-purpose"].nodes["tools"].bound.tools_by_name.keys())
            break
    assert sub_tools is not None
    assert {"ls", "read_file", "write_build_file", "patch_build_file"} <= sub_tools
    assert not ({"write_file", "edit_file", "glob", "grep", "execute"} & sub_tools)

    # 2. Verify ModelRefusalError is caught gracefully and recorded into error_history
    class _RefusingAgent:
        def invoke(self, payload: dict[str, Any]) -> dict[str, Any]:
            raise ModelRefusalError("Blocked by safety filters")

    monkeypatch.setattr(nodes_mod, "create_deep_agent", lambda **kw: _RefusingAgent())
    out = build_node(state)
    assert out["status"] == "running"
    assert out["iteration"] == 1
    assert any("ModelRefusalError" in item for item in out["error_history"])
    assert "ModelRefusalError" in capsys.readouterr().err


def test_build_node_wires_model_call_limit_middleware(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from langchain.agents.middleware import ModelCallLimitMiddleware

    captured_mw: list[Any] = []

    class _FakeAgent:
        def invoke(self, payload: dict[str, Any]) -> dict[str, Any]:
            return {}

    def _spy_create(**kwargs: Any) -> _FakeAgent:
        captured_mw.extend(kwargs.get("middleware") or [])
        return _FakeAgent()

    monkeypatch.setattr(nodes_mod, "create_deep_agent", _spy_create)
    build_node = nodes_mod.make_build_node(
        MagicMock(),
        DFDLKnowledgeBase([], []),
        max_build_model_calls=17,
    )
    state = graph_mod.make_initial_state(spec_text="spec", build_dir=tmp_path / "b_cap")
    build_node(state)

    limiters = [m for m in captured_mw if isinstance(m, ModelCallLimitMiddleware)]
    assert len(limiters) == 1
    assert limiters[0].run_limit == 17
    assert limiters[0].exit_behavior == "end"


def test_sqlite_checkpointer_survives_process_restart_and_cli_resume_override_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command, interrupt as lg_interrupt
    from typing import TypedDict

    from agent.checkpointer import SqliteCheckpointSaver

    class _MiniState(TypedDict, total=False):
        step: int
        status: str
        human_override: bool
        override_reason: str | None

    def _pause_node(s: _MiniState) -> dict[str, Any]:
        dec = lg_interrupt({"message": "paused at hitl"})
        if isinstance(dec, dict) and dec.get("action") == "approve":
            return {
                "status": "approved_with_override",
                "human_override": True,
                "override_reason": dec.get("override_reason"),
            }
        return {"status": "aborted"}

    def _build_mini_graph(cp: SqliteCheckpointSaver) -> Any:
        g = StateGraph(_MiniState)
        g.add_node("pause", _pause_node)
        g.add_edge(START, "pause")
        g.add_edge("pause", END)
        return g.compile(checkpointer=cp)

    db_path = tmp_path / "run_persist" / ".checkpoints.sqlite"
    cfg = {"configurable": {"thread_id": "run_persist_1"}}

    # Process 1: starts run, hits interrupt, closes DB (simulates restart/exit)
    with SqliteCheckpointSaver(db_path) as cp1:
        g1 = _build_mini_graph(cp1)
        out1 = g1.invoke({"step": 1, "status": "running"}, config=cfg)
        assert "__interrupt__" in out1
        assert cp1.get_latest_thread_id() == "run_persist_1"

    # Process 2: brand new SqliteCheckpointSaver instance resumes exact paused thread
    with SqliteCheckpointSaver(db_path) as cp2:
        assert cp2.get_latest_thread_id() == "run_persist_1"
        g2 = _build_mini_graph(cp2)
        snap = g2.get_state(cfg)
        assert snap.values["step"] == 1
        assert snap.tasks and snap.tasks[0].interrupts
        out2 = g2.invoke(
            Command(resume={"action": "approve", "override_reason": "manual check ok"}),
            config=cfg,
        )
        assert out2["status"] == "approved_with_override"
        assert out2["human_override"] is True
        assert out2["override_reason"] == "manual check ok"

    # Verify CLI --resume reloads checkpoint without --spec and exits 2 on approved_with_override
    _clear_env_keys(monkeypatch)
    bdir = tmp_path / "cli_resume_dir"
    with SqliteCheckpointSaver(bdir / ".checkpoints.sqlite") as cp_seed:
        g_seed = _build_mini_graph(cp_seed)
        g_seed.invoke({"step": 1, "status": "running"}, config={"configurable": {"thread_id": "t_cli"}})

    monkeypatch.setattr(cli_mod, "create_chat_model", lambda *a, **kw: MagicMock())
    monkeypatch.setattr(cli_mod, "load_knowledge_base", lambda *a, **kw: DFDLKnowledgeBase([], []))
    monkeypatch.setattr(
        cli_mod,
        "build_dfdl_graph",
        lambda **kw: _build_mini_graph(kw["checkpointer"]),
    )
    answers = iter(["a", "bad sample"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))

    rc = cli_mod.main(
        [
            "--resume",
            str(bdir),
            "--builder-model",
            "local-coder",
            "--no-tracing",
        ]
    )
    assert rc == 2
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "approved_with_override"
    assert summary["human_override"] is True
    assert summary["override_reason"] == "bad sample"
    assert summary["automated_checks_passed"] is False
    assert summary["thread_id"] == "t_cli"


def test_review_node_skip_critic_on_compile_fail(tmp_path: Path) -> None:
    # Verify skip_critic_on_compile_fail avoids spending a critic LLM call on explicit SDEs
    bdir = tmp_path / "build" / "r_fast_sde"
    bdir.mkdir(parents=True)
    schema_path = bdir / "schema.dfdl.xsd"
    schema_path.write_text("<xs:schema/>", encoding="utf-8")
    tdml_path = bdir / "agent_tests.tdml"
    tdml_path.write_text(VALID_TDML, encoding="utf-8")

    structured_mock = MagicMock()
    critic_mock = MagicMock()
    critic_mock.with_structured_output.return_value = structured_mock

    review_node = nodes_mod.make_review_node(
        critic_mock,
        DFDLKnowledgeBase([], []),
        policy=GuardrailPolicy(min_positive_cases=1, min_negative_cases=1),
        skip_critic_on_compile_fail=True,
    )
    state = graph_mod.make_initial_state(spec_text="spec", build_dir=bdir)
    state["schema_path"] = str(schema_path)
    state["tdml_path"] = str(tdml_path)
    state["iteration"] = 1
    state["last_run_report"] = {
        "overall_success": False,
        "compile_result": {
            "success": False,
            "sde_errors": [{"message": "Property byteOrder is not defined"}],
        },
    }

    out = review_node(state)
    structured_mock.invoke.assert_not_called()
    assert out["status"] == "running"
    assert "Property byteOrder is not defined" in out["review_feedback"]