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

    monkeypatch.setattr(nodes_mod, "interrupt", lambda payload: {"action": "approve"})
    assert nodes_mod.hitl_node(state) == {"status": "approved"}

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
    assert graph_mod.route_after_review({"status": "running", "iteration": 2, "max_iterations": 5}) == "build"
    assert graph_mod.route_after_review({"status": "running", "iteration": 5, "max_iterations": 5}) == "hitl"
    assert graph_mod.route_after_hitl({"status": "running"}) == "build"
    assert graph_mod.route_after_hitl({"status": "aborted"}) == "__end__"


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