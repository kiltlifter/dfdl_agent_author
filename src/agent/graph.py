"""Compiled LangGraph Build -> Test -> Review -> HITL workflow for dfdl_agent_author."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agent.doc_tools import DocCatalog, DocLimits
from agent.nodes import (
    DEFAULT_MAX_BUILD_MODEL_CALLS,
    DEFAULT_REVIEW_MAX_SCHEMA_CHARS,
    DEFAULT_REVIEW_MAX_TDML_CHARS,
    hitl_node,
    make_build_node,
    make_review_node,
    make_test_node,
    sample_conflict_hitl_node,
)
from agent.state import DFDLGraphState
from daffodil.guardrails import GuardrailPolicy
from daffodil.rag import DFDLKnowledgeBase


def route_after_review(
    state: DFDLGraphState,
) -> Literal["build", "hitl", "sample_conflict_hitl", "__end__"]:
    """Route to END on approval/abort, early HITL on spec-vs-sample conflict, else build/hitl."""
    status = state.get("status")
    if status in ("approved", "approved_with_override", "aborted"):
        return "__end__"
    if status == "sample_conflict":
        return "sample_conflict_hitl"
    iteration = state.get("iteration", 0)
    max_iterations = state.get("max_iterations", 5)
    if iteration < max_iterations:
        return "build"
    if not state.get("allow_hitl", True):
        return "__end__"
    return "hitl"


def route_after_sample_conflict(
    state: DFDLGraphState,
) -> Literal["build", "test", "__end__"]:
    """Route after spec-vs-sample HITL: fast-retest on ignore, build on guidance/retry, else END."""
    status = state.get("status")
    if status == "retest":
        return "test"
    if status == "running":
        return "build"
    return "__end__"


def route_after_hitl(state: DFDLGraphState) -> Literal["build", "__end__"]:
    """Resume build if human chose retry, otherwise finish."""
    if state.get("status") == "running":
        return "build"
    return "__end__"


def build_dfdl_graph(
    *,
    builder_model: BaseChatModel | str,
    critic_model: BaseChatModel,
    kb: DFDLKnowledgeBase,
    skill_paths: Sequence[Path | str] | None = None,
    docs_dirs: Sequence[Path | str] | None = None,
    doc_limits: DocLimits | None = None,
    policy: GuardrailPolicy | None = None,
    daffodil_bin: str = "daffodil",
    classpath: list[Path | str] | None = None,
    timeout_sec: int = 60,
    escalate_warnings: bool = True,
    max_build_model_calls: int = DEFAULT_MAX_BUILD_MODEL_CALLS,
    skip_critic_on_compile_fail: bool = False,
    extra_builder_tools: list[BaseTool] | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> Any:
    """Assemble and compile the ``dfdl_agent_author`` LangGraph state machine."""
    graph = StateGraph(DFDLGraphState)
    doc_catalog = (
        DocCatalog.from_dirs(docs_dirs, limits=doc_limits) if docs_dirs else None
    )

    graph.add_node(
        "build",
        make_build_node(
            builder_model,
            kb,
            skill_paths=skill_paths,
            docs_dirs=docs_dirs,
            doc_limits=doc_limits,
            doc_catalog=doc_catalog,
            daffodil_bin=daffodil_bin,
            classpath=classpath,
            timeout_sec=timeout_sec,
            escalate_warnings=escalate_warnings,
            max_build_model_calls=max_build_model_calls,
            extra_tools=extra_builder_tools,
        ),
    )
    graph.add_node(
        "test",
        make_test_node(
            daffodil_bin=daffodil_bin,
            classpath=classpath,
            timeout_sec=timeout_sec,
            escalate_warnings=escalate_warnings,
        ),
    )
    graph.add_node(
        "review",
        make_review_node(
            critic_model,
            kb,
            policy=policy,
            doc_catalog=doc_catalog,
            skip_critic_on_compile_fail=skip_critic_on_compile_fail,
        ),
    )
    graph.add_node("hitl", hitl_node)
    graph.add_node("sample_conflict_hitl", sample_conflict_hitl_node)

    graph.add_edge(START, "build")
    graph.add_edge("build", "test")
    graph.add_edge("test", "review")
    graph.add_conditional_edges(
        "review",
        route_after_review,
        {
            "build": "build",
            "hitl": "hitl",
            "sample_conflict_hitl": "sample_conflict_hitl",
            "__end__": END,
        },
    )
    graph.add_conditional_edges(
        "sample_conflict_hitl",
        route_after_sample_conflict,
        {"build": "build", "test": "test", "__end__": END},
    )
    graph.add_conditional_edges(
        "hitl",
        route_after_hitl,
        {"build": "build", "__end__": END},
    )

    return graph.compile(checkpointer=checkpointer or MemorySaver())


def make_initial_state(
    *,
    spec_text: str,
    build_dir: Path | str,
    sample_inputs: list[str] | None = None,
    root_element: str | None = None,
    docs_dirs: list[Path | str] | None = None,
    test_data_dirs: list[Path | str] | None = None,
    test_data_roundtrip: bool = False,
    schema_filename: str = "schema.dfdl.xsd",
    tdml_filename: str = "agent_tests.tdml",
    locked_tdml_paths: list[Path | str] | None = None,
    max_iterations: int = 5,
    allow_hitl: bool = True,
    allow_budget_hitl: bool = True,
    allow_sample_conflict_hitl: bool = True,
    review_max_schema_chars: int = DEFAULT_REVIEW_MAX_SCHEMA_CHARS,
    review_max_tdml_chars: int = DEFAULT_REVIEW_MAX_TDML_CHARS,
) -> DFDLGraphState:
    """Create a clean initial ``DFDLGraphState`` for a new ``build/<run_id>/`` run."""
    return DFDLGraphState(
        spec_text=spec_text,
        sample_inputs=list(sample_inputs or []),
        root_element=root_element,
        build_dir=str(Path(build_dir).resolve()),
        docs_dirs=[str(Path(p).resolve()) for p in (docs_dirs or [])],
        test_data_dirs=[str(Path(p).resolve()) for p in (test_data_dirs or [])],
        test_data_roundtrip=test_data_roundtrip,
        schema_filename=schema_filename,
        tdml_filename=tdml_filename,
        locked_tdml_paths=[str(Path(p).resolve()) for p in (locked_tdml_paths or [])],
        locked_snapshots={},
        iteration=0,
        max_iterations=max_iterations,
        status="running",
        last_run_report=None,
        locked_run_reports=[],
        sample_smoke_reports=[],
        last_guardrail_report=None,
        previous_case_counts=None,
        previous_case_fingerprints=None,
        last_failed_cases=[],
        error_history=[],
        review_decision=None,
        review_feedback="",
        human_guidance=None,
        automated_checks_passed=False,
        human_override=False,
        override_reason=None,
        allow_hitl=allow_hitl,
        allow_budget_hitl=allow_budget_hitl,
        allow_sample_conflict_hitl=allow_sample_conflict_hitl,
        ignored_sample_paths=[],
        sample_conflict_dismissed_paths=[],
        review_max_schema_chars=review_max_schema_chars,
        review_max_tdml_chars=review_max_tdml_chars,
        review_truncation_approved_sizes=None,
    )