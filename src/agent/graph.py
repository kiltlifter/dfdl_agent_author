"""Compiled LangGraph Build -> Test -> Review -> HITL workflow for dfdl_agent_author."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agent.doc_tools import DocLimits
from agent.nodes import hitl_node, make_build_node, make_review_node, make_test_node
from agent.state import DFDLGraphState
from daffodil.guardrails import GuardrailPolicy
from daffodil.rag import DFDLKnowledgeBase


def route_after_review(
    state: DFDLGraphState,
) -> Literal["build", "hitl", "__end__"]:
    """Route to END on approval, loop to build while retries remain, else HITL."""
    if state.get("status") == "approved":
        return "__end__"
    iteration = state.get("iteration", 0)
    max_iterations = state.get("max_iterations", 5)
    if iteration < max_iterations:
        return "build"
    return "hitl"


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
    extra_builder_tools: list[BaseTool] | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> Any:
    """Assemble and compile the ``dfdl_agent_author`` LangGraph state machine."""
    graph = StateGraph(DFDLGraphState)

    graph.add_node(
        "build",
        make_build_node(
            builder_model,
            kb,
            skill_paths=skill_paths,
            docs_dirs=docs_dirs,
            doc_limits=doc_limits,
            daffodil_bin=daffodil_bin,
            classpath=classpath,
            timeout_sec=timeout_sec,
            escalate_warnings=escalate_warnings,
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
        make_review_node(critic_model, kb, policy=policy),
    )
    graph.add_node("hitl", hitl_node)

    graph.add_edge(START, "build")
    graph.add_edge("build", "test")
    graph.add_edge("test", "review")
    graph.add_conditional_edges(
        "review",
        route_after_review,
        {"build": "build", "hitl": "hitl", "__end__": END},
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
        last_failed_cases=[],
        error_history=[],
        review_decision=None,
        review_feedback="",
        human_guidance=None,
    )