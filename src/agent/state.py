"""LangGraph state schema and structured review models for dfdl_agent_author."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field


class ReviewDecision(BaseModel):
    """Structured verdict emitted by the Review Node's LLM critic."""

    approved: bool = Field(
        description="True only when all tests pass, guardrails pass, and the schema matches the spec."
    )
    root_cause: str = Field(
        default="",
        description="Concise diagnosis of the primary compile, parse, unparse, or coverage failure.",
    )
    repair_instructions: list[str] = Field(
        default_factory=list,
        description="Ordered, concrete edits the Build agent must apply to .dfdl.xsd or .tdml next.",
    )


class DFDLGraphState(TypedDict, total=False):
    """Shared LangGraph state across Build -> Test -> Review -> HITL nodes."""

    # Inputs & configuration
    spec_text: str
    sample_inputs: list[str]
    root_element: str | None
    build_dir: str
    docs_dirs: list[str]
    test_data_dirs: list[str]
    test_data_roundtrip: bool
    schema_filename: str
    tdml_filename: str
    locked_tdml_paths: list[str]
    locked_snapshots: dict[str, str]

    # Resolved paths inside build_dir
    schema_path: str
    tdml_path: str

    # Loop bookkeeping
    iteration: int
    max_iterations: int
    status: Literal["running", "approved", "failed", "hitl_paused", "aborted"]

    # Diagnostics & guardrail state (JSON-serializable dicts for LangGraph checkpointing)
    last_run_report: dict[str, Any] | None
    locked_run_reports: list[dict[str, Any]]
    sample_smoke_reports: list[dict[str, Any]]
    last_guardrail_report: dict[str, Any] | None
    previous_case_counts: tuple[int, int] | None
    last_failed_cases: list[str]
    error_history: list[str]

    # Critic / HITL feedback
    review_decision: dict[str, Any] | None
    review_feedback: str
    human_guidance: str | None