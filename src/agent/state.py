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
    spec_gaps: list[str] = Field(
        default_factory=list,
        description=(
            "Specific mismatches or omissions between the format specification and the generated "
            ".dfdl.xsd schema or .tdml test suite (empty when the schema faithfully matches the spec)."
        ),
    )
    repair_instructions: list[str] = Field(
        default_factory=list,
        description="Ordered, concrete edits the Build agent must apply to .dfdl.xsd or .tdml next.",
    )
    suspected_sample_mismatch: bool = Field(
        default=False,
        description=(
            "True ONLY when compilation & ICD-derived TDML tests pass (or the schema clearly matches "
            "the ICD), yet raw sample capture(s) show concrete structural evidence (e.g. extra "
            "framing/wrapper bytes, wrong protocol version/magic, endianness/length mismatch, or "
            "truncation) that the sample data itself contradicts the provided spec/ICD."
        ),
    )
    sample_mismatch_reason: str = Field(
        default="",
        description=(
            "Concrete evidence explaining why the failing raw sample file(s) contradict the spec/ICD, "
            "citing byte offsets/hex values vs. ICD fields."
        ),
    )
    mismatched_sample_paths: list[str] = Field(
        default_factory=list,
        description="Exact input_path values of raw sample files suspected to contradict the spec/ICD.",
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
    status: Literal[
        "running",
        "approved",
        "approved_with_override",
        "failed",
        "hitl_paused",
        "sample_conflict",
        "retest",
        "aborted",
    ]

    # Diagnostics & guardrail state (JSON-serializable dicts for LangGraph checkpointing)
    last_run_report: dict[str, Any] | None
    locked_run_reports: list[dict[str, Any]]
    sample_smoke_reports: list[dict[str, Any]]
    last_guardrail_report: dict[str, Any] | None
    previous_case_counts: tuple[int, int] | None
    previous_case_fingerprints: dict[str, dict[str, Any]] | None
    last_failed_cases: list[str]
    error_history: list[str]

    # Critic / HITL feedback & review budgets
    review_decision: dict[str, Any] | None
    review_feedback: str
    human_guidance: str | None
    automated_checks_passed: bool
    human_override: bool
    override_reason: str | None
    allow_hitl: bool
    allow_budget_hitl: bool
    allow_sample_conflict_hitl: bool
    ignored_sample_paths: list[str]
    sample_conflict_dismissed_paths: list[str]
    review_max_schema_chars: int
    review_max_tdml_chars: int
    review_truncation_approved_sizes: tuple[int, int] | None