"""LangGraph node implementations for dfdl_agent_author.

Nodes:
  1. ``build_node`` — invokes a ``deepagents.create_deep_agent`` harness scoped
     strictly to the ephemeral ``build_dir`` with TDML RAG tools, interactive
     ``DaffodilRunner`` compile/test tools, read-only reference-doc tools
     (``--docs-dir``), and optional Agent Skills mounted under ``/skills/``.
  2. ``test_node`` — deterministic Python node running ``DaffodilRunner``
     (compile fast-fail + TDML suite + optional locked suites + repeat-failure trace).
  3. ``review_node`` — deterministic ``validate_tdml_guardrails`` gate followed
     by a structured LLM critic (with SDE anti-pattern lookup).
  4. ``hitl_node`` — LangGraph ``interrupt()`` pause when ``max_iterations`` is
     reached without approval.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

from deepagents import create_deep_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from agent.doc_tools import DocCatalog, DocLimits, create_reference_doc_tools
from agent.state import DFDLGraphState, ReviewDecision
from daffodil.guardrails import (
    GuardrailPolicy,
    snapshot_locked_files,
    validate_tdml_guardrails,
)
from daffodil.rag import DFDLKnowledgeBase, create_rag_tools
from daffodil.runner import DaffodilRunner


# ---------------------------------------------------------------------------
# Deep Agents Skill Import Helper (StateBackend virtual /skills/ mounting)
# ---------------------------------------------------------------------------


def _discover_skill_dirs(skill_paths: Sequence[Path | str]) -> list[Path]:
    """Resolve user-supplied paths into concrete skill directories containing ``SKILL.md``.

    Each input path may be:
      - A ``SKILL.md`` file directly (mounts its parent directory).
      - A single skill directory containing ``SKILL.md``.
      - A parent directory whose immediate subdirectories contain ``SKILL.md``.
    """
    discovered: list[Path] = []
    seen: set[Path] = set()

    for raw in skill_paths:
        p = Path(raw).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Skill path not found: {p}")

        candidates: list[Path] = []
        if p.is_file():
            if p.name != "SKILL.md":
                raise ValueError(f"Expected a SKILL.md file or skill directory, got: {p}")
            candidates.append(p.parent)
        elif (p / "SKILL.md").is_file():
            candidates.append(p)
        else:
            for child in sorted(p.iterdir()):
                if child.is_dir() and (child / "SKILL.md").is_file():
                    candidates.append(child)
            if not candidates:
                raise ValueError(
                    f"No SKILL.md found in {p} or its immediate subdirectories."
                )

        for skill_dir in candidates:
            if skill_dir not in seen:
                seen.add(skill_dir)
                discovered.append(skill_dir)

    return discovered


def load_skill_files(
    skill_paths: Sequence[Path | str] | None,
) -> tuple[list[str], dict[str, Any]]:
    """Load local Agent Skills into Deep Agents ``StateBackend`` virtual file payloads.

    Returns ``(skill_sources, files_dict)`` where ``skill_sources`` is passed to
    ``create_deep_agent(..., skills=skill_sources)`` and ``files_dict`` is passed
    to ``agent.invoke({"messages": ..., "files": files_dict})``.
    """
    if not skill_paths:
        return [], {}

    from deepagents.backends.utils import create_file_data

    skill_dirs = _discover_skill_dirs(skill_paths)
    files: dict[str, Any] = {}

    for skill_dir in skill_dirs:
        skill_name = skill_dir.name
        for file_path in sorted(skill_dir.rglob("*")):
            if not file_path.is_file():
                continue
            rel_parts = file_path.relative_to(skill_dir).parts
            if any(part.startswith(".") or part == "__pycache__" for part in rel_parts):
                continue
            try:
                content = file_path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            virtual_path = f"/skills/{skill_name}/" + "/".join(rel_parts)
            files[virtual_path] = create_file_data(content)

    return (["/skills/"], files) if files else ([], {})


# ---------------------------------------------------------------------------
# Scoped build_dir file tools (prevents writes outside build/<run_id>/)
# ---------------------------------------------------------------------------


class _ReadFileInput(BaseModel):
    relative_path: str = Field(description="File path relative to build_dir.")


class _WriteFileInput(BaseModel):
    relative_path: str = Field(description="File path relative to build_dir.")
    content: str = Field(description="Full UTF-8 text content to write.")


def _resolve_within(build_root: Path, relative_path: str) -> Path:
    target = (build_root / relative_path).resolve()
    root_resolved = build_root.resolve()
    if target != root_resolved and root_resolved not in target.parents:
        raise ValueError(
            f"Path escapes build_dir ({root_resolved}): {relative_path!r}"
        )
    return target


def _format_path_escape_error(exc: ValueError) -> str:
    return (
        f"Error: {exc}. "
        "Pass a path relative to build_dir with no '..' segments or leading '/' "
        "(e.g., 'schema.dfdl.xsd' or 'agent_tests.tdml'). "
        "Call list_build_files to see available files."
    )


_BINARY_BUILD_SUFFIXES = frozenset({".bin", ".roundtrip", ".dat", ".class", ".jar", ".zip"})


def create_build_dir_tools(build_dir: Path | str) -> list[BaseTool]:
    """Create read/write/list tools strictly sandboxed to ``build_dir``."""
    root = Path(build_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)

    def _read_build_file(relative_path: str) -> str:
        try:
            target = _resolve_within(root, relative_path)
        except ValueError as exc:
            return _format_path_escape_error(exc)
        if not target.is_file():
            return f"File not found: {relative_path}"
        size_bytes = target.stat().st_size
        if target.suffix.lower() in _BINARY_BUILD_SUFFIXES:
            return (
                f"Cannot read binary file as UTF-8 text: {relative_path} "
                f"({size_bytes} bytes)"
            )
        try:
            return target.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return (
                f"Cannot read binary/non-UTF-8 file as text: {relative_path} "
                f"({size_bytes} bytes)"
            )

    def _write_build_file(relative_path: str, content: str) -> str:
        try:
            target = _resolve_within(root, relative_path)
        except ValueError as exc:
            return _format_path_escape_error(exc)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} bytes to {relative_path}"

    def _list_build_files() -> str:
        lines: list[str] = []
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            if p.suffix.lower() in _BINARY_BUILD_SUFFIXES:
                lines.append(f"{rel} [binary, {p.stat().st_size} bytes]")
            else:
                lines.append(rel)
        return "\n".join(lines) if lines else "(empty build_dir)"

    return [
        StructuredTool.from_function(
            func=_read_build_file,
            name="read_build_file",
            description="Read a text file inside the ephemeral build_dir.",
            args_schema=_ReadFileInput,
        ),
        StructuredTool.from_function(
            func=_write_build_file,
            name="write_build_file",
            description="Write or overwrite a .dfdl.xsd or .tdml file inside build_dir.",
            args_schema=_WriteFileInput,
        ),
        StructuredTool.from_function(
            func=_list_build_files,
            name="list_build_files",
            description="List all files currently present in build_dir.",
        ),
    ]


# ---------------------------------------------------------------------------
# Scoped Daffodil CLI tools (lets Build DeepAgent compile & test iteratively)
# ---------------------------------------------------------------------------


class _CompileSchemaInput(BaseModel):
    schema_relative_path: str = Field(
        default="schema.dfdl.xsd",
        description="Schema path relative to build_dir (e.g. 'schema.dfdl.xsd').",
    )
    root_element: str | None = Field(
        default=None,
        description="Optional DFDL root element name to compile.",
    )


class _RunTDMLInput(BaseModel):
    tdml_relative_path: str = Field(
        default="agent_tests.tdml",
        description="TDML test suite path relative to build_dir (e.g. 'agent_tests.tdml').",
    )
    test_names: list[str] | None = Field(
        default=None,
        description="Optional subset of TDML test case names to run.",
    )
    trace: bool = Field(
        default=False,
        description="Enable Daffodil -t trace output (use on a single failing case).",
    )


class _CompileAndTestInput(BaseModel):
    schema_relative_path: str = Field(
        default="schema.dfdl.xsd",
        description="Schema path relative to build_dir.",
    )
    tdml_relative_path: str = Field(
        default="agent_tests.tdml",
        description="TDML test suite path relative to build_dir.",
    )
    root_element: str | None = Field(
        default=None,
        description="Optional DFDL root element name.",
    )
    trace_first_failure: bool = Field(
        default=False,
        description="If a test case fails, capture a focused trace tail for the first failure.",
    )


def create_daffodil_tools(
    build_dir: Path | str,
    *,
    daffodil_bin: str = "daffodil",
    classpath: list[Path | str] | None = None,
    timeout_sec: int = 60,
    escalate_warnings: bool = True,
    trace_tail_lines: int = 80,
) -> list[BaseTool]:
    """Create LangChain tools invoking ``DaffodilRunner`` scoped to ``build_dir``."""
    root = Path(build_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    runner = DaffodilRunner(
        root,
        daffodil_bin=daffodil_bin,
        classpath=classpath,
        timeout_sec=timeout_sec,
    )

    def _compile_dfdl_schema(
        schema_relative_path: str = "schema.dfdl.xsd",
        root_element: str | None = None,
    ) -> str:
        try:
            target = _resolve_within(root, schema_relative_path)
        except ValueError as exc:
            return _format_path_escape_error(exc)
        if not target.is_file():
            return f"Schema file not found in build_dir: {schema_relative_path}"
        res = runner.save_parser(
            target,
            root_element=root_element,
            escalate_warnings=escalate_warnings,
        )
        lines = [
            f"compile_success={res.success}, return_code={res.return_code}, "
            f"sdes={len(res.sde_errors)}, warnings={len(res.warnings)}, "
            f"duration_ms={res.duration_ms}"
        ]
        for diag in res.sde_errors[:10]:
            lines.append(f"  [SDE] {diag.message}")
        for diag in res.warnings[:10]:
            lines.append(f"  [SDW] {diag.message}")
        for diag in res.other_diagnostics[:5]:
            lines.append(f"  [{diag.category.value}] {diag.message}")
        if not res.success and not (res.sde_errors or res.warnings or res.other_diagnostics):
            tail = (res.raw_stderr or res.raw_stdout).strip().splitlines()[-10:]
            if tail:
                lines.append("raw_output_tail:\n" + "\n".join(tail))
        return "\n".join(lines)

    def _run_tdml_tests(
        tdml_relative_path: str = "agent_tests.tdml",
        test_names: list[str] | None = None,
        trace: bool = False,
    ) -> str:
        try:
            target = _resolve_within(root, tdml_relative_path)
        except ValueError as exc:
            return _format_path_escape_error(exc)
        if not target.is_file():
            return f"TDML file not found in build_dir: {tdml_relative_path}"
        res = runner.run_tdml(
            target,
            test_names=test_names or None,
            info_level=2,
            trace=trace,
            trace_tail_lines=trace_tail_lines,
        )
        lines = [
            f"tdml_success={res.success}, total={res.total}, pass={res.passed}, "
            f"fail={res.failed}, not_found={res.not_found}, duration_ms={res.duration_ms}"
        ]
        for case in res.cases:
            if case.status != "pass":
                preview = " | ".join(case.details.strip().splitlines()[:4])
                lines.append(f"  [{case.status.upper()}] {case.name}: {preview}")
        for label, bucket in (
            ("SDE", res.sde_errors),
            ("PARSE_ERROR", res.parse_errors),
            ("UNPARSE_ERROR", res.unparse_errors),
            ("VALIDATION_ERROR", res.validation_errors),
            ("LEFT_OVER_DATA", res.leftover_data_errors),
            ("TDML_ERROR", res.tdml_errors),
            ("WARN", res.warnings),
        ):
            for diag in bucket[:5]:
                lines.append(f"  [{label}] {diag.message}")
        if res.trace_tail:
            lines.append("trace_tail:\n" + res.trace_tail)
        return "\n".join(lines)

    def _compile_and_test_dfdl(
        schema_relative_path: str = "schema.dfdl.xsd",
        tdml_relative_path: str = "agent_tests.tdml",
        root_element: str | None = None,
        trace_first_failure: bool = False,
    ) -> str:
        try:
            schema_target = _resolve_within(root, schema_relative_path)
            tdml_target = _resolve_within(root, tdml_relative_path)
        except ValueError as exc:
            return _format_path_escape_error(exc)
        if not schema_target.is_file():
            return f"Schema file not found in build_dir: {schema_relative_path}"
        if not tdml_target.is_file():
            return f"TDML file not found in build_dir: {tdml_relative_path}"
        report = runner.compile_and_test(
            schema_target,
            tdml_target,
            root_element=root_element,
            escalate_warnings=escalate_warnings,
            auto_trace_first_failure=trace_first_failure,
            trace_tail_lines=trace_tail_lines,
        )
        return report.to_agent_summary()

    return [
        StructuredTool.from_function(
            func=_compile_dfdl_schema,
            name="compile_dfdl_schema",
            description=(
                "Compile a .dfdl.xsd schema inside build_dir with Apache Daffodil "
                "(daffodil save-parser) and return SDE/SDW diagnostics."
            ),
            args_schema=_CompileSchemaInput,
        ),
        StructuredTool.from_function(
            func=_run_tdml_tests,
            name="run_tdml_tests",
            description=(
                "Execute a .tdml test suite inside build_dir with Apache Daffodil "
                "(daffodil test) and return pass/fail status, categorized errors "
                "(SDE, Parse/Unparse/Validation/Left-over-data), and optional trace."
            ),
            args_schema=_RunTDMLInput,
        ),
        StructuredTool.from_function(
            func=_compile_and_test_dfdl,
            name="compile_and_test_dfdl",
            description=(
                "Fast-fail compile a .dfdl.xsd schema and run its companion .tdml "
                "suite inside build_dir, returning a compact diagnostic summary."
            ),
            args_schema=_CompileAndTestInput,
        ),
    ]


# ---------------------------------------------------------------------------
# System Prompts
# ---------------------------------------------------------------------------

BUILD_SYSTEM_PROMPT = """You are an expert Apache Daffodil DFDL schema author.
Your job is to author and iteratively repair:
  1. A standards-compliant DFDL schema file (.dfdl.xsd) inside build_dir.
  2. A companion TDML test suite (.tdml) inside build_dir with BOTH:
     - Positive test cases (roundTrip="onePass" or "twoPass") verifying full parse + unparse.
     - Negative test cases (<tdml:errors> or <tdml:validationErrors>) testing malformed data
       (truncated input, bad magic/delimiter, out-of-range values) with specific expected error substrings.
  3. Strict warning enforcement: set defaultIgnoreUnexpectedWarnings="false" on <tdml:testSuite>
     (or ignoreUnexpectedWarnings="false" on every test case).

Workflow inside each Build turn:
  - If reference documents are listed, use `list_reference_docs`, `search_reference_docs`,
    and `read_reference_doc` to inspect field tables, bit offsets, encodings, and constraints
    before authoring schema elements.
  - Use `search_dfdl_idioms` to look up verified Apache Daffodil patterns before guessing DFDL properties.
  - Write your `.dfdl.xsd` and `.tdml` files with `write_build_file` inside build_dir.
  - Run `compile_dfdl_schema`, `run_tdml_tests`, or `compile_and_test_dfdl` to test your schema
    and inspect structured diagnostics (SDE, SDW, Parse/Unparse/Validation Errors, Left over data).
  - When a Schema Definition Error occurs, query `search_sde_antipatterns` to diagnose and fix it,
    then re-run `compile_and_test_dfdl` until compilation and TDML tests pass with zero warnings.
  - If skills are mounted under `/skills/`, consult any relevant skill's SKILL.md before authoring.
  - NEVER delete or weaken existing test cases just to make tests pass.
"""

CRITIC_SYSTEM_PROMPT = """You are a strict Apache Daffodil DFDL schema reviewer.
Evaluate the schema, test results, and format specification.
Approve ONLY when:
  1. Compilation succeeded with zero SDEs and zero warnings.
  2. All positive and negative TDML test cases (including any locked suites) passed.
  3. The schema faithfully implements the requested format without overly permissive shortcuts.

When rejecting, identify the root cause and provide concise, concrete repair instructions
referencing exact DFDL properties, elements, or TDML test cases.
"""


# ---------------------------------------------------------------------------
# Node Factories
# ---------------------------------------------------------------------------


def make_build_node(
    model: BaseChatModel | str,
    kb: DFDLKnowledgeBase,
    *,
    skill_paths: Sequence[Path | str] | None = None,
    docs_dirs: Sequence[Path | str] | None = None,
    doc_limits: DocLimits | None = None,
    daffodil_bin: str = "daffodil",
    classpath: list[Path | str] | None = None,
    timeout_sec: int = 60,
    escalate_warnings: bool = True,
    trace_tail_lines: int = 80,
    extra_tools: list[BaseTool] | None = None,
) -> Callable[[DFDLGraphState], dict[str, Any]]:
    """Build Node backed by ``deepagents.create_deep_agent``."""
    rag_tools = create_rag_tools(kb)
    skill_sources, skill_files = load_skill_files(skill_paths)
    doc_catalog = (
        DocCatalog.from_dirs(docs_dirs, limits=doc_limits) if docs_dirs else None
    )
    doc_tools = create_reference_doc_tools(doc_catalog) if doc_catalog else []

    def build_node(state: DFDLGraphState) -> dict[str, Any]:
        build_dir = Path(state["build_dir"]).resolve()
        build_dir.mkdir(parents=True, exist_ok=True)

        schema_filename = state.get("schema_filename") or "schema.dfdl.xsd"
        tdml_filename = state.get("tdml_filename") or "agent_tests.tdml"
        schema_path = build_dir / schema_filename
        tdml_path = build_dir / tdml_filename

        # Snapshot read-only locked TDML files once on the first iteration
        locked_snapshots = dict(state.get("locked_snapshots") or {})
        locked_paths = state.get("locked_tdml_paths") or []
        if locked_paths and not locked_snapshots:
            locked_snapshots = snapshot_locked_files(locked_paths)

        daffodil_tools = create_daffodil_tools(
            build_dir,
            daffodil_bin=daffodil_bin,
            classpath=classpath,
            timeout_sec=timeout_sec,
            escalate_warnings=escalate_warnings,
            trace_tail_lines=trace_tail_lines,
        )
        tools = [
            *create_build_dir_tools(build_dir),
            *daffodil_tools,
            *doc_tools,
            *rag_tools,
            *(extra_tools or []),
        ]
        agent_kwargs: dict[str, Any] = {
            "model": model,
            "tools": tools,
            "system_prompt": BUILD_SYSTEM_PROMPT,
        }
        if skill_sources:
            agent_kwargs["skills"] = skill_sources

        agent = create_deep_agent(**agent_kwargs)

        iteration = state.get("iteration", 0) + 1
        prompt_parts = [
            f"Iteration {iteration}/{state.get('max_iterations', 5)}",
            f"Target schema file: {schema_filename}",
            f"Target TDML file: {tdml_filename}",
        ]
        if state.get("root_element"):
            prompt_parts.append(f"Root element: {state['root_element']}")
        prompt_parts.append(f"\nFormat Specification:\n{state['spec_text']}")

        if doc_catalog and doc_catalog.entries:
            manifest = doc_catalog.manifest_summary()
            prompt_parts.append(
                "\nReference Documents Available (use search_reference_docs / read_reference_doc):\n"
                + manifest
            )

        samples = state.get("sample_inputs") or []
        if samples:
            sample_block = "\n".join(f"  - {s}" for s in samples)
            prompt_parts.append(f"\nSample Inputs:\n{sample_block}")

        if state.get("review_feedback"):
            prompt_parts.append(f"\nPrevious Review & Diagnostics:\n{state['review_feedback']}")

        if state.get("human_guidance"):
            prompt_parts.append(f"\nHuman Guidance:\n{state['human_guidance']}")

        if state.get("error_history"):
            recent = "\n".join(f"  - {item}" for item in state["error_history"][-3:])
            prompt_parts.append(f"\nRecent Failure History (avoid repeating):\n{recent}")

        invoke_payload: dict[str, Any] = {
            "messages": [HumanMessage(content="\n".join(prompt_parts))]
        }
        if skill_files:
            invoke_payload["files"] = skill_files

        agent.invoke(invoke_payload)

        return {
            "build_dir": str(build_dir),
            "schema_path": str(schema_path),
            "tdml_path": str(tdml_path),
            "locked_snapshots": locked_snapshots,
            "iteration": iteration,
            "status": "running",
            "human_guidance": None,
        }

    return build_node


def make_test_node(
    *,
    daffodil_bin: str = "daffodil",
    classpath: list[Path | str] | None = None,
    timeout_sec: int = 60,
    escalate_warnings: bool = True,
    trace_tail_lines: int = 100,
) -> Callable[[DFDLGraphState], dict[str, Any]]:
    """Deterministic Python Test Node (zero LLM calls) wrapping ``DaffodilRunner``."""

    def test_node(state: DFDLGraphState) -> dict[str, Any]:
        runner = DaffodilRunner(
            state["build_dir"],
            daffodil_bin=daffodil_bin,
            classpath=classpath,
            timeout_sec=timeout_sec,
        )

        prev_failed = set(state.get("last_failed_cases") or [])
        report = runner.compile_and_test(
            state["schema_path"],
            state["tdml_path"],
            root_element=state.get("root_element"),
            escalate_warnings=escalate_warnings,
            auto_trace_first_failure=bool(prev_failed),
            trace_tail_lines=trace_tail_lines,
        )

        # If a test failed twice in a row and wasn't already traced, capture a focused trace
        current_failed = report.test_result.failed_case_names if report.test_result else []
        repeat_failures = [name for name in current_failed if name in prev_failed]
        if repeat_failures and report.focused_trace is None:
            report.focused_trace = runner.run_tdml(
                state["tdml_path"],
                test_names=[repeat_failures[0]],
                info_level=1,
                trace=True,
                trace_tail_lines=trace_tail_lines,
            )

        # Execute any locked/read-only TDML suites when compilation succeeded
        locked_reports: list[dict[str, Any]] = []
        if report.compile_result and report.compile_result.success:
            for locked_path in state.get("locked_tdml_paths") or []:
                locked_res = runner.run_tdml(locked_path, info_level=2)
                locked_reports.append(locked_res.model_dump(mode="json"))

        # Smoke-test any raw sample files (.bin/.dat/.txt) when compilation succeeded
        sample_smoke_reports: list[dict[str, Any]] = []
        test_data_dirs = state.get("test_data_dirs") or []
        if test_data_dirs and report.compile_result and report.compile_result.success:
            smoke_results = runner.smoke_test_samples(
                test_data_dirs,
                schema_path=state["schema_path"],
                parser_path=report.compile_result.parser_path,
                root_element=state.get("root_element"),
                roundtrip=bool(state.get("test_data_roundtrip", False)),
            )
            sample_smoke_reports = [sr.model_dump(mode="json") for sr in smoke_results]

        return {
            "last_run_report": report.model_dump(mode="json"),
            "locked_run_reports": locked_reports,
            "sample_smoke_reports": sample_smoke_reports,
            "last_failed_cases": current_failed,
        }

    return test_node


def make_review_node(
    critic_model: BaseChatModel,
    kb: DFDLKnowledgeBase,
    *,
    policy: GuardrailPolicy | None = None,
) -> Callable[[DFDLGraphState], dict[str, Any]]:
    """Review Node: deterministic guardrails first, then structured LLM critic."""
    structured_critic = critic_model.with_structured_output(ReviewDecision)

    def review_node(state: DFDLGraphState) -> dict[str, Any]:
        # 1. Deterministic TDML guardrails + locked-file SHA-256 verification
        guardrail_report = validate_tdml_guardrails(
            state["tdml_path"],
            policy=policy,
            locked_snapshots=state.get("locked_snapshots"),
            previous_case_counts=state.get("previous_case_counts"),
        )

        next_case_counts = (
            (guardrail_report.positive_count, guardrail_report.negative_count)
            if guardrail_report.passed
            else state.get("previous_case_counts")
        )

        run_report = state.get("last_run_report") or {}
        locked_reports = state.get("locked_run_reports") or []
        sample_reports = state.get("sample_smoke_reports") or []
        all_locked_passed = all(r.get("success", False) for r in locked_reports)
        all_samples_passed = all(
            bool(r.get("parse_success"))
            and (not r.get("roundtrip_checked") or bool(r.get("roundtrip_matched")))
            for r in sample_reports
        )
        tests_passed = (
            bool(run_report.get("overall_success"))
            and all_locked_passed
            and all_samples_passed
        )

        history = list(state.get("error_history") or [])

        # Short-circuit on guardrail blockers without spending an LLM call
        if not guardrail_report.passed:
            feedback = guardrail_report.to_review_feedback()
            decision = ReviewDecision(
                approved=False,
                root_cause="Deterministic TDML guardrails failed.",
                repair_instructions=[v.message for v in guardrail_report.blockers],
            )
            history.append(f"Iter {state.get('iteration', 0)}: {decision.root_cause}")
            return {
                "last_guardrail_report": guardrail_report.model_dump(mode="json"),
                "previous_case_counts": next_case_counts,
                "review_decision": decision.model_dump(mode="json"),
                "review_feedback": feedback,
                "error_history": history[-6:],
                "status": "running",
            }

        # 2. Enrich critic context with SDE anti-patterns if compile SDEs occurred
        sde_context = ""
        compile_res = run_report.get("compile_result") or {}
        sde_errors = compile_res.get("sde_errors") or []
        if sde_errors:
            sde_query = " ".join(e.get("message", "") for e in sde_errors[:3])
            sde_docs = kb.search_sde_antipatterns(sde_query, k=3)
            if sde_docs:
                sde_context = "\n\nRelevant Daffodil SDE Anti-Patterns:\n" + "\n---\n".join(
                    d.page_content[:1200] for d in sde_docs
                )

        schema_text = ""
        schema_file = Path(state["schema_path"])
        if schema_file.is_file():
            schema_text = schema_file.read_text(encoding="utf-8")[:6000]

        critic_prompt = (
            f"Format Specification:\n{state['spec_text']}\n\n"
            f"Guardrails: {guardrail_report.to_review_feedback()}\n"
            f"All Tests Passed: {tests_passed}\n"
            f"Agent Run Report:\n{run_report}\n"
            f"Locked Suite Reports:\n{locked_reports}\n"
            f"Raw Sample Smoke Reports:\n{sample_reports}\n"
            f"Current Schema (.dfdl.xsd):\n{schema_text}"
            f"{sde_context}"
        )

        decision: ReviewDecision = structured_critic.invoke(
            [
                SystemMessage(content=CRITIC_SYSTEM_PROMPT),
                HumanMessage(content=critic_prompt),
            ]
        )

        # Hard invariant: critic cannot approve if Daffodil tests actually failed
        if decision.approved and not tests_passed:
            decision = ReviewDecision(
                approved=False,
                root_cause=decision.root_cause or "Daffodil test execution did not pass.",
                repair_instructions=decision.repair_instructions
                or ["Fix all failing Daffodil compile/TDML test cases before approval."],
            )

        feedback_lines = [f"Root cause: {decision.root_cause}"] if decision.root_cause else []
        for idx, step in enumerate(decision.repair_instructions, start=1):
            feedback_lines.append(f"{idx}. {step}")
        feedback = "\n".join(feedback_lines) if feedback_lines else "Approved."

        if not decision.approved:
            history.append(
                f"Iter {state.get('iteration', 0)}: {decision.root_cause or 'Rejected by critic'}"
            )

        return {
            "last_guardrail_report": guardrail_report.model_dump(mode="json"),
            "previous_case_counts": next_case_counts,
            "review_decision": decision.model_dump(mode="json"),
            "review_feedback": feedback,
            "error_history": history[-6:],
            "status": "approved" if decision.approved else "running",
        }

    return review_node


def hitl_node(state: DFDLGraphState) -> dict[str, Any]:
    """Pause execution via LangGraph ``interrupt()`` when retries are exhausted."""
    resume_payload = interrupt(
        {
            "message": (
                f"DFDL agent reached max_iterations ({state.get('max_iterations', 5)}) "
                "without passing all checks. Choose action: 'retry', 'approve', or 'abort'."
            ),
            "iteration": state.get("iteration", 0),
            "build_dir": state.get("build_dir"),
            "review_feedback": state.get("review_feedback", ""),
            "last_failed_cases": state.get("last_failed_cases", []),
        }
    )

    if isinstance(resume_payload, dict):
        action = str(resume_payload.get("action", "abort")).lower()
        guidance = resume_payload.get("guidance")
        extra_iters = int(resume_payload.get("extra_iterations", 2))
    else:
        action = "retry"
        guidance = str(resume_payload)
        extra_iters = 2

    if action == "approve":
        return {"status": "approved"}
    if action == "retry":
        return {
            "status": "running",
            "human_guidance": str(guidance or ""),
            "max_iterations": state.get("iteration", 0) + max(1, extra_iters),
        }
    return {"status": "aborted"}