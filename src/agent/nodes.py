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

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Callable, Sequence

from deepagents import FilesystemMiddleware, create_deep_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_core.exceptions import ModelRefusalError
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
    start_line: int | None = Field(
        default=None,
        description="Optional 1-based starting line number for reading slices of large files.",
    )
    end_line: int | None = Field(
        default=None,
        description="Optional 1-based inclusive ending line number for reading slices of large files.",
    )


class _WriteFileInput(BaseModel):
    relative_path: str = Field(description="File path relative to build_dir.")
    content: str = Field(description="Full UTF-8 text content to write.")


class _PatchFileInput(BaseModel):
    relative_path: str = Field(
        description="Existing text file path relative to build_dir (e.g. 'schema.dfdl.xsd' or 'agent_tests.tdml')."
    )
    old_text: str = Field(
        description=(
            "Exact existing text substring to replace. Must match uniquely unless replace_all=True."
        )
    )
    new_text: str = Field(
        description="Replacement UTF-8 text (pass empty string to delete old_text)."
    )
    replace_all: bool = Field(
        default=False,
        description="If True, replace every occurrence of old_text; otherwise require exactly 1 match.",
    )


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
    """Create read/write/patch/list tools strictly sandboxed to ``build_dir``."""
    root = Path(build_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)

    def _read_build_file(
        relative_path: str,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> str:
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
            text = target.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return (
                f"Cannot read binary/non-UTF-8 file as text: {relative_path} "
                f"({size_bytes} bytes)"
            )
        if start_line is None and end_line is None:
            return text
        lines = text.splitlines()
        total_lines = len(lines)
        start_idx = max(1, start_line or 1)
        end_idx = min(total_lines, end_line or total_lines)
        if start_idx > total_lines:
            return f"start_line ({start_idx}) exceeds total line count ({total_lines}) in {relative_path}"
        if end_idx < start_idx:
            return f"Error: end_line ({end_idx}) must be >= start_line ({start_idx})."
        numbered = [
            f"{lineno}: {lines[lineno - 1]}" for lineno in range(start_idx, end_idx + 1)
        ]
        return (
            f"Showing lines {start_idx}-{end_idx} of {total_lines} in {relative_path}:\n"
            + "\n".join(numbered)
        )

    def _write_build_file(relative_path: str, content: str) -> str:
        try:
            target = _resolve_within(root, relative_path)
        except ValueError as exc:
            return _format_path_escape_error(exc)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} bytes to {relative_path}"

    def _patch_build_file(
        relative_path: str,
        old_text: str,
        new_text: str,
        replace_all: bool = False,
    ) -> str:
        try:
            target = _resolve_within(root, relative_path)
        except ValueError as exc:
            return _format_path_escape_error(exc)
        if not target.is_file():
            return f"File not found: {relative_path}"
        size_bytes = target.stat().st_size
        if target.suffix.lower() in _BINARY_BUILD_SUFFIXES:
            return (
                f"Cannot patch binary file as UTF-8 text: {relative_path} "
                f"({size_bytes} bytes)"
            )
        if not old_text:
            return (
                "Error: old_text must be non-empty. "
                "Use write_build_file to create or overwrite a file."
            )
        try:
            content = target.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return (
                f"Cannot patch binary/non-UTF-8 file as text: {relative_path} "
                f"({size_bytes} bytes)"
            )
        occurrences = content.count(old_text)
        if occurrences == 0:
            return (
                f"Error: old_text not found in {relative_path}. "
                "Call read_build_file to inspect the exact text before patching."
            )
        if occurrences > 1 and not replace_all:
            return (
                f"Error: old_text matched {occurrences} times in {relative_path}. "
                "Include more surrounding context to make the match unique, or pass replace_all=True."
            )
        updated = content.replace(old_text, new_text)
        target.write_text(updated, encoding="utf-8")
        return (
            f"Patched {relative_path} ({occurrences} replacement(s); "
            f"{len(content)} -> {len(updated)} chars)"
        )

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
            description=(
                "Read a text file inside the ephemeral build_dir (optionally bounded by "
                "1-based start_line / end_line for large schemas or TDML files)."
            ),
            args_schema=_ReadFileInput,
        ),
        StructuredTool.from_function(
            func=_write_build_file,
            name="write_build_file",
            description="Create or fully overwrite a .dfdl.xsd or .tdml file inside build_dir.",
            args_schema=_WriteFileInput,
        ),
        StructuredTool.from_function(
            func=_patch_build_file,
            name="patch_build_file",
            description=(
                "Apply a targeted exact search-and-replace edit to an existing text file inside "
                "build_dir. Prefer this over write_build_file when extending or repairing large "
                ".dfdl.xsd schemas or .tdml test suites."
            ),
            args_schema=_PatchFileInput,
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
  - Write new `.dfdl.xsd` and `.tdml` files with `write_build_file` inside build_dir. When modifying or
    extending existing (especially large) files, read them with `read_build_file` (using `start_line`/
    `end_line` if needed) and apply targeted edits with `patch_build_file` instead of rewriting from scratch.
  - Run `compile_dfdl_schema`, `run_tdml_tests`, or `compile_and_test_dfdl` to test your schema
    and inspect structured diagnostics (SDE, SDW, Parse/Unparse/Validation Errors, Left over data).
  - When a Schema Definition Error occurs, query `search_sde_antipatterns` to diagnose and fix it,
    then re-run `compile_and_test_dfdl` until compilation and TDML tests pass with zero warnings.
  - If skills are mounted under `/skills/`, consult any relevant skill's SKILL.md via `read_file` before authoring.
  - Tool boundaries:
    * Use `list_build_files`, `read_build_file`, `write_build_file`, and `patch_build_file` for all
      schema (`.dfdl.xsd`) and TDML (`.tdml`) files inside `build_dir`.
    * Use `list_reference_docs`, `search_reference_docs`, and `read_reference_doc` for reference specs.
    * Built-in `ls` and `read_file` ONLY access virtual mounted `/skills/` files and offloaded large
      tool outputs — NEVER search the host filesystem, root directory, or spawn subagents looking for
      `.bin` sample capture directories (raw `--test-data-dir` captures are automatically smoke-tested
      by the deterministic test harness after your turn).
  - NEVER delete or weaken existing test cases just to make tests pass.
"""

_VIRTUAL_FS_SYSTEM_PROMPT = (
    "Virtual filesystem tools (`ls`, `read_file`) ONLY access mounted `/skills/` documentation "
    "and offloaded large tool outputs in virtual memory. They cannot access the host filesystem "
    "or `build_dir`. Always use `list_build_files`, `read_build_file`, `write_build_file`, and "
    "`patch_build_file` for DFDL schemas and TDML files."
)

DEFAULT_REVIEW_MAX_SCHEMA_CHARS = 120_000
DEFAULT_REVIEW_MAX_TDML_CHARS = 180_000
DEFAULT_MAX_BUILD_MODEL_CALLS = 30

CRITIC_SYSTEM_PROMPT = """You are a strict Apache Daffodil DFDL schema reviewer.
Evaluate the schema files, TDML test suite, execution reports, and format specification
against the following 4-point rubric:

  1. Execution & Warnings:
     - Compilation succeeded with zero SDEs and zero warnings (SDWs).
     - All agent TDML tests, locked TDML suites, and raw sample smoke/round-trip tests passed.
  2. Spec Fidelity:
     - Field ordering, bit/byte lengths, byteOrder/endianness, alignment/padding, encodings,
       choices/discriminators, and value constraints match the specification.
     - Reject overly permissive shortcuts (e.g., unconstrained xs:string or catch-all hex blobs
       where structured fields or fixed lengths were specified).
  3. Multi-File Schema Integrity:
     - Target namespaces, xs:include / xs:import paths, and dfdl:ref format definitions are
       consistent across all .dfdl.xsd files in build_dir.
  4. TDML Test Quality:
     - Positive test cases exercise distinct spec variants/branches with round-trip enabled.
     - Negative test cases test genuine malformed-data rejections (truncation, bad magic/length,
       out-of-range discriminators or values) with meaningful expected error substrings.

Approve ONLY when all 4 criteria are satisfied.
Populate `spec_gaps` with any concrete spec-vs-schema or test-coverage discrepancies (even when
all Daffodil tests passed), and provide concise, ordered `repair_instructions` referencing exact
files, DFDL properties, elements, or TDML test cases when rejecting.

Spec-vs-Sample Conflict Detection:
If compilation succeeds and ICD-derived TDML tests pass (or the schema clearly matches the ICD),
yet one or more raw sample smoke tests fail AND the sample error/hex preview gives concrete
structural evidence that the capture itself contradicts the provided spec/ICD (for example:
unexpected leading framing/wrapper headers, wrong protocol version or magic bytes, truncation,
wrong endianness in the sample vs. ICD, or non-canonical padding bytes), set
`suspected_sample_mismatch=True`, explain the exact byte-level contradiction in
`sample_mismatch_reason`, and list the affected `input_path` values in `mismatched_sample_paths`.
Do NOT set `suspected_sample_mismatch=True` when the failure is simply a bug in the schema.
"""


@dataclass(frozen=True)
class _ReviewArtifacts:
    """Collected schema and TDML texts plus truncation accounting for ``review_node``."""

    schema_text: str
    tdml_text: str
    schema_files: list[str]
    actual_schema_chars: int
    actual_tdml_chars: int
    schema_truncated: bool
    tdml_truncated: bool

    @property
    def truncated(self) -> bool:
        return self.schema_truncated or self.tdml_truncated


def _collect_review_artifacts(
    build_dir: Path | str,
    primary_schema_path: Path | str,
    tdml_path: Path | str,
    *,
    max_schema_chars: int = DEFAULT_REVIEW_MAX_SCHEMA_CHARS,
    max_tdml_chars: int = DEFAULT_REVIEW_MAX_TDML_CHARS,
) -> _ReviewArtifacts:
    """Collect all ``.dfdl.xsd`` files in ``build_dir`` (primary first) plus the ``.tdml`` suite."""
    root = Path(build_dir).resolve()
    primary = Path(primary_schema_path).resolve()

    discovered: list[Path] = []
    if primary.is_file():
        discovered.append(primary)
    if root.is_dir():
        for candidate in sorted(root.rglob("*.dfdl.xsd")):
            if not candidate.is_file():
                continue
            rel_parts = candidate.relative_to(root).parts
            if "_smoke" in rel_parts:
                continue
            resolved = candidate.resolve()
            if resolved not in discovered:
                discovered.append(resolved)

    schema_labels: list[str] = []
    schema_chunks: list[str] = []
    actual_schema_chars = 0
    remaining_schema = max(0, max_schema_chars)
    schema_truncated = False

    for path in discovered:
        try:
            rel_label = path.relative_to(root).as_posix()
        except ValueError:
            rel_label = path.name
        schema_labels.append(rel_label)
        content = path.read_text(encoding="utf-8", errors="replace")
        actual_schema_chars += len(content)

        header = f"=== {rel_label} ({len(content)} chars) ===\n"
        if remaining_schema <= 0:
            schema_truncated = True
            schema_chunks.append(
                f"{header}[... omitted: schema review budget of {max_schema_chars} chars exhausted ...]"
            )
            continue
        if len(content) <= remaining_schema:
            schema_chunks.append(header + content)
            remaining_schema -= len(content)
        else:
            schema_truncated = True
            omitted = len(content) - remaining_schema
            schema_chunks.append(
                header
                + content[:remaining_schema]
                + f"\n[... truncated at {remaining_schema} chars; {omitted} chars omitted ...]"
            )
            remaining_schema = 0

    schema_text = "\n\n".join(schema_chunks) if schema_chunks else "(no .dfdl.xsd files found)"

    tdml_file = Path(tdml_path)
    actual_tdml_chars = 0
    tdml_truncated = False
    if tdml_file.is_file():
        tdml_content = tdml_file.read_text(encoding="utf-8", errors="replace")
        actual_tdml_chars = len(tdml_content)
        try:
            tdml_label = tdml_file.resolve().relative_to(root).as_posix()
        except ValueError:
            tdml_label = tdml_file.name
        tdml_header = f"=== {tdml_label} ({actual_tdml_chars} chars) ===\n"
        if actual_tdml_chars <= max_tdml_chars:
            tdml_text = tdml_header + tdml_content
        else:
            tdml_truncated = True
            omitted = actual_tdml_chars - max_tdml_chars
            tdml_text = (
                tdml_header
                + tdml_content[:max_tdml_chars]
                + f"\n[... truncated at {max_tdml_chars} chars; {omitted} chars omitted ...]"
            )
    else:
        tdml_text = "(no .tdml file found)"

    return _ReviewArtifacts(
        schema_text=schema_text,
        tdml_text=tdml_text,
        schema_files=schema_labels,
        actual_schema_chars=actual_schema_chars,
        actual_tdml_chars=actual_tdml_chars,
        schema_truncated=schema_truncated,
        tdml_truncated=tdml_truncated,
    )


def _format_review_reports(
    run_report: dict[str, Any],
    locked_reports: list[dict[str, Any]],
    sample_reports: list[dict[str, Any]],
) -> str:
    """Format Daffodil compile, TDML, locked-suite, and smoke reports concisely for the critic."""
    lines: list[str] = [
        f"Overall agent run success: {bool(run_report.get('overall_success'))}"
    ]

    compile_res = run_report.get("compile_result")
    if isinstance(compile_res, dict):
        sdes = compile_res.get("sde_errors") or []
        sdws = compile_res.get("warnings") or []
        others = compile_res.get("other_diagnostics") or []
        lines.append(
            f"Compile: success={compile_res.get('success')}, "
            f"return_code={compile_res.get('return_code')}, "
            f"sdes={len(sdes)}, warnings={len(sdws)}"
        )
        for diag in sdes[:10]:
            lines.append(f"  [SDE] {diag.get('message', '')}")
        for diag in sdws[:10]:
            lines.append(f"  [SDW] {diag.get('message', '')}")
        for diag in others[:5]:
            lines.append(f"  [{diag.get('category', 'diag')}] {diag.get('message', '')}")
        if not compile_res.get("success") and not (sdes or sdws or others):
            raw = (compile_res.get("raw_stderr") or compile_res.get("raw_stdout") or "").strip()
            tail = raw.splitlines()[-15:]
            if tail:
                lines.append("  Compile raw tail:\n    " + "\n    ".join(tail))

    test_res = run_report.get("test_result")
    if isinstance(test_res, dict):
        lines.append(
            f"Agent TDML: success={test_res.get('success')}, "
            f"total={test_res.get('total', 0)}, passed={test_res.get('passed', 0)}, "
            f"failed={test_res.get('failed', 0)}, not_found={test_res.get('not_found', 0)}"
        )
        for case in test_res.get("cases") or []:
            if case.get("status") != "pass":
                details = " | ".join(str(case.get("details") or "").strip().splitlines()[:4])
                lines.append(
                    f"  [{str(case.get('status', 'fail')).upper()}] {case.get('name', '?')}: {details}"
                )
        for label, key in (
            ("SDE", "sde_errors"),
            ("PARSE_ERROR", "parse_errors"),
            ("UNPARSE_ERROR", "unparse_errors"),
            ("VALIDATION_ERROR", "validation_errors"),
            ("LEFT_OVER_DATA", "leftover_data_errors"),
            ("TDML_ERROR", "tdml_errors"),
            ("WARN", "warnings"),
        ):
            for diag in (test_res.get(key) or [])[:5]:
                lines.append(f"  [{label}] {diag.get('message', '')}")

    focused = run_report.get("focused_trace")
    if isinstance(focused, dict) and focused.get("trace_tail"):
        lines.append("Focused trace tail:\n" + str(focused["trace_tail"]))

    if locked_reports:
        lines.append("Locked TDML Suites:")
        for lr in locked_reports:
            failed_names = [
                c.get("name", "?")
                for c in (lr.get("cases") or [])
                if c.get("status") != "pass"
            ]
            suffix = f", failed_cases={failed_names}" if failed_names else ""
            lines.append(
                f"  - {lr.get('tdml_path', '?')}: success={lr.get('success')}, "
                f"passed={lr.get('passed', 0)}/{lr.get('total', 0)}{suffix}"
            )

    if sample_reports:
        lines.append("Raw Sample Smoke Tests:")
        for sr in sample_reports:
            rt_note = (
                f", roundtrip_matched={sr.get('roundtrip_matched')}"
                if sr.get("roundtrip_checked")
                else ""
            )
            size_note = (
                f", size={sr.get('size_bytes')} bytes"
                if sr.get("size_bytes") is not None
                else ""
            )
            offset_note = (
                f", failure_byte_offset={sr.get('failure_byte_offset')}"
                if sr.get("failure_byte_offset") is not None
                else ""
            )
            lines.append(
                f"  - {sr.get('input_path', '?')}: parse_success={sr.get('parse_success')}"
                f"{rt_note}{size_note}{offset_note}"
            )
            failed_sample = not sr.get("parse_success") or (
                sr.get("roundtrip_checked") and not sr.get("roundtrip_matched")
            )
            if failed_sample:
                if sr.get("error"):
                    lines.append(f"      [SAMPLE_ERROR] {sr['error']}")
                diag_items: list[Any] = []
                for sub_key in ("parse_result", "unparse_result"):
                    sub = sr.get(sub_key)
                    if isinstance(sub, dict) and sub.get("diagnostics"):
                        diag_items.extend(sub["diagnostics"])
                if not diag_items and sr.get("diagnostics"):
                    diag_items.extend(sr["diagnostics"])
                for diag in diag_items[:4]:
                    msg = diag.get("message", diag) if isinstance(diag, dict) else str(diag)
                    lines.append(f"      [SAMPLE_DIAG] {msg}")
                if sr.get("hex_preview"):
                    indented_hex = "\n".join(
                        f"      {hex_line}" for hex_line in str(sr["hex_preview"]).splitlines()
                    )
                    lines.append(f"      [SAMPLE_HEX]\n{indented_hex}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Node Factories
# ---------------------------------------------------------------------------


def _summarize_existing_build_dir(build_dir: Path) -> list[str]:
    """Return human-readable summaries of pre-existing text files in ``build_dir``."""
    entries: list[str] = []
    if not build_dir.is_dir():
        return entries
    for p in sorted(build_dir.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(build_dir).parts
        if "_smoke" in rel_parts:
            continue
        if p.suffix.lower() in _BINARY_BUILD_SUFFIXES:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        rel = p.relative_to(build_dir).as_posix()
        entries.append(f"  - {rel} ({len(text):,} chars, {len(text.splitlines()):,} lines)")
    return entries


def make_build_node(
    model: BaseChatModel | str,
    kb: DFDLKnowledgeBase,
    *,
    skill_paths: Sequence[Path | str] | None = None,
    docs_dirs: Sequence[Path | str] | None = None,
    doc_limits: DocLimits | None = None,
    doc_catalog: DocCatalog | None = None,
    daffodil_bin: str = "daffodil",
    classpath: list[Path | str] | None = None,
    timeout_sec: int = 60,
    escalate_warnings: bool = True,
    trace_tail_lines: int = 80,
    max_build_model_calls: int = DEFAULT_MAX_BUILD_MODEL_CALLS,
    extra_tools: list[BaseTool] | None = None,
) -> Callable[[DFDLGraphState], dict[str, Any]]:
    """Build Node backed by ``deepagents.create_deep_agent``."""
    rag_tools = create_rag_tools(kb)
    skill_sources, skill_files = load_skill_files(skill_paths)
    if doc_catalog is None and docs_dirs:
        doc_catalog = DocCatalog.from_dirs(docs_dirs, limits=doc_limits)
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
            "middleware": [
                FilesystemMiddleware(
                    tools=["ls", "read_file"],
                    system_prompt=_VIRTUAL_FS_SYSTEM_PROMPT,
                ),
                ModelCallLimitMiddleware(
                    run_limit=max(1, int(max_build_model_calls)),
                    exit_behavior="end",
                ),
            ],
        }
        if skill_sources:
            agent_kwargs["skills"] = skill_sources

        agent = create_deep_agent(**agent_kwargs)

        iteration = state.get("iteration", 0) + 1
        previous_case_counts = state.get("previous_case_counts")
        previous_case_fingerprints = state.get("previous_case_fingerprints")
        existing_entries: list[str] = []
        if iteration == 1:
            existing_entries = _summarize_existing_build_dir(build_dir)
            if (
                (previous_case_counts is None or previous_case_fingerprints is None)
                and tdml_path.is_file()
            ):
                baseline = validate_tdml_guardrails(tdml_path)
                if previous_case_counts is None and (
                    baseline.positive_count > 0 or baseline.negative_count > 0
                ):
                    previous_case_counts = (
                        baseline.positive_count,
                        baseline.negative_count,
                    )
                if previous_case_fingerprints is None and baseline.case_fingerprints:
                    previous_case_fingerprints = {
                        name: fp.model_dump(mode="json")
                        for name, fp in baseline.case_fingerprints.items()
                    }

        prompt_parts = [
            f"Iteration {iteration}/{state.get('max_iterations', 5)}",
            f"Target schema file: {schema_filename}",
            f"Target TDML file: {tdml_filename}",
        ]
        if state.get("root_element"):
            prompt_parts.append(f"Root element: {state['root_element']}")
        prompt_parts.append(f"\nFormat Specification:\n{state['spec_text']}")

        if existing_entries:
            resume_lines = [
                "\nExisting Files Already Present in build_dir (resuming partial workspace):",
                *existing_entries,
                "Inspect existing files with `read_build_file` (use `start_line`/`end_line` for large files) "
                "and extend or fix them incrementally with `patch_build_file` rather than overwriting "
                "working schemas or tests from scratch.",
            ]
            if previous_case_counts is not None:
                resume_lines.append(
                    f"Pre-existing TDML baseline: {previous_case_counts[0]} positive, "
                    f"{previous_case_counts[1]} negative cases — preserve all existing cases."
                )
            prompt_parts.append("\n".join(resume_lines))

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

        error_history = list(state.get("error_history") or [])
        try:
            agent.invoke(invoke_payload)
        except ModelRefusalError as exc:
            snippet = str(exc).strip().splitlines()[0][:240]
            print(
                f"[warn] Build agent hit ModelRefusalError on iteration {iteration}: {snippet}",
                file=sys.stderr,
            )
            error_history.append(
                f"Iter {iteration}: ModelRefusalError ({snippet}). "
                "Avoid broad filesystem-search wording; use only read_build_file, "
                "patch_build_file, search_reference_docs, and compile_and_test_dfdl."
            )

        result_update: dict[str, Any] = {
            "build_dir": str(build_dir),
            "schema_path": str(schema_path),
            "tdml_path": str(tdml_path),
            "locked_snapshots": locked_snapshots,
            "iteration": iteration,
            "status": "running",
            "human_guidance": None,
            "error_history": error_history[-6:],
        }
        if previous_case_counts is not None:
            result_update["previous_case_counts"] = previous_case_counts
        if previous_case_fingerprints is not None:
            result_update["previous_case_fingerprints"] = previous_case_fingerprints
        return result_update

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
                ignored_paths=state.get("ignored_sample_paths") or None,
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
    doc_catalog: DocCatalog | None = None,
    max_schema_chars: int = DEFAULT_REVIEW_MAX_SCHEMA_CHARS,
    max_tdml_chars: int = DEFAULT_REVIEW_MAX_TDML_CHARS,
    skip_critic_on_compile_fail: bool = False,
) -> Callable[[DFDLGraphState], dict[str, Any]]:
    """Review Node: deterministic guardrails first, then structured LLM critic."""
    structured_critic = critic_model.with_structured_output(ReviewDecision)

    def review_node(state: DFDLGraphState) -> dict[str, Any]:
        run_report = state.get("last_run_report") or {}
        test_res = run_report.get("test_result") if isinstance(run_report, dict) else None
        passed_case_names: set[str] = set()
        if isinstance(test_res, dict):
            for case in test_res.get("cases") or []:
                if case.get("status") == "pass" and case.get("name"):
                    passed_case_names.add(str(case["name"]))

        # 1. Deterministic TDML guardrails + locked-file SHA-256 + per-case anti-gaming checks
        guardrail_report = validate_tdml_guardrails(
            state["tdml_path"],
            policy=policy,
            locked_snapshots=state.get("locked_snapshots"),
            previous_case_counts=state.get("previous_case_counts"),
            previous_case_fingerprints=state.get("previous_case_fingerprints"),
            passed_case_names=passed_case_names,
        )

        next_case_counts = (
            (guardrail_report.positive_count, guardrail_report.negative_count)
            if guardrail_report.passed
            else state.get("previous_case_counts")
        )
        next_case_fingerprints = (
            {
                name: fp.model_dump(mode="json")
                for name, fp in guardrail_report.case_fingerprints.items()
            }
            if guardrail_report.passed
            else state.get("previous_case_fingerprints")
        )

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
                "previous_case_fingerprints": next_case_fingerprints,
                "review_decision": decision.model_dump(mode="json"),
                "review_feedback": feedback,
                "error_history": history[-6:],
                "automated_checks_passed": False,
                "status": "running",
            }

        # Optional cost-saving short-circuit: when Daffodil compilation failed with explicit
        # SDEs, feed deterministic diagnostics + SDE RAG directly back without spending a critic call
        compile_res = run_report.get("compile_result") or {}
        sde_errors = compile_res.get("sde_errors") or []
        if (
            skip_critic_on_compile_fail
            and isinstance(compile_res, dict)
            and compile_res.get("success") is False
            and sde_errors
        ):
            sde_msgs = [str(e.get("message", "")).strip() for e in sde_errors[:5] if e.get("message")]
            sde_query = " ".join(sde_msgs[:3])
            sde_docs = kb.search_sde_antipatterns(sde_query, k=2) if sde_query else []
            sde_hint = (
                "\n\nRelevant Daffodil SDE Anti-Patterns:\n"
                + "\n---\n".join(d.page_content[:800] for d in sde_docs)
                if sde_docs
                else ""
            )
            root_cause = f"Schema compilation failed with {len(sde_errors)} SDE(s): {sde_msgs[0]}"
            decision = ReviewDecision(
                approved=False,
                root_cause=root_cause,
                repair_instructions=[f"Fix SDE: {m}" for m in sde_msgs],
            )
            feedback = (
                f"Root cause: {root_cause}\n"
                + "\n".join(f"{i}. Fix SDE: {m}" for i, m in enumerate(sde_msgs, start=1))
                + sde_hint
            )
            history.append(f"Iter {state.get('iteration', 0)}: {root_cause[:180]}")
            return {
                "last_guardrail_report": guardrail_report.model_dump(mode="json"),
                "previous_case_counts": next_case_counts,
                "previous_case_fingerprints": next_case_fingerprints,
                "review_decision": decision.model_dump(mode="json"),
                "review_feedback": feedback,
                "error_history": history[-6:],
                "automated_checks_passed": False,
                "status": "running",
            }

        # 2. Collect all .dfdl.xsd files + agent .tdml suite under current review budgets
        schema_budget = int(state.get("review_max_schema_chars") or max_schema_chars)
        tdml_budget = int(state.get("review_max_tdml_chars") or max_tdml_chars)
        raw_approved_sizes = state.get("review_truncation_approved_sizes")
        approved_sizes: tuple[int, int] | None = (
            (int(raw_approved_sizes[0]), int(raw_approved_sizes[1]))
            if raw_approved_sizes and len(raw_approved_sizes) == 2
            else None
        )

        artifacts = _collect_review_artifacts(
            state["build_dir"],
            state["schema_path"],
            state["tdml_path"],
            max_schema_chars=schema_budget,
            max_tdml_chars=tdml_budget,
        )

        # Option A HITL: pause once if generated artifacts exceed the review budget
        needs_budget_prompt = (
            artifacts.truncated
            and bool(state.get("allow_budget_hitl", True))
            and (
                approved_sizes is None
                or artifacts.actual_schema_chars > approved_sizes[0]
                or artifacts.actual_tdml_chars > approved_sizes[1]
            )
        )
        if needs_budget_prompt:
            resume_payload = interrupt(
                {
                    "kind": "budget_exceeded",
                    "message": (
                        "Generated schema/TDML files exceed the critic review character budget. "
                        "Choose 'expand' to raise the budget for full review, 'continue' to "
                        "review truncated excerpts, or 'abort' to stop."
                    ),
                    "iteration": state.get("iteration", 0),
                    "build_dir": state.get("build_dir"),
                    "schema_files": artifacts.schema_files,
                    "actual_schema_chars": artifacts.actual_schema_chars,
                    "review_max_schema_chars": schema_budget,
                    "actual_tdml_chars": artifacts.actual_tdml_chars,
                    "review_max_tdml_chars": tdml_budget,
                }
            )
            if isinstance(resume_payload, dict):
                action = str(resume_payload.get("action", "continue")).lower()
            else:
                action = str(resume_payload or "continue").lower()

            if action == "abort":
                return {
                    "last_guardrail_report": guardrail_report.model_dump(mode="json"),
                    "previous_case_counts": next_case_counts,
                    "review_feedback": "Aborted at review budget confirmation.",
                    "status": "aborted",
                }
            if action == "expand":
                requested_schema = (
                    resume_payload.get("review_max_schema_chars")
                    if isinstance(resume_payload, dict)
                    else None
                )
                requested_tdml = (
                    resume_payload.get("review_max_tdml_chars")
                    if isinstance(resume_payload, dict)
                    else None
                )
                schema_budget = max(
                    schema_budget,
                    int(requested_schema) if requested_schema else artifacts.actual_schema_chars,
                )
                tdml_budget = max(
                    tdml_budget,
                    int(requested_tdml) if requested_tdml else artifacts.actual_tdml_chars,
                )
                artifacts = _collect_review_artifacts(
                    state["build_dir"],
                    state["schema_path"],
                    state["tdml_path"],
                    max_schema_chars=schema_budget,
                    max_tdml_chars=tdml_budget,
                )
                approved_sizes = (
                    (artifacts.actual_schema_chars, artifacts.actual_tdml_chars)
                    if artifacts.truncated
                    else None
                )
            else:
                approved_sizes = (artifacts.actual_schema_chars, artifacts.actual_tdml_chars)

        # 3. Enrich critic context with SDE anti-patterns if compile SDEs occurred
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

        docs_manifest_block = ""
        if doc_catalog and doc_catalog.entries:
            docs_manifest_block = (
                "\nReference Documents Available to Builder:\n"
                + doc_catalog.manifest_summary()
                + "\n"
            )

        mutation_block = ""
        if guardrail_report.mutated_failing_cases:
            mut_lines = "\n".join(f"  - {m}" for m in guardrail_report.mutated_failing_cases)
            mutation_block = (
                "\nTDML Test Mutations Since Prior Round (AUDIT FOR REWARD HACKING — "
                "reject if expectations were weakened to fit a buggy schema):\n"
                + mut_lines
                + "\n"
            )

        formatted_reports = _format_review_reports(run_report, locked_reports, sample_reports)
        critic_prompt = (
            f"Format Specification:\n{state['spec_text']}\n"
            f"{docs_manifest_block}\n"
            f"Guardrails: {guardrail_report.to_review_feedback()}\n"
            f"{mutation_block}"
            f"All Tests Passed: {tests_passed}\n\n"
            f"Execution Reports:\n{formatted_reports}\n\n"
            f"Schema Files (.dfdl.xsd):\n{artifacts.schema_text}\n\n"
            f"Agent TDML Test Suite (.tdml):\n{artifacts.tdml_text}"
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
                spec_gaps=decision.spec_gaps,
                repair_instructions=decision.repair_instructions
                or ["Fix all failing Daffodil compile/TDML test cases before approval."],
                suspected_sample_mismatch=decision.suspected_sample_mismatch,
                sample_mismatch_reason=decision.sample_mismatch_reason,
                mismatched_sample_paths=decision.mismatched_sample_paths,
            )

        feedback_lines: list[str] = []
        if decision.root_cause:
            feedback_lines.append(f"Root cause: {decision.root_cause}")
        if decision.suspected_sample_mismatch and decision.sample_mismatch_reason:
            feedback_lines.append(
                f"Suspected spec-vs-sample mismatch: {decision.sample_mismatch_reason}"
            )
        if decision.spec_gaps:
            feedback_lines.append("Spec gaps:")
            for gap in decision.spec_gaps:
                feedback_lines.append(f"  - {gap}")
        for idx, step in enumerate(decision.repair_instructions, start=1):
            feedback_lines.append(f"{idx}. {step}")
        feedback = "\n".join(feedback_lines) if feedback_lines else "Approved."

        if not decision.approved:
            history.append(
                f"Iter {state.get('iteration', 0)}: {decision.root_cause or 'Rejected by critic'}"
            )

        failing_sample_paths = [
            str(r.get("input_path"))
            for r in sample_reports
            if r.get("input_path")
            and (
                not r.get("parse_success")
                or (r.get("roundtrip_checked") and not r.get("roundtrip_matched"))
            )
        ]
        dismissed_paths = set(state.get("sample_conflict_dismissed_paths") or [])
        candidate_conflict_paths = decision.mismatched_sample_paths or failing_sample_paths
        trigger_sample_conflict = (
            not decision.approved
            and decision.suspected_sample_mismatch
            and bool(failing_sample_paths)
            and bool(state.get("allow_sample_conflict_hitl", True))
            and any(p not in dismissed_paths for p in candidate_conflict_paths)
        )

        next_status: str = (
            "approved"
            if decision.approved
            else ("sample_conflict" if trigger_sample_conflict else "running")
        )

        return {
            "last_guardrail_report": guardrail_report.model_dump(mode="json"),
            "previous_case_counts": next_case_counts,
            "previous_case_fingerprints": next_case_fingerprints,
            "review_decision": decision.model_dump(mode="json"),
            "review_feedback": feedback,
            "error_history": history[-6:],
            "automated_checks_passed": bool(guardrail_report.passed and tests_passed),
            "status": next_status,
            "review_max_schema_chars": schema_budget,
            "review_max_tdml_chars": tdml_budget,
            "review_truncation_approved_sizes": approved_sizes,
        }

    return review_node


def sample_conflict_hitl_node(state: DFDLGraphState) -> dict[str, Any]:
    """Pause early via ``interrupt()`` when failing sample captures appear to contradict the ICD."""
    review_decision = state.get("review_decision") or {}
    sample_reports = state.get("sample_smoke_reports") or []
    failing_samples = [
        {
            "input_path": r.get("input_path"),
            "size_bytes": r.get("size_bytes"),
            "error": r.get("error"),
            "failure_byte_offset": r.get("failure_byte_offset"),
            "hex_preview": r.get("hex_preview"),
        }
        for r in sample_reports
        if not r.get("parse_success")
        or (r.get("roundtrip_checked") and not r.get("roundtrip_matched"))
    ]
    flagged_paths = list(
        review_decision.get("mismatched_sample_paths")
        or [str(s["input_path"]) for s in failing_samples if s.get("input_path")]
    )
    reason = str(
        review_decision.get("sample_mismatch_reason")
        or review_decision.get("root_cause")
        or "Raw sample capture(s) appear inconsistent with the provided specification/ICD."
    )

    resume_payload = interrupt(
        {
            "kind": "spec_sample_conflict",
            "message": (
                "The reviewer suspects that one or more raw sample files contradict the "
                "provided specification/ICD. Choose 'ignore' to exclude the sample(s) for "
                "this run, 'guidance' to adapt the schema to the sample(s), 'retry' to treat "
                "as a schema bug, or 'abort' to stop."
            ),
            "iteration": state.get("iteration", 0),
            "build_dir": state.get("build_dir"),
            "sample_mismatch_reason": reason,
            "flagged_paths": flagged_paths,
            "failing_samples": failing_samples,
        }
    )

    if isinstance(resume_payload, dict):
        action = str(resume_payload.get("action", "retry")).lower()
        guidance = str(resume_payload.get("guidance") or "").strip() or None
        explicit_paths = resume_payload.get("paths")
    else:
        action = str(resume_payload or "retry").lower()
        guidance = None
        explicit_paths = None

    if action == "abort":
        return {"status": "aborted"}

    if action == "ignore":
        to_ignore = [str(p) for p in (explicit_paths or flagged_paths) if p]
        merged_ignored = list(
            dict.fromkeys([*(state.get("ignored_sample_paths") or []), *to_ignore])
        )
        run_report = state.get("last_run_report") or {}
        locked_reports = state.get("locked_run_reports") or []
        all_locked_passed = all(r.get("success", False) for r in locked_reports)
        has_spec_gaps = bool(review_decision.get("spec_gaps"))
        can_retest_directly = (
            bool(run_report.get("overall_success"))
            and all_locked_passed
            and not has_spec_gaps
        )
        return {
            "ignored_sample_paths": merged_ignored,
            "status": "retest" if can_retest_directly else "running",
        }

    # "guidance" or "retry": dismiss this conflict set so builder can proceed without re-nagging
    merged_dismissed = list(
        dict.fromkeys([*(state.get("sample_conflict_dismissed_paths") or []), *flagged_paths])
    )
    return {
        "sample_conflict_dismissed_paths": merged_dismissed,
        "human_guidance": guidance,
        "status": "running",
    }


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
        override_reason = str(resume_payload.get("override_reason") or "").strip() or None
    else:
        action = "retry"
        guidance = str(resume_payload)
        extra_iters = 2
        override_reason = None

    if action == "approve":
        return {
            "status": "approved_with_override",
            "human_override": True,
            "override_reason": override_reason,
        }
    if action == "retry":
        return {
            "status": "running",
            "human_guidance": str(guidance or ""),
            "max_iterations": state.get("iteration", 0) + max(1, extra_iters),
        }
    return {"status": "aborted"}