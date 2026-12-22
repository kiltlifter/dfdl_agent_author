"""Deterministic Apache Daffodil CLI runner for dfdl_agent_author.

Wraps ``daffodil save-parser`` and ``daffodil test`` in isolated subprocesses
anchored to an ephemeral ``build_dir`` (e.g. ``build/<run_id>/``) and parses
stdout/stderr into structured Pydantic v2 models for LangGraph state and evals.
"""

from __future__ import annotations

from enum import Enum
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Literal, Sequence

from pydantic import BaseModel, Field


class DiagnosticCategory(str, Enum):
    """Normalized categories for Apache Daffodil CLI diagnostics."""

    SCHEMA_DEFINITION_ERROR = "schema_definition_error"
    SCHEMA_DEFINITION_WARNING = "schema_definition_warning"
    PARSE_ERROR = "parse_error"
    UNPARSE_ERROR = "unparse_error"
    VALIDATION_ERROR = "validation_error"
    LEFT_OVER_DATA = "left_over_data"
    TDML_ERROR = "tdml_error"
    UNKNOWN = "unknown"


class Diagnostic(BaseModel):
    """Single parsed diagnostic entry emitted by Daffodil."""

    category: DiagnosticCategory
    severity: Literal["error", "warning", "info"] = "error"
    message: str
    raw_line: str


class TestCaseResult(BaseModel):
    """Execution result for an individual TDML test case."""
    __test__ = False

    name: str
    status: Literal["pass", "fail", "not_found", "skipped"]
    details: str = ""
    diagnostics: list[Diagnostic] = Field(default_factory=list)


class CompileResult(BaseModel):
    """Structured result from ``daffodil save-parser``."""

    success: bool
    schema_path: str
    parser_path: str | None = None
    return_code: int
    timed_out: bool = False
    duration_ms: int
    sde_errors: list[Diagnostic] = Field(default_factory=list)
    warnings: list[Diagnostic] = Field(default_factory=list)
    other_diagnostics: list[Diagnostic] = Field(default_factory=list)
    raw_stdout: str = ""
    raw_stderr: str = ""
    command: list[str] = Field(default_factory=list)


class TDMLTestResult(BaseModel):
    """Structured result from ``daffodil test``."""

    success: bool
    tdml_path: str
    return_code: int
    timed_out: bool = False
    duration_ms: int
    total: int = 0
    passed: int = 0
    failed: int = 0
    not_found: int = 0
    cases: list[TestCaseResult] = Field(default_factory=list)
    sde_errors: list[Diagnostic] = Field(default_factory=list)
    parse_errors: list[Diagnostic] = Field(default_factory=list)
    unparse_errors: list[Diagnostic] = Field(default_factory=list)
    validation_errors: list[Diagnostic] = Field(default_factory=list)
    leftover_data_errors: list[Diagnostic] = Field(default_factory=list)
    tdml_errors: list[Diagnostic] = Field(default_factory=list)
    warnings: list[Diagnostic] = Field(default_factory=list)
    trace_tail: str | None = None
    raw_stdout: str = ""
    raw_stderr: str = ""
    command: list[str] = Field(default_factory=list)

    @property
    def failed_case_names(self) -> list[str]:
        """Return names of all failed or missing TDML test cases."""
        return [c.name for c in self.cases if c.status in ("fail", "not_found")]


class ParseResult(BaseModel):
    """Structured result from ``daffodil parse`` on a raw data file."""

    success: bool
    input_path: str
    output_path: str | None = None
    return_code: int
    timed_out: bool = False
    duration_ms: int
    diagnostics: list[Diagnostic] = Field(default_factory=list)
    raw_stdout: str = ""
    raw_stderr: str = ""
    command: list[str] = Field(default_factory=list)


class UnparseResult(BaseModel):
    """Structured result from ``daffodil unparse`` on an XML infoset file."""

    success: bool
    input_path: str
    output_path: str | None = None
    return_code: int
    timed_out: bool = False
    duration_ms: int
    diagnostics: list[Diagnostic] = Field(default_factory=list)
    raw_stdout: str = ""
    raw_stderr: str = ""
    command: list[str] = Field(default_factory=list)


class SampleSmokeResult(BaseModel):
    """Smoke-test outcome for a single raw ``.bin``/``.dat``/``.txt`` sample file."""

    input_path: str
    parse_success: bool
    roundtrip_checked: bool = False
    roundtrip_matched: bool | None = None
    size_bytes: int | None = None
    failure_byte_offset: int | None = None
    hex_preview: str | None = None
    parse_result: ParseResult | None = None
    unparse_result: UnparseResult | None = None
    error: str | None = None


class DaffodilRunReport(BaseModel):
    """Combined compile + TDML test report for a LangGraph Test Node step."""

    build_dir: str
    overall_success: bool
    compile_result: CompileResult | None = None
    test_result: TDMLTestResult | None = None
    focused_trace: TDMLTestResult | None = None

    def to_agent_summary(self) -> str:
        """Compact diagnostic summary suitable for feeding into a Review or Build node."""
        lines: list[str] = [f"overall_success={self.overall_success}"]
        if self.compile_result is not None:
            cr = self.compile_result
            lines.append(
                f"compile: success={cr.success}, sdes={len(cr.sde_errors)}, "
                f"warnings={len(cr.warnings)}, duration_ms={cr.duration_ms}"
            )
            for diag in cr.sde_errors[:10]:
                lines.append(f"  [SDE] {diag.message}")
            for diag in cr.warnings[:5]:
                lines.append(f"  [WARN] {diag.message}")

        if self.test_result is not None:
            tr = self.test_result
            lines.append(
                f"tdml: success={tr.success}, total={tr.total}, pass={tr.passed}, "
                f"fail={tr.failed}, not_found={tr.not_found}, duration_ms={tr.duration_ms}"
            )
            for case in tr.cases:
                if case.status != "pass":
                    detail_preview = case.details.strip().splitlines()[:4]
                    preview_str = " | ".join(detail_preview)
                    lines.append(f"  [{case.status.upper()}] {case.name}: {preview_str}")

        if self.focused_trace and self.focused_trace.trace_tail:
            lines.append("focused_trace_tail:")
            lines.append(self.focused_trace.trace_tail)

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Output parsing helpers (pure functions for easy unit testing)
# ---------------------------------------------------------------------------

_CASE_HEADER_RE = re.compile(
    r"^\[(Pass|Fail|Not Found|Skipped)\]\s+(.+?)\s*$", re.IGNORECASE
)
_TOTAL_LINE_RE = re.compile(
    r"Total:\s*(\d+),\s*Pass:\s*(\d+),\s*Fail:\s*(\d+),\s*Not Found:\s*(\d+)",
    re.IGNORECASE,
)

_BYTE_POS_1B_RE = re.compile(r"\bBytePos1b\s*=\s*(\d+)", re.IGNORECASE)
_BYTE_POS_0B_RE = re.compile(r"\bBytePos0b\s*=\s*(\d+)", re.IGNORECASE)
_BIT_POS_1B_RE = re.compile(r"\bBitPos1b\s*=\s*(\d+)", re.IGNORECASE)
_BYTE_WORD_RE = re.compile(r"\bbyte\s+(\d+)\b", re.IGNORECASE)


def _format_hex_dump(data: bytes, *, start_offset: int = 0) -> str:
    """Render bytes into a compact 16-byte/row hex + ASCII dump."""
    lines: list[str] = []
    for rel in range(0, len(data), 16):
        chunk = data[rel : rel + 16]
        hex_part = " ".join(f"{b:02x}" for b in chunk)
        ascii_part = "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)
        lines.append(f"  {start_offset + rel:08x}: {hex_part:<47}  |{ascii_part}|")
    return "\n".join(lines)


def _extract_failure_byte_offset(
    diagnostics: Sequence[Diagnostic],
    raw_text: str = "",
) -> int | None:
    """Extract a 0-based byte offset from Daffodil diagnostic location strings."""
    corpus = "\n".join(
        [*(d.raw_line for d in diagnostics), *(d.message for d in diagnostics), raw_text]
    )
    m = _BYTE_POS_1B_RE.search(corpus)
    if m:
        return max(0, int(m.group(1)) - 1)
    m = _BYTE_POS_0B_RE.search(corpus)
    if m:
        return max(0, int(m.group(1)))
    m = _BIT_POS_1B_RE.search(corpus)
    if m:
        return max(0, (int(m.group(1)) - 1) // 8)
    m = _BYTE_WORD_RE.search(corpus)
    if m:
        return max(0, int(m.group(1)))
    return None


def _build_sample_hex_preview(
    sample_path: Path,
    *,
    failure_byte_offset: int | None = None,
    header_bytes: int = 64,
    context_bytes: int = 32,
) -> tuple[int, str]:
    """Build a bounded hex+ASCII header preview (plus failure-offset window if past header)."""
    data = sample_path.read_bytes()
    total_size = len(data)
    sections: list[str] = []
    header_slice = data[:header_bytes]
    if header_slice:
        sections.append(
            f"Header bytes 0..{len(header_slice) - 1} (of {total_size} total):\n"
            + _format_hex_dump(header_slice, start_offset=0)
        )
    else:
        sections.append("(empty file: 0 bytes)")

    if (
        failure_byte_offset is not None
        and total_size > header_bytes
        and failure_byte_offset >= header_bytes
    ):
        clamped = min(failure_byte_offset, total_size - 1)
        win_start = max(header_bytes, (clamped - 16) // 16 * 16)
        win_end = min(total_size, clamped + context_bytes)
        if win_start < win_end:
            sections.append(
                f"Around failure offset 0x{failure_byte_offset:x} (byte {failure_byte_offset}):\n"
                + _format_hex_dump(data[win_start:win_end], start_offset=win_start)
            )

    return total_size, "\n".join(sections)

_DIAGNOSTIC_PATTERNS: list[
    tuple[re.Pattern[str], DiagnosticCategory, Literal["error", "warning", "info"]]
] = [
    (
        re.compile(r"Schema Definition Error\s*:\s*(.+)", re.IGNORECASE),
        DiagnosticCategory.SCHEMA_DEFINITION_ERROR,
        "error",
    ),
    (
        re.compile(r"Schema Definition Warning\s*:\s*(.+)", re.IGNORECASE),
        DiagnosticCategory.SCHEMA_DEFINITION_WARNING,
        "warning",
    ),
    (
        re.compile(r"Left over data\b(.*)", re.IGNORECASE),
        DiagnosticCategory.LEFT_OVER_DATA,
        "error",
    ),
    (
        re.compile(r"\bUnparse Error\s*:\s*(.+)", re.IGNORECASE),
        DiagnosticCategory.UNPARSE_ERROR,
        "error",
    ),
    (
        re.compile(r"\bParse Error\s*:\s*(.+)", re.IGNORECASE),
        DiagnosticCategory.PARSE_ERROR,
        "error",
    ),
    (
        re.compile(r"Validation Error\s*:\s*(.+)", re.IGNORECASE),
        DiagnosticCategory.VALIDATION_ERROR,
        "error",
    ),
    (
        re.compile(r"TDMLException\s*:\s*(.+)", re.IGNORECASE),
        DiagnosticCategory.TDML_ERROR,
        "error",
    ),
]


def parse_diagnostics(text: str) -> list[Diagnostic]:
    """Extract classified Daffodil diagnostics from raw CLI output."""
    diagnostics: list[Diagnostic] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        for pattern, category, severity in _DIAGNOSTIC_PATTERNS:
            match = pattern.search(stripped)
            if match:
                msg = match.group(1).strip() if match.lastindex else stripped
                if category == DiagnosticCategory.LEFT_OVER_DATA:
                    msg = stripped
                diagnostics.append(
                    Diagnostic(
                        category=category,
                        severity=severity,
                        message=msg or stripped,
                        raw_line=stripped,
                    )
                )
                break
    return diagnostics


def parse_tdml_output(
    stdout: str, stderr: str
) -> tuple[list[TestCaseResult], int, int, int, int]:
    """Parse ``daffodil test`` output into per-case results and summary counts."""
    cases: list[TestCaseResult] = []
    current_case: TestCaseResult | None = None
    detail_lines: list[str] = []

    total = passed = failed = not_found = 0
    saw_total_line = False

    def _flush_current() -> None:
        nonlocal current_case, detail_lines
        if current_case is not None:
            details_text = "\n".join(detail_lines).strip()
            current_case.details = details_text
            current_case.diagnostics = parse_diagnostics(details_text)
            cases.append(current_case)
            current_case = None
            detail_lines = []

    for line in stdout.splitlines():
        total_match = _TOTAL_LINE_RE.search(line)
        if total_match:
            _flush_current()
            total = int(total_match.group(1))
            passed = int(total_match.group(2))
            failed = int(total_match.group(3))
            not_found = int(total_match.group(4))
            saw_total_line = True
            continue

        header_match = _CASE_HEADER_RE.match(line.strip())
        if header_match:
            _flush_current()
            raw_status = header_match.group(1).lower().replace(" ", "_")
            status: Literal["pass", "fail", "not_found", "skipped"] = raw_status  # type: ignore[assignment]
            current_case = TestCaseResult(name=header_match.group(2).strip(), status=status)
            continue

        if current_case is not None:
            detail_lines.append(line)

    _flush_current()

    # Fallback counts if Daffodil exited abnormally before printing the Total line.
    if not saw_total_line and cases:
        total = len(cases)
        passed = sum(1 for c in cases if c.status == "pass")
        failed = sum(1 for c in cases if c.status == "fail")
        not_found = sum(1 for c in cases if c.status == "not_found")

    return cases, total, passed, failed, not_found


def _tail_lines(text: str, max_lines: int) -> str:
    if max_lines <= 0:
        return ""
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return text.strip()
    return "\n".join(lines[-max_lines:]).strip()


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


class DaffodilRunner:
    """Executes Apache Daffodil CLI commands inside an ephemeral ``build_dir``."""

    def __init__(
        self,
        build_dir: Path | str,
        *,
        daffodil_bin: str = "daffodil",
        classpath: Sequence[Path | str] | None = None,
        default_tunables: dict[str, str] | None = None,
        timeout_sec: int = 60,
        java_opts: str | None = None,
    ) -> None:
        self.build_dir = Path(build_dir).resolve()
        self.build_dir.mkdir(parents=True, exist_ok=True)
        self.daffodil_bin = daffodil_bin
        self.classpath = [Path(p).resolve() for p in (classpath or [])]
        self.default_tunables = dict(default_tunables or {})
        self.timeout_sec = timeout_sec
        self.java_opts = java_opts

    def _build_env(self) -> dict[str, str]:
        env = os.environ.copy()
        cp_entries = [str(self.build_dir), *(str(p) for p in self.classpath)]
        existing_cp = env.get("DAFFODIL_CLASSPATH")
        if existing_cp:
            cp_entries.append(existing_cp)
        env["DAFFODIL_CLASSPATH"] = os.pathsep.join(cp_entries)
        if self.java_opts:
            env["DAFFODIL_JAVA_OPTS"] = self.java_opts
        return env

    def _exec(
        self, cmd: list[str], timeout_sec: int | None = None
    ) -> tuple[int, str, str, bool, int]:
        timeout = timeout_sec if timeout_sec is not None else self.timeout_sec
        start = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(self.build_dir),
                env=self._build_env(),
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            duration_ms = int((time.perf_counter() - start) * 1000)
            return proc.returncode, proc.stdout, proc.stderr, False, duration_ms
        except subprocess.TimeoutExpired as exc:
            duration_ms = int((time.perf_counter() - start) * 1000)
            stdout = (
                exc.stdout.decode("utf-8", errors="replace")
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or "")
            )
            stderr = (
                exc.stderr.decode("utf-8", errors="replace")
                if isinstance(exc.stderr, bytes)
                else (exc.stderr or "")
            )
            return -1, stdout, f"{stderr}\nProcess timed out after {timeout}s".strip(), True, duration_ms

    def save_parser(
        self,
        schema_path: Path | str,
        *,
        root_element: str | None = None,
        output_name: str | None = None,
        tunables: dict[str, str] | None = None,
        escalate_warnings: bool = True,
        timeout_sec: int | None = None,
    ) -> CompileResult:
        """Compile a DFDL schema into a saved binary parser inside ``build_dir``."""
        resolved_schema = Path(schema_path).resolve()
        parser_filename = output_name or f"{resolved_schema.stem}.bin"
        parser_path = self.build_dir / parser_filename

        merged_tunables = dict(self.default_tunables)
        if escalate_warnings:
            merged_tunables.setdefault("escalateWarningsToErrors", "true")
        if tunables:
            merged_tunables.update(tunables)

        cmd: list[str] = [self.daffodil_bin, "save-parser", "-s", str(resolved_schema)]
        if root_element:
            cmd.extend(["-r", root_element])
        for key, value in sorted(merged_tunables.items()):
            cmd.extend(["-T", f"{key}={value}"])
        cmd.append(str(parser_path))

        rc, stdout, stderr, timed_out, duration_ms = self._exec(cmd, timeout_sec)
        diagnostics = parse_diagnostics(f"{stdout}\n{stderr}")

        sdes = [
            d for d in diagnostics if d.category == DiagnosticCategory.SCHEMA_DEFINITION_ERROR
        ]
        warnings = [
            d for d in diagnostics if d.category == DiagnosticCategory.SCHEMA_DEFINITION_WARNING
        ]
        others = [
            d
            for d in diagnostics
            if d.category
            not in (
                DiagnosticCategory.SCHEMA_DEFINITION_ERROR,
                DiagnosticCategory.SCHEMA_DEFINITION_WARNING,
            )
        ]

        success = (rc == 0) and (not timed_out) and parser_path.exists()
        return CompileResult(
            success=success,
            schema_path=str(resolved_schema),
            parser_path=str(parser_path) if parser_path.exists() else None,
            return_code=rc,
            timed_out=timed_out,
            duration_ms=duration_ms,
            sde_errors=sdes,
            warnings=warnings,
            other_diagnostics=others,
            raw_stdout=stdout,
            raw_stderr=stderr,
            command=cmd,
        )

    def list_tests(self, tdml_path: Path | str) -> list[str]:
        """List test case names defined in a TDML file via ``daffodil test -l``."""
        resolved_tdml = Path(tdml_path).resolve()
        cmd = [self.daffodil_bin, "test", "-l", str(resolved_tdml)]
        rc, stdout, stderr, timed_out, _ = self._exec(cmd)
        if rc != 0 or timed_out:
            raise RuntimeError(
                f"Failed to list tests in {resolved_tdml} (rc={rc}): {stderr.strip()}"
            )
        names: list[str] = []
        for line in stdout.splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("Creating DFDL Test Suite"):
                # ``daffodil test -l`` prints test name (optionally followed by description)
                names.append(stripped.split()[0])
        return names

    def run_tdml(
        self,
        tdml_path: Path | str,
        *,
        test_names: Sequence[str] | None = None,
        info_level: int = 2,
        trace: bool = False,
        trace_tail_lines: int = 100,
        regex: bool = False,
        implementation: Literal["daffodil", "daffodilC"] = "daffodil",
        timeout_sec: int | None = None,
    ) -> TDMLTestResult:
        """Execute a TDML test suite (or subset of test names) via ``daffodil test``."""
        resolved_tdml = Path(tdml_path).resolve()
        cmd: list[str] = [self.daffodil_bin, "test"]

        for _ in range(max(0, info_level)):
            cmd.append("-i")
        if trace:
            cmd.append("-t")
        if regex:
            cmd.append("-r")
        if implementation != "daffodil":
            cmd.extend(["-I", implementation])

        cmd.append(str(resolved_tdml))
        if test_names:
            cmd.extend(test_names)

        rc, stdout, stderr, timed_out, duration_ms = self._exec(cmd, timeout_sec)
        cases, total, passed, failed, not_found = parse_tdml_output(stdout, stderr)
        all_diagnostics = parse_diagnostics(f"{stdout}\n{stderr}")

        sdes = [
            d for d in all_diagnostics if d.category == DiagnosticCategory.SCHEMA_DEFINITION_ERROR
        ]
        parse_errs = [
            d for d in all_diagnostics if d.category == DiagnosticCategory.PARSE_ERROR
        ]
        unparse_errs = [
            d for d in all_diagnostics if d.category == DiagnosticCategory.UNPARSE_ERROR
        ]
        val_errs = [
            d for d in all_diagnostics if d.category == DiagnosticCategory.VALIDATION_ERROR
        ]
        leftover_errs = [
            d for d in all_diagnostics if d.category == DiagnosticCategory.LEFT_OVER_DATA
        ]
        tdml_errs = [
            d for d in all_diagnostics if d.category == DiagnosticCategory.TDML_ERROR
        ]
        warnings = [
            d for d in all_diagnostics if d.category == DiagnosticCategory.SCHEMA_DEFINITION_WARNING
        ]

        success = (
            (rc == 0)
            and (not timed_out)
            and (failed == 0)
            and (not_found == 0)
            and (total > 0)
        )

        return TDMLTestResult(
            success=success,
            tdml_path=str(resolved_tdml),
            return_code=rc,
            timed_out=timed_out,
            duration_ms=duration_ms,
            total=total,
            passed=passed,
            failed=failed,
            not_found=not_found,
            cases=cases,
            sde_errors=sdes,
            parse_errors=parse_errs,
            unparse_errors=unparse_errs,
            validation_errors=val_errs,
            leftover_data_errors=leftover_errs,
            tdml_errors=tdml_errs,
            warnings=warnings,
            trace_tail=_tail_lines(stdout, trace_tail_lines) if trace else None,
            raw_stdout=stdout,
            raw_stderr=stderr,
            command=cmd,
        )

    def compile_and_test(
        self,
        schema_path: Path | str,
        tdml_path: Path | str,
        *,
        root_element: str | None = None,
        test_names: Sequence[str] | None = None,
        escalate_warnings: bool = True,
        auto_trace_first_failure: bool = False,
        trace_tail_lines: int = 100,
    ) -> DaffodilRunReport:
        """Fast-fail compile check followed by TDML suite execution.

        Intended as the primary entry point for the deterministic LangGraph
        Test Node.
        """
        compile_res = self.save_parser(
            schema_path,
            root_element=root_element,
            escalate_warnings=escalate_warnings,
        )
        if not compile_res.success:
            return DaffodilRunReport(
                build_dir=str(self.build_dir),
                overall_success=False,
                compile_result=compile_res,
            )

        test_res = self.run_tdml(tdml_path, test_names=test_names, info_level=2)
        focused_trace: TDMLTestResult | None = None

        if auto_trace_first_failure and not test_res.success and test_res.failed_case_names:
            first_failed = test_res.failed_case_names[0]
            focused_trace = self.run_tdml(
                tdml_path,
                test_names=[first_failed],
                info_level=1,
                trace=True,
                trace_tail_lines=trace_tail_lines,
            )

        return DaffodilRunReport(
            build_dir=str(self.build_dir),
            overall_success=compile_res.success and test_res.success,
            compile_result=compile_res,
            test_result=test_res,
            focused_trace=focused_trace,
        )

    def parse_file(
        self,
        input_path: Path | str,
        *,
        schema_path: Path | str | None = None,
        parser_path: Path | str | None = None,
        root_element: str | None = None,
        output_path: Path | str | None = None,
        validate: bool = True,
        timeout_sec: int | None = None,
    ) -> ParseResult:
        """Parse a raw data file using ``daffodil parse``."""
        if not schema_path and not parser_path:
            raise ValueError("Provide either schema_path or parser_path to parse_file().")

        resolved_in = Path(input_path).resolve()
        resolved_out = (
            Path(output_path).resolve()
            if output_path is not None
            else (self.build_dir / "_smoke" / f"{resolved_in.name}.xml")
        )
        resolved_out.parent.mkdir(parents=True, exist_ok=True)

        cmd: list[str] = [self.daffodil_bin, "parse"]
        if parser_path:
            cmd.extend(["-P", str(Path(parser_path).resolve())])
        else:
            cmd.extend(["-s", str(Path(schema_path).resolve())])
            if root_element:
                cmd.extend(["-r", root_element])
        if validate:
            cmd.extend(["-V", "daffodil"])
        cmd.extend(["-o", str(resolved_out), str(resolved_in)])

        rc, stdout, stderr, timed_out, duration_ms = self._exec(cmd, timeout_sec)
        diagnostics = parse_diagnostics(f"{stdout}\n{stderr}")
        has_error_diag = any(d.severity == "error" for d in diagnostics)
        success = (rc == 0) and (not timed_out) and (not has_error_diag) and resolved_out.is_file()

        return ParseResult(
            success=success,
            input_path=str(resolved_in),
            output_path=str(resolved_out) if resolved_out.is_file() else None,
            return_code=rc,
            timed_out=timed_out,
            duration_ms=duration_ms,
            diagnostics=diagnostics,
            raw_stdout=stdout,
            raw_stderr=stderr,
            command=cmd,
        )

    def unparse_file(
        self,
        infoset_path: Path | str,
        *,
        schema_path: Path | str | None = None,
        parser_path: Path | str | None = None,
        root_element: str | None = None,
        output_path: Path | str | None = None,
        timeout_sec: int | None = None,
    ) -> UnparseResult:
        """Unparse an XML infoset file back to raw bytes using ``daffodil unparse``."""
        if not schema_path and not parser_path:
            raise ValueError("Provide either schema_path or parser_path to unparse_file().")

        resolved_in = Path(infoset_path).resolve()
        resolved_out = (
            Path(output_path).resolve()
            if output_path is not None
            else (self.build_dir / "_smoke" / f"{resolved_in.stem}.roundtrip")
        )
        resolved_out.parent.mkdir(parents=True, exist_ok=True)

        cmd: list[str] = [self.daffodil_bin, "unparse"]
        if parser_path:
            cmd.extend(["-P", str(Path(parser_path).resolve())])
        else:
            cmd.extend(["-s", str(Path(schema_path).resolve())])
            if root_element:
                cmd.extend(["-r", root_element])
        cmd.extend(["-o", str(resolved_out), str(resolved_in)])

        rc, stdout, stderr, timed_out, duration_ms = self._exec(cmd, timeout_sec)
        diagnostics = parse_diagnostics(f"{stdout}\n{stderr}")
        has_error_diag = any(d.severity == "error" for d in diagnostics)
        success = (rc == 0) and (not timed_out) and (not has_error_diag) and resolved_out.is_file()

        return UnparseResult(
            success=success,
            input_path=str(resolved_in),
            output_path=str(resolved_out) if resolved_out.is_file() else None,
            return_code=rc,
            timed_out=timed_out,
            duration_ms=duration_ms,
            diagnostics=diagnostics,
            raw_stdout=stdout,
            raw_stderr=stderr,
            command=cmd,
        )

    def smoke_test_samples(
        self,
        data_dirs: Sequence[Path | str],
        *,
        schema_path: Path | str | None = None,
        parser_path: Path | str | None = None,
        root_element: str | None = None,
        roundtrip: bool = False,
        extensions: Sequence[str] = (".bin", ".dat", ".txt"),
        max_files: int = 50,
        ignored_paths: Sequence[Path | str] | None = None,
    ) -> list[SampleSmokeResult]:
        """Parse (and optionally round-trip unparse) raw sample files in ``data_dirs``."""
        allowed = {ext.lower() for ext in extensions}
        ignored_resolved = {
            str(Path(p).expanduser().resolve()) for p in (ignored_paths or ())
        }
        smoke_dir = self.build_dir / "_smoke"
        smoke_dir.mkdir(parents=True, exist_ok=True)
        results: list[SampleSmokeResult] = []
        sample_files: list[Path] = []

        for raw_dir in data_dirs:
            root = Path(raw_dir).expanduser().resolve()
            if not root.is_dir():
                results.append(
                    SampleSmokeResult(
                        input_path=str(root),
                        parse_success=False,
                        error=f"Test data directory not found: {root}",
                    )
                )
                continue
            for candidate in sorted(root.rglob("*")):
                if len(sample_files) >= max_files:
                    break
                if candidate.is_file() and candidate.suffix.lower() in allowed:
                    if str(candidate.resolve()) in ignored_resolved:
                        continue
                    sample_files.append(candidate)

        for idx, sample_path in enumerate(sample_files, start=1):
            infoset_out = smoke_dir / f"{idx:03d}_{sample_path.name}.xml"
            size_bytes = sample_path.stat().st_size if sample_path.is_file() else None
            parse_res = self.parse_file(
                sample_path,
                schema_path=schema_path,
                parser_path=parser_path,
                root_element=root_element,
                output_path=infoset_out,
            )
            if not parse_res.success or not roundtrip or not parse_res.output_path:
                fail_offset: int | None = None
                hex_preview: str | None = None
                if not parse_res.success and sample_path.is_file():
                    fail_offset = _extract_failure_byte_offset(
                        parse_res.diagnostics,
                        f"{parse_res.raw_stdout}\n{parse_res.raw_stderr}",
                    )
                    size_bytes, hex_preview = _build_sample_hex_preview(
                        sample_path,
                        failure_byte_offset=fail_offset,
                    )
                results.append(
                    SampleSmokeResult(
                        input_path=str(sample_path),
                        parse_success=parse_res.success,
                        roundtrip_checked=False,
                        roundtrip_matched=None,
                        size_bytes=size_bytes,
                        failure_byte_offset=fail_offset,
                        hex_preview=hex_preview,
                        parse_result=parse_res,
                        error=None if parse_res.success else (
                            "; ".join(d.message for d in parse_res.diagnostics[:3])
                            or parse_res.raw_stderr.strip()[:300]
                            or f"parse exited with rc={parse_res.return_code}"
                        ),
                    )
                )
                continue

            rt_out = smoke_dir / f"{idx:03d}_{sample_path.name}.roundtrip"
            unparse_res = self.unparse_file(
                parse_res.output_path,
                schema_path=schema_path,
                parser_path=parser_path,
                root_element=root_element,
                output_path=rt_out,
            )
            matched = False
            err: str | None = None
            fail_offset = None
            hex_preview = None
            if unparse_res.success and unparse_res.output_path:
                orig_bytes = sample_path.read_bytes()
                rt_bytes = Path(unparse_res.output_path).read_bytes()
                size_bytes = len(orig_bytes)
                matched = orig_bytes == rt_bytes
                if not matched:
                    first_diff = next(
                        (i for i, (a, b) in enumerate(zip(orig_bytes, rt_bytes)) if a != b),
                        min(len(orig_bytes), len(rt_bytes)),
                    )
                    fail_offset = first_diff
                    orig_byte = (
                        f"0x{orig_bytes[first_diff]:02x}"
                        if first_diff < len(orig_bytes)
                        else "EOF"
                    )
                    rt_byte = (
                        f"0x{rt_bytes[first_diff]:02x}"
                        if first_diff < len(rt_bytes)
                        else "EOF"
                    )
                    err = (
                        f"Round-trip byte mismatch at offset {first_diff} (0x{first_diff:x}): "
                        f"input={orig_byte}, unparsed={rt_byte} "
                        f"(input={len(orig_bytes)} bytes, unparsed={len(rt_bytes)} bytes)"
                    )
                    _, hex_preview = _build_sample_hex_preview(
                        sample_path,
                        failure_byte_offset=fail_offset,
                    )
            else:
                fail_offset = _extract_failure_byte_offset(
                    unparse_res.diagnostics,
                    f"{unparse_res.raw_stdout}\n{unparse_res.raw_stderr}",
                )
                if sample_path.is_file():
                    size_bytes, hex_preview = _build_sample_hex_preview(
                        sample_path,
                        failure_byte_offset=fail_offset,
                    )
                err = (
                    "; ".join(d.message for d in unparse_res.diagnostics[:3])
                    or unparse_res.raw_stderr.strip()[:300]
                    or f"unparse exited with rc={unparse_res.return_code}"
                )

            results.append(
                SampleSmokeResult(
                    input_path=str(sample_path),
                    parse_success=True,
                    roundtrip_checked=True,
                    roundtrip_matched=matched,
                    size_bytes=size_bytes,
                    failure_byte_offset=fail_offset,
                    hex_preview=hex_preview,
                    parse_result=parse_res,
                    unparse_result=unparse_res,
                    error=err,
                )
            )

        return results
