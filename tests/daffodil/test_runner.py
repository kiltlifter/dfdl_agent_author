"""Unit tests for src/daffodil/runner.py (dfdl_agent_author).

Covers diagnostic classification, TDML stdout/stderr parsing, subprocess
timeout handling, build_dir/classpath isolation, and mocked ``daffodil`` CLI
invocations for ``save-parser``, ``test``, ``list_tests``, and
``compile_and_test``.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
from unittest.mock import MagicMock, patch

import pytest

from daffodil.runner import (
    DaffodilRunner,
    DiagnosticCategory,
    parse_diagnostics,
    parse_tdml_output,
)


# ---------------------------------------------------------------------------
# 1. Diagnostic parsing
# ---------------------------------------------------------------------------


class TestParseDiagnostics:
    def test_classifies_all_known_daffodil_categories(self) -> None:
        raw = "\n".join(
            [
                "[error] Schema Definition Error: Property lengthKind is not defined.",
                "[warning] Schema Definition Warning: Counterintuitive placement.",
                "[error] Parse Error: Unable to parse xs:int from 'abc'",
                "[error] Unparse Error: Value exceeds explicit length",
                "[error] Validation Error: cvc-pattern-valid: Value does not match",
                "Left over data. Consumed 32 bit(s) with at least 8 bit(s) remaining.",
                "org.apache.daffodil.tdml.TDMLException: Expected error did not occur.",
            ]
        )

        diags = parse_diagnostics(raw)
        categories = [d.category for d in diags]

        assert categories == [
            DiagnosticCategory.SCHEMA_DEFINITION_ERROR,
            DiagnosticCategory.SCHEMA_DEFINITION_WARNING,
            DiagnosticCategory.PARSE_ERROR,
            DiagnosticCategory.UNPARSE_ERROR,
            DiagnosticCategory.VALIDATION_ERROR,
            DiagnosticCategory.LEFT_OVER_DATA,
            DiagnosticCategory.TDML_ERROR,
        ]
        assert diags[0].severity == "error"
        assert diags[1].severity == "warning"
        assert "Property lengthKind is not defined." in diags[0].message
        assert diags[5].message.startswith("Left over data.")

    def test_ignores_blank_and_unmatched_lines(self) -> None:
        raw = "\n   \nCreating DFDL Test Suite for sample.tdml\n[Pass] ok_case\n"
        assert parse_diagnostics(raw) == []

    def test_case_insensitive_matching(self) -> None:
        raw = "schema definition error: missing initiator\nleft over data: 4 bytes"
        diags = parse_diagnostics(raw)
        assert len(diags) == 2
        assert diags[0].category == DiagnosticCategory.SCHEMA_DEFINITION_ERROR
        assert diags[1].category == DiagnosticCategory.LEFT_OVER_DATA


# ---------------------------------------------------------------------------
# 2. TDML output parsing
# ---------------------------------------------------------------------------


class TestParseTDMLOutput:
    def test_parses_mixed_statuses_details_and_totals(self) -> None:
        stdout = "\n".join(
            [
                "Creating DFDL Test Suite for suite.tdml",
                "[Pass] positive_valid_packet",
                "[Fail] negative_bad_checksum",
                "  TDMLException: Expected error containing 'Parse Error' did not occur.",
                "  Left over data. Consumed 16 bit(s) with 8 bit(s) remaining.",
                "[Not Found] typo_test_name",
                "[Skipped] pending_feature_test",
                "Total: 4, Pass: 1, Fail: 1, Not Found: 1",
            ]
        )

        cases, total, passed, failed, not_found = parse_tdml_output(stdout, "")

        assert (total, passed, failed, not_found) == (4, 1, 1, 1)
        assert [c.name for c in cases] == [
            "positive_valid_packet",
            "negative_bad_checksum",
            "typo_test_name",
            "pending_feature_test",
        ]
        assert [c.status for c in cases] == ["pass", "fail", "not_found", "skipped"]

        fail_case = cases[1]
        assert "TDMLException" in fail_case.details
        assert {d.category for d in fail_case.diagnostics} == {
            DiagnosticCategory.TDML_ERROR,
            DiagnosticCategory.LEFT_OVER_DATA,
        }

    def test_falls_back_to_case_counts_when_total_line_missing(self) -> None:
        stdout = "\n".join(
            [
                "[Pass] case_one",
                "[Fail] case_two",
                "  Parse Error: Unexpected EOF",
            ]
        )
        cases, total, passed, failed, not_found = parse_tdml_output(stdout, "")

        assert len(cases) == 2
        assert (total, passed, failed, not_found) == (2, 1, 1, 0)
        assert cases[1].diagnostics[0].category == DiagnosticCategory.PARSE_ERROR

    def test_empty_output_returns_zeros(self) -> None:
        cases, total, passed, failed, not_found = parse_tdml_output("", "")
        assert cases == []
        assert (total, passed, failed, not_found) == (0, 0, 0, 0)


# ---------------------------------------------------------------------------
# 3. Environment & build_dir isolation
# ---------------------------------------------------------------------------


class TestRunnerEnvironment:
    def test_creates_build_dir_and_configures_env(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        build_dir = tmp_path / "build" / "run_001"
        extra_cp = tmp_path / "lib"
        extra_cp.mkdir()
        monkeypatch.setenv("DAFFODIL_CLASSPATH", "/existing/cp")

        runner = DaffodilRunner(
            build_dir,
            classpath=[extra_cp],
            java_opts="-Xmx2g",
        )

        assert build_dir.is_dir()
        env = runner._build_env()
        cp_parts = env["DAFFODIL_CLASSPATH"].split(os.pathsep)
        assert cp_parts[0] == str(build_dir.resolve())
        assert cp_parts[1] == str(extra_cp.resolve())
        assert cp_parts[2] == "/existing/cp"
        assert env["DAFFODIL_JAVA_OPTS"] == "-Xmx2g"


# ---------------------------------------------------------------------------
# 4. Timeout handling
# ---------------------------------------------------------------------------


class TestTimeoutHandling:
    def test_save_parser_timeout_with_bytes_output(self, tmp_path: Path) -> None:
        schema = tmp_path / "fmt.dfdl.xsd"
        schema.write_text("<schema/>", encoding="utf-8")
        runner = DaffodilRunner(tmp_path / "build" / "t1", timeout_sec=5)

        exc = subprocess.TimeoutExpired(
            cmd=["daffodil", "save-parser"],
            timeout=5,
            output=b"partial stdout",
            stderr=b"Schema Definition Warning: slow compile",
        )
        with patch("daffodil.runner.subprocess.run", side_effect=exc):
            res = runner.save_parser(schema)

        assert res.success is False
        assert res.timed_out is True
        assert res.return_code == -1
        assert res.parser_path is None
        assert "partial stdout" in res.raw_stdout
        assert "Process timed out after 5s" in res.raw_stderr
        assert len(res.warnings) == 1

    def test_run_tdml_timeout_with_none_streams(self, tmp_path: Path) -> None:
        tdml = tmp_path / "suite.tdml"
        tdml.write_text("<tdml:testSuite/>", encoding="utf-8")
        runner = DaffodilRunner(tmp_path / "build" / "t2", timeout_sec=10)

        exc = subprocess.TimeoutExpired(
            cmd=["daffodil", "test"], timeout=3, output=None, stderr=None
        )
        with patch("daffodil.runner.subprocess.run", side_effect=exc):
            res = runner.run_tdml(tdml, timeout_sec=3)

        assert res.success is False
        assert res.timed_out is True
        assert res.return_code == -1
        assert "Process timed out after 3s" in res.raw_stderr


# ---------------------------------------------------------------------------
# 5. Mocked daffodil save-parser runs
# ---------------------------------------------------------------------------


class TestSaveParser:
    def test_save_parser_success_and_command_args(self, tmp_path: Path) -> None:
        build_dir = tmp_path / "build" / "compile_ok"
        schema = tmp_path / "packet.dfdl.xsd"
        schema.write_text("<schema/>", encoding="utf-8")
        runner = DaffodilRunner(
            build_dir,
            daffodil_bin="/opt/daffodil/bin/daffodil",
            default_tunables={"maxValidYear": "9999"},
        )

        def fake_run(cmd: list[str], **kwargs: object) -> MagicMock:
            # Simulate Daffodil writing the compiled parser binary to build_dir
            Path(cmd[-1]).write_bytes(b"DAFFODIL_BIN")
            assert kwargs["cwd"] == str(build_dir.resolve())
            return MagicMock(returncode=0, stdout="", stderr="")

        with patch("daffodil.runner.subprocess.run", side_effect=fake_run) as mock_run:
            res = runner.save_parser(
                schema,
                root_element="Packet",
                output_name="packet_parser.bin",
                tunables={"allowBigIntegerBits": "true"},
            )

        assert res.success is True
        assert res.return_code == 0
        assert res.parser_path == str((build_dir / "packet_parser.bin").resolve())
        assert res.sde_errors == []

        invoked_cmd = mock_run.call_args.args[0]
        assert invoked_cmd[:4] == [
            "/opt/daffodil/bin/daffodil",
            "save-parser",
            "-s",
            str(schema.resolve()),
        ]
        assert "-r" in invoked_cmd and "Packet" in invoked_cmd
        assert "escalateWarningsToErrors=true" in invoked_cmd
        assert "allowBigIntegerBits=true" in invoked_cmd
        assert "maxValidYear=9999" in invoked_cmd

    def test_save_parser_sde_failure(self, tmp_path: Path) -> None:
        schema = tmp_path / "broken.dfdl.xsd"
        schema.write_text("<schema/>", encoding="utf-8")
        runner = DaffodilRunner(tmp_path / "build" / "compile_fail")

        mock_proc = MagicMock(
            returncode=1,
            stdout="",
            stderr="[error] Schema Definition Error: Invalid dfdl:representation='foo'\n",
        )
        with patch("daffodil.runner.subprocess.run", return_value=mock_proc):
            res = runner.save_parser(schema, escalate_warnings=False)

        assert res.success is False
        assert res.parser_path is None
        assert len(res.sde_errors) == 1
        assert "Invalid dfdl:representation='foo'" in res.sde_errors[0].message
        assert "escalateWarningsToErrors=true" not in res.command

    def test_save_parser_fails_if_binary_not_created_despite_rc_zero(
        self, tmp_path: Path
    ) -> None:
        schema = tmp_path / "ghost.dfdl.xsd"
        schema.write_text("<schema/>", encoding="utf-8")
        runner = DaffodilRunner(tmp_path / "build" / "ghost")

        mock_proc = MagicMock(returncode=0, stdout="", stderr="")
        with patch("daffodil.runner.subprocess.run", return_value=mock_proc):
            res = runner.save_parser(schema)

        assert res.success is False
        assert res.parser_path is None


# ---------------------------------------------------------------------------
# 6. Mocked daffodil test & list_tests runs
# ---------------------------------------------------------------------------


class TestRunTDMLAndListTests:
    def test_run_tdml_pass_and_flags(self, tmp_path: Path) -> None:
        tdml = tmp_path / "suite.tdml"
        tdml.write_text("<tdml:testSuite/>", encoding="utf-8")
        runner = DaffodilRunner(tmp_path / "build" / "tdml_ok")

        stdout = "\n".join(
            [
                "Creating DFDL Test Suite for suite.tdml",
                "[Pass] pos_case_1",
                "[Pass] neg_case_1",
                "Total: 2, Pass: 2, Fail: 0, Not Found: 0",
            ]
        )
        mock_proc = MagicMock(returncode=0, stdout=stdout, stderr="")

        with patch("daffodil.runner.subprocess.run", return_value=mock_proc) as mock_run:
            res = runner.run_tdml(
                tdml,
                test_names=["pos_case_1", "neg_case_1"],
                info_level=2,
                regex=True,
                implementation="daffodilC",
            )

        assert res.success is True
        assert (res.total, res.passed, res.failed, res.not_found) == (2, 2, 0, 0)
        assert res.failed_case_names == []
        assert res.trace_tail is None

        cmd = mock_run.call_args.args[0]
        assert cmd.count("-i") == 2
        assert "-r" in cmd
        assert "-I" in cmd and "daffodilC" in cmd
        assert cmd[-2:] == ["pos_case_1", "neg_case_1"]

    def test_run_tdml_trace_truncates_to_tail_lines(self, tmp_path: Path) -> None:
        tdml = tmp_path / "suite.tdml"
        tdml.write_text("<tdml:testSuite/>", encoding="utf-8")
        runner = DaffodilRunner(tmp_path / "build" / "trace_run")

        trace_lines = [f"trace line {i}" for i in range(1, 51)]
        stdout = "\n".join(
            [
                *trace_lines,
                "[Fail] bad_case",
                "  Parse Error: Delimiter not found",
                "Total: 1, Pass: 0, Fail: 1, Not Found: 0",
            ]
        )
        mock_proc = MagicMock(returncode=1, stdout=stdout, stderr="")

        with patch("daffodil.runner.subprocess.run", return_value=mock_proc) as mock_run:
            res = runner.run_tdml(
                tdml, test_names=["bad_case"], info_level=1, trace=True, trace_tail_lines=5
            )

        assert res.success is False
        assert "-t" in mock_run.call_args.args[0]
        assert res.failed_case_names == ["bad_case"]
        assert len(res.parse_errors) == 1
        assert res.trace_tail is not None
        assert len(res.trace_tail.splitlines()) == 5
        assert "Total: 1, Pass: 0, Fail: 1, Not Found: 0" in res.trace_tail

    def test_list_tests_parses_names_and_raises_on_failure(self, tmp_path: Path) -> None:
        tdml = tmp_path / "suite.tdml"
        tdml.write_text("<tdml:testSuite/>", encoding="utf-8")
        runner = DaffodilRunner(tmp_path / "build" / "list_run")

        ok_proc = MagicMock(
            returncode=0,
            stdout=(
                "Creating DFDL Test Suite for suite.tdml\n"
                "pos_header  Valid header test\n"
                "neg_truncated\n"
            ),
            stderr="",
        )
        with patch("daffodil.runner.subprocess.run", return_value=ok_proc):
            assert runner.list_tests(tdml) == ["pos_header", "neg_truncated"]

        err_proc = MagicMock(returncode=1, stdout="", stderr="File not found")
        with patch("daffodil.runner.subprocess.run", return_value=err_proc):
            with pytest.raises(RuntimeError, match="Failed to list tests"):
                runner.list_tests(tdml)


# ---------------------------------------------------------------------------
# 7. compile_and_test orchestration & summary rendering
# ---------------------------------------------------------------------------


class TestCompileAndTest:
    def test_fast_fails_on_compile_error_without_running_tdml(
        self, tmp_path: Path
    ) -> None:
        schema = tmp_path / "bad.dfdl.xsd"
        tdml = tmp_path / "suite.tdml"
        schema.write_text("<schema/>", encoding="utf-8")
        tdml.write_text("<tdml:testSuite/>", encoding="utf-8")
        runner = DaffodilRunner(tmp_path / "build" / "fast_fail")

        compile_fail = MagicMock(
            returncode=1,
            stdout="",
            stderr="Schema Definition Error: Unknown type xs:bogus\n",
        )
        with patch("daffodil.runner.subprocess.run", return_value=compile_fail) as mock_run:
            report = runner.compile_and_test(schema, tdml, auto_trace_first_failure=True)

        assert mock_run.call_count == 1
        assert report.overall_success is False
        assert report.compile_result is not None and not report.compile_result.success
        assert report.test_result is None
        assert report.focused_trace is None
        summary = report.to_agent_summary()
        assert "overall_success=False" in summary
        assert "[SDE] Unknown type xs:bogus" in summary

    def test_auto_trace_runs_on_first_failed_case(self, tmp_path: Path) -> None:
        build_dir = tmp_path / "build" / "trace_flow"
        schema = tmp_path / "ok.dfdl.xsd"
        tdml = tmp_path / "suite.tdml"
        schema.write_text("<schema/>", encoding="utf-8")
        tdml.write_text("<tdml:testSuite/>", encoding="utf-8")
        runner = DaffodilRunner(build_dir)

        calls: list[list[str]] = []

        def fake_run(cmd: list[str], **kwargs: object) -> MagicMock:
            calls.append(cmd)
            if cmd[1] == "save-parser":
                Path(cmd[-1]).write_bytes(b"BIN")
                return MagicMock(returncode=0, stdout="", stderr="")
            if "-t" not in cmd:
                return MagicMock(
                    returncode=1,
                    stdout=(
                        "[Pass] pos_ok\n"
                        "[Fail] neg_fail_first\n"
                        "  Parse Error: Expected delimiter ','\n"
                        "[Fail] neg_fail_second\n"
                        "Total: 3, Pass: 1, Fail: 2, Not Found: 0\n"
                    ),
                    stderr="",
                )
            return MagicMock(
                returncode=1,
                stdout=(
                    "parser: BitOrder\n"
                    "parser: Sequence\n"
                    "[Fail] neg_fail_first\n"
                    "Total: 1, Pass: 0, Fail: 1, Not Found: 0\n"
                ),
                stderr="",
            )

        with patch("daffodil.runner.subprocess.run", side_effect=fake_run):
            report = runner.compile_and_test(
                schema,
                tdml,
                auto_trace_first_failure=True,
                trace_tail_lines=3,
            )

        assert len(calls) == 3
        assert calls[2][-1] == "neg_fail_first"
        assert "-t" in calls[2]
        assert report.overall_success is False
        assert report.test_result is not None and report.test_result.failed == 2
        assert report.focused_trace is not None
        assert report.focused_trace.trace_tail is not None
        assert "focused_trace_tail:" in report.to_agent_summary()


# ---------------------------------------------------------------------------
# 8. parse_file, unparse_file, and CLI flag regression checks (-P, -V daffodil)
# ---------------------------------------------------------------------------


class TestParseFile:
    def test_uses_uppercase_P_and_daffodil_validator(self, tmp_path: Path) -> None:
        build_dir = tmp_path / "build" / "parse_p"
        parser_bin = build_dir / "schema.dfdl.bin"
        parser_bin.parent.mkdir(parents=True)
        parser_bin.write_bytes(b"BIN")
        sample = tmp_path / "sample.bin"
        sample.write_bytes(b"\x00\x01\x02\x03")

        runner = DaffodilRunner(build_dir, daffodil_bin="/opt/daffodil/bin/daffodil")

        def fake_run(cmd: list[str], **kwargs: object) -> MagicMock:
            out_path = Path(cmd[cmd.index("-o") + 1])
            out_path.write_text("<root/>", encoding="utf-8")
            return MagicMock(returncode=0, stdout="", stderr="")

        with patch("daffodil.runner.subprocess.run", side_effect=fake_run) as mock_run:
            res = runner.parse_file(sample, parser_path=parser_bin, validate=True)

        assert res.success is True
        cmd = mock_run.call_args.args[0]
        assert cmd[0] == "/opt/daffodil/bin/daffodil"
        assert cmd[1] == "parse"
        assert "-P" in cmd and cmd[cmd.index("-P") + 1] == str(parser_bin.resolve())
        assert "-p" not in cmd
        assert "-V" in cmd and cmd[cmd.index("-V") + 1] == "daffodil"
        assert "full" not in cmd
        assert cmd[-1] == str(sample.resolve())

    def test_schema_mode_and_validate_false(self, tmp_path: Path) -> None:
        schema = tmp_path / "fmt.dfdl.xsd"
        schema.write_text("<schema/>", encoding="utf-8")
        sample = tmp_path / "sample.txt"
        sample.write_text("hello", encoding="utf-8")
        runner = DaffodilRunner(tmp_path / "build" / "parse_s")

        def fake_run(cmd: list[str], **kwargs: object) -> MagicMock:
            Path(cmd[cmd.index("-o") + 1]).write_text("<root>hello</root>", encoding="utf-8")
            return MagicMock(returncode=0, stdout="", stderr="")

        with patch("daffodil.runner.subprocess.run", side_effect=fake_run) as mock_run:
            res = runner.parse_file(
                sample,
                schema_path=schema,
                root_element="Root",
                validate=False,
            )

        assert res.success is True
        cmd = mock_run.call_args.args[0]
        assert "-s" in cmd and cmd[cmd.index("-s") + 1] == str(schema.resolve())
        assert "-r" in cmd and cmd[cmd.index("-r") + 1] == "Root"
        assert "-P" not in cmd
        assert "-V" not in cmd

    def test_requires_schema_or_parser(self, tmp_path: Path) -> None:
        sample = tmp_path / "sample.bin"
        sample.write_bytes(b"1234")
        runner = DaffodilRunner(tmp_path / "build" / "parse_err")
        with pytest.raises(ValueError, match="schema_path or parser_path"):
            runner.parse_file(sample)

    def test_error_diagnostic_marks_parse_failed_even_with_rc_zero(
        self, tmp_path: Path
    ) -> None:
        schema = tmp_path / "fmt.dfdl.xsd"
        schema.write_text("<schema/>", encoding="utf-8")
        sample = tmp_path / "bad.bin"
        sample.write_bytes(b"\xff")
        runner = DaffodilRunner(tmp_path / "build" / "parse_diag_fail")

        def fake_run(cmd: list[str], **kwargs: object) -> MagicMock:
            Path(cmd[cmd.index("-o") + 1]).write_text("<root/>", encoding="utf-8")
            return MagicMock(
                returncode=0,
                stdout="",
                stderr="[error] Validation Error: value out of range\n",
            )

        with patch("daffodil.runner.subprocess.run", side_effect=fake_run):
            res = runner.parse_file(sample, schema_path=schema)

        assert res.success is False
        assert res.diagnostics[0].category == DiagnosticCategory.VALIDATION_ERROR

    def test_parse_timeout(self, tmp_path: Path) -> None:
        schema = tmp_path / "fmt.dfdl.xsd"
        schema.write_text("<schema/>", encoding="utf-8")
        sample = tmp_path / "slow.bin"
        sample.write_bytes(b"data")
        runner = DaffodilRunner(tmp_path / "build" / "parse_to", timeout_sec=2)

        exc = subprocess.TimeoutExpired(cmd=["daffodil", "parse"], timeout=2)
        with patch("daffodil.runner.subprocess.run", side_effect=exc):
            res = runner.parse_file(sample, schema_path=schema)

        assert res.success is False
        assert res.timed_out is True
        assert res.return_code == -1


class TestUnparseFile:
    def test_uses_uppercase_P_flag(self, tmp_path: Path) -> None:
        build_dir = tmp_path / "build" / "unparse_p"
        parser_bin = build_dir / "schema.dfdl.bin"
        parser_bin.parent.mkdir(parents=True)
        parser_bin.write_bytes(b"BIN")
        infoset = tmp_path / "out.xml"
        infoset.write_text("<root>ok</root>", encoding="utf-8")

        runner = DaffodilRunner(build_dir, daffodil_bin="/opt/daffodil/bin/daffodil")

        def fake_run(cmd: list[str], **kwargs: object) -> MagicMock:
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"ok")
            return MagicMock(returncode=0, stdout="", stderr="")

        with patch("daffodil.runner.subprocess.run", side_effect=fake_run) as mock_run:
            res = runner.unparse_file(infoset, parser_path=parser_bin)

        assert res.success is True
        cmd = mock_run.call_args.args[0]
        assert cmd[1] == "unparse"
        assert "-P" in cmd and cmd[cmd.index("-P") + 1] == str(parser_bin.resolve())
        assert "-p" not in cmd
        assert cmd[-1] == str(infoset.resolve())

    def test_schema_mode_and_missing_arg_error(self, tmp_path: Path) -> None:
        schema = tmp_path / "fmt.dfdl.xsd"
        schema.write_text("<schema/>", encoding="utf-8")
        infoset = tmp_path / "out.xml"
        infoset.write_text("<root/>", encoding="utf-8")
        runner = DaffodilRunner(tmp_path / "build" / "unparse_s")

        with pytest.raises(ValueError, match="schema_path or parser_path"):
            runner.unparse_file(infoset)

        def fake_run(cmd: list[str], **kwargs: object) -> MagicMock:
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"")
            return MagicMock(returncode=0, stdout="", stderr="")

        with patch("daffodil.runner.subprocess.run", side_effect=fake_run) as mock_run:
            res = runner.unparse_file(infoset, schema_path=schema, root_element="Root")

        assert res.success is True
        cmd = mock_run.call_args.args[0]
        assert "-s" in cmd and "-r" in cmd and "Root" in cmd


# ---------------------------------------------------------------------------
# 9. smoke_test_samples end-to-end verification
# ---------------------------------------------------------------------------


class TestSmokeTestSamples:
    def test_roundtrip_match_mismatch_and_cli_flags(self, tmp_path: Path) -> None:
        build_dir = tmp_path / "build" / "smoke"
        parser_bin = build_dir / "schema.dfdl.bin"
        parser_bin.parent.mkdir(parents=True)
        parser_bin.write_bytes(b"BIN")

        samples = tmp_path / "samples"
        samples.mkdir()
        (samples / "a_good.bin").write_bytes(b"\x00\x04good")
        (samples / "b_mismatch.dat").write_bytes(b"\x00\x04orig")
        (samples / "ignored.jpg").write_bytes(b"JPEG")

        runner = DaffodilRunner(build_dir, daffodil_bin="/opt/daffodil/bin/daffodil")
        recorded_cmds: list[list[str]] = []

        def fake_run(cmd: list[str], **kwargs: object) -> MagicMock:
            recorded_cmds.append(cmd)
            out_path = Path(cmd[cmd.index("-o") + 1])
            in_path = Path(cmd[-1])
            if cmd[1] == "parse":
                out_path.write_text(f"<root>{in_path.name}</root>", encoding="utf-8")
            elif cmd[1] == "unparse":
                if "a_good.bin" in in_path.name:
                    out_path.write_bytes(b"\x00\x04good")
                else:
                    out_path.write_bytes(b"\x00\x04DIFF")
            return MagicMock(returncode=0, stdout="", stderr="")

        with patch("daffodil.runner.subprocess.run", side_effect=fake_run):
            results = runner.smoke_test_samples(
                [samples],
                parser_path=parser_bin,
                roundtrip=True,
            )

        assert len(results) == 2  # ignored.jpg skipped
        by_name = {Path(r.input_path).name: r for r in results}
        assert by_name["a_good.bin"].parse_success is True
        assert by_name["a_good.bin"].roundtrip_checked is True
        assert by_name["a_good.bin"].roundtrip_matched is True
        assert by_name["a_good.bin"].error is None

        assert by_name["b_mismatch.dat"].parse_success is True
        assert by_name["b_mismatch.dat"].roundtrip_matched is False
        assert by_name["b_mismatch.dat"].error and "byte mismatch" in by_name["b_mismatch.dat"].error.lower()

        # Verify CLI flags across every parse & unparse call
        assert len(recorded_cmds) == 4
        for cmd in recorded_cmds:
            assert "-P" in cmd
            assert "-p" not in cmd
            if cmd[1] == "parse":
                assert cmd[cmd.index("-V") + 1] == "daffodil"
                assert "full" not in cmd

    def test_missing_dir_and_max_files_cap(self, tmp_path: Path) -> None:
        samples = tmp_path / "many"
        samples.mkdir()
        for i in range(4):
            (samples / f"s{i}.txt").write_text(f"row{i}", encoding="utf-8")
        schema = tmp_path / "fmt.dfdl.xsd"
        schema.write_text("<schema/>", encoding="utf-8")
        runner = DaffodilRunner(tmp_path / "build" / "smoke_cap")

        def fake_run(cmd: list[str], **kwargs: object) -> MagicMock:
            Path(cmd[cmd.index("-o") + 1]).write_text("<r/>", encoding="utf-8")
            return MagicMock(returncode=0, stdout="", stderr="")

        with patch("daffodil.runner.subprocess.run", side_effect=fake_run):
            results = runner.smoke_test_samples(
                [tmp_path / "nonexistent", samples],
                schema_path=schema,
                max_files=2,
            )

        assert len(results) == 3  # 1 missing-dir error + 2 capped samples
        assert results[0].parse_success is False
        assert "not found" in (results[0].error or "").lower()
        assert results[1].parse_success is True
        assert results[2].parse_success is True

    def test_hex_preview_failure_offset_and_ignored_paths(self, tmp_path: Path) -> None:
        samples = tmp_path / "captures"
        samples.mkdir()
        # 96-byte sample where parse fails at BytePos1b=81 (0-based byte 80 = 0x50)
        bad_bytes = bytes(range(64)) + (b"\xaa" * 16) + b"\xde\xad\xbe\xef" + (b"\x00" * 12)
        bad_file = samples / "bad_capture.bin"
        bad_file.write_bytes(bad_bytes)
        ignored_file = samples / "quarantined.bin"
        ignored_file.write_bytes(b"\xff\xff\xff\xff")

        schema = tmp_path / "fmt.dfdl.xsd"
        schema.write_text("<schema/>", encoding="utf-8")
        runner = DaffodilRunner(tmp_path / "build" / "smoke_hex")

        def fake_run(cmd: list[str], **kwargs: object) -> MagicMock:
            return MagicMock(
                returncode=1,
                stdout="",
                stderr="[error] Parse Error: Left over data at BytePos1b=81",
            )

        with patch("daffodil.runner.subprocess.run", side_effect=fake_run):
            results = runner.smoke_test_samples(
                [samples],
                schema_path=schema,
                ignored_paths=[ignored_file],
            )

        assert len(results) == 1
        res = results[0]
        assert Path(res.input_path).name == "bad_capture.bin"
        assert res.parse_success is False
        assert res.size_bytes == len(bad_bytes)
        assert res.failure_byte_offset == 80
        assert res.hex_preview is not None
        assert "Header bytes 0..63" in res.hex_preview
        assert "Around failure offset 0x50 (byte 80)" in res.hex_preview
        assert "de ad be ef" in res.hex_preview