"""Offline evaluation harness & LangSmith experiment runner for dfdl_agent_author.

Runs the LangGraph Build -> Test -> Review workflow in an isolated ephemeral
``build/<eval_run_id>/<task_id>/`` directory per held-out benchmark task, then
scores the generated ``.dfdl.xsd`` against the hidden oracle ``.tdml`` using
``DaffodilRunner``. Supports both local JSON reports and LangSmith datasets /
experiments via ``sync_tasks_to_langsmith_dataset`` and ``run_langsmith_eval``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import shutil
import time
from typing import Any, Callable, Sequence

from pydantic import BaseModel, Field

from agent.config import build_run_config, configure_environment
from agent.graph import make_initial_state
from daffodil.runner import DaffodilRunner
from evals.dataset_builder import (
    EvalTask,
    build_eval_dataset,
    materialize_oracle_tdml,
)


# ---------------------------------------------------------------------------
# Evaluation Result Models
# ---------------------------------------------------------------------------


class EvalTaskScore(BaseModel):
    """Deterministic artifact + trajectory scorecard for a single EvalTask."""

    task_id: str
    suite_id: str
    build_dir: str
    schema_generated: bool
    zero_warning_compile: bool
    positive_passed: int = 0
    positive_total: int = 0
    positive_parse_rate: float = 0.0
    negative_passed: int = 0
    negative_total: int = 0
    negative_rejection_rate: float | None = None
    roundtrip_passed: int = 0
    roundtrip_total: int = 0
    roundtrip_rate: float | None = None
    iterations_used: int = 0
    agent_status: str = "unknown"
    duration_ms: int = 0
    failed_oracle_cases: list[str] = Field(default_factory=list)
    error: str | None = None

    @property
    def fully_passed(self) -> bool:
        neg_ok = self.negative_rejection_rate in (None, 1.0)
        return (
            self.schema_generated
            and self.zero_warning_compile
            and self.positive_parse_rate == 1.0
            and neg_ok
        )


class EvalSuiteReport(BaseModel):
    """Aggregate benchmark report across all evaluated held-out tasks."""

    run_id: str
    eval_root_dir: str
    tasks_evaluated: int
    tasks_fully_passed: int
    avg_positive_parse_rate: float
    avg_negative_rejection_rate: float | None
    avg_roundtrip_rate: float | None
    zero_warning_rate: float
    avg_iterations: float
    total_duration_ms: int
    task_scores: list[EvalTaskScore] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Deterministic Oracle Scoring
# ---------------------------------------------------------------------------


def score_task_artifacts(
    task: EvalTask,
    build_dir: Path | str,
    *,
    schema_filename: str = "schema.dfdl.xsd",
    iterations_used: int = 0,
    agent_status: str = "unknown",
    duration_ms: int = 0,
    daffodil_bin: str = "daffodil",
    classpath: Sequence[Path | str] | None = None,
    timeout_sec: int = 60,
    runner_factory: Callable[..., DaffodilRunner] = DaffodilRunner,
) -> EvalTaskScore:
    """Grade an agent's generated ``.dfdl.xsd`` against the hidden held-out TDML oracle."""
    bdir = Path(build_dir).resolve()
    schema_path = bdir / schema_filename

    pos_total = len(task.heldout_positive_cases)
    neg_total = len(task.heldout_negative_cases)
    rt_total = len(task.roundtrip_cases)

    if not schema_path.is_file():
        return EvalTaskScore(
            task_id=task.task_id,
            suite_id=task.suite_id,
            build_dir=str(bdir),
            schema_generated=False,
            zero_warning_compile=False,
            positive_total=pos_total,
            negative_total=neg_total,
            negative_rejection_rate=0.0 if neg_total > 0 else None,
            roundtrip_total=rt_total,
            roundtrip_rate=0.0 if rt_total > 0 else None,
            iterations_used=iterations_used,
            agent_status=agent_status,
            duration_ms=duration_ms,
            failed_oracle_cases=list(task.all_oracle_cases),
            error=f"Schema file not generated: {schema_path}",
        )

    runner = runner_factory(
        bdir,
        daffodil_bin=daffodil_bin,
        classpath=classpath,
        timeout_sec=timeout_sec,
    )

    compile_res = runner.save_parser(
        schema_path,
        root_element=task.root_element,
        escalate_warnings=True,
    )
    zero_warn = compile_res.success and len(compile_res.warnings) == 0

    oracle_tdml_path = bdir / "_oracle_eval.tdml"
    materialize_oracle_tdml(task, schema_path, oracle_tdml_path)

    test_res = runner.run_tdml(
        oracle_tdml_path,
        test_names=task.all_oracle_cases or None,
        info_level=2,
    )
    status_by_case = {c.name: c.status for c in test_res.cases}

    pos_passed = sum(
        1 for name in task.heldout_positive_cases if status_by_case.get(name) == "pass"
    )
    neg_passed = sum(
        1 for name in task.heldout_negative_cases if status_by_case.get(name) == "pass"
    )
    rt_passed = sum(
        1 for name in task.roundtrip_cases if status_by_case.get(name) == "pass"
    )

    failed_cases = [
        name for name in task.all_oracle_cases if status_by_case.get(name) != "pass"
    ]

    return EvalTaskScore(
        task_id=task.task_id,
        suite_id=task.suite_id,
        build_dir=str(bdir),
        schema_generated=True,
        zero_warning_compile=zero_warn,
        positive_passed=pos_passed,
        positive_total=pos_total,
        positive_parse_rate=(pos_passed / pos_total) if pos_total > 0 else 0.0,
        negative_passed=neg_passed,
        negative_total=neg_total,
        negative_rejection_rate=(neg_passed / neg_total) if neg_total > 0 else None,
        roundtrip_passed=rt_passed,
        roundtrip_total=rt_total,
        roundtrip_rate=(rt_passed / rt_total) if rt_total > 0 else None,
        iterations_used=iterations_used,
        agent_status=agent_status,
        duration_ms=duration_ms,
        failed_oracle_cases=failed_cases,
    )


# ---------------------------------------------------------------------------
# Local Suite Runner (Isolated Ephemeral build/<eval_run_id>/<task_id>/)
# ---------------------------------------------------------------------------


def _mean(values: Sequence[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def run_eval_suite(
    tasks: Sequence[EvalTask],
    *,
    graph: Any,
    build_root: Path | str = Path("build"),
    run_id: str | None = None,
    max_iterations: int = 5,
    schema_filename: str = "schema.dfdl.xsd",
    daffodil_bin: str = "daffodil",
    classpath: Sequence[Path | str] | None = None,
    timeout_sec: int = 60,
    keep_passed_builds: bool = False,
    env_file: Path | str | None = Path(".env"),
    runner_factory: Callable[..., DaffodilRunner] = DaffodilRunner,
) -> EvalSuiteReport:
    """Execute the LangGraph pipeline across ``tasks`` with per-task ``build_dir`` resets."""
    configure_environment(env_file=env_file)

    resolved_run_id = run_id or datetime.now(timezone.utc).strftime("eval_%Y%m%d_%H%M%S")
    eval_root = Path(build_root).resolve() / resolved_run_id
    eval_root.mkdir(parents=True, exist_ok=True)

    scores: list[EvalTaskScore] = []
    suite_start = time.perf_counter()

    for task in tasks:
        task_build_dir = eval_root / task.task_id
        if task_build_dir.exists():
            shutil.rmtree(task_build_dir)
        task_build_dir.mkdir(parents=True, exist_ok=True)

        init_state = make_initial_state(
            spec_text=task.spec_prompt,
            sample_inputs=task.visible_sample_inputs,
            root_element=task.root_element,
            build_dir=task_build_dir,
            schema_filename=schema_filename,
            max_iterations=max_iterations,
            allow_budget_hitl=False,
            allow_sample_conflict_hitl=False,
        )

        t0 = time.perf_counter()
        agent_status = "failed"
        iterations_used = 0
        run_error: str | None = None

        run_cfg = build_run_config(
            thread_id=f"{resolved_run_id}:{task.task_id}",
            run_name=f"eval:{task.task_id}",
            tags=["eval", task.spec_section],
            metadata={
                "eval_run_id": resolved_run_id,
                "task_id": task.task_id,
                "suite_id": task.suite_id,
            },
        )

        try:
            final_state = graph.invoke(init_state, config=run_cfg)
            agent_status = str(final_state.get("status", "unknown"))
            iterations_used = int(final_state.get("iteration", 0))
        except Exception as exc:  # noqa: BLE001 - capture agent exceptions per datapoint
            run_error = f"{type(exc).__name__}: {exc}"

        duration_ms = int((time.perf_counter() - t0) * 1000)

        score = score_task_artifacts(
            task,
            task_build_dir,
            schema_filename=schema_filename,
            iterations_used=iterations_used,
            agent_status=agent_status,
            duration_ms=duration_ms,
            daffodil_bin=daffodil_bin,
            classpath=classpath,
            timeout_sec=timeout_sec,
            runner_factory=runner_factory,
        )
        if run_error:
            score.error = f"{run_error} | {score.error}" if score.error else run_error

        scores.append(score)

        # Clean up passing ephemeral dirs unless explicitly retained; keep failures for debugging
        if score.fully_passed and not keep_passed_builds:
            shutil.rmtree(task_build_dir, ignore_errors=True)

    total_duration_ms = int((time.perf_counter() - suite_start) * 1000)
    neg_rates = [s.negative_rejection_rate for s in scores if s.negative_rejection_rate is not None]
    rt_rates = [s.roundtrip_rate for s in scores if s.roundtrip_rate is not None]

    report = EvalSuiteReport(
        run_id=resolved_run_id,
        eval_root_dir=str(eval_root),
        tasks_evaluated=len(scores),
        tasks_fully_passed=sum(1 for s in scores if s.fully_passed),
        avg_positive_parse_rate=_mean([s.positive_parse_rate for s in scores]),
        avg_negative_rejection_rate=_mean(neg_rates) if neg_rates else None,
        avg_roundtrip_rate=_mean(rt_rates) if rt_rates else None,
        zero_warning_rate=_mean([1.0 if s.zero_warning_compile else 0.0 for s in scores]),
        avg_iterations=_mean([float(s.iterations_used) for s in scores]),
        total_duration_ms=total_duration_ms,
        task_scores=scores,
    )

    report_path = eval_root / "eval_report.json"
    report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def run_eval_from_heldout_jsonl(
    heldout_jsonl: Path | str,
    *,
    graph: Any,
    limit: int | None = 20,
    require_negatives: bool = False,
    build_root: Path | str = Path("build"),
    run_id: str | None = None,
    max_iterations: int = 5,
    daffodil_bin: str = "daffodil",
    keep_passed_builds: bool = False,
    env_file: Path | str | None = Path(".env"),
) -> EvalSuiteReport:
    """Convenience wrapper: build tasks from ``eval_heldout.jsonl`` and run the suite."""
    tasks = build_eval_dataset(
        heldout_jsonl,
        limit=limit,
        require_negatives=require_negatives,
    )
    return run_eval_suite(
        tasks,
        graph=graph,
        build_root=build_root,
        run_id=run_id,
        max_iterations=max_iterations,
        daffodil_bin=daffodil_bin,
        keep_passed_builds=keep_passed_builds,
        env_file=env_file,
    )


# ---------------------------------------------------------------------------
# LangSmith Platform Dataset & Experiment Integration
# ---------------------------------------------------------------------------


def sync_tasks_to_langsmith_dataset(
    tasks: Sequence[EvalTask],
    dataset_name: str = "dfdl-agent-author-heldout",
    *,
    env_file: Path | str | None = Path(".env"),
    client: Any | None = None,
) -> str:
    """Idempotently upload ``EvalTask`` benchmarks to a LangSmith dataset."""
    configure_environment(env_file=env_file)
    if client is None:
        from langsmith import Client

        client = Client()

    if client.has_dataset(dataset_name=dataset_name):
        dataset = client.read_dataset(dataset_name=dataset_name)
    else:
        dataset = client.create_dataset(
            dataset_name=dataset_name,
            description="Held-out Apache Daffodil TDML benchmark tasks for dfdl_agent_author.",
        )

    existing_ids = {
        (ex.inputs or {}).get("task_id")
        for ex in client.list_examples(dataset_id=dataset.id)
    }

    for task in tasks:
        if task.task_id in existing_ids:
            continue
        client.create_example(
            inputs={"task_id": task.task_id, "task": task.model_dump(mode="json")},
            outputs={
                "heldout_positive_cases": task.heldout_positive_cases,
                "heldout_negative_cases": task.heldout_negative_cases,
                "roundtrip_cases": task.roundtrip_cases,
            },
            dataset_id=dataset.id,
        )

    return str(dataset.id)


def run_langsmith_eval(
    dataset_name: str,
    *,
    graph: Any,
    experiment_prefix: str = "dfdl-agent-author",
    build_root: Path | str = Path("build"),
    max_iterations: int = 5,
    schema_filename: str = "schema.dfdl.xsd",
    daffodil_bin: str = "daffodil",
    keep_passed_builds: bool = False,
    env_file: Path | str | None = Path(".env"),
    max_concurrency: int = 1,
    runner_factory: Callable[..., DaffodilRunner] = DaffodilRunner,
) -> Any:
    """Run a LangSmith ``evaluate()`` experiment backed by deterministic Daffodil scoring."""
    configure_environment(env_file=env_file, enable_tracing=True)
    from langsmith.evaluation import evaluate

    run_id = datetime.now(timezone.utc).strftime("ls_eval_%Y%m%d_%H%M%S")
    eval_root = Path(build_root).resolve() / run_id
    eval_root.mkdir(parents=True, exist_ok=True)

    def target(inputs: dict[str, Any]) -> dict[str, Any]:
        task = EvalTask.model_validate(inputs["task"])
        task_build_dir = eval_root / task.task_id
        if task_build_dir.exists():
            shutil.rmtree(task_build_dir)
        task_build_dir.mkdir(parents=True, exist_ok=True)

        init_state = make_initial_state(
            spec_text=task.spec_prompt,
            sample_inputs=task.visible_sample_inputs,
            root_element=task.root_element,
            build_dir=task_build_dir,
            schema_filename=schema_filename,
            max_iterations=max_iterations,
            allow_budget_hitl=False,
            allow_sample_conflict_hitl=False,
        )
        t0 = time.perf_counter()
        final_state = graph.invoke(
            init_state,
            config=build_run_config(
                thread_id=f"{run_id}:{task.task_id}",
                run_name=f"ls_eval:{task.task_id}",
                tags=["langsmith_eval", task.spec_section],
                metadata={"task_id": task.task_id, "suite_id": task.suite_id},
            ),
        )
        duration_ms = int((time.perf_counter() - t0) * 1000)

        score = score_task_artifacts(
            task,
            task_build_dir,
            schema_filename=schema_filename,
            iterations_used=int(final_state.get("iteration", 0)),
            agent_status=str(final_state.get("status", "unknown")),
            duration_ms=duration_ms,
            daffodil_bin=daffodil_bin,
            runner_factory=runner_factory,
        )
        if score.fully_passed and not keep_passed_builds:
            shutil.rmtree(task_build_dir, ignore_errors=True)
        return score.model_dump(mode="json")

    def daffodil_oracle_evaluator(outputs: dict[str, Any]) -> list[dict[str, Any]]:
        metrics: list[dict[str, Any]] = [
            {"key": "positive_parse_rate", "score": float(outputs.get("positive_parse_rate", 0.0))},
            {
                "key": "zero_warning_compile",
                "score": 1.0 if outputs.get("zero_warning_compile") else 0.0,
            },
            {
                "key": "fully_passed",
                "score": 1.0
                if (
                    outputs.get("schema_generated")
                    and outputs.get("zero_warning_compile")
                    and outputs.get("positive_parse_rate") == 1.0
                    and outputs.get("negative_rejection_rate") in (None, 1.0)
                )
                else 0.0,
            },
        ]
        if outputs.get("negative_rejection_rate") is not None:
            metrics.append(
                {
                    "key": "negative_rejection_rate",
                    "score": float(outputs["negative_rejection_rate"]),
                }
            )
        if outputs.get("roundtrip_rate") is not None:
            metrics.append(
                {"key": "roundtrip_rate", "score": float(outputs["roundtrip_rate"])}
            )
        return metrics

    return evaluate(
        target,
        data=dataset_name,
        evaluators=[daffodil_oracle_evaluator],
        experiment_prefix=experiment_prefix,
        max_concurrency=max_concurrency,
    )